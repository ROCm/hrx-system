# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Carrier aliases, contiguous lane views, and joins across AIE registers."""

from collections.abc import Iterator
from dataclasses import dataclass

from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie.arithmetic import constant, register_op
from loom.target.contracts import (
    AttrProject,
    ContractEmit,
    DescriptorRule,
    EmitRegisterConcat,
    EmitRegisterSlice,
    Guard,
    TypePattern,
    ValueAliasRule,
    ValueRef,
    ValueTypeProject,
    Vector,
)
from loom.target.low_descriptors import Descriptor

_SOURCE = ValueRef.operand("source")
_LEFT = ValueRef.operand("inputs", element=0)
_RIGHT = ValueRef.operand("inputs", element=1)
_RESULT = ValueRef.result("result")


def bitcast_transfer(
    source: TypePattern, result: TypePattern, *emits: ContractEmit
) -> DescriptorRule:
    """Transfer the same bits between distinct physical carriers."""
    return DescriptorRule(
        source_op=vector.vector_bitcast,
        guards=(Guard.value_type("input", source), Guard.value_type("result", result)),
        emit=emits,
    )


def bitcast_alias(
    source: TypePattern, result: TypePattern | None = None, *, bank: str | None = None
) -> ValueAliasRule:
    """Reuses all units when the bitcast preserves the physical carrier."""
    guards = (
        Guard.value_type("input", source),
        Guard.value_type("result", result if result is not None else source),
    )
    if bank is not None:
        guards += (
            Guard.low_value_register_class("input", bank),
            Guard.low_value_register_class("result", bank),
            Guard.low_value_register_unit_count_eq("input", "result"),
        )
    return ValueAliasRule(
        source_op=vector.vector_bitcast,
        source=ValueRef.operand("input"),
        result=_RESULT,
        guards=guards,
    )


def address_word_aliases() -> Iterator[ValueAliasRule]:
    """Address lanes and i32 have the same word and accumulator carriers."""
    types = {
        element: Vector(element, minimum_static_elements=1, maximum_static_elements=64)
        for element in ("i32", "index", "offset")
    }
    for source, input_type in types.items():
        for target, result_type in types.items():
            if source == target == "i32":
                continue
            guards = (
                Guard.value_type("input", input_type),
                Guard.value_type("result", result_type),
            )
            # An index converted to an unsigned offset must be nonnegative.
            if source == "index" and target == "offset":
                guards += (Guard.value_i64_range("input", 0, (1 << 31) - 1),)
            yield ValueAliasRule(
                source_op=vector.vector_index_cast,
                source=ValueRef.operand("input"),
                result=_RESULT,
                guards=guards,
            )


def static_slice_guards(
    source: TypePattern, result: TypePattern, first: int, last: int
) -> tuple[Guard, ...]:
    """Matches an inclusive interval of flat, constant slice positions."""
    return (
        Guard.value_type("source", source),
        Guard.value_type("result", result),
        Guard.operand_segment_count("offsets", 0),
        Guard.i64_array_count("static_offsets", 1),
        Guard.i64_array_element_range("static_offsets", 0, first, last),
    )


def dynamic_slice_guards(source: TypePattern, result: TypePattern) -> tuple[Guard, ...]:
    """Matches a flat slice with one SSA index in place of its static position."""
    return (
        Guard.operand_segment_count("offsets", 1),
        Guard.i64_array_count("static_offsets", 1),
        Guard.value_type("source", source),
        Guard.value_type("result", result),
    )


def register_slice(
    source: TypePattern, result: TypePattern, lane: int, *, unit: int | None = None
) -> ValueAliasRule | DescriptorRule:
    """Retains the original register or selects an aligned subregister."""

    guards = static_slice_guards(source, result, lane, lane)
    if unit is None:
        return ValueAliasRule(
            source_op=vector.vector_slice, guards=guards, source=_SOURCE, result=_RESULT
        )
    return DescriptorRule(
        source_op=vector.vector_slice,
        guards=guards,
        emit=(EmitRegisterSlice(_SOURCE, _RESULT, unit_offset=unit),),
    )


def concat_guards(
    left: TypePattern, result: TypePattern, right: TypePattern | None = None
) -> tuple[Guard, ...]:
    """Matches two flat operands. The result shape fixes a missing right extent."""
    guards = (
        Guard.i64_range("axis", 0, 0),
        Guard.operand_segment_count("inputs", 2),
        Guard.value_type("inputs", left),
        Guard.value_type("result", result),
    )
    if right is not None:
        guards += (Guard.value_type("inputs", right, element=1),)
    return guards


@dataclass(frozen=True, slots=True)
class PairPrefix:
    """Instructions that define a pair with only the low X observable."""

    # Places an X in the low half of a pair.
    copy: Descriptor
    # Writes a byte window directly to the low half of a pair.
    shift: Descriptor


@dataclass(frozen=True, slots=True)
class VectorViews:
    """Register forms for a payload stored in one X or an ordered pair."""

    # Materializes a byte offset in a scalar register.
    literal: Descriptor
    # Selects 64 bytes from two adjacent X packets at a byte offset in [0, 64].
    shift: Descriptor
    # Some arithmetic types reserve both registers even for a short value.
    prefix: PairPrefix | None = None

    @property
    def _units(self) -> int:
        return self.shift.operands[0].unit_count

    @property
    def _short_shift(self) -> Descriptor:
        return self.shift if self.prefix is None else self.prefix.shift

    def _packet(self, emit, source, name, index):
        part = ValueRef.temporary(name)
        emit.append(
            EmitRegisterSlice(
                source, part, unit_offset=index * self._units, unit_count=self._units
            )
        )
        return part

    def _packets(self, emit, source, name, wide):
        if not wide and self.prefix is None:
            return source, source
        low = self._packet(emit, source, f"{name}_low", 0)
        high = self._packet(emit, source, f"{name}_high", 1) if wide else low
        return low, high

    def _slice_window(self, emit, low, high, offset, wide):
        if not wide:
            emit.append(register_op(self._short_shift, _RESULT, low, high, offset))
            return self._short_shift
        first = ValueRef.temporary("window_low")
        last = ValueRef.temporary("window_high")
        emit.extend(
            (
                register_op(self.shift, first, low, high, offset),
                register_op(self.shift, last, high, high, offset),
                EmitRegisterConcat(sources=(first, last), result=_RESULT),
            )
        )
        return self.shift

    def slices(
        self, elements: tuple[str, ...], size: int, maximum: int
    ) -> Iterator[ValueAliasRule | DescriptorRule]:
        """Splits the static offset domain only at native register boundaries."""

        lanes = 64 // size
        short = Vector(elements, minimum_lanes=1, maximum_lanes=lanes)
        wide = Vector(elements, minimum_lanes=lanes + 1, maximum_lanes=maximum)
        yield register_slice(short, short, 0)
        yield register_slice(wide, wide, 0)
        if self.prefix is None:
            yield register_slice(wide, short, 0, unit=0)
            yield register_slice(wide, short, lanes, unit=self._units)
        else:
            yield register_slice(wide, short, 0)
            emit: list[ContractEmit] = []
            high = self._packet(emit, _SOURCE, "high", 1)
            yield DescriptorRule(
                source_op=vector.vector_slice,
                descriptor=self.prefix.copy,
                guards=static_slice_guards(wide, short, lanes, lanes),
                emit=(*emit, register_op(self.prefix.copy, _RESULT, high)),
            )

        for source, result, start in (
            (short, short, 0),
            (wide, short, 0),
            (wide, short, lanes),
            (wide, wide, 0),
        ):
            emit = []
            if start:
                low = high = self._packet(emit, _SOURCE, "high", 1)
            else:
                low, high = self._packets(emit, _SOURCE, "source", source == wide)
            offset = ValueRef.temporary("byte_offset")
            emit.append(
                constant(
                    self.literal,
                    offset,
                    AttrProject.i64_array_lane_byte_offset(
                        "static_offsets",
                        element=0,
                        bytes_per_lane=size,
                        base_byte_offset=-start * size,
                    ),
                )
            )
            shift = self._slice_window(emit, low, high, offset, result == wide)
            yield DescriptorRule(
                source_op=vector.vector_slice,
                descriptor=shift,
                guards=static_slice_guards(
                    source, result, start + 1, (maximum if start else lanes) - 1
                ),
                emit=tuple(emit),
            )

    def dynamic_slices(
        self,
        elements: tuple[str, ...],
        size: int,
        maximum: int,
        *,
        scale: Descriptor,
        bitwise_and: Descriptor,
    ) -> Iterator[DescriptorRule]:
        """Selects indexed windows from either ordinary register shape."""

        lanes = 64 // size
        for first, last in ((1, lanes), (lanes + 1, maximum)):
            source = Vector(elements, minimum_lanes=first, maximum_lanes=last)
            setup: list[ContractEmit] = []
            packets = self._packets(setup, _SOURCE, "source", first > lanes)
            yield from self.indexed_windows(
                source, size, last, packets, setup, scale=scale, bitwise_and=bitwise_and
            )

    def indexed_windows(
        self,
        source: TypePattern,
        size: int,
        maximum_result_lanes: int,
        packets: tuple[ValueRef, ValueRef],
        setup: list[ContractEmit],
        *,
        scale: Descriptor,
        bitwise_and: Descriptor,
    ) -> Iterator[DescriptorRule]:
        """Slices one or two materialized X packets at a runtime lane index."""

        lanes = 64 // size
        # A full X can start at most one X into a pair. Smaller windows
        # need a starting-packet selector only if they can begin past it.
        extent = source.lanes or source.maximum_lanes
        assert isinstance(extent, int)
        direct = max(1, extent - lanes)
        for minimum, limit, select in (
            (1, direct - 1, True),
            (direct, lanes, False),
            (lanes + 1, maximum_result_lanes, False),
        ):
            if minimum > limit:
                continue
            result = Vector(source.elements, minimum_lanes=minimum, maximum_lanes=limit)
            low, high = packets
            emit = setup.copy()
            offset = ValueRef.operand("offsets")
            if size > 1:
                count = ValueRef.temporary("scale")
                position = ValueRef.temporary("byte_position")
                emit.extend(
                    (
                        constant(self.literal, count, size.bit_length() - 1),
                        register_op(scale, position, offset, count),
                    )
                )
                offset = position
            if select:
                # A shift by 0 selects the low X. A shift by 64 selects
                # the high X. The second shift can cross into its right
                # operand only when the window starts in the low X.
                boundary = ValueRef.temporary("boundary")
                mask = ValueRef.temporary("mask")
                start = ValueRef.temporary("packet_start")
                local = ValueRef.temporary("local_offset")
                first = ValueRef.temporary("first")
                emit.extend(
                    (
                        constant(self.literal, boundary, 64),
                        constant(self.literal, mask, 63),
                        register_op(bitwise_and, start, offset, boundary),
                        register_op(bitwise_and, local, offset, mask),
                        register_op(self.shift, first, low, high, start),
                    )
                )
                low, offset = first, local
            shift = self._slice_window(emit, low, high, offset, minimum > lanes)
            yield DescriptorRule(
                source_op=vector.vector_slice,
                descriptor=shift,
                guards=dynamic_slice_guards(source, result),
                emit=tuple(emit),
            )

    def join(
        self,
        emit: list[ContractEmit],
        left: ValueRef,
        right: ValueRef,
        result: ValueRef,
        size: int,
        packet_index: int,
    ) -> ValueRef:
        """Joins the left tail and right prefix. Returns the bytes taken from right."""

        # Rotate the left tail to the end of its X. The same cut that
        # joins it to the right prefix starts every remaining right window.
        left_bytes = ValueRef.temporary("left_bytes")
        remaining = ValueRef.temporary("remaining_bytes")
        rotated = ValueRef.temporary("rotated_left")
        emit.extend(
            (
                constant(
                    self.literal,
                    left_bytes,
                    ValueTypeProject.static_dim_scaled(
                        _LEFT, scale=size, addend=-64 * packet_index
                    ),
                ),
                register_op(self.shift, rotated, left, left, left_bytes),
                constant(
                    self.literal,
                    remaining,
                    ValueTypeProject.literal_minus_static_dim_scaled(
                        _LEFT, scale=size, literal=64 * (packet_index + 1)
                    ),
                ),
                register_op(
                    self._short_shift if result == _RESULT else self.shift,
                    result,
                    rotated,
                    right,
                    remaining,
                ),
            )
        )
        return remaining

    def concats(
        self, elements: tuple[str, ...], size: int, maximum: int
    ) -> Iterator[DescriptorRule]:
        """Joins two vectors, issuing byte shifts only at an unaligned cut."""

        def shape(first, last):
            return Vector(elements, minimum_lanes=first, maximum_lanes=last)

        lanes = 64 // size
        full = Vector(elements, lanes=lanes)
        wide = shape(lanes + 1, maximum)
        if self._units == 2:
            # Each half of an X is independently addressable.
            lo, hi = ValueRef.temporary("low"), ValueRef.temporary("high")
            yield DescriptorRule(
                source_op=vector.vector_concat,
                guards=concat_guards(
                    Vector(elements, lanes=lanes // 2), shape(lanes // 2 + 1, lanes)
                ),
                emit=(
                    EmitRegisterSlice(_LEFT, lo, unit_count=1),
                    EmitRegisterSlice(_RIGHT, hi, unit_count=1),
                    EmitRegisterConcat(sources=(lo, hi), result=_RESULT),
                ),
                priority=1,
            )

        emit: list[ContractEmit] = []
        left, _ = self._packets(emit, _LEFT, "left", False)
        right, _ = self._packets(emit, _RIGHT, "right", False)
        yield DescriptorRule(
            source_op=vector.vector_concat,
            guards=concat_guards(full, wide),
            emit=(*emit, EmitRegisterConcat(sources=(left, right), result=_RESULT)),
        )

        partial = shape(1, lanes - 1)
        self.join(emit, left, right, _RESULT, size, 0)
        yield DescriptorRule(
            source_op=vector.vector_concat,
            descriptor=self._short_shift,
            guards=concat_guards(partial, shape(2, lanes)),
            emit=tuple(emit),
        )

        # A wide result contains a cut either below or above byte 64.
        # Below it, the right input may itself extend into a second X.
        long_input = shape(lanes + 1, maximum - 1)
        for left_type, right_type in (
            (partial, shape(1, lanes)),
            (partial, long_input),
            (long_input, partial),
        ):
            emit = []
            long_left = left_type == long_input
            long_right = right_type == long_input
            left, left_high = self._packets(emit, _LEFT, "left", long_left)
            right, right_high = self._packets(emit, _RIGHT, "right", long_right)
            high = ValueRef.temporary("high")
            if long_left:
                low = left
                self.join(emit, left_high, right, high, size, 1)
            else:
                low = ValueRef.temporary("low")
                cut = self.join(emit, left, right, low, size, 0)
                emit.append(register_op(self.shift, high, right, right_high, cut))
            emit.append(EmitRegisterConcat(sources=(low, high), result=_RESULT))
            yield DescriptorRule(
                source_op=vector.vector_concat,
                descriptor=self.shift,
                guards=concat_guards(
                    left_type,
                    shape(lanes + 2, maximum) if long_left or long_right else wide,
                    right_type,
                ),
                emit=tuple(emit),
            )
