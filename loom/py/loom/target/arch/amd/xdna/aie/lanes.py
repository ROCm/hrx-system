# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Lane access and packed fields in native vector views."""

from collections.abc import Iterator
from dataclasses import dataclass

from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie.arithmetic import constant, register_op
from loom.target.arch.amd.xdna.aie.word_pairs import select_words
from loom.target.contracts import (
    AttrProject,
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterSlice,
    Guard,
    Scalar,
    SourceValueKind,
    TypePattern,
    ValueAliasRule,
    ValueProject,
    ValueRef,
    Vector,
)
from loom.target.low_descriptors import Descriptor

_RESULT = ValueRef.result("result")
_SOURCE = ValueRef.operand("source")
_INDEX = ValueRef.operand("indices")


def table_broadcast_rule(
    descriptor: Descriptor, elements: tuple[str, ...], lane_count: int
) -> DescriptorRule:
    """Broadcast one statically known table lane to the whole result packet."""
    payload = Vector(
        elements, minimum_static_elements=1, maximum_static_elements=lane_count
    )
    return DescriptorRule(
        source_op=vector.vector_table_lookup,
        descriptor=descriptor,
        guards=(
            Guard.value_type("table", payload),
            Guard.value_type("result", payload),
            Guard.value_exact_i64("indices"),
            Guard.value_i64_range("indices", 0, lane_count - 1),
        ),
        emit=(
            EmitDescriptorOp(
                descriptor=descriptor,
                operands={"s1": ValueRef.operand("table")},
                results={"dst": ValueRef.result("result")},
                immediates={"idx": ValueProject.exact_i64("indices")},
                form=DescriptorEmitForm.OP,
            ),
        ),
    )


def bitstream_guards(
    field: int, width: int, pair: bool, *, pack: bool
) -> tuple[Guard, ...]:
    """Select the X or Y carrying the individual integer fields."""
    lanes = 512 // width
    return _bitstream_guards(
        field,
        Vector(
            f"i{width}",
            minimum_static_elements=lanes + 1 if pair else 1,
            maximum_static_elements=2 * lanes if pair else lanes,
        ),
        pack,
    )


def _bitstream_guards(
    field: int, logical: TypePattern, pack: bool
) -> tuple[Guard, ...]:
    # The verifier equates the storage bit count to field times the expanded
    # lane count. Storage words can therefore use any ordinary integer width.
    return (
        Guard.i64_range("width", field, field),
        Guard.value_type(
            "result" if pack else "source",
            Vector(
                ("i8", "i16", "i32", "i64"),
                minimum_static_elements=1,
                maximum_static_elements=64,
            ),
        ),
        Guard.value_type("source" if pack else "result", logical),
    )


def three_byte_fields(
    *,
    short: Descriptor,
    word: Descriptor,
    shift: Descriptor,
    select: Descriptor,
    broadcast: Descriptor,
    bitwise_and: Descriptor,
    subtract: Descriptor,
) -> Iterator[DescriptorRule | ValueAliasRule]:
    """Move three-byte fields between a packed stream and 32-bit lanes.

    To expand eight triples, displace the upper four by four bytes,
    the upper two in each half by two, then every odd field by one.
    Field i moves from byte 3*i to byte 4*i. Packing joins the runs
    in reverse order. Wrapped bytes never contribute to live fields.
    """
    emits: list[EmitDescriptorOp] = []

    def rotate(source: ValueRef, offset: int, name: str) -> ValueRef:
        if not offset:
            return source
        amount = ValueRef.temporary(f"{name}_bytes")
        result = ValueRef.temporary(name)
        emits.append(constant(short, amount, offset % 64))
        emits.append(register_op(shift, result, source, source, amount))
        return result

    def masked(source: ValueRef, bits: int, name: str, result: ValueRef) -> None:
        scalar, mask = map(ValueRef.temporary, (f"{name}_bits", name))
        emits.append(constant(word, scalar, bits))
        emits.append(register_op(broadcast, mask, scalar))
        emits.append(register_op(bitwise_and, result, source, mask))

    for lanes in (1, 2, 4, 8, 16):
        logical = Vector(
            "i32", minimum_static_elements=lanes // 2 + 1, maximum_static_elements=lanes
        )
        steps = tuple(1 << i for i in range(lanes.bit_length() - 1))
        for op in (
            vector.vector_bitunpacku,
            vector.vector_bitunpacks,
            vector.vector_bitpack,
        ):
            pack = op is vector.vector_bitpack
            guards = _bitstream_guards(24, logical, pack)
            if pack and lanes == 1:
                yield ValueAliasRule(
                    source_op=op, source=_SOURCE, result=_RESULT, guards=guards
                )
                continue
            emits.clear()
            source = _SOURCE
            prefix = 0
            for half in steps if pack else reversed(steps):
                if pack:
                    # Join two compact runs of 3*half bytes. Rotate both
                    # to put their join on a word boundary for VSEL.32.
                    # Only the first two stages need a leading byte or two.
                    padding = half % 4
                    left = prefix - padding
                    right = left + half
                    split = (padding + 3 * half) // 4
                    prefix = padding
                else:
                    # Split a run of 6*half bytes in two. Move its upper
                    # half to word 'half', opening a gap for the next split.
                    left, right, split = 0, -half, half
                low = rotate(source, left, f"low_{half}")
                high = rotate(source, right, f"high_{half}")
                bits = sum(1 << i for i in range(lanes) if i % (2 * half) >= split)
                mask = ValueRef.temporary(f"mask_{half}")
                emits.append(constant(short if lanes <= 8 else word, mask, bits))
                source = (
                    _RESULT
                    if pack and half == lanes // 2 and not prefix
                    else ValueRef.temporary(f"run_{half}")
                )
                emits.append(
                    register_op(select, source, low, high, mask, copy_operands=("sel",))
                )
            if prefix:
                offset = ValueRef.temporary("offset")
                emits.append(constant(short, offset, prefix))
                emits.append(register_op(shift, _RESULT, source, source, offset))
            elif op is vector.vector_bitunpacku:
                masked(source, 0xFFFFFF, "field", _RESULT)
            elif op is vector.vector_bitunpacks:
                magnitude, sign = map(ValueRef.temporary, ("magnitude", "sign"))
                masked(source, 0x7FFFFF, "digits", magnitude)
                masked(source, 0x800000, "high_bit", sign)
                emits.append(register_op(subtract, _RESULT, magnitude, sign))
            yield DescriptorRule(source_op=op, guards=guards, emit=tuple(emits))


def extract_immediate(
    op: Descriptor,
    source: ValueRef,
    lane: int | AttrProject,
    *,
    result: ValueRef = _RESULT,
) -> EmitDescriptorOp:
    return EmitDescriptorOp(
        descriptor=op,
        results={"dst": result},
        result_types={"dst": DescriptorResultType()}
        if result.kind is SourceValueKind.TEMPORARY
        else None,
        operands={"s1": source},
        immediates={"idx": lane},
        form=DescriptorEmitForm.OP,
    )


def _static(op, types, first, count, setup, source):
    lane = (
        AttrProject.i64_array_element_plus_literal(
            "static_indices", element=0, literal=-first
        )
        if first
        else AttrProject.i64_array_element("static_indices", element=0)
    )
    return DescriptorRule(
        source_op=vector.vector_extract,
        descriptor=op,
        guards=(
            *types,
            Guard.operand_segment_count("indices", 0),
            Guard.i64_array_count("static_indices", 1),
            Guard.i64_array_element_range(
                "static_indices", 0, first, first + count - 1
            ),
        ),
        emit=(*setup, extract_immediate(op, source, lane)),
    )


def _dynamic(op, types, emit):
    dynamic = -(1 << 63)
    return DescriptorRule(
        source_op=vector.vector_extract,
        descriptor=op,
        guards=(
            *types,
            Guard.value_type("indices", Scalar("index")),
            Guard.operand_segment_count("indices", 1),
            Guard.i64_array_count("static_indices", 1),
            Guard.i64_array_element_range("static_indices", 0, dynamic, dynamic),
        ),
        emit=tuple(emit),
    )


def view_extracts(
    source_type: TypePattern,
    result_type: TypePattern,
    lanes: int,
    immediate: Descriptor,
    register: Descriptor | None = None,
    *,
    low_view: bool = False,
) -> Iterator[DescriptorRule]:
    """Index the live view, including a short vector carried in a pair."""
    types = (
        Guard.value_type("source", source_type),
        Guard.value_type("result", result_type),
    )
    source = _SOURCE
    setup = ()
    if low_view:
        source = ValueRef.temporary("low")
        setup = (
            EmitRegisterSlice(
                _SOURCE, source, unit_count=immediate.operands[1].unit_count
            ),
        )
    yield _static(immediate, types, 0, lanes, setup, source)
    if register is not None:
        yield _dynamic(
            register, types, (*setup, register_op(register, _RESULT, source, _INDEX))
        )


def _pair_index(lanes, move, bitwise_and):
    mask, half_bit, position, high = (
        ValueRef.temporary(n) for n in ("mask", "half_bit", "local_index", "in_high")
    )
    return (
        position,
        high,
        (
            constant(move, mask, lanes - 1),
            constant(move, half_bit, lanes),
            register_op(bitwise_and, position, _INDEX, mask),
            register_op(bitwise_and, high, _INDEX, half_bit),
        ),
    )


@dataclass(frozen=True, slots=True)
class PairLaneInsert:
    # Reads the original lane of the X that is not updated.
    extract: Descriptor
    # Separates the local lane index from the register-select bit.
    bitwise_and: Descriptor
    # Routes the new scalar to the selected register.
    select: Descriptor


@dataclass(frozen=True, slots=True)
class WordMaskInsert:
    # Replicates one or two scalar words into every lane of the pair.
    broadcast: Descriptor
    # Converts a doubleword lane index to the first word index.
    add: Descriptor
    # Moves the lane's write mask to the selected word position.
    shift: Descriptor
    # Routes a 32-bit payload word for each set bit of the mask.
    select: Descriptor

    def emit(self, move: Descriptor) -> Iterator[EmitDescriptorOp]:
        words = self.broadcast.operands[1].unit_count
        index = _INDEX
        if words == 2:
            index = ValueRef.temporary("word_index")
            yield register_op(self.add, index, _INDEX, _INDEX)
        bits, mask, value = map(ValueRef.temporary, ("lane_bits", "mask", "broadcast"))
        yield constant(move, bits, (1 << words) - 1)
        yield register_op(self.shift, mask, bits, index)
        yield register_op(self.broadcast, value, ValueRef.operand("value"))
        yield register_op(
            self.select,
            _RESULT,
            ValueRef.operand("dest"),
            value,
            mask,
            copy_operands=("sel",),
        )


def view_inserts(
    scalar_type: TypePattern,
    vector_type: TypePattern,
    lanes: int,
    zero: Descriptor,
    indexed: Descriptor,
    move: Descriptor,
    *,
    pair: PairLaneInsert | WordMaskInsert | None = None,
    low_view: bool = False,
) -> Iterator[DescriptorRule]:
    """Update a lane in one X or a pair, preserving the untouched lanes."""
    guards = (
        Guard.value_type("value", scalar_type),
        Guard.value_type("dest", vector_type),
        Guard.value_type("result", vector_type),
    )
    dest, value = ValueRef.operand("dest"), ValueRef.operand("value")
    index_field = indexed.operands[2].field_name

    def rule(op, count, first, last, emit):
        return DescriptorRule(
            source_op=vector.vector_insert,
            descriptor=op,
            guards=(
                *guards,
                Guard.operand_segment_count("indices", count),
                Guard.i64_array_count("static_indices", 1),
                Guard.i64_array_element_range("static_indices", 0, first, last),
            ),
            emit=emit,
        )

    halves = [dest]
    setup = ()
    if pair:
        halves = [ValueRef.temporary(name) for name in ("low", "high")]
        units = zero.operands[0].unit_count
        setup = tuple(
            EmitRegisterSlice(dest, half, unit_offset=i * units, unit_count=units)
            for i, half in enumerate(halves)
        )
    written = ValueRef.temporary("written") if pair else _RESULT

    def insert(result, dest, position, value):
        return register_op(
            indexed, result, dest, position, value, copy_operands=(index_field,)
        )

    def reassemble(i):
        if pair is None:
            return ()
        parts = list(halves)
        parts[i] = written
        return (EmitRegisterConcat(sources=tuple(parts), result=_RESULT),)

    for i, half in enumerate(halves[:1] if low_view else halves):
        first = i * lanes
        finish = reassemble(i)
        yield rule(
            zero,
            0,
            first,
            first,
            (*setup, register_op(zero, written, half, value), *finish),
        )
        position = ValueRef.temporary("index")
        lane = (
            AttrProject.i64_array_element_plus_literal(
                "static_indices", element=0, literal=-first
            )
            if first
            else (AttrProject.i64_array_element("static_indices", element=0))
        )
        yield rule(
            indexed,
            0,
            first + 1,
            first + lanes - 1,
            (
                *setup,
                constant(move, position, lane),
                insert(written, half, position, value),
                *finish,
            ),
        )

    dynamic = -(1 << 63)
    if not pair or low_view:
        yield rule(
            indexed,
            1,
            dynamic,
            dynamic,
            (*setup, insert(written, halves[0], _INDEX, value), *reassemble(0)),
        )
        return
    if isinstance(pair, WordMaskInsert):
        yield rule(pair.select, 1, dynamic, dynamic, tuple(pair.emit(move)))
        return
    position, high, index_ops = _pair_index(lanes, move, pair.bitwise_and)
    emit = [*setup, *index_ops]
    # Only the selected half receives the scalar. The other receives its own
    # original lane, so neither read nor insertion addresses outside an X.
    outputs = []
    for i, half in enumerate(halves):
        old = ValueRef.temporary(f"previous_{i}")
        selected = ValueRef.temporary(f"selected_{i}")
        result = ValueRef.temporary(f"updated_{i}")
        lhs, rhs = (value, old) if i else (old, value)
        emit.extend(
            (
                register_op(pair.extract, old, half, position),
                register_op(
                    pair.select,
                    selected,
                    lhs,
                    rhs,
                    high,
                    copy_operands=(pair.select.operands[-1].field_name,),
                ),
                insert(result, half, position, selected),
            )
        )
        outputs.append(result)
    yield rule(
        indexed,
        1,
        dynamic,
        dynamic,
        (*emit, EmitRegisterConcat(sources=tuple(outputs), result=_RESULT)),
    )


def pair_extracts(
    source_type: TypePattern,
    result_type: TypePattern,
    lanes: int,
    immediate: Descriptor,
    register: Descriptor,
    *,
    move: Descriptor,
    bitwise_and: Descriptor,
    select: Descriptor,
) -> Iterator[DescriptorRule]:
    """Extract from either X. A constant lane addresses just its own view."""
    types = (
        Guard.value_type("source", source_type),
        Guard.value_type("result", result_type),
    )
    unit_count = register.operands[1].unit_count
    halves = ValueRef.temporary("low_half"), ValueRef.temporary("high_half")
    emit = []
    for i, half in enumerate(halves):
        view = EmitRegisterSlice(
            _SOURCE, half, unit_offset=i * unit_count, unit_count=unit_count
        )
        yield _static(immediate, types, i * lanes, lanes, (view,), half)
        emit.append(view)

    # Extract the same local lane in both views. Their scalar results
    # share one selector, even when the scalar occupies two registers.
    position, high, index_ops = _pair_index(lanes, move, bitwise_and)
    lo, hi = ValueRef.temporary("lo"), ValueRef.temporary("hi")
    emit.extend(
        (
            *index_ops,
            register_op(register, lo, halves[0], position),
            register_op(register, hi, halves[1], position),
        )
    )
    emit.extend(
        select_words(select, register.operands[0].unit_count, _RESULT, hi, lo, high)
    )
    yield _dynamic(register, types, emit)
