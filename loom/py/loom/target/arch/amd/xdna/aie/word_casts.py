# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Conversions of integer and address payloads in XDNA scalar registers."""

from collections.abc import Iterator
from dataclasses import dataclass

from loom.dialect.index import defs as index
from loom.dialect.scalar import bitwise, conversion
from loom.dsl import Op
from loom.target.arch.amd.xdna.aie.arithmetic import constant, register_op
from loom.target.contracts import (
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterSlice,
    Guard,
    Scalar,
    ValueAliasRule,
    ValueRef,
)
from loom.target.low_descriptors import Descriptor

_I1, _I8, _I16, _I32, _I64 = (Scalar(t) for t in ("i1", "i8", "i16", "i32", "i64"))
_INDEX, _OFFSET = Scalar("index"), Scalar("offset")
_INPUT, _RESULT = ValueRef.operand("input"), ValueRef.result("result")


def _alias(op: Op, source: Scalar, target: Scalar) -> ValueAliasRule:
    guards = (Guard.value_type("input", source), Guard.value_type("result", target))
    if source == _INDEX and target == _OFFSET:
        guards += (Guard.value_i64_range("input", 0, (1 << 31) - 1),)
    return ValueAliasRule(source_op=op, source=_INPUT, result=_RESULT, guards=guards)


def _extend(
    op: Op, source: Scalar, target: Scalar, descriptor: Descriptor
) -> DescriptorRule:
    return DescriptorRule(
        source_op=op,
        descriptor=descriptor,
        guards=(Guard.value_type("input", source), Guard.value_type("result", target)),
        emit=(register_op(descriptor, _RESULT, _INPUT),),
    )


@dataclass(frozen=True)
class WordCasts:
    """Operations for interpreting the low bits of a scalar register."""

    # Materializes the predicate mask.
    move: Descriptor
    # Extracts the low bit for branches and selects.
    bit_and: Descriptor
    # Sign-extends the low byte.
    signed_byte: Descriptor
    # Sign-extends the low halfword.
    signed_halfword: Descriptor
    # Zero-extends the low byte.
    unsigned_byte: Descriptor
    # Zero-extends the low halfword.
    unsigned_halfword: Descriptor
    # Selects -1 or 0 from the most significant bit.
    arithmetic_shift: Descriptor

    def low_bit(self, source: ValueRef) -> tuple[EmitDescriptorOp, ...]:
        mask = ValueRef.temporary("low_bit_mask")
        return constant(self.move, mask, 1), register_op(
            self.bit_and, _RESULT, source, mask
        )

    def _predicate(self, op: Op, source: Scalar) -> DescriptorRule:
        return DescriptorRule(
            source_op=op,
            descriptor=self.bit_and,
            guards=(Guard.value_type("input", source), Guard.value_type("result", _I1)),
            emit=self.low_bit(_INPUT),
        )

    def narrow_shifts(
        self, *, logical: Descriptor, subtract: Descriptor
    ) -> Iterator[DescriptorRule]:
        """Interpret narrow payloads and counts in the word shifter."""
        lhs, rhs = ValueRef.operand("lhs"), ValueRef.operand("rhs")
        count = ValueRef.temporary("shift_count")
        extended = ValueRef.temporary("extended_lhs")
        zero = ValueRef.temporary("zero")
        negative = ValueRef.temporary("negative_shift")
        for element, signed, unsigned in (
            (_I8, self.signed_byte, self.unsigned_byte),
            (_I16, self.signed_halfword, self.unsigned_halfword),
        ):
            guards = tuple(
                Guard.value_type(f, element) for f in ("lhs", "rhs", "result")
            )
            extend_count = register_op(unsigned, count, rhs)
            # High input bits cannot enter the low result bits on a left shift.
            yield DescriptorRule(
                source_op=bitwise.scalar_shli,
                descriptor=logical,
                guards=guards,
                emit=(extend_count, register_op(logical, _RESULT, lhs, count)),
            )
            for op, extend, shift in (
                (bitwise.scalar_shrsi, signed, self.arithmetic_shift),
                (bitwise.scalar_shrui, unsigned, logical),
            ):
                yield DescriptorRule(
                    source_op=op,
                    descriptor=shift,
                    guards=guards,
                    emit=(
                        register_op(extend, extended, lhs),
                        extend_count,
                        constant(self.move, zero, 0),
                        register_op(subtract, negative, zero, count),
                        register_op(shift, _RESULT, extended, negative),
                    ),
                )

    def scalar_rules(self) -> Iterator[DescriptorRule | ValueAliasRule]:
        # The verifier guarantees equal widths. A bitcast preserves the
        # scalar register or aligned pair carrying either interpretation.
        payload = Scalar(
            ("i8", "f8E4M3", "f8E5M2", "i16", "f16", "bf16", "i32", "f32", "i64", "f64")
        )
        yield _alias(conversion.scalar_bitcast, payload, payload)
        for narrow, wide, signed, unsigned in (
            (_I8, _I16, self.signed_byte, self.unsigned_byte),
            (_I8, _I32, self.signed_byte, self.unsigned_byte),
            (_I16, _I32, self.signed_halfword, self.unsigned_halfword),
        ):
            yield _extend(conversion.scalar_extsi, narrow, wide, signed)
            yield _extend(conversion.scalar_extui, narrow, wide, unsigned)
            yield _alias(conversion.scalar_trunci, wide, narrow)
        for source in (_I8, _I16, _I32):
            yield self._predicate(conversion.scalar_trunci, source)

        # Only the low word survives a truncation. For a predicate, the
        # whole destination register must still be either zero or one.
        low = ValueRef.temporary("low_word")
        yield DescriptorRule(
            source_op=conversion.scalar_trunci,
            descriptor=self.bit_and,
            guards=(Guard.value_type("input", _I64), Guard.value_type("result", _I1)),
            emit=(EmitRegisterSlice(_INPUT, low, unit_count=1), *self.low_bit(low)),
        )
        yield DescriptorRule(
            source_op=conversion.scalar_trunci,
            guards=(
                Guard.value_type("input", _I64),
                Guard.value_type("result", Scalar(("i8", "i16", "i32"))),
            ),
            emit=(EmitRegisterSlice(_INPUT, _RESULT),),
        )
        for source, signed, unsigned in (
            (_I8, self.signed_byte, self.unsigned_byte),
            (_I16, self.signed_halfword, self.unsigned_halfword),
            (_I32, None, None),
        ):
            yield self._to_pair(conversion.scalar_extsi, source, signed)
            yield self._to_pair(conversion.scalar_extui, source, unsigned)

    def _to_pair(
        self, op: Op, source: Scalar, extend: Descriptor | None = None
    ) -> DescriptorRule:
        low = ValueRef.temporary("low_word") if extend else _INPUT
        high = ValueRef.temporary("high_word")
        steps = [register_op(extend, low, _INPUT)] if extend else []
        if op is conversion.scalar_extsi or source == _INDEX:
            sign = ValueRef.temporary("sign_shift")
            steps.append(constant(self.move, sign, -31))
            steps.append(register_op(self.arithmetic_shift, high, low, sign))
        else:
            steps.append(constant(self.move, high, 0))
        return DescriptorRule(
            source_op=op,
            descriptor=steps[-1].descriptor,
            guards=(
                Guard.value_type("input", source),
                Guard.value_type("result", _I64),
            ),
            emit=(*steps, EmitRegisterConcat(sources=(low, high), result=_RESULT)),
        )

    def address_rules(self) -> Iterator[DescriptorRule | ValueAliasRule]:
        # Both addresses treat predicates as 0 or 1. For an integer
        # payload, index preserves the sign and offset preserves the magnitude
        # of its unsigned bit pattern.
        for address, byte, halfword in (
            (_INDEX, self.signed_byte, self.signed_halfword),
            (_OFFSET, self.unsigned_byte, self.unsigned_halfword),
        ):
            for source in (_INDEX, _OFFSET, _I1, _I32):
                yield _alias(index.index_cast, source, address)
            yield _extend(index.index_cast, _I8, address, byte)
            yield _extend(index.index_cast, _I16, address, halfword)
            yield self._predicate(index.index_cast, address)
            for target in (_I8, _I16, _I32):
                yield _alias(index.index_cast, address, target)
            yield self._to_pair(index.index_cast, address)
            # An unsigned byte offset must fit in the address word.
            guards = (
                Guard.value_type("input", _I64),
                Guard.value_type("result", address),
            )
            if address == _OFFSET:
                guards += (Guard.value_unsigned_bit_count("input", 32),)
            yield DescriptorRule(
                source_op=index.index_cast,
                guards=guards,
                emit=(EmitRegisterSlice(_INPUT, _RESULT),),
            )


@dataclass(frozen=True)
class WordToFloat:
    """Converts integer words with the signed, scaled FX2FLT instruction."""

    # Word extension, integer constants and bit masking.
    words: WordCasts
    # Halves a word with the high bit set.
    logical_shift: Descriptor
    # Merges the low sticky bit after halving.
    bit_or: Descriptor
    # Writes a constant to the FX2FLT scale register.
    constant_scale: Descriptor
    # Copies a runtime exponent to the scale register.
    move_scale: Descriptor
    # Rounds a signed word times 2**(-scale) to binary32.
    convert: Descriptor

    def unsigned_word(
        self, source: ValueRef, result: ValueRef
    ) -> tuple[EmitDescriptorOp, ...]:
        # When bit 31 is set, halve the word, jam the lost bit into the
        # low end, and scale by two. The sticky bit distinguishes a
        # midpoint from a value just above it. Otherwise both steps
        # leave the word unchanged, including all small odd integers.
        down, one, exponent, shifted, sticky, payload, scale = (
            ValueRef.temporary(f"integer_{name}")
            for name in (
                "down",
                "one",
                "exponent",
                "shifted",
                "sticky",
                "payload",
                "scale",
            )
        )
        return (
            constant(self.words.move, down, -31),
            constant(self.words.move, one, 1),
            register_op(self.words.arithmetic_shift, exponent, source, down),
            register_op(self.logical_shift, shifted, source, exponent),
            register_op(self.words.bit_and, sticky, source, one),
            register_op(self.bit_or, payload, shifted, sticky),
            register_op(self.move_scale, scale, exponent),
            register_op(self.convert, result, payload, scale),
        )

    def rules(self) -> Iterator[DescriptorRule]:
        for op, sign, byte, half in (
            (
                conversion.scalar_sitofp,
                "signed",
                self.words.signed_byte,
                self.words.signed_halfword,
            ),
            (
                conversion.scalar_uitofp,
                "unsigned",
                self.words.unsigned_byte,
                self.words.unsigned_halfword,
            ),
        ):
            for bits, extend in ((8, byte), (16, half), (32, None)):
                if bits == 32 and sign == "unsigned":
                    emits = self.unsigned_word(_INPUT, _RESULT)
                else:
                    scale = ValueRef.temporary("integer_scale")
                    word = _INPUT
                    emits = ()
                    if extend is not None:
                        word = ValueRef.temporary("integer_extended")
                        emits = (register_op(extend, word, _INPUT),)
                    emits += (
                        constant(self.constant_scale, scale, 0),
                        register_op(self.convert, _RESULT, word, scale),
                    )
                yield DescriptorRule(
                    source_op=op,
                    descriptor=self.convert,
                    guards=(
                        Guard.value_type("input", Scalar(f"i{bits}")),
                        Guard.value_type("result", Scalar("f32")),
                    ),
                    emit=emits,
                    report_key=f"exact_{sign}_i{bits}_to_binary32",
                )
