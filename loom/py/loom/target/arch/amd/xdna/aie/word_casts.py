# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Integer and address conversions within one XDNA scalar register."""

from collections.abc import Iterator
from dataclasses import dataclass

from loom.dialect.index import defs as index
from loom.dialect.scalar import conversion
from loom.dsl import Op
from loom.target.arch.amd.xdna.aie.arithmetic import constant, register_op
from loom.target.contracts import (
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    Scalar,
    ValueAliasRule,
    ValueRef,
)
from loom.target.low_descriptors import Descriptor

_I1, _I8, _I16, _I32 = (Scalar(t) for t in ("i1", "i8", "i16", "i32"))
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

    def scalar_rules(self) -> Iterator[DescriptorRule | ValueAliasRule]:
        # Scalar bitcast verifies equal payload widths. Each of these types
        # occupies the low bits of the same scalar register.
        word = Scalar(("i8", "f8E4M3", "f8E5M2", "i16", "f16", "bf16", "i32", "f32"))
        yield _alias(conversion.scalar_bitcast, word, word)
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
