# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Word arithmetic and register operations shared by the AIE core contracts."""

from collections.abc import Callable, Iterator

from loom.dialect.index import defs as index
from loom.dsl import Op
from loom.target.contracts import (
    AttrProject,
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    Scalar,
    SourceValueKind,
    TypePattern,
    ValueAliasRule,
    ValueProject,
    ValueRef,
)
from loom.target.low_descriptors import Descriptor, OperandRole

_INDEX = Scalar("index")
_OFFSET = Scalar("offset")
_I1 = Scalar("i1")
_I32_MAX = (1 << 31) - 1


def constant(descriptor: Descriptor, result: ValueRef, bits: int) -> EmitDescriptorOp:
    return EmitDescriptorOp(
        descriptor=descriptor,
        results={"dst": result},
        result_types={"dst": DescriptorResultType()},
        immediates={"i": bits},
        form=DescriptorEmitForm.CONST,
    )


def register_op(
    descriptor: Descriptor,
    result: ValueRef,
    *operands: ValueRef,
    copy_operands: tuple[str, ...] = (),
) -> EmitDescriptorOp:
    output = descriptor.operands[0].field_name
    fields = (
        o.field_name for o in descriptor.operands if o.role is OperandRole.OPERAND
    )
    return EmitDescriptorOp(
        descriptor=descriptor,
        operands=dict(zip(fields, operands, strict=True)),
        copy_operands=copy_operands,
        results={output: result},
        result_types={output: DescriptorResultType()}
        if result.kind is SourceValueKind.TEMPORARY
        else None,
        form=DescriptorEmitForm.OP,
    )


def address_constants(short: Descriptor, word: Descriptor) -> Iterator[DescriptorRule]:
    """Uses short signed moves first and preserves all 32 bits of an offset."""
    (small,) = short.immediates
    for descriptor, element, minimum, maximum in (
        (short, _INDEX, small.signed_min, small.unsigned_max),
        (short, _OFFSET, 0, small.unsigned_max),
        (word, _INDEX, -1 - _I32_MAX, _I32_MAX),
        (word, _OFFSET, 0, (1 << 32) - 1),
    ):
        bits = (
            ValueProject.exact_i64_i32_word("result", word_index=0)
            if maximum > _I32_MAX
            else AttrProject.direct("value")
        )
        yield DescriptorRule(
            source_op=index.index_constant,
            descriptor=descriptor,
            guards=(
                Guard.attr_kind("value", "i64"),
                Guard.value_type("result", element),
                Guard.i64_range("value", minimum, maximum),
            ),
            emit=(
                EmitDescriptorOp(
                    descriptor=descriptor,
                    results={"dst": ValueRef.result("result")},
                    immediates={"i": bits},
                    form=DescriptorEmitForm.CONST,
                ),
            ),
        )


def address_alias(source: TypePattern, target: TypePattern) -> ValueAliasRule:
    guards = (Guard.value_type("input", source), Guard.value_type("result", target))
    if source == _INDEX and target == _OFFSET:
        guards += (Guard.value_i64_range("input", 0, _I32_MAX),)
    return ValueAliasRule(
        source_op=index.index_cast,
        source=ValueRef.operand("input"),
        result=ValueRef.result("result"),
        guards=guards,
    )


def address_low_bit(
    source: TypePattern, move: Descriptor, mask: Descriptor
) -> DescriptorRule:
    """Truncating a word to i1 selects bit zero."""
    one = ValueRef.temporary("low_bit_mask")
    return DescriptorRule(
        source_op=index.index_cast,
        descriptor=mask,
        guards=(Guard.value_type("input", source), Guard.value_type("result", _I1)),
        emit=(
            constant(move, one, 1),
            register_op(
                mask, ValueRef.result("result"), ValueRef.operand("input"), one
            ),
        ),
    )


def binary(
    source_op: Op, element: TypePattern, descriptor: Descriptor
) -> DescriptorRule:
    return DescriptorRule(
        source_op=source_op,
        descriptor=descriptor,
        guards=tuple(
            Guard.value_type(field, element) for field in ("lhs", "rhs", "result")
        ),
        emit=(
            register_op(
                descriptor,
                ValueRef.result("result"),
                ValueRef.operand("lhs"),
                ValueRef.operand("rhs"),
            ),
        ),
    )


def address_arithmetic(
    add: Descriptor, subtract: Descriptor, multiply: Descriptor
) -> Iterator[DescriptorRule]:
    for op, descriptor in ((index.index_add, add), (index.index_sub, subtract)):
        for element in (_INDEX, _OFFSET):
            yield binary(op, element, descriptor)
    yield binary(index.index_mul, _INDEX, multiply)
    yield DescriptorRule(
        source_op=index.index_scale,
        descriptor=multiply,
        guards=(
            Guard.value_type("index", _INDEX),
            Guard.value_type("stride", _OFFSET),
            Guard.value_type("result", _OFFSET),
            Guard.value_unsigned_bit_count("result", 32),
        ),
        emit=(
            register_op(
                multiply,
                ValueRef.result("result"),
                ValueRef.operand("index"),
                ValueRef.operand("stride"),
            ),
        ),
    )


def multiply_add(
    source_op: Op, element: TypePattern, descriptor: Descriptor
) -> DescriptorRule:
    return DescriptorRule(
        source_op=source_op,
        descriptor=descriptor,
        guards=tuple(
            Guard.value_type(field, element) for field in ("a", "b", "c", "result")
        ),
        emit=(
            register_op(
                descriptor,
                ValueRef.result("result"),
                *(ValueRef.operand(field) for field in ("c", "a", "b")),
                copy_operands=("a0",),
            ),
        ),
    )


def word_comparisons(
    source_op: Op,
    elements: tuple[TypePattern, ...],
    select: Callable[[str], Descriptor],
) -> Iterator[DescriptorRule]:
    """Tests a known zero directly and reverses operands for LE and GT."""

    def compare(element, predicate, native, fields, zero=None):
        descriptor = select(native)
        guards = (
            Guard.enum_attr_equals("predicate", predicate),
            Guard.value_type("lhs", element),
            Guard.value_type("rhs", element),
            Guard.value_type("result", _I1),
        )
        if zero:
            guards += (Guard.value_exact_i64(zero), Guard.value_i64_range(zero, 0, 0))
        return DescriptorRule(
            source_op=source_op,
            descriptor=descriptor,
            guards=guards,
            emit=(
                register_op(
                    descriptor,
                    ValueRef.result("result"),
                    *(ValueRef.operand(f) for f in fields),
                ),
            ),
        )

    for element in elements:
        for predicate in ("eq", "ne"):
            for value, zero in (("lhs", "rhs"), ("rhs", "lhs")):
                yield compare(element, predicate, predicate + "z", (value,), zero)
    for element in elements:
        for predicate in ("eq", "ne"):
            yield compare(element, predicate, predicate, ("lhs", "rhs"))
        for sign in ("s", "u"):
            for predicate, native, swap in (
                ("lt", "lt", False),
                ("le", "ge", True),
                ("gt", "lt", True),
                ("ge", "ge", False),
            ):
                fields = ("rhs", "lhs") if swap else ("lhs", "rhs")
                yield compare(element, sign + predicate, sign + native, fields)
