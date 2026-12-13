# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License, Version 2.0, with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""64-bit scalar payloads carried in two consecutive AIE word registers."""

from collections.abc import Callable, Iterator

from loom.dialect.scalar import bitwise, comparison, conversion
from loom.dialect.scf import defs as scf
from loom.target.arch.amd.xdna.aie.arithmetic import constant, register_op
from loom.target.contracts import (
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterSlice,
    Guard,
    Scalar,
    SourceValueKind,
    ValueProject,
    ValueRef,
)
from loom.target.low_descriptors import Descriptor

_I64 = Scalar("i64")
_RESULT = ValueRef.result("result")


def split(
    source: ValueRef, prefix: str
) -> tuple[tuple[EmitRegisterSlice, EmitRegisterSlice], ValueRef, ValueRef]:
    """Expose the word aliases of a pair in increasing significance."""
    low = ValueRef.temporary(f"{prefix}_low")
    high = ValueRef.temporary(f"{prefix}_high")
    return (
        (
            EmitRegisterSlice(source, low, unit_count=1),
            EmitRegisterSlice(source, high, unit_offset=1, unit_count=1),
        ),
        low,
        high,
    )


def _join(low: ValueRef, high: ValueRef, result: ValueRef) -> EmitRegisterConcat:
    return EmitRegisterConcat(
        sources=(low, high),
        result=result,
        unit_count=2 if result.kind is SourceValueKind.TEMPORARY else None,
    )


def literal(
    move: Descriptor, element: str, result: ValueRef
) -> tuple[EmitDescriptorOp, EmitDescriptorOp, EmitRegisterConcat]:
    """Materialize the two words of a scalar constant or vector splat."""
    project = {
        "i64": ValueProject.exact_i64_i32_word,
        "f64": ValueProject.float_as_f64_i32_word,
    }[element]
    low, high = ValueRef.temporary("constant_low"), ValueRef.temporary("constant_high")
    return (
        constant(move, low, project("result", word_index=0)),
        constant(move, high, project("result", word_index=1)),
        _join(low, high, result),
    )


def select_words(
    select: Descriptor,
    words: int,
    result: ValueRef,
    on_true: ValueRef,
    on_false: ValueRef,
    condition: ValueRef,
) -> tuple[EmitDescriptorOp | EmitRegisterSlice | EmitRegisterConcat, ...]:
    """Select a scalar or both words of a pair with the same predicate."""

    def select_word(dst, lhs, rhs):
        return register_op(
            select,
            dst,
            lhs,
            rhs,
            condition,
            copy_operands=(select.operands[-1].field_name,),
        )

    if words == 1:
        return (select_word(result, on_true, on_false),)
    prefix = result.field
    left, left_low, left_high = split(on_true, f"{prefix}_true")
    right, right_low, right_high = split(on_false, f"{prefix}_false")
    low, high = (
        ValueRef.temporary(f"{prefix}_low"),
        ValueRef.temporary(f"{prefix}_high"),
    )
    return (
        *left,
        *right,
        select_word(low, left_low, right_low),
        select_word(high, left_high, right_high),
        _join(low, high, result),
    )


def rules(
    *,
    move: Descriptor,
    bit_and: Descriptor,
    bit_or: Descriptor,
    bit_xor: Descriptor,
    compare: Callable[[str], Descriptor],
    select: Descriptor,
) -> Iterator[DescriptorRule]:
    for kind, guard in (
        ("i64", Guard.value_exact_i64),
        ("f64", Guard.value_exact_float),
    ):
        yield DescriptorRule(
            source_op=conversion.scalar_constant,
            descriptor=move,
            guards=(Guard.value_type("result", Scalar(kind)), guard("result")),
            emit=literal(move, kind, _RESULT),
        )

    yield DescriptorRule(
        source_op=scf.scf_select,
        descriptor=select,
        guards=(Guard.value_type("true_value", Scalar(("i64", "f64"))),),
        emit=select_words(
            select,
            2,
            _RESULT,
            ValueRef.operand("true_value"),
            ValueRef.operand("false_value"),
            ValueRef.operand("condition"),
        ),
    )

    left, left_low, left_high = split(ValueRef.operand("lhs"), "lhs")
    right, right_low, right_high = split(ValueRef.operand("rhs"), "rhs")
    low, high = ValueRef.temporary("low"), ValueRef.temporary("high")
    for source, descriptor in (
        (bitwise.scalar_andi, bit_and),
        (bitwise.scalar_ori, bit_or),
        (bitwise.scalar_xori, bit_xor),
    ):
        yield DescriptorRule(
            source_op=source,
            descriptor=descriptor,
            guards=(Guard.value_type("result", _I64),),
            emit=(
                *left,
                *right,
                register_op(descriptor, low, left_low, right_low),
                register_op(descriptor, high, left_high, right_high),
                _join(low, high, _RESULT),
            ),
        )

    def predicate(name, emit):
        return DescriptorRule(
            source_op=comparison.scalar_cmpi,
            descriptor=emit[-1].descriptor,
            guards=(
                Guard.enum_attr_equals("predicate", name),
                Guard.value_type("lhs", _I64),
            ),
            emit=(*left, *right, *emit),
        )

    for relation, combine in (("eq", bit_and), ("ne", bit_or)):
        test = compare(relation)
        yield predicate(
            relation,
            (
                register_op(test, low, left_low, right_low),
                register_op(test, high, left_high, right_high),
                register_op(combine, _RESULT, low, high),
            ),
        )

    # Compare the words in parallel. High words decide strictly with the
    # requested signedness. On a tie, use the unsigned low word relation.
    # Keep the equality operands in source order so all eight orders share it.
    tied = ValueRef.temporary("tied")
    for order in ("s", "u"):
        for relation in ("lt", "le", "gt", "ge"):
            highs = (left_high, right_high)
            lows = (left_low, right_low)
            if relation in ("gt", "ge"):
                highs, lows = highs[::-1], lows[::-1]
            low_order = "ult"
            if relation in ("le", "ge"):
                low_order, lows = "uge", lows[::-1]
            yield predicate(
                order + relation,
                (
                    register_op(compare(order + "lt"), high, *highs),
                    register_op(compare(low_order), low, *lows),
                    register_op(compare("eq"), tied, left_high, right_high),
                    *select_words(select, 1, _RESULT, low, high, tied),
                ),
            )
