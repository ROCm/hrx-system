# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Packed integer dots with wrapping source accumulation."""

from loom.dialect.vector import defs as vector
from loom.target.arch.spirv.contracts.descriptor_rule import (
    IntegerRecipe,
    descriptor_feature_guards,
    logical_core_descriptor,
)
from loom.target.contracts import DescriptorRule, Guard, ValueRef, Vector
from loom.target.emit.integer_dot import (
    dot_accumulator_rules,
    integer_dot_cases,
    nibble_dot_inputs,
)
from loom.target.low_descriptors import Descriptor


def integer_dot_rules() -> tuple[DescriptorRule, ...]:
    rules = []
    for bits, _, kind, lhs_signed, rhs_signed in integer_dot_cases():
        if bits == 8:
            rules.append(_word_dot_rule(kind, lhs_signed, rhs_signed))
        for packed in (True, False):
            if bits == 4:
                rules.append(
                    _nibble_dot_rule(kind, lhs_signed, rhs_signed, packed=packed)
                )
            else:
                rules.append(
                    _byte_dot_rule(kind, lhs_signed, rhs_signed, packed=packed)
                )
    return tuple(case for rule in rules for case in dot_accumulator_rules(rule))


def _word_dot_rule(kind: str, lhs_signed: bool, rhs_signed: bool) -> DescriptorRule:
    recipe = IntegerRecipe(32, 1)
    lhs = recipe.emit("bitcast.v4i8.i32", {"input": ValueRef.operand("lhs")})
    rhs = recipe.emit("bitcast.v4i8.i32", {"input": ValueRef.operand("rhs")})

    def field(word: ValueRef, signed: bool, offset: int) -> ValueRef:
        mode = "s" if signed else "u"
        return recipe.emit(
            f"bit_field_{mode}_extract.i32",
            {
                "base": word,
                "offset": recipe.constant(offset),
                "count": recipe.constant(8),
            },
        )

    products = [
        recipe.binary(
            "imul", field(lhs, lhs_signed, offset), field(rhs, rhs_signed, offset)
        )
        for offset in range(0, 32, 8)
    ]
    dot = recipe.binary(
        "iadd",
        recipe.binary("iadd", products[0], products[1]),
        recipe.binary("iadd", products[2], products[3]),
    )
    return _finish_dot_rule(
        recipe, kind, 8, dot, logical_core_descriptor("spirv.op_imul.i32"), 0
    )


def _byte_dot_rule(
    kind: str, lhs_signed: bool, rhs_signed: bool, *, packed: bool
) -> DescriptorRule:
    recipe = IntegerRecipe(32, 1)
    lhs, rhs = ValueRef.operand("lhs"), ValueRef.operand("rhs")
    if lhs_signed != rhs_signed:
        operation = "su_dot"
        if not lhs_signed:
            lhs, rhs = rhs, lhs
    else:
        operation = "s_dot" if lhs_signed else "u_dot"
    if packed:
        # The opcode owns byte signedness; both packed operands are i32.
        lhs = recipe.emit("bitcast.v4i8.i32", {"input": lhs})
        rhs = recipe.emit("bitcast.v4i8.i32", {"input": rhs})
    else:
        if operation == "u_dot":
            lhs = recipe.emit("bitcast.v4i8.v4u8", {"input": lhs})
        if operation != "s_dot":
            rhs = recipe.emit("bitcast.v4i8.v4u8", {"input": rhs})
    suffix = "packed4x8" if packed else "v4i8"
    descriptor = logical_core_descriptor(f"spirv.op_{operation}.{suffix}")
    dot = recipe.emit(f"{operation}.{suffix}", {"lhs": lhs, "rhs": rhs})
    if operation == "u_dot":
        dot = recipe.emit("bitcast.u32.i32", {"input": dot})

    return _finish_dot_rule(recipe, kind, 8, dot, descriptor, int(packed) + 1)


def _nibble_dot_rule(
    kind: str, lhs_signed: bool, rhs_signed: bool, *, packed: bool
) -> DescriptorRule:
    recipe = IntegerRecipe(32, 1)

    def mask(name: str, value: ValueRef, byte: int) -> ValueRef:
        return recipe.binary("bitwise_and", value, recipe.constant(byte * 0x01010101))

    def shift(name: str, value: ValueRef, count: int) -> ValueRef:
        op = "shift_left_logical" if count > 0 else "shift_right_logical"
        return recipe.binary(op, value, recipe.constant(abs(count)))

    lhs, rhs, scale = nibble_dot_inputs(lhs_signed, rhs_signed, mask=mask, shift=shift)
    # The scaled values of signed nibbles and unscaled 0..15 both fit i8.
    # Packed4x8 works on word inputs even when the target has no Int8.
    key = "s_dot.packed4x8" if packed else "s_dot.v4i8"
    descriptor = logical_core_descriptor(f"spirv.op_{key}")

    def product(x: ValueRef, y: ValueRef) -> ValueRef:
        if not packed:
            x = recipe.emit("bitcast.i32.v4i8", {"input": x})
            y = recipe.emit("bitcast.i32.v4i8", {"input": y})
        return recipe.emit(key, {"lhs": x, "rhs": y})

    dot = recipe.binary("iadd", product(lhs[0], rhs[0]), product(lhs[1], rhs[1]))
    if scale:
        dot = recipe.binary("shift_right_arithmetic", dot, recipe.constant(scale))
    return _finish_dot_rule(recipe, kind, 4, dot, descriptor, int(packed) + 1)


def _finish_dot_rule(
    recipe: IntegerRecipe,
    kind: str,
    bits: int,
    dot: ValueRef,
    descriptor: Descriptor,
    priority: int,
) -> DescriptorRule:
    # AccSat instructions saturate the accumulator addition. The source
    # operation wraps, so retain the ordinary dot-plus-IAdd pattern.
    recipe.emit(
        "iadd.i32",
        {"lhs": dot, "rhs": ValueRef.operand("acc")},
        result=ValueRef.result("result"),
    )
    return DescriptorRule(
        source_op=vector.vector_dot4i if bits == 8 else vector.vector_dot8i4,
        descriptor=descriptor,
        guards=(
            Guard.enum_attr_equals("kind", kind),
            Guard.value_type("result", Vector("i32", lanes=1)),
            *descriptor_feature_guards(*(emit.descriptor for emit in recipe.emits)),
        ),
        emit=tuple(recipe.emits),
        priority=priority,
    )
