# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""SPIR-V source-to-low rules for GLSL.std.450 math instructions."""

from __future__ import annotations

from loom.dialect.scalar import math as scalar_math
from loom.dialect.vector import defs as vector
from loom.dsl import Op
from loom.target.arch.spirv.contracts.descriptor_rule import (
    IntegerRecipe,
    descriptor_feature_guards,
    emit_descriptor_op,
    logical_core_descriptor,
)
from loom.target.arch.spirv.extended_math import (
    EXTENDED_MATH_INSTRUCTIONS,
    EXTENDED_MATH_OPERATIONS,
    ExtendedMathInstruction,
)
from loom.target.arch.spirv.ordinary_vector import (
    OrdinaryVectorComponentType,
    OrdinaryVectorType,
)
from loom.target.contracts import (
    ContractCase,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    Scalar,
    TypePattern,
    ValueRef,
    Vector,
)

_SCALAR_SOURCE_OPS = {
    "sinf": scalar_math.scalar_sinf,
    "cosf": scalar_math.scalar_cosf,
    "expf": scalar_math.scalar_expf,
    "logf": scalar_math.scalar_logf,
    "exp2f": scalar_math.scalar_exp2f,
    "log2f": scalar_math.scalar_log2f,
    "sqrtf": scalar_math.scalar_sqrtf,
    "rsqrtf": scalar_math.scalar_rsqrtf,
}

_VECTOR_SOURCE_OPS = {
    "sinf": vector.vector_sinf,
    "cosf": vector.vector_cosf,
    "expf": vector.vector_expf,
    "logf": vector.vector_logf,
    "exp2f": vector.vector_exp2f,
    "log2f": vector.vector_log2f,
    "sqrtf": vector.vector_sqrtf,
    "rsqrtf": vector.vector_rsqrtf,
}


def _logarithm_domain(
    instruction: ExtendedMathInstruction,
) -> tuple[EmitDescriptorOp, ...]:
    # A positive subnormal encodes x = significand * 2^-149. Integer-to-float
    # conversion of its 23 bits is exact even in a flushing execution mode.
    lanes = (
        instruction.value_type.lane_count
        if isinstance(instruction.value_type, OrdinaryVectorType)
        else 1
    )
    recipe = IntegerRecipe(32, lanes)
    integer = recipe.integer_suffix
    floating = instruction.value_type.suffix
    boolean = "bool" if lanes == 1 else f"v{lanes}bool"
    binary, select, literal = recipe.binary, recipe.select, recipe.constant
    bits = recipe.import_float_bits(ValueRef.operand("input"), "f32", 32)
    zero, infinity, nan = literal(0), literal(0x7F800000), literal(0x7FC00000)
    positive = binary("s_greater_than", bits, zero)
    below_infinity = binary("s_less_than", bits, infinity)
    normal_exponent = binary("s_greater_than_equal", bits, literal(0x00800000))
    normal = recipe.emit(
        f"logical_and.{boolean}", {"lhs": normal_exponent, "rhs": below_infinity}
    )
    # Supply a defined positive, normal GLSL operand on every lane, including
    # lanes whose result will be replaced by a domain value.
    significand = select(positive, bits, literal(1))
    converted = recipe.emit(
        f"convert_s_to_f.{integer}.{floating}", {"input": significand}
    )
    converted_bits = recipe.import_float_bits(converted, "f32", 32)
    argument_bits = select(normal, bits, converted_bits)
    argument = recipe.emit(f"bitcast.{integer}.{floating}", {"input": argument_bits})
    logarithm = recipe.emit(
        instruction.descriptor_key.removeprefix("spirv.op_"), {"input": argument}
    )
    # 149 or round_f32(149 * ln(2)), according to the logarithm base.
    offset_bits = (
        0x43150000 if instruction.operation.source_op_key == "log2f" else 0x42CE8ED0
    )
    offset = recipe.emit(
        f"bitcast.{integer}.{floating}",
        {"input": select(normal, zero, literal(offset_bits))},
    )
    finite = recipe.emit(f"fsub.{floating}", {"lhs": logarithm, "rhs": offset})
    finite_bits = recipe.import_float_bits(finite, "f32", 32)
    magnitude = binary("bitwise_and", bits, literal(0x7FFFFFFF))
    is_zero = binary("i_equal", magnitude, zero)
    is_infinity = binary("i_equal", bits, infinity)
    domain = select(
        below_infinity,
        select(positive, finite_bits, nan),
        select(is_infinity, infinity, nan),
    )
    result = select(is_zero, literal(0xFF800000), domain)
    recipe.export_float_bits(result, "f32", 32)
    return tuple(recipe.emits)


def _extended_math_rules(
    instruction: ExtendedMathInstruction,
    source_op: Op,
    source_type: TypePattern,
) -> tuple[DescriptorRule, ...]:
    descriptor = logical_core_descriptor(instruction.descriptor_key)
    guards = (
        *(
            Guard.value_type(operand_name, source_type)
            for operand_name in instruction.operation.operand_names
        ),
        Guard.value_type("result", source_type),
        *(
            Guard.instance_flags_has_all(source_op.attrs[0].name, fastmath_flag)
            for fastmath_flag in instruction.operation.required_fastmath_flags
        ),
    )
    logarithm = instruction.operation.source_op_key in ("logf", "log2f")
    native_guards = (*guards, *descriptor_feature_guards(descriptor))
    native = DescriptorRule(
        source_op=source_op,
        descriptor=descriptor,
        guards=(*native_guards, Guard.value_positive_normal_finite("input"))
        if logarithm
        else native_guards,
        emit=(
            emit_descriptor_op(
                descriptor=descriptor,
                operands={
                    operand_name: ValueRef.operand(operand_name)
                    for operand_name in instruction.operation.operand_names
                },
                results={"dst": ValueRef.result("result")},
            ),
        ),
    )

    if not logarithm:
        return (native,)
    emit = _logarithm_domain(instruction)
    return native, DescriptorRule(
        source_op=source_op,
        descriptor=descriptor,
        report_key=f"spirv.{source_op.name}.full_domain",
        guards=(
            *guards,
            *descriptor_feature_guards(*(step.descriptor for step in emit)),
        ),
        emit=emit,
    )


def _extended_math_cases() -> tuple[ContractCase, ...]:
    cases: list[ContractCase] = []
    for instruction in EXTENDED_MATH_INSTRUCTIONS:
        operation_key = instruction.operation.source_op_key
        if instruction.operation not in EXTENDED_MATH_OPERATIONS:
            continue
        component_type = (
            instruction.value_type.component_type
            if isinstance(instruction.value_type, OrdinaryVectorType)
            else instruction.value_type
        )
        source_type = component_type.source_types[0]
        if isinstance(instruction.value_type, OrdinaryVectorComponentType):
            cases.extend(
                _extended_math_rules(
                    instruction,
                    _SCALAR_SOURCE_OPS[operation_key],
                    Scalar(source_type),
                )
            )
            cases.extend(
                _extended_math_rules(
                    instruction,
                    _VECTOR_SOURCE_OPS[operation_key],
                    Vector(source_type, lanes=1),
                )
            )
            continue
        assert isinstance(instruction.value_type, OrdinaryVectorType)
        cases.extend(
            _extended_math_rules(
                instruction,
                _VECTOR_SOURCE_OPS[operation_key],
                Vector(source_type, lanes=instruction.value_type.lane_count),
            )
        )
    return tuple(cases)


SPIRV_EXTENDED_MATH_CONTRACT_CASES = _extended_math_cases()
