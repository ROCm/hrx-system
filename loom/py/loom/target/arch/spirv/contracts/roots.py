# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Round a Vulkan root estimate using its exact integer residual.

GLSL InverseSqrt has a two-ULP binary32 bound. Feeding it only normal values
in [1, 4) makes the seed independent of denormal handling. A word per lane
suffices to round both sqrt(x) and the reciprocal of that rounded root, even
when the exact product of their significands occupies two words.
"""

from loom.dialect.scalar import math as scalar_math
from loom.dialect.vector import defs as vector
from loom.target.arch.spirv.contracts.descriptor_rule import (
    IntegerRecipe,
    descriptor_feature_guards,
)
from loom.target.arch.spirv.contracts.integer_bits import leading_zeros
from loom.target.contracts import (
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    Scalar,
    ValueRef,
    Vector,
)
from loom.target.emit.float_narrowing import F32_FORMAT, F64_FORMAT, BinaryFloatFormat


def _root_emits(
    fmt: BinaryFloatFormat, lanes: int, *, reciprocal: bool, positive_normal: bool
) -> tuple[EmitDescriptorOp, ...]:
    recipe = IntegerRecipe(fmt.bit_width, lanes)
    binary, constant, select = recipe.binary, recipe.constant, recipe.select
    shift_left, shift_right = "shift_left_logical", "shift_right_logical"
    word = recipe.integer_suffix
    prefix = "" if lanes == 1 else f"v{lanes}"
    i32, f32 = prefix + "i32", prefix + "f32"

    def cast(op: str, src: str, dst: str, value: ValueRef) -> ValueRef:
        if src == dst:
            return value
        return recipe.emit(f"{op}.{src}.{dst}", {"input": value})

    def mulf(left: ValueRef, right: ValueRef) -> ValueRef:
        return recipe.emit(f"fmul.{f32}", {"lhs": left, "rhs": right})

    def scale(value: ValueRef, exponent: int) -> ValueRef:
        encoding = recipe.constant((127 + exponent) << 23, bit_width=32)
        return mulf(value, cast("bitcast", i32, f32, encoding))

    fraction_bits = fmt.mantissa_bits
    zero, one, unit = constant(0), constant(1), constant(1 << fraction_bits)
    sign = 1 << (fmt.bit_width - 1)
    infinity = ((1 << fmt.exponent_bits) - 1) << fraction_bits
    bits = recipe.import_float_bits(
        ValueRef.operand("input"), f"f{fmt.bit_width}", fmt.bit_width
    )
    magnitude = (
        bits if positive_normal else binary("bitwise_and", bits, constant(sign - 1))
    )
    fraction = binary("bitwise_and", magnitude, constant((1 << fraction_bits) - 1))
    field = binary(shift_right, magnitude, constant(fraction_bits))
    if not positive_normal:
        subnormal = binary("i_equal", field, zero)
        shift = binary(
            "isub",
            leading_zeros(recipe, fraction),
            constant(fmt.bit_width - fraction_bits - 1),
        )
        fraction = select(subnormal, binary(shift_left, fraction, shift), fraction)
        field = select(subnormal, binary("isub", one, shift), field)
    significand = binary("bitwise_or", unit, fraction)
    exponent = binary("isub", field, constant(fmt.exponent_bias))
    odd = binary("bitwise_and", exponent, one)
    radicand = binary(shift_left, significand, odd)
    # The leading one of the significand supplies one exponent unit when
    # added to the binary32 encoding. Keep the full radicand for rounding.
    top = (
        significand
        if fmt.bit_width == 32
        else binary(shift_right, significand, constant(fraction_bits - 23))
    )
    seed_bits = binary(
        "iadd",
        top,
        binary(shift_left, binary("iadd", constant(126), odd), constant(23)),
    )
    normalized = cast("bitcast", i32, f32, cast("s_convert", word, i32, seed_bits))
    inverse = recipe.emit(f"ext_inst.glsl_std_450.rsqrtf.{f32}", {"input": normalized})
    # With seed relative error below 2^-20, the first square residual fits
    # in 30 bits at precision 23 and 62 bits at precision 39. The first
    # correction leaves less than four integer units of error. Lifting by
    # seven then six bits keeps each subsequent residual in a signed word.
    stages = (23,) if fmt.bit_width == 32 else (39, 46, 52)

    def refine(rounded_root: ValueRef | None = None) -> ValueRef:
        # For a square root, R = (radicand << (2m - fraction_bits)) - z*z.
        # For the reciprocal, divide 2^(2m+1) by the rounded square root at
        # precision m. The numerator's low word is zero. Both residuals fit
        # a signed word, so subtraction recovers the exact signed difference.
        is_reciprocal = rounded_root is not None
        estimate = inverse if is_reciprocal else mulf(normalized, inverse)
        initial_scale = stages[0] + 1 if is_reciprocal else stages[0]
        z = cast("convert_f_to_s", f32, word, scale(estimate, initial_scale))
        for index, precision in enumerate(stages):
            if index:
                z = binary(shift_left, z, constant(precision - stages[index - 1]))
            if rounded_root is None:
                numerator = binary(
                    shift_left, radicand, constant(2 * precision - fraction_bits)
                )
                denominator = z
            else:
                numerator = zero
                denominator = (
                    rounded_root
                    if precision == fraction_bits
                    else binary(
                        shift_right, rounded_root, constant(fraction_bits - precision)
                    )
                )
            residual = binary("isub", numerator, binary("imul", denominator, z))
            weight = scale(inverse, -precision if is_reciprocal else -precision - 1)
            correction = mulf(cast("convert_s_to_f", word, f32, residual), weight)
            z = binary("iadd", z, cast("convert_f_to_s", f32, word, correction))
        # The final estimate is within one correction of the rounded answer.
        # (z +/- 1/2)^2 has a quarter bit, so the square comparisons cannot
        # tie. A reciprocal midpoint would require an odd factor of 2^(2m+1).
        if rounded_root is None:
            residual = binary("isub", numerator, binary("imul", z, z))
            midpoint = z
            low_test = "s_less_than_equal"
        else:
            residual = binary("isub", zero, binary("imul", rounded_root, z))
            residual = binary("iadd", residual, residual)
            midpoint = rounded_root
            low_test = "s_less_than"
        below = binary(low_test, residual, binary("isub", zero, midpoint))
        above = binary("s_greater_than", residual, midpoint)
        adjustment = select(above, one, select(below, constant(-1), zero))
        return binary("iadd", z, adjustment)

    root = refine()
    half_exponent = binary("shift_right_arithmetic", exponent, one)
    if reciprocal:
        significand = refine(root)
        exponent_field = binary("isub", constant(fmt.exponent_bias - 2), half_exponent)
    else:
        significand = root
        exponent_field = binary("iadd", constant(fmt.exponent_bias - 1), half_exponent)
    finite = binary(
        "iadd", significand, binary(shift_left, exponent_field, constant(fraction_bits))
    )
    result = finite
    if not positive_normal:
        # The zero case takes priority to preserve the negative sign.
        negative = binary("s_less_than", bits, zero)
        above_infinity = binary("s_greater_than", bits, constant(infinity))
        invalid = recipe.emit(
            f"logical_or.{prefix}bool", {"lhs": negative, "rhs": above_infinity}
        )
        result = select(
            invalid, constant(infinity | (1 << (fraction_bits - 1))), finite
        )
        result = select(
            binary("i_equal", bits, constant(infinity)),
            zero if reciprocal else bits,
            result,
        )
        result = select(
            binary("i_equal", magnitude, zero),
            binary("bitwise_or", bits, constant(infinity)) if reciprocal else bits,
            result,
        )
    recipe.export_float_bits(result, f"f{fmt.bit_width}", fmt.bit_width)
    return tuple(recipe.emits)


def root_rules() -> tuple[DescriptorRule, ...]:
    rules = []
    for fmt in (F32_FORMAT, F64_FORMAT):
        element = f"f{fmt.bit_width}"
        for reciprocal, scalar_op, vector_op in (
            (False, scalar_math.scalar_sqrtf, vector.vector_sqrtf),
            (True, scalar_math.scalar_rsqrtf, vector.vector_rsqrtf),
        ):
            for lanes in (1, 2, 3, 4):
                shapes = [(vector_op, Vector(element, lanes=lanes))]
                if lanes == 1:
                    shapes.append((scalar_op, Scalar(element)))
                for positive_normal in (True, False):
                    emit = _root_emits(
                        fmt,
                        lanes,
                        reciprocal=reciprocal,
                        positive_normal=positive_normal,
                    )
                    facts = (
                        (Guard.value_positive_normal_finite("input"),)
                        if positive_normal
                        else ()
                    )
                    features = descriptor_feature_guards(
                        *(step.descriptor for step in emit)
                    )
                    rules.extend(
                        DescriptorRule(
                            source_op=op,
                            descriptor=emit[-1].descriptor,
                            report_key=f"spirv.{op.name}.rounded",
                            guards=(
                                Guard.value_type("input", shape),
                                Guard.value_type("result", shape),
                                *facts,
                                *features,
                            ),
                            emit=emit,
                        )
                        for op, shape in shapes
                    )
    return tuple(rules)
