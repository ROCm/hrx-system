# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Exact ordinary floating-width conversions through SPIR-V integer carriers."""

from dataclasses import dataclass

from loom.dialect.scalar import conversion
from loom.dialect.vector import defs as vector
from loom.target.arch.spirv.contracts.descriptor_rule import (
    IntegerRecipe,
    descriptor_feature_guards,
    emit_descriptor_op,
    float_narrowing_descriptors,
    logical_core_descriptor,
)
from loom.target.contracts import (
    DescriptorResultType,
    DescriptorRule,
    Guard,
    Scalar,
    ValueRef,
    Vector,
)
from loom.target.emit.float_narrowing import (
    F16_FORMAT,
    F32_FORMAT,
    F32_NARROW_FORMAT,
    F64_FORMAT,
    BinaryFloatFormat,
    NarrowFloatFormat,
    NarrowFloatSubnormalRounding,
    build_float_to_narrow_float_emits,
)


@dataclass(frozen=True, slots=True)
class _FloatWidthNarrowing:
    source_type: str
    source_name: str
    source_format: BinaryFloatFormat
    integer_suffix: str
    result_type: str
    result_name: str
    result_format: NarrowFloatFormat
    packed_result_suffix: str


_FLOAT_WIDTH_NARROWINGS = (
    _FloatWidthNarrowing(
        source_type="f64",
        source_name="binary64",
        source_format=F64_FORMAT,
        integer_suffix="i64",
        result_type="f32",
        result_name="binary32",
        result_format=F32_NARROW_FORMAT,
        packed_result_suffix="v2f32",
    ),
    _FloatWidthNarrowing(
        source_type="f64",
        source_name="binary64",
        source_format=F64_FORMAT,
        integer_suffix="i64",
        result_type="f16",
        result_name="binary16",
        result_format=F16_FORMAT,
        packed_result_suffix="v4f16",
    ),
    _FloatWidthNarrowing(
        source_type="f32",
        source_name="binary32",
        source_format=F32_FORMAT,
        integer_suffix="i32",
        result_type="f16",
        result_name="binary16",
        result_format=F16_FORMAT,
        packed_result_suffix="v2f16",
    ),
)


def _float_width_narrow_rule(
    row: _FloatWidthNarrowing, *, word_result: bool
) -> DescriptorRule:
    descriptors = float_narrowing_descriptors(row.integer_suffix, row.source_type)
    result = ValueRef.result("result")
    carrier = (
        result
        if word_result and row.integer_suffix == "i32"
        else ValueRef.temporary("carrier")
    )
    emits = list(
        build_float_to_narrow_float_emits(
            descriptors,
            row.source_format,
            row.result_format,
            ValueRef.operand("input"),
            carrier,
            subnormal_rounding=NarrowFloatSubnormalRounding.INTEGER,
        )
    )
    if word_result:
        if carrier != result:
            emits.append(
                emit_descriptor_op(
                    descriptor=logical_core_descriptor("spirv.op_s_convert.i64.i32"),
                    operands={"input": carrier},
                    results={"dst": result},
                )
            )
    else:
        bitcast_descriptor = logical_core_descriptor(
            f"spirv.op_bitcast.{row.integer_suffix}.{row.packed_result_suffix}"
        )
        emits.append(
            emit_descriptor_op(
                descriptor=bitcast_descriptor,
                operands={"input": carrier},
                results={"dst": ValueRef.temporary("packed_result")},
                result_types={"dst": DescriptorResultType()},
            )
        )
        extract_descriptor = logical_core_descriptor(
            f"spirv.op_composite_extract.{row.packed_result_suffix}.{row.result_type}"
        )
        emits.append(
            emit_descriptor_op(
                descriptor=extract_descriptor,
                operands={"composite": ValueRef.temporary("packed_result")},
                results={"dst": result},
                immediates={"component_index": 0},
            )
        )
    return DescriptorRule(
        source_op=conversion.scalar_fptrunc,
        descriptor=emits[-1].descriptor,
        guards=(
            Guard.value_type("input", Scalar(row.source_type)),
            Guard.value_type("result", Scalar(row.result_type)),
            *descriptor_feature_guards(*(step.descriptor for step in emits)),
        ),
        emit=tuple(emits),
        report_key=f"exact_{row.source_name}_to_{row.result_name}",
    )


def float_width_narrow_rules() -> tuple[DescriptorRule, ...]:
    """Returns exact fallback rules for the native floating-width matrix."""
    return tuple(
        _float_width_narrow_rule(row, word_result=word)
        for row in _FLOAT_WIDTH_NARROWINGS
        for word in ((False, True) if row.result_type == "f16" else (False,))
    )


def _float_width_widen_rule(
    row: _FloatWidthNarrowing, source_lanes: int, *, word_input: bool
) -> DescriptorRule:
    # Reversing the narrowing matrix enumerates all native IEEE widening
    # pairs. Arithmetic stays in 32-bit scalar or ordinary-vector carriers.
    source = row.result_format
    destination = row.source_format
    recipe = IntegerRecipe(32, max(source_lanes, 1))
    single_word = destination.bit_width == recipe.integer_width
    input_ref = ValueRef.operand("input")
    bits = (
        input_ref
        if word_input
        else recipe.import_float_bits(input_ref, row.result_type, source.bit_width)
    )
    constant, binary = recipe.constant, recipe.binary
    magnitude = binary("bitwise_and", bits, constant((1 << (source.bit_width - 1)) - 1))
    # A native half is duplicated in both halves of its carrier. A single-word
    # result can copy its sign in place. Storage-only inputs use the low bits.
    sign_width = 32 if single_word and not word_input else source.bit_width
    sign = binary("bitwise_and", bits, constant(1 << (sign_width - 1)))
    if sign_width != 32:
        sign = binary("shift_left_logical", sign, constant(32 - sign_width))
    subnormal = binary("s_less_than", magnitude, constant(1 << source.mantissa_bits))
    special = binary(
        "s_greater_than_equal",
        magnitude,
        constant(((1 << source.exponent_bits) - 1) << source.mantissa_bits),
    )
    if not single_word:
        zero = binary("i_equal", magnitude, constant(0))
    high_fraction_bits = destination.mantissa_bits - (destination.bit_width - 32)
    bias = recipe.select(
        special,
        constant(
            ((1 << destination.exponent_bits) - (1 << source.exponent_bits))
            << high_fraction_bits
        ),
        constant(
            (destination.exponent_bias - source.exponent_bias) << high_fraction_bits
        ),
    )
    shift = high_fraction_bits - source.mantissa_bits
    normal = binary(
        "iadd",
        binary(
            "shift_left_logical" if shift >= 0 else "shift_right_logical",
            magnitude,
            constant(abs(shift)),
        ),
        bias,
    )

    # Every subnormal has at most 23 significant bits. Its significand
    # converts exactly to an ordinary F32 regardless of rounding mode.
    integer = recipe.integer_suffix
    floating = "f32" if recipe.lanes == 1 else f"v{recipe.lanes}f32"
    significand = recipe.emit(
        f"convert_s_to_f.{integer}.{floating}", {"input": magnitude}
    )
    source_unit_exponent = 1 - source.exponent_bias - source.mantissa_bits
    if single_word:
        # Scaling by a half subnormal unit (2^-24) gives an exact F32
        # normal or zero, even in inactive lanes. Only the floating result
        # needs its sign cleared. Masking after selection can keep the
        # entire input word live for a final bitfield insert.
        unit = constant(
            (destination.exponent_bias + source_unit_exponent) << high_fraction_bits
        )
        scale = recipe.emit(f"bitcast.{integer}.{floating}", {"input": unit})
        scaled = recipe.emit(f"fmul.{floating}", {"lhs": significand, "rhs": scale})
        encoded = recipe.import_float_bits(scaled, "f32", 32)
        subnormal_bits = binary("bitwise_and", encoded, constant(0x7FFFFFFF))
        positive = recipe.select(subnormal, subnormal_bits, normal)
        recipe.export_float_bits(binary("bitwise_or", positive, sign), "f32", 32)
    else:
        # F32's least subnormal is not an ordinary F32 scale factor. Adjust
        # the F64 exponent as an integer and handle zero explicitly.
        normalized_bits = recipe.import_float_bits(significand, "f32", 32)
        normalized_high = binary("shift_right_logical", normalized_bits, constant(3))
        adjustment = (
            destination.exponent_bias - F32_FORMAT.exponent_bias + source_unit_exponent
        )
        subnormal_high = binary(
            "iadd", normalized_high, constant(adjustment << high_fraction_bits)
        )
        high = recipe.select(subnormal, subnormal_high, normal)
        high = binary("bitwise_or", recipe.select(zero, constant(0), high), sign)
        low = constant(0)
        if source.bit_width == 32:
            low = binary(
                "shift_left_logical",
                recipe.select(subnormal, normalized_bits, magnitude),
                constant(29),
            )
        # Pair words directly so the IEEE expansion needs no Int64.
        recipe.join_lane_bits("i32", low, high, "f64", result=ValueRef.result("result"))
    input_pattern = (
        Scalar(row.result_type)
        if source_lanes == 0
        else Vector(row.result_type, lanes=source_lanes)
    )
    result_pattern = (
        Scalar(row.source_type)
        if source_lanes == 0
        else Vector(row.source_type, lanes=source_lanes)
    )
    return recipe.rule(
        conversion.scalar_extf if source_lanes == 0 else vector.vector_extf,
        Guard.value_type("input", input_pattern),
        Guard.value_type("result", result_pattern),
        report_key=f"exact_{row.result_name}_to_{row.source_name}",
    )


def float_width_widen_rules() -> tuple[DescriptorRule, ...]:
    """Returns portable widening for scalar and native ordinary-vector shapes."""
    return tuple(
        _float_width_widen_rule(row, source_lanes, word_input=word)
        for row in _FLOAT_WIDTH_NARROWINGS
        for word in ((False, True) if row.result_type == "f16" else (False,))
        for source_lanes in (0, 1, 2, 3, 4)
    )
