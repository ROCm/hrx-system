# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Exact floating-point conversions through scalar and native-vector words."""

from loom.dialect.scalar import conversion
from loom.dialect.vector import defs as vector
from loom.target.arch.spirv.contracts.descriptor_rule import (
    IntegerRecipe,
    logical_core_descriptor,
)
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorRule,
    Guard,
    Scalar,
    ValueRef,
    Vector,
)
from loom.target.emit.float_narrowing import (
    BF16_FORMAT,
    BF16_SOURCE_FORMAT,
    F8E4M3_FORMAT,
    F8E5M2_FORMAT,
    F16_FORMAT,
    F16_SOURCE_FORMAT,
    F32_FORMAT,
    F32_NARROW_FORMAT,
    F64_FORMAT,
    BinaryFloatFormat,
    FloatNarrowing,
    IntegerNarrowingDescriptors,
    SignificandRoundingDescriptors,
    build_integer_bits_to_narrow_float_emits,
)

_SOURCES = {
    "f64": F64_FORMAT,
    "f32": F32_FORMAT,
    "f16": F16_SOURCE_FORMAT,
    "bf16": BF16_SOURCE_FORMAT,
}
_DESTINATIONS = {
    "f32": F32_NARROW_FORMAT,
    "f16": F16_FORMAT,
    "bf16": BF16_FORMAT,
    "f8E4M3": F8E4M3_FORMAT,
    "f8E5M2": F8E5M2_FORMAT,
}
_NAMES = {
    "f64": "binary64",
    "f32": "binary32",
    "f16": "binary16",
    "bf16": "bfloat16",
    "f8E4M3": "f8e4m3",
    "f8E5M2": "f8e5m2",
}

# Discarding the low word keeps the F64 sign, exponent and 20 fraction bits.
_F64_HIGH = BinaryFloatFormat(
    bit_width=32,
    exponent_bits=F64_FORMAT.exponent_bits,
    mantissa_bits=F64_FORMAT.mantissa_bits - 32,
    exponent_bias=F64_FORMAT.exponent_bias,
)


def _guards(source: str, result: str, lanes: int) -> tuple[Guard, ...]:
    return tuple(
        Guard.value_type(
            field, Vector(element, lanes=lanes) if lanes else Scalar(element)
        )
        for field, element in (("input", source), ("result", result))
    )


def _narrowing_descriptors(lanes: int) -> IntegerNarrowingDescriptors:
    suffix = "i32" if lanes <= 1 else f"v{lanes}i32"
    floating = "f32" if lanes <= 1 else f"v{lanes}f32"

    def op(name: str):
        return logical_core_descriptor(f"spirv.op_{name}.{suffix}")

    # All comparison operands are nonnegative. Signed comparisons avoid
    # introducing unsigned views of the register payloads.
    return IntegerNarrowingDescriptors(
        integer_bit_width=32,
        integer_constant=logical_core_descriptor("spirv.op_constant.i32"),
        integer_splat=op("composite_construct") if lanes > 1 else None,
        integer_add=op("iadd"),
        integer_subtract=op("isub"),
        integer_shift_left=op("shift_left_logical"),
        integer_shift_right_logical=op("shift_right_logical"),
        integer_bitwise_and=op("bitwise_and"),
        integer_bitwise_or=op("bitwise_or"),
        integer_less_than_nonnegative=op("s_less_than"),
        integer_greater_than_equal_nonnegative=op("s_greater_than_equal"),
        integer_greater_than_nonnegative=op("s_greater_than"),
        integer_select=op("select"),
        # RoundEven is correctly rounded regardless of float controls. Its
        # input is normal and its integral result converts to I32 exactly.
        significand=SignificandRoundingDescriptors(
            minimum=op("ext_inst.glsl_std_450.minsi"),
            maximum=op("ext_inst.glsl_std_450.maxsi"),
            round_f32_bits=(
                logical_core_descriptor(f"spirv.op_bitcast.{suffix}.{floating}"),
                logical_core_descriptor(
                    f"spirv.op_ext_inst.glsl_std_450.roundevenf.{floating}"
                ),
                op(f"convert_f_to_s.{floating}"),
            ),
        ),
    )


def _binary64_to_binary32(
    recipe: IntegerRecipe, high: ValueRef, low: ValueRef
) -> ValueRef:
    """Rounds the significand separately from whole F32 exponent increments."""
    constant, binary, select = recipe.constant, recipe.binary, recipe.select
    zero, one = constant(0), constant(1)
    # F32 needs 23 fraction bits, a guard bit and a sticky bit. The
    # high word supplies 20. Jam the last 27 bits into the fifth extra bit.
    fraction = binary("bitwise_and", high, constant(0xFFFFF))
    head = binary("shift_left_logical", fraction, constant(5))
    tail = binary("shift_right_logical", low, constant(27))
    discarded = binary("bitwise_and", low, constant((1 << 27) - 1))
    sticky = binary("ext_inst.glsl_std_450.minui", discarded, one)
    fraction = binary("bitwise_or", head, binary("bitwise_or", tail, sticky))
    significand = binary("bitwise_or", fraction, constant(1 << 25))

    magnitude = binary("bitwise_and", high, constant(0x7FFFFFFF))
    exponent = binary("shift_right_logical", magnitude, constant(20))
    first_normal = constant(1023 - 127 + 1)
    base = binary("ext_inst.glsl_std_450.minsi", exponent, first_normal)
    whole = binary("isub", exponent, base)
    # A normal input drops two bits. Each lower exponent drops one more.
    # Dropping 27 bits rounds every 26-bit significand to zero, including
    # all source subnormals, without ever shifting a word by its full width.
    distance = binary("isub", constant(1023 - 127 + 3), base)
    distance = binary("ext_inst.glsl_std_450.minsi", distance, constant(27))
    half = binary("shift_left_logical", one, binary("isub", distance, one))
    upper = binary("shift_right_logical", significand, distance)
    odd = binary("bitwise_and", upper, one)
    biased = binary("iadd", significand, binary("isub", half, one))
    rounded = binary("shift_right_logical", binary("iadd", biased, odd), distance)
    finite = binary("iadd", binary("shift_left_logical", whole, constant(23)), rounded)

    # A carry out of the last finite binade already encodes infinity.
    # Only larger exponents and NaNs need an explicit replacement.
    infinity = constant(0x7F800000)
    nan = binary(
        "bitwise_or",
        binary("shift_right_logical", fraction, constant(2)),
        constant(0x7FC00000),
    )
    special = select(binary("i_not_equal", fraction, zero), nan, infinity)
    overflow = select(binary("i_equal", exponent, constant(2047)), special, infinity)
    payload = select(
        binary("s_greater_than_equal", exponent, constant(1023 + 128)), overflow, finite
    )
    sign = binary("bitwise_and", high, constant(0x80000000))
    return binary("bitwise_or", payload, sign)


def _narrow_rule(
    descriptors: IntegerNarrowingDescriptors,
    source: str,
    destination: str,
    lanes: int,
    *,
    word_input: bool,
    word_result: bool,
    narrowing: FloatNarrowing,
) -> DescriptorRule:
    recipe = IntegerRecipe(32, max(1, lanes))
    source_format = _SOURCES[source]
    result_format = _DESTINATIONS[destination]
    bits = ValueRef.operand("input")
    result = ValueRef.result("result")
    carrier = result if word_result else ValueRef.temporary("carrier")
    sticky = None
    if source == "f64":
        low, high = ValueRef.temporary("low"), ValueRef.temporary("high")
        recipe.split_lane_bits("f64", bits, "i32", (low, high))
        if destination == "f32":
            carrier = _binary64_to_binary32(recipe, high, low)
        else:
            # Every narrower format fits its fraction, guard and sticky in
            # the high word. Set the last bit on loss to retain which side
            # of each destination midpoint the input lies on, including NaN
            # payloads whose only nonzero bit is in the low word.
            sticky = recipe.binary(
                "ext_inst.glsl_std_450.minui", low, recipe.constant(1)
            )
            bits = high
            source_format = _F64_HIGH
    elif not word_input:
        bits = recipe.import_float_bits(bits, source, source_format.bit_width)

    if destination != "f32":
        recipe.emits.extend(
            build_integer_bits_to_narrow_float_emits(
                descriptors,
                source_format,
                result_format,
                bits,
                carrier,
                narrowing=narrowing,
                sticky=sticky,
            )
        )

    if not word_result:
        if result_format.bit_width == 8:
            # Both FP8 encodings occupy integer bytes on an Int8 shader.
            recipe.signed_convert(carrier, 32, 8, result=result)
        else:
            recipe.export_float_bits(carrier, destination, result_format.bit_width)

    return recipe.rule(
        vector.vector_fptrunc if lanes else conversion.scalar_fptrunc,
        *_guards(source, destination, lanes),
        *narrowing.fact_guards(),
        report_key=narrowing.report_key(_NAMES[source], _NAMES[destination]),
    )


def float_width_narrow_rules(lanes: int) -> tuple[DescriptorRule, ...]:
    """Exact fallbacks after direct FConvert, native registers before words."""
    descriptors = _narrowing_descriptors(lanes)
    rules = []
    for source, wide in _SOURCES.items():
        for destination, narrow in _DESTINATIONS.items():
            if wide.bit_width <= narrow.bit_width:
                continue
            modes = (FloatNarrowing.RNE_PRESERVE_NAN,)
            if destination == "bf16":
                modes = tuple(
                    mode
                    for mode in FloatNarrowing
                    if source == "f32" or not mode.exact_finite_values
                )
            rules.extend(
                _narrow_rule(
                    descriptors,
                    source,
                    destination,
                    lanes,
                    word_input=word_input,
                    word_result=word_result,
                    narrowing=mode,
                )
                for mode in modes
                for word_input in ((False, True) if wide.bit_width < 32 else (False,))
                for word_result in (
                    (False, True) if narrow.bit_width < 32 else (False,)
                )
            )
    return tuple(rules)


def _widen_bfloat(
    recipe: IntegerRecipe, input_ref: ValueRef, *, word_input: bool
) -> None:
    result = ValueRef.result("result")
    if word_input:
        bits = recipe.binary("shift_left_logical", input_ref, recipe.constant(16))
        recipe.export_float_bits(bits, "f32", 32)
    else:
        # DenormPreserve does not cover BF16. Its encoding already supplies
        # the high half of F32, including every NaN bit.
        zero = recipe.emit(
            "constant.bf16",
            {},
            immediates={"bf16_bits": 0},
            form=DescriptorEmitForm.CONST,
        )
        recipe.join_lane_bits(
            "bf16", recipe.splat("bf16", zero), input_ref, "f32", result=result
        )


def _widen_ieee(
    recipe: IntegerRecipe,
    input_ref: ValueRef,
    element: str,
    destination: BinaryFloatFormat,
    *,
    word_input: bool,
) -> None:
    source = _SOURCES[element]
    single_word = destination.bit_width == recipe.integer_width
    bits = (
        input_ref
        if word_input
        else recipe.import_float_bits(input_ref, element, source.bit_width)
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


def float_width_widen_rules(lanes: int) -> tuple[DescriptorRule, ...]:
    """Bit-preserving alternatives when the device lacks float controls."""
    rules = []
    for source, destination in (
        ("bf16", "f32"),
        ("f16", "f32"),
        ("f16", "f64"),
        ("f32", "f64"),
    ):
        for word in (False, True) if _SOURCES[source].bit_width < 32 else (False,):
            recipe = IntegerRecipe(32, max(1, lanes))
            operand = ValueRef.operand("input")
            if source == "bf16":
                _widen_bfloat(recipe, operand, word_input=word)
            else:
                _widen_ieee(
                    recipe, operand, source, _SOURCES[destination], word_input=word
                )
            rules.append(
                recipe.rule(
                    vector.vector_extf if lanes else conversion.scalar_extf,
                    *_guards(source, destination, lanes),
                    report_key=f"exact_{_NAMES[source]}_to_{_NAMES[destination]}",
                )
            )
    return tuple(rules)
