# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Exact narrow-float widening for Wasm SIMD128."""

from collections.abc import Callable

from loom.dialect.scalar import conversion as scalar_conversion
from loom.dialect.vector import defs as vector
from loom.target.arch.wasm.simd_program import SimdProgram
from loom.target.arch.wasm.vector_integer_extension import extend_low_lanes
from loom.target.contracts import (
    DescriptorRule,
    Guard,
    Scalar,
    TypePattern,
    ValueRef,
    Vector,
)
from loom.target.emit.float_narrowing import (
    BF16_FORMAT,
    F8E4M3_FORMAT,
    F8E5M2_FORMAT,
    F16_FORMAT,
    F32_FORMAT,
    NarrowFloatFormat,
    NarrowFloatNan,
    NarrowFloatOverflow,
)
from loom.target.low_descriptors import Descriptor


def _emit_widening(
    program: SimdProgram, source: NarrowFloatFormat, *, packed: bool
) -> None:
    """Decodes the low source bits in each I32 lane of the carrier."""
    integer = "wasm.i32x4" if packed else "wasm.i32"
    bits = "wasm.v128" if packed else "wasm.i32"
    floating = "wasm.f32x4" if packed else "wasm.f32"
    constant = program.constant if packed else program.scalar_constant
    binary = program.binary

    def shift(name: str | None, value: ValueRef, amount: int) -> ValueRef:
        count = program.scalar_constant(f"shift_{amount}", amount)
        emit = program.shift if packed else binary
        return emit(name, f"{integer}.shl", value, count)

    def select(
        name: str | None, yes: ValueRef, no: ValueRef, condition: ValueRef
    ) -> ValueRef:
        if packed:
            return program.select(name, yes, no, condition)
        return program.operation(
            name,
            "wasm.i32.select",
            {"true_value": yes, "false_value": no, "condition": condition},
        )

    def as_float(name: str | None, value: ValueRef) -> ValueRef:
        if packed:
            return value
        return program.operation(name, "wasm.f32.reinterpret_i32", {"input": value})

    input_bits = (
        extend_low_lanes(
            program,
            "lanes",
            source.bit_width,
            32,
            "u" if source == BF16_FORMAT else "s",
        )
        if packed
        else ValueRef.operand("input")
    )
    result = None if packed else "result_bits"
    if source == BF16_FORMAT:
        payload = shift(result, input_bits, 16)
        as_float(None, payload)
        return

    # The exponent and fraction move together. The all-ones IEEE exponent
    # needs a different offset to retain infinity and every F16 NaN payload.
    fraction = F32_FORMAT.mantissa_bits
    sign_bit = 1 << (source.bit_width - 1)
    magnitude = binary(
        "magnitude", f"{bits}.and", input_bits, constant("magnitude_mask", sign_bit - 1)
    )
    # Signed SIMD extension already copied the sign into bit 31. Scalar
    # inputs can have arbitrary high bits in their I32 carrier.
    sign_mask = 0x80000000 if packed else sign_bit
    sign = binary("sign", f"{bits}.and", input_bits, constant("sign_mask", sign_mask))
    if not packed:
        sign = shift("positioned_sign", sign, F32_FORMAT.bit_width - source.bit_width)
    bias = F32_FORMAT.exponent_bias - source.exponent_bias
    offset = constant("normal_bias", bias << fraction)
    has_infinity = source.overflow is NarrowFloatOverflow.INFINITY
    infinity = ((1 << source.exponent_bits) - 1) << source.mantissa_bits
    if has_infinity:
        finite = binary(
            "finite", f"{integer}.lt_s", magnitude, constant("infinity", infinity)
        )
        special_bias = (1 << F32_FORMAT.exponent_bits) - (1 << source.exponent_bits)
        offset = select(
            "bias", offset, constant("special_bias", special_bias << fraction), finite
        )
    shifted = shift("shifted", magnitude, fraction - source.mantissa_bits)
    normal = binary("normal", f"{integer}.add", shifted, offset)

    # Choose a normal F32 base with a ULP of 2^(1 - source_bias - mantissa).
    # For F16 the base is 0.5 and one ULP is 2^-24. The entire magnitude
    # fits in its fraction. Subtracting the base is exact and yields +0 or
    # a normal F32, even in lanes that will select the other result.
    base = constant("base", (bias + 1 + fraction - source.mantissa_bits) << fraction)
    lifted = binary("lifted", f"{bits}.or", base, magnitude)
    subnormal = binary(
        "subnormal",
        f"{floating}.sub",
        as_float("lifted_float", lifted),
        as_float("base_float", base),
    )
    if not packed:
        subnormal = program.operation(
            "subnormal_bits", "wasm.i32.reinterpret_f32", {"input": subnormal}
        )
    small = binary(
        "small",
        f"{integer}.lt_s",
        magnitude,
        constant("first_normal", 1 << source.mantissa_bits),
    )
    positive = select("positive", subnormal, normal, small)
    canonical_nan = source.nan is NarrowFloatNan.CANONICAL
    payload = binary(
        "signed" if canonical_nan else result, f"{bits}.or", positive, sign
    )
    if canonical_nan:
        # E4M3 reserves only the last magnitude. E5M2 reserves all
        # magnitudes above infinity. Both use a positive quiet F32 NaN.
        first_nan = infinity + 1 if has_infinity else sign_bit - 1
        number = binary(
            "number", f"{integer}.lt_s", magnitude, constant("first_nan", first_nan)
        )
        payload = select(result, payload, constant("nan", 0x7FC00000), number)
    as_float(None, payload)


def float_extension_rules(
    descriptor_lookup: Callable[[str], Descriptor],
    type_guard: Callable[[str, TypePattern], Guard],
) -> tuple[DescriptorRule, ...]:
    """Returns exact scalar and SIMD128 narrow-float widening rules."""

    rules = []
    for element, source in (
        ("f8E4M3", F8E4M3_FORMAT),
        ("f8E5M2", F8E5M2_FORMAT),
        ("f16", F16_FORMAT),
        ("bf16", BF16_FORMAT),
    ):
        for packed in (True, False):
            program = SimdProgram(descriptor_lookup)
            _emit_widening(program, source, packed=packed)
            if packed:
                guards = (
                    type_guard(
                        "input", Vector(element, minimum_lanes=1, maximum_lanes=4)
                    ),
                    type_guard(
                        "result", Vector("f32", minimum_lanes=1, maximum_lanes=4)
                    ),
                    Guard.value_static_element_count_eq("input", "result"),
                )
            else:
                guards = (
                    type_guard("input", Scalar(element)),
                    type_guard("result", Scalar("f32")),
                )
            rule_name = "exact" if packed else "scalar_exact"
            rules.append(
                DescriptorRule(
                    source_op=vector.vector_extf
                    if packed
                    else scalar_conversion.scalar_extf,
                    descriptor=program.emits[-1].descriptor,
                    guards=guards,
                    emit=tuple(program.emits),
                    report_key=f"wasm.float_extension.{rule_name}_{element.lower()}_to_f32",
                )
            )
    return tuple(rules)
