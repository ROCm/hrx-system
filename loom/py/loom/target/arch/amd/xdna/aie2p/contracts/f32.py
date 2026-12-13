# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Exact binary32 source-to-Low contracts for AMD XDNA AIE2P."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

from loom.dialect.scalar import arithmetic as scalar_arithmetic
from loom.dialect.scalar import math as scalar_math
from loom.dsl import Op
from loom.target.arch.amd.xdna.aie2p.contracts.conversion import (
    emit_round_nearest_f32_to_i32,
    emit_signed_integer_to_f32,
    emit_truncate_f32_to_signed_i32,
)
from loom.target.arch.amd.xdna.aie2p.contracts.scalar_program import (
    ScalarProgram as _F32Program,
)
from loom.target.arch.amd.xdna.aie2p.core_descriptors import (
    AIE2P_CORE_DESCRIPTOR_SET,
)
from loom.target.contracts import (
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    Scalar,
    ValueRef,
    descriptor_by_key,
)
from loom.target.low_descriptors import Descriptor

_F32 = Scalar("f32")
_ExtremumKind = Literal["minimum", "maximum"]
_NaNPolicy = Literal["number", "ieee"]


def _descriptor(key: str) -> Descriptor:
    return descriptor_by_key(AIE2P_CORE_DESCRIPTOR_SET, key)


def _f32_order_constants(
    program: _F32Program,
    prefix: str,
) -> tuple[ValueRef, ValueRef, ValueRef, ValueRef, ValueRef, ValueRef]:
    """Returns shared constants for binary32 ordering programs."""

    return (
        program.constant(f"{prefix}_absolute_mask", 0x7FFFFFFF),
        program.constant(f"{prefix}_sign_mask", -(2**31)),
        program.constant(f"{prefix}_all_bits", -1),
        program.constant(f"{prefix}_one", 1),
        program.constant(f"{prefix}_infinity", 0x7F800000),
        program.constant(f"{prefix}_quiet_bit", 0x00400000),
    )


def _emit_f32_order_state(
    program: _F32Program,
    lhs: ValueRef,
    rhs: ValueRef,
    constants: tuple[ValueRef, ValueRef, ValueRef, ValueRef, ValueRef, ValueRef],
    prefix: str,
) -> tuple[ValueRef, ValueRef, ValueRef, ValueRef]:
    """Returns lhs-NaN, rhs-NaN, both-zero, and raw lhs-less state."""

    absolute_mask, sign_mask, all_bits, _, infinity, _ = constants
    lhs_absolute = program.binary(
        f"{prefix}_lhs_absolute", "and.i32", lhs, absolute_mask
    )
    rhs_absolute = program.binary(
        f"{prefix}_rhs_absolute", "and.i32", rhs, absolute_mask
    )
    lhs_nan = program.binary(f"{prefix}_lhs_nan", "cmp.ult.i32", infinity, lhs_absolute)
    rhs_nan = program.binary(f"{prefix}_rhs_nan", "cmp.ult.i32", infinity, rhs_absolute)
    absolute_union = program.binary(
        f"{prefix}_absolute_union", "or.i32", lhs_absolute, rhs_absolute
    )
    both_zero = program.unary(f"{prefix}_both_zero", "cmp.eqz.i32", absolute_union)

    keys = []
    for operand_name, operand in (("lhs", lhs), ("rhs", rhs)):
        sign = program.binary(
            f"{prefix}_{operand_name}_sign", "and.i32", operand, sign_mask
        )
        negative_key = program.binary(
            f"{prefix}_{operand_name}_negative_key",
            "xor.i32",
            operand,
            all_bits,
        )
        positive_key = program.binary(
            f"{prefix}_{operand_name}_positive_key",
            "xor.i32",
            operand,
            sign_mask,
        )
        keys.append(
            program.select(
                f"{prefix}_{operand_name}_key",
                negative_key,
                positive_key,
                sign,
            )
        )
    lhs_key, rhs_key = keys
    lhs_less = program.binary(f"{prefix}_lhs_less", "cmp.ult.i32", lhs_key, rhs_key)
    return lhs_nan, rhs_nan, both_zero, lhs_less


def _emit_f32_ordered_less(
    program: _F32Program,
    lhs: ValueRef,
    rhs: ValueRef,
    constants: tuple[ValueRef, ValueRef, ValueRef, ValueRef, ValueRef, ValueRef],
    prefix: str,
) -> ValueRef:
    """Emits an ordered binary32 less-than comparison."""

    lhs_nan, rhs_nan, both_zero, raw_less = _emit_f32_order_state(
        program, lhs, rhs, constants, prefix
    )
    one = constants[3]
    unordered = program.binary(f"{prefix}_unordered", "or.i32", lhs_nan, rhs_nan)
    ordered = program.binary(f"{prefix}_ordered", "xor.i32", unordered, one)
    nonzero_pair = program.binary(f"{prefix}_nonzero_pair", "xor.i32", both_zero, one)
    ordered_less = program.binary(
        f"{prefix}_ordered_less", "and.i32", raw_less, ordered
    )
    return program.binary(f"{prefix}_result", "and.i32", ordered_less, nonzero_pair)


def emit_f32_extremum(
    program: _F32Program,
    lhs: ValueRef,
    rhs: ValueRef,
    *,
    extremum: _ExtremumKind,
    nan_policy: _NaNPolicy,
    prefix: str,
    result_name: str | None,
    constants: tuple[ValueRef, ValueRef, ValueRef, ValueRef, ValueRef, ValueRef]
    | None = None,
) -> ValueRef:
    """Emits an exact binary32 minimum or maximum into |program|."""

    if extremum not in ("minimum", "maximum"):
        raise ValueError(f"unsupported binary32 extremum {extremum}")
    if nan_policy not in ("number", "ieee"):
        raise ValueError(f"unsupported binary32 NaN policy {nan_policy}")
    if constants is None:
        constants = _f32_order_constants(program, f"{prefix}_order")

    lhs_nan, rhs_nan, both_zero, lhs_less = _emit_f32_order_state(
        program, lhs, rhs, constants, prefix
    )
    quiet_bit = constants[5]
    if extremum == "minimum":
        ordered = program.select(f"{prefix}_ordered", lhs, rhs, lhs_less)
        signed_zero = program.binary(f"{prefix}_signed_zero", "or.i32", lhs, rhs)
    else:
        ordered = program.select(f"{prefix}_ordered", rhs, lhs, lhs_less)
        signed_zero = program.binary(f"{prefix}_signed_zero", "and.i32", lhs, rhs)
    finite = program.select(f"{prefix}_finite", signed_zero, ordered, both_zero)

    quiet_lhs = program.binary(f"{prefix}_quiet_lhs", "or.i32", lhs, quiet_bit)
    if nan_policy == "number":
        lhs_or_finite = program.select(
            f"{prefix}_rhs_nan_selected", lhs, finite, rhs_nan
        )
        lhs_nan_value = program.select(
            f"{prefix}_both_nan_selected", quiet_lhs, rhs, rhs_nan
        )
        return program.select(result_name, lhs_nan_value, lhs_or_finite, lhs_nan)

    quiet_rhs = program.binary(f"{prefix}_quiet_rhs", "or.i32", rhs, quiet_bit)
    rhs_or_finite = program.select(
        f"{prefix}_rhs_nan_selected", quiet_rhs, finite, rhs_nan
    )
    return program.select(result_name, quiet_lhs, rhs_or_finite, lhs_nan)


def _f32_extremum_rule(
    source_op: Op,
    extremum: _ExtremumKind,
    nan_policy: _NaNPolicy,
) -> DescriptorRule:
    program = _F32Program()
    emit_f32_extremum(
        program,
        ValueRef.operand("lhs"),
        ValueRef.operand("rhs"),
        extremum=extremum,
        nan_policy=nan_policy,
        prefix="extremum",
        result_name=None,
    )
    return DescriptorRule(
        source_op=source_op,
        descriptor=program.emits[-1].descriptor,
        guards=tuple(
            Guard.value_type(field, _F32) for field in ("lhs", "rhs", "result")
        ),
        emit=tuple(program.emits),
        report_key=f"exact_binary32_{extremum}_{nan_policy}",
    )


def _f32_clamp_rule(mode: Literal["ordered", "number", "ieee"]) -> DescriptorRule:
    program = _F32Program()
    value = ValueRef.operand("value")
    lower = ValueRef.operand("lower")
    upper = ValueRef.operand("upper")
    constants = _f32_order_constants(program, "clamp_order")
    if mode == "ordered":
        below_lower = _emit_f32_ordered_less(
            program, value, lower, constants, "lower_bound"
        )
        lower_bounded = program.select("lower_bounded", lower, value, below_lower)
        above_upper = _emit_f32_ordered_less(
            program, upper, lower_bounded, constants, "upper_bound"
        )
        program.select(None, upper, lower_bounded, above_upper)
    else:
        lower_bounded = emit_f32_extremum(
            program,
            value,
            lower,
            extremum="maximum",
            nan_policy=mode,
            prefix="lower_bound",
            result_name="lower_bounded",
            constants=constants,
        )
        emit_f32_extremum(
            program,
            lower_bounded,
            upper,
            extremum="minimum",
            nan_policy=mode,
            prefix="upper_bound",
            result_name=None,
            constants=constants,
        )
    return DescriptorRule(
        source_op=scalar_arithmetic.scalar_clampf,
        descriptor=program.emits[-1].descriptor,
        guards=(
            Guard.enum_attr_equals("mode", mode),
            *(
                Guard.value_type(field, _F32)
                for field in ("value", "lower", "upper", "result")
            ),
        ),
        emit=tuple(program.emits),
        report_key=f"exact_binary32_clamp_{mode}",
    )


def _normalize_f32_operands(
    program: _F32Program,
    operands: Sequence[tuple[str, ValueRef]],
) -> tuple[tuple[ValueRef, ValueRef], ...]:
    """Returns the normalized significand and biased exponent of each nonzero input."""
    zero = program.constant("normalize_zero", 0)
    one = program.constant("normalize_one", 1)
    fraction_mask = program.constant("normalize_fraction_mask", 0x007FFFFF)
    shift_right_23 = program.constant("normalize_shift_right_23", -23)
    implicit = program.constant("normalize_implicit_bit", 0x00800000)

    normalized: list[tuple[ValueRef, ValueRef]] = []
    for prefix, absolute in operands:
        exponent = program.binary(
            f"{prefix}_exponent",
            "lshl.i32",
            absolute,
            shift_right_23,
        )
        significand = program.binary(
            f"{prefix}_significand", "and.i32", absolute, fraction_mask
        )
        leading_zeros = program.unary(f"{prefix}_leading_zeros", "clz.i32", absolute)
        normalization_shift = program.add_immediate(
            f"{prefix}_normalization_shift", leading_zeros, -8
        )
        selected_shift = program.select(
            f"{prefix}_selected_shift",
            normalization_shift,
            zero,
            exponent,
            when_zero=True,
        )
        shifted_significand = program.binary(
            f"{prefix}_shifted_significand", "lshl.i32", significand, selected_shift
        )
        normalized_significand = program.binary(
            f"{prefix}_normalized_significand", "or.i32", shifted_significand, implicit
        )
        subnormal_exponent = program.binary(
            f"{prefix}_subnormal_exponent", "sub.i32", one, normalization_shift
        )
        effective_exponent = program.select(
            f"{prefix}_effective_exponent",
            subnormal_exponent,
            exponent,
            exponent,
            when_zero=True,
        )
        normalized.append((normalized_significand, effective_exponent))
    return tuple(normalized)


def _multiply_f32_significands(
    program: _F32Program,
    lhs_significand: ValueRef,
    rhs_significand: ValueRef,
) -> tuple[ValueRef, ValueRef]:
    """Returns the high and low limbs of an exact 24x24-bit product."""
    mask16 = program.constant("product_mask16", 0xFFFF)
    product_shift_left_16 = program.constant("product_shift_left_16", 16)
    product_shift_right_16 = program.constant("product_shift_right_16", -16)
    lhs_low = program.binary("lhs_low", "and.i32", lhs_significand, mask16)
    lhs_high = program.binary(
        "lhs_high", "lshl.i32", lhs_significand, product_shift_right_16
    )
    rhs_low = program.binary("rhs_low", "and.i32", rhs_significand, mask16)
    rhs_high = program.binary(
        "rhs_high", "lshl.i32", rhs_significand, product_shift_right_16
    )
    # The two cross products are 16x8 bits. Both and the first carry
    # fit together in one word, so a pair of integer MACs suffices.
    bottom = program.binary("bottom", "mul.i32", lhs_low, rhs_low)
    carry = program.binary("bottom_carry", "lshl.i32", bottom, product_shift_right_16)
    middle = program.multiply_add("partial_middle_first", carry, lhs_low, rhs_high)
    middle = program.multiply_add("partial_middle", middle, lhs_high, rhs_low)
    high_carry = program.binary(
        "middle_carry", "lshl.i32", middle, product_shift_right_16
    )
    product_high = program.multiply_add(
        "product_high_unaligned", high_carry, lhs_high, rhs_high
    )
    upper_low = program.binary("upper_low", "lshl.i32", middle, product_shift_left_16)
    lower_low = program.binary("lower_low", "and.i32", bottom, mask16)
    product_low = program.binary(
        "product_low_unaligned", "or.i32", upper_low, lower_low
    )
    return product_high, product_low


def _add_u64(
    program: _F32Program,
    prefix: str,
    lhs: tuple[ValueRef, ValueRef],
    rhs: tuple[ValueRef, ValueRef],
) -> tuple[ValueRef, ValueRef]:
    low = program.binary(f"{prefix}_low", "add.i32", lhs[1], rhs[1])
    carry = program.binary(f"{prefix}_carry", "cmp.ult.i32", low, lhs[1])
    high_base = program.binary(f"{prefix}_high_base", "add.i32", lhs[0], rhs[0])
    high = program.binary(f"{prefix}_high", "add.i32", high_base, carry)
    return high, low


def _align_f32_significand(
    program: _F32Program,
    high: ValueRef,
    low: ValueRef,
    distance: ValueRef,
) -> tuple[ValueRef, ValueRef]:
    """Right-shifts a two-limb significand and folds lost bits into bit zero."""
    zero = program.constant("align_zero", 0)
    # At distance 63 even the original top bit contributes only to bit zero.
    # Any larger shift therefore produces exactly the same jammed result.
    limit = program.constant("align_limit", 63)
    in_range = program.binary("align_in_range", "cmp.ult.i32", distance, limit)
    distance = program.select("align_distance", distance, limit, in_range)
    word_mask = program.constant("align_word_mask", 32)
    whole_word = program.binary("align_whole_word", "and.i32", distance, word_mask)
    dropped = program.select("align_dropped_word", low, zero, whole_word)
    lower = program.select("align_lower_word", high, low, whole_word)
    upper = program.select("align_upper_word", zero, high, whole_word)

    mask31 = program.constant("align_mask31", 31)
    count = program.binary("align_count", "and.i32", distance, mask31)
    right = program.binary("align_right", "sub.i32", zero, count)
    # Splitting the complementary left shift into 1 and 31-count keeps
    # both instructions defined when count is zero.
    left = program.binary("align_left", "sub.i32", mask31, count)
    one = program.constant("align_one", 1)
    upper_twice = program.binary("align_upper_twice", "lshl.i32", upper, one)
    lower_twice = program.binary("align_lower_twice", "lshl.i32", lower, one)
    cross = program.binary("align_cross", "lshl.i32", upper_twice, left)
    tail = program.binary("align_tail", "lshl.i32", lower_twice, left)
    discarded = program.binary("align_discarded", "or.i32", dropped, tail)
    sticky = program.unary("align_sticky", "cmp.nez.i32", discarded)
    shifted_high = program.binary("aligned_high", "lshl.i32", upper, right)
    shifted_low = program.binary("aligned_low_base", "lshl.i32", lower, right)
    crossed = program.binary("aligned_low_crossed", "or.i32", shifted_low, cross)
    return shifted_high, program.binary("aligned_low", "or.i32", crossed, sticky)


def _round_f32_magnitude(
    program: _F32Program,
    significand: ValueRef,
    exponent_field: ValueRef,
    extra_bit: ValueRef | None = None,
) -> ValueRef:
    """Packs an unsigned binary32 from up to 27 bits, including guard and sticky.

    The leading bit is at position 25, or 26 when extra_bit is set.
    With the implicit one in the significand, the exponent field is one less
    than the biased exponent. Each step below zero adds one rounding bit to
    the ordinary right shift and leaves the packed exponent field at zero.
    """
    zero = program.constant("round_zero", 0)
    subnormal = program.binary("subnormal", "cmp.slt.i32", exponent_field, zero)
    subnormal_exponent = program.select(
        "subnormal_exponent", exponent_field, zero, subnormal
    )
    packed_exponent = program.select("packed_exponent", zero, exponent_field, subnormal)
    normal_shift = (
        program.constant("normal_shift", 2)
        if extra_bit is None
        else program.add_immediate("normal_shift", extra_bit, 2)
    )
    shift = program.binary("round_shift", "sub.i32", normal_shift, subnormal_exponent)
    # All shifts of 28 or more round a 27-bit significand to zero.
    limit = program.constant("shift_limit", 28)
    below_limit = program.binary("below_limit", "cmp.ult.i32", shift, limit)
    shift = program.select("bounded_shift", shift, limit, below_limit)

    # Round to nearest even in one word. Adding half minus one leaves an
    # exact midpoint below the carry unless the retained significand is odd.
    one = program.constant("round_one", 1)
    right_shift = program.binary("right_shift", "sub.i32", zero, shift)
    retained = program.binary("retained", "lshl.i32", significand, right_shift)
    odd = program.binary("retained_odd", "and.i32", retained, one)
    half_shift = program.add_immediate("half_shift", shift, -1)
    half = program.binary("round_half", "lshl.i32", one, half_shift)
    bias = program.add_immediate("round_bias", half, -1)
    biased = program.binary("biased", "add.i32", significand, bias)
    adjusted = program.binary("adjusted", "add.i32", biased, odd)
    rounded = program.binary("rounded", "lshl.i32", adjusted, right_shift)
    left23 = program.constant("pack_shift", 23)
    exponent_bits = program.binary("exponent_bits", "lshl.i32", packed_exponent, left23)
    magnitude = program.binary("magnitude", "add.i32", exponent_bits, rounded)
    infinity = program.constant("round_infinity", 0x7F800000)
    overflow_field = program.constant("overflow_field", 254)
    overflow = program.binary("overflow", "cmp.sge.i32", exponent_field, overflow_field)
    return program.select("overflow_selected", infinity, magnitude, overflow)


def emit_f32_multiply(
    *,
    lhs: ValueRef | None = None,
    rhs: ValueRef | None = None,
    result_name: str | None = None,
    temporary_prefix: str = "",
) -> tuple[EmitDescriptorOp, ...]:
    """Builds an exact binary32 multiply descriptor program."""

    program = _F32Program(temporary_prefix)
    lhs = ValueRef.operand("lhs") if lhs is None else lhs
    rhs = ValueRef.operand("rhs") if rhs is None else rhs

    absolute_mask = program.constant("absolute_mask", 0x7FFFFFFF)
    classify_sign_bit = program.constant("classify_sign_bit", -(2**31))
    lhs_absolute = program.binary("lhs_absolute", "and.i32", lhs, absolute_mask)
    rhs_absolute = program.binary("rhs_absolute", "and.i32", rhs, absolute_mask)
    sign_xor = program.binary("sign_xor", "xor.i32", lhs, rhs)
    product_sign = program.binary(
        "product_sign", "and.i32", sign_xor, classify_sign_bit
    )

    (lhs_significand, lhs_exponent), (rhs_significand, rhs_exponent) = (
        _normalize_f32_operands(
            program,
            (("lhs", lhs_absolute), ("rhs", rhs_absolute)),
        )
    )

    high, low = _multiply_f32_significands(program, lhs_significand, rhs_significand)

    # A normalized 24x24 product has its leading bit at 46 or 47. Keep
    # bits [47:21] and fold all discarded bits into bit zero. Even a normal
    # result discards at least two more bits, so this preserves every tie.
    left11 = program.constant("product_shift_left_11", 11)
    right21 = program.constant("product_shift_right_21", -21)
    upper = program.binary("upper", "lshl.i32", high, left11)
    middle = program.binary("middle", "lshl.i32", low, right21)
    discarded = program.binary("discarded", "lshl.i32", low, left11)
    sticky = program.unary("sticky", "cmp.nez.i32", discarded)
    leading = program.binary("leading", "or.i32", upper, middle)
    significand = program.binary("significand", "or.i32", leading, sticky)
    right26 = program.constant("shift_right_26", -26)
    wide = program.binary("wide", "lshl.i32", significand, right26)

    # Packing adds the rounded significand, including its implicit one, to
    # (biased exponent - 1) << 23. A negative exponent field instead
    # increases the rounding distance for a subnormal result.
    exponent_sum = program.binary("exponent_sum", "add.i32", lhs_exponent, rhs_exponent)
    exponent_base = program.add_immediate("exponent_base", exponent_sum, -128)
    exponent_field = program.binary("exponent_field", "add.i32", exponent_base, wide)
    finite_or_infinity = _round_f32_magnitude(
        program, significand, exponent_field, wide
    )
    result = program.binary("signed_result", "or.i32", product_sign, finite_or_infinity)
    infinity = program.constant("infinity", 0x7F800000)
    signed_infinity = program.binary(
        "signed_infinity", "or.i32", infinity, product_sign
    )
    quiet_bit = program.constant("quiet_bit", 0x00400000)

    lhs_zero = program.unary("lhs_zero", "cmp.eqz.i32", lhs_absolute)
    rhs_zero = program.unary("rhs_zero", "cmp.eqz.i32", rhs_absolute)
    either_zero = program.binary("either_zero", "or.i32", lhs_zero, rhs_zero)
    result = program.select("zero_selected", product_sign, result, either_zero)

    canonical_nan = program.binary("canonical_nan", "or.i32", infinity, quiet_bit)
    lhs_infinity = program.binary("lhs_infinity", "cmp.eq.i32", lhs_absolute, infinity)
    rhs_infinity = program.binary("rhs_infinity", "cmp.eq.i32", rhs_absolute, infinity)
    lhs_infinity_result = program.select(
        "lhs_infinity_result", canonical_nan, signed_infinity, rhs_zero
    )
    rhs_infinity_result = program.select(
        "rhs_infinity_result", canonical_nan, signed_infinity, lhs_zero
    )
    result = program.select(
        "rhs_infinity_selected", rhs_infinity_result, result, rhs_infinity
    )
    result = program.select(
        "lhs_infinity_selected", lhs_infinity_result, result, lhs_infinity
    )

    lhs_nan = program.binary("lhs_nan", "cmp.ult.i32", infinity, lhs_absolute)
    rhs_nan = program.binary("rhs_nan", "cmp.ult.i32", infinity, rhs_absolute)
    quiet_lhs = program.binary("quiet_lhs", "or.i32", lhs, quiet_bit)
    quiet_rhs = program.binary("quiet_rhs", "or.i32", rhs, quiet_bit)
    result = program.select("rhs_nan_selected", quiet_rhs, result, rhs_nan)
    program.select(result_name, quiet_lhs, result, lhs_nan)

    return tuple(program.emits)


def _emit_roundeven_f32_to_i32(program: _F32Program, input_value: ValueRef) -> ValueRef:
    return emit_round_nearest_f32_to_i32(
        program,
        input_value,
        0,
        "roundeven",
    )


def _emit_trunc_f32_to_i32(program: _F32Program, input_value: ValueRef) -> ValueRef:
    return emit_truncate_f32_to_signed_i32(
        program,
        input_value,
        "trunc",
        "truncated_i32",
    )


def _f32_integral_rule(
    source_op: Op,
    integer_emitter: Callable[[_F32Program, ValueRef], ValueRef],
    report_key: str,
) -> DescriptorRule:
    """Builds an exact integral-valued f32 operation."""

    program = _F32Program()
    input_value = ValueRef.operand("input")
    absolute_mask = program.constant("absolute_mask", 0x7FFFFFFF)
    integral_limit = program.constant("integral_limit", 0x4B000000)
    absolute = program.binary("absolute", "and.i32", input_value, absolute_mask)
    already_integral = program.binary(
        "already_integral", "cmp.uge.i32", absolute, integral_limit
    )
    integer_result = integer_emitter(program, input_value)
    rounded_result = emit_signed_integer_to_f32(
        program,
        integer_result,
        None,
        "integral_f32",
    )
    zero_result = program.unary("zero_result", "cmp.eqz.i32", integer_result)
    sign_mask = program.constant("sign_mask", -(1 << 31))
    input_sign = program.binary("input_sign", "and.i32", input_value, sign_mask)
    signed_zero = program.binary("signed_zero", "or.i32", rounded_result, input_sign)
    rounded_result = program.select(
        "signed_zero_result", signed_zero, rounded_result, zero_result
    )
    program.select(None, input_value, rounded_result, already_integral)
    return DescriptorRule(
        source_op=source_op,
        descriptor=program.emits[-1].descriptor,
        guards=tuple(Guard.value_type(field, _F32) for field in ("input", "result")),
        emit=tuple(program.emits),
        report_key=report_key,
    )


def _f32_arcp_reciprocal_rule() -> DescriptorRule:
    program = _F32Program()
    program.unary(None, "reciprocal.f32", ValueRef.operand("rhs"))
    return DescriptorRule(
        source_op=scalar_arithmetic.scalar_divf,
        descriptor=program.emits[0].descriptor,
        guards=(
            *(Guard.value_type(field, _F32) for field in ("lhs", "rhs", "result")),
            Guard.instance_flags_has_all("fastmath", "arcp"),
            Guard.value_float_equals("lhs", 1.0),
        ),
        emit=tuple(program.emits),
        report_key="approximate_binary32_reciprocal",
    )


def _f32_arcp_div_rule() -> DescriptorRule:
    program = _F32Program()
    reciprocal = program.unary(
        "reciprocal",
        "reciprocal.f32",
        ValueRef.operand("rhs"),
    )
    emits = (
        *program.emits,
        *emit_f32_multiply(
            lhs=ValueRef.operand("lhs"),
            rhs=reciprocal,
            temporary_prefix="quotient_",
        ),
    )
    return DescriptorRule(
        source_op=scalar_arithmetic.scalar_divf,
        descriptor=program.emits[0].descriptor,
        guards=(
            *(Guard.value_type(field, _F32) for field in ("lhs", "rhs", "result")),
            Guard.instance_flags_has_all("fastmath", "arcp"),
        ),
        emit=emits,
        report_key="approximate_binary32_reciprocal_multiply",
    )


def _f32_fma_emits() -> tuple[EmitDescriptorOp, ...]:
    program = _F32Program()

    absolute_mask = program.constant("absolute_mask", 0x7FFFFFFF)
    sign_mask = program.constant("sign_mask", -(2**31))
    zero = program.constant("zero", 0)
    disabled_exponent = program.constant("disabled_exponent", -512)
    infinity = program.constant("infinity", 0x7F800000)
    quiet_bit = program.constant("quiet_bit", 0x00400000)

    a = ValueRef.operand("a")
    b = ValueRef.operand("b")
    c = ValueRef.operand("c")
    absolute_a = program.binary("absolute_a", "and.i32", a, absolute_mask)
    absolute_b = program.binary("absolute_b", "and.i32", b, absolute_mask)
    absolute_c = program.binary("absolute_c", "and.i32", c, absolute_mask)
    product_sign_xor = program.binary("product_sign_xor", "xor.i32", a, b)
    product_sign = program.binary(
        "product_sign", "and.i32", product_sign_xor, sign_mask
    )
    c_sign = program.binary("c_sign", "and.i32", c, sign_mask)

    sign_difference = program.binary("sign_difference", "xor.i32", product_sign, c_sign)
    opposite_sign = program.unary("opposite_sign", "cmp.nez.i32", sign_difference)
    a_zero = program.unary("a_zero", "cmp.eqz.i32", absolute_a)
    b_zero = program.unary("b_zero", "cmp.eqz.i32", absolute_b)
    c_zero = program.unary("c_zero", "cmp.eqz.i32", absolute_c)
    product_zero = program.binary("product_zero", "or.i32", a_zero, b_zero)

    # Resolve exceptional inputs while the original words are live. NaNs
    # override infinity cases with the first operand's quieted payload.
    a_special = program.binary("a_special", "cmp.uge.i32", absolute_a, infinity)
    b_special = program.binary("b_special", "cmp.uge.i32", absolute_b, infinity)
    c_special = program.binary("c_special", "cmp.uge.i32", absolute_c, infinity)
    product_special = program.binary("product_special", "or.i32", a_special, b_special)
    any_nonfinite = program.binary(
        "any_nonfinite", "or.i32", product_special, c_special
    )
    bypass = program.binary("bypass", "or.i32", any_nonfinite, product_zero)
    opposite_infinities = program.binary(
        "opposite_infinities", "and.i32", c_special, opposite_sign
    )
    invalid = program.binary("invalid", "or.i32", product_zero, opposite_infinities)
    canonical_nan = program.binary("canonical_nan", "or.i32", infinity, quiet_bit)
    signed_infinity = program.binary(
        "signed_infinity", "or.i32", product_sign, infinity
    )
    infinite_product = program.select(
        "infinite_product", canonical_nan, signed_infinity, invalid
    )
    opposite_zeros = program.binary("opposite_zeros", "and.i32", c_zero, opposite_sign)
    zero_product_sum = program.select("zero_product_sum", zero, c, opposite_zeros)
    special_result = program.select(
        "nonfinite_result", infinite_product, zero_product_sum, product_special
    )
    for name, operand, absolute in (
        ("c", c, absolute_c),
        ("b", b, absolute_b),
        ("a", a, absolute_a),
    ):
        nan = program.binary(f"{name}_nan", "cmp.ult.i32", infinity, absolute)
        quiet = program.binary(f"quiet_{name}", "or.i32", operand, quiet_bit)
        special_result = program.select(
            f"{name}_nan_selected", quiet, special_result, nan
        )

    (
        (a_significand, a_exponent),
        (b_significand, b_exponent),
        (c_significand, c_exponent),
    ) = _normalize_f32_operands(
        program,
        (
            ("a", absolute_a),
            ("b", absolute_b),
            ("c", absolute_c),
        ),
    )
    product_high, product_low = _multiply_f32_significands(
        program, a_significand, b_significand
    )

    # Normalize the exact 48-bit product and the 24-bit addend into a shared
    # two-limb fixed-point domain whose leading bit is bit 62. This leaves 39
    # low bits below the final binary32 significand for exact cancellation and
    # one final round-to-nearest-even operation.
    product_wide = program.binary(
        "product_wide",
        "lshl.i32",
        product_high,
        program.constant("shift_right_15", -15),
    )
    product_shift = program.binary(
        "product_shift", "sub.i32", program.constant("shift_left_16", 16), product_wide
    )
    cross_shift = program.add_immediate("cross_shift", product_shift, -32)
    shifted_high = program.binary(
        "shifted_high", "lshl.i32", product_high, product_shift
    )
    cross = program.binary("cross", "lshl.i32", product_low, cross_shift)
    normalized_product = (
        program.binary("normalized_product_high", "or.i32", shifted_high, cross),
        program.binary(
            "normalized_product_low", "lshl.i32", product_low, product_shift
        ),
    )
    product_exponent_sum = program.binary(
        "product_exponent_sum", "add.i32", a_exponent, b_exponent
    )
    product_exponent_base = program.add_immediate(
        "product_exponent_base", product_exponent_sum, -127
    )
    product_exponent = program.binary(
        "product_exponent", "add.i32", product_exponent_base, product_wide
    )

    c_high = program.binary(
        "c_high", "lshl.i32", c_significand, program.constant("shift_left_7", 7)
    )
    addend_high = program.select("nonzero_c_high", zero, c_high, c_zero)
    c_exponent = program.select(
        "nonzero_c_exponent", disabled_exponent, c_exponent, c_zero
    )

    # The addend's low limb is zero. It can exceed the product in an
    # exponent tie only when its high limb does. Comparing the signed
    # exponent difference with that one-bit tiebreak covers both cases.
    delta = program.binary("exponent_delta", "sub.i32", product_exponent, c_exponent)
    high_less = program.binary(
        "high_less", "cmp.ult.i32", normalized_product[0], addend_high
    )
    exchange = program.binary("exchange", "cmp.slt.i32", delta, high_less)
    exchange_mask = program.binary("exchange_mask", "sub.i32", zero, exchange)
    high_difference = program.binary(
        "high_difference", "xor.i32", normalized_product[0], addend_high
    )
    high_exchange = program.binary(
        "high_exchange", "and.i32", high_difference, exchange_mask
    )
    low_exchange = program.binary(
        "low_exchange", "and.i32", normalized_product[1], exchange_mask
    )
    large_significand = (
        program.binary(
            "large_significand_high", "xor.i32", normalized_product[0], high_exchange
        ),
        program.binary(
            "large_significand_low", "xor.i32", normalized_product[1], low_exchange
        ),
    )
    small_significand = (
        program.binary("small_significand_high", "xor.i32", addend_high, high_exchange),
        low_exchange,
    )
    large_exponent = program.select(
        "large_exponent", c_exponent, product_exponent, exchange
    )
    large_sign = program.select("large_sign", c_sign, product_sign, exchange)
    exponent_difference = program.unary("exponent_difference", "abs.i32", delta)
    aligned_small = _align_f32_significand(
        program, *small_significand, exponent_difference
    )

    # For opposite signs the larger magnitude wins. Complementing it before
    # and after the add computes large - small with the same carry chain:
    # ~(~large + small) = large - small in two's complement.
    complement = program.binary("complement", "sub.i32", zero, opposite_sign)
    large_high = program.binary(
        "large_high", "xor.i32", large_significand[0], complement
    )
    large_low = program.binary("large_low", "xor.i32", large_significand[1], complement)
    sum_high, sum_low = _add_u64(program, "sum", (large_high, large_low), aligned_small)
    high = program.binary("high", "xor.i32", sum_high, complement)
    low = program.binary("low", "xor.i32", sum_low, complement)

    # Move the leading one to bit 63. Selecting the leading word first
    # covers a carry into bit 63 and deep cancellation with the same shift.
    upper = program.select("upper", high, low, high)
    lower = program.select("lower", low, zero, high)
    low_exponent = program.add_immediate("low_exponent", large_exponent, -32)
    word_exponent = program.select("word_exponent", large_exponent, low_exponent, high)
    one = program.constant("normalize_sum_one", 1)
    # A zero sum needs no particular exponent. Setting bit zero for its
    # leading-zero count keeps every scalar shift in [0, 31].
    count_input = program.binary("count_input", "or.i32", upper, one)
    shift = program.unary("normalize_sum_shift", "clz.i32", count_input)
    exponent_field = program.binary("exponent_field", "sub.i32", word_exponent, shift)
    upper_bits = program.binary("upper_bits", "lshl.i32", upper, shift)
    lower_half = program.binary(
        "lower_half", "lshl.i32", lower, program.constant("normalize_sum_right_one", -1)
    )
    cross_shift = program.add_immediate("normalize_sum_cross_shift", shift, -31)
    cross_bits = program.binary("cross_bits", "lshl.i32", lower_half, cross_shift)
    normalized_high = program.binary(
        "normalized_high", "or.i32", upper_bits, cross_bits
    )
    normalized_low = program.binary("normalized_low", "lshl.i32", lower, shift)

    # Cancellation is complete. Keep bits [63:38] and fold everything
    # below them into the low sticky bit before the sole binary32 rounding.
    leading = program.binary(
        "leading",
        "lshl.i32",
        normalized_high,
        program.constant("round_shift_right_6", -6),
    )
    discarded_high = program.binary(
        "discarded_high",
        "lshl.i32",
        normalized_high,
        program.constant("round_shift_left_26", 26),
    )
    discarded = program.binary("discarded", "or.i32", discarded_high, normalized_low)
    sticky = program.unary("sticky", "cmp.nez.i32", discarded)
    significand = program.binary("significand", "or.i32", leading, sticky)
    magnitude = _round_f32_magnitude(program, significand, exponent_field)
    signed_result = program.binary("signed_result", "or.i32", large_sign, magnitude)
    sum_zero = program.unary("sum_zero", "cmp.eqz.i32", upper)
    exact_cancellation = program.binary(
        "exact_cancellation", "and.i32", opposite_sign, sum_zero
    )
    finite_result = program.select(
        "finite_result", zero, signed_result, exact_cancellation
    )

    program.select(None, special_result, finite_result, bypass)

    return tuple(program.emits)


_F32_MULTIPLY_EMITS = emit_f32_multiply()
_F32_FMA_EMITS = _f32_fma_emits()

AIE2P_F32_RULES = (
    _f32_arcp_reciprocal_rule(),
    _f32_arcp_div_rule(),
    _f32_extremum_rule(scalar_arithmetic.scalar_minimumf, "minimum", "ieee"),
    _f32_extremum_rule(scalar_arithmetic.scalar_maximumf, "maximum", "ieee"),
    _f32_extremum_rule(scalar_arithmetic.scalar_minnumf, "minimum", "number"),
    _f32_extremum_rule(scalar_arithmetic.scalar_maxnumf, "maximum", "number"),
    _f32_clamp_rule("ordered"),
    _f32_clamp_rule("number"),
    _f32_clamp_rule("ieee"),
    _f32_integral_rule(
        scalar_math.scalar_roundevenf,
        _emit_roundeven_f32_to_i32,
        "exact_binary32_roundeven",
    ),
    _f32_integral_rule(
        scalar_math.scalar_truncf,
        _emit_trunc_f32_to_i32,
        "exact_binary32_trunc",
    ),
    DescriptorRule(
        source_op=scalar_arithmetic.scalar_mulf,
        descriptor=_descriptor("amd.xdna.aie2p.select.nonzero.i32"),
        guards=tuple(
            Guard.value_type(field, _F32) for field in ("lhs", "rhs", "result")
        ),
        emit=_F32_MULTIPLY_EMITS,
        report_key="exact_binary32",
    ),
    DescriptorRule(
        source_op=scalar_math.scalar_fmaf,
        descriptor=_descriptor("amd.xdna.aie2p.select.nonzero.i32"),
        guards=tuple(
            Guard.value_type(field, _F32) for field in ("a", "b", "c", "result")
        ),
        emit=_F32_FMA_EMITS,
        report_key="exact_binary32_fma",
    ),
)
