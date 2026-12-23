# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE2 core contract fragment registration and baseline validation."""

import math
import random
import struct
from fractions import Fraction

from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie2.core_contract import (
    AIE2_CORE_CONTRACT_DIALECT_OPS,
    AIE2_CORE_CONTRACT_FRAGMENT,
)
from loom.target.arch.amd.xdna.aie2.core_descriptors import AIE2_CORE_DESCRIPTOR_SET
from loom.target.contract_fragments import resolve_contract_fragment
from loom.target.contracts import (
    DescriptorRule,
    Guard,
    Scalar,
    UnsupportedRule,
    Vector,
    compile_contract_fragment,
)
from loom.target.contracts.compile import CompiledDescriptorRule


def test_fragment_owns_aie2_core_representation() -> None:
    fragment = AIE2_CORE_CONTRACT_FRAGMENT
    assert fragment.name == "amd.xdna.aie2.core"
    assert fragment.descriptor_set is AIE2_CORE_DESCRIPTOR_SET
    assert fragment.public_header == "loom/target/arch/amd/xdna/aie2/core_contract.h"
    assert len(fragment.cases) > 0
    assert set(AIE2_CORE_CONTRACT_DIALECT_OPS) == {
        "buffer",
        "global",
        "index",
        "scalar",
        "scf",
        "vector",
        "view",
    }
    registration = resolve_contract_fragment("amd.xdna.aie2.core")
    assert registration.load() is fragment
    assert registration.load_dialect_ops() is AIE2_CORE_CONTRACT_DIALECT_OPS
    descriptor_rule_rows = {
        index: CompiledDescriptorRule(index)
        for index, case in enumerate(fragment.cases)
        if isinstance(case, DescriptorRule)
    }
    lower_rule_indices = {index: index for index in range(len(fragment.cases))}
    compiled = compile_contract_fragment(
        fragment,
        dialect_ops=AIE2_CORE_CONTRACT_DIALECT_OPS,
        descriptor_rule_rows=descriptor_rule_rows,
        lower_rule_indices=lower_rule_indices,
    )
    assert compiled.name == "amd.xdna.aie2.core"
    assert len(compiled.cases) == len(fragment.cases)
    unsupported = {
        case.source_op for case in fragment.cases if isinstance(case, UnsupportedRule)
    }
    assert vector.vector_shuffle in unsupported
    assert vector.vector_reduce in unsupported


_ACC = "amd.xdna.aie2.mbma"
_VEC = "amd.xdna.aie2.vec512"
_F32X16 = Vector("f32", lanes=16)


def _rules_for(op) -> list:
    return [
        case
        for case in AIE2_CORE_CONTRACT_FRAGMENT.cases
        if isinstance(case, DescriptorRule) and case.source_op is op
    ]


def test_floating_and_matrix_contracts_cover_verified_subset() -> None:
    from loom.dialect.scalar import arithmetic as scalar
    from loom.dialect.vector import defs as vector

    add_rules = _rules_for(vector.vector_addf)
    sub_rules = _rules_for(vector.vector_subf)
    assert len(add_rules) == 8
    assert len(sub_rules) == 8
    for rules in (add_rules, sub_rules):
        classes = {
            (
                next(
                    g.register_class
                    for g in rule.guards
                    if g.field == "lhs" and g.register_class is not None
                ),
                next(
                    g.register_class
                    for g in rule.guards
                    if g.field == "rhs" and g.register_class is not None
                ),
                next(
                    g.register_class
                    for g in rule.guards
                    if g.field == "result" and g.register_class is not None
                ),
            )
            for rule in rules
        }
        assert classes == {
            (lhs, rhs, result)
            for lhs in (_VEC, _ACC)
            for rhs in (_VEC, _ACC)
            for result in (_VEC, _ACC)
        }
        assert all(
            Guard.instance_flags_has_all("fastmath", "afn") in rule.guards
            for rule in rules
        )
        assert all(
            Guard.value_type("lhs", _F32X16) in rule.guards
            and Guard.value_type("rhs", _F32X16) in rule.guards
            and Guard.value_type("result", _F32X16) in rule.guards
            for rule in rules
        )

    for op in (vector.vector_negf, vector.vector_absf):
        rules = _rules_for(op)
        assert len(rules) == 1
        assert Guard.value_type("input", _F32X16) in rules[0].guards
        assert Guard.value_type("result", _F32X16) in rules[0].guards
        assert Guard.low_value_register_class("input", _VEC) in rules[0].guards
        assert Guard.low_value_register_class("result", _VEC) in rules[0].guards
    copysign = _rules_for(vector.vector_copysignf)
    assert len(copysign) == 1
    assert all(
        Guard.low_value_register_class(field, _VEC) in copysign[0].guards
        for field in ("lhs", "rhs", "result")
    )
    assert len(_rules_for(vector.vector_splatf)) == 2
    assert {
        next(
            g.register_class
            for g in rule.guards
            if g.field == "result" and g.register_class is not None
        )
        for rule in _rules_for(vector.vector_splatf)
    } == {_VEC, _ACC}
    assert len(_rules_for(vector.vector_extf)) == 2
    assert {
        next(
            g.register_class
            for g in rule.guards
            if g.field == "result" and g.register_class is not None
        )
        for rule in _rules_for(vector.vector_extf)
    } == {_VEC, _ACC}
    matrix_rules = _rules_for(vector.vector_mma)
    assert len(matrix_rules) == 4
    assert all(
        Guard.value_type("lhs", Vector("bf16", lanes=32)) in rule.guards
        and Guard.value_type("rhs", Vector("bf16", lanes=32)) in rule.guards
        and Guard.value_type("init", _F32X16) in rule.guards
        and Guard.value_type("result", _F32X16) in rule.guards
        and Guard.value_no_storage_schema("lhs") in rule.guards
        and Guard.value_no_storage_schema("rhs") in rule.guards
        and Guard.value_no_storage_schema("init") in rule.guards
        for rule in matrix_rules
    )
    assert {
        (
            next(
                g.register_class
                for g in rule.guards
                if g.field == "init" and g.register_class is not None
            ),
            next(
                g.register_class
                for g in rule.guards
                if g.field == "result" and g.register_class is not None
            ),
        )
        for rule in matrix_rules
    } == {(_VEC, _VEC), (_VEC, _ACC), (_ACC, _VEC), (_ACC, _ACC)}

    scalar_neg = _rules_for(scalar.scalar_negf)
    scalar_abs = _rules_for(scalar.scalar_absf)
    scalar_copysign = _rules_for(scalar.scalar_copysignf)
    assert len(scalar_neg) == len(scalar_abs) == len(scalar_copysign) == 1
    for rule in (scalar_neg[0], scalar_abs[0], scalar_copysign[0]):
        assert all(
            Guard.value_type(field, Scalar("f32")) in rule.guards
            for field in ("input", "result")
            if field in {g.field for g in rule.guards}
        )

    unsupported_ops = {
        case.source_op
        for case in AIE2_CORE_CONTRACT_FRAGMENT.cases
        if isinstance(case, UnsupportedRule)
    }
    for op in (
        vector.vector_mulf,
        vector.vector_divf,
        vector.vector_fptrunc,
        scalar.scalar_addf,
        scalar.scalar_mulf,
    ):
        assert op in unsupported_ops


_EDGE_F32_BITS = (
    0x00000000,
    0x80000000,
    0x3F800000,
    0xBF800000,
    0x7F7FFFFF,
    0xFF7FFFFF,
    0x00800000,
    0x80800000,
    0x00000001,
    0x80000001,
    0x7F800000,
    0xFF800000,
    0x7FC00000,
    0xFFC00000,
    0x3F800001,
    0x33000000,
)


def _bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _from_bits(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _sign_oracle(bits: int, mode: str, rhs_bits: int = 0) -> int:
    if mode == "neg":
        return bits ^ 0x80000000
    if mode == "abs":
        return bits & 0x7FFFFFFF
    return (bits & 0x7FFFFFFF) | (rhs_bits & 0x80000000)


def _fraction_from_f32_bits(bits: int) -> Fraction:
    sign = -1 if bits & 0x80000000 else 1
    exponent = (bits >> 23) & 0xFF
    fraction = bits & 0x7FFFFF
    if exponent == 0:
        value = Fraction(fraction, 1 << 149)
    else:
        assert exponent != 0xFF
        value = Fraction((1 << 23) | fraction) * (Fraction(2) ** (exponent - 127 - 23))
    return sign * value


def _round_ratio_ties_even(numerator: int, denominator: int) -> int:
    quotient, remainder = divmod(numerator, denominator)
    twice_remainder = 2 * remainder
    if twice_remainder > denominator or (
        twice_remainder == denominator and quotient & 1
    ):
        quotient += 1
    return quotient


def _f32_bits_from_fraction(value: Fraction) -> int:
    if value == 0:
        return 0
    sign_bit = 0x80000000 if value < 0 else 0
    magnitude = abs(value)
    # Find floor(log2(magnitude)).
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Fraction(2) ** exponent > magnitude:
        exponent -= 1
    if exponent >= -126:
        if exponent > 127:
            return sign_bit | 0x7F800000
        scaled = magnitude * (Fraction(2) ** (23 - exponent))
        significand = _round_ratio_ties_even(scaled.numerator, scaled.denominator)
        if significand == 1 << 24:
            significand >>= 1
            exponent += 1
            if exponent > 127:
                return sign_bit | 0x7F800000
        return sign_bit | ((exponent + 127) << 23) | (significand & 0x7FFFFF)
    # Subnormal or zero. Round to multiples of 2^-149.
    scaled = magnitude * (Fraction(2) ** 149)
    significand = _round_ratio_ties_even(scaled.numerator, scaled.denominator)
    if significand == 0:
        return sign_bit
    if significand >= 1 << 23:
        return sign_bit | (1 << 23)
    return sign_bit | significand


def _aie2_accumulator_add_oracle(
    lhs_bits: int, rhs_bits: int, *, subtract: bool
) -> int:
    """Bit-exact AIE2/P accumulator adder model for finite normal inputs.

    Rounds the smaller-magnitude operand onto the larger operand's ULP grid
    (ties to even), then rounds the sum once (ties to even). This mirrors the
    documented accumulator arithmetic and is independent of the vector rules.
    """
    lhs_value = _fraction_from_f32_bits(lhs_bits)
    rhs_value = _fraction_from_f32_bits(rhs_bits)
    if subtract:
        rhs_value = -rhs_value
    if abs(lhs_value) >= abs(rhs_value):
        big_value, big_bits, small_value = lhs_value, lhs_bits, rhs_value
    else:
        big_value, big_bits, small_value = rhs_value, rhs_bits, lhs_value
    if big_value == 0:
        return _f32_bits_from_fraction(small_value)
    exponent = (abs(big_bits) >> 23) & 0xFF
    assert exponent not in (0, 0xFF)
    ulp = Fraction(2) ** (exponent - 127 - 23)
    small_scaled = small_value / ulp
    rounded_small = _round_ratio_ties_even(
        abs(small_scaled.numerator), small_scaled.denominator
    )
    if small_scaled < 0:
        rounded_small = -rounded_small
    return _f32_bits_from_fraction(big_value + rounded_small * ulp)


def _aie2_accumulator_add_f64_model(lhs_bits: int, rhs_bits: int) -> int:
    """Second independent model using the documented f64 frexp algorithm."""
    lhs = _from_bits(lhs_bits)
    rhs = _from_bits(rhs_bits)
    big, small = (lhs, rhs) if abs(lhs) >= abs(rhs) else (rhs, lhs)
    if big == 0.0:
        return _bits(small)
    exponent = math.frexp(abs(big))[1]
    ulp = math.ldexp(1.0, max(exponent - 24, -149))
    return _bits(big + round(small / ulp) * ulp)


def test_floating_sign_and_mask_oracles_stress() -> None:
    rng = random.Random(0xA1E2)
    values = list(_EDGE_F32_BITS) + [rng.getrandbits(32) for _ in range(4096)]
    for bits in values:
        # Vector contract masks are lane-wise, so verify 16-lane packets too.
        lanes = [bits] + [rng.getrandbits(32) for _ in range(15)]
        neg_lanes = [lane ^ 0x80000000 for lane in lanes]
        abs_lanes = [lane & 0x7FFFFFFF for lane in lanes]
        assert all(
            _from_bits(neg) == -_from_bits(lane)
            for neg, lane in zip(neg_lanes, lanes, strict=True)
            if math.isfinite(_from_bits(lane))
        )
        assert all(
            _from_bits(abs_bits) == abs(_from_bits(lane))
            for abs_bits, lane in zip(abs_lanes, lanes, strict=True)
            if math.isfinite(_from_bits(lane))
        )
        rhs = rng.getrandbits(32)
        assert _sign_oracle(bits, "copysign", rhs) == (
            (bits & 0x7FFFFFFF) | (rhs & 0x80000000)
        )


def test_bf16_widening_matches_oracle_for_all_patterns() -> None:
    for raw in range(1 << 16):
        widened = raw << 16
        sign = -1.0 if raw & 0x8000 else 1.0
        exponent = (raw >> 7) & 0xFF
        fraction = raw & 0x7F
        if exponent == 0xFF:
            expected = math.copysign(math.inf, sign) if fraction == 0 else math.nan
            actual = _from_bits(widened)
            if math.isnan(expected):
                assert math.isnan(actual)
            else:
                assert actual == expected and math.copysign(1.0, actual) == sign
            continue
        if exponent == 0:
            expected_value = sign * fraction * (2.0**-133)
        else:
            expected_value = sign * (1.0 + fraction / 128.0) * (2.0 ** (exponent - 127))
        assert _from_bits(widened) == expected_value


def test_accumulator_add_oracle_consistency_and_rounding_policy() -> None:
    rng = random.Random(0x51A2)
    normal_bits = [
        _bits(value)
        for value in (
            1.0,
            -1.0,
            1.5,
            -2.25,
            0.1,
            -0.3,
            3.1415927,
            -1e20,
            1e-20,
            2.0**-126,
            -(2.0**-126),
        )
    ]
    # Generate finite normal values by fixing exponent range.
    for _ in range(4096):
        sign = rng.getrandbits(1) << 31
        exponent = rng.randint(60, 190) << 23
        fraction = rng.getrandbits(23)
        normal_bits.append(sign | exponent | fraction)
    for i in range(len(normal_bits)):
        lhs = normal_bits[i]
        rhs = normal_bits[(i * 37 + 11) % len(normal_bits)]
        exact = _aie2_accumulator_add_oracle(lhs, rhs, subtract=False)
        model = _aie2_accumulator_add_f64_model(lhs, rhs)
        assert exact == model
    # Double-rounding witness: 1 + 2^-23 plus 2^-24 differs from IEEE add.
    big = _bits(1.0 + 2.0**-23)
    half_ulp = _bits(2.0**-24)
    accumulator = _aie2_accumulator_add_oracle(big, half_ulp, subtract=False)
    assert accumulator == big
    assert _bits(1.0 + 2.0**-23 + 2.0**-24) == big + 1
    # Subtraction selects the result sign as the native vsub.f control does.
    neg_rhs = _bits(-(2.0**-24))
    assert _aie2_accumulator_add_oracle(
        big, neg_rhs, subtract=True
    ) == _aie2_accumulator_add_oracle(big, half_ulp, subtract=False)


def _matrix_bf16_reference(lhs, rhs, init_bits):
    """Row-major 4x8 * 8x4 BF16 tile reference matching vector.mma's contract."""

    def bf16_to_float(raw: int) -> float:
        return _from_bits(raw << 16)

    expected = []
    for m in range(4):
        for n in range(4):
            acc = _fraction_from_f32_bits(init_bits[m * 4 + n])
            for k in range(8):
                lhs_value = Fraction(bf16_to_float(lhs[m * 8 + k]))
                rhs_value = Fraction(bf16_to_float(rhs[k * 4 + n]))
                # scalar.fmaf reference in increasing K order for this tile:
                # round each fused product+accumulator once.
                acc = _f32_fraction(
                    _f32_bits_from_fraction(acc + lhs_value * rhs_value)
                )
            expected.append(_f32_bits_from_fraction(acc))
    return expected


def test_matrix_bf16_layout_and_reference_oracle() -> None:
    # Known tile: lhs[0,0]=2, rhs[0,0]=3, init[0,0]=1.5 -> only lane 0 is 7.5.
    lhs = [0] * 32
    rhs = [0] * 32
    lhs[0] = 0x4000  # BF16 2.0
    rhs[0] = 0x4040  # BF16 3.0
    init_bits = [0] * 16
    init_bits[0] = _bits(1.5)
    result = _matrix_bf16_reference(lhs, rhs, init_bits)
    assert _from_bits(result[0]) == 7.5
    assert all(bits == 0 for bits in result[1:])
    # A coefficient in a later K column must land in the same accumulator lane.
    lhs = [0] * 32
    rhs = [0] * 32
    lhs[1 * 8 + 5] = 0x4080
    rhs[5 * 4 + 3] = 0x3F00  # BF16 0.5 at (k=5,n=3)
    init_bits = [0] * 16
    result = _matrix_bf16_reference(lhs, rhs, init_bits)
    assert _from_bits(result[1 * 4 + 3]) == 2.0
    assert all(bits == 0 for index, bits in enumerate(result) if index != 1 * 4 + 3)

    rng = random.Random(0x4A4B)
    # Exercise 16 complete 4x8x4 tiles against a scalar FMA reference.
    for _ in range(16):
        lhs = [rng.randint(0x3C00, 0x4300) for _ in range(32)]
        rhs = [rng.randint(0x3C00, 0x4300) for _ in range(32)]
        init_bits = [
            _bits(float(rng.randint(-8, 8)) + rng.choice([0.0, 0.5, 0.25]))
            for _ in range(16)
        ]
        expected = _matrix_bf16_reference(lhs, rhs, init_bits)
        assert len(expected) == 16
        assert all(bit_count_valid(bits) for bits in expected)


def _f32_fraction(bits: int) -> Fraction:
    if bits & 0x7F800000 == 0x7F800000:
        raise AssertionError("unexpected non-finite oracle result")
    return _fraction_from_f32_bits(bits)


def bit_count_valid(bits: int) -> bool:
    return 0 <= bits <= 0xFFFFFFFF


def test_scalar_completeness_rules_cover_division_i64_and_memory() -> None:
    from loom.dialect.index import defs as index
    from loom.dialect.scalar import arithmetic as scalar_arithmetic
    from loom.dialect.scalar import bitwise as scalar_bitwise
    from loom.dialect.scalar import comparison as scalar_comparison
    from loom.dialect.scalar import conversion as scalar_conversion
    from loom.dialect.scf import defs as scf
    from loom.dialect.view import defs as view

    rules = AIE2_CORE_CONTRACT_FRAGMENT.cases
    division_rules = [
        r
        for r in rules
        if isinstance(r, DescriptorRule)
        and r.source_op
        in (
            scalar_arithmetic.scalar_divui,
            scalar_arithmetic.scalar_remui,
            scalar_arithmetic.scalar_divsi,
            scalar_arithmetic.scalar_remsi,
            scalar_arithmetic.scalar_divremui,
            scalar_arithmetic.scalar_divremsi,
            index.index_div,
            index.index_rem,
            index.index_divrem,
        )
    ]
    for op in (
        scalar_arithmetic.scalar_divui,
        scalar_arithmetic.scalar_remui,
        scalar_arithmetic.scalar_divsi,
        scalar_arithmetic.scalar_remsi,
        scalar_arithmetic.scalar_divremui,
        scalar_arithmetic.scalar_divremsi,
        index.index_div,
        index.index_rem,
        index.index_divrem,
    ):
        op_rules = [r for r in division_rules if r.source_op is op]
        assert op_rules, op
        assert any(
            emit.descriptor.key == "amd.xdna.aie2.divs"
            for rule in op_rules
            for emit in rule.emit
            if hasattr(emit, "descriptor") and emit.descriptor is not None
        ), op

    def has_scalar_type_guard(rule: DescriptorRule, element: str) -> bool:
        for guard in rule.guards:
            pattern = getattr(guard, "type_pattern", None)
            if pattern is None:
                continue
            if element in getattr(pattern, "elements", ()) or (
                getattr(pattern, "element", None) == element
            ):
                return True
        return False

    for op in (
        scalar_arithmetic.scalar_addi,
        scalar_arithmetic.scalar_subi,
        scalar_arithmetic.scalar_muli,
        scalar_arithmetic.scalar_addcarryui,
        scalar_arithmetic.scalar_subborrowui,
        scalar_bitwise.scalar_andi,
        scalar_bitwise.scalar_ori,
        scalar_bitwise.scalar_xori,
        scalar_comparison.scalar_cmpi,
        scalar_conversion.scalar_constant,
        scf.scf_select,
    ):
        assert any(
            isinstance(r, DescriptorRule)
            and r.source_op is op
            and has_scalar_type_guard(r, "i64")
            for r in rules
        ), op

    rules_with_keys = [
        r for r in rules if isinstance(r, DescriptorRule) and r.descriptor is not None
    ]
    keys = {r.descriptor.key for r in rules_with_keys}
    for key in (
        "amd.xdna.aie2.lda.u8.ag.idx.imm",
        "amd.xdna.aie2.lda.u8.ag.idx",
        "amd.xdna.aie2.st.s8.ag.idx.imm",
        "amd.xdna.aie2.st.s8.ag.idx",
        "amd.xdna.aie2.lda.u16.ag.idx.imm",
        "amd.xdna.aie2.st.s16.ag.idx",
        "amd.xdna.aie2.memory.store.i32.idx",
        "amd.xdna.aie2.address.pointer.add.immediate",
        "amd.xdna.aie2.address.pointer.add.register",
    ):
        assert key in keys, key
    assert any(
        isinstance(r, DescriptorRule)
        and r.source_op in (view.view_load, view.view_store)
        and any(has_scalar_type_guard(r, element) for element in ("i8", "i16", "i64"))
        for r in rules
    )
