# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Exactness tests for scalar and vector doubleword recipes on AIE2P."""

import random
from collections.abc import Iterable

import pytest

from loom.dialect.scalar import arithmetic as scalar_arithmetic
from loom.dialect.scalar import bitwise as scalar_bitwise
from loom.dialect.scalar import comparison as scalar_comparison
from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie2p.contracts.i64 import AIE2P_I64_RULES
from loom.target.contracts import (
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterCopy,
    EmitRegisterSlice,
    GuardKind,
    ValueRef,
)

_U32_MASK = 2**32 - 1
_U64_MASK = 2**64 - 1
_I64_UNSIGNED_DIVISION_DIVISORS = (
    1,
    2,
    3,
    2**24 - 1,
    2**31 - 1,
    2**31,
    2**31 + 1,
    2**32 - 1,
)
_I64_UNSIGNED_DIVISION_OPS = (
    scalar_arithmetic.scalar_divui,
    scalar_arithmetic.scalar_remui,
    scalar_arithmetic.scalar_divremui,
)


def _u32(value: int) -> int:
    return value & _U32_MASK


def _s32(value: int) -> int:
    value = _u32(value)
    return value if value < 2**31 else value - 2**32


def _split_i64(value: int) -> tuple[int, int]:
    value &= _U64_MASK
    return value & _U32_MASK, value >> 32


def _join_i64(value: tuple[int, int]) -> int:
    return value[0] | (value[1] << 32)


def _logical_shift(value: int, amount: int) -> int:
    amount = _s32(amount)
    assert -32 <= amount < 32
    if amount < 0:
        return value >> (-amount & 31)
    return _u32(value << amount)


def _evaluate_rule(
    rule: DescriptorRule, lhs: int, rhs: int, result_name: str = "result"
) -> int:
    values: dict[ValueRef, int | tuple[int, int]] = {
        ValueRef.operand("lhs"): _split_i64(lhs),
        ValueRef.operand("rhs"): _split_i64(rhs),
    }
    carry_state = 0
    for emit in rule.emit:
        if isinstance(emit, EmitRegisterSlice):
            source = values[emit.source]
            assert isinstance(source, tuple)
            assert emit.unit_count == 1
            values[emit.result] = source[emit.unit_offset]
            continue
        if isinstance(emit, EmitRegisterConcat):
            assert len(emit.sources) == 2
            low = values[emit.sources[0]]
            high = values[emit.sources[1]]
            assert isinstance(low, int)
            assert isinstance(high, int)
            values[emit.result] = (_u32(low), _u32(high))
            continue
        assert isinstance(emit, EmitDescriptorOp)
        operands = {name: values[ref] for name, ref in emit.operands.items()}
        assert all(isinstance(value, int) for value in operands.values())
        semantic_tag = emit.descriptor.semantic_tag
        result = 0
        if semantic_tag == "integer.const.i32":
            result = emit.immediates["i"]
            assert isinstance(result, int)
        elif semantic_tag == "integer.and.i32":
            result = operands["s0"] & operands["s1"]
        elif semantic_tag == "integer.or.i32":
            result = operands["s0"] | operands["s1"]
        elif semantic_tag == "integer.xor.i32":
            result = operands["s0"] ^ operands["s1"]
        elif semantic_tag == "integer.extend.unsigned.i16":
            result = operands["s0"] & 0xFFFF
        elif semantic_tag == "integer.mul.i32":
            result = operands["s0"] * operands["s1"]
        elif semantic_tag == "integer.madd.i32":
            result = operands["a0"] + operands["s0"] * operands["s1"]
        elif semantic_tag in (
            "integer.add.i32",
            "integer.add.carry_out.i32",
            "integer.add.carry_in_out.i32",
        ):
            rhs_value = (
                emit.immediates["imm"] if "imm" in emit.immediates else operands["s1"]
            )
            assert isinstance(rhs_value, int)
            result = operands["s0"] + rhs_value + operands.get("carry_in", 0)
            carry_state = int(result > _U32_MASK)
            if "carry_out" in emit.results:
                values[emit.results["carry_out"]] = carry_state
        elif semantic_tag in (
            "integer.sub.i32",
            "integer.sub.borrow_out.i32",
            "integer.sub.borrow_in_out.i32",
        ):
            result = operands["s0"] - operands["s1"] - operands.get("carry_in", 0)
            carry_state = int(result < 0)
            if "carry_out" in emit.results:
                values[emit.results["carry_out"]] = carry_state
        elif semantic_tag == "integer.lshl.i32":
            result = _logical_shift(operands["s0"], operands["s1"])
        elif semantic_tag == "integer.ashl.i32":
            result = _logical_shift(_s32(operands["s0"]), operands["s1"])
        elif semantic_tag == "integer.cmp.eq.i32":
            result = int(operands["s0"] == operands["s1"])
        elif semantic_tag == "integer.cmp.ne.i32":
            result = int(operands["s0"] != operands["s1"])
        elif semantic_tag == "integer.cmp.slt.i32":
            result = int(_s32(operands["s0"]) < _s32(operands["s1"]))
        elif semantic_tag == "integer.cmp.ult.i32":
            result = int(operands["s0"] < operands["s1"])
        elif semantic_tag == "integer.cmp.uge.i32":
            result = int(operands["s0"] >= operands["s1"])
        elif semantic_tag == "integer.select.nonzero.i32":
            result = operands["s0"] if operands["s2"] else operands["s1"]
        elif semantic_tag in (
            "register.move.to.division-state",
            "register.move.from.division-state",
        ):
            result = operands["src"]
        elif semantic_tag == "register.move.carry-to-scalar":
            result = carry_state
        elif semantic_tag == "integer.divide.step.unsigned.i32":
            state = operands["sd"]
            remainder = _u32((operands["s0"] << 1) | (state >> 31))
            state = _u32(state << 1)
            if remainder >= operands["s1"]:
                remainder -= operands["s1"]
                state |= 1
            values[emit.results["d0"]] = _u32(remainder)
            values[emit.results["sd_out"]] = state
            continue
        else:
            raise AssertionError(f"unsupported recipe operation {semantic_tag}")
        data_results = [
            ref for name, ref in emit.results.items() if name != "carry_out"
        ]
        assert len(data_results) == 1
        values[data_results[0]] = _u32(result)

    result = values[ValueRef.result(result_name)]
    if isinstance(result, tuple):
        return _join_i64(result)
    return result


def _pack(lanes: Iterable[int], width: int = 64) -> int:
    mask = (1 << width) - 1
    return sum((v & mask) << (width * i) for i, v in enumerate(lanes))


def _unpack(packet: int, width: int) -> tuple[int, ...]:
    mask = (1 << width) - 1
    return tuple((packet >> bit) & mask for bit in range(0, 512, width))


def _evaluate_pair_vector_rule(rule: DescriptorRule, **inputs: int) -> int:
    """Interpret register bits so every instruction chooses its own lane width."""
    values = {ValueRef.operand(field): value for field, value in inputs.items()}
    for emit in rule.emit:
        if isinstance(emit, EmitRegisterCopy):
            values[emit.result] = values[emit.source]
            continue
        if isinstance(emit, EmitRegisterConcat):
            values[emit.result] = _pack((values[v] for v in emit.sources), 32)
            continue
        operands = {name: values[ref] for name, ref in emit.operands.items()}
        tag = emit.descriptor.semantic_tag
        if tag == "integer.const.i32":
            result = _u32(emit.immediates["i"])
        elif tag == "integer.add.i32":
            result = _u32(operands["s0"] + operands["s1"])
        elif tag == "integer.and.i32":
            result = operands["s0"] & operands["s1"]
        elif tag == "integer.or.i32":
            result = operands["s0"] | operands["s1"]
        elif tag == "integer.lshl.i32":
            result = _logical_shift(operands["s0"], operands["s1"])
        elif tag == "integer.and.bits512":
            result = operands["s1"] & operands["s2"]
        elif tag == "integer.or.bits512":
            result = operands["s1"] | operands["s2"]
        elif tag in ("integer.splat.i32x16", "integer.splat.i64x8"):
            width = 64 if "i64" in tag else 32
            result = _pack([operands["src"]] * (512 // width), width)
        elif tag == "integer.sub.i32x16":
            a, b = (_unpack(operands[k], 32) for k in ("s1", "s2"))
            result = _pack((x - y for x, y in zip(a, b, strict=True)), 32)
        elif tag in (
            "integer.cmp.eqz.i16x32.native",
            "integer.cmp.eqz.i32x16.native",
            "integer.cmp.eq.i32x16.low32",
        ):
            width = 16 if "i16" in tag else 32
            result = _pack((x == 0 for x in _unpack(operands["s2"], width)), 1)
        elif tag in (
            "integer.cmp.lt.signed.i32x16.native",
            "integer.cmp.ge.signed.i32x16.native",
            "integer.cmp.ge.unsigned.i32x16.native",
            "integer.cmp.lt.unsigned.i32x16.native",
            "integer.cmp.lt.unsigned.i32x16.low32",
            "integer.cmp.ge.unsigned.i32x16.low32",
        ):
            a, b = (_unpack(operands[k], 32) for k in ("s1", "s2"))
            relation = int.__ge__ if ".ge." in tag else int.__lt__
            convert = _s32 if ".signed." in tag else int
            result = _pack(
                (relation(convert(x), convert(y)) for x, y in zip(a, b, strict=True)), 1
            )
        elif tag in (
            "integer.select.i16x32.native",
            "integer.select.i32x16.mask64",
            "integer.select.i32x16",
        ):
            width = 16 if "i16" in tag else 32
            on_false = _unpack(operands["s1"], width)
            on_true = _unpack(operands["s2"], width)
            result = _pack(
                (
                    on_true[i] if operands["sel"] & (1 << i) else on_false[i]
                    for i in range(512 // width)
                ),
                width,
            )
        elif tag == "integer.predicate.complete.zero.high32":
            result = _u32(operands["storage"])
        else:
            raise AssertionError(f"unsupported pair-vector operation {tag}")
        (output,) = emit.results.values()
        values[output] = result
    return values[ValueRef.result("result")]


def _rule(source_op, *, predicate: str | None = None) -> DescriptorRule:
    candidates = [
        rule
        for rule in AIE2P_I64_RULES
        if isinstance(rule, DescriptorRule)
        and rule.source_op is source_op
        and rule.priority == 0
    ]
    if predicate is not None:
        candidates = [
            rule
            for rule in candidates
            if any(guard.enum_keyword == predicate for guard in rule.guards)
        ]
    assert len(candidates) == 1
    return candidates[0]


def _i64_samples() -> list[tuple[int, int]]:
    edges = (
        0,
        1,
        2,
        2**31 - 1,
        2**31,
        2**32 - 1,
        2**32,
        2**63 - 1,
        2**63,
        2**64 - 1,
    )
    samples = [(lhs, rhs) for lhs in edges for rhs in edges]
    generator = random.Random(0xA1E2_0064)
    samples.extend(
        (generator.getrandbits(64), generator.getrandbits(64)) for _ in range(4096)
    )
    return samples


def _i64_shift_basis() -> tuple[int, ...]:
    single_bits = tuple(1 << bit for bit in range(64))
    return (
        0,
        _U64_MASK,
        *single_bits,
        *(_U64_MASK ^ bit for bit in single_bits),
    )


def _i64_unsigned_division_rules() -> tuple[tuple[DescriptorRule, int], ...]:
    rules: list[tuple[DescriptorRule, int]] = []
    for rule in AIE2P_I64_RULES:
        if not isinstance(rule, DescriptorRule):
            continue
        if rule.source_op not in _I64_UNSIGNED_DIVISION_OPS:
            continue
        divisor_range = next(
            guard for guard in rule.guards if guard.kind is GuardKind.VALUE_I64_RANGE
        )
        assert divisor_range.minimum == 1
        assert isinstance(divisor_range.maximum, int)
        rules.append((rule, divisor_range.maximum))
    assert {(rule.source_op, divisor_maximum) for rule, divisor_maximum in rules} == {
        (operation, divisor_maximum)
        for operation in _I64_UNSIGNED_DIVISION_OPS
        for divisor_maximum in (2**31, 2**32 - 1)
    }
    return tuple(rules)


def _i64_unsigned_division_transition_values(divisor: int) -> tuple[int, ...]:
    quotient_transitions = (
        1,
        2,
        (2**32 - 1) // divisor,
        2**32 // divisor,
        2**32 - 1,
        2**32,
        _U64_MASK // divisor,
    )
    values = {0, _U64_MASK}
    for quotient in quotient_transitions:
        if quotient == 0:
            continue
        threshold = quotient * divisor
        for value in (threshold - 1, threshold, threshold + 1):
            if 0 <= value <= _U64_MASK:
                values.add(value)
    return tuple(sorted(values))


def _i64_unsigned_division_basis() -> list[tuple[int, int]]:
    # Rounding the high-bit divisor up to a half underestimates these
    # exact quotients by one and two, respectively.
    samples = [(0x4000000080000000, 0x80000001), (0x60000000C0000000, 0x80000001)]
    for divisor in _I64_UNSIGNED_DIVISION_DIVISORS:
        samples.extend((1 << bit, divisor) for bit in range(64))
        samples.extend(
            (value, divisor)
            for value in _i64_unsigned_division_transition_values(divisor)
        )
    return list(dict.fromkeys(samples))


def _check_i64_unsigned_division_samples(
    samples: list[tuple[int, int]],
) -> None:
    for rule, divisor_maximum in _i64_unsigned_division_rules():
        for value, divisor in samples:
            if divisor > divisor_maximum:
                continue
            quotient, remainder = divmod(value, divisor)
            if rule.source_op is scalar_arithmetic.scalar_divremui:
                assert _evaluate_rule(rule, value, divisor, "quotient") == quotient
                assert _evaluate_rule(rule, value, divisor, "remainder") == remainder
            else:
                expected = (
                    quotient
                    if rule.source_op is scalar_arithmetic.scalar_divui
                    else remainder
                )
                assert _evaluate_rule(rule, value, divisor) == expected


def _pair_vector_samples() -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    edges = (
        0,
        1,
        2**31 - 1,
        2**31,
        2**32 - 1,
        2**32,
        2**63 - 1,
        2**63,
        2**64 - 1,
    )
    samples = [
        (
            tuple(edges[(offset + lane) % len(edges)] for lane in range(8)),
            tuple(edges[(offset - lane - 1) % len(edges)] for lane in range(8)),
        )
        for offset in range(len(edges))
    ]
    generator = random.Random(0xA1E2_5164)
    samples.extend(
        (
            tuple(generator.getrandbits(64) for _ in range(8)),
            tuple(generator.getrandbits(64) for _ in range(8)),
        )
        for _ in range(256)
    )
    return samples


def test_i64_binary_recipes_are_exact() -> None:
    binary_rules = (
        (_rule(scalar_bitwise.scalar_andi), lambda lhs, rhs: lhs & rhs),
        (_rule(scalar_bitwise.scalar_ori), lambda lhs, rhs: lhs | rhs),
        (_rule(scalar_bitwise.scalar_xori), lambda lhs, rhs: lhs ^ rhs),
        (_rule(scalar_arithmetic.scalar_addi), lambda lhs, rhs: lhs + rhs),
        (_rule(scalar_arithmetic.scalar_subi), lambda lhs, rhs: lhs - rhs),
        (_rule(scalar_arithmetic.scalar_muli), lambda lhs, rhs: lhs * rhs),
    )
    for lhs, rhs in _i64_samples():
        for rule, reference in binary_rules:
            assert _evaluate_rule(rule, lhs, rhs) == reference(lhs, rhs) & _U64_MASK


@pytest.mark.parametrize(
    "source_op", [scalar_bitwise.scalar_ori, scalar_bitwise.scalar_xori]
)
@pytest.mark.parametrize("low_field", ["lhs", "rhs"])
def test_i64_word_join_recipes_are_exact(source_op, low_field: str) -> None:
    rule = next(
        rule
        for rule in AIE2P_I64_RULES
        if isinstance(rule, DescriptorRule)
        and rule.source_op is source_op
        and any(
            guard.kind is GuardKind.VALUE_I64_RANGE and guard.field == low_field
            for guard in rule.guards
        )
    )
    samples = _i64_samples()
    samples.extend((value, value) for value in _i64_shift_basis())
    for low, high in samples:
        low &= _U32_MASK
        high &= _U64_MASK ^ _U32_MASK
        lhs, rhs = (low, high) if low_field == "lhs" else (high, low)
        reference = lhs | rhs if source_op is scalar_bitwise.scalar_ori else lhs ^ rhs
        assert _evaluate_rule(rule, lhs, rhs) == reference


def test_i64_carry_and_borrow_recipes_are_exact() -> None:
    carry_and_borrow_rules = (
        (
            _rule(scalar_arithmetic.scalar_addcarryui),
            "sum",
            "carry",
            lambda lhs, rhs: lhs + rhs,
        ),
        (
            _rule(scalar_arithmetic.scalar_subborrowui),
            "difference",
            "borrow",
            lambda lhs, rhs: lhs - rhs,
        ),
    )
    for lhs, rhs in _i64_samples():
        for rule, value_name, flag_name, reference in carry_and_borrow_rules:
            mathematical_result = reference(lhs, rhs)
            assert _evaluate_rule(rule, lhs, rhs, value_name) == (
                mathematical_result & _U64_MASK
            )
            assert _evaluate_rule(rule, lhs, rhs, flag_name) == int(
                mathematical_result < 0 or mathematical_result > _U64_MASK
            )


def test_i64_unsigned_division_by_word_recipes_are_exact() -> None:
    _check_i64_unsigned_division_samples(_i64_unsigned_division_basis())


@pytest.mark.exhaustive
def test_i64_unsigned_division_by_word_recipes_match_seeded_stress_oracle() -> None:
    generator = random.Random(0xA1E2_D1A1)
    samples = [
        (generator.getrandbits(64), generator.randint(1, 2**32 - 1))
        for _ in range(4096)
    ]
    _check_i64_unsigned_division_samples(samples)


def test_i64_shift_facts_eliminate_the_word_selects() -> None:
    for operation in (
        scalar_bitwise.scalar_shli,
        scalar_bitwise.scalar_shrui,
        scalar_bitwise.scalar_shrsi,
    ):
        rules = [
            rule
            for rule in AIE2P_I64_RULES
            if isinstance(rule, DescriptorRule) and rule.source_op is operation
        ]
        for lower, upper in ((32, 32), (32, 63), (0, 31), (1, 31)):
            best = max(
                (
                    rule
                    for rule in rules
                    if all(
                        guard.minimum <= lower and guard.maximum >= upper
                        for guard in rule.guards
                        if guard.kind == GuardKind.VALUE_I64_RANGE
                    )
                ),
                key=lambda rule: rule.priority,
            )
            instructions = [
                step.descriptor.semantic_tag
                for step in best.emit
                if isinstance(step, EmitDescriptorOp)
            ]
            assert "integer.select.nonzero.i32" not in instructions
            if lower == upper == 32:
                # Only an arithmetic shift needs work beyond the fill literal.
                assert "integer.lshl.i32" not in instructions


def test_i64_shift_recipes_are_exact() -> None:
    references = {
        scalar_bitwise.scalar_shli: lambda value, amount: value << amount,
        scalar_bitwise.scalar_shrui: lambda value, amount: value >> amount,
        scalar_bitwise.scalar_shrsi: lambda value, amount: (
            (value if value < 2**63 else value - 2**64) >> amount
        ),
    }
    rules = [
        rule
        for rule in AIE2P_I64_RULES
        if isinstance(rule, DescriptorRule) and rule.source_op in references
    ]
    # Exercise every count against each independent source bit and dense
    # complements. The additional random values cover interactions at every
    # split-word regime boundary without multiplying them by all 64 counts.
    basis_values = _i64_shift_basis()
    random_values = [lhs for lhs, _ in _i64_samples()[:256]]
    boundary_amounts = (0, 1, 30, 31, 32, 33, 62, 63)
    for rule in rules:
        reference = references[rule.source_op]
        count_range = next(
            (guard for guard in rule.guards if guard.kind == GuardKind.VALUE_I64_RANGE),
            None,
        )
        amounts = range(
            count_range.minimum if count_range else 0,
            count_range.maximum + 1 if count_range else 64,
        )
        for value in basis_values:
            for amount in amounts:
                assert (
                    _evaluate_rule(rule, value, amount)
                    == reference(value, amount) & _U64_MASK
                )
        for value in random_values:
            for amount in boundary_amounts:
                if amount not in amounts:
                    continue
                assert (
                    _evaluate_rule(rule, value, amount)
                    == reference(value, amount) & _U64_MASK
                )


def test_i64_comparison_recipes_are_exact() -> None:
    def signed(value: int) -> int:
        return value if value < 2**63 else value - 2**64

    references = {
        "eq": lambda lhs, rhs: lhs == rhs,
        "ne": lambda lhs, rhs: lhs != rhs,
        "slt": lambda lhs, rhs: signed(lhs) < signed(rhs),
        "sle": lambda lhs, rhs: signed(lhs) <= signed(rhs),
        "sgt": lambda lhs, rhs: signed(lhs) > signed(rhs),
        "sge": lambda lhs, rhs: signed(lhs) >= signed(rhs),
        "ult": lambda lhs, rhs: lhs < rhs,
        "ule": lambda lhs, rhs: lhs <= rhs,
        "ugt": lambda lhs, rhs: lhs > rhs,
        "uge": lambda lhs, rhs: lhs >= rhs,
    }
    rules = {
        predicate: _rule(scalar_comparison.scalar_cmpi, predicate=predicate)
        for predicate in references
    }
    # On equal negative high words the low words still compare unsigned.
    tied = (0x800000007FFFFFFF, 0x8000000080000000, 0x80000000FFFFFFFF)
    samples = _i64_samples() + [(x, y) for x in tied for y in tied]
    for lhs, rhs in samples:
        for predicate, reference in references.items():
            assert _evaluate_rule(rules[predicate], lhs, rhs) == int(
                reference(lhs, rhs)
            )


def test_i64_vector_bitwise_recipes_are_exact() -> None:
    rules = (
        (_rule(vector.vector_andi), int.__and__),
        (_rule(vector.vector_ori), int.__or__),
        (_rule(vector.vector_xori), int.__xor__),
    )
    for lhs_lanes, rhs_lanes in _pair_vector_samples():
        lhs, rhs = _pack(lhs_lanes), _pack(rhs_lanes)
        for rule, operation in rules:
            result = _evaluate_pair_vector_rule(rule, lhs=lhs, rhs=rhs)
            expected = _pack(
                operation(a, b) for a, b in zip(lhs_lanes, rhs_lanes, strict=True)
            )
            assert result == expected


def test_i64_vector_extrema_keep_both_words_of_each_winner() -> None:
    def signed_key(value: int) -> int:
        return value ^ (1 << 63)

    rules = (
        (_rule(vector.vector_minsi), min, signed_key),
        (_rule(vector.vector_maxsi), max, signed_key),
        (_rule(vector.vector_minui), min, int),
        (_rule(vector.vector_maxui), max, int),
    )
    for lhs_lanes, rhs_lanes in _pair_vector_samples():
        lhs, rhs = _pack(lhs_lanes), _pack(rhs_lanes)
        for rule, operation, key in rules:
            result = _evaluate_pair_vector_rule(rule, lhs=lhs, rhs=rhs)
            expected = _pack(
                operation(a, b, key=key)
                for a, b in zip(lhs_lanes, rhs_lanes, strict=True)
            )
            assert result == expected


def test_i64_vector_comparison_recipes_are_exact() -> None:
    def signed(value: int) -> int:
        return value if value < 2**63 else value - 2**64

    references = {
        "eq": lambda lhs, rhs: lhs == rhs,
        "ne": lambda lhs, rhs: lhs != rhs,
        "slt": lambda lhs, rhs: signed(lhs) < signed(rhs),
        "sle": lambda lhs, rhs: signed(lhs) <= signed(rhs),
        "sgt": lambda lhs, rhs: signed(lhs) > signed(rhs),
        "sge": lambda lhs, rhs: signed(lhs) >= signed(rhs),
        "ult": lambda lhs, rhs: lhs < rhs,
        "ule": lambda lhs, rhs: lhs <= rhs,
        "ugt": lambda lhs, rhs: lhs > rhs,
        "uge": lambda lhs, rhs: lhs >= rhs,
    }
    rules = {
        predicate: _rule(vector.vector_cmpi, predicate=predicate)
        for predicate in references
    }
    for lhs_lanes, rhs_lanes in _pair_vector_samples():
        lhs, rhs = _pack(lhs_lanes), _pack(rhs_lanes)
        for predicate, reference in references.items():
            result = _evaluate_pair_vector_rule(rules[predicate], lhs=lhs, rhs=rhs)
            expected = sum(
                reference(lhs, rhs) << lane
                for lane, (lhs, rhs) in enumerate(
                    zip(lhs_lanes, rhs_lanes, strict=True)
                )
            )
            assert result & 0xFF == expected, (
                predicate,
                lhs_lanes,
                rhs_lanes,
                result,
                expected,
            )


def test_pair_vector_select_recipes_preserve_lane_bits() -> None:
    coverage = set()
    true_lanes = tuple(0x0123456789ABCDEF + i * 0x100000007 for i in range(8))
    false_lanes = tuple(0xFEDCBA9876543210 - i * 0x700000001 for i in range(8))
    for rule in AIE2P_I64_RULES:
        if rule.source_op is not vector.vector_select:
            continue
        shape = next(
            guard.type_pattern for guard in rule.guards if guard.field == "result"
        )
        first, last = shape.count_range
        for count in range(first, last + 1):
            coverage.update((element, count) for element in shape.elements)
            for condition in range(256):
                # Bits past the active lanes may contain arbitrary carrier state.
                result = _evaluate_pair_vector_rule(
                    rule,
                    condition=condition | 0xFFFF_FFFF_A5A5_FF00,
                    true_value=_pack(true_lanes),
                    false_value=_pack(false_lanes),
                )
                expected = tuple(
                    true_lanes[i] if condition & (1 << i) else false_lanes[i]
                    for i in range(count)
                )
                assert _unpack(result, 64)[:count] == expected
    assert coverage == {(ty, count) for ty in ("i64", "f64") for count in range(1, 9)}
