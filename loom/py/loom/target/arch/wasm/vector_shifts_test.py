# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import pytest

from loom.target.arch.wasm.contracts import WASM_CORE_SIMD128_CONTRACT_FRAGMENT
from loom.target.contracts import (
    DescriptorRule,
    EmitDescriptorOp,
    GuardKind,
    ValueProject,
    ValueProjectKind,
    ValueRef,
)

ScalarOrVector = int | tuple[int, ...]
_OPERATIONS = {"vector.shli": "shl", "vector.shrsi": "shr_s", "vector.shrui": "shr_u"}


def _rules():
    for rule in WASM_CORE_SIMD128_CONTRACT_FRAGMENT.cases:
        if isinstance(rule, DescriptorRule) and rule.source_op.name in _OPERATIONS:
            yield rule


def _shape(rule: DescriptorRule) -> tuple[int, int, int]:
    packet = next(
        guard.type_pattern
        for guard in rule.guards
        if guard.kind is GuardKind.VALUE_TYPE and guard.field == "result"
    )
    assert packet is not None and packet.kind == "vector"
    assert isinstance(packet.minimum_lanes, int)
    assert isinstance(packet.maximum_lanes, int)
    return int(packet.elements[0][1:]), packet.minimum_lanes, packet.maximum_lanes


def _mask(bit_count: int) -> int:
    return (1 << bit_count) - 1


def _signed(value: int, bit_count: int) -> int:
    value &= _mask(bit_count)
    sign_bit = 1 << (bit_count - 1)
    return value - (1 << bit_count) if value & sign_bit else value


def _reference(operation: str, value: int, count: int, bit_count: int) -> int:
    if operation == "shl":
        result = value << count
    elif operation == "shr_s":
        result = _signed(value, bit_count) >> count
    else:
        assert operation == "shr_u"
        result = value >> count
    return result & _mask(bit_count)


def _input_values(bit_count: int) -> tuple[int, ...]:
    lane_count = 128 // bit_count
    sign = 1 << (bit_count - 1)
    # Even a one-lane tail observes the difference between shr_s and shr_u.
    boundaries = (sign | 1, sign - 1, _mask(bit_count), 0, sign)
    return tuple(boundaries[lane % len(boundaries)] for lane in range(lane_count))


def _project(value: int | ValueProject, count: int) -> int:
    if isinstance(value, int):
        return value
    assert value.kind is ValueProjectKind.EXACT_I64
    assert value.source_value == "rhs"
    return count


def _evaluate(
    rule: DescriptorRule,
    lhs: tuple[int, ...],
    rhs: tuple[int, ...],
    count: int,
) -> tuple[int, ...]:
    bit_count, _, _ = _shape(rule)
    lane_mask = _mask(bit_count)
    values: dict[ValueRef, ScalarOrVector] = {
        ValueRef.operand("lhs"): lhs,
        ValueRef.operand("rhs"): rhs,
        ValueRef.uniform_element_origin_operand("rhs"): count,
        ValueRef.exact_uniform_element_origin_operand("rhs"): count,
    }
    for emit in rule.emit:
        assert isinstance(emit, EmitDescriptorOp)
        key = emit.descriptor.key.removeprefix("wasm.")
        operands = {name: values[value] for name, value in emit.operands.items()}
        if key == "i32.const":
            result: ScalarOrVector = _project(emit.immediates["i32_value"], count)
        elif key == "v128.const":
            bits = emit.immediates["lo64"] | (emit.immediates["hi64"] << 64)
            result = tuple(
                (bits >> (lane * bit_count)) & lane_mask
                for lane in range(128 // bit_count)
            )
        elif key == "i32.wrap_i64":
            scalar = operands["input"]
            assert isinstance(scalar, int)
            result = scalar & _mask(32)
        elif ".extract_lane" in key:
            source = operands["source"]
            assert isinstance(source, tuple)
            result = source[emit.immediates["lane"]]
        elif key in ("i32.extend8_s", "i32.extend16_s"):
            value = operands["input"]
            assert isinstance(value, int)
            result = _signed(value, 8 if key == "i32.extend8_s" else 16) & _mask(32)
        elif key == "i32.and":
            left = operands["lhs"]
            right = operands["rhs"]
            assert isinstance(left, int) and isinstance(right, int)
            result = left & right
        elif key.endswith((".splat", ".replace_lane")):
            value = operands["value"]
            assert isinstance(value, int)
            if key.endswith(".splat"):
                result = (value & lane_mask,) * len(lhs)
            else:
                dest = operands["dest"]
                assert isinstance(dest, tuple)
                lanes = list(dest)
                lanes[emit.immediates["lane"]] = value & lane_mask
                result = tuple(lanes)
        elif key == "v128.and":
            left = operands["lhs"]
            right = operands["rhs"]
            assert isinstance(left, tuple) and isinstance(right, tuple)
            result = tuple(a & b for a, b in zip(left, right, strict=True))
        elif key.endswith(".eq"):
            left = operands["lhs"]
            right = operands["rhs"]
            assert isinstance(left, tuple) and isinstance(right, tuple)
            result = tuple(
                lane_mask if a == b else 0 for a, b in zip(left, right, strict=True)
            )
        elif key.endswith((".shl", ".shr_s", ".shr_u")):
            carrier, operation = key.split(".")
            if carrier in ("i32", "i64"):
                width = int(carrier[1:])
                value = operands["lhs"]
                shift = operands["rhs"]
                assert isinstance(value, int) and isinstance(shift, int)
                result = _reference(operation, value, shift & (width - 1), width)
            else:
                left = operands["value"]
                shift = operands["count"]
                assert isinstance(left, tuple) and isinstance(shift, int)
                result = tuple(
                    _reference(operation, value, shift & (bit_count - 1), bit_count)
                    for value in left
                )
        else:
            assert key == "v128.bitselect"
            true_values = operands["true_value"]
            false_values = operands["false_value"]
            conditions = operands["condition"]
            assert isinstance(true_values, tuple)
            assert isinstance(false_values, tuple)
            assert isinstance(conditions, tuple)
            result = tuple(
                ((true_value & condition) | (false_value & ~condition)) & lane_mask
                for true_value, false_value, condition in zip(
                    true_values, false_values, conditions, strict=True
                )
            )
        assert len(emit.results) == 1
        values[next(iter(emit.results.values()))] = result
    result = values[ValueRef.result("result")]
    assert isinstance(result, tuple)
    return result


def test_every_packet_has_one_rule_for_each_count_form():
    actual = []
    for rule in _rules():
        bits, first, last = _shape(rule)
        actual.extend(
            (rule.source_op.name, bits, lanes, rule.priority)
            for lanes in range(first, last + 1)
        )
    assert sorted(actual) == sorted(
        (op, bits, lanes, priority)
        for op in _OPERATIONS
        for bits in (8, 16, 32, 64)
        for lanes in range(1, 128 // bits + 1)
        for priority in (0, 1, 2)
    )


def test_uniform_counts_use_the_scalar_value_directly():
    for rule in _rules():
        if rule.priority == 0:
            continue
        bits, _, _ = _shape(rule)
        operation = _OPERATIONS[rule.source_op.name]
        assert rule.report_key == "wasm.integer_shift.uniform.native"
        assert rule.emit[-1].descriptor.key == f"wasm.i{bits}x{128 // bits}.{operation}"
        if rule.priority == 1:
            assert rule.guards[0].kind == GuardKind.VALUE_EXACT_I64
            assert rule.emit[0].descriptor.key == "wasm.i32.const"
        else:
            origin = ValueRef.uniform_element_origin_operand("rhs")
            assert rule.guards[0].value_ref == origin
            assert all(guard.kind != GuardKind.VALUE_I64_RANGE for guard in rule.guards)
            if bits == 64:
                assert rule.emit[0].descriptor.key == "wasm.i32.wrap_i64"
                assert rule.emit[0].operands["input"] == origin
            else:
                assert rule.emit[-1].operands["count"] == origin
        assert len(rule.emit) == (2 if rule.priority == 1 or bits == 64 else 1)


def test_varying_counts_pay_for_live_lanes_or_packed_stages():
    for rule in _rules():
        if rule.priority:
            continue
        bits, first, last = _shape(rule)
        instructions = [emit.descriptor.key for emit in rule.emit]
        if bits < 32 and first >= 4:
            assert rule.report_key == "wasm.integer_shift.varying.barrel"
            assert instructions.count("wasm.v128.bitselect") == bits.bit_length() - 1
            assert not any("extract_lane" in key for key in instructions)
        else:
            assert first == last
            assert rule.report_key == "wasm.integer_shift.varying.lanes"
            assert sum("extract_lane" in key for key in instructions) == 2 * first
            assert sum("replace_lane" in key for key in instructions) == first - 1
            assert "wasm.v128.bitselect" not in instructions


def _check_counts(rule: DescriptorRule, first_count: int) -> None:
    bits, _, active = _shape(rule)
    inputs = _input_values(bits)
    if rule.priority:
        counts = (first_count,) * len(inputs)
    else:
        modulus = bits if first_count < bits else 1 << bits
        counts = tuple((first_count + i) % modulus for i in range(len(inputs)))
    actual = _evaluate(rule, inputs, counts, counts[0])
    operation = _OPERATIONS[rule.source_op.name]
    expected = tuple(
        _reference(operation, value, count % bits, bits)
        for value, count in zip(inputs, counts, strict=True)
    )
    assert actual[:active] == expected[:active], (operation, bits, active, counts)


def test_shift_boundaries_and_masked_runtime_counts():
    for rule in _rules():
        bits, _, _ = _shape(rule)
        for count in (0, 1, bits // 2, bits - 1):
            _check_counts(rule, count)
        if rule.priority != 1:
            # The Wasm runtime paths consume only the low count bits.
            for count in (bits, bits + 1, _mask(bits)):
                _check_counts(rule, count)


@pytest.mark.exhaustive
def test_every_valid_count_in_each_live_lane():
    for rule in _rules():
        bits, _, _ = _shape(rule)
        for count in range(bits):
            _check_counts(rule, count)
