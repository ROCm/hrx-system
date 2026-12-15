# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from loom.target.arch.wasm.descriptors import WASM_CORE_SIMD128_DESCRIPTOR_SET
from loom.target.arch.wasm.scalar_integer_extension import (
    scalar_integer_extension_rules,
)
from loom.target.contracts import GuardKind, ValueRef, descriptor_by_key


def _rules():
    return scalar_integer_extension_rules(
        lambda key: descriptor_by_key(WASM_CORE_SIMD128_DESCRIPTOR_SET, key)
    )


def _widths(rule):
    widths = {
        guard.field: int(guard.type_pattern.elements[0][1:])
        for guard in rule.guards
        if guard.kind is GuardKind.VALUE_TYPE
    }
    return widths["input"], widths["result"]


def _signed_word(value):
    return int.from_bytes(value.to_bytes(4, "little"), "little", signed=True)


def _evaluate(rule, carrier):
    values = {ValueRef.operand("input"): carrier}
    for emit in rule.emit:
        key = emit.descriptor.key
        operands = {name: values[value] for name, value in emit.operands.items()}
        if key == "wasm.i32.const":
            result = emit.immediates["i32_value"]
        elif key == "wasm.i32.and":
            result = operands["lhs"] & operands["rhs"]
        elif key in ("wasm.i32.extend8_s", "wasm.i32.extend16_s"):
            width = 8 if key == "wasm.i32.extend8_s" else 16
            sign = 1 << (width - 1)
            result = (operands["input"] & (sign - 1)) - (operands["input"] & sign)
        elif key == "wasm.i64.extend_i32_s":
            result = _signed_word(operands["input"])
        elif key == "wasm.i64.extend_i32_u":
            result = operands["input"]
        else:
            raise AssertionError(f"unhandled instruction: {key}")
        width = 64 if key.startswith("wasm.i64.") else 32
        values[emit.results["dst"]] = result & ((1 << width) - 1)
    return values[ValueRef.result("result")]


def test_complete_signed_and_unsigned_family():
    actual = [
        (*_widths(rule), rule.source_op.name.removeprefix("scalar.ext"))
        for rule in _rules()
    ]
    pairs = {(8, 16), (8, 32), (8, 64), (16, 32), (16, 64), (32, 64)}
    assert sorted(actual) == sorted(
        (source, result, sign) for source, result in pairs for sign in ("si", "ui")
    )


def test_recipes_ignore_unused_carrier_bits_and_preserve_sign_boundaries():
    for rule in _rules():
        source, result = _widths(rule)
        mask = (1 << source) - 1
        samples = (
            range(256)
            if source == 8
            else {
                value & mask
                for bit in range(source + 1)
                for value in (
                    (1 << bit) - 1,
                    1 << bit,
                    (1 << bit) + 1,
                    -(1 << bit),
                    0xA5A5A5A5,
                )
            }
        )
        signed = rule.source_op.name == "scalar.extsi"
        for sample in samples:
            numeric = int.from_bytes(
                sample.to_bytes(source // 8, "little"), "little", signed=signed
            )
            expected = numeric & ((1 << result) - 1)
            for upper_bits in (0, 0xA5A5A5A5, 0xFFFFFFFF):
                carrier = sample | (upper_bits & ~mask)
                actual = _evaluate(rule, carrier) & ((1 << result) - 1)
                assert actual == expected, (source, result, signed, hex(carrier))
