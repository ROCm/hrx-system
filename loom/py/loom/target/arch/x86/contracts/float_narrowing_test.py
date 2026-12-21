# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from dataclasses import replace

import pytest

from loom.dialect.scalar import conversion
from loom.dialect.vector import defs as vector
from loom.target.arch.x86.contracts.float_narrowing import (
    packed_fraction_narrowing_rules,
    x86_float_narrowing_rules,
)
from loom.target.arch.x86.descriptors import (
    X86_AVX2_DESCRIPTOR_SET,
    X86_AVX512_CORE_DESCRIPTOR_SET,
)
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorRule,
    GuardKind,
    SourceValueKind,
    ValueRef,
    Vector,
    descriptor_by_key,
)
from loom.target.low_descriptors import DescriptorSet

_EXPECTED_PAIRS = frozenset(
    {
        ("bf16", "f8E4M3"),
        ("bf16", "f8E5M2"),
        ("f16", "f8E4M3"),
        ("f16", "f8E5M2"),
        ("f32", "bf16"),
        ("f32", "f16"),
        ("f32", "f8E4M3"),
        ("f32", "f8E5M2"),
        ("f64", "bf16"),
        ("f64", "f16"),
        ("f64", "f8E4M3"),
        ("f64", "f8E5M2"),
    }
)

_VARIABLE_SHIFT_DESCRIPTOR_KEYS = frozenset(
    f"x86.scalar.{operation}.cl.gpr{bit_width}"
    for operation in ("shl", "shr")
    for bit_width in (32, 64)
)


def _narrowing_pair(rule: DescriptorRule) -> tuple[str, str]:
    type_guards = {
        guard.field: guard.type_pattern
        for guard in rule.guards
        if guard.kind is GuardKind.VALUE_TYPE
    }
    input_type = type_guards["input"]
    result_type = type_guards["result"]
    assert input_type is not None and input_type.kind == "scalar"
    assert result_type is not None and result_type.kind == "scalar"
    assert len(input_type.elements) == 1
    assert len(result_type.elements) == 1
    return input_type.elements[0], result_type.elements[0]


def _rules(descriptor_set: DescriptorSet) -> tuple[DescriptorRule, ...]:
    return x86_float_narrowing_rules(lambda key: descriptor_by_key(descriptor_set, key))


@pytest.mark.parametrize(
    "descriptor_set",
    [X86_AVX2_DESCRIPTOR_SET, X86_AVX512_CORE_DESCRIPTOR_SET],
)
def test_rules_cover_the_complete_x86_carrier_matrix(
    descriptor_set: DescriptorSet,
) -> None:
    rules = _rules(descriptor_set)

    assert all(rule.source_op is conversion.scalar_fptrunc for rule in rules)
    assert {_narrowing_pair(rule) for rule in rules} == _EXPECTED_PAIRS


@pytest.mark.parametrize(
    "descriptor_set",
    [X86_AVX2_DESCRIPTOR_SET, X86_AVX512_CORE_DESCRIPTOR_SET],
)
def test_rules_fold_static_literals_and_copy_dynamic_shift_counts(
    descriptor_set: DescriptorSet,
) -> None:
    rules = _rules(descriptor_set)
    immediate_keys = {
        emit.descriptor.key
        for rule in rules
        for emit in rule.emit
        if ".imm.gpr" in emit.descriptor.key
    }

    assert any(key.endswith("gpr32") for key in immediate_keys)
    assert any(key.endswith("gpr64") for key in immediate_keys)

    for rule in rules:
        constant_temporaries = {
            result.field
            for emit in rule.emit
            if emit.form is DescriptorEmitForm.CONST
            for result in emit.results.values()
            if result.kind is SourceValueKind.TEMPORARY
        }
        for emit in rule.emit:
            if emit.descriptor.key not in _VARIABLE_SHIFT_DESCRIPTOR_KEYS:
                continue
            assert emit.copy_operands == ("rhs",)
            shift = emit.operands["rhs"]
            assert shift.kind is SourceValueKind.TEMPORARY
            assert shift.field not in constant_temporaries


@pytest.mark.parametrize(
    "descriptor_set",
    [X86_AVX2_DESCRIPTOR_SET, X86_AVX512_CORE_DESCRIPTOR_SET],
)
@pytest.mark.parametrize("preserve_nan", [False, True])
def test_exact_bfloat_value_rule_separates_rounding_from_nan_handling(
    descriptor_set: DescriptorSet,
    preserve_nan: bool,
) -> None:
    report_key = "exactly_representable_binary32_to_bfloat16" + (
        "_preserve_nan" if preserve_nan else ""
    )
    rule = next(
        rule for rule in _rules(descriptor_set) if rule.report_key == report_key
    )

    assert any(
        guard.kind is GuardKind.VALUE_FLOAT_EXACTLY_REPRESENTABLE_AS
        for guard in rule.guards
    )
    assert (
        any(guard.kind is GuardKind.VALUE_NOT_NAN for guard in rule.guards)
        != preserve_nan
    )
    assert tuple(emit.descriptor.key for emit in rule.emit) == (
        "x86.avx2.vmovd.gpr32.xmm",
        "x86.scalar.shr.imm.gpr32",
    ) + (
        (
            "x86.scalar.and.imm.gpr32",
            "x86.scalar.cmp.sgt.imm.gpr32",
            "x86.scalar.or.imm.gpr32",
            "x86.scalar.select.gpr32",
        )
        if preserve_nan
        else ()
    )
    assert rule.emit[1].immediates == {"shift": 16}


@pytest.mark.parametrize(
    ("descriptor_set", "evex"),
    [(X86_AVX2_DESCRIPTOR_SET, False), (X86_AVX512_CORE_DESCRIPTOR_SET, True)],
)
def test_packed_fraction_rules_pair_each_carrier_with_guarded_nan_elision(
    descriptor_set: DescriptorSet, evex: bool
) -> None:
    rules = packed_fraction_narrowing_rules(
        lambda key: descriptor_by_key(descriptor_set, key), evex=evex
    )
    expected = []
    for source, destination, xmm in (("f32", "bf16", 4), ("f16", "f8E5M2", 8)):
        inputs = [
            Vector(source, minimum_lanes=1, maximum_lanes=xmm),
            Vector(source, lanes=2 * xmm),
        ]
        if evex:
            inputs.append(Vector(source, lanes=4 * xmm))
        expected.extend(
            (input_type, destination, preserve_nan)
            for input_type in inputs
            for preserve_nan in (False, True)
        )
    for rule, (input_type, destination, preserve_nan) in zip(
        rules, expected, strict=True
    ):
        assert rule.source_op is vector.vector_fptrunc
        types = {
            guard.field: guard.type_pattern
            for guard in rule.guards
            if guard.kind is GuardKind.VALUE_TYPE
        }
        assert types == {
            "input": input_type,
            "result": replace(input_type, element=None, elements=(destination,)),
        }
        assert any(
            guard.kind is GuardKind.VALUE_STATIC_ELEMENT_COUNT_EQ
            and (guard.field, guard.other_field) == ("input", "result")
            for guard in rule.guards
        )
        assert not any(
            guard.kind is GuardKind.VALUE_NOT_SUBNORMAL_OR_INSTANCE_FLAGS_HAS_ALL
            for guard in rule.guards
        )
        assert (
            any(
                guard.kind is GuardKind.VALUE_NOT_NAN and guard.field == "input"
                for guard in rule.guards
            )
            != preserve_nan
        )
        assert (
            any("vpblend" in emit.descriptor.key for emit in rule.emit) == preserve_nan
        )
        assert all("gpr" not in emit.descriptor.key for emit in rule.emit)
        assert rule.emit[-1].results == {"dst": ValueRef.result("result")}
        assert rule.priority == int(evex)
