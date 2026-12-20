# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from loom.dialect.scalar import conversion
from loom.dialect.vector import defs as vector
from loom.ir import ScalarType
from loom.scalar_type import ScalarTypeKind, scalar_type_name
from loom.target.arch.spirv.contracts.descriptor_rule import (
    descriptor_feature_guards,
    logical_core_descriptor,
)
from loom.target.arch.spirv.contracts.float_width import float_width_narrow_rules
from loom.target.arch.spirv.contracts.logical_core import (
    SPIRV_LOGICAL_CORE_CONTRACT_FRAGMENT,
)
from loom.target.arch.spirv.features import feature_bits_value
from loom.target.contracts import DescriptorEmitForm, DescriptorRule, GuardKind

_FLOAT_KINDS = frozenset(
    {
        ScalarTypeKind.F8E4M3,
        ScalarTypeKind.F8E5M2,
        ScalarTypeKind.F16,
        ScalarTypeKind.BF16,
        ScalarTypeKind.F32,
        ScalarTypeKind.F64,
    }
)
_NON_FLOAT_KINDS = frozenset(
    {
        ScalarTypeKind.INDEX,
        ScalarTypeKind.OFFSET,
        ScalarTypeKind.I1,
        ScalarTypeKind.I8,
        ScalarTypeKind.I16,
        ScalarTypeKind.I32,
        ScalarTypeKind.I64,
    }
)


def _narrowing_shape(rule: DescriptorRule) -> tuple[int, str, str]:
    type_guards = {
        guard.field: guard.type_pattern
        for guard in rule.guards
        if guard.kind is GuardKind.VALUE_TYPE
    }
    input_type = type_guards["input"]
    result_type = type_guards["result"]
    assert input_type is not None and result_type is not None
    lanes = input_type.lanes or 0
    assert input_type.kind == result_type.kind == ("vector" if lanes else "scalar")
    assert input_type.lanes == result_type.lanes == (lanes or None)
    assert len(input_type.elements) == 1
    assert len(result_type.elements) == 1
    return lanes, input_type.elements[0], result_type.elements[0]


def _expected_narrowing_pairs() -> frozenset[tuple[str, str]]:
    return frozenset(
        (scalar_type_name(source), scalar_type_name(result))
        for source in _FLOAT_KINDS
        for result in _FLOAT_KINDS
        if ScalarType(source).bitwidth > ScalarType(result).bitwidth
    )


def _requirements(rule: DescriptorRule) -> tuple[int, frozenset[GuardKind]]:
    features = 0
    facts = set()
    for guard in rule.guards:
        if guard.kind is GuardKind.DESCRIPTOR_AVAILABLE:
            for word in guard.descriptor.feature_mask_words:
                features |= word
        elif guard.kind is not GuardKind.VALUE_TYPE:
            facts.add(guard.kind)
    return features, frozenset(facts)


def test_narrowing_preserves_packet_width_and_independent_register_types() -> None:
    assert _FLOAT_KINDS | _NON_FLOAT_KINDS == frozenset(ScalarTypeKind)
    assert _FLOAT_KINDS.isdisjoint(_NON_FLOAT_KINDS)
    expected = _expected_narrowing_pairs()
    assert len(expected) == 13
    rules = {}
    for rule in SPIRV_LOGICAL_CORE_CONTRACT_FRAGMENT.cases:
        if not isinstance(rule, DescriptorRule) or rule.source_op not in (
            conversion.scalar_fptrunc,
            vector.vector_fptrunc,
        ):
            continue
        rules.setdefault(_narrowing_shape(rule), []).append(
            (rule, *_requirements(rule))
        )
    assert rules.keys() == {(n, *pair) for pair in expected for n in range(5)}
    # A device with the required controls still selects one native conversion.
    for (_, _, result), rows in rules.items():
        if result in ("f16", "f32"):
            direct = rows[0][0]
            assert direct.descriptor.key.startswith("spirv.op_f_convert.")
            assert len(direct.emit) == 1

    # No float controls and no Int64. Type support is independent of the
    # storage width and of other narrow register types.
    exact = GuardKind.VALUE_FLOAT_EXACTLY_REPRESENTABLE_AS
    not_nan = GuardKind.VALUE_NOT_NAN
    optional = ("float16", "bfloat16_type_khr", "int16", "int8")
    for mask in range(1 << len(optional)):
        present = tuple(name for i, name in enumerate(optional) if mask & (1 << i))
        available = feature_bits_value(("vulkan_shader", "float64", *present))
        byte = "i8" if "int8" in present else "i32"
        carriers = {
            "f8E4M3": byte,
            "f8E5M2": byte,
            "f16": "f16" if "float16" in present else "i32",
            "bf16": "bf16" if "bfloat16_type_khr" in present else "i32",
            "f32": "f32",
        }
        for (lanes, source, result), rows in rules.items():
            suffix = carriers[result]
            if lanes > 1:
                suffix = f"v{lanes}{suffix}"
            for facts in (set(), {exact}, {not_nan}, {exact, not_nan}):
                first, selected_facts = next(
                    (rule, guards)
                    for rule, required, guards in rows
                    if not required & ~available and guards <= facts
                )
                assert first.descriptor.key.endswith(f".{suffix}")
                if source in ("bf16", "f16"):
                    # Import a native half or use the existing integer lanes.
                    assert first.emit[0].descriptor.key.startswith(
                        "spirv.op_constant."
                    ) == (carriers[source] == "i32")
                if result == "bf16":
                    uses_exact = source == "f32" and exact in facts
                    assert (
                        first.report_key.startswith("exactly_representable_")
                        == uses_exact
                    )
                    assert (not_nan in selected_facts) == (not_nan in facts)
                else:
                    assert first.report_key.startswith("exact_")


def test_narrowing_to_halfwords_and_bytes_only_shifts_by_constants() -> None:
    # With room for the fraction and rounding bits in a normal F32, no
    # lane needs to keep its own subnormal shift distance or rounding bias.
    for lanes in range(5):
        for rule in float_width_narrow_rules(lanes):
            shape = _narrowing_shape(rule)
            if shape[2] == "f32":
                continue
            constants = set()
            for step in rule.emit:
                key = step.descriptor.key
                if step.form is DescriptorEmitForm.CONST or (
                    key.startswith("spirv.op_composite_construct.")
                    and all(value in constants for value in step.operands.values())
                ):
                    constants.add(step.results["dst"])
                elif key.startswith("spirv.op_shift_"):
                    assert step.operands["rhs"] in constants, (shape, step)


def test_bfloat_narrowing_exact_value_rules_use_the_short_recipe() -> None:
    rules = tuple(
        rule
        for rule in float_width_narrow_rules(0)
        if rule.report_key == "exactly_representable_binary32_to_bfloat16"
    )

    assert len(rules) == 2
    for rule in rules:
        assert any(
            guard.kind is GuardKind.VALUE_FLOAT_EXACTLY_REPRESENTABLE_AS
            for guard in rule.guards
        )
        assert any(guard.kind is GuardKind.VALUE_NOT_NAN for guard in rule.guards)
        assert tuple(emit.descriptor.key for emit in rule.emit[:3]) == (
            "spirv.op_bitcast.f32.i32",
            "spirv.op_constant.i32",
            "spirv.op_shift_right_logical.i32",
        )
        assert rule.emit[1].immediates == {"i32_value": 16}


def test_descriptor_feature_guards_deduplicate_only_identical_descriptors() -> None:
    f64_constant = logical_core_descriptor("spirv.op_constant.f64")
    f64_add = logical_core_descriptor("spirv.op_fadd.f64")
    featureless_i32_constant = logical_core_descriptor("spirv.op_constant.i32")

    guards = descriptor_feature_guards(
        f64_constant,
        f64_constant,
        f64_add,
        featureless_i32_constant,
    )

    assert tuple(guard.descriptor for guard in guards) == (f64_constant, f64_add)
