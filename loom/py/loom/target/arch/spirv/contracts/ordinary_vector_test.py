# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from collections import Counter

from loom.dialect.scalar import arithmetic as scalar_arithmetic
from loom.dialect.scf import defs as scf
from loom.dialect.vector import defs as vector
from loom.target.arch.spirv.contracts.logical_core import (
    SPIRV_LOGICAL_CORE_CONTRACT_FRAGMENT,
)
from loom.target.arch.spirv.contracts.ordinary_vector import (
    SPIRV_ORDINARY_VECTOR_CONTRACT_CASES,
)
from loom.target.arch.spirv.ordinary_vector import (
    NATIVE_ORDINARY_VECTOR_LANE_COUNTS,
    ORDINARY_VECTOR_COMPONENT_TYPES,
    ORDINARY_VECTOR_CONCAT_SHAPES,
    ORDINARY_VECTOR_SOURCE_SHUFFLE_INSTRUCTIONS,
    ORDINARY_VECTOR_TYPES,
    OrdinaryVectorComponentKind,
)
from loom.target.arch.spirv.ordinary_vector_bit_layout import (
    ORDINARY_VECTOR_BIT_LAYOUT_ALIAS_CASES,
    ORDINARY_VECTOR_BIT_LAYOUT_CASES,
    ORDINARY_VECTOR_BIT_LAYOUT_DIRECT_CASES,
)
from loom.target.arch.spirv.scalar_alu import (
    DIRECT_FLOAT_BINARY_OPERATIONS,
    FLOAT_SCALAR_ALU_TYPES,
)
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorRule,
    GuardKind,
    SourceOpProject,
    SourceValueKind,
    TypePattern,
    ValueAliasRule,
    ValueRef,
)


def test_aliases_cover_singletons_uniform_carriers_and_identity_bit_layouts() -> None:
    alias_cases = tuple(
        contract_case
        for contract_case in SPIRV_ORDINARY_VECTOR_CONTRACT_CASES
        if isinstance(contract_case, ValueAliasRule)
    )
    assert {contract_case.source_op for contract_case in alias_cases} == {
        vector.vector_splat,
        vector.vector_from_elements,
        vector.vector_extract,
        vector.vector_insert,
        vector.vector_bitcast,
    }
    assert len(alias_cases) == 37


def _structural_elements(component) -> tuple[str, ...]:
    # Byte and word registers can also move logical narrow components.
    return component.source_types + {
        "i8": ("f8E4M3", "f8E5M2"),
        "i32": ("i8", "i16", "f8E4M3", "f8E5M2", "f16", "bf16"),
    }.get(component.suffix, ())


def test_narrow_vectors_prefer_native_components_before_word_payloads() -> None:
    for lanes in NATIVE_ORDINARY_VECTOR_LANE_COUNTS:
        for element, carriers in (
            ("bf16", ("bf16", "i32")),
            ("f8E4M3", ("i8", "i32")),
            ("f8E5M2", ("i8", "i32")),
            ("f16", ("f16", "i32")),
            ("i8", ("i8", "i32")),
            ("i16", ("i16", "i32")),
        ):
            rules = [
                rule
                for rule in SPIRV_ORDINARY_VECTOR_CONTRACT_CASES
                if rule.source_op is vector.vector_from_elements
                and any(
                    guard.kind is GuardKind.VALUE_TYPE
                    and guard.field == "result"
                    and guard.type_pattern.lanes == lanes
                    and element in guard.type_pattern.elements
                    for guard in rule.guards
                )
            ]
            assert [r.descriptor.key for r in rules] == [
                f"spirv.op_composite_construct.v{lanes}{carrier}"
                for carrier in carriers
            ]
            for rule in rules:
                assert bool(rule.descriptor.feature_mask_words) == any(
                    g.kind is GuardKind.DESCRIPTOR_AVAILABLE for g in rule.guards
                )


def test_bit_layout_contract_covers_the_exact_generated_matrix() -> None:
    bitcast_cases = tuple(
        contract_case
        for contract_case in SPIRV_ORDINARY_VECTOR_CONTRACT_CASES
        if contract_case.source_op is vector.vector_bitcast
    )
    actual_cases = {}
    for contract_case in bitcast_cases:
        patterns = {
            guard.field: guard.type_pattern
            for guard in contract_case.guards
            if guard.kind == GuardKind.VALUE_TYPE
        }
        assert patterns.keys() == {"input", "result"}
        source_pattern = patterns["input"]
        result_pattern = patterns["result"]
        key = (
            source_pattern.elements,
            source_pattern.lanes,
            result_pattern.elements,
            result_pattern.lanes,
        )
        assert key not in actual_cases
        actual_cases[key] = contract_case

    def payloads(element: str) -> tuple[str, ...]:
        return ("i8", "f8E4M3", "f8E5M2") if element == "i8" else (element,)

    expected_cases = {
        (
            payloads(case.source.element_type),
            case.source.lane_count,
            payloads(case.result.element_type),
            case.result.lane_count,
        ): case
        for case in ORDINARY_VECTOR_BIT_LAYOUT_CASES
    }
    assert actual_cases.keys() == expected_cases.keys()

    for key, contract_case in actual_cases.items():
        layout_case = expected_cases[key]
        if layout_case in ORDINARY_VECTOR_BIT_LAYOUT_ALIAS_CASES:
            assert isinstance(contract_case, ValueAliasRule)
            assert contract_case.source == ValueRef.operand("input")
            assert contract_case.result == ValueRef.result("result")
        else:
            assert layout_case in ORDINARY_VECTOR_BIT_LAYOUT_DIRECT_CASES
            assert isinstance(contract_case, DescriptorRule)
            assert contract_case.descriptor is not None
            lanes = {layout_case.source.lane_count, layout_case.result.lane_count}
            if lanes != {2, 4} or layout_case.source.total_bit_width != 32:
                assert len(contract_case.emit) == 1
                assert contract_case.descriptor.key == layout_case.key
            else:
                first, last = contract_case.emit
                assert first.result_types["dst"] == TypePattern.scalar("i32")
                assert first.results["dst"] == last.operands["input"]
                assert (
                    first.descriptor.key
                    == f"spirv.op_bitcast.{layout_case.source.suffix}.i32"
                )
                assert (
                    last.descriptor.key
                    == f"spirv.op_bitcast.i32.{layout_case.result.suffix}"
                )
            availability_guards = [
                guard
                for guard in contract_case.guards
                if guard.kind == GuardKind.DESCRIPTOR_AVAILABLE
            ]
            assert bool(availability_guards) == bool(
                contract_case.descriptor.feature_mask_words
            )


def test_each_native_type_drives_all_descriptor_backed_structural_rules() -> None:
    descriptor_rule_counts = Counter(
        (contract_case.source_op.name, contract_case.descriptor.key)
        for contract_case in SPIRV_ORDINARY_VECTOR_CONTRACT_CASES
        if isinstance(contract_case, DescriptorRule)
    )
    for vector_type in ORDINARY_VECTOR_TYPES:
        construct_key = f"spirv.op_composite_construct.{vector_type.suffix}"
        extract_key = (
            f"spirv.op_composite_extract.{vector_type.suffix}."
            f"{vector_type.component_type.suffix}"
        )
        insert_key = (
            f"spirv.op_composite_insert.{vector_type.component_type.suffix}."
            f"{vector_type.suffix}"
        )
        dynamic_extract_key = (
            f"spirv.op_vector_extract_dynamic.{vector_type.suffix}."
            f"{vector_type.component_type.suffix}"
        )
        dynamic_insert_key = (
            f"spirv.op_vector_insert_dynamic.{vector_type.component_type.suffix}."
            f"{vector_type.suffix}"
        )
        select_key = f"spirv.op_select.{vector_type.suffix}"
        shuffle_key = (
            f"spirv.op_vector_shuffle.{vector_type.suffix}.{vector_type.suffix}"
        )
        constant_count = (
            2
            if vector_type.component_type.kind == OrdinaryVectorComponentKind.BOOLEAN
            else 1
        )
        assert descriptor_rule_counts[(vector.vector_splat.name, construct_key)] == 1
        assert (
            descriptor_rule_counts[(vector.vector_from_elements.name, construct_key)]
            == 1
        )
        assert (
            descriptor_rule_counts[
                (
                    vector.vector_splatf.name
                    if vector_type.component_type.kind
                    == OrdinaryVectorComponentKind.FLOAT
                    else vector.vector_splati.name
                ),
                construct_key,
            ]
            == constant_count
        )
        assert descriptor_rule_counts[(vector.vector_extract.name, extract_key)] == 1
        assert descriptor_rule_counts[(vector.vector_insert.name, insert_key)] == 1
        assert (
            descriptor_rule_counts[(vector.vector_extract.name, dynamic_extract_key)]
            == 1
        )
        assert (
            descriptor_rule_counts[(vector.vector_insert.name, dynamic_insert_key)] == 1
        )
        assert descriptor_rule_counts[(vector.vector_shuffle.name, shuffle_key)] == 1
        assert descriptor_rule_counts[(scf.scf_select.name, select_key)] == 1


def test_dynamic_index_rules_bind_one_runtime_index_for_every_native_type() -> None:
    rules = tuple(
        contract_case
        for contract_case in SPIRV_ORDINARY_VECTOR_CONTRACT_CASES
        if isinstance(contract_case, DescriptorRule)
        and contract_case.descriptor.key.startswith(
            ("spirv.op_vector_extract_dynamic.", "spirv.op_vector_insert_dynamic.")
        )
    )
    assert len(rules) == 2 * len(ORDINARY_VECTOR_TYPES)

    for rule in rules:
        index_type_guard = next(
            guard
            for guard in rule.guards
            if guard.kind is GuardKind.VALUE_TYPE and guard.field == "indices"
        )
        assert index_type_guard.type_pattern == TypePattern.scalar("index")
        assert any(
            guard.kind is GuardKind.OPERAND_SEGMENT_COUNT
            and guard.field == "indices"
            and guard.count == 1
            for guard in rule.guards
        )
        assert any(
            guard.kind is GuardKind.I64_ARRAY_COUNT
            and guard.field == "static_indices"
            and guard.count == 1
            for guard in rule.guards
        )
        assert any(
            guard.kind is GuardKind.I64_ARRAY_ELEMENT_RANGE
            and guard.field == "static_indices"
            and guard.element == 0
            and guard.minimum == -(2**63)
            and guard.maximum == -(2**63)
            for guard in rule.guards
        )

        emit = rule.emit[0]
        if rule.source_op is vector.vector_extract:
            assert emit.operands == {
                "vector": ValueRef.operand("source"),
                "index": ValueRef.operand("indices"),
            }
        else:
            assert rule.source_op is vector.vector_insert
            assert emit.operands == {
                "vector": ValueRef.operand("dest"),
                "component": ValueRef.operand("value"),
                "index": ValueRef.operand("indices"),
            }


def test_native_shuffle_rules_bind_each_selector_and_duplicate_the_source() -> None:
    rules = {
        contract_case.descriptor.key: contract_case
        for contract_case in SPIRV_ORDINARY_VECTOR_CONTRACT_CASES
        if isinstance(contract_case, DescriptorRule)
        and contract_case.source_op is vector.vector_shuffle
    }
    assert rules.keys() == {
        instruction.key for instruction in ORDINARY_VECTOR_SOURCE_SHUFFLE_INSTRUCTIONS
    }

    for instruction in ORDINARY_VECTOR_SOURCE_SHUFFLE_INSTRUCTIONS:
        rule = rules[instruction.key]
        emit = rule.emit[0]
        assert emit.operands == {
            "source0": ValueRef.operand("source"),
            "source1": ValueRef.operand("source"),
        }
        assert tuple(emit.immediates) == instruction.selector_names
        assert tuple(
            projection.element for projection in emit.immediates.values()
        ) == tuple(range(instruction.result_type.lane_count))


def test_native_concat_rules_cover_every_component_and_binary_partition() -> None:
    rules = tuple(
        contract_case
        for contract_case in SPIRV_ORDINARY_VECTOR_CONTRACT_CASES
        if isinstance(contract_case, DescriptorRule)
        and contract_case.source_op is vector.vector_concat
    )
    expected = {
        (
            _structural_elements(component_type),
            shape.left_lane_count,
            shape.right_lane_count,
            shape.result_lane_count,
        )
        for component_type in ORDINARY_VECTOR_COMPONENT_TYPES
        for shape in ORDINARY_VECTOR_CONCAT_SHAPES
    }
    actual = {}
    for rule in rules:
        patterns = {
            (guard.field, guard.element): guard.type_pattern
            for guard in rule.guards
            if guard.kind is GuardKind.VALUE_TYPE
        }
        left = patterns[("inputs", 0)]
        right = patterns[("inputs", 1)]
        result = patterns[("result", 0)]
        key = (left.elements, left.lanes, right.lanes, result.lanes)
        assert right.elements == result.elements == left.elements
        assert key not in actual
        actual[key] = rule
        assert any(
            guard.kind is GuardKind.I64_RANGE
            and guard.field == "axis"
            and guard.minimum == 0
            and guard.maximum == 0
            for guard in rule.guards
        )
        assert any(
            guard.kind is GuardKind.OPERAND_SEGMENT_COUNT
            and guard.field == "inputs"
            and guard.count == 2
            for guard in rule.guards
        )

    assert actual.keys() == expected
    shapes = {
        (
            shape.left_lane_count,
            shape.right_lane_count,
            shape.result_lane_count,
        ): shape
        for shape in ORDINARY_VECTOR_CONCAT_SHAPES
    }
    for (_, left_lanes, right_lanes, result_lanes), rule in actual.items():
        shape = shapes[(left_lanes, right_lanes, result_lanes)]
        if result_lanes == 2:
            assert len(rule.emit) == 1
            assert rule.emit[0].descriptor.key.startswith(
                "spirv.op_composite_construct.v2"
            )
            assert rule.emit[0].operands == {
                "component0": ValueRef.operand("inputs", element=0),
                "component1": ValueRef.operand("inputs", element=1),
            }
            continue

        assert len(rule.emit) == 1 + (left_lanes == 1) + (right_lanes == 1)
        final_emit = rule.emit[-1]
        assert final_emit.descriptor.key.startswith("spirv.op_vector_shuffle.")
        assert tuple(final_emit.immediates.values()) == shape.selectors
        assert final_emit.operands == {
            "source0": (
                ValueRef.temporary("source0")
                if left_lanes == 1
                else ValueRef.operand("inputs", element=0)
            ),
            "source1": (
                ValueRef.temporary("source1")
                if right_lanes == 1
                else ValueRef.operand("inputs", element=1)
            ),
        }


def test_native_interleave_rules_preserve_every_component_and_lane_route() -> None:
    rules = tuple(
        case
        for case in SPIRV_ORDINARY_VECTOR_CONTRACT_CASES
        if isinstance(case, DescriptorRule)
        and case.source_op in (vector.vector_interleave, vector.vector_deinterleave)
    )
    actual = set()
    for rule in rules:
        patterns = {
            guard.field: guard.type_pattern
            for guard in rule.guards
            if guard.kind is GuardKind.VALUE_TYPE
        }
        is_zip = rule.source_op is vector.vector_interleave
        full = patterns["result" if is_zip else "source"]
        half = patterns["even"]
        assert patterns["odd"] == half
        assert half.elements == full.elements
        assert half.lanes * 2 == full.lanes
        key = (rule.source_op.name, full.elements, full.lanes)
        assert key not in actual
        actual.add(key)
        assert any(
            guard.kind is GuardKind.I64_RANGE
            and guard.field == "axis"
            and guard.minimum == guard.maximum == 0
            for guard in rule.guards
        )
        availability = [
            guard
            for guard in rule.guards
            if guard.kind is GuardKind.DESCRIPTOR_AVAILABLE
        ]
        assert bool(availability) == bool(rule.descriptor.feature_mask_words)

        inputs = (
            {
                "even": tuple(range(0, full.lanes, 2)),
                "odd": tuple(range(1, full.lanes, 2)),
            }
            if is_zip
            else {"source": tuple(range(full.lanes))}
        )
        outputs = {}
        for emit in rule.emit:
            operands = {
                field: inputs[value.field] for field, value in emit.operands.items()
            }
            if emit.descriptor.key.startswith("spirv.op_composite_construct."):
                value = operands["component0"] + operands["component1"]
            elif emit.descriptor.key.startswith("spirv.op_composite_extract."):
                value = (operands["composite"][emit.immediates["component_index"]],)
            else:
                assert emit.descriptor.key.startswith("spirv.op_vector_shuffle.")
                source = operands["source0"] + operands["source1"]
                value = tuple(
                    source[emit.immediates[f"selector{i}"]]
                    for i in range(full.lanes if is_zip else half.lanes)
                )
            result = emit.results["dst"]
            assert result.kind is SourceValueKind.RESULT
            assert result.field not in outputs
            outputs[result.field] = value
        assert outputs == (
            {"result": tuple(range(full.lanes))}
            if is_zip
            else {
                "even": tuple(range(0, full.lanes, 2)),
                "odd": tuple(range(1, full.lanes, 2)),
            }
        )

    assert actual == {
        (operation.name, _structural_elements(component), lanes)
        for operation in (vector.vector_interleave, vector.vector_deinterleave)
        for component in ORDINARY_VECTOR_COMPONENT_TYPES
        for lanes in (2, 4)
    }


def test_vector_contract_is_bound_into_the_shipping_fragment() -> None:
    fragment_case_ids = {
        id(contract_case)
        for contract_case in SPIRV_LOGICAL_CORE_CONTRACT_FRAGMENT.cases
    }
    assert all(
        id(contract_case) in fragment_case_ids
        for contract_case in SPIRV_ORDINARY_VECTOR_CONTRACT_CASES
    )


def test_vector_scale_uses_same_type_scalar_origins_on_either_side() -> None:
    rules = [
        case
        for case in SPIRV_LOGICAL_CORE_CONTRACT_FRAGMENT.cases
        if isinstance(case, DescriptorRule)
        and case.descriptor is not None
        and case.descriptor.key.startswith("spirv.op_vector_times_scalar.")
    ]
    expected = {
        (f"spirv.op_vector_times_scalar.v{lanes}{element}", broadcast)
        for element in ("f16", "f32", "f64")
        for lanes in (2, 3, 4)
        for broadcast in ("lhs", "rhs")
    }
    actual = set()
    for rule in rules:
        assert rule.source_op is vector.vector_mulf
        origin_guard = next(
            guard
            for guard in rule.guards
            if guard.value_ref is not None
            and guard.value_ref.kind == SourceValueKind.UNIFORM_ELEMENT_ORIGIN_OPERAND
        )
        broadcast = origin_guard.field
        actual.add((rule.descriptor.key, broadcast))
        emit = rule.emit[0]
        assert emit.operands == {
            "vector": ValueRef.operand("rhs" if broadcast == "lhs" else "lhs"),
            "scalar": ValueRef.uniform_element_origin_operand(broadcast),
        }
        assert emit.immediates == {
            "fastmath": SourceOpProject.instance_flags(mask=0x2E),
        }
        vector_guard = next(
            guard
            for guard in rule.guards
            if guard.kind == GuardKind.VALUE_TYPE and guard.field == "result"
        )
        assert origin_guard.type_pattern == TypePattern.scalar(
            vector_guard.type_pattern.element
        )
        availability = [
            guard
            for guard in rule.guards
            if guard.kind == GuardKind.DESCRIPTOR_AVAILABLE
        ]
        assert bool(availability) == bool(rule.descriptor.feature_mask_words)
    assert actual == expected
    assert len(rules) == len(expected)


def test_synthesized_values_and_splat_constants_preserve_exact_types() -> None:
    actual_types: Counter[tuple[str, str, TypePattern]] = Counter()
    for contract_case in SPIRV_ORDINARY_VECTOR_CONTRACT_CASES:
        if contract_case.source_op is vector.vector_bitcast:
            continue  # Typed word intermediates are checked by the bit-layout matrix.
        if not isinstance(contract_case, DescriptorRule):
            continue
        for emit in contract_case.emit:
            for descriptor_field, result in emit.results.items():
                if (
                    result.kind != SourceValueKind.TEMPORARY
                    and emit.form != DescriptorEmitForm.CONST
                ):
                    continue
                assert emit.result_types is not None
                result_type = emit.result_types[descriptor_field]
                assert isinstance(result_type, TypePattern)
                actual_types[(emit.descriptor.key, descriptor_field, result_type)] += 1

    expected_types: Counter[tuple[str, str, TypePattern]] = Counter()
    for vector_type in ORDINARY_VECTOR_TYPES:
        expected_types[
            (
                f"spirv.op_composite_construct.v{vector_type.lane_count}bool",
                "dst",
                TypePattern.vector("i1", lanes=vector_type.lane_count),
            )
        ] += 1
    for component_type in ORDINARY_VECTOR_COMPONENT_TYPES:
        if component_type.kind == OrdinaryVectorComponentKind.BOOLEAN:
            descriptor_keys = (
                "spirv.op_constant_false.bool",
                "spirv.op_constant_true.bool",
            )
        elif component_type.kind == OrdinaryVectorComponentKind.OFFSET:
            descriptor_keys = ("spirv.op_constant.offset64",)
        else:
            descriptor_keys = (f"spirv.op_constant.{component_type.suffix}",)
        # Both the singleton result and the repeated wide splat use the
        # same scalar type as the components of native vector constants.
        for descriptor_key in descriptor_keys:
            expected_types[
                (
                    descriptor_key,
                    "dst",
                    TypePattern.scalar(component_type.source_types[0]),
                )
            ] += len(NATIVE_ORDINARY_VECTOR_LANE_COUNTS) + 2

        concat_construct_key = f"spirv.op_composite_construct.v2{component_type.suffix}"
        expected_types[
            (
                concat_construct_key,
                "dst",
                TypePattern.vector(component_type.source_types[0], lanes=2),
            )
        ] += 4

    assert actual_types == expected_types


def test_vector_contract_contains_only_structural_and_bit_layout_rows() -> None:
    descriptor_keys = {
        contract_case.descriptor.key
        for contract_case in SPIRV_ORDINARY_VECTOR_CONTRACT_CASES
        if isinstance(contract_case, DescriptorRule)
    }
    structural_stems = (
        "spirv.op_constant",
        "spirv.op_composite_construct",
        "spirv.op_composite_extract",
        "spirv.op_composite_insert",
        "spirv.op_vector_extract_dynamic",
        "spirv.op_vector_insert_dynamic",
        "spirv.op_vector_shuffle",
        "spirv.op_select",
        "spirv.op_bitcast",
    )
    assert all(key.startswith(structural_stems) for key in descriptor_keys)
    assert len(ORDINARY_VECTOR_COMPONENT_TYPES) == 10


def test_inexact_frem_cannot_bypass_math_legalization() -> None:
    for rule in SPIRV_LOGICAL_CORE_CONTRACT_FRAGMENT.cases:
        if isinstance(rule, DescriptorRule):
            assert rule.source_op not in (
                scalar_arithmetic.scalar_remf,
                vector.vector_remf,
            )


def test_shipping_float_arithmetic_covers_widths_lanes_and_capabilities() -> None:
    operations = {
        "vector.addf",
        "vector.subf",
        "vector.mulf",
        "vector.divf",
    }
    rules = [
        case
        for case in SPIRV_LOGICAL_CORE_CONTRACT_FRAGMENT.cases
        if isinstance(case, DescriptorRule)
        and case.source_op.name in operations
        and not case.descriptor.key.startswith("spirv.op_vector_times_scalar.")
    ]
    actual = set()
    for rule in rules:
        patterns = {
            guard.field: guard.type_pattern
            for guard in rule.guards
            if guard.kind == GuardKind.VALUE_TYPE
        }
        assert patterns.keys() == {"lhs", "rhs", "result"}
        assert patterns["lhs"] == patterns["rhs"] == patterns["result"]
        pattern = patterns["result"]
        actual.add((rule.source_op.name, pattern.element, pattern.lanes))
        availability_guards = [
            guard
            for guard in rule.guards
            if guard.kind == GuardKind.DESCRIPTOR_AVAILABLE
        ]
        assert bool(availability_guards) == (pattern.element != "f32")
        assert rule.emit[0].immediates == {
            "fastmath": SourceOpProject.instance_flags(mask=0x2E),
        }
    assert len(rules) == len(actual)
    assert actual == {
        (operation, element, lanes)
        for operation in operations
        for element in ("f16", "f32", "f64")
        for lanes in (1, 2, 3, 4)
    }


def test_scalar_float_arithmetic_projects_fastmath() -> None:
    source_ops = {
        getattr(scalar_arithmetic, f"scalar_{operation.source_op_key}")
        for operation in DIRECT_FLOAT_BINARY_OPERATIONS
    }
    rules = tuple(
        case
        for case in SPIRV_LOGICAL_CORE_CONTRACT_FRAGMENT.cases
        if isinstance(case, DescriptorRule) and case.source_op in source_ops
    )
    actual = set()
    for rule in rules:
        pattern = next(
            guard.type_pattern
            for guard in rule.guards
            if guard.kind == GuardKind.VALUE_TYPE and guard.field == "result"
        )
        actual.add((rule.source_op.name, pattern.element))
        assert rule.emit[0].immediates == {
            "fastmath": SourceOpProject.instance_flags(mask=0x2E),
        }

    assert len(rules) == len(actual)
    assert actual == {
        (f"scalar.{operation.source_op_key}", scalar.source_type)
        for operation in DIRECT_FLOAT_BINARY_OPERATIONS
        for scalar in FLOAT_SCALAR_ALU_TYPES
    }
