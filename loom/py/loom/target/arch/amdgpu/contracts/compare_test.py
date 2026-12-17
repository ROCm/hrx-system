# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests for AMDGPU comparison contract source tables."""

from __future__ import annotations

from loom.dialect.buffer import defs as buffer
from loom.dialect.index import defs as index
from loom.dialect.scalar import comparison as scalar
from loom.dialect.vector import defs as vector
from loom.dsl import I1, Op
from loom.target.arch.amdgpu.contracts.buffer import AMDGPU_BUFFER_CONTRACT_FRAGMENT
from loom.target.arch.amdgpu.contracts.compare import (
    AMDGPU_COMPARE_CONTRACT_DIALECT_OPS,
    AMDGPU_COMPARE_CONTRACT_FRAGMENT,
)
from loom.target.contract_fragments import iter_contract_fragment_registrations
from loom.target.contracts import (
    CompiledLowerRuleSet,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    GuardKind,
    LowerRule,
    Scalar,
    SourceValueKind,
    compile_lower_rule_set,
)

_COMPILED_RULES = compile_lower_rule_set(
    AMDGPU_COMPARE_CONTRACT_FRAGMENT,
    dialect_ops=AMDGPU_COMPARE_CONTRACT_DIALECT_OPS,
)


def _rules_for_source_op(
    compiled: CompiledLowerRuleSet, source_op: Op
) -> tuple[LowerRule, ...]:
    for span in compiled.spans:
        if span.source_op is source_op:
            return compiled.rules[span.rule_start : span.rule_start + span.rule_count]
    raise AssertionError(f"no lower-rule span for {source_op.name}")


def _descriptor_sequences(
    compiled: CompiledLowerRuleSet, source_op: Op
) -> tuple[tuple[str, ...], ...]:
    return tuple(
        tuple(
            compiled.emits[emit_index].descriptor.key
            for emit_index in range(rule.emit_start, rule.emit_start + rule.emit_count)
        )
        for rule in _rules_for_source_op(compiled, source_op)
    )


def test_native_mask_results_require_the_descriptor_register_shape() -> None:
    # A source i1 can also be a saved uniform Boolean in a single SGPR.
    # Check every direct binding, including carry/borrow and bitwise results.
    rules = (
        rule
        for registration in iter_contract_fragment_registrations()
        if registration.key.startswith("amdgpu.")
        for rule in registration.load().cases
        if isinstance(rule, DescriptorRule)
    )
    for rule in rules:
        predicates = {
            result.name
            for result in rule.source_op.results
            if result.type_constraint is I1
            or Guard.value_type(result.name, Scalar("i1")) in rule.guards
        }
        if not predicates:
            continue
        for emit in rule.emit:
            if not isinstance(emit, EmitDescriptorOp):
                continue
            for operand in emit.descriptor.operands:
                result = emit.results.get(operand.field_name)
                if (
                    result is None
                    or result.kind is not SourceValueKind.RESULT
                    or result.field not in predicates
                    or operand.unit_count != 2
                ):
                    continue
                (alternative,) = operand.reg_alts
                assert alternative.reg_class == "amdgpu.sgpr", emit.descriptor.key
                shape = (
                    Guard.low_value_register_class(result.field, alternative.reg_class),
                    Guard.low_value_register_unit_count(
                        result.field, operand.unit_count
                    ),
                )
                for guard in shape:
                    assert guard in rule.guards, (emit.descriptor.key, guard)


def test_scalar_float_classification_selects_cheapest_constant_form() -> None:
    compiled = _COMPILED_RULES
    assert _descriptor_sequences(compiled, scalar.scalar_isnanf) == tuple(
        (f"amdgpu.v_cmp_class_f{bit_width}.classes_inline",)
        for bit_width in (16, 32, 64)
    )
    for source_op in (scalar.scalar_isinff, scalar.scalar_isfinitef):
        assert _descriptor_sequences(compiled, source_op) == tuple(
            sequence
            for bit_width in (16, 32, 64)
            for sequence in (
                (f"amdgpu.v_cmp_class_f{bit_width}.classes_lit",),
                ("amdgpu.s_mov_b32", f"amdgpu.v_cmp_class_f{bit_width}"),
            )
        )


def test_vector_float_classification_publishes_all_native_widths() -> None:
    compiled = _COMPILED_RULES
    for source_op in (
        vector.vector_isnanf,
        vector.vector_isinff,
        vector.vector_isfinitef,
    ):
        rules = _rules_for_source_op(compiled, source_op)
        assert len(rules) == 3
        assert all(rule.emit_count == 0 for rule in rules)


def test_scalar_address_comparisons_materialize_source_carriers() -> None:
    compiled = _COMPILED_RULES
    address_patterns = {Scalar("index"), Scalar("offset")}
    address_sgpr_materializer_index = next(
        materializer_index
        for materializer_index, materializer in enumerate(
            AMDGPU_COMPARE_CONTRACT_FRAGMENT.materializers, start=1
        )
        if materializer.name == "address_compare_sgpr"
    )
    direct_low_guard_kinds = {
        GuardKind.LOW_VALUE_REGISTER_CLASS,
        GuardKind.LOW_VALUE_REGISTER_UNIT_COUNT,
        GuardKind.LOW_VALUE_REGISTER_UNIT_COUNT_EQ,
    }
    address_rule_count = 0
    scalar_rule_count = 0
    for rule in _rules_for_source_op(compiled, index.index_cmp):
        guards = compiled.guards[rule.guard_start : rule.guard_start + rule.guard_count]
        type_patterns = {
            compiled.type_patterns[guard.type_pattern_index].type_pattern
            for guard in guards
            if guard.kind is GuardKind.VALUE_TYPE
        }
        if not address_patterns.intersection(type_patterns):
            continue
        address_rule_count += 1
        uses_address_sgpr_materializer = any(
            guard.kind is GuardKind.VALUE_MATERIALIZABLE
            and compiled.value_refs[guard.value_ref_index].materializer_index
            == address_sgpr_materializer_index
            for guard in guards
        )
        if uses_address_sgpr_materializer:
            scalar_rule_count += 1
        for guard in guards:
            if guard.kind not in direct_low_guard_kinds:
                continue
            value_ref = compiled.value_refs[guard.value_ref_index]
            assert value_ref.kind is not SourceValueKind.OPERAND
            if guard.kind is GuardKind.LOW_VALUE_REGISTER_UNIT_COUNT_EQ:
                other_value_ref = compiled.value_refs[guard.other_value_ref_index]
                assert other_value_ref.kind is not SourceValueKind.OPERAND
        for emit in compiled.emits[rule.emit_start : rule.emit_start + rule.emit_count]:
            value_refs = compiled.value_refs[
                emit.operand_ref_start : emit.operand_ref_start + emit.operand_ref_count
            ]
            for value_ref in value_refs:
                if value_ref.kind is SourceValueKind.OPERAND:
                    assert value_ref.materializer_index != 0
    assert address_rule_count != 0
    assert scalar_rule_count != 0


def test_wide_scalar_comparisons_cover_types_predicates_and_result_carriers() -> None:
    signatures = []
    for rule in AMDGPU_COMPARE_CONTRACT_FRAGMENT.cases:
        if not isinstance(rule, DescriptorRule):
            continue
        operand_type = next(
            (
                guard.type_pattern
                for guard in rule.guards
                if guard.field == "lhs" and guard.kind is GuardKind.VALUE_TYPE
            ),
            None,
        )
        if operand_type == Scalar("i64"):
            assert rule.source_op is scalar.scalar_cmpi
        elif not any(guard.materializer == "address_sgpr64" for guard in rule.guards):
            continue
        predicate = next(
            guard.enum_keyword
            for guard in rule.guards
            if guard.kind is GuardKind.ENUM_ATTR_EQUALS
        )
        result_class = next(
            guard.register_class
            for guard in rule.guards
            if guard.field == "result"
            and guard.kind is GuardKind.LOW_VALUE_REGISTER_CLASS
        )
        signatures.append((operand_type, predicate, result_class))
    assert len(signatures) == len(set(signatures))
    assert set(signatures) == {
        (Scalar(kind), predicate, result_class)
        for kind in ("i64", "index", "offset")
        for predicate in (
            "eq",
            "ne",
            "slt",
            "sle",
            "sgt",
            "sge",
            "ult",
            "ule",
            "ugt",
            "uge",
        )
        for result_class in ("amdgpu.scc", "amdgpu.sgpr")
    }


def test_compact_offset_comparisons_preserve_unsigned_magnitude() -> None:
    signed_word_prefixes = tuple(
        prefix
        for relation in ("lt", "le", "gt", "ge")
        for prefix in (f"amdgpu.s_cmp_{relation}_i32", f"amdgpu.v_cmp_s{relation}_i32")
    )
    for rule in AMDGPU_COMPARE_CONTRACT_FRAGMENT.cases:
        if not isinstance(rule, DescriptorRule) or not any(
            guard.field == "lhs" and guard.type_pattern == Scalar("offset")
            for guard in rule.guards
        ):
            continue
        for emit in rule.emit:
            if isinstance(emit, EmitDescriptorOp):
                assert not emit.descriptor.key.startswith(signed_word_prefixes)


def test_buffer_positions_cover_address_offset_and_predicate_carriers() -> None:
    # Full-address additions materialize both signed and unsigned positions.
    # Segment coordinates use the existing narrow carrier.
    signatures = []
    for rule in AMDGPU_BUFFER_CONTRACT_FRAGMENT.cases:
        if (
            not isinstance(rule, DescriptorRule)
            or rule.source_op is not buffer.buffer_compare_address
        ):
            continue
        spaces = {
            guard.field: guard.memory_spaces
            for guard in rule.guards
            if guard.kind is GuardKind.VALUE_MEMORY_SPACE
        }
        if spaces["lhs"] != spaces["rhs"]:
            # Unknown flat addresses provide no proof of disjointness.
            assert "unknown" not in spaces["lhs"] + spaces["rhs"]
            assert "generic" not in spaces["lhs"] + spaces["rhs"]
            continue
        counts = {
            guard.field: guard.count
            for guard in rule.guards
            if guard.kind is GuardKind.LOW_VALUE_REGISTER_UNIT_COUNT
        }
        predicate = next(
            guard.enum_keyword
            for guard in rule.guards
            if guard.kind is GuardKind.ENUM_ATTR_EQUALS
        )
        result_class = next(
            guard.register_class
            for guard in rule.guards
            if guard.field == "result"
            and guard.kind is GuardKind.LOW_VALUE_REGISTER_CLASS
        )
        if counts["lhs"] == 2:
            positions = {
                guard.field: guard.materializer
                for guard in rule.guards
                if guard.kind is GuardKind.VALUE_MATERIALIZABLE
            }
            materializer = (
                "address_vgpr64" if counts["result"] == 2 else "address_sgpr64"
            )
            assert positions["lhs_offset"] == positions["rhs_offset"] == materializer
        else:
            assert counts["lhs_offset"] == counts["rhs_offset"] == 1
        signatures.append(
            (
                spaces["lhs"][0],
                predicate,
                result_class,
                counts["result"],
            )
        )
    assert len(signatures) == len(set(signatures))
    assert set(signatures) == {
        (space, predicate, register_class, result_units)
        for space in ("unknown", "private", "workgroup")
        for predicate in ("eq", "ne")
        for register_class, result_units in (
            ("amdgpu.scc", 1),
            ("amdgpu.sgpr", 1),
            ("amdgpu.sgpr", 2),
        )
    }
