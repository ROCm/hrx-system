# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest

from loom.dialect.buffer import ALL_BUFFER_OPS
from loom.dialect.buffer import defs as buffer
from loom.dialect.cfg import ALL_CFG_OPS, cfg_cond_br
from loom.dialect.scalar import ALL_SCALAR_OPS
from loom.dialect.scalar import analysis as scalar_analysis
from loom.dialect.scalar import arithmetic as scalar_arithmetic
from loom.dialect.scalar import bitwise as scalar_bitwise
from loom.dialect.scalar import comparison as scalar_comparison
from loom.dialect.scalar import conversion as scalar_conversion
from loom.dialect.vector import ALL_VECTOR_OPS
from loom.dialect.vector import defs as vector
from loom.dsl import ANY, PURE, EncodingOperandSummaryDef, Op, Operand
from loom.scalar_type import ScalarTypeKind
from loom.target.contracts import (
    LOWER_EMIT_FLAG_BIND_RESULTS_TO_REFS,
    LOWER_EMIT_FLAG_RECORD_SOURCE_MEMORY,
    LOWER_EMIT_FLAG_RESULT_DESCRIPTOR_TYPE,
    LOWER_RULE_FLAG_CONTRACT_ONLY,
    LOWER_RULE_FLAG_NONLOCAL_SOURCE_GRAPH,
    LOWER_RULE_FLAG_ORDINAL_VALUE_ALIAS,
    LOWER_RULE_PRIMARY_EMIT_NONE,
    LOWER_RULE_PRIORITY_SHIFT,
    AttrProject,
    ContractFragment,
    DescriptorEmitForm,
    DescriptorOperandMaterialization,
    DescriptorResultType,
    DescriptorRule,
    DirectDescriptorCase,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterCopy,
    EmitRegisterMove,
    EmitRegisterSlice,
    Guard,
    GuardDiagnostic,
    GuardKind,
    LowerAttrCopy,
    LowerAttrCopyKind,
    LowerEmitKind,
    OperandSegmentProject,
    OrdinalValueAliasRule,
    ReadOnlyDataLiteral,
    RecipeRule,
    Scalar,
    SignedDivisorMagicKind,
    SourceMemoryAddressBase,
    SourceMemoryAddressCoordinateType,
    SourceMemoryAddressLayout,
    SourceMemoryAddressMaterializer,
    SourceMemoryByteOffsetMaterializer,
    SourceMemoryConstraint,
    SourceMemoryDynamicIndexSource,
    SourceMemoryOperation,
    SourceMemoryProject,
    SourceMemoryRootKind,
    SourceNode,
    SourceNodeRelation,
    SourceOpProject,
    SourceValueKind,
    TypePattern,
    UnsupportedRule,
    ValueAliasRule,
    ValueElideRule,
    ValueMaterializer,
    ValueProject,
    ValueRef,
    ValueTypeProject,
    Vector,
    binary_descriptor_rules,
    compile_lower_rule_set,
)
from loom.target.low_descriptors import (
    Descriptor,
    Effect,
    EffectKind,
    EnumDomain,
    EnumValue,
    Immediate,
    ImmediateFlag,
    ImmediateKind,
    MemorySpace,
)
from loom.target.test.descriptors import (
    TEST_LOW_ACCUMULATE_V8I32_DESCRIPTOR,
    TEST_LOW_ADD_F32_DESCRIPTOR,
    TEST_LOW_ADD_I32_DESCRIPTOR,
    TEST_LOW_AMBIGUOUS_DESCRIPTOR,
    TEST_LOW_CONST_I32_DESCRIPTOR,
    TEST_LOW_CORE_DESCRIPTOR_SET,
    TEST_LOW_FROM_ELEMENTS_V4I32_DESCRIPTOR,
    TEST_LOW_LOAD_INDEX_V4I32_DESCRIPTOR,
    TEST_LOW_LOAD_V4I32_DESCRIPTOR,
    TEST_LOW_MUL_I32_DESCRIPTOR,
    TEST_LOW_NATIVE_COND_BR_I32_DESCRIPTOR,
    TEST_LOW_REMATERIALIZE_I32_DESCRIPTOR,
    TEST_LOW_TIED_ANY_DESCRIPTOR,
)


def test_memory_flags_do_not_shift_cache_policy_guard_indices() -> None:
    table = ContractFragment(
        name="test.memory-cache-attributes",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            RecipeRule(
                source_op=vector.vector_load,
                guards=(
                    Guard.attr_kind("cache_scope", "enum"),
                    Guard.attr_kind("cache_temporal", "enum"),
                    Guard.enum_attr_equals("cache_scope", "device"),
                ),
            )
        ],
    )
    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})
    assert [guard.attr_index for guard in compiled.guards] == [0, 1, 0]


def test_compile_lower_rule_set_compiles_enum_set_guard() -> None:
    table = ContractFragment(
        name="test.enum-set-guard",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            RecipeRule(
                source_op=scalar_comparison.scalar_cmpi,
                guards=(Guard.enum_attr_in("predicate", ("eq", "uge")),),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.guards) == 1
    assert compiled.guards[0].kind == GuardKind.ENUM_ATTR_IN
    assert compiled.guards[0].u64 == (1 << 0) | (1 << 9)


def test_compile_lower_rule_set_compiles_low_value_representation_guard() -> None:
    table = ContractFragment(
        name="test.low-value-representation",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            RecipeRule(
                source_op=scalar_arithmetic.scalar_addi,
                guards=(Guard.low_value_representation("result", 17),),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.guards) == 1
    guard = compiled.guards[0]
    assert guard.kind is GuardKind.LOW_VALUE_REPRESENTATION
    assert guard.u64 == 17
    value_ref = compiled.value_refs[guard.value_ref_index]
    assert value_ref.kind is SourceValueKind.RESULT
    assert value_ref.index == 0


def test_low_value_representation_guard_rejects_none_sentinel() -> None:
    with pytest.raises(ValueError, match="representation in \\[0, 65534\\]"):
        ContractFragment(
            name="test.invalid-low-value-representation",
            descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
            cases=[
                RecipeRule(
                    source_op=scalar_arithmetic.scalar_addi,
                    guards=(Guard.low_value_representation("result", 0xFFFF),),
                )
            ],
        )


def _add_f32_flags_descriptor_set():
    descriptor = replace(
        TEST_LOW_ADD_F32_DESCRIPTOR,
        key="test.add.f32.flags",
        immediates=(
            Immediate(
                "fast_math_flags",
                ImmediateKind.UNSIGNED,
                bit_width=7,
                unsigned_max=0x7F,
            ),
        ),
    )
    return descriptor, replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(*TEST_LOW_CORE_DESCRIPTOR_SET.descriptors, descriptor),
    )


def test_compile_structural_register_emits() -> None:
    i32 = Scalar("i32")
    v2i32 = Vector("i32", lanes=2)
    fragment = ContractFragment(
        name="test.structural-register-emits",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=(
            DescriptorRule(
                source_op=vector.vector_from_elements,
                guards=(
                    Guard.operand_segment_count("elements", 2),
                    Guard.value_type("result", v2i32),
                ),
                emit=(
                    EmitRegisterConcat(
                        sources=(
                            ValueRef.operand("elements", element=0),
                            ValueRef.operand("elements", element=1),
                        ),
                        result=ValueRef.temporary("pair"),
                        unit_count=2,
                    ),
                    EmitRegisterMove(
                        source=ValueRef.temporary("pair"),
                        result=ValueRef.result("result"),
                    ),
                ),
            ),
            DescriptorRule(
                source_op=vector.vector_extract,
                guards=(
                    Guard.i64_array_count("static_indices", 1),
                    Guard.i64_array_element_range("static_indices", 0, 1, 1),
                    Guard.value_type("source", v2i32),
                    Guard.value_type("result", i32),
                ),
                emit=(
                    EmitRegisterSlice(
                        source=ValueRef.operand("source"),
                        result=ValueRef.temporary("reclassified"),
                        unit_offset=1,
                        unit_count=1,
                        result_register_class="test.i32",
                    ),
                    EmitRegisterMove(
                        source=ValueRef.temporary("reclassified"),
                        result=ValueRef.temporary("moved"),
                        result_type=ValueRef.temporary("reclassified"),
                    ),
                    EmitRegisterSlice(
                        source=ValueRef.temporary("moved"),
                        result=ValueRef.result("result"),
                    ),
                ),
            ),
            DescriptorRule(
                source_op=scalar_conversion.scalar_bitcast,
                guards=(
                    Guard.value_type("input", i32),
                    Guard.value_type("result", Scalar("f32")),
                ),
                emit=(
                    EmitRegisterCopy(
                        source=ValueRef.operand("input"),
                        result=ValueRef.result("result"),
                    ),
                ),
            ),
        ),
    )

    compiled = compile_lower_rule_set(
        fragment,
        dialect_ops={
            "scalar": ALL_SCALAR_OPS,
            "vector": ALL_VECTOR_OPS,
        },
    )

    assert all(emit.descriptor is None for emit in compiled.emits)
    assert all(
        rule.primary_emit_ordinal == LOWER_RULE_PRIMARY_EMIT_NONE
        for rule in compiled.rules
    )
    rules_by_source_op = {rule.source_op: rule for rule in compiled.rules}

    concat_emit = compiled.emits[
        rules_by_source_op[vector.vector_from_elements].emit_start
    ]
    assert concat_emit.kind is LowerEmitKind.REGISTER_CONCAT
    assert concat_emit.operand_ref_count == 2
    assert concat_emit.structural_unit_count == 2

    extract_rule = rules_by_source_op[vector.vector_extract]
    slice_emits = compiled.emits[
        extract_rule.emit_start : extract_rule.emit_start + extract_rule.emit_count
    ]
    assert tuple(emit.kind for emit in slice_emits) == (
        LowerEmitKind.REGISTER_SLICE_CLASS,
        LowerEmitKind.REGISTER_MOVE,
        LowerEmitKind.REGISTER_SLICE,
    )
    assert slice_emits[0].operand_ref_count == 1
    assert slice_emits[0].structural_offset == 1
    assert slice_emits[0].structural_unit_count == 1
    assert slice_emits[0].flags == LOWER_EMIT_FLAG_BIND_RESULTS_TO_REFS
    assert (
        slice_emits[0].result_register_class_id
        == TEST_LOW_CORE_DESCRIPTOR_SET.reg_class_ids["test.i32"]
    )
    temporary_type_ref = compiled.value_refs[slice_emits[1].result_ref_start]
    assert temporary_type_ref.kind is SourceValueKind.TEMPORARY
    assert (
        temporary_type_ref.index
        == compiled.value_refs[slice_emits[0].result_bind_ref_start].index
    )
    assert slice_emits[2].operand_ref_count == 1
    assert slice_emits[2].structural_offset == 0

    copy_emit = compiled.emits[
        rules_by_source_op[scalar_conversion.scalar_bitcast].emit_start
    ]
    assert copy_emit.kind is LowerEmitKind.REGISTER_COPY
    assert copy_emit.operand_ref_count == 1
    assert copy_emit.result_ref_count == 1


def test_compile_descriptor_result_type_from_preceding_temporary() -> None:
    descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    fragment = ContractFragment(
        name="temporary.result_type",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=(
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_addi,
                descriptor=descriptor,
                guards=(Guard.value_type("result", Scalar("i32")),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=descriptor,
                        operands={
                            "lhs": ValueRef.operand("lhs"),
                            "rhs": ValueRef.operand("rhs"),
                        },
                        results={"dst": ValueRef.temporary("partial")},
                        result_types={"dst": Scalar("i32")},
                        form=DescriptorEmitForm.OP,
                    ),
                    EmitDescriptorOp(
                        descriptor=descriptor,
                        operands={
                            "lhs": ValueRef.temporary("partial"),
                            "rhs": ValueRef.operand("rhs"),
                        },
                        results={"dst": ValueRef.result("result")},
                        result_types={"dst": ValueRef.temporary("partial")},
                        form=DescriptorEmitForm.OP,
                    ),
                ),
            ),
        ),
    )
    compiled = compile_lower_rule_set(fragment, dialect_ops={"scalar": ALL_SCALAR_OPS})
    first, second = compiled.emits
    temporary = compiled.value_refs[first.result_bind_ref_start]
    result_type = compiled.value_refs[second.result_ref_start]
    assert result_type.kind is SourceValueKind.TEMPORARY
    assert result_type.index == temporary.index
    assert (
        compiled.value_refs[second.result_bind_ref_start].kind is SourceValueKind.RESULT
    )


def test_compile_register_copy_from_selected_source_memory_root() -> None:
    source_memory = SourceMemoryConstraint(
        operation=SourceMemoryOperation.VIEW_CARRIER,
        root_kind=SourceMemoryRootKind.ANY,
        memory_spaces=("unknown", "global"),
        element_byte_count=4,
        vector_lane_count=1,
        vector_lane_byte_stride=4,
        static_byte_offset=0,
    )
    equivalent_source_memory = SourceMemoryConstraint(
        operation=SourceMemoryOperation.VIEW_CARRIER,
        root_kind=SourceMemoryRootKind.ANY,
        memory_spaces=("unknown", "global"),
        element_byte_count=4,
        vector_lane_count=1,
        vector_lane_byte_stride=4,
        static_byte_offset=0,
    )
    fragment = ContractFragment(
        name="test.source-memory-root-copy",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=(
            DescriptorRule(
                source_op=buffer.buffer_view,
                emit=(
                    EmitRegisterCopy(
                        source=ValueRef.source_memory_root(),
                        result=ValueRef.temporary("root"),
                        result_type=ValueRef.result("result"),
                        source_memory=source_memory,
                    ),
                    EmitRegisterCopy(
                        source=ValueRef.source_memory_root(),
                        result=ValueRef.result("result"),
                        source_memory=equivalent_source_memory,
                    ),
                ),
            ),
        ),
    )

    compiled = compile_lower_rule_set(
        fragment,
        dialect_ops={"buffer": ALL_BUFFER_OPS},
    )

    assert len(compiled.source_memories) == 1
    assert compiled.source_memories[0].constraint is source_memory
    assert len(compiled.emits) == 2
    for emit in compiled.emits:
        assert emit.kind is LowerEmitKind.REGISTER_COPY
        assert emit.source_memory_ordinal == 1
        source = compiled.value_refs[emit.operand_ref_start]
        assert source.kind is SourceValueKind.SOURCE_MEMORY_ROOT


@pytest.mark.parametrize("materialize", [False, True])
def test_compile_exact_lane_origin_operand_reference(materialize: bool) -> None:
    materializer = ValueMaterializer(
        name="test_origin",
        can_materialize="test_origin_can_materialize",
        result_type="test_origin_result_type",
        materialize="test_origin_materialize",
        header="test/origin.h",
    )
    origin_ref = ValueRef.exact_lane_origin_operand("lhs")
    if materialize:
        origin_ref = replace(origin_ref, materializer=materializer.name)
    fragment = ContractFragment(
        name="test.exact-lane-origin",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        materializers=(materializer,) if materialize else (),
        cases=(
            DescriptorRule(
                source_op=vector.vector_mulf,
                descriptor=TEST_LOW_ADD_F32_DESCRIPTOR,
                guards=(
                    Guard.exact_lane_origin_type(
                        "lhs",
                        Vector("bf16", lanes=16),
                    ),
                    Guard.value_type("rhs", Vector("f32", lanes=16)),
                    Guard.value_type("result", Vector("f32", lanes=16)),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_F32_DESCRIPTOR,
                        operands={
                            "lhs": origin_ref,
                            "rhs": ValueRef.operand("rhs"),
                        },
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            ),
        ),
    )

    compiled = compile_lower_rule_set(
        fragment,
        dialect_ops={"vector": ALL_VECTOR_OPS},
    )

    origin_guard_ref = compiled.value_refs[compiled.guards[0].value_ref_index]
    assert origin_guard_ref.kind is SourceValueKind.EXACT_LANE_ORIGIN_OPERAND
    emit = compiled.emits[compiled.rules[0].emit_start]
    origin_operand_ref = compiled.value_refs[emit.operand_ref_start]
    assert origin_operand_ref.kind is SourceValueKind.EXACT_LANE_ORIGIN_OPERAND
    assert origin_operand_ref.materializer_index == (1 if materialize else 0)


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("materialize", [False, True])
def test_compile_uniform_element_origin_operand_reference(
    exact: bool, materialize: bool
) -> None:
    materializer = ValueMaterializer(
        name="test_origin",
        can_materialize="test_origin_can_materialize",
        result_type="test_origin_result_type",
        materialize="test_origin_materialize",
        header="test/origin.h",
    )
    origin_guard = (
        Guard.exact_uniform_element_origin_type("rhs", Scalar("bf16"))
        if exact
        else Guard.uniform_element_origin_type("rhs", Scalar("f32"))
    )
    origin_ref = (
        ValueRef.exact_uniform_element_origin_operand("rhs")
        if exact
        else ValueRef.uniform_element_origin_operand("rhs")
    )
    if materialize:
        origin_ref = replace(origin_ref, materializer=materializer.name)
    fragment = ContractFragment(
        name="test.exact-uniform-element-origin",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        materializers=(materializer,) if materialize else (),
        cases=(
            DescriptorRule(
                source_op=vector.vector_mulf,
                descriptor=TEST_LOW_ADD_F32_DESCRIPTOR,
                guards=(
                    Guard.value_type("lhs", Vector("f32", lanes=16)),
                    origin_guard,
                    Guard.value_type("result", Vector("f32", lanes=16)),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_F32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.operand("lhs"),
                            "rhs": origin_ref,
                        },
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            ),
        ),
    )

    compiled = compile_lower_rule_set(
        fragment,
        dialect_ops={"vector": ALL_VECTOR_OPS},
    )

    origin_guard_ref = compiled.value_refs[compiled.guards[1].value_ref_index]
    assert origin_guard_ref.kind is origin_ref.kind
    emit = compiled.emits[compiled.rules[0].emit_start]
    origin_operand_ref = compiled.value_refs[emit.operand_ref_start + 1]
    assert origin_operand_ref.kind is origin_ref.kind
    assert origin_operand_ref.materializer_index == (1 if materialize else 0)


def test_compile_variadic_result_element_refs() -> None:
    fragment = ContractFragment(
        name="test.variadic-result-elements",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=(
            DescriptorRule(
                source_op=scalar_analysis.scalar_assume,
                guards=(Guard.operand_segment_count("values", 2),),
                emit=(
                    EmitRegisterCopy(
                        source=ValueRef.operand("values", element=0),
                        result=ValueRef.result("results", element=0),
                    ),
                    EmitRegisterCopy(
                        source=ValueRef.operand("values", element=1),
                        result=ValueRef.result("results", element=1),
                    ),
                ),
            ),
        ),
    )

    compiled = compile_lower_rule_set(
        fragment,
        dialect_ops={"scalar": ALL_SCALAR_OPS},
    )

    result_refs = tuple(
        compiled.value_refs[emit.result_bind_ref_start] for emit in compiled.emits
    )
    assert tuple(ref.kind for ref in result_refs) == (
        SourceValueKind.RESULT,
        SourceValueKind.RESULT,
    )
    assert tuple(ref.index for ref in result_refs) == (0, 0)
    assert tuple(ref.element_index for ref in result_refs) == (0, 1)


def test_compile_forward_related_source_node() -> None:
    fragment = ContractFragment(
        name="test.forward-related-source-node",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=(
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_addi,
                descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                source_nodes=(
                    SourceNode.adjacent_unique_user(
                        "consumer",
                        source_op=scalar_arithmetic.scalar_muli,
                        parent_result=ValueRef.result("result"),
                        node_operand=ValueRef.operand("lhs"),
                        guards=(Guard.value_type("result", Scalar("i32")),),
                    ),
                ),
                guards=(Guard.value_type("lhs", Scalar("i32")),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.operand("lhs"),
                            "rhs": ValueRef.operand("rhs", source_node="consumer"),
                        },
                        results={
                            "dst": ValueRef.result("result", source_node="consumer")
                        },
                    ),
                ),
            ),
        ),
    )

    compiled = compile_lower_rule_set(fragment, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.rules) == 1
    assert compiled.rules[0].source_node_start == 0
    assert compiled.rules[0].source_node_count == 1
    assert len(compiled.source_nodes) == 1
    source_node = compiled.source_nodes[0]
    assert source_node.relation is SourceNodeRelation.ADJACENT_UNIQUE_USER
    assert source_node.source_op is scalar_arithmetic.scalar_muli
    assert source_node.parent_node_index == 0
    assert source_node.guard_count == 1
    parent_ref = compiled.value_refs[source_node.parent_value_ref_index]
    node_ref = compiled.value_refs[source_node.node_value_ref_index]
    assert parent_ref.kind is SourceValueKind.RESULT
    assert parent_ref.source_node_index == 0
    assert node_ref.kind is SourceValueKind.OPERAND
    assert node_ref.source_node_index == 1
    node_guard = compiled.guards[source_node.guard_start]
    assert compiled.value_refs[node_guard.value_ref_index].source_node_index == 0
    emit = compiled.emits[0]
    emit_refs = compiled.value_refs[
        emit.operand_ref_start : emit.operand_ref_start + emit.operand_ref_count
    ]
    assert tuple(ref.source_node_index for ref in emit_refs) == (0, 1)
    result_ref_index = (
        emit.result_bind_ref_start
        if emit.flags & LOWER_EMIT_FLAG_BIND_RESULTS_TO_REFS
        else emit.result_ref_start
    )
    result_ref = compiled.value_refs[result_ref_index]
    assert result_ref.source_node_index == 1


def test_compile_backward_related_source_node() -> None:
    fragment = ContractFragment(
        name="test.backward-related-source-node",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=(
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_muli,
                descriptor=TEST_LOW_MUL_I32_DESCRIPTOR,
                source_nodes=(
                    SourceNode.adjacent_definition(
                        "producer",
                        source_op=scalar_arithmetic.scalar_addi,
                        parent_operand=ValueRef.operand("lhs"),
                        node_result=ValueRef.result("result"),
                    ),
                ),
                guards=(Guard.value_type("result", Scalar("i32")),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_MUL_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.operand("lhs", source_node="producer"),
                            "rhs": ValueRef.operand("rhs"),
                        },
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            ),
        ),
    )

    compiled = compile_lower_rule_set(fragment, dialect_ops={"scalar": ALL_SCALAR_OPS})

    source_node = compiled.source_nodes[0]
    assert source_node.relation is SourceNodeRelation.ADJACENT_DEFINITION
    assert source_node.parent_node_index == 0
    parent_ref = compiled.value_refs[source_node.parent_value_ref_index]
    node_ref = compiled.value_refs[source_node.node_value_ref_index]
    assert parent_ref.kind is SourceValueKind.OPERAND
    assert parent_ref.source_node_index == 0
    assert node_ref.kind is SourceValueKind.RESULT
    assert node_ref.source_node_index == 1


def test_compile_attr_projection_from_related_source_node() -> None:
    immediate = Immediate(
        "predicate",
        ImmediateKind.UNSIGNED,
        bit_width=8,
    )
    descriptor = replace(TEST_LOW_ADD_I32_DESCRIPTOR, immediates=(immediate,))
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=tuple(
            descriptor
            if existing_descriptor == TEST_LOW_ADD_I32_DESCRIPTOR
            else existing_descriptor
            for existing_descriptor in TEST_LOW_CORE_DESCRIPTOR_SET.descriptors
        ),
    )
    fragment = ContractFragment(
        name="test.related-source-node-attr",
        descriptor_set=descriptor_set,
        cases=(
            DescriptorRule(
                source_op=scalar_bitwise.scalar_andi,
                descriptor=descriptor,
                source_nodes=(
                    SourceNode.exclusive_definition(
                        "producer",
                        source_op=scalar_comparison.scalar_cmpi,
                        parent_operand=ValueRef.operand("lhs"),
                        node_result=ValueRef.result("result"),
                    ),
                ),
                guards=(Guard.value_type("result", Scalar("i32")),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=descriptor,
                        operands={
                            "lhs": ValueRef.operand("lhs"),
                            "rhs": ValueRef.operand("rhs"),
                        },
                        results={"dst": ValueRef.result("result")},
                        immediates={
                            "predicate": AttrProject.direct("predicate").in_source_node(
                                "producer"
                            )
                        },
                    ),
                ),
            ),
        ),
    )

    compiled = compile_lower_rule_set(fragment, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.attr_copies) == 1
    attr_copy = compiled.attr_copies[0]
    assert attr_copy.kind is LowerAttrCopyKind.DIRECT
    assert attr_copy.source_node_index == 1
    predicate_attr = scalar_comparison.scalar_cmpi.attr("predicate")
    assert predicate_attr is not None
    assert attr_copy.source_attr_index == scalar_comparison.scalar_cmpi.attrs.index(
        predicate_attr
    )


def test_attr_projection_rejects_unknown_related_source_node() -> None:
    project = AttrProject.direct("predicate").in_source_node("missing")

    _expect_value_error(
        lambda: project.validate(
            scalar_arithmetic.scalar_addi,
            TEST_LOW_CORE_DESCRIPTOR_SET,
            TEST_LOW_ADD_I32_DESCRIPTOR,
            "predicate",
            source_ops={"": scalar_arithmetic.scalar_addi},
        ),
        "references unknown source node 'missing'",
    )


def test_compile_source_graph_records_only_root_op_kind() -> None:
    fragment = ContractFragment(
        name="test.nonlocal-source-graph",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=(
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_addi,
                descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                source_nodes=(
                    SourceNode.exclusive_user(
                        "multiply",
                        source_op=scalar_arithmetic.scalar_muli,
                        parent_result=ValueRef.result("result"),
                        node_operand=ValueRef.operand("lhs"),
                        guards=(Guard.value_type("rhs", Scalar("i32")),),
                    ),
                    SourceNode.adjacent_unique_user(
                        "consumer",
                        source_op=scalar_arithmetic.scalar_subi,
                        parent="multiply",
                        parent_result=ValueRef.result("result"),
                        node_operand=ValueRef.operand("lhs"),
                        guards=(
                            Guard.value_type("rhs", Scalar("i32")),
                            Guard.value_type("result", Scalar("i32")),
                        ),
                    ),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.operand("rhs", source_node="multiply"),
                            "rhs": ValueRef.operand("rhs", source_node="consumer"),
                        },
                        results={
                            "dst": ValueRef.result("result", source_node="consumer")
                        },
                    ),
                ),
            ),
        ),
    )

    compiled = compile_lower_rule_set(fragment, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert compiled.rules[0].flags == LOWER_RULE_FLAG_NONLOCAL_SOURCE_GRAPH
    assert tuple(node.relation for node in compiled.source_nodes) == (
        SourceNodeRelation.EXCLUSIVE_USER,
        SourceNodeRelation.ADJACENT_UNIQUE_USER,
    )
    assert compiled.source_graph_root_op_kinds == (
        (scalar_arithmetic.scalar_addi.group.dialect_id << 8)
        | ALL_SCALAR_OPS.index(scalar_arithmetic.scalar_addi),
    )


def _native_compare_branch_rule(
    *, emit: tuple[EmitDescriptorOp, ...]
) -> ContractFragment:
    return ContractFragment(
        name="test.native-compare-branch",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=(
            DescriptorRule(
                source_op=cfg_cond_br,
                descriptor=TEST_LOW_NATIVE_COND_BR_I32_DESCRIPTOR,
                source_nodes=(
                    SourceNode.exclusive_definition(
                        "compare",
                        source_op=scalar_comparison.scalar_cmpi,
                        parent_operand=ValueRef.operand("condition"),
                        node_result=ValueRef.result("result"),
                        guards=(
                            Guard.value_type("lhs", Scalar("i32")),
                            Guard.value_type("rhs", Scalar("i32")),
                        ),
                    ),
                ),
                emit=emit,
                target_query=False,
            ),
        ),
    )


def _native_compare_branch_emit() -> EmitDescriptorOp:
    return EmitDescriptorOp(
        descriptor=TEST_LOW_NATIVE_COND_BR_I32_DESCRIPTOR,
        form=DescriptorEmitForm.COND_BR,
        operands={
            "lhs": ValueRef.operand("lhs", source_node="compare"),
            "rhs": ValueRef.operand("rhs", source_node="compare"),
        },
        immediates={
            "predicate": AttrProject.enum_ordinal("predicate").in_source_node("compare")
        },
    )


def test_compile_native_compare_branch_emit() -> None:
    compiled = compile_lower_rule_set(
        _native_compare_branch_rule(emit=(_native_compare_branch_emit(),)),
        dialect_ops={"cfg": ALL_CFG_OPS, "scalar": ALL_SCALAR_OPS},
    )

    assert compiled.emits[0].kind is LowerEmitKind.DESCRIPTOR_COND_BR
    assert compiled.emits[0].result_ref_count == 0
    assert compiled.attr_copies[0].kind is LowerAttrCopyKind.ENUM_ORDINAL
    assert compiled.attr_copies[0].source_node_index == 1
    assert compiled.source_nodes[0].relation is SourceNodeRelation.EXCLUSIVE_DEFINITION
    assert compiled.source_graph_root_op_kinds == (
        (cfg_cond_br.group.dialect_id << 8) | ALL_CFG_OPS.index(cfg_cond_br),
    )


def test_native_compare_branch_must_be_final_emit() -> None:
    trailing_emit = EmitDescriptorOp(
        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
        operands={
            "lhs": ValueRef.operand("lhs", source_node="compare"),
            "rhs": ValueRef.operand("rhs", source_node="compare"),
        },
        results={"dst": ValueRef.temporary("dead")},
        result_types={"dst": Scalar("i32")},
    )

    with pytest.raises(ValueError, match="must be the final emit"):
        _native_compare_branch_rule(emit=(_native_compare_branch_emit(), trailing_emit))


def test_related_source_node_requires_observable_result() -> None:
    pure_sink = Op(
        "test.pure_sink",
        operands=[Operand("input", ANY)],
        traits=[PURE],
    )
    source_node = SourceNode.exclusive_user(
        "sink",
        source_op=pure_sink,
        parent_result=ValueRef.result("result"),
        node_operand=ValueRef.operand("input"),
    )

    with pytest.raises(ValueError, match="must produce a result"):
        source_node.validate({"": scalar_arithmetic.scalar_addi})


def test_compile_related_source_node_from_variadic_root_operand() -> None:
    fragment = ContractFragment(
        name="test.variadic-root-related-source-node",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=(
            DescriptorRule(
                source_op=vector.vector_concat,
                descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                source_nodes=(
                    SourceNode.adjacent_definition(
                        "producer",
                        source_op=vector.vector_splat,
                        parent_operand=ValueRef.operand("inputs", element=1),
                        node_result=ValueRef.result("result"),
                        guards=(
                            Guard.value_type("scalar", Scalar("i32")),
                            Guard.value_type("result", Vector("i32", lanes=1)),
                        ),
                    ),
                    SourceNode.adjacent_unique_user(
                        "consumer",
                        source_op=vector.vector_concat,
                        parent_result=ValueRef.result("result"),
                        node_operand=ValueRef.operand("inputs"),
                        guards=(
                            Guard.operand_segment_count("inputs", 2),
                            Guard.value_type("inputs", Vector("i32", lanes=2)),
                            Guard.value_type(
                                "inputs", Vector("i32", lanes=1), element=1
                            ),
                            Guard.value_type("result", Vector("i32", lanes=3)),
                        ),
                    ),
                ),
                guards=(
                    Guard.operand_segment_count("inputs", 2),
                    Guard.value_type("inputs", Vector("i32", lanes=1)),
                    Guard.value_type("inputs", Vector("i32", lanes=1), element=1),
                    Guard.value_type("result", Vector("i32", lanes=2)),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.operand("inputs"),
                            "rhs": ValueRef.operand("scalar", source_node="producer"),
                        },
                        results={
                            "dst": ValueRef.result("result", source_node="consumer")
                        },
                    ),
                ),
            ),
        ),
    )
    fragment = replace(fragment, cases=fragment.cases * 2)

    compiled = compile_lower_rule_set(fragment, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert len(compiled.source_nodes) == 2
    assert compiled.rules[0].source_node_start == compiled.rules[1].source_node_start
    producer, consumer = compiled.source_nodes
    parent_ref = compiled.value_refs[producer.parent_value_ref_index]
    assert parent_ref.kind is SourceValueKind.OPERAND
    assert parent_ref.element_index == 1
    assert parent_ref.source_node_index == 0
    consumer_input_guard = compiled.guards[consumer.guard_start + 1]
    consumer_input_ref = compiled.value_refs[consumer_input_guard.value_ref_index]
    assert consumer_input_ref.kind is SourceValueKind.OPERAND
    assert consumer_input_ref.element_index == 0
    assert consumer_input_ref.source_node_index == 0


def _expect_value_error(callable_obj: Callable[[], object], message: str) -> None:
    error: ValueError | None = None
    try:
        callable_obj()
    except ValueError as exc:
        error = exc
    assert error is not None
    assert message in str(error)


def _source_index_rule(
    *,
    preserve: bool,
    use_original_index: bool,
    additional_preserve: bool | None = None,
) -> ContractFragment:
    result_type = Vector("i32", lanes=4)
    index = (
        ValueRef.operand("indices")
        if use_original_index
        else ValueRef.source_memory_dynamic_term()
    )

    def source_memory(preserve_source_index: bool) -> SourceMemoryConstraint:
        return SourceMemoryConstraint(
            operation=SourceMemoryOperation.LOAD,
            memory_spaces=("global",),
            element_byte_count=4,
            vector_lane_count=4,
            vector_lane_byte_stride=4,
            static_byte_offset_minimum=0,
            static_byte_offset_maximum=128,
            dynamic_term_count=1,
            dynamic_view_base_term_count=0,
            dynamic_index_source=SourceMemoryDynamicIndexSource.VALUE,
            dynamic_byte_stride=4,
            preserve_source_index=preserve_source_index,
        )

    emits = []
    if additional_preserve is not None:
        emits.append(
            EmitDescriptorOp(
                descriptor=TEST_LOW_LOAD_INDEX_V4I32_DESCRIPTOR,
                operands={"address": ValueRef.operand("view"), "index": index},
                results={"dst": ValueRef.temporary("additional_result")},
                result_types={"dst": result_type},
                source_memory=source_memory(additional_preserve),
            )
        )
    emits.append(
        EmitDescriptorOp(
            descriptor=TEST_LOW_LOAD_INDEX_V4I32_DESCRIPTOR,
            operands={"address": ValueRef.operand("view"), "index": index},
            results={"dst": ValueRef.result("result")},
            source_memory=source_memory(preserve),
        )
    )
    return ContractFragment(
        name="test.source-index",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=vector.vector_load,
                descriptor=TEST_LOW_LOAD_INDEX_V4I32_DESCRIPTOR,
                guards=(
                    Guard.operand_segment_count("indices", 1),
                    Guard.value_type("result", result_type),
                ),
                emit=tuple(emits),
            )
        ],
    )


def _source_memory_address_rule(
    *,
    materializer: SourceMemoryAddressMaterializer | None,
) -> ContractFragment:
    return ContractFragment(
        name="test.source-memory-address",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=vector.vector_load,
                descriptor=TEST_LOW_LOAD_V4I32_DESCRIPTOR,
                guards=(Guard.value_type("result", Vector("i32", lanes=4)),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_LOAD_V4I32_DESCRIPTOR,
                        operands={"address": ValueRef.source_memory_address()},
                        results={"dst": ValueRef.result("result")},
                        source_memory=SourceMemoryConstraint(
                            operation=SourceMemoryOperation.LOAD,
                            memory_spaces=("global",),
                            element_byte_count=4,
                            vector_lane_count=4,
                            vector_lane_byte_stride=4,
                            static_byte_offset_minimum=0,
                            static_byte_offset_maximum=(2**31) - 1,
                            dynamic_term_count=None,
                            dynamic_term_count_minimum=0,
                        ),
                        source_memory_address_materializer=materializer,
                    ),
                ),
            )
        ],
    )


def _source_memory_root_rule(
    *,
    with_source_memory: bool,
    descriptor: Descriptor = TEST_LOW_LOAD_V4I32_DESCRIPTOR,
) -> ContractFragment:
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=tuple(
            descriptor if row.key == TEST_LOW_LOAD_V4I32_DESCRIPTOR.key else row
            for row in TEST_LOW_CORE_DESCRIPTOR_SET.descriptors
        ),
    )
    return ContractFragment(
        name="test.source-memory-root",
        descriptor_set=descriptor_set,
        cases=[
            DescriptorRule(
                source_op=vector.vector_load,
                descriptor=descriptor,
                guards=(Guard.value_type("result", Vector("i32", lanes=4)),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=descriptor,
                        operands={"address": ValueRef.source_memory_root()},
                        results={"dst": ValueRef.result("result")},
                        source_memory=(
                            SourceMemoryConstraint(
                                operation=SourceMemoryOperation.LOAD,
                                memory_spaces=("global",),
                                element_byte_count=4,
                                vector_lane_count=4,
                                vector_lane_byte_stride=4,
                                static_byte_offset_minimum=0,
                                static_byte_offset_maximum=(2**31) - 1,
                                dynamic_term_count=None,
                                dynamic_term_count_minimum=0,
                            )
                            if with_source_memory
                            else None
                        ),
                    ),
                ),
            )
        ],
    )


def _i32_source_memory_address_materializer() -> SourceMemoryAddressMaterializer:
    return SourceMemoryAddressMaterializer(
        const_coordinate=TEST_LOW_CONST_I32_DESCRIPTOR,
        add_coordinate=TEST_LOW_ADD_I32_DESCRIPTOR,
        mul_coordinate=TEST_LOW_MUL_I32_DESCRIPTOR,
        index_to_coordinate=TEST_LOW_REMATERIALIZE_I32_DESCRIPTOR,
        address=TEST_LOW_ADD_I32_DESCRIPTOR,
        const_coordinate_immediate="i32_value",
    )


def _binary_rule(
    *,
    source_op: Op,
    type_pattern: TypePattern,
) -> DescriptorRule:
    return binary_descriptor_rules(
        (
            DirectDescriptorCase(
                source_op=source_op,
                descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                type_patterns=type_pattern,
            ),
        ),
        form=DescriptorEmitForm.AUTO,
    )[0]


def test_compile_lower_rule_set_compiles_direct_scalar_rule() -> None:
    table = ContractFragment(
        name="test.scalar",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            replace(
                _binary_rule(
                    source_op=scalar_arithmetic.scalar_addi,
                    type_pattern=Scalar("i32"),
                ),
                report_key="test.scalar_addi.strategy.direct",
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert compiled.authored_case_indices == (0,)
    assert len(compiled.spans) == 1
    assert compiled.spans[0].source_op is scalar_arithmetic.scalar_addi
    assert compiled.spans[0].rule_start == 0
    assert compiled.spans[0].rule_count == 1

    assert len(compiled.rules) == 1
    assert compiled.rules[0].source_op is scalar_arithmetic.scalar_addi
    assert compiled.rules[0].report_key == "test.scalar_addi.strategy.direct"
    assert compiled.rules[0].guard_count == 3
    assert compiled.rules[0].emit_count == 1

    assert len(compiled.emits) == 1
    assert compiled.emits[0].kind == LowerEmitKind.DESCRIPTOR_OP
    assert compiled.emits[0].descriptor is TEST_LOW_ADD_I32_DESCRIPTOR
    assert compiled.emits[0].operand_ref_count == 2
    assert compiled.emits[0].result_ref_count == 1


def test_compile_lower_rule_set_groups_ops_and_orders_rules_by_priority() -> None:
    table = ContractFragment(
        name="test.priority",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=(
            _binary_rule(
                source_op=scalar_arithmetic.scalar_addi,
                type_pattern=Scalar("i32"),
            ),
            replace(
                _binary_rule(
                    source_op=scalar_arithmetic.scalar_addi,
                    type_pattern=Scalar("i32"),
                ),
                priority=2,
            ),
            _binary_rule(
                source_op=scalar_arithmetic.scalar_muli,
                type_pattern=Scalar("i32"),
            ),
            replace(
                _binary_rule(
                    source_op=scalar_arithmetic.scalar_addi,
                    type_pattern=Scalar("i32"),
                ),
                priority=2,
            ),
        ),
    )

    compiled = compile_lower_rule_set(
        table,
        dialect_ops={"scalar": ALL_SCALAR_OPS},
    )

    addi_spans = [
        span
        for span in compiled.spans
        if span.source_op is scalar_arithmetic.scalar_addi
    ]
    assert len(addi_spans) == 1
    addi_span = addi_spans[0]
    assert addi_span.rule_count == 3
    assert compiled.authored_case_indices[
        addi_span.rule_start : addi_span.rule_start + addi_span.rule_count
    ] == (1, 3, 0)
    assert [
        rule.flags >> LOWER_RULE_PRIORITY_SHIFT
        for rule in compiled.rules[
            addi_span.rule_start : addi_span.rule_start + addi_span.rule_count
        ]
    ] == [2, 2, 0]


def test_descriptor_rule_rejects_unrepresentable_priority() -> None:
    with pytest.raises(ValueError, match="priority must not exceed 15"):
        DescriptorRule(
            source_op=scalar_arithmetic.scalar_addi,
            priority=16,
        )


def test_compile_lower_rule_set_interns_exact_rule_programs() -> None:
    def multi_emit_rule() -> DescriptorRule:
        return DescriptorRule(
            source_op=scalar_arithmetic.scalar_addi,
            descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
            guards=(
                Guard.value_type("lhs", Scalar("i32")),
                Guard.value_type("rhs", Scalar("i32")),
                Guard.value_type("result", Scalar("i32")),
            ),
            emit=(
                EmitDescriptorOp(
                    descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                    operands={
                        "lhs": ValueRef.operand("lhs"),
                        "rhs": ValueRef.operand("rhs"),
                    },
                    results={"dst": ValueRef.temporary("sum")},
                    result_types={"dst": DescriptorResultType()},
                ),
                EmitDescriptorOp(
                    descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                    operands={
                        "lhs": ValueRef.temporary("sum"),
                        "rhs": ValueRef.temporary("sum"),
                    },
                    results={"dst": ValueRef.result("result")},
                ),
            ),
        )

    table = ContractFragment(
        name="test.scalar",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=(
            multi_emit_rule(),
            multi_emit_rule(),
        ),
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.rules) == 2
    assert len(compiled.guards) == 3
    assert len(compiled.emits) == 2
    assert compiled.rules[0].guard_start == compiled.rules[1].guard_start
    assert compiled.rules[0].emit_start == compiled.rules[1].emit_start
    assert compiled.rules[0].guard_count == compiled.rules[1].guard_count == 3
    assert compiled.rules[0].emit_count == compiled.rules[1].emit_count == 2


def test_compile_lower_rule_set_compiles_descriptor_result_type_binding() -> None:
    table = ContractFragment(
        name="test.scalar",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_addi,
                descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                guards=(
                    Guard.value_type("lhs", Scalar("i32")),
                    Guard.value_type("rhs", Scalar("i32")),
                    Guard.value_type("result", Scalar("i32")),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.operand("lhs"),
                            "rhs": ValueRef.operand("rhs"),
                        },
                        results={"dst": ValueRef.temporary("sum")},
                        result_types={"dst": DescriptorResultType()},
                    ),
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.temporary("sum"),
                            "rhs": ValueRef.operand("rhs"),
                        },
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.emits) == 2
    emit = compiled.emits[0]
    assert emit.flags & LOWER_EMIT_FLAG_RESULT_DESCRIPTOR_TYPE
    assert emit.result_ref_count == 1
    assert compiled.value_refs[emit.result_ref_start].kind == SourceValueKind.TEMPORARY


def test_compile_lower_rule_set_packs_disjoint_temporary_lifetimes() -> None:
    table = ContractFragment(
        name="test.temporary-lifetimes",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_addi,
                descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                guards=(
                    Guard.value_type("lhs", Scalar("i32")),
                    Guard.value_type("rhs", Scalar("i32")),
                    Guard.value_type("result", Scalar("i32")),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.operand("lhs"),
                            "rhs": ValueRef.operand("rhs"),
                        },
                        results={"dst": ValueRef.temporary("first")},
                        result_types={"dst": DescriptorResultType()},
                    ),
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.temporary("first"),
                            "rhs": ValueRef.operand("rhs"),
                        },
                        results={"dst": ValueRef.temporary("second")},
                        result_types={"dst": DescriptorResultType()},
                    ),
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.temporary("second"),
                            "rhs": ValueRef.operand("rhs"),
                        },
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert compiled.rules[0].temporary_count == 1
    temporary_refs = [
        value_ref
        for value_ref in compiled.value_refs
        if value_ref.kind is SourceValueKind.TEMPORARY
    ]
    assert temporary_refs
    assert {value_ref.index for value_ref in temporary_refs} == {0}


def test_compile_lower_rule_set_preserves_overlapping_temporary_lifetimes() -> None:
    table = ContractFragment(
        name="test.overlapping-temporary-lifetimes",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_addi,
                descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                guards=(
                    Guard.value_type("lhs", Scalar("i32")),
                    Guard.value_type("rhs", Scalar("i32")),
                    Guard.value_type("result", Scalar("i32")),
                ),
                emit=(
                    *(
                        EmitDescriptorOp(
                            descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                            operands={
                                "lhs": ValueRef.operand("lhs"),
                                "rhs": ValueRef.operand("rhs"),
                            },
                            results={"dst": ValueRef.temporary(name)},
                            result_types={"dst": DescriptorResultType()},
                        )
                        for name in ("first", "second")
                    ),
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.temporary("first"),
                            "rhs": ValueRef.temporary("second"),
                        },
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert compiled.rules[0].temporary_count == 2
    final_emit = compiled.emits[-1]
    final_operand_refs = compiled.value_refs[
        final_emit.operand_ref_start : final_emit.operand_ref_start
        + final_emit.operand_ref_count
    ]
    assert {value_ref.index for value_ref in final_operand_refs} == {0, 1}


def test_compile_lower_rule_set_infers_vector_per_lane_emit() -> None:
    table = ContractFragment(
        name="test.vector",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            _binary_rule(
                source_op=vector.vector_addi,
                type_pattern=Vector("i32", lanes=4),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert len(compiled.rules) == 1
    assert compiled.rules[0].source_op is vector.vector_addi
    assert len(compiled.emits) == 1
    assert compiled.emits[0].kind == LowerEmitKind.DESCRIPTOR_OP_PER_LANE
    assert compiled.emits[0].descriptor is TEST_LOW_ADD_I32_DESCRIPTOR


def test_compile_lower_rule_set_compiles_per_lane_sequence_emit() -> None:
    table = ContractFragment(
        name="test.vector",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=vector.vector_addi,
                descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                guards=(
                    Guard.value_type("lhs", Vector("i32", lanes=4)),
                    Guard.value_type("rhs", Vector("i32", lanes=4)),
                    Guard.value_type("result", Vector("i32", lanes=4)),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.operand("lhs"),
                            "rhs": ValueRef.operand("rhs"),
                        },
                        results={"dst": ValueRef.temporary("partial")},
                        result_types={"dst": ValueRef.result("result")},
                        form=DescriptorEmitForm.PER_LANE_SEQUENCE,
                    ),
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.temporary("partial"),
                            "rhs": ValueRef.operand("rhs"),
                        },
                        results={"dst": ValueRef.result("result")},
                        form=DescriptorEmitForm.PER_LANE_SEQUENCE,
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert len(compiled.rules) == 1
    assert compiled.rules[0].emit_count == 2
    assert compiled.rules[0].temporary_count == 1
    assert tuple(emit.kind for emit in compiled.emits) == (
        LowerEmitKind.DESCRIPTOR_OP_PER_LANE_SEQUENCE,
        LowerEmitKind.DESCRIPTOR_OP_PER_LANE_SEQUENCE,
    )


def test_compile_lower_rule_set_compiles_setup_before_per_lane_sequence() -> None:
    table = ContractFragment(
        name="test.vector",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=vector.vector_addi,
                descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                guards=(
                    Guard.value_type("lhs", Vector("i32", lanes=4)),
                    Guard.value_type("rhs", Vector("i32", lanes=4)),
                    Guard.value_type("result", Vector("i32", lanes=4)),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.temporary("bias")},
                        result_types={"dst": Scalar("i32")},
                        immediates={"i32_value": 7},
                        form=DescriptorEmitForm.CONST,
                    ),
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.operand("lhs"),
                            "rhs": ValueRef.temporary("bias"),
                        },
                        results={"dst": ValueRef.temporary("partial")},
                        result_types={"dst": ValueRef.result("result")},
                        form=DescriptorEmitForm.PER_LANE_SEQUENCE,
                    ),
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.temporary("partial"),
                            "rhs": ValueRef.operand("rhs"),
                        },
                        results={"dst": ValueRef.result("result")},
                        form=DescriptorEmitForm.PER_LANE_SEQUENCE,
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert compiled.rules[0].primary_emit_ordinal == 1
    assert compiled.rules[0].temporary_count == 2
    assert tuple(emit.kind for emit in compiled.emits) == (
        LowerEmitKind.DESCRIPTOR_CONST,
        LowerEmitKind.DESCRIPTOR_OP_PER_LANE_SEQUENCE,
        LowerEmitKind.DESCRIPTOR_OP_PER_LANE_SEQUENCE,
    )
    bias_ref = compiled.value_refs[compiled.emits[1].operand_ref_start + 1]
    partial_ref = compiled.value_refs[compiled.emits[2].operand_ref_start]
    assert bias_ref.kind is SourceValueKind.TEMPORARY
    assert partial_ref.kind is SourceValueKind.TEMPORARY
    assert bias_ref.index != partial_ref.index


def test_descriptor_rule_rejects_single_per_lane_sequence_without_setup() -> None:
    _expect_value_error(
        lambda: DescriptorRule(
            source_op=vector.vector_addi,
            descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
            emit=(
                EmitDescriptorOp(
                    descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                    operands={
                        "lhs": ValueRef.operand("lhs"),
                        "rhs": ValueRef.operand("rhs"),
                    },
                    results={"dst": ValueRef.result("result")},
                    form=DescriptorEmitForm.PER_LANE_SEQUENCE,
                ),
            ),
        ).validate(TEST_LOW_CORE_DESCRIPTOR_SET),
        "a single per-lane-sequence emit requires shared setup",
    )


@pytest.mark.parametrize("field", ["dst", "lhs", "rhs"])
def test_descriptor_rule_rejects_variable_width_lane_sequence(field: str) -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        operands=tuple(
            replace(operand, unit_count=0) if operand.field_name == field else operand
            for operand in TEST_LOW_ADD_I32_DESCRIPTOR.operands
        ),
    )
    with pytest.raises(
        ValueError, match=f"field '{field}' requires a fixed register width"
    ):
        DescriptorRule(
            source_op=vector.vector_addi,
            descriptor=descriptor,
            emit=(
                EmitDescriptorOp(
                    descriptor=descriptor,
                    operands={
                        "lhs": ValueRef.operand("lhs"),
                        "rhs": ValueRef.operand("rhs"),
                    },
                    results={"dst": ValueRef.temporary("partial")},
                    result_types={"dst": ValueRef.result("result")},
                    form=DescriptorEmitForm.PER_LANE_SEQUENCE,
                ),
                EmitDescriptorOp(
                    descriptor=descriptor,
                    operands={
                        "lhs": ValueRef.temporary("partial"),
                        "rhs": ValueRef.operand("rhs"),
                    },
                    results={"dst": ValueRef.result("result")},
                    form=DescriptorEmitForm.PER_LANE_SEQUENCE,
                ),
            ),
        ).validate(replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,)))


def test_descriptor_rule_rejects_noncontiguous_per_lane_sequence_emit() -> None:
    _expect_value_error(
        lambda: DescriptorRule(
            source_op=vector.vector_addi,
            descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
            emit=(
                EmitDescriptorOp(
                    descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                    operands={
                        "lhs": ValueRef.operand("lhs"),
                        "rhs": ValueRef.operand("rhs"),
                    },
                    results={"dst": ValueRef.temporary("partial")},
                    result_types={"dst": ValueRef.result("result")},
                    form=DescriptorEmitForm.PER_LANE_SEQUENCE,
                ),
                EmitDescriptorOp(
                    descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                    operands={
                        "lhs": ValueRef.temporary("partial"),
                        "rhs": ValueRef.operand("rhs"),
                    },
                    results={"dst": ValueRef.result("result")},
                    form=DescriptorEmitForm.PER_LANE,
                ),
            ),
        ).validate(TEST_LOW_CORE_DESCRIPTOR_SET),
        "per-lane-sequence emits must form the final contiguous emit-program tail",
    )


def test_descriptor_rule_rejects_per_lane_sequence_without_final_result() -> None:
    _expect_value_error(
        lambda: DescriptorRule(
            source_op=vector.vector_addi,
            descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
            emit=(
                EmitDescriptorOp(
                    descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                    operands={
                        "lhs": ValueRef.operand("lhs"),
                        "rhs": ValueRef.operand("rhs"),
                    },
                    results={"dst": ValueRef.temporary("partial")},
                    result_types={"dst": ValueRef.result("result")},
                    form=DescriptorEmitForm.PER_LANE_SEQUENCE,
                ),
                EmitDescriptorOp(
                    descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                    operands={
                        "lhs": ValueRef.temporary("partial"),
                        "rhs": ValueRef.operand("rhs"),
                    },
                    results={"dst": ValueRef.temporary("discarded")},
                    result_types={"dst": ValueRef.result("result")},
                    form=DescriptorEmitForm.PER_LANE_SEQUENCE,
                ),
            ),
        ).validate(TEST_LOW_CORE_DESCRIPTOR_SET),
        "per-lane-sequence final emit must bind a source result",
    )


def test_compile_lower_rule_set_compiles_value_alias_cases() -> None:
    table = ContractFragment(
        name="test.alias",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            ValueAliasRule(
                source_op=vector.vector_fragment,
                source=ValueRef.operand("data"),
                result=ValueRef.result("result"),
                guards=(Guard.value_i64_range("rows", 0, 0),),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert compiled.authored_case_indices == (0,)
    assert len(compiled.rules) == 1
    assert compiled.rules[0].source_op is vector.vector_fragment
    assert compiled.rules[0].guard_count == 1
    assert compiled.rules[0].emit_count == 0
    assert compiled.rules[0].alias_ref_count == 1
    assert len(compiled.value_refs) == 3
    assert compiled.spans[0].source_op is vector.vector_fragment


def test_compile_lower_rule_set_compiles_ordinal_value_alias_cases() -> None:
    table = ContractFragment(
        name="test.ordinal_alias",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            OrdinalValueAliasRule(
                source_op=scalar_analysis.scalar_assume,
                source=ValueRef.operand("values"),
                result=ValueRef.result("results"),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert compiled.authored_case_indices == (0,)
    assert len(compiled.rules) == 1
    assert compiled.rules[0].source_op is scalar_analysis.scalar_assume
    assert compiled.rules[0].flags == LOWER_RULE_FLAG_ORDINAL_VALUE_ALIAS
    assert compiled.rules[0].alias_ref_count == 1
    assert compiled.value_refs[0].kind == SourceValueKind.OPERAND
    assert compiled.value_refs[1].kind == SourceValueKind.RESULT


def test_compile_lower_rule_set_compiles_value_elide_cases() -> None:
    table = ContractFragment(
        name="test.elide",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            ValueElideRule(
                source_op=vector.vector_extract,
                values=(ValueRef.result("result"),),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert compiled.authored_case_indices == (0,)
    assert len(compiled.rules) == 1
    assert compiled.rules[0].source_op is vector.vector_extract
    assert compiled.rules[0].emit_count == 0
    assert compiled.rules[0].elide_ref_count == 1
    assert len(compiled.value_refs) == 1
    assert compiled.spans[0].source_op is vector.vector_extract


def test_compile_lower_rule_set_compiles_guarded_value_elide_cases() -> None:
    table = ContractFragment(
        name="test.elide",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            ValueElideRule(
                source_op=vector.vector_extract,
                values=(ValueRef.result("result"),),
                guards=(Guard.value_no_uses("result"),),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert compiled.authored_case_indices == (0,)
    assert len(compiled.rules) == 1
    assert compiled.rules[0].source_op is vector.vector_extract
    assert compiled.rules[0].guard_count == 1
    assert compiled.rules[0].emit_count == 0
    assert compiled.rules[0].elide_ref_count == 1
    assert len(compiled.guards) == 1
    assert compiled.guards[0].kind == GuardKind.VALUE_NO_USES
    assert compiled.guards[0].value_ref_index == compiled.rules[0].elide_ref_start
    assert len(compiled.value_refs) == 1
    assert compiled.spans[0].source_op is vector.vector_extract


def test_compile_lower_rule_set_compiles_value_no_uses_after_guard() -> None:
    table = ContractFragment(
        name="test.consume",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            RecipeRule(
                source_op=vector.vector_addi,
                guards=(Guard.value_no_uses_after("lhs"),),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert len(compiled.rules) == 1
    assert compiled.rules[0].guard_count == 1
    assert len(compiled.guards) == 1
    assert compiled.guards[0].kind == GuardKind.VALUE_NO_USES_AFTER
    value_ref = compiled.value_refs[compiled.guards[0].value_ref_index]
    assert value_ref.kind == SourceValueKind.OPERAND
    assert value_ref.index == 0


def _tied_any_emit(
    source: ValueRef,
    result: ValueRef,
    *,
    copy_operands: tuple[str, ...] = (),
) -> EmitDescriptorOp:
    return EmitDescriptorOp(
        descriptor=TEST_LOW_TIED_ANY_DESCRIPTOR,
        operands={"src": source},
        results={"dst": result},
        result_types=(
            {"dst": Scalar("i32")} if result.kind is SourceValueKind.TEMPORARY else None
        ),
        copy_operands=copy_operands,
    )


def _compile_scalar_rule_copy_masks(
    rule: DescriptorRule,
    *,
    materializers: tuple[ValueMaterializer, ...] = (),
) -> tuple[int, ...]:
    table = ContractFragment(
        name="test.destructive-ownership",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=(rule,),
        materializers=materializers,
    )
    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})
    return tuple(emit.copy_operand_mask for emit in compiled.emits)


def test_compile_lower_rule_set_transfers_guarded_destructive_source() -> None:
    def make_rule(*, guarded: bool, force_copy: bool = False) -> DescriptorRule:
        return DescriptorRule(
            source_op=scalar_arithmetic.scalar_subi,
            descriptor=TEST_LOW_TIED_ANY_DESCRIPTOR,
            guards=(
                Guard.value_type("result", Scalar("i32")),
                *((Guard.value_no_uses_after("lhs"),) if guarded else ()),
            ),
            emit=(
                _tied_any_emit(
                    ValueRef.operand("lhs"),
                    ValueRef.result("result"),
                    copy_operands=("src",) if force_copy else (),
                ),
            ),
        )

    assert _compile_scalar_rule_copy_masks(make_rule(guarded=True)) == (0,)
    assert _compile_scalar_rule_copy_masks(make_rule(guarded=False)) == (1,)
    assert _compile_scalar_rule_copy_masks(
        make_rule(guarded=True, force_copy=True)
    ) == (1,)


def test_compile_lower_rule_set_transfers_only_final_temporary_use() -> None:
    carrier = ValueRef.temporary("carrier")
    rule = DescriptorRule(
        source_op=scalar_arithmetic.scalar_subi,
        descriptor=TEST_LOW_TIED_ANY_DESCRIPTOR,
        guards=(Guard.value_type("result", Scalar("i32")),),
        emit=(
            EmitRegisterCopy(
                source=ValueRef.operand("lhs"),
                result=carrier,
                result_type=Scalar("i32"),
            ),
            _tied_any_emit(carrier, ValueRef.temporary("first_result")),
            _tied_any_emit(carrier, ValueRef.result("result")),
        ),
    )

    assert _compile_scalar_rule_copy_masks(rule) == (0, 1, 0)


def test_compile_lower_rule_set_tracks_materialized_source_identity() -> None:
    materializer = ValueMaterializer(
        name="test_materializer",
        can_materialize="test_can_materialize",
        result_type="test_materialized_type",
        materialize="test_materialize",
        header="test/materialize.h",
    )
    rule = DescriptorRule(
        source_op=scalar_arithmetic.scalar_subi,
        descriptor=TEST_LOW_TIED_ANY_DESCRIPTOR,
        guards=(
            Guard.value_type("result", Scalar("i32")),
            Guard.value_no_uses_after("lhs"),
        ),
        emit=(
            _tied_any_emit(
                ValueRef.operand("lhs", materializer=materializer.name),
                ValueRef.temporary("updated"),
            ),
            EmitRegisterCopy(
                source=ValueRef.operand("lhs"),
                result=ValueRef.result("result"),
            ),
        ),
    )

    assert _compile_scalar_rule_copy_masks(rule, materializers=(materializer,)) == (
        1,
        0,
    )


def test_compile_lower_rule_set_preserves_same_emit_alias() -> None:
    carrier = ValueRef.temporary("carrier")
    rule = DescriptorRule(
        source_op=vector.vector_addi,
        descriptor=TEST_LOW_ACCUMULATE_V8I32_DESCRIPTOR,
        guards=(Guard.value_type("result", Vector("i32", lanes=8)),),
        emit=(
            EmitRegisterCopy(
                source=ValueRef.operand("lhs"),
                result=carrier,
                result_type=Vector("i32", lanes=8),
            ),
            EmitDescriptorOp(
                descriptor=TEST_LOW_ACCUMULATE_V8I32_DESCRIPTOR,
                operands={
                    "lhs": carrier,
                    "rhs": ValueRef.operand("rhs"),
                    "acc": carrier,
                },
                results={"dst": ValueRef.result("result")},
            ),
        ),
    )
    table = ContractFragment(
        name="test.same-emit-alias",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=(rule,),
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})
    assert tuple(emit.copy_operand_mask for emit in compiled.emits) == (0, 4)


def test_compile_lower_rule_set_tracks_joined_source_value_identity() -> None:
    source_node = SourceNode.adjacent_unique_user(
        "consumer",
        source_op=scalar_arithmetic.scalar_muli,
        parent_result=ValueRef.result("result"),
        node_operand=ValueRef.operand("lhs"),
        guards=(
            Guard.value_type("result", Scalar("i32")),
            Guard.value_no_uses_after("lhs"),
        ),
    )
    rule = DescriptorRule(
        source_op=scalar_arithmetic.scalar_addi,
        descriptor=TEST_LOW_TIED_ANY_DESCRIPTOR,
        source_nodes=(source_node,),
        emit=(
            _tied_any_emit(
                ValueRef.result("result"),
                ValueRef.temporary("early_result"),
            ),
            EmitDescriptorOp(
                descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                operands={
                    "lhs": ValueRef.operand("lhs", source_node="consumer"),
                    "rhs": ValueRef.operand("rhs", source_node="consumer"),
                },
                results={"dst": ValueRef.temporary("middle_result")},
                result_types={"dst": Scalar("i32")},
            ),
            _tied_any_emit(
                ValueRef.result("result"),
                ValueRef.result("result", source_node="consumer"),
            ),
        ),
    )

    assert _compile_scalar_rule_copy_masks(rule) == (1, 0, 0)


def test_compile_lower_rule_set_requires_exact_guarded_value_element() -> None:
    rule = DescriptorRule(
        source_op=scalar_analysis.scalar_assume,
        descriptor=TEST_LOW_TIED_ANY_DESCRIPTOR,
        guards=(
            Guard.operand_segment_count("values", 2),
            Guard.value_no_uses_after("values"),
        ),
        emit=(
            _tied_any_emit(
                ValueRef.operand("values", element=1),
                ValueRef.temporary("result"),
            ),
        ),
    )

    assert _compile_scalar_rule_copy_masks(rule) == (1,)


def test_compile_lower_rule_set_compiles_recipe_cases() -> None:
    table = ContractFragment(
        name="test.recipe",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            RecipeRule(
                source_op=vector.vector_addi,
                guards=(
                    Guard.value_type("lhs", Vector("i32", lanes=4)),
                    Guard.value_type("rhs", Vector("i32", lanes=4)),
                    Guard.value_type("result", Vector("i32", lanes=4)),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert compiled.authored_case_indices == (0,)
    assert len(compiled.rules) == 1
    assert compiled.rules[0].source_op is vector.vector_addi
    assert compiled.rules[0].flags == LOWER_RULE_FLAG_CONTRACT_ONLY
    assert compiled.rules[0].guard_count == 3
    assert compiled.rules[0].emit_count == 0
    assert compiled.rules[0].alias_ref_count == 0
    assert compiled.rules[0].elide_ref_count == 0
    assert compiled.spans[0].source_op is vector.vector_addi


def test_compile_lower_rule_set_omits_explicit_unsupported_cases() -> None:
    table = ContractFragment(
        name="test.unsupported",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[UnsupportedRule(source_op=vector.vector_fptrunc)],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert compiled.authored_case_indices == ()
    assert compiled.rules == ()
    assert compiled.spans == ()


def test_compile_lower_rule_set_offsets_variadic_operand_elements() -> None:
    table = ContractFragment(
        name="test.from-elements",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=vector.vector_from_elements,
                descriptor=TEST_LOW_FROM_ELEMENTS_V4I32_DESCRIPTOR,
                guards=(
                    Guard.operand_segment_count("elements", 4),
                    Guard.value_type("result", Vector("i32", lanes=4)),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_FROM_ELEMENTS_V4I32_DESCRIPTOR,
                        operands={
                            "lane0": ValueRef.operand("elements", element=0),
                            "lane1": ValueRef.operand("elements", element=1),
                            "lane2": ValueRef.operand("elements", element=2),
                            "lane3": ValueRef.operand("elements", element=3),
                        },
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    emit = compiled.emits[0]
    value_refs = compiled.value_refs[
        emit.operand_ref_start : emit.operand_ref_start + emit.operand_ref_count
    ]
    assert tuple(value_ref.index for value_ref in value_refs) == (0, 0, 0, 0)
    assert tuple(value_ref.element_index for value_ref in value_refs) == (0, 1, 2, 3)


def test_compile_lower_rule_set_projects_exact_operand_segment_data() -> None:
    descriptor = replace(
        TEST_LOW_FROM_ELEMENTS_V4I32_DESCRIPTOR,
        immediates=(
            Immediate(
                "data",
                ImmediateKind.ORDINAL,
                flags=(
                    ImmediateFlag.SYMBOLIC,
                    ImmediateFlag.RELATIVE,
                    ImmediateFlag.READ_ONLY_DATA,
                ),
                bit_width=32,
                unsigned_max=(2**32) - 1,
            ),
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=tuple(
            descriptor
            if row.key == TEST_LOW_FROM_ELEMENTS_V4I32_DESCRIPTOR.key
            else row
            for row in TEST_LOW_CORE_DESCRIPTOR_SET.descriptors
        ),
    )
    table = ContractFragment(
        name="test.from-elements-exact-data",
        descriptor_set=descriptor_set,
        cases=(
            DescriptorRule(
                source_op=vector.vector_from_elements,
                descriptor=descriptor,
                guards=(
                    Guard.operand_segment_count("elements", 4),
                    Guard.operand_segment_exact_bits("elements", bit_width=32),
                    Guard.value_type("result", Vector("i32", lanes=4)),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=descriptor,
                        operands={
                            f"lane{i}": ValueRef.operand("elements", element=i)
                            for i in range(4)
                        },
                        results={"dst": ValueRef.result("result")},
                        immediates={
                            "data": OperandSegmentProject.exact_bits_read_only(
                                "elements", bit_width=32
                            )
                        },
                    ),
                ),
            ),
        ),
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    guard = next(
        row
        for row in compiled.guards
        if row.kind is GuardKind.OPERAND_SEGMENT_EXACT_BITS
    )
    assert guard.attr_index == 0
    assert guard.u64 == 32
    assert len(compiled.attr_copies) == 1
    attr_copy = compiled.attr_copies[0]
    assert attr_copy.kind is LowerAttrCopyKind.OPERAND_SEGMENT_EXACT_BITS_READ_ONLY
    assert attr_copy.source_operand_field_index == 0
    assert attr_copy.source_element_bit_width == 32
    assert attr_copy.kind.is_read_only_data


def test_compile_lower_rule_set_packs_read_only_data_literals() -> None:
    descriptor = replace(
        TEST_LOW_FROM_ELEMENTS_V4I32_DESCRIPTOR,
        immediates=(
            Immediate(
                "data",
                ImmediateKind.ORDINAL,
                flags=(ImmediateFlag.READ_ONLY_DATA,),
                bit_width=32,
                unsigned_max=(2**32) - 1,
            ),
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=tuple(
            descriptor
            if row.key == TEST_LOW_FROM_ELEMENTS_V4I32_DESCRIPTOR.key
            else row
            for row in TEST_LOW_CORE_DESCRIPTOR_SET.descriptors
        ),
    )
    table = ContractFragment(
        name="test.literal-read-only-data",
        descriptor_set=descriptor_set,
        cases=(
            DescriptorRule(
                source_op=vector.vector_from_elements,
                descriptor=descriptor,
                guards=(
                    Guard.operand_segment_count("elements", 4),
                    Guard.value_type("result", Vector("i32", lanes=4)),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=descriptor,
                        operands={
                            f"lane{i}": ValueRef.operand("elements", element=i)
                            for i in range(4)
                        },
                        results={"dst": ValueRef.result("result")},
                        immediates={"data": ReadOnlyDataLiteral(b"\x00\x80\xff\x7f")},
                    ),
                ),
            ),
        ),
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert compiled.literal_data == b"\x00\x80\xff\x7f"
    assert len(compiled.attr_copies) == 1
    attr_copy = compiled.attr_copies[0]
    assert attr_copy.kind is LowerAttrCopyKind.READ_ONLY_DATA_LITERAL
    assert attr_copy.literal_data_offset == 0
    assert attr_copy.literal_data_length == 4
    assert attr_copy.kind.is_read_only_data


def test_compile_lower_rule_set_orders_variadic_arity_before_value_guards() -> None:
    table = ContractFragment(
        name="test.variadic-guard-order",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            RecipeRule(
                source_op=vector.vector_extract,
                guards=(
                    Guard.value_type("source", Vector("i32")),
                    Guard.value_type("indices", Scalar("index")),
                    Guard.operand_segment_count("indices", 1),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert tuple(guard.kind for guard in compiled.guards) == (
        GuardKind.VALUE_TYPE,
        GuardKind.OPERAND_SEGMENT_COUNT,
        GuardKind.VALUE_TYPE,
    )


def test_compile_lower_rule_set_selects_variadic_value_type_element() -> None:
    table = ContractFragment(
        name="test.variadic-value-type",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=vector.vector_concat,
                descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                guards=(
                    Guard.operand_segment_count("inputs", 2),
                    Guard.value_type("inputs", Vector("i32", lanes=1)),
                    Guard.value_type(
                        "inputs",
                        Vector("i32", lanes=4),
                        element=1,
                    ),
                    Guard.value_type("result", Vector("i32", lanes=5)),
                    Guard.value_no_uses("result"),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.operand("inputs", element=1),
                            "rhs": ValueRef.operand("inputs", element=1),
                        },
                        results={"dst": ValueRef.temporary("selected")},
                        result_types={"dst": ValueRef.operand("inputs", element=1)},
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    input_guards = compiled.guards[1:3]
    assert tuple(
        compiled.value_refs[guard.value_ref_index].element_index
        for guard in input_guards
    ) == (0, 1)
    assert compiled.emits[0].kind == LowerEmitKind.DESCRIPTOR_OP_PER_LANE
    for element, guard in enumerate(input_guards):
        diagnostic = compiled.diagnostics[guard.diagnostic_index]
        actual_type = next(
            param for param in diagnostic.params if param.name == "actual_type"
        )
        assert compiled.value_refs[actual_type.value_ref_index].element_index == element


def test_compile_lower_rule_set_rejects_unguarded_variadic_operand_ref() -> None:
    table = ContractFragment(
        name="test.unguarded-variadic-ref",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            RecipeRule(
                source_op=vector.vector_extract,
                guards=(Guard.value_type("indices", Scalar("index")),),
            )
        ],
    )

    _expect_value_error(
        lambda: compile_lower_rule_set(
            table,
            dialect_ops={"vector": ALL_VECTOR_OPS},
        ),
        "vector.extract: variadic operand reference 'indices[0]' needs an "
        "operand_segment_count guard",
    )


def test_compile_lower_rule_set_rejects_variadic_ref_beyond_guarded_count() -> None:
    table = ContractFragment(
        name="test.out-of-range-variadic-ref",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            ValueAliasRule(
                source_op=vector.vector_concat,
                source=ValueRef.operand("inputs", element=1),
                result=ValueRef.result("result"),
                guards=(Guard.operand_segment_count("inputs", 1),),
            )
        ],
    )

    _expect_value_error(
        lambda: compile_lower_rule_set(
            table,
            dialect_ops={"vector": ALL_VECTOR_OPS},
        ),
        "vector.concat: variadic operand reference 'inputs[1]' exceeds guarded "
        "segment count 1",
    )


def test_compile_lower_rule_set_compiles_source_memory_dynamic_term_operand() -> None:
    table = ContractFragment(
        name="test.source-memory-term",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=vector.vector_load,
                descriptor=TEST_LOW_LOAD_INDEX_V4I32_DESCRIPTOR,
                guards=(
                    Guard.operand_segment_count("indices", 0),
                    Guard.value_type("result", Vector("i32", lanes=4)),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_LOAD_INDEX_V4I32_DESCRIPTOR,
                        operands={
                            "address": ValueRef.operand("view"),
                            "index": ValueRef.source_memory_dynamic_term(),
                        },
                        results={"dst": ValueRef.result("result")},
                        source_memory=SourceMemoryConstraint(
                            operation=SourceMemoryOperation.LOAD,
                            root_kind=SourceMemoryRootKind.ANY,
                            memory_spaces=("unknown", "global"),
                            element_byte_count=4,
                            vector_lane_count=4,
                            vector_lane_byte_stride=4,
                            static_byte_offset_minimum=-(2**63),
                            static_byte_offset_maximum=(2**63) - 1,
                            dynamic_term_count=1,
                            dynamic_view_base_term_count=0,
                            dynamic_index_source=SourceMemoryDynamicIndexSource.VALUE,
                            dynamic_byte_stride=None,
                        ),
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    emit = compiled.emits[0]
    value_refs = compiled.value_refs[
        emit.operand_ref_start : emit.operand_ref_start + emit.operand_ref_count
    ]
    assert tuple(value_ref.kind for value_ref in value_refs) == (
        SourceValueKind.OPERAND,
        SourceValueKind.SOURCE_MEMORY_DYNAMIC_TERM,
    )
    assert tuple(value_ref.index for value_ref in value_refs) == (0, 0)
    source_memory = compiled.source_memories[emit.source_memory_ordinal - 1]
    assert source_memory.constraint is table.cases[0].emit[0].source_memory
    assert source_memory.constraint.dynamic_view_base_term_count == 0


def test_compile_lower_rule_set_compiles_preserved_source_index() -> None:
    table = _source_index_rule(preserve=True, use_original_index=True)

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    source_memory = compiled.source_memories[0]
    assert source_memory.constraint.preserve_source_index


def test_compile_lower_rule_set_requires_source_index_preservation() -> None:
    _expect_value_error(
        lambda: compile_lower_rule_set(
            _source_index_rule(
                preserve=False,
                use_original_index=True,
            ),
            dialect_ops={"vector": ALL_VECTOR_OPS},
        ),
        "vector.load: source-memory rules that consume the original "
        "'indices' operand must preserve the source index",
    )


def test_compile_lower_rule_set_rejects_unused_source_index_preservation() -> None:
    _expect_value_error(
        lambda: compile_lower_rule_set(
            _source_index_rule(
                preserve=True,
                use_original_index=False,
            ),
            dialect_ops={"vector": ALL_VECTOR_OPS},
        ),
        "vector.load: source-index preservation requires the original "
        "'indices' operand",
    )


def test_compile_lower_rule_set_rejects_any_unused_source_index_preservation() -> None:
    _expect_value_error(
        lambda: compile_lower_rule_set(
            _source_index_rule(
                preserve=False,
                use_original_index=False,
                additional_preserve=True,
            ),
            dialect_ops={"vector": ALL_VECTOR_OPS},
        ),
        "vector.load: source-index preservation requires the original "
        "'indices' operand",
    )


def test_source_memory_constraint_rejects_static_source_index_preservation() -> None:
    _expect_value_error(
        lambda: SourceMemoryConstraint(
            operation=SourceMemoryOperation.LOAD,
            memory_spaces=("global",),
            element_byte_count=4,
            vector_lane_count=1,
            vector_lane_byte_stride=4,
            static_byte_offset=0,
            preserve_source_index=True,
        ),
        "source-index preservation requires dynamic source memory",
    )


def test_source_memory_constraint_rejects_dynamic_view_base_preservation() -> None:
    _expect_value_error(
        lambda: SourceMemoryConstraint(
            operation=SourceMemoryOperation.LOAD,
            memory_spaces=("global",),
            element_byte_count=4,
            vector_lane_count=1,
            vector_lane_byte_stride=4,
            static_byte_offset=0,
            dynamic_term_count=1,
            dynamic_index_source=SourceMemoryDynamicIndexSource.VALUE,
            dynamic_byte_stride=4,
            preserve_source_index=True,
        ),
        "source-index preservation requires zero dynamic view-base terms",
    )


@pytest.mark.parametrize("minimum", [0, 1])
def test_source_memory_constraint_accepts_any_dynamic_stride_value_terms(
    minimum,
) -> None:
    constraint = SourceMemoryConstraint(
        operation=SourceMemoryOperation.LOAD,
        memory_spaces=("global",),
        element_byte_count=4,
        vector_lane_count=1,
        vector_lane_byte_stride=4,
        static_byte_offset=0,
        dynamic_term_count=None,
        dynamic_term_count_minimum=minimum,
        allow_dynamic_stride_values=True,
    )

    assert constraint.dynamic_term_count is None
    assert constraint.dynamic_term_count_minimum == minimum
    assert constraint.allow_dynamic_stride_values


def test_source_memory_constraint_rejects_stride_values_without_dynamic_terms() -> None:
    _expect_value_error(
        lambda: SourceMemoryConstraint(
            operation=SourceMemoryOperation.LOAD,
            memory_spaces=("global",),
            element_byte_count=4,
            vector_lane_count=1,
            vector_lane_byte_stride=4,
            static_byte_offset=0,
            dynamic_term_count=0,
            allow_dynamic_stride_values=True,
        ),
        "dynamic source memory stride values require a dynamic-capable recipe",
    )


def test_source_memory_constraint_rejects_unknown_address_layout() -> None:
    _expect_value_error(
        lambda: SourceMemoryConstraint(
            operation=SourceMemoryOperation.LOAD,
            address_layout="compact",
            memory_spaces=("global",),
            element_byte_count=4,
            vector_lane_count=1,
            vector_lane_byte_stride=4,
            static_byte_offset=0,
        ),
        "source memory address layout must be a SourceMemoryAddressLayout",
    )


def test_source_memory_constraint_rejects_unused_address_layout_diagnostic() -> None:
    diagnostic = GuardDiagnostic(
        subject_role="value",
        subject_name="view",
        constraint_key="layout.compact_row_major",
    )
    _expect_value_error(
        lambda: SourceMemoryConstraint(
            operation=SourceMemoryOperation.LOAD,
            address_layout=SourceMemoryAddressLayout.ANY,
            address_layout_diagnostic=diagnostic,
            memory_spaces=("global",),
            element_byte_count=4,
            vector_lane_count=1,
            vector_lane_byte_stride=4,
            static_byte_offset=0,
        ),
        "unconstrained source memory cannot have an address-layout diagnostic",
    )


def test_source_memory_constraint_rejects_unused_alignment_diagnostic() -> None:
    diagnostic = GuardDiagnostic(
        subject_role="source-memory",
        subject_name="access",
        constraint_key="source_memory.minimum_alignment",
    )
    _expect_value_error(
        lambda: SourceMemoryConstraint(
            operation=SourceMemoryOperation.LOAD,
            memory_spaces=("global",),
            element_byte_count=4,
            vector_lane_count=1,
            vector_lane_byte_stride=4,
            static_byte_offset=0,
            alignment_diagnostic=diagnostic,
        ),
        "unconstrained source memory cannot have an alignment diagnostic",
    )


def test_compile_lower_rule_set_compiles_complete_source_memory_address() -> None:
    materializer = _i32_source_memory_address_materializer()

    compiled = compile_lower_rule_set(
        _source_memory_address_rule(materializer=materializer),
        dialect_ops={"vector": ALL_VECTOR_OPS},
    )

    emit = compiled.emits[0]
    value_refs = compiled.value_refs[
        emit.operand_ref_start : emit.operand_ref_start + emit.operand_ref_count
    ]
    assert tuple(value_ref.kind for value_ref in value_refs) == (
        SourceValueKind.SOURCE_MEMORY_ADDRESS,
    )
    source_memory = compiled.source_memories[emit.source_memory_ordinal - 1]
    assert source_memory.address_materializer is materializer


@pytest.mark.parametrize(
    ("axis", "layout"),
    [
        (0, SourceMemoryAddressLayout.ROW_MAJOR),
        (1, SourceMemoryAddressLayout.COLUMN_MAJOR),
    ],
)
def test_element_stride_retains_its_layout_axis(axis, layout) -> None:
    table = _source_memory_address_rule(
        materializer=_i32_source_memory_address_materializer(),
    )
    rule = table.cases[0]
    emit = rule.emit[0]
    emit = replace(
        emit,
        operands={"address": ValueRef.source_memory_element_stride(axis=axis)},
        source_memory=replace(
            emit.source_memory, address_layout=layout, require_subgroup_uniform=True
        ),
    )
    table = replace(table, cases=[replace(rule, emit=(emit,))])
    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})
    reference = compiled.value_refs[compiled.emits[0].operand_ref_start]
    assert reference.kind == SourceValueKind.SOURCE_MEMORY_ELEMENT_STRIDE
    assert reference.index == axis
    assert compiled.source_memories[0].constraint.require_subgroup_uniform
    _expect_value_error(
        lambda: compile_lower_rule_set(
            replace(
                table,
                cases=[
                    replace(
                        rule,
                        emit=(
                            replace(
                                emit,
                                source_memory=replace(
                                    emit.source_memory,
                                    address_layout=SourceMemoryAddressLayout.ANY,
                                ),
                            ),
                        ),
                    )
                ],
            ),
            dialect_ops={"vector": ALL_VECTOR_OPS},
        ),
        "stride axis must be the leading axis of the source-memory layout",
    )


def test_compile_lower_rule_set_compiles_source_memory_root() -> None:
    compiled = compile_lower_rule_set(
        _source_memory_root_rule(with_source_memory=True),
        dialect_ops={"vector": ALL_VECTOR_OPS},
    )

    emit = compiled.emits[0]
    value_refs = compiled.value_refs[
        emit.operand_ref_start : emit.operand_ref_start + emit.operand_ref_count
    ]
    assert tuple(value_ref.kind for value_ref in value_refs) == (
        SourceValueKind.SOURCE_MEMORY_ROOT,
    )
    assert emit.source_memory_ordinal != 0


@pytest.mark.parametrize(
    ("effect", "expected_recording"),
    [
        (Effect(EffectKind.READ), False),
        (Effect(EffectKind.READ, memory_space=MemorySpace.GLOBAL), True),
    ],
)
def test_compile_lower_rule_set_records_only_attached_source_memory(
    effect: Effect,
    expected_recording: bool,
) -> None:
    descriptor = replace(TEST_LOW_LOAD_V4I32_DESCRIPTOR, effects=(effect,))
    compiled = compile_lower_rule_set(
        _source_memory_root_rule(
            with_source_memory=True,
            descriptor=descriptor,
        ),
        dialect_ops={"vector": ALL_VECTOR_OPS},
    )

    records_source_memory = bool(
        compiled.emits[0].flags & LOWER_EMIT_FLAG_RECORD_SOURCE_MEMORY
    )
    assert records_source_memory is expected_recording


def test_source_memory_root_requires_source_memory_emit() -> None:
    _expect_value_error(
        lambda: compile_lower_rule_set(
            _source_memory_root_rule(with_source_memory=False),
            dialect_ops={"vector": ALL_VECTOR_OPS},
        ),
        "operand 'address' needs a source-memory emit",
    )


def test_complete_address_compiles_element_coordinate_policy() -> None:
    materializer = replace(
        _i32_source_memory_address_materializer(),
        base=SourceMemoryAddressBase.BASE_VIEW,
        coordinate_type=SourceMemoryAddressCoordinateType.INDEX,
        coordinate_unit_byte_count=4,
        coordinate_minimum=0,
        coordinate_maximum=(2**31) - 1,
        index_to_coordinate=None,
    )

    compiled = compile_lower_rule_set(
        _source_memory_address_rule(materializer=materializer),
        dialect_ops={"vector": ALL_VECTOR_OPS},
    )

    source_memory = compiled.source_memories[0]
    assert source_memory.address_materializer is materializer
    assert materializer.base == SourceMemoryAddressBase.BASE_VIEW
    assert materializer.coordinate_type == SourceMemoryAddressCoordinateType.INDEX
    assert materializer.coordinate_unit_byte_count == 4
    assert materializer.coordinate_minimum == 0
    assert materializer.coordinate_maximum == (2**31) - 1


def test_complete_address_rejects_invalid_coordinate_policy() -> None:
    materializer = _i32_source_memory_address_materializer()

    _expect_value_error(
        lambda: replace(materializer, coordinate_unit_byte_count=0),
        "coordinate unit byte count must fit in a positive u16",
    )
    _expect_value_error(
        lambda: replace(
            materializer,
            coordinate_minimum=1,
            coordinate_maximum=0,
        ),
        "coordinate range is empty",
    )
    _expect_value_error(
        lambda: replace(materializer, coordinate_unit_byte_count=4),
        "offset-coordinate source-memory addresses use byte units",
    )
    _expect_value_error(
        lambda: replace(
            materializer,
            coordinate_type=SourceMemoryAddressCoordinateType.INDEX,
            coordinate_unit_byte_count=4,
            coordinate_minimum=0,
            coordinate_maximum=2**61,
            index_to_coordinate=None,
        ),
        "address byte range must fit in i64",
    )
    _expect_value_error(
        lambda: replace(
            materializer,
            coordinate_type=SourceMemoryAddressCoordinateType.INDEX,
        ),
        "index-coordinate source-memory addresses use the mapped index carrier",
    )
    _expect_value_error(
        lambda: replace(
            materializer,
            index_to_coordinate=None,
        ),
        "offset-coordinate source-memory addresses need an index conversion",
    )


def test_address_advance_requires_nonwrapping_range_and_matching_features() -> None:
    materializer = _i32_source_memory_address_materializer()
    _expect_value_error(
        lambda: replace(materializer, advance_address=materializer.address),
        "address advance requires a bounded range containing zero",
    )
    _expect_value_error(
        lambda: replace(
            materializer,
            coordinate_minimum=0,
            advance_address=replace(materializer.address, feature_mask_words=(1,)),
        ),
        "address advance must share the address features",
    )
    _expect_value_error(
        lambda: replace(materializer, address_to_base=materializer.address),
        "address to base requires a bounded advance",
    )
    _expect_value_error(
        lambda: replace(
            materializer,
            coordinate_minimum=0,
            advance_address=materializer.address,
            address_to_base=replace(materializer.address, feature_mask_words=(1,)),
        ),
        "address to base must share the address features",
    )


def test_compile_lower_rule_set_requires_complete_address_materializer() -> None:
    _expect_value_error(
        lambda: compile_lower_rule_set(
            _source_memory_address_rule(materializer=None),
            dialect_ops={"vector": ALL_VECTOR_OPS},
        ),
        "operand 'address' needs a source-memory address materializer",
    )


def test_complete_address_rejects_non_unary_index_conversion() -> None:
    materializer = replace(
        _i32_source_memory_address_materializer(),
        index_to_coordinate=TEST_LOW_ADD_I32_DESCRIPTOR,
    )

    _expect_value_error(
        lambda: compile_lower_rule_set(
            _source_memory_address_rule(materializer=materializer),
            dialect_ops={"vector": ALL_VECTOR_OPS},
        ),
        "source-memory address-coordinate index conversion descriptor "
        "'test.add.i32' "
        "must declare exactly 1 packet inputs",
    )


def test_complete_address_rejects_mixed_arithmetic_carriers() -> None:
    materializer = replace(
        _i32_source_memory_address_materializer(),
        add_coordinate=TEST_LOW_ADD_F32_DESCRIPTOR,
    )

    _expect_value_error(
        lambda: compile_lower_rule_set(
            _source_memory_address_rule(materializer=materializer),
            dialect_ops={"vector": ALL_VECTOR_OPS},
        ),
        "source-memory address-coordinate add descriptor 'test.add.f32' "
        "result does not use the materializer carrier",
    )


def test_source_memory_address_value_rejects_source_field() -> None:
    _expect_value_error(
        lambda: ValueRef(
            kind=SourceValueKind.SOURCE_MEMORY_ADDRESS,
            field="view",
        ).validate(vector.vector_load, "test value"),
        "source-memory address must not name a source field",
    )


def test_source_memory_address_value_rejects_element() -> None:
    _expect_value_error(
        lambda: ValueRef(
            kind=SourceValueKind.SOURCE_MEMORY_ADDRESS,
            field="",
            element=1,
        ).validate(vector.vector_load, "test value"),
        "source-memory address must not select an element",
    )


@pytest.mark.parametrize(
    "byte_offset_ref",
    [
        ValueRef.source_memory_dynamic_byte_offset(),
        ValueRef.source_memory_byte_offset(),
    ],
)
def test_compile_lower_rule_set_compiles_any_positive_byte_offset(
    byte_offset_ref: ValueRef,
) -> None:
    table = ContractFragment(
        name="test.source-memory-byte-offset",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=vector.vector_load,
                descriptor=TEST_LOW_LOAD_INDEX_V4I32_DESCRIPTOR,
                guards=(Guard.value_type("result", Vector("i32", lanes=4)),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_LOAD_INDEX_V4I32_DESCRIPTOR,
                        operands={
                            "address": ValueRef.operand("view"),
                            "index": byte_offset_ref,
                        },
                        results={"dst": ValueRef.result("result")},
                        source_memory=SourceMemoryConstraint(
                            operation=SourceMemoryOperation.LOAD,
                            memory_spaces=("unknown", "global"),
                            element_byte_count=4,
                            vector_lane_count=4,
                            vector_lane_byte_stride=4,
                            static_byte_offset_minimum=-(2**63),
                            static_byte_offset_maximum=(2**63) - 1,
                            dynamic_term_count=None,
                            dynamic_term_count_minimum=1,
                        ),
                        source_memory_byte_offset_materializer=(
                            SourceMemoryByteOffsetMaterializer(
                                constant=TEST_LOW_CONST_I32_DESCRIPTOR,
                                add=TEST_LOW_ADD_I32_DESCRIPTOR,
                                multiply=TEST_LOW_MUL_I32_DESCRIPTOR,
                                shift_left=None,
                                constant_immediate="i32_value",
                            )
                        ),
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    emit = compiled.emits[0]
    value_refs = compiled.value_refs[
        emit.operand_ref_start : emit.operand_ref_start + emit.operand_ref_count
    ]
    assert tuple(value_ref.kind for value_ref in value_refs) == (
        SourceValueKind.OPERAND,
        byte_offset_ref.kind,
    )
    source_memory = compiled.source_memories[emit.source_memory_ordinal - 1]
    assert source_memory.constraint.dynamic_term_count is None
    assert source_memory.constraint.dynamic_term_count_minimum == 1
    assert source_memory.constraint.dynamic_view_base_term_count is None


@pytest.mark.parametrize(
    ("field", "element", "message"),
    [
        ("view", 0, "source-memory byte offset must not name a source field"),
        ("", 1, "source-memory byte offset must not select an element"),
    ],
)
def test_source_memory_byte_offset_rejects_selector(
    field: str, element: int, message: str
) -> None:
    _expect_value_error(
        lambda: ValueRef(
            kind=SourceValueKind.SOURCE_MEMORY_BYTE_OFFSET,
            field=field,
            element=element,
        ).validate(vector.vector_load, "test value"),
        message,
    )


def test_compile_lower_rule_set_compiles_source_memory_static_offset_projects() -> None:
    descriptor = replace(
        TEST_LOW_LOAD_INDEX_V4I32_DESCRIPTOR,
        key="test.load.index.v4i32.offsets",
        immediates=(
            Immediate("offset_plus", ImmediateKind.SIGNED, bit_width=32, value_step=8),
            Immediate("offset_quotient", ImmediateKind.SIGNED, bit_width=32),
            Immediate("offset_remainder", ImmediateKind.SIGNED, bit_width=32),
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(*TEST_LOW_CORE_DESCRIPTOR_SET.descriptors, descriptor),
    )
    table = ContractFragment(
        name="test.source-memory-offset-projects",
        descriptor_set=descriptor_set,
        cases=[
            DescriptorRule(
                source_op=vector.vector_load,
                descriptor=descriptor,
                guards=(
                    Guard.operand_segment_count("indices", 0),
                    Guard.value_type("result", Vector("i32", lanes=4)),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=descriptor,
                        operands={
                            "address": ValueRef.operand("view"),
                            "index": ValueRef.source_memory_dynamic_term(),
                        },
                        results={"dst": ValueRef.result("result")},
                        immediates={
                            "offset_plus": SourceMemoryProject.static_byte_offset_plus(
                                64
                            ),
                            "offset_quotient": (
                                SourceMemoryProject.static_byte_offset_quotient(4)
                            ),
                            "offset_remainder": (
                                SourceMemoryProject.static_byte_offset_remainder(4)
                            ),
                        },
                        source_memory=SourceMemoryConstraint(
                            operation=SourceMemoryOperation.LOAD,
                            root_kind=SourceMemoryRootKind.ANY,
                            memory_spaces=("unknown", "global"),
                            element_byte_count=4,
                            vector_lane_count=4,
                            vector_lane_byte_stride=4,
                            static_byte_offset_minimum=-(2**31),
                            static_byte_offset_maximum=(2**31) - 1,
                            dynamic_term_count=1,
                            dynamic_index_source=SourceMemoryDynamicIndexSource.VALUE,
                            dynamic_byte_stride=16,
                        ),
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert compiled.source_memories[0].static_byte_offset_mask == 7
    assert tuple(attr_copy.kind for attr_copy in compiled.attr_copies) == (
        LowerAttrCopyKind.SOURCE_MEMORY_STATIC_BYTE_OFFSET_PLUS_LITERAL,
        LowerAttrCopyKind.SOURCE_MEMORY_STATIC_BYTE_OFFSET_QUOTIENT,
        LowerAttrCopyKind.SOURCE_MEMORY_STATIC_BYTE_OFFSET_REMAINDER,
    )
    assert tuple(attr_copy.literal_i64 for attr_copy in compiled.attr_copies) == (
        64,
        4,
        4,
    )

    source_emit = table.cases[0].emit[0]
    assert isinstance(source_emit, EmitDescriptorOp)
    assert source_emit.source_memory is not None
    biased_emit = replace(
        source_emit,
        immediates={
            **source_emit.immediates,
            "offset_plus": SourceMemoryProject.static_byte_offset_plus(4),
        },
    )
    _expect_value_error(
        lambda: compile_lower_rule_set(
            replace(table, cases=(replace(table.cases[0], emit=(biased_emit,)),)),
            dialect_ops={"vector": ALL_VECTOR_OPS},
        ),
        "cannot encode the step of 'offset_plus' as a byte displacement mask",
    )
    overflowing_emit = replace(
        source_emit,
        source_memory=replace(
            source_emit.source_memory,
            static_byte_offset_minimum=-(2**63),
            static_byte_offset_maximum=(2**63) - 1,
        ),
    )
    _expect_value_error(
        lambda: replace(
            table,
            cases=(replace(table.cases[0], emit=(overflowing_emit,)),),
        ),
        "static byte offset range plus 64 must fit in signed i64",
    )


def test_compile_lower_rule_set_rejects_descriptor_rule_without_emit() -> None:
    table = ContractFragment(
        name="test.no-emit",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_addi,
                descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                guards=(Guard.value_no_uses("result"),),
            )
        ],
    )

    _expect_value_error(
        lambda: compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS}),
        "scalar.addi: descriptor-rule contracts must author their emit",
    )


def test_compile_lower_rule_set_rejects_primary_descriptor_not_emitted() -> None:
    table = ContractFragment(
        name="test.primary-not-emitted",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_addi,
                descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_MUL_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.operand("lhs"),
                            "rhs": ValueRef.operand("rhs"),
                        },
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            )
        ],
    )

    _expect_value_error(
        lambda: compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS}),
        "scalar.addi: primary descriptor 'test.add.i32' is not emitted by the rule",
    )


def test_compile_lower_rule_set_compiles_const_immediate_emit() -> None:
    table = ContractFragment(
        name="test.immediate",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_conversion.scalar_constant,
                descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                guards=(Guard.value_type("result", Scalar("i32")),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.result("result")},
                        immediates={"i32_value": 0},
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.emits) == 1
    assert compiled.emits[0].kind == LowerEmitKind.DESCRIPTOR_CONST
    assert compiled.emits[0].attr_copy_count == 1
    assert len(compiled.attr_copies) == 1
    assert compiled.attr_copies[0].kind == LowerAttrCopyKind.I64_LITERAL
    assert compiled.attr_copies[0].literal_i64 == 0


@pytest.mark.parametrize(
    ("literal", "stored"),
    [
        (1 << 63, -(1 << 63)),
        ((1 << 64) - 1, -1),
    ],
)
def test_compile_lower_rule_set_preserves_full_width_unsigned_literal_bits(
    literal: int, stored: int
) -> None:
    immediate = Immediate(
        "bits",
        ImmediateKind.UNSIGNED,
        bit_width=64,
        unsigned_max=(1 << 64) - 1,
    )
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(immediate,),
        asm_forms=(),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=tuple(
            descriptor
            if existing_descriptor == TEST_LOW_CONST_I32_DESCRIPTOR
            else existing_descriptor
            for existing_descriptor in TEST_LOW_CORE_DESCRIPTOR_SET.descriptors
        ),
    )
    table = ContractFragment(
        name="test.full-width-unsigned-immediate",
        descriptor_set=descriptor_set,
        cases=[
            DescriptorRule(
                source_op=scalar_conversion.scalar_constant,
                descriptor=descriptor,
                guards=(Guard.value_type("result", Scalar("i32")),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=descriptor,
                        results={"dst": ValueRef.result("result")},
                        immediates={"bits": literal},
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.attr_copies) == 1
    assert compiled.attr_copies[0].kind == LowerAttrCopyKind.I64_LITERAL
    assert compiled.attr_copies[0].literal_i64 == stored


def test_compile_lower_rule_set_keeps_operandless_op_emit() -> None:
    table = ContractFragment(
        name="test.operandless-op",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_conversion.scalar_constant,
                descriptor=TEST_LOW_AMBIGUOUS_DESCRIPTOR,
                guards=(Guard.value_type("result", Scalar("i32")),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_AMBIGUOUS_DESCRIPTOR,
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.emits) == 1
    assert compiled.emits[0].kind == LowerEmitKind.DESCRIPTOR_OP


def test_compile_lower_rule_set_keeps_target_operand_materialization() -> None:
    table = ContractFragment(
        name="test.target-operand-materialization",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_addi,
                descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                guards=(
                    Guard.value_type("lhs", Scalar("i32")),
                    Guard.value_type("rhs", Scalar("i32")),
                    Guard.value_type("result", Scalar("i32")),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.operand("lhs"),
                            "rhs": ValueRef.operand("rhs"),
                        },
                        results={"dst": ValueRef.result("result")},
                        operand_materialization=(
                            DescriptorOperandMaterialization.TARGET
                        ),
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.emits) == 1
    assert (
        compiled.emits[0].operand_materialization
        is DescriptorOperandMaterialization.TARGET
    )


def test_contract_rejects_op_form_for_const_descriptor() -> None:
    _expect_value_error(
        lambda: ContractFragment(
            name="test.op-form-for-const",
            descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
            cases=[
                DescriptorRule(
                    source_op=scalar_conversion.scalar_constant,
                    descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                    guards=(Guard.value_type("result", Scalar("i32")),),
                    emit=(
                        EmitDescriptorOp(
                            descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                            results={"dst": ValueRef.result("result")},
                            immediates={"i32_value": 0},
                            form=DescriptorEmitForm.OP,
                        ),
                    ),
                )
            ],
        ),
        "scalar.constant: descriptor 'test.const.i32' uses low.const but the "
        "contract requests a low.op emission form",
    )


def test_contract_rejects_const_form_for_op_descriptor() -> None:
    _expect_value_error(
        lambda: ContractFragment(
            name="test.const-form-for-op",
            descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
            cases=[
                DescriptorRule(
                    source_op=scalar_conversion.scalar_constant,
                    descriptor=TEST_LOW_AMBIGUOUS_DESCRIPTOR,
                    guards=(Guard.value_type("result", Scalar("i32")),),
                    emit=(
                        EmitDescriptorOp(
                            descriptor=TEST_LOW_AMBIGUOUS_DESCRIPTOR,
                            results={"dst": ValueRef.result("result")},
                            form=DescriptorEmitForm.CONST,
                        ),
                    ),
                )
            ],
        ),
        "scalar.constant: descriptor 'test.ambiguous' uses low.op but the "
        "contract requests low.const",
    )


def test_compile_lower_rule_set_compiles_consecutive_i64_attr_pack() -> None:
    table = ContractFragment(
        name="test.attr-pack",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_bitwise.scalar_bitfield_extractu,
                descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                guards=(Guard.value_type("result", Scalar("i32")),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.result("result")},
                        immediates={
                            "i32_value": AttrProject.attrs_pack_consecutive(
                                "offset",
                                count=2,
                                bit_width=8,
                            )
                        },
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.attr_copies) == 1
    attr_copy = compiled.attr_copies[0]
    assert attr_copy.kind == LowerAttrCopyKind.ATTRS_PACK_CONSECUTIVE
    assert attr_copy.source_attr_index == 0
    assert attr_copy.source_element_count == 2
    assert attr_copy.source_element_bit_width == 8

    _expect_value_error(
        lambda: ContractFragment(
            name="test.bad-attr-pack",
            descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
            cases=[
                DescriptorRule(
                    source_op=scalar_bitwise.scalar_shli,
                    descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                    guards=(Guard.value_type("result", Scalar("i32")),),
                    emit=(
                        EmitDescriptorOp(
                            descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                            results={"dst": ValueRef.result("result")},
                            immediates={
                                "i32_value": AttrProject.attrs_pack_consecutive(
                                    "overflow",
                                    count=1,
                                    bit_width=8,
                                )
                            },
                        ),
                    ),
                )
            ],
        ),
        "source attr 'overflow' must be an integer or enum attr",
    )


def test_consecutive_attr_pack_accepts_only_fitting_enum_ordinals() -> None:
    projection = AttrProject.attrs_pack_consecutive("predicate", count=1, bit_width=4)
    projection.validate(
        scalar_comparison.scalar_cmpi,
        TEST_LOW_CORE_DESCRIPTOR_SET,
        TEST_LOW_CONST_I32_DESCRIPTOR,
        "i32_value",
    )
    _expect_value_error(
        lambda: replace(projection, bit_width=1).validate(
            scalar_comparison.scalar_cmpi,
            TEST_LOW_CORE_DESCRIPTOR_SET,
            TEST_LOW_CONST_I32_DESCRIPTOR,
            "i32_value",
        ),
        "enum 'predicate' does not fit the packed field",
    )


def test_compile_lower_rule_set_compiles_i64_bit_mask_attr_projection() -> None:
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        key="test.const.u32-mask",
        immediates=(
            Immediate("low", ImmediateKind.UNSIGNED, bit_width=32),
            Immediate("target", ImmediateKind.UNSIGNED, bit_width=32),
            Immediate("clear", ImmediateKind.UNSIGNED, bit_width=32),
            Immediate("shift", ImmediateKind.UNSIGNED, bit_width=8),
            Immediate("align", ImmediateKind.UNSIGNED, bit_width=8),
            Immediate("reverse_shift", ImmediateKind.SIGNED, bit_width=8),
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(*TEST_LOW_CORE_DESCRIPTOR_SET.descriptors, descriptor),
    )
    table = ContractFragment(
        name="test.attr-bitmask",
        descriptor_set=descriptor_set,
        cases=[
            DescriptorRule(
                source_op=scalar_bitwise.scalar_bitfield_extractu,
                descriptor=descriptor,
                guards=(Guard.value_type("result", Scalar("i32")),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=descriptor,
                        results={"dst": ValueRef.result("result")},
                        immediates={
                            "low": AttrProject.i64_low_bit_mask("width"),
                            "target": AttrProject.i64_shifted_low_bit_mask(
                                "width",
                                offset_attr="offset",
                            ),
                            "clear": AttrProject.i64_shifted_low_bit_clear_mask(
                                "width",
                                offset_attr="offset",
                            ),
                            "shift": AttrProject.i64_literal_minus_attr(
                                "width",
                                literal=32,
                            ),
                            "align": AttrProject.i64_literal_minus_attrs(
                                "offset",
                                other_source_attr="width",
                                literal=32,
                            ),
                            "reverse_shift": AttrProject.i64_attr_minus_literal(
                                "width",
                                literal=32,
                            ),
                        },
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.attr_copies) == 6
    low, target, clear, shift, align, reverse_shift = compiled.attr_copies
    assert low.kind == LowerAttrCopyKind.I64_LOW_BIT_MASK
    assert low.source_attr_index == 1
    assert target.kind == LowerAttrCopyKind.I64_SHIFTED_LOW_BIT_MASK
    assert target.source_attr_index == 1
    assert target.other_source_attr_index == 0
    assert clear.kind == LowerAttrCopyKind.I64_SHIFTED_LOW_BIT_CLEAR_MASK
    assert clear.source_attr_index == 1
    assert clear.other_source_attr_index == 0
    assert shift.kind == LowerAttrCopyKind.I64_LITERAL_MINUS_ATTR
    assert shift.source_attr_index == 1
    assert shift.literal_i64 == 32
    assert align.kind == LowerAttrCopyKind.I64_LITERAL_MINUS_ATTRS
    assert align.source_attr_index == 0
    assert align.other_source_attr_index == 1
    assert align.literal_i64 == 32
    assert reverse_shift.kind == LowerAttrCopyKind.I64_ATTR_MINUS_LITERAL
    assert reverse_shift.source_attr_index == 1
    assert reverse_shift.literal_i64 == 32

    _expect_value_error(
        lambda: ContractFragment(
            name="test.bad-attr-bitmask",
            descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
            cases=[
                DescriptorRule(
                    source_op=scalar_bitwise.scalar_bitfield_extractu,
                    descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                    guards=(Guard.value_type("result", Scalar("i32")),),
                    emit=(
                        EmitDescriptorOp(
                            descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                            results={"dst": ValueRef.result("result")},
                            immediates={
                                "i32_value": AttrProject.i64_low_bit_mask("width")
                            },
                        ),
                    ),
                )
            ],
        ),
        "descriptor immediate 'i32_value' must be an unsigned immediate",
    )


def test_compile_lower_rule_set_compiles_i64_attr_sum_guard() -> None:
    table = ContractFragment(
        name="test.attr-sum",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_bitwise.scalar_bitfield_extractu,
                descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                guards=(
                    Guard.value_type("result", Scalar("i32")),
                    Guard.i64_attrs_sum_equals("offset", "width", 32),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.result("result")},
                        immediates={"i32_value": 0},
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    guard = next(
        guard
        for guard in compiled.guards
        if guard.kind == GuardKind.I64_ATTRS_SUM_EQUALS
    )
    assert guard.attr_index == 0
    assert guard.other_attr_index == 1
    assert guard.literal_i64 == 32


def test_compile_lower_rule_set_compiles_i64_array_element_arithmetic() -> None:
    def compile_projection(project: AttrProject) -> LowerAttrCopy:
        table = ContractFragment(
            name="test.array-element-arithmetic",
            descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
            cases=(
                DescriptorRule(
                    source_op=vector.vector_extract,
                    descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                    guards=(
                        Guard.value_type("source", Vector("i32", lanes=32)),
                        Guard.value_type("result", Scalar("i32")),
                        Guard.i64_array_element_range("static_indices", 0, 16, 31),
                    ),
                    emit=(
                        EmitDescriptorOp(
                            descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                            results={"dst": ValueRef.result("result")},
                            immediates={"i32_value": project},
                            form=DescriptorEmitForm.CONST,
                        ),
                    ),
                ),
            ),
        )
        compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})
        return compiled.attr_copies[0]

    for project, expected_kind, expected_literal in (
        (
            AttrProject.i64_array_element_plus_literal(
                "static_indices", element=0, literal=-16
            ),
            LowerAttrCopyKind.I64_ARRAY_ELEMENT_PLUS_LITERAL,
            -16,
        ),
        (
            AttrProject.i64_array_literal_minus_element(
                "static_indices", element=0, literal=32
            ),
            LowerAttrCopyKind.I64_ARRAY_LITERAL_MINUS_ELEMENT,
            32,
        ),
    ):
        attr_copy = compile_projection(project)
        assert attr_copy.kind == expected_kind
        assert attr_copy.source_attr_index == 0
        assert attr_copy.source_element_index == 0
        assert attr_copy.literal_i64 == expected_literal

    _expect_value_error(
        lambda: AttrProject.i64_array_element_plus_literal(
            "static_indices", element=0, literal=2**63
        ),
        "literal must fit signed i64",
    )
    _expect_value_error(
        lambda: AttrProject.i64_array_literal_minus_element(
            "static_indices", element=0, literal=2**63
        ),
        "literal must fit signed i64",
    )


def test_compile_lower_rule_set_compiles_i64_array_element_division() -> None:
    table = ContractFragment(
        name="test.array-element-division",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=(
            DescriptorRule(
                source_op=vector.vector_extract,
                descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                guards=(
                    Guard.value_type("source", Vector("i32", lanes=8)),
                    Guard.value_type("result", Scalar("i32")),
                    Guard.i64_array_element_range("static_indices", 0, 0, 7),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.result("result")},
                        immediates={
                            "i32_value": (
                                AttrProject.i64_array_element_quotient(
                                    "static_indices", element=0, divisor=4
                                )
                            )
                        },
                        form=DescriptorEmitForm.CONST,
                    ),
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.temporary("lane")},
                        result_types={"dst": Scalar("i32")},
                        immediates={
                            "i32_value": (
                                AttrProject.i64_array_element_remainder(
                                    "static_indices", element=0, divisor=4
                                )
                            )
                        },
                        form=DescriptorEmitForm.CONST,
                    ),
                ),
            ),
        ),
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    quotient, remainder = compiled.attr_copies
    assert quotient.kind == LowerAttrCopyKind.I64_ARRAY_ELEMENT_QUOTIENT
    assert remainder.kind == LowerAttrCopyKind.I64_ARRAY_ELEMENT_REMAINDER
    for attr_copy in (quotient, remainder):
        assert attr_copy.source_attr_index == 0
        assert attr_copy.source_element_index == 0
        assert attr_copy.literal_i64 == 4

    _expect_value_error(
        lambda: AttrProject.i64_array_element_quotient(
            "static_indices", element=0, divisor=0
        ),
        "divisor must be positive",
    )


def test_i64_array_pack_elements_accepts_full_i64_payload() -> None:
    project = AttrProject.i64_array_pack_elements(
        "source_lanes", element=0, count=2, bit_width=32
    )

    assert project.count == 2
    assert project.bit_width == 32

    _expect_value_error(
        lambda: AttrProject.i64_array_pack_elements(
            "source_lanes", element=0, count=65, bit_width=1
        ),
        "packed bit count must fit in i64",
    )


def test_compile_lower_rule_set_compiles_lane_byte_offset_projection() -> None:
    table = ContractFragment(
        name="test.lane-byte-offset",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=(
            DescriptorRule(
                source_op=vector.vector_extract,
                descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                guards=(
                    Guard.value_type("source", Vector("i32", lanes=32)),
                    Guard.value_type("result", Scalar("i32")),
                    Guard.i64_array_element_range("static_indices", 0, 16, 31),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.result("result")},
                        immediates={
                            "i32_value": AttrProject.i64_array_lane_byte_offset(
                                "static_indices",
                                element=0,
                                bytes_per_lane=4,
                                base_byte_offset=-64,
                            )
                        },
                        form=DescriptorEmitForm.CONST,
                    ),
                ),
            ),
        ),
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    attr_copy = compiled.attr_copies[0]
    assert attr_copy.kind == LowerAttrCopyKind.I64_ARRAY_LANE_BYTE
    assert attr_copy.source_attr_index == 0
    assert attr_copy.source_element_index == 0
    assert attr_copy.source_element_count == 4
    assert attr_copy.literal_i64 == -64


def test_compile_lower_rule_set_compiles_shuffle_mask_chunk_projection() -> None:
    table = ContractFragment(
        name="test.shuffle-mask-chunk",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=(
            DescriptorRule(
                source_op=vector.vector_shuffle,
                descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                guards=(
                    Guard.value_type("source", Vector("i16", lanes=16)),
                    Guard.value_type("result", Vector("i16", lanes=16)),
                    Guard.i64_array_count("source_lanes", 16),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.result("result")},
                        immediates={
                            "i32_value": AttrProject.i64_array_shuffle_mask_chunk(
                                "source_lanes",
                                output_byte_offset=8,
                                bytes_per_lane=2,
                                source_byte_offset=16,
                            )
                        },
                        form=DescriptorEmitForm.CONST,
                    ),
                ),
            ),
        ),
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    attr_copy = compiled.attr_copies[0]
    assert attr_copy.kind == LowerAttrCopyKind.I64_ARRAY_SHUFFLE_MASK_CHUNK
    assert attr_copy.source_attr_index == 0
    assert attr_copy.source_element_index == 8
    assert attr_copy.source_element_count == 2
    assert attr_copy.source_element_bit_width == 16
    assert attr_copy.literal_i64 == 16


def test_compile_lower_rule_set_projects_guarded_variadic_value_type_dimension() -> (
    None
):
    source = ValueRef.operand("inputs", element=1)
    table = ContractFragment(
        name="test.value-type-dimension",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=(
            DescriptorRule(
                source_op=vector.vector_concat,
                descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                guards=(
                    Guard.operand_segment_count("inputs", 2),
                    Guard.value_type(
                        "inputs",
                        Vector("i32", dims=(2, 4)),
                        element=1,
                    ),
                    Guard.value_no_uses("result"),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.temporary("scaled")},
                        result_types={"dst": DescriptorResultType()},
                        immediates={
                            "i32_value": ValueTypeProject.static_dim_scaled(
                                source,
                                scale=4,
                                dimension=1,
                                addend=-8,
                            )
                        },
                        form=DescriptorEmitForm.CONST,
                    ),
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.temporary("remaining")},
                        result_types={"dst": DescriptorResultType()},
                        immediates={
                            "i32_value": (
                                ValueTypeProject.literal_minus_static_dim_scaled(
                                    source,
                                    scale=4,
                                    literal=64,
                                    dimension=1,
                                )
                            )
                        },
                        form=DescriptorEmitForm.CONST,
                    ),
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.temporary("mask")},
                        result_types={"dst": DescriptorResultType()},
                        immediates={
                            "i32_value": ValueTypeProject.static_dim_low_bits_mask(
                                source,
                                dimension=1,
                                addend=-1,
                            )
                        },
                        form=DescriptorEmitForm.CONST,
                    ),
                ),
            ),
        ),
    )

    insufficiently_guarded_rule = replace(
        table.cases[0],
        guards=(
            Guard.operand_segment_count("inputs", 2),
            Guard.value_type(
                "inputs",
                Vector("i32", lanes=4),
                element=1,
            ),
            Guard.value_no_uses("result"),
        ),
    )
    with pytest.raises(
        ValueError,
        match=r"inputs\[1\].*guard proving static dimension 1",
    ):
        compile_lower_rule_set(
            replace(table, cases=(insufficiently_guarded_rule,)),
            dialect_ops={"vector": ALL_VECTOR_OPS},
        )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    scaled, remaining, mask = compiled.attr_copies
    assert scaled.kind == LowerAttrCopyKind.VALUE_TYPE_STATIC_DIM_SCALED
    assert scaled.source_element_index == 1
    assert scaled.source_element_count == 4
    assert scaled.literal_i64 == -8
    assert (
        remaining.kind == LowerAttrCopyKind.VALUE_TYPE_LITERAL_MINUS_STATIC_DIM_SCALED
    )
    assert remaining.source_element_index == 1
    assert remaining.source_element_count == 4
    assert remaining.literal_i64 == 64
    assert mask.kind == LowerAttrCopyKind.VALUE_TYPE_STATIC_DIM_LOW_BITS_MASK
    assert mask.source_element_index == 1
    assert mask.source_element_count == 1
    assert mask.literal_i64 == -1
    assert scaled.value_ref_index == remaining.value_ref_index
    assert scaled.value_ref_index == mask.value_ref_index
    assert compiled.value_refs[scaled.value_ref_index].element_index == 1


def test_compile_lower_rule_set_validates_enum_immediate_literal() -> None:
    immediate = Immediate(
        "mode",
        ImmediateKind.ENUM,
        bit_width=8,
        enum_domain="test.enum_mode",
    )
    descriptor = replace(TEST_LOW_CONST_I32_DESCRIPTOR, immediates=(immediate,))
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=tuple(
            descriptor
            if existing_descriptor == TEST_LOW_CONST_I32_DESCRIPTOR
            else existing_descriptor
            for existing_descriptor in TEST_LOW_CORE_DESCRIPTOR_SET.descriptors
        ),
        enum_domains=(
            *TEST_LOW_CORE_DESCRIPTOR_SET.enum_domains,
            EnumDomain("test.enum_mode", values=(EnumValue("seven", 7),)),
        ),
    )

    table = ContractFragment(
        name="test.enum-immediate",
        descriptor_set=descriptor_set,
        cases=[
            DescriptorRule(
                source_op=scalar_conversion.scalar_constant,
                descriptor=descriptor,
                guards=(Guard.value_type("result", Scalar("i32")),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=descriptor,
                        results={"dst": ValueRef.result("result")},
                        immediates={"mode": 7},
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.attr_copies) == 1
    assert compiled.attr_copies[0].kind == LowerAttrCopyKind.I64_LITERAL
    assert compiled.attr_copies[0].literal_i64 == 7

    _expect_value_error(
        lambda: ContractFragment(
            name="test.bad-enum-immediate",
            descriptor_set=descriptor_set,
            cases=[
                DescriptorRule(
                    source_op=scalar_conversion.scalar_constant,
                    descriptor=descriptor,
                    guards=(Guard.value_type("result", Scalar("i32")),),
                    emit=(
                        EmitDescriptorOp(
                            descriptor=descriptor,
                            results={"dst": ValueRef.result("result")},
                            immediates={"mode": 5},
                        ),
                    ),
                )
            ],
        ),
        "literal 5 is not in enum domain 'test.enum_mode'",
    )


def test_compile_lower_rule_set_compiles_packed_enum_remap() -> None:
    immediate = Immediate(
        "predicate",
        ImmediateKind.UNSIGNED,
        bit_width=5,
        unsigned_max=31,
    )
    descriptor = replace(TEST_LOW_CONST_I32_DESCRIPTOR, immediates=(immediate,))
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=tuple(
            descriptor
            if existing_descriptor == TEST_LOW_CONST_I32_DESCRIPTOR
            else existing_descriptor
            for existing_descriptor in TEST_LOW_CORE_DESCRIPTOR_SET.descriptors
        ),
    )
    predicate_values = {
        "oeq": 0,
        "ogt": 30,
        "oge": 29,
        "olt": 17,
        "ole": 18,
        "one": 12,
        "ord": 7,
        "ueq": 8,
        "ugt": 22,
        "uge": 21,
        "ult": 25,
        "ule": 26,
        "une": 4,
        "uno": 3,
    }
    table = ContractFragment(
        name="test.enum-remap",
        descriptor_set=descriptor_set,
        cases=[
            DescriptorRule(
                source_op=scalar_comparison.scalar_cmpf,
                descriptor=descriptor,
                guards=(Guard.value_type("result", Scalar("i1")),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=descriptor,
                        results={"dst": ValueRef.result("result")},
                        immediates={
                            "predicate": AttrProject.enum_remap(
                                "predicate",
                                predicate_values,
                            )
                        },
                        form=DescriptorEmitForm.CONST,
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.attr_copies) == 1
    attr_copy = compiled.attr_copies[0]
    assert attr_copy.kind == LowerAttrCopyKind.ENUM_REMAP
    assert attr_copy.source_element_count == 14
    assert attr_copy.source_element_bit_width == 5
    packed_values = sum(
        value << (ordinal * 5)
        for ordinal, value in enumerate(predicate_values.values())
    )
    assert attr_copy.literal_i64 == packed_values & ((1 << 63) - 1)
    assert attr_copy.other_source_attr_index == (packed_values >> 63) & 0xFFFF
    assert attr_copy.source_element_index == packed_values >> 79

    enum_domain = EnumDomain(
        "test.predicate",
        tuple(EnumValue(keyword, value) for keyword, value in predicate_values.items()),
    )
    enum_descriptor = replace(
        descriptor,
        immediates=(
            replace(
                immediate,
                kind=ImmediateKind.ENUM,
                enum_domain=enum_domain.name,
            ),
        ),
    )
    enum_descriptor_set = replace(
        descriptor_set,
        enum_domains=(*descriptor_set.enum_domains, enum_domain),
        descriptors=tuple(
            enum_descriptor if row == descriptor else row
            for row in descriptor_set.descriptors
        ),
    )
    AttrProject.enum_remap("predicate", predicate_values).validate(
        scalar_comparison.scalar_cmpf,
        enum_descriptor_set,
        enum_descriptor,
        "predicate",
    )

    _expect_value_error(
        lambda: AttrProject.enum_remap(
            "predicate",
            {"oeq": 0},
        ).validate(
            scalar_comparison.scalar_cmpf,
            descriptor_set,
            descriptor,
            "predicate",
        ),
        "must map every source enum case",
    )


def test_compile_lower_rule_set_compiles_instance_flags_guard() -> None:
    for guard in (
        Guard.instance_flags_has_all("fastmath", "arcp"),
        Guard.instance_flags_has_none("fastmath", "arcp"),
    ):
        table = ContractFragment(
            name="test.flags",
            descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
            cases=[
                DescriptorRule(
                    source_op=scalar_arithmetic.scalar_divf,
                    descriptor=TEST_LOW_ADD_F32_DESCRIPTOR,
                    guards=(
                        guard,
                        Guard.value_type("lhs", Scalar("f32")),
                        Guard.value_type("rhs", Scalar("f32")),
                        Guard.value_type("result", Scalar("f32")),
                    ),
                    emit=(
                        EmitDescriptorOp(
                            descriptor=TEST_LOW_ADD_F32_DESCRIPTOR,
                            operands={
                                "lhs": ValueRef.operand("lhs"),
                                "rhs": ValueRef.operand("rhs"),
                            },
                            results={"dst": ValueRef.result("result")},
                        ),
                    ),
                )
            ],
        )

        compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

        assert compiled.rules[0].guard_count == 4
        assert compiled.guards[0].kind == guard.kind
        assert compiled.guards[0].u64 == 16


@pytest.mark.parametrize(
    ("source_op", "guard"),
    [
        (
            scalar_conversion.scalar_fptrunc,
            Guard.value_not_subnormal_or_instance_flags_has_all(
                "input", "subnormal", "ftz"
            ),
        ),
        (
            scalar_arithmetic.scalar_minnumf,
            Guard.value_not_nan("lhs").or_instance_flag("fastmath", "nnan"),
        ),
    ],
)
def test_compile_lower_rule_set_compiles_fact_or_instance_flag_guard(
    source_op: Op, guard: Guard
) -> None:
    table = ContractFragment(
        name="test.floating-class-policy",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[RecipeRule(source_op=source_op, guards=(guard,))],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert compiled.rules[0].guard_count == 1
    assert compiled.guards[0].kind == guard.kind
    assert compiled.guards[0].value_ref_index == 0
    assert compiled.guards[0].u64 == 2


def test_compile_lower_rule_set_projects_source_instance_flags() -> None:
    descriptor, descriptor_set = _add_f32_flags_descriptor_set()
    for project, expected_kind, expected_literal in (
        (
            SourceOpProject.instance_flags(),
            LowerAttrCopyKind.SOURCE_OP_INSTANCE_FLAGS,
            255,
        ),
        (
            SourceOpProject.instance_flags(mask=0x2E),
            LowerAttrCopyKind.SOURCE_OP_INSTANCE_FLAGS,
            46,
        ),
        (
            SourceOpProject.instance_flag("fastmath", "contract"),
            LowerAttrCopyKind.SOURCE_OP_INSTANCE_FLAG,
            32,
        ),
    ):
        table = ContractFragment(
            name="test.flags",
            descriptor_set=descriptor_set,
            cases=[
                DescriptorRule(
                    source_op=scalar_arithmetic.scalar_divf,
                    descriptor=descriptor,
                    guards=(
                        Guard.value_type("lhs", Scalar("f32")),
                        Guard.value_type("rhs", Scalar("f32")),
                        Guard.value_type("result", Scalar("f32")),
                    ),
                    emit=(
                        EmitDescriptorOp(
                            descriptor=descriptor,
                            operands={
                                "lhs": ValueRef.operand("lhs"),
                                "rhs": ValueRef.operand("rhs"),
                            },
                            results={"dst": ValueRef.result("result")},
                            immediates={"fast_math_flags": project},
                        ),
                    ),
                )
            ],
        )

        compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

        assert compiled.emits[0].attr_copy_count == 1
        assert len(compiled.attr_copies) == 1
        assert compiled.attr_copies[0].kind == expected_kind
        assert compiled.attr_copies[0].literal_i64 == expected_literal


def test_source_instance_flag_projection_rejects_composite_flag() -> None:
    descriptor, _ = _add_f32_flags_descriptor_set()

    _expect_value_error(
        lambda: SourceOpProject.instance_flag("fastmath", "fast").validate(
            scalar_arithmetic.scalar_divf,
            descriptor,
            "fast_math_flags",
        ),
        "must have a single-bit value",
    )


def test_compile_lower_rule_set_compiles_float_equals_guard() -> None:
    table = ContractFragment(
        name="test.f64-equals",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_mulf,
                descriptor=TEST_LOW_ADD_F32_DESCRIPTOR,
                guards=(
                    Guard.value_float_equals("lhs", 1.0),
                    Guard.value_type("lhs", Scalar("f32")),
                    Guard.value_type("rhs", Scalar("f32")),
                    Guard.value_type("result", Scalar("f32")),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_F32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.operand("lhs"),
                            "rhs": ValueRef.operand("rhs"),
                        },
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert compiled.rules[0].guard_count == 4
    assert compiled.guards[0].kind == GuardKind.VALUE_FLOAT_EQUALS
    assert compiled.guards[0].value_ref_index == 0
    assert compiled.guards[0].u64 == 0x3FF0000000000000


def test_compile_lower_rule_set_compiles_storage_element_format_guard() -> None:
    table = ContractFragment(
        name="test.storage-schema",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=vector.vector_fragment_load,
                descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                guards=(
                    Guard.value_storage_element_format(
                        "view",
                        "LOOM_VALUE_FACT_NUMERIC_FORMAT_U8",
                    ),
                    Guard.value_type("result", Vector("i32", lanes=4)),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.result("result"),
                            "rhs": ValueRef.result("result"),
                        },
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert compiled.guards[0].kind == GuardKind.VALUE_STORAGE_ELEMENT_FORMAT
    assert compiled.guards[0].value_ref_index == 0
    assert compiled.guards[0].u64_c_expression == "LOOM_VALUE_FACT_NUMERIC_FORMAT_U8"


def test_compile_lower_rule_set_compiles_exact_storage_operand_schema_guard() -> None:
    schema = EncodingOperandSummaryDef(
        element_format=0x20,
        scale_format=0x40,
        payload_packing=0x2,
        scale_topology=0x4,
        affine_policy=0x8,
        payload_element_count=8,
        scale_group_shape=(8,),
        scale_operand_count=1,
    )
    table = ContractFragment(
        name="test.exact-storage-schema",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=vector.vector_fragment_load,
                descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                guards=(
                    Guard.value_storage_operand_schema("view", schema),
                    Guard.value_type("result", Vector("i32", lanes=4)),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.result("result"),
                            "rhs": ValueRef.result("result"),
                        },
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert compiled.guards[0].kind == GuardKind.VALUE_STORAGE_OPERAND_SCHEMA
    assert compiled.guards[0].value_ref_index == 0
    assert compiled.guards[0].storage_operand_schema == schema


def test_exact_storage_operand_schema_guard_rejects_unknown_schema() -> None:
    with pytest.raises(ValueError, match="cannot match an unknown operand schema"):
        Guard.value_storage_operand_schema("schema", EncodingOperandSummaryDef())


def test_compile_lower_rule_set_compiles_value_memory_space_guard() -> None:
    table = ContractFragment(
        name="test.value-memory-space",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            RecipeRule(
                source_op=vector.vector_fragment_load,
                guards=(
                    Guard.value_memory_space(
                        "view",
                        ("unknown", "generic", "global", "descriptor"),
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert compiled.guards[0].kind == GuardKind.VALUE_MEMORY_SPACE
    assert compiled.guards[0].value_ref_index == 0
    assert compiled.guards[0].memory_spaces == (
        "unknown",
        "generic",
        "global",
        "descriptor",
    )


def test_compile_lower_rule_set_compiles_value_divisibility_guard() -> None:
    table = ContractFragment(
        name="test.value-divisibility",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            RecipeRule(
                source_op=scalar_arithmetic.scalar_addi,
                guards=(Guard.value_divisible_by("rhs", 2**32),),
            )
        ],
    )
    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})
    guard = compiled.guards[0]
    assert guard.kind == GuardKind.VALUE_DIVISIBLE_BY
    assert guard.u64 == 2**32
    value = compiled.value_refs[guard.value_ref_index]
    assert value.kind == SourceValueKind.OPERAND
    assert value.index == 1


def test_compile_lower_rule_set_compiles_target_subgroup_size_range_guard() -> None:
    table = ContractFragment(
        name="test.target-subgroup-size",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            RecipeRule(
                source_op=scalar_arithmetic.scalar_addi,
                guards=(
                    Guard.target_subgroup_size_range(1, 32),
                    Guard.value_type("lhs", Scalar("i32")),
                    Guard.value_type("rhs", Scalar("i32")),
                    Guard.value_type("result", Scalar("i32")),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    guard = compiled.guards[0]
    assert guard.kind == GuardKind.TARGET_SUBGROUP_SIZE_RANGE
    assert guard.minimum_i64 == 1
    assert guard.maximum_i64 == 32
    assert guard.diagnostic_index != 0xFFFF


def test_compile_lower_rule_set_compiles_value_target_subgroup_size_guard() -> None:
    table = ContractFragment(
        name="test.value-target-subgroup-size",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            RecipeRule(
                source_op=scalar_arithmetic.scalar_addi,
                guards=(
                    Guard.value_i64_equals_target_subgroup_size("lhs"),
                    Guard.value_type("lhs", Scalar("i32")),
                    Guard.value_type("rhs", Scalar("i32")),
                    Guard.value_type("result", Scalar("i32")),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    guard = next(
        guard
        for guard in compiled.guards
        if guard.kind == GuardKind.VALUE_I64_EQUALS_TARGET_SUBGROUP_SIZE
    )
    assert guard.value_ref_index == 0
    assert guard.diagnostic_index != 0xFFFF


def test_compile_lower_rule_set_compiles_packed_integer_storage_guards() -> None:
    table = ContractFragment(
        name="test.packed-integer-storage",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            RecipeRule(
                source_op=vector.vector_bitpack,
                guards=(
                    Guard.value_packed_integer_payload_from_lanes(
                        "source",
                        "result",
                        "width",
                        storage_unit_bit_count=32,
                        storage_payload_multiple=32,
                    ),
                ),
            ),
            RecipeRule(
                source_op=vector.vector_bitunpacku,
                guards=(
                    Guard.value_packed_integer_lanes_from_payload(
                        "source",
                        "result",
                        "width",
                        storage_unit_bit_count=32,
                        maximum_storage_unit_count=16,
                        maximum_lane_count=32,
                    ),
                ),
            ),
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert compiled.rules[0].flags == LOWER_RULE_FLAG_CONTRACT_ONLY
    assert compiled.guards[0].kind == GuardKind.VALUE_PACKED_INTEGER_PAYLOAD_FROM_LANES
    assert compiled.guards[0].attr_index == 0
    assert compiled.guards[0].u64 == 32
    assert compiled.guards[0].minimum_i64 == 32
    assert compiled.rules[1].flags == LOWER_RULE_FLAG_CONTRACT_ONLY
    assert compiled.guards[1].kind == GuardKind.VALUE_PACKED_INTEGER_LANES_FROM_PAYLOAD
    assert compiled.guards[1].attr_index == 0
    assert compiled.guards[1].u64 == 16
    assert compiled.guards[1].minimum_i64 == 32
    assert compiled.guards[1].maximum_i64 == 32


def test_compile_lower_rule_set_compiles_value_range_relation_guard() -> None:
    table = ContractFragment(
        name="test.value-range-relation",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_minsi,
                descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                guards=(
                    Guard.value_i64_range_le("lhs", "rhs"),
                    Guard.value_type("lhs", Scalar("i32")),
                    Guard.value_type("rhs", Scalar("i32")),
                    Guard.value_type("result", Scalar("i32")),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_ADD_I32_DESCRIPTOR,
                        operands={
                            "lhs": ValueRef.operand("lhs"),
                            "rhs": ValueRef.operand("rhs"),
                        },
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert compiled.rules[0].guard_count == 4
    assert compiled.guards[0].kind == GuardKind.VALUE_I64_RANGE_LE
    assert compiled.guards[0].value_ref_index == 0
    assert compiled.guards[0].other_value_ref_index == 1


def test_compile_lower_rule_set_compiles_exact_float_type_guard() -> None:
    table = ContractFragment(
        name="test.exact-float-type",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            RecipeRule(
                source_op=scalar_conversion.scalar_fptrunc,
                guards=(
                    Guard.value_float_exactly_representable_as("input", "result"),
                    Guard.value_type("input", Scalar("f32")),
                    Guard.value_type("result", Scalar("bf16")),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert compiled.rules[0].flags == LOWER_RULE_FLAG_CONTRACT_ONLY
    assert compiled.rules[0].guard_count == 3
    assert compiled.guards[0].kind == (GuardKind.VALUE_FLOAT_EXACTLY_REPRESENTABLE_AS)
    assert compiled.guards[0].value_ref_index == 0
    assert compiled.guards[0].other_value_ref_index == 1
    diagnostic = compiled.diagnostics[compiled.guards[0].diagnostic_index]
    assert (
        next(
            param.string_value
            for param in diagnostic.params
            if param.name == "constraint_key"
        )
        == "finite_exactly_representable_as_result"
    )


@pytest.mark.parametrize("element", tuple(ScalarTypeKind))
def test_compile_literal_exact_float_type_guard(element: ScalarTypeKind) -> None:
    guard = Guard.value_exact_float_type("a", element)
    if element < ScalarTypeKind.F8E4M3:
        with pytest.raises(ValueError, match="requires a float scalar type"):
            guard.validate(vector.vector_fmaf)
        return
    table = ContractFragment(
        name="test.literal-exact-float-type",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            RecipeRule(
                source_op=vector.vector_fmaf,
                guards=(guard,),
            )
        ],
    )
    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})
    guard = compiled.guards[0]
    assert guard.kind == GuardKind.VALUE_EXACT_FLOAT_TYPE
    assert guard.value_ref_index == 0
    assert guard.u64_c_expression == f"LOOM_SCALAR_TYPE_{element.name}"


def test_scalar_type_payload_requires_exact_float_guard() -> None:
    with pytest.raises(ValueError, match="cannot carry a scalar type"):
        replace(Guard.value_exact_float("a"), scalar_type=ScalarTypeKind.BF16)


def test_compile_lower_rule_set_compiles_static_element_count_relation_guard() -> None:
    table = ContractFragment(
        name="test.static-element-count-relation",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            RecipeRule(
                source_op=vector.vector_extf,
                guards=(
                    Guard.value_static_element_count_eq("input", "result"),
                    Guard.value_type("input", Vector("f16", lanes=4)),
                    Guard.value_type("result", Vector("f32", lanes=4)),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"vector": ALL_VECTOR_OPS})

    assert compiled.rules[0].flags == LOWER_RULE_FLAG_CONTRACT_ONLY
    assert compiled.rules[0].guard_count == 3
    assert compiled.guards[0].kind == GuardKind.VALUE_STATIC_ELEMENT_COUNT_EQ
    assert compiled.guards[0].value_ref_index == 0
    assert compiled.guards[0].other_value_ref_index == 1


def test_compile_lower_rule_set_compiles_value_fact_immediate_emit() -> None:
    table = ContractFragment(
        name="test.value-immediate",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_addi,
                descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                guards=(Guard.value_type("result", Scalar("i32")),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.result("result")},
                        immediates={
                            "i32_value": ValueProject.i32_as_u32_bits("lhs"),
                        },
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.attr_copies) == 1
    assert compiled.attr_copies[0].kind == LowerAttrCopyKind.VALUE_I32_AS_U32_BITS
    value_ref = compiled.value_refs[compiled.attr_copies[0].value_ref_index]
    assert value_ref.index == 0


def test_divisor_magic_shift_retains_product_width() -> None:
    for width in (32, 64):
        table = ContractFragment(
            name="test.divisor-product-width",
            descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
            cases=[
                DescriptorRule(
                    source_op=scalar_arithmetic.scalar_remui,
                    descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                    emit=(
                        EmitDescriptorOp(
                            descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                            results={"dst": ValueRef.result("result")},
                            immediates={
                                "i32_value": ValueProject.u32_divisor_magic_shift(
                                    "lhs", "rhs", product_bit_width=width
                                )
                            },
                        ),
                    ),
                )
            ],
        )
        compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})
        assert len(compiled.attr_copies) == 1
        projected = compiled.attr_copies[0]
        assert projected.kind == LowerAttrCopyKind.VALUE_U32_DIVISOR_MAGIC_SHIFT
        assert projected.literal_i64 == width - 32
        assert compiled.value_refs[projected.value_ref_index].index == 1
        assert compiled.value_refs[projected.other_value_ref_index].index == 0
    _expect_value_error(
        lambda: ValueProject.u32_divisor_magic_shift(
            "lhs", "rhs", product_bit_width=16
        ),
        "product width must be 32 or 64",
    )
    _expect_value_error(
        lambda: replace(ValueProject.exact_i64("rhs"), product_bit_width=64),
        "projection must not set product width",
    )


def test_divisor_magic_multiplier_retains_width() -> None:
    for width in (32, 64):
        projected = ValueProject.u32_divisor_magic_multiplier(
            "lhs", "rhs", bit_width=width
        )
        assert projected.source_value == "rhs"
        assert projected.other_source_value == "lhs"
        assert projected.multiplier_bit_width == width
        assert projected.product_bit_width == 32
    _expect_value_error(
        lambda: ValueProject.u32_divisor_magic_multiplier("lhs", "rhs", bit_width=16),
        "multiplier width must be 32 or 64",
    )
    _expect_value_error(
        lambda: replace(ValueProject.exact_i64("rhs"), multiplier_bit_width=64),
        "projection must not set multiplier width",
    )
    _expect_value_error(
        lambda: ValueProject.u32_divisor_magic_multiplier(
            "lhs", "rhs", bit_width=64, target_bit_offset=1
        ),
        "64-bit reciprocal must not use target bit offset",
    )


def test_divisor_magic_requires_explicit_numerator() -> None:
    for project in (
        ValueProject.u32_divisor_magic_multiplier("lhs", "rhs"),
        ValueProject.u32_divisor_magic_multiplier_as_i32("lhs", "rhs"),
        ValueProject.u32_divisor_magic_shift("lhs", "rhs", product_bit_width=32),
    ):
        _expect_value_error(
            lambda project=project: replace(project, other_source_value=""),
            "projection requires a numerator",
        )
    _expect_value_error(
        lambda: replace(ValueProject.exact_i64("rhs"), other_source_value="lhs"),
        "projection does not consume a second value",
    )


def test_signed_divisor_magic_retains_one_divisor_reference() -> None:
    table = ContractFragment(
        name="test.signed-divisor-magic",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_divsi,
                descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                guards=(
                    Guard.value_i32_divisor_magic_kind(
                        "rhs", SignedDivisorMagicKind.MULTIPLY_ADD_SHIFT
                    ),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.temporary("multiplier")},
                        result_types={"dst": ValueRef.result("result")},
                        immediates={
                            "i32_value": ValueProject.i32_divisor_magic_multiplier(
                                "rhs"
                            )
                        },
                    ),
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.result("result")},
                        immediates={
                            "i32_value": ValueProject.i32_divisor_magic_shift("rhs")
                        },
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert compiled.guards[0].kind == GuardKind.VALUE_I32_DIVISOR_MAGIC_KIND
    assert compiled.guards[0].u64 == SignedDivisorMagicKind.MULTIPLY_ADD_SHIFT
    assert compiled.guards[0].other_value_ref_index == 0
    assert [copy.kind for copy in compiled.attr_copies] == [
        LowerAttrCopyKind.VALUE_I32_DIVISOR_MAGIC_MULTIPLIER,
        LowerAttrCopyKind.VALUE_I32_DIVISOR_MAGIC_SHIFT,
    ]
    assert {copy.value_ref_index for copy in compiled.attr_copies} == {0}
    assert all(copy.other_value_ref_index == 0 for copy in compiled.attr_copies)


def test_compile_lower_rule_set_compiles_exact_i64_i32_word() -> None:
    table = ContractFragment(
        name="test.value-i64-word-immediate",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_addi,
                descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                guards=(Guard.value_type("result", Scalar("i32")),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.result("result")},
                        immediates={
                            "i32_value": ValueProject.exact_i64_i32_word(
                                "lhs", word_index=1
                            ),
                        },
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.attr_copies) == 1
    attr_copy = compiled.attr_copies[0]
    assert attr_copy.kind == LowerAttrCopyKind.VALUE_EXACT_I64_I32_WORD
    assert attr_copy.source_element_index == 1
    value_ref = compiled.value_refs[attr_copy.value_ref_index]
    assert value_ref.index == 0


def test_exact_i64_i32_word_rejects_non_word_projection() -> None:
    _expect_value_error(
        lambda: ValueProject.exact_i64_i32_word("lhs", word_index=2),
        "word index must be zero or one",
    )
    _expect_value_error(
        lambda: replace(
            ValueProject.exact_i64_i32_word("lhs", word_index=0),
            target_bit_offset=1,
        ),
        "projection must not use target bit offset",
    )


def test_word_value_projections_require_signed_i32_immediate() -> None:
    unsigned_descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(
            Immediate(
                "i32_value",
                ImmediateKind.UNSIGNED,
                bit_width=32,
                unsigned_max=(2**32) - 1,
            ),
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=tuple(
            unsigned_descriptor
            if descriptor == TEST_LOW_CONST_I32_DESCRIPTOR
            else descriptor
            for descriptor in TEST_LOW_CORE_DESCRIPTOR_SET.descriptors
        ),
    )

    def compile_unsigned_immediate(projection: ValueProject) -> None:
        table = ContractFragment(
            name="test.value-i64-word-unsigned-immediate",
            descriptor_set=descriptor_set,
            cases=[
                DescriptorRule(
                    source_op=scalar_arithmetic.scalar_addi,
                    descriptor=unsigned_descriptor,
                    guards=(Guard.value_type("result", Scalar("i32")),),
                    emit=(
                        EmitDescriptorOp(
                            descriptor=unsigned_descriptor,
                            results={"dst": ValueRef.result("result")},
                            immediates={
                                "i32_value": projection,
                            },
                        ),
                    ),
                )
            ],
        )
        compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    for projection in (
        ValueProject.exact_i64_i32_word("lhs", word_index=0),
        ValueProject.u32_divisor_magic_multiplier_as_i32("lhs", "rhs"),
    ):
        _expect_value_error(
            lambda projection=projection: compile_unsigned_immediate(projection),
            "must be a signed 32-bit immediate",
        )


def test_signed_reciprocal_projection_rejects_bit_offset() -> None:
    _expect_value_error(
        lambda: replace(
            ValueProject.u32_divisor_magic_multiplier_as_i32("lhs", "rhs"),
            target_bit_offset=1,
        ),
        "signed reciprocal projection must not use target bit offset",
    )


def test_compile_lower_rule_set_compiles_f64_i32_word() -> None:
    table = ContractFragment(
        name="test.value-f64-word-immediate",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_addf,
                descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                guards=(Guard.value_type("result", Scalar("f32")),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.result("result")},
                        immediates={
                            "i32_value": ValueProject.float_as_f64_i32_word(
                                "lhs", word_index=1
                            ),
                        },
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.attr_copies) == 1
    attr_copy = compiled.attr_copies[0]
    assert attr_copy.kind == LowerAttrCopyKind.VALUE_FLOAT_AS_F64_I32_WORD
    assert attr_copy.source_element_index == 1
    value_ref = compiled.value_refs[attr_copy.value_ref_index]
    assert value_ref.index == 0


def test_compile_lower_rule_set_compiles_f64_i64() -> None:
    signed_i64_descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(
            Immediate(
                "i64_value",
                ImmediateKind.SIGNED,
                bit_width=64,
                signed_min=-(2**63),
                unsigned_max=(2**63) - 1,
            ),
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=tuple(
            signed_i64_descriptor
            if descriptor == TEST_LOW_CONST_I32_DESCRIPTOR
            else descriptor
            for descriptor in TEST_LOW_CORE_DESCRIPTOR_SET.descriptors
        ),
    )
    table = ContractFragment(
        name="test.value-f64-i64-immediate",
        descriptor_set=descriptor_set,
        cases=[
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_addf,
                descriptor=signed_i64_descriptor,
                guards=(Guard.value_type("result", Scalar("f32")),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=signed_i64_descriptor,
                        results={"dst": ValueRef.result("result")},
                        immediates={
                            "i64_value": ValueProject.float_as_f64_i64("lhs"),
                        },
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.attr_copies) == 1
    attr_copy = compiled.attr_copies[0]
    assert attr_copy.kind == LowerAttrCopyKind.VALUE_FLOAT_AS_F64_I64
    value_ref = compiled.value_refs[attr_copy.value_ref_index]
    assert value_ref.index == 0

    _expect_value_error(
        lambda: ValueProject.float_as_f64_i64("lhs").validate(
            scalar_arithmetic.scalar_addf,
            TEST_LOW_CONST_I32_DESCRIPTOR,
            "i32_value",
        ),
        "must be a signed 64-bit immediate",
    )


def test_signed_float_projections_reject_bit_offset() -> None:
    for projection in (
        ValueProject.float_as_f32_i32("lhs"),
        ValueProject.float_as_f64_i64("lhs"),
    ):
        _expect_value_error(
            lambda projection=projection: replace(
                projection,
                target_bit_offset=1,
            ),
            "projection must not use target bit offset",
        )


def test_compile_lower_rule_set_compiles_f32_i32() -> None:
    table = ContractFragment(
        name="test.value-f32-i32-immediate",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_addf,
                descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                guards=(Guard.value_type("result", Scalar("f32")),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.result("result")},
                        immediates={
                            "i32_value": ValueProject.float_as_f32_i32("lhs"),
                        },
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert len(compiled.attr_copies) == 1
    attr_copy = compiled.attr_copies[0]
    assert attr_copy.kind == LowerAttrCopyKind.VALUE_FLOAT_AS_F32_I32
    value_ref = compiled.value_refs[attr_copy.value_ref_index]
    assert value_ref.index == 0


def test_power_of_two_guard_rejects_invalid_addends() -> None:
    for addend in (-(2**63) - 1, 2**63):
        _expect_value_error(
            lambda addend=addend: Guard.value_exact_power_of_two_i64(
                "lhs", addend=addend
            ),
            "addend must fit in i64",
        )
    _expect_value_error(
        lambda: replace(Guard.value_exact_i64("lhs"), addend=1),
        "guard cannot carry an addend",
    )


def test_compile_lower_rule_set_compiles_power_of_two_log2_immediate() -> None:
    table = ContractFragment(
        name="test.power-of-two-log2",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_addi,
                descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                guards=(
                    Guard.value_exact_power_of_two_i64("lhs"),
                    Guard.value_exact_power_of_two_i64("lhs", addend=-1),
                    Guard.value_type("result", Scalar("i32")),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.result("result")},
                        immediates={
                            "i32_value": ValueProject.exact_i64_log2("lhs"),
                        },
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    assert compiled.guards[0].kind == GuardKind.VALUE_EXACT_POWER_OF_TWO_I64
    assert compiled.guards[0].value_ref_index == 0
    assert compiled.guards[0].addend == 0
    assert compiled.guards[1].addend == -1
    assert len(compiled.attr_copies) == 1
    assert compiled.attr_copies[0].kind == LowerAttrCopyKind.VALUE_EXACT_I64_LOG2
    value_ref = compiled.value_refs[compiled.attr_copies[0].value_ref_index]
    assert value_ref.index == 0


def test_compile_lower_rule_set_compiles_float_power_of_two_exponents() -> None:
    table = ContractFragment(
        name="test.float-power-of-two-exponents",
        descriptor_set=TEST_LOW_CORE_DESCRIPTOR_SET,
        cases=[
            DescriptorRule(
                source_op=scalar_arithmetic.scalar_mulf,
                descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                guards=(
                    Guard.value_exact_power_of_two_float("lhs", -149, -1),
                    Guard.value_type("result", Scalar("f32")),
                ),
                emit=(
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.temporary("exponent")},
                        result_types={"dst": DescriptorResultType()},
                        immediates={
                            "i32_value": ValueProject.float_power_of_two_exponent(
                                "lhs"
                            ),
                        },
                    ),
                    EmitDescriptorOp(
                        descriptor=TEST_LOW_CONST_I32_DESCRIPTOR,
                        results={"dst": ValueRef.result("result")},
                        immediates={
                            "i32_value": (
                                ValueProject.float_power_of_two_negated_exponent(
                                    "lhs", target_bit_offset=2
                                )
                            ),
                        },
                    ),
                ),
            )
        ],
    )

    compiled = compile_lower_rule_set(table, dialect_ops={"scalar": ALL_SCALAR_OPS})

    guard = compiled.guards[0]
    assert guard.kind == GuardKind.VALUE_EXACT_POWER_OF_TWO_FLOAT
    assert (guard.minimum_i64, guard.maximum_i64) == (-149, -1)
    assert tuple(attr_copy.kind for attr_copy in compiled.attr_copies) == (
        LowerAttrCopyKind.VALUE_FLOAT_POWER_OF_TWO_EXPONENT,
        LowerAttrCopyKind.VALUE_FLOAT_POWER_OF_TWO_NEGATED_EXPONENT,
    )
    assert compiled.attr_copies[1].target_bit_offset == 2
