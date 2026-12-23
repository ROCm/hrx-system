# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from typing import cast

import pytest

from loom.gen.support.string_pool import CStringPool
from loom.gen.target.low import compiler, views
from loom.gen.target.low.low_descriptors import (
    DescriptorAllowlist,
    compile_descriptor_set_family,
    descriptor_set_family_string_values,
    generate_descriptor_set,
    generate_descriptor_set_family,
)
from loom.ir import ScalarTypeKind
from loom.target.low_descriptors import (
    LOW_DESCRIPTOR_ENCODING_ID_NONE,
    AsmForm,
    AsmImmediate,
    AsmOperandSegment,
    AsmOperandSegmentDelimiter,
    AsmResultValueType,
    Constraint,
    ConstraintKind,
    Descriptor,
    DescriptorAsmSurface,
    DescriptorCategory,
    DescriptorFlag,
    Effect,
    EffectKind,
    EncodingFieldValue,
    EnumDomain,
    EnumValue,
    EventSeparation,
    Hazard,
    HazardKind,
    Immediate,
    ImmediateEncodingSlice,
    ImmediateFlag,
    ImmediateKind,
    InstructionClass,
    IssueUse,
    IssueUseKind,
    MemorySpace,
    ModelQuality,
    NativeAsmValue,
    NativeAsmValueKind,
    OperandAddressMapKind,
    OperandFlag,
    OperandForm,
    OperandFormMatch,
    OperandFormMatchKind,
    OperandRole,
    OperandSourceBinding,
    OwnershipEffect,
    PhysicalRegister,
    PhysicalRegisterView,
    RegClassAlt,
    RegClassAltFlag,
    RegClassFlag,
    RegisterPackingResource,
    RegisterPackingResourceFlag,
    RegisterPackingResourceMember,
    ScheduleModel,
    StorageLease,
    StorageLeaseAttachment,
    StorageLeaseFlag,
    StorageLeaseKind,
    StorageLeaseReleaseScope,
    descriptor_stable_id,
    operand_source_binding,
)
from loom.target.test.descriptors import (
    TEST_LOW_ADD_I32_DESCRIPTOR,
    TEST_LOW_ADD_PHYS_DESCRIPTOR,
    TEST_LOW_BARRIER_DESCRIPTOR,
    TEST_LOW_COND_BR_I32_DESCRIPTOR,
    TEST_LOW_CONST_I32_DESCRIPTOR,
    TEST_LOW_CORE_DESCRIPTOR_SET,
    TEST_LOW_EXPLICIT_STATE_ADD_SCHEDULE_STATE_DESCRIPTOR,
    TEST_LOW_MUL_I32_DESCRIPTOR,
    TEST_LOW_NATIVE_COND_BR_I32_DESCRIPTOR,
    TEST_LOW_REMATERIALIZE_I32_DESCRIPTOR,
    TEST_LOW_REMATERIALIZE_TIED_EXPLICIT32_DESCRIPTOR,
    TEST_LOW_STATE_ADD_I32_DESCRIPTOR,
    TEST_LOW_STATE_ADD_I32_RHS_ZERO_DESCRIPTOR,
    TEST_LOW_STATE_ADD_SCHEDULE_STATE_DESCRIPTOR,
    TEST_LOW_TIED_PAIR_DESCRIPTOR,
    TEST_LOW_WRITE_HIGH16_I32_DESCRIPTOR,
    TEST_LOW_WRITE_LOW16_I32_DESCRIPTOR,
)


def _assert_emitted_string_reference(
    source: str,
    string_pool: CStringPool,
    field_name: str,
    label: str,
) -> None:
    assert f".{field_name} = {string_pool.ref(label)}," in source


def _emitted_initializer(source: str, declaration: str) -> str:
    start = source.index(declaration)
    return source[start : source.index("\n};", start)]


def _emitted_table_symbol(source: str, field_name: str) -> str:
    match = re.search(rf"\.{re.escape(field_name)} = ([A-Za-z0-9_]+),", source)
    assert match is not None
    return match.group(1)


def _explicit_physical_descriptor_set():
    physical_registers = (
        PhysicalRegister("test.r0", (0, 1)),
        PhysicalRegister("test.r1", (2, 3)),
        PhysicalRegister("test.r2", (4, 5)),
        PhysicalRegister("test.pair", (0, 1, 4, 5)),
    )
    register_classes = tuple(
        replace(
            register_class,
            flags=(
                RegClassFlag.PHYSICAL,
                RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
            ),
            allocatable_count=0,
            fixed_location_base=0,
            fixed_location_count=0,
            physical_registers=("test.r2", "test.r0"),
        )
        if register_class.name == "test.phys"
        else register_class
        for register_class in TEST_LOW_CORE_DESCRIPTOR_SET.reg_classes
        if register_class.name == "test.phys" or RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS not in register_class.flags
    )
    return replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        physical_registers=physical_registers,
        physical_register_views=(PhysicalRegisterView("test.pair", "test.phys", ("test.r2", "test.r0")),),
        register_packing_resources=(),
        reg_classes=register_classes,
        reserved_reg_class_ids=tuple(sorted(set(TEST_LOW_CORE_DESCRIPTOR_SET.reg_class_ids.values()) - {row.class_id for row in register_classes})),
        descriptors=(TEST_LOW_ADD_PHYS_DESCRIPTOR,),
    )


def _compiled_slice(
    rows: Sequence[object],
    start: int,
    count: int,
) -> tuple[object, ...]:
    return tuple(rows[start : start + count])


def test_descriptor_category_validates_stable_key_spelling() -> None:
    category = DescriptorCategory("memory.atomic", doc="Atomic memory.")

    assert category.key == "memory.atomic"
    assert category.doc == "Atomic memory."

    with pytest.raises(
        ValueError,
        match=(
            r"descriptor category key 'Memory/Atomic' must contain only "
            r"lowercase letters, digits, '.', '_', or '-'"
        ),
    ):
        DescriptorCategory("Memory/Atomic")


def test_descriptor_set_validates_category_membership() -> None:
    category = DescriptorCategory("control")
    descriptor = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET.descriptors[0],
        category=category,
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        categories=(category,),
        descriptors=(descriptor,),
    )

    assert descriptor_set.categories == (category,)
    assert descriptor_set.descriptors[0].category == category


def test_descriptor_set_rejects_duplicate_inline_schedule_model_key() -> None:
    duplicate_model = ScheduleModel(
        key=TEST_LOW_CORE_DESCRIPTOR_SET.inline_schedule_model_key,
        resources=TEST_LOW_CORE_DESCRIPTOR_SET.resources,
        schedule_classes=TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes,
        timing_events=TEST_LOW_CORE_DESCRIPTOR_SET.timing_events,
        event_separations=TEST_LOW_CORE_DESCRIPTOR_SET.event_separations,
    )

    with pytest.raises(
        ValueError,
        match="duplicates or collides with another catalog key",
    ):
        replace(TEST_LOW_CORE_DESCRIPTOR_SET, schedule_models=(duplicate_model,))


def test_descriptor_set_rejects_unknown_default_category() -> None:
    with pytest.raises(
        ValueError,
        match=(
            r"DescriptorSet 'test.low.core': default_category 'memory' "
            r"is not declared in categories"
        ),
    ):
        replace(
            TEST_LOW_CORE_DESCRIPTOR_SET,
            categories=(DescriptorCategory("control"),),
            default_category=DescriptorCategory("memory"),
        )


def test_descriptor_set_rejects_unknown_descriptor_category() -> None:
    descriptor = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET.descriptors[0],
        category=DescriptorCategory("memory"),
    )

    with pytest.raises(
        ValueError,
        match=(
            rf"DescriptorSet 'test.low.core': descriptor '{descriptor.key}' "
            r"category 'memory' is not declared in categories"
        ),
    ):
        replace(
            TEST_LOW_CORE_DESCRIPTOR_SET,
            categories=(DescriptorCategory("control"),),
            descriptors=(descriptor,),
        )


def test_descriptor_set_requires_canonical_supported_target_contracts() -> None:
    with pytest.raises(
        ValueError,
        match=(
            r"DescriptorSet 'test.low.core': supported target contract keys "
            r"must be sorted and unique"
        ),
    ):
        replace(
            TEST_LOW_CORE_DESCRIPTOR_SET,
            supported_target_contract_keys=(
                "test.low.exact_b",
                "test.low.exact_a",
            ),
        )


def test_descriptor_set_rejects_explicit_self_target_contract() -> None:
    with pytest.raises(
        ValueError,
        match=(
            r"DescriptorSet 'test.low.core': support for its own target "
            r"contract is implicit"
        ),
    ):
        replace(
            TEST_LOW_CORE_DESCRIPTOR_SET,
            supported_target_contract_keys=("test.low.core",),
        )


def test_descriptor_set_emits_supported_target_contract_identities() -> None:
    target_contract_keys = (
        "test.low.exact_a",
        "test.low.exact_b",
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        supported_target_contract_keys=target_contract_keys,
    )

    generated = generate_descriptor_set(descriptor_set)

    assert ("static const uint64_t kTestLowCoreSupportedTargetContractStableIds[]") in generated.source
    for key in target_contract_keys:
        assert f"UINT64_C(0x{descriptor_stable_id(key):x})" in generated.source
    assert (".supported_target_contract_stable_ids = kTestLowCoreSupportedTargetContractStableIds") in generated.source
    assert (".supported_target_contract_count = IREE_ARRAYSIZE(kTestLowCoreSupportedTargetContractStableIds)") in generated.source


def test_descriptor_set_requires_canonical_asm_for_authorable_surface() -> None:
    descriptor = replace(TEST_LOW_ADD_I32_DESCRIPTOR, asm_forms=())
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
        requires_explicit_asm_surface=True,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' descriptor 'test.add.i32' is authorable asm but does not declare exactly one canonical asm form; found 0"),
    ):
        generate_descriptor_set(descriptor_set)


def test_descriptor_set_rejects_authorable_surface_reason() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_surface_reason="temporary note that should not be in authorable policy",
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
        requires_explicit_asm_surface=True,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' descriptor 'test.add.i32' is authorable asm but has an asm surface reason"),
    ):
        generate_descriptor_set(descriptor_set)


def test_descriptor_set_rejects_authorable_pseudo_surface() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        encoding_id=LOW_DESCRIPTOR_ENCODING_ID_NONE,
        flags=(DescriptorFlag.PSEUDO,),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
        requires_explicit_asm_surface=True,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' descriptor 'test.add.i32' is pseudo but classified as authorable asm"),
    ):
        generate_descriptor_set(descriptor_set)


def test_descriptor_set_requires_reason_for_non_authorable_surface() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(),
        asm_surface=DescriptorAsmSurface.STRUCTURAL,
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
        requires_explicit_asm_surface=True,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' descriptor 'test.add.i32' is structural asm but does not explain the non-authorable surface"),
    ):
        generate_descriptor_set(descriptor_set)


def test_descriptor_set_rejects_non_authorable_surface_with_asm_forms() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_surface=DescriptorAsmSurface.STRUCTURAL,
        asm_surface_reason="represented by structural low asm syntax",
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
        requires_explicit_asm_surface=True,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' descriptor 'test.add.i32' is structural asm but still declares 1 asm form(s)"),
    ):
        generate_descriptor_set(descriptor_set)


def test_descriptor_set_rejects_non_generated_only_pseudo_surface() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(),
        asm_surface=DescriptorAsmSurface.STRUCTURAL,
        asm_surface_reason="represented by structural low asm syntax",
        encoding_id=LOW_DESCRIPTOR_ENCODING_ID_NONE,
        flags=(DescriptorFlag.PSEUDO,),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
        requires_explicit_asm_surface=True,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' descriptor 'test.add.i32' is pseudo but not classified as generated-only asm"),
    ):
        generate_descriptor_set(descriptor_set)


def test_descriptor_set_accepts_explained_generated_only_pseudo_surface() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(),
        asm_surface=DescriptorAsmSurface.GENERATED_ONLY,
        asm_surface_reason="lowering synthesizes this pseudo before packet selection",
        encoding_id=LOW_DESCRIPTOR_ENCODING_ID_NONE,
        flags=(DescriptorFlag.PSEUDO,),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
        requires_explicit_asm_surface=True,
    )

    generated = generate_descriptor_set(descriptor_set)

    assert ".canonical_asm_form_ordinal = LOOM_LOW_ASM_FORM_ORDINAL_NONE" in generated.source


def test_allowlist_closes_over_referenced_descriptor_tables() -> None:
    allowlist = DescriptorAllowlist(keys=("test.add.i32",))
    compiled = compiler.compile_descriptor_set(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        allowlist,
    )
    generated = generate_descriptor_set(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        allowlist,
    )

    assert [descriptor.key for descriptor in compiled.descriptors] == ["test.add.i32"]
    assert "test.i32" in compiled.reg_class_ids
    assert [schedule.name for schedule in compiled.schedule_classes] == ["test.scalar.alu"]
    assert [resource.name for resource in compiled.resources] == ["test.scalar"]
    emitted_references = (
        ("key_string_ref", "descriptor_test.add.i32"),
        ("name_string_ref", "reg_test.i32"),
        ("name_string_ref", "resource_test.scalar"),
    )
    for field_name, label in emitted_references:
        _assert_emitted_string_reference(generated.source, compiled.string_pool, field_name, label)
    schedule_class_names = _emitted_initializer(
        generated.source,
        "static const loom_string_ref_t kTestLowCoreScheduleClassNames[] = {",
    )
    assert f"  {compiled.string_pool.ref('schedule_test.scalar.alu')}," in schedule_class_names


def test_compiler_descriptor_rows_span_source_tables() -> None:
    compiled = compiler.compile_descriptor_set(TEST_LOW_CORE_DESCRIPTOR_SET)

    assert len(compiled.descriptor_rows) == len(compiled.descriptors)
    rows_by_key = {
        descriptor.key: row
        for descriptor, row in zip(
            compiled.descriptors,
            compiled.descriptor_rows,
            strict=True,
        )
    }
    assert rows_by_key["test.add.i32"]["minimum_packet_operand_count"] == 2
    for descriptor, row in zip(
        compiled.descriptors,
        compiled.descriptor_rows,
        strict=True,
    ):
        operand_indices = _compiled_slice(compiled.operand_indices, row["operand_start"], row["operand_count"])
        assert tuple(compiled.operands[index] for index in operand_indices) == descriptor.operands
        assert (
            _compiled_slice(
                compiled.immediates,
                row["immediate_start"],
                row["immediate_count"],
            )
            == descriptor.immediates
        )
        assert (
            _compiled_slice(
                compiled.effects,
                row["effect_start"],
                row["effect_count"],
            )
            == descriptor.effects
        )
        assert (
            _compiled_slice(
                compiled.constraints,
                row["constraint_start"],
                row["constraint_count"],
            )
            == descriptor.constraints
        )
        assert (
            _compiled_slice(
                compiled.storage_leases,
                row["storage_lease_start"],
                row["storage_lease_count"],
            )
            == descriptor.storage_leases
        )
        assert (
            _compiled_slice(
                compiled.feature_mask_words,
                row["feature_mask_word_start"],
                row["feature_mask_word_count"],
            )
            == descriptor.feature_mask_words
        )
        assert (
            _compiled_slice(
                compiled.encoding_field_values,
                row["encoding_field_value_start"],
                row["encoding_field_value_count"],
            )
            == descriptor.encoding_field_values
        )


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        ((), "must start at issue"),
        (
            (
                StorageLeaseFlag.STARTS_AT_ISSUE,
                StorageLeaseFlag.RELEASE_BEFORE_BOUNDARY,
                StorageLeaseFlag.MAY_CARRY_ACROSS_BOUNDARY,
            ),
            "cannot both release before and carry across a boundary",
        ),
    ],
)
def test_compiler_rejects_invalid_storage_lease_flags(flags: tuple[StorageLeaseFlag, ...], message: str) -> None:
    lease = StorageLease(
        kind=StorageLeaseKind.RESULT_WRITE,
        attachment=StorageLeaseAttachment.RESULT,
        attachment_index=0,
        unit_offset=0,
        unit_count=1,
        release_scope=StorageLeaseReleaseScope.PROGRESS_CLASS,
        release_class_id=1,
        release_class_name="test.progress",
        release_action_id=1,
        release_action_name="test.release",
        release_reason_id=1,
        release_reason_name="test.result_reuse",
        flags=flags,
    )
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        storage_leases=(lease,),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape(f"descriptor 'test.add.i32' storage lease 0 {message}"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_sparse_register_alias_set_ids() -> None:
    register_classes = tuple(
        replace(register_class, alias_set_id=register_class.alias_set_id + 1) if register_class.alias_set_id != 0 else register_class for register_class in TEST_LOW_CORE_DESCRIPTOR_SET.reg_classes
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        reg_classes=register_classes,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' alias-set IDs must be dense from 1; found [2, 3]"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_register_alias_set_location_kind_mismatch() -> None:
    register_classes = tuple(
        replace(
            register_class,
            flags=(RegClassFlag.VIRTUAL_ONLY,),
            allocatable_count=0,
        )
        if register_class.name == "test.alias64"
        else register_class
        for register_class in TEST_LOW_CORE_DESCRIPTOR_SET.reg_classes
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        reg_classes=register_classes,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' alias set 1 mixes physical and virtual location classes 'test.alias32' and 'test.alias64'"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_register_alias_set_target_bank_mismatch() -> None:
    register_classes = tuple(replace(register_class, target_bank_id=1) if register_class.name == "test.alias64" else register_class for register_class in TEST_LOW_CORE_DESCRIPTOR_SET.reg_classes)
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        reg_classes=register_classes,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' alias set 1 classes 'test.alias32' and 'test.alias64' use different target banks"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_register_alias_set_capacity_mismatch() -> None:
    register_classes = tuple(replace(register_class, allocatable_count=2) if register_class.name == "test.alias64" else register_class for register_class in TEST_LOW_CORE_DESCRIPTOR_SET.reg_classes)
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        reg_classes=register_classes,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' alias set 1 classes 'test.alias32' and 'test.alias64' have different allocatable counts"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_virtual_register_fixed_locations() -> None:
    register_classes = tuple(replace(register_class, fixed_location_count=1) if register_class.name == "test.i32" else register_class for register_class in TEST_LOW_CORE_DESCRIPTOR_SET.reg_classes)
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        reg_classes=register_classes,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' register class 'test.i32' has fixed physical locations but is virtual-only"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_register_fixed_location_overlap() -> None:
    register_classes = tuple(replace(register_class, fixed_location_base=31) if register_class.name == "test.phys" else register_class for register_class in TEST_LOW_CORE_DESCRIPTOR_SET.reg_classes)
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        reg_classes=register_classes,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' register class 'test.phys' fixed-location range overlaps its allocatable locations"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_register_alias_set_fixed_location_mismatch() -> None:
    register_classes = tuple(
        replace(register_class, fixed_location_base=1, fixed_location_count=1) if register_class.name == "test.alias64" else register_class
        for register_class in TEST_LOW_CORE_DESCRIPTOR_SET.reg_classes
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        reg_classes=register_classes,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' alias set 1 classes 'test.alias32' and 'test.alias64' have different fixed-location ranges"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_emits_explicit_physical_register_candidates() -> None:
    descriptor_set = _explicit_physical_descriptor_set()

    compiled = compiler.compile_descriptor_set(descriptor_set)
    generated = generate_descriptor_set(descriptor_set)

    physical_class_index = compiled.reg_class_ids["test.phys"]
    candidate_start = compiled.physical_register_candidate_starts[physical_class_index]
    candidate_count = len(compiled.reg_classes[physical_class_index].physical_registers)
    assert compiled.physical_register_candidate_ids[candidate_start : candidate_start + candidate_count] == [2, 0]
    lookup = compiled.physical_register_candidate_lookups[physical_class_index]
    assert lookup.register_base == 0
    assert lookup.register_count == 3
    assert compiled.physical_register_candidate_ordinals[lookup.ordinal_start : lookup.ordinal_start + lookup.register_count] == [1, 0xFFFF, 0]
    assert compiled.physical_register_atomic_units == [
        0,
        1,
        2,
        3,
        4,
        5,
        0,
        1,
        4,
        5,
    ]
    assert ".allocatable_count = 2," in generated.source
    physical_class_source = generated.source.split(f".name_string_ref = {compiled.string_pool.ref('reg_test.phys')},", 1)[1].split("\n  }", 1)[0]
    # The pair occupies four atoms but is not a candidate of this class.
    assert ".atomic_unit_count = 2," in physical_class_source
    assert "kTestLowCorePhysicalRegisterCandidates" in generated.source
    assert "kTestLowCorePhysicalRegisterAtomicUnits" in generated.source


def test_compiler_derives_shared_explicit_register_pressure_sets() -> None:
    distinct = compiler.compile_descriptor_set(TEST_LOW_CORE_DESCRIPTOR_SET)
    explicit_id = distinct.reg_class_ids["test.explicit32"]
    spillable_id = distinct.reg_class_ids["test.spillable.explicit32"]
    alias_id = distinct.reg_class_ids["test.alias32"]
    assert distinct.reg_class_pressure_set_ids[explicit_id] == 0
    assert distinct.reg_class_pressure_set_ids[spillable_id] == 0
    assert distinct.reg_class_pressure_set_ids[alias_id] == distinct.reg_classes[alias_id].alias_set_id

    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        physical_register_views=(
            *TEST_LOW_CORE_DESCRIPTOR_SET.physical_register_views,
            PhysicalRegisterView(
                "test.l0",
                "test.spillable.explicit32",
                ("test.r0", "test.r2"),
            ),
            PhysicalRegisterView(
                "test.l1",
                "test.spillable.explicit32",
                ("test.r1", "test.r3"),
            ),
        ),
    )
    compiled = compiler.compile_descriptor_set(descriptor_set)
    fixed_id = compiled.reg_class_ids["test.fixed.r0"]
    spillable_fixed_id = compiled.reg_class_ids["test.spillable.fixed.r0"]

    pressure_set_id = compiled.reg_class_pressure_set_ids[explicit_id]
    assert pressure_set_id != 0
    assert compiled.reg_class_pressure_set_ids[spillable_id] == pressure_set_id
    # Equal singleton domains share pressure independently of spillability,
    # but do not merge with the larger domain that contains their register.
    fixed_pressure_set_id = compiled.reg_class_pressure_set_ids[fixed_id]
    assert fixed_pressure_set_id != 0
    assert fixed_pressure_set_id != pressure_set_id
    assert compiled.reg_class_pressure_set_ids[spillable_fixed_id] == fixed_pressure_set_id

    generated = generate_descriptor_set(descriptor_set)
    assert f".pressure_set_id = {pressure_set_id}," in generated.source


def test_compiler_derives_ordered_physical_register_views() -> None:
    compiled = compiler.compile_descriptor_set(TEST_LOW_CORE_DESCRIPTOR_SET)
    register_ids = {physical_register.name: index for index, physical_register in enumerate(compiled.physical_registers)}
    explicit_class_id = compiled.reg_class_ids["test.explicit32"]

    l0_view = next(view for view in compiled.physical_register_views if view.physical_register_id == register_ids["test.l0"] and view.reg_class_id == explicit_class_id)
    l0_ordinals = compiled.physical_register_view_unit_candidate_ordinals[l0_view.unit_candidate_ordinal_start : l0_view.unit_candidate_ordinal_start + l0_view.unit_count]

    assert l0_ordinals == [0, 2]
    assert compiled.physical_registers[0].atomic_units == (1,)
    assert compiled.physical_registers[1].atomic_units == (0,)


def test_compiler_emits_register_packing_resources() -> None:
    compiled = compiler.compile_descriptor_set(TEST_LOW_CORE_DESCRIPTOR_SET)

    assert len(compiled.register_packing_resources) == 1
    resource = compiled.register_packing_resources[0]
    assert resource.source.name == "test.pair_slots"
    assert resource.source.capacity_register_class == "test.packed.narrow"
    assert resource.capacity == 2
    assert resource.member_start == 0
    assert resource.member_count == 2
    assert resource.capacity_member_index == 0
    assert resource.flags == (
        RegisterPackingResourceFlag.UNSPILLABLE,
        RegisterPackingResourceFlag.HAS_AGGREGATE_MEMBER,
    )
    assert [compiled.reg_classes[member.reg_class_id].name for member in compiled.register_packing_resource_members] == ["test.packed.narrow", "test.packed.wide"]
    assert [(member.register_unit_count, member.resource_unit_count) for member in compiled.register_packing_resource_members] == [(1, 1), (2, 1)]

    generated = generate_descriptor_set(TEST_LOW_CORE_DESCRIPTOR_SET)
    assert "kTestLowCoreRegisterPackingResources" in generated.source
    assert "kTestLowCoreRegisterPackingResourceMembers" in generated.source
    assert ".register_packing_resource_count = IREE_ARRAYSIZE(" in generated.source


@pytest.mark.parametrize("capacity_register_class", ["test.packed.narrow", "test.packed.wide"])
@pytest.mark.parametrize("reverse_members", [False, True])
def test_compiler_indexes_packing_capacity_members(capacity_register_class: str, reverse_members: bool) -> None:
    source = TEST_LOW_CORE_DESCRIPTOR_SET
    resource = source.register_packing_resources[0]
    members = tuple(reversed(resource.members)) if reverse_members else resource.members
    resources = tuple(replace(resource, name=f"test.pair_slots_{index}", capacity_register_class=capacity_register_class, members=members) for index in range(2))
    source = replace(source, register_packing_resources=resources)
    compiled = compiler.compile_descriptor_set(source)
    member_offset = [member.register_class for member in members].index(capacity_register_class)
    for index, resource in enumerate(compiled.register_packing_resources):
        assert resource.capacity_member_index == index * len(members) + member_offset
        capacity_member = compiled.register_packing_resource_members[resource.capacity_member_index]
        assert compiled.reg_classes[capacity_member.reg_class_id].name == capacity_register_class

    generated = generate_descriptor_set(source)
    for resource in compiled.register_packing_resources:
        assert f".capacity_member_index = {resource.capacity_member_index}," in generated.source


@pytest.mark.parametrize("spillable_members", [(), ("test.packed.narrow",), ("test.packed.wide",), ("test.packed.narrow", "test.packed.wide")])
@pytest.mark.parametrize("member_names", [("test.packed.narrow",), ("test.packed.wide",), ("test.packed.narrow", "test.packed.wide")])
def test_compiler_derives_register_packing_flags(spillable_members: tuple[str, ...], member_names: tuple[str, ...]) -> None:
    source = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(TEST_LOW_ADD_I32_DESCRIPTOR,))
    resource = source.register_packing_resources[0]
    resource = replace(
        resource,
        capacity_register_class=member_names[0],
        members=tuple(member for member in resource.members if member.register_class in member_names),
    )

    # Scheduling protects both a fixed member and one with deferred spills.
    def member_flags(bank):
        if bank.name in spillable_members:
            return tuple(flag for flag in bank.flags if flag != RegClassFlag.UNSPILLABLE)
        if bank.name == "test.packed.wide":
            return tuple(RegClassFlag.DEFERRED_SPILL if flag == RegClassFlag.UNSPILLABLE else flag for flag in bank.flags)
        return bank.flags

    source = replace(
        source,
        reg_classes=tuple(replace(bank, flags=member_flags(bank)) for bank in source.reg_classes),
        register_packing_resources=(resource,),
    )
    compiled = compiler.compile_descriptor_set(source)
    flags = compiled.register_packing_resources[0].flags
    assert (RegisterPackingResourceFlag.UNSPILLABLE in flags) == set(member_names).isdisjoint(spillable_members)
    assert (RegisterPackingResourceFlag.HAS_AGGREGATE_MEMBER in flags) == ("test.packed.wide" in member_names)
    generated = generate_descriptor_set(source)
    resource_source = generated.source.split(f".name_string_ref = {compiled.string_pool.ref('register_packing_resource_test.pair_slots')},", 1)[1].split("\n  }", 1)[0]
    expected_flags = " | ".join(flag.value for flag in flags) or "0"
    assert f".flags = {expected_flags}," in resource_source


def test_compiler_rejects_invalid_register_packing_resources() -> None:
    resource = TEST_LOW_CORE_DESCRIPTOR_SET.register_packing_resources[0]
    invalid_resources = (
        (
            replace(resource, capacity_register_class="test.missing"),
            "capacity class 'test.missing' is unknown",
        ),
        (
            replace(
                resource,
                capacity_register_class="test.packed.wide",
                members=(resource.members[0],),
            ),
            "capacity class 'test.packed.wide' is not a member",
        ),
        (
            replace(
                resource,
                capacity_register_class="test.packed.wide",
                members=(replace(resource.members[1], register_unit_count=3),),
            ),
            "capacity class 'test.packed.wide' has 4 units, which is not divisible by its 3-unit contribution group",
        ),
        (
            RegisterPackingResource(
                name=resource.name,
                capacity_register_class="test.i32",
                members=(RegisterPackingResourceMember("test.i32"),),
            ),
            "member 'test.i32' references a non-physical register class",
        ),
    )
    for invalid_resource, message in invalid_resources:
        with pytest.raises(ValueError, match=re.escape(message)):
            compiler.compile_descriptor_set(
                replace(
                    TEST_LOW_CORE_DESCRIPTOR_SET,
                    register_packing_resources=(invalid_resource,),
                )
            )


def test_compiler_rejects_unknown_explicit_physical_register() -> None:
    descriptor_set = _explicit_physical_descriptor_set()
    register_classes = tuple(replace(register_class, physical_registers=("test.missing",)) if register_class.name == "test.phys" else register_class for register_class in descriptor_set.reg_classes)

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' register class 'test.phys' references unknown physical registers: test.missing"),
    ):
        compiler.compile_descriptor_set(replace(descriptor_set, reg_classes=register_classes))


def test_compiler_rejects_overlapping_candidates_in_one_class() -> None:
    descriptor_set = _explicit_physical_descriptor_set()
    overlapping_registers = (
        PhysicalRegister("test.r0", (0, 1)),
        PhysicalRegister("test.r1", (1, 2)),
    )
    register_classes = tuple(
        replace(
            register_class,
            physical_registers=("test.r0", "test.r1"),
        )
        if register_class.name == "test.phys"
        else register_class
        for register_class in descriptor_set.reg_classes
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' register class 'test.phys' candidates 'test.r0' and 'test.r1' overlap atomic storage unit 1"),
    ):
        compiler.compile_descriptor_set(
            replace(
                descriptor_set,
                physical_registers=overlapping_registers,
                reg_classes=register_classes,
            )
        )


def test_compiler_rejects_mixed_width_explicit_register_candidates() -> None:
    descriptor_set = _explicit_physical_descriptor_set()
    physical_registers = (
        PhysicalRegister("test.r0", (0,)),
        *descriptor_set.physical_registers[1:],
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' register class 'test.phys' explicit physical register candidates must occupy the same number of atomic storage units"),
    ):
        compiler.compile_descriptor_set(replace(descriptor_set, physical_registers=physical_registers))


def test_compiler_rejects_oversized_physical_register_width() -> None:
    descriptor_set = _explicit_physical_descriptor_set()
    physical_registers = (
        PhysicalRegister("test.r0", tuple(range(0x10000))),
        *descriptor_set.physical_registers[1:],
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' physical register 'test.r0' atomic storage unit count does not fit u16"),
    ):
        compiler.compile_descriptor_set(replace(descriptor_set, physical_registers=physical_registers))


def test_compiler_rejects_noncanonical_physical_register_units() -> None:
    descriptor_set = _explicit_physical_descriptor_set()
    physical_registers = (
        PhysicalRegister("test.r0", (1, 0)),
        *descriptor_set.physical_registers[1:],
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' physical register 'test.r0' atomic storage units must be sorted and unique"),
    ):
        compiler.compile_descriptor_set(replace(descriptor_set, physical_registers=physical_registers))


def test_compiler_rejects_duplicate_physical_register_view() -> None:
    descriptor_set = _explicit_physical_descriptor_set()
    duplicate_view = descriptor_set.physical_register_views[0]

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' physical register view 'test.pair' as 'test.phys' is duplicated"),
    ):
        compiler.compile_descriptor_set(
            replace(
                descriptor_set,
                physical_register_views=(duplicate_view, duplicate_view),
            )
        )


def test_compiler_rejects_physical_register_view_non_candidate_unit() -> None:
    descriptor_set = _explicit_physical_descriptor_set()
    view = replace(
        descriptor_set.physical_register_views[0],
        units=("test.r2", "test.r1"),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' physical register view 'test.pair' as 'test.phys' units are not candidates of the register class: test.r1"),
    ):
        compiler.compile_descriptor_set(replace(descriptor_set, physical_register_views=(view,)))


def test_compiler_rejects_inexact_physical_register_view_storage() -> None:
    descriptor_set = _explicit_physical_descriptor_set()
    physical_registers = (
        *descriptor_set.physical_registers[:-1],
        PhysicalRegister("test.pair", (0, 1, 2, 4, 5)),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' physical register view 'test.pair' as 'test.phys' units do not exactly cover aggregate atomic storage"),
    ):
        compiler.compile_descriptor_set(replace(descriptor_set, physical_registers=physical_registers))


def test_compiler_emits_ordered_multiunit_explicit_register_view() -> None:
    descriptor_set = _explicit_physical_descriptor_set()
    descriptor = replace(
        TEST_LOW_ADD_PHYS_DESCRIPTOR,
        operands=(
            replace(TEST_LOW_ADD_PHYS_DESCRIPTOR.operands[0], unit_count=2),
            *TEST_LOW_ADD_PHYS_DESCRIPTOR.operands[1:],
        ),
    )

    compiled = compiler.compile_descriptor_set(replace(descriptor_set, descriptors=(descriptor,)))
    generated = generate_descriptor_set(replace(descriptor_set, descriptors=(descriptor,)))

    assert len(compiled.physical_register_views) == 1
    view = compiled.physical_register_views[0]
    assert view.physical_register_id == 3
    assert view.reg_class_id == compiled.reg_class_ids["test.phys"]
    assert view.unit_count == 2
    assert compiled.physical_register_view_unit_candidate_ordinals == [0, 1]
    assert "kTestLowCorePhysicalRegisterViews" in generated.source
    assert "kTestLowCorePhysicalRegisterViewUnitCandidateOrdinals" in generated.source


def test_compiler_emits_contiguous_physical_candidate_range_class() -> None:
    descriptor_set = _explicit_physical_descriptor_set()
    register_classes = tuple(
        replace(
            register_class,
            flags=(
                *register_class.flags,
                RegClassFlag.CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES,
            ),
        )
        if register_class.name == "test.phys"
        else register_class
        for register_class in descriptor_set.reg_classes
    )
    descriptor_set = replace(
        descriptor_set,
        reg_classes=register_classes,
        physical_register_views=(),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)
    generated = generate_descriptor_set(descriptor_set)

    assert not compiled.physical_register_views
    assert "LOOM_LOW_REG_CLASS_FLAG_CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES" in generated.source


def test_compiler_rejects_view_for_contiguous_candidate_range_class() -> None:
    descriptor_set = _explicit_physical_descriptor_set()
    register_classes = tuple(
        replace(
            register_class,
            flags=(
                *register_class.flags,
                RegClassFlag.CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES,
            ),
        )
        if register_class.name == "test.phys"
        else register_class
        for register_class in descriptor_set.reg_classes
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' physical register view 'test.pair' as 'test.phys' references a register class whose multi-unit locations are contiguous candidate ranges"),
    ):
        compiler.compile_descriptor_set(replace(descriptor_set, reg_classes=register_classes))


@pytest.mark.parametrize("source_fence", [False, True])
def test_compiler_preserves_barrier_source_fence_policy(source_fence: bool) -> None:
    flags = (DescriptorFlag.SIDE_EFFECTING,)
    if source_fence:
        flags += (DescriptorFlag.BARRIER,)
    descriptor = replace(TEST_LOW_BARRIER_DESCRIPTOR, flags=flags)
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)

    assert (DescriptorFlag.BARRIER in compiled.descriptors[0].flags) == source_fence
    assert compiled.descriptors[0].effects == descriptor.effects


def test_compiler_rejects_barrier_flag_without_effect() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        flags=(*TEST_LOW_ADD_I32_DESCRIPTOR.flags, DescriptorFlag.BARRIER),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' has the barrier flag without a barrier effect"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def _allocation_move_descriptor() -> Descriptor:
    return replace(
        TEST_LOW_ADD_PHYS_DESCRIPTOR,
        key="test.move.phys",
        mnemonic="test.move.phys",
        semantic_tag="register.move.phys",
        operands=(
            replace(
                TEST_LOW_ADD_PHYS_DESCRIPTOR.operands[0],
                encoding_field_id=1,
            ),
            replace(
                TEST_LOW_ADD_PHYS_DESCRIPTOR.operands[1],
                field_name="src",
                encoding_field_id=2,
            ),
        ),
        asm_forms=(),
        flags=(
            DescriptorFlag.DEAD_REMOVABLE,
            DescriptorFlag.ALLOCATION_MOVE,
        ),
    )


def test_compiler_emits_allocation_move_descriptor_flag() -> None:
    descriptor = _allocation_move_descriptor()
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)
    generated = generate_descriptor_set(descriptor_set)

    assert DescriptorFlag.ALLOCATION_MOVE in compiled.descriptors[0].flags
    assert "LOOM_LOW_DESCRIPTOR_FLAG_ALLOCATION_MOVE" in generated.source


def test_compiler_emits_unique_identity_descriptor_flag() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        flags=(
            *TEST_LOW_ADD_I32_DESCRIPTOR.flags,
            DescriptorFlag.UNIQUE_IDENTITY,
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)
    generated = generate_descriptor_set(descriptor_set)

    assert DescriptorFlag.UNIQUE_IDENTITY in compiled.descriptors[0].flags
    assert "LOOM_LOW_DESCRIPTOR_FLAG_UNIQUE_IDENTITY" in generated.source


def test_compiler_rejects_multiunit_allocation_move() -> None:
    descriptor = _allocation_move_descriptor()
    descriptor = replace(
        descriptor,
        operands=(
            descriptor.operands[0],
            replace(descriptor.operands[1], unit_count=2),
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    with pytest.raises(
        ValueError,
        match="allocation move must copy exactly one allocation unit",
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_width_changing_allocation_move() -> None:
    descriptor = _allocation_move_descriptor()
    descriptor = replace(
        descriptor,
        operands=(
            descriptor.operands[0],
            replace(
                descriptor.operands[1],
                reg_alts=(RegClassAlt("test.i32"),),
            ),
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    with pytest.raises(
        ValueError,
        match="allocation move changes allocation-unit width from 32 to 512 bits",
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_derives_early_clobber_descriptor_flag() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        constraints=(Constraint(ConstraintKind.EARLY_CLOBBER, 0),),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)

    assert DescriptorFlag.EARLY_CLOBBER in compiled.descriptors[0].flags
    assert OperandFlag.EARLY_CLOBBER in compiled.descriptors[0].operands[0].flags


def test_compiler_derives_tied_operand_projection_flags() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        constraints=(Constraint(ConstraintKind.TIED, 0, 1),),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)

    assert OperandFlag.TIED in compiled.descriptors[0].operands[0].flags
    assert OperandFlag.TIED in compiled.descriptors[0].operands[1].flags
    assert OperandFlag.TIED not in compiled.descriptors[0].operands[2].flags
    assert DescriptorFlag.TIED_RESULTS in compiled.descriptors[0].flags


@pytest.mark.parametrize("kind", [ConstraintKind.TIED, ConstraintKind.PREFER_TIED, ConstraintKind.DESTRUCTIVE])
@pytest.mark.parametrize("shared_result", [False, True])
def test_compiler_rejects_conflicting_physical_ties(kind: ConstraintKind, shared_result: bool) -> None:
    descriptor = replace(
        TEST_LOW_TIED_PAIR_DESCRIPTOR,
        constraints=(
            Constraint(ConstraintKind.TIED, 0, 2),
            Constraint(kind, 0 if shared_result else 1, 3 if shared_result else 2),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(ValueError, match="ties result 0 to distinct inputs" if shared_result else "ties input 2 to distinct results"):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_duplicate_ownership_tie() -> None:
    tie = Constraint(ConstraintKind.TIED, 0, 1)
    descriptor = replace(TEST_LOW_ADD_I32_DESCRIPTOR, constraints=(tie, tie))
    with pytest.raises(ValueError, match="repeats ownership tie"):
        compiler.compile_descriptor_set(replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,)))


@pytest.mark.parametrize("required", [ConstraintKind.TIED, ConstraintKind.DESTRUCTIVE])
@pytest.mark.parametrize("preferred_first", [False, True])
def test_compiler_rejects_required_and_preferred_aliasing(required, preferred_first):
    kinds = (ConstraintKind.PREFER_TIED, required) if preferred_first else (required, ConstraintKind.PREFER_TIED)
    descriptor = replace(TEST_LOW_ADD_I32_DESCRIPTOR, constraints=tuple(Constraint(kind, 0, 1) for kind in kinds))
    with pytest.raises(ValueError, match="combines preferred and required ties"):
        compiler.compile_descriptor_set(replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,)))


def test_preferred_ownership_does_not_require_physical_aliasing():
    descriptor = replace(TEST_LOW_ADD_I32_DESCRIPTOR, constraints=(Constraint(ConstraintKind.PREFER_TIED, 0, 1),))
    compiled = compiler.compile_descriptor_set(replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,)))
    assert DescriptorFlag.TIED_RESULTS not in compiled.descriptors[0].flags
    assert all(OperandFlag.TIED not in operand.flags for operand in compiled.descriptors[0].operands)


def _storage_continuation_descriptor() -> Descriptor:
    operands = list(TEST_LOW_WRITE_HIGH16_I32_DESCRIPTOR.operands)
    operands[1] = replace(
        operands[1],
        flags=(
            OperandFlag.IMPLICIT,
            OperandFlag.STORAGE_CONTINUATION,
        ),
    )
    return replace(
        TEST_LOW_WRITE_HIGH16_I32_DESCRIPTOR,
        operands=tuple(operands),
    )


def test_compiler_projects_storage_continuation_to_tied_result() -> None:
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(_storage_continuation_descriptor(),),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)

    result, source = compiled.descriptors[0].operands[:2]
    assert OperandFlag.STORAGE_CONTINUATION in result.flags
    assert OperandFlag.STORAGE_CONTINUATION in source.flags
    assert OperandFlag.TIED in result.flags
    assert OperandFlag.TIED in source.flags


def test_compiler_rejects_authored_storage_continuation_result_projection() -> None:
    descriptor = _storage_continuation_descriptor()
    operands = list(descriptor.operands)
    operands[0] = replace(
        operands[0],
        flags=(OperandFlag.STORAGE_CONTINUATION,),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(replace(descriptor, operands=tuple(operands)),),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("authors a result projection; mark only the tied packet input"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_accepts_storage_continuation_of_available_parts() -> None:
    descriptor = _storage_continuation_descriptor()
    operands = list(descriptor.operands)
    operands[1] = replace(
        operands[1],
        reg_alts=(replace(operands[1].reg_alts[0], register_part=None),),
    )
    compiled = compiler.compile_descriptor_set(
        replace(
            TEST_LOW_CORE_DESCRIPTOR_SET,
            descriptors=(replace(descriptor, operands=tuple(operands)),),
        )
    )
    assert OperandFlag.STORAGE_CONTINUATION in compiled.descriptors[0].operands[1].flags
    assert compiled.descriptors[0].operands[1].reg_alts[0].register_part is None


def test_compiler_rejects_overlapping_storage_continuation_parts() -> None:
    descriptor = _storage_continuation_descriptor()
    operands = list(descriptor.operands)
    operands[1] = replace(
        operands[1],
        reg_alts=(
            replace(
                operands[1].reg_alts[0],
                register_part=operands[0].reg_alts[0].register_part,
            ),
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(replace(descriptor, operands=tuple(operands)),),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("and tied result have overlapping register parts"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


@pytest.mark.parametrize(
    "projection_flag",
    [OperandFlag.TIED, OperandFlag.EARLY_CLOBBER, OperandFlag.UNOBSERVED_STATE_WRITE],
)
def test_compiler_rejects_authored_operand_projection_flags(
    projection_flag: OperandFlag,
) -> None:
    operands = list(TEST_LOW_ADD_I32_DESCRIPTOR.operands)
    operands[0] = replace(
        operands[0],
        flags=(*operands[0].flags, projection_flag),
    )
    descriptor = replace(TEST_LOW_ADD_I32_DESCRIPTOR, operands=tuple(operands))
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor, TEST_LOW_MUL_I32_DESCRIPTOR),
    )

    with pytest.raises(
        ValueError,
        match=re.escape(f"descriptor 'test.add.i32' operand 'dst' authors derived projection flag(s): {projection_flag.name.lower()}"),
    ):
        compiler.compile_descriptor_set(
            descriptor_set,
            DescriptorAllowlist(keys=(TEST_LOW_MUL_I32_DESCRIPTOR.key,)),
        )


def test_compiler_derives_instruction_classes_from_structured_metadata() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        semantic_tag="dot.s8s8.i32x1",
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)

    assert compiled.instruction_classes == [(InstructionClass.SCALAR_ALU, InstructionClass.DOT)]


def test_compiler_closes_instruction_class_hierarchies() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        semantic_tag=None,
        instruction_classes=(InstructionClass.SMFMAC,),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)

    assert compiled.instruction_classes == [
        (
            InstructionClass.SCALAR_ALU,
            InstructionClass.MATRIX,
            InstructionClass.MFMA,
            InstructionClass.SMFMAC,
        )
    ]


@pytest.mark.parametrize(
    ("semantic_tag", "execution_barrier"),
    [
        ("control.barrier.workgroup", True),
        ("control.barrier.workgroup.signal.all", True),
        ("control.barrier.workgroup.wait.all", True),
        ("control.barrier.subgroup", True),
        ("control.message.send.return.u32", False),
        ("memory.barrier", False),
        ("memory.cache.invalidate", False),
        ("stream.read", False),
    ],
)
def test_execution_barrier_class_requires_instruction_semantics(semantic_tag: str, execution_barrier: bool) -> None:
    # Identical ordering effects and source fences do not establish the
    # instruction's execution semantics.
    descriptor = replace(
        TEST_LOW_BARRIER_DESCRIPTOR,
        semantic_tag=semantic_tag,
        effects=(Effect(EffectKind.BARRIER, memory_space=MemorySpace.WORKGROUP),),
    )
    compiled = compiler.compile_descriptor_set(replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,)))
    classes = compiled.instruction_classes[0]
    assert (InstructionClass.EXECUTION_BARRIER in classes) == execution_barrier
    assert InstructionClass.CONTROL in classes


def test_compiler_requires_explicit_other_instruction_class() -> None:
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        instruction_classes=(),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' has no generated instruction class; classify it explicitly or use OTHER"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_other_with_derived_instruction_class() -> None:
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        semantic_tag="control.return",
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' combines the exclusive OTHER instruction class"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_contradictory_memory_instruction_classes() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        semantic_tag=None,
        effects=(Effect(EffectKind.READ),),
        instruction_classes=(
            InstructionClass.GLOBAL_MEMORY,
            InstructionClass.PRIVATE_MEMORY,
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' combines private and global memory instruction classes"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


@pytest.mark.parametrize(
    ("effect", "expected_memory_class"),
    [
        (Effect(EffectKind.READ), False),
        (Effect(EffectKind.WRITE), False),
        (Effect(EffectKind.READ, memory_space=MemorySpace.GLOBAL), True),
        (Effect(EffectKind.WRITE, memory_space=MemorySpace.STACK), True),
    ],
)
def test_compiler_derives_memory_class_only_from_attached_effects(
    effect: Effect,
    expected_memory_class: bool,
) -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        effects=(effect,),
        semantic_tag=None,
    )
    schedule_classes = {schedule_class.name: schedule_class for schedule_class in TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes}
    resources = {resource.name: resource for resource in TEST_LOW_CORE_DESCRIPTOR_SET.resources}

    classes = compiler.derive_instruction_classes(
        descriptor,
        schedule_classes[descriptor.schedule_class],
        resources,
    )

    assert (InstructionClass.GENERIC_MEMORY in classes) is expected_memory_class


def test_compiler_rejects_load_instruction_class_without_read_effect() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        semantic_tag=None,
        effects=(Effect(EffectKind.READ),),
        instruction_classes=(InstructionClass.GLOBAL_LOAD,),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' has a load instruction class without a memory read effect"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_early_clobber_flag_without_constraint() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        flags=(
            *TEST_LOW_ADD_I32_DESCRIPTOR.flags,
            DescriptorFlag.EARLY_CLOBBER,
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' has the early-clobber flag without an early-clobber constraint"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_projects_validated_rematerializable_results() -> None:
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(TEST_LOW_CONST_I32_DESCRIPTOR,),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)

    assert compiled.operand_rematerializable == [True]
    assert compiled.operand_rematerialization_source_operand_indices == [None]


def test_compiler_accepts_rematerialization_recipe_source() -> None:
    descriptor = replace(
        TEST_LOW_REMATERIALIZE_I32_DESCRIPTOR,
        constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0, 1),),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)

    assert compiled.constraints == list(descriptor.constraints)
    assert compiled.operand_rematerializable == [True, False]
    assert compiled.operand_rematerialization_source_operand_indices == [0, None]


def test_compiler_rejects_rematerialization_recipe_same_operand() -> None:
    descriptor = replace(
        TEST_LOW_REMATERIALIZE_I32_DESCRIPTOR,
        constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0, 0),),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.rematerialize.i32' rematerializable constraint 0 cannot reference the same operand twice"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_rematerialization_recipe_result_source() -> None:
    base = TEST_LOW_REMATERIALIZE_I32_DESCRIPTOR
    descriptor = replace(
        base,
        operands=(
            base.operands[0],
            replace(base.operands[0], field_name="other_result"),
        ),
        constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0, 1),),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.rematerialize.i32' rematerializable constraint requires a packet operand rhs"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_rematerialization_recipe_source_with_ownership_tie() -> None:
    base = TEST_LOW_REMATERIALIZE_TIED_EXPLICIT32_DESCRIPTOR
    descriptor = replace(
        base,
        constraints=(
            *base.constraints[:-1],
            Constraint(ConstraintKind.REMATERIALIZABLE, 0, 1),
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.rematerialize.tied.explicit32' rematerializable result 0 cannot name a recipe source when its ownership tie already supplies one"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def _rematerializable_state_reader(
    key: str,
    state_class: str,
) -> Descriptor:
    return replace(
        TEST_LOW_STATE_ADD_SCHEDULE_STATE_DESCRIPTOR,
        key=key,
        mnemonic=key,
        semantic_tag=key,
        operands=(
            *TEST_LOW_STATE_ADD_SCHEDULE_STATE_DESCRIPTOR.operands[:3],
            replace(
                TEST_LOW_STATE_ADD_SCHEDULE_STATE_DESCRIPTOR.operands[-1],
                reg_alts=(RegClassAlt(state_class),),
            ),
        ),
        constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0),),
    )


def _state_writer(key: str, state_class: str) -> Descriptor:
    return replace(
        TEST_LOW_STATE_ADD_SCHEDULE_STATE_DESCRIPTOR,
        key=key,
        mnemonic=key,
        semantic_tag=key,
        operands=(
            *TEST_LOW_STATE_ADD_SCHEDULE_STATE_DESCRIPTOR.operands[:3],
            replace(
                TEST_LOW_STATE_ADD_SCHEDULE_STATE_DESCRIPTOR.operands[-2],
                reg_alts=(RegClassAlt(state_class),),
            ),
        ),
    )


def test_compiler_allows_rematerialization_from_unwritten_target_state() -> None:
    descriptor = _rematerializable_state_reader(
        "test.readonly.state.add.schedule_state",
        "test.schedule_state",
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)

    assert compiled.operand_rematerializable[0]


def test_compiler_replays_nonzero_result_with_explicit_state_input() -> None:
    base = TEST_LOW_EXPLICIT_STATE_ADD_SCHEDULE_STATE_DESCRIPTOR
    descriptor = replace(
        base,
        operands=(
            TEST_LOW_ADD_I32_DESCRIPTOR.operands[0],
            replace(
                base.operands[0],
                field_name="state_out",
                flags=(OperandFlag.STATE_WRITE,),
            ),
            *base.operands[1:],
        ),
        constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 1),),
        asm_forms=(AsmForm(results=("dst", "state_out"), operands=("lhs", "rhs")),),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)

    assert compiled.operand_rematerializable == [False, True, False, False]
    assert compiled.operand_rematerialization_source_operand_indices == [None] * 4

    # Selecting the arithmetic result would also overwrite a different state
    # result. Only the declared state result has the replay contract.
    with pytest.raises(
        ValueError,
        match=re.escape("rematerializable result 0 cannot replay target state operand 'state_out'"),
    ):
        compiler.compile_descriptor_set(
            replace(
                descriptor_set,
                descriptors=(
                    replace(
                        descriptor,
                        constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0),),
                    ),
                ),
            )
        )


@pytest.mark.parametrize(
    ("read_class", "write_class"),
    [
        ("test.schedule_state", "test.schedule_state"),
        ("test.alias32", "test.alias64"),
        ("test.fixed.r0", "test.atomic.narrow"),
    ],
)
def test_compiler_rejects_rematerialization_from_writable_target_state(
    read_class: str,
    write_class: str,
) -> None:
    descriptor = _rematerializable_state_reader(
        "test.readonly.state.add.schedule_state",
        read_class,
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(
            descriptor,
            _state_writer("test.write.state.add.schedule_state", write_class),
        ),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.readonly.state.add.schedule_state' rematerializable result 0 cannot replay target state operand 'state_in'"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_rematerializable_result_without_dead_removal() -> None:
    descriptor = replace(TEST_LOW_CONST_I32_DESCRIPTOR, flags=())
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' rematerializable result 0 requires the dead-removable flag"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_effectful_rematerializable_result() -> None:
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        effects=(Effect(EffectKind.READ),),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' rematerializable result 0 requires an effect-free descriptor"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_rematerializing_unique_identity() -> None:
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        flags=(
            *TEST_LOW_CONST_I32_DESCRIPTOR.flags,
            DescriptorFlag.UNIQUE_IDENTITY,
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' rematerializable result 0 has incompatible descriptor flags: unique_identity"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_compiler_rejects_rematerialization_across_target_state() -> None:
    descriptor = replace(
        TEST_LOW_STATE_ADD_SCHEDULE_STATE_DESCRIPTOR,
        constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0),),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.state.add.schedule_state' rematerializable result 0 cannot replay target state operand 'state_out'"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_allowlist_closes_over_operand_form_replacements() -> None:
    base_descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    replacement_descriptor = replace(
        base_descriptor,
        key="test.add.i32.rhs_zero",
        mnemonic="test.add.i32.rhs_zero",
        operands=base_descriptor.operands[:2],
        asm_forms=(AsmForm(results=("dst",), operands=("lhs",)),),
    )
    source_descriptor = replace(
        base_descriptor,
        operand_forms=(
            OperandForm(
                replacement_descriptor=replacement_descriptor.key,
                matches=(
                    OperandFormMatch(
                        source_operand="rhs",
                        match_kind=OperandFormMatchKind.ALL_EQUAL_I64,
                        match_i64=0,
                    ),
                ),
            ),
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(source_descriptor, replacement_descriptor),
    )

    allowlist = DescriptorAllowlist(keys=(source_descriptor.key,))
    compiled = compiler.compile_descriptor_set(
        descriptor_set,
        allowlist,
    )
    generated = generate_descriptor_set(descriptor_set, allowlist)

    assert [descriptor.key for descriptor in compiled.descriptors] == [
        source_descriptor.key,
        replacement_descriptor.key,
    ]
    for descriptor in compiled.descriptors:
        _assert_emitted_string_reference(generated.source, compiled.string_pool, "key_string_ref", f"descriptor_{descriptor.key}")
    assert ".match_kind = LOOM_LOW_OPERAND_FORM_MATCH_ALL_EQUAL_I64" in generated.source


def test_schedule_alternatives_are_validated_closed_and_remapped() -> None:
    base_descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    alternative_descriptor = replace(
        base_descriptor,
        key="test.add.i32.pipeline_b",
        mnemonic="test.add.i32.pipeline_b",
        encoding_id=2,
    )
    source_descriptor = replace(
        base_descriptor,
        schedule_alternatives=(alternative_descriptor.key,),
        encoding_id=1,
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(source_descriptor, alternative_descriptor),
    )

    compiled = compiler.compile_descriptor_set(
        descriptor_set,
        DescriptorAllowlist(keys=(source_descriptor.key,)),
    )

    assert [descriptor.key for descriptor in compiled.descriptors] == [
        source_descriptor.key,
        alternative_descriptor.key,
    ]
    assert compiled.schedule_alternative_rows == [(0, 1)]

    view_spec = replace(
        descriptor_set,
        key="test.low.schedule_alternative_view",
        c_table_prefix="TestLowScheduleAlternativeView",
        descriptors=(alternative_descriptor, source_descriptor),
    )
    compiled_view = views.descriptor_set_view_for_spec(compiled, view_spec)
    assert compiled_view.storage_descriptor_ordinals == (1, 0)
    assert compiled_view.runtime_descriptor_ordinals == (1, 0)
    assert compiled_view.schedule_alternative_rows == [(0, 1)]
    assert compiled_view.uses_storage_schedule_alternative_tables

    generated_family = generate_descriptor_set_family(
        descriptor_set,
        (view_spec,),
    )
    assert "kTestLowScheduleAlternativeViewScheduleAlternatives" not in generated_family.source
    assert ".source_descriptor_ordinal = 0" in generated_family.source
    assert ".alternative_descriptor_ordinal = 1" in generated_family.source

    generated = generate_descriptor_set(
        descriptor_set,
        DescriptorAllowlist(keys=(source_descriptor.key,)),
    )
    assert "loom_low_schedule_alternative_t" in generated.source
    assert ".source_descriptor_ordinal = 0" in generated.source
    assert ".alternative_descriptor_ordinal = 1" in generated.source


def test_schedule_alternative_rejects_semantic_changes() -> None:
    base_descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    alternative_descriptor = replace(
        base_descriptor,
        key="test.sub.i32.pipeline_b",
        mnemonic="test.sub.i32.pipeline_b",
        semantic_tag="integer.sub.i32",
    )
    source_descriptor = replace(
        base_descriptor,
        schedule_alternatives=(alternative_descriptor.key,),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(source_descriptor, alternative_descriptor),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' schedule alternative 'test.sub.i32.pipeline_b' changes semantic, allocation, or timing facts"),
    ):
        compiler.compile_descriptor_set(descriptor_set)


def test_operand_forms_preserve_assembly_implicit_packet_sources() -> None:
    base_descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    hidden_lhs = replace(base_descriptor.operands[1], flags=(OperandFlag.IMPLICIT,))
    replacement_descriptor = replace(
        base_descriptor,
        key="test.add.i32.hidden_lhs",
        mnemonic="test.add.i32.hidden_lhs",
        operands=(base_descriptor.operands[0], hidden_lhs),
        asm_forms=(AsmForm(results=("dst",), operands=("lhs",)),),
    )
    source_descriptor = replace(
        base_descriptor,
        operands=(
            base_descriptor.operands[0],
            hidden_lhs,
            base_descriptor.operands[2],
        ),
        operand_forms=(
            OperandForm(
                replacement_descriptor=replacement_descriptor.key,
                matches=(
                    OperandFormMatch(
                        source_operand="rhs",
                        match_kind=OperandFormMatchKind.ALL_EQUAL_I64,
                        match_i64=0,
                    ),
                ),
            ),
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(source_descriptor, replacement_descriptor),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)

    assert compiled.operand_form_matches[0].source_packet_operand_index == 1
    assert compiled.operand_form_operand_indices == [0]


def test_descriptor_set_family_emits_one_storage_table_and_ordered_headers() -> None:
    base_view = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=TEST_LOW_CORE_DESCRIPTOR_SET.descriptors[:1],
    )
    extension_view = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        key="test.low.extension.core",
        function_name="loom_test_low_extension_core_descriptor_set",
        c_table_prefix="TestLowExtensionCore",
        c_enum_prefix="TEST_LOW_EXTENSION_CORE",
        descriptors=TEST_LOW_CORE_DESCRIPTOR_SET.descriptors[:2],
    )
    storage_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=extension_view.descriptors,
    )

    compiled_view = views.descriptor_set_view_for_spec(
        compiler.compile_descriptor_set(storage_set),
        base_view,
    )
    assert compiled_view.uses_storage_descriptor_tables
    assert compiled_view.uses_storage_descriptor_view_tables
    assert compiled_view.uses_storage_descriptor_ref_tables
    assert compiled_view.uses_storage_asm_form_tables
    assert compiled_view.uses_storage_operand_form_tables
    assert len(compiled_view.canonical_asm_form_ordinals) == 1

    generated = generate_descriptor_set_family(
        storage_set,
        (base_view, extension_view),
    )
    source = generated.source

    assert source.count("static const loom_low_descriptor_t kTestLowCoreDescriptors[]") == 1
    assert "kTestLowExtensionCoreDescriptors" not in source
    assert ".descriptors = kTestLowCoreDescriptors," in source
    assert source.count("static const uint16_t kTestLowCoreDescriptorRefs[]") == 1
    assert source.count(".descriptor_refs = kTestLowCoreDescriptorRefs,") == 2
    assert "kTestLowExtensionCoreDescriptorRefs" not in source
    assert "kTestLowExtensionCoreAsmForms" not in source
    assert "kTestLowExtensionCoreOperandForms" not in source
    assert source.count(".asm_forms = kTestLowCoreAsmForms,") == 2
    assert ".descriptor_count = 1," in source
    assert ".descriptor_count = 2," in source
    assert ("const loom_low_descriptor_set_t* loom_test_low_extension_core_descriptor_set(void)") in source
    assert "loom_test_low_core_descriptor_set(void)" in generated.view_headers[0]
    assert "loom_test_low_extension_core_descriptor_set(void)" in generated.view_headers[1]


def test_descriptor_set_view_selects_shared_schedule_class() -> None:
    scalar_schedule = TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes[1]
    vector_schedule = TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes[2]
    assert TEST_LOW_ADD_I32_DESCRIPTOR.schedule_class == scalar_schedule.name

    vector_multiply = replace(
        TEST_LOW_MUL_I32_DESCRIPTOR,
        schedule_class=vector_schedule.name,
    )
    storage_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(TEST_LOW_ADD_I32_DESCRIPTOR, vector_multiply),
    )
    view = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        key="test.low.schedule_view.core",
        function_name="loom_test_low_schedule_view_core_descriptor_set",
        c_table_prefix="TestLowScheduleViewCore",
        c_enum_prefix="TEST_LOW_SCHEDULE_VIEW_CORE",
        descriptors=(
            replace(
                TEST_LOW_ADD_I32_DESCRIPTOR,
                schedule_class=vector_schedule.name,
            ),
        ),
    )

    compiled_view = views.descriptor_set_view_for_spec(
        compiler.compile_descriptor_set(storage_set),
        view,
    )

    assert compiled_view.uses_storage_descriptor_tables
    assert not compiled_view.uses_storage_descriptor_view_tables
    assert compiled_view.descriptors[0].schedule_class == vector_schedule.name
    assert compiled_view.instruction_classes == ((InstructionClass.VECTOR_ALU,),)


def test_descriptor_set_view_reuses_schedule_independent_storage_tables() -> None:
    vector_schedule = TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes[2]
    storage_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(
            TEST_LOW_STATE_ADD_I32_DESCRIPTOR,
            TEST_LOW_STATE_ADD_I32_RHS_ZERO_DESCRIPTOR,
        ),
    )
    view = replace(
        storage_set,
        key="test.low.schedule_view.core",
        function_name="loom_test_low_schedule_view_core_descriptor_set",
        c_table_prefix="TestLowScheduleViewCore",
        c_enum_prefix="TEST_LOW_SCHEDULE_VIEW_CORE",
        descriptors=(
            replace(
                TEST_LOW_STATE_ADD_I32_DESCRIPTOR,
                schedule_class=vector_schedule.name,
            ),
            TEST_LOW_STATE_ADD_I32_RHS_ZERO_DESCRIPTOR,
        ),
    )
    compiled = compiler.compile_descriptor_set(
        storage_set,
        required_schedule_class_names=(vector_schedule.name,),
    )

    compiled_view = views.descriptor_set_view_for_spec(compiled, view)

    assert compiled_view.uses_storage_descriptor_tables
    assert not compiled_view.uses_storage_descriptor_view_tables
    assert compiled_view.uses_storage_asm_form_tables
    assert compiled_view.uses_storage_operand_form_tables
    assert compiled_view.asm_forms is compiled.asm_forms
    assert compiled_view.operand_forms is compiled.operand_forms

    source = generate_descriptor_set_family(storage_set, (view,)).source
    assert "kTestLowScheduleViewCoreDescriptors" not in source
    assert "kTestLowScheduleViewCoreDescriptorViews" in source
    assert "kTestLowScheduleViewCoreAsmForms" not in source
    assert "kTestLowScheduleViewCoreOperandForms" not in source
    assert ".asm_forms = kTestLowCoreAsmForms," in source
    assert ".operand_forms = kTestLowCoreOperandForms," in source


def test_descriptor_set_view_pools_schedule_model_variants() -> None:
    vector_schedule = TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes[2]
    unused_schedule = TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes[0]
    vector_multiply = replace(
        TEST_LOW_MUL_I32_DESCRIPTOR,
        schedule_class=vector_schedule.name,
    )
    view_resource_name = "test.view_vector"
    view_schedule_classes = tuple(
        replace(
            schedule_class,
            latency_cycles=3,
            issue_uses=tuple(replace(issue_use, resource=view_resource_name) for issue_use in schedule_class.issue_uses),
        )
        if schedule_class.name == vector_schedule.name
        else schedule_class
        for schedule_class in TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes
    )
    view_resources = (
        *TEST_LOW_CORE_DESCRIPTOR_SET.resources,
        replace(
            TEST_LOW_CORE_DESCRIPTOR_SET.resources[1],
            name=view_resource_name,
            capacity_per_cycle=2,
        ),
    )
    named_schedule_classes = tuple(
        replace(schedule_class, latency_cycles=7)
        if schedule_class.name == vector_schedule.name
        else replace(schedule_class, latency_cycles=11)
        if schedule_class.name == unused_schedule.name
        else schedule_class
        for schedule_class in view_schedule_classes
    )
    storage_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        resources=(
            *TEST_LOW_CORE_DESCRIPTOR_SET.resources,
            replace(
                TEST_LOW_CORE_DESCRIPTOR_SET.resources[1],
                name=view_resource_name,
            ),
        ),
        descriptors=(TEST_LOW_ADD_I32_DESCRIPTOR, vector_multiply),
    )
    view = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        key="test.low.schedule_view.core",
        function_name="loom_test_low_schedule_view_core_descriptor_set",
        c_table_prefix="TestLowScheduleViewCore",
        c_enum_prefix="TEST_LOW_SCHEDULE_VIEW_CORE",
        resources=view_resources,
        schedule_classes=view_schedule_classes,
        schedule_models=(
            ScheduleModel(
                key="test.cpu.vector",
                resources=view_resources,
                schedule_classes=named_schedule_classes,
                timing_events=TEST_LOW_CORE_DESCRIPTOR_SET.timing_events,
                event_separations=TEST_LOW_CORE_DESCRIPTOR_SET.event_separations,
            ),
        ),
        descriptors=(
            replace(
                TEST_LOW_ADD_I32_DESCRIPTOR,
                schedule_class=vector_schedule.name,
            ),
        ),
    )

    compiled, (compiled_view,) = compile_descriptor_set_family(
        storage_set,
        (view,),
    )
    model = compiled_view.schedule_model

    assert model.schedule_classes[model.schedule_class_ids[vector_schedule.name]].latency_cycles == 3
    assert model.resources[model.resource_ids[view_resource_name]].capacity_per_cycle == 2
    assert model.schedule_class_ids == compiled.schedule_class_ids
    assert model.resource_ids == compiled.resource_ids
    assert compiled_view.uses_storage_descriptor_tables
    assert not compiled_view.uses_storage_descriptor_view_tables
    canonical_schedule_class_id = compiled.schedule_class_ids[vector_schedule.name]
    assert compiled.schedule_class_table.canonical_count == len(compiled.schedule_classes)
    assert len(compiled_view.schedule_models) == 1
    named_model = compiled_view.schedule_models[0]
    assert named_model.key == "test.cpu.vector"
    assert named_model.schedule_model.schedule_classes[canonical_schedule_class_id].latency_cycles == 7
    unused_schedule_class_id = compiled.schedule_class_ids[unused_schedule.name]
    assert named_model.schedule_model.schedule_classes[unused_schedule_class_id].latency_cycles == 11

    def physical_row_id(row_ids: tuple[int, ...]) -> int:
        return row_ids[canonical_schedule_class_id] if row_ids else canonical_schedule_class_id

    view_row_id = physical_row_id(compiled_view.schedule_class_row_ids)
    named_row_id = physical_row_id(named_model.schedule_class_row_ids)
    assert view_row_id != named_row_id
    assert compiled.schedule_class_table.schedule_classes[view_row_id].latency_cycles == 3
    assert compiled.schedule_class_table.schedule_classes[named_row_id].latency_cycles == 7
    unused_row_id = named_model.schedule_class_row_ids[unused_schedule_class_id]
    assert compiled.schedule_class_table.schedule_classes[unused_row_id].latency_cycles == 11
    assert len(compiled.schedule_class_table.schedule_classes) < (2 * len(compiled.schedule_classes))

    alias = replace(
        view,
        key="test.low.schedule_alias.core",
        function_name="loom_test_low_schedule_alias_core_descriptor_set",
        c_table_prefix="TestLowScheduleAliasCore",
        c_enum_prefix="TEST_LOW_SCHEDULE_ALIAS_CORE",
    )
    _, (compiled_view, compiled_alias) = compile_descriptor_set_family(
        storage_set,
        (view, alias),
    )
    assert compiled_view.schedule_model == compiled_alias.schedule_model
    assert compiled_view.schedule_models[0].schedule_model is compiled_alias.schedule_models[0].schedule_model

    standalone_source = generate_descriptor_set(
        view,
        DescriptorAllowlist(keys=(view.descriptors[0].key,)),
    ).source
    assert "kTestLowScheduleViewCoreScheduleModels[]" in standalone_source
    assert ".schedule_models = kTestLowScheduleViewCoreScheduleModels," in standalone_source


def test_descriptor_set_family_compiles_complete_view_string_vocabulary() -> None:
    view_key = "test.low.compiled_view.core"
    view = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        key=view_key,
        function_name="loom_test_low_compiled_view_core_descriptor_set",
        c_table_prefix="TestLowCompiledViewCore",
        c_enum_prefix="TEST_LOW_COMPILED_VIEW_CORE",
    )

    compiled, (compiled_view,) = compile_descriptor_set_family(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        (view,),
    )

    assert compiled_view.spec is view
    assert view_key in compiled.string_pool.value_to_label
    assert set(compiled.string_pool.value_to_label).issubset(
        descriptor_set_family_string_values(
            TEST_LOW_CORE_DESCRIPTOR_SET,
            (view,),
        )
    )


def test_descriptor_set_family_pools_schedule_names_with_same_physical_row() -> None:
    source_schedule = next(schedule_class for schedule_class in TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes if schedule_class.name == TEST_LOW_ADD_I32_DESCRIPTOR.schedule_class)
    alias_schedule = replace(source_schedule, name="test.scalar.alias")
    alias_descriptor = replace(
        TEST_LOW_MUL_I32_DESCRIPTOR,
        schedule_class=alias_schedule.name,
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        schedule_classes=(
            *TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes,
            alias_schedule,
        ),
        descriptors=(TEST_LOW_ADD_I32_DESCRIPTOR, alias_descriptor),
    )

    compiled, (view,) = compile_descriptor_set_family(
        descriptor_set,
        (descriptor_set,),
    )
    source_id = compiled.schedule_class_ids[source_schedule.name]
    alias_id = compiled.schedule_class_ids[alias_schedule.name]

    assert source_id != alias_id
    assert view.schedule_class_row_ids[source_id] == view.schedule_class_row_ids[alias_id]
    assert len(compiled.schedule_class_table.schedule_classes) < len(compiled.schedule_classes)


@pytest.mark.parametrize("segmented_operands", [False, True])
def test_descriptor_set_family_emits_prefix_view_local_asm_forms(segmented_operands: bool) -> None:
    storage_descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(
            AsmForm(
                mnemonic="storage.add.i32",
                results=("dst",),
                operands=("lhs", "rhs"),
                result_value_types=(AsmResultValueType(ScalarTypeKind.I32),),
            ),
        ),
    )
    view_descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(
            AsmForm(
                mnemonic="add.i32",
                results=("dst",),
                operands=() if segmented_operands else ("lhs", "rhs"),
                operand_segments=(AsmOperandSegment(AsmOperandSegmentDelimiter.PAREN, ("lhs", "rhs")),) if segmented_operands else (),
                result_value_types=(AsmResultValueType(ScalarTypeKind.I32),),
            ),
        ),
    )
    view = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        key="test.low.view.core",
        function_name="loom_test_low_view_core_descriptor_set",
        c_table_prefix="TestLowViewCore",
        c_enum_prefix="TEST_LOW_VIEW_CORE",
        descriptors=(view_descriptor,),
    )
    storage_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(storage_descriptor,),
    )

    compiled = compiler.compile_descriptor_set(storage_set)
    descriptor_view = views.descriptor_set_view_for_spec(compiled, view)
    source = generate_descriptor_set_family(
        storage_set,
        (view, storage_set),
    ).source

    assert [form.mnemonic for form in compiled.asm_forms] == ["storage.add.i32"]
    assert [form.mnemonic for form in descriptor_view.asm_forms] == ["add.i32"]
    for form in (*compiled.asm_forms, *descriptor_view.asm_forms):
        _assert_emitted_string_reference(source, compiled.string_pool, "mnemonic_string_ref", form.mnemonic_label)
    assert "static const loom_low_descriptor_t kTestLowViewCoreDescriptors[]" not in source
    assert "kTestLowViewCoreDescriptorViews" not in source
    assert "static const loom_low_asm_form_t kTestLowViewCoreAsmForms[]" in source
    assert ".descriptors = kTestLowCoreDescriptors," in source
    assert ".descriptor_views = kTestLowCoreDescriptorViews," in source
    assert ".asm_forms = kTestLowViewCoreAsmForms," in source
    assert source.count(".kind = LOOM_LOW_ASM_RESULT_TYPE_KIND_SCALAR,") == 1
    expected_layout_count = 2 if segmented_operands else 1
    assert source.count(".result_type_start = 0,") == expected_layout_count
    assert (descriptor_view.asm_forms[0].layout_index == compiled.asm_forms[0].layout_index) == (not segmented_operands)
    assert len(compiled.asm_table_storage.layouts) == expected_layout_count
    assert source.count(".asm_layouts = kTestLowCoreAsmLayouts,") == 2


def test_descriptor_set_family_compares_derived_descriptor_projections() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        constraints=(Constraint(ConstraintKind.EARLY_CLOBBER, 0),),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    source = generate_descriptor_set_family(
        descriptor_set,
        (descriptor_set,),
    ).source

    assert ".flags = LOOM_LOW_OPERAND_FLAG_EARLY_CLOBBER," in source


def test_descriptor_set_family_rejects_view_descriptor_contract_drift() -> None:
    view_descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        semantic_tag="test.changed.add.i32",
    )
    view = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        key="test.low.view.core",
        descriptors=(view_descriptor,),
    )
    storage_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(TEST_LOW_ADD_I32_DESCRIPTOR,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape(
            "descriptor set view 'test.low.view.core' descriptor 'test.add.i32' differs from storage descriptor 'test.add.i32' outside of asm forms, asm surface policy, or schedule class"
        ),
    ):
        generate_descriptor_set_family(storage_set, (view,))


def test_descriptor_set_family_requires_view_canonical_asm_for_authorable_surface() -> None:
    view_descriptor = replace(TEST_LOW_ADD_I32_DESCRIPTOR, asm_forms=())
    view = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        key="test.low.view.core",
        function_name="loom_test_low_view_core_descriptor_set",
        c_table_prefix="TestLowViewCore",
        c_enum_prefix="TEST_LOW_VIEW_CORE",
        descriptors=(view_descriptor,),
        requires_explicit_asm_surface=True,
    )
    storage_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(TEST_LOW_ADD_I32_DESCRIPTOR,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set view 'test.low.view.core' descriptor 'test.add.i32' is authorable asm but does not declare exactly one canonical asm form; found 0"),
    ):
        generate_descriptor_set_family(
            storage_set,
            (view,),
        )


def test_descriptor_set_family_allows_view_local_non_authorable_surface() -> None:
    view_descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(),
        asm_surface=DescriptorAsmSurface.STRUCTURAL,
        asm_surface_reason="printed by structural low asm syntax",
    )
    view = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        key="test.low.view.core",
        function_name="loom_test_low_view_core_descriptor_set",
        c_table_prefix="TestLowViewCore",
        c_enum_prefix="TEST_LOW_VIEW_CORE",
        descriptors=(view_descriptor,),
        requires_explicit_asm_surface=True,
    )
    storage_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(TEST_LOW_ADD_I32_DESCRIPTOR,),
    )

    source = generate_descriptor_set_family(
        storage_set,
        (view,),
    ).source

    assert "static const loom_low_descriptor_t kTestLowViewCoreDescriptors[]" not in source
    assert ("static const loom_low_descriptor_view_t kTestLowViewCoreDescriptorViews[]") in source
    assert ".canonical_asm_form_ordinal = LOOM_LOW_ASM_FORM_ORDINAL_NONE" in source


def test_descriptor_set_family_keeps_modified_sibling_view_local() -> None:
    first_view = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(TEST_LOW_CONST_I32_DESCRIPTOR,),
    )
    sibling_descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(
            replace(
                TEST_LOW_ADD_I32_DESCRIPTOR.asm_forms[0],
                mnemonic="sibling.add.i32",
            ),
        ),
    )
    sibling_view = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        key="test.low.sibling.core",
        function_name="loom_test_low_sibling_core_descriptor_set",
        c_table_prefix="TestLowSiblingCore",
        c_enum_prefix="TEST_LOW_SIBLING_CORE",
        descriptors=(sibling_descriptor,),
    )
    storage_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(
            TEST_LOW_CONST_I32_DESCRIPTOR,
            TEST_LOW_ADD_I32_DESCRIPTOR,
        ),
    )

    source = generate_descriptor_set_family(
        storage_set,
        (first_view, sibling_view, storage_set),
    ).source

    assert source.count("static const loom_low_operand_t kTestLowCoreOperands[]") == 1
    assert "static const loom_low_descriptor_t kTestLowSiblingCoreDescriptors[]" in source
    assert "static const loom_low_asm_form_t kTestLowSiblingCoreAsmForms[]" in source
    assert ".descriptors = kTestLowSiblingCoreDescriptors," in source
    assert ".asm_forms = kTestLowSiblingCoreAsmForms," in source
    assert ".descriptor_refs = kTestLowSiblingCoreDescriptorRefs," in source
    assert ".descriptor_count = 1," in source
    assert ".descriptor_ordinal = 0," in source


def test_descriptor_set_family_shares_exact_sibling_view_tables() -> None:
    storage_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(
            TEST_LOW_CONST_I32_DESCRIPTOR,
            TEST_LOW_STATE_ADD_I32_DESCRIPTOR,
            TEST_LOW_STATE_ADD_I32_RHS_ZERO_DESCRIPTOR,
        ),
    )
    first_view = replace(
        storage_set,
        key="test.low.first.core",
        function_name="loom_test_low_first_core_descriptor_set",
        c_table_prefix="TestLowFirstCore",
        c_enum_prefix="TEST_LOW_FIRST_CORE",
        descriptors=(
            TEST_LOW_STATE_ADD_I32_DESCRIPTOR,
            TEST_LOW_STATE_ADD_I32_RHS_ZERO_DESCRIPTOR,
        ),
    )
    second_view = replace(
        first_view,
        key="test.low.second.core",
        function_name="loom_test_low_second_core_descriptor_set",
        c_table_prefix="TestLowSecondCore",
        c_enum_prefix="TEST_LOW_SECOND_CORE",
    )

    generated = generate_descriptor_set_family(
        storage_set,
        (first_view, second_view),
    )
    source = generated.source

    for table_suffix, field_name in (
        ("Descriptors", "descriptors"),
        ("DescriptorViews", "descriptor_views"),
        ("OperandForms", "operand_forms"),
        ("DescriptorRefs", "descriptor_refs"),
        ("AsmForms", "asm_forms"),
    ):
        assert f"kTestLowFirstCore{table_suffix}" not in source
        assert f"kTestLowSecondCore{table_suffix}" not in source
        assert source.count(f".{field_name} = kTestLowCore{table_suffix},") == 2

    assert source.count("static const uint64_t kTestLowFirstCoreDescriptorMembershipWords[]") == 1
    assert "kTestLowSecondCoreDescriptorMembershipWords" not in source
    assert source.count(".descriptor_membership_words = kTestLowFirstCoreDescriptorMembershipWords,") == 2
    assert "UINT64_C(0x6)" in source
    assert source.count(".descriptor_count = 2,") == 2
    assert source.count(".descriptor_ordinal_count = 3,") == 2
    assert "ScheduleClassRowIds" not in source
    assert source.count(".schedule_classes = kTestLowCoreScheduleClasses,") == 1
    assert source.count(".schedule_models = kTestLowFirstCoreScheduleModels,") == 2
    assert "#define TEST_LOW_FIRST_CORE_DESCRIPTOR_REF_TEST_STATE_ADD_I32 1u" in generated.view_headers[0]
    assert "#define TEST_LOW_SECOND_CORE_DESCRIPTOR_REF_TEST_STATE_ADD_I32_RHS_ZERO 2u" in generated.view_headers[1]


def test_generate_test_low_core_descriptor_set() -> None:
    compiled = compiler.compile_descriptor_set(TEST_LOW_CORE_DESCRIPTOR_SET)
    generated = generate_descriptor_set(TEST_LOW_CORE_DESCRIPTOR_SET)

    _assert_emitted_string_reference(generated.source, compiled.string_pool, "key_string_ref", "set_key")
    _assert_emitted_string_reference(generated.source, compiled.string_pool, "target_key_string_ref", "target_key")
    descriptor_ordinal = next(i for i, descriptor in enumerate(compiled.descriptors) if descriptor.key == "test.spv.op_iadd.i32")
    asm_form_ordinal = compiled.canonical_asm_form_ordinals[descriptor_ordinal]
    assert asm_form_ordinal is not None
    asm_form = compiled.asm_forms[asm_form_ordinal]
    assert asm_form.mnemonic == "OpIAdd"
    _assert_emitted_string_reference(generated.source, compiled.string_pool, "mnemonic_string_ref", asm_form.mnemonic_label)
    assert ".op_kind = LOOM_LOW_DESCRIPTOR_OP_KIND_CONST," in generated.source
    assert (".instruction_class_flags = LOOM_LOW_INSTRUCTION_CLASS_FLAG_SCALAR_ALU") in generated.source
    assert ".kind = LOOM_LOW_ISSUE_USE_KIND_REQUIRED," in generated.source
    assert ".kind = LOOM_LOW_ISSUE_USE_KIND_RESERVED," in generated.source


def test_generator_resolves_symbolic_hazard_resources() -> None:
    schedule_classes = tuple(
        replace(
            schedule_class,
            hazards=(
                Hazard(
                    HazardKind.MIN_DISTANCE,
                    resource="test.scalar",
                    producer_stage=0,
                    consumer_stage=1,
                    distance=2,
                ),
            ),
        )
        if schedule_class.name == "test.scalar.alu"
        else schedule_class
        for schedule_class in TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        schedule_classes=schedule_classes,
    )

    generated = generate_descriptor_set(
        descriptor_set,
        DescriptorAllowlist(keys=("test.add.i32",)),
    )

    assert ".reference_kind = LOOM_LOW_HAZARD_REFERENCE_KIND_RESOURCE" in generated.source
    assert ".reference_id = 0" in generated.source


def test_generator_rejects_unknown_hazard_resource() -> None:
    schedule_classes = tuple(
        replace(
            schedule_class,
            hazards=(Hazard(HazardKind.MIN_DISTANCE, resource="missing"),),
        )
        if schedule_class.name == "test.scalar.alu"
        else schedule_class
        for schedule_class in TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        schedule_classes=schedule_classes,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("schedule class 'test.scalar.alu' hazard references unknown resource 'missing'"),
    ):
        generate_descriptor_set(
            descriptor_set,
            DescriptorAllowlist(keys=("test.add.i32",)),
        )


def test_generator_rejects_ambiguous_hazard_reference() -> None:
    schedule_classes = tuple(
        replace(
            schedule_class,
            hazards=(Hazard(HazardKind.MIN_DISTANCE, resource="test.scalar", counter_id=0),),
        )
        if schedule_class.name == "test.scalar.alu"
        else schedule_class
        for schedule_class in TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        schedule_classes=schedule_classes,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("schedule class 'test.scalar.alu' hazard must reference exactly one resource, counter, or target id"),
    ):
        generate_descriptor_set(
            descriptor_set,
            DescriptorAllowlist(keys=("test.add.i32",)),
        )


def test_allowlist_accepts_semantic_tags() -> None:
    allowlist = DescriptorAllowlist(semantic_tags=("control.return.void",))
    compiled = compiler.compile_descriptor_set(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        allowlist,
    )
    generated = generate_descriptor_set(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        allowlist,
    )

    assert [descriptor.key for descriptor in compiled.descriptors] == ["test.return.void"]
    _assert_emitted_string_reference(generated.source, compiled.string_pool, "key_string_ref", "descriptor_test.return.void")


def test_allowlist_rejects_unknown_descriptor_key() -> None:
    with pytest.raises(ValueError, match="allowlist references unknown descriptor key 'missing'"):
        generate_descriptor_set(
            TEST_LOW_CORE_DESCRIPTOR_SET,
            DescriptorAllowlist(keys=("missing",)),
        )


def test_generator_rejects_asm_form_unknown_operand_field() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(AsmForm(results=("dst",), operands=("lhs", "missing")),),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' asm form 'test.add.i32' operand references unknown operand field 'missing'"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_emits_trailing_variadic_operand_segment() -> None:
    lhs, rhs = TEST_LOW_ADD_I32_DESCRIPTOR.operands[1:]
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        operands=(
            TEST_LOW_ADD_I32_DESCRIPTOR.operands[0],
            lhs,
            replace(rhs, flags=(OperandFlag.VARIADIC,)),
        ),
        asm_forms=(
            AsmForm(
                results=("dst",),
                operand_segments=(
                    AsmOperandSegment(
                        AsmOperandSegmentDelimiter.PAREN,
                        ("lhs", "rhs"),
                    ),
                ),
            ),
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)
    generated = generate_descriptor_set(descriptor_set)

    assert compiled.asm_table_storage.layouts[compiled.asm_forms[0].layout_index].operand_segment_start == 0
    assert compiled.asm_table_storage.operand_segments[0].operand_count == 2
    assert compiled.asm_table_storage.operand_segments[0].has_variadic_operand
    assert compiled.descriptor_rows[0]["minimum_packet_operand_count"] == 1
    assert DescriptorFlag.VARIADIC_OPERANDS in compiled.descriptors[0].flags
    assert "LOOM_LOW_OPERAND_FLAG_VARIADIC" in generated.source
    assert ".minimum_packet_operand_count = 1," in generated.source
    assert "LOOM_LOW_DESCRIPTOR_FLAG_VARIADIC_OPERANDS" in generated.source
    assert "static const loom_low_asm_operand_segment_t kTestLowCoreAsmOperandSegments[]" in generated.source
    assert ".delimiter = LOOM_LOW_ASM_OPERAND_SEGMENT_DELIMITER_PAREN," in generated.source
    assert ".flags = LOOM_LOW_ASM_OPERAND_SEGMENT_FLAG_VARIADIC," in generated.source
    assert ".asm_operand_segments = kTestLowCoreAsmOperandSegments," in generated.source


def test_generator_rejects_non_trailing_variadic_operand() -> None:
    lhs, rhs = TEST_LOW_ADD_I32_DESCRIPTOR.operands[1:]
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        operands=(
            TEST_LOW_ADD_I32_DESCRIPTOR.operands[0],
            replace(lhs, flags=(OperandFlag.VARIADIC,)),
            rhs,
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' variadic operand 'lhs' must be the final descriptor operand"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_asm_form_result_with_operand_role() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(AsmForm(results=("lhs",), operands=("rhs",)),),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' asm form 'test.add.i32' result field 'lhs' names a non-result operand"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_emits_exact_asm_result_value_type() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(
            AsmForm(
                results=("dst",),
                operands=("lhs", "rhs"),
                result_value_types=(AsmResultValueType(ScalarTypeKind.I32, vector_lane_count=4),),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    compiled = compiler.compile_descriptor_set(descriptor_set)
    generated = generate_descriptor_set(descriptor_set)

    assert compiled.asm_table_storage.layouts[compiled.asm_forms[0].layout_index].result_type_start == 0
    assert compiled.asm_table_storage.result_types == [AsmResultValueType(ScalarTypeKind.I32, vector_lane_count=4)]
    assert "static const loom_low_asm_result_type_t kTestLowCoreAsmResultTypes[]" in generated.source
    assert ".kind = LOOM_LOW_ASM_RESULT_TYPE_KIND_VECTOR," in generated.source
    assert ".element_type = LOOM_SCALAR_TYPE_I32," in generated.source
    assert ".vector_lane_count = 4," in generated.source
    assert ".result_type_start = 0," in generated.source
    assert ".asm_result_types = kTestLowCoreAsmResultTypes," in generated.source


def test_generator_emits_partial_multi_result_value_type_recipe() -> None:
    base = TEST_LOW_ADD_I32_DESCRIPTOR
    descriptor = replace(
        base,
        operands=(
            base.operands[0],
            replace(base.operands[0], field_name="carry"),
            *base.operands[1:],
        ),
        asm_forms=(
            AsmForm(
                results=("dst", "carry"),
                operands=("lhs", "rhs"),
                result_value_types=(
                    AsmResultValueType(ScalarTypeKind.I32),
                    None,
                ),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    compiled = compiler.compile_descriptor_set(descriptor_set)
    generated = generate_descriptor_set(descriptor_set)

    assert compiled.asm_table_storage.result_types == [
        AsmResultValueType(ScalarTypeKind.I32),
        None,
    ]
    assert ".kind = LOOM_LOW_ASM_RESULT_TYPE_KIND_SCALAR," in generated.source
    assert ".kind = LOOM_LOW_ASM_RESULT_TYPE_KIND_NONE," in generated.source


def test_generator_rejects_misaligned_asm_result_value_types() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(
            AsmForm(
                results=("dst",),
                operands=("lhs", "rhs"),
                result_value_types=(
                    AsmResultValueType(ScalarTypeKind.I32),
                    AsmResultValueType(ScalarTypeKind.I32),
                ),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' asm form 'test.add.i32' has 2 result value types for 1 results"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_empty_asm_result_value_type_recipe() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(
            AsmForm(
                results=("dst",),
                operands=("lhs", "rhs"),
                result_value_types=(None,),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' asm form 'test.add.i32' has an empty result value type recipe"),
    ):
        generate_descriptor_set(descriptor_set)


@pytest.mark.parametrize("lane_count", [-1, 2**16])
def test_asm_result_value_type_rejects_lane_count_outside_u16(
    lane_count: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="asm result vector lane count must fit u16",
    ):
        AsmResultValueType(ScalarTypeKind.I32, lane_count)


def test_asm_result_value_type_requires_scalar_type_kind() -> None:
    with pytest.raises(
        ValueError,
        match="asm result element type must be a ScalarTypeKind",
    ):
        AsmResultValueType(5)  # type: ignore[arg-type]


def test_generator_rejects_exact_type_for_tied_asm_result() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        constraints=(Constraint(ConstraintKind.TIED, 0, 1),),
        asm_forms=(
            AsmForm(
                results=("dst",),
                operands=("lhs", "rhs"),
                result_value_types=(AsmResultValueType(ScalarTypeKind.I32),),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' asm form 'test.add.i32' result 0 is operand-inferred and must use the exact operand type"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_accepts_exact_type_for_same_register_value_type_result() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        constraints=(Constraint(ConstraintKind.SAME_REGISTER_VALUE_TYPE, 0, 1),),
        asm_forms=(
            AsmForm(
                results=("dst",),
                operands=("lhs", "rhs"),
                result_value_types=(AsmResultValueType(ScalarTypeKind.I32),),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    generated = generate_descriptor_set(descriptor_set)

    assert "LOOM_LOW_CONSTRAINT_KIND_SAME_REGISTER_VALUE_TYPE" in generated.source
    assert "LOOM_LOW_ASM_RESULT_TYPE_KIND_SCALAR" in generated.source


@pytest.mark.parametrize("kind", [ConstraintKind.SAME_REGISTER_VALUE_TYPE, ConstraintKind.SAME_REGISTER_CLASS])
def test_generator_accepts_register_type_relation_between_operands(kind: ConstraintKind) -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        constraints=(Constraint(kind, 1, 2),),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    generated = generate_descriptor_set(descriptor_set)

    assert kind.value in generated.source


@pytest.mark.parametrize("kind", [ConstraintKind.SAME_REGISTER_VALUE_TYPE, ConstraintKind.SAME_REGISTER_CLASS])
def test_generator_rejects_register_type_relation_without_rhs(kind: ConstraintKind) -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        constraints=(Constraint(kind, 0),),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape(f"descriptor 'test.add.i32' {kind.name.lower().replace('_', '-')} constraint 0 requires an rhs operand"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_low_const_with_no_result() -> None:
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        operands=(),
        asm_forms=(AsmForm(),),
        constraints=(),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' uses low.const but declares 0 results instead of exactly one"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_low_const_with_packet_operand() -> None:
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        operands=(
            TEST_LOW_CONST_I32_DESCRIPTOR.operands[0],
            TEST_LOW_ADD_I32_DESCRIPTOR.operands[1],
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' uses low.const but declares packet operands"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_accepts_low_const_with_implicit_schedule_state() -> None:
    result = TEST_LOW_CONST_I32_DESCRIPTOR.operands[0]
    schedule_state = replace(
        result,
        field_name="exec_in",
        role=OperandRole.IMPLICIT,
        flags=(
            OperandFlag.IMPLICIT,
            OperandFlag.STATE_READ,
            OperandFlag.SCHEDULE_ONLY_STATE,
        ),
    )
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        operands=(result, schedule_state),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    generate_descriptor_set(descriptor_set)


def test_generator_rejects_effectful_low_const() -> None:
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        constraints=(),
        effects=(Effect(EffectKind.CONVERGENT),),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' uses low.const but declares effects"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_low_const_asm_operand() -> None:
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        asm_forms=(AsmForm(results=("dst",), operands=("dst",)),),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' low.const asm form 'test.const.i32' must expose exactly one result and no operands"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_accepts_native_cond_branch() -> None:
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(TEST_LOW_NATIVE_COND_BR_I32_DESCRIPTOR,),
    )

    generated = generate_descriptor_set(descriptor_set)

    assert ".op_kind = LOOM_LOW_DESCRIPTOR_OP_KIND_COND_BR," in generated.source


def test_terminator_cannot_carry_a_positive_outgoing_effect_delay() -> None:
    branch = TEST_LOW_NATIVE_COND_BR_I32_DESCRIPTOR
    effect = replace(branch.effects[0], producer_event="test.memory.write", consumer_event="test.memory.read")
    spec = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(replace(branch, effects=(effect,)),))
    with pytest.raises(ValueError, match=r"cannot delay a successor with effect event 'test\.memory\.write'"):
        compiler.compile_descriptor_set(spec)


@pytest.mark.parametrize(
    ("descriptor", "message"),
    [
        (
            replace(
                TEST_LOW_NATIVE_COND_BR_I32_DESCRIPTOR,
                operands=(
                    TEST_LOW_ADD_I32_DESCRIPTOR.operands[0],
                    *TEST_LOW_NATIVE_COND_BR_I32_DESCRIPTOR.operands,
                ),
            ),
            "uses low.op.cond_br but declares 1 results",
        ),
        (
            replace(
                TEST_LOW_NATIVE_COND_BR_I32_DESCRIPTOR,
                flags=(DescriptorFlag.SIDE_EFFECTING,),
            ),
            "without side-effecting and terminator flags",
        ),
        (
            replace(
                TEST_LOW_NATIVE_COND_BR_I32_DESCRIPTOR,
                effects=TEST_LOW_BARRIER_DESCRIPTOR.effects,
            ),
            "without exactly one control effect",
        ),
    ],
)
def test_generator_rejects_invalid_native_cond_branch(descriptor: Descriptor, message: str) -> None:
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(descriptor,),
    )

    with pytest.raises(ValueError, match=re.escape(message)):
        generate_descriptor_set(descriptor_set)


def test_generator_accepts_asm_form_implicit_packet_operand() -> None:
    base_descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    descriptor = replace(
        base_descriptor,
        operands=(
            base_descriptor.operands[0],
            replace(base_descriptor.operands[1], flags=(OperandFlag.IMPLICIT,)),
            *base_descriptor.operands[2:],
        ),
        asm_forms=(AsmForm(results=("dst",), operands=("lhs", "rhs")),),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    generated = generate_descriptor_set(descriptor_set)

    assert "LOOM_LOW_OPERAND_FLAG_IMPLICIT" in generated.source
    assert ".minimum_packet_operand_count = 2," in generated.source


def test_compiler_indexes_every_descriptor_source_value_role() -> None:
    base_descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    source_descriptor = replace(
        base_descriptor,
        key="test.source.coordinates",
        mnemonic="test.source.coordinates",
        semantic_tag="test.source.coordinates",
        operands=(
            replace(base_descriptor.operands[0], field_name="dst0"),
            replace(base_descriptor.operands[0], field_name="dst1"),
            replace(base_descriptor.operands[1], field_name="value"),
            replace(
                TEST_LOW_COND_BR_I32_DESCRIPTOR.operands[0],
                field_name="predicate",
            ),
            replace(
                TEST_LOW_WRITE_LOW16_I32_DESCRIPTOR.operands[1],
                field_name="hidden_resource",
                flags=(OperandFlag.IMPLICIT,),
            ),
            replace(
                TEST_LOW_STATE_ADD_SCHEDULE_STATE_DESCRIPTOR.operands[-1],
                field_name="target_state",
            ),
        ),
        constraints=(
            Constraint(ConstraintKind.TIED, 0, 2),
            Constraint(ConstraintKind.EARLY_CLOBBER, 1),
        ),
        asm_forms=(
            AsmForm(
                results=("dst0", "dst1"),
                operands=("value", "predicate", "hidden_resource"),
            ),
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(source_descriptor,),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)
    generated = generate_descriptor_set(descriptor_set)

    assert compiled.operand_source_value_indices == [0, 1, 0, 1, 2, None]
    assert ".source_value_index = 2," in generated.source
    assert ".source_value_index = LOOM_LOW_ID_NONE," in generated.source


@pytest.mark.parametrize(
    ("field_name", "role", "expected_binding"),
    [
        ("lhs", OperandRole.OPERAND, OperandSourceBinding.LHS),
        ("rhs", OperandRole.OPERAND, OperandSourceBinding.RHS),
        ("acc", OperandRole.OPERAND, OperandSourceBinding.ACCUMULATOR),
        (
            "sparse_metadata",
            OperandRole.OPERAND,
            OperandSourceBinding.SPARSE_METADATA,
        ),
        ("lhs_scale", OperandRole.OPERAND, OperandSourceBinding.LHS_SCALE),
        ("rhs_scale", OperandRole.OPERAND, OperandSourceBinding.RHS_SCALE),
        ("value", OperandRole.OPERAND, OperandSourceBinding.NONE),
        ("lhs", OperandRole.RESULT, OperandSourceBinding.NONE),
    ],
)
def test_operand_source_binding_uses_canonical_field_names(field_name: str, role: OperandRole, expected_binding: OperandSourceBinding) -> None:
    assert operand_source_binding(field_name, role) is expected_binding


def test_generator_compiles_canonical_operand_source_bindings() -> None:
    generated = generate_descriptor_set(TEST_LOW_CORE_DESCRIPTOR_SET)

    assert ".source_binding = LOOM_LOW_OPERAND_SOURCE_BINDING_LHS," in generated.source
    assert ".source_binding = LOOM_LOW_OPERAND_SOURCE_BINDING_RHS," in generated.source
    assert ".source_binding = LOOM_LOW_OPERAND_SOURCE_BINDING_NONE," in generated.source


def test_generator_rejects_ambiguous_asm_mnemonics() -> None:
    first = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(AsmForm(mnemonic="dup", results=("dst",), operands=("lhs", "rhs")),),
    )
    second = replace(
        TEST_LOW_MUL_I32_DESCRIPTOR,
        asm_forms=(AsmForm(mnemonic="dup", results=("dst",), operands=("lhs", "rhs")),),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(first, second))

    with pytest.raises(
        ValueError,
        match=re.escape("asm mnemonic 'dup' is ambiguous between descriptors 'test.add.i32' and 'test.mul.i32'"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_asm_form_unknown_immediate_field() -> None:
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        asm_forms=(AsmForm(results=("dst",), immediates=(AsmImmediate("missing"),)),),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' asm form 'test.const.i32' immediate references unknown immediate field 'missing'"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_duplicate_asm_immediate_name() -> None:
    descriptor = replace(
        TEST_LOW_COND_BR_I32_DESCRIPTOR,
        asm_forms=(
            AsmForm(
                operands=("cond",),
                immediates=(
                    AsmImmediate("true_block", name="target"),
                    AsmImmediate("false_block", name="target"),
                ),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.cond_br.i32' asm form 'test.cond_br.i32' uses immediate name 'target' more than once"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_asm_form_without_mnemonic() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        mnemonic=None,
        asm_forms=(AsmForm(results=("dst",), operands=("lhs", "rhs")),),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' asm form must specify a mnemonic because the descriptor has no default mnemonic"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_empty_asm_form_mnemonic() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(AsmForm(mnemonic="", results=("dst",), operands=("lhs", "rhs")),),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' asm form specifies an empty mnemonic"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_derives_descriptor_asm_form_native_assembly_mnemonic() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(
            AsmForm(
                mnemonic="test.add.i32_low",
                native_assembly_mnemonic="test.add.i32",
                results=("dst",),
                operands=("lhs", "rhs"),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    compiled = compiler.compile_descriptor_set(descriptor_set)
    generated = generate_descriptor_set(descriptor_set)

    assert len(compiled.asm_forms) == 1
    asm_form = compiled.asm_forms[0]
    assert asm_form.mnemonic == "test.add.i32_low"
    assert asm_form.native_assembly_mnemonic == "test.add.i32"
    _assert_emitted_string_reference(generated.source, compiled.string_pool, "mnemonic_string_ref", asm_form.mnemonic_label)
    assert asm_form.native_assembly_mnemonic_label is not None
    assert "native_assembly_mnemonic_string_ref" not in generated.source
    assert ".native_mnemonic_data = 0," in generated.source
    assert "LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_MNEMONIC_DESCRIPTOR" in generated.source
    assert ".asm_native_mnemonic_string_refs" not in generated.source


def test_generator_derives_prefix_asm_form_native_assembly_mnemonic() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(
            AsmForm(
                mnemonic="test.add.i32_low",
                native_assembly_mnemonic="test.add",
                results=("dst",),
                operands=("lhs", "rhs"),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    generated = generate_descriptor_set(descriptor_set)

    assert ".native_mnemonic_data = 8," in generated.source
    assert "LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_MNEMONIC_FORM_PREFIX" in generated.source
    assert ".asm_native_mnemonic_string_refs" not in generated.source


def test_generator_pools_explicit_asm_form_native_assembly_mnemonics() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(
            AsmForm(
                mnemonic="test.add.i32_low",
                native_assembly_mnemonic="native.add.i32",
                results=("dst",),
                operands=("lhs", "rhs"),
            ),
            AsmForm(
                mnemonic="test.add.i32_alias",
                native_assembly_mnemonic="native.add.i32",
                results=("dst",),
                operands=("lhs", "rhs"),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    compiled = compiler.compile_descriptor_set(descriptor_set)
    generated = generate_descriptor_set(descriptor_set)

    assert len(compiled.asm_table_storage.native_mnemonic_labels) == 1
    assert generated.source.count(".native_mnemonic_data = 1,") == 1
    string_ref_symbol = _emitted_table_symbol(generated.source, "asm_native_mnemonic_string_refs")
    string_ref_initializer = _emitted_initializer(
        generated.source,
        f"static const loom_string_ref_t {string_ref_symbol}[] = {{",
    )
    native_label = compiled.asm_forms[0].native_assembly_mnemonic_label
    assert native_label is not None
    assert compiled.string_pool.ref(native_label) in string_ref_initializer
    assert len(string_ref_initializer.splitlines()[1:]) == 1
    assert f".asm_native_mnemonic_count = IREE_ARRAYSIZE({string_ref_symbol})," in generated.source


def test_generator_rejects_more_than_255_explicit_native_assembly_mnemonics() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=tuple(
            AsmForm(
                mnemonic=f"test.add.i32_alias_{ordinal}",
                native_assembly_mnemonic=f"native.add.i32_{ordinal}",
                results=("dst",),
                operands=("lhs", "rhs"),
            )
            for ordinal in range(256)
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(ValueError, match="asm native mnemonic count does not fit u8"):
        compiler.compile_descriptor_set(descriptor_set)


def test_generator_emits_asm_form_native_assembly_values() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(
            AsmForm(
                mnemonic="test.add.i32.native",
                native_assembly_mnemonic="test.add.i32",
                results=("dst",),
                operands=("lhs", "rhs"),
                native_assembly_values=(
                    NativeAsmValue(NativeAsmValueKind.RESULT, field_name="dst"),
                    NativeAsmValue(NativeAsmValueKind.OPERAND, field_name="lhs"),
                    NativeAsmValue(NativeAsmValueKind.LITERAL, literal="literal"),
                    NativeAsmValue(NativeAsmValueKind.OPERAND, field_name="rhs"),
                    NativeAsmValue(
                        NativeAsmValueKind.MODIFIER_LITERAL,
                        literal="modifier:1",
                    ),
                ),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    compiled = compiler.compile_descriptor_set(descriptor_set)
    generated = generate_descriptor_set(descriptor_set)

    assert "static const loom_low_native_asm_value_t kTestLowCoreNativeAsmValues[]" in generated.source
    assert ".native_assembly_value_count = 5," in generated.source
    assert ".native_asm_values = kTestLowCoreNativeAsmValues," in generated.source
    assert "LOOM_LOW_NATIVE_ASM_VALUE_KIND_RESULT" in generated.source
    assert "LOOM_LOW_NATIVE_ASM_VALUE_KIND_LITERAL" in generated.source
    assert "LOOM_LOW_NATIVE_ASM_VALUE_KIND_MODIFIER_LITERAL" in generated.source
    literal_values = [value for value in compiled.asm_forms[0].native_assembly_values if value.literal is not None]
    assert [value.literal for value in literal_values] == ["literal", "modifier:1"]
    for value in literal_values:
        assert value.literal_label is not None
        _assert_emitted_string_reference(generated.source, compiled.string_pool, "literal_string_ref", value.literal_label)


def test_generator_emits_native_register_part_values() -> None:
    descriptor = replace(
        TEST_LOW_WRITE_LOW16_I32_DESCRIPTOR,
        asm_forms=(
            AsmForm(
                results=("dst",),
                operands=("address",),
                native_assembly_values=(
                    NativeAsmValue(
                        NativeAsmValueKind.REGISTER_PART,
                        field_name="dst",
                    ),
                    NativeAsmValue(
                        NativeAsmValueKind.OPERAND,
                        field_name="address",
                    ),
                ),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    generated = generate_descriptor_set(descriptor_set)

    assert "LOOM_LOW_NATIVE_ASM_VALUE_KIND_REGISTER_PART" in generated.source


def test_generator_emits_target_native_asm_immediate_values() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        immediates=(
            Immediate(
                "delay",
                ImmediateKind.UNSIGNED,
                bit_width=16,
                unsigned_max=0x07FF,
            ),
        ),
        asm_forms=(
            AsmForm(
                results=("dst",),
                operands=("lhs", "rhs"),
                native_assembly_values=(
                    NativeAsmValue(
                        NativeAsmValueKind.IMMEDIATE_TARGET_FORMAT,
                        field_name="delay",
                        literal="delay_bits",
                        bit_width=16,
                        target_format_id=1,
                    ),
                ),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    compiled = compiler.compile_descriptor_set(descriptor_set)
    generated = generate_descriptor_set(descriptor_set)

    assert "LOOM_LOW_NATIVE_ASM_VALUE_KIND_IMMEDIATE_TARGET_FORMAT" in generated.source
    assert ".index = 0," in generated.source
    assert ".bit_width = 16," in generated.source
    assert ".target_format_id = 1," in generated.source
    native_value = compiled.asm_forms[0].native_assembly_values[0]
    assert native_value.literal == "delay_bits"
    assert native_value.literal_label is not None
    _assert_emitted_string_reference(generated.source, compiled.string_pool, "literal_string_ref", native_value.literal_label)


def test_generator_rejects_target_native_asm_immediate_oversized_bit_width() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        immediates=(
            Immediate(
                "delay",
                ImmediateKind.UNSIGNED,
                bit_width=16,
                unsigned_max=0x07FF,
            ),
        ),
        asm_forms=(
            AsmForm(
                results=("dst",),
                operands=("lhs", "rhs"),
                native_assembly_values=(
                    NativeAsmValue(
                        NativeAsmValueKind.IMMEDIATE_TARGET_FORMAT,
                        field_name="delay",
                        bit_width=256,
                        target_format_id=1,
                    ),
                ),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' asm form 'test.add.i32' native target-format immediate 'delay' bit width must be in [0, 255]"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_target_native_asm_immediate_missing_format() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        immediates=(
            Immediate(
                "delay",
                ImmediateKind.UNSIGNED,
                bit_width=16,
                unsigned_max=0x07FF,
            ),
        ),
        asm_forms=(
            AsmForm(
                results=("dst",),
                operands=("lhs", "rhs"),
                native_assembly_values=(
                    NativeAsmValue(
                        NativeAsmValueKind.IMMEDIATE_TARGET_FORMAT,
                        field_name="delay",
                    ),
                ),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' asm form 'test.add.i32' native target-format immediate 'delay' target format must be in [1, 255]"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_native_asm_form_unknown_operand_field() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(
            AsmForm(
                results=("dst",),
                operands=("lhs", "rhs"),
                native_assembly_values=(NativeAsmValue(NativeAsmValueKind.OPERAND, field_name="missing"),),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' asm form 'test.add.i32' native operand references unknown operand field 'missing'"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_native_asm_form_unknown_immediate_field() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(
            AsmForm(
                results=("dst",),
                operands=("lhs", "rhs"),
                native_assembly_values=(NativeAsmValue(NativeAsmValueKind.IMMEDIATE_I64, field_name="missing"),),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' asm form 'test.add.i32' native immediate references unknown immediate field 'missing'"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_empty_asm_form_native_assembly_mnemonic() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(
            AsmForm(
                native_assembly_mnemonic="",
                results=("dst",),
                operands=("lhs", "rhs"),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' asm form 'test.add.i32' has an empty native assembly mnemonic"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_redundant_asm_form_native_assembly_mnemonic() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        asm_forms=(
            AsmForm(
                native_assembly_mnemonic="test.add.i32",
                results=("dst",),
                operands=("lhs", "rhs"),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' asm form 'test.add.i32' repeats its low asm mnemonic as a native assembly override"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_missing_schedule_resource() -> None:
    bad_resource_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, resources=())

    with pytest.raises(
        ValueError,
        match=re.escape("schedule class 'test.scalar.alu' references unknown resource 'test.scalar'"),
    ):
        generate_descriptor_set(
            bad_resource_set,
            DescriptorAllowlist(keys=("test.add.i32",)),
        )


def test_generator_derives_minimum_issue_cycles_from_resource_pressure() -> None:
    scalar_resource = replace(TEST_LOW_CORE_DESCRIPTOR_SET.resources[0], capacity_per_cycle=2)
    vector_resource = replace(TEST_LOW_CORE_DESCRIPTOR_SET.resources[1], capacity_per_cycle=4)
    scalar_schedule = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes[1],
        issue_uses=(
            IssueUse(scalar_resource.name, cycles=3, units=1),
            IssueUse(scalar_resource.name, cycles=2, units=2, stage=3),
            IssueUse(vector_resource.name, cycles=3, units=4),
        ),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        resources=(scalar_resource, vector_resource),
        schedule_classes=(scalar_schedule,),
        descriptors=(TEST_LOW_ADD_I32_DESCRIPTOR,),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)
    generated = generate_descriptor_set(descriptor_set)

    # The scalar resource requires ceil((3*1 + 2*2) / 2) = 4 cycles.
    # The independent vector resource requires only 3, so resources are not
    # incorrectly serialized by summing their individual lower bounds.
    assert compiled.schedule_rows[0]["minimum_issue_cycles"] == 4
    assert ".minimum_issue_cycles = 4," in generated.source
    # Calendar storage depends on the furthest stage, not throughput cycles.
    assert [(row.slot_start, row.slot_mask) for row in compiled.resource_calendars] == [(0, 7), (8, 3)]
    assert compiled.resource_calendar_slot_count == 12
    assert compiled.resource_calendar_lookback_cycles == 0


@pytest.mark.parametrize("alias_group", [0, 7, 8])
@pytest.mark.parametrize("kind", list(IssueUseKind))
@pytest.mark.parametrize("second_stage", [0, 2, 9])
def test_generator_counts_only_additive_demand_by_contention_group(alias_group: int, kind: IssueUseKind, second_stage: int) -> None:
    resource = replace(TEST_LOW_CORE_DESCRIPTOR_SET.resources[0], capacity_per_cycle=2, contention_group_id=7)
    alias = replace(resource, name="test.alias", contention_group_id=alias_group)
    schedule = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes[1],
        issue_uses=(
            IssueUse(resource.name, cycles=3, units=1, kind=kind),
            IssueUse(alias.name, cycles=3, units=1, stage=second_stage, kind=kind),
        ),
    )
    compiled = compiler.compile_descriptor_set(replace(TEST_LOW_CORE_DESCRIPTOR_SET, resources=(resource, alias), schedule_classes=(schedule,), descriptors=(TEST_LOW_ADD_I32_DESCRIPTOR,)))

    # Overlap and stage gaps do not change additive demand. Separate resources
    # each need ceil(3 / 2) cycles; aliases jointly need ceil(6 / 2).
    expected = (3 if alias_group == 7 else 2) if kind == IssueUseKind.REQUIRED else 0
    assert compiled.schedule_rows[0]["minimum_issue_cycles"] == expected


@pytest.mark.parametrize("reservation_stage", [0, 3, 65535])
def test_generator_reservations_do_not_inflate_required_demand(reservation_stage: int) -> None:
    resource = replace(TEST_LOW_CORE_DESCRIPTOR_SET.resources[0], capacity_per_cycle=2)
    reservation = IssueUse(resource.name, cycles=5, units=1, stage=reservation_stage, kind=IssueUseKind.RESERVED)
    schedule = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes[1],
        issue_uses=(reservation, IssueUse(resource.name, cycles=3, units=1), reservation),
        latency_cycles=100,
        schedule_distance_cycles=100,
        minimum_issue_separation_cycles=100,
    )
    compiled = compiler.compile_descriptor_set(replace(TEST_LOW_CORE_DESCRIPTOR_SET, resources=(resource,), schedule_classes=(schedule,), descriptors=(TEST_LOW_ADD_I32_DESCRIPTOR,)))
    assert compiled.schedule_rows[0]["minimum_issue_cycles"] == 2


def test_generator_empty_resource_demand_has_zero_issue_cycles() -> None:
    compiled = compiler.compile_descriptor_set(TEST_LOW_CORE_DESCRIPTOR_SET, DescriptorAllowlist(keys=(TEST_LOW_CONST_I32_DESCRIPTOR.key,)))
    assert compiled.schedule_classes[0].issue_uses == ()
    assert compiled.schedule_rows[0]["minimum_issue_cycles"] == 0


def test_generator_shares_resource_calendar_horizons() -> None:
    schedule_classes = tuple(
        replace(schedule, issue_uses=(IssueUse("test.shared_b", cycles=3, units=1, stage=4),)) if schedule.name == "test.event.slow" else schedule
        for schedule in TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes
    )
    compiled = compiler.compile_descriptor_set(
        replace(TEST_LOW_CORE_DESCRIPTOR_SET, schedule_classes=schedule_classes),
        DescriptorAllowlist(keys=("test.event.fast.i32", "test.event.slow.i32")),
    )
    assert compiled.resource_calendars[compiled.resource_ids["test.shared_a"]] == compiled.resource_calendars[compiled.resource_ids["test.shared_b"]]
    assert compiled.resource_calendars[compiled.resource_ids["test.shared_a"]].slot_mask == 7
    assert compiled.resource_calendar_slot_count == 8


@pytest.mark.parametrize(("stage", "cycles", "slot_count"), [(0, 1, 1), (3, 2, 8), (65535, 2, 131072)])
def test_generator_bounds_resource_calendar_stage_and_duration(stage: int, cycles: int, slot_count: int) -> None:
    resource = TEST_LOW_CORE_DESCRIPTOR_SET.resources[0]
    schedule = replace(TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes[1], issue_uses=(IssueUse(resource.name, stage=stage, cycles=cycles, units=1),))
    compiled = compiler.compile_descriptor_set(replace(TEST_LOW_CORE_DESCRIPTOR_SET, resources=(resource,), schedule_classes=(schedule,), descriptors=(TEST_LOW_ADD_I32_DESCRIPTOR,)))
    assert compiled.resource_calendar_slot_count == slot_count
    assert compiled.resource_calendars[0].slot_start == 0
    assert compiled.resource_calendars[0].slot_mask == slot_count - 1


def test_generator_emits_compact_timing_event_tables() -> None:
    compiled = compiler.compile_descriptor_set(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        DescriptorAllowlist(
            keys=(
                "test.event.fast.i32",
                "test.event.consume.early.i32",
                "test.event.consume.late.i32",
            )
        ),
    )
    generated = generate_descriptor_set(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        DescriptorAllowlist(
            keys=(
                "test.event.fast.i32",
                "test.event.consume.early.i32",
                "test.event.consume.late.i32",
            )
        ),
    )

    assert [event.name for event in compiled.timing_events] == [
        "test.write.fast",
        "test.read.early",
        "test.read.late",
    ]
    assert [separation.minimum_issue_separation_cycles for separation in compiled.event_separations] == [0, -2, 3]
    assert "kTestLowCoreTimingEvents" in generated.source
    assert "kTestLowCoreEventSeparations" in generated.source
    assert ".minimum_issue_separation_cycles = -2," in generated.source
    assert ".separation_start = 0," in generated.source
    assert ".separation_count = 0," in generated.source
    assert ".separation_count = 1," in generated.source
    assert ".separation_count = 2," in generated.source
    assert ".maximum_issue_separation_cycles = 3," in generated.source
    assert compiled.resource_calendar_lookback_cycles == 2
    assert ".resource_calendar_lookback_cycles = 2," in generated.source


@pytest.mark.parametrize(
    ("delays", "expected_span"),
    [
        ((0, -1, 0, -2, 0, -3, 0, -4), (0, 8, 0)),
        ((-2, 0, 3, 0, 1, -1, 0, -3), (0, 8, 3)),
        ((2, -1, 0, 0, -2, 0, 0, -3), (0, 8, 2)),
        ((0, 0, -1, 0, 0, -2, 0, 4), (0, 8, 4)),
        ((1, 2, 3, 4, 5, 6, 7, 8), (0, 8, 8)),
    ],
)
def test_generator_retains_complete_signed_frontier_spans(delays: tuple[int, ...], expected_span: tuple[int, int, int]) -> None:
    events = TEST_LOW_CORE_DESCRIPTOR_SET.timing_events
    separations = tuple(EventSeparation(events[0].name, event.name, delay, ModelQuality.EXACT) for event, delay in zip(events, delays, strict=True))
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, event_separations=separations)
    compiled = compiler.compile_descriptor_set(descriptor_set)
    assert tuple(compiled.event_separations) == separations
    generated = generate_descriptor_set(descriptor_set)
    spans = re.findall(
        r"\.separation_start = (\d+),\s*\.separation_count = (\d+),\s*\.maximum_issue_separation_cycles = (\d+),",
        generated.source,
    )
    assert [tuple(map(int, span)) for span in spans] == [expected_span, *((0, 0, 0),) * (len(events) - 1)]


def test_generator_sizes_calendar_history_from_selected_event_rules() -> None:
    events = TEST_LOW_CORE_DESCRIPTOR_SET.timing_events
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        event_separations=(EventSeparation(events[0].name, events[3].name, -8, ModelQuality.EXACT),),
    )
    compiled = compiler.compile_descriptor_set(
        descriptor_set,
        DescriptorAllowlist(keys=("test.event.fast.i32", "test.event.consume.late.i32")),
    )
    assert compiled.resource_calendar_lookback_cycles == 8
    # The common resource's two-cycle forward horizon and eight-cycle issue
    # history occupy ten absolute cycles, rounded to sixteen ring slots.
    shared = compiled.resource_calendars[compiled.resource_ids["test.shared_a"]]
    assert shared.slot_mask == 15
    assert compiled.resource_calendars[compiled.resource_ids["test.shared_b"]] == shared
    assert compiled.resource_calendar_slot_count == 16

    # A view that does not expose the late-read endpoint has no historical
    # obligation and retains the two-slot forward-only resource calendar.
    forward = compiler.compile_descriptor_set(descriptor_set, DescriptorAllowlist(keys=("test.event.fast.i32",)))
    assert forward.resource_calendar_lookback_cycles == 0
    assert forward.resource_calendar_slot_count == 2


def test_generator_rejects_unrepresentable_history_storage() -> None:
    events = TEST_LOW_CORE_DESCRIPTOR_SET.timing_events
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        event_separations=(EventSeparation(events[0].name, events[3].name, -(2**31), ModelQuality.EXACT),),
    )
    with pytest.raises(ValueError, match="resource calendar slot count"):
        compiler.compile_descriptor_set(
            descriptor_set,
            DescriptorAllowlist(keys=("test.event.fast.i32", "test.event.consume.late.i32")),
        )


def test_generator_rejects_duplicate_schedule_resource() -> None:
    resource = TEST_LOW_CORE_DESCRIPTOR_SET.resources[0]
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        resources=(*TEST_LOW_CORE_DESCRIPTOR_SET.resources, resource),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' resource 'test.scalar' is duplicated"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_zero_schedule_resource_capacity() -> None:
    resources = tuple(replace(resource, capacity_per_cycle=0) if resource.name == "test.shared_a" else resource for resource in TEST_LOW_CORE_DESCRIPTOR_SET.resources)

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' resource 'test.shared_a' has zero per-cycle capacity"),
    ):
        generate_descriptor_set(replace(TEST_LOW_CORE_DESCRIPTOR_SET, resources=resources))


def test_generator_rejects_mismatched_contention_group_capacity() -> None:
    resources = tuple(replace(resource, capacity_per_cycle=3) if resource.name == "test.shared_b" else resource for resource in TEST_LOW_CORE_DESCRIPTOR_SET.resources)

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' resource 'test.shared_b' capacity 3 does not match contention group 1 capacity 2"),
    ):
        generate_descriptor_set(replace(TEST_LOW_CORE_DESCRIPTOR_SET, resources=resources))


def test_generator_rejects_duplicate_timing_event() -> None:
    timing_event = TEST_LOW_CORE_DESCRIPTOR_SET.timing_events[0]

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' timing event 'test.write.fast' is duplicated"),
    ):
        generate_descriptor_set(
            replace(
                TEST_LOW_CORE_DESCRIPTOR_SET,
                timing_events=(
                    *TEST_LOW_CORE_DESCRIPTOR_SET.timing_events,
                    timing_event,
                ),
            )
        )


def test_generator_rejects_unknown_event_separation_producer() -> None:
    separation = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET.event_separations[0],
        producer_event="test.missing",
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' event separation 'test.missing' -> 'test.read.early' references an unknown producer event"),
    ):
        generate_descriptor_set(
            replace(
                TEST_LOW_CORE_DESCRIPTOR_SET,
                event_separations=(
                    separation,
                    *TEST_LOW_CORE_DESCRIPTOR_SET.event_separations[1:],
                ),
            )
        )


def test_generator_rejects_unknown_event_separation_consumer() -> None:
    separation = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET.event_separations[0],
        consumer_event="test.missing",
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' event separation 'test.write.fast' -> 'test.missing' references an unknown consumer event"),
    ):
        generate_descriptor_set(
            replace(
                TEST_LOW_CORE_DESCRIPTOR_SET,
                event_separations=(
                    separation,
                    *TEST_LOW_CORE_DESCRIPTOR_SET.event_separations[1:],
                ),
            )
        )


def test_generator_rejects_duplicate_event_separation() -> None:
    separation = TEST_LOW_CORE_DESCRIPTOR_SET.event_separations[0]

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' event separation 'test.write.fast' -> 'test.read.early' is duplicated"),
    ):
        generate_descriptor_set(
            replace(
                TEST_LOW_CORE_DESCRIPTOR_SET,
                event_separations=(
                    *TEST_LOW_CORE_DESCRIPTOR_SET.event_separations,
                    separation,
                ),
            )
        )


def test_generator_rejects_out_of_range_event_separation() -> None:
    separation = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET.event_separations[0],
        minimum_issue_separation_cycles=1 << 31,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' event separation 'test.write.fast' -> 'test.read.early' minimum issue separation does not fit i32"),
    ):
        generate_descriptor_set(
            replace(
                TEST_LOW_CORE_DESCRIPTOR_SET,
                event_separations=(
                    separation,
                    *TEST_LOW_CORE_DESCRIPTOR_SET.event_separations[1:],
                ),
            )
        )


def test_generator_rejects_out_of_range_schedule_class_separation() -> None:
    schedule_classes = tuple(
        replace(
            schedule_class,
            minimum_issue_separation_cycles=-(1 << 31) - 1,
        )
        if schedule_class.name == "test.event.fast"
        else schedule_class
        for schedule_class in TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' schedule class 'test.event.fast' minimum issue separation does not fit i32"),
    ):
        generate_descriptor_set(
            replace(
                TEST_LOW_CORE_DESCRIPTOR_SET,
                schedule_classes=schedule_classes,
            )
        )


def test_generator_rejects_out_of_range_schedule_distance() -> None:
    schedule_classes = tuple(
        replace(schedule_class, schedule_distance_cycles=1 << 16) if schedule_class.name == "test.event.fast" else schedule_class for schedule_class in TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' schedule class 'test.event.fast' schedule distance does not fit u16"),
    ):
        generate_descriptor_set(
            replace(
                TEST_LOW_CORE_DESCRIPTOR_SET,
                schedule_classes=schedule_classes,
            )
        )


def test_generator_rejects_issue_use_exceeding_resource_capacity() -> None:
    schedule_classes = tuple(
        replace(
            schedule_class,
            issue_uses=(replace(schedule_class.issue_uses[0], units=3),),
        )
        if schedule_class.name == "test.event.fast"
        else schedule_class
        for schedule_class in TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' schedule class 'test.event.fast' consumes 3 units of resource 'test.shared_a' with capacity 2"),
    ):
        generate_descriptor_set(
            replace(
                TEST_LOW_CORE_DESCRIPTOR_SET,
                schedule_classes=schedule_classes,
            )
        )


def test_generator_rejects_aggregate_issue_use_exceeding_shared_capacity() -> None:
    schedule_classes = tuple(
        replace(
            schedule_class,
            issue_uses=(
                schedule_class.issue_uses[0],
                schedule_class.issue_uses[0],
                schedule_class.issue_uses[0],
            ),
        )
        if schedule_class.name == "test.event.fast"
        else schedule_class
        for schedule_class in TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' schedule class 'test.event.fast' consumes 3 units from group:1 at relative cycle 0, exceeding capacity 2"),
    ):
        generate_descriptor_set(
            replace(
                TEST_LOW_CORE_DESCRIPTOR_SET,
                schedule_classes=schedule_classes,
            )
        )


def test_generator_allows_overlapping_resource_reservations() -> None:
    schedule_classes = tuple(
        replace(
            schedule_class,
            issue_uses=tuple(
                replace(issue_use, kind=IssueUseKind.RESERVED)
                for issue_use in (
                    schedule_class.issue_uses[0],
                    schedule_class.issue_uses[0],
                    schedule_class.issue_uses[0],
                )
            ),
        )
        if schedule_class.name == "test.event.fast"
        else schedule_class
        for schedule_class in TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes
    )

    generate_descriptor_set(
        replace(
            TEST_LOW_CORE_DESCRIPTOR_SET,
            schedule_classes=schedule_classes,
        )
    )


def test_generator_rejects_required_uses_overlapping_a_reservation() -> None:
    schedule_classes = tuple(
        replace(
            schedule_class,
            issue_uses=(
                schedule_class.issue_uses[0],
                schedule_class.issue_uses[0],
                replace(
                    schedule_class.issue_uses[0],
                    kind=IssueUseKind.RESERVED,
                ),
            ),
        )
        if schedule_class.name == "test.event.fast"
        else schedule_class
        for schedule_class in TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' schedule class 'test.event.fast' consumes 3 units from group:1 at relative cycle 0, exceeding capacity 2"),
    ):
        generate_descriptor_set(
            replace(
                TEST_LOW_CORE_DESCRIPTOR_SET,
                schedule_classes=schedule_classes,
            )
        )


def test_generator_rejects_invalid_issue_use_kind() -> None:
    schedule_classes = tuple(
        replace(
            schedule_class,
            issue_uses=(
                replace(
                    schedule_class.issue_uses[0],
                    kind=cast(IssueUseKind, "invalid"),
                ),
            ),
        )
        if schedule_class.name == "test.event.fast"
        else schedule_class
        for schedule_class in TEST_LOW_CORE_DESCRIPTOR_SET.schedule_classes
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor set 'test.low.core' schedule class 'test.event.fast' has invalid issue-use kind 'invalid'"),
    ):
        generate_descriptor_set(
            replace(
                TEST_LOW_CORE_DESCRIPTOR_SET,
                schedule_classes=schedule_classes,
            )
        )


def test_generator_rejects_unknown_operand_timing_event() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        operands=(
            replace(
                TEST_LOW_ADD_I32_DESCRIPTOR.operands[0],
                write_event="test.missing",
            ),
            *TEST_LOW_ADD_I32_DESCRIPTOR.operands[1:],
        ),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' operand 'dst' write references unknown timing event 'test.missing'"),
    ):
        generate_descriptor_set(replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,)))


def test_generator_rejects_unknown_effect_endpoint_event() -> None:
    descriptor = next(descriptor for descriptor in TEST_LOW_CORE_DESCRIPTOR_SET.descriptors if descriptor.key == "test.event.memory.read.i32")
    descriptor = replace(
        descriptor,
        effects=(replace(descriptor.effects[0], producer_event="test.missing"),),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.event.memory.read.i32' effect 0 producer references unknown timing event 'test.missing'"),
    ):
        generate_descriptor_set(replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,)))


def test_generator_emits_enum_immediate_domains() -> None:
    domain = EnumDomain(
        "test.condition",
        values=(EnumValue("ne", 1), EnumValue("eq", 0)),
    )
    enum_immediate = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR.immediates[0],
        kind=ImmediateKind.ENUM,
        enum_domain="test.condition",
    )
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(enum_immediate,),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        enum_domains=(domain,),
        descriptors=(descriptor,),
    )

    compiled = compiler.compile_descriptor_set(descriptor_set)
    generated = generate_descriptor_set(descriptor_set)

    assert "loom_low_enum_domain_t" in generated.source
    assert compiled.enum_domains == [domain]
    assert [(value.token, value.value) for value in compiled.enum_values] == [
        ("eq", 0),
        ("ne", 1),
    ]
    _assert_emitted_string_reference(generated.source, compiled.string_pool, "name_string_ref", "enum_domain_test.condition")
    for value in compiled.enum_values:
        _assert_emitted_string_reference(generated.source, compiled.string_pool, "token_string_ref", f"enum_value_{domain.name}_{value.token}")


def test_generator_rejects_missing_enum_immediate_domain() -> None:
    enum_immediate = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR.immediates[0],
        kind=ImmediateKind.ENUM,
        enum_domain=None,
    )
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(enum_immediate,),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' enum immediate 'i32_value' has no enum domain"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_unknown_enum_immediate_domain() -> None:
    enum_immediate = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR.immediates[0],
        kind=ImmediateKind.ENUM,
        enum_domain="missing",
    )
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(enum_immediate,),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' enum immediate 'i32_value' references unknown enum domain 'missing'"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_non_enum_immediate_domain() -> None:
    enum_immediate = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR.immediates[0],
        enum_domain="test.condition",
    )
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(enum_immediate,),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' non-enum immediate 'i32_value' references enum domain 'test.condition'"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_emits_defaulted_immediate() -> None:
    immediate = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR.immediates[0],
        flags=(ImmediateFlag.DEFAULT_VALUE,),
        default_value=7,
    )
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(immediate,),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    generated = generate_descriptor_set(descriptor_set)

    assert "LOOM_LOW_IMMEDIATE_FLAG_DEFAULT_VALUE" in generated.source
    assert ".default_value = INT64_C(7)" in generated.source


def test_generator_emits_immediate_value_step() -> None:
    immediate = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR.immediates[0],
        value_step=64,
    )
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(immediate,),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    generated = generate_descriptor_set(descriptor_set)

    assert ".value_step = UINT64_C(64)" in generated.source


def test_generator_rejects_zero_immediate_value_step() -> None:
    immediate = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR.immediates[0],
        value_step=0,
    )
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(immediate,),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' immediate 'i32_value' has zero value step"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_misaligned_immediate_default() -> None:
    immediate = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR.immediates[0],
        flags=(ImmediateFlag.DEFAULT_VALUE,),
        value_step=4,
        default_value=7,
    )
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(immediate,),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' immediate 'i32_value' default value is not a multiple of 4"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_default_without_default_flag() -> None:
    immediate = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR.immediates[0],
        default_value=7,
    )
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(immediate,),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' immediate 'i32_value' has a default value without the default-value flag"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_default_outside_unsigned_range() -> None:
    immediate = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR.immediates[0],
        kind=ImmediateKind.UNSIGNED,
        flags=(ImmediateFlag.DEFAULT_VALUE,),
        unsigned_max=3,
        default_value=4,
    )
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(immediate,),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' immediate 'i32_value' default value is out of unsigned range"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_default_outside_enum_domain() -> None:
    domain = EnumDomain(
        "test.condition",
        values=(EnumValue("ne", 1), EnumValue("eq", 0)),
    )
    immediate = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR.immediates[0],
        kind=ImmediateKind.ENUM,
        enum_domain="test.condition",
        flags=(ImmediateFlag.DEFAULT_VALUE,),
        default_value=7,
    )
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(immediate,),
    )
    descriptor_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        enum_domains=(domain,),
        descriptors=(descriptor,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' immediate 'i32_value' default value is not in enum domain 'test.condition'"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_missing_schedule_class() -> None:
    bad_descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        schedule_class=cast(str, None),
    )
    bad_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(bad_descriptor,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' has no schedule class"),
    ):
        generate_descriptor_set(bad_set)


def test_generator_rejects_result_after_operand() -> None:
    bad_descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        operands=(
            TEST_LOW_ADD_I32_DESCRIPTOR.operands[1],
            TEST_LOW_ADD_I32_DESCRIPTOR.operands[0],
        ),
    )
    bad_set = replace(
        TEST_LOW_CORE_DESCRIPTOR_SET,
        descriptors=(bad_descriptor,),
    )

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' has result operand 'dst' after non-result operands"),
    ):
        generate_descriptor_set(bad_set)


def test_generator_rejects_operand_result_role() -> None:
    destructive_result = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR.operands[0],
        role=OperandRole.OPERAND_RESULT,
    )
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        operands=(
            destructive_result,
            *TEST_LOW_ADD_I32_DESCRIPTOR.operands[1:],
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' operand 'dst' uses OPERAND_RESULT; use separate result and operand rows plus an explicit constraint"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_implicit_operand_without_implicit_flag() -> None:
    implicit_operand = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR.operands[1],
        role=OperandRole.IMPLICIT,
        flags=(),
    )
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        operands=(
            TEST_LOW_ADD_I32_DESCRIPTOR.operands[0],
            implicit_operand,
            *TEST_LOW_ADD_I32_DESCRIPTOR.operands[2:],
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' implicit operand 'lhs' must set the implicit flag"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_accepts_tied_duplicate_operand_encoding_field() -> None:
    base_descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    descriptor = replace(
        base_descriptor,
        operands=(
            replace(base_descriptor.operands[0], encoding_field_id=7),
            replace(base_descriptor.operands[1], encoding_field_id=7),
            *base_descriptor.operands[2:],
        ),
        constraints=(Constraint(ConstraintKind.TIED, 0, 1),),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    generated = generate_descriptor_set(descriptor_set)

    assert generated.source.count(".encoding_field_id = 7,") == 2
    assert ".kind = LOOM_LOW_CONSTRAINT_KIND_TIED," in generated.source


def test_generator_emits_operand_low_subset_address_map() -> None:
    base_descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    descriptor = replace(
        base_descriptor,
        operands=(
            replace(
                base_descriptor.operands[0],
                address_map_kind=OperandAddressMapKind.LOW_SUBSET,
                addressable_unit_count=16,
            ),
            *base_descriptor.operands[1:],
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    generated = generate_descriptor_set(descriptor_set)

    assert ".address_map_kind = LOOM_LOW_OPERAND_ADDRESS_MAP_LOW_SUBSET" in generated.source
    assert ".addressable_unit_count = 16" in generated.source


def test_generator_emits_operand_target_state_address_map() -> None:
    base_descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    descriptor = replace(
        base_descriptor,
        operands=(
            replace(
                base_descriptor.operands[0],
                address_map_kind=OperandAddressMapKind.TARGET_STATE,
                addressable_unit_count=256,
                address_state_slot=3,
            ),
            *base_descriptor.operands[1:],
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    generated = generate_descriptor_set(descriptor_set)

    assert ".address_map_kind = LOOM_LOW_OPERAND_ADDRESS_MAP_TARGET_STATE" in generated.source
    assert ".addressable_unit_count = 256" in generated.source
    assert ".address_state_slot = 3" in generated.source


def test_generator_rejects_target_state_address_map_without_slot() -> None:
    base_descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    descriptor = replace(
        base_descriptor,
        operands=(
            replace(
                base_descriptor.operands[0],
                address_map_kind=OperandAddressMapKind.TARGET_STATE,
                addressable_unit_count=256,
            ),
            *base_descriptor.operands[1:],
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(ValueError, match="target-state address map must set"):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_direct_address_map_with_unit_count() -> None:
    base_descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    descriptor = replace(
        base_descriptor,
        operands=(
            replace(base_descriptor.operands[0], addressable_unit_count=16),
            *base_descriptor.operands[1:],
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' operand 'dst' direct address map must not set an addressable unit count"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_bounded_address_map_without_unit_count() -> None:
    base_descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    descriptor = replace(
        base_descriptor,
        operands=(
            replace(
                base_descriptor.operands[0],
                address_map_kind=OperandAddressMapKind.LOW_SUBSET,
            ),
            *base_descriptor.operands[1:],
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' operand 'dst' bounded address map must set an addressable unit count"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_bounded_address_map_on_implicit_operand() -> None:
    base_descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    descriptor = replace(
        base_descriptor,
        operands=(
            base_descriptor.operands[0],
            replace(
                base_descriptor.operands[1],
                role=OperandRole.IMPLICIT,
                flags=(OperandFlag.IMPLICIT,),
                address_map_kind=OperandAddressMapKind.LOW_SUBSET,
                addressable_unit_count=1,
            ),
            *base_descriptor.operands[2:],
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' operand 'lhs' bounded address map must apply to an SSA value operand"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_bounded_address_map_smaller_than_operand() -> None:
    base_descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    descriptor = replace(
        base_descriptor,
        operands=(
            replace(
                base_descriptor.operands[0],
                unit_count=4,
                address_map_kind=OperandAddressMapKind.LOW_SUBSET,
                addressable_unit_count=2,
            ),
            *base_descriptor.operands[1:],
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' operand 'dst' bounded address map covers fewer units than the operand consumes"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_bounded_address_map_without_concrete_alt() -> None:
    base_descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    descriptor = replace(
        base_descriptor,
        operands=(
            replace(
                base_descriptor.operands[0],
                reg_alts=(RegClassAlt(None, flags=(RegClassAltFlag.IMMEDIATE,)),),
                address_map_kind=OperandAddressMapKind.LOW_SUBSET,
                addressable_unit_count=1,
            ),
            *base_descriptor.operands[1:],
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' operand 'dst' bounded address map requires a concrete register-class alternative"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_untied_duplicate_operand_encoding_field() -> None:
    base_descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    descriptor = replace(
        base_descriptor,
        operands=(
            replace(base_descriptor.operands[0], encoding_field_id=7),
            replace(base_descriptor.operands[1], encoding_field_id=7),
            *base_descriptor.operands[2:],
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' operands 'dst' and 'lhs' share encoding field id 7 without a tied constraint"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_operand_fixed_encoding_field_overlap() -> None:
    base_descriptor = TEST_LOW_ADD_I32_DESCRIPTOR
    descriptor = replace(
        base_descriptor,
        operands=(
            replace(base_descriptor.operands[0], encoding_field_id=7),
            *base_descriptor.operands[1:],
        ),
        encoding_field_values=(EncodingFieldValue(7, 0),),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' operand 'dst' shares fixed encoding field id 7"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_emits_sliced_immediate_encoding_rows() -> None:
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(
            Immediate(
                "i32_value",
                ImmediateKind.SIGNED,
                bit_width=32,
                encoding_slices=(
                    ImmediateEncodingSlice(7, 0, 16),
                    ImmediateEncodingSlice(8, 16, 16),
                ),
                signed_min=-(2**31),
                unsigned_max=(2**31) - 1,
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    generated = generate_descriptor_set(descriptor_set)

    assert "loom_low_immediate_encoding_slice_t" in generated.source
    assert ".encoding_slice_start = 0," in generated.source
    assert ".encoding_slice_count = 2," in generated.source
    assert ".encoding_field_id = 7," in generated.source
    assert ".source_bit_offset = 16," in generated.source
    assert ".signed_min = (-INT64_C(2147483648))," in generated.source


def test_generator_emits_disjoint_immediate_encoding_subfields() -> None:
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(
            Immediate(
                "low_flag",
                ImmediateKind.UNSIGNED,
                bit_width=1,
                encoding_field_id=7,
                encoding_field_bit_offset=0,
                unsigned_max=1,
            ),
            Immediate(
                "high_flag",
                ImmediateKind.UNSIGNED,
                bit_width=1,
                encoding_field_id=7,
                encoding_field_bit_offset=1,
                unsigned_max=1,
            ),
        ),
        asm_forms=(
            AsmForm(
                results=("dst",),
                immediates=(AsmImmediate("low_flag"), AsmImmediate("high_flag")),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    generated = generate_descriptor_set(descriptor_set)

    assert generated.source.count(".encoding_field_id = 7,") == 2
    assert ".encoding_subfield_offset = 1," in generated.source
    assert ".encoding_subfield_offset = 2," in generated.source


def test_generator_preserves_target_owned_shared_immediate_field() -> None:
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(
            Immediate(
                "first",
                ImmediateKind.UNSIGNED,
                bit_width=1,
                encoding_field_id=7,
                unsigned_max=1,
            ),
            Immediate(
                "second",
                ImmediateKind.UNSIGNED,
                bit_width=1,
                encoding_field_id=7,
                unsigned_max=1,
            ),
        ),
        asm_forms=(
            AsmForm(
                results=("dst",),
                immediates=(AsmImmediate("first"), AsmImmediate("second")),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    generated = generate_descriptor_set(descriptor_set)

    assert generated.source.count(".encoding_field_id = 7,") == 2


def test_generator_rejects_overlapping_immediate_encoding_subfields() -> None:
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(
            Immediate(
                "first",
                ImmediateKind.UNSIGNED,
                bit_width=2,
                encoding_field_id=7,
                encoding_field_bit_offset=0,
                unsigned_max=3,
            ),
            Immediate(
                "second",
                ImmediateKind.UNSIGNED,
                bit_width=1,
                encoding_field_id=7,
                encoding_field_bit_offset=1,
                unsigned_max=1,
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' immediate 'second' subfield overlaps another immediate in encoding field id 7"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_immediate_encoding_subfield_without_field() -> None:
    base_immediate = TEST_LOW_CONST_I32_DESCRIPTOR.immediates[0]
    descriptor = replace(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        immediates=(
            replace(
                base_immediate,
                bit_width=1,
                encoding_field_bit_offset=0,
                signed_min=0,
                unsigned_max=1,
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' immediate 'i32_value' has an encoding field bit offset without a direct encoding field"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_immediate_with_direct_and_sliced_encoding() -> None:
    base_descriptor = TEST_LOW_CONST_I32_DESCRIPTOR
    descriptor = replace(
        base_descriptor,
        immediates=(
            replace(
                base_descriptor.immediates[0],
                encoding_field_id=7,
                encoding_slices=(ImmediateEncodingSlice(8, 0, 32),),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' immediate 'i32_value' uses both direct and sliced encoding fields"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_accepts_scaled_sliced_immediate_encoding() -> None:
    base_descriptor = TEST_LOW_CONST_I32_DESCRIPTOR
    descriptor = replace(
        base_descriptor,
        immediates=(
            replace(
                base_descriptor.immediates[0],
                bit_width=34,
                value_step=4,
                encoding_slices=(
                    ImmediateEncodingSlice(7, 0, 16),
                    ImmediateEncodingSlice(8, 16, 16),
                ),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    generated = generate_descriptor_set(descriptor_set)

    assert ".value_step = UINT64_C(4)" in generated.source
    assert ".encoding_slice_count = 2," in generated.source


def test_generator_rejects_incomplete_sliced_immediate_encoding() -> None:
    base_descriptor = TEST_LOW_CONST_I32_DESCRIPTOR
    descriptor = replace(
        base_descriptor,
        immediates=(
            replace(
                base_descriptor.immediates[0],
                encoding_slices=(ImmediateEncodingSlice(7, 0, 16),),
            ),
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.const.i32' immediate 'i32_value' encoding slices cover 0xffff instead of 0xffffffff"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_absent_encoding_without_pseudo_flag() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        encoding_id=LOW_DESCRIPTOR_ENCODING_ID_NONE,
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' uses absent encoding id without the pseudo flag"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_pseudo_flag_with_target_encoding() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        flags=(
            *TEST_LOW_ADD_I32_DESCRIPTOR.flags,
            DescriptorFlag.PSEUDO,
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' uses the pseudo flag with a target encoding id"),
    ):
        generate_descriptor_set(descriptor_set)


def test_generator_rejects_pseudo_flag_with_target_encoding_format() -> None:
    descriptor = replace(
        TEST_LOW_ADD_I32_DESCRIPTOR,
        encoding_format_id=1,
        encoding_id=LOW_DESCRIPTOR_ENCODING_ID_NONE,
        flags=(
            *TEST_LOW_ADD_I32_DESCRIPTOR.flags,
            DescriptorFlag.PSEUDO,
        ),
    )
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))

    with pytest.raises(
        ValueError,
        match=re.escape("descriptor 'test.add.i32' uses the pseudo flag with a target encoding format id"),
    ):
        generate_descriptor_set(descriptor_set)


@pytest.mark.parametrize(("index", "effect"), [(0, OwnershipEffect.BORROW), (1, OwnershipEffect.OWNED)])
def test_instruction_ownership_requires_matching_ssa_role(index, effect):
    operands = list(TEST_LOW_ADD_I32_DESCRIPTOR.operands)
    operands[index] = replace(operands[index], ownership=effect)
    descriptor = replace(TEST_LOW_ADD_I32_DESCRIPTOR, operands=tuple(operands))
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(descriptor,))
    with pytest.raises(ValueError, match="ownership incompatible with its SSA role"):
        generate_descriptor_set(descriptor_set)


def test_numeric_descriptor_sets_omit_ownership_tables():
    descriptor_set = replace(TEST_LOW_CORE_DESCRIPTOR_SET, descriptors=(TEST_LOW_ADD_I32_DESCRIPTOR,))
    generated = generate_descriptor_set(descriptor_set)
    assert "OwnershipOffsets" not in generated.source
    assert "OwnershipEffects" not in generated.source
