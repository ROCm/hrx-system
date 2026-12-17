# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Shared AMDGPU descriptor vocabulary and builder helpers."""

from __future__ import annotations

import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from loom.target.arch.amdgpu.descriptor_overlay import (
    AMDGPU_D16_PARTIAL_REGISTER_ADDRESSABLE_UNIT_COUNT,
    AMDGPU_D16_PARTIAL_REGISTER_SIZE_REASON,
    AmdgpuDescriptorOverlay,
    AmdgpuEncodingFieldAllOnes,
    AmdgpuFixedEncodingValue,
    AmdgpuIgnoredOperandOverlay,
    AmdgpuImplicitOperandOverlay,
    AmdgpuOperandOverlay,
    AmdgpuOperandPredefinedValueRef,
    materialize_amdgpu_descriptor_overlays,
)
from loom.target.arch.amdgpu.encoding import (
    AMDGPU_ENCODING_FORMAT_DS,
    AMDGPU_ENCODING_FORMAT_FLAT,
    AMDGPU_ENCODING_FORMAT_MUBUF,
    AMDGPU_ENCODING_FORMAT_SOP1,
    AMDGPU_ENCODING_FORMAT_SOP1_LITERAL,
    AMDGPU_ENCODING_FORMAT_SOP2,
    AMDGPU_ENCODING_FORMAT_SOP2_LITERAL,
    AMDGPU_ENCODING_FORMAT_SOPP,
    AMDGPU_ENCODING_FORMAT_VBUFFER,
    AMDGPU_ENCODING_FORMAT_VDS,
    AMDGPU_ENCODING_FORMAT_VFLAT,
    AMDGPU_ENCODING_FORMAT_VGLOBAL,
    AMDGPU_ENCODING_FORMAT_VOP1,
    AMDGPU_ENCODING_FORMAT_VOP1_DPP,
    AMDGPU_ENCODING_FORMAT_VOP1_DPP8,
    AMDGPU_ENCODING_FORMAT_VOP1_DPP16,
    AMDGPU_ENCODING_FORMAT_VOP1_LITERAL,
    AMDGPU_ENCODING_FORMAT_VOP1_SDWA,
    AMDGPU_ENCODING_FORMAT_VOP2,
    AMDGPU_ENCODING_FORMAT_VOP2_DPP,
    AMDGPU_ENCODING_FORMAT_VOP2_DPP8,
    AMDGPU_ENCODING_FORMAT_VOP2_DPP16,
    AMDGPU_ENCODING_FORMAT_VOP2_LITERAL,
    AMDGPU_ENCODING_FORMAT_VOP3,
    AMDGPU_ENCODING_FORMAT_VOP3_DPP8,
    AMDGPU_ENCODING_FORMAT_VOP3_DPP16,
    AMDGPU_ENCODING_FORMAT_VOP3_LITERAL,
    AMDGPU_ENCODING_FORMAT_VOP3_SDST,
    AMDGPU_ENCODING_FORMAT_VOP3_SDST_DPP8,
    AMDGPU_ENCODING_FORMAT_VOP3P,
    AMDGPU_ENCODING_FORMAT_VOP3P_DPP8,
    AMDGPU_ENCODING_FORMAT_VOP3P_LITERAL,
    AMDGPU_ENCODING_FORMAT_VOP3PX2,
    AMDGPU_ENCODING_FORMAT_VOPC_DPP8,
    AMDGPU_ENCODING_FORMAT_VSCRATCH,
    amdgpu_encoding_field_id,
    amdgpu_encoding_field_name,
)
from loom.target.arch.amdgpu.isa_xml import (
    AmdgpuIsaFactSource,
    parse_amdgpu_isa_xml_path,
)
from loom.target.arch.amdgpu.target_info import (
    amdgpu_descriptor_set_info_by_generator_target,
    amdgpu_descriptor_set_ordinal,
    validate_amdgpu_descriptor_set_isa_xml,
)
from loom.target.low_descriptors import (
    LOW_DESCRIPTOR_ENCODING_ID_NONE,
    AsmForm,
    AsmImmediate,
    CEnum,
    Constraint,
    ConstraintKind,
    Descriptor,
    DescriptorAsmSurface,
    DescriptorCategory,
    DescriptorFlag,
    DescriptorOpKind,
    DescriptorSet,
    Effect,
    EffectFlag,
    EffectKind,
    EncodingFieldValue,
    EnumDomain,
    EnumValue,
    Hazard,
    HazardKind,
    Immediate,
    ImmediateEncodingSlice,
    ImmediateFlag,
    ImmediateKind,
    IssueUse,
    LatencyKind,
    MemorySpace,
    ModelQuality,
    NativeAsmValue,
    NativeAsmValueKind,
    Operand,
    OperandAddressMapKind,
    OperandFlag,
    OperandForm,
    OperandFormImmediateAction,
    OperandFormMatch,
    OperandFormMatchKind,
    OperandRole,
    RegClass,
    RegClassAlt,
    RegClassAltFlag,
    RegClassFlag,
    RegisterPart,
    Resource,
    ResourceFlag,
    ResourceKind,
    ScheduleClass,
    ScheduleClassFlag,
    SpillSlotSpace,
    StorageLease,
    StorageLeaseAttachment,
    StorageLeaseFlag,
    StorageLeaseKind,
    StorageLeaseReleaseScope,
)

from .matrix_schedule import (
    _AMDGPU_GFX9_4_GENERIC_MATRIX_TIMINGS,
    _AMDGPU_GFX942_MATRIX_TIMINGS,
    _AMDGPU_GFX950_MATRIX_TIMINGS,
    _amdgpu_mfma_has_qualified_timing,
    _AmdgpuMatrixTiming,
)

AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_DELAY_ALU = 1
AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_SCALE_SEL = 2
AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_DPP_CTRL = 3
AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_DPP_BANK_MASK = 4
AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_NAMED_BIT_LIST = 5
AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_NAMED_I64 = 6
AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_NAMED_FLAG = 7
AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_GFX12_SCOPE = 8
AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_GFX12_LOAD_TEMPORAL = 9
AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_REQUIRED_NAMED_I64 = 10
AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_DPP8 = 11
AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_GFX12_STORE_TEMPORAL = 12
AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_GFX12_ATOMIC_TEMPORAL = 13

_REG_SGPR = "amdgpu.sgpr"
_REG_VGPR = "amdgpu.vgpr"
_REG_AGPR = "amdgpu.agpr"
_REG_M0 = "amdgpu.m0"
_REG_SCC = "amdgpu.scc"
_REG_EXEC = "amdgpu.exec"
_REG_VCC = "amdgpu.vcc"
_REG_MODE = "amdgpu.mode"

_REG_PART_SGPR_LOW16 = "amdgpu.sgpr.low16"
_REG_PART_SGPR_HIGH16 = "amdgpu.sgpr.high16"
_REG_PART_SGPR_FULL32_MASK = 0x3
_REG_PART_VGPR_LOW16 = "amdgpu.vgpr.low16"
_REG_PART_VGPR_HIGH16 = "amdgpu.vgpr.high16"
_REG_PART_VGPR_FULL32_MASK = 0x3
_REG_PART_AGPR_LOW16 = "amdgpu.agpr.low16"
_REG_PART_AGPR_HIGH16 = "amdgpu.agpr.high16"
_REG_PART_AGPR_FULL32_MASK = 0x3

_RESOURCE_SALU = "amdgpu.salu"
_RESOURCE_VALU = "amdgpu.valu"
_RESOURCE_SMEM = "amdgpu.smem"
_RESOURCE_VMEM_LOAD = "amdgpu.vmem.load"
_RESOURCE_VMEM_STORE = "amdgpu.vmem.store"
_RESOURCE_LDS_LOAD = "amdgpu.lds.load"
_RESOURCE_LDS_STORE = "amdgpu.lds.store"
_RESOURCE_LDS_CROSSLANE = "amdgpu.lds.crosslane"
_RESOURCE_MFMA = "amdgpu.mfma"
_RESOURCE_WMMA = "amdgpu.wmma"
_RESOURCE_SWMMAC = "amdgpu.swmmac"
_RESOURCE_TENSOR = "amdgpu.tensor"
_RESOURCE_CONTROL = "amdgpu.control"

_SCHEDULE_SALU = "amdgpu.salu"
_SCHEDULE_SYMBOL_ADDRESS = "amdgpu.salu.symbol_address"
_SCHEDULE_SALU_COMPARE = "amdgpu.salu.compare"
_SCHEDULE_VALU = "amdgpu.valu"
_SCHEDULE_TRANS = "amdgpu.trans"
_SCHEDULE_PACKED_DOT = "amdgpu.dot.packed"
_SCHEDULE_SMEM_LOAD = "amdgpu.smem.load"
_SCHEDULE_SMEM_STORE = "amdgpu.smem.store"
_SCHEDULE_VMEM_LOAD = "amdgpu.vmem.load"
_SCHEDULE_VMEM_LOAD_LDS = "amdgpu.vmem.load.lds"
_SCHEDULE_VMEM_STORE = "amdgpu.vmem.store"
_SCHEDULE_VMEM_ATOMIC_RETURN = "amdgpu.vmem.atomic.return"
_SCHEDULE_VMEM_ATOMIC_NO_RETURN = "amdgpu.vmem.atomic.no_return"
_SCHEDULE_FLAT_LOAD = "amdgpu.flat.load"
_SCHEDULE_FLAT_STORE = "amdgpu.flat.store"
_SCHEDULE_FLAT_ATOMIC_RETURN = "amdgpu.flat.atomic.return"
_SCHEDULE_FLAT_ATOMIC_NO_RETURN = "amdgpu.flat.atomic.no_return"
_SCHEDULE_LDS_LOAD = "amdgpu.lds.load"
_SCHEDULE_LDS_STORE = "amdgpu.lds.store"
_SCHEDULE_LDS_ATOMIC = "amdgpu.lds.atomic"
_SCHEDULE_LDS_CROSSLANE = "amdgpu.lds.crosslane"
_SCHEDULE_BARRIER = "amdgpu.barrier"
_SCHEDULE_MFMA = "amdgpu.mfma"
_SCHEDULE_MFMA_QUALIFIED_PREFIX = f"{_SCHEDULE_MFMA}."
_SCHEDULE_MATRIX = "amdgpu.matrix"
_SCHEDULE_WMMA = "amdgpu.wmma"
_SCHEDULE_WMMA_SCALE = "amdgpu.wmma.scale"
_SCHEDULE_SWMMAC = "amdgpu.swmmac"
_SCHEDULE_TENSOR_LOAD_LDS = "amdgpu.tensor.load.lds"
_SCHEDULE_CLUSTER_LOAD_LDS = "amdgpu.cluster.load.lds"
_SCHEDULE_CACHE_CONTROL = "amdgpu.cache.control"
_SCHEDULE_SMEM_CACHE_CONTROL = "amdgpu.smem.cache.control"
_SCHEDULE_VMEM_CACHE_INVALIDATE = "amdgpu.vmem.cache.invalidate"
_SCHEDULE_VMEM_CACHE_WRITEBACK = "amdgpu.vmem.cache.writeback"
_SCHEDULE_MODE_CONTROL = "amdgpu.mode.control"
_SCHEDULE_MESSAGE = "amdgpu.message"
_SCHEDULE_WAIT_MEMORY = "amdgpu.wait.memory"
_SCHEDULE_WAIT_VMEM_STORE = "amdgpu.wait.vmem.store"
_SCHEDULE_WAIT_LDS = "amdgpu.wait.lds"
_SCHEDULE_WAIT_SMEM = "amdgpu.wait.smem"
_SCHEDULE_WAIT_LOAD = "amdgpu.wait.load"
_SCHEDULE_WAIT_STORE = "amdgpu.wait.store"
_SCHEDULE_WAIT_ALU = "amdgpu.wait.alu"
_SCHEDULE_WAIT_IDLE = "amdgpu.wait.idle"
_SCHEDULE_WAIT_TENSOR = "amdgpu.wait.tensor"
_SCHEDULE_WAIT_ASYNC = "amdgpu.wait.async"
_SCHEDULE_WAIT_X = "amdgpu.wait.x"


def _amdgpu_mfma_schedule_class_name(descriptor_key: str) -> str:
    return f"{_SCHEDULE_MFMA_QUALIFIED_PREFIX}{descriptor_key.removeprefix('amdgpu.')}"


def _amdgpu_mfma_schedule_classes(
    timings: Mapping[str, _AmdgpuMatrixTiming],
) -> tuple[ScheduleClass, ...]:
    return tuple(
        ScheduleClass(
            _amdgpu_mfma_schedule_class_name(descriptor_key),
            latency_kind=LatencyKind.ESTIMATE,
            latency_cycles=timing.latency_cycles,
            minimum_issue_separation_cycles=timing.latency_cycles,
            issue_uses=(
                IssueUse(
                    _RESOURCE_MFMA,
                    cycles=timing.execution_passes,
                    units=1,
                ),
            ),
            hazards=_matrix_hazards(_RESOURCE_MFMA),
            model_quality=ModelQuality.ESTIMATED,
        )
        for descriptor_key, timing in timings.items()
    )


_AMDGPU_TRANS_DESCRIPTOR_KEYS = (
    "amdgpu.v_exp_f32",
    "amdgpu.v_log_f32",
    "amdgpu.v_sin_f32",
    "amdgpu.v_cos_f32",
    "amdgpu.v_sqrt_f32",
    "amdgpu.v_sqrt_f64",
    "amdgpu.v_rsq_f64",
    "amdgpu.v_rsq_f32",
    "amdgpu.v_rcp_f32",
    "amdgpu.v_rcp_f64",
)

_AMDGPU_TRANS_PROXY_LATENCY_CYCLES = 8
# These proxy values keep TRANS op scheduling conservative until per-processor
# latency tables are available. The schedule classes remain descriptor-specific
# so a future table can tune individual operations without changing descriptors.
_AMDGPU_TRANS_DESCRIPTOR_LATENCY_CYCLES = {
    descriptor_key: _AMDGPU_TRANS_PROXY_LATENCY_CYCLES
    for descriptor_key in _AMDGPU_TRANS_DESCRIPTOR_KEYS
}

# AMDGPU vector, memory, and matrix packets observe EXEC even when the vendor XML
# does not expose EXEC as an implicit operand. Model that state read in Loom so
# scheduling cannot move the packet across divergent-control EXEC writes.
_EXECUTION_MASKED_SCHEDULE_CLASSES = frozenset(
    (
        _SCHEDULE_VALU,
        _SCHEDULE_TRANS,
        _SCHEDULE_PACKED_DOT,
        _SCHEDULE_VMEM_LOAD,
        _SCHEDULE_VMEM_LOAD_LDS,
        _SCHEDULE_VMEM_STORE,
        _SCHEDULE_VMEM_ATOMIC_RETURN,
        _SCHEDULE_VMEM_ATOMIC_NO_RETURN,
        _SCHEDULE_FLAT_LOAD,
        _SCHEDULE_FLAT_STORE,
        _SCHEDULE_FLAT_ATOMIC_RETURN,
        _SCHEDULE_FLAT_ATOMIC_NO_RETURN,
        _SCHEDULE_LDS_LOAD,
        _SCHEDULE_LDS_STORE,
        _SCHEDULE_LDS_ATOMIC,
        _SCHEDULE_LDS_CROSSLANE,
        _SCHEDULE_TENSOR_LOAD_LDS,
        _SCHEDULE_CLUSTER_LOAD_LDS,
        _SCHEDULE_MFMA,
        _SCHEDULE_MATRIX,
        _SCHEDULE_WMMA,
        _SCHEDULE_WMMA_SCALE,
        _SCHEDULE_SWMMAC,
    )
)


def _amdgpu_trans_schedule_class_name(descriptor_key: str) -> str:
    if descriptor_key not in _AMDGPU_TRANS_DESCRIPTOR_KEYS:
        raise ValueError(f"AMDGPU descriptor '{descriptor_key}' is not a TRANS op")
    return f"{_SCHEDULE_TRANS}.{descriptor_key.removeprefix('amdgpu.')}"


def _amdgpu_schedule_class_reads_exec_state(schedule_class: str) -> bool:
    return (
        schedule_class in _EXECUTION_MASKED_SCHEDULE_CLASSES
        or schedule_class.startswith(
            (
                f"{_SCHEDULE_TRANS}.",
                _SCHEDULE_MFMA_QUALIFIED_PREFIX,
                f"{_SCHEDULE_MATRIX}.",
            )
        )
    )


AMDGPU_SCALAR_DESCRIPTOR_CATEGORY = DescriptorCategory(
    "scalar",
    doc="Scalar ALU, scalar data movement, and SGPR descriptors.",
)
AMDGPU_VECTOR_DESCRIPTOR_CATEGORY = DescriptorCategory(
    "vector",
    doc="Vector ALU, vector data movement, and VGPR descriptors.",
)
AMDGPU_CONVERT_DESCRIPTOR_CATEGORY = DescriptorCategory(
    "convert",
    doc="Numeric conversion descriptors.",
)
AMDGPU_COMPARE_SELECT_DESCRIPTOR_CATEGORY = DescriptorCategory(
    "compare_select",
    doc="Comparison and predicate-controlled selection descriptors.",
)
AMDGPU_MEMORY_DESCRIPTOR_CATEGORY = DescriptorCategory(
    "memory",
    doc="Non-atomic memory load, store, and transfer descriptors.",
)
AMDGPU_ATOMIC_DESCRIPTOR_CATEGORY = DescriptorCategory(
    "atomic",
    doc="Atomic memory operation descriptors.",
)
AMDGPU_MATRIX_DESCRIPTOR_CATEGORY = DescriptorCategory(
    "matrix",
    doc="Matrix, dot, WMMA, MFMA, and SWMMAC descriptors.",
)
AMDGPU_CONTROL_DESCRIPTOR_CATEGORY = DescriptorCategory(
    "control",
    doc="Control, wait, barrier, and special state descriptors.",
)
AMDGPU_CACHE_DESCRIPTOR_CATEGORY = DescriptorCategory(
    "cache",
    doc="Cache control and prefetch descriptors.",
)
AMDGPU_MISC_DESCRIPTOR_CATEGORY = DescriptorCategory(
    "misc",
    doc="Descriptors that do not fit another stable AMDGPU category.",
)

AMDGPU_DESCRIPTOR_CATEGORIES = (
    AMDGPU_SCALAR_DESCRIPTOR_CATEGORY,
    AMDGPU_VECTOR_DESCRIPTOR_CATEGORY,
    AMDGPU_CONVERT_DESCRIPTOR_CATEGORY,
    AMDGPU_COMPARE_SELECT_DESCRIPTOR_CATEGORY,
    AMDGPU_MEMORY_DESCRIPTOR_CATEGORY,
    AMDGPU_ATOMIC_DESCRIPTOR_CATEGORY,
    AMDGPU_MATRIX_DESCRIPTOR_CATEGORY,
    AMDGPU_CONTROL_DESCRIPTOR_CATEGORY,
    AMDGPU_CACHE_DESCRIPTOR_CATEGORY,
    AMDGPU_MISC_DESCRIPTOR_CATEGORY,
)

_AMDGPU_DESCRIPTOR_SOURCE_DIR = Path("loom/src/loom/target/arch/amdgpu/descriptors")
_AMDGPU_DESCRIPTOR_PUBLIC_HEADER_DIR = "loom/target/arch/amdgpu/descriptors"
_AMDGPU_INLINE_F32_ENUM_DOMAIN_NAME = "amdgpu.source_inline_f32"
_AMDGPU_INLINE_U32_16_ENUM_DOMAIN_NAME = "amdgpu.source_inline_u32_16"

_AMDGPU_SOURCE_INLINE_F32_NAMED_VALUES = (
    ("f32_0_0", 0.0),
    ("f32_0_5", 0.5),
    ("f32_n0_5", -0.5),
    ("f32_1_0", 1.0),
    ("f32_n1_0", -1.0),
    ("f32_2_0", 2.0),
    ("f32_n2_0", -2.0),
    ("f32_4_0", 4.0),
    ("f32_n4_0", -4.0),
    ("f32_inv_2pi", 0.15915494),
)
AMDGPU_SOURCE_INLINE_F32_VALUES = tuple(
    value for _, value in _AMDGPU_SOURCE_INLINE_F32_NAMED_VALUES
)


def _f32_bits(value: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", value))[0])


_AMDGPU_SOURCE_INLINE_F32_ENUM_DOMAIN = EnumDomain(
    _AMDGPU_INLINE_F32_ENUM_DOMAIN_NAME,
    values=tuple(
        EnumValue(name, _f32_bits(value))
        for name, value in _AMDGPU_SOURCE_INLINE_F32_NAMED_VALUES
    ),
)
_AMDGPU_SOURCE_INLINE_U32_16_ENUM_DOMAIN = EnumDomain(
    _AMDGPU_INLINE_U32_16_ENUM_DOMAIN_NAME,
    values=(EnumValue("u32_16", 16),),
)


def _amdgpu_descriptor_set_file_stem(key: str) -> str:
    key_prefix = "amdgpu."
    key_suffix = ".core"
    if not key.startswith(key_prefix) or not key.endswith(key_suffix):
        raise ValueError(
            f"AMDGPU core descriptor set key '{key}' must have form "
            "'amdgpu.<family>.core'"
        )
    return key.removeprefix(key_prefix).removesuffix(key_suffix).replace(".", "_")


def _amdgpu_camel_case(value: str) -> str:
    return "".join(part[:1].upper() + part[1:] for part in value.split("_") if part)


# The five common class IDs are shared by every AMDGPU contract.
_SGPR_CLASS = RegClass(
    _REG_SGPR,
    32,
    SpillSlotSpace.SCRATCH,
    class_id=0,
    flags=(RegClassFlag.PHYSICAL, RegClassFlag.COMPOSED_EXCHANGE),
    exchange_condition=_REG_SCC,
    allocatable_count=106,
    full_register_part_mask=_REG_PART_SGPR_FULL32_MASK,
)
_VGPR_CLASS = RegClass(
    _REG_VGPR,
    32,
    SpillSlotSpace.SCRATCH,
    class_id=1,
    flags=(RegClassFlag.PHYSICAL, RegClassFlag.EXCHANGE, RegClassFlag.LANE_MASKED),
    allocatable_count=256,
    full_register_part_mask=_REG_PART_VGPR_FULL32_MASK,
)


def _state_reg_class(
    class_id: int, name: str, unit_bits: int, *flags: RegClassFlag
) -> RegClass:
    return RegClass(
        name,
        unit_bits,
        SpillSlotSpace.PRIVATE,
        class_id=class_id,
        flags=(RegClassFlag.PHYSICAL, RegClassFlag.UNSPILLABLE, *flags),
        allocatable_count=1,
    )


_COMMON_STATE_CLASSES = (
    _state_reg_class(2, _REG_SCC, 1),
    _state_reg_class(3, _REG_EXEC, 64, RegClassFlag.EXECUTION_MASK),
    _state_reg_class(4, _REG_VCC, 64),
)
_RDNA_M0_CLASS = _state_reg_class(5, _REG_M0, 32)


def _validate_amdgpu_reg_class_spill_slots(
    key: str, reg_classes: tuple[RegClass, ...]
) -> None:
    for reg_class in reg_classes:
        if reg_class.spill_slot_space is SpillSlotSpace.LDS:
            raise ValueError(
                f"AMDGPU descriptor set '{key}' register class "
                f"'{reg_class.name}' uses LDS spill slots without a "
                "lane-private LDS storage contract"
            )


def _amdgpu_core_descriptor_set(
    *,
    key: str,
    reg_classes: tuple[RegClass, ...],
    resources: tuple[Resource, ...],
    schedule_classes: tuple[ScheduleClass, ...],
    descriptors: tuple[Descriptor, ...] = (),
    register_parts: tuple[RegisterPart, ...] = (),
    enum_domains: tuple[EnumDomain, ...] = (
        _AMDGPU_SOURCE_INLINE_F32_ENUM_DOMAIN,
        _AMDGPU_SOURCE_INLINE_U32_16_ENUM_DOMAIN,
    ),
    categories: tuple[DescriptorCategory, ...] = AMDGPU_DESCRIPTOR_CATEGORIES,
) -> DescriptorSet:
    _validate_amdgpu_reg_class_spill_slots(key, reg_classes)
    file_stem = _amdgpu_descriptor_set_file_stem(key)
    c_suffix = _amdgpu_camel_case(file_stem)
    c_enum_stem = file_stem.upper()
    feature_stem = key.removesuffix(".core")
    return DescriptorSet(
        key=key,
        inline_schedule_model_key="amdgpu.generic",
        target_key="amdgpu",
        feature_key=f"{feature_stem}.v1",
        c_header_path=_AMDGPU_DESCRIPTOR_SOURCE_DIR / f"{file_stem}_descriptors.h",
        c_source_path=_AMDGPU_DESCRIPTOR_SOURCE_DIR / f"{file_stem}_descriptors.c",
        header_guard=f"LOOM_TARGET_ARCH_AMDGPU_{c_enum_stem}_DESCRIPTORS_H_",
        public_header=(
            f"{_AMDGPU_DESCRIPTOR_PUBLIC_HEADER_DIR}/{file_stem}_descriptors.h"
        ),
        function_name=f"loom_amdgpu_{file_stem}_core_descriptor_set",
        c_table_prefix=f"Amdgpu{c_suffix}Core",
        c_enum_prefix=f"AMDGPU_{c_enum_stem}_CORE",
        generator_version=1,
        supports_native_scheduling=True,
        reg_classes=reg_classes,
        register_parts=register_parts,
        enum_domains=enum_domains,
        resources=resources,
        schedule_classes=schedule_classes,
        descriptors=descriptors,
        descriptor_set_ordinal=amdgpu_descriptor_set_ordinal(key),
        categories=categories,
        requires_explicit_asm_surface=True,
    )


def _amdgpu_core_descriptor_set_intersection(
    *,
    key: str,
    members: Sequence[DescriptorSet],
) -> DescriptorSet:
    if not members:
        raise ValueError(f"AMDGPU generic descriptor set '{key}' has no members")

    def named_intersection(
        attribute: str,
        *,
        key_attribute: str,
    ) -> tuple[object, ...]:
        member_values = tuple(getattr(member, attribute) for member in members)
        member_maps = []
        for member, values in zip(members, member_values, strict=True):
            values_by_key = {getattr(value, key_attribute): value for value in values}
            if len(values_by_key) != len(values):
                raise ValueError(
                    f"AMDGPU descriptor set '{member.key}' has duplicate "
                    f"{attribute} keys"
                )
            member_maps.append(values_by_key)
        return tuple(
            value
            for value in member_values[0]
            if all(
                member_map.get(getattr(value, key_attribute)) == value
                for member_map in member_maps[1:]
            )
        )

    member_reg_classes = tuple(
        {reg_class.name: reg_class for reg_class in member.reg_classes}
        for member in members
    )
    reg_classes = []
    for reg_class in members[0].reg_classes:
        member_rows = tuple(
            member_map.get(reg_class.name) for member_map in member_reg_classes
        )
        if any(member_row is None for member_row in member_rows):
            continue
        allocatable_count = min(
            member_row.allocatable_count
            for member_row in member_rows
            if member_row is not None
        )
        portable_row = replace(reg_class, allocatable_count=allocatable_count)
        if any(
            replace(member_row, allocatable_count=allocatable_count) != portable_row
            for member_row in member_rows
            if member_row is not None
        ):
            raise ValueError(
                f"AMDGPU generic descriptor set '{key}' register class "
                f"'{reg_class.name}' differs beyond allocatable count"
            )
        reg_classes.append(portable_row)

    return _amdgpu_core_descriptor_set(
        key=key,
        reg_classes=tuple(reg_classes),
        register_parts=named_intersection("register_parts", key_attribute="name"),
        enum_domains=named_intersection("enum_domains", key_attribute="name"),
        resources=named_intersection("resources", key_attribute="name"),
        schedule_classes=named_intersection("schedule_classes", key_attribute="name"),
        descriptors=named_intersection("descriptors", key_attribute="key"),
        categories=named_intersection("categories", key_attribute="key"),
    )


_COUNTER_VMEM_LOAD = 1
_COUNTER_VMEM_STORE = 2
_COUNTER_LDS = 3
_COUNTER_SMEM = 4
_COUNTER_ALU = 5
_COUNTER_TENSOR = 6
_COUNTER_ASYNC = 7
_COUNTER_X = 8


def _predefined(
    value_name: str, operand_type: str | None = None
) -> AmdgpuOperandPredefinedValueRef:
    return AmdgpuOperandPredefinedValueRef(value_name, operand_type)


def _instruction_encoding_opcode(
    spec: AmdgpuIsaFactSource,
    instruction_name: str,
    encoding_name: str,
    *,
    include_aliases: bool = False,
) -> int:
    opcodes = set()
    for summary in spec.instruction_encoding_summaries(
        (instruction_name,), include_aliases=include_aliases
    ):
        if summary.encoding_name == encoding_name:
            opcodes.add(summary.opcode)
    if len(opcodes) != 1:
        raise ValueError(
            f"{spec.source_name}: expected one {encoding_name} opcode for "
            f"{instruction_name}, found {len(opcodes)}"
        )
    return next(iter(opcodes))


_MUBUF_SOFFSET_INLINE_ZERO = _predefined("0")
_VBUFFER_SOFFSET_NULL = _predefined("NULL", "OPR_SREG_M0")

_WAIT_COUNTER_RESOLUTION_CYCLES = 1
_VMEM_LOAD_COUNTER_HAZARD = Hazard(
    HazardKind.WAIT_COUNTER,
    counter_id=_COUNTER_VMEM_LOAD,
    distance=_WAIT_COUNTER_RESOLUTION_CYCLES,
)
_VMEM_STORE_COUNTER_HAZARD = Hazard(
    HazardKind.WAIT_COUNTER,
    counter_id=_COUNTER_VMEM_STORE,
    distance=_WAIT_COUNTER_RESOLUTION_CYCLES,
)
_LDS_COUNTER_HAZARD = Hazard(
    HazardKind.WAIT_COUNTER,
    counter_id=_COUNTER_LDS,
    distance=_WAIT_COUNTER_RESOLUTION_CYCLES,
)
_SMEM_COUNTER_HAZARD = Hazard(
    HazardKind.WAIT_COUNTER,
    counter_id=_COUNTER_SMEM,
    distance=_WAIT_COUNTER_RESOLUTION_CYCLES,
)
_ALU_COUNTER_HAZARD = Hazard(
    HazardKind.WAIT_COUNTER,
    counter_id=_COUNTER_ALU,
    distance=_WAIT_COUNTER_RESOLUTION_CYCLES,
)
_TENSOR_COUNTER_HAZARD = Hazard(
    HazardKind.WAIT_COUNTER,
    counter_id=_COUNTER_TENSOR,
    distance=_WAIT_COUNTER_RESOLUTION_CYCLES,
)
_ASYNC_COUNTER_HAZARD = Hazard(
    HazardKind.WAIT_COUNTER,
    counter_id=_COUNTER_ASYNC,
    distance=_WAIT_COUNTER_RESOLUTION_CYCLES,
)
_X_COUNTER_HAZARD = Hazard(
    HazardKind.WAIT_COUNTER,
    counter_id=_COUNTER_X,
    distance=_WAIT_COUNTER_RESOLUTION_CYCLES,
)
_GFX950_MEMORY_WAIT_HAZARDS = (
    _VMEM_LOAD_COUNTER_HAZARD,
    _VMEM_STORE_COUNTER_HAZARD,
    _LDS_COUNTER_HAZARD,
    _SMEM_COUNTER_HAZARD,
)
_GFX11_MEMORY_WAIT_HAZARDS = (
    _VMEM_LOAD_COUNTER_HAZARD,
    _LDS_COUNTER_HAZARD,
    _SMEM_COUNTER_HAZARD,
)
_VMEM_LOAD_WAIT_HAZARDS = (_VMEM_LOAD_COUNTER_HAZARD,)
_VMEM_STORE_WAIT_HAZARDS = (_VMEM_STORE_COUNTER_HAZARD,)
_LDS_WAIT_HAZARDS = (_LDS_COUNTER_HAZARD,)
_SMEM_WAIT_HAZARDS = (_SMEM_COUNTER_HAZARD,)
_ALU_WAIT_HAZARDS = (_ALU_COUNTER_HAZARD,)
_TENSOR_WAIT_HAZARDS = (_TENSOR_COUNTER_HAZARD,)
_ASYNC_WAIT_HAZARDS = (_ASYNC_COUNTER_HAZARD,)
_X_WAIT_HAZARDS = (_X_COUNTER_HAZARD,)
_IDLE_WAIT_HAZARDS = (
    _VMEM_LOAD_COUNTER_HAZARD,
    _VMEM_STORE_COUNTER_HAZARD,
    _LDS_COUNTER_HAZARD,
    _SMEM_COUNTER_HAZARD,
    _ALU_COUNTER_HAZARD,
)

_CDNA_SMEM_SGPR_IMM_FIXED_FIELDS = (
    ("IMM", 1),
    ("SOFFSET_EN", 1),
)
_CDNA_SMEM_OFFSET_ONLY_FIXED_FIELDS = (
    ("IMM", 1),
    ("SOFFSET_EN", 0),
)

_ADDRESS_OFFSET_BYTE_ENCODING_ID = 1
_ADDRESS_OFFSET_DWORD_ENCODING_ID = 2
_ADDRESS_OFFSET_QWORD_ENCODING_ID = 3
_ADDRESS_OFFSET_DWORD_STRIDE64_ENCODING_ID = 4
_ADDRESS_OFFSET_QWORD_STRIDE64_ENCODING_ID = 5
_ADDRESS_OFFSET_DS16_ENCODING_ID = 6
_SOURCE_INLINE_U32_ENCODING_ID = 7
_SOURCE_INLINE_F32_ENCODING_ID = 8
_SOURCE_LITERAL_U32_ENCODING_ID = 9
_WAIT_COUNTER_VMEM_ENCODING_ID = 16
_WAIT_COUNTER_LGKM_ENCODING_ID = 17
_WAIT_COUNTER_VMEM_LOAD_ENCODING_ID = 18
_WAIT_COUNTER_VMEM_STORE_ENCODING_ID = 19
_WAIT_COUNTER_LDS_ENCODING_ID = 20
_WAIT_COUNTER_SMEM_ENCODING_ID = 21
_WAIT_COUNTER_ALU_ENCODING_ID = 22
_WAIT_COUNTER_TENSOR_ENCODING_ID = 23
_WAIT_COUNTER_ASYNC_ENCODING_ID = 24
_WAIT_COUNTER_X_ENCODING_ID = 25
_GFX9_11_VECTOR_CACHE_FIELDS = (("GLC", 1), ("SLC", 1), ("DLC", 1))
_GFX950_VECTOR_CACHE_FIELDS = (("NT", 1), ("SC0", 1), ("SC1", 1))
_GFX12_VECTOR_CACHE_FIELDS = (("NV", 1), ("SCOPE", 2), ("TH", 3))
_GFX12_ATOMIC_CACHE_IMMEDIATE_FIELDS = ("SCOPE", "TH")
# VGLOBAL atomic instructions use TH bit 0 to request returning the old value.
_GFX12_TH_ATOMIC_RETURN_VALUE = 0x1
_ADDRESS_OFFSET_IMMEDIATE_ENCODING_IDS = frozenset(
    (
        _ADDRESS_OFFSET_BYTE_ENCODING_ID,
        _ADDRESS_OFFSET_DWORD_ENCODING_ID,
        _ADDRESS_OFFSET_QWORD_ENCODING_ID,
        _ADDRESS_OFFSET_DWORD_STRIDE64_ENCODING_ID,
        _ADDRESS_OFFSET_QWORD_STRIDE64_ENCODING_ID,
        _ADDRESS_OFFSET_DS16_ENCODING_ID,
    )
)
_ADDRESS_OFFSET_IMMEDIATE_FIELD_NAMES = frozenset(("offset", "offset0", "offset1"))
_GLOBAL_SADDR_OFF = _predefined("NULL")
_GLOBAL_GFX950_SADDR_OFF = AmdgpuEncodingFieldAllOnes()
_SCRATCH_CDNA_SADDR_OFF = AmdgpuEncodingFieldAllOnes()
_MUBUF_VADDR_OFFSET_ONLY_SIZE_REASON = "idxen-disabled-mubuf-vaddr-uses-one-offset-vgpr"
_GLOBAL_SADDR_OFFSET_ONLY_SIZE_REASON = (
    "saddr-enabled-global-address-uses-one-offset-vgpr"
)
_D16_PARTIAL_REGISTER_SIZE_REASON = AMDGPU_D16_PARTIAL_REGISTER_SIZE_REASON
_BYTE_STORE_PARTIAL_REGISTER_SIZE_REASON = (
    "byte-store-reads-low-8-bits-of-low16-register-part"
)
_D16_PARTIAL_REGISTER_ADDRESSABLE_UNIT_COUNT = (
    AMDGPU_D16_PARTIAL_REGISTER_ADDRESSABLE_UNIT_COUNT
)
_U24_SOURCE_SIZE_REASON = "u24-instruction-reads-low-24-bits-of-b32-source"

_SGPR_ALT = (RegClassAlt(_REG_SGPR),)
_VGPR_ALT = (RegClassAlt(_REG_VGPR),)
_SGPR_VGPR_ALT = (RegClassAlt(_REG_SGPR), RegClassAlt(_REG_VGPR))
_VGPR_CONST_ALT = (
    RegClassAlt(_REG_VGPR),
    RegClassAlt(None, flags=(RegClassAltFlag.IMMEDIATE,)),
)
_VGPR_AGPR_ALT = (RegClassAlt(_REG_VGPR), RegClassAlt(_REG_AGPR))
_VGPR_AGPR_CONST_ALT = (
    RegClassAlt(_REG_VGPR),
    RegClassAlt(_REG_AGPR),
    RegClassAlt(None, flags=(RegClassAltFlag.IMMEDIATE,)),
)
_M0_ALT = (RegClassAlt(_REG_M0, flags=(RegClassAltFlag.PHYSICAL_ONLY,)),)
_SCC_ALT = (RegClassAlt(_REG_SCC, flags=(RegClassAltFlag.PHYSICAL_ONLY,)),)
_EXEC_ALT = (RegClassAlt(_REG_EXEC, flags=(RegClassAltFlag.PHYSICAL_ONLY,)),)
_VCC_ALT = (RegClassAlt(_REG_VCC, flags=(RegClassAltFlag.PHYSICAL_ONLY,)),)
_MODE_ALT = (RegClassAlt(_REG_MODE, flags=(RegClassAltFlag.PHYSICAL_ONLY,)),)

_VGPR_REGISTER_PARTS = (
    RegisterPart(_REG_PART_VGPR_LOW16, _REG_VGPR, 0x1),
    RegisterPart(_REG_PART_VGPR_HIGH16, _REG_VGPR, 0x2),
)
_SGPR_REGISTER_PARTS = (
    RegisterPart(_REG_PART_SGPR_LOW16, _REG_SGPR, 0x1),
    RegisterPart(_REG_PART_SGPR_HIGH16, _REG_SGPR, 0x2),
)
_AMDGPU_REGISTER_PARTS = (*_VGPR_REGISTER_PARTS, *_SGPR_REGISTER_PARTS)
_AGPR_REGISTER_PARTS = (
    RegisterPart(_REG_PART_AGPR_LOW16, _REG_AGPR, 0x1),
    RegisterPart(_REG_PART_AGPR_HIGH16, _REG_AGPR, 0x2),
)


class AmdgpuAtomicMemorySpace(CEnum):
    WORKGROUP = "LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP"
    GLOBAL = "LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL"
    GENERIC = "LOOM_VALUE_FACT_MEMORY_SPACE_GENERIC"


class AmdgpuMemoryAddressForm(CEnum):
    DEFAULT = "LOOM_AMDGPU_MEMORY_ADDRESS_FORM_DEFAULT"
    BUFFER_OFF_ZERO = "LOOM_AMDGPU_MEMORY_ADDRESS_FORM_BUFFER_OFF_ZERO"
    DS_2ADDR = "LOOM_AMDGPU_MEMORY_ADDRESS_FORM_DS_2ADDR"
    GLOBAL_SADDR = "LOOM_AMDGPU_MEMORY_ADDRESS_FORM_GLOBAL_SADDR"
    DS_ADDTID = "LOOM_AMDGPU_MEMORY_ADDRESS_FORM_DS_ADDTID"
    FLAT = "LOOM_AMDGPU_MEMORY_ADDRESS_FORM_FLAT"
    GLOBAL_SMEM = "LOOM_AMDGPU_MEMORY_ADDRESS_FORM_GLOBAL_SMEM"
    SCRATCH_VADDR = "LOOM_AMDGPU_MEMORY_ADDRESS_FORM_SCRATCH_VADDR"


class AmdgpuMemoryDescriptorDomain(CEnum):
    BUFFER_RESOURCE = "LOOM_AMDGPU_MEMORY_DESCRIPTOR_DOMAIN_BUFFER_RESOURCE"
    GLOBAL_SADDR = "LOOM_AMDGPU_MEMORY_DESCRIPTOR_DOMAIN_GLOBAL_SADDR"
    LDS = "LOOM_AMDGPU_MEMORY_DESCRIPTOR_DOMAIN_LDS"
    GLOBAL_FLAT = "LOOM_AMDGPU_MEMORY_DESCRIPTOR_DOMAIN_GLOBAL_FLAT"
    GLOBAL_SMEM = "LOOM_AMDGPU_MEMORY_DESCRIPTOR_DOMAIN_GLOBAL_SMEM"
    SCRATCH = "LOOM_AMDGPU_MEMORY_DESCRIPTOR_DOMAIN_SCRATCH"
    GENERIC_FLAT = "LOOM_AMDGPU_MEMORY_DESCRIPTOR_DOMAIN_GENERIC_FLAT"


class AmdgpuMemoryOperationKind(CEnum):
    LOAD = "LOOM_LOW_SOURCE_MEMORY_OPERATION_LOAD"
    STORE = "LOOM_LOW_SOURCE_MEMORY_OPERATION_STORE"


class AmdgpuMemoryPayloadRegisterClass(CEnum):
    VGPR = "LOOM_AMDGPU_MEMORY_PAYLOAD_REGISTER_CLASS_VGPR"
    SGPR = "LOOM_AMDGPU_MEMORY_PAYLOAD_REGISTER_CLASS_SGPR"


class AmdgpuMemoryPayloadFormat(CEnum):
    GENERIC = "LOOM_AMDGPU_MEMORY_PAYLOAD_FORMAT_GENERIC"
    LOW_16BIT_FLOAT = "LOOM_AMDGPU_MEMORY_PAYLOAD_FORMAT_LOW_16BIT_FLOAT"
    SIGNED_8BIT_INTEGER = "LOOM_AMDGPU_MEMORY_PAYLOAD_FORMAT_SIGNED_8BIT_INTEGER"
    SIGNED_16BIT_INTEGER = "LOOM_AMDGPU_MEMORY_PAYLOAD_FORMAT_SIGNED_16BIT_INTEGER"
    UNSIGNED_8BIT_INTEGER = "LOOM_AMDGPU_MEMORY_PAYLOAD_FORMAT_UNSIGNED_8BIT_INTEGER"


class AmdgpuAtomicOperationKind(CEnum):
    REDUCE = "LOOM_AMDGPU_ATOMIC_OPERATION_REDUCE"
    RMW = "LOOM_AMDGPU_ATOMIC_OPERATION_RMW"
    CMPXCHG = "LOOM_AMDGPU_ATOMIC_OPERATION_CMPXCHG"


class AmdgpuAtomicKind(CEnum):
    ADDI = "LOOM_ATOMIC_KIND_ADDI"
    SUBI = "LOOM_ATOMIC_KIND_SUBI"
    MINSI = "LOOM_ATOMIC_KIND_MINSI"
    MAXSI = "LOOM_ATOMIC_KIND_MAXSI"
    MINUI = "LOOM_ATOMIC_KIND_MINUI"
    MAXUI = "LOOM_ATOMIC_KIND_MAXUI"
    ANDI = "LOOM_ATOMIC_KIND_ANDI"
    ORI = "LOOM_ATOMIC_KIND_ORI"
    XORI = "LOOM_ATOMIC_KIND_XORI"
    XCHGI = "LOOM_ATOMIC_KIND_XCHGI"
    XCHGF = "LOOM_ATOMIC_KIND_XCHGF"
    ADDF = "LOOM_ATOMIC_KIND_ADDF"
    MINNUMF = "LOOM_ATOMIC_KIND_MINNUMF"
    MAXNUMF = "LOOM_ATOMIC_KIND_MAXNUMF"
    NONE = "LOOM_AMDGPU_ATOMIC_KIND_NONE"


class AmdgpuAtomicValueKind(CEnum):
    B32 = "LOOM_AMDGPU_ATOMIC_VALUE_KIND_B32"
    B64 = "LOOM_AMDGPU_ATOMIC_VALUE_KIND_B64"
    I32 = "LOOM_AMDGPU_ATOMIC_VALUE_KIND_I32"
    F32 = "LOOM_AMDGPU_ATOMIC_VALUE_KIND_F32"
    F64 = "LOOM_AMDGPU_ATOMIC_VALUE_KIND_F64"
    I64 = "LOOM_AMDGPU_ATOMIC_VALUE_KIND_I64"
    PACKED_F16 = "LOOM_AMDGPU_ATOMIC_VALUE_KIND_PACKED_F16"
    PACKED_BF16 = "LOOM_AMDGPU_ATOMIC_VALUE_KIND_PACKED_BF16"


@dataclass(frozen=True, slots=True)
class AmdgpuAtomicDescriptorCandidate:
    memory_space: AmdgpuAtomicMemorySpace
    address_form: AmdgpuMemoryAddressForm
    operation_kind: AmdgpuAtomicOperationKind
    atomic_kind: AmdgpuAtomicKind
    value_kind: AmdgpuAtomicValueKind
    descriptor_key: str


@dataclass(frozen=True, slots=True)
class AmdgpuMemoryDescriptorCandidate:
    domain: AmdgpuMemoryDescriptorDomain
    address_form: AmdgpuMemoryAddressForm
    operation_kind: AmdgpuMemoryOperationKind
    packet_byte_count: int
    payload_register_class: AmdgpuMemoryPayloadRegisterClass
    payload_format: AmdgpuMemoryPayloadFormat
    payload_register_count: int
    descriptor_key: str
    # Tied destination form for lane-predicated loads; absent for stores/SMEM.
    preserving_descriptor_key: str | None = None


@dataclass(frozen=True, slots=True)
class AmdgpuAsyncGatherDescriptorCandidate:
    packet_byte_count: int
    dest_lane_byte_stride: int
    descriptor_key: str


def _matrix_hazards(resource: str) -> tuple[Hazard, ...]:
    return (
        _ALU_COUNTER_HAZARD,
        Hazard(
            HazardKind.MIN_DISTANCE,
            resource=resource,
            producer_stage=0,
            consumer_stage=0,
            distance=2,
        ),
    )


def _common_scalar_vector_memory_resources() -> tuple[Resource, ...]:
    return (
        Resource(_RESOURCE_SALU, capacity_per_cycle=1, kind=ResourceKind.SCALAR_ALU),
        Resource(
            _RESOURCE_VALU,
            capacity_per_cycle=1,
            kind=ResourceKind.VECTOR_ALU,
            flags=(ResourceFlag.VECTOR_ISSUE,),
        ),
        Resource(_RESOURCE_SMEM, capacity_per_cycle=1, kind=ResourceKind.LOAD),
        Resource(_RESOURCE_VMEM_LOAD, capacity_per_cycle=1, kind=ResourceKind.LOAD),
        Resource(_RESOURCE_VMEM_STORE, capacity_per_cycle=1, kind=ResourceKind.STORE),
        Resource(_RESOURCE_LDS_LOAD, capacity_per_cycle=1, kind=ResourceKind.LOAD),
        Resource(_RESOURCE_LDS_STORE, capacity_per_cycle=1, kind=ResourceKind.STORE),
        Resource(_RESOURCE_LDS_CROSSLANE, capacity_per_cycle=1, kind=ResourceKind.LOAD),
    )


def _amdgpu_trans_schedule_classes(
    *,
    latency_cycles_by_descriptor_key: Mapping[str, int] | None = None,
) -> tuple[ScheduleClass, ...]:
    latency_cycles = dict(_AMDGPU_TRANS_DESCRIPTOR_LATENCY_CYCLES)
    if latency_cycles_by_descriptor_key is not None:
        unknown_descriptor_keys = set(latency_cycles_by_descriptor_key).difference(
            _AMDGPU_TRANS_DESCRIPTOR_KEYS
        )
        if unknown_descriptor_keys:
            unknown_keys = ", ".join(sorted(unknown_descriptor_keys))
            raise ValueError(
                f"AMDGPU TRANS latency table references unknown descriptor(s): "
                f"{unknown_keys}"
            )
        latency_cycles.update(latency_cycles_by_descriptor_key)
    return tuple(
        ScheduleClass(
            _amdgpu_trans_schedule_class_name(descriptor_key),
            latency_kind=LatencyKind.ESTIMATE,
            latency_cycles=latency_cycles[descriptor_key],
            minimum_issue_separation_cycles=latency_cycles[descriptor_key],
            issue_uses=(IssueUse(_RESOURCE_VALU, cycles=1, units=1),),
            hazards=_ALU_WAIT_HAZARDS,
            model_quality=ModelQuality.ESTIMATED,
        )
        for descriptor_key in _AMDGPU_TRANS_DESCRIPTOR_KEYS
    )


def _common_scalar_vector_memory_schedule_classes(
    *,
    valu_latency_cycles: int,
    vmem_latency_cycles: int,
    smem_load_hazards: tuple[Hazard, ...],
    smem_store_hazards: tuple[Hazard, ...],
    vmem_load_hazards: tuple[Hazard, ...],
    vmem_store_hazards: tuple[Hazard, ...],
    lds_load_hazards: tuple[Hazard, ...],
    lds_store_hazards: tuple[Hazard, ...],
    lds_atomic_hazards: tuple[Hazard, ...],
    lds_crosslane_hazards: tuple[Hazard, ...],
    trans_latency_cycles_by_descriptor_key: Mapping[str, int] | None = None,
) -> tuple[ScheduleClass, ...]:
    return (
        ScheduleClass(
            _SCHEDULE_SALU,
            latency_kind=LatencyKind.ESTIMATE,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_SALU, cycles=1, units=1),),
            model_quality=ModelQuality.ESTIMATED,
        ),
        ScheduleClass(
            _SCHEDULE_SYMBOL_ADDRESS,
            latency_kind=LatencyKind.ESTIMATE,
            latency_cycles=3,
            issue_uses=(IssueUse(_RESOURCE_SALU, cycles=3, units=1),),
            model_quality=ModelQuality.ESTIMATED,
        ),
        ScheduleClass(
            _SCHEDULE_SALU_COMPARE,
            latency_kind=LatencyKind.ESTIMATE,
            latency_cycles=2,
            minimum_issue_separation_cycles=2,
            issue_uses=(IssueUse(_RESOURCE_SALU, cycles=1, units=1),),
            model_quality=ModelQuality.ESTIMATED,
        ),
        ScheduleClass(
            _SCHEDULE_VALU,
            latency_kind=LatencyKind.ESTIMATE,
            latency_cycles=valu_latency_cycles,
            minimum_issue_separation_cycles=valu_latency_cycles,
            issue_uses=(IssueUse(_RESOURCE_VALU, cycles=1, units=1),),
            hazards=_ALU_WAIT_HAZARDS,
            model_quality=ModelQuality.ESTIMATED,
        ),
        *_amdgpu_trans_schedule_classes(
            latency_cycles_by_descriptor_key=trans_latency_cycles_by_descriptor_key
        ),
        ScheduleClass(
            _SCHEDULE_PACKED_DOT,
            latency_kind=LatencyKind.ESTIMATE,
            latency_cycles=5,
            minimum_issue_separation_cycles=5,
            issue_uses=(IssueUse(_RESOURCE_VALU, cycles=1, units=1),),
            hazards=_ALU_WAIT_HAZARDS,
            model_quality=ModelQuality.ESTIMATED,
        ),
        ScheduleClass(
            _SCHEDULE_SMEM_LOAD,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=8,
            minimum_issue_separation_cycles=8,
            issue_uses=(IssueUse(_RESOURCE_SMEM, cycles=1, units=1),),
            hazards=smem_load_hazards,
            flags=(ScheduleClassFlag.MAY_LOAD,),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_SMEM_STORE,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=8,
            minimum_issue_separation_cycles=8,
            issue_uses=(IssueUse(_RESOURCE_SMEM, cycles=1, units=1),),
            hazards=smem_store_hazards,
            flags=(ScheduleClassFlag.MAY_STORE,),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_VMEM_LOAD,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=vmem_latency_cycles,
            minimum_issue_separation_cycles=vmem_latency_cycles,
            issue_uses=(IssueUse(_RESOURCE_VMEM_LOAD, cycles=1, units=1),),
            hazards=vmem_load_hazards,
            flags=(ScheduleClassFlag.MAY_LOAD,),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_VMEM_STORE,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=vmem_latency_cycles,
            minimum_issue_separation_cycles=vmem_latency_cycles,
            issue_uses=(IssueUse(_RESOURCE_VMEM_STORE, cycles=1, units=1),),
            hazards=vmem_store_hazards,
            flags=(ScheduleClassFlag.MAY_STORE,),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_VMEM_ATOMIC_RETURN,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=vmem_latency_cycles,
            minimum_issue_separation_cycles=vmem_latency_cycles,
            issue_uses=(
                IssueUse(_RESOURCE_VMEM_LOAD, cycles=1, units=1),
                IssueUse(_RESOURCE_VMEM_STORE, cycles=1, units=1),
            ),
            hazards=vmem_load_hazards,
            flags=(ScheduleClassFlag.MAY_LOAD, ScheduleClassFlag.MAY_STORE),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_VMEM_ATOMIC_NO_RETURN,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=vmem_latency_cycles,
            minimum_issue_separation_cycles=vmem_latency_cycles,
            issue_uses=(
                IssueUse(_RESOURCE_VMEM_LOAD, cycles=1, units=1),
                IssueUse(_RESOURCE_VMEM_STORE, cycles=1, units=1),
            ),
            hazards=vmem_store_hazards,
            flags=(ScheduleClassFlag.MAY_LOAD, ScheduleClassFlag.MAY_STORE),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_FLAT_LOAD,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=vmem_latency_cycles,
            minimum_issue_separation_cycles=vmem_latency_cycles,
            issue_uses=(
                IssueUse(_RESOURCE_VMEM_LOAD, cycles=1, units=1),
                IssueUse(_RESOURCE_LDS_LOAD, cycles=1, units=1),
            ),
            hazards=(*vmem_load_hazards, *lds_load_hazards),
            flags=(ScheduleClassFlag.MAY_LOAD,),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_FLAT_STORE,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=vmem_latency_cycles,
            minimum_issue_separation_cycles=vmem_latency_cycles,
            issue_uses=(
                IssueUse(_RESOURCE_VMEM_STORE, cycles=1, units=1),
                IssueUse(_RESOURCE_LDS_STORE, cycles=1, units=1),
            ),
            hazards=(*vmem_store_hazards, *lds_store_hazards),
            flags=(ScheduleClassFlag.MAY_STORE,),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_FLAT_ATOMIC_RETURN,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=vmem_latency_cycles,
            minimum_issue_separation_cycles=vmem_latency_cycles,
            issue_uses=(
                IssueUse(_RESOURCE_VMEM_LOAD, cycles=1, units=1),
                IssueUse(_RESOURCE_VMEM_STORE, cycles=1, units=1),
                IssueUse(_RESOURCE_LDS_LOAD, cycles=1, units=1),
                IssueUse(_RESOURCE_LDS_STORE, cycles=1, units=1),
            ),
            hazards=(*vmem_load_hazards, *lds_atomic_hazards),
            flags=(
                ScheduleClassFlag.MAY_LOAD,
                ScheduleClassFlag.MAY_STORE,
            ),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_FLAT_ATOMIC_NO_RETURN,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=vmem_latency_cycles,
            minimum_issue_separation_cycles=vmem_latency_cycles,
            issue_uses=(
                IssueUse(_RESOURCE_VMEM_LOAD, cycles=1, units=1),
                IssueUse(_RESOURCE_VMEM_STORE, cycles=1, units=1),
                IssueUse(_RESOURCE_LDS_LOAD, cycles=1, units=1),
                IssueUse(_RESOURCE_LDS_STORE, cycles=1, units=1),
            ),
            hazards=(*vmem_store_hazards, *lds_atomic_hazards),
            flags=(
                ScheduleClassFlag.MAY_LOAD,
                ScheduleClassFlag.MAY_STORE,
            ),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_LDS_LOAD,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=8,
            minimum_issue_separation_cycles=8,
            issue_uses=(IssueUse(_RESOURCE_LDS_LOAD, cycles=1, units=1),),
            hazards=lds_load_hazards,
            flags=(ScheduleClassFlag.MAY_LOAD,),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_LDS_STORE,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=8,
            minimum_issue_separation_cycles=8,
            issue_uses=(IssueUse(_RESOURCE_LDS_STORE, cycles=1, units=1),),
            hazards=lds_store_hazards,
            flags=(ScheduleClassFlag.MAY_STORE,),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_LDS_ATOMIC,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=8,
            minimum_issue_separation_cycles=8,
            issue_uses=(
                IssueUse(_RESOURCE_LDS_LOAD, cycles=1, units=1),
                IssueUse(_RESOURCE_LDS_STORE, cycles=1, units=1),
            ),
            hazards=lds_atomic_hazards,
            flags=(ScheduleClassFlag.MAY_LOAD, ScheduleClassFlag.MAY_STORE),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_LDS_CROSSLANE,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=8,
            minimum_issue_separation_cycles=8,
            issue_uses=(IssueUse(_RESOURCE_LDS_CROSSLANE, cycles=1, units=1),),
            hazards=lds_crosslane_hazards,
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_BARRIER,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_CONTROL, cycles=1, units=1),),
            flags=(ScheduleClassFlag.CONTROL,),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_CACHE_CONTROL,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_CONTROL, cycles=1, units=1),),
            flags=(ScheduleClassFlag.CONTROL,),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_SMEM_CACHE_CONTROL,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_SMEM, cycles=1, units=1),),
            hazards=_SMEM_WAIT_HAZARDS,
            flags=(ScheduleClassFlag.CONTROL, ScheduleClassFlag.MAY_STORE),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_VMEM_CACHE_INVALIDATE,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_VMEM_LOAD, cycles=1, units=1),),
            hazards=_VMEM_LOAD_WAIT_HAZARDS,
            flags=(ScheduleClassFlag.CONTROL, ScheduleClassFlag.MAY_LOAD),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_VMEM_CACHE_WRITEBACK,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_VMEM_STORE, cycles=1, units=1),),
            hazards=_VMEM_STORE_WAIT_HAZARDS,
            flags=(ScheduleClassFlag.CONTROL, ScheduleClassFlag.MAY_STORE),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_MODE_CONTROL,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_CONTROL, cycles=1, units=1),),
            flags=(ScheduleClassFlag.CONTROL,),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_MESSAGE,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_CONTROL, cycles=1, units=1),),
            hazards=_SMEM_WAIT_HAZARDS,
            flags=(ScheduleClassFlag.CONTROL,),
            model_quality=ModelQuality.FALLBACK,
        ),
    )


def _asm(
    *,
    mnemonic: str | None = None,
    native_assembly_mnemonic: str | None = None,
    results: tuple[str, ...] = (),
    operands: tuple[str, ...] = (),
    immediates: tuple[str, ...] = (),
    named_immediates: bool = False,
    native_assembly_values: tuple[NativeAsmValue, ...] = (),
) -> tuple[AsmForm, ...]:
    return (
        AsmForm(
            mnemonic=mnemonic,
            native_assembly_mnemonic=native_assembly_mnemonic,
            results=results,
            operands=operands,
            immediates=tuple(
                AsmImmediate(field_name, name=field_name if named_immediates else None)
                for field_name in immediates
            ),
            native_assembly_values=native_assembly_values,
        ),
    )


def _native_result(field_name: str) -> NativeAsmValue:
    return NativeAsmValue(NativeAsmValueKind.RESULT, field_name=field_name)


def _native_operand(field_name: str) -> NativeAsmValue:
    return NativeAsmValue(NativeAsmValueKind.OPERAND, field_name=field_name)


def _native_negated_operand(field_name: str) -> NativeAsmValue:
    return NativeAsmValue(NativeAsmValueKind.NEGATED_OPERAND, field_name=field_name)


def _native_register_part(field_name: str) -> NativeAsmValue:
    return NativeAsmValue(NativeAsmValueKind.REGISTER_PART, field_name=field_name)


def _native_literal(spelling: str) -> NativeAsmValue:
    return NativeAsmValue(NativeAsmValueKind.LITERAL, literal=spelling)


def _native_modifier_literal(spelling: str) -> NativeAsmValue:
    return NativeAsmValue(NativeAsmValueKind.MODIFIER_LITERAL, literal=spelling)


def _native_i64_immediate(field_name: str) -> NativeAsmValue:
    return NativeAsmValue(NativeAsmValueKind.IMMEDIATE_I64, field_name=field_name)


def _v_source_immediate_asm(
    native_mnemonic: str,
    source_field: str,
    *,
    operands: tuple[str, ...],
    mnemonic: str | None = None,
    result: str = "dst",
    immediate: str = "imm32",
    named_immediate: bool = False,
) -> tuple[AsmForm, ...]:
    """Place the immediate in its encoded source slot in native assembly."""
    sources = [_native_operand(name) for name in operands]
    source_index = ("SRC0", "SRC1", "SRC2")[: len(sources) + 1].index(source_field)
    sources.insert(source_index, _native_i64_immediate(immediate))
    return _asm(
        mnemonic=mnemonic,
        native_assembly_mnemonic=native_mnemonic,
        results=(result,),
        operands=operands,
        immediates=(immediate,),
        named_immediates=named_immediate,
        native_assembly_values=(_native_result(result), *sources),
    )


def _native_unsigned_hex_immediate(field_name: str, bit_width: int) -> NativeAsmValue:
    return NativeAsmValue(
        NativeAsmValueKind.IMMEDIATE_UNSIGNED_HEX,
        field_name=field_name,
        bit_width=bit_width,
    )


def _native_amdgpu_delay_alu_immediate(field_name: str) -> NativeAsmValue:
    return NativeAsmValue(
        NativeAsmValueKind.IMMEDIATE_TARGET_FORMAT,
        field_name=field_name,
        target_format_id=AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_DELAY_ALU,
    )


def _native_amdgpu_scale_sel_immediate(field_name: str) -> NativeAsmValue:
    return NativeAsmValue(
        NativeAsmValueKind.IMMEDIATE_TARGET_FORMAT,
        field_name=field_name,
        target_format_id=AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_SCALE_SEL,
    )


def _native_amdgpu_dpp_ctrl_immediate(field_name: str) -> NativeAsmValue:
    return NativeAsmValue(
        NativeAsmValueKind.IMMEDIATE_TARGET_FORMAT,
        field_name=field_name,
        target_format_id=AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_DPP_CTRL,
    )


def _native_amdgpu_dpp8_immediate(field_name: str) -> NativeAsmValue:
    return NativeAsmValue(
        NativeAsmValueKind.IMMEDIATE_TARGET_FORMAT,
        field_name=field_name,
        target_format_id=AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_DPP8,
    )


def _native_amdgpu_dpp_bank_mask_immediate(field_name: str) -> NativeAsmValue:
    return NativeAsmValue(
        NativeAsmValueKind.IMMEDIATE_TARGET_FORMAT,
        field_name=field_name,
        target_format_id=AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_DPP_BANK_MASK,
    )


def _native_amdgpu_named_bit_list_immediate(
    field_name: str, bit_width: int, *, name: str | None = None
) -> NativeAsmValue:
    if bit_width <= 0 or bit_width >= 64:
        raise ValueError("AMDGPU named bit-list width must be in [1, 63]")
    return NativeAsmValue(
        NativeAsmValueKind.IMMEDIATE_TARGET_FORMAT,
        field_name=field_name,
        literal=name or field_name,
        bit_width=bit_width,
        target_format_id=AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_NAMED_BIT_LIST,
    )


def _native_amdgpu_named_i64_immediate(
    field_name: str, *, name: str | None = None
) -> NativeAsmValue:
    return NativeAsmValue(
        NativeAsmValueKind.IMMEDIATE_TARGET_FORMAT,
        field_name=field_name,
        literal=name or field_name,
        target_format_id=AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_NAMED_I64,
    )


def _native_amdgpu_required_named_i64_immediate(
    field_name: str, *, name: str | None = None
) -> NativeAsmValue:
    return NativeAsmValue(
        NativeAsmValueKind.IMMEDIATE_TARGET_FORMAT,
        field_name=field_name,
        literal=name or field_name,
        target_format_id=AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_REQUIRED_NAMED_I64,
    )


def _native_amdgpu_named_flag_immediate(
    field_name: str, *, name: str | None = None
) -> NativeAsmValue:
    return NativeAsmValue(
        NativeAsmValueKind.IMMEDIATE_TARGET_FORMAT,
        field_name=field_name,
        literal=name or field_name,
        target_format_id=AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_NAMED_FLAG,
    )


def _native_amdgpu_gfx12_scope_immediate(field_name: str) -> NativeAsmValue:
    return NativeAsmValue(
        NativeAsmValueKind.IMMEDIATE_TARGET_FORMAT,
        field_name=field_name,
        literal="scope",
        target_format_id=AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_GFX12_SCOPE,
    )


def _native_amdgpu_gfx12_temporal_immediate(
    field_name: str, operation: Literal["load", "store", "atomic"]
) -> NativeAsmValue:
    format_id = {
        "load": AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_GFX12_LOAD_TEMPORAL,
        "store": AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_GFX12_STORE_TEMPORAL,
        "atomic": AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_GFX12_ATOMIC_TEMPORAL,
    }[operation]
    return NativeAsmValue(
        NativeAsmValueKind.IMMEDIATE_TARGET_FORMAT,
        field_name=field_name,
        literal="th",
        target_format_id=format_id,
    )


def _literal_operand_form(
    *,
    replacement_descriptor: str,
    source_operand: str,
    immediate_field: str = "imm32",
    match_kind: OperandFormMatchKind = OperandFormMatchKind.ALL_EQUAL_EXACT_I64,
) -> OperandForm:
    return OperandForm(
        replacement_descriptor=replacement_descriptor,
        matches=(
            OperandFormMatch(
                source_operand=source_operand,
                match_kind=match_kind,
            ),
        ),
        immediate_action=OperandFormImmediateAction.SET_MATCHED_I64,
        immediate_field=immediate_field,
        immediate_source_operand=source_operand,
    )


def _soffset_zero_operand_form(*, replacement_descriptor: str) -> OperandForm:
    return OperandForm(
        replacement_descriptor=replacement_descriptor,
        matches=(
            OperandFormMatch(
                source_operand="soffset",
                match_kind=OperandFormMatchKind.ALL_EQUAL_I64,
                match_i64=0,
            ),
        ),
    )


def _soffset_offset_operand_form(*, replacement_descriptor: str) -> OperandForm:
    return OperandForm(
        replacement_descriptor=replacement_descriptor,
        matches=(
            OperandFormMatch(
                source_operand="soffset",
                match_kind=OperandFormMatchKind.ALL_EQUAL_EXACT_I64,
            ),
        ),
        immediate_action=OperandFormImmediateAction.ADD_MATCHED_I64,
        immediate_field="offset",
        immediate_source_operand="soffset",
    )


def _buffer_off_zero_operand_form(*, replacement_descriptor: str) -> OperandForm:
    return OperandForm(
        replacement_descriptor=replacement_descriptor,
        matches=(
            OperandFormMatch(
                source_operand="vaddr",
                match_kind=OperandFormMatchKind.ALL_EQUAL_I64,
                match_i64=0,
            ),
            OperandFormMatch(
                source_operand="soffset",
                match_kind=OperandFormMatchKind.ALL_EQUAL_I64,
                match_i64=0,
            ),
        ),
    )


def _buffer_soffset_offset_operand_form(*, replacement_descriptor: str) -> OperandForm:
    return OperandForm(
        replacement_descriptor=replacement_descriptor,
        matches=(
            OperandFormMatch(
                source_operand="soffset",
                match_kind=OperandFormMatchKind.ALL_EQUAL_EXACT_I64,
            ),
        ),
        immediate_action=OperandFormImmediateAction.ADD_MATCHED_I64,
        immediate_field="offset",
        immediate_source_operand="soffset",
    )


def _sgpr_result(
    field_name: str = "dst", *, units: int = 1, register_part: str | None = None
) -> Operand:
    return Operand(
        field_name,
        OperandRole.RESULT,
        (replace(_SGPR_ALT[0], register_part=register_part),),
        unit_count=units,
    )


def _sgpr_operand(
    field_name: str, *, units: int = 1, register_part: str | None = None
) -> Operand:
    return Operand(
        field_name,
        OperandRole.OPERAND,
        (replace(_SGPR_ALT[0], register_part=register_part),),
        unit_count=units,
    )


def _sgpr_predicate(field_name: str, *, units: int = 1) -> Operand:
    return Operand(field_name, OperandRole.PREDICATE, _SGPR_ALT, unit_count=units)


def _sgpr_resource(field_name: str, *, units: int = 1) -> Operand:
    return Operand(field_name, OperandRole.RESOURCE, _SGPR_ALT, unit_count=units)


def _m0_implicit_resource(field_name: str = "m0") -> Operand:
    return Operand(
        field_name,
        OperandRole.RESOURCE,
        _M0_ALT,
        flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_READ),
        unit_count=1,
    )


def _m0_result(field_name: str = "dst") -> Operand:
    return Operand(
        field_name,
        OperandRole.RESULT,
        _M0_ALT,
        flags=(OperandFlag.STATE_WRITE,),
        unit_count=1,
    )


def _scc_result(field_name: str = "scc") -> Operand:
    return Operand(
        field_name,
        OperandRole.RESULT,
        _SCC_ALT,
        flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_WRITE),
        unit_count=1,
    )


def _scc_clobber(field_name: str = "scc") -> Operand:
    return Operand(
        field_name,
        OperandRole.IMPLICIT,
        _SCC_ALT,
        flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_WRITE),
        unit_count=1,
    )


def _scc_state_read(field_name: str = "scc_in") -> Operand:
    return Operand(
        field_name,
        OperandRole.IMPLICIT,
        _SCC_ALT,
        flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_READ),
        unit_count=1,
    )


def _vcc_state_read(field_name: str = "vcc_in") -> Operand:
    return Operand(
        field_name,
        OperandRole.IMPLICIT,
        _VCC_ALT,
        flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_READ),
        unit_count=1,
    )


def _vcc_result(field_name: str = "vcc") -> Operand:
    return Operand(
        field_name,
        OperandRole.RESULT,
        _VCC_ALT,
        flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_WRITE),
        unit_count=1,
    )


def _vcc_predicate(field_name: str) -> Operand:
    return Operand(
        field_name,
        OperandRole.PREDICATE,
        _VCC_ALT,
        flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_READ),
        unit_count=1,
    )


def _scc_predicate(field_name: str) -> Operand:
    return Operand(
        field_name,
        OperandRole.PREDICATE,
        _SCC_ALT,
        flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_READ),
        unit_count=1,
    )


def _exec_clobber(field_name: str = "exec") -> Operand:
    return Operand(
        field_name,
        OperandRole.IMPLICIT,
        _EXEC_ALT,
        flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_WRITE),
        unit_count=1,
    )


def _exec_state_read(field_name: str = "exec_in") -> Operand:
    return Operand(
        field_name,
        OperandRole.IMPLICIT,
        _EXEC_ALT,
        flags=(
            OperandFlag.IMPLICIT,
            OperandFlag.STATE_READ,
            OperandFlag.SCHEDULE_ONLY_STATE,
        ),
        unit_count=1,
    )


def _exec_value_read(field_name: str = "exec_in") -> Operand:
    return Operand(
        field_name,
        OperandRole.IMPLICIT,
        _EXEC_ALT,
        flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_READ),
        unit_count=1,
    )


def _mode_state_read(field_name: str = "mode_in") -> Operand:
    return Operand(
        field_name,
        OperandRole.IMPLICIT,
        _MODE_ALT,
        flags=(
            OperandFlag.IMPLICIT,
            OperandFlag.STATE_READ,
            OperandFlag.SCHEDULE_ONLY_STATE,
        ),
        unit_count=1,
    )


def _mode_state_write(field_name: str = "mode") -> Operand:
    return Operand(
        field_name,
        OperandRole.IMPLICIT,
        _MODE_ALT,
        flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_WRITE),
        unit_count=1,
    )


def _is_exec_state_read(operand: Operand) -> bool:
    return (
        OperandFlag.STATE_READ in operand.flags
        and len(operand.reg_alts) == 1
        and operand.reg_alts[0].reg_class == _REG_EXEC
    )


def _is_mode_state_read(operand: Operand) -> bool:
    return (
        OperandFlag.STATE_READ in operand.flags
        and len(operand.reg_alts) == 1
        and operand.reg_alts[0].reg_class == _REG_MODE
    )


def _with_execution_mask_state_read(descriptor: Descriptor) -> Descriptor:
    if not _amdgpu_schedule_class_reads_exec_state(descriptor.schedule_class):
        return descriptor
    if any(_is_exec_state_read(operand) for operand in descriptor.operands):
        return descriptor
    operand = _exec_state_read()
    if DescriptorFlag.SAFE_TO_SPECULATE in descriptor.flags:
        operand = replace(operand, flags=(*operand.flags, OperandFlag.EXECUTION_MASK))
    return replace(descriptor, operands=(*descriptor.operands, operand))


def _with_execution_mask_state_reads(
    descriptors: tuple[Descriptor, ...],
) -> tuple[Descriptor, ...]:
    return tuple(
        _with_execution_mask_state_read(descriptor) for descriptor in descriptors
    )


def _with_mode_state_read(descriptor: Descriptor) -> Descriptor:
    if any(_is_mode_state_read(operand) for operand in descriptor.operands):
        return descriptor
    return replace(descriptor, operands=(*descriptor.operands, _mode_state_read()))


def _vgpr_result(
    field_name: str = "dst",
    *,
    units: int = 1,
    register_part: str | None = None,
    address_map_kind: OperandAddressMapKind = OperandAddressMapKind.DIRECT,
    addressable_unit_count: int = 0,
) -> Operand:
    return Operand(
        field_name,
        OperandRole.RESULT,
        (replace(_VGPR_ALT[0], register_part=register_part),),
        unit_count=units,
        address_map_kind=address_map_kind,
        addressable_unit_count=addressable_unit_count,
    )


def _vgpr_operand(
    field_name: str,
    *,
    units: int = 1,
    register_part: str | None = None,
    address_map_kind: OperandAddressMapKind = OperandAddressMapKind.DIRECT,
    addressable_unit_count: int = 0,
) -> Operand:
    return Operand(
        field_name,
        OperandRole.OPERAND,
        (replace(_VGPR_ALT[0], register_part=register_part),),
        unit_count=units,
        address_map_kind=address_map_kind,
        addressable_unit_count=addressable_unit_count,
    )


def _mubuf_vaddr_operand(field_name: str = "vaddr") -> AmdgpuOperandOverlay:
    return AmdgpuOperandOverlay(
        "VADDR",
        _vgpr_operand(field_name),
        size_exception_reason=_MUBUF_VADDR_OFFSET_ONLY_SIZE_REASON,
    )


def _global_addr_operand(
    xml_field_name: str, *, units: int, has_saddr: bool
) -> AmdgpuOperandOverlay:
    return AmdgpuOperandOverlay(
        xml_field_name,
        _vgpr_operand("addr", units=units),
        size_exception_reason=(
            _GLOBAL_SADDR_OFFSET_ONLY_SIZE_REASON if has_saddr and units == 1 else None
        ),
    )


def _sgpr_vgpr_operand(field_name: str, *, units: int = 1) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _SGPR_VGPR_ALT, unit_count=units)


def _vgpr_const_operand(field_name: str, *, units: int = 1) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _VGPR_CONST_ALT, unit_count=units)


def _vgpr_agpr_result(field_name: str = "dst", *, units: int = 1) -> Operand:
    return Operand(field_name, OperandRole.RESULT, _VGPR_AGPR_ALT, unit_count=units)


def _vgpr_agpr_operand(field_name: str, *, units: int = 1) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _VGPR_AGPR_ALT, unit_count=units)


def _vgpr_agpr_const_operand(field_name: str, *, units: int = 1) -> Operand:
    return Operand(
        field_name, OperandRole.OPERAND, _VGPR_AGPR_CONST_ALT, unit_count=units
    )


def _u32_immediate(field_name: str = "imm32") -> Immediate:
    return Immediate(
        field_name,
        ImmediateKind.UNSIGNED,
        bit_width=32,
        unsigned_max=(2**32) - 1,
    )


def _source_inline_u32_immediate(field_name: str = "imm32") -> Immediate:
    return Immediate(
        field_name,
        ImmediateKind.UNSIGNED,
        bit_width=32,
        unsigned_max=64,
        encoding_id=_SOURCE_INLINE_U32_ENCODING_ID,
    )


def _source_inline_u32_16_immediate(field_name: str = "imm32") -> Immediate:
    return Immediate(
        field_name,
        ImmediateKind.ENUM,
        bit_width=32,
        flags=(ImmediateFlag.DEFAULT_VALUE,),
        enum_domain=_AMDGPU_INLINE_U32_16_ENUM_DOMAIN_NAME,
        encoding_id=_SOURCE_INLINE_U32_ENCODING_ID,
        default_value=16,
    )


def _source_inline_f32_immediate(field_name: str = "imm32") -> Immediate:
    return Immediate(
        field_name,
        ImmediateKind.ENUM,
        bit_width=32,
        enum_domain=_AMDGPU_INLINE_F32_ENUM_DOMAIN_NAME,
        encoding_id=_SOURCE_INLINE_F32_ENCODING_ID,
    )


_U32_IMMEDIATE = _u32_immediate()

_SOURCE_INLINE_U32_IMMEDIATE = _source_inline_u32_immediate()
_SOURCE_INLINE_U32_16_IMMEDIATE = _source_inline_u32_16_immediate()
_SOURCE_INLINE_F32_IMMEDIATE = _source_inline_f32_immediate()

_DPP_CTRL_IMMEDIATE = Immediate(
    "dpp_ctrl",
    ImmediateKind.UNSIGNED,
    bit_width=9,
    unsigned_max=0x1FF,
)

_DPP8_IMMEDIATE = Immediate(
    "dpp8",
    ImmediateKind.UNSIGNED,
    bit_width=24,
    encoding_slices=tuple(
        ImmediateEncodingSlice(
            amdgpu_encoding_field_id(f"LANE_SEL_{lane}"), lane * 3, 3
        )
        for lane in range(8)
    ),
    unsigned_max=0xFFFFFF,
)

_DPP_BANK_MASK_IMMEDIATE = Immediate(
    "bank_mask",
    ImmediateKind.UNSIGNED,
    bit_width=4,
    unsigned_max=0xF,
)

_LITERAL_U32_IMMEDIATE = replace(
    _U32_IMMEDIATE,
    encoding_field_id=amdgpu_encoding_field_id("LITERAL"),
    encoding_id=_SOURCE_LITERAL_U32_ENCODING_ID,
)

_HAL_BUFFER_DESCRIPTOR_EXTENT_IMMEDIATE = Immediate(
    "extent",
    ImmediateKind.UNSIGNED,
    bit_width=32,
    unsigned_max=(2**32) - 1,
)

_HAL_BUFFER_DESCRIPTOR_CACHE_SWIZZLE_STRIDE_IMMEDIATE = Immediate(
    "cache_swizzle_stride",
    ImmediateKind.UNSIGNED,
    bit_width=14,
    unsigned_max=(2**14) - 1,
)


_MANUAL_SCALAR_DESCRIPTOR_KEYS = (
    "amdgpu.s_mov_b64.symbol",
    "amdgpu.s_mov_b32",
    "amdgpu.s_mov_b32_vcc.imm",
    "amdgpu.s_getpc_b64",
    "amdgpu.s_mov_b32_m0",
    "amdgpu.s_mov_b32_m0.imm",
    "amdgpu.s_mov_b64_exec",
    "amdgpu.s_mov_b64_exec.full",
    "amdgpu.s_mov_b64_exec_read",
    "amdgpu.s_andn2_b64_exec",
    "amdgpu.s_xor_b64_exec",
)


def _s_mov_b32_contract_overlay() -> AmdgpuDescriptorOverlay:
    return AmdgpuDescriptorOverlay(
        descriptor_key="amdgpu.s_mov_b32",
        instruction_name="S_MOV_B32",
        mnemonic="s_mov_b32",
        encoding_name="ENC_SOP1",
        semantic_tag="integer.const.u32",
        schedule_class=_SCHEDULE_SALU,
        operands=(AmdgpuOperandOverlay("SDST", _sgpr_result()),),
        op_kind=DescriptorOpKind.CONST,
        asm_forms=_asm(results=("dst",), immediates=("imm32",)),
        immediates=(_U32_IMMEDIATE,),
        constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0),),
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _s_mov_b64_exec_read_contract_overlay() -> AmdgpuDescriptorOverlay:
    return AmdgpuDescriptorOverlay(
        descriptor_key="amdgpu.s_mov_b64_exec_read",
        instruction_name="S_MOV_B64",
        mnemonic="s_mov_b64",
        encoding_name="ENC_SOP1",
        semantic_tag="control.exec.read",
        schedule_class=_SCHEDULE_SALU,
        operands=(AmdgpuOperandOverlay("SDST", _sgpr_result(units=2)),),
        implicit_operands=(
            AmdgpuImplicitOperandOverlay(
                "OPR_SSRC",
                descriptor_operand=_exec_value_read(),
                xml_operand_required=False,
            ),
        ),
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _manual_scalar_descriptors(
    spec: AmdgpuIsaFactSource,
) -> tuple[Descriptor, ...]:
    s_mov_b32_opcode = _instruction_encoding_opcode(spec, "S_MOV_B32", "ENC_SOP1")
    s_getpc_b64_opcode = _instruction_encoding_opcode(spec, "S_GETPC_B64", "ENC_SOP1")
    s_mov_b64_opcode = _instruction_encoding_opcode(spec, "S_MOV_B64", "ENC_SOP1")
    s_andn2_b64_opcode = _instruction_encoding_opcode(
        spec, "S_ANDN2_B64", "ENC_SOP2", include_aliases=True
    )
    s_xor_b64_opcode = _instruction_encoding_opcode(spec, "S_XOR_B64", "ENC_SOP2")
    return (
        Descriptor(
            key="amdgpu.s_mov_b32",
            mnemonic="s_mov_b32",
            semantic_tag="integer.const.u32",
            operands=(_sgpr_result(),),
            op_kind=DescriptorOpKind.CONST,
            immediates=(_U32_IMMEDIATE,),
            asm_forms=_asm(results=("dst",), immediates=("imm32",)),
            schedule_class=_SCHEDULE_SALU,
            encoding_format_id=AMDGPU_ENCODING_FORMAT_SOP1,
            encoding_id=s_mov_b32_opcode,
            constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0),),
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        Descriptor(
            key="amdgpu.s_mov_b32_vcc.imm",
            mnemonic="s_mov_b32",
            semantic_tag="predicate.vcc.const.u32",
            operands=(_vcc_result("mask"),),
            op_kind=DescriptorOpKind.CONST,
            immediates=(_LITERAL_U32_IMMEDIATE,),
            encoding_field_values=(
                EncodingFieldValue(
                    amdgpu_encoding_field_id("SDST"),
                    spec.operand_predefined_value("OPR_SDST", "VCC_LO"),
                ),
                EncodingFieldValue(
                    amdgpu_encoding_field_id("SSRC0"),
                    spec.operand_predefined_value("OPR_SSRC", "SRC_LITERAL"),
                ),
            ),
            asm_forms=_asm(
                mnemonic="s_mov_b32_vcc_imm",
                native_assembly_mnemonic="s_mov_b32",
                results=("mask",),
                immediates=("imm32",),
                native_assembly_values=(
                    _native_literal("vcc_lo"),
                    _native_i64_immediate("imm32"),
                ),
            ),
            schedule_class=_SCHEDULE_SALU,
            encoding_format_id=AMDGPU_ENCODING_FORMAT_SOP1_LITERAL,
            encoding_id=s_mov_b32_opcode,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        Descriptor(
            key="amdgpu.s_getpc_b64",
            mnemonic="s_getpc_b64",
            semantic_tag="address.pc.get.u64",
            operands=(
                Operand(
                    "pc",
                    OperandRole.RESULT,
                    _SGPR_ALT,
                    encoding_field_id=amdgpu_encoding_field_id("SDST"),
                    unit_count=2,
                ),
            ),
            encoding_field_values=(
                EncodingFieldValue(amdgpu_encoding_field_id("SSRC0"), 0),
            ),
            asm_forms=_asm(results=("pc",)),
            schedule_class=_SCHEDULE_SALU,
            encoding_format_id=AMDGPU_ENCODING_FORMAT_SOP1,
            encoding_id=s_getpc_b64_opcode,
            effects=(_PC_RELATIVE_EFFECT,),
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        Descriptor(
            key="amdgpu.s_mov_b64.symbol",
            mnemonic="s_mov_b64_symbol",
            semantic_tag="address.symbol.u64",
            operands=(
                Operand("address", OperandRole.RESULT, _SGPR_ALT, unit_count=2),
                _scc_clobber(),
            ),
            immediates=(
                Immediate(
                    "symbol",
                    ImmediateKind.SYMBOL,
                    flags=(ImmediateFlag.DATA_SYMBOL,),
                    bit_width=32,
                    unsigned_max=(2**32) - 1,
                ),
                Immediate(
                    "byte_offset",
                    ImmediateKind.UNSIGNED,
                    flags=(ImmediateFlag.DEFAULT_VALUE,),
                    bit_width=64,
                    unsigned_max=(2**63) - 1,
                    default_value=0,
                ),
            ),
            asm_forms=_asm(
                results=("address",),
                immediates=("symbol", "byte_offset"),
                named_immediates=True,
            ),
            schedule_class=_SCHEDULE_SYMBOL_ADDRESS,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        Descriptor(
            key="amdgpu.s_mov_b32_m0",
            mnemonic="s_mov_b32",
            semantic_tag="special.m0.move.u32",
            operands=(
                _m0_result(),
                Operand(
                    "src",
                    OperandRole.OPERAND,
                    _SGPR_ALT,
                    encoding_field_id=amdgpu_encoding_field_id("SSRC0"),
                ),
            ),
            encoding_field_values=(
                EncodingFieldValue(
                    amdgpu_encoding_field_id("SDST"),
                    spec.operand_predefined_value("OPR_SDST_M0", "M0"),
                ),
            ),
            asm_forms=_asm(
                mnemonic="s_mov_b32_m0",
                native_assembly_mnemonic="s_mov_b32",
                results=("dst",),
                operands=("src",),
                native_assembly_values=(
                    _native_result("dst"),
                    _native_operand("src"),
                ),
            ),
            schedule_class=_SCHEDULE_SALU,
            encoding_format_id=AMDGPU_ENCODING_FORMAT_SOP1,
            encoding_id=s_mov_b32_opcode,
            flags=(DescriptorFlag.DEAD_REMOVABLE, DescriptorFlag.STATE_ASSIGNMENT),
        ),
        Descriptor(
            key="amdgpu.s_mov_b32_m0.imm",
            mnemonic="s_mov_b32",
            semantic_tag="special.m0.const.u32",
            operands=(_m0_result(),),
            op_kind=DescriptorOpKind.CONST,
            immediates=(_U32_IMMEDIATE,),
            encoding_field_values=(
                EncodingFieldValue(
                    amdgpu_encoding_field_id("SDST"),
                    spec.operand_predefined_value("OPR_SDST_M0", "M0"),
                ),
            ),
            asm_forms=_asm(
                mnemonic="s_mov_b32_m0_imm",
                native_assembly_mnemonic="s_mov_b32",
                results=("dst",),
                immediates=("imm32",),
                native_assembly_values=(
                    _native_result("dst"),
                    _native_i64_immediate("imm32"),
                ),
            ),
            schedule_class=_SCHEDULE_SALU,
            encoding_format_id=AMDGPU_ENCODING_FORMAT_SOP1,
            encoding_id=s_mov_b32_opcode,
            flags=(DescriptorFlag.DEAD_REMOVABLE, DescriptorFlag.STATE_ASSIGNMENT),
        ),
        Descriptor(
            key="amdgpu.s_mov_b64_exec",
            mnemonic="s_mov_b64",
            semantic_tag="control.exec.restore",
            operands=(
                Operand(
                    "src",
                    OperandRole.OPERAND,
                    _SGPR_ALT,
                    encoding_field_id=amdgpu_encoding_field_id("SSRC0"),
                    unit_count=2,
                ),
                _exec_clobber(),
            ),
            encoding_field_values=(
                EncodingFieldValue(
                    amdgpu_encoding_field_id("SDST"),
                    spec.operand_predefined_value("OPR_SDST_EXEC", "EXEC_LO"),
                ),
            ),
            asm_forms=_asm(
                mnemonic="s_mov_b64_exec",
                native_assembly_mnemonic="s_mov_b64",
                operands=("src",),
                native_assembly_values=(
                    _native_literal("exec"),
                    _native_operand("src"),
                ),
            ),
            effects=(_CONVERGENT_EFFECT,),
            schedule_class=_SCHEDULE_SALU,
            encoding_format_id=AMDGPU_ENCODING_FORMAT_SOP1,
            encoding_id=s_mov_b64_opcode,
            flags=(DescriptorFlag.SIDE_EFFECTING,),
        ),
        Descriptor(
            key="amdgpu.s_mov_b64_exec.full",
            mnemonic="s_mov_b64",
            semantic_tag="control.exec.full",
            operands=(_exec_clobber(),),
            encoding_field_values=(
                EncodingFieldValue(
                    amdgpu_encoding_field_id("SDST"),
                    spec.operand_predefined_value("OPR_SDST_EXEC", "EXEC_LO"),
                ),
                EncodingFieldValue(
                    amdgpu_encoding_field_id("SSRC0"),
                    spec.operand_predefined_value("OPR_SSRC", "-1"),
                ),
            ),
            asm_forms=_asm(
                mnemonic="s_mov_b64_exec_full",
                native_assembly_mnemonic="s_mov_b64",
                native_assembly_values=(
                    _native_literal("exec"),
                    _native_literal("-1"),
                ),
            ),
            effects=(_CONVERGENT_EFFECT,),
            schedule_class=_SCHEDULE_SALU,
            encoding_format_id=AMDGPU_ENCODING_FORMAT_SOP1,
            encoding_id=s_mov_b64_opcode,
            flags=(DescriptorFlag.SIDE_EFFECTING,),
        ),
        Descriptor(
            key="amdgpu.s_mov_b64_exec_read",
            mnemonic="s_mov_b64",
            semantic_tag="control.exec.read",
            operands=(
                Operand(
                    "dst",
                    OperandRole.RESULT,
                    _SGPR_ALT,
                    encoding_field_id=amdgpu_encoding_field_id("SDST"),
                    unit_count=2,
                ),
                _exec_value_read(),
            ),
            encoding_field_values=(
                EncodingFieldValue(
                    amdgpu_encoding_field_id("SSRC0"),
                    spec.operand_predefined_value("OPR_SSRC", "EXEC_LO"),
                ),
            ),
            asm_forms=_asm(mnemonic="s_mov_b64_exec_read", results=("dst",)),
            schedule_class=_SCHEDULE_SALU,
            encoding_format_id=AMDGPU_ENCODING_FORMAT_SOP1,
            encoding_id=s_mov_b64_opcode,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        Descriptor(
            key="amdgpu.s_andn2_b64_exec",
            mnemonic="s_andn2_b64",
            semantic_tag="control.exec.and_not",
            operands=(
                _scc_result("active"),
                Operand(
                    "saved_exec",
                    OperandRole.OPERAND,
                    _SGPR_ALT,
                    encoding_field_id=amdgpu_encoding_field_id("SSRC0"),
                    unit_count=2,
                ),
                Operand(
                    "condition",
                    OperandRole.OPERAND,
                    _SGPR_ALT,
                    encoding_field_id=amdgpu_encoding_field_id("SSRC1"),
                    unit_count=2,
                ),
                _exec_clobber("exec_out"),
            ),
            encoding_field_values=(
                EncodingFieldValue(
                    amdgpu_encoding_field_id("SDST"),
                    spec.operand_predefined_value("OPR_SDST_EXEC", "EXEC_LO"),
                ),
            ),
            asm_forms=_asm(
                mnemonic="s_andn2_b64_exec",
                native_assembly_mnemonic="s_andn2_b64",
                results=("active",),
                operands=("saved_exec", "condition"),
                native_assembly_values=(
                    _native_literal("exec"),
                    _native_operand("saved_exec"),
                    _native_operand("condition"),
                ),
            ),
            effects=(_CONVERGENT_EFFECT,),
            schedule_class=_SCHEDULE_SALU,
            encoding_format_id=AMDGPU_ENCODING_FORMAT_SOP2,
            encoding_id=s_andn2_b64_opcode,
            flags=(DescriptorFlag.SIDE_EFFECTING,),
        ),
        Descriptor(
            key="amdgpu.s_xor_b64_exec",
            mnemonic="s_xor_b64",
            semantic_tag="control.exec.xor",
            operands=(
                _scc_result("active"),
                Operand(
                    "src",
                    OperandRole.OPERAND,
                    _SGPR_ALT,
                    encoding_field_id=amdgpu_encoding_field_id("SSRC0"),
                    unit_count=2,
                ),
                _exec_clobber("exec_out"),
                _exec_state_read(),
            ),
            encoding_field_values=(
                EncodingFieldValue(
                    amdgpu_encoding_field_id("SDST"),
                    spec.operand_predefined_value("OPR_SDST_EXEC", "EXEC_LO"),
                ),
                EncodingFieldValue(
                    amdgpu_encoding_field_id("SSRC1"),
                    spec.operand_predefined_value("OPR_SSRC", "EXEC_LO"),
                ),
            ),
            asm_forms=_asm(
                mnemonic="s_xor_b64_exec", results=("active",), operands=("src",)
            ),
            effects=(_CONVERGENT_EFFECT,),
            schedule_class=_SCHEDULE_SALU,
            encoding_format_id=AMDGPU_ENCODING_FORMAT_SOP2,
            encoding_id=s_xor_b64_opcode,
            flags=(DescriptorFlag.SIDE_EFFECTING,),
        ),
    )


_VMCNT_IMMEDIATE = Immediate(
    "vmcnt",
    ImmediateKind.UNSIGNED,
    flags=(ImmediateFlag.DEFAULT_VALUE,),
    bit_width=6,
    encoding_id=_WAIT_COUNTER_VMEM_ENCODING_ID,
    unsigned_max=(2**6) - 1,
    default_value=(2**6) - 1,
)

_LGKMCNT_4BIT_IMMEDIATE = Immediate(
    "lgkmcnt",
    ImmediateKind.UNSIGNED,
    flags=(ImmediateFlag.DEFAULT_VALUE,),
    bit_width=4,
    encoding_id=_WAIT_COUNTER_LGKM_ENCODING_ID,
    unsigned_max=(2**4) - 1,
    default_value=(2**4) - 1,
)

_LGKMCNT_6BIT_IMMEDIATE = Immediate(
    "lgkmcnt",
    ImmediateKind.UNSIGNED,
    flags=(ImmediateFlag.DEFAULT_VALUE,),
    bit_width=6,
    encoding_id=_WAIT_COUNTER_LGKM_ENCODING_ID,
    unsigned_max=(2**6) - 1,
    default_value=(2**6) - 1,
)

_LOADCNT_IMMEDIATE = Immediate(
    "loadcnt",
    ImmediateKind.UNSIGNED,
    bit_width=6,
    encoding_id=_WAIT_COUNTER_VMEM_LOAD_ENCODING_ID,
    unsigned_max=(2**6) - 1,
)

_STORECNT_IMMEDIATE = Immediate(
    "storecnt",
    ImmediateKind.UNSIGNED,
    bit_width=6,
    encoding_id=_WAIT_COUNTER_VMEM_STORE_ENCODING_ID,
    unsigned_max=(2**6) - 1,
)

_VSCNT_IMMEDIATE = Immediate(
    "vscnt",
    ImmediateKind.UNSIGNED,
    bit_width=6,
    encoding_id=_WAIT_COUNTER_VMEM_STORE_ENCODING_ID,
    unsigned_max=(2**6) - 1,
)

_DSCNT_IMMEDIATE = Immediate(
    "dscnt",
    ImmediateKind.UNSIGNED,
    bit_width=6,
    encoding_id=_WAIT_COUNTER_LDS_ENCODING_ID,
    unsigned_max=(2**6) - 1,
)

_KMCNT_IMMEDIATE = Immediate(
    "kmcnt",
    ImmediateKind.UNSIGNED,
    bit_width=5,
    encoding_id=_WAIT_COUNTER_SMEM_ENCODING_ID,
    unsigned_max=(2**5) - 1,
)

_DEPCTR_IMMEDIATE = Immediate(
    "depctr",
    ImmediateKind.UNSIGNED,
    bit_width=16,
    encoding_id=_WAIT_COUNTER_ALU_ENCODING_ID,
    unsigned_max=(2**16) - 1,
)

_PREFETCH_COUNT_IMMEDIATE = Immediate(
    "count",
    ImmediateKind.UNSIGNED,
    bit_width=5,
    unsigned_max=(2**5) - 1,
)

_PREFETCH_DISTANCE_IMMEDIATE = Immediate(
    "distance",
    ImmediateKind.UNSIGNED,
    bit_width=16,
    unsigned_max=(2**16) - 1,
)

_MATRIX_A_FORMAT_IMMEDIATE = Immediate(
    "matrix_a_fmt",
    ImmediateKind.UNSIGNED,
    bit_width=8,
    unsigned_max=(2**8) - 1,
)

_MATRIX_B_FORMAT_IMMEDIATE = Immediate(
    "matrix_b_fmt",
    ImmediateKind.UNSIGNED,
    bit_width=8,
    unsigned_max=(2**8) - 1,
)

_MATRIX_A_SCALE_IMMEDIATE = Immediate(
    "matrix_a_scale",
    ImmediateKind.UNSIGNED,
    bit_width=8,
    unsigned_max=(2**8) - 1,
)

_MATRIX_B_SCALE_IMMEDIATE = Immediate(
    "matrix_b_scale",
    ImmediateKind.UNSIGNED,
    bit_width=8,
    unsigned_max=(2**8) - 1,
)

_MATRIX_A_SCALE_FORMAT_IMMEDIATE = Immediate(
    "matrix_a_scale_fmt",
    ImmediateKind.UNSIGNED,
    bit_width=8,
    unsigned_max=(2**8) - 1,
)

_MATRIX_B_SCALE_FORMAT_IMMEDIATE = Immediate(
    "matrix_b_scale_fmt",
    ImmediateKind.UNSIGNED,
    bit_width=8,
    unsigned_max=(2**8) - 1,
)

_MATRIX_A_REUSE_IMMEDIATE = Immediate(
    "matrix_a_reuse",
    ImmediateKind.UNSIGNED,
    bit_width=1,
    unsigned_max=1,
)

_MATRIX_B_REUSE_IMMEDIATE = Immediate(
    "matrix_b_reuse",
    ImmediateKind.UNSIGNED,
    bit_width=1,
    unsigned_max=1,
)

_MATRIX_SIGN_SELECT_IMMEDIATE = Immediate(
    "neg_lo",
    ImmediateKind.UNSIGNED,
    flags=(ImmediateFlag.DEFAULT_VALUE,),
    bit_width=3,
    unsigned_max=7,
    default_value=0,
)

_MATRIX_SIGN_SELECT_HIGH_IMMEDIATE = Immediate(
    "neg_hi",
    ImmediateKind.UNSIGNED,
    flags=(ImmediateFlag.DEFAULT_VALUE,),
    bit_width=3,
    unsigned_max=7,
    default_value=0,
)

_MATRIX_CLAMP_IMMEDIATE = Immediate(
    "clamp",
    ImmediateKind.UNSIGNED,
    flags=(ImmediateFlag.DEFAULT_VALUE,),
    bit_width=1,
    unsigned_max=1,
    default_value=0,
)

_GLOBAL_LOAD_EFFECT = Effect(
    EffectKind.READ,
    memory_space=MemorySpace.GLOBAL,
    flags=(EffectFlag.DEPENDENCY,),
    width_bits=32,
)

_GLOBAL_LOAD_B16_EFFECT = Effect(
    EffectKind.READ,
    memory_space=MemorySpace.GLOBAL,
    flags=(EffectFlag.DEPENDENCY,),
    width_bits=16,
)

_GLOBAL_LOAD_B8_EFFECT = Effect(
    EffectKind.READ,
    memory_space=MemorySpace.GLOBAL,
    flags=(EffectFlag.DEPENDENCY,),
    width_bits=8,
)

_GLOBAL_LOAD_B64_EFFECT = Effect(
    EffectKind.READ,
    memory_space=MemorySpace.GLOBAL,
    flags=(EffectFlag.DEPENDENCY,),
    width_bits=64,
)

_GLOBAL_LOAD_B96_EFFECT = Effect(
    EffectKind.READ,
    memory_space=MemorySpace.GLOBAL,
    flags=(EffectFlag.DEPENDENCY,),
    width_bits=96,
)

_GLOBAL_LOAD_B128_EFFECT = Effect(
    EffectKind.READ,
    memory_space=MemorySpace.GLOBAL,
    flags=(EffectFlag.DEPENDENCY,),
    width_bits=128,
)

_GLOBAL_LOAD_B256_EFFECT = Effect(
    EffectKind.READ,
    memory_space=MemorySpace.GLOBAL,
    flags=(EffectFlag.DEPENDENCY,),
    width_bits=256,
)

_GLOBAL_LOAD_B512_EFFECT = Effect(
    EffectKind.READ,
    memory_space=MemorySpace.GLOBAL,
    flags=(EffectFlag.DEPENDENCY,),
    width_bits=512,
)

_GLOBAL_STORE_EFFECT = Effect(
    EffectKind.WRITE,
    memory_space=MemorySpace.GLOBAL,
    flags=(EffectFlag.DEPENDENCY,),
    width_bits=32,
)

_GLOBAL_STORE_B16_EFFECT = Effect(
    EffectKind.WRITE,
    memory_space=MemorySpace.GLOBAL,
    flags=(EffectFlag.DEPENDENCY,),
    width_bits=16,
)

_GLOBAL_STORE_B8_EFFECT = Effect(
    EffectKind.WRITE,
    memory_space=MemorySpace.GLOBAL,
    flags=(EffectFlag.DEPENDENCY,),
    width_bits=8,
)

_GLOBAL_STORE_B64_EFFECT = Effect(
    EffectKind.WRITE,
    memory_space=MemorySpace.GLOBAL,
    flags=(EffectFlag.DEPENDENCY,),
    width_bits=64,
)

_GLOBAL_STORE_B96_EFFECT = Effect(
    EffectKind.WRITE,
    memory_space=MemorySpace.GLOBAL,
    flags=(EffectFlag.DEPENDENCY,),
    width_bits=96,
)

_GLOBAL_STORE_B128_EFFECT = Effect(
    EffectKind.WRITE,
    memory_space=MemorySpace.GLOBAL,
    flags=(EffectFlag.DEPENDENCY,),
    width_bits=128,
)


def _stack_memory_effect(kind: EffectKind, width_bits: int) -> Effect:
    return Effect(
        kind,
        memory_space=MemorySpace.STACK,
        flags=(EffectFlag.DEPENDENCY,),
        width_bits=width_bits,
    )


def _workgroup_memory_effect(kind: EffectKind, width_bits: int) -> Effect:
    return Effect(
        kind,
        memory_space=MemorySpace.WORKGROUP,
        flags=(EffectFlag.DEPENDENCY,),
        width_bits=width_bits,
    )


_WORKGROUP_BARRIER_EFFECT = Effect(
    EffectKind.BARRIER,
    memory_space=MemorySpace.WORKGROUP,
    flags=(EffectFlag.ORDERED, EffectFlag.DEPENDENCY),
)

_EXECUTION_BARRIER_EFFECT = Effect(
    EffectKind.BARRIER,
    flags=(EffectFlag.ORDERED,),
)

_CACHE_CONTROL_EFFECT = Effect(
    EffectKind.BARRIER,
    memory_space=MemorySpace.GENERIC,
    flags=(EffectFlag.ORDERED, EffectFlag.DEPENDENCY),
)

_GLOBAL_PREFETCH_EFFECT = Effect(
    EffectKind.READ,
    memory_space=MemorySpace.GLOBAL,
    flags=(EffectFlag.DEPENDENCY,),
)


def _generic_memory_effect(kind: EffectKind, width_bits: int) -> Effect:
    return Effect(
        kind,
        memory_space=MemorySpace.GENERIC,
        flags=(EffectFlag.DEPENDENCY,),
        width_bits=width_bits,
    )


def _generic_read_effect(width_bits: int) -> Effect:
    return _generic_memory_effect(EffectKind.READ, width_bits)


def _generic_write_effect(width_bits: int) -> Effect:
    return _generic_memory_effect(EffectKind.WRITE, width_bits)


_INSTRUCTION_PREFETCH_EFFECT = Effect(
    EffectKind.READ,
    memory_space=MemorySpace.GENERIC,
    flags=(EffectFlag.DEPENDENCY,),
)

_CONVERGENT_EFFECT = Effect(
    EffectKind.CONVERGENT,
    flags=(EffectFlag.ORDERED,),
)

_PC_RELATIVE_EFFECT = Effect(
    EffectKind.CONVERGENT,
    flags=(EffectFlag.ORDERED,),
)


def _ds_crosslane_effects(width_bits: int) -> tuple[Effect, Effect]:
    # DS cross-lane instructions retire through LGKM even though they do not
    # access LDS memory. Their SSA results must still wait on the LDS counter.
    return (
        Effect(
            EffectKind.READ,
            counter_id=_COUNTER_LDS,
            width_bits=width_bits,
        ),
        _CONVERGENT_EFFECT,
    )


_WAIT_EFFECT = Effect(
    EffectKind.COUNTER,
    flags=(EffectFlag.ORDERED, EffectFlag.DEPENDENCY),
)

_VMEM_LOAD_WAIT_EFFECT = Effect(
    EffectKind.COUNTER,
    flags=(EffectFlag.ORDERED, EffectFlag.DEPENDENCY),
    counter_id=_COUNTER_VMEM_LOAD,
)

_VMEM_STORE_WAIT_EFFECT = Effect(
    EffectKind.COUNTER,
    flags=(EffectFlag.ORDERED, EffectFlag.DEPENDENCY),
    counter_id=_COUNTER_VMEM_STORE,
)

_LDS_WAIT_EFFECT = Effect(
    EffectKind.COUNTER,
    flags=(EffectFlag.ORDERED, EffectFlag.DEPENDENCY),
    counter_id=_COUNTER_LDS,
)

_SMEM_WAIT_EFFECT = Effect(
    EffectKind.COUNTER,
    flags=(EffectFlag.ORDERED, EffectFlag.DEPENDENCY),
    counter_id=_COUNTER_SMEM,
)

_ALU_WAIT_EFFECT = Effect(
    EffectKind.COUNTER,
    flags=(EffectFlag.ORDERED, EffectFlag.DEPENDENCY),
    counter_id=_COUNTER_ALU,
)

_TENSOR_WAIT_EFFECT = Effect(
    EffectKind.COUNTER,
    flags=(EffectFlag.ORDERED, EffectFlag.DEPENDENCY),
    counter_id=_COUNTER_TENSOR,
)

_ASYNC_WAIT_EFFECT = Effect(
    EffectKind.COUNTER,
    flags=(EffectFlag.ORDERED, EffectFlag.DEPENDENCY),
    counter_id=_COUNTER_ASYNC,
)

_X_WAIT_EFFECT = Effect(
    EffectKind.COUNTER,
    flags=(EffectFlag.ORDERED, EffectFlag.DEPENDENCY),
    counter_id=_COUNTER_X,
)


_EARLY_CLOBBER_RESULT_CONSTRAINTS = (Constraint(ConstraintKind.EARLY_CLOBBER, 0),)


def _destructive_accumulator_constraints(
    accumulator_operand_index: int,
) -> tuple[Constraint, ...]:
    return (
        Constraint(ConstraintKind.TIED, 0, accumulator_operand_index),
        Constraint(ConstraintKind.DESTRUCTIVE, 0, accumulator_operand_index),
        Constraint(ConstraintKind.EARLY_CLOBBER, 0),
    )


def _preferred_accumulator_constraints(
    accumulator_operand_index: int,
) -> tuple[Constraint, ...]:
    return (
        Constraint(ConstraintKind.PREFER_TIED, 0, accumulator_operand_index),
        Constraint(ConstraintKind.EARLY_CLOBBER, 0),
    )


_DESTRUCTIVE_ACCUMULATOR_CONSTRAINTS = _destructive_accumulator_constraints(1)
_BUFFER_ATOMIC_VDATA_INPUT_REASON = "xml-models-buffer-atomic-vdata-as-output-only"
_SMFMAC_VDST_ACCUMULATOR_REASON = "xml-models-smfmac-accumulator-as-vdst"
_DESTRUCTIVE_BUFFER_ATOMIC_CONSTRAINTS = (
    Constraint(ConstraintKind.TIED, 0, 1),
    Constraint(ConstraintKind.DESTRUCTIVE, 0, 1),
)
_PSEUDO_DEAD_REMOVABLE_FLAGS = (DescriptorFlag.DEAD_REMOVABLE, DescriptorFlag.PSEUDO)


def _hal_buffer_descriptor_pseudos() -> tuple[Descriptor, ...]:
    return (
        Descriptor(
            key="amdgpu.hal.buffer_descriptor",
            mnemonic=None,
            semantic_tag="memory.hal.buffer_descriptor",
            operands=(
                _sgpr_result("descriptor", units=4),
                _sgpr_operand("binding", units=2),
            ),
            immediates=(
                _HAL_BUFFER_DESCRIPTOR_CACHE_SWIZZLE_STRIDE_IMMEDIATE,
                _HAL_BUFFER_DESCRIPTOR_EXTENT_IMMEDIATE,
            ),
            schedule_class=_SCHEDULE_SALU,
            encoding_id=LOW_DESCRIPTOR_ENCODING_ID_NONE,
            flags=_PSEUDO_DEAD_REMOVABLE_FLAGS,
            asm_surface=DescriptorAsmSurface.GENERATED_ONLY,
            asm_surface_reason="expanded by AMDGPU HAL buffer descriptor lowering",
        ),
        Descriptor(
            key="amdgpu.hal.buffer_descriptor.extent",
            mnemonic=None,
            semantic_tag="memory.hal.buffer_descriptor",
            operands=(
                _sgpr_result("descriptor", units=4),
                _sgpr_operand("binding", units=2),
                _sgpr_operand("extent"),
            ),
            immediates=(_HAL_BUFFER_DESCRIPTOR_CACHE_SWIZZLE_STRIDE_IMMEDIATE,),
            schedule_class=_SCHEDULE_SALU,
            encoding_id=LOW_DESCRIPTOR_ENCODING_ID_NONE,
            flags=_PSEUDO_DEAD_REMOVABLE_FLAGS,
            asm_surface=DescriptorAsmSurface.GENERATED_ONLY,
            asm_surface_reason="expanded by AMDGPU HAL buffer descriptor lowering",
        ),
    )


def _offset_immediate(
    bit_width: int,
    *,
    encoding_id: int = _ADDRESS_OFFSET_BYTE_ENCODING_ID,
) -> Immediate:
    return _named_offset_immediate("offset", bit_width, encoding_id=encoding_id)


def _named_offset_immediate(
    field_name: str,
    bit_width: int,
    *,
    encoding_id: int = _ADDRESS_OFFSET_BYTE_ENCODING_ID,
) -> Immediate:
    return Immediate(
        field_name,
        ImmediateKind.UNSIGNED,
        flags=(ImmediateFlag.DEFAULT_VALUE,),
        bit_width=bit_width,
        encoding_id=encoding_id,
        unsigned_max=(2**bit_width) - 1,
    )


def _ds_offset_immediate() -> Immediate:
    return Immediate(
        "offset",
        ImmediateKind.UNSIGNED,
        flags=(ImmediateFlag.DEFAULT_VALUE,),
        bit_width=16,
        encoding_id=_ADDRESS_OFFSET_DS16_ENCODING_ID,
        encoding_slices=(
            ImmediateEncodingSlice(amdgpu_encoding_field_id("OFFSET0"), 0, 8),
            ImmediateEncodingSlice(amdgpu_encoding_field_id("OFFSET1"), 8, 8),
        ),
        unsigned_max=(2**16) - 1,
    )


def _ds_fixed_fields_without_offset1(
    fixed_encoding_fields: tuple[tuple[str, AmdgpuFixedEncodingValue], ...],
) -> tuple[tuple[str, AmdgpuFixedEncodingValue], ...]:
    return tuple(
        fixed_field
        for fixed_field in fixed_encoding_fields
        if fixed_field[0] != "OFFSET1"
    )


def _signed_offset_immediate(
    bit_width: int,
    *,
    encoding_id: int = _ADDRESS_OFFSET_BYTE_ENCODING_ID,
) -> Immediate:
    return Immediate(
        "offset",
        ImmediateKind.SIGNED,
        flags=(ImmediateFlag.DEFAULT_VALUE,),
        bit_width=bit_width,
        encoding_id=encoding_id,
        signed_min=-(2 ** (bit_width - 1)),
        unsigned_max=(2 ** (bit_width - 1)) - 1,
    )


def _cache_immediate(
    field_name: str, bit_width: int, *, default_value: int = 0
) -> Immediate:
    return Immediate(
        field_name.lower(),
        ImmediateKind.UNSIGNED,
        flags=(ImmediateFlag.DEFAULT_VALUE,),
        bit_width=bit_width,
        unsigned_max=(2**bit_width) - 1,
        default_value=default_value,
    )


def _cache_field_names(cache_fields: tuple[tuple[str, int], ...]) -> tuple[str, ...]:
    return tuple(field_name for field_name, _bit_width in cache_fields)


def _memory_asm_immediate_names(
    cache_fields: tuple[tuple[str, int], ...],
) -> tuple[str, ...]:
    return ("offset", *(field_name.lower() for field_name, _bit_width in cache_fields))


def _cache_immediates(
    cache_fields: tuple[tuple[str, int], ...],
) -> tuple[Immediate, ...]:
    return tuple(
        _cache_immediate(field_name, bit_width)
        for field_name, bit_width in cache_fields
    )


def _cache_immediates_with_defaults(
    cache_fields: tuple[tuple[str, int], ...],
    defaults: dict[str, int],
) -> tuple[Immediate, ...]:
    return tuple(
        _cache_immediate(
            field_name, bit_width, default_value=defaults.get(field_name, 0)
        )
        for field_name, bit_width in cache_fields
    )


def _scc_output(descriptor_operand: Operand) -> AmdgpuImplicitOperandOverlay:
    return AmdgpuImplicitOperandOverlay(
        operand_type="OPR_SSRC_SPECIAL_SCC",
        descriptor_operand=descriptor_operand,
        data_format_name="FMT_NUM_B1",
        size_bits=1,
        is_input=False,
        is_output=True,
    )


def _scc_input(descriptor_operand: Operand) -> AmdgpuImplicitOperandOverlay:
    return AmdgpuImplicitOperandOverlay(
        operand_type="OPR_SSRC_SPECIAL_SCC",
        descriptor_operand=descriptor_operand,
        data_format_name="FMT_NUM_B1",
        size_bits=1,
        is_input=True,
        is_output=False,
    )


def _vcc_input(descriptor_operand: Operand) -> AmdgpuImplicitOperandOverlay:
    return AmdgpuImplicitOperandOverlay(
        operand_type="OPR_VCC",
        descriptor_operand=descriptor_operand,
        data_format_name="FMT_NUM_M64",
        size_bits=64,
        is_input=True,
        is_output=False,
    )


def _vcc_output(
    descriptor_operand: Operand,
    *,
    operand_type: str = "OPR_SDST",
    xml_operand_required: bool = True,
) -> AmdgpuImplicitOperandOverlay:
    return AmdgpuImplicitOperandOverlay(
        operand_type=operand_type,
        descriptor_operand=descriptor_operand,
        data_format_name="FMT_NUM_M64",
        size_bits=64,
        is_input=False,
        is_output=True,
        xml_operand_required=xml_operand_required,
    )


_SCC_CLOBBER_OUTPUT = _scc_output(_scc_clobber())

_IGNORE_GLOBAL_READ_MEMORY = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_B32",
    size_bits=32,
    is_input=True,
    is_output=False,
    ignore_reason="modeled-by-global-read-effect",
)

_IGNORE_GLOBAL_READ_MEMORY_B16 = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_B16",
    size_bits=16,
    is_input=True,
    is_output=False,
    ignore_reason="modeled-by-global-read-effect",
)

_IGNORE_GLOBAL_READ_MEMORY_B8 = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_B8",
    size_bits=8,
    is_input=True,
    is_output=False,
    ignore_reason="modeled-by-global-read-effect",
)

_IGNORE_GLOBAL_READ_MEMORY_I8 = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_I8",
    size_bits=8,
    is_input=True,
    is_output=False,
    ignore_reason="modeled-by-global-read-effect",
)

_IGNORE_GLOBAL_READ_MEMORY_U8 = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_U8",
    size_bits=8,
    is_input=True,
    is_output=False,
    ignore_reason="modeled-by-global-read-effect",
)

_IGNORE_GLOBAL_READ_MEMORY_I16 = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_I16",
    size_bits=16,
    is_input=True,
    is_output=False,
    ignore_reason="modeled-by-global-read-effect",
)

_IGNORE_GLOBAL_READ_MEMORY_U16 = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_U16",
    size_bits=16,
    is_input=True,
    is_output=False,
    ignore_reason="modeled-by-global-read-effect",
)

_IGNORE_GLOBAL_READ_MEMORY_B64 = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_B64",
    size_bits=64,
    is_input=True,
    is_output=False,
    ignore_reason="modeled-by-global-read-effect",
)

_IGNORE_GLOBAL_READ_MEMORY_B96 = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_B96",
    size_bits=96,
    is_input=True,
    is_output=False,
    ignore_reason="modeled-by-global-read-effect",
)

_IGNORE_GLOBAL_READ_MEMORY_B128 = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_B128",
    size_bits=128,
    is_input=True,
    is_output=False,
    ignore_reason="modeled-by-global-read-effect",
)

_IGNORE_GLOBAL_READ_MEMORY_B256 = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_B256",
    size_bits=256,
    is_input=True,
    is_output=False,
    ignore_reason="modeled-by-global-read-effect",
)

_IGNORE_GLOBAL_READ_MEMORY_B512 = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_B512",
    size_bits=512,
    is_input=True,
    is_output=False,
    ignore_reason="modeled-by-global-read-effect",
)

_IGNORE_GLOBAL_WRITE_MEMORY = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_B32",
    size_bits=32,
    is_input=False,
    is_output=True,
    ignore_reason="modeled-by-global-write-effect",
)

_IGNORE_GLOBAL_WRITE_MEMORY_B16 = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_B16",
    size_bits=16,
    is_input=False,
    is_output=True,
    ignore_reason="modeled-by-global-write-effect",
)

_IGNORE_GLOBAL_WRITE_MEMORY_B8 = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_B8",
    size_bits=8,
    is_input=False,
    is_output=True,
    ignore_reason="modeled-by-global-write-effect",
)

_IGNORE_GLOBAL_WRITE_MEMORY_B64 = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_B64",
    size_bits=64,
    is_input=False,
    is_output=True,
    ignore_reason="modeled-by-global-write-effect",
)

_IGNORE_GLOBAL_WRITE_MEMORY_B96 = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_B96",
    size_bits=96,
    is_input=False,
    is_output=True,
    ignore_reason="modeled-by-global-write-effect",
)

_IGNORE_GLOBAL_WRITE_MEMORY_B128 = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_GPUMEM",
    data_format_name="FMT_NUM_B128",
    size_bits=128,
    is_input=False,
    is_output=True,
    ignore_reason="modeled-by-global-write-effect",
)


def _ignore_workgroup_memory(
    *, width_bits: int, is_input: bool, data_format_name: str | None = None
) -> AmdgpuImplicitOperandOverlay:
    return AmdgpuImplicitOperandOverlay(
        operand_type="OPR_DSMEM",
        data_format_name=data_format_name or f"FMT_NUM_B{width_bits}",
        size_bits=width_bits,
        is_input=is_input,
        is_output=not is_input,
        ignore_reason=(
            "modeled-by-workgroup-read-effect"
            if is_input
            else "modeled-by-workgroup-write-effect"
        ),
    )


def _ignore_global_read_memory(width_bits: int) -> AmdgpuImplicitOperandOverlay:
    match width_bits:
        case 8:
            return _IGNORE_GLOBAL_READ_MEMORY_B8
        case 16:
            return _IGNORE_GLOBAL_READ_MEMORY_B16
        case 32:
            return _IGNORE_GLOBAL_READ_MEMORY
        case 64:
            return _IGNORE_GLOBAL_READ_MEMORY_B64
        case 96:
            return _IGNORE_GLOBAL_READ_MEMORY_B96
        case 128:
            return _IGNORE_GLOBAL_READ_MEMORY_B128
        case 256:
            return _IGNORE_GLOBAL_READ_MEMORY_B256
        case 512:
            return _IGNORE_GLOBAL_READ_MEMORY_B512
        case _:
            raise ValueError(f"unsupported global read width {width_bits}")


def _ignore_global_write_memory(width_bits: int) -> AmdgpuImplicitOperandOverlay:
    match width_bits:
        case 8:
            return _IGNORE_GLOBAL_WRITE_MEMORY_B8
        case 16:
            return _IGNORE_GLOBAL_WRITE_MEMORY_B16
        case 32:
            return _IGNORE_GLOBAL_WRITE_MEMORY
        case 64:
            return _IGNORE_GLOBAL_WRITE_MEMORY_B64
        case 96:
            return _IGNORE_GLOBAL_WRITE_MEMORY_B96
        case 128:
            return _IGNORE_GLOBAL_WRITE_MEMORY_B128
        case _:
            raise ValueError(f"unsupported global write width {width_bits}")


def _global_read_effect(width_bits: int) -> Effect:
    match width_bits:
        case 8:
            return _GLOBAL_LOAD_B8_EFFECT
        case 16:
            return _GLOBAL_LOAD_B16_EFFECT
        case 32:
            return _GLOBAL_LOAD_EFFECT
        case 64:
            return _GLOBAL_LOAD_B64_EFFECT
        case 96:
            return _GLOBAL_LOAD_B96_EFFECT
        case 128:
            return _GLOBAL_LOAD_B128_EFFECT
        case 256:
            return _GLOBAL_LOAD_B256_EFFECT
        case 512:
            return _GLOBAL_LOAD_B512_EFFECT
        case _:
            raise ValueError(f"unsupported global read width {width_bits}")


def _global_write_effect(width_bits: int) -> Effect:
    match width_bits:
        case 8:
            return _GLOBAL_STORE_B8_EFFECT
        case 16:
            return _GLOBAL_STORE_B16_EFFECT
        case 32:
            return _GLOBAL_STORE_EFFECT
        case 64:
            return _GLOBAL_STORE_B64_EFFECT
        case 96:
            return _GLOBAL_STORE_B96_EFFECT
        case 128:
            return _GLOBAL_STORE_B128_EFFECT
        case _:
            raise ValueError(f"unsupported global write width {width_bits}")


def _ignore_global_atomic_memory(
    *, data_format_name: str, width_bits: int = 32, is_input: bool
) -> AmdgpuImplicitOperandOverlay:
    return AmdgpuImplicitOperandOverlay(
        operand_type="OPR_GPUMEM",
        data_format_name=data_format_name,
        size_bits=width_bits,
        is_input=is_input,
        is_output=not is_input,
        ignore_reason=(
            "modeled-by-global-atomic-read-effect"
            if is_input
            else "modeled-by-global-atomic-write-effect"
        ),
    )


def _ignore_generic_atomic_memory(
    *, data_format_name: str, width_bits: int = 32, is_input: bool
) -> AmdgpuImplicitOperandOverlay:
    return AmdgpuImplicitOperandOverlay(
        operand_type="OPR_GPUMEM",
        data_format_name=data_format_name,
        size_bits=width_bits,
        is_input=is_input,
        is_output=not is_input,
        ignore_reason=(
            "modeled-by-generic-atomic-read-effect"
            if is_input
            else "modeled-by-generic-atomic-write-effect"
        ),
    )


def _ignore_generic_memory(
    *, width_bits: int, is_input: bool, data_format_name: str | None = None
) -> AmdgpuImplicitOperandOverlay:
    return AmdgpuImplicitOperandOverlay(
        operand_type="OPR_GPUMEM",
        data_format_name=data_format_name or f"FMT_NUM_B{width_bits}",
        size_bits=width_bits,
        is_input=is_input,
        is_output=not is_input,
        ignore_reason=(
            "modeled-by-generic-read-effect"
            if is_input
            else "modeled-by-generic-write-effect"
        ),
    )


_IGNORE_FLAT_SCRATCH_INPUT = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_FLAT_SCRATCH",
    data_format_name="FMT_NUM_B64",
    size_bits=64,
    is_input=True,
    is_output=False,
    ignore_reason="modeled-by-flat-address-state",
)


def _ignore_scratch_memory(
    *, width_bits: int, is_input: bool, data_format_name: str | None = None
) -> AmdgpuImplicitOperandOverlay:
    return AmdgpuImplicitOperandOverlay(
        operand_type="OPR_GPUMEM",
        data_format_name=data_format_name or f"FMT_NUM_B{width_bits}",
        size_bits=width_bits,
        is_input=is_input,
        is_output=not is_input,
        ignore_reason=(
            "modeled-by-stack-read-effect"
            if is_input
            else "modeled-by-stack-write-effect"
        ),
    )


def _atomic_effects(
    memory_space: MemorySpace, width_bits: int, *, counter_id: int
) -> tuple[Effect, Effect]:
    return (
        Effect(
            EffectKind.READ,
            memory_space=memory_space,
            flags=(EffectFlag.DEPENDENCY,),
            counter_id=counter_id,
            width_bits=width_bits,
        ),
        Effect(
            EffectKind.WRITE,
            memory_space=memory_space,
            flags=(EffectFlag.DEPENDENCY,),
            counter_id=counter_id,
            width_bits=width_bits,
        ),
    )


def _global_atomic_effects(
    width_bits: int, *, counter_id: int
) -> tuple[Effect, Effect]:
    return _atomic_effects(MemorySpace.GLOBAL, width_bits, counter_id=counter_id)


def _generic_atomic_effects(width_bits: int) -> tuple[Effect, Effect]:
    # Both sides of a flat atomic complete through the full schedule hazard set.
    return _atomic_effects(MemorySpace.GENERIC, width_bits, counter_id=0)


def _global_to_lds_effects(
    global_width_bits: int,
    *,
    workgroup_width_bits: int | None = None,
) -> tuple[Effect, Effect]:
    workgroup_width_bits = workgroup_width_bits or global_width_bits
    return (
        Effect(
            EffectKind.READ,
            memory_space=MemorySpace.GLOBAL,
            flags=(EffectFlag.DEPENDENCY,),
            counter_id=_COUNTER_VMEM_LOAD,
            width_bits=global_width_bits,
        ),
        Effect(
            EffectKind.WRITE,
            memory_space=MemorySpace.WORKGROUP,
            flags=(EffectFlag.DEPENDENCY,),
            counter_id=_COUNTER_VMEM_LOAD,
            width_bits=workgroup_width_bits,
        ),
    )


# CDNA XML lists M0 for the whole flat/global/scratch instruction family. Only
# transfers into LDS consume it; ordinary register loads, stores and atomics do
# not. Keep the XML operand accounted for without adding a machine dependency.
_IGNORE_REGISTER_MEMORY_M0 = AmdgpuImplicitOperandOverlay(
    operand_type="OPR_SDST_M0",
    data_format_name="FMT_NUM_B32",
    size_bits=32,
    is_input=True,
    is_output=False,
    ignore_reason="register-memory-access-does-not-use-lds-offset",
)


def _implicit_m0_input(
    *, xml_operand_required: bool = True
) -> AmdgpuImplicitOperandOverlay:
    return AmdgpuImplicitOperandOverlay(
        operand_type="OPR_SDST_M0",
        descriptor_operand=_m0_implicit_resource(),
        data_format_name="FMT_NUM_B32",
        size_bits=32,
        is_input=True,
        is_output=False,
        xml_operand_required=xml_operand_required,
    )


__all__ = (
    "AMDGPU_SOURCE_INLINE_F32_VALUES",
    "_AmdgpuMatrixTiming",
    "AMDGPU_ATOMIC_DESCRIPTOR_CATEGORY",
    "AMDGPU_CACHE_DESCRIPTOR_CATEGORY",
    "AMDGPU_COMPARE_SELECT_DESCRIPTOR_CATEGORY",
    "AMDGPU_CONTROL_DESCRIPTOR_CATEGORY",
    "AMDGPU_CONVERT_DESCRIPTOR_CATEGORY",
    "AMDGPU_DESCRIPTOR_CATEGORIES",
    "AMDGPU_ENCODING_FORMAT_DS",
    "AMDGPU_ENCODING_FORMAT_FLAT",
    "AMDGPU_ENCODING_FORMAT_MUBUF",
    "AMDGPU_ENCODING_FORMAT_SOP1",
    "AMDGPU_ENCODING_FORMAT_SOP2",
    "AMDGPU_ENCODING_FORMAT_SOP2_LITERAL",
    "AMDGPU_ENCODING_FORMAT_SOPP",
    "AMDGPU_ENCODING_FORMAT_VBUFFER",
    "AMDGPU_ENCODING_FORMAT_VDS",
    "AMDGPU_ENCODING_FORMAT_VFLAT",
    "AMDGPU_ENCODING_FORMAT_VGLOBAL",
    "AMDGPU_ENCODING_FORMAT_VOP1",
    "AMDGPU_ENCODING_FORMAT_VOP1_DPP",
    "AMDGPU_ENCODING_FORMAT_VOP1_DPP16",
    "AMDGPU_ENCODING_FORMAT_VOP1_DPP8",
    "AMDGPU_ENCODING_FORMAT_VOP1_LITERAL",
    "AMDGPU_ENCODING_FORMAT_VOP1_SDWA",
    "AMDGPU_ENCODING_FORMAT_VOP2",
    "AMDGPU_ENCODING_FORMAT_VOP2_DPP",
    "AMDGPU_ENCODING_FORMAT_VOP2_DPP16",
    "AMDGPU_ENCODING_FORMAT_VOP2_DPP8",
    "AMDGPU_ENCODING_FORMAT_VOP2_LITERAL",
    "AMDGPU_ENCODING_FORMAT_VOP3",
    "AMDGPU_ENCODING_FORMAT_VOP3_DPP16",
    "AMDGPU_ENCODING_FORMAT_VOP3_DPP8",
    "AMDGPU_ENCODING_FORMAT_VOP3_LITERAL",
    "AMDGPU_ENCODING_FORMAT_VOP3_SDST",
    "AMDGPU_ENCODING_FORMAT_VOP3_SDST_DPP8",
    "AMDGPU_ENCODING_FORMAT_VOP3P",
    "AMDGPU_ENCODING_FORMAT_VOP3P_DPP8",
    "AMDGPU_ENCODING_FORMAT_VOP3P_LITERAL",
    "AMDGPU_ENCODING_FORMAT_VOP3PX2",
    "AMDGPU_ENCODING_FORMAT_VOPC_DPP8",
    "AMDGPU_ENCODING_FORMAT_VSCRATCH",
    "AMDGPU_MATRIX_DESCRIPTOR_CATEGORY",
    "AMDGPU_MEMORY_DESCRIPTOR_CATEGORY",
    "AMDGPU_MISC_DESCRIPTOR_CATEGORY",
    "AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_DELAY_ALU",
    "AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_DPP_BANK_MASK",
    "AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_DPP_CTRL",
    "AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_DPP8",
    "AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_GFX12_LOAD_TEMPORAL",
    "AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_GFX12_STORE_TEMPORAL",
    "AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_GFX12_ATOMIC_TEMPORAL",
    "AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_GFX12_SCOPE",
    "AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_NAMED_BIT_LIST",
    "AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_NAMED_FLAG",
    "AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_NAMED_I64",
    "AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_REQUIRED_NAMED_I64",
    "AMDGPU_NATIVE_ASM_IMMEDIATE_FORMAT_SCALE_SEL",
    "AMDGPU_SCALAR_DESCRIPTOR_CATEGORY",
    "AMDGPU_VECTOR_DESCRIPTOR_CATEGORY",
    "AmdgpuAtomicDescriptorCandidate",
    "AmdgpuAtomicKind",
    "AmdgpuAtomicMemorySpace",
    "AmdgpuAtomicOperationKind",
    "AmdgpuAtomicValueKind",
    "AmdgpuAsyncGatherDescriptorCandidate",
    "AmdgpuMemoryDescriptorCandidate",
    "AmdgpuMemoryDescriptorDomain",
    "AmdgpuDescriptorOverlay",
    "AmdgpuEncodingFieldAllOnes",
    "AmdgpuFixedEncodingValue",
    "AmdgpuIgnoredOperandOverlay",
    "AmdgpuImplicitOperandOverlay",
    "AmdgpuIsaFactSource",
    "AmdgpuMemoryAddressForm",
    "AmdgpuMemoryOperationKind",
    "AmdgpuMemoryPayloadFormat",
    "AmdgpuMemoryPayloadRegisterClass",
    "AmdgpuOperandOverlay",
    "AmdgpuOperandPredefinedValueRef",
    "AsmForm",
    "AsmImmediate",
    "CEnum",
    "Callable",
    "Constraint",
    "ConstraintKind",
    "Descriptor",
    "DescriptorAsmSurface",
    "DescriptorCategory",
    "DescriptorFlag",
    "DescriptorOpKind",
    "DescriptorSet",
    "Effect",
    "EffectFlag",
    "EffectKind",
    "EncodingFieldValue",
    "EnumDomain",
    "EnumValue",
    "Hazard",
    "HazardKind",
    "Immediate",
    "ImmediateEncodingSlice",
    "ImmediateFlag",
    "ImmediateKind",
    "IssueUse",
    "LOW_DESCRIPTOR_ENCODING_ID_NONE",
    "LatencyKind",
    "MemorySpace",
    "ModelQuality",
    "NativeAsmValue",
    "NativeAsmValueKind",
    "Operand",
    "OperandAddressMapKind",
    "OperandFlag",
    "OperandForm",
    "OperandFormImmediateAction",
    "OperandFormMatch",
    "OperandFormMatchKind",
    "OperandRole",
    "Path",
    "RegClass",
    "RegClassAlt",
    "RegClassAltFlag",
    "RegClassFlag",
    "RegisterPart",
    "Resource",
    "ResourceFlag",
    "ResourceKind",
    "ScheduleClass",
    "ScheduleClassFlag",
    "Sequence",
    "SpillSlotSpace",
    "StorageLease",
    "StorageLeaseAttachment",
    "StorageLeaseFlag",
    "StorageLeaseKind",
    "StorageLeaseReleaseScope",
    "_ADDRESS_OFFSET_BYTE_ENCODING_ID",
    "_ADDRESS_OFFSET_DS16_ENCODING_ID",
    "_ADDRESS_OFFSET_DWORD_ENCODING_ID",
    "_ADDRESS_OFFSET_DWORD_STRIDE64_ENCODING_ID",
    "_ADDRESS_OFFSET_IMMEDIATE_ENCODING_IDS",
    "_ADDRESS_OFFSET_IMMEDIATE_FIELD_NAMES",
    "_ADDRESS_OFFSET_QWORD_ENCODING_ID",
    "_ADDRESS_OFFSET_QWORD_STRIDE64_ENCODING_ID",
    "_ALU_COUNTER_HAZARD",
    "_ALU_WAIT_EFFECT",
    "_ALU_WAIT_HAZARDS",
    "_ASYNC_COUNTER_HAZARD",
    "_ASYNC_WAIT_EFFECT",
    "_ASYNC_WAIT_HAZARDS",
    "_AMDGPU_DESCRIPTOR_PUBLIC_HEADER_DIR",
    "_AMDGPU_DESCRIPTOR_SOURCE_DIR",
    "_AMDGPU_INLINE_F32_ENUM_DOMAIN_NAME",
    "_AMDGPU_REGISTER_PARTS",
    "_AGPR_REGISTER_PARTS",
    "_AMDGPU_SOURCE_INLINE_F32_ENUM_DOMAIN",
    "_AMDGPU_SOURCE_INLINE_U32_16_ENUM_DOMAIN",
    "_AMDGPU_TRANS_DESCRIPTOR_KEYS",
    "_AMDGPU_TRANS_DESCRIPTOR_LATENCY_CYCLES",
    "_AMDGPU_TRANS_PROXY_LATENCY_CYCLES",
    "_BUFFER_ATOMIC_VDATA_INPUT_REASON",
    "_BYTE_STORE_PARTIAL_REGISTER_SIZE_REASON",
    "_CACHE_CONTROL_EFFECT",
    "_CDNA_SMEM_OFFSET_ONLY_FIXED_FIELDS",
    "_CDNA_SMEM_SGPR_IMM_FIXED_FIELDS",
    "_CONVERGENT_EFFECT",
    "_COUNTER_ALU",
    "_COUNTER_ASYNC",
    "_COUNTER_LDS",
    "_COUNTER_SMEM",
    "_COUNTER_TENSOR",
    "_COUNTER_VMEM_LOAD",
    "_COUNTER_VMEM_STORE",
    "_COUNTER_X",
    "_D16_PARTIAL_REGISTER_ADDRESSABLE_UNIT_COUNT",
    "_D16_PARTIAL_REGISTER_SIZE_REASON",
    "_DEPCTR_IMMEDIATE",
    "_DPP_BANK_MASK_IMMEDIATE",
    "_DPP_CTRL_IMMEDIATE",
    "_DPP8_IMMEDIATE",
    "_DESTRUCTIVE_ACCUMULATOR_CONSTRAINTS",
    "_DESTRUCTIVE_BUFFER_ATOMIC_CONSTRAINTS",
    "_DSCNT_IMMEDIATE",
    "_EXECUTION_MASKED_SCHEDULE_CLASSES",
    "_EXEC_ALT",
    "_GFX11_MEMORY_WAIT_HAZARDS",
    "_GFX12_ATOMIC_CACHE_IMMEDIATE_FIELDS",
    "_GFX12_TH_ATOMIC_RETURN_VALUE",
    "_GFX12_VECTOR_CACHE_FIELDS",
    "_GFX950_MEMORY_WAIT_HAZARDS",
    "_GFX950_VECTOR_CACHE_FIELDS",
    "_GFX9_11_VECTOR_CACHE_FIELDS",
    "_AMDGPU_GFX942_MATRIX_TIMINGS",
    "_AMDGPU_GFX950_MATRIX_TIMINGS",
    "_AMDGPU_GFX9_4_GENERIC_MATRIX_TIMINGS",
    "_GLOBAL_GFX950_SADDR_OFF",
    "_GLOBAL_LOAD_B16_EFFECT",
    "_GLOBAL_LOAD_B128_EFFECT",
    "_GLOBAL_LOAD_B256_EFFECT",
    "_GLOBAL_LOAD_B512_EFFECT",
    "_GLOBAL_LOAD_B8_EFFECT",
    "_GLOBAL_LOAD_B64_EFFECT",
    "_GLOBAL_LOAD_B96_EFFECT",
    "_GLOBAL_LOAD_EFFECT",
    "_GLOBAL_PREFETCH_EFFECT",
    "_GLOBAL_SADDR_OFF",
    "_GLOBAL_SADDR_OFFSET_ONLY_SIZE_REASON",
    "_SCRATCH_CDNA_SADDR_OFF",
    "_GLOBAL_STORE_B128_EFFECT",
    "_GLOBAL_STORE_B16_EFFECT",
    "_GLOBAL_STORE_B8_EFFECT",
    "_GLOBAL_STORE_B64_EFFECT",
    "_GLOBAL_STORE_B96_EFFECT",
    "_GLOBAL_STORE_EFFECT",
    "_HAL_BUFFER_DESCRIPTOR_CACHE_SWIZZLE_STRIDE_IMMEDIATE",
    "_HAL_BUFFER_DESCRIPTOR_EXTENT_IMMEDIATE",
    "_IDLE_WAIT_HAZARDS",
    "_IGNORE_FLAT_SCRATCH_INPUT",
    "_IGNORE_GLOBAL_READ_MEMORY",
    "_IGNORE_GLOBAL_READ_MEMORY_B16",
    "_IGNORE_GLOBAL_READ_MEMORY_B128",
    "_IGNORE_GLOBAL_READ_MEMORY_B256",
    "_IGNORE_GLOBAL_READ_MEMORY_B512",
    "_IGNORE_GLOBAL_READ_MEMORY_B8",
    "_IGNORE_GLOBAL_READ_MEMORY_B64",
    "_IGNORE_GLOBAL_READ_MEMORY_B96",
    "_IGNORE_GLOBAL_READ_MEMORY_I16",
    "_IGNORE_GLOBAL_READ_MEMORY_I8",
    "_IGNORE_GLOBAL_READ_MEMORY_U8",
    "_IGNORE_GLOBAL_READ_MEMORY_U16",
    "_IGNORE_GLOBAL_WRITE_MEMORY",
    "_IGNORE_GLOBAL_WRITE_MEMORY_B128",
    "_IGNORE_GLOBAL_WRITE_MEMORY_B16",
    "_IGNORE_GLOBAL_WRITE_MEMORY_B8",
    "_IGNORE_GLOBAL_WRITE_MEMORY_B64",
    "_IGNORE_GLOBAL_WRITE_MEMORY_B96",
    "_IGNORE_REGISTER_MEMORY_M0",
    "_INSTRUCTION_PREFETCH_EFFECT",
    "_KMCNT_IMMEDIATE",
    "_LDS_COUNTER_HAZARD",
    "_LDS_WAIT_EFFECT",
    "_LDS_WAIT_HAZARDS",
    "_LGKMCNT_4BIT_IMMEDIATE",
    "_LGKMCNT_6BIT_IMMEDIATE",
    "_LITERAL_U32_IMMEDIATE",
    "_LOADCNT_IMMEDIATE",
    "_M0_ALT",
    "_MODE_ALT",
    "_VCC_ALT",
    "_MANUAL_SCALAR_DESCRIPTOR_KEYS",
    "_MATRIX_A_FORMAT_IMMEDIATE",
    "_MATRIX_A_REUSE_IMMEDIATE",
    "_MATRIX_A_SCALE_FORMAT_IMMEDIATE",
    "_MATRIX_A_SCALE_IMMEDIATE",
    "_MATRIX_B_FORMAT_IMMEDIATE",
    "_MATRIX_B_REUSE_IMMEDIATE",
    "_MATRIX_B_SCALE_FORMAT_IMMEDIATE",
    "_MATRIX_B_SCALE_IMMEDIATE",
    "_MATRIX_CLAMP_IMMEDIATE",
    "_MATRIX_SIGN_SELECT_HIGH_IMMEDIATE",
    "_MATRIX_SIGN_SELECT_IMMEDIATE",
    "_MUBUF_SOFFSET_INLINE_ZERO",
    "_MUBUF_VADDR_OFFSET_ONLY_SIZE_REASON",
    "_PC_RELATIVE_EFFECT",
    "_VBUFFER_SOFFSET_NULL",
    "_PREFETCH_COUNT_IMMEDIATE",
    "_PREFETCH_DISTANCE_IMMEDIATE",
    "_PSEUDO_DEAD_REMOVABLE_FLAGS",
    "_REG_AGPR",
    "_REG_EXEC",
    "_REG_M0",
    "_REG_MODE",
    "_REG_PART_AGPR_FULL32_MASK",
    "_REG_PART_AGPR_HIGH16",
    "_REG_PART_AGPR_LOW16",
    "_REG_PART_SGPR_FULL32_MASK",
    "_REG_PART_SGPR_HIGH16",
    "_REG_PART_SGPR_LOW16",
    "_REG_PART_VGPR_FULL32_MASK",
    "_REG_PART_VGPR_HIGH16",
    "_REG_PART_VGPR_LOW16",
    "_REG_SCC",
    "_REG_SGPR",
    "_REG_VCC",
    "_REG_VGPR",
    "_SGPR_CLASS",
    "_VGPR_CLASS",
    "_COMMON_STATE_CLASSES",
    "_RDNA_M0_CLASS",
    "_state_reg_class",
    "_RESOURCE_CONTROL",
    "_RESOURCE_LDS_CROSSLANE",
    "_RESOURCE_LDS_LOAD",
    "_RESOURCE_LDS_STORE",
    "_RESOURCE_MFMA",
    "_RESOURCE_SALU",
    "_RESOURCE_SMEM",
    "_RESOURCE_SWMMAC",
    "_RESOURCE_TENSOR",
    "_RESOURCE_VALU",
    "_RESOURCE_VMEM_LOAD",
    "_RESOURCE_VMEM_STORE",
    "_RESOURCE_WMMA",
    "_SCC_ALT",
    "_SCC_CLOBBER_OUTPUT",
    "_SCHEDULE_BARRIER",
    "_SCHEDULE_CACHE_CONTROL",
    "_SCHEDULE_CLUSTER_LOAD_LDS",
    "_SCHEDULE_LDS_ATOMIC",
    "_SCHEDULE_LDS_CROSSLANE",
    "_SCHEDULE_LDS_LOAD",
    "_SCHEDULE_LDS_STORE",
    "_SCHEDULE_MATRIX",
    "_SCHEDULE_MFMA",
    "_SCHEDULE_MFMA_QUALIFIED_PREFIX",
    "_SCHEDULE_MODE_CONTROL",
    "_SCHEDULE_MESSAGE",
    "_SCHEDULE_PACKED_DOT",
    "_SCHEDULE_SALU",
    "_SCHEDULE_SALU_COMPARE",
    "_SCHEDULE_SMEM_CACHE_CONTROL",
    "_SCHEDULE_SMEM_LOAD",
    "_SCHEDULE_SMEM_STORE",
    "_SCHEDULE_SWMMAC",
    "_SCHEDULE_TENSOR_LOAD_LDS",
    "_SCHEDULE_TRANS",
    "_SCHEDULE_VALU",
    "_SCHEDULE_FLAT_LOAD",
    "_SCHEDULE_FLAT_STORE",
    "_SCHEDULE_FLAT_ATOMIC_RETURN",
    "_SCHEDULE_FLAT_ATOMIC_NO_RETURN",
    "_SCHEDULE_VMEM_ATOMIC_NO_RETURN",
    "_SCHEDULE_VMEM_ATOMIC_RETURN",
    "_SCHEDULE_VMEM_CACHE_INVALIDATE",
    "_SCHEDULE_VMEM_CACHE_WRITEBACK",
    "_SCHEDULE_VMEM_LOAD",
    "_SCHEDULE_VMEM_LOAD_LDS",
    "_SCHEDULE_VMEM_STORE",
    "_SCHEDULE_WAIT_ALU",
    "_SCHEDULE_WAIT_ASYNC",
    "_SCHEDULE_WAIT_IDLE",
    "_SCHEDULE_WAIT_LDS",
    "_SCHEDULE_WAIT_LOAD",
    "_SCHEDULE_WAIT_MEMORY",
    "_SCHEDULE_WAIT_SMEM",
    "_SCHEDULE_WAIT_STORE",
    "_SCHEDULE_WAIT_TENSOR",
    "_SCHEDULE_WAIT_VMEM_STORE",
    "_SCHEDULE_WAIT_X",
    "_SCHEDULE_WMMA",
    "_SCHEDULE_WMMA_SCALE",
    "_SGPR_ALT",
    "_SGPR_REGISTER_PARTS",
    "_SGPR_VGPR_ALT",
    "_SMEM_COUNTER_HAZARD",
    "_SMEM_WAIT_EFFECT",
    "_SMEM_WAIT_HAZARDS",
    "_TENSOR_COUNTER_HAZARD",
    "_TENSOR_WAIT_EFFECT",
    "_TENSOR_WAIT_HAZARDS",
    "_SMFMAC_VDST_ACCUMULATOR_REASON",
    "_SOURCE_INLINE_F32_ENCODING_ID",
    "_SOURCE_INLINE_F32_IMMEDIATE",
    "_SOURCE_INLINE_U32_16_IMMEDIATE",
    "_SOURCE_INLINE_U32_ENCODING_ID",
    "_SOURCE_INLINE_U32_IMMEDIATE",
    "_SOURCE_LITERAL_U32_ENCODING_ID",
    "_STORECNT_IMMEDIATE",
    "_U24_SOURCE_SIZE_REASON",
    "_U32_IMMEDIATE",
    "_VGPR_AGPR_ALT",
    "_VGPR_AGPR_CONST_ALT",
    "_VGPR_ALT",
    "_VGPR_CONST_ALT",
    "_VGPR_REGISTER_PARTS",
    "_VMCNT_IMMEDIATE",
    "_VMEM_LOAD_COUNTER_HAZARD",
    "_VMEM_LOAD_WAIT_EFFECT",
    "_VMEM_LOAD_WAIT_HAZARDS",
    "_VMEM_STORE_COUNTER_HAZARD",
    "_VMEM_STORE_WAIT_EFFECT",
    "_VMEM_STORE_WAIT_HAZARDS",
    "_VSCNT_IMMEDIATE",
    "_WAIT_COUNTER_ALU_ENCODING_ID",
    "_WAIT_COUNTER_ASYNC_ENCODING_ID",
    "_WAIT_COUNTER_LDS_ENCODING_ID",
    "_WAIT_COUNTER_LGKM_ENCODING_ID",
    "_WAIT_COUNTER_SMEM_ENCODING_ID",
    "_WAIT_COUNTER_TENSOR_ENCODING_ID",
    "_WAIT_COUNTER_VMEM_ENCODING_ID",
    "_WAIT_COUNTER_VMEM_LOAD_ENCODING_ID",
    "_WAIT_COUNTER_VMEM_STORE_ENCODING_ID",
    "_WAIT_COUNTER_X_ENCODING_ID",
    "_WAIT_EFFECT",
    "_X_COUNTER_HAZARD",
    "_X_WAIT_EFFECT",
    "_X_WAIT_HAZARDS",
    "_WORKGROUP_BARRIER_EFFECT",
    "_EXECUTION_BARRIER_EFFECT",
    "_amdgpu_camel_case",
    "_amdgpu_core_descriptor_set",
    "_amdgpu_core_descriptor_set_intersection",
    "_amdgpu_descriptor_set_file_stem",
    "_amdgpu_mfma_has_qualified_timing",
    "_amdgpu_mfma_schedule_class_name",
    "_amdgpu_mfma_schedule_classes",
    "_amdgpu_schedule_class_reads_exec_state",
    "_amdgpu_trans_schedule_class_name",
    "_amdgpu_trans_schedule_classes",
    "_asm",
    "_atomic_effects",
    "_buffer_off_zero_operand_form",
    "_buffer_soffset_offset_operand_form",
    "_cache_field_names",
    "_cache_immediate",
    "_cache_immediates",
    "_cache_immediates_with_defaults",
    "_common_scalar_vector_memory_resources",
    "_common_scalar_vector_memory_schedule_classes",
    "_ds_crosslane_effects",
    "_ds_fixed_fields_without_offset1",
    "_ds_offset_immediate",
    "_EARLY_CLOBBER_RESULT_CONSTRAINTS",
    "_destructive_accumulator_constraints",
    "_preferred_accumulator_constraints",
    "_exec_clobber",
    "_exec_state_read",
    "_exec_value_read",
    "_f32_bits",
    "_generic_atomic_effects",
    "_generic_memory_effect",
    "_generic_read_effect",
    "_generic_write_effect",
    "_global_addr_operand",
    "_global_atomic_effects",
    "_global_read_effect",
    "_global_to_lds_effects",
    "_global_write_effect",
    "_hal_buffer_descriptor_pseudos",
    "_ignore_generic_atomic_memory",
    "_ignore_generic_memory",
    "_ignore_global_atomic_memory",
    "_ignore_global_read_memory",
    "_ignore_global_write_memory",
    "_ignore_scratch_memory",
    "_ignore_workgroup_memory",
    "_implicit_m0_input",
    "_instruction_encoding_opcode",
    "_is_exec_state_read",
    "_is_mode_state_read",
    "_literal_operand_form",
    "_m0_implicit_resource",
    "_m0_result",
    "_mode_state_read",
    "_mode_state_write",
    "_manual_scalar_descriptors",
    "_matrix_hazards",
    "_memory_asm_immediate_names",
    "_mubuf_vaddr_operand",
    "_native_amdgpu_dpp_ctrl_immediate",
    "_native_amdgpu_dpp8_immediate",
    "_native_amdgpu_dpp_bank_mask_immediate",
    "_native_amdgpu_gfx12_temporal_immediate",
    "_native_amdgpu_gfx12_scope_immediate",
    "_native_amdgpu_named_bit_list_immediate",
    "_native_amdgpu_named_flag_immediate",
    "_native_amdgpu_named_i64_immediate",
    "_native_amdgpu_required_named_i64_immediate",
    "_native_i64_immediate",
    "_native_amdgpu_delay_alu_immediate",
    "_native_amdgpu_scale_sel_immediate",
    "_native_literal",
    "_native_modifier_literal",
    "_native_operand",
    "_native_negated_operand",
    "_native_register_part",
    "_native_result",
    "_native_unsigned_hex_immediate",
    "_named_offset_immediate",
    "_offset_immediate",
    "_predefined",
    "_s_mov_b32_contract_overlay",
    "_s_mov_b64_exec_read_contract_overlay",
    "_scc_clobber",
    "_scc_input",
    "_scc_output",
    "_scc_predicate",
    "_scc_result",
    "_scc_state_read",
    "_sgpr_operand",
    "_sgpr_predicate",
    "_sgpr_resource",
    "_sgpr_result",
    "_sgpr_vgpr_operand",
    "_signed_offset_immediate",
    "_soffset_offset_operand_form",
    "_soffset_zero_operand_form",
    "_source_inline_f32_immediate",
    "_source_inline_u32_16_immediate",
    "_source_inline_u32_immediate",
    "_stack_memory_effect",
    "_u32_immediate",
    "_v_source_immediate_asm",
    "_vcc_input",
    "_vcc_output",
    "_vcc_predicate",
    "_vcc_result",
    "_vcc_state_read",
    "_vgpr_agpr_const_operand",
    "_vgpr_agpr_operand",
    "_vgpr_agpr_result",
    "_vgpr_const_operand",
    "_vgpr_operand",
    "_vgpr_result",
    "_with_execution_mask_state_read",
    "_with_execution_mask_state_reads",
    "_with_mode_state_read",
    "_workgroup_memory_effect",
    "amdgpu_descriptor_set_info_by_generator_target",
    "amdgpu_descriptor_set_ordinal",
    "amdgpu_encoding_field_id",
    "amdgpu_encoding_field_name",
    "dataclass",
    "materialize_amdgpu_descriptor_overlays",
    "parse_amdgpu_isa_xml_path",
    "replace",
    "struct",
    "validate_amdgpu_descriptor_set_isa_xml",
)
