# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Shared helpers for x86 target-low descriptor shards."""

from __future__ import annotations

from dataclasses import replace

from loom.target.arch.x86.feature_bits import FEATURE_AVX512_VL
from loom.target.arch.x86.packed_dot_data import (
    CONTRACT_FLAG_SATURATING,
    NUMERIC_BF16,
    NUMERIC_F16,
    NUMERIC_F32,
    NUMERIC_I8,
    NUMERIC_I16,
    NUMERIC_I32,
    NUMERIC_U8,
    NUMERIC_U16,
    PackedDotDescriptor,
    packed_dot_native_layout,
)
from loom.target.arch.x86.vector_encoding import (
    VectorEncodingPrefix,
    VectorMachineInstruction,
    vector_descriptor_bit_width,
)
from loom.target.low_descriptors import (
    AsmForm,
    AsmImmediate,
    Constraint,
    ConstraintKind,
    Descriptor,
    DescriptorFlag,
    DescriptorSet,
    EnumDomain,
    Immediate,
    ImmediateFlag,
    ImmediateKind,
    InstructionClass,
    Operand,
    OperandAddressMapKind,
    OperandRole,
    RegClass,
    RegClassAlt,
    RegClassFlag,
    Resource,
    ScheduleClass,
    SpillSlotSpace,
)

from .encoding import Flag

_REG_GPR32 = "x86.gpr32"
_REG_GPR64 = "x86.gpr64"
_REG_XMM = "x86.xmm"
_REG_YMM = "x86.ymm"
_REG_ZMM = "x86.zmm"
_REG_K = "x86.k"

_RESOURCE_SCALAR = "x86.scalar"
_RESOURCE_VECTOR = "x86.vector"
_RESOURCE_DOT = "x86.vector.dot"
_RESOURCE_MASK = "x86.mask"
_RESOURCE_LOAD = "x86.load"
_RESOURCE_STORE = "x86.store"
_RESOURCE_ADDRESS = "x86.address"
_RESOURCE_CONTROL = "x86.control"
_RESOURCE_DIVISION = "x86.division"

_SCHEDULE_SCALAR = "x86.scalar"
_SCHEDULE_ADDRESS = "x86.address"
_SCHEDULE_VECTOR_I32_XMM = "x86.vector.i32.128"
_SCHEDULE_VECTOR_I32_YMM = "x86.vector.i32.256"
_SCHEDULE_VECTOR_I32_ZMM = "x86.vector.i32.512"
_SCHEDULE_VECTOR_F32_XMM = "x86.vector.f32.128"
_SCHEDULE_VECTOR_F32_YMM = "x86.vector.f32.256"
_SCHEDULE_VECTOR_F32_ZMM = "x86.vector.f32.512"
_SCHEDULE_VECTOR_FMA_F32_XMM = "x86.vector.fma.f32.128"
_SCHEDULE_VECTOR_FMA_F32_YMM = "x86.vector.fma.f32.256"
_SCHEDULE_VECTOR_FMA_F32_ZMM = "x86.vector.fma.f32.512"
_SCHEDULE_VECTOR_COMPARE_XMM = "x86.vector.compare.128"
_SCHEDULE_VECTOR_COMPARE_YMM = "x86.vector.compare.256"
_SCHEDULE_VECTOR_COMPARE_ZMM = "x86.vector.compare.512"
_SCHEDULE_VECTOR_DOT_XMM = "x86.vector.dot.128"
_SCHEDULE_VECTOR_DOT_YMM = "x86.vector.dot.256"
_SCHEDULE_VECTOR_DOT_ZMM = "x86.vector.dot.512"
_SCHEDULE_MASK = "x86.mask"
_SCHEDULE_MEMORY_LOAD_GPR32 = "x86.memory.load.gpr32"
_SCHEDULE_MEMORY_LOAD_GPR64 = "x86.memory.load.gpr64"
_SCHEDULE_MEMORY_ALU_GPR32 = "x86.memory.alu.gpr32"
_SCHEDULE_MEMORY_ALU_GPR64 = "x86.memory.alu.gpr64"
_SCHEDULE_MEMORY_LOAD_XMM = "x86.memory.load.128"
_SCHEDULE_MEMORY_LOAD_YMM = "x86.memory.load.256"
_SCHEDULE_MEMORY_LOAD_ZMM = "x86.memory.load"
_SCHEDULE_MEMORY_STORE_GPR32 = "x86.memory.store.gpr32"
_SCHEDULE_MEMORY_STORE_GPR64 = "x86.memory.store.gpr64"
_SCHEDULE_MEMORY_STORE_XMM = "x86.memory.store.128"
_SCHEDULE_MEMORY_STORE_YMM = "x86.memory.store.256"
_SCHEDULE_MEMORY_STORE_ZMM = "x86.memory.store"
_SCHEDULE_SCALAR_CONTROL = "x86.scalar.control"
_SCHEDULE_CONTROL = "x86.control"
_SCHEDULE_DIVISION_GPR32 = "x86.division.gpr32"
_SCHEDULE_DIVISION_GPR64 = "x86.division.gpr64"

_GPR32_ALT = (RegClassAlt(_REG_GPR32),)
_GPR64_ALT = (RegClassAlt(_REG_GPR64),)
_XMM_ALT = (RegClassAlt(_REG_XMM),)
_YMM_ALT = (RegClassAlt(_REG_YMM),)
_ZMM_ALT = (RegClassAlt(_REG_ZMM),)
_K_ALT = (RegClassAlt(_REG_K),)


def _merge_named_items[ItemT: (RegClass, Resource, ScheduleClass, EnumDomain)](
    item_groups: tuple[tuple[ItemT, ...], ...],
) -> tuple[ItemT, ...]:
    """Merges descriptor support tables by stable item name."""
    merged_items: list[ItemT] = []
    seen_names: set[str] = set()
    for items in item_groups:
        for item in items:
            if item.name in seen_names:
                continue
            merged_items.append(item)
            seen_names.add(item.name)
    return tuple(merged_items)


def _low_subset_operand(operand: Operand, addressable_unit_count: int) -> Operand:
    return replace(
        operand,
        address_map_kind=OperandAddressMapKind.LOW_SUBSET,
        addressable_unit_count=addressable_unit_count,
    )


def _vex_descriptor(
    descriptor: Descriptor, instruction: VectorMachineInstruction
) -> Descriptor:
    return instruction.bind(descriptor, VectorEncodingPrefix.VEX)


def _avx512_descriptor(
    descriptor: Descriptor,
    instruction: VectorMachineInstruction,
    *,
    scalar: bool,
    vector_bit_width: int | None = None,
    required_feature_bits: int = 0,
) -> Descriptor:
    """Binds one AVX-512 row and derives its width-dependent feature mask."""
    if descriptor.feature_mask_words:
        raise ValueError(f"{descriptor.key}: AVX-512 binding owns feature masks")
    if required_feature_bits & FEATURE_AVX512_VL:
        raise ValueError(f"{descriptor.key}: AVX512VL is derived from encoding width")
    encoding_bit_width = (
        vector_bit_width
        if vector_bit_width is not None
        else vector_descriptor_bit_width(descriptor)
    )
    if encoding_bit_width not in (128, 256, 512):
        raise ValueError(f"{descriptor.key}: AVX-512 binding requires an encoded width")
    if scalar:
        if encoding_bit_width != 128:
            raise ValueError(f"{descriptor.key}: scalar AVX-512 encoding must use XMM")
    elif encoding_bit_width < 512:
        required_feature_bits |= FEATURE_AVX512_VL
    descriptor = replace(
        descriptor,
        feature_mask_words=(required_feature_bits,) if required_feature_bits else (),
    )
    return instruction.bind(
        descriptor,
        VectorEncodingPrefix.EVEX,
        vector_bit_width=vector_bit_width,
    )


def _descriptor_support_tables(
    descriptors: tuple[Descriptor, ...], source: DescriptorSet
) -> tuple[tuple[RegClass, ...], tuple[Resource, ...], tuple[ScheduleClass, ...]]:
    """Selects the register, resource, and schedule closure used by rows."""
    schedule_names = frozenset(
        schedule_name
        for descriptor in descriptors
        for schedule_name in (
            descriptor.schedule_class,
            *descriptor.schedule_alternatives,
        )
    )
    schedule_classes = tuple(
        schedule
        for schedule in source.schedule_classes
        if schedule.name in schedule_names
    )
    resource_names = frozenset(
        issue_use.resource
        for schedule in schedule_classes
        for issue_use in schedule.issue_uses
    ) | frozenset(
        hazard.resource
        for schedule in schedule_classes
        for hazard in schedule.hazards
        if hazard.resource is not None
    )
    reg_class_names = frozenset(
        alternative.reg_class
        for descriptor in descriptors
        for operand in descriptor.operands
        for alternative in operand.reg_alts
        if alternative.reg_class is not None
    ) | frozenset(
        delta.reg_class
        for schedule in schedule_classes
        for delta in schedule.pressure_deltas
    )
    return (
        tuple(
            reg_class
            for reg_class in source.reg_classes
            if reg_class.name in reg_class_names
        ),
        tuple(
            resource for resource in source.resources if resource.name in resource_names
        ),
        schedule_classes,
    )


def _vector_lane_units(vector_bit_width: int) -> int:
    if vector_bit_width % 128 != 0:
        raise ValueError(f"unsupported x86 vector width {vector_bit_width}")
    return vector_bit_width // 128


def _vector_dot_schedule_class(vector_bit_width: int) -> str:
    match vector_bit_width:
        case 128:
            return _SCHEDULE_VECTOR_DOT_XMM
        case 256:
            return _SCHEDULE_VECTOR_DOT_YMM
        case 512:
            return _SCHEDULE_VECTOR_DOT_ZMM
        case _:
            raise ValueError(f"unsupported x86 dot schedule width {vector_bit_width}")


def _vector_i32_schedule_class(vector_bit_width: int) -> str:
    match vector_bit_width:
        case 128:
            return _SCHEDULE_VECTOR_I32_XMM
        case 256:
            return _SCHEDULE_VECTOR_I32_YMM
        case 512:
            return _SCHEDULE_VECTOR_I32_ZMM
        case _:
            raise ValueError(f"unsupported x86 i32 vector width {vector_bit_width}")


def _vector_f32_schedule_class(vector_bit_width: int) -> str:
    match vector_bit_width:
        case 64 | 128:
            return _SCHEDULE_VECTOR_F32_XMM
        case 256:
            return _SCHEDULE_VECTOR_F32_YMM
        case 512:
            return _SCHEDULE_VECTOR_F32_ZMM
        case _:
            raise ValueError(f"unsupported x86 f32 vector width {vector_bit_width}")


def _vector_fma_f32_schedule_class(vector_bit_width: int) -> str:
    match vector_bit_width:
        case 128:
            return _SCHEDULE_VECTOR_FMA_F32_XMM
        case 256:
            return _SCHEDULE_VECTOR_FMA_F32_YMM
        case 512:
            return _SCHEDULE_VECTOR_FMA_F32_ZMM
        case _:
            raise ValueError(f"unsupported x86 f32 FMA vector width {vector_bit_width}")


def _vector_compare_schedule_class(vector_bit_width: int) -> str:
    match vector_bit_width:
        case 128:
            return _SCHEDULE_VECTOR_COMPARE_XMM
        case 256:
            return _SCHEDULE_VECTOR_COMPARE_YMM
        case 512:
            return _SCHEDULE_VECTOR_COMPARE_ZMM
        case _:
            raise ValueError(f"unsupported x86 compare vector width {vector_bit_width}")


def _asm(
    *,
    mnemonic: str | None = None,
    results: tuple[str, ...] = (),
    operands: tuple[str, ...] = (),
    immediates: tuple[str, ...] = (),
    named_immediates: bool = False,
) -> tuple[AsmForm, ...]:
    return (
        AsmForm(
            mnemonic=mnemonic,
            results=results,
            operands=operands,
            immediates=tuple(
                AsmImmediate(field_name, name=field_name if named_immediates else None)
                for field_name in immediates
            ),
        ),
    )


def _gpr64_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _GPR64_ALT)


def _gpr64_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _GPR64_ALT)


def _gpr64_resource(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.RESOURCE, _GPR64_ALT)


def _gpr32_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _GPR32_ALT)


def _gpr32_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _GPR32_ALT)


def _gpr_width_flags(bit_count: int) -> Flag:
    if bit_count == 8:
        return Flag.BYTE
    if bit_count == 16:
        return Flag.OPERAND_16
    if bit_count == 64:
        return Flag.REX_W
    return Flag(0)


def _gpr_width_operand(bit_count: int, field_name: str) -> Operand:
    return _gpr64_operand(field_name) if bit_count == 64 else _gpr32_operand(field_name)


def _xmm_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _XMM_ALT)


def _xmm_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _XMM_ALT)


def _zmm_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _ZMM_ALT)


def _zmm_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _ZMM_ALT)


# Every x86 feature view shares these register class IDs.
_VECTOR_REGISTER_CLASSES = {
    128: (9, _REG_XMM),
    256: (10, _REG_YMM),
    512: (11, _REG_ZMM),
}


def _vector_reg_class(vector_bit_width: int, allocatable_count: int) -> RegClass:
    class_id, name = _VECTOR_REGISTER_CLASSES[vector_bit_width]
    return RegClass(
        name,
        vector_bit_width,
        SpillSlotSpace.STACK,
        class_id=class_id,
        flags=(RegClassFlag.PHYSICAL,),
        allocatable_count=allocatable_count,
        alias_set_id=1,
    )


def _vector_reg_alt(vector_bit_width: int) -> tuple[RegClassAlt, ...]:
    match vector_bit_width:
        case 64 | 128:
            return _XMM_ALT
        case 256:
            return _YMM_ALT
        case 512:
            return _ZMM_ALT
        case _:
            raise ValueError(
                f"unsupported x86 vector register width {vector_bit_width}"
            )


def _vector_asm_mnemonic(mnemonic: str, vector_bit_width: int) -> str:
    match vector_bit_width:
        case 128:
            return f"{mnemonic}.xmm"
        case 256:
            return f"{mnemonic}.ymm"
        case 512:
            return mnemonic
        case _:
            raise ValueError(f"unsupported x86 vector width {vector_bit_width}")


def _vector_result(vector_bit_width: int, field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _vector_reg_alt(vector_bit_width))


def _vector_operand(vector_bit_width: int, field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _vector_reg_alt(vector_bit_width))


def _k_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _K_ALT)


def _k_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _K_ALT)


def _evex_writemask_operand(field_name: str = "mask") -> Operand:
    return _low_subset_operand(_k_operand(field_name), 7)


_DISP32_IMMEDIATE = Immediate(
    "disp32",
    ImmediateKind.SIGNED,
    bit_width=32,
    signed_min=-(2**31),
    unsigned_max=(2**31) - 1,
)

_IMM32_IMMEDIATE = Immediate(
    "imm32",
    ImmediateKind.SIGNED,
    bit_width=32,
    signed_min=-(2**31),
    unsigned_max=(2**31) - 1,
)

_IMM8_IMMEDIATE = Immediate(
    "imm8",
    ImmediateKind.SIGNED,
    bit_width=8,
    signed_min=-(2**7),
    unsigned_max=(2**7) - 1,
)

_IMM16_IMMEDIATE = Immediate(
    "imm16",
    ImmediateKind.SIGNED,
    bit_width=16,
    signed_min=-(2**15),
    unsigned_max=(2**15) - 1,
)

_IMM64_IMMEDIATE = Immediate(
    "imm64",
    ImmediateKind.SIGNED,
    bit_width=64,
    signed_min=-(2**63),
    unsigned_max=(2**63) - 1,
)

_SHIFT32_IMMEDIATE = Immediate(
    "shift",
    ImmediateKind.UNSIGNED,
    bit_width=8,
    unsigned_max=31,
)

_SHIFT64_IMMEDIATE = Immediate(
    "shift",
    ImmediateKind.UNSIGNED,
    bit_width=8,
    unsigned_max=63,
)

_LANE_I32X4_IMMEDIATE = Immediate(
    "lane",
    ImmediateKind.UNSIGNED,
    bit_width=8,
    unsigned_max=3,
)

_TWO_LANE_IMMEDIATE = Immediate(
    "lane",
    ImmediateKind.UNSIGNED,
    bit_width=8,
    unsigned_max=1,
)

_SHUFFLE_2X1_CONTROL_IMMEDIATE = Immediate(
    "control",
    ImmediateKind.UNSIGNED,
    bit_width=8,
    unsigned_max=3,
)

_SHUFFLE_4X2_CONTROL_IMMEDIATE = Immediate(
    "control",
    ImmediateKind.UNSIGNED,
    bit_width=8,
    unsigned_max=255,
)

_READ_ONLY_DATA_IMMEDIATE = Immediate(
    "data",
    ImmediateKind.ORDINAL,
    flags=(
        ImmediateFlag.SYMBOLIC,
        ImmediateFlag.RELATIVE,
        ImmediateFlag.READ_ONLY_DATA,
    ),
    bit_width=32,
    unsigned_max=(2**32) - 1,
)

_INSERTPS_CONTROL_IMMEDIATE = Immediate(
    "control",
    ImmediateKind.UNSIGNED,
    bit_width=8,
    unsigned_max=255,
)

_ADDRESS_SCALE_ENUM = "x86.address.scale"

_ADDRESS_SCALE_IMMEDIATE = Immediate(
    "scale",
    ImmediateKind.ENUM,
    enum_domain=_ADDRESS_SCALE_ENUM,
    bit_width=8,
    unsigned_max=8,
)

_DESTRUCTIVE_ACCUMULATOR_CONSTRAINTS = (
    Constraint(ConstraintKind.TIED, 0, 1),
    Constraint(ConstraintKind.DESTRUCTIVE, 0, 1),
)

_GPR_DESTRUCTIVE_LHS_CONSTRAINTS = (
    Constraint(ConstraintKind.TIED, 0, 1),
    Constraint(ConstraintKind.DESTRUCTIVE, 0, 1),
)

_PACKED_DOT_NUMERIC_TAGS = {
    NUMERIC_I8: "s8",
    NUMERIC_U8: "u8",
    NUMERIC_I16: "s16",
    NUMERIC_U16: "u16",
    NUMERIC_F16: "f16",
    NUMERIC_BF16: "bf16",
    NUMERIC_I32: "i32",
    NUMERIC_F32: "f32",
}
_PACKED_DOT_ASM_FAMILY_PREFIXES = frozenset(
    (
        "avx10_2",
        "avx512_bf16",
        "avx512_vnni",
        "avx_vnni",
        "avx_vnni_int8",
        "avx_vnni_int16",
    )
)


def _packed_dot_asm_family_prefix(descriptor_key: str) -> str:
    key_parts = descriptor_key.split(".")
    if (
        len(key_parts) < 4
        or key_parts[0] != "x86"
        or key_parts[1] not in _PACKED_DOT_ASM_FAMILY_PREFIXES
    ):
        raise ValueError(
            f"x86 packed-dot descriptor key '{descriptor_key}' has no family prefix"
        )
    return key_parts[1]


def _packed_dot_asm_form(
    descriptor: PackedDotDescriptor,
    *,
    qualify_family: bool,
) -> tuple[AsmForm, ...]:
    mnemonic = _vector_asm_mnemonic(descriptor.mnemonic, descriptor.vector_bit_width)
    if qualify_family:
        mnemonic = f"{_packed_dot_asm_family_prefix(descriptor.key)}.{mnemonic}"
    return _asm(
        mnemonic=mnemonic,
        results=("dst",),
        operands=("acc", "lhs", "rhs"),
    )


def _qualify_packed_dot_descriptor_asm_forms(descriptor: Descriptor) -> Descriptor:
    key_parts = descriptor.key.split(".")
    if (
        len(key_parts) < 4
        or key_parts[0] != "x86"
        or key_parts[1] not in _PACKED_DOT_ASM_FAMILY_PREFIXES
    ):
        return descriptor
    qualified_forms = []
    for asm_form in descriptor.asm_forms:
        mnemonic = asm_form.mnemonic or descriptor.mnemonic
        if mnemonic is None:
            raise ValueError(
                f"x86 packed-dot descriptor '{descriptor.key}' has no asm mnemonic"
            )
        family_prefix = _packed_dot_asm_family_prefix(descriptor.key)
        if mnemonic.startswith(f"{family_prefix}."):
            qualified_forms.append(asm_form)
            continue
        qualified_forms.append(
            replace(
                asm_form,
                mnemonic=f"{family_prefix}.{mnemonic}",
            )
        )
    return replace(descriptor, asm_forms=tuple(qualified_forms))


def _packed_dot_semantic_tag(descriptor: PackedDotDescriptor) -> str:
    lhs_tag = _PACKED_DOT_NUMERIC_TAGS[descriptor.lhs_numeric_type]
    rhs_tag = _PACKED_DOT_NUMERIC_TAGS[descriptor.rhs_numeric_type]
    result_tag = _PACKED_DOT_NUMERIC_TAGS[descriptor.result_numeric_type]
    result_element_count = packed_dot_native_layout(descriptor).shape.block_count
    saturating_suffix = ".sat" if descriptor.flags & CONTRACT_FLAG_SATURATING else ""
    return (
        f"dot.{lhs_tag}{rhs_tag}.{result_tag}x{result_element_count}{saturating_suffix}"
    )


def _packed_dot_descriptor(
    descriptor: PackedDotDescriptor,
    *,
    qualify_asm_mnemonic: bool = False,
) -> Descriptor:
    return Descriptor(
        key=descriptor.key,
        mnemonic=descriptor.mnemonic,
        semantic_tag=_packed_dot_semantic_tag(descriptor),
        operands=(
            _vector_result(descriptor.vector_bit_width),
            _vector_operand(descriptor.vector_bit_width, "acc"),
            _vector_operand(descriptor.vector_bit_width, "lhs"),
            _vector_operand(descriptor.vector_bit_width, "rhs"),
        ),
        constraints=_DESTRUCTIVE_ACCUMULATOR_CONSTRAINTS,
        asm_forms=_packed_dot_asm_form(
            descriptor,
            qualify_family=qualify_asm_mnemonic,
        ),
        schedule_class=_vector_dot_schedule_class(descriptor.vector_bit_width),
        feature_mask_words=(descriptor.required_feature_bits,),
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _vector_i32_binary_descriptor(
    *,
    vector_bit_width: int,
    key: str,
    mnemonic: str,
    semantic_tag: str,
) -> Descriptor:
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=semantic_tag,
        operands=(
            _vector_result(vector_bit_width),
            _vector_operand(vector_bit_width, "lhs"),
            _vector_operand(vector_bit_width, "rhs"),
        ),
        asm_forms=_asm(
            mnemonic=_vector_asm_mnemonic(mnemonic, vector_bit_width),
            results=("dst",),
            operands=("lhs", "rhs"),
        ),
        schedule_class=_vector_i32_schedule_class(vector_bit_width),
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _vector_f32_binary_descriptor(
    *,
    vector_bit_width: int,
    key: str,
    mnemonic: str,
    semantic_tag: str,
) -> Descriptor:
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=semantic_tag,
        operands=(
            _vector_result(vector_bit_width),
            _vector_operand(vector_bit_width, "lhs"),
            _vector_operand(vector_bit_width, "rhs"),
        ),
        asm_forms=_asm(
            mnemonic=_vector_asm_mnemonic(mnemonic, vector_bit_width),
            results=("dst",),
            operands=("lhs", "rhs"),
        ),
        schedule_class=_vector_f32_schedule_class(vector_bit_width),
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _vector_float_unary_descriptor(
    *,
    vector_bit_width: int,
    key: str,
    mnemonic: str,
    semantic_tag: str,
) -> Descriptor:
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=semantic_tag,
        operands=(
            _vector_result(vector_bit_width),
            _vector_operand(vector_bit_width, "input"),
        ),
        asm_forms=_asm(
            mnemonic=_vector_asm_mnemonic(mnemonic, vector_bit_width),
            results=("dst",),
            operands=("input",),
        ),
        schedule_class=_vector_f32_schedule_class(vector_bit_width),
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _vector_fma_descriptor(
    *,
    vector_bit_width: int,
    key: str,
    mnemonic: str,
    semantic_tag: str,
) -> Descriptor:
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=semantic_tag,
        operands=(
            _vector_result(vector_bit_width),
            _vector_operand(vector_bit_width, "acc"),
            _vector_operand(vector_bit_width, "lhs"),
            _vector_operand(vector_bit_width, "rhs"),
        ),
        constraints=_DESTRUCTIVE_ACCUMULATOR_CONSTRAINTS,
        asm_forms=_asm(
            mnemonic=_vector_asm_mnemonic(mnemonic, vector_bit_width),
            results=("dst",),
            operands=("acc", "lhs", "rhs"),
        ),
        schedule_class=_vector_fma_f32_schedule_class(vector_bit_width),
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _vector_zero_descriptor(
    *,
    vector_bit_width: int,
    key: str,
) -> Descriptor:
    return Descriptor(
        key=key,
        mnemonic="vxorps",
        semantic_tag=f"bits.const.zero.{vector_bit_width}",
        operands=(_vector_result(vector_bit_width),),
        constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0),),
        asm_forms=_asm(
            mnemonic=_vector_asm_mnemonic("vxorps.zero", vector_bit_width),
            results=("dst",),
        ),
        schedule_class=_vector_f32_schedule_class(vector_bit_width),
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _vector_ones_descriptor(
    *,
    vector_bit_width: int,
    key: str,
    mnemonic: str,
) -> Descriptor:
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=f"bits.const.ones.{vector_bit_width}",
        operands=(_vector_result(vector_bit_width),),
        constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0),),
        asm_forms=_asm(
            mnemonic=_vector_asm_mnemonic(f"{mnemonic}.ones", vector_bit_width),
            results=("dst",),
        ),
        schedule_class=_vector_i32_schedule_class(vector_bit_width),
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _scalar_float_binary_descriptor(
    *,
    key: str,
    mnemonic: str,
    semantic_tag: str,
) -> Descriptor:
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=semantic_tag,
        operands=(
            _xmm_result(),
            _xmm_operand("lhs"),
            _xmm_operand("rhs"),
        ),
        asm_forms=_asm(
            mnemonic=f"{mnemonic}.xmm",
            results=("dst",),
            operands=("lhs", "rhs"),
        ),
        schedule_class=_SCHEDULE_VECTOR_F32_XMM,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _scalar_float_unary_descriptor(
    *,
    key: str,
    mnemonic: str,
    semantic_tag: str,
) -> Descriptor:
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=semantic_tag,
        operands=(
            _xmm_result(),
            _xmm_operand("passthrough"),
            _xmm_operand("input"),
        ),
        asm_forms=_asm(
            mnemonic=f"{mnemonic}.xmm",
            results=("dst",),
            operands=("passthrough", "input"),
        ),
        schedule_class=_SCHEDULE_VECTOR_F32_XMM,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _vector_splat_descriptor(
    *,
    vector_bit_width: int,
    key: str,
    mnemonic: str,
    semantic_tag: str,
    operand: Operand,
    schedule_class: str,
    asm_mnemonic: str | None = None,
) -> Descriptor:
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=semantic_tag,
        operands=(_vector_result(vector_bit_width), operand),
        constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0, 1),),
        asm_forms=_asm(
            mnemonic=(
                _vector_asm_mnemonic(mnemonic, vector_bit_width)
                if asm_mnemonic is None
                else asm_mnemonic
            ),
            results=("dst",),
            operands=("value",),
        ),
        schedule_class=schedule_class,
        instruction_classes=(InstructionClass.REGISTER_MOVE,),
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _vector_mask_compare_descriptor(
    *,
    vector_bit_width: int,
    key: str,
    mnemonic: str,
    semantic_tag: str,
) -> Descriptor:
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=semantic_tag,
        operands=(
            _k_result(),
            _vector_operand(vector_bit_width, "lhs"),
            _vector_operand(vector_bit_width, "rhs"),
        ),
        immediates=(
            Immediate(
                "predicate",
                ImmediateKind.UNSIGNED,
                bit_width=5,
                unsigned_max=31,
            ),
        ),
        asm_forms=_asm(
            mnemonic=_vector_asm_mnemonic(mnemonic, vector_bit_width),
            results=("dst",),
            operands=("lhs", "rhs"),
            immediates=("predicate",),
        ),
        schedule_class=_vector_compare_schedule_class(vector_bit_width),
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _zmm_mask_select_descriptor(
    *,
    key: str,
    mnemonic: str,
    semantic_tag: str,
    schedule_class: str,
) -> Descriptor:
    return _vector_mask_select_descriptor(
        vector_bit_width=512,
        key=key,
        mnemonic=mnemonic,
        semantic_tag=semantic_tag,
        schedule_class=schedule_class,
    )


def _vector_mask_select_descriptor(
    *,
    vector_bit_width: int,
    key: str,
    mnemonic: str,
    semantic_tag: str,
    schedule_class: str,
) -> Descriptor:
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=semantic_tag,
        operands=(
            _vector_result(vector_bit_width),
            _evex_writemask_operand(),
            _vector_operand(vector_bit_width, "true_value"),
            _vector_operand(vector_bit_width, "false_value"),
        ),
        asm_forms=_asm(
            mnemonic=_vector_asm_mnemonic(mnemonic, vector_bit_width),
            results=("dst",),
            operands=("mask", "true_value", "false_value"),
        ),
        schedule_class=schedule_class,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )
