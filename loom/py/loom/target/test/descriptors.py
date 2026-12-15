# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Descriptor input data for the backend-independent test-low target."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from loom.ir import ScalarTypeKind
from loom.target.low_descriptors import (
    AsmForm,
    AsmImmediate,
    AsmResultValueType,
    Constraint,
    ConstraintKind,
    Descriptor,
    DescriptorAsmSurface,
    DescriptorFlag,
    DescriptorOpKind,
    DescriptorSet,
    Effect,
    EffectFlag,
    EffectKind,
    EnumDomain,
    EnumValue,
    EventSeparation,
    Hazard,
    HazardKind,
    Immediate,
    ImmediateFlag,
    ImmediateKind,
    InstructionClass,
    IssueUse,
    IssueUseKind,
    LatencyKind,
    MemorySpace,
    ModelQuality,
    Operand,
    OperandAddressMapKind,
    OperandFlag,
    OperandForm,
    OperandFormImmediateAction,
    OperandFormMatch,
    OperandFormMatchKind,
    OperandRole,
    OwnershipEffect,
    PhysicalRegister,
    PhysicalRegisterView,
    RegClass,
    RegClassAlt,
    RegClassFlag,
    RegisterPackingResource,
    RegisterPackingResourceMember,
    RegisterPart,
    Resource,
    ResourceKind,
    ScheduleClass,
    ScheduleClassFlag,
    SpillSlotSpace,
    StorageLease,
    StorageLeaseAttachment,
    StorageLeaseFlag,
    StorageLeaseKind,
    StorageLeaseReleaseScope,
    TimingEvent,
)
from loom.target.test.register_transport import (
    TEST_REGISTER_TRANSPORT_CLASSES,
    TEST_REGISTER_TRANSPORT_DESCRIPTORS,
)

_REG_I32 = "test.i32"
_REG_I8 = "test.i8"
_REG_F32 = "test.f32"
_REG_I64 = "test.i64"
_REG_PTR = "test.ptr"
_REG_REF = "test.ref"
_REG_PHYS = "test.phys"
_REG_SPECIAL = "test.special"
_REG_SCHEDULE_STATE = "test.schedule_state"
_REG_ALIAS32 = "test.alias32"
_REG_ALIAS64 = "test.alias64"
_REG_ALIAS_STATE = "test.alias.state"
_REG_PRESSURE_ALIAS32 = "test.pressure.alias32"
_REG_PRESSURE_ALIAS64 = "test.pressure.alias64"
_REG_EXPLICIT32 = "test.explicit32"
_REG_RECOLOR32 = "test.recolor32"
_REG_RECOLOR_STATE = "test.recolor.state"
_REG_EXPLICIT_RANGE32 = "test.explicit_range32"
_REG_SPILLABLE_EXPLICIT32 = "test.spillable.explicit32"
_REG_FIXED_R0 = "test.fixed.r0"
_REG_SPILLABLE_FIXED_R0 = "test.spillable.fixed.r0"
_REG_FIXED_R2 = "test.fixed.r2"
_REG_PACKED_NARROW = "test.packed.narrow"
_REG_PACKED_WIDE = "test.packed.wide"
_REG_COINDEXED_PARTNER = "test.coindexed.partner"
_REG_SPILLABLE_PRIMARY = "test.spillable.primary"
_REG_SPILLABLE_PARTNER = "test.spillable.partner"
_REG_ATOMIC_NARROW = "test.atomic.narrow"
_REG_ALIAS_NARROW = "test.alias.narrow"

_REG_PART_I32_LOW16 = "test.i32.low16"
_REG_PART_I32_HIGH16 = "test.i32.high16"

_RESOURCE_SCALAR = "test.scalar"
_RESOURCE_VECTOR = "test.vector"
_RESOURCE_ADDRESS = "test.address"
_RESOURCE_LOAD = "test.load"
_RESOURCE_STORE = "test.store"
_RESOURCE_CALL = "test.call"
_RESOURCE_CONTROL = "test.control"
_RESOURCE_SHARED_A = "test.shared_a"
_RESOURCE_SHARED_B = "test.shared_b"

_SCHEDULE_CONST = "test.const"
_SCHEDULE_SCALAR_ALU = "test.scalar.alu"
_SCHEDULE_VECTOR_ALU = "test.vector.alu"
_SCHEDULE_LOAD = "test.load"
_SCHEDULE_COUNTER_LOAD = "test.counter_load"
_SCHEDULE_STORE = "test.store"
_SCHEDULE_CALL = "test.call"
_SCHEDULE_CONTROL = "test.control"
_SCHEDULE_EVENT_FAST = "test.event.fast"
_SCHEDULE_EVENT_SLOW = "test.event.slow"
_SCHEDULE_EVENT_CONSUMER = "test.event.consumer"
_SCHEDULE_RESOURCE_REQUIRED = "test.resource.required"
_SCHEDULE_RESOURCE_RESERVED = "test.resource.reserved"
_SCHEDULE_RESOURCE_SERIAL = "test.resource.serial"
_SCHEDULE_ALTERNATIVE_B = "test.schedule.alternative_b"

_EVENT_FAST_WRITE = "test.write.fast"
_EVENT_SLOW_WRITE = "test.write.slow"
_EVENT_EARLY_READ = "test.read.early"
_EVENT_LATE_READ = "test.read.late"
_EVENT_MEMORY_READ = "test.memory.read"
_EVENT_MEMORY_WRITE = "test.memory.write"
_EVENT_STATE_READ = "test.state.read"
_EVENT_STATE_WRITE = "test.state.write"

_I32_ALT = (RegClassAlt(_REG_I32),)
_I8_ALT = (RegClassAlt(_REG_I8),)
_F32_ALT = (RegClassAlt(_REG_F32),)
_I32_I64_ALT = (RegClassAlt(_REG_I32), RegClassAlt(_REG_I64))
_PTR_ALT = (RegClassAlt(_REG_PTR),)
_PHYS_ALT = (RegClassAlt(_REG_PHYS),)
_SPECIAL_ALT = (RegClassAlt(_REG_SPECIAL),)
_EXPLICIT32_ALT = (RegClassAlt(_REG_EXPLICIT32),)
_RECOLOR32_ALT = (RegClassAlt(_REG_RECOLOR32),)
_RECOLOR_STATE_ALT = (RegClassAlt(_REG_RECOLOR_STATE),)
_SPILLABLE_EXPLICIT32_ALT = (RegClassAlt(_REG_SPILLABLE_EXPLICIT32),)
_FIXED_R0_ALT = (RegClassAlt(_REG_FIXED_R0), RegClassAlt(_REG_SPILLABLE_FIXED_R0))
_SCHEDULE_STATE_ALT = (RegClassAlt(_REG_SCHEDULE_STATE),)
_PRESSURE_ALIAS32_ALT = (RegClassAlt(_REG_PRESSURE_ALIAS32),)
_PACKED_NARROW_ALT = (RegClassAlt(_REG_PACKED_NARROW),)
_PACKED_WIDE_ALT = (RegClassAlt(_REG_PACKED_WIDE),)
_COINDEXED_PARTNER_ALT = (RegClassAlt(_REG_COINDEXED_PARTNER),)


def _asm(
    *,
    results: tuple[str, ...] = (),
    operands: tuple[str, ...] = (),
    immediates: tuple[str | AsmImmediate, ...] = (),
    result_value_types: tuple[AsmResultValueType | None, ...] = (),
) -> tuple[AsmForm, ...]:
    return (
        AsmForm(
            results=results,
            operands=operands,
            immediates=tuple(
                immediate
                if isinstance(immediate, AsmImmediate)
                else AsmImmediate(immediate)
                for immediate in immediates
            ),
            result_value_types=result_value_types,
        ),
    )


def _i32_result(field_name: str = "dst", *, unit_count: int = 1) -> Operand:
    return Operand(field_name, OperandRole.RESULT, _I32_ALT, unit_count=unit_count)


def _i32_operand(field_name: str, *, unit_count: int = 1) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _I32_ALT, unit_count=unit_count)


def _i32_low16_result(field_name: str = "dst") -> Operand:
    return Operand(
        field_name,
        OperandRole.RESULT,
        (RegClassAlt(_REG_I32, register_part=_REG_PART_I32_LOW16),),
    )


def _i32_low16_operand(field_name: str) -> Operand:
    return Operand(
        field_name,
        OperandRole.OPERAND,
        (RegClassAlt(_REG_I32, register_part=_REG_PART_I32_LOW16),),
    )


def _i32_high16_result(field_name: str = "dst") -> Operand:
    return Operand(
        field_name,
        OperandRole.RESULT,
        (RegClassAlt(_REG_I32, register_part=_REG_PART_I32_HIGH16),),
    )


def _i32_high16_operand(field_name: str) -> Operand:
    return Operand(
        field_name,
        OperandRole.OPERAND,
        (RegClassAlt(_REG_I32, register_part=_REG_PART_I32_HIGH16),),
    )


def _i32_i64_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _I32_I64_ALT)


def _i32_i64_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _I32_I64_ALT)


def _f32_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _F32_ALT)


def _f32_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _F32_ALT)


def _i32_predicate(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.PREDICATE, _I32_ALT)


def _ptr_resource(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.RESOURCE, _PTR_ALT)


def _v4i32_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _I32_ALT, unit_count=4)


def _v4i32_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _I32_ALT, unit_count=4)


def _v8i32_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _I32_ALT, unit_count=8)


def _v8i32_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _I32_ALT, unit_count=8)


def _phys_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _PHYS_ALT)


def _phys_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _PHYS_ALT)


def _explicit32_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _EXPLICIT32_ALT)


def _explicit32_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _EXPLICIT32_ALT)


def _recolor32_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _RECOLOR32_ALT)


def _recolor32_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _RECOLOR32_ALT)


def _spillable_explicit32_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _SPILLABLE_EXPLICIT32_ALT)


def _packed_narrow_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _PACKED_NARROW_ALT)


def _packed_narrow_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _PACKED_NARROW_ALT)


def _packed_wide_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _PACKED_WIDE_ALT, unit_count=2)


def _packed_wide_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _PACKED_WIDE_ALT, unit_count=2)


def _schedule_state_result(field_name: str = "dst") -> Operand:
    return Operand(
        field_name,
        OperandRole.RESULT,
        _SCHEDULE_STATE_ALT,
        write_event=_EVENT_STATE_WRITE,
    )


def _schedule_state_operand(field_name: str) -> Operand:
    return Operand(
        field_name,
        OperandRole.OPERAND,
        _SCHEDULE_STATE_ALT,
        read_event=_EVENT_STATE_READ,
    )


def _pressure_alias32_result(
    field_name: str = "dst", *, unit_count: int = 1
) -> Operand:
    return Operand(
        field_name,
        OperandRole.RESULT,
        _PRESSURE_ALIAS32_ALT,
        unit_count=unit_count,
    )


def _pressure_alias32_operand(field_name: str, *, unit_count: int = 1) -> Operand:
    return Operand(
        field_name,
        OperandRole.OPERAND,
        _PRESSURE_ALIAS32_ALT,
        unit_count=unit_count,
    )


def _schedule_state_operand_read(field_name: str) -> Operand:
    return Operand(
        field_name,
        OperandRole.OPERAND,
        _SCHEDULE_STATE_ALT,
        flags=(OperandFlag.STATE_READ,),
        read_event=_EVENT_STATE_READ,
    )


def _schedule_state_read(field_name: str = "state_in") -> Operand:
    return Operand(
        field_name,
        OperandRole.IMPLICIT,
        _SCHEDULE_STATE_ALT,
        flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_READ),
        read_event=_EVENT_STATE_READ,
    )


def _schedule_state_write(field_name: str = "state_out") -> Operand:
    return Operand(
        field_name,
        OperandRole.IMPLICIT,
        _SCHEDULE_STATE_ALT,
        flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_WRITE),
        write_event=_EVENT_STATE_WRITE,
    )


def _special_state_operand(field_name: str) -> Operand:
    return Operand(
        field_name,
        OperandRole.OPERAND,
        _SPECIAL_ALT,
        flags=(OperandFlag.STATE_READ,),
    )


def _fixed_r0_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _FIXED_R0_ALT)


def _recolor_state_write(field_name: str = "state_out") -> Operand:
    return Operand(
        field_name,
        OperandRole.IMPLICIT,
        _RECOLOR_STATE_ALT,
        flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_WRITE),
        write_event=_EVENT_STATE_WRITE,
    )


def _special_state_read(field_name: str = "state_in") -> Operand:
    return Operand(
        field_name,
        OperandRole.IMPLICIT,
        _SPECIAL_ALT,
        flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_READ),
    )


def _special_state_write(field_name: str = "state_out") -> Operand:
    return Operand(
        field_name,
        OperandRole.IMPLICIT,
        _SPECIAL_ALT,
        flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_WRITE),
    )


_I32_VALUE_IMMEDIATE = Immediate(
    "i32_value",
    ImmediateKind.SIGNED,
    bit_width=32,
    signed_min=-(2**31),
    unsigned_max=(2**31) - 1,
)

_READ_ONLY_DATA_IMMEDIATE = Immediate(
    "data",
    ImmediateKind.ORDINAL,
    flags=(ImmediateFlag.SYMBOLIC, ImmediateFlag.READ_ONLY_DATA),
    bit_width=32,
    unsigned_max=(2**32) - 1,
)

_UNRELATED_SYMBOL_IMMEDIATE = Immediate(
    "z_other",
    ImmediateKind.ORDINAL,
    flags=(ImmediateFlag.SYMBOLIC,),
    bit_width=32,
    unsigned_max=(2**32) - 1,
)

_LANE_I32X4_IMMEDIATE = Immediate(
    "lane",
    ImmediateKind.UNSIGNED,
    bit_width=2,
    unsigned_max=3,
)

_SHUFFLE_CONTROL_IMMEDIATE = Immediate(
    "shuffle_control",
    ImmediateKind.UNSIGNED,
    bit_width=8,
    unsigned_max=255,
)

_INTEGER_PREDICATE_ENUM = "test.integer.predicate"
_INTEGER_PREDICATE_VALUES = (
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
_INTEGER_PREDICATE_IMMEDIATE = Immediate(
    "predicate",
    ImmediateKind.ENUM,
    enum_domain=_INTEGER_PREDICATE_ENUM,
    bit_width=4,
    unsigned_max=len(_INTEGER_PREDICATE_VALUES) - 1,
)

_SHUFFLE_BYTE_IMMEDIATES = tuple(
    Immediate(
        f"lane{i}",
        ImmediateKind.UNSIGNED,
        bit_width=8,
        unsigned_max=15,
    )
    for i in range(16)
)

_TARGET_BLOCK_IMMEDIATE = Immediate(
    "target_block",
    ImmediateKind.ORDINAL,
    flags=(ImmediateFlag.SYMBOLIC,),
    bit_width=32,
    unsigned_max=(2**32) - 1,
)

_TRUE_BLOCK_IMMEDIATE = Immediate(
    "true_block",
    ImmediateKind.ORDINAL,
    flags=(ImmediateFlag.SYMBOLIC,),
    bit_width=32,
    unsigned_max=(2**32) - 1,
)

_FALSE_BLOCK_IMMEDIATE = Immediate(
    "false_block",
    ImmediateKind.ORDINAL,
    flags=(ImmediateFlag.SYMBOLIC,),
    bit_width=32,
    unsigned_max=(2**32) - 1,
)

_CALLEE_IMMEDIATE = Immediate(
    "callee_ordinal",
    ImmediateKind.ORDINAL,
    flags=(ImmediateFlag.SYMBOLIC,),
    bit_width=32,
    unsigned_max=(2**32) - 1,
)

_LOAD_EFFECT = Effect(
    EffectKind.READ,
    memory_space=MemorySpace.GENERIC,
    flags=(EffectFlag.DEPENDENCY,),
    width_bits=128,
    producer_event=_EVENT_MEMORY_READ,
    consumer_event=_EVENT_MEMORY_READ,
)

_COUNTER_LOAD_EFFECT = Effect(
    EffectKind.READ,
    memory_space=MemorySpace.GENERIC,
    flags=(EffectFlag.DEPENDENCY,),
    counter_id=0,
    width_bits=128,
)

_ORDERED_LOAD_EFFECT = Effect(
    EffectKind.READ,
    memory_space=MemorySpace.GENERIC,
    flags=(EffectFlag.ORDERED, EffectFlag.DEPENDENCY),
    width_bits=128,
    producer_event=_EVENT_MEMORY_READ,
    consumer_event=_EVENT_MEMORY_READ,
)

_STORE_EFFECT = Effect(
    EffectKind.WRITE,
    memory_space=MemorySpace.GENERIC,
    flags=(EffectFlag.DEPENDENCY,),
    width_bits=128,
    producer_event=_EVENT_MEMORY_WRITE,
    consumer_event=_EVENT_MEMORY_WRITE,
)

_CALL_EFFECT = Effect(
    EffectKind.CALL,
    flags=(EffectFlag.ORDERED, EffectFlag.DEPENDENCY),
)

_BARRIER_EFFECT = Effect(
    EffectKind.BARRIER,
    memory_space=MemorySpace.GENERIC,
    flags=(EffectFlag.ORDERED, EffectFlag.DEPENDENCY),
    producer_event=_EVENT_MEMORY_WRITE,
    consumer_event=_EVENT_MEMORY_READ,
)

_CONTROL_EFFECT = Effect(
    EffectKind.CONTROL,
    flags=(EffectFlag.ORDERED,),
)

_CONVERGENT_EFFECT = Effect(
    EffectKind.CONVERGENT,
    flags=(EffectFlag.ORDERED, EffectFlag.DEPENDENCY),
)

_TIED_RESULT_CONSTRAINTS = (
    Constraint(ConstraintKind.TIED, 0, 1),
    Constraint(ConstraintKind.DESTRUCTIVE, 0, 1),
)

TEST_LOW_CONST_I32_DESCRIPTOR = Descriptor(
    key="test.const.i32",
    mnemonic="test.const.i32",
    semantic_tag="integer.const.i32",
    operands=(_i32_result(),),
    op_kind=DescriptorOpKind.CONST,
    immediates=(_I32_VALUE_IMMEDIATE,),
    constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0),),
    asm_forms=_asm(results=("dst",), immediates=("i32_value",)),
    schedule_class=_SCHEDULE_CONST,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
    instruction_classes=(InstructionClass.OTHER,),
)

TEST_LOW_REQUIREMENTS_RODATA_OP_I32_DESCRIPTOR = Descriptor(
    key="test.requirements.rodata.op.i32",
    mnemonic="test.requirements.rodata.op.i32",
    semantic_tag="test.requirements.rodata.op.i32",
    operands=(_i32_result(),),
    immediates=(_UNRELATED_SYMBOL_IMMEDIATE, _READ_ONLY_DATA_IMMEDIATE),
    asm_forms=_asm(results=("dst",), immediates=("z_other", "data")),
    schedule_class=_SCHEDULE_CONST,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
    instruction_classes=(InstructionClass.OTHER,),
)

TEST_LOW_REQUIREMENTS_RODATA_CONST_I32_DESCRIPTOR = Descriptor(
    key="test.requirements.rodata.const.i32",
    mnemonic="test.requirements.rodata.const.i32",
    semantic_tag="test.requirements.rodata.const.i32",
    operands=(_i32_result(),),
    op_kind=DescriptorOpKind.CONST,
    immediates=(_UNRELATED_SYMBOL_IMMEDIATE, _READ_ONLY_DATA_IMMEDIATE),
    asm_forms=_asm(results=("dst",), immediates=("z_other", "data")),
    schedule_class=_SCHEDULE_CONST,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
    instruction_classes=(InstructionClass.OTHER,),
)

TEST_LOW_CONST_ZERO_I32_DESCRIPTOR = Descriptor(
    key="test.const.zero.i32",
    mnemonic="test.const.zero.i32",
    semantic_tag="integer.const.zero.i32",
    operands=(_i32_result(),),
    op_kind=DescriptorOpKind.CONST,
    asm_forms=_asm(results=("dst",)),
    schedule_class=_SCHEDULE_CONST,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
    instruction_classes=(InstructionClass.OTHER,),
)

TEST_LOW_CONST_ISSUED_I32_DESCRIPTOR = Descriptor(
    key="test.const.issued.i32",
    mnemonic="test.const.issued.i32",
    semantic_tag="test.integer.const.issued.i32",
    operands=(_i32_result(),),
    op_kind=DescriptorOpKind.CONST,
    immediates=(_I32_VALUE_IMMEDIATE,),
    constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0),),
    asm_forms=_asm(results=("dst",), immediates=("i32_value",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_CONST_PACKED_NARROW_DESCRIPTOR = Descriptor(
    key="test.const.packed.narrow",
    mnemonic="test.const.packed.narrow",
    semantic_tag="test.const.packed.narrow",
    operands=(_packed_narrow_result(),),
    op_kind=DescriptorOpKind.CONST,
    immediates=(_I32_VALUE_IMMEDIATE,),
    constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0),),
    asm_forms=_asm(results=("dst",), immediates=("i32_value",)),
    schedule_class=_SCHEDULE_CONST,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
    instruction_classes=(InstructionClass.OTHER,),
)

TEST_LOW_CONST_EXPLICIT32_DESCRIPTOR = Descriptor(
    key="test.const.explicit32",
    mnemonic="test.const.explicit32",
    semantic_tag="test.const.explicit32",
    operands=(_explicit32_result(),),
    op_kind=DescriptorOpKind.CONST,
    immediates=(_I32_VALUE_IMMEDIATE,),
    constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0),),
    asm_forms=_asm(results=("dst",), immediates=("i32_value",)),
    schedule_class=_SCHEDULE_CONST,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
    instruction_classes=(InstructionClass.OTHER,),
)

TEST_LOW_RECOLOR_CREATE_DESCRIPTOR = Descriptor(
    key="test.recolor.create",
    mnemonic="test.recolor.create",
    semantic_tag="test.recolor.create",
    operands=(_recolor32_result(),),
    asm_forms=_asm(results=("dst",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_RECOLOR_CONSUME_DESCRIPTOR = Descriptor(
    key="test.recolor.consume",
    mnemonic="test.recolor.consume",
    semantic_tag="test.recolor.consume",
    operands=(_recolor32_operand("value"),),
    asm_forms=_asm(operands=("value",)),
    effects=(_STORE_EFFECT,),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_REMATERIALIZE_I32_DESCRIPTOR = Descriptor(
    key="test.rematerialize.i32",
    mnemonic="test.rematerialize.i32",
    semantic_tag="test.rematerialize.i32",
    operands=(_i32_result(), _i32_operand("src")),
    constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0),),
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_REMATERIALIZE_SPILLABLE_EXPLICIT32_DESCRIPTOR = Descriptor(
    key="test.rematerialize.spillable.explicit32",
    mnemonic="test.rematerialize.spillable.explicit32",
    semantic_tag="test.rematerialize.spillable.explicit32",
    operands=(_spillable_explicit32_result(), _i32_operand("src")),
    constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0, 1),),
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
    instruction_classes=(InstructionClass.REGISTER_MOVE,),
)

TEST_LOW_REMATERIALIZE_EXPLICIT32_DESCRIPTOR = Descriptor(
    key="test.rematerialize.explicit32",
    mnemonic="test.rematerialize.explicit32",
    semantic_tag="test.rematerialize.explicit32",
    operands=(_explicit32_result(), _i32_operand("src")),
    constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0, 1),),
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_REMATERIALIZE_TIED_EXPLICIT32_DESCRIPTOR = Descriptor(
    key="test.rematerialize.tied.explicit32",
    mnemonic="test.rematerialize.tied.explicit32",
    semantic_tag="test.rematerialize.tied.explicit32",
    operands=(_explicit32_result(), _explicit32_operand("src")),
    constraints=(
        *_TIED_RESULT_CONSTRAINTS,
        Constraint(ConstraintKind.REMATERIALIZABLE, 0),
    ),
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_STREAM_STEP_I32_DESCRIPTOR = Descriptor(
    key="test.stream.step.i32",
    mnemonic="test.stream.step.i32",
    semantic_tag="test.stream.step.i32",
    operands=(
        _explicit32_result(),
        _recolor32_result("next_state"),
        _recolor32_operand("state"),
        _i32_operand("input"),
    ),
    constraints=(Constraint(ConstraintKind.TIED, 1, 2),),
    asm_forms=_asm(results=("dst", "next_state"), operands=("state", "input")),
    schedule_class=_SCHEDULE_LOAD,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_REMATERIALIZE_PAIR_EXPLICIT32_DESCRIPTOR = Descriptor(
    key="test.rematerialize.pair.explicit32",
    mnemonic="test.rematerialize.pair.explicit32",
    semantic_tag="test.rematerialize.pair.explicit32",
    operands=(
        _explicit32_result(),
        _explicit32_operand("src"),
        _explicit32_operand("other"),
    ),
    constraints=(Constraint(ConstraintKind.REMATERIALIZABLE, 0, 1),),
    asm_forms=_asm(results=("dst",), operands=("src", "other")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_ADD_I32_DESCRIPTOR = Descriptor(
    key="test.add.i32",
    mnemonic="test.add.i32",
    semantic_tag="integer.add.i32",
    operands=(_i32_result(), _i32_operand("lhs"), _i32_operand("rhs")),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_INCREMENT_I32_DESCRIPTOR = Descriptor(
    key="test.increment.i32",
    mnemonic="test.increment.i32",
    semantic_tag="integer.add.i32.immediate",
    operands=(_i32_result(), _i32_operand("value")),
    immediates=(_I32_VALUE_IMMEDIATE,),
    asm_forms=_asm(results=("dst",), operands=("value",), immediates=("i32_value",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_COMMUTATIVE_ADD_I32_DESCRIPTOR = replace(
    TEST_LOW_ADD_I32_DESCRIPTOR,
    key="test.commutative.add.i32",
    mnemonic="test.commutative.add.i32",
    encoding_byte_count=4,
    operands=(
        _i32_result(),
        replace(_i32_operand("lhs"), reg_alts=(*_I32_ALT, *_F32_ALT)),
        _i32_operand("rhs"),
    ),
    constraints=(Constraint(ConstraintKind.COMMUTABLE, 1, 2),),
    operand_forms=(
        OperandForm(
            replacement_descriptor="test.commutative.add.inline.i32",
            matches=(
                OperandFormMatch("lhs", OperandFormMatchKind.ALL_EQUAL_EXACT_I64),
            ),
            immediate_action=OperandFormImmediateAction.SET_MATCHED_I64,
            immediate_field="i32_value",
            immediate_source_operand="lhs",
        ),
    ),
)

TEST_LOW_COMMUTATIVE_ADD_INLINE_I32_DESCRIPTOR = replace(
    TEST_LOW_INCREMENT_I32_DESCRIPTOR,
    key="test.commutative.add.inline.i32",
    mnemonic="test.commutative.add.inline.i32",
    encoding_byte_count=4,
    operands=(_i32_result(), _i32_operand("rhs")),
    immediates=(replace(_I32_VALUE_IMMEDIATE, signed_min=-4, unsigned_max=4),),
    asm_forms=_asm(results=("dst",), operands=("rhs",), immediates=("i32_value",)),
)

# Produces two adjacent coordinates without consuming the following pair.
TEST_LOW_IOTA_PAIR_I32_DESCRIPTOR = Descriptor(
    key="test.iota.pair.i32",
    mnemonic="test.iota.pair.i32",
    semantic_tag="test.iota.pair.i32",
    operands=(
        _i32_result("first"),
        _i32_result("second"),
        _i32_operand("base"),
        _i32_operand("step"),
    ),
    asm_forms=_asm(results=("first", "second"), operands=("base", "step")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_ADD_LOW4_I32_DESCRIPTOR = replace(
    TEST_LOW_ADD_I32_DESCRIPTOR,
    key="test.add.low4.i32",
    mnemonic="test.add.low4.i32",
    semantic_tag="test.add.low4.i32",
    operands=(
        _i32_result(),
        replace(
            _i32_operand("lhs"),
            address_map_kind=OperandAddressMapKind.LOW_SUBSET,
            addressable_unit_count=4,
        ),
        _i32_operand("rhs"),
    ),
)

TEST_LOW_TOTAL_ADD_I32_DESCRIPTOR = replace(
    TEST_LOW_ADD_I32_DESCRIPTOR,
    key="test.total.add.i32",
    mnemonic="test.total.add.i32",
    semantic_tag="test.total.add.i32",
    flags=(DescriptorFlag.DEAD_REMOVABLE, DescriptorFlag.SAFE_TO_SPECULATE),
)

# Lane-local arithmetic can widen its execution mask without changing results
# for lanes already active. Sampling the mask as ordinary data cannot.
_EXECUTION_MASK_READ = replace(
    _schedule_state_read(),
    flags=(
        OperandFlag.IMPLICIT,
        OperandFlag.STATE_READ,
        OperandFlag.SCHEDULE_ONLY_STATE,
        OperandFlag.EXECUTION_MASK,
    ),
)

TEST_LOW_MASKED_ADD_I32_DESCRIPTOR = replace(
    TEST_LOW_TOTAL_ADD_I32_DESCRIPTOR,
    key="test.masked.add.i32",
    mnemonic="test.masked.add.i32",
    semantic_tag="test.masked.add.i32",
    operands=(*TEST_LOW_ADD_I32_DESCRIPTOR.operands, _EXECUTION_MASK_READ),
)

TEST_LOW_MASK_NARROW_I32_DESCRIPTOR = Descriptor(
    key="test.mask.narrow.i32",
    mnemonic="test.mask.narrow.i32",
    semantic_tag="test.mask.narrow.i32",
    operands=(
        _i32_result(),
        _i32_operand("condition"),
        _EXECUTION_MASK_READ,
        replace(
            _schedule_state_write(),
            flags=(
                OperandFlag.IMPLICIT,
                OperandFlag.STATE_WRITE,
                OperandFlag.NARROWS_EXECUTION_MASK,
            ),
        ),
    ),
    asm_forms=_asm(results=("dst",), operands=("condition",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_MASK_SAMPLE_I32_DESCRIPTOR = Descriptor(
    key="test.mask.sample.i32",
    mnemonic="test.mask.sample.i32",
    semantic_tag="test.mask.sample.i32",
    operands=(_i32_result(), _schedule_state_read()),
    asm_forms=_asm(results=("dst",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE, DescriptorFlag.SAFE_TO_SPECULATE),
)

TEST_LOW_ADD_I32_PHYS_RHS_DESCRIPTOR = Descriptor(
    key="test.add.i32.phys_rhs",
    mnemonic="test.add.i32.phys_rhs",
    semantic_tag="integer.add.i32",
    operands=(_i32_result(), _i32_operand("lhs"), _phys_operand("rhs")),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_MUL_I32_DESCRIPTOR = Descriptor(
    key="test.mul.i32",
    mnemonic="test.mul.i32",
    semantic_tag="integer.mul.i32",
    operands=(_i32_result(), _i32_operand("lhs"), _i32_operand("rhs")),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_ADD_MUL_I32_DESCRIPTOR = Descriptor(
    key="test.add_mul.i32",
    mnemonic="test.add_mul.i32",
    semantic_tag="test.fused.add_mul.i32",
    operands=(
        _i32_result(),
        _i32_operand("add_lhs"),
        _i32_operand("add_rhs"),
        _i32_operand("factor"),
    ),
    asm_forms=_asm(
        results=("dst",),
        operands=("add_lhs", "add_rhs", "factor"),
    ),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_MUL_ADD_I32_DESCRIPTOR = Descriptor(
    key="test.mul_add.i32",
    mnemonic="test.mul_add.i32",
    semantic_tag="test.fused.mul_add.i32",
    operands=(
        _i32_result(),
        _i32_operand("multiplicand"),
        _i32_operand("multiplier"),
        _i32_operand("addend"),
    ),
    asm_forms=_asm(
        results=("dst",),
        operands=("multiplicand", "multiplier", "addend"),
    ),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_EVENT_FAST_I32_DESCRIPTOR = Descriptor(
    key="test.event.fast.i32",
    mnemonic="test.event.fast.i32",
    semantic_tag="integer.add.i32",
    operands=(
        Operand(
            "dst",
            OperandRole.RESULT,
            _I32_ALT,
            write_event=_EVENT_FAST_WRITE,
        ),
        _i32_operand("lhs"),
        _i32_operand("rhs"),
    ),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_EVENT_FAST,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_EVENT_FAST_PHYS_DESCRIPTOR = Descriptor(
    key="test.event.write.fast.phys",
    mnemonic="test.event.write.fast.phys",
    semantic_tag="test.event.write.fast.phys",
    operands=(
        Operand("dst", OperandRole.RESULT, _PHYS_ALT, write_event=_EVENT_FAST_WRITE),
        _phys_operand("source"),
    ),
    asm_forms=_asm(results=("dst",), operands=("source",)),
    schedule_class=_SCHEDULE_EVENT_FAST,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_EVENT_LATE_READ_PHYS_DESCRIPTOR = Descriptor(
    key="test.event.read.late.phys",
    mnemonic="test.event.read.late.phys",
    semantic_tag="test.event.read.late.phys",
    operands=(
        Operand("source", OperandRole.OPERAND, _PHYS_ALT, read_event=_EVENT_LATE_READ),
    ),
    asm_forms=_asm(operands=("source",)),
    effects=(_STORE_EFFECT,),
    schedule_class=_SCHEDULE_EVENT_CONSUMER,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_EVENT_SLOW_I32_DESCRIPTOR = Descriptor(
    key="test.event.slow.i32",
    mnemonic="test.event.slow.i32",
    semantic_tag="integer.add.i32",
    operands=(
        Operand(
            "dst",
            OperandRole.RESULT,
            _I32_ALT,
            write_event=_EVENT_SLOW_WRITE,
        ),
        _i32_operand("lhs"),
        _i32_operand("rhs"),
    ),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_EVENT_SLOW,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_RESOURCE_REQUIRED_I32_DESCRIPTOR = Descriptor(
    key="test.resource.required.i32",
    mnemonic="test.resource.required.i32",
    semantic_tag="test.resource.required.i32",
    operands=(_i32_result(), _i32_operand("lhs"), _i32_operand("rhs")),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_RESOURCE_REQUIRED,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_RESOURCE_RESERVED_I32_DESCRIPTOR = Descriptor(
    key="test.resource.reserved.i32",
    mnemonic="test.resource.reserved.i32",
    semantic_tag="test.resource.reserved.i32",
    operands=(_i32_result(), _i32_operand("lhs"), _i32_operand("rhs")),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_RESOURCE_RESERVED,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_RESOURCE_SERIAL_I32_DESCRIPTOR = Descriptor(
    key="test.resource.serial.i32",
    mnemonic="test.resource.serial.i32",
    semantic_tag="test.resource.serial.i32",
    operands=(_i32_result(), _i32_operand("lhs"), _i32_operand("rhs")),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_RESOURCE_SERIAL,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_SCHEDULE_ALTERNATIVE_B_I32_DESCRIPTOR = Descriptor(
    key="test.schedule.alternative.b.i32",
    mnemonic="test.schedule.alternative.b.i32",
    semantic_tag="test.schedule.alternative.i32",
    operands=(_i32_result(), _i32_operand("lhs"), _i32_operand("rhs")),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_ALTERNATIVE_B,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_SCHEDULE_ALTERNATIVE_A_I32_DESCRIPTOR = Descriptor(
    key="test.schedule.alternative.a.i32",
    mnemonic="test.schedule.alternative.a.i32",
    semantic_tag="test.schedule.alternative.i32",
    operands=(_i32_result(), _i32_operand("lhs"), _i32_operand("rhs")),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    schedule_alternatives=(TEST_LOW_SCHEDULE_ALTERNATIVE_B_I32_DESCRIPTOR.key,),
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_EVENT_EARLY_CONSUMER_I32_DESCRIPTOR = Descriptor(
    key="test.event.consume.early.i32",
    mnemonic="test.event.consume.early.i32",
    semantic_tag="integer.add.i32",
    operands=(
        Operand(
            "dst",
            OperandRole.RESULT,
            _I32_ALT,
            write_event=_EVENT_FAST_WRITE,
        ),
        Operand(
            "lhs",
            OperandRole.OPERAND,
            _I32_ALT,
            read_event=_EVENT_EARLY_READ,
        ),
        _i32_operand("rhs"),
    ),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_EVENT_CONSUMER,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_EVENT_LATE_CONSUMER_I32_DESCRIPTOR = Descriptor(
    key="test.event.consume.late.i32",
    mnemonic="test.event.consume.late.i32",
    semantic_tag="integer.add.i32",
    operands=(
        Operand(
            "dst",
            OperandRole.RESULT,
            _I32_ALT,
            write_event=_EVENT_FAST_WRITE,
        ),
        Operand(
            "lhs",
            OperandRole.OPERAND,
            _I32_ALT,
            read_event=_EVENT_LATE_READ,
        ),
        _i32_operand("rhs"),
    ),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_EVENT_CONSUMER,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_EVENT_MEMORY_READ_I32_DESCRIPTOR = Descriptor(
    key="test.event.memory.read.i32",
    mnemonic="test.event.memory.read.i32",
    semantic_tag="test.event.memory.read.i32",
    operands=(_i32_operand("value"),),
    asm_forms=_asm(operands=("value",)),
    effects=(_LOAD_EFFECT,),
    schedule_class=_SCHEDULE_EVENT_FAST,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_EVENT_MEMORY_WRITE_I32_DESCRIPTOR = Descriptor(
    key="test.event.memory.write.i32",
    mnemonic="test.event.memory.write.i32",
    semantic_tag="test.event.memory.write.i32",
    operands=(_i32_operand("value"),),
    asm_forms=_asm(operands=("value",)),
    effects=(_STORE_EFFECT,),
    schedule_class=_SCHEDULE_EVENT_CONSUMER,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_TIED_ANY_DESCRIPTOR = Descriptor(
    key="test.tied.any",
    mnemonic="test.tied.any",
    semantic_tag="test.tied.any",
    operands=(_i32_i64_result(), _i32_i64_operand("src")),
    constraints=_TIED_RESULT_CONSTRAINTS,
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_TOTAL_TIED_I32_DESCRIPTOR = Descriptor(
    key="test.total.tied.i32",
    mnemonic="test.total.tied.i32",
    semantic_tag="test.total.tied.i32",
    operands=(_i32_result(), _i32_operand("src")),
    constraints=_TIED_RESULT_CONSTRAINTS,
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE, DescriptorFlag.SAFE_TO_SPECULATE),
)

TEST_LOW_DESTRUCTIVE_ANY_DESCRIPTOR = replace(
    TEST_LOW_TIED_ANY_DESCRIPTOR,
    key="test.destructive.any",
    mnemonic="test.destructive.any",
    semantic_tag="test.destructive.any",
    constraints=(Constraint(ConstraintKind.DESTRUCTIVE, 0, 1),),
)

TEST_LOW_PREFERRED_ADD_I32_DESCRIPTOR = replace(
    TEST_LOW_ADD_I32_DESCRIPTOR,
    key="test.preferred.add.i32",
    mnemonic="test.preferred.add.i32",
    encoding_byte_count=4,
    constraints=(
        Constraint(ConstraintKind.PREFER_TIED, 0, 2),
        Constraint(ConstraintKind.COMMUTABLE, 1, 2),
    ),
    operand_forms=(
        OperandForm(
            replacement_descriptor="test.preferred.identity.i32",
            matches=(
                OperandFormMatch(
                    source_operand="lhs",
                    match_kind=OperandFormMatchKind.ALL_EQUAL_I64,
                    match_i64=0,
                ),
            ),
        ),
    ),
)

TEST_LOW_PREFERRED_IDENTITY_I32_DESCRIPTOR = replace(
    TEST_LOW_PREFERRED_ADD_I32_DESCRIPTOR,
    key="test.preferred.identity.i32",
    mnemonic="test.preferred.identity.i32",
    operands=(_i32_result(), _i32_operand("rhs")),
    constraints=(Constraint(ConstraintKind.PREFER_TIED, 0, 1),),
    operand_forms=(),
    asm_forms=_asm(results=("dst",), operands=("rhs",)),
)

TEST_LOW_TIED_PAIR_DESCRIPTOR = replace(
    TEST_LOW_TIED_ANY_DESCRIPTOR,
    key="test.tied.pair",
    mnemonic="test.tied.pair",
    semantic_tag="test.tied.pair",
    operands=(
        _i32_i64_result("first"),
        _i32_i64_result("second"),
        _i32_i64_operand("lhs"),
        _i32_i64_operand("rhs"),
    ),
    constraints=(
        Constraint(ConstraintKind.TIED, 1, 2),
        Constraint(ConstraintKind.TIED, 0, 3),
    ),
    asm_forms=_asm(results=("first", "second"), operands=("lhs", "rhs")),
)

TEST_LOW_SAME_REGISTER_VALUE_TYPES_DESCRIPTOR = Descriptor(
    key="test.same.register.value.types",
    mnemonic="test.same.register.value.types",
    semantic_tag="test.same.register.value.types",
    operands=(
        _i32_i64_result("result"),
        _i32_i64_operand("lhs"),
        _i32_i64_operand("rhs"),
    ),
    constraints=(
        Constraint(ConstraintKind.SAME_REGISTER_VALUE_TYPE, 0, 1),
        Constraint(ConstraintKind.SAME_REGISTER_VALUE_TYPE, 1, 2),
    ),
    asm_forms=_asm(results=("result",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_COINDEXED_RESULTS_DESCRIPTOR = Descriptor(
    key="test.coindexed.results",
    mnemonic="test.coindexed.results",
    semantic_tag="test.coindexed.results",
    operands=(
        Operand("primary", OperandRole.RESULT, _PACKED_NARROW_ALT),
        Operand("partner", OperandRole.RESULT, _COINDEXED_PARTNER_ALT),
    ),
    constraints=(Constraint(ConstraintKind.SAME_REGISTER_ORDINAL, 0, 1),),
    asm_forms=_asm(results=("primary", "partner")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_COINDEXED_OPERANDS_DESCRIPTOR = Descriptor(
    key="test.coindexed.operands",
    mnemonic="test.coindexed.operands",
    semantic_tag="test.coindexed.operands",
    operands=(
        Operand("primary", OperandRole.OPERAND, _PACKED_NARROW_ALT),
        Operand("partner", OperandRole.OPERAND, _COINDEXED_PARTNER_ALT),
    ),
    constraints=(Constraint(ConstraintKind.SAME_REGISTER_ORDINAL, 0, 1),),
    asm_forms=_asm(operands=("primary", "partner")),
    effects=(_STORE_EFFECT,),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_SPILLABLE_COINDEXED_DESCRIPTORS = (
    *(
        replace(
            descriptor,
            key=descriptor.key + ".spillable",
            mnemonic=descriptor.mnemonic + ".spillable",
            semantic_tag=descriptor.semantic_tag + ".spillable",
            operands=tuple(
                replace(operand, reg_alts=(RegClassAlt(register_class),))
                for operand, register_class in zip(
                    descriptor.operands,
                    (_REG_SPILLABLE_PRIMARY, _REG_SPILLABLE_PARTNER),
                    strict=True,
                )
            ),
        )
        for descriptor in (
            TEST_LOW_COINDEXED_RESULTS_DESCRIPTOR,
            TEST_LOW_COINDEXED_OPERANDS_DESCRIPTOR,
        )
    ),
    Descriptor(
        key="test.coindexed.update.spillable",
        mnemonic="test.coindexed.update.spillable",
        semantic_tag="test.coindexed.update.spillable",
        operands=tuple(
            Operand(name, role, (RegClassAlt(register_class),))
            for role, prefix in (
                (OperandRole.RESULT, "next_"),
                (OperandRole.OPERAND, ""),
            )
            for name, register_class in (
                (prefix + "primary", _REG_SPILLABLE_PRIMARY),
                (prefix + "partner", _REG_SPILLABLE_PARTNER),
            )
        ),
        constraints=(
            Constraint(ConstraintKind.SAME_REGISTER_ORDINAL, 2, 3),
            Constraint(ConstraintKind.TIED, 0, 2),
            Constraint(ConstraintKind.TIED, 1, 3),
        ),
        asm_forms=_asm(
            results=("next_primary", "next_partner"), operands=("primary", "partner")
        ),
        schedule_class=_SCHEDULE_SCALAR_ALU,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    ),
)

TEST_LOW_ADD_F32_DESCRIPTOR = Descriptor(
    key="test.add.f32",
    mnemonic="test.add.f32",
    semantic_tag="float.add.f32",
    operands=(_f32_result(), _f32_operand("lhs"), _f32_operand("rhs")),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_SUB_F32_DESCRIPTOR = Descriptor(
    key="test.sub.f32",
    mnemonic="test.sub.f32",
    semantic_tag="float.sub.f32",
    operands=(_f32_result(), _f32_operand("lhs"), _f32_operand("rhs")),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_MUL_F32_DESCRIPTOR = Descriptor(
    key="test.mul.f32",
    mnemonic="test.mul.f32",
    semantic_tag="float.mul.f32",
    operands=(_f32_result(), _f32_operand("lhs"), _f32_operand("rhs")),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_CMP_EQ_I32_DESCRIPTOR = Descriptor(
    key="test.cmp.eq.i32",
    mnemonic="test.cmp.eq.i32",
    semantic_tag="integer.cmp.eq.i32",
    operands=(_i32_result(), _i32_operand("lhs"), _i32_operand("rhs")),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_CMP_SLT_I32_DESCRIPTOR = Descriptor(
    key="test.cmp.slt.i32",
    mnemonic="test.cmp.slt.i32",
    semantic_tag="integer.cmp.slt.i32",
    operands=(_i32_result(), _i32_operand("lhs"), _i32_operand("rhs")),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_SELECT_I32_DESCRIPTOR = Descriptor(
    key="test.select.i32",
    mnemonic="test.select.i32",
    semantic_tag="integer.select.i32",
    operands=(
        _i32_result(),
        _i32_predicate("condition"),
        _i32_operand("true_value"),
        _i32_operand("false_value"),
    ),
    asm_forms=_asm(
        results=("dst",),
        operands=("condition", "true_value", "false_value"),
    ),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_FIXED_SELECT_I32_DESCRIPTOR = Descriptor(
    key="test.fixed.select.i32",
    mnemonic="test.fixed.select.i32",
    semantic_tag="integer.select.i32",
    operands=(
        _i32_result(),
        _i32_operand("true_value"),
        _i32_operand("false_value"),
        _fixed_r0_operand("condition"),
    ),
    asm_forms=_asm(
        results=("dst",),
        operands=("true_value", "false_value", "condition"),
    ),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_FIXED_UPDATE_I32_DESCRIPTOR = Descriptor(
    key="test.fixed.update.i32",
    mnemonic="test.fixed.update.i32",
    semantic_tag="integer.add.i32",
    operands=(
        Operand("dst", OperandRole.RESULT, _FIXED_R0_ALT),
        _fixed_r0_operand("state"),
        _i32_operand("delta"),
    ),
    constraints=(Constraint(ConstraintKind.TIED, 0, 1),),
    asm_forms=_asm(results=("dst",), operands=("state", "delta")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_EXPLICIT_EXPAND_I32_DESCRIPTOR = Descriptor(
    key="test.explicit.expand.i32",
    mnemonic="test.explicit.expand.i32",
    semantic_tag="test.explicit.expand.i32",
    operands=(
        Operand("dst", OperandRole.RESULT, _EXPLICIT32_ALT, unit_count=2),
        _explicit32_operand("state"),
        _v4i32_operand("delta"),
    ),
    asm_forms=_asm(results=("dst",), operands=("state", "delta")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_EXPLICIT_RELEASE_V4I32_DESCRIPTOR = Descriptor(
    key="test.explicit.release.v4i32",
    mnemonic="test.explicit.release.v4i32",
    semantic_tag="test.explicit.release.v4i32",
    operands=(_v4i32_result(), _explicit32_operand("src")),
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_SPILLABLE_COMPLETION_DESCRIPTORS = tuple(
    replace(
        descriptor,
        key=descriptor.key + ".spillable",
        mnemonic=descriptor.mnemonic + ".spillable",
        semantic_tag=descriptor.semantic_tag + ".spillable",
        operands=tuple(
            replace(operand, reg_alts=_SPILLABLE_EXPLICIT32_ALT)
            if operand.reg_alts == _EXPLICIT32_ALT
            else operand
            for operand in descriptor.operands
        ),
    )
    for descriptor in (
        TEST_LOW_STREAM_STEP_I32_DESCRIPTOR,
        TEST_LOW_REMATERIALIZE_PAIR_EXPLICIT32_DESCRIPTOR,
        TEST_LOW_EXPLICIT_RELEASE_V4I32_DESCRIPTOR,
    )
)

TEST_LOW_ADD_V4I32_DESCRIPTOR = Descriptor(
    key="test.add.v4i32",
    mnemonic="test.add.v4i32",
    semantic_tag="vector.add.i32x4",
    operands=(
        _v4i32_result(),
        _v4i32_operand("lhs"),
        _v4i32_operand("rhs"),
    ),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_EARLY_CLOBBER_V4I32_DESCRIPTOR = Descriptor(
    key="test.early_clobber.v4i32",
    mnemonic="test.early_clobber.v4i32",
    semantic_tag="test.early_clobber.v4i32",
    operands=(
        _v4i32_result(),
        _v4i32_operand("src"),
    ),
    constraints=(Constraint(ConstraintKind.EARLY_CLOBBER, 0),),
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_MIXED_EARLY_CLOBBER_V4I32_DESCRIPTOR = Descriptor(
    key="test.mixed_early_clobber.v4i32",
    mnemonic="test.mixed_early_clobber.v4i32",
    semantic_tag="test.mixed_early_clobber.v4i32",
    operands=(
        _v4i32_result("early_dst"),
        _v4i32_result("normal_dst"),
        _v4i32_operand("early_src"),
        _v4i32_operand("normal_src"),
    ),
    constraints=(Constraint(ConstraintKind.EARLY_CLOBBER, 0),),
    asm_forms=_asm(
        results=("early_dst", "normal_dst"),
        operands=("early_src", "normal_src"),
    ),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_EARLY_TIED_V4I32_DESCRIPTOR = Descriptor(
    key="test.early_tied.v4i32",
    mnemonic="test.early_tied.v4i32",
    semantic_tag="test.early_tied.v4i32",
    operands=(
        _v4i32_result(),
        _v4i32_operand("src"),
    ),
    constraints=(
        Constraint(ConstraintKind.TIED, 0, 1),
        Constraint(ConstraintKind.DESTRUCTIVE, 0, 1),
        Constraint(ConstraintKind.EARLY_CLOBBER, 0),
    ),
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_EARLY_PREFERRED_V4I32_DESCRIPTOR = replace(
    TEST_LOW_EARLY_TIED_V4I32_DESCRIPTOR,
    key="test.early_preferred.v4i32",
    mnemonic="test.early_preferred.v4i32",
    semantic_tag="test.early_preferred.v4i32",
    constraints=(
        Constraint(ConstraintKind.PREFER_TIED, 0, 1),
        Constraint(ConstraintKind.EARLY_CLOBBER, 0),
    ),
)

TEST_LOW_DOT4I_S8S8_DESCRIPTOR = Descriptor(
    key="test.dot4i.s8s8",
    mnemonic="test.dot4i.s8s8",
    semantic_tag="integer.dot4.s8s8",
    operands=(
        Operand("dst", OperandRole.RESULT, _I32_ALT, unit_count=4),
        Operand("lhs", OperandRole.OPERAND, _I8_ALT, unit_count=16),
        Operand("rhs", OperandRole.OPERAND, _I8_ALT, unit_count=16),
        Operand("acc", OperandRole.OPERAND, _I32_ALT, unit_count=4),
    ),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs", "acc")),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_MMA_I32_2X2X2_DESCRIPTOR = Descriptor(
    key="test.mma.i32.2x2x2",
    mnemonic="test.mma.i32.2x2x2",
    semantic_tag="matrix.mma.i32.2x2x2",
    operands=(
        Operand("dst", OperandRole.RESULT, _I32_ALT, unit_count=4),
        Operand("lhs", OperandRole.OPERAND, _I32_ALT, unit_count=4),
        Operand("rhs", OperandRole.OPERAND, _I32_ALT, unit_count=4),
        Operand("acc", OperandRole.OPERAND, _I32_ALT, unit_count=4),
    ),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs", "acc")),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_ACCUMULATE_V8I32_DESCRIPTOR = Descriptor(
    key="test.accumulate.v8i32",
    mnemonic="test.accumulate.v8i32",
    semantic_tag="vector.accumulate.i32x8",
    operands=(
        _v8i32_result(),
        _v8i32_operand("lhs"),
        _v8i32_operand("rhs"),
        _v8i32_operand("acc"),
    ),
    constraints=(
        Constraint(ConstraintKind.TIED, 0, 3),
        Constraint(ConstraintKind.DESTRUCTIVE, 0, 3),
        Constraint(ConstraintKind.EARLY_CLOBBER, 0),
    ),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs", "acc")),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

# Physical variants exercise ownership and overlap without a hardware ISA.
TEST_LOW_ACCUMULATE_V4PHYS_DESCRIPTOR = replace(
    TEST_LOW_ACCUMULATE_V8I32_DESCRIPTOR,
    key="test.accumulate.v4phys",
    mnemonic="test.accumulate.v4phys",
    semantic_tag="test.accumulate.v4phys",
    operands=tuple(
        replace(operand, reg_alts=_PHYS_ALT, unit_count=4)
        for operand in TEST_LOW_ACCUMULATE_V8I32_DESCRIPTOR.operands
    ),
    constraints=(
        Constraint(ConstraintKind.PREFER_TIED, 0, 3),
        Constraint(ConstraintKind.EARLY_CLOBBER, 0),
    ),
)

TEST_LOW_LATE_UPDATE_PHYS_DESCRIPTOR = Descriptor(
    key="test.late_update.phys",
    mnemonic="test.late_update.phys",
    semantic_tag="test.late_update.phys",
    operands=(
        _phys_result(),
        Operand(
            "source",
            OperandRole.OPERAND,
            (RegClassAlt(_REG_PHYS, late_read_subgroup_size=0),),
        ),
    ),
    asm_forms=_asm(results=("dst",), operands=("source",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_ADD_CARRY_PHYS_DESCRIPTOR = Descriptor(
    key="test.add.carry.phys",
    mnemonic="test.add.carry.phys",
    semantic_tag="test.add.carry.phys",
    operands=(
        _phys_result(),
        Operand("carry", OperandRole.RESULT, (RegClassAlt(_REG_ALIAS32),)),
        _phys_operand("lhs"),
        _phys_operand("rhs"),
    ),
    asm_forms=_asm(results=("dst", "carry"), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_SELECT_REF_DESCRIPTOR = Descriptor(
    key="test.select.ref",
    mnemonic="test.select.ref",
    semantic_tag="test.select.ref",
    operands=(
        Operand(
            "dst",
            OperandRole.RESULT,
            (RegClassAlt(_REG_REF),),
            ownership=OwnershipEffect.BORROWED,
        ),
        _i32_predicate("condition"),
        Operand(
            "lhs",
            OperandRole.OPERAND,
            (RegClassAlt(_REG_REF),),
            ownership=OwnershipEffect.BORROW,
        ),
        Operand(
            "rhs",
            OperandRole.OPERAND,
            (RegClassAlt(_REG_REF),),
            ownership=OwnershipEffect.BORROW,
        ),
    ),
    asm_forms=_asm(results=("dst",), operands=("condition", "lhs", "rhs")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_SHUFFLE_V4I32_DESCRIPTOR = Descriptor(
    key="test.shuffle.v4i32",
    mnemonic="test.shuffle.v4i32",
    semantic_tag="vector.shuffle.i32x4",
    operands=(
        Operand("dst", OperandRole.RESULT, _I32_ALT, unit_count=4),
        Operand("source", OperandRole.OPERAND, _I32_ALT, unit_count=4),
    ),
    immediates=(_SHUFFLE_CONTROL_IMMEDIATE,),
    asm_forms=_asm(
        results=("dst",),
        operands=("source",),
        immediates=("shuffle_control",),
    ),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_FROM_ELEMENTS_V4I32_DESCRIPTOR = Descriptor(
    key="test.from_elements.v4i32",
    mnemonic="test.from_elements.v4i32",
    semantic_tag="vector.from_elements.i32x4",
    operands=(
        _v4i32_result(),
        _i32_operand("lane0"),
        _i32_operand("lane1"),
        _i32_operand("lane2"),
        _i32_operand("lane3"),
    ),
    asm_forms=_asm(
        results=("dst",),
        operands=("lane0", "lane1", "lane2", "lane3"),
    ),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_CMP_EQ_V4I32_DESCRIPTOR = Descriptor(
    key="test.cmp.eq.v4i32",
    mnemonic="test.cmp.eq.v4i32",
    semantic_tag="vector.cmp.eq.i32x4",
    operands=(
        _v4i32_result(),
        _v4i32_operand("lhs"),
        _v4i32_operand("rhs"),
    ),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_EXTRACT_LANE_I32_DESCRIPTOR = Descriptor(
    key="test.extract_lane.i32",
    mnemonic="test.extract_lane.i32",
    semantic_tag="vector.extract.i32x4",
    operands=(_i32_result(), _v4i32_operand("source")),
    immediates=(_LANE_I32X4_IMMEDIATE,),
    asm_forms=_asm(results=("dst",), operands=("source",), immediates=("lane",)),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_SHUFFLE_BYTES_DESCRIPTOR = Descriptor(
    key="test.shuffle.bytes",
    mnemonic="test.shuffle.bytes",
    semantic_tag="vector.shuffle.i8x16",
    operands=(
        _v4i32_result(),
        _v4i32_operand("lhs"),
        _v4i32_operand("rhs"),
    ),
    immediates=_SHUFFLE_BYTE_IMMEDIATES,
    asm_forms=_asm(
        results=("dst",),
        operands=("lhs", "rhs"),
        immediates=tuple(
            immediate.field_name for immediate in _SHUFFLE_BYTE_IMMEDIATES
        ),
    ),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_CONVERGENT_I32_DESCRIPTOR = Descriptor(
    key="test.convergent.i32",
    mnemonic="test.convergent.i32",
    semantic_tag="test.convergent.i32",
    operands=(_i32_result(), _i32_operand("input")),
    effects=(_CONVERGENT_EFFECT,),
    asm_forms=_asm(results=("dst",), operands=("input",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
)

TEST_LOW_PROJECTABLE_EFFECT_I32_DESCRIPTOR = Descriptor(
    key="test.projectable_effect.i32",
    mnemonic="test.projectable_effect.i32",
    semantic_tag="test.projectable_effect.i32",
    operands=(_i32_result(), _i32_operand("input")),
    asm_forms=_asm(results=("dst",), operands=("input",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_ALT_PROJECTABLE_EFFECT_I32_DESCRIPTOR = Descriptor(
    key="test.projectable_effect.i32",
    mnemonic="test.projectable_effect.i32",
    semantic_tag="test.projectable_effect.i32",
    operands=(_i32_result(), _i32_operand("input")),
    effects=(_CONVERGENT_EFFECT,),
    asm_forms=_asm(results=("dst",), operands=("input",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
)

TEST_LOW_AMBIGUOUS_DESCRIPTOR = Descriptor(
    key="test.ambiguous",
    mnemonic="test.ambiguous",
    semantic_tag="test.ambiguous",
    operands=(_i32_i64_result(),),
    asm_forms=_asm(results=("dst",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_PASS_ANY_DESCRIPTOR = Descriptor(
    key="test.pass.any",
    mnemonic="test.pass.any",
    semantic_tag="test.pass.any",
    operands=(_i32_i64_result(), _i32_i64_operand("src")),
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_READ_LOW16_I32_DESCRIPTOR = Descriptor(
    key="test.read.low16.i32",
    mnemonic="test.read.low16.i32",
    semantic_tag="test.read.low16.i32",
    operands=(_i32_result(), _i32_low16_operand("src")),
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_READ_HIGH16_I32_DESCRIPTOR = Descriptor(
    key="test.read.high16.i32",
    mnemonic="test.read.high16.i32",
    semantic_tag="test.read.high16.i32",
    operands=(_i32_result(), _i32_high16_operand("src")),
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_WRITE_LOW16_I32_DESCRIPTOR = Descriptor(
    key="test.write.low16.i32",
    mnemonic="test.write.low16.i32",
    semantic_tag="test.write.low16.i32",
    operands=(_i32_low16_result(), _ptr_resource("address")),
    asm_forms=_asm(results=("dst",), operands=("address",)),
    effects=(_LOAD_EFFECT,),
    schedule_class=_SCHEDULE_LOAD,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_TIED_WRITE_LOW16_I32_DESCRIPTOR = Descriptor(
    key="test.write.low16.tied.i32",
    mnemonic="test.write.low16.tied.i32",
    semantic_tag="test.write.low16.tied.i32",
    operands=(
        _i32_low16_result(),
        _i32_high16_operand("src"),
        _ptr_resource("address"),
    ),
    constraints=(Constraint(ConstraintKind.TIED, 0, 1),),
    asm_forms=_asm(results=("dst",), operands=("src", "address")),
    effects=(_LOAD_EFFECT,),
    schedule_class=_SCHEDULE_LOAD,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_WRITE_HIGH16_I32_DESCRIPTOR = Descriptor(
    key="test.write.high16.i32",
    mnemonic="test.write.high16.i32",
    semantic_tag="test.write.high16.i32",
    operands=(
        _i32_high16_result(),
        _i32_low16_operand("src"),
        _ptr_resource("address"),
    ),
    constraints=(Constraint(ConstraintKind.TIED, 0, 1),),
    asm_forms=_asm(results=("dst",), operands=("src", "address")),
    effects=(_LOAD_EFFECT,),
    schedule_class=_SCHEDULE_LOAD,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_STORAGE_WRITE_DESCRIPTORS = tuple(
    replace(
        descriptor,
        key=f"test.write.{half}.continue.i32",
        mnemonic=f"test.write.{half}.continue.i32",
        operands=(
            descriptor.operands[0],
            replace(
                _i32_operand("src"),
                flags=(OperandFlag.IMPLICIT, OperandFlag.STORAGE_CONTINUATION),
            ),
            descriptor.operands[2],
        ),
    )
    for half, descriptor in (
        ("low16", TEST_LOW_TIED_WRITE_LOW16_I32_DESCRIPTOR),
        ("high16", TEST_LOW_WRITE_HIGH16_I32_DESCRIPTOR),
    )
)

TEST_LOW_SPV_OP_IADD_I32_DESCRIPTOR = Descriptor(
    key="test.spv.op_iadd.i32",
    mnemonic="OpIAdd",
    semantic_tag="spirv.op_iadd.i32",
    operands=(_i32_result(), _i32_operand("lhs"), _i32_operand("rhs")),
    asm_forms=_asm(
        results=("dst",),
        operands=("lhs", "rhs"),
        result_value_types=(AsmResultValueType(ScalarTypeKind.I32),),
    ),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_ADD_PHYS_DESCRIPTOR = Descriptor(
    key="test.add.phys",
    mnemonic="test.add.phys",
    semantic_tag="test.physical.add",
    operands=(_phys_result(), _phys_operand("lhs"), _phys_operand("rhs")),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_PACKING_CREATE_DESCRIPTOR = Descriptor(
    key="test.packing.create",
    mnemonic="test.packing.create",
    semantic_tag="test.register.packing.create",
    operands=(_packed_narrow_result(), _i32_operand("src")),
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_PACKING_EXPAND_DESCRIPTOR = Descriptor(
    key="test.packing.expand",
    mnemonic="test.packing.expand",
    semantic_tag="test.register.packing.expand",
    operands=(_packed_wide_result(), _packed_narrow_operand("src")),
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_PACKING_EARLY_EXPAND_DESCRIPTOR = Descriptor(
    key="test.packing.early.expand",
    mnemonic="test.packing.early.expand",
    semantic_tag="test.register.packing.early_expand",
    operands=(_packed_wide_result(), _packed_narrow_operand("src")),
    constraints=(Constraint(ConstraintKind.EARLY_CLOBBER, 0),),
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_PACKING_CONFIGURED_EXPAND_DESCRIPTOR = Descriptor(
    key="test.packing.configured.expand",
    mnemonic="test.packing.configured.expand",
    semantic_tag="test.register.packing.configured_expand",
    operands=(
        _packed_wide_result("lhs_dst"),
        _packed_wide_result("rhs_dst"),
        _packed_narrow_operand("src"),
        _i32_operand("config"),
    ),
    asm_forms=_asm(
        results=("lhs_dst", "rhs_dst"),
        operands=("src", "config"),
    ),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_PACKING_RETIRE_DESCRIPTOR = Descriptor(
    key="test.packing.retire",
    mnemonic="test.packing.retire",
    semantic_tag="test.register.packing.retire",
    operands=(
        _i32_result(),
        _packed_wide_operand("lhs"),
        _packed_wide_operand("rhs"),
    ),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_VECTOR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_MOVE_TO_PHYS_DESCRIPTOR = Descriptor(
    key="test.move.to.phys",
    mnemonic="test.move.to.phys",
    semantic_tag="test.move.to.phys",
    operands=(_phys_result(), _i32_operand("src")),
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_MOVE_TO_PRESSURE_ALIAS32_DESCRIPTOR = Descriptor(
    key="test.move.to.pressure.alias32",
    mnemonic="test.move.to.pressure.alias32",
    semantic_tag="test.move.to.pressure.alias32",
    operands=(_pressure_alias32_result(), _i32_operand("src")),
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_MOVE_FROM_PRESSURE_ALIAS32_X5_DESCRIPTOR = Descriptor(
    key="test.move.from.pressure.alias32.x5",
    mnemonic="test.move.from.pressure.alias32.x5",
    semantic_tag="test.move.from.pressure.alias32.x5",
    operands=(
        _i32_result(unit_count=5),
        _pressure_alias32_operand("src", unit_count=5),
    ),
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_COMPARE_SCHEDULE_STATE_DESCRIPTOR = Descriptor(
    key="test.compare.schedule_state",
    mnemonic="test.compare.schedule_state",
    semantic_tag="test.schedule_state.compare",
    operands=(
        replace(
            _schedule_state_result(),
            flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_WRITE),
        ),
        _i32_operand("lhs"),
        _i32_operand("rhs"),
    ),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_ADD_SCHEDULE_STATE_DESCRIPTOR = Descriptor(
    key="test.add.schedule_state",
    mnemonic="test.add.schedule_state",
    semantic_tag="test.schedule_state.add",
    operands=(
        _schedule_state_result(),
        _schedule_state_operand("lhs"),
        _schedule_state_operand("rhs"),
    ),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_STATE_ADD_SCHEDULE_STATE_DESCRIPTOR = Descriptor(
    key="test.state.add.schedule_state",
    mnemonic="test.state.add.schedule_state",
    semantic_tag="test.state.add.schedule_state",
    operands=(
        _schedule_state_result(),
        _schedule_state_operand("lhs"),
        _schedule_state_operand("rhs"),
        _schedule_state_write(),
        _schedule_state_read(),
    ),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_EXPLICIT_STATE_ADD_SCHEDULE_STATE_DESCRIPTOR = Descriptor(
    key="test.explicit.state.add.schedule_state",
    mnemonic="test.explicit.state.add.schedule_state",
    semantic_tag="test.explicit.state.add.schedule_state",
    operands=(
        _schedule_state_result(),
        _schedule_state_operand("lhs"),
        _schedule_state_operand_read("rhs"),
    ),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_CONVERGENT_EXPLICIT_STATE_READ_I32_DESCRIPTOR = Descriptor(
    key="test.convergent.explicit.state.read.i32",
    mnemonic="test.convergent.explicit.state.read.i32",
    semantic_tag="test.convergent.explicit.state.read.i32",
    operands=(
        _i32_result(),
        _i32_operand("value"),
        _schedule_state_operand_read("state"),
    ),
    effects=(_CONVERGENT_EFFECT,),
    asm_forms=_asm(results=("dst",), operands=("value", "state")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
)

TEST_LOW_STATE_SAMPLE_I32_DESCRIPTOR = Descriptor(
    key="test.state.sample.i32",
    mnemonic="test.state.sample.i32",
    semantic_tag="test.state.sample.i32",
    operands=(_i32_result(), _special_state_read()),
    asm_forms=_asm(results=("dst",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_STATE_READ_BOTH_I32_DESCRIPTOR = Descriptor(
    key="test.state.read.both.i32",
    mnemonic="test.state.read.both.i32",
    semantic_tag="test.state.read.both.i32",
    operands=(
        _i32_result(),
        _special_state_read("special"),
        _schedule_state_read("schedule"),
    ),
    asm_forms=_asm(results=("dst",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_STATE_ASSIGN_I32_DESCRIPTOR = Descriptor(
    key="test.state.assign.i32",
    mnemonic="test.state.assign.i32",
    semantic_tag="test.state.assign.i32",
    operands=(_i32_operand("value"), _special_state_write()),
    asm_forms=_asm(operands=("value",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.SIDE_EFFECTING, DescriptorFlag.STATE_ASSIGNMENT),
)

TEST_LOW_FIXED_STATE_ASSIGN_I32_DESCRIPTOR = Descriptor(
    key="test.fixed.state.assign.i32",
    mnemonic="test.fixed.state.assign.i32",
    semantic_tag="test.fixed.state.assign.i32",
    operands=(_i32_operand("value"), _recolor_state_write()),
    asm_forms=_asm(operands=("value",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.SIDE_EFFECTING, DescriptorFlag.STATE_ASSIGNMENT),
)

TEST_LOW_STATE_ASSIGN_FIXED_DESCRIPTOR = Descriptor(
    key="test.state.assign.fixed",
    mnemonic="test.state.assign.fixed",
    semantic_tag="test.state.assign.fixed",
    operands=(
        Operand(
            "dst", OperandRole.RESULT, _SPECIAL_ALT, flags=(OperandFlag.STATE_WRITE,)
        ),
        Operand(
            "src",
            OperandRole.OPERAND,
            _RECOLOR_STATE_ALT,
            flags=(OperandFlag.STATE_READ,),
        ),
    ),
    asm_forms=_asm(results=("dst",), operands=("src",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.STATE_ASSIGNMENT,),
)

TEST_LOW_STATE_ASSIGN_I32_IMMEDIATE_DESCRIPTOR = Descriptor(
    key="test.state.assign.i32.immediate",
    mnemonic="test.state.assign.i32.immediate",
    semantic_tag="test.state.assign.i32.immediate",
    operands=(_special_state_write(),),
    immediates=(_I32_VALUE_IMMEDIATE,),
    asm_forms=_asm(immediates=("i32_value",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.SIDE_EFFECTING, DescriptorFlag.STATE_ASSIGNMENT),
)

TEST_LOW_STATE_UPDATE_I32_DESCRIPTOR = Descriptor(
    key="test.state.update.i32",
    mnemonic="test.state.update.i32",
    semantic_tag="test.state.update.i32",
    operands=(
        _i32_result(),
        _i32_operand("value"),
        replace(
            _special_state_write(),
            flags=(
                OperandFlag.IMPLICIT,
                OperandFlag.STATE_WRITE,
                OperandFlag.COMMUTATIVE_STATE_UPDATE,
            ),
        ),
    ),
    asm_forms=_asm(results=("dst",), operands=("value",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(
        DescriptorFlag.DEAD_REMOVABLE,
        DescriptorFlag.IDEMPOTENT_STATE_UPDATE,
    ),
)

TEST_LOW_SCHEDULE_STATE_UPDATE_I32_DESCRIPTOR = replace(
    TEST_LOW_STATE_UPDATE_I32_DESCRIPTOR,
    key="test.schedule_state.update.i32",
    mnemonic="test.schedule_state.update.i32",
    semantic_tag="test.schedule_state.update.i32",
    operands=(
        _i32_result(),
        _i32_operand("value"),
        replace(
            _schedule_state_write(),
            flags=(
                OperandFlag.IMPLICIT,
                OperandFlag.STATE_WRITE,
                OperandFlag.COMMUTATIVE_STATE_UPDATE,
            ),
        ),
    ),
    flags=(),
)

TEST_LOW_STATE_UPDATE_READ_SCHEDULE_I32_DESCRIPTOR = replace(
    TEST_LOW_STATE_UPDATE_I32_DESCRIPTOR,
    key="test.state.update.read_schedule.i32",
    mnemonic="test.state.update.read_schedule.i32",
    semantic_tag="test.state.update.read_schedule.i32",
    operands=(
        *TEST_LOW_STATE_UPDATE_I32_DESCRIPTOR.operands,
        _schedule_state_read(),
    ),
)

TEST_LOW_STATE_ADD_I32_DESCRIPTOR = Descriptor(
    key="test.state.add.i32",
    mnemonic="test.state.add.i32",
    semantic_tag="test.state.add.i32",
    operands=(
        _i32_result(),
        _i32_operand("lhs"),
        _i32_operand("rhs"),
        _special_state_write(),
        _special_state_read(),
    ),
    asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
    operand_forms=(
        OperandForm(
            replacement_descriptor="test.state.add.i32.rhs_zero",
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

TEST_LOW_STATE_ADD_I32_RHS_ZERO_DESCRIPTOR = Descriptor(
    key="test.state.add.i32.rhs_zero",
    mnemonic="test.state.add.i32.rhs_zero",
    semantic_tag="test.state.add.i32",
    operands=(
        _i32_result(),
        _i32_operand("lhs"),
        _special_state_write(),
        _special_state_read(),
    ),
    asm_forms=_asm(results=("dst",), operands=("lhs",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_STATE_READ_I32_DESCRIPTOR = Descriptor(
    key="test.state.read.i32",
    mnemonic="test.state.read.i32",
    semantic_tag="test.state.read.i32",
    operands=(_i32_result(), _i32_operand("value"), _special_state_read()),
    asm_forms=_asm(results=("dst",), operands=("value",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_STATE_READ_PAIR_I32_DESCRIPTOR = Descriptor(
    key="test.state.read_pair.i32",
    mnemonic="test.state.read_pair.i32",
    semantic_tag="test.state.read_pair.i32",
    operands=(
        _i32_result(),
        _i32_operand("value"),
        _special_state_read("special_in"),
        _schedule_state_read("schedule_in"),
    ),
    asm_forms=_asm(results=("dst",), operands=("value",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_LOAD_V4I32_DESCRIPTOR = Descriptor(
    key="test.load.v4i32",
    mnemonic="test.load.v4i32",
    semantic_tag="memory.load.v128",
    operands=(
        Operand("dst", OperandRole.RESULT, _I32_ALT, unit_count=4),
        _ptr_resource("address"),
    ),
    asm_forms=_asm(results=("dst",), operands=("address",)),
    effects=(_LOAD_EFFECT,),
    schedule_class=_SCHEDULE_LOAD,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_COUNTER_LOAD_V4I32_DESCRIPTOR = Descriptor(
    key="test.counter_load.v4i32",
    mnemonic="test.counter_load.v4i32",
    semantic_tag="memory.counter_load.v128",
    operands=(
        Operand("dst", OperandRole.RESULT, _I32_ALT, unit_count=4),
        _ptr_resource("address"),
    ),
    asm_forms=_asm(results=("dst",), operands=("address",)),
    effects=(_COUNTER_LOAD_EFFECT,),
    schedule_class=_SCHEDULE_COUNTER_LOAD,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_LOAD_ORDERED_V4I32_DESCRIPTOR = Descriptor(
    key="test.load.ordered.v4i32",
    mnemonic="test.load.ordered.v4i32",
    semantic_tag="memory.load.ordered.v128",
    operands=(
        Operand("dst", OperandRole.RESULT, _I32_ALT, unit_count=4),
        _ptr_resource("address"),
    ),
    asm_forms=_asm(results=("dst",), operands=("address",)),
    effects=(_ORDERED_LOAD_EFFECT,),
    schedule_class=_SCHEDULE_LOAD,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_LOAD_V4F32_DESCRIPTOR = Descriptor(
    key="test.load.v4f32",
    mnemonic="test.load.v4f32",
    semantic_tag="memory.load.v128.f32",
    operands=(
        Operand("dst", OperandRole.RESULT, _F32_ALT, unit_count=4),
        _ptr_resource("address"),
    ),
    asm_forms=_asm(results=("dst",), operands=("address",)),
    effects=(_LOAD_EFFECT,),
    schedule_class=_SCHEDULE_LOAD,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_LOAD_INDEX_V4I32_DESCRIPTOR = Descriptor(
    key="test.load.index.v4i32",
    mnemonic="test.load.index.v4i32",
    semantic_tag="memory.load.index.v128",
    operands=(
        Operand("dst", OperandRole.RESULT, _I32_ALT, unit_count=4),
        _ptr_resource("address"),
        _i32_operand("index"),
    ),
    asm_forms=_asm(results=("dst",), operands=("address", "index")),
    effects=(_LOAD_EFFECT,),
    schedule_class=_SCHEDULE_LOAD,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_LOAD_INDEX_ORDERED_V4I32_DESCRIPTOR = Descriptor(
    key="test.load.index.ordered.v4i32",
    mnemonic="test.load.index.ordered.v4i32",
    semantic_tag="memory.load.index.ordered.v128",
    operands=(
        Operand("dst", OperandRole.RESULT, _I32_ALT, unit_count=4),
        _ptr_resource("address"),
        _i32_operand("index"),
    ),
    asm_forms=_asm(results=("dst",), operands=("address", "index")),
    effects=(_ORDERED_LOAD_EFFECT,),
    schedule_class=_SCHEDULE_LOAD,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_LOAD_INDEX_V4F32_DESCRIPTOR = Descriptor(
    key="test.load.index.v4f32",
    mnemonic="test.load.index.v4f32",
    semantic_tag="memory.load.index.v128.f32",
    operands=(
        Operand("dst", OperandRole.RESULT, _F32_ALT, unit_count=4),
        _ptr_resource("address"),
        _i32_operand("index"),
    ),
    asm_forms=_asm(results=("dst",), operands=("address", "index")),
    effects=(_LOAD_EFFECT,),
    schedule_class=_SCHEDULE_LOAD,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_STORE_V4I32_DESCRIPTOR = Descriptor(
    key="test.store.v4i32",
    mnemonic="test.store.v4i32",
    semantic_tag="memory.store.v128",
    operands=(
        _ptr_resource("address"),
        Operand("value", OperandRole.OPERAND, _I32_ALT, unit_count=4),
    ),
    asm_forms=_asm(operands=("address", "value")),
    effects=(_STORE_EFFECT,),
    schedule_class=_SCHEDULE_STORE,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_STORE_PHYS_DESCRIPTORS = tuple(
    Descriptor(
        key=f"test.store.phys.x{unit_count}",
        mnemonic=f"test.store.phys.x{unit_count}",
        semantic_tag=f"memory.store.i{32 * unit_count}",
        operands=(
            _ptr_resource("address"),
            *(_phys_operand(f"value{i}") for i in range(unit_count)),
        ),
        asm_forms=_asm(operands=("address", *(f"value{i}" for i in range(unit_count)))),
        effects=(replace(_STORE_EFFECT, width_bits=32 * unit_count),),
        schedule_class=_SCHEDULE_STORE,
        flags=(DescriptorFlag.SIDE_EFFECTING,),
    )
    for unit_count in (1, 2)
)

TEST_LOW_STORE_V2PHYS_DESCRIPTOR = replace(
    TEST_LOW_STORE_PHYS_DESCRIPTORS[1],
    key="test.store.v2phys",
    mnemonic="test.store.v2phys",
    operands=(
        _ptr_resource("address"),
        replace(_phys_operand("value"), unit_count=2),
    ),
    asm_forms=_asm(operands=("address", "value")),
)

# Scoped reads and writes exercise storage disjointness independently of a
# physical target's address width, instruction spelling, or register classes.
TEST_LOW_SCOPED_MEMORY_V4I32_DESCRIPTORS = tuple(
    replace(
        descriptor,
        key=f"test.{operation}.{name}.v4i32",
        mnemonic=f"test.{operation}.{name}.v4i32",
        semantic_tag=f"memory.{operation}.{name}.v128",
        effects=(replace(effect, memory_space=space),),
    )
    for operation, descriptor, effect in (
        ("load", TEST_LOW_LOAD_V4I32_DESCRIPTOR, _LOAD_EFFECT),
        ("store", TEST_LOW_STORE_V4I32_DESCRIPTOR, _STORE_EFFECT),
    )
    for name, space in (
        ("global", MemorySpace.GLOBAL),
        ("workgroup", MemorySpace.WORKGROUP),
        ("private", MemorySpace.STACK),
    )
)

# Private-memory traffic shares the ordinary effect and state contracts.
TEST_LOW_PRIVATE_TRAFFIC_DESCRIPTORS = tuple(
    Descriptor(
        key=f"test.private.{operation}.{suffix}",
        mnemonic=f"test.private.{operation}.{suffix}",
        semantic_tag=f"memory.private.{operation}.{suffix}",
        operands=(
            (
                Operand("value", OperandRole.RESULT, _I32_ALT, unit_count=units),
                _ptr_resource("address"),
                _special_state_read(),
            )
            if operation == "load"
            else (
                _ptr_resource("address"),
                Operand("value", OperandRole.OPERAND, _I32_ALT, unit_count=units),
                _special_state_read(),
            )
        ),
        asm_forms=(
            _asm(results=("value",), operands=("address",))
            if operation == "load"
            else _asm(operands=("address", "value"))
        ),
        effects=(
            replace(
                _LOAD_EFFECT if operation == "load" else _STORE_EFFECT,
                memory_space=MemorySpace.STACK,
            ),
        ),
        schedule_class=_SCHEDULE_LOAD if operation == "load" else _SCHEDULE_STORE,
        flags=(DescriptorFlag.SIDE_EFFECTING,),
    )
    for operation in ("load", "store")
    for suffix, units in (("i32", 1), ("v2i32", 2))
)

TEST_LOW_CONST_PTR_DESCRIPTOR = replace(
    TEST_LOW_CONST_I32_DESCRIPTOR,
    key="test.const.ptr",
    mnemonic="test.const.ptr",
    semantic_tag="test.const.ptr",
    operands=(Operand("dst", OperandRole.RESULT, _PTR_ALT),),
)

TEST_LOW_LEASED_CONSUME_I32_DESCRIPTOR = Descriptor(
    key="test.leased.consume.i32",
    mnemonic="test.leased.consume.i32",
    semantic_tag="test.storage_lease.consume.i32",
    operands=(_i32_operand("value"),),
    asm_forms=_asm(operands=("value",)),
    schedule_class=_SCHEDULE_STORE,
    storage_leases=(
        StorageLease(
            kind=StorageLeaseKind.SOURCE_READ,
            attachment=StorageLeaseAttachment.OPERAND,
            attachment_index=0,
            unit_offset=0,
            unit_count=1,
            release_scope=StorageLeaseReleaseScope.PROGRESS_CLASS,
            release_class_id=1,
            release_class_name="test.async",
            release_action_id=1,
            release_action_name="test.wait",
            release_reason_id=1,
            release_reason_name="test.source_reuse",
            flags=(
                StorageLeaseFlag.STARTS_AT_ISSUE,
                StorageLeaseFlag.MAY_CARRY_ACROSS_BOUNDARY,
            ),
        ),
    ),
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

# One aliased physical register makes asynchronous producer lifetimes and
# whole-bank clobbers observable without any hardware target dependency.
TEST_LOW_LEASED_LOAD_DESCRIPTORS = tuple(
    replace(
        TEST_LOW_LOAD_V4I32_DESCRIPTOR,
        key=f"test.leased.load.i{width}",
        mnemonic=f"test.leased.load.i{width}",
        semantic_tag=f"memory.leased_load.i{width}",
        operands=(
            Operand(
                "dst", OperandRole.RESULT, (RegClassAlt(register_class),), unit_count=1
            ),
            _ptr_resource("address"),
        ),
        storage_leases=(
            replace(
                TEST_LOW_LEASED_CONSUME_I32_DESCRIPTOR.storage_leases[0],
                kind=StorageLeaseKind.RESULT_WRITE,
                attachment=StorageLeaseAttachment.RESULT,
                unit_count=1,
                flags=(
                    StorageLeaseFlag.STARTS_AT_ISSUE,
                    StorageLeaseFlag.RELEASE_BEFORE_BOUNDARY,
                    StorageLeaseFlag.RELEASE_FOR_PRESSURE,
                ),
            ),
        ),
    )
    for width, register_class in (
        (32, _REG_ALIAS32),
        (64, _REG_ALIAS64),
    )
)

TEST_LOW_PRESSURE_CLOBBER_DESCRIPTOR = Descriptor(
    key="test.pressure.clobber",
    mnemonic="test.pressure.clobber",
    semantic_tag="test.pressure.clobber",
    operands=(
        Operand(
            "state",
            OperandRole.IMPLICIT,
            (RegClassAlt(_REG_ALIAS_STATE),),
            unit_count=1,
            flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_WRITE),
        ),
    ),
    asm_forms=_asm(),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_SCHEDULE_ALTERNATIVE_STORE_B_V4I32_DESCRIPTOR = Descriptor(
    key="test.schedule.alternative.store.b.v4i32",
    mnemonic="test.schedule.alternative.store.b.v4i32",
    semantic_tag="memory.schedule_alternative.store.v128",
    operands=(
        _ptr_resource("address"),
        Operand("value", OperandRole.OPERAND, _I32_ALT, unit_count=4),
    ),
    asm_forms=_asm(operands=("address", "value")),
    effects=(_STORE_EFFECT,),
    schedule_class=_SCHEDULE_STORE,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_SCHEDULE_ALTERNATIVE_STORE_A_V4I32_DESCRIPTOR = Descriptor(
    key="test.schedule.alternative.store.a.v4i32",
    mnemonic="test.schedule.alternative.store.a.v4i32",
    semantic_tag="memory.schedule_alternative.store.v128",
    operands=(
        _ptr_resource("address"),
        Operand("value", OperandRole.OPERAND, _I32_ALT, unit_count=4),
    ),
    asm_forms=_asm(operands=("address", "value")),
    effects=(_STORE_EFFECT,),
    schedule_class=_SCHEDULE_STORE,
    schedule_alternatives=(TEST_LOW_SCHEDULE_ALTERNATIVE_STORE_B_V4I32_DESCRIPTOR.key,),
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_STORE_V4F32_DESCRIPTOR = Descriptor(
    key="test.store.v4f32",
    mnemonic="test.store.v4f32",
    semantic_tag="memory.store.v128.f32",
    operands=(
        _ptr_resource("address"),
        Operand("value", OperandRole.OPERAND, _F32_ALT, unit_count=4),
    ),
    asm_forms=_asm(operands=("address", "value")),
    effects=(_STORE_EFFECT,),
    schedule_class=_SCHEDULE_STORE,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_STORE_INDEX_V4I32_DESCRIPTOR = Descriptor(
    key="test.store.index.v4i32",
    mnemonic="test.store.index.v4i32",
    semantic_tag="memory.store.index.v128",
    operands=(
        _ptr_resource("address"),
        _i32_operand("index"),
        Operand("value", OperandRole.OPERAND, _I32_ALT, unit_count=4),
    ),
    asm_forms=_asm(operands=("address", "index", "value")),
    effects=(_STORE_EFFECT,),
    schedule_class=_SCHEDULE_STORE,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_STORE_INDEX_V4F32_DESCRIPTOR = Descriptor(
    key="test.store.index.v4f32",
    mnemonic="test.store.index.v4f32",
    semantic_tag="memory.store.index.v128.f32",
    operands=(
        _ptr_resource("address"),
        _i32_operand("index"),
        Operand("value", OperandRole.OPERAND, _F32_ALT, unit_count=4),
    ),
    asm_forms=_asm(operands=("address", "index", "value")),
    effects=(_STORE_EFFECT,),
    schedule_class=_SCHEDULE_STORE,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_CALL_I32_DESCRIPTOR = Descriptor(
    key="test.call.i32",
    mnemonic="test.call.i32",
    semantic_tag="call.import.i32",
    operands=(_i32_result(), _i32_operand("arg0")),
    immediates=(_CALLEE_IMMEDIATE,),
    asm_forms=_asm(
        results=("dst",),
        operands=("arg0",),
        immediates=(AsmImmediate("callee_ordinal", name="callee"),),
    ),
    effects=(_CALL_EFFECT,),
    schedule_class=_SCHEDULE_CALL,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_BARRIER_DESCRIPTOR = Descriptor(
    key="test.barrier",
    mnemonic="test.barrier",
    semantic_tag="control.barrier",
    operands=(),
    asm_forms=_asm(),
    effects=(_BARRIER_EFFECT,),
    schedule_class=_SCHEDULE_CONTROL,
    flags=(DescriptorFlag.SIDE_EFFECTING, DescriptorFlag.BARRIER),
)

TEST_LOW_MEMORY_BARRIER_DESCRIPTOR = Descriptor(
    key="test.memory.barrier",
    mnemonic="test.memory.barrier",
    semantic_tag="memory.barrier",
    operands=(),
    asm_forms=_asm(),
    effects=(_BARRIER_EFFECT,),
    schedule_class=_SCHEDULE_CONTROL,
    flags=(DescriptorFlag.SIDE_EFFECTING,),
)

TEST_LOW_BR_DESCRIPTOR = Descriptor(
    key="test.br",
    mnemonic="test.br",
    semantic_tag="control.branch",
    operands=(),
    immediates=(_TARGET_BLOCK_IMMEDIATE,),
    asm_forms=_asm(immediates=("target_block",)),
    effects=(_CONTROL_EFFECT,),
    schedule_class=_SCHEDULE_CONTROL,
    flags=(DescriptorFlag.SIDE_EFFECTING, DescriptorFlag.TERMINATOR),
)

TEST_LOW_COND_BR_I32_DESCRIPTOR = Descriptor(
    key="test.cond_br.i32",
    mnemonic="test.cond_br.i32",
    semantic_tag="control.cond_branch.i32",
    operands=(_i32_predicate("cond"),),
    immediates=(_TRUE_BLOCK_IMMEDIATE, _FALSE_BLOCK_IMMEDIATE),
    asm_forms=_asm(operands=("cond",), immediates=("true_block", "false_block")),
    effects=(_CONTROL_EFFECT,),
    schedule_class=_SCHEDULE_CONTROL,
    flags=(DescriptorFlag.SIDE_EFFECTING, DescriptorFlag.TERMINATOR),
)

TEST_LOW_NATIVE_COND_BR_I32_DESCRIPTOR = Descriptor(
    key="test.native.cond_br.i32",
    mnemonic="test.native.cond_br.i32",
    semantic_tag="control.native_cond_branch.i32",
    operands=(_i32_operand("lhs"), _i32_operand("rhs")),
    op_kind=DescriptorOpKind.COND_BR,
    immediates=(_INTEGER_PREDICATE_IMMEDIATE,),
    asm_surface=DescriptorAsmSurface.STRUCTURAL,
    asm_surface_reason="CFG successors use the canonical low.op.cond_br syntax.",
    effects=(_CONTROL_EFFECT,),
    schedule_class=_SCHEDULE_CONTROL,
    feature_mask_words=(1,),
    flags=(DescriptorFlag.SIDE_EFFECTING, DescriptorFlag.TERMINATOR),
    instruction_classes=(InstructionClass.BRANCH,),
)

TEST_LOW_RETURN_I32_DESCRIPTOR = Descriptor(
    key="test.return.i32",
    mnemonic="test.return.i32",
    semantic_tag="control.return.i32",
    operands=(_i32_operand("value"),),
    asm_forms=_asm(operands=("value",)),
    effects=(_CONTROL_EFFECT,),
    schedule_class=_SCHEDULE_CONTROL,
    flags=(DescriptorFlag.SIDE_EFFECTING, DescriptorFlag.TERMINATOR),
)

TEST_LOW_RETURN_VOID_DESCRIPTOR = Descriptor(
    key="test.return.void",
    mnemonic="test.return.void",
    semantic_tag="control.return.void",
    operands=(),
    asm_forms=_asm(),
    effects=(_CONTROL_EFFECT,),
    schedule_class=_SCHEDULE_CONTROL,
    flags=(DescriptorFlag.SIDE_EFFECTING, DescriptorFlag.TERMINATOR),
)

TEST_LOW_ALT_CONST_I32_DESCRIPTOR = Descriptor(
    key="test.alt.const.i32",
    mnemonic="test.alt.const.i32",
    semantic_tag="test.alt.integer.const.i32",
    operands=(_i32_result(),),
    op_kind=DescriptorOpKind.CONST,
    immediates=(_I32_VALUE_IMMEDIATE,),
    asm_forms=_asm(results=("dst",), immediates=("i32_value",)),
    schedule_class=_SCHEDULE_CONST,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
    instruction_classes=(InstructionClass.OTHER,),
)

TEST_LOW_ALT_NEG_I32_DESCRIPTOR = Descriptor(
    key="test.alt.neg.i32",
    mnemonic="test.alt.neg.i32",
    semantic_tag="test.alt.integer.neg.i32",
    operands=(_i32_result(), _i32_operand("value")),
    asm_forms=_asm(results=("dst",), operands=("value",)),
    schedule_class=_SCHEDULE_SCALAR_ALU,
    flags=(DescriptorFlag.DEAD_REMOVABLE,),
)

TEST_LOW_CORE_DESCRIPTOR_SET = DescriptorSet(
    key="test.low.core",
    inline_schedule_model_key="test.low.core",
    target_key="test.low",
    feature_key="test.low.v1",
    c_header_path=Path("loom/src/loom/target/test/descriptors.h"),
    c_source_path=Path("loom/src/loom/target/test/descriptors.c"),
    header_guard="LOOM_TARGET_TEST_DESCRIPTORS_H_",
    public_header="loom/target/test/descriptors.h",
    function_name="loom_test_low_core_descriptor_set",
    c_table_prefix="TestLowCore",
    c_enum_prefix="TEST_LOW_CORE",
    generator_version=1,
    supports_native_scheduling=True,
    requires_function_data_layout=True,
    supported_target_contract_keys=("test.low.alt",),
    reg_classes=(
        RegClass(
            _REG_I32,
            32,
            SpillSlotSpace.PRIVATE,
            class_id=0,
            flags=(RegClassFlag.VIRTUAL_ONLY,),
            full_register_part_mask=0x3,
        ),
        *(
            RegClass(
                name,
                width,
                SpillSlotSpace.PRIVATE,
                class_id=class_id,
                flags=(RegClassFlag.VIRTUAL_ONLY,),
            )
            for class_id, name, width in (
                (1, _REG_I8, 8),
                (2, _REG_F32, 32),
                (3, _REG_I64, 64),
                (4, _REG_PTR, 64),
            )
        ),
        RegClass(
            _REG_REF,
            128,
            SpillSlotSpace.PRIVATE,
            class_id=5,
            flags=(RegClassFlag.VIRTUAL_ONLY, RegClassFlag.REFERENCE),
        ),
        RegClass(
            _REG_PHYS,
            512,
            SpillSlotSpace.STACK,
            class_id=6,
            flags=(RegClassFlag.PHYSICAL,),
            allocatable_count=32,
            fixed_location_base=32,
            fixed_location_count=8,
        ),
        RegClass(
            _REG_SPECIAL,
            32,
            SpillSlotSpace.PRIVATE,
            class_id=7,
            flags=(RegClassFlag.PHYSICAL, RegClassFlag.UNSPILLABLE),
            allocatable_count=1,
        ),
        RegClass(
            _REG_ALIAS32,
            32,
            SpillSlotSpace.STACK,
            class_id=8,
            flags=(RegClassFlag.PHYSICAL,),
            allocatable_count=1,
            alias_set_id=1,
        ),
        RegClass(
            _REG_ALIAS64,
            64,
            SpillSlotSpace.STACK,
            class_id=9,
            flags=(RegClassFlag.PHYSICAL,),
            allocatable_count=1,
            alias_set_id=1,
        ),
        RegClass(
            _REG_ALIAS_STATE,
            32,
            SpillSlotSpace.STACK,
            class_id=10,
            flags=(RegClassFlag.PHYSICAL, RegClassFlag.UNSPILLABLE),
            allocatable_count=1,
            alias_set_id=1,
        ),
        RegClass(
            _REG_PRESSURE_ALIAS32,
            32,
            SpillSlotSpace.STACK,
            class_id=11,
            flags=(RegClassFlag.PHYSICAL,),
            allocatable_count=8,
            alias_set_id=2,
        ),
        RegClass(
            _REG_PRESSURE_ALIAS64,
            64,
            SpillSlotSpace.STACK,
            class_id=12,
            flags=(RegClassFlag.PHYSICAL,),
            allocatable_count=8,
            alias_set_id=2,
        ),
        RegClass(
            _REG_SCHEDULE_STATE,
            32,
            SpillSlotSpace.PRIVATE,
            class_id=13,
            flags=(RegClassFlag.VIRTUAL_ONLY,),
        ),
        RegClass(
            _REG_EXPLICIT32,
            32,
            SpillSlotSpace.PRIVATE,
            class_id=14,
            flags=(
                RegClassFlag.PHYSICAL,
                RegClassFlag.UNSPILLABLE,
                RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
            ),
            physical_registers=(
                "test.r0",
                "test.r1",
                "test.r2",
                "test.r3",
            ),
        ),
        RegClass(
            _REG_RECOLOR32,
            32,
            SpillSlotSpace.PRIVATE,
            class_id=15,
            flags=(
                RegClassFlag.PHYSICAL,
                RegClassFlag.UNSPILLABLE,
                RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
            ),
            physical_registers=("test.recolor1", "test.recolor0"),
        ),
        RegClass(
            _REG_RECOLOR_STATE,
            32,
            SpillSlotSpace.PRIVATE,
            class_id=16,
            flags=(
                RegClassFlag.PHYSICAL,
                RegClassFlag.UNSPILLABLE,
                RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
            ),
            physical_registers=("test.recolor0",),
        ),
        RegClass(
            _REG_SPILLABLE_EXPLICIT32,
            32,
            SpillSlotSpace.STACK,
            class_id=17,
            flags=(
                RegClassFlag.PHYSICAL,
                RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
            ),
            physical_registers=(
                "test.r0",
                "test.r1",
                "test.r2",
                "test.r3",
            ),
        ),
        RegClass(
            _REG_FIXED_R0,
            32,
            SpillSlotSpace.PRIVATE,
            class_id=18,
            flags=(
                RegClassFlag.PHYSICAL,
                RegClassFlag.UNSPILLABLE,
                RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
            ),
            physical_registers=("test.r0",),
        ),
        RegClass(
            _REG_PACKED_NARROW,
            32,
            SpillSlotSpace.PRIVATE,
            class_id=19,
            flags=(
                RegClassFlag.PHYSICAL,
                RegClassFlag.UNSPILLABLE,
                RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
            ),
            physical_registers=("test.r0", "test.r1"),
        ),
        RegClass(
            _REG_PACKED_WIDE,
            32,
            SpillSlotSpace.PRIVATE,
            class_id=20,
            flags=(
                RegClassFlag.PHYSICAL,
                RegClassFlag.UNSPILLABLE,
                RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
            ),
            physical_registers=(
                "test.r0",
                "test.r2",
                "test.r1",
                "test.r3",
            ),
        ),
        RegClass(
            _REG_COINDEXED_PARTNER,
            32,
            SpillSlotSpace.PRIVATE,
            class_id=21,
            flags=(
                RegClassFlag.PHYSICAL,
                RegClassFlag.UNSPILLABLE,
                RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
            ),
            physical_registers=("test.r2", "test.r3"),
        ),
        *(
            RegClass(
                name,
                32,
                SpillSlotSpace.STACK,
                class_id=class_id,
                flags=(RegClassFlag.PHYSICAL, RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS),
                physical_registers=registers,
            )
            for class_id, name, registers in (
                (22, _REG_SPILLABLE_PRIMARY, ("test.r0", "test.r1")),
                (23, _REG_SPILLABLE_PARTNER, ("test.r2", "test.r3")),
            )
        ),
        RegClass(
            _REG_ATOMIC_NARROW,
            32,
            SpillSlotSpace.PRIVATE,
            class_id=24,
            flags=(
                RegClassFlag.PHYSICAL,
                RegClassFlag.UNSPILLABLE,
                RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
            ),
            physical_registers=("test.l0",),
        ),
        RegClass(
            _REG_ALIAS_NARROW,
            32,
            SpillSlotSpace.PRIVATE,
            class_id=25,
            flags=(
                RegClassFlag.PHYSICAL,
                RegClassFlag.UNSPILLABLE,
                RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
            ),
            physical_registers=("test.a0", "test.a1"),
        ),
        RegClass(
            _REG_FIXED_R2,
            32,
            SpillSlotSpace.PRIVATE,
            class_id=26,
            flags=(
                RegClassFlag.PHYSICAL,
                RegClassFlag.UNSPILLABLE,
                RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
                RegClassFlag.CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES,
            ),
            physical_registers=("test.r2",),
        ),
        RegClass(
            _REG_EXPLICIT_RANGE32,
            32,
            SpillSlotSpace.STACK,
            class_id=27,
            flags=(
                RegClassFlag.PHYSICAL,
                RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
                RegClassFlag.CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES,
            ),
            physical_registers=(
                "test.r1",
                "test.r0",
                "test.r3",
                "test.r2",
            ),
        ),
        RegClass(
            "test.fixed.pair",
            32,
            SpillSlotSpace.PRIVATE,
            class_id=28,
            flags=(
                RegClassFlag.PHYSICAL,
                RegClassFlag.UNSPILLABLE,
                RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
                RegClassFlag.CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES,
            ),
            physical_registers=("test.r1", "test.r0"),
        ),
        RegClass(
            _REG_SPILLABLE_FIXED_R0,
            32,
            SpillSlotSpace.STACK,
            class_id=29,
            flags=(
                RegClassFlag.PHYSICAL,
                RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
            ),
            physical_registers=("test.r0",),
        ),
        *TEST_REGISTER_TRANSPORT_CLASSES,
    ),
    physical_registers=(
        PhysicalRegister("test.r0", (1,)),
        PhysicalRegister("test.r1", (0,)),
        PhysicalRegister("test.r2", (3,)),
        PhysicalRegister("test.r3", (2,)),
        PhysicalRegister("test.l0", (1, 3)),
        PhysicalRegister("test.l1", (0, 2)),
        PhysicalRegister("test.q0", (0, 1, 2, 3)),
        PhysicalRegister("test.a0", (1,)),
        PhysicalRegister("test.a1", (0,)),
        PhysicalRegister("test.recolor0", (4,)),
        PhysicalRegister("test.recolor1", (5,)),
    ),
    physical_register_views=(
        PhysicalRegisterView("test.l0", _REG_EXPLICIT32, ("test.r0", "test.r2")),
        PhysicalRegisterView("test.l1", _REG_EXPLICIT32, ("test.r1", "test.r3")),
        PhysicalRegisterView("test.l0", _REG_PACKED_WIDE, ("test.r0", "test.r2")),
        PhysicalRegisterView("test.l1", _REG_PACKED_WIDE, ("test.r1", "test.r3")),
    ),
    register_packing_resources=(
        RegisterPackingResource(
            name="test.pair_slots",
            capacity_register_class=_REG_PACKED_NARROW,
            members=(
                RegisterPackingResourceMember(_REG_PACKED_NARROW),
                RegisterPackingResourceMember(
                    _REG_PACKED_WIDE,
                    register_unit_count=2,
                ),
            ),
        ),
    ),
    register_parts=(
        RegisterPart(_REG_PART_I32_LOW16, _REG_I32, 0x1),
        RegisterPart(_REG_PART_I32_HIGH16, _REG_I32, 0x2),
    ),
    timing_events=(
        TimingEvent(_EVENT_FAST_WRITE),
        TimingEvent(_EVENT_SLOW_WRITE),
        TimingEvent(_EVENT_EARLY_READ),
        TimingEvent(_EVENT_LATE_READ),
        TimingEvent(_EVENT_MEMORY_READ),
        TimingEvent(_EVENT_MEMORY_WRITE),
        TimingEvent(_EVENT_STATE_READ),
        TimingEvent(_EVENT_STATE_WRITE),
    ),
    event_separations=(
        EventSeparation(
            _EVENT_FAST_WRITE,
            _EVENT_EARLY_READ,
            minimum_issue_separation_cycles=0,
            model_quality=ModelQuality.EXACT,
        ),
        EventSeparation(
            _EVENT_SLOW_WRITE,
            _EVENT_EARLY_READ,
            minimum_issue_separation_cycles=3,
            model_quality=ModelQuality.CALIBRATED,
        ),
        EventSeparation(
            _EVENT_FAST_WRITE,
            _EVENT_LATE_READ,
            minimum_issue_separation_cycles=-2,
            model_quality=ModelQuality.EXACT,
        ),
        EventSeparation(
            _EVENT_LATE_READ,
            _EVENT_FAST_WRITE,
            minimum_issue_separation_cycles=3,
            model_quality=ModelQuality.EXACT,
        ),
        EventSeparation(
            _EVENT_MEMORY_READ,
            _EVENT_MEMORY_WRITE,
            minimum_issue_separation_cycles=0,
            model_quality=ModelQuality.EXACT,
        ),
        EventSeparation(
            _EVENT_MEMORY_WRITE,
            _EVENT_MEMORY_READ,
            minimum_issue_separation_cycles=2,
            model_quality=ModelQuality.EXACT,
        ),
        EventSeparation(
            _EVENT_MEMORY_WRITE,
            _EVENT_MEMORY_WRITE,
            minimum_issue_separation_cycles=1,
            model_quality=ModelQuality.EXACT,
        ),
        EventSeparation(
            _EVENT_STATE_READ,
            _EVENT_STATE_READ,
            minimum_issue_separation_cycles=0,
            model_quality=ModelQuality.EXACT,
        ),
        EventSeparation(
            _EVENT_STATE_READ,
            _EVENT_STATE_WRITE,
            minimum_issue_separation_cycles=0,
            model_quality=ModelQuality.EXACT,
        ),
        EventSeparation(
            _EVENT_STATE_WRITE,
            _EVENT_STATE_READ,
            minimum_issue_separation_cycles=3,
            model_quality=ModelQuality.EXACT,
        ),
        EventSeparation(
            _EVENT_STATE_WRITE,
            _EVENT_STATE_WRITE,
            minimum_issue_separation_cycles=1,
            model_quality=ModelQuality.EXACT,
        ),
    ),
    resources=(
        Resource(_RESOURCE_SCALAR, capacity_per_cycle=1, kind=ResourceKind.SCALAR_ALU),
        Resource(_RESOURCE_VECTOR, capacity_per_cycle=1, kind=ResourceKind.VECTOR_ALU),
        Resource(_RESOURCE_ADDRESS, capacity_per_cycle=1, kind=ResourceKind.ADDRESS),
        Resource(_RESOURCE_LOAD, capacity_per_cycle=1, kind=ResourceKind.LOAD),
        Resource(_RESOURCE_STORE, capacity_per_cycle=1, kind=ResourceKind.STORE),
        Resource(_RESOURCE_CALL, capacity_per_cycle=1, kind=ResourceKind.CONTROL),
        Resource(_RESOURCE_CONTROL, capacity_per_cycle=1, kind=ResourceKind.CONTROL),
        Resource(
            _RESOURCE_SHARED_A,
            capacity_per_cycle=2,
            kind=ResourceKind.SCALAR_ALU,
            contention_group_id=1,
        ),
        Resource(
            _RESOURCE_SHARED_B,
            capacity_per_cycle=2,
            kind=ResourceKind.SCALAR_ALU,
            contention_group_id=1,
        ),
    ),
    schedule_classes=(
        ScheduleClass(
            _SCHEDULE_CONST,
            latency_kind=LatencyKind.EXACT,
            minimum_issue_separation_cycles=0,
            model_quality=ModelQuality.EXACT,
        ),
        ScheduleClass(
            _SCHEDULE_SCALAR_ALU,
            latency_kind=LatencyKind.EXACT,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_SCALAR, cycles=1, units=1),),
            model_quality=ModelQuality.EXACT,
        ),
        ScheduleClass(
            _SCHEDULE_VECTOR_ALU,
            latency_kind=LatencyKind.ESTIMATE,
            latency_cycles=2,
            minimum_issue_separation_cycles=2,
            issue_uses=(IssueUse(_RESOURCE_VECTOR, cycles=1, units=1),),
            model_quality=ModelQuality.ESTIMATED,
        ),
        ScheduleClass(
            _SCHEDULE_LOAD,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=4,
            minimum_issue_separation_cycles=4,
            issue_uses=(
                IssueUse(_RESOURCE_ADDRESS, cycles=1, units=1, stage=0),
                IssueUse(_RESOURCE_LOAD, cycles=1, units=1, stage=1),
            ),
            hazards=(
                Hazard(
                    HazardKind.MIN_DISTANCE,
                    resource=_RESOURCE_LOAD,
                    producer_stage=1,
                    consumer_stage=1,
                    distance=2,
                ),
            ),
            flags=(ScheduleClassFlag.MAY_LOAD,),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_COUNTER_LOAD,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=4,
            schedule_distance_cycles=1,
            minimum_issue_separation_cycles=1,
            issue_uses=(
                IssueUse(_RESOURCE_ADDRESS, cycles=1, units=1, stage=0),
                IssueUse(_RESOURCE_LOAD, cycles=1, units=1, stage=1),
            ),
            hazards=(
                Hazard(
                    HazardKind.WAIT_COUNTER,
                    counter_id=0,
                    distance=1,
                ),
            ),
            flags=(ScheduleClassFlag.MAY_LOAD,),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_STORE,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=2,
            minimum_issue_separation_cycles=2,
            issue_uses=(
                IssueUse(_RESOURCE_ADDRESS, cycles=1, units=1, stage=0),
                IssueUse(_RESOURCE_STORE, cycles=1, units=1, stage=1),
            ),
            flags=(ScheduleClassFlag.MAY_STORE,),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_CALL,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=8,
            minimum_issue_separation_cycles=8,
            issue_uses=(IssueUse(_RESOURCE_CALL, cycles=1, units=1),),
            flags=(ScheduleClassFlag.MAY_CALL,),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_CONTROL,
            latency_kind=LatencyKind.EXACT,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_CONTROL, cycles=1, units=1),),
            flags=(ScheduleClassFlag.CONTROL,),
            model_quality=ModelQuality.EXACT,
        ),
        ScheduleClass(
            _SCHEDULE_EVENT_FAST,
            latency_kind=LatencyKind.EXACT,
            latency_cycles=9,
            minimum_issue_separation_cycles=7,
            issue_uses=(IssueUse(_RESOURCE_SHARED_A, cycles=2, units=1),),
            model_quality=ModelQuality.EXACT,
        ),
        ScheduleClass(
            _SCHEDULE_EVENT_SLOW,
            latency_kind=LatencyKind.EXACT,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_SHARED_A, cycles=1, units=1, stage=1),),
            model_quality=ModelQuality.EXACT,
        ),
        ScheduleClass(
            _SCHEDULE_EVENT_CONSUMER,
            latency_kind=LatencyKind.EXACT,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_SHARED_B, cycles=1, units=1),),
            model_quality=ModelQuality.EXACT,
        ),
        ScheduleClass(
            _SCHEDULE_RESOURCE_REQUIRED,
            latency_kind=LatencyKind.EXACT,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_SHARED_B, cycles=1, units=1),),
            model_quality=ModelQuality.EXACT,
        ),
        ScheduleClass(
            _SCHEDULE_RESOURCE_RESERVED,
            latency_kind=LatencyKind.EXACT,
            latency_cycles=1,
            issue_uses=(
                IssueUse(
                    _RESOURCE_SHARED_A,
                    cycles=1,
                    units=1,
                    kind=IssueUseKind.RESERVED,
                ),
            ),
            model_quality=ModelQuality.EXACT,
        ),
        ScheduleClass(
            _SCHEDULE_RESOURCE_SERIAL,
            latency_kind=LatencyKind.EXACT,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_SCALAR, cycles=4, units=1),),
            model_quality=ModelQuality.EXACT,
        ),
        ScheduleClass(
            _SCHEDULE_ALTERNATIVE_B,
            latency_kind=LatencyKind.EXACT,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_SHARED_A, cycles=1, units=1),),
            model_quality=ModelQuality.EXACT,
        ),
    ),
    enum_domains=(
        EnumDomain(
            _INTEGER_PREDICATE_ENUM,
            tuple(
                EnumValue(predicate, ordinal)
                for ordinal, predicate in enumerate(_INTEGER_PREDICATE_VALUES)
            ),
        ),
    ),
    descriptors=(
        TEST_LOW_CONST_I32_DESCRIPTOR,
        TEST_LOW_REQUIREMENTS_RODATA_OP_I32_DESCRIPTOR,
        TEST_LOW_REQUIREMENTS_RODATA_CONST_I32_DESCRIPTOR,
        TEST_LOW_CONST_ZERO_I32_DESCRIPTOR,
        TEST_LOW_CONST_PACKED_NARROW_DESCRIPTOR,
        TEST_LOW_CONST_EXPLICIT32_DESCRIPTOR,
        TEST_LOW_RECOLOR_CREATE_DESCRIPTOR,
        TEST_LOW_RECOLOR_CONSUME_DESCRIPTOR,
        TEST_LOW_REMATERIALIZE_I32_DESCRIPTOR,
        TEST_LOW_REMATERIALIZE_SPILLABLE_EXPLICIT32_DESCRIPTOR,
        *TEST_REGISTER_TRANSPORT_DESCRIPTORS,
        TEST_LOW_REMATERIALIZE_EXPLICIT32_DESCRIPTOR,
        TEST_LOW_REMATERIALIZE_TIED_EXPLICIT32_DESCRIPTOR,
        TEST_LOW_STREAM_STEP_I32_DESCRIPTOR,
        TEST_LOW_REMATERIALIZE_PAIR_EXPLICIT32_DESCRIPTOR,
        TEST_LOW_ADD_I32_DESCRIPTOR,
        TEST_LOW_INCREMENT_I32_DESCRIPTOR,
        TEST_LOW_COMMUTATIVE_ADD_I32_DESCRIPTOR,
        TEST_LOW_COMMUTATIVE_ADD_INLINE_I32_DESCRIPTOR,
        TEST_LOW_ADD_LOW4_I32_DESCRIPTOR,
        TEST_LOW_TOTAL_ADD_I32_DESCRIPTOR,
        TEST_LOW_MASKED_ADD_I32_DESCRIPTOR,
        TEST_LOW_MASK_NARROW_I32_DESCRIPTOR,
        TEST_LOW_MASK_SAMPLE_I32_DESCRIPTOR,
        TEST_LOW_ADD_I32_PHYS_RHS_DESCRIPTOR,
        TEST_LOW_CONVERGENT_I32_DESCRIPTOR,
        TEST_LOW_IOTA_PAIR_I32_DESCRIPTOR,
        TEST_LOW_MUL_I32_DESCRIPTOR,
        TEST_LOW_ADD_MUL_I32_DESCRIPTOR,
        TEST_LOW_MUL_ADD_I32_DESCRIPTOR,
        TEST_LOW_EVENT_FAST_I32_DESCRIPTOR,
        TEST_LOW_EVENT_FAST_PHYS_DESCRIPTOR,
        TEST_LOW_EVENT_LATE_READ_PHYS_DESCRIPTOR,
        TEST_LOW_EVENT_SLOW_I32_DESCRIPTOR,
        TEST_LOW_RESOURCE_REQUIRED_I32_DESCRIPTOR,
        TEST_LOW_RESOURCE_RESERVED_I32_DESCRIPTOR,
        TEST_LOW_RESOURCE_SERIAL_I32_DESCRIPTOR,
        TEST_LOW_EVENT_EARLY_CONSUMER_I32_DESCRIPTOR,
        TEST_LOW_EVENT_LATE_CONSUMER_I32_DESCRIPTOR,
        TEST_LOW_EVENT_MEMORY_READ_I32_DESCRIPTOR,
        TEST_LOW_EVENT_MEMORY_WRITE_I32_DESCRIPTOR,
        TEST_LOW_ADD_F32_DESCRIPTOR,
        TEST_LOW_SUB_F32_DESCRIPTOR,
        TEST_LOW_MUL_F32_DESCRIPTOR,
        TEST_LOW_AMBIGUOUS_DESCRIPTOR,
        TEST_LOW_PASS_ANY_DESCRIPTOR,
        TEST_LOW_TIED_ANY_DESCRIPTOR,
        TEST_LOW_TOTAL_TIED_I32_DESCRIPTOR,
        TEST_LOW_DESTRUCTIVE_ANY_DESCRIPTOR,
        TEST_LOW_PREFERRED_ADD_I32_DESCRIPTOR,
        TEST_LOW_PREFERRED_IDENTITY_I32_DESCRIPTOR,
        TEST_LOW_TIED_PAIR_DESCRIPTOR,
        TEST_LOW_SAME_REGISTER_VALUE_TYPES_DESCRIPTOR,
        TEST_LOW_COINDEXED_RESULTS_DESCRIPTOR,
        TEST_LOW_COINDEXED_OPERANDS_DESCRIPTOR,
        *TEST_LOW_SPILLABLE_COINDEXED_DESCRIPTORS,
        TEST_LOW_READ_LOW16_I32_DESCRIPTOR,
        TEST_LOW_READ_HIGH16_I32_DESCRIPTOR,
        TEST_LOW_WRITE_LOW16_I32_DESCRIPTOR,
        TEST_LOW_TIED_WRITE_LOW16_I32_DESCRIPTOR,
        TEST_LOW_WRITE_HIGH16_I32_DESCRIPTOR,
        *TEST_LOW_STORAGE_WRITE_DESCRIPTORS,
        TEST_LOW_SPV_OP_IADD_I32_DESCRIPTOR,
        TEST_LOW_CMP_EQ_I32_DESCRIPTOR,
        TEST_LOW_CMP_SLT_I32_DESCRIPTOR,
        TEST_LOW_SELECT_I32_DESCRIPTOR,
        TEST_LOW_FIXED_SELECT_I32_DESCRIPTOR,
        TEST_LOW_FIXED_UPDATE_I32_DESCRIPTOR,
        TEST_LOW_EXPLICIT_EXPAND_I32_DESCRIPTOR,
        TEST_LOW_EXPLICIT_RELEASE_V4I32_DESCRIPTOR,
        *TEST_LOW_SPILLABLE_COMPLETION_DESCRIPTORS,
        TEST_LOW_ADD_V4I32_DESCRIPTOR,
        TEST_LOW_EARLY_CLOBBER_V4I32_DESCRIPTOR,
        TEST_LOW_MIXED_EARLY_CLOBBER_V4I32_DESCRIPTOR,
        TEST_LOW_EARLY_TIED_V4I32_DESCRIPTOR,
        TEST_LOW_EARLY_PREFERRED_V4I32_DESCRIPTOR,
        TEST_LOW_DOT4I_S8S8_DESCRIPTOR,
        TEST_LOW_MMA_I32_2X2X2_DESCRIPTOR,
        TEST_LOW_ACCUMULATE_V8I32_DESCRIPTOR,
        TEST_LOW_ACCUMULATE_V4PHYS_DESCRIPTOR,
        TEST_LOW_LATE_UPDATE_PHYS_DESCRIPTOR,
        TEST_LOW_ADD_CARRY_PHYS_DESCRIPTOR,
        TEST_LOW_SELECT_REF_DESCRIPTOR,
        TEST_LOW_SHUFFLE_V4I32_DESCRIPTOR,
        TEST_LOW_FROM_ELEMENTS_V4I32_DESCRIPTOR,
        TEST_LOW_CMP_EQ_V4I32_DESCRIPTOR,
        TEST_LOW_EXTRACT_LANE_I32_DESCRIPTOR,
        TEST_LOW_SHUFFLE_BYTES_DESCRIPTOR,
        TEST_LOW_ADD_PHYS_DESCRIPTOR,
        TEST_LOW_PACKING_CREATE_DESCRIPTOR,
        TEST_LOW_PACKING_EXPAND_DESCRIPTOR,
        TEST_LOW_PACKING_CONFIGURED_EXPAND_DESCRIPTOR,
        TEST_LOW_PACKING_RETIRE_DESCRIPTOR,
        TEST_LOW_MOVE_TO_PHYS_DESCRIPTOR,
        TEST_LOW_MOVE_TO_PRESSURE_ALIAS32_DESCRIPTOR,
        TEST_LOW_MOVE_FROM_PRESSURE_ALIAS32_X5_DESCRIPTOR,
        TEST_LOW_COMPARE_SCHEDULE_STATE_DESCRIPTOR,
        TEST_LOW_ADD_SCHEDULE_STATE_DESCRIPTOR,
        TEST_LOW_STATE_ADD_SCHEDULE_STATE_DESCRIPTOR,
        TEST_LOW_EXPLICIT_STATE_ADD_SCHEDULE_STATE_DESCRIPTOR,
        TEST_LOW_CONVERGENT_EXPLICIT_STATE_READ_I32_DESCRIPTOR,
        TEST_LOW_STATE_SAMPLE_I32_DESCRIPTOR,
        TEST_LOW_STATE_READ_BOTH_I32_DESCRIPTOR,
        TEST_LOW_STATE_ASSIGN_I32_DESCRIPTOR,
        TEST_LOW_FIXED_STATE_ASSIGN_I32_DESCRIPTOR,
        TEST_LOW_STATE_ASSIGN_FIXED_DESCRIPTOR,
        TEST_LOW_STATE_ASSIGN_I32_IMMEDIATE_DESCRIPTOR,
        TEST_LOW_STATE_UPDATE_I32_DESCRIPTOR,
        TEST_LOW_SCHEDULE_STATE_UPDATE_I32_DESCRIPTOR,
        TEST_LOW_STATE_UPDATE_READ_SCHEDULE_I32_DESCRIPTOR,
        TEST_LOW_STATE_ADD_I32_DESCRIPTOR,
        TEST_LOW_STATE_ADD_I32_RHS_ZERO_DESCRIPTOR,
        TEST_LOW_STATE_READ_I32_DESCRIPTOR,
        TEST_LOW_STATE_READ_PAIR_I32_DESCRIPTOR,
        TEST_LOW_LOAD_V4I32_DESCRIPTOR,
        TEST_LOW_COUNTER_LOAD_V4I32_DESCRIPTOR,
        TEST_LOW_LOAD_ORDERED_V4I32_DESCRIPTOR,
        TEST_LOW_LOAD_V4F32_DESCRIPTOR,
        TEST_LOW_LOAD_INDEX_V4I32_DESCRIPTOR,
        TEST_LOW_LOAD_INDEX_ORDERED_V4I32_DESCRIPTOR,
        TEST_LOW_LOAD_INDEX_V4F32_DESCRIPTOR,
        TEST_LOW_STORE_V4I32_DESCRIPTOR,
        *TEST_LOW_STORE_PHYS_DESCRIPTORS,
        TEST_LOW_STORE_V2PHYS_DESCRIPTOR,
        *TEST_LOW_PRIVATE_TRAFFIC_DESCRIPTORS,
        TEST_LOW_CONST_PTR_DESCRIPTOR,
        TEST_LOW_LEASED_CONSUME_I32_DESCRIPTOR,
        *TEST_LOW_LEASED_LOAD_DESCRIPTORS,
        TEST_LOW_PRESSURE_CLOBBER_DESCRIPTOR,
        TEST_LOW_SCHEDULE_ALTERNATIVE_STORE_A_V4I32_DESCRIPTOR,
        TEST_LOW_SCHEDULE_ALTERNATIVE_STORE_B_V4I32_DESCRIPTOR,
        TEST_LOW_STORE_V4F32_DESCRIPTOR,
        TEST_LOW_STORE_INDEX_V4I32_DESCRIPTOR,
        TEST_LOW_STORE_INDEX_V4F32_DESCRIPTOR,
        TEST_LOW_CALL_I32_DESCRIPTOR,
        TEST_LOW_BARRIER_DESCRIPTOR,
        TEST_LOW_MEMORY_BARRIER_DESCRIPTOR,
        TEST_LOW_BR_DESCRIPTOR,
        TEST_LOW_COND_BR_I32_DESCRIPTOR,
        TEST_LOW_NATIVE_COND_BR_I32_DESCRIPTOR,
        TEST_LOW_RETURN_I32_DESCRIPTOR,
        TEST_LOW_RETURN_VOID_DESCRIPTOR,
        TEST_LOW_PROJECTABLE_EFFECT_I32_DESCRIPTOR,
        TEST_LOW_SCHEDULE_ALTERNATIVE_A_I32_DESCRIPTOR,
        TEST_LOW_SCHEDULE_ALTERNATIVE_B_I32_DESCRIPTOR,
        TEST_LOW_CONST_ISSUED_I32_DESCRIPTOR,
        TEST_LOW_PACKING_EARLY_EXPAND_DESCRIPTOR,
        *TEST_LOW_SCOPED_MEMORY_V4I32_DESCRIPTORS,
    ),
)


TEST_LOW_ALT_DESCRIPTOR_SET = DescriptorSet(
    key="test.low.alt",
    inline_schedule_model_key="test.low.core",
    target_key="test.low",
    feature_key="test.low.v1.alt",
    c_header_path=Path("loom/src/loom/target/test/alt_descriptors.h"),
    c_source_path=Path("loom/src/loom/target/test/alt_descriptors.c"),
    header_guard="LOOM_TARGET_TEST_ALT_DESCRIPTORS_H_",
    public_header="loom/target/test/alt_descriptors.h",
    function_name="loom_test_low_alt_descriptor_set",
    c_table_prefix="TestLowAlt",
    c_enum_prefix="TEST_LOW_ALT",
    generator_version=1,
    supports_native_scheduling=True,
    reg_classes=(
        RegClass(
            _REG_I32,
            32,
            SpillSlotSpace.PRIVATE,
            class_id=0,
            flags=(RegClassFlag.VIRTUAL_ONLY,),
        ),
    ),
    resources=(
        Resource(_RESOURCE_SCALAR, capacity_per_cycle=1, kind=ResourceKind.SCALAR_ALU),
        Resource(_RESOURCE_CONTROL, capacity_per_cycle=1, kind=ResourceKind.CONTROL),
    ),
    schedule_classes=(
        ScheduleClass(
            _SCHEDULE_CONST,
            latency_kind=LatencyKind.EXACT,
            model_quality=ModelQuality.EXACT,
        ),
        ScheduleClass(
            _SCHEDULE_SCALAR_ALU,
            latency_kind=LatencyKind.EXACT,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_SCALAR, cycles=1, units=1),),
            model_quality=ModelQuality.EXACT,
        ),
        ScheduleClass(
            _SCHEDULE_CONTROL,
            latency_kind=LatencyKind.EXACT,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_CONTROL, cycles=1, units=1),),
            flags=(ScheduleClassFlag.CONTROL,),
            model_quality=ModelQuality.EXACT,
        ),
    ),
    enum_domains=(
        EnumDomain(
            _INTEGER_PREDICATE_ENUM,
            tuple(
                EnumValue(predicate, ordinal)
                for ordinal, predicate in enumerate(_INTEGER_PREDICATE_VALUES)
            ),
        ),
    ),
    descriptors=(
        TEST_LOW_ALT_CONST_I32_DESCRIPTOR,
        TEST_LOW_ALT_NEG_I32_DESCRIPTOR,
        TEST_LOW_ALT_PROJECTABLE_EFFECT_I32_DESCRIPTOR,
        TEST_LOW_NATIVE_COND_BR_I32_DESCRIPTOR,
    ),
)
