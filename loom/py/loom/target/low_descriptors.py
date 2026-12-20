# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Python source schema for target-low descriptor sets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from pathlib import Path
from types import MappingProxyType

from loom.ir import ScalarTypeKind
from loom.stable_id import stable_id_from_string

LOW_DESCRIPTOR_ENCODING_ID_NONE = (2**16) - 1
LOW_DESCRIPTOR_SET_ORDINAL_NONE = (2**16) - 1


def descriptor_stable_id(key: str) -> int:
    """Returns the deterministic non-zero 63-bit identity for a descriptor key."""
    return stable_id_from_string(key)


def schedule_model_stable_id(key: str) -> int:
    """Returns the durable identity for a named machine schedule model."""
    return stable_id_from_string(key)


def _validate_metadata_key(kind: str, key: str) -> None:
    if not key:
        raise ValueError(f"{kind} key must not be empty")
    allowed = set("abcdefghijklmnopqrstuvwxyz0123456789._-")
    if any(char not in allowed for char in key):
        raise ValueError(
            f"{kind} key {key!r} must contain only lowercase letters, "
            "digits, '.', '_', or '-'"
        )


class CEnum(Enum):
    @property
    def c_name(self) -> str:
        return str(self.value)


class OperandRole(CEnum):
    RESULT = "LOOM_LOW_OPERAND_ROLE_RESULT"
    OPERAND = "LOOM_LOW_OPERAND_ROLE_OPERAND"
    OPERAND_RESULT = "LOOM_LOW_OPERAND_ROLE_OPERAND_RESULT"
    PREDICATE = "LOOM_LOW_OPERAND_ROLE_PREDICATE"
    RESOURCE = "LOOM_LOW_OPERAND_ROLE_RESOURCE"
    IMPLICIT = "LOOM_LOW_OPERAND_ROLE_IMPLICIT"


class OwnershipEffect(CEnum):
    NONE = "LOOM_LOW_OWNERSHIP_NONE"
    BORROW = "LOOM_LOW_OWNERSHIP_BORROW"
    RETAIN = "LOOM_LOW_OWNERSHIP_RETAIN"
    OWNED = "LOOM_LOW_OWNERSHIP_OWNED"
    BORROWED = "LOOM_LOW_OWNERSHIP_BORROWED"
    COPY = "LOOM_LOW_OWNERSHIP_COPY"


class OperandSourceBinding(CEnum):
    NONE = "LOOM_LOW_OPERAND_SOURCE_BINDING_NONE"
    LHS = "LOOM_LOW_OPERAND_SOURCE_BINDING_LHS"
    RHS = "LOOM_LOW_OPERAND_SOURCE_BINDING_RHS"
    ACCUMULATOR = "LOOM_LOW_OPERAND_SOURCE_BINDING_ACCUMULATOR"
    SPARSE_METADATA = "LOOM_LOW_OPERAND_SOURCE_BINDING_SPARSE_METADATA"
    LHS_SCALE = "LOOM_LOW_OPERAND_SOURCE_BINDING_LHS_SCALE"
    RHS_SCALE = "LOOM_LOW_OPERAND_SOURCE_BINDING_RHS_SCALE"


_OPERAND_SOURCE_BINDINGS = {
    "lhs": OperandSourceBinding.LHS,
    "rhs": OperandSourceBinding.RHS,
    "acc": OperandSourceBinding.ACCUMULATOR,
    "sparse_metadata": OperandSourceBinding.SPARSE_METADATA,
    "lhs_scale": OperandSourceBinding.LHS_SCALE,
    "rhs_scale": OperandSourceBinding.RHS_SCALE,
}


def operand_source_binding(field_name: str, role: OperandRole) -> OperandSourceBinding:
    """Returns the canonical dynamic source binding for an input operand."""
    if role not in (
        OperandRole.OPERAND,
        OperandRole.PREDICATE,
        OperandRole.RESOURCE,
    ):
        return OperandSourceBinding.NONE
    return _OPERAND_SOURCE_BINDINGS.get(field_name, OperandSourceBinding.NONE)


class OperandAddressMapKind(CEnum):
    DIRECT = "LOOM_LOW_OPERAND_ADDRESS_MAP_DIRECT"
    LOW_SUBSET = "LOOM_LOW_OPERAND_ADDRESS_MAP_LOW_SUBSET"
    TARGET_STATE = "LOOM_LOW_OPERAND_ADDRESS_MAP_TARGET_STATE"


class OperandFlag(CEnum):
    IMPLICIT = "LOOM_LOW_OPERAND_FLAG_IMPLICIT"
    TIED = "LOOM_LOW_OPERAND_FLAG_TIED"
    EARLY_CLOBBER = "LOOM_LOW_OPERAND_FLAG_EARLY_CLOBBER"
    OPTIONAL = "LOOM_LOW_OPERAND_FLAG_OPTIONAL"
    STATE_READ = "LOOM_LOW_OPERAND_FLAG_STATE_READ"
    STATE_WRITE = "LOOM_LOW_OPERAND_FLAG_STATE_WRITE"
    SCHEDULE_ONLY_STATE = "LOOM_LOW_OPERAND_FLAG_SCHEDULE_ONLY_STATE"
    EXECUTION_MASK = "LOOM_LOW_OPERAND_FLAG_EXECUTION_MASK"
    NARROWS_EXECUTION_MASK = "LOOM_LOW_OPERAND_FLAG_NARROWS_EXECUTION_MASK"
    COMMUTATIVE_STATE_UPDATE = "LOOM_LOW_OPERAND_FLAG_COMMUTATIVE_STATE_UPDATE"
    UNOBSERVED_STATE_WRITE = "LOOM_LOW_OPERAND_FLAG_UNOBSERVED_STATE_WRITE"
    STORAGE_CONTINUATION = "LOOM_LOW_OPERAND_FLAG_STORAGE_CONTINUATION"
    VARIADIC = "LOOM_LOW_OPERAND_FLAG_VARIADIC"


class RegClassAltFlag(CEnum):
    PREFERRED = "LOOM_LOW_REG_CLASS_ALT_FLAG_PREFERRED"
    IMMEDIATE = "LOOM_LOW_REG_CLASS_ALT_FLAG_IMMEDIATE"
    PHYSICAL_ONLY = "LOOM_LOW_REG_CLASS_ALT_FLAG_PHYSICAL_ONLY"
    LATE_READ = "LOOM_LOW_REG_CLASS_ALT_FLAG_LATE_READ"


class RegClassFlag(CEnum):
    VIRTUAL_ONLY = "LOOM_LOW_REG_CLASS_FLAG_VIRTUAL_ONLY"
    PHYSICAL = "LOOM_LOW_REG_CLASS_FLAG_PHYSICAL"
    REFERENCE = "LOOM_LOW_REG_CLASS_FLAG_REFERENCE"
    UNSPILLABLE = "LOOM_LOW_REG_CLASS_FLAG_UNSPILLABLE"
    DEFERRED_SPILL = "LOOM_LOW_REG_CLASS_FLAG_DEFERRED_SPILL"
    EXPLICIT_PHYSICAL_REGISTERS = "LOOM_LOW_REG_CLASS_FLAG_EXPLICIT_PHYSICAL_REGISTERS"
    EVEN_ALIGNED_TUPLES = "LOOM_LOW_REG_CLASS_FLAG_EVEN_ALIGNED_TUPLES"
    CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES = (
        "LOOM_LOW_REG_CLASS_FLAG_CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES"
    )
    EXCHANGE = "LOOM_LOW_REG_CLASS_FLAG_EXCHANGE"
    COMPOSED_EXCHANGE = "LOOM_LOW_REG_CLASS_FLAG_COMPOSED_EXCHANGE"
    LANE_MASKED = "LOOM_LOW_REG_CLASS_FLAG_LANE_MASKED"
    EXECUTION_MASK = "LOOM_LOW_REG_CLASS_FLAG_EXECUTION_MASK"


class SpillSlotSpace(CEnum):
    STACK = "LOOM_LOW_SPILL_SLOT_SPACE_STACK"
    SCRATCH = "LOOM_LOW_SPILL_SLOT_SPACE_SCRATCH"
    PRIVATE = "LOOM_LOW_SPILL_SLOT_SPACE_PRIVATE"
    LDS = "LOOM_LOW_SPILL_SLOT_SPACE_LDS"


class RegisterPackingResourceFlag(CEnum):
    UNSPILLABLE = "LOOM_LOW_REGISTER_PACKING_RESOURCE_FLAG_UNSPILLABLE"
    HAS_AGGREGATE_MEMBER = (
        "LOOM_LOW_REGISTER_PACKING_RESOURCE_FLAG_HAS_AGGREGATE_MEMBER"
    )


class ImmediateKind(CEnum):
    SIGNED = "LOOM_LOW_IMMEDIATE_KIND_SIGNED"
    UNSIGNED = "LOOM_LOW_IMMEDIATE_KIND_UNSIGNED"
    ORDINAL = "LOOM_LOW_IMMEDIATE_KIND_ORDINAL"
    ENUM = "LOOM_LOW_IMMEDIATE_KIND_ENUM"
    SYMBOL = "LOOM_LOW_IMMEDIATE_KIND_SYMBOL"


class ImmediateFlag(CEnum):
    SYMBOLIC = "LOOM_LOW_IMMEDIATE_FLAG_SYMBOLIC"
    RELATIVE = "LOOM_LOW_IMMEDIATE_FLAG_RELATIVE"
    DEFAULT_VALUE = "LOOM_LOW_IMMEDIATE_FLAG_DEFAULT_VALUE"
    READ_ONLY_DATA = "LOOM_LOW_IMMEDIATE_FLAG_READ_ONLY_DATA"
    DATA_SYMBOL = "LOOM_LOW_IMMEDIATE_FLAG_DATA_SYMBOL"


class EffectKind(CEnum):
    UNKNOWN = "LOOM_LOW_EFFECT_KIND_UNKNOWN"
    READ = "LOOM_LOW_EFFECT_KIND_READ"
    WRITE = "LOOM_LOW_EFFECT_KIND_WRITE"
    CALL = "LOOM_LOW_EFFECT_KIND_CALL"
    BARRIER = "LOOM_LOW_EFFECT_KIND_BARRIER"
    COUNTER = "LOOM_LOW_EFFECT_KIND_COUNTER"
    CONVERGENT = "LOOM_LOW_EFFECT_KIND_CONVERGENT"
    CONTROL = "LOOM_LOW_EFFECT_KIND_CONTROL"


class MemorySpace(CEnum):
    NONE = "LOOM_LOW_MEMORY_SPACE_NONE"
    GENERIC = "LOOM_LOW_MEMORY_SPACE_GENERIC"
    GLOBAL = "LOOM_LOW_MEMORY_SPACE_GLOBAL"
    WORKGROUP = "LOOM_LOW_MEMORY_SPACE_WORKGROUP"
    STACK = "LOOM_LOW_MEMORY_SPACE_STACK"
    WASM_MEMORY = "LOOM_LOW_MEMORY_SPACE_WASM_MEMORY"


class EffectFlag(CEnum):
    ORDERED = "LOOM_LOW_EFFECT_FLAG_ORDERED"
    DEPENDENCY = "LOOM_LOW_EFFECT_FLAG_DEPENDENCY"
    SUPPORTS_NON_TEMPORAL = "LOOM_LOW_EFFECT_FLAG_SUPPORTS_NON_TEMPORAL"
    PRESERVES_REGISTER_STATE = "LOOM_LOW_EFFECT_FLAG_PRESERVES_REGISTER_STATE"


class StorageLeaseKind(CEnum):
    SOURCE_READ = "LOOM_LOW_STORAGE_LEASE_SOURCE_READ"
    RESULT_WRITE = "LOOM_LOW_STORAGE_LEASE_RESULT_WRITE"


class StorageLeaseAttachment(CEnum):
    OPERAND = "LOOM_LOW_STORAGE_LEASE_ATTACHMENT_OPERAND"
    RESULT = "LOOM_LOW_STORAGE_LEASE_ATTACHMENT_RESULT"


class StorageLeaseReleaseScope(CEnum):
    PROGRESS_CLASS = "LOOM_LOW_STORAGE_LEASE_RELEASE_SCOPE_PROGRESS_CLASS"


class StorageLeaseFlag(CEnum):
    STARTS_AT_ISSUE = "LOOM_LOW_STORAGE_LEASE_FLAG_STARTS_AT_ISSUE"
    RELEASE_BEFORE_BOUNDARY = "LOOM_LOW_STORAGE_LEASE_FLAG_RELEASE_BEFORE_BOUNDARY"
    MAY_CARRY_ACROSS_BOUNDARY = "LOOM_LOW_STORAGE_LEASE_FLAG_MAY_CARRY_ACROSS_BOUNDARY"
    RELEASE_FOR_PRESSURE = "LOOM_LOW_STORAGE_LEASE_FLAG_RELEASE_FOR_PRESSURE"
    ORDERED = "LOOM_LOW_STORAGE_LEASE_FLAG_ORDERED"


class ConstraintKind(CEnum):
    TIED = "LOOM_LOW_CONSTRAINT_KIND_TIED"
    PREFER_TIED = "LOOM_LOW_CONSTRAINT_KIND_PREFER_TIED"
    COMMUTABLE = "LOOM_LOW_CONSTRAINT_KIND_COMMUTABLE"
    DESTRUCTIVE = "LOOM_LOW_CONSTRAINT_KIND_DESTRUCTIVE"
    EARLY_CLOBBER = "LOOM_LOW_CONSTRAINT_KIND_EARLY_CLOBBER"
    REMATERIALIZABLE = "LOOM_LOW_CONSTRAINT_KIND_REMATERIALIZABLE"
    FOLDABLE = "LOOM_LOW_CONSTRAINT_KIND_FOLDABLE"
    SAME_REGISTER_ORDINAL = "LOOM_LOW_CONSTRAINT_KIND_SAME_REGISTER_ORDINAL"
    SAME_REGISTER_VALUE_TYPE = "LOOM_LOW_CONSTRAINT_KIND_SAME_REGISTER_VALUE_TYPE"
    SAME_REGISTER_CLASS = "LOOM_LOW_CONSTRAINT_KIND_SAME_REGISTER_CLASS"


class LatencyKind(CEnum):
    EXACT = "LOOM_LOW_LATENCY_KIND_EXACT"
    ESTIMATE = "LOOM_LOW_LATENCY_KIND_ESTIMATE"
    VARIABLE = "LOOM_LOW_LATENCY_KIND_VARIABLE"


class ModelQuality(CEnum):
    EXACT = "LOOM_LOW_MODEL_QUALITY_EXACT"
    CALIBRATED = "LOOM_LOW_MODEL_QUALITY_CALIBRATED"
    ESTIMATED = "LOOM_LOW_MODEL_QUALITY_ESTIMATED"
    FALLBACK = "LOOM_LOW_MODEL_QUALITY_FALLBACK"


class ScheduleClassFlag(CEnum):
    MAY_LOAD = "LOOM_LOW_SCHEDULE_CLASS_FLAG_MAY_LOAD"
    MAY_STORE = "LOOM_LOW_SCHEDULE_CLASS_FLAG_MAY_STORE"
    MAY_CALL = "LOOM_LOW_SCHEDULE_CLASS_FLAG_MAY_CALL"
    CONTROL = "LOOM_LOW_SCHEDULE_CLASS_FLAG_CONTROL"
    DISJOINT_ISSUE_USES = "LOOM_LOW_SCHEDULE_CLASS_FLAG_DISJOINT_ISSUE_USES"


class IssueUseKind(CEnum):
    REQUIRED = "LOOM_LOW_ISSUE_USE_KIND_REQUIRED"
    RESERVED = "LOOM_LOW_ISSUE_USE_KIND_RESERVED"


class ResourceKind(CEnum):
    SCALAR_ALU = "LOOM_LOW_RESOURCE_KIND_SCALAR_ALU"
    VECTOR_ALU = "LOOM_LOW_RESOURCE_KIND_VECTOR_ALU"
    MATRIX = "LOOM_LOW_RESOURCE_KIND_MATRIX"
    LOAD = "LOOM_LOW_RESOURCE_KIND_LOAD"
    STORE = "LOOM_LOW_RESOURCE_KIND_STORE"
    CONTROL = "LOOM_LOW_RESOURCE_KIND_CONTROL"
    ADDRESS = "LOOM_LOW_RESOURCE_KIND_ADDRESS"
    PIPELINE = "LOOM_LOW_RESOURCE_KIND_PIPELINE"


class ResourceFlag(CEnum):
    VECTOR_ISSUE = "LOOM_LOW_RESOURCE_FLAG_VECTOR_ISSUE"
    MATRIX_COEXECUTION_SOURCE = "LOOM_LOW_RESOURCE_FLAG_MATRIX_COEXECUTION_SOURCE"


class HazardKind(CEnum):
    MIN_DISTANCE = "LOOM_LOW_HAZARD_KIND_MIN_DISTANCE"
    WAIT_COUNTER = "LOOM_LOW_HAZARD_KIND_WAIT_COUNTER"
    BYPASS = "LOOM_LOW_HAZARD_KIND_BYPASS"
    FUSION = "LOOM_LOW_HAZARD_KIND_FUSION"


class HazardReferenceKind(CEnum):
    RESOURCE = "LOOM_LOW_HAZARD_REFERENCE_KIND_RESOURCE"
    COUNTER = "LOOM_LOW_HAZARD_REFERENCE_KIND_COUNTER"
    TARGET = "LOOM_LOW_HAZARD_REFERENCE_KIND_TARGET"


@dataclass(frozen=True, slots=True)
class TimingEvent:
    """Named target event used to measure dependency separation."""

    name: str


@dataclass(frozen=True, slots=True)
class EventSeparation:
    """Minimum issue separation between a producer and consumer event."""

    producer_event: str
    consumer_event: str
    minimum_issue_separation_cycles: int
    model_quality: ModelQuality


class DescriptorFlag(CEnum):
    SIDE_EFFECTING = "LOOM_LOW_DESCRIPTOR_FLAG_SIDE_EFFECTING"
    TERMINATOR = "LOOM_LOW_DESCRIPTOR_FLAG_TERMINATOR"
    DEAD_REMOVABLE = "LOOM_LOW_DESCRIPTOR_FLAG_DEAD_REMOVABLE"
    PSEUDO = "LOOM_LOW_DESCRIPTOR_FLAG_PSEUDO"
    # Full source-order fence beyond the descriptor's memory/protocol barrier.
    BARRIER = "LOOM_LOW_DESCRIPTOR_FLAG_BARRIER"
    EARLY_CLOBBER = "LOOM_LOW_DESCRIPTOR_FLAG_EARLY_CLOBBER"
    VARIADIC_OPERANDS = "LOOM_LOW_DESCRIPTOR_FLAG_VARIADIC_OPERANDS"
    ALLOCATION_MOVE = "LOOM_LOW_DESCRIPTOR_FLAG_ALLOCATION_MOVE"
    UNIQUE_IDENTITY = "LOOM_LOW_DESCRIPTOR_FLAG_UNIQUE_IDENTITY"
    ENUM_IMMEDIATES = "LOOM_LOW_DESCRIPTOR_FLAG_ENUM_IMMEDIATES"
    SAFE_TO_SPECULATE = "LOOM_LOW_DESCRIPTOR_FLAG_SAFE_TO_SPECULATE"
    STATE_ASSIGNMENT = "LOOM_LOW_DESCRIPTOR_FLAG_STATE_ASSIGNMENT"
    LATE_READ = "LOOM_LOW_DESCRIPTOR_FLAG_LATE_READ"
    TIED_RESULTS = "LOOM_LOW_DESCRIPTOR_FLAG_TIED_RESULTS"
    IDEMPOTENT_STATE_UPDATE = "LOOM_LOW_DESCRIPTOR_FLAG_IDEMPOTENT_STATE_UPDATE"
    READ_ONLY_DATA_IMMEDIATES = "LOOM_LOW_DESCRIPTOR_FLAG_READ_ONLY_DATA_IMMEDIATES"


class DescriptorOpKind(CEnum):
    """Canonical low IR operation used to represent a descriptor packet."""

    OP = "LOOM_LOW_DESCRIPTOR_OP_KIND_OP"
    CONST = "LOOM_LOW_DESCRIPTOR_OP_KIND_CONST"
    COND_BR = "LOOM_LOW_DESCRIPTOR_OP_KIND_COND_BR"


class InstructionClass(CEnum):
    """Target-neutral semantic classes for generated low descriptors."""

    OTHER = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_OTHER"
    SCALAR_ALU = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_SCALAR_ALU"
    VECTOR_ALU = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_VECTOR_ALU"
    MATRIX = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_MATRIX"
    MFMA = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_MFMA"
    SMFMAC = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_SMFMAC"
    WMMA = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_WMMA"
    SWMMAC = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_SWMMAC"
    DOT = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_DOT"
    GLOBAL_MEMORY = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_GLOBAL_MEMORY"
    GLOBAL_LOAD = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_GLOBAL_LOAD"
    GLOBAL_STORE = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_GLOBAL_STORE"
    BUFFER_LOAD = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_BUFFER_LOAD"
    BUFFER_STORE = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_BUFFER_STORE"
    FLAT_MEMORY = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_FLAT_MEMORY"
    LOCAL_MEMORY = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_LOCAL_MEMORY"
    SCALAR_MEMORY = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_SCALAR_MEMORY"
    PRIVATE_MEMORY = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_PRIVATE_MEMORY"
    GENERIC_MEMORY = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_GENERIC_MEMORY"
    ATOMIC = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_ATOMIC"
    BRANCH = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_BRANCH"
    EXECUTION_BARRIER = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_EXECUTION_BARRIER"
    CONTROL = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_CONTROL"
    CONVERSION = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_CONVERSION"
    CACHE = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_CACHE"
    REGISTER_MOVE = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_REGISTER_MOVE"
    LDSDMA = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_LDSDMA"
    REGISTER_STAGE = "LOOM_LOW_INSTRUCTION_CLASS_FLAG_REGISTER_STAGE"


class DescriptorAsmSurface(Enum):
    """Low-asm product surface promised by a descriptor row.

    This is generator-only metadata. It classifies whether a descriptor is
    directly authorable in low asm, intentionally structural/generated-only, or
    otherwise outside the user-facing asm surface. The C descriptor table gets
    the resulting canonical asm form rows, not this policy layer.
    """

    AUTHORABLE = "authorable"
    STRUCTURAL = "structural"
    GENERATED_ONLY = "generated_only"


class OperandFormMatchKind(CEnum):
    ALL_EQUAL_I64 = "LOOM_LOW_OPERAND_FORM_MATCH_ALL_EQUAL_I64"
    ALL_EQUAL_EXACT_I64 = "LOOM_LOW_OPERAND_FORM_MATCH_ALL_EQUAL_EXACT_I64"
    # Generated receiving-class guard; the payload is a replacement operand index.
    ACCEPTED_REGISTER_CLASS = "LOOM_LOW_OPERAND_FORM_MATCH_ACCEPTED_REGISTER_CLASS"
    ALL_EQUAL_EXACT_I32 = "LOOM_LOW_OPERAND_FORM_MATCH_ALL_EQUAL_EXACT_I32"


class OperandFormImmediateAction(CEnum):
    NONE = "LOOM_LOW_OPERAND_FORM_IMMEDIATE_NONE"
    SET_MATCHED_I64 = "LOOM_LOW_OPERAND_FORM_IMMEDIATE_SET_MATCHED_I64"
    ADD_MATCHED_I64 = "LOOM_LOW_OPERAND_FORM_IMMEDIATE_ADD_MATCHED_I64"


class NativeAsmValueKind(CEnum):
    LITERAL = "LOOM_LOW_NATIVE_ASM_VALUE_KIND_LITERAL"
    RESULT = "LOOM_LOW_NATIVE_ASM_VALUE_KIND_RESULT"
    OPERAND = "LOOM_LOW_NATIVE_ASM_VALUE_KIND_OPERAND"
    IMMEDIATE_I64 = "LOOM_LOW_NATIVE_ASM_VALUE_KIND_IMMEDIATE_I64"
    IMMEDIATE_UNSIGNED_HEX = "LOOM_LOW_NATIVE_ASM_VALUE_KIND_IMMEDIATE_UNSIGNED_HEX"
    IMMEDIATE_TARGET_FORMAT = "LOOM_LOW_NATIVE_ASM_VALUE_KIND_IMMEDIATE_TARGET_FORMAT"
    REGISTER_PART = "LOOM_LOW_NATIVE_ASM_VALUE_KIND_REGISTER_PART"
    MODIFIER_LITERAL = "LOOM_LOW_NATIVE_ASM_VALUE_KIND_MODIFIER_LITERAL"
    NEGATED_OPERAND = "LOOM_LOW_NATIVE_ASM_VALUE_KIND_NEGATED_OPERAND"


class AsmOperandSegmentDelimiter(CEnum):
    ANGLE = "LOOM_LOW_ASM_OPERAND_SEGMENT_DELIMITER_ANGLE"
    SQUARE = "LOOM_LOW_ASM_OPERAND_SEGMENT_DELIMITER_SQUARE"
    PAREN = "LOOM_LOW_ASM_OPERAND_SEGMENT_DELIMITER_PAREN"


@dataclass(frozen=True, slots=True)
class DescriptorCategory:
    """Stable category for grouping related descriptors inside a set.

    Categories are generator-facing metadata. They provide a semantic shard
    boundary for large target-owned descriptor sets without deriving file layout
    from incidental descriptor order.
    """

    key: str
    doc: str = ""

    def __post_init__(self) -> None:
        _validate_metadata_key("descriptor category", self.key)


@dataclass(frozen=True, slots=True)
class RegClass:
    # Permanent descriptor-set-local ID carried by register types in bytecode.
    class_id: int = field(kw_only=True)
    name: str
    alloc_unit_bits: int
    spill_slot_space: SpillSlotSpace
    flags: tuple[RegClassFlag, ...] = ()
    target_bank_id: int = 0
    allocatable_count: int = 0
    fixed_location_base: int = 0
    fixed_location_count: int = 0
    alias_set_id: int = 0
    # Memory width per allocation unit; None uses the register payload width.
    spill_unit_bits: int | None = None
    # Minimum byte alignment of a spill slot.
    spill_min_alignment: int = 1
    # Maximum natural tuple alignment in bytes.
    spill_max_alignment: int = 16
    full_register_part_mask: int = 1
    physical_registers: tuple[str, ...] = ()
    # Singleton condition that a composed exchange may overwrite when dead.
    exchange_condition: str | None = None

    def __post_init__(self) -> None:
        if (
            RegClassFlag.UNSPILLABLE in self.flags
            and RegClassFlag.DEFERRED_SPILL in self.flags
        ):
            raise ValueError(
                f"register class '{self.name}' has conflicting spill policies"
            )
        if self.spill_unit_bits is None:
            object.__setattr__(self, "spill_unit_bits", self.alloc_unit_bits)
        if not 0 < self.spill_unit_bits <= 0xFFFF:
            raise ValueError(f"register class '{self.name}' has invalid spill width")
        for alignment in (self.spill_min_alignment, self.spill_max_alignment):
            if alignment <= 0 or alignment > 32768 or alignment & (alignment - 1):
                raise ValueError(
                    f"register class '{self.name}' has invalid spill alignment"
                )
        if self.spill_min_alignment > self.spill_max_alignment:
            raise ValueError(
                f"register class '{self.name}' has inverted spill alignment limits"
            )


@dataclass(frozen=True, slots=True)
class RegisterPackingResourceMember:
    """Register-class contribution to one shared packing resource.

    Live register units are rounded up to |register_unit_count| groups, then
    each group consumes |resource_unit_count| units of the resource. Multiple
    members let a target describe register classes with different allocation
    granularities that compete for the same physical packing capacity.
    """

    register_class: str
    register_unit_count: int = 1
    resource_unit_count: int = 1


@dataclass(frozen=True, slots=True)
class RegisterPackingResource:
    """Instantaneous shared physical capacity used during Low scheduling."""

    # Stable diagnostic name for the shared physical resource.
    name: str
    # Member whose candidate domain spans the resource's complete capacity.
    capacity_register_class: str
    # Register-class views that consume the shared physical resource.
    members: tuple[RegisterPackingResourceMember, ...]


@dataclass(frozen=True, slots=True)
class PhysicalRegister:
    name: str
    atomic_units: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PhysicalRegisterView:
    """Ordered logical-unit view of an aggregate physical register.

    Atomic units describe storage aliasing and are intentionally unordered
    semantically. A view separately names the physical register implementing
    each logical unit so structural slices and concats preserve target-defined
    subregister order.
    """

    physical_register: str
    reg_class: str
    units: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RegisterPart:
    name: str
    reg_class: str
    mask: int


@dataclass(frozen=True, slots=True)
class RegClassAlt:
    reg_class: str | None
    flags: tuple[RegClassAltFlag, ...] = (RegClassAltFlag.PREFERRED,)
    # Required power-of-two base alignment in allocation units for this operand.
    unit_alignment: int = 1
    # Register part read or written when this alternative is selected, or None
    # when the whole register is accessed.
    register_part: str | None = None
    # Input storage remains live through result writes. None selects ordinary
    # read-before-write timing; zero applies in every execution mode, and a
    # positive size restricts the late read to that selected subgroup width.
    late_read_subgroup_size: int | None = None


@dataclass(frozen=True, slots=True)
class Operand:
    field_name: str
    role: OperandRole
    reg_alts: tuple[RegClassAlt, ...]
    flags: tuple[OperandFlag, ...] = ()
    unit_count: int = 1
    address_map_kind: OperandAddressMapKind = OperandAddressMapKind.DIRECT
    addressable_unit_count: int = 0
    address_state_slot: int = 0
    encoding_field_id: int = 0
    encoding_adapter_id: int = 0
    data_format_id: int = 0
    read_stage: int = 0
    ready_stage: int = 0
    read_event: str | None = None
    write_event: str | None = None
    # Logical handle effect; consuming transport uses structural Low operations.
    ownership: OwnershipEffect = OwnershipEffect.NONE


@dataclass(frozen=True, slots=True)
class ImmediateEncodingSlice:
    encoding_field_id: int
    source_bit_offset: int
    bit_count: int


@dataclass(frozen=True, slots=True)
class Immediate:
    field_name: str
    kind: ImmediateKind
    flags: tuple[ImmediateFlag, ...] = ()
    bit_width: int = 0
    value_step: int = 1
    encoding_field_id: int = 0
    # Physical bit offset when this immediate populates only a subfield of its
    # encoding field. None denotes whole-field ownership.
    encoding_field_bit_offset: int | None = None
    encoding_slices: tuple[ImmediateEncodingSlice, ...] = ()
    enum_domain: str | None = None
    encoding_id: int = 0
    signed_min: int = 0
    unsigned_max: int = 0
    default_value: int = 0


@dataclass(frozen=True, slots=True)
class EncodingFieldValue:
    encoding_field_id: int
    value: int


@dataclass(frozen=True, slots=True)
class AsmImmediate:
    field_name: str
    name: str | None = None


@dataclass(frozen=True, slots=True)
class NativeAsmValue:
    kind: NativeAsmValueKind
    field_name: str | None = None
    literal: str | None = None
    bit_width: int = 0
    target_format_id: int = 0


@dataclass(frozen=True, slots=True)
class AsmResultValueType:
    """Exact semantic result type reconstructed by target asm.

    A zero vector lane count denotes a scalar. A positive lane count denotes
    a static rank-1 vector of the same scalar element type.
    """

    element_type: ScalarTypeKind
    vector_lane_count: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.element_type, ScalarTypeKind):
            raise ValueError("asm result element type must be a ScalarTypeKind")
        if self.vector_lane_count < 0 or self.vector_lane_count > (2**16) - 1:
            raise ValueError("asm result vector lane count must fit u16")


@dataclass(frozen=True, slots=True)
class AsmOperandSegment:
    """Delimited group of operands in a compact Low asm form."""

    delimiter: AsmOperandSegmentDelimiter
    operands: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AsmForm:
    """Low assembly spelling over canonical packet values.

    Results and operands enumerate every explicit packet value in descriptor
    order. Operand segments may group that order but cannot permute or omit
    values. Implicit-state fields are not packet values. Native ISA spelling
    can independently reorder or omit fields through native_assembly_values.
    """

    mnemonic: str | None = None
    native_assembly_mnemonic: str | None = None
    results: tuple[str, ...] = ()
    operands: tuple[str, ...] = ()
    operand_segments: tuple[AsmOperandSegment, ...] = ()
    immediates: tuple[AsmImmediate, ...] = ()
    native_assembly_values: tuple[NativeAsmValue, ...] = ()
    result_value_types: tuple[AsmResultValueType | None, ...] = ()


@dataclass(frozen=True, slots=True)
class EnumValue:
    token: str
    value: int


@dataclass(frozen=True, slots=True)
class EnumDomain:
    name: str
    values: tuple[EnumValue, ...]


@dataclass(frozen=True, slots=True)
class Effect:
    kind: EffectKind
    memory_space: MemorySpace = MemorySpace.NONE
    scope_id: int = 0
    flags: tuple[EffectFlag, ...] = ()
    counter_id: int = 0
    width_bits: int = 0
    producer_event: str | None = None
    consumer_event: str | None = None

    @property
    def is_memory_access(self) -> bool:
        """Returns whether this read or write has a memory attachment."""

        return (
            self.kind in (EffectKind.READ, EffectKind.WRITE)
            and self.memory_space is not MemorySpace.NONE
        )


@dataclass(frozen=True, slots=True)
class StorageLease:
    kind: StorageLeaseKind
    attachment: StorageLeaseAttachment
    attachment_index: int
    unit_offset: int
    unit_count: int
    release_scope: StorageLeaseReleaseScope
    release_class_id: int
    release_class_name: str
    release_action_id: int
    release_action_name: str
    release_reason_id: int
    release_reason_name: str
    flags: tuple[StorageLeaseFlag, ...] = ()


@dataclass(frozen=True, slots=True)
class Constraint:
    kind: ConstraintKind
    lhs_operand_index: int
    rhs_operand_index: int | None = None
    flags: tuple[CEnum, ...] = ()


@dataclass(frozen=True, slots=True)
class OperandFormMatch:
    source_operand: str
    match_kind: OperandFormMatchKind
    match_i64: int = 0


@dataclass(frozen=True, slots=True)
class OperandForm:
    replacement_descriptor: str
    matches: tuple[OperandFormMatch, ...]
    immediate_action: OperandFormImmediateAction = OperandFormImmediateAction.NONE
    immediate_field: str | None = None
    immediate_source_operand: str | None = None

    def __post_init__(self) -> None:
        _validate_metadata_key("replacement descriptor", self.replacement_descriptor)
        if not self.matches:
            raise ValueError("operand form must have at least one match predicate")
        match_source_operands = {match.source_operand for match in self.matches}
        if len(match_source_operands) != len(self.matches):
            raise ValueError("operand form match predicates must use unique operands")
        if self.immediate_field is not None:
            _validate_metadata_key("immediate field", self.immediate_field)
        if self.immediate_action is OperandFormImmediateAction.NONE:
            if (
                self.immediate_field is not None
                or self.immediate_source_operand is not None
            ):
                raise ValueError(
                    "operand form without an immediate action must not name "
                    "immediate fields or sources"
                )
        elif self.immediate_field is None or self.immediate_source_operand is None:
            raise ValueError(
                "operand form immediate action must name an immediate field and source"
            )
        elif self.immediate_source_operand not in match_source_operands:
            raise ValueError(
                "operand form immediate source must name one matched source operand"
            )


@dataclass(frozen=True, slots=True)
class IssueUse:
    resource: str
    cycles: int
    units: int
    stage: int = 0
    kind: IssueUseKind = IssueUseKind.REQUIRED


@dataclass(frozen=True, slots=True)
class PressureDelta:
    reg_class: str
    delta: int


@dataclass(frozen=True, slots=True)
class Resource:
    name: str
    capacity_per_cycle: int
    kind: ResourceKind
    flags: tuple[ResourceFlag, ...] = ()
    contention_group_id: int = 0


@dataclass(frozen=True, slots=True)
class Hazard:
    kind: HazardKind
    resource: str | None = None
    counter_id: int | None = None
    target_id: int | None = None
    producer_stage: int = 0
    consumer_stage: int = 0
    distance: int = 0
    flags: tuple[CEnum, ...] = ()


@dataclass(frozen=True, slots=True)
class ScheduleClass:
    name: str
    latency_kind: LatencyKind
    model_quality: ModelQuality
    latency_cycles: int = 0
    schedule_distance_cycles: int = 0
    minimum_issue_separation_cycles: int = 1
    issue_uses: tuple[IssueUse, ...] = ()
    hazards: tuple[Hazard, ...] = ()
    flags: tuple[ScheduleClassFlag, ...] = ()
    pressure_deltas: tuple[PressureDelta, ...] = ()
    instruction_classes: tuple[InstructionClass, ...] = ()


@dataclass(frozen=True, slots=True)
class ScheduleModel:
    """Named machine scheduling behavior over one descriptor-set view."""

    key: str
    resources: tuple[Resource, ...]
    schedule_classes: tuple[ScheduleClass, ...]
    timing_events: tuple[TimingEvent, ...] = ()
    event_separations: tuple[EventSeparation, ...] = ()


@dataclass(frozen=True, slots=True)
class Descriptor:
    key: str
    mnemonic: str | None
    semantic_tag: str | None
    operands: tuple[Operand, ...]
    schedule_class: str
    op_kind: DescriptorOpKind = DescriptorOpKind.OP
    schedule_alternatives: tuple[str, ...] = ()
    immediates: tuple[Immediate, ...] = ()
    encoding_field_values: tuple[EncodingFieldValue, ...] = ()
    asm_forms: tuple[AsmForm, ...] = ()
    asm_surface: DescriptorAsmSurface = DescriptorAsmSurface.AUTHORABLE
    asm_surface_reason: str = ""
    effects: tuple[Effect, ...] = ()
    constraints: tuple[Constraint, ...] = ()
    storage_leases: tuple[StorageLease, ...] = ()
    feature_mask_words: tuple[int, ...] = ()
    encoding_format_id: int = 0
    encoding_id: int = 0
    # Fixed native instruction size, when known. Used only during generation
    # to admit size-preserving operand alternatives; not emitted into C rows.
    encoding_byte_count: int | None = None
    flags: tuple[DescriptorFlag, ...] = ()
    instruction_classes: tuple[InstructionClass, ...] = ()
    operand_forms: tuple[OperandForm, ...] = ()
    category: DescriptorCategory | None = None
    # Low register types fully specify both views of this unary bitcast.
    typed_bitcast: bool = False


@dataclass(frozen=True, slots=True)
class DescriptorSet:
    key: str
    # Catalog identity for the model stored in the inline resource and
    # schedule-class fields. Inline storage grants no selection priority;
    # target configs select every model by its exact catalog key.
    inline_schedule_model_key: str
    target_key: str | None
    feature_key: str | None
    c_header_path: Path
    c_source_path: Path
    header_guard: str
    public_header: str
    function_name: str
    c_table_prefix: str
    c_enum_prefix: str
    generator_version: int
    # Live declarations in class ID order. Views and retired slots can be sparse.
    reg_classes: tuple[RegClass, ...]
    resources: tuple[Resource, ...]
    schedule_classes: tuple[ScheduleClass, ...]
    descriptors: tuple[Descriptor, ...]
    # Optional names for wire formats and their shared immediate readers.
    encoding_formats: type[IntEnum] | None = field(kw_only=True, default=None)
    # First descriptor indexed by source key for contract lookup.
    _descriptors_by_key: Mapping[str, Descriptor] = field(
        init=False, repr=False, compare=False, hash=False
    )
    # Retired IDs stay allocated even when the last class in a table retires.
    reserved_reg_class_ids: tuple[int, ...] = field(kw_only=True, default=())
    # Names and numbered slots for the same classes in every consumer.
    reg_class_ids: Mapping[str, int] = field(init=False, repr=False, compare=False)
    # A feature subset or a retired class can leave a slot empty.
    reg_class_slots: tuple[RegClass | None, ...] = field(
        init=False, repr=False, compare=False
    )
    # Dense target-table storage ordinal shared by views over the same tables.
    descriptor_set_ordinal: int | None = None
    physical_registers: tuple[PhysicalRegister, ...] = ()
    physical_register_views: tuple[PhysicalRegisterView, ...] = ()
    register_packing_resources: tuple[RegisterPackingResource, ...] = ()
    register_parts: tuple[RegisterPart, ...] = ()
    timing_events: tuple[TimingEvent, ...] = ()
    event_separations: tuple[EventSeparation, ...] = ()
    schedule_models: tuple[ScheduleModel, ...] = ()
    enum_domains: tuple[EnumDomain, ...] = ()
    categories: tuple[DescriptorCategory, ...] = ()
    default_category: DescriptorCategory | None = None
    requires_explicit_asm_surface: bool = False
    supported_target_contract_keys: tuple[str, ...] = ()
    supports_native_scheduling: bool = False
    # Function bodies must use structured regions instead of explicit CFG.
    requires_structured_control_flow: bool = False
    # The emitter places referenced read-only data alongside each function.
    requires_function_data_layout: bool = False

    def __post_init__(self) -> None:
        classes: dict[int, RegClass | None] = dict.fromkeys(self.reserved_reg_class_ids)
        if len(classes) != len(self.reserved_reg_class_ids):
            raise ValueError(f"DescriptorSet '{self.key}': duplicate reserved class ID")
        class_ids: dict[str, int] = {}
        for row in self.reg_classes:
            if row.name in class_ids:
                raise ValueError(
                    f"DescriptorSet '{self.key}': duplicate register class '{row.name}'"
                )
            if row.class_id in classes:
                previous = classes[row.class_id]
                owner = f"assigned to '{previous.name}'" if previous else "reserved"
                raise ValueError(
                    f"DescriptorSet '{self.key}': register class ID {row.class_id} "
                    f"for '{row.name}' is already {owner}"
                )
            classes[row.class_id] = row
            class_ids[row.name] = row.class_id
        for class_id in classes:
            if not isinstance(class_id, int) or not 0 <= class_id < 0xFFFF:
                raise ValueError(
                    f"DescriptorSet '{self.key}': invalid register class ID {class_id}"
                )
        slots = tuple(classes.get(i) for i in range(max(classes, default=-1) + 1))
        object.__setattr__(
            self, "reg_classes", tuple(row for row in slots if row is not None)
        )
        object.__setattr__(self, "reg_class_slots", slots)
        object.__setattr__(self, "reg_class_ids", MappingProxyType(class_ids))

        descriptors_by_key: dict[str, Descriptor] = {}
        for descriptor in self.descriptors:
            descriptors_by_key.setdefault(descriptor.key, descriptor)
        object.__setattr__(
            self, "_descriptors_by_key", MappingProxyType(descriptors_by_key)
        )

        canonical_target_contract_keys = tuple(
            sorted(set(self.supported_target_contract_keys))
        )
        if self.supported_target_contract_keys != canonical_target_contract_keys:
            raise ValueError(
                f"DescriptorSet '{self.key}': supported target contract keys "
                "must be sorted and unique"
            )
        if len(self.supported_target_contract_keys) > (2**16) - 1:
            raise ValueError(
                f"DescriptorSet '{self.key}': supported target contract count "
                "does not fit the generated u16 table field"
            )
        descriptor_set_stable_id = descriptor_stable_id(self.key)
        supported_target_contract_stable_ids: set[int] = set()
        for target_contract_key in self.supported_target_contract_keys:
            _validate_metadata_key("target contract", target_contract_key)
            if target_contract_key == self.key:
                raise ValueError(
                    f"DescriptorSet '{self.key}': support for its own target "
                    "contract is implicit"
                )
            target_contract_stable_id = descriptor_stable_id(target_contract_key)
            if target_contract_stable_id == descriptor_set_stable_id:
                raise ValueError(
                    f"DescriptorSet '{self.key}': supported target contract "
                    f"'{target_contract_key}' has the same stable ID"
                )
            if target_contract_stable_id in supported_target_contract_stable_ids:
                raise ValueError(
                    f"DescriptorSet '{self.key}': supported target contract "
                    f"'{target_contract_key}' has a colliding stable ID"
                )
            supported_target_contract_stable_ids.add(target_contract_stable_id)
        _validate_metadata_key("schedule model", self.inline_schedule_model_key)
        schedule_model_keys = tuple(model.key for model in self.schedule_models)
        if schedule_model_keys != tuple(sorted(set(schedule_model_keys))):
            raise ValueError(
                f"DescriptorSet '{self.key}': schedule model keys must be "
                "sorted and unique"
            )
        if len(self.schedule_models) >= (2**16) - 1:
            raise ValueError(
                f"DescriptorSet '{self.key}': schedule model catalog does not "
                "fit the generated u16 table field"
            )
        schedule_model_stable_ids = {
            schedule_model_stable_id(self.inline_schedule_model_key)
        }
        for model in self.schedule_models:
            _validate_metadata_key("schedule model", model.key)
            stable_id = schedule_model_stable_id(model.key)
            if stable_id in schedule_model_stable_ids:
                raise ValueError(
                    f"DescriptorSet '{self.key}': schedule model '{model.key}' "
                    "duplicates or collides with another catalog key"
                )
            schedule_model_stable_ids.add(stable_id)
        if (
            self.default_category is not None
            and self.default_category not in self.categories
        ):
            raise ValueError(
                f"DescriptorSet '{self.key}': default_category "
                f"'{self.default_category.key}' is not declared in categories"
            )
        for descriptor in self.descriptors:
            if (
                descriptor.category is not None
                and self.categories
                and descriptor.category not in self.categories
            ):
                raise ValueError(
                    f"DescriptorSet '{self.key}': descriptor "
                    f"'{descriptor.key}' category '{descriptor.category.key}' "
                    "is not declared in categories"
                )

    def reg_class_by_id(self, class_id: int) -> RegClass | None:
        """Returns the active class at its permanent ID, if present."""
        if 0 <= class_id < len(self.reg_class_slots):
            return self.reg_class_slots[class_id]
        return None

    def descriptor_by_key(self, key: str) -> Descriptor | None:
        """Returns the first descriptor with `key`, if present."""

        return self._descriptors_by_key.get(key)


def target_relative_name(target_key: str | None, name: str) -> str:
    """Returns `name` relative to its target namespace when it is under one."""

    if not target_key:
        return name
    prefix = f"{target_key}."
    if name.startswith(prefix):
        return name.removeprefix(prefix)
    return name


def descriptor_set_relative_name(descriptor_set: DescriptorSet, name: str) -> str:
    """Returns `name` relative to `descriptor_set`'s target namespace."""

    return target_relative_name(descriptor_set.target_key, name)
