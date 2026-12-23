# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE2 core Low descriptors projected from owned machine and schedule data.

Every descriptor binds one concrete AIE2 physical instruction form (or one
register-bank selection of a form whose itinerary depends on operand banks) to
its machine operands, immediates, physical constraints, timing, issue facts,
and native encoding fields. The semantic vocabulary is the owned physical form
name, normalized to lowercase; no AIE2P descriptor row or unsupported feature
is imported.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from types import MappingProxyType

from loom.target.arch.amd.xdna.aie.descriptor import (
    RegisterEvent,
    event_separations,
    immediate_descriptor,
    pipeline_issue_uses,
    schedule_latency,
)
from loom.target.arch.amd.xdna.aie.machine import (
    MachineForm,
    MachineOperand,
    MachineOperandKind,
    RegisterLayout,
    has_property,
)
from loom.target.arch.amd.xdna.aie.schedule import (
    NO_ITINERARY,
    Itinerary,
    MemoryCycles,
    bypass_class,
    itinerary_payload,
)
from loom.target.arch.amd.xdna.aie2 import core_itineraries
from loom.target.arch.amd.xdna.aie2.core_encoding_data import CORE_ENCODING_TABLE
from loom.target.arch.amd.xdna.aie2.core_itineraries import schedule_variants
from loom.target.arch.amd.xdna.aie2.core_machine_data import (
    CORE_IMPLICIT_OPERANDS,
    CORE_MACHINE_TABLE,
    CORE_REGISTER_ENCODINGS,
    DIMENSION_FIELDS,
    RESERVED_STICKY_STATUS_REGISTERS,
    STACK_RECIPES,
    STACK_SPILLABLE_CLASSES,
)
from loom.target.arch.amd.xdna.aie2.core_schedule_data import CORE_SCHEDULE_TABLE
from loom.target.low_descriptors import (
    AsmForm,
    AsmImmediate,
    Constraint,
    ConstraintKind,
    Descriptor,
    DescriptorFlag,
    DescriptorOpKind,
    DescriptorSet,
    Effect,
    EffectFlag,
    EffectKind,
    Immediate,
    InstructionClass,
    IssueUse,
    LatencyKind,
    MemorySpace,
    ModelQuality,
    Operand,
    OperandFlag,
    OperandRole,
    PhysicalRegister,
    RegClass,
    RegClassAlt,
    RegClassAltFlag,
    RegClassFlag,
    RegisterPart,
    Resource,
    ResourceKind,
    ScheduleClass,
    ScheduleClassFlag,
    SpillSlotSpace,
    TimingEvent,
)

_TARGET_KEY = "amd.xdna.aie2"
_DESCRIPTOR_SET_KEY = f"{_TARGET_KEY}.core"

_MACHINE_CLASSES = {row.name: row for row in CORE_MACHINE_TABLE.register_classes}
_MACHINE_ADAPTERS = {row.name: row for row in CORE_MACHINE_TABLE.register_adapters}
_MACHINE_REGISTERS = {row.name: row for row in CORE_MACHINE_TABLE.physical_registers}
_MACHINE_IMMEDIATES = {row.name: row for row in CORE_MACHINE_TABLE.immediates}
_MACHINE_FORMS = {row.name: row for row in CORE_MACHINE_TABLE.forms}
_INSTRUCTION_ENCODINGS = {row.name: row for row in CORE_ENCODING_TABLE.instructions}
_INSTRUCTION_IDS = {
    row.name: ordinal
    for ordinal, row in enumerate(
        sorted(CORE_ENCODING_TABLE.instructions, key=lambda item: item.name),
        start=1,
    )
}
_IMMEDIATE_IDS = {
    row.name: ordinal
    for ordinal, row in enumerate(
        sorted(CORE_MACHINE_TABLE.immediates, key=lambda item: item.name),
        start=1,
    )
}


# Native operand-adapter classes with mixed atomic-unit widths have no single
# Low storage class. They are encoding-only domains; descriptors split them
# into the concrete uniform storage banks before allocating Low operands.
_NON_STORAGE_MACHINE_CLASSES = frozenset(("mMvAMWQDst", "mMvAMWQSrc"))

_UNSPILLABLE_FLAGS = (RegClassFlag.UNSPILLABLE,)


def _low_class_name(machine_class: str) -> str:
    return f"{_TARGET_KEY}.{machine_class.lower()}"


def _special_low_class_name(bank: str) -> str:
    return f"{_TARGET_KEY}.{bank.lower()}"


def _state_low_class_name(register_name: str) -> str:
    return f"{_TARGET_KEY}.state.{register_name.lower()}"


# Every native class except encoding-only mixed-width roles is already a
# uniform explicit physical-register domain with a single allocation unit per
# operand. Keep that direct storage mapping rather than aliasing it through a
# different layout or unit-count model.
_LOW_CLASS_NAME_BY_MACHINE = {
    name: _low_class_name(name)
    for name in _MACHINE_CLASSES
    if name not in _NON_STORAGE_MACHINE_CLASSES
}

# Native itinerary rules partition scalar destination operands into explicit
# leftover banks that are not separate machine classes. Give each one a
# stable Low class over the same physical register names.
_BANK_LOW_CLASS_NAMES: dict[str, str] = {}
_SPECIAL_BANK_LAYOUT = RegisterLayout(32, 32, 32, 32)
for _bank_name in core_itineraries._EXPLICIT_BANKS:
    _BANK_LOW_CLASS_NAMES[_bank_name] = _special_low_class_name(_bank_name)
for _bank_values in core_itineraries._BANKS.values():
    for _bank_name in _bank_values:
        if _bank_name in _LOW_CLASS_NAME_BY_MACHINE:
            _BANK_LOW_CLASS_NAMES.setdefault(
                _bank_name, _LOW_CLASS_NAME_BY_MACHINE[_bank_name]
            )
        elif _bank_name in _BANK_LOW_CLASS_NAMES:
            continue
        elif _bank_name in core_itineraries._EXPLICIT_BANKS:
            _BANK_LOW_CLASS_NAMES[_bank_name] = _special_low_class_name(_bank_name)
        else:
            raise ValueError(
                f"AIE2 schedule bank '{_bank_name}' has no Low storage class"
            )


def _low_class_for_bank(bank_name: str) -> str:
    try:
        return _BANK_LOW_CLASS_NAMES[bank_name]
    except KeyError as exc:
        raise ValueError(f"unknown AIE2 schedule bank {bank_name!r}") from exc


def _operand_machine_class(operand: MachineOperand) -> str:
    if operand.kind is MachineOperandKind.REGISTER_CLASS:
        return operand.type_name
    if operand.kind is MachineOperandKind.REGISTER_ADAPTER:
        return _MACHINE_ADAPTERS[operand.type_name].register_class
    raise ValueError(f"{operand.name}: immediate has no register class")


def _default_low_class_for_operand(operand: MachineOperand) -> str:
    if operand.kind is MachineOperandKind.IMMEDIATE:
        raise ValueError(f"{operand.name}: immediate has no Low storage class")
    machine_class = _operand_machine_class(operand)
    if machine_class in _LOW_CLASS_NAME_BY_MACHINE:
        return _LOW_CLASS_NAME_BY_MACHINE[machine_class]
    if machine_class in _BANK_LOW_CLASS_NAMES:
        return _BANK_LOW_CLASS_NAMES[machine_class]
    raise ValueError(
        f"{operand.name}: machine class {machine_class!r} has no Low storage class"
    )


# --- Register parts -------------------------------------------------------

_DIMENSION_PART_PATHS: dict[str, tuple[tuple[str, ...], ...]] = {}
_REGISTER_PARTS: list[RegisterPart] = []
_REGISTER_PART_PATHS: dict[str, tuple[tuple[str, ...], ...]] = {}


def _add_register_parts() -> None:
    for machine_class_name, fields in DIMENSION_FIELDS.items():
        reg_class = _LOW_CLASS_NAME_BY_MACHINE[machine_class_name]
        paths = tuple(tuple(path) for _, path, _ in fields)
        _DIMENSION_PART_PATHS[reg_class] = paths
        mask_count = len(fields)
        for index, (name, _, _) in enumerate(fields):
            _REGISTER_PARTS.append(
                RegisterPart(f"{reg_class}.{name}", reg_class, 1 << index)
            )
            if index:
                _REGISTER_PARTS.append(
                    RegisterPart(
                        f"{reg_class}.before.{name}", reg_class, (1 << index) - 1
                    )
                )
        _REGISTER_PARTS.append(
            RegisterPart(
                f"{reg_class}.after.{fields[-1][0]}",
                reg_class,
                (1 << mask_count) - 2,
            )
        )
        _REGISTER_PARTS.append(
            RegisterPart(f"{reg_class}.state", reg_class, (1 << mask_count) - 1)
        )
        counts_mask = 0
        for index, (name, _, _) in enumerate(fields):
            if name.endswith("count"):
                counts_mask |= 1 << index
        if counts_mask:
            _REGISTER_PARTS.append(
                RegisterPart(f"{reg_class}.counts", reg_class, counts_mask)
            )
        _REGISTER_PART_PATHS[reg_class] = paths

    for recipe in STACK_RECIPES:
        if recipe.register_class in DIMENSION_FIELDS:
            continue
        if len(recipe.components) <= 1:
            continue
        reg_class = _LOW_CLASS_NAME_BY_MACHINE[recipe.register_class]
        if reg_class in _REGISTER_PART_PATHS:
            raise ValueError(f"{recipe.name}: duplicate register-part recipe")
        paths = tuple(component.subregisters for component in recipe.components)
        if any(not path for path in paths):
            raise ValueError(f"{recipe.name}: stack component lacks a subregister path")
        _REGISTER_PART_PATHS[reg_class] = paths
        for index, component in enumerate(recipe.components):
            if not component.name:
                raise ValueError(f"{recipe.name}: composite component lacks a name")
            _REGISTER_PARTS.append(
                RegisterPart(f"{reg_class}.{component.name}", reg_class, 1 << index)
            )


_add_register_parts()
_REGISTER_PARTS_TUPLE = tuple(_REGISTER_PARTS)
_REGISTER_PART_BY_NAME = {part.name: part for part in _REGISTER_PARTS_TUPLE}

_FULL_REGISTER_PART_MASKS: dict[str, int] = {}
for _part in _REGISTER_PARTS_TUPLE:
    _FULL_REGISTER_PART_MASKS[_part.reg_class] = (
        _FULL_REGISTER_PART_MASKS.get(_part.reg_class, 0) | _part.mask
    )

# Every Low physical register name in descriptor insertion order.
_PHYSICAL_REGISTERS = tuple(
    PhysicalRegister(row.name, row.atomic_units)
    for row in CORE_MACHINE_TABLE.physical_registers
)

# Implicit architectural state registers that have no singleton machine class.
_IMPLICIT_SPECIAL_LAYOUTS = {
    "DP": "eSpecial20",
    "SP": "eSpecial20",
    "lr": "eSpecial20",
    "CORE_ID": "eSpecial20",
}
_DEFAULT_IMPLICIT_LAYOUT = _MACHINE_CLASSES["eR"].layout


def _implicit_register_layout(register_name: str) -> RegisterLayout:
    singleton = [
        row
        for row in CORE_MACHINE_TABLE.register_classes
        if row.candidates == (register_name,)
    ]
    if singleton:
        return singleton[0].layout
    layout_source = _IMPLICIT_SPECIAL_LAYOUTS.get(register_name)
    if layout_source is not None:
        return _MACHINE_CLASSES[layout_source].layout
    return _DEFAULT_IMPLICIT_LAYOUT


_IMPLICIT_REGISTER_NAMES = tuple(
    sorted(
        {
            operand.register_name
            for operands in CORE_IMPLICIT_OPERANDS.values()
            for operand in operands
        }
    )
)
_IMPLICIT_STATE_CLASS_BY_REGISTER = {
    name: _state_low_class_name(name) for name in _IMPLICIT_REGISTER_NAMES
}


@dataclass(frozen=True, slots=True)
class _ClassDefinition:
    name: str
    layout: RegisterLayout
    candidates: tuple[str, ...]
    spillable: bool
    private: bool = False


def _class_definitions() -> tuple[_ClassDefinition, ...]:
    definitions: list[_ClassDefinition] = []
    for machine_class_name, low_name in _LOW_CLASS_NAME_BY_MACHINE.items():
        machine_class = _MACHINE_CLASSES[machine_class_name]
        definitions.append(
            _ClassDefinition(
                name=low_name,
                layout=machine_class.layout,
                candidates=machine_class.candidates,
                spillable=machine_class_name in STACK_SPILLABLE_CLASSES,
            )
        )
    for bank_name, low_name in sorted(_BANK_LOW_CLASS_NAMES.items()):
        if bank_name not in core_itineraries._EXPLICIT_BANKS:
            continue
        candidates = core_itineraries._EXPLICIT_BANKS[bank_name]
        if not candidates:
            raise ValueError(f"{bank_name}: empty explicit register bank")
        if any(name not in _MACHINE_REGISTERS for name in candidates):
            raise ValueError(f"{bank_name}: unknown register in explicit bank")
        definitions.append(
            _ClassDefinition(
                name=low_name,
                layout=_SPECIAL_BANK_LAYOUT,
                candidates=tuple(candidates),
                spillable=False,
            )
        )
    for register_name in _IMPLICIT_REGISTER_NAMES:
        if register_name not in _MACHINE_REGISTERS:
            raise ValueError(f"implicit register {register_name!r} is not physical")
        definitions.append(
            _ClassDefinition(
                name=_IMPLICIT_STATE_CLASS_BY_REGISTER[register_name],
                layout=_implicit_register_layout(register_name),
                candidates=(register_name,),
                spillable=False,
                private=True,
            )
        )
    definitions.sort(key=lambda row: row.name)
    names = [row.name for row in definitions]
    if len(names) != len(set(names)):
        raise ValueError("AIE2 Low register class names collide")
    return tuple(definitions)


_CLASS_DEFINITIONS = _class_definitions()
_REG_CLASSES = tuple(
    RegClass(
        class_id=class_id,
        name=row.name,
        alloc_unit_bits=row.layout.register_size_bits,
        spill_unit_bits=row.layout.spill_size_bits,
        spill_min_alignment=(row.layout.spill_alignment_bits + 7) // 8,
        spill_max_alignment=(row.layout.spill_alignment_bits + 7) // 8,
        spill_slot_space=(
            SpillSlotSpace.PRIVATE if row.private else SpillSlotSpace.STACK
        ),
        flags=(
            RegClassFlag.PHYSICAL,
            *(_UNSPILLABLE_FLAGS if not row.spillable else ()),
            RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
        ),
        target_bank_id=class_id + 1,
        full_register_part_mask=_FULL_REGISTER_PART_MASKS.get(row.name, 0x1),
        physical_registers=row.candidates,
    )
    for class_id, row in enumerate(_CLASS_DEFINITIONS)
)
_CLASS_BY_NAME = {row.name: row for row in _REG_CLASSES}
_CLASS_BITS_BY_NAME = {row.name: row.alloc_unit_bits for row in _REG_CLASSES}


# --- Scheduling facts -----------------------------------------------------


_CANONICAL_ITINERARY_NAMES: dict[tuple[object, ...], str] = {
    itinerary_payload(NO_ITINERARY): NO_ITINERARY.name
}
for _itinerary in CORE_SCHEDULE_TABLE.itineraries:
    _CANONICAL_ITINERARY_NAMES.setdefault(
        itinerary_payload(_itinerary), _itinerary.name
    )


_SLOT_RESOURCE_KINDS = {
    slot: ResourceKind.PIPELINE
    for slot in sorted(
        {instruction.slot for instruction in CORE_ENCODING_TABLE.instructions}
    )
}


def _slot_resource_name(slot: str) -> str:
    return f"{_TARGET_KEY}.slot.{slot}"


def _pipeline_resource_name(resource: str) -> str:
    return f"{_TARGET_KEY}.pipeline.{resource.lower()}"


def _bundle_exclusion_resource_name(slots: tuple[str, ...]) -> str:
    return f"{_TARGET_KEY}.bundle.exclusion.{'.'.join(slots)}"


def _bundle_slot_exclusions() -> tuple[tuple[str, ...], ...]:
    extendable: set[frozenset[str]] = set()
    for signature in CORE_ENCODING_TABLE.index_bundle_formats():
        ordered = tuple(sorted(signature))
        for subset_count in range(1, len(ordered) + 1):
            for subset in combinations(ordered, subset_count):
                extendable.add(frozenset(subset))
    slots = tuple(_SLOT_RESOURCE_KINDS)
    result = []
    for slot_count in range(2, len(slots) + 1):
        for candidate in combinations(slots, slot_count):
            signature = frozenset(candidate)
            if signature in extendable:
                continue
            if all(
                frozenset(subset) in extendable
                for subset in combinations(candidate, slot_count - 1)
            ):
                result.append(candidate)
    return tuple(result)


_BUNDLE_SLOT_EXCLUSIONS = _bundle_slot_exclusions()
_RESOURCES = (
    *(
        Resource(_slot_resource_name(slot), 1, kind)
        for slot, kind in sorted(_SLOT_RESOURCE_KINDS.items())
    ),
    *(
        Resource(
            _bundle_exclusion_resource_name(slots),
            len(slots) - 1,
            ResourceKind.PIPELINE,
        )
        for slots in _BUNDLE_SLOT_EXCLUSIONS
    ),
    *(
        Resource(_pipeline_resource_name(resource), 1, ResourceKind.PIPELINE)
        for resource in CORE_SCHEDULE_TABLE.resources
    ),
)


def _register_event_name(access: str, cycle: int, bypass: str | None) -> str:
    bypass_segment = bypass.lower() if bypass is not None else "none"
    return f"{_TARGET_KEY}.operand.{access}.c{cycle}.{bypass_segment}"


def _register_timing(
    itinerary: Itinerary, ordinal: int, access: str
) -> tuple[int, str]:
    cycle = itinerary.operand_cycles[ordinal]
    return cycle, _register_event_name(access, cycle, bypass_class(itinerary, ordinal))


_REGISTER_ENDPOINTS = {
    (cycle, bypass_class(itinerary, index)): (itinerary, index)
    for itinerary in CORE_SCHEDULE_TABLE.itineraries
    for index, cycle in enumerate(itinerary.operand_cycles)
}
_REGISTER_EVENTS = {
    _register_event_name(access, *endpoint): RegisterEvent(access, itinerary, index)
    for access in ("read", "write", "sticky_update")
    for endpoint, (itinerary, index) in _REGISTER_ENDPOINTS.items()
}


def _memory_event_name(access: str, memory: MemoryCycles) -> str:
    cycle_segment = "_".join(str(cycle) for cycle in memory.cycles)
    return f"{_TARGET_KEY}.memory.{access}.c{cycle_segment}"


def _schedule_flags(form: MachineForm) -> tuple[ScheduleClassFlag, ...]:
    result = []
    if has_property(form, "mayLoad"):
        result.append(ScheduleClassFlag.MAY_LOAD)
    if has_property(form, "mayStore"):
        result.append(ScheduleClassFlag.MAY_STORE)
    if has_property(form, "isCall") or (form.control_flow_kind or "").startswith(
        "call_"
    ):
        result.append(ScheduleClassFlag.MAY_CALL)
    if form.control_flow_kind is not None:
        result.append(ScheduleClassFlag.CONTROL)
    return tuple(result)


def _instruction_classes(
    form: MachineForm, instruction: InstructionClass | None = None
) -> tuple[InstructionClass, ...]:
    if has_property(form, "mayLoad") or has_property(form, "mayStore"):
        return (InstructionClass.LOCAL_MEMORY,)
    if form.control_flow_kind is not None:
        return (InstructionClass.CONTROL,)
    if form.name.startswith("NOP"):
        return (InstructionClass.CONTROL,)
    is_vector = any(
        _MACHINE_CLASSES[_operand_machine_class(operand)].layout.register_size_bits
        >= 128
        for operand in (*form.outputs, *form.inputs)
        if operand.kind is not MachineOperandKind.IMMEDIATE
    )
    result = [InstructionClass.VECTOR_ALU if is_vector else InstructionClass.SCALAR_ALU]
    if has_property(form, "isMoveImm") or form.name.startswith(("MOV", "VMOV")):
        result.append(InstructionClass.REGISTER_MOVE)
    return tuple(result)


def _schedule_issue_uses(form_name: str, itinerary: Itinerary) -> tuple[IssueUse, ...]:
    slot = _INSTRUCTION_ENCODINGS[form_name].slot
    return (
        IssueUse(_slot_resource_name(slot), 1, 1),
        *(
            IssueUse(_bundle_exclusion_resource_name(exclusion), 1, 1)
            for exclusion in _BUNDLE_SLOT_EXCLUSIONS
            if slot in exclusion
        ),
        *pipeline_issue_uses(itinerary, _pipeline_resource_name),
    )


def _schedule_class(form: MachineForm, itinerary: Itinerary) -> ScheduleClass:
    flags = _schedule_flags(form)
    instruction_classes = _instruction_classes(form)
    slot = _INSTRUCTION_ENCODINGS[form.name].slot
    canonical_itinerary = _CANONICAL_ITINERARY_NAMES[
        itinerary_payload(itinerary)
    ].lower()
    qualifiers = (
        slot,
        *(flag.name.lower() for flag in flags),
        *(row.name.lower() for row in instruction_classes),
    )
    name = ".".join(
        (
            _TARGET_KEY,
            "schedule",
            canonical_itinerary,
            *qualifiers,
        )
    )
    issue_uses = _schedule_issue_uses(form.name, itinerary)
    implicit_def_start = len(form.outputs) + len(form.inputs)
    definition_cycles = (
        *itinerary.operand_cycles[: len(form.outputs)],
        *itinerary.operand_cycles[
            implicit_def_start : implicit_def_start + len(form.implicit_defs)
        ],
    )
    return ScheduleClass(
        name,
        LatencyKind.EXACT,
        ModelQuality.EXACT,
        latency_cycles=schedule_latency(itinerary, issue_uses),
        minimum_issue_separation_cycles=max((1, *definition_cycles)),
        issue_uses=issue_uses,
        flags=flags,
        instruction_classes=instruction_classes,
    )


# --- Descriptor projection ------------------------------------------------


def _field_placement(field) -> int:
    """Returns the primary placement of a register field.

    Most register fields are contiguous. A small number of AIE2 vector forms
    place a register encoding in two disjoint bit ranges; the target encoder
    retains every range from the owned encoding table and uses this primary
    placement for Low's single-field descriptor contract.
    """
    if len(field.ranges) == 1:
        return field.placement
    return field.ranges[0].placement


def _memory_width_bits(form: MachineForm) -> int:
    name = form.name
    if name.startswith(("VLDA_", "VLDB_", "VST_")):
        if "_128" in name:
            return 128
        if "_dmw_" in name:
            return 256
        if "_dmx_" in name:
            return 512
    if name.startswith(("LDA_", "ST_")):
        for width in (8, 16):
            if f"_{'SU'[0]}{width}" in name or f"_S{width}" in name:
                return width
            if f"_U{width}" in name:
                return width
    width = 0
    for operand in (*form.outputs, *form.inputs):
        if operand.kind is MachineOperandKind.IMMEDIATE:
            continue
        width = max(
            width,
            _MACHINE_CLASSES[_operand_machine_class(operand)].layout.register_size_bits,
        )
    return width


def _effects(
    form: MachineForm,
    itinerary: Itinerary,
) -> tuple[Effect, ...]:
    result: list[Effect] = []
    has_memory = has_property(form, "mayLoad") or has_property(form, "mayStore")
    if has_memory != (itinerary.memory is not None):
        raise ValueError(
            f"{form.name}: memory properties disagree with itinerary {itinerary.name}"
        )
    if itinerary.memory is not None:
        width = _memory_width_bits(form)
        if width == 0:
            raise ValueError(f"{form.name}: memory form has no payload width")
        if has_property(form, "mayLoad"):
            event = _memory_event_name("read", itinerary.memory)
            result.append(
                Effect(
                    EffectKind.READ,
                    MemorySpace.WORKGROUP,
                    flags=(EffectFlag.DEPENDENCY,),
                    width_bits=width,
                    producer_event=event,
                    consumer_event=event,
                )
            )
        if has_property(form, "mayStore"):
            event = _memory_event_name("write", itinerary.memory)
            result.append(
                Effect(
                    EffectKind.WRITE,
                    MemorySpace.WORKGROUP,
                    flags=(EffectFlag.DEPENDENCY,),
                    width_bits=width,
                    producer_event=event,
                    consumer_event=event,
                )
            )
    if form.control_flow_kind is not None:
        result.append(Effect(EffectKind.CONTROL))
    if any("SEMAPHORE" in stage.resources for stage in itinerary.stages):
        result.append(Effect(EffectKind.BARRIER, MemorySpace.WORKGROUP))
    return tuple(result)


def _is_allocation_move_form(form_name: str) -> bool:
    return form_name.startswith(
        (
            "MOV_D",
            "MOV_mv_scl",
            "VMOV_D",
            "VMOV_mv_w",
            "VMOV_mv_x",
            "VMOV_mv_cm",
        )
    )


def _operand_encoding_adapter_id(operand: MachineOperand) -> int:
    if operand.kind is MachineOperandKind.REGISTER_ADAPTER:
        return CORE_REGISTER_ENCODINGS.base(operand.type_name)
    return 0


def _build_descriptor(
    form: MachineForm,
    itinerary: Itinerary,
    banks: tuple[tuple[int, str], ...],
) -> Descriptor:
    encoding = _INSTRUCTION_ENCODINGS[form.name]
    fields = {field.name: field for field in encoding.fields}
    bank_by_ordinal = dict(banks)
    bank_names = tuple(bank for _, bank in banks)

    outputs = list(form.outputs)
    inputs = list(form.inputs)
    original_operands = (*outputs, *inputs)

    # A 2D/3D address update rewrites the count fields of the modifier input.
    # Expose one tied aggregate result for the count fields rather than an
    # unencoded independent output per count.
    count_outputs = tuple(
        operand
        for operand in outputs
        if operand.name in ("count_out", "count_lo_out", "count_hi_out")
    )
    mod_input = next((operand for operand in inputs if operand.name == "mod"), None)
    aggregate_update: tuple[str, tuple[str, ...], str] | None = None
    if count_outputs:
        if mod_input is None:
            raise ValueError(f"{form.name}: count outputs require a modifier input")
        if mod_input.type_name not in DIMENSION_FIELDS:
            raise ValueError(
                f"{form.name}: modifier class {mod_input.type_name!r} has no "
                "register parts"
            )
        group = tuple(operand.name for operand in count_outputs)
        leader = group[0]
        aggregate_update = (mod_input.name, group, leader)
        if any(operand.name in fields for operand in count_outputs):
            raise ValueError(f"{form.name}: count outputs must be unencoded")
    omitted_output_names = (
        set(aggregate_update[1][1:]) if aggregate_update is not None else set()
    )

    operands: list[Operand] = []
    operand_index_by_field: dict[str, int] = {}

    def append_operand(operand: Operand) -> None:
        if operand.field_name in operand_index_by_field:
            raise ValueError(
                f"{form.name}: duplicate descriptor field {operand.field_name!r}"
            )
        operand_index_by_field[operand.field_name] = len(operands)
        operands.append(operand)

    for output_ordinal, output in enumerate(outputs):
        if output.name in omitted_output_names:
            continue
        register_part: str | None = None
        if aggregate_update is not None and output.name == aggregate_update[2]:
            storage_class = _LOW_CLASS_NAME_BY_MACHINE[mod_input.type_name]
            register_part = f"{storage_class}.counts"
        elif output_ordinal in bank_by_ordinal:
            storage_class = _low_class_for_bank(bank_by_ordinal[output_ordinal])
        else:
            storage_class = _default_low_class_for_operand(output)
        field = fields.get(output.name)
        cycle, event = _register_timing(itinerary, output_ordinal, "write")
        append_operand(
            Operand(
                field_name=output.name,
                role=OperandRole.RESULT,
                reg_alts=(RegClassAlt(storage_class, register_part=register_part),),
                unit_count=1,
                encoding_field_id=_field_placement(field) if field is not None else 0,
                encoding_adapter_id=(
                    _operand_encoding_adapter_id(output) if field is not None else 0
                ),
                read_stage=0,
                ready_stage=cycle,
                write_event=event,
            )
        )

    immediates: list[Immediate] = []
    for input_ordinal_in_inputs, input_operand in enumerate(inputs):
        ordinal = len(outputs) + input_ordinal_in_inputs
        if input_operand.kind is MachineOperandKind.IMMEDIATE:
            field = fields.get(input_operand.name)
            if field is None:
                raise ValueError(
                    f"{form.name}.{input_operand.name}: immediate has no encoding field"
                )
            immediates.append(
                immediate_descriptor(
                    form.name,
                    field,
                    _MACHINE_IMMEDIATES[input_operand.type_name],
                    _IMMEDIATE_IDS[input_operand.type_name],
                )
            )
            continue
        register_part = None
        if aggregate_update is not None and input_operand.name == aggregate_update[0]:
            storage_class = _LOW_CLASS_NAME_BY_MACHINE[input_operand.type_name]
            register_part = f"{storage_class}.state"
        elif ordinal in bank_by_ordinal:
            storage_class = _low_class_for_bank(bank_by_ordinal[ordinal])
        else:
            storage_class = _default_low_class_for_operand(input_operand)
        field = fields.get(input_operand.name)
        cycle, event = _register_timing(itinerary, ordinal, "read")
        append_operand(
            Operand(
                field_name=input_operand.name,
                role=OperandRole.OPERAND,
                reg_alts=(RegClassAlt(storage_class, register_part=register_part),),
                unit_count=1,
                encoding_field_id=_field_placement(field) if field is not None else 0,
                encoding_adapter_id=(
                    _operand_encoding_adapter_id(input_operand)
                    if field is not None
                    else 0
                ),
                read_stage=cycle,
                ready_stage=0,
                read_event=event,
            )
        )

    immediates.sort(key=lambda immediate: immediate.field_name)

    for implicit in CORE_IMPLICIT_OPERANDS[form.name]:
        register_name = implicit.register_name
        write = implicit.is_definition
        flags = (
            OperandFlag.IMPLICIT,
            OperandFlag.STATE_WRITE if write else OperandFlag.STATE_READ,
        )
        access = "write" if write else "read"
        if write and register_name in RESERVED_STICKY_STATUS_REGISTERS:
            flags += (OperandFlag.COMMUTATIVE_STATE_UPDATE,)
            access = "sticky_update"
        cycle, event = _register_timing(itinerary, implicit.ordinal, access)
        append_operand(
            Operand(
                field_name=(
                    f"implicit_{'def' if write else 'use'}_{register_name.lower()}"
                ),
                role=OperandRole.IMPLICIT,
                reg_alts=(
                    RegClassAlt(
                        _IMPLICIT_STATE_CLASS_BY_REGISTER[register_name],
                        flags=(RegClassAltFlag.PHYSICAL_ONLY,),
                    ),
                ),
                unit_count=1,
                flags=flags,
                read_stage=0 if write else cycle,
                ready_stage=cycle if write else 0,
                read_event=None if write else event,
                write_event=event if write else None,
            )
        )

    constraints: list[Constraint] = []
    tied_result_inputs: set[tuple[int, int]] = set()
    form_ties = [(tie.definition, tie.use) for tie in form.ties]
    # The native 2D/3D vector loading pointer update always rewrites its
    # address input; some imported AIE2 form records omit the explicit tie.
    if (
        not any(definition == "ptr_out" for definition, _ in form_ties)
        and "ptr_out" in {operand.name for operand in outputs}
        and "ptr" in {operand.name for operand in inputs}
    ):
        form_ties.append(("ptr_out", "ptr"))
    for definition, use in form_ties:
        if definition not in operand_index_by_field:
            raise ValueError(
                f"{form.name}: tie definition {definition!r} has no operand"
            )
        if use not in operand_index_by_field:
            raise ValueError(f"{form.name}: tie use {use!r} has no operand")
        pair = (
            operand_index_by_field[definition],
            operand_index_by_field[use],
        )
        constraints.append(Constraint(ConstraintKind.TIED, *pair))
        tied_result_inputs.add(pair)
    if aggregate_update is not None:
        input_name, group, leader = aggregate_update
        pair = (operand_index_by_field[leader], operand_index_by_field[input_name])
        constraints.append(Constraint(ConstraintKind.TIED, *pair))
        tied_result_inputs.add(pair)

    # Every explicit result without a native field must own its storage through
    # a tie (post-increment pointer writes, accumulator in-place updates, and
    # the collapsed dimension count aggregate).
    for operand_index, operand in enumerate(operands):
        if operand.role is not OperandRole.RESULT or operand.encoding_field_id != 0:
            continue
        if not any(lhs == operand_index for lhs, _ in tied_result_inputs):
            raise ValueError(
                f"{form.name}.{operand.field_name}: unencoded result has no storage tie"
            )

    side_effecting = (
        has_property(form, "hasSideEffects")
        or has_property(form, "mayStore")
        or form.control_flow_kind is not None
        or bool(form.implicit_defs)
    )
    flags: list[DescriptorFlag] = []
    if side_effecting:
        flags.append(DescriptorFlag.SIDE_EFFECTING)
    if (
        form.control_flow_kind == "return"
        or (form.control_flow_kind or "").startswith("branch_")
        or has_property(form, "isTerminator")
    ):
        flags.append(DescriptorFlag.TERMINATOR)
    if (
        not side_effecting
        and not has_property(form, "mayLoad")
        and not has_property(form, "mayStore")
        and form.control_flow_kind is None
        and form.name != "RET"
    ):
        flags.append(DescriptorFlag.DEAD_REMOVABLE)
    if form.name.startswith("ACQ_"):
        flags.append(DescriptorFlag.BARRIER)

    effects = _effects(form, itinerary)

    op_kind = DescriptorOpKind.OP
    result_operands = [
        operand for operand in operands if operand.role is OperandRole.RESULT
    ]
    packet_operands = [
        operand
        for operand in operands
        if operand.role
        in (OperandRole.OPERAND, OperandRole.PREDICATE, OperandRole.RESOURCE)
    ]
    if (
        has_property(form, "isMoveImm")
        and len(result_operands) == 1
        and not packet_operands
        and not form.implicit_defs
        and not form.implicit_uses
        and not effects
        and form.control_flow_kind is None
    ):
        op_kind = DescriptorOpKind.CONST
        constraints.append(Constraint(ConstraintKind.REMATERIALIZABLE, 0))
        flags.append(DescriptorFlag.DEAD_REMOVABLE)

    if (
        _is_allocation_move_form(form.name)
        and len(result_operands) == 1
        and len(packet_operands) == 1
        and not immediates
        and not constraints
        and not effects
        and not form.implicit_defs
        and not form.implicit_uses
        and result_operands[0].encoding_field_id != 0
        and packet_operands[0].encoding_field_id != 0
        and _CLASS_BITS_BY_NAME[result_operands[0].reg_alts[0].reg_class]
        == _CLASS_BITS_BY_NAME[packet_operands[0].reg_alts[0].reg_class]
        and DescriptorFlag.DEAD_REMOVABLE in flags
    ):
        flags.append(DescriptorFlag.ALLOCATION_MOVE)

    schedule = _schedule_class(form, itinerary)
    base_name = form.name.lower().replace("_", ".")
    if bank_names:
        suffix = ".bank." + ".".join(
            f"{original_operands[ordinal].name.lower()}."
            f"{bank.lower().replace('_', '.')}"
            for ordinal, bank in banks
        )
    else:
        suffix = ""
    key = f"{_TARGET_KEY}.{base_name}{suffix}"
    mnemonic = f"{base_name}{suffix}"
    asm_operands = tuple(operand.field_name for operand in packet_operands)
    asm_results = tuple(operand.field_name for operand in result_operands)
    return Descriptor(
        key=key,
        mnemonic=mnemonic,
        semantic_tag=form.name.lower(),
        operands=tuple(operands),
        immediates=tuple(immediates),
        schedule_class=schedule.name,
        op_kind=op_kind,
        asm_forms=(
            AsmForm(
                mnemonic=mnemonic,
                results=asm_results,
                operands=asm_operands,
                immediates=tuple(
                    AsmImmediate(immediate.field_name) for immediate in immediates
                ),
            ),
        ),
        effects=effects,
        constraints=tuple(constraints),
        encoding_id=_INSTRUCTION_IDS[form.name],
        flags=tuple(flags),
        instruction_classes=schedule.instruction_classes,
    )


# Compiler-owned stack transfer descriptors reuse the owned physical spill
# forms with carrier classes that match Low allocation values. Native spill
# forms encode scalar registers through adapters; retargeting the stored class
# preserves that adapter while removing bridge copies between alias classes.
_STACK_TRANSFER_DEFINITIONS = (
    (
        "amd.xdna.aie2.stack.load.scalar",
        "ld.stack.scalar",
        "amd.xdna.aie2.lda.dms.spill.bank.mldascl.er",
        "amd.xdna.aie2.er",
        None,
    ),
    (
        "amd.xdna.aie2.stack.store.scalar",
        "st.stack.scalar",
        "amd.xdna.aie2.st.dms.spill",
        None,
        "amd.xdna.aie2.er",
    ),
    (
        "amd.xdna.aie2.stack.load.pointer",
        "ld.stack.pointer",
        "amd.xdna.aie2.lda.dms.spill.bank.mldascl.ep",
        "amd.xdna.aie2.ep",
        None,
    ),
    (
        "amd.xdna.aie2.stack.store.pointer",
        "st.stack.pointer",
        "amd.xdna.aie2.st.dms.spill",
        None,
        "amd.xdna.aie2.ep",
    ),
    (
        "amd.xdna.aie2.stack.load.vec128",
        "ld.stack.vec128",
        "amd.xdna.aie2.lda.dmv.lda.q.ag.spill",
        "amd.xdna.aie2.vec128",
        None,
    ),
    (
        "amd.xdna.aie2.stack.store.vec128",
        "st.stack.vec128",
        "amd.xdna.aie2.st.dmv.sts.q.ag.spill",
        None,
        "amd.xdna.aie2.vec128",
    ),
    (
        "amd.xdna.aie2.stack.load.vec256",
        "ld.stack.vec256",
        "amd.xdna.aie2.vlda.dmw.lda.w.ag.spill",
        "amd.xdna.aie2.vec256",
        None,
    ),
    (
        "amd.xdna.aie2.stack.store.vec256",
        "st.stack.vec256",
        "amd.xdna.aie2.vst.dmw.sts.w.ag.spill",
        None,
        "amd.xdna.aie2.vec256",
    ),
    (
        "amd.xdna.aie2.stack.load.acc256",
        "ld.stack.acc256",
        "amd.xdna.aie2.vlda.dmw.lda.am.ag.spill",
        "amd.xdna.aie2.acc256",
        None,
    ),
    (
        "amd.xdna.aie2.stack.store.acc256",
        "st.stack.acc256",
        "amd.xdna.aie2.vst.dmw.sts.am.ag.spill",
        None,
        "amd.xdna.aie2.acc256",
    ),
    (
        "amd.xdna.aie2.memory.store.i32.imm",
        "st.memory.i32.imm",
        "amd.xdna.aie2.st.dms.sts.idx.imm",
        None,
        "amd.xdna.aie2.er",
    ),
)


def _stack_transfer_descriptors(base_by_key: dict[str, Descriptor]) -> list[Descriptor]:
    result: list[Descriptor] = []
    for (
        key,
        mnemonic,
        base_key,
        result_class,
        operand_class,
    ) in _STACK_TRANSFER_DEFINITIONS:
        base = base_by_key[base_key]
        role = OperandRole.RESULT if result_class is not None else OperandRole.OPERAND
        reg_class = result_class if result_class is not None else operand_class
        operands = tuple(
            replace(
                operand,
                reg_alts=tuple(
                    replace(alt, reg_class=reg_class) for alt in operand.reg_alts
                ),
            )
            if operand.role is role
            and (role is OperandRole.RESULT or operand.field_name == "mSclSt")
            else operand
            for operand in base.operands
        )
        asm_forms = tuple(replace(form, mnemonic=mnemonic) for form in base.asm_forms)
        result.append(
            replace(
                base,
                key=key,
                mnemonic=mnemonic,
                operands=operands,
                asm_forms=asm_forms,
            )
        )
    return result


# Compiler-owned vector X-carrier descriptors retarget the native mXm/mXn
# operand classes onto the Low VEC512 carrier class. The owned encoding
# fields and register bank are unchanged; only the Low storage class matches
# the source vector carrier selected by the AIE2 lowering policy.
_VECTOR_CARRIER_DEFINITIONS = (
    ("amd.xdna.aie2.vector.add.i8", "vector.add.i8", "amd.xdna.aie2.vadd.8"),
    ("amd.xdna.aie2.vector.add.i16", "vector.add.i16", "amd.xdna.aie2.vadd.16"),
    ("amd.xdna.aie2.vector.add.i32", "vector.add.i32", "amd.xdna.aie2.vadd.32"),
    ("amd.xdna.aie2.vector.sub.i8", "vector.sub.i8", "amd.xdna.aie2.vsub.8"),
    ("amd.xdna.aie2.vector.sub.i16", "vector.sub.i16", "amd.xdna.aie2.vsub.16"),
    ("amd.xdna.aie2.vector.sub.i32", "vector.sub.i32", "amd.xdna.aie2.vsub.32"),
    ("amd.xdna.aie2.vector.and", "vector.and", "amd.xdna.aie2.vband"),
    ("amd.xdna.aie2.vector.or", "vector.or", "amd.xdna.aie2.vbor"),
    ("amd.xdna.aie2.vector.splat.i8", "vector.splat.i8", "amd.xdna.aie2.vbcst.8"),
    ("amd.xdna.aie2.vector.splat.i16", "vector.splat.i16", "amd.xdna.aie2.vbcst.16"),
    ("amd.xdna.aie2.vector.splat.i32", "vector.splat.i32", "amd.xdna.aie2.vbcst.32"),
)


def _vector_carrier_descriptors(base_by_key: dict[str, Descriptor]) -> list[Descriptor]:
    result: list[Descriptor] = []
    for key, mnemonic, base_key in _VECTOR_CARRIER_DEFINITIONS:
        base = base_by_key[base_key]
        operands = tuple(
            replace(
                operand,
                reg_alts=tuple(
                    replace(alt, reg_class="amd.xdna.aie2.vec512")
                    if alt.reg_class
                    in (
                        "amd.xdna.aie2.mxm",
                        "amd.xdna.aie2.mxn",
                    )
                    else alt
                    for alt in operand.reg_alts
                ),
            )
            if operand.role in (OperandRole.RESULT, OperandRole.OPERAND)
            else operand
            for operand in base.operands
        )
        asm_forms = tuple(replace(form, mnemonic=mnemonic) for form in base.asm_forms)
        result.append(
            replace(
                base,
                key=key,
                mnemonic=mnemonic,
                operands=operands,
                asm_forms=asm_forms,
            )
        )
    return result


# Compiler-owned F32 accumulator carrier bridges. The owned VMOV/VCONV
# encodings and register banks are unchanged; only the Low storage classes are
# retargeted onto the 512-bit accumulator and 256/512-bit vector carriers
# selected by the AIE2 lowering policy.
_F32_CARRIER_DEFINITIONS = (
    (
        "amd.xdna.aie2.f32.vec512.to.acc512",
        "f32.vec512.to.acc512",
        "amd.xdna.aie2.vmov.mv.x.bank.dst.mbmm.src.mxm",
        {"dst": "amd.xdna.aie2.mbma", "src": "amd.xdna.aie2.vec512"},
    ),
    (
        "amd.xdna.aie2.f32.acc512.to.vec512",
        "f32.acc512.to.vec512",
        "amd.xdna.aie2.vmov.mv.x.bank.dst.mxm.src.mbmm",
        {"dst": "amd.xdna.aie2.vec512", "src": "amd.xdna.aie2.mbma"},
    ),
    (
        "amd.xdna.aie2.f32.convert.bf16x16.to.fp32x16",
        "f32.convert.bf16x16.to.fp32x16",
        "amd.xdna.aie2.vconv.fp32.bf16.bank.src.ewh",
        {"dst": "amd.xdna.aie2.mbma", "src": "amd.xdna.aie2.vec256"},
    ),
    (
        "amd.xdna.aie2.matrix.bf16.mul",
        "matrix.bf16.mul",
        "amd.xdna.aie2.vmul.f.vmac.bm.core.dense",
        {"s1": "amd.xdna.aie2.vec512", "s2": "amd.xdna.aie2.vec512"},
    ),
    (
        "amd.xdna.aie2.matrix.bf16.mac",
        "matrix.bf16.mac",
        "amd.xdna.aie2.vmac.f.vmac.bm.core.dense",
        {"s1": "amd.xdna.aie2.vec512", "s2": "amd.xdna.aie2.vec512"},
    ),
)


def _f32_carrier_descriptors(base_by_key: dict[str, Descriptor]) -> list[Descriptor]:
    result: list[Descriptor] = []
    for key, mnemonic, base_key, retargeted_classes in _F32_CARRIER_DEFINITIONS:
        base = base_by_key[base_key]
        operands = tuple(
            replace(
                operand,
                reg_alts=tuple(
                    replace(alt, reg_class=retargeted_classes[operand.field_name])
                    for alt in operand.reg_alts
                ),
            )
            if operand.field_name in retargeted_classes
            and operand.role in (OperandRole.RESULT, OperandRole.OPERAND)
            else operand
            for operand in base.operands
        )
        asm_forms = tuple(replace(form, mnemonic=mnemonic) for form in base.asm_forms)
        result.append(
            replace(
                base,
                key=key,
                mnemonic=mnemonic,
                operands=operands,
                asm_forms=asm_forms,
            )
        )
    return result


def _retargeted_operand(operand: Operand, **changes) -> Operand:
    if "reg_class" in changes:
        reg_class = changes.pop("reg_class")
        changes["reg_alts"] = tuple(
            replace(alt, reg_class=reg_class) for alt in operand.reg_alts
        )
    return replace(operand, **changes)


def _descriptor_asm_form(descriptor: Descriptor, mnemonic: str) -> AsmForm:
    results = tuple(
        operand.field_name
        for operand in descriptor.operands
        if operand.role is OperandRole.RESULT
    )
    operands = tuple(
        operand.field_name
        for operand in descriptor.operands
        if operand.role is OperandRole.OPERAND
    )
    return AsmForm(
        mnemonic=mnemonic,
        results=results,
        operands=operands,
        immediates=tuple(
            AsmImmediate(immediate.field_name) for immediate in descriptor.immediates
        ),
    )


def _compiler_scalar_descriptors(
    base_by_key: dict[str, Descriptor],
) -> list[Descriptor]:
    result: list[Descriptor] = []
    move_base = base_by_key["amd.xdna.aie2.mov.mv.scl.bank.mmvscldst.er"]
    move_result, move_source = move_base.operands

    def copy_descriptor(
        base: Descriptor,
        key: str,
        mnemonic: str,
        operands: tuple[Operand, ...],
        *,
        flags: tuple[DescriptorFlag, ...] | None = None,
        op_kind: DescriptorOpKind | None = None,
        constraints: tuple[Constraint, ...] | None = None,
    ) -> Descriptor:
        descriptor = replace(
            base,
            key=key,
            mnemonic=mnemonic,
            operands=operands,
            flags=base.flags if flags is None else flags,
            op_kind=base.op_kind if op_kind is None else op_kind,
            constraints=base.constraints if constraints is None else constraints,
        )
        return replace(
            descriptor,
            asm_forms=(_descriptor_asm_form(descriptor, mnemonic),),
        )

    # Division-state moves retarget the scalar move onto the fixed r31 class.
    result.append(
        copy_descriptor(
            move_base,
            "amd.xdna.aie2.move.to.division-state",
            "mov.dividend",
            (
                _retargeted_operand(
                    move_result, field_name="dst", reg_class="amd.xdna.aie2.er31"
                ),
                _retargeted_operand(
                    move_source, field_name="src", reg_class="amd.xdna.aie2.er"
                ),
            ),
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        )
    )
    result.append(
        copy_descriptor(
            move_base,
            "amd.xdna.aie2.move.from.division-state",
            "mov.quotient",
            (
                _retargeted_operand(
                    move_result, field_name="dst", reg_class="amd.xdna.aie2.er"
                ),
                _retargeted_operand(
                    move_source, field_name="src", reg_class="amd.xdna.aie2.er31"
                ),
            ),
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        )
    )
    result.append(
        copy_descriptor(
            move_base,
            "amd.xdna.aie2.move.carry-to-scalar",
            "mov.carry",
            (
                _retargeted_operand(move_result, field_name="dst"),
                _retargeted_operand(
                    move_source,
                    field_name="src",
                    role=OperandRole.OPERAND,
                    reg_class="amd.xdna.aie2.state.srcarry",
                    flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_READ),
                ),
            ),
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        )
    )

    # Address-index and modifier moves used by dynamic memory and views.
    for base_key, key, mnemonic, result_class in (
        (
            "amd.xdna.aie2.mov.mv.scl.bank.mmvscldst.edj",
            "amd.xdna.aie2.move.to.address-index",
            "mov.address-index",
            "amd.xdna.aie2.edj",
        ),
        (
            "amd.xdna.aie2.mov.mv.scl.bank.mmvscldst.em",
            "amd.xdna.aie2.move.er.to.em",
            "mov.modifier",
            "amd.xdna.aie2.em",
        ),
    ):
        base = base_by_key[base_key]
        result.append(
            copy_descriptor(
                base,
                key,
                mnemonic,
                (
                    _retargeted_operand(
                        base.operands[0], field_name="dst", reg_class=result_class
                    ),
                    _retargeted_operand(
                        base.operands[1], field_name="src", reg_class="amd.xdna.aie2.er"
                    ),
                ),
                flags=(
                    DescriptorFlag.REMATERIALIZABLE
                    if False
                    else DescriptorFlag.DEAD_REMOVABLE,
                ),
            )
        )

    # Expose the architectural carry state as explicit SSA results/operands.
    def expose_carry(base_key: str, key: str, mnemonic: str) -> Descriptor:
        base = base_by_key[base_key]
        data_result = base.operands[0]
        inputs = [
            operand for operand in base.operands if operand.role is OperandRole.OPERAND
        ]
        implicit_def = next(
            operand
            for operand in base.operands
            if operand.role is OperandRole.IMPLICIT
            and OperandFlag.STATE_WRITE in operand.flags
        )
        operands: list[Operand] = [
            _retargeted_operand(data_result, field_name="d0"),
            _retargeted_operand(
                implicit_def,
                field_name="carry_out",
                role=OperandRole.RESULT,
                flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_WRITE),
            ),
            *(
                _retargeted_operand(operand, field_name=name)
                for operand, name in zip(inputs[:2], ("s0", "s1"), strict=True)
            ),
        ]
        implicit_use = next(
            (
                operand
                for operand in base.operands
                if operand.role is OperandRole.IMPLICIT
                and OperandFlag.STATE_READ in operand.flags
            ),
            None,
        )
        if implicit_use is not None:
            operands.append(
                _retargeted_operand(
                    implicit_use,
                    field_name="carry_in",
                    role=OperandRole.OPERAND,
                    flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_READ),
                )
            )
        return copy_descriptor(
            base,
            key,
            mnemonic,
            tuple(operands),
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        )

    result.extend(
        (
            expose_carry(
                "amd.xdna.aie2.add",
                "amd.xdna.aie2.add.carry_out.i32",
                "add.carry",
            ),
            expose_carry(
                "amd.xdna.aie2.adc",
                "amd.xdna.aie2.add.carry.i32",
                "adc.carry",
            ),
            expose_carry(
                "amd.xdna.aie2.sub",
                "amd.xdna.aie2.sub.borrow_out.i32",
                "sub.borrow",
            ),
            expose_carry(
                "amd.xdna.aie2.sbc",
                "amd.xdna.aie2.sub.borrow.i32",
                "sbc.carry",
            ),
        )
    )

    # A pointer-relative 32-bit store matching the dynamic load form.
    store_base = base_by_key["amd.xdna.aie2.st.dms.sts.idx"]
    result.append(
        copy_descriptor(
            store_base,
            "amd.xdna.aie2.memory.store.i32.idx",
            "st.memory.i32.idx",
            (
                _retargeted_operand(
                    store_base.operands[0],
                    field_name="value",
                    reg_class="amd.xdna.aie2.er",
                ),
                store_base.operands[1],
                store_base.operands[2],
            ),
        )
    )

    # Pointer increment descriptors retain the native immediate/modifier forms.
    for base_key, key, mnemonic, result_name in (
        (
            "amd.xdna.aie2.padda.lda.ptr.inc.idx.imm",
            "amd.xdna.aie2.address.pointer.add.immediate",
            "padda.pointer.immediate",
            "ptr_out",
        ),
        (
            "amd.xdna.aie2.padda.lda.ptr.inc.idx",
            "amd.xdna.aie2.address.pointer.add.register",
            "padda.pointer.register",
            "ptr_out",
        ),
    ):
        base = base_by_key[base_key]
        operands = list(base.operands)
        operands[0] = replace(operands[0], field_name=result_name)
        result.append(
            copy_descriptor(
                base,
                key,
                mnemonic,
                tuple(operands),
            )
        )

    # Stack link-register save/restore and far-stack pointer memory forms.
    stack_store = base_by_key["amd.xdna.aie2.stack.store.scalar"]
    stack_load = base_by_key["amd.xdna.aie2.stack.load.scalar"]
    result.append(
        copy_descriptor(
            stack_store,
            "amd.xdna.aie2.stack.store.link",
            "st.stack.link",
            (
                _retargeted_operand(
                    stack_store.operands[0],
                    reg_class="amd.xdna.aie2.state.lr",
                ),
                stack_store.operands[1],
            ),
        )
    )
    result.append(
        copy_descriptor(
            stack_load,
            "amd.xdna.aie2.stack.load.link",
            "ld.stack.link",
            (
                _retargeted_operand(
                    stack_load.operands[0],
                    reg_class="amd.xdna.aie2.state.lr",
                ),
                stack_load.operands[1],
            ),
        )
    )
    sp_move_base = base_by_key["amd.xdna.aie2.mov.mv.scl.bank.mmvscldst.ep"]
    result.append(
        copy_descriptor(
            sp_move_base,
            "amd.xdna.aie2.move.sp-to-pointer",
            "mov.sp-to-pointer",
            (
                _retargeted_operand(
                    sp_move_base.operands[0],
                    field_name="dst",
                    reg_class="amd.xdna.aie2.ep",
                ),
                _retargeted_operand(
                    sp_move_base.operands[1],
                    field_name="src",
                    role=OperandRole.IMPLICIT,
                    reg_class="amd.xdna.aie2.state.sp",
                    flags=(OperandFlag.IMPLICIT, OperandFlag.STATE_READ),
                ),
            ),
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        )
    )
    pointer_store_base = base_by_key["amd.xdna.aie2.st.dms.sts.idx.imm"]
    result.append(
        copy_descriptor(
            pointer_store_base,
            "amd.xdna.aie2.memory.store.pointer.imm",
            "st.memory.pointer.imm",
            (
                _retargeted_operand(
                    pointer_store_base.operands[0],
                    field_name="value",
                    reg_class="amd.xdna.aie2.ep",
                ),
                pointer_store_base.operands[1],
            ),
        )
    )
    for base_key, key, mnemonic, role_class in (
        (
            "amd.xdna.aie2.vlda.128",
            "amd.xdna.aie2.memory.load.vec128.pointer",
            "ld.memory.vec128.pointer",
            ("RESULT", "dst", "amd.xdna.aie2.vec128"),
        ),
        (
            "amd.xdna.aie2.vst.128.ag.idx.imm",
            "amd.xdna.aie2.memory.store.vec128.pointer",
            "st.memory.vec128.pointer",
            ("src", "src", "amd.xdna.aie2.vec128"),
        ),
        (
            "amd.xdna.aie2.vlda.dmw.lda.w.ag.idx.imm",
            "amd.xdna.aie2.memory.load.vec256.pointer",
            "ld.memory.vec256.pointer",
            ("RESULT", "dst", "amd.xdna.aie2.vec256"),
        ),
        (
            "amd.xdna.aie2.vst.dmw.sts.w.ag.idx.imm",
            "amd.xdna.aie2.memory.store.vec256.pointer",
            "st.memory.vec256.pointer",
            ("src", "src", "amd.xdna.aie2.vec256"),
        ),
        (
            "amd.xdna.aie2.vlda.dmw.lda.am.ag.idx.imm",
            "amd.xdna.aie2.memory.load.acc256.pointer",
            "ld.memory.acc256.pointer",
            ("RESULT", "dst", "amd.xdna.aie2.acc256"),
        ),
        (
            "amd.xdna.aie2.vst.dmw.sts.am.ag.idx.imm",
            "amd.xdna.aie2.memory.store.acc256.pointer",
            "st.memory.acc256.pointer",
            ("src", "src", "amd.xdna.aie2.acc256"),
        ),
    ):
        base = base_by_key[base_key]
        first = base.operands[0]
        result.append(
            copy_descriptor(
                base,
                key,
                mnemonic,
                (
                    _retargeted_operand(
                        first,
                        field_name=role_class[1],
                        reg_class=role_class[2],
                    ),
                    *base.operands[1:],
                ),
            )
        )

    # Address-index immediate increment for multi-word indexed accesses.
    add_ri = base_by_key["amd.xdna.aie2.add.add.r.ri"]
    result.append(
        copy_descriptor(
            add_ri,
            "amd.xdna.aie2.address.index.add.immediate",
            "add.address-index.immediate",
            (
                _retargeted_operand(
                    add_ri.operands[0], field_name="dst", reg_class="amd.xdna.aie2.edj"
                ),
                _retargeted_operand(
                    add_ri.operands[1], field_name="s0", reg_class="amd.xdna.aie2.edj"
                ),
                add_ri.operands[2],
            ),
        )
    )

    # Static byte-offset materialization usable as a source-memory bias.
    movxm = base_by_key["amd.xdna.aie2.movxm.lng.cg.bank.mmvscldstcg.er"]
    result.append(
        copy_descriptor(
            movxm,
            "amd.xdna.aie2.materialize.static-byte-offset.i32",
            "mov.static-byte-offset",
            (_retargeted_operand(movxm.operands[0], field_name="dst"),),
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
            op_kind=DescriptorOpKind.OP,
            constraints=(),
        )
    )
    return result


def _build_core_descriptor_set() -> DescriptorSet:
    descriptors: list[Descriptor] = []
    schedule_classes: dict[str, ScheduleClass] = {}
    memory_events: dict[str, MemoryCycles] = {}
    keys: set[str] = set()
    for form in CORE_MACHINE_TABLE.forms:
        variants = schedule_variants(form.name)
        for banks, itinerary in variants:
            descriptor = _build_descriptor(form, itinerary, banks)
            if descriptor.key in keys:
                raise ValueError(f"duplicate AIE2 descriptor key {descriptor.key!r}")
            keys.add(descriptor.key)
            schedule = _schedule_class(form, itinerary)
            previous = schedule_classes.setdefault(schedule.name, schedule)
            if previous != schedule:
                raise ValueError(f"schedule-class collision for {schedule.name!r}")
            if itinerary.memory is not None:
                for access in ("read", "write"):
                    event = _memory_event_name(access, itinerary.memory)
                    memory_events[event] = itinerary.memory
            descriptors.append(descriptor)
    base_descriptors_by_key = {row.key: row for row in descriptors}
    stack_descriptors = _stack_transfer_descriptors(base_descriptors_by_key)
    compiler_base_by_key = {
        **base_descriptors_by_key,
        **{row.key: row for row in stack_descriptors},
    }
    for descriptor in (
        *stack_descriptors,
        *_vector_carrier_descriptors(base_descriptors_by_key),
        *_f32_carrier_descriptors(base_descriptors_by_key),
        *_compiler_scalar_descriptors(compiler_base_by_key),
    ):
        if descriptor.key in keys:
            raise ValueError(f"duplicate AIE2 descriptor key {descriptor.key!r}")
        keys.add(descriptor.key)
        descriptors.append(descriptor)
    memory_event_map = {
        event: memory for event, memory in memory_events.items() if memory is not None
    }
    timing_events = tuple(
        TimingEvent(name) for name in sorted({*_REGISTER_EVENTS, *memory_event_map})
    )
    event_separation_rows = tuple(
        sorted(
            event_separations({**_REGISTER_EVENTS, **memory_event_map}),
            key=lambda row: (row.producer_event, row.consumer_event),
        )
    )
    return DescriptorSet(
        key=_DESCRIPTOR_SET_KEY,
        inline_schedule_model_key=_DESCRIPTOR_SET_KEY,
        target_key=_TARGET_KEY,
        feature_key=f"{_TARGET_KEY}.core.v1",
        c_header_path=Path(
            "loom/src/loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"
        ),
        c_source_path=Path(
            "loom/src/loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.c"
        ),
        header_guard="LOOM_TARGET_ARCH_AMD_XDNA_AIE2_DESCRIPTORS_CORE_DESCRIPTORS_H_",
        public_header="loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h",
        function_name="loom_aie2_core_descriptor_set",
        c_table_prefix="Aie2Core",
        c_enum_prefix="AIE2_CORE",
        generator_version=1,
        requires_function_data_layout=True,
        reg_classes=_REG_CLASSES,
        register_parts=_REGISTER_PARTS_TUPLE,
        physical_registers=_PHYSICAL_REGISTERS,
        timing_events=timing_events,
        event_separations=event_separation_rows,
        resources=_RESOURCES,
        schedule_classes=tuple(
            schedule_classes[name] for name in sorted(schedule_classes)
        ),
        descriptors=tuple(descriptors),
        requires_explicit_asm_surface=True,
    )


AIE2_CORE_DESCRIPTOR_SET = _build_core_descriptor_set()
REGISTER_PART_PATHS = MappingProxyType(dict(_REGISTER_PART_PATHS))
