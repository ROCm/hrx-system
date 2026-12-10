# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Physical-register and machine-form schema shared by AMD AIE targets.

Registers alias through atomic storage units. Each allocatable class supplies
pairwise-disjoint candidates. An encoding-only class can name overlapping
views of the same storage. An operand adapter can encode a given physical
register differently in each instruction field.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import cache

from loom.target.arch.amd.xdna.aie.encoding import EncodingTable


class MachineOperandKind(Enum):
    """Source kind of one explicit machine-form operand."""

    REGISTER_CLASS = "register_class"
    REGISTER_ADAPTER = "register_adapter"
    IMMEDIATE = "immediate"


@dataclass(frozen=True, slots=True)
class RegisterLayout:
    """Register and spill layout shared by register classes."""

    register_size_bits: int
    alignment_bits: int
    spill_size_bits: int
    spill_alignment_bits: int


@dataclass(frozen=True, slots=True)
class PhysicalRegister:
    """One named physical register in a target-global atomic-unit namespace."""

    name: str
    assembly_name: str
    hardware_encoding: int
    atomic_units: tuple[int, ...]
    subregisters: tuple[str, ...] = ()
    subregister_indices: tuple[str, ...] = ()
    # A bank has both named parts and a view in hardware index order.
    indexed_members: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RegisterClass:
    """An ordered domain of physical registers for an operand."""

    name: str
    layout: RegisterLayout
    value_types: tuple[str, ...]
    candidates: tuple[str, ...]
    is_allocatable: bool = True
    consider_in_pre_ra_scheduling: bool = True
    generate_pressure_set: bool = True


def storage_unit_count(source: RegisterClass, target: RegisterClass) -> int:
    """Returns the number of Low allocation units in one native operand."""
    source_bits = source.layout.register_size_bits
    target_bits = target.layout.register_size_bits
    if source_bits < target_bits or source_bits % target_bits:
        raise ValueError(
            f"{source.name}: {source_bits}-bit native storage cannot use "
            f"{target_bits}-bit Low units from {target.name}"
        )
    return source_bits // target_bits


def aggregate_register_units(
    registers: Mapping[str, PhysicalRegister],
    source: RegisterClass,
    target: RegisterClass,
    register_name: str,
) -> tuple[str, ...]:
    """Projects a register onto a sequence of named allocation units.

    An indexed bank lists elements in index order. Its named subregisters
    can instead denote entire planes, such as all the low halves followed
    by all the high halves. Use the named parts for whole planes. For units
    within a bank element, split each element before moving to the next.
    """
    count = storage_unit_count(source, target)
    candidates = set(target.candidates)
    units: list[str] = []

    def collect(name: str) -> None:
        if name in candidates:
            units.append(name)
            return
        register = registers[name]
        members = register.subregisters
        if register.indexed_members and count >= len(register.indexed_members):
            members = register.indexed_members
        if not members:
            raise ValueError(
                f"{register_name}: {name} cannot be decomposed into storage "
                f"class {target.name}"
            )
        for member in members:
            collect(member)

    collect(register_name)
    if len(units) != count:
        raise ValueError(
            f"{register_name}: expected {count} units for "
            f"{source.name} as {target.name}, found {len(units)}"
        )
    return tuple(units)


@dataclass(frozen=True, slots=True)
class RegisterAdapter:
    """Operand-local physical-register encoding and any architectural repair.

    ``register_encodings`` preserves the exact value produced by the pinned
    source compiler's custom operand encoder. ``architectural_encodings`` is
    normally empty; when populated, it replaces a source-compiler mapping that
    conflicts with the instruction field and decoder. The final instruction
    field still truncates either mapping to its declared encoded width.
    """

    name: str
    register_class: str
    register_encodings: tuple[tuple[str, int], ...]
    architectural_encodings: tuple[tuple[str, int], ...] = ()

    @property
    def effective_register_encodings(self) -> tuple[tuple[str, int], ...]:
        """Returns the register mapping used by the architectural encoder."""
        return self.architectural_encodings or self.register_encodings


@dataclass(frozen=True, slots=True)
class ImmediateEncoding:
    """One scaled immediate domain and its native encoded width."""

    name: str
    semantic_width_bits: int
    encoded_width_bits: int
    step: int
    is_signed: bool
    is_negative: bool = False
    allows_symbol_reference: bool = False


@dataclass(frozen=True, slots=True)
class MachineOperand:
    """One explicit definition or use in a machine form."""

    name: str
    type_name: str
    kind: MachineOperandKind


@dataclass(frozen=True, slots=True)
class MachineTie:
    """One definition/use pair constrained to the same physical register."""

    definition: str
    use: str


@dataclass(frozen=True, slots=True)
class MachineForm:
    """Selection and allocation facts for one physical instruction form."""

    name: str
    itinerary: str
    property_bits: int
    control_flow_kind: str | None
    outputs: tuple[MachineOperand, ...]
    inputs: tuple[MachineOperand, ...]
    implicit_defs: tuple[str, ...]
    implicit_uses: tuple[str, ...]
    ties: tuple[MachineTie, ...]
    assembly: str


@dataclass(frozen=True, slots=True)
class MachineTable:
    """Complete physical register and instruction-selection domain."""

    atomic_unit_names: tuple[str, ...]
    physical_registers: tuple[PhysicalRegister, ...]
    register_classes: tuple[RegisterClass, ...]
    register_adapters: tuple[RegisterAdapter, ...]
    immediates: tuple[ImmediateEncoding, ...]
    forms: tuple[MachineForm, ...]


@dataclass(frozen=True, slots=True)
class ImplicitRegisterOperand:
    """A disjoint part of an architectural register read or write."""

    # Physical name used for state dependencies before register allocation.
    register_name: str
    # Original machine operand supplying the timing and forwarding rules.
    ordinal: int
    # A definition writes the register and a use reads it.
    is_definition: bool


def implicit_register_operands(
    table: MachineTable,
) -> dict[str, tuple[ImplicitRegisterOperand, ...]]:
    """Projects hidden operands onto independently observable registers.

    A composite such as f_zb writes both zb and zsb. Each must have the
    same identity as an independent access to that field. Only names used
    for implicit effects participate. Subregisters exposed for allocation
    or indexed addressing alone need no additional state identities.
    """
    names = {
        name
        for form in table.forms
        for name in (*form.implicit_defs, *form.implicit_uses)
    }
    units = {
        r.name: r.atomic_units for r in table.physical_registers if r.name in names
    }
    owner: dict[int, str] = {}
    components: dict[str, tuple[str, ...]] = {}
    # The smallest named registers claim their units first. An overlapping
    # name must be a union of whole components. A partial overlap would
    # impose dependencies on fields that the instruction never accesses.
    for name in sorted(units, key=lambda name: len(units[name])):
        parts = tuple(dict.fromkeys(owner.setdefault(u, name) for u in units[name]))
        if sum(len(units[part]) for part in parts) != len(units[name]):
            raise ValueError(f"{name}: implicit register partially overlaps {parts}")
        components[name] = parts

    @cache
    def operands(
        first: int, definitions: tuple[str, ...], uses: tuple[str, ...]
    ) -> tuple[ImplicitRegisterOperand, ...]:
        return tuple(
            ImplicitRegisterOperand(part, first + index, index < len(definitions))
            for index, name in enumerate(definitions + uses)
            for part in components[name]
        )

    return {
        form.name: operands(
            len(form.outputs) + len(form.inputs), form.implicit_defs, form.implicit_uses
        )
        for form in table.forms
    }


@dataclass(frozen=True, slots=True)
class RegisterEncodings:
    """Operand-local register values indexed by map base plus physical ID."""

    # Physical IDs in machine order, shared with the native register tables.
    register_ids: Mapping[str, int]
    # Named adapters with identical domains and encodings share a map.
    adapter_map_ids: Mapping[str, int]
    # Map zero supplies direct hardware encodings for all physical registers.
    bases: tuple[int, ...]
    # Nonzero map IDs distinguish valid entries from holes in checked queries.
    owners: tuple[int, ...]
    # Allocated operands need only this array and their precomputed base.
    values: tuple[int, ...]

    def base(self, adapter_name: str) -> int:
        return self.bases[self.adapter_map_ids[adapter_name]]

    def adapter_value(self, adapter_name: str, register: str) -> int:
        """Resolves a generator-selected register before field truncation."""
        owner = self.adapter_map_ids[adapter_name]
        index = self.bases[owner] + self.register_ids[register]
        if index >= len(self.owners) or self.owners[index] != owner:
            raise ValueError(f"{adapter_name} cannot encode {register}")
        return self.values[index]


def pack_register_encodings(table: MachineTable) -> RegisterEncodings:
    """Overlays disjoint entries of sparse maps in physical-register order."""
    register_ids = {
        register.name: index for index, register in enumerate(table.physical_registers)
    }
    rows = {
        adapter.name: tuple(
            sorted(
                (register_ids[name], value)
                for name, value in adapter.effective_register_encodings
            )
        )
        for adapter in table.register_adapters
    }
    values = [register.hardware_encoding for register in table.physical_registers]
    owners = [0] * len(values)
    bases = [0]
    occupied = (1 << len(values)) - 1
    map_ids = {}
    # Place the most populated domains first. A bitset tests a proposed
    # displacement against every occupied cell at once.
    for row in sorted(set(rows.values()), key=lambda row: (-len(row), row)):
        domain = sum(1 << register_id for register_id, _ in row)
        base = len(register_ids) - row[0][0]
        while (domain << base) & occupied:
            base += 1
        occupied |= domain << base
        map_id = len(bases)
        map_ids[row] = map_id
        bases.append(base)
        growth = occupied.bit_length() - len(values)
        values.extend([0] * growth)
        owners.extend([0] * growth)
        for register_id, value in row:
            owners[base + register_id] = map_id
            values[base + register_id] = value
    return RegisterEncodings(
        register_ids=register_ids,
        adapter_map_ids={name: map_ids[row] for name, row in rows.items()},
        bases=tuple(bases),
        owners=tuple(owners),
        values=tuple(values),
    )


MACHINE_PROPERTY_NAMES = (
    "hasDelaySlot",
    "hasExtraDefRegAllocReq",
    "hasExtraSrcRegAllocReq",
    "hasSideEffects",
    "isBarrier",
    "isBranch",
    "isCall",
    "isCodeGenOnly",
    "isCommutable",
    "isMoveImm",
    "isPseudo",
    "isReMaterializable",
    "isReturn",
    "isTerminator",
    "mayLoad",
    "mayStore",
)


def property_bits(properties: Mapping[str, int | bool]) -> int:
    """Packs the canonical machine property domain into stable bits."""
    unknown = set(properties) - set(MACHINE_PROPERTY_NAMES)
    if unknown:
        raise ValueError(f"unknown machine properties: {sorted(unknown)}")
    return sum(
        (1 << index) if properties.get(name, False) else 0
        for index, name in enumerate(MACHINE_PROPERTY_NAMES)
    )


def has_property(form: MachineForm, name: str) -> bool:
    """Returns whether ``form`` has one canonical machine property."""
    try:
        index = MACHINE_PROPERTY_NAMES.index(name)
    except ValueError as exc:
        raise ValueError(f"unknown machine property {name!r}") from exc
    return bool(form.property_bits & (1 << index))


def encode_immediate(immediate: ImmediateEncoding, value: int) -> int:
    """Validates and encodes one concrete immediate value."""
    if value % immediate.step:
        raise ValueError(
            f"{immediate.name}: value {value} is not a multiple of {immediate.step}"
        )
    fixed_zero_bits = immediate.step.bit_length() - 1
    if immediate.is_negative:
        minimum = -(1 << (immediate.encoded_width_bits + fixed_zero_bits))
        maximum = -immediate.step
    elif immediate.is_signed:
        semantic_bits = immediate.encoded_width_bits + fixed_zero_bits
        minimum = -(1 << (semantic_bits - 1))
        maximum = (1 << (semantic_bits - 1)) - immediate.step
    else:
        minimum = 0
        maximum = (
            1 << (immediate.encoded_width_bits + fixed_zero_bits)
        ) - immediate.step
    if value < minimum or value > maximum:
        raise ValueError(
            f"{immediate.name}: value {value} is outside [{minimum}, {maximum}]"
        )
    return (value >> fixed_zero_bits) & ((1 << immediate.encoded_width_bits) - 1)


def decode_immediate(immediate: ImmediateEncoding, encoded_value: int) -> int:
    """Decodes one native immediate field value."""
    if encoded_value < 0 or encoded_value >= 1 << immediate.encoded_width_bits:
        raise ValueError(
            f"{immediate.name}: encoded value {encoded_value} exceeds "
            f"{immediate.encoded_width_bits} bits"
        )
    fixed_zero_bits = immediate.step.bit_length() - 1
    if immediate.is_negative:
        semantic_bits = immediate.encoded_width_bits + fixed_zero_bits + 1
        value = (encoded_value << fixed_zero_bits) | (
            1 << (immediate.encoded_width_bits + fixed_zero_bits)
        )
    else:
        semantic_bits = immediate.encoded_width_bits + fixed_zero_bits
        value = encoded_value << fixed_zero_bits
        if not immediate.is_signed:
            return value
    sign_bit = 1 << (semantic_bits - 1)
    return value - (1 << semantic_bits) if value & sign_bit else value


def _validate_unique(values: Sequence[str], description: str) -> None:
    if len(values) == len(set(values)):
        return
    duplicates = sorted(value for value in set(values) if values.count(value) > 1)
    raise ValueError(f"{description} contains duplicates: {duplicates}")


def _validate_registers(table: MachineTable) -> dict[str, PhysicalRegister]:
    _validate_unique(table.atomic_unit_names, "atomic unit names")
    _validate_unique(
        [register.name for register in table.physical_registers],
        "physical register names",
    )
    atomic_unit_count = len(table.atomic_unit_names)
    registers = {register.name: register for register in table.physical_registers}
    for register in table.physical_registers:
        if not register.name or not register.assembly_name:
            raise ValueError("physical register names must not be empty")
        if register.hardware_encoding < 0 or register.hardware_encoding > 0xFFFF:
            raise ValueError(f"{register.name}: hardware encoding does not fit uint16")
        if not register.atomic_units:
            raise ValueError(f"{register.name}: atomic unit set is empty")
        if register.atomic_units != tuple(sorted(set(register.atomic_units))):
            raise ValueError(f"{register.name}: atomic units must be sorted and unique")
        if (
            register.atomic_units[0] < 0
            or register.atomic_units[-1] >= atomic_unit_count
        ):
            raise ValueError(f"{register.name}: atomic unit is out of range")
        if len(register.subregisters) != len(register.subregister_indices):
            raise ValueError(f"{register.name}: subregister and index counts differ")
        for view, members in (
            ("subregisters", register.subregisters),
            ("indexed members", register.indexed_members),
        ):
            if not members:
                continue
            unknown = set(members) - registers.keys()
            if unknown:
                raise ValueError(f"{register.name}: unknown {view} {sorted(unknown)}")
            covered_units = sorted(
                unit for member in members for unit in registers[member].atomic_units
            )
            if tuple(covered_units) != register.atomic_units:
                raise ValueError(
                    f"{register.name}: {view} must cover each atomic unit exactly once"
                )
    return registers


def _validate_register_classes(
    table: MachineTable,
    registers: Mapping[str, PhysicalRegister],
) -> dict[str, RegisterClass]:
    _validate_unique(
        [register_class.name for register_class in table.register_classes],
        "register class names",
    )
    register_classes = {
        register_class.name: register_class for register_class in table.register_classes
    }
    for register_class in table.register_classes:
        layout = register_class.layout
        for value, description in (
            (layout.register_size_bits, "register size"),
            (layout.alignment_bits, "alignment"),
            (layout.spill_size_bits, "spill size"),
            (layout.spill_alignment_bits, "spill alignment"),
        ):
            if value <= 0:
                raise ValueError(
                    f"{register_class.name}: {description} must be positive"
                )
        if not register_class.candidates:
            raise ValueError(f"{register_class.name}: candidate set is empty")
        if not register_class.value_types:
            raise ValueError(f"{register_class.name}: value type set is empty")
        _validate_unique(
            register_class.value_types,
            f"{register_class.name} value types",
        )
        _validate_unique(
            register_class.candidates,
            f"{register_class.name} candidates",
        )
        unknown_candidates = set(register_class.candidates) - registers.keys()
        if unknown_candidates:
            raise ValueError(
                f"{register_class.name}: unknown candidates "
                f"{sorted(unknown_candidates)}"
            )
        if not register_class.is_allocatable:
            continue
        occupied_units: dict[int, str] = {}
        for candidate in register_class.candidates:
            for atomic_unit in registers[candidate].atomic_units:
                previous = occupied_units.get(atomic_unit)
                if previous is not None:
                    raise ValueError(
                        f"{register_class.name}: candidates {previous} and "
                        f"{candidate} overlap atomic unit {atomic_unit}"
                    )
                occupied_units[atomic_unit] = candidate
    return register_classes


def _validate_adapters(
    table: MachineTable,
    register_classes: Mapping[str, RegisterClass],
) -> dict[str, RegisterAdapter]:
    _validate_unique(
        [adapter.name for adapter in table.register_adapters],
        "register adapter names",
    )
    adapters = {adapter.name: adapter for adapter in table.register_adapters}
    for adapter in table.register_adapters:
        register_class = register_classes.get(adapter.register_class)
        if register_class is None:
            raise ValueError(
                f"{adapter.name}: unknown register class {adapter.register_class}"
            )
        for map_name, register_encodings in (
            ("source", adapter.register_encodings),
            ("architectural", adapter.architectural_encodings),
        ):
            if map_name == "architectural" and not register_encodings:
                continue
            encoded_registers = tuple(
                register_name for register_name, _ in register_encodings
            )
            _validate_unique(
                encoded_registers, f"{adapter.name} {map_name} register map"
            )
            if set(encoded_registers) != set(register_class.candidates):
                raise ValueError(
                    f"{adapter.name}: {map_name} register map does not match "
                    f"class {register_class.name}"
                )
            encoded_values = [value for _, value in register_encodings]
            if len(encoded_values) != len(set(encoded_values)):
                raise ValueError(f"{adapter.name}: {map_name} encoded values collide")
            if min(encoded_values) < 0 or max(encoded_values) > 0xFFFF:
                raise ValueError(
                    f"{adapter.name}: {map_name} encoded value does not fit uint16"
                )
    return adapters


def _validate_immediates(table: MachineTable) -> dict[str, ImmediateEncoding]:
    _validate_unique(
        [immediate.name for immediate in table.immediates],
        "immediate names",
    )
    immediates = {immediate.name: immediate for immediate in table.immediates}
    for immediate in table.immediates:
        if (
            immediate.step <= 0
            or immediate.step & (immediate.step - 1)
            or immediate.encoded_width_bits <= 0
            or immediate.encoded_width_bits > 64
        ):
            raise ValueError(f"{immediate.name}: invalid encoded immediate layout")
        fixed_zero_bits = immediate.step.bit_length() - 1
        expected_semantic_width = (
            immediate.encoded_width_bits
            + fixed_zero_bits
            + (1 if immediate.is_negative else 0)
        )
        if immediate.semantic_width_bits != expected_semantic_width:
            raise ValueError(
                f"{immediate.name}: semantic width "
                f"{immediate.semantic_width_bits} does not match "
                f"{expected_semantic_width}"
            )
        if immediate.is_negative and not immediate.is_signed:
            raise ValueError(f"{immediate.name}: negative domain is not signed")
    return immediates


def _validate_forms(
    table: MachineTable,
    encoding_table: EncodingTable,
    registers: Mapping[str, PhysicalRegister],
    register_classes: Mapping[str, RegisterClass],
    adapters: Mapping[str, RegisterAdapter],
    immediates: Mapping[str, ImmediateEncoding],
) -> None:
    _validate_unique([form.name for form in table.forms], "machine form names")
    encoding_names = tuple(row.name for row in encoding_table.instructions)
    form_names = tuple(form.name for form in table.forms)
    if form_names != encoding_names:
        raise ValueError("machine forms do not align with instruction encodings")
    known_control_flow_kinds = {
        None,
        "branch_conditional_decrement",
        "branch_conditional_nonzero",
        "branch_conditional_zero",
        "branch_direct",
        "branch_indirect",
        "call_direct",
        "call_indirect",
        "return",
    }
    invalid_encoding_domains: list[str] = []
    for form, encoding in zip(table.forms, encoding_table.instructions, strict=True):
        if not form.itinerary or not form.assembly:
            raise ValueError(f"{form.name}: itinerary and assembly must not be empty")
        if form.property_bits & ~((1 << len(MACHINE_PROPERTY_NAMES)) - 1):
            raise ValueError(f"{form.name}: unknown machine property bits")
        if form.control_flow_kind not in known_control_flow_kinds:
            raise ValueError(
                f"{form.name}: unknown control-flow kind {form.control_flow_kind}"
            )
        operands = (*form.outputs, *form.inputs)
        _validate_unique(
            [operand.name for operand in operands],
            f"{form.name} operand names",
        )
        for operand in operands:
            if operand.kind is MachineOperandKind.REGISTER_CLASS:
                known = operand.type_name in register_classes
            elif operand.kind is MachineOperandKind.REGISTER_ADAPTER:
                known = operand.type_name in adapters
            else:
                known = operand.type_name in immediates
            if not known:
                raise ValueError(
                    f"{form.name}.{operand.name}: unknown "
                    f"{operand.kind.value} {operand.type_name}"
                )
        unknown_implicit_registers = (
            set(form.implicit_defs) | set(form.implicit_uses)
        ) - registers.keys()
        if unknown_implicit_registers:
            raise ValueError(
                f"{form.name}: unknown implicit registers "
                f"{sorted(unknown_implicit_registers)}"
            )
        _validate_unique(form.implicit_defs, f"{form.name} implicit definitions")
        _validate_unique(form.implicit_uses, f"{form.name} implicit uses")
        output_names = {operand.name for operand in form.outputs}
        input_names = {operand.name for operand in form.inputs}
        _validate_unique(
            [tie.definition for tie in form.ties],
            f"{form.name} tied definitions",
        )
        _validate_unique([tie.use for tie in form.ties], f"{form.name} tied uses")
        for tie in form.ties:
            if tie.definition not in output_names or tie.use not in input_names:
                raise ValueError(f"{form.name}: invalid tie {tie.definition}={tie.use}")
        explicit_operand_names = {operand.name for operand in operands}
        encoding_field_names = {field.name for field in encoding.fields}
        if not encoding_field_names.issubset(explicit_operand_names):
            raise ValueError(f"{form.name}: encoding fields are not explicit operands")
        operands_by_name = {operand.name: operand for operand in operands}
        for field in encoding.fields:
            operand = operands_by_name[field.name]
            if operand.kind is MachineOperandKind.REGISTER_CLASS:
                register_class = register_classes[operand.type_name]
                register_values = tuple(
                    (
                        candidate,
                        registers[candidate].hardware_encoding & field.value_mask,
                    )
                    for candidate in register_class.candidates
                )
            elif operand.kind is MachineOperandKind.REGISTER_ADAPTER:
                adapter = adapters[operand.type_name]
                register_values = tuple(
                    (register_name, encoded_value & field.value_mask)
                    for register_name, encoded_value in (
                        adapter.effective_register_encodings
                    )
                )
            else:
                immediate = immediates[operand.type_name]
                maximum_encoded_value = (1 << immediate.encoded_width_bits) - 1
                if maximum_encoded_value > field.value_mask:
                    invalid_encoding_domains.append(
                        f"{form.name}.{field.name} {operand.type_name} "
                        f"maximum 0x{maximum_encoded_value:x} exceeds "
                        f"field mask 0x{field.value_mask:x}"
                    )
                continue
            encoded_registers_by_value: dict[int, list[str]] = {}
            for register_name, encoded_value in register_values:
                encoded_registers_by_value.setdefault(encoded_value, []).append(
                    register_name
                )
            collisions = {
                encoded_value: register_names
                for encoded_value, register_names in encoded_registers_by_value.items()
                if len(register_names) > 1
            }
            if collisions:
                invalid_encoding_domains.append(
                    f"{form.name}.{field.name} {operand.type_name} "
                    f"collides after field mask 0x{field.value_mask:x}: "
                    f"{collisions}"
                )
    if invalid_encoding_domains:
        raise ValueError(
            "operand domains exceed encoding fields:\n"
            + "\n".join(invalid_encoding_domains)
        )


def validate_machine_table(
    table: MachineTable,
    encoding_table: EncodingTable,
) -> None:
    """Validates every invariant consumed unchecked by generated native tables."""
    registers = _validate_registers(table)
    register_classes = _validate_register_classes(table, registers)
    adapters = _validate_adapters(table, register_classes)
    immediates = _validate_immediates(table)
    _validate_forms(
        table,
        encoding_table,
        registers,
        register_classes,
        adapters,
        immediates,
    )
