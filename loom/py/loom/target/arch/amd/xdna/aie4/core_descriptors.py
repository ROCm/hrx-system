# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE4 core instructions shared by Low selection and physical issue.

One register operand may feed two native fields or select one ordered
subregister. The same projection supplies the field bits and the port used
by that physical register. Implicit matrix state is an ordinary Low def/use.
"""

from dataclasses import dataclass
from itertools import product
from pathlib import Path

from loom.target import low_descriptors as d
from loom.target.arch.amd.xdna.aie import schedule
from loom.target.arch.amd.xdna.aie.descriptor import immediate_descriptor
from loom.target.arch.amd.xdna.aie.machine import MachineOperandKind
from loom.target.arch.amd.xdna.aie4.core_encoding_data import CORE_ENCODING_TABLE
from loom.target.arch.amd.xdna.aie4.core_machine_data import CORE_MACHINE_TABLE
from loom.target.arch.amd.xdna.aie4.core_schedule_data import register_schedule

_KEY = "amd.xdna.aie4.core"
_REGISTERS = {r.name: r for r in CORE_MACHINE_TABLE.physical_registers}
_CLASSES = {c.name: c for c in CORE_MACHINE_TABLE.register_classes}
_ADAPTERS = {
    a.name: dict(a.effective_register_encodings)
    for a in CORE_MACHINE_TABLE.register_adapters
}
_IMMEDIATES = {
    i.name: (ordinal, i) for ordinal, i in enumerate(CORE_MACHINE_TABLE.immediates, 1)
}
_FORMS = {f.name: f for f in CORE_MACHINE_TABLE.forms}
_ENCODINGS = {i.name: i for i in CORE_ENCODING_TABLE.instructions}


# Prefer alternating ports when assigning independent whole accumulators.
def _candidates(name: str) -> tuple[str, ...]:
    return tuple(
        sorted(_CLASSES[name].candidates, key=lambda n: _REGISTERS[n].hardware_encoding)
    )


_BANKS = {
    "p": (32, _candidates("eP")),
    "rv8": (32, _candidates("mRv8")),
    "x": (512, _candidates("mXv")),
    "dm": (2048, _candidates("eDM")),
    "za": (32768, ("za",)),
    "zb": (32768, ("zb",)),
}


@dataclass(frozen=True)
class Register:
    field: str
    bank: str
    part: int | None = None

    def project(self, name: str) -> str:
        return name if self.part is None else _REGISTERS[name].subregisters[self.part]


@dataclass(frozen=True)
class Operation:
    name: str
    form: str
    results: tuple[Register, ...]
    sources: tuple[Register, ...] = ()
    # Fields with no independent value, such as the ignored accumulator when
    # the multiply control selects zero. They still consume a physical port.
    mirrors: tuple[tuple[str, str], ...] = ()


_MMAC = "MMAC_i_mmac_i_X_Z_mDM_imm"
_STORE = "VST_dmy_sts_cm_st_idx_imm_mCM_imm"
_PRODUCT = (Register("acc_dst", "dm"),)
_FACTORS = (Register("src1", "x"), Register("c", "rv8"), Register("zb", "zb"))
_OPERATIONS = (
    Operation("mov.p", "MOVXM_lng_cg", (Register("dst", "p"),)),
    Operation("mov.rv8", "MOVA", (Register("dst", "rv8"),)),
    Operation(
        "load.x",
        "VLDB_dmx_ldb_x_idx_imm",
        (Register("dst", "x"),),
        (Register("ptr", "p"),),
    ),
    Operation(
        "broadcast.za",
        "VMOV_8x8_mv_exp_x2iz",
        (Register("za", "za"),),
        (Register("src", "x"),),
    ),
    Operation(
        "activate.zb",
        "VMOV_alu_mv_mv_swapm_mv_z",
        (Register("zb", "zb"),),
        (Register("za", "za"),),
    ),
    Operation("mmul.i", _MMAC, _PRODUCT, _FACTORS, (("acc_src", "acc_dst"),)),
    Operation("mmac.i", _MMAC, _PRODUCT, (Register("acc_src", "dm"), *_FACTORS)),
    Operation(
        "store.dm.low", _STORE, (), (Register("src", "dm", 0), Register("ptr", "p"))
    ),
    Operation(
        "store.dm.high", _STORE, (), (Register("src", "dm", 1), Register("ptr", "p"))
    ),
)


@dataclass(frozen=True)
class Field:
    placement: int
    operand: int
    first_register: str
    # Per-register hardware encoding and contribution to the port choice.
    cells: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Instruction:
    form: str
    fields: tuple[Field, ...]
    choices: tuple[str, ...]


def _project(op: Operation):
    """Factor the native schedule index over the encoded register fields."""
    form = _FORMS[op.form]
    operands = form.outputs + form.inputs
    order = (*[arg.name for arg in operands], *form.implicit_defs, *form.implicit_uses)
    registers = op.results + op.sources
    owners = {r.field: i for i, r in enumerate(registers)}
    for field, source in op.mirrors:
        owners[field] = owners[source]
    ports = register_schedule(op.form)
    port_values = {}
    stride = 1
    for partition in reversed(ports.partitions):
        port_values[order[partition.operand_index]] = {
            name: stride * i
            for i, group in enumerate(partition.groups)
            for name in group
        }
        stride *= len(partition.groups)
    fields = []
    immediates = []
    for field in _ENCODINGS[op.form].fields:
        argument = operands[order.index(field.name)]
        if argument.kind is MachineOperandKind.IMMEDIATE:
            ordinal, immediate = _IMMEDIATES[argument.type_name]
            immediates.append(immediate_descriptor(op.form, field, immediate, ordinal))
            continue
        owner = owners[field.name]
        reg = registers[owner]
        names = _BANKS[reg.bank][1]
        ports_for_field = port_values.pop(field.name, None)
        cells = []
        for name in names:
            physical = reg.project(name)
            if argument.kind is MachineOperandKind.REGISTER_ADAPTER:
                code = _ADAPTERS[argument.type_name][physical]
            else:
                if physical not in _CLASSES[argument.type_name].candidates:
                    raise ValueError(f"{op.form}.{field.name} cannot encode {physical}")
                code = _REGISTERS[physical].hardware_encoding
            port = ports_for_field[physical] if ports_for_field else 0
            cells.append((code & ((1 << len(field.mappings)) - 1), port))
        fields.append(Field(field.placement, owner, names[0], tuple(cells)))
    if port_values:
        raise ValueError(f"{op.form} has unprojected ports: {port_values.keys()}")
    # Eliminate itineraries outside the selected banks. Mirrored fields are
    # correlated; sum their contributions for each single register assignment.
    indices = {0}
    for operand in range(len(registers)):
        maps = [f.cells for f in fields if f.operand == operand]
        if maps:
            contributions = {
                sum(port for _, port in row) for row in zip(*maps, strict=True)
            }
            indices = {a + b for a, b in product(indices, contributions)}
    choices = {i: ports.itineraries[i] for i in sorted(indices)}
    if len({(v.operand_cycles, v.bypasses, v.memory) for v in choices.values()}) != 1:
        raise ValueError(f"{op.form} requires register-dependent operand timing")
    return order, tuple(immediates), tuple(fields), choices


def _schedule_class(
    itinerary: schedule.Itinerary, memory_flags: tuple
) -> d.ScheduleClass:
    uses = tuple(
        d.IssueUse(
            unit.lower(),
            stage.cycles,
            1,
            stage.start_cycle,
            d.IssueUseKind[stage.kind.name],
        )
        for stage in schedule.pipeline_uses(itinerary)
        for unit in stage.resources
    )
    return d.ScheduleClass(
        itinerary.name.lower(),
        d.LatencyKind.EXACT,
        d.ModelQuality.EXACT,
        latency_cycles=max(
            1,
            itinerary.memory.last_cycle if itinerary.memory else 0,
            *itinerary.operand_cycles,
            *(u.stage + u.cycles for u in uses),
        ),
        issue_uses=uses,
        flags=memory_flags,
    )


def _separations(events):
    kinds = {
        "wr": schedule.DependencyKind.RAW,
        "rw": schedule.DependencyKind.WAR,
        "ww": schedule.DependencyKind.WAW,
    }
    for before, after in product(events, repeat=2):
        producer, write = events[before]
        consumer, read = events[after]
        pair = before[0] + after[0]
        if pair == "mm":
            distance = schedule.memory_separation(producer, consumer)
        elif pair in kinds:
            distance = schedule.dependency_separation(
                producer, write, consumer, read, kinds[pair]
            )
        else:
            continue
        yield d.EventSeparation(before, after, distance, d.ModelQuality.EXACT)


def _descriptors():
    instructions = []
    descriptors = []
    classes = {}
    events = {}
    for op in _OPERATIONS:
        order, immediates, fields, choices = _project(op)
        timing = next(iter(choices.values()))
        operands = []
        for ordinal, reg in enumerate(op.results + op.sources):
            result = ordinal < len(op.results)
            index = order.index(reg.field)
            stage = timing.operand_cycles[index]
            bypass = schedule.bypass_class(timing, index) or "none"
            event = f"{'w' if result else 'r'}{stage}_{bypass.lower()}"
            events[event] = (timing, index)
            state = reg.bank in ("za", "zb")
            kind = d.OperandFlag.STATE_WRITE if result else d.OperandFlag.STATE_READ
            operands.append(
                d.Operand(
                    reg.field,
                    d.OperandRole.RESULT if result else d.OperandRole.OPERAND,
                    (d.RegClassAlt(f"aie4.{reg.bank}"),),
                    flags=(kind,) if state else (),
                    ready_stage=stage if result else 0,
                    read_stage=0 if result else stage,
                    write_event=event if result else None,
                    read_event=None if result else event,
                )
            )
        effects = ()
        memory_flags = ()
        if timing.memory:
            event = f"mem{timing.memory.first_cycle}_{timing.memory.last_cycle}"
            events[event] = (timing, 0)
            load = bool(op.results)
            effects = (
                d.Effect(
                    d.EffectKind.READ if load else d.EffectKind.WRITE,
                    d.MemorySpace.GENERIC,
                    width_bits=512 if load else 1024,
                    producer_event=event,
                    consumer_event=event,
                ),
            )
            memory_flags = (
                d.ScheduleClassFlag.MAY_LOAD if load else d.ScheduleClassFlag.MAY_STORE,
            )
        for variant in choices.values():
            classes[variant.name.lower()] = _schedule_class(variant, memory_flags)
        instructions.append(
            Instruction(
                op.form,
                fields,
                tuple(
                    choices[i].name.lower() if i in choices else ""
                    for i in range(max(choices) + 1)
                ),
            )
        )
        assignment = any(d.OperandFlag.STATE_WRITE in x.flags for x in operands)
        descriptors.append(
            d.Descriptor(
                key=f"{_KEY}.{op.name}",
                mnemonic=op.name,
                semantic_tag=None,
                op_kind=d.DescriptorOpKind.CONST
                if op.results and not op.sources
                else d.DescriptorOpKind.OP,
                instruction_classes=()
                if effects
                else (
                    d.InstructionClass.MATRIX
                    if op.form == _MMAC
                    else d.InstructionClass.OTHER,
                ),
                operands=tuple(operands),
                schedule_class=timing.name.lower(),
                effects=effects,
                flags=(d.DescriptorFlag.STATE_ASSIGNMENT,) if assignment else (),
                immediates=immediates,
                asm_forms=(
                    d.AsmForm(
                        mnemonic=op.name,
                        results=tuple(r.field for r in op.results),
                        operands=tuple(r.field for r in op.sources),
                        immediates=tuple(
                            d.AsmImmediate(i.field_name) for i in immediates
                        ),
                    ),
                ),
            )
        )
    names = [n for _, candidates in _BANKS.values() for n in candidates]
    # The selected storage classes are disjoint whole registers. One allocation
    # unit per register models all overlaps, including both store projections.
    units = [u for n in names for u in _REGISTERS[n].atomic_units]
    if len(set(units)) != len(units):
        raise ValueError("overlapping AIE4 classes need shared allocation units")
    resources = sorted({use.resource for v in classes.values() for use in v.issue_uses})
    spec = d.DescriptorSet(
        key=_KEY,
        inline_schedule_model_key=_KEY,
        target_key="amd.xdna.aie4",
        feature_key=None,
        c_header_path=Path(
            "loom/src/loom/target/arch/amd/xdna/aie4/core_descriptors.h"
        ),
        c_source_path=Path(
            "loom/src/loom/target/arch/amd/xdna/aie4/core_descriptors.c"
        ),
        header_guard="LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CORE_DESCRIPTORS_H_",
        public_header="loom/target/arch/amd/xdna/aie4/core_descriptors.h",
        function_name="loom_aie4_core_descriptor_set",
        c_table_prefix="Aie4Core",
        c_enum_prefix="AIE4_CORE",
        generator_version=1,
        physical_registers=tuple(
            d.PhysicalRegister(n, (i,)) for i, n in enumerate(names)
        ),
        reg_classes=tuple(
            d.RegClass(
                f"aie4.{bank}",
                width,
                d.SpillSlotSpace.PRIVATE,
                flags=(
                    d.RegClassFlag.PHYSICAL,
                    d.RegClassFlag.UNSPILLABLE,
                    d.RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
                ),
                target_bank_id=i + 1,
                physical_registers=candidates,
            )
            for i, (bank, (width, candidates)) in enumerate(_BANKS.items())
        ),
        resources=tuple(d.Resource(n, 1, d.ResourceKind.PIPELINE) for n in resources),
        schedule_classes=tuple(classes.values()),
        descriptors=tuple(descriptors),
        timing_events=tuple(d.TimingEvent(ev) for ev in events),
        event_separations=tuple(_separations(events)),
        supports_native_scheduling=True,
        requires_explicit_asm_surface=True,
    )
    return spec, tuple(instructions)


AIE4_CORE_DESCRIPTOR_SET, AIE4_CORE_INSTRUCTIONS = _descriptors()
