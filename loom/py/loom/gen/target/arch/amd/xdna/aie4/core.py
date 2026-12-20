# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Emit Low descriptors and the reachable AIE4 register/slot projections."""

import argparse
from pathlib import Path

from loom.gen.support.files import write_text_file
from loom.gen.target.low.low_descriptors import generate_descriptor_set
from loom.target.arch.amd.xdna.aie.encoding import BundleInstance, InstructionEncoding, InstructionInstance, encode_bundle
from loom.target.arch.amd.xdna.aie4.core_descriptors import (
    AIE4_CORE_DESCRIPTOR_SET,
    AIE4_CORE_INSTRUCTIONS,
    AIE4_CORE_REGISTER_BANKS,
    AIE4_CORE_SPILL_VIEWS,
)
from loom.target.arch.amd.xdna.aie4.core_encoding_data import CORE_ENCODING_TABLE
from loom.target.arch.amd.xdna.aie4.core_machine_data import CORE_REGISTER_ENCODINGS
from loom.target.low_descriptors import OperandFlag, OperandRole


def _initializer(cell):
    if isinstance(cell, int):
        return f"UINT64_C({cell})" if cell > 0xFFFFFFFF else str(cell)
    return "{" + ", ".join(_initializer(v) for v in cell) + "}"


def _compact_type(maximum: int) -> str:
    if maximum > 0xFFFF:
        raise ValueError(f"native encoding table value {maximum} exceeds uint16")
    return "uint8_t" if maximum <= 0xFF else "uint16_t"


def _loop_padding(idles: dict[str, InstructionEncoding]) -> tuple[list[tuple[int, int]], bytes]:
    """Largest single idle packet fitting each two-byte increment."""
    table = CORE_ENCODING_TABLE
    packets = {}
    for fmt in table.bundle_formats:
        width = fmt.bit_count // 8
        if width not in packets:
            bundle = BundleInstance(fmt.name, tuple(InstructionInstance(idles[f.slot].name) for f in fmt.fields))
            packets[width] = encode_bundle(table, bundle)
    # A short idle can always grow by two bytes. A single full packet covers LE.
    assert 2 in packets and 4 in packets and 32 in packets
    spans = [(0, 0)]
    data = bytearray()
    for width in range(2, 34, 2):
        if width in packets:
            spans.append((len(data), width))
            data.extend(packets[width])
        else:
            spans.append(spans[-1])
    # The writer reserves one short packet for the second cycle. Check its
    # greedy split up to a 30-byte gap plus two existing short idle packets.
    for width in range(4, 36, 2):
        assert width - spans[(width - 2) // 2][1] in packets
    return spans, bytes(data)


def _call_registers(spec, registers):
    """Project hardware register units into the allocator's storage order."""
    first_registers = [0] * len(spec.reg_class_slots)
    units = {}
    for bank_id, bank in enumerate(spec.reg_class_slots):
        if bank is None:
            continue
        names = AIE4_CORE_REGISTER_BANKS[bank_id]
        first_registers[bank_id] = registers[names[0]]
        storage_key = 0 if bank.physical_registers else bank.alias_set_id or 0x10000 + bank_id
        for offset, name in enumerate(names):
            unit = registers[name]
            location = unit if bank.physical_registers else offset
            units.setdefault(unit, (storage_key, location, bank_id, unit))
    # Subclasses such as RDIV alias the scalar bank. Emit each physical unit
    # once, grouping adjacent units into runs within their canonical bank.
    ranges = []
    for _, location, bank_id, unit in sorted(units.values()):
        if ranges:
            start, base, bank, count = ranges[-1]
            if bank == bank_id and unit == start + count and location == base + count:
                ranges[-1] = (start, base, bank, count + 1)
                continue
        ranges.append((unit, location, bank_id, 1))
    return first_registers, ranges, len(units)


def _spill_transfers(spec):
    """Share whole-register loads and stores across their restricted views."""
    ordinals = {op.mnemonic: i for i, op in enumerate(spec.descriptors)}
    banks = {bank.name: bank for bank in spec.reg_classes}
    classes = [[0, 0] for _ in spec.reg_class_slots]
    recipes = [(0, 0, 0, 0)]
    pieces = []
    shared = {}
    for bank_id, views in AIE4_CORE_SPILL_VIEWS.items():
        for index, view in enumerate(views):
            if view not in shared:
                load, store = (ordinals[f"{kind}.{view}"] for kind in ("load", "store"))
                carrier = banks[spec.descriptors[load].operands[0].reg_alts[0].reg_class]
                units = index + 1
                for ordinal in (load, store):
                    op = spec.descriptors[ordinal]
                    data, pointer = op.operands
                    (offset,) = op.immediates
                    (effect,) = op.effects
                    if (data.reg_alts[0].reg_class, data.unit_count, pointer.reg_alts[0].reg_class, offset.field_name, effect.width_bits) != (
                        carrier.name,
                        units,
                        "aie4.p",
                        "imm",
                        carrier.spill_unit_bits * units,
                    ):
                        raise ValueError(f"{op.key} does not transfer the complete {view} register")
                shared[view] = len(recipes)
                recipes.append((carrier.class_id, len(pieces), 1, units))
                pieces.append((((0, load), (0, store)), (0, 0), 0, carrier.spill_unit_bits // 8, 0, 0))
            classes[bank_id][index] = shared[view]
    return classes, recipes, pieces


def _encoding() -> tuple[str, str, str]:
    spec = AIE4_CORE_DESCRIPTOR_SET
    classes = {s.name: i for i, s in enumerate(spec.schedule_classes)}
    registers = {r.name: i for i, r in enumerate(spec.physical_registers)}
    instructions = {i.name: i for i in CORE_ENCODING_TABLE.instructions}
    slots = {slot: i for i, slot in enumerate(sorted({instructions[op.form].slot for op in AIE4_CORE_INSTRUCTIONS}))}
    lines = []

    def emit(kind, name, entries, dimensions=""):
        lines.append(f"static const {kind} k{name}[]{dimensions} = {{")
        lines.extend("  " + _initializer(v) + "," for v in entries)
        lines.append("};")

    forms, fields, cells, choices = [], [], [], []
    shared = {}
    for op, descriptor in zip(AIE4_CORE_INSTRUCTIONS, spec.descriptors, strict=True):
        ins = instructions[op.form]
        domains = tuple((registers[first], shift) for first, shift in op.registers)
        written = sum(1 << i for i, operand in enumerate(descriptor.operands) if operand.role in (OperandRole.RESULT, OperandRole.OPERAND_RESULT) or OperandFlag.STATE_WRITE in operand.flags)
        if written > 0xFF:
            raise ValueError(f"{op.form} has more than eight register write positions")
        cascade = {"scd": 1, "mcd": 2}.get(op.stream, 0)
        forms.append((ins.fixed_value, len(fields), len(choices), len(op.fields), slots[ins.slot], ins.delay_slot_count, cascade, written, domains))
        for field in op.fields:
            if field.cells not in shared:
                shared[field.cells] = len(cells)
                cells.extend(field.cells)
            bias = shared[field.cells] - registers[field.first_register]
            fields.append((bias, field.placement, field.operand))
        choices.extend(classes[v] if v else 0 for v in op.choices)
    emit("loom_aie4_form_t", "Forms", forms)
    emit("loom_aie4_field_t", "Fields", fields)
    emit("loom_aie4_register_t", "Registers", cells)
    emit("uint16_t", "Choices", choices)

    spill_classes, recipes, pieces = _spill_transfers(spec)
    emit("uint8_t", "SpillClassRecipes", spill_classes, "[2]")
    emit("loom_aie_spill_recipe_t", "SpillRecipes", recipes)
    emit("loom_aie_spill_piece_t", "SpillPieces", pieces)

    # Project compact worker packets and the full 32-byte packets used
    # at LE. A full packet can carry any subset of its native slots.
    packets = CORE_ENCODING_TABLE.index_bundle_formats()
    idles = {op.slot: op for op in instructions.values() if op.name.startswith("NOP")}
    masks = [0] * (1 << len(slots))
    formats = [(bytes(1), 0, 0, 2)]
    loop_formats = []
    windows = []
    for occupied, bundle in packets.items():
        full = bundle.bit_count == 256
        if not full and not occupied.issubset(slots):
            continue
        selected = [f for f in bundle.fields if f.slot in slots]
        mask = sum(1 << slots[f.slot] for f in selected)
        if full:
            # Only the zero-valued NOP lies outside the worker vocabulary.
            assert all(idles[slot].fixed_value == 0 for slot in occupied.difference(slots))
            loop_formats.append((mask, len(formats)))
        else:
            masks[mask] = len(formats)
        formats.append((bundle.fixed_prefix, len(windows), len(selected), bundle.bit_count // 8))
        windows.extend((slots[f.slot], *bundle.slot_window(f)) for f in selected)
    assert all(any(mask & full == mask for full, _ in loop_formats) for mask, idx in enumerate(masks) if idx)
    emit("loom_aie4_loop_format_t", "LoopFormats", loop_formats)
    emit("uint64_t", "SlotNops", [idles[slot].fixed_value for slot in slots])
    emit(_compact_type(len(formats) - 1), "BundleIDs", masks)
    emit("loom_aie4_format_t", "Formats", formats)
    emit("loom_aie_bundle_field_t", "Windows", windows)

    def standalone(name, *fields):
        singleton = packets[frozenset((instructions[name].slot,))]
        packet = BundleInstance(singleton.name, (InstructionInstance(name, fields),))
        return encode_bundle(CORE_ENCODING_TABLE, packet)

    nop = standalone("NOP")
    ret = standalone("RET") + instructions["RET"].delay_slot_count * nop
    emit("uint8_t", "Return", ret)
    if len(nop) != 2 or any(f[-1] % len(nop) for f in formats):
        raise ValueError("NOP must divide every AIE4 packet size")
    emit("uint8_t", "Nop", nop)
    emit("uint8_t", "Tail", standalone("DONE") + 6 * nop + ret)
    spans, padding = _loop_padding(idles)
    emit("loom_aie4_idle_packet_t", "IdlePackets", spans)
    emit("uint8_t", "Padding", padding)

    # Each MOVXM is a single 64-bit packet. Project the immediate slices
    # directly into the final packets, in architectural LS, LE, LC order.
    count_register = CORE_REGISTER_ENCODINGS.adapter_value("OP_mMvSclDstCg", "lc")
    setup, fixups = [], []
    for name, operands in (
        ("MOVXM_lng_cg_ls_abs", ()),
        ("MOVXM_lng_cg_le_abs", ()),
        ("MOVXM_lng_cg", (("dst", count_register),)),
    ):
        ins = instructions[name]
        bundle = packets[frozenset((ins.slot,))]
        packet = standalone(name, *operands, ("i", 0))
        assert len(packet) == 8
        _, shift = bundle.slot_window(bundle.fields[0])
        immediate = next(f for f in ins.fields if f.name == "i")
        fixups.extend((bits.placement + shift, len(setup), bits.value_bit) for bits in immediate.ranges)
        setup.append(int.from_bytes(packet, "little"))
    emit("uint64_t", "LoopSetup", setup)
    emit("loom_aie4_loop_fixup_t", "LoopFixups", fixups)
    # The last issue is one cycle before the next iteration. Later
    # instructions cannot see any prior register deadline or occupied port.
    overlap = (
        max(
            max(s.minimum_issue_separation_cycles for s in spec.event_separations),
            max(use.stage + use.cycles for row in spec.schedule_classes for use in row.issue_uses),
        )
        - 1
    )
    encoding = "\n".join(lines) + "\n"
    lines.clear()
    first_registers, ranges, unit_count = _call_registers(spec, registers)
    emit("loom_aie4_register_unit_t", "BankFirstRegisters", first_registers)
    emit("loom_aie4_clobber_range_t", "ClobberRanges", ranges)
    types = [
        f"#define LOOM_AIE4_REGISTER_UNIT_COUNT {unit_count}",
        f"typedef {_compact_type(max(unit_count, len(spec.reg_classes)))} loom_aie4_register_unit_t;",
        f"#define LOOM_AIE4_LINK_REGISTER {registers['lr']}",
        f"#define LOOM_AIE4_LINK_POINTER {registers['p7']}",
        f"#define LOOM_AIE4_LOOP_OVERLAP_CYCLES {overlap}",
        f"#define LOOM_AIE4_SLOT_COUNT {len(slots)}",
        f"#define LOOM_AIE4_MAX_REGISTERS {max(len(op.operands) for op in spec.descriptors)}",
        f"#define LOOM_AIE4_PACKET_FIXED_BYTES {max(len(row[0]) for row in formats)}",
        f"typedef {_compact_type(max(code for code, _ in cells))} loom_aie4_register_code_t;",
        f"typedef {_compact_type(max(port for _, port in cells))} loom_aie4_register_port_t;",
    ]
    return "\n".join(types) + "\n", encoding, "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--header", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--encoding-types", type=Path, required=True)
    parser.add_argument("--encoding", type=Path, required=True)
    parser.add_argument("--call-registers", type=Path, required=True)
    args = parser.parse_args()
    spec = AIE4_CORE_DESCRIPTOR_SET
    generated = generate_descriptor_set(spec, required_schedule_class_names=tuple(s.name for s in spec.schedule_classes))
    write_text_file(args.header, generated.header)
    write_text_file(args.source, generated.source)
    types, encoding, call_registers = _encoding()
    write_text_file(args.encoding_types, types)
    write_text_file(args.encoding, encoding)
    write_text_file(args.call_registers, call_registers)


if __name__ == "__main__":
    main()
