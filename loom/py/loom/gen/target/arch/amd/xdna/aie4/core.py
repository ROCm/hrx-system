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
from loom.target.arch.amd.xdna.aie.encoding import BundleInstance, InstructionInstance, encode_bundle
from loom.target.arch.amd.xdna.aie4.core_descriptors import (
    AIE4_CORE_DESCRIPTOR_SET,
    AIE4_CORE_INSTRUCTIONS,
)
from loom.target.arch.amd.xdna.aie4.core_encoding_data import CORE_ENCODING_TABLE


def _initializer(cell):
    if isinstance(cell, int):
        return f"UINT64_C({cell})" if cell > 0xFFFFFFFF else str(cell)
    return "{" + ", ".join(_initializer(v) for v in cell) + "}"


def _encoding() -> str:
    spec = AIE4_CORE_DESCRIPTOR_SET
    classes = {s.name: i for i, s in enumerate(spec.schedule_classes)}
    registers = {r.name: i for i, r in enumerate(spec.physical_registers)}
    instructions = {i.name: i for i in CORE_ENCODING_TABLE.instructions}
    slots = sorted({instructions[op.form].slot for op in AIE4_CORE_INSTRUCTIONS})
    lines = [
        f"#define LOOM_AIE4_SLOT_COUNT {len(slots)}",
        f"#define LOOM_AIE4_MAX_REGISTERS {max(len(op.operands) for op in spec.descriptors)}",
    ]

    def emit(kind, name, entries):
        lines.append(f"static const {kind} k{name}[] = {{")
        lines.extend("  " + _initializer(v) + "," for v in entries)
        lines.append("};")

    forms, fields, cells, choices = [], [], [], []
    shared = {}
    for op in AIE4_CORE_INSTRUCTIONS:
        ins = instructions[op.form]
        forms.append((ins.fixed_value, len(fields), len(choices), len(op.fields), slots.index(ins.slot)))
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

    # Only the slot combinations of actual Low instructions occupy tables.
    # The fixed tail executes outside the instruction scheduler.
    masks = [0] * (1 << len(slots))
    formats = [(0, 0, 0, 0)]
    windows = []
    single = {}
    for bundle in CORE_ENCODING_TABLE.bundle_formats:
        if len(bundle.fields) == 1:
            single[bundle.fields[0].slot] = bundle.name
        if any(f.slot not in slots for f in bundle.fields):
            continue
        mask = sum(1 << slots.index(f.slot) for f in bundle.fields)
        if masks[mask] or bundle.fixed_value > 0xFFFF:
            raise ValueError(f"{bundle.name}: incompatible AIE4 bundle header")
        masks[mask] = len(formats)
        formats.append((bundle.fixed_value, len(windows), len(bundle.fields), bundle.bit_count // 8))
        windows.extend((slots.index(f.slot), *bundle.slot_window(f)) for f in bundle.fields)
    if any(not masks[1 << i] for i in range(len(slots))):
        raise ValueError("a selected slot cannot issue alone")
    emit("uint8_t", "BundleIDs", masks)
    emit("loom_aie4_format_t", "Formats", formats)
    emit("loom_aie_bundle_field_t", "Windows", windows)

    def standalone(name):
        packet = BundleInstance(single[instructions[name].slot], (InstructionInstance(name),))
        return encode_bundle(CORE_ENCODING_TABLE, packet)

    nop = standalone("NOP")
    if len(nop) != 2 or any(f[-1] % len(nop) for f in formats):
        raise ValueError("NOP must divide every AIE4 packet size")
    emit("uint8_t", "Nop", nop)
    emit("uint8_t", "Tail", standalone("DONE") + 6 * nop + standalone("RET") + 5 * nop)
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--header", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--encoding", type=Path, required=True)
    args = parser.parse_args()
    spec = AIE4_CORE_DESCRIPTOR_SET
    generated = generate_descriptor_set(spec, required_schedule_class_names=tuple(s.name for s in spec.schedule_classes))
    write_text_file(args.header, generated.header)
    write_text_file(args.source, generated.source)
    write_text_file(args.encoding, _encoding())


if __name__ == "__main__":
    main()
