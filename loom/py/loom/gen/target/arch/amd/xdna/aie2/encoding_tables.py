# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Generates package-owned AIE2 encoding and machine tables."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from loom.gen.support.c import c_string_literal
from loom.gen.support.files import write_text_file
from loom.gen.support.generated_file import line_comment_header
from loom.gen.target.arch.amd.xdna.aie2 import machine_tables
from loom.gen.target.low.compiler import compile_descriptor_set
from loom.gen.target.low.low_descriptors import generate_descriptor_set
from loom.target.arch.amd.xdna.aie.encoding import (
    InstructionEncoding,
    encode_witness,
    instruction_fixed_pattern_overlaps,
    validate_encoding_table,
)
from loom.target.arch.amd.xdna.aie2.core_descriptors import (
    AIE2_CORE_DESCRIPTOR_SET,
    REGISTER_PART_PATHS,
)
from loom.target.arch.amd.xdna.aie2.core_encoding_data import (
    CORE_ENCODING_TABLE,
    CORE_ENCODING_WITNESSES,
    LLVM_AIE_SOURCE_COMMIT,
    MAX_PACKET_BYTES,
    SLOT_BIT_COUNTS,
)
from loom.target.arch.amd.xdna.aie2.core_machine_data import (
    CORE_MACHINE_TABLE,
    CORE_REGISTER_ENCODINGS,
)

_NATIVE_MAX_BUNDLE_SLOT_COUNT = 8


def _hex_u64(value: int) -> str:
    return f"UINT64_C(0x{value:016x})"


def _byte_initializer(value: int) -> str:
    values = value.to_bytes(MAX_PACKET_BYTES, "little")
    return "{" + ", ".join(f"0x{byte:02x}" for byte in values) + "}"


def _slot_c_id(slot: str) -> str:
    if slot not in SLOT_BIT_COUNTS:
        raise ValueError(f"unknown AIE2 physical slot '{slot}'")
    return f"LOOM_AIE2_SLOT_{slot.upper()}"


def _build_name_table(names: Sequence[str], table_name: str) -> tuple[dict[str, tuple[int, int]], list[str]]:
    rows: dict[str, tuple[int, int]] = {}
    offset = 0
    lines = [f"static const char {table_name}[] ="]
    for name in names:
        encoded_name = name.encode("ascii")
        if len(encoded_name) > 0xFF:
            raise ValueError(f"AIE2 table name '{name}' exceeds uint8 length")
        if offset > 0xFFFF:
            raise ValueError(f"{table_name} exceeds uint16 offsets")
        rows[name] = (offset, len(encoded_name))
        lines.append(f'    "{c_string_literal(name)}\\0"')
        offset += len(encoded_name) + 1
    if offset > 0x10000:
        raise ValueError(f"{table_name} exceeds uint16 addressable bytes")
    lines[-1] += ";"
    return rows, lines


def _emit_encoding_tables() -> str:
    validate_encoding_table(CORE_ENCODING_TABLE, SLOT_BIT_COUNTS, maximum_packet_bytes=MAX_PACKET_BYTES)
    for witness in CORE_ENCODING_WITNESSES:
        actual_bytes = encode_witness(CORE_ENCODING_TABLE, witness)
        if actual_bytes != witness.expected_bytes:
            raise ValueError(f"{witness.symbol}: generated model produced {actual_bytes.hex()}, expected {witness.expected_bytes.hex()}")

    instructions = tuple(sorted(CORE_ENCODING_TABLE.instructions, key=lambda row: row.name))
    bundle_formats = tuple(sorted(CORE_ENCODING_TABLE.bundle_formats, key=lambda row: row.name))
    instruction_ids = {instruction.name: index for index, instruction in enumerate(instructions, start=1)}
    field_names = tuple(sorted({field.name for instruction in instructions for field in instruction.fields}))
    field_ids = {field_name: index for index, field_name in enumerate(field_names, start=1)}
    if len(instructions) > 0xFFFF:
        raise ValueError("instruction table exceeds uint16 identifiers")
    if len(bundle_formats) > 0xFFFF:
        raise ValueError("bundle format table exceeds uint16 identifiers")
    if len(field_names) > 0xFF:
        raise ValueError("instruction field table exceeds compact uint8 identifiers")

    mapping_keys = tuple(sorted({field.ranges for instruction in instructions for field in instruction.fields}))
    if len(mapping_keys) > 0x100:
        raise ValueError("mapping pattern table exceeds compact uint8 identifiers")
    mapping_pattern_ids = {mapping_key: index for index, mapping_key in enumerate(mapping_keys)}

    mapping_range_lines: list[str] = []
    mapping_pattern_lines: list[str] = []
    mapping_range_count = 0
    for ranges in mapping_keys:
        if mapping_range_count > 0xFF:
            raise ValueError("mapping range table exceeds compact uint8 offsets")
        if len(ranges) > 0xFF:
            raise ValueError("mapping pattern exceeds compact uint8 range counts")
        value_bit_count = sum(part.bit_count for part in ranges)
        if value_bit_count > 64:
            raise ValueError("mapping pattern value width exceeds uint64")
        mapping_pattern_lines.append(f"    {{.bit_range_offset = {mapping_range_count}, .bit_range_count = {len(ranges)}, .value_bit_count = {value_bit_count}}},")
        for target_bit, value_bit, bit_count in ranges:
            mapping_range_lines.append(f"    {{.target_bit = {target_bit}, .value_bit = {value_bit}, .bit_count = {bit_count}}},")
        mapping_range_count += len(ranges)
    if mapping_range_count > 0x100:
        raise ValueError("mapping range table exceeds compact uint8 address space")

    instruction_field_keys = tuple(
        sorted(
            {
                (
                    field_ids[field.name],
                    mapping_pattern_ids[field.ranges],
                )
                for instruction in instructions
                for field in instruction.fields
            }
        )
    )
    if len(instruction_field_keys) > 0x100:
        raise ValueError("instruction field layout table exceeds compact uint8 identifiers")
    instruction_field_ids = {field_key: index for index, field_key in enumerate(instruction_field_keys)}
    instruction_field_lines = [f"    {{.field_id = {field_id}, .mapping_pattern_id = {mapping_pattern_id}}}," for field_id, mapping_pattern_id in instruction_field_keys]

    slot_order = tuple(SLOT_BIT_COUNTS)
    slot_indices = {slot: index for index, slot in enumerate(slot_order)}

    def instruction_layout_key(
        instruction: InstructionEncoding,
    ) -> tuple[int, int, tuple[int, ...]]:
        return (
            slot_indices[instruction.slot],
            instruction.fixed_mask,
            tuple(instruction_field_ids[(field_ids[field.name], mapping_pattern_ids[field.ranges])] for field in instruction.fields),
        )

    instruction_layout_keys = tuple(sorted({instruction_layout_key(instruction) for instruction in instructions}))
    if len(instruction_layout_keys) > 0xFFFF:
        raise ValueError("instruction layout table exceeds uint16 identifiers")
    instruction_layout_ids = {layout_key: index for index, layout_key in enumerate(instruction_layout_keys)}
    instruction_layout_fixed_mask_lines: list[str] = []
    instruction_layout_lines: list[str] = []
    instruction_layout_field_ref_lines: list[str] = []
    for slot_index, fixed_mask, field_refs in instruction_layout_keys:
        field_ref_offset = len(instruction_layout_field_ref_lines)
        if field_ref_offset > 0xFFFF:
            raise ValueError("instruction layout field refs exceed uint16 offsets")
        if len(field_refs) > 0xFF:
            raise ValueError("instruction layout exceeds compact uint8 field counts")
        instruction_layout_fixed_mask_lines.append(f"    {_hex_u64(fixed_mask)},")
        instruction_layout_lines.append(f"    {{.field_ref_offset = UINT16_C({field_ref_offset}), .field_count = {len(field_refs)}, .slot_id = {_slot_c_id(slot_order[slot_index])}}},")
        instruction_layout_field_ref_lines.extend(f"    {field_ref}," for field_ref in field_refs)
    if len(instruction_layout_field_ref_lines) > 0xFFFF:
        raise ValueError("instruction layout field refs exceed uint16 rows")

    instruction_name_rows, instruction_name_lines = _build_name_table(
        [instruction.name for instruction in instructions],
        "kLoomAie2InstructionNames",
    )
    instruction_form_lines = ["    {0},"]
    instruction_fixed_value_lines = ["    UINT64_C(0),"]
    for instruction in instructions:
        name_offset, name_length = instruction_name_rows[instruction.name]
        layout_id = instruction_layout_ids[instruction_layout_key(instruction)]
        instruction_form_lines.append(
            f"    {{.name_offset = UINT16_C({name_offset}), .layout_id = UINT16_C({layout_id}), .name_length = {name_length}, .delay_slot_count = {instruction.delay_slot_count}}},"
        )
        instruction_fixed_value_lines.append(f"    {_hex_u64(instruction.fixed_value)},")

    bundle_name_rows, bundle_name_lines = _build_name_table(
        [bundle_format.name for bundle_format in bundle_formats],
        "kLoomAie2BundleNames",
    )
    bundle_field_lines: list[str] = []
    bundle_layout_lines = ["    {.fixed_mask = {0}},"]
    bundle_index_lines: list[str] = []
    idle_formats: dict[int, tuple[int, int]] = {}
    for format_id, bundle_format in enumerate(bundle_formats, start=1):
        # Prefer the fewest physical slots when widening an idle cycle.
        width = bundle_format.bit_count // 8
        idle = (len(bundle_format.fields), format_id)
        idle_formats[width] = min(idle_formats.get(width, idle), idle)
        field_offset = len(bundle_field_lines)
        if field_offset > 0xFFFF:
            raise ValueError("bundle field table exceeds uint16 offsets")
        if len(bundle_format.fields) > _NATIVE_MAX_BUNDLE_SLOT_COUNT:
            raise ValueError(f"{bundle_format.name} has {len(bundle_format.fields)} slots; native decoded-bundle capacity is {_NATIVE_MAX_BUNDLE_SLOT_COUNT}")
        slot_bits: list[str] = []
        for field in bundle_format.fields:
            slot_id = _slot_c_id(field.slot)
            byte_offset, shift = bundle_format.slot_window(field)
            bundle_field_lines.append(f"    {{.slot_id = {slot_id}, .byte_offset = {byte_offset}, .shift = {shift}}},")
            slot_bits.append(f"(1u << ({slot_id} - 1))")
        slot_mask = " | ".join(slot_bits)
        bundle_index_lines.append(f"    [{slot_mask}] = {format_id},")
        name_offset, name_length = bundle_name_rows[bundle_format.name]
        bundle_layout_lines.extend(
            [
                "    {",
                f"        .fixed_mask = {_byte_initializer(bundle_format.fixed_mask)},",
                f"        .fixed_value = {_byte_initializer(bundle_format.fixed_value)},",
                f"        .name_offset = UINT16_C({name_offset}),",
                f"        .field_offset = UINT16_C({field_offset}),",
                f"        .name_length = {name_length},",
                f"        .bit_count = {bundle_format.bit_count},",
                f"        .field_count = {len(bundle_format.fields)},",
                f"        .slot_mask = {slot_mask},",
                "    },",
            ]
        )
    if len(bundle_field_lines) > 0xFFFF:
        raise ValueError("bundle field table exceeds uint16 rows")
    idle_widths = range(2, MAX_PACKET_BYTES + 1, 2)
    if set(idle_widths) != idle_formats.keys():
        raise ValueError("idle packets must cover each two-byte increment through a full fetch group")

    slot_bit_count_lines = [f"    [{_slot_c_id(slot)}] = {SLOT_BIT_COUNTS[slot]}," for slot in slot_order]
    nops = tuple(
        instructions[instruction_ids[name] - 1]
        for name in (
            "NOP",
            "NOPA",
            "NOPB",
            "NOPM",
            "NOPS",
            "NOPV",
            "NOPX",
            "NOPXM",
        )
    )
    if sorted(nop.slot for nop in nops) != sorted(slot_order) or any(nop.fields for nop in nops):
        raise ValueError("each AIE2 slot must have exactly one fixed NOP")
    search_order: list[int] = []
    search_range_lines: list[str] = []
    for slot in slot_order:
        offset = len(search_order)
        slot_instructions = tuple(instruction for instruction in instructions if instruction.slot == slot)
        if offset > 0xFFFF or len(slot_instructions) > 0xFFFF:
            raise ValueError(f"{slot}: instruction search range exceeds uint16")
        search_order.extend(instruction_ids[instruction.name] for instruction in slot_instructions)
        search_range_lines.extend(
            [
                f"    [{_slot_c_id(slot)}] = {{",
                f"        .offset = UINT16_C({offset}),",
                f"        .count = UINT16_C({len(slot_instructions)}),",
                "    },",
            ]
        )
    if len(search_order) > 0xFFFF:
        raise ValueError("instruction search-order table exceeds uint16")

    overlap_lines = [f"//   {left} <-> {right}" for left, right in instruction_fixed_pattern_overlaps(CORE_ENCODING_TABLE)]

    lines = [
        "// Copyright 2026 The IREE Authors",
        "//",
        "// Licensed under the Apache License v2.0 with LLVM Exceptions.",
        "// See https://llvm.org/LICENSE.txt for license information.",
        "// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception",
        "",
        *line_comment_header(
            "//",
            generator="loom.gen.target.arch.amd.xdna.aie2.encoding_tables",
        ),
        "// Fixed-pattern instruction overlaps retained for candidate decoding:",
        *overlap_lines,
        "",
        "static_assert(LOOM_AIE2_SLOT_INVALID == 0,",
        '              "AIE2 slot tables reserve index zero");',
        f"static_assert(LOOM_AIE2_SLOT_COUNT == {len(SLOT_BIT_COUNTS) + 1},",
        '              "AIE2 slot table must cover every public identifier");',
        "static_assert(LOOM_AIE2_ENCODING_MAX_PACKET_SIZE ==",
        f"                  {MAX_PACKET_BYTES}u,",
        '              "AIE2 packet storage must match generated tables");',
        "static_assert(LOOM_AIE2_ENCODING_MAX_BUNDLE_SLOT_COUNT ==",
        f"                  {_NATIVE_MAX_BUNDLE_SLOT_COUNT}u,",
        '              "AIE2 decoded slot storage must match generated tables");',
        "",
        "static const iree_string_view_t",
        "    kLoomAie2EncodingLlvmAieSourceCommit =",
        f'        IREE_SVL("{LLVM_AIE_SOURCE_COMMIT}");',
        "",
        "static const uint8_t",
        "    kLoomAie2SlotBitCounts[LOOM_AIE2_SLOT_COUNT] = {",
        *slot_bit_count_lines,
        "};",
        "",
        "static const uint64_t kLoomAie2SlotNops[LOOM_AIE2_SLOT_COUNT] = {",
        *(f"    [{_slot_c_id(nop.slot)}] = {_hex_u64(nop.fixed_value)}," for nop in nops),
        "};",
        "",
        "static const iree_string_view_t kLoomAie2EncodingFieldNames[] = {",
        '    IREE_SVL(""),',
        *(f'    IREE_SVL("{c_string_literal(field_name)}"),' for field_name in field_names),
        "};",
        "",
        "static const loom_aie2_encoding_bit_range_t",
        "    kLoomAie2EncodingBitRanges[] = {",
        *mapping_range_lines,
        "};",
        "",
        "static const loom_aie2_encoding_mapping_pattern_t",
        "    kLoomAie2EncodingMappingPatterns[] = {",
        *mapping_pattern_lines,
        "};",
        "",
        "static const loom_aie2_instruction_field_layout_t",
        "    kLoomAie2InstructionFieldLayouts[] = {",
        *instruction_field_lines,
        "};",
        "",
        "static const uint8_t kLoomAie2InstructionLayoutFieldRefs[] = {",
        *instruction_layout_field_ref_lines,
        "};",
        "",
        "static const uint64_t kLoomAie2InstructionLayoutFixedMasks[] = {",
        *instruction_layout_fixed_mask_lines,
        "};",
        "",
        "static const loom_aie2_instruction_layout_t",
        "    kLoomAie2InstructionLayouts[] = {",
        *instruction_layout_lines,
        "};",
        "",
        *instruction_name_lines,
        "",
        "static const uint64_t kLoomAie2InstructionFixedValues[] = {",
        *instruction_fixed_value_lines,
        "};",
        "",
        "static const loom_aie2_instruction_form_t",
        "    kLoomAie2InstructionForms[] = {",
        *instruction_form_lines,
        "};",
        "",
        "static const loom_aie_bundle_field_t kLoomAie2BundleFields[] = {",
        *bundle_field_lines,
        "};",
        "",
        *bundle_name_lines,
        "",
        "static const loom_aie2_bundle_layout_t kLoomAie2BundleLayouts[] = {",
        *bundle_layout_lines,
        "};",
        "",
        f"static const uint{8 if len(bundle_formats) <= 255 else 16}_t",
        "    kLoomAie2BundleFormatsByMask[1u << (LOOM_AIE2_SLOT_COUNT - 1)] = {",
        *bundle_index_lines,
        "};",
        "",
        f"static const uint{8 if len(bundle_formats) <= 255 else 16}_t kLoomAie2IdleFormats[] = {{",
        "    " + ", ".join(str(idle_formats[width][1]) for width in idle_widths) + ",",
        "};",
        "",
        "static const uint16_t kLoomAie2InstructionSearchOrder[] = {",
        *(f"    UINT16_C({instruction_id})," for instruction_id in search_order),
        "};",
        "",
        "static const loom_aie2_instruction_search_range_t",
        "    kLoomAie2InstructionSearchRanges[LOOM_AIE2_SLOT_COUNT] = {",
        *search_range_lines,
        "};",
        "",
    ]
    return "\n".join(lines)


def _emit_register_tables() -> str:
    """Emits AIE2 register-part unit masks and split register encodings."""
    compiled = compile_descriptor_set(AIE2_CORE_DESCRIPTOR_SET)
    machine_registers = {row.name: row for row in CORE_MACHINE_TABLE.physical_registers}
    classes = {row.name: row for row in AIE2_CORE_DESCRIPTOR_SET.reg_classes}
    if any(len(row.atomic_units) > 32 for row in machine_registers.values()):
        raise ValueError("AIE2 register units exceed uint32 ordinal masks")
    part_masks: list[int] = []
    for part in compiled.register_parts:
        paths = REGISTER_PART_PATHS.get(part.reg_class)
        if paths is None:
            raise ValueError(f"{part.name}: register part has no physical path set")
        if part.mask >> len(paths):
            raise ValueError(f"{part.name}: register part has no physical projection")
        masks = set()
        for name in classes[part.reg_class].physical_registers:
            register = machine_registers[name]
            selected_units = set()
            for index, path in enumerate(paths):
                if not part.mask & (1 << index):
                    continue
                selected = name
                for step in path:
                    selected_register = machine_registers[selected]
                    try:
                        sub_index = selected_register.subregister_indices.index(step)
                    except ValueError as exc:
                        raise ValueError(f"{part.name}: {name} has no subregister path {path}") from exc
                    selected = selected_register.subregisters[sub_index]
                selected_units.update(machine_registers[selected].atomic_units)
            if not selected_units or not selected_units <= set(register.atomic_units):
                raise ValueError(f"{part.name}: invalid unit projection for {name}")
            masks.add(sum(1 << index for index, unit in enumerate(register.atomic_units) if unit in selected_units))
        if len(masks) != 1 or max(masks) > 0xFF:
            raise ValueError(f"{part.name}: candidates require distinct or wider unit masks")
        part_masks.append(masks.pop())

    # Register fields with a disjoint-bits encoding keep their complete range
    # list here; Low descriptors carry only the primary placement.
    sorted_instructions = tuple(sorted(CORE_ENCODING_TABLE.instructions, key=lambda item: item.name))
    split_rows: list[tuple[int, int, int, int]] = []
    split_ranges: list[tuple[int, int, int]] = []
    for descriptor_ordinal, descriptor in enumerate(compiled.descriptors):
        instruction = sorted_instructions[descriptor.encoding_id - 1]
        fields = {field.name: field for field in instruction.fields}
        for operand_index, operand in enumerate(descriptor.operands):
            if operand.encoding_field_id == 0:
                continue
            field = fields.get(operand.field_name)
            if field is None or len(field.ranges) <= 1:
                continue
            range_offset = len(split_ranges)
            split_rows.append(
                (
                    descriptor_ordinal,
                    operand_index,
                    range_offset,
                    len(field.ranges),
                )
            )
            split_ranges.extend((part.target_bit, part.value_bit, part.bit_count) for part in field.ranges)
    if len(split_rows) > 0xFFFF:
        raise ValueError("AIE2 split-register descriptions exceed uint16 ordinals")
    lines = [
        *line_comment_header("//", generator="loom.gen.target.arch.amd.xdna.aie2.encoding_tables"),
        "static const uint32_t kRegisterPartAtomicUnitMasks[] = {",
        *(f"    0x{value:02x}," for value in part_masks),
        "};",
        "",
        "typedef struct loom_aie2_split_register_range_t {",
        "  uint8_t target_bit;",
        "  uint8_t value_bit;",
        "  uint8_t bit_count;",
        "} loom_aie2_split_register_range_t;",
        "",
        "typedef struct loom_aie2_split_register_encoding_t {",
        "  uint16_t descriptor_ordinal;",
        "  uint8_t operand_index;",
        "  uint8_t range_count;",
        "  uint16_t range_offset;",
        "} loom_aie2_split_register_encoding_t;",
        "",
        "static const loom_aie2_split_register_range_t",
        "    kSplitRegisterRanges[] = {",
        *(f"    {{{target_bit}, {value_bit}, {bit_count}}}," for target_bit, value_bit, bit_count in split_ranges),
        "};",
        "",
        "static const loom_aie2_split_register_encoding_t",
        "    kSplitRegisterEncodings[] = {",
        *(f"    {{{descriptor_ordinal}, {operand_index}, {range_count}, {range_offset}}}," for descriptor_ordinal, operand_index, range_offset, range_count in split_rows),
        "};",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate AIE2 target tables.")
    parser.add_argument(
        "--encoding-output",
        type=Path,
        help="Path to write the native AIE2 encoding table include.",
    )
    parser.add_argument(
        "--machine-output",
        type=Path,
        help="Path to write the native AIE2 machine table include.",
    )
    parser.add_argument(
        "--descriptor-header-output",
        type=Path,
        help="Path to write the AIE2 core Low descriptor header.",
    )
    parser.add_argument(
        "--descriptor-source-output",
        type=Path,
        help="Path to write the AIE2 core Low descriptor source.",
    )
    parser.add_argument(
        "--register-output",
        type=Path,
        help="Path to write AIE2 register projection and encoding tables.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate generation inputs without writing an output file.",
    )
    args = parser.parse_args(argv)
    output_paths = (
        args.encoding_output,
        args.machine_output,
        args.descriptor_header_output,
        args.descriptor_source_output,
        args.register_output,
    )
    if args.check and any(path is not None for path in output_paths):
        parser.error("--check cannot be combined with output paths")
    if not args.check and all(path is None for path in output_paths):
        parser.error("at least one AIE2 target output path is required")

    for path, generate in (
        (args.encoding_output, _emit_encoding_tables),
        (
            args.machine_output,
            lambda: machine_tables.emit_tables(CORE_MACHINE_TABLE, CORE_ENCODING_TABLE, CORE_REGISTER_ENCODINGS),
        ),
        (args.register_output, _emit_register_tables),
    ):
        if args.check or path is not None:
            contents = generate()
            if path is not None:
                write_text_file(path, contents)
    if args.check or args.descriptor_header_output is not None or args.descriptor_source_output is not None:
        generated = generate_descriptor_set(AIE2_CORE_DESCRIPTOR_SET)
        if args.descriptor_header_output is not None:
            write_text_file(args.descriptor_header_output, generated.header)
        if args.descriptor_source_output is not None:
            write_text_file(args.descriptor_source_output, generated.source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
