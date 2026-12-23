# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Generates coherent native XDNA hardware table families."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from loom.gen.support.c import CIdentifierCase, c_identifier, c_string_literal
from loom.gen.support.files import write_text_file
from loom.gen.support.generated_file import line_comment_header
from loom.target.arch.amd.xdna.array.model import (
    Architecture,
    ArrayFamily,
    ArrayFamilyRegistry,
    RegisterAccess,
    RegisterField,
    RegisterModule,
    RegisterPattern,
    StreamDirection,
    StreamPort,
    TileKind,
    dma_loopbacks,
    maximum_encoded_dma_transfer_length,
    tile_address_rows,
    validate_array_family,
)
from loom.target.arch.amd.xdna.array.npu1 import (
    AIE_RT_SOURCE_COMMIT as NPU1_AIE_RT_SOURCE_COMMIT,
)
from loom.target.arch.amd.xdna.array.npu1 import (
    MLIR_AIE_SOURCE_COMMIT as NPU1_MLIR_AIE_SOURCE_COMMIT,
)
from loom.target.arch.amd.xdna.array.npu1 import (
    NPU1_ARRAY_FAMILY,
)
from loom.target.arch.amd.xdna.array.npu1 import (
    REGISTER_DATABASE_VERSION as NPU1_REGISTER_DATABASE_VERSION,
)
from loom.target.arch.amd.xdna.array.npu2 import (
    AIE_RT_SOURCE_COMMIT,
    MLIR_AIE_SOURCE_COMMIT,
    NPU2_ARRAY_FAMILY,
    REGISTER_DATABASE_VERSION,
)
from loom.target.arch.amd.xdna.device.model import (
    profiles_for_architecture,
    resolved_raw_geometry,
    validate_device_profile,
)
from loom.target.arch.amd.xdna.device.profiles import DEVICE_PROFILES


def _header() -> list[str]:
    return [
        "// Copyright 2026 The IREE Authors",
        "//",
        "// Licensed under the Apache License v2.0 with LLVM Exceptions.",
        "// See https://llvm.org/LICENSE.txt for license information.",
        "// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception",
        "",
        *line_comment_header(
            "//",
            generator="loom.gen.target.arch.amd.xdna.hardware_tables",
        ),
    ]


# Stable C ABI architecture values; existing enumerators must never renumber.
_ARCHITECTURE_IDS = {
    Architecture.AIE2: "LOOM_XDNA_ARCHITECTURE_AIE2",
    Architecture.AIE2P: "LOOM_XDNA_ARCHITECTURE_AIE2P",
    Architecture.AIE4: "LOOM_XDNA_ARCHITECTURE_AIE4",
}
# Complete family-table partitions symbol and static-table prefix for each key.
_FAMILY_PARTITIONS_SYMBOLS = {
    NPU1_ARRAY_FAMILY.key: "loom_xdna_npu1_partitions",
    NPU2_ARRAY_FAMILY.key: "loom_xdna_npu2_partitions",
}
_FAMILY_STATIC_PREFIXES = {
    NPU1_ARRAY_FAMILY.key: "kLoomXdnaNpu1",
    NPU2_ARRAY_FAMILY.key: "kLoomXdnaNpu2",
}
_FAMILY_PROVENANCE = {
    NPU1_ARRAY_FAMILY.key: (
        NPU1_AIE_RT_SOURCE_COMMIT,
        NPU1_MLIR_AIE_SOURCE_COMMIT,
        NPU1_REGISTER_DATABASE_VERSION,
    ),
    NPU2_ARRAY_FAMILY.key: (
        AIE_RT_SOURCE_COMMIT,
        MLIR_AIE_SOURCE_COMMIT,
        REGISTER_DATABASE_VERSION,
    ),
}
# Registered source families. Each architecture keeps its own source facts.
ARRAY_FAMILIES = ArrayFamilyRegistry((NPU1_ARRAY_FAMILY, NPU2_ARRAY_FAMILY))

_TILE_KIND_IDS = {
    TileKind.SHIM_NOC: "LOOM_XDNA_TILE_KIND_SHIM_NOC",
    TileKind.MEMORY: "LOOM_XDNA_TILE_KIND_MEMORY",
    TileKind.COMPUTE: "LOOM_XDNA_TILE_KIND_COMPUTE",
}
_REGISTER_MODULE_IDS = {
    RegisterModule.CORE: "LOOM_XDNA_REGISTER_MODULE_CORE",
    RegisterModule.COMPUTE_MEMORY: "LOOM_XDNA_REGISTER_MODULE_COMPUTE_MEMORY",
    RegisterModule.MEMORY_TILE: "LOOM_XDNA_REGISTER_MODULE_MEMORY_TILE",
    RegisterModule.SHIM_NOC: "LOOM_XDNA_REGISTER_MODULE_SHIM_NOC",
    RegisterModule.SHIM_PL: "LOOM_XDNA_REGISTER_MODULE_SHIM_PL",
}
_STREAM_DIRECTION_IDS = {
    StreamDirection.MASTER: "LOOM_XDNA_STREAM_DIRECTION_MASTER",
    StreamDirection.SLAVE: "LOOM_XDNA_STREAM_DIRECTION_SLAVE",
}
_STREAM_PORT_IDS = {
    StreamPort.CORE: "LOOM_XDNA_STREAM_PORT_CORE",
    StreamPort.DMA: "LOOM_XDNA_STREAM_PORT_DMA",
    StreamPort.TILE_CONTROL: "LOOM_XDNA_STREAM_PORT_TILE_CONTROL",
    StreamPort.FIFO: "LOOM_XDNA_STREAM_PORT_FIFO",
    StreamPort.SOUTH: "LOOM_XDNA_STREAM_PORT_SOUTH",
    StreamPort.WEST: "LOOM_XDNA_STREAM_PORT_WEST",
    StreamPort.NORTH: "LOOM_XDNA_STREAM_PORT_NORTH",
    StreamPort.EAST: "LOOM_XDNA_STREAM_PORT_EAST",
    StreamPort.TRACE: "LOOM_XDNA_STREAM_PORT_TRACE",
}
_REGISTER_ACCESS_IDS = {
    RegisterAccess.READ_WRITE: "LOOM_XDNA_REGISTER_ACCESS_READ_WRITE",
    RegisterAccess.WRITE_ONLY: "LOOM_XDNA_REGISTER_ACCESS_WRITE_ONLY",
    RegisterAccess.READ_ONLY: "LOOM_XDNA_REGISTER_ACCESS_READ_ONLY",
}


def _register_field_id_map(
    fields: Sequence[tuple[str, RegisterPattern, RegisterField]],
) -> dict[str, int]:
    return {key: field_id for field_id, (key, _pattern, _field) in enumerate(fields, start=1)}


def _shim_dma_mux_field_table(family: ArrayFamily, field_ids: dict[str, int]) -> tuple[int, tuple[int, ...]]:
    """Derives per-family shim DMA mux/demux selectors from family facts."""
    shim = next((tile for tile in family.tiles if tile.kind is TileKind.SHIM_NOC), None)
    if shim is None or shim.dma is None:
        return 0, ()
    mux_pattern = next(
        (pattern for pattern in family.registers if pattern.module is RegisterModule.SHIM_NOC and pattern.key.endswith(".mux_config")),
        None,
    )
    demux_pattern = next(
        (pattern for pattern in family.registers if pattern.module is RegisterModule.SHIM_NOC and pattern.key.endswith(".demux_config")),
        None,
    )
    if mux_pattern is None or demux_pattern is None:
        raise ValueError(f"{family.key}: shim DMA requires mux_config and demux_config registers")
    mux_fields = {field.name: field_ids[f"{mux_pattern.key}.{field.name}"] for field in mux_pattern.fields}
    demux_fields = {field.name: field_ids[f"{demux_pattern.key}.{field.name}"] for field in demux_pattern.fields}
    direction_channels = (
        shim.dma.memory_to_stream_channels,
        shim.dma.stream_to_memory_channels,
    )
    max_channel = max(
        (channel for channels in direction_channels for channel in channels),
        default=-1,
    )
    channel_count = max_channel + 1
    if channel_count == 0:
        return 0, ()
    rows = [0] * (2 * channel_count)
    for direction_index, (channels, fields) in enumerate(zip(direction_channels, (mux_fields, demux_fields), strict=True)):
        for channel in channels:
            name = f"south{channel}"
            if name not in fields:
                raise ValueError(f"{family.key}: shim DMA channel {channel} has no {'mux' if direction_index == 0 else 'demux'} register field")
            rows[direction_index * channel_count + channel] = fields[name]
    return channel_count, tuple(rows)


def emit_array_facts(family: ArrayFamily = NPU2_ARRAY_FAMILY) -> str:
    """Emits compact native topology and resource facts for one family."""
    validate_array_family(family)
    partitions_symbol = _FAMILY_PARTITIONS_SYMBOLS[family.key]
    static_prefix = _FAMILY_STATIC_PREFIXES[family.key]
    aie_rt_commit, mlir_aie_commit, register_database_version = _FAMILY_PROVENANCE[family.key]
    _patterns, register_fields = _register_rows()
    shim_mux_channel_count, shim_mux_field_ids = _shim_dma_mux_field_table(family, _register_field_id_map(register_fields))
    shim_mux_symbol = f"{static_prefix}ShimDmaMuxFields"
    shim_mux_lines = (
        [
            f"static const uint16_t {shim_mux_symbol}[] = {{",
            *(f"    UINT16_C({field_id})," for field_id in shim_mux_field_ids),
            "};",
            "",
        ]
        if shim_mux_channel_count
        else []
    )
    shim_mux_reference = shim_mux_symbol if shim_mux_channel_count else "NULL"

    rows = tile_address_rows(family)
    row_lines = []
    sender_count = receiver_count = 0
    for index, span in rows:
        dma = family.tiles[index].dma
        assert dma is not None
        row_lines.append(f"    {{.tile_index = {index}, .first_address_row = {span.start}, .dma_channel_starts = {{{sender_count}, {receiver_count}}}}},")
        sender_count += len(dma.memory_to_stream_channels)
        receiver_count += len(dma.stream_to_memory_channels)
    last_rows = [str(span.stop - 1) for _, span in rows for _ in span]
    window_lines: list[str] = []
    channel_lines: list[str] = []
    tile_lines: list[str] = []
    for tile in family.tiles:
        window_start = len(window_lines)
        window_lines.extend(
            (
                "    {"
                f'.name = "{c_string_literal(window.name)}", '
                f".base = UINT32_C(0x{window.base:08x}), "
                f".capacity = UINT32_C(0x{window.capacity:08x}), "
                f".lock_selector_base = {window.lock_selector_base}, "
                f".owner_column_delta = {window.owner_column_delta}, "
                f".owner_row_delta = {window.owner_row_delta}, "
                f".owner_kind = {_TILE_KIND_IDS[window.owner_kind]}"
                "},"
            )
            for window in tile.memory.load_windows
        )
        register_module_bits = " | ".join(f"LOOM_XDNA_REGISTER_MODULE_BIT({_REGISTER_MODULE_IDS[module]})" for module in tile.register_modules)
        dma = tile.dma
        assert dma is not None
        maximum_encoded_transfer_length = maximum_encoded_dma_transfer_length(tile)
        dma_flags = (
            int(dma.supports_compression) | (int(dma.supports_padding) << 1) | (int(dma.supports_out_of_order) << 2) | (int(dma.supports_tokens) << 3) | (int(dma.supports_tlast_suppression) << 4)
        )
        channel_starts = []
        for channels, loopbacks in zip((dma.memory_to_stream_channels, dma.stream_to_memory_channels), dma_loopbacks(family, tile), strict=True):
            channel_starts.append(f"{static_prefix}DmaChannels + {len(channel_lines)}")
            channel_lines.extend(f"    {{.loopbacks = UINT32_C(0x{mask:08x}), .stream_channel = {channel}}}," for channel, mask in zip(channels, loopbacks, strict=True))
        tile_lines.extend(
            [
                "    {",
                f"        .kind = {_TILE_KIND_IDS[tile.kind]},",
                f"        .first_row = {tile.first_row},",
                f"        .row_count = {tile.row_count},",
                f"        .lock_count = {tile.lock_count},",
                f"        .lock_value_minimum = {tile.lock_value_minimum},",
                f"        .lock_value_maximum = {tile.lock_value_maximum},",
                f"        .packet_arbiter_count = {tile.packet_arbiter_count},",
                f"        .packet_master_select_count = {tile.packet_master_select_count},",
                f"        .register_module_bits = {register_module_bits},",
                "        .memory = {",
                f"            .data_configuration_offset = UINT32_C(0x{tile.memory.data_configuration_offset:08x}),",
                f"            .local_capacity = UINT32_C(0x{tile.memory.local_capacity:08x}),",
                f"            .local_load_base = UINT32_C(0x{tile.memory.local_load_base:08x}),",
                f"            .program_base = UINT32_C(0x{tile.memory.program_base:08x}),",
                f"            .program_capacity = UINT32_C(0x{tile.memory.program_capacity:08x}),",
                f"            .program_configuration_offset = UINT32_C(0x{tile.memory.program_configuration_offset:08x}),",
                f"            .window_start = {window_start},",
                f"            .window_count = {len(tile.memory.load_windows)},",
                f"            .bank_count = {tile.memory.bank_count},",
                f"            .vector_alignment = {tile.memory.vector_alignment},",
                f"            .accumulator_alignment = {tile.memory.accumulator_alignment},",
                "        },",
                "        .dma = {",
                f"            .address_maximum = UINT64_C(0x{dma.address_maximum:016x}),",
                f"            .maximum_encoded_transfer_length = UINT32_C(0x{maximum_encoded_transfer_length:08x}),",
                f"            .buffer_descriptor_count = {dma.buffer_descriptor_count},",
                f"            .maximum_task_repeat_count = {dma.maximum_task_repeat_count},",
                f"            .stream_port = {_STREAM_PORT_IDS[dma.stream_port]},",
                f"            .channel_counts = {{{len(dma.memory_to_stream_channels)}, {len(dma.stream_to_memory_channels)}}},",
                f"            .channels = {{{', '.join(channel_starts)}}},",
                f"            .address_dimension_count = {dma.address_dimension_count},",
                f"            .address_alignment = {dma.address_alignment},",
                f"            .address_encoding_shift = {dma.address_encoding_shift},",
                f"            .transfer_length_granularity = {dma.transfer_length_granularity},",
                f"            .transfer_length_offset = {dma.transfer_length_offset},",
                f"            .step_size_bits = {dma.step_size_bits},",
                f"            .wrap_bits = {dma.wrap_bits},",
                f"            .iteration_bits = {dma.iteration_bits},",
                f"            .task_queue_depth = {dma.task_queue_depth},",
                f"            .feature_bits = {dma_flags},",
                "        },",
                "    },",
            ]
        )

    event_lines = [f"    {{.module = {_REGISTER_MODULE_IDS[event.module]}, .event_count = {event.event_count}, .named_event_count = {event.named_event_count}}}," for event in family.events]
    event_id_lines = [
        f'    {{.name = "{c_string_literal(named.name)}", .module = {_REGISTER_MODULE_IDS[event.module]}, .event_id = {named.event_id}}},' for event in family.events for named in event.named_events
    ]
    event_id_table = (
        [
            f"static const loom_xdna_event_id_facts_t {static_prefix}EventIds[] = {{",
            *event_id_lines,
            "};",
            "",
        ]
        if event_id_lines
        else []
    )
    event_id_ref = f"{static_prefix}EventIds" if event_id_lines else "NULL"
    stream_lines: list[str] = []
    connection_lines: list[str] = []
    for row in family.stream_ports:
        connection_offset = len(connection_lines) if row.connections else 0
        connection_lines.extend(f"    UINT32_C(0x{mask:08x})," for mask in row.connections)
        stream_lines.append(
            "    {"
            f".tile_kind = {_TILE_KIND_IDS[row.tile_kind]}, "
            f".direction = {_STREAM_DIRECTION_IDS[row.direction]}, "
            f".port = {_STREAM_PORT_IDS[row.port]}, "
            f".ordinal = {row.ordinal}, .count = {row.count}, "
            f".connection_offset = {connection_offset}"
            "},"
        )
    lines = [
        *_header(),
        f"static const loom_xdna_tile_row_t {static_prefix}Rows[] = {{",
        *row_lines,
        "};",
        "",
        f"static const uint8_t {static_prefix}LastAddressRows[] = {{",
        f"    {', '.join(last_rows)},",
        "};",
        "",
        f"static const loom_xdna_address_window_t {static_prefix}AddressWindows[] = {{",
        *window_lines,
        "};",
        "",
        f"static const loom_xdna_dma_channel_t {static_prefix}DmaChannels[] = {{",
        *channel_lines,
        "};",
        "",
        f"static const loom_xdna_tile_facts_t {static_prefix}TileFacts[] = {{",
        *tile_lines,
        "};",
        "",
        f"static const loom_xdna_event_module_facts_t {static_prefix}EventFacts[] = {{",
        *event_lines,
        "};",
        "",
        *event_id_table,
        f"static const loom_xdna_stream_port_range_t {static_prefix}StreamPorts[] = {{",
        *stream_lines,
        "};",
        "",
        f"static const uint32_t {static_prefix}StreamConnections[] = {{",
        *connection_lines,
        "};",
        "",
        *shim_mux_lines,
        f"const loom_xdna_array_family_t {partitions_symbol}[] = {{",
    ]
    partition_fields = [
        f'    .key = "{c_string_literal(family.key)}",',
        f"    .revision = {family.revision},",
        f"    .architecture = {_ARCHITECTURE_IDS[family.architecture]},",
        f"    .row_count = {family.row_count},",
        f"    .physical_column_origin = {family.physical_column_origin},",
        f"    .address_row_count = {len(last_rows)},",
        f"    .dma_channels_per_column = {{{sender_count}, {receiver_count}}},",
        f"    .column_shift = {family.column_shift},",
        f"    .row_shift = {family.row_shift},",
        f"    .address_generation_granularity_bits = {family.address_generation_granularity_bits},",
        f"    .provenance_bits = UINT32_C(0x{int(family.provenance):08x}),",
        f"    .rows = {static_prefix}Rows,",
        f"    .last_address_rows = {static_prefix}LastAddressRows,",
        f"    .address_windows = {static_prefix}AddressWindows,",
        f"    .address_window_count = {len(window_lines)},",
        f"    .tiles = {static_prefix}TileFacts,",
        f"    .tile_count = {len(family.tiles)},",
        f"    .events = {static_prefix}EventFacts,",
        f"    .event_count = {len(family.events)},",
        f"    .event_ids = {event_id_ref},",
        f"    .event_id_count = {len(event_id_lines)},",
        f"    .stream_ports = {static_prefix}StreamPorts,",
        f"    .stream_port_count = {len(family.stream_ports)},",
        f"    .stream_connections = {static_prefix}StreamConnections,",
        f"    .shim_dma_mux_fields = {shim_mux_reference},",
        f"    .shim_dma_mux_channel_count = {shim_mux_channel_count},",
        f'    .aie_rt_source_commit = "{aie_rt_commit}",',
        f'    .mlir_aie_source_commit = "{mlir_aie_commit}",',
        f'    .register_database_version = "{register_database_version}",',
    ]
    for columns in range(1, family.column_count + 1):
        lines.extend(["  {", f"    .column_count = {columns},", *partition_fields, "  },"])
    lines.extend(["};", ""])
    return "\n".join(lines)


def emit_array_facts_tables() -> str:
    """Emits all registered array families into one generated include."""
    return "\n\n".join(emit_array_facts(family) for family in ARRAY_FAMILIES.families) + "\n"


def _build_string_table(strings: Sequence[str]) -> tuple[dict[str, int], list[str]]:
    offsets: dict[str, int] = {}
    offset = 0
    lines = ["static const char kLoomXdnaRegisterStrings[] ="]
    for value in sorted(set(strings)):
        encoded = value.encode("ascii")
        if len(encoded) > 0xFF or offset > 0xFFFF:
            raise ValueError("XDNA register string table exceeds compact encoding")
        offsets[value] = offset
        lines.append(f'    "{c_string_literal(value)}\\0"')
        offset += len(encoded) + 1
    if offset > 0x10000:
        raise ValueError("XDNA register string table exceeds 64 KiB")
    lines[-1] += ";"
    return offsets, lines


def _register_rows() -> tuple[
    tuple[RegisterPattern, ...],
    tuple[tuple[str, RegisterPattern, RegisterField], ...],
]:
    """Orders the corpus shared by field identifiers and native tables."""
    families = ARRAY_FAMILIES.families
    if not families:
        raise ValueError("no XDNA array families are registered")
    family = families[0]
    for other in families[1:]:
        if other.registers != family.registers:
            raise ValueError(f"{other.key}: register corpus differs from {family.key}; family-scoped register tables are required")
    validate_array_family(family)
    patterns = tuple(sorted(family.registers, key=lambda row: row.key))
    fields = tuple(
        sorted(
            ((f"{pattern.key}.{field.name}", pattern, field) for pattern in patterns for field in pattern.fields),
            key=lambda row: row[0],
        )
    )
    if len(patterns) > 0x100 or len(fields) > 0xFFFF:
        raise ValueError("XDNA register tables exceed compact identifiers")
    return patterns, fields


def emit_register_field_ids() -> str:
    """Emits symbol/value rows for the C-owned register-field identifiers."""
    _patterns, fields = _register_rows()
    lines = _header()
    identifiers: set[str] = set()
    for field_id, (key, _pattern, _field) in enumerate(fields, start=1):
        suffix = c_identifier(key, case=CIdentifierCase.UPPER)
        if suffix in identifiers:
            raise ValueError(f"XDNA register field identifier collision: {key}")
        identifiers.add(suffix)
        lines.append(f"LOOM_XDNA_REGISTER_FIELD(LOOM_XDNA_REGISTER_FIELD_{suffix}, {field_id})")
    return "\n".join(lines) + "\n"


def emit_register_facts() -> str:
    """Emits deduplicated native XDNA register-pattern and field tables."""
    patterns, fields = _register_rows()
    pattern_ids = {pattern.key: index for index, pattern in enumerate(patterns)}
    strings = [key for key, _pattern_row, _field_row in fields]
    strings.extend(dimension.name for pattern in patterns for dimension in pattern.dimensions)
    string_offsets, string_lines = _build_string_table(strings)

    pattern_lines: list[str] = []
    for pattern in patterns:
        dimensions = tuple(pattern.dimensions) + (None,) * (2 - len(pattern.dimensions))
        if len(pattern.dimensions) > 2:
            raise ValueError(f"{pattern.key}: native register pattern supports two dimensions")
        dimension_values: list[str] = []
        for dimension in dimensions:
            if dimension is None:
                dimension_values.append("{0}")
            else:
                dimension_values.append(f"{{.name_offset = UINT16_C({string_offsets[dimension.name]}), .count = UINT16_C({dimension.count}), .stride = UINT32_C(0x{dimension.stride:08x})}}")
        pattern_lines.append(
            "    {"
            f".base_offset = UINT32_C(0x{pattern.base_offset:08x}), "
            f".provenance_bits = UINT32_C(0x{int(pattern.provenance):08x}), "
            f".dimensions = {{{dimension_values[0]}, {dimension_values[1]}}}, "
            f".module = {_REGISTER_MODULE_IDS[pattern.module]}, "
            f".dimension_count = {len(pattern.dimensions)}"
            "},"
        )

    field_lines = ["    {0},"]
    for key, pattern, field in fields:
        access_and_flags = _REGISTER_ACCESS_IDS[field.access]
        if field.is_signed:
            access_and_flags = f"(uint8_t){access_and_flags} | LOOM_XDNA_REGISTER_FIELD_FLAG_SIGNED"
        field_lines.append(
            "    {"
            f".name_offset = UINT16_C({string_offsets[key]}), "
            f".pattern_id = {pattern_ids[pattern.key]}, "
            f".least_significant_bit = {field.least_significant_bit}, "
            f".bit_width = {field.bit_width}, "
            f".access_and_flags = {access_and_flags}"
            "},"
        )
    lines = [
        *_header(),
        *string_lines,
        "",
        "static const loom_xdna_register_pattern_t kLoomXdnaRegisterPatterns[] = {",
        *pattern_lines,
        "};",
        "",
        "static const loom_xdna_register_field_t kLoomXdnaRegisterFields[] = {",
        *field_lines,
        "};",
        "",
    ]
    return "\n".join(lines)


def emit_device_profiles() -> str:
    """Emits immutable native device-profile rows."""
    profile_lines: list[str] = []
    for profile in DEVICE_PROFILES:
        validate_device_profile(profile)
        firmware = profile.firmware
        raw = resolved_raw_geometry(profile)
        profile_lines.extend(
            [
                "    {",
                f'        .key = "{c_string_literal(profile.key)}",',
                f'        .display_name = "{c_string_literal(profile.display_name)}",',
                f"        .identity = UINT64_C(0x{profile.identity:016x}),",
                f"        .firmware_abi_identity = UINT64_C(0x{firmware.identity:016x}),",
                f"        .available_column_mask = UINT64_C(0x{profile.available_column_mask:016x}),",
                f"        .array_family = &{_FAMILY_PARTITIONS_SYMBOLS[profile.array_family.key]}[{profile.array_family.column_count - 1}],",
                f"        .revision = UINT32_C({profile.revision}),",
                f"        .provenance_bits = UINT32_C(0x{int(profile.provenance):08x}),",
                f"        .pci_vendor_id = UINT16_C(0x{profile.pci.vendor_id:04x}),",
                f"        .pci_device_id = UINT16_C(0x{profile.pci.device_id:04x}),",
                f"        .physical_column_origin = UINT16_C({profile.physical_column_origin}),",
                f"        .pci_revision = UINT8_C(0x{profile.pci.revision:02x}),",
                f"        .minimum_partition_column_count = {profile.minimum_partition_column_count},",
                f"        .firmware_protocol_major = {firmware.minimum_major},",
                f"        .firmware_protocol_minor = {firmware.minimum_minor},",
                f"        .transaction_device_generation = {firmware.transaction_device_generation},",
                f"        .transaction_format_major = {firmware.transaction_format_major},",
                f"        .transaction_format_minor = {firmware.transaction_format_minor},",
                f"        .execution_capability_bits = UINT32_C(0x{int(profile.execution_capabilities):08x}),",
                f"        .firmware_heap_byte_length = UINT32_C(0x{profile.firmware_heap_byte_length:08x}),",
                f"        .dma_byte_offset = UINT32_C(0x{profile.dma.byte_offset:08x}),",
                f"        .dma_address_bit_count = {profile.dma.address_bit_count},",
                f"        .raw_column_origin = UINT16_C({raw.column_origin}),",
                f"        .raw_column_count = UINT16_C({raw.column_count}),",
                f"        .raw_column_mask = UINT64_C(0x{raw.column_mask:016x}),",
                f"        .raw_row_count = UINT16_C({raw.row_count}),",
                f"        .raw_memory_row_count = UINT16_C({raw.memory_row_count}),",
                f"        .transaction_header_column_count = UINT16_C({raw.transaction_header_column_count}),",
                "        .limits = {",
                f"            .minimum_device_memory_alignment = UINT32_C({profile.limits.minimum_device_memory_alignment}),",
                f"            .instruction_address_alignment = UINT32_C({profile.limits.instruction_address_alignment}),",
                f"            .instruction_byte_length_granularity = UINT32_C({profile.limits.instruction_byte_length_granularity}),",
                f"            .hardware_context_limit = {profile.limits.hardware_context_limit},",
                f"            .context_limit = {profile.limits.context_limit},",
                f"            .temporal_contexts_only = {str(profile.limits.temporal_contexts_only).lower()},",
                "        },",
                "    },",
            ]
        )
    lines = [
        *_header(),
        "const loom_xdna_device_profile_t loom_xdna_device_profiles[] = {",
        *profile_lines,
        "};",
        "",
    ]
    return "\n".join(lines)


def emit_aie2p_target_profiles() -> str:
    """Emits immutable AIE2P compiler-profile rows over device profiles."""
    profile_lines: list[str] = []
    aie2p_profile_keys = {profile.key for profile in profiles_for_architecture(DEVICE_PROFILES, Architecture.AIE2P)}
    for index, profile in enumerate(DEVICE_PROFILES):
        validate_device_profile(profile)
        if profile.key not in aie2p_profile_keys:
            continue
        # Each device profile describes a contiguous array. Only the bare
        # endpoint lets offline compilation infer the occupied columns.
        family = profile.array_family
        for columns in (0, *range(profile.minimum_partition_column_count, family.column_count + 1)):
            key = f"{profile.key}:{columns}x{family.row_count}" if columns else profile.key
            partition = f"&{_FAMILY_PARTITIONS_SYMBOLS[family.key]}[{columns - 1}]" if columns else "NULL"
            profile_lines.extend(
                [
                    "    {",
                    "        .base = {",
                    "            .type = &loom_aie2p_target_profile_type,",
                    "            .target_bundle = &loom_aie2p_array_target_bundle,",
                    "        },",
                    "        .deployment = &(const loom_xdna_deployment_t){",
                    f'            .key = IREE_SVL("{c_string_literal(key)}"),',
                    f"            .device = &loom_xdna_device_profiles[{index}],",
                    f"            .partition = {partition},",
                    "        },",
                    "    },",
                ]
            )
    if not profile_lines:
        raise ValueError("AIE2P target has no device profiles")
    lines = [
        *_header(),
        "static const loom_xdna_target_profile_t kLoomAie2pTargetProfiles[] = {",
        *profile_lines,
        "};",
        "",
    ]
    return "\n".join(lines)


def emit_aie2_target_profiles() -> str:
    """Emits immutable AIE2 compiler-profile rows over device profiles."""
    profile_lines: list[str] = []
    aie2_profile_keys = {profile.key for profile in profiles_for_architecture(DEVICE_PROFILES, Architecture.AIE2)}
    for index, profile in enumerate(DEVICE_PROFILES):
        validate_device_profile(profile)
        if profile.key not in aie2_profile_keys:
            continue
        # Each device profile describes a contiguous placeable array. The bare
        # endpoint lets offline compilation infer placement; :<cols>x<rows>
        # selects an exact partition within the placeable columns.
        family = profile.array_family
        for columns in (0, *range(profile.minimum_partition_column_count, family.column_count + 1)):
            key = f"{profile.key}:{columns}x{family.row_count}" if columns else profile.key
            partition = f"&{_FAMILY_PARTITIONS_SYMBOLS[family.key]}[{columns - 1}]" if columns else "NULL"
            profile_lines.extend(
                [
                    "    {",
                    "        .base = {",
                    "            .type = &loom_aie2_target_profile_type,",
                    "            .target_bundle = &loom_aie2_array_target_bundle,",
                    "        },",
                    "        .deployment = &(const loom_xdna_deployment_t){",
                    f'            .key = IREE_SVL("{c_string_literal(key)}"),',
                    f"            .device = &loom_xdna_device_profiles[{index}],",
                    f"            .partition = {partition},",
                    "        },",
                    "    },",
                ]
            )
    if not profile_lines:
        raise ValueError("AIE2 target has no device profiles")
    lines = [
        *_header(),
        "static const loom_xdna_target_profile_t kLoomAie2TargetProfiles[] = {",
        *profile_lines,
        "};",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate XDNA hardware tables.")
    parser.add_argument("--array-output", type=Path)
    parser.add_argument("--register-output", type=Path)
    parser.add_argument("--register-field-output", type=Path)
    parser.add_argument("--profile-output", type=Path)
    parser.add_argument("--aie2p-profile-output", type=Path)
    parser.add_argument("--aie2-profile-output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    output_paths = (
        args.array_output,
        args.register_output,
        args.register_field_output,
        args.profile_output,
        args.aie2p_profile_output,
        args.aie2_profile_output,
    )
    if args.check and any(path is not None for path in output_paths):
        parser.error("--check cannot be combined with output paths")
    if not args.check and any(path is None for path in output_paths):
        parser.error("all XDNA hardware output paths are required")

    array_contents = emit_array_facts_tables()
    register_contents = emit_register_facts()
    register_field_contents = emit_register_field_ids()
    profile_contents = emit_device_profiles()
    aie2p_profile_contents = emit_aie2p_target_profiles()
    aie2_profile_contents = emit_aie2_target_profiles()
    if args.array_output is not None:
        write_text_file(args.array_output, array_contents)
        write_text_file(args.register_output, register_contents)
        write_text_file(args.register_field_output, register_field_contents)
        write_text_file(args.profile_output, profile_contents)
        write_text_file(args.aie2p_profile_output, aie2p_profile_contents)
        write_text_file(args.aie2_profile_output, aie2_profile_contents)
    return 0


if __name__ == "__main__":
    sys.exit(main())
