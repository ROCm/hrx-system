# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

from dataclasses import replace

import pytest

from loom.target.arch.amd.xdna.array.model import (
    Architecture,
    ArrayFamilyRegistry,
    Provenance,
    RegisterAccess,
    RegisterModule,
    StreamDirection,
    StreamPort,
    TileKind,
    dma_loopbacks,
    maximum_encoded_dma_transfer_length,
    tile_resource_totals,
    validate_array_family,
)
from loom.target.arch.amd.xdna.array.npu1 import (
    AIE_CODEGEN_SOURCE_COMMIT,
    AIE_RT_SOURCE_COMMIT,
    AVAILABLE_COLUMN_MASK,
    COMPUTE_ACCUMULATOR_ALIGNMENT_BITS,
    COMPUTE_VECTOR_ALIGNMENT_BITS,
    MEMTILE_BLOCK_FORMATS,
    MEMTILE_PADDING_SUPPORTED,
    MLIR_AIE_SOURCE_COMMIT,
    NPU1_ARRAY_FAMILY,
    PHYSICAL_COLUMN_ORIGIN,
    RAW_FIRMWARE_COLUMN_COUNT,
    RAW_FIRMWARE_COLUMN_MASK,
    RAW_FIRMWARE_COLUMN_ORIGIN,
    REGISTER_DATABASE_VERSION,
    SHIM_BURST_ENCODINGS,
    XDNA_DRIVER_SOURCE_COMMIT,
)


def test_npu1_provenance_pins_and_geometry_decisions() -> None:
    assert AIE_RT_SOURCE_COMMIT == "9d399e9f7535c6fff5c8ee2f6696a8ee1d4c00d3"
    assert (
        MLIR_AIE_SOURCE_COMMIT == "2218e863a762bef0359576eb582428036e805914"
    )
    assert (
        AIE_CODEGEN_SOURCE_COMMIT
        == "af583060fa0b6554443370b5c8a4c9b4a28fe4db"
    )
    assert (
        XDNA_DRIVER_SOURCE_COMMIT
        == "cf4d4a4078fc179c585b11baeb2fc028a28e5be3"
    )
    assert REGISTER_DATABASE_VERSION == "AM025-2024-11-13-1.1"
    # Approved compiler geometry and raw firmware metadata remain separate.
    assert (RAW_FIRMWARE_COLUMN_COUNT, RAW_FIRMWARE_COLUMN_ORIGIN) == (5, 0)
    assert RAW_FIRMWARE_COLUMN_MASK == 0x1F
    assert (PHYSICAL_COLUMN_ORIGIN, AVAILABLE_COLUMN_MASK) == (1, 0xF)
    assert SHIM_BURST_ENCODINGS == ((0, 64), (1, 128), (2, 256))


def test_npu1_topology_resources_and_registers_are_complete() -> None:
    family = NPU1_ARRAY_FAMILY
    validate_array_family(family)

    assert family.key == "amd.xdna.npu1"
    assert family.architecture is Architecture.AIE2
    assert (family.column_count, family.row_count) == (4, 6)
    assert (family.column_shift, family.row_shift) == (25, 20)
    assert family.core_data_address_bits == 20
    assert family.address_generation_granularity_bits == 32
    assert tuple(
        (tile.kind, tile.first_row, tile.row_count) for tile in family.tiles
    ) == (
        (TileKind.SHIM_NOC, 0, 1),
        (TileKind.MEMORY, 1, 1),
        (TileKind.COMPUTE, 2, 4),
    )
    assert tuple(
        (tile.packet_arbiter_count, tile.packet_master_select_count)
        for tile in family.tiles
    ) == ((6, 4), (6, 4), (6, 4))
    assert tuple(
        (tile.lock_count, tile.lock_value_minimum, tile.lock_value_maximum)
        for tile in family.tiles
    ) == ((16, -64, 63), (64, -64, 63), (16, -64, 63))
    assert {event.module: (event.event_count, event.named_event_count) for event in family.events} == {
        RegisterModule.CORE: (128, 127),
        RegisterModule.COMPUTE_MEMORY: (128, 122),
        RegisterModule.MEMORY_TILE: (161, 161),
        RegisterModule.SHIM_PL: (128, 128),
    }
    assert tuple(
        (
            totals.physical_tile_count,
            totals.lock_count,
            totals.dma_channel_counts,
            totals.dma_buffer_descriptor_count,
        )
        for totals in (tile_resource_totals(family, tile) for tile in family.tiles)
    ) == (
        (4, 64, (8, 8), 64),
        (4, 256, (24, 24), 192),
        (16, 256, (32, 32), 256),
    )

    registry = ArrayFamilyRegistry((family,))
    assert registry.for_architecture(Architecture.AIE2) is family
    assert registry.for_key("amd.xdna.npu1") is family
    assert family.provenance & (
        Provenance.AIE_RT
        | Provenance.MLIR_AIE
        | Provenance.XDNA_DRIVER
        | Provenance.HARDWARE
    ) == (
        Provenance.AIE_RT
        | Provenance.MLIR_AIE
        | Provenance.XDNA_DRIVER
        | Provenance.HARDWARE
    )


def test_npu1_memory_and_dma_facts_match_phoenix() -> None:
    shim, memory, compute = NPU1_ARRAY_FAMILY.tiles

    assert (
        compute.memory.local_capacity,
        compute.memory.local_load_base,
        compute.memory.program_capacity,
        compute.memory.program_configuration_offset,
        compute.memory.bank_count,
        compute.memory.vector_alignment,
        compute.memory.accumulator_alignment,
    ) == (64 * 1024, 0x70000, 16 * 1024, 0x20000, 4, 32, 32)
    assert (memory.memory.local_capacity, memory.memory.local_load_base, memory.memory.bank_count) == (
        512 * 1024,
        0x80000,
        8,
    )
    assert {
        window.name: (
            window.base,
            window.capacity,
            window.lock_selector_base,
            window.owner_column_delta,
            window.owner_row_delta,
        )
        for window in compute.memory.load_windows
    } == {
        "south": (0x40000, 64 * 1024, 0, 0, -1),
        "west": (0x50000, 64 * 1024, 16, -1, 0),
        "north": (0x60000, 64 * 1024, 32, 0, 1),
        "self": (0x70000, 64 * 1024, 48, 0, 0),
    }

    assert shim.dma is not None and memory.dma is not None and compute.dma is not None
    assert shim.dma.memory_to_stream_channels == (3, 7)
    assert shim.dma.stream_to_memory_channels == (2, 3)
    assert dma_loopbacks(NPU1_ARRAY_FAMILY, shim) == ((0, 0), (0, 0))
    assert memory.dma.memory_to_stream_channels == tuple(range(6))
    assert memory.dma.stream_to_memory_channels == tuple(range(6))
    assert compute.dma.memory_to_stream_channels == (0, 1)
    assert compute.dma.stream_to_memory_channels == (0, 1)

    assert {
        tile.kind: (
            tile.dma.buffer_descriptor_count,
            tile.dma.address_dimension_count,
            tile.dma.maximum_task_repeat_count,
            tile.dma.transfer_length_field.bit_width,
            maximum_encoded_dma_transfer_length(tile),
            tile.dma.step_size_bits,
            tile.dma.wrap_bits,
            tile.dma.iteration_bits,
            tile.dma.address_encoding_shift,
            tile.dma.address_maximum,
            tile.dma.supports_compression,
            tile.dma.supports_padding,
        )
        for tile in NPU1_ARRAY_FAMILY.tiles
        if tile.dma is not None
    } == {
        TileKind.SHIM_NOC: (16, 3, 256, 32, 0xFFFFFFFF, 20, 10, 6, 0, 0x1000000000000, False, False),
        TileKind.MEMORY: (48, 4, 256, 17, 0x1FFFF, 17, 10, 6, 2, 0x180000, True, False),
        TileKind.COMPUTE: (16, 3, 256, 14, 0x3FFF, 13, 8, 6, 2, 0x20000, True, False),
    }

    assert COMPUTE_VECTOR_ALIGNMENT_BITS == 256
    assert COMPUTE_ACCUMULATOR_ALIGNMENT_BITS == 256
    assert MEMTILE_PADDING_SUPPORTED is False
    assert MEMTILE_BLOCK_FORMATS == ()


def test_npu1_register_maps_and_stream_ordinals_match_pinned_sources() -> None:
    family = NPU1_ARRAY_FAMILY
    assert all(
        pattern.provenance & (Provenance.AIE_RT | Provenance.REGISTER_DATABASE)
        == (Provenance.AIE_RT | Provenance.REGISTER_DATABASE)
        for pattern in family.registers
    )
    patterns = {pattern.key: pattern for pattern in family.registers}

    core_bd = patterns["compute_memory.dma.bd.word5"]
    assert core_bd.module is RegisterModule.COMPUTE_MEMORY
    assert core_bd.base_offset == 0x1D014
    assert tuple((dim.name, dim.count, dim.stride) for dim in core_bd.dimensions) == (
        ("buffer_descriptor", 16, 0x20),
    )
    assert {field.name: field.mask for field in core_bd.fields}["lock_acquire_value"] == 0x00000FE0
    assert {field.name: field.mask for field in patterns["shim_noc.dma.bd.word0"].fields} == {
        "buffer_length": 0xFFFFFFFF,
    }
    assert {field.name: field.mask for field in patterns["shim_noc.dma.bd.word4"].fields}["burst_length"] == 0xC0000000
    assert tuple(
        (dimension.name, dimension.count, dimension.stride)
        for dimension in patterns["shim_noc.stream.slave_config"].dimensions
    ) == (("slave_port", 23, 4),)
    assert tuple(
        (dimension.name, dimension.count, dimension.stride)
        for dimension in patterns["core.stream.master_config"].dimensions
    ) == (("master_port", 23, 4),)
    assert tuple(
        (dimension.name, dimension.count, dimension.stride)
        for dimension in patterns["memory_tile.stream.slave_slot"].dimensions
    ) == (("slave_port", 18, 0x10), ("slot", 4, 4))
    assert {
        field.name: field.mask for field in patterns["shim_noc.mux_config"].fields
    } == {"south7": 0xC000, "south6": 0x3000, "south3": 0xC00, "south2": 0x300}
    assert {
        field.name: (field.mask, field.access)
        for field in patterns["memory_tile.lock.acquire"].fields
    } == {"success": (1, RegisterAccess.READ_ONLY)}

    port_ranges = {
        (row.tile_kind, row.direction, row.port): (row.ordinal, row.count)
        for row in family.stream_ports
    }
    assert port_ranges[(TileKind.COMPUTE, StreamDirection.MASTER, StreamPort.NORTH)] == (13, 6)
    assert port_ranges[(TileKind.SHIM_NOC, StreamDirection.SLAVE, StreamPort.SOUTH)] == (2, 8)
    assert port_ranges[(TileKind.MEMORY, StreamDirection.MASTER, StreamPort.DMA)] == (0, 6)
    assert port_ranges[(TileKind.COMPUTE, StreamDirection.SLAVE, StreamPort.TRACE)] == (23, 2)


def test_npu1_validator_rejects_npu2_only_misconfigurations() -> None:
    family = NPU1_ARRAY_FAMILY
    bad = replace(family, column_count=(1 << 16) - 1)
    with pytest.raises(ValueError, match="physical-plan carrier overflows"):
        validate_array_family(bad)
    compute = family.tiles[-1]
    assert compute.dma is not None
    invalid = replace(
        compute,
        dma=replace(compute.dma, stream_to_memory_channels=(0, 0)),
    )
    with pytest.raises(ValueError, match="invalid DMA stream channels"):
        validate_array_family(replace(family, tiles=(*family.tiles[:-1], invalid)))
