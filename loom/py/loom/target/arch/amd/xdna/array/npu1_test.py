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
    HAS_SHIM_PL_TILE,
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
    npu1_event_id,
    npu1_event_name,
    npu1_physical_column,
    npu1_physical_tile_address,
    npu1_relative_column,
    npu1_route_hop_legal,
    npu1_stream_connection_legal,
    npu1_stream_destination_channels,
    npu1_stream_port_ordinal,
    npu1_stream_port_range,
    npu1_tile_address,
    npu1_tile_kind_at_physical,
    npu1_tile_kind_at_relative,
    npu1_validate_stream_connection,
)


def test_npu1_provenance_pins_and_geometry_decisions() -> None:
    assert AIE_RT_SOURCE_COMMIT == "9d399e9f7535c6fff5c8ee2f6696a8ee1d4c00d3"
    assert MLIR_AIE_SOURCE_COMMIT == "2218e863a762bef0359576eb582428036e805914"
    assert AIE_CODEGEN_SOURCE_COMMIT == "af583060fa0b6554443370b5c8a4c9b4a28fe4db"
    assert XDNA_DRIVER_SOURCE_COMMIT == "cf4d4a4078fc179c585b11baeb2fc028a28e5be3"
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
    assert family.physical_column_origin == 1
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
    assert {
        event.module: (event.event_count, event.named_event_count)
        for event in family.events
    } == {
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
    assert (
        memory.memory.local_capacity,
        memory.memory.local_load_base,
        memory.memory.bank_count,
    ) == (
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
        TileKind.SHIM_NOC: (
            16,
            3,
            256,
            32,
            0xFFFFFFFF,
            20,
            10,
            6,
            0,
            0x1000000000000,
            False,
            False,
        ),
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
    assert {field.name: field.mask for field in core_bd.fields}[
        "lock_acquire_value"
    ] == 0x00000FE0
    assert {
        field.name: field.mask for field in patterns["shim_noc.dma.bd.word0"].fields
    } == {
        "buffer_length": 0xFFFFFFFF,
    }
    assert {
        field.name: field.mask for field in patterns["shim_noc.dma.bd.word4"].fields
    }["burst_length"] == 0xC0000000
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
    assert port_ranges[
        (TileKind.COMPUTE, StreamDirection.MASTER, StreamPort.NORTH)
    ] == (13, 6)
    assert port_ranges[
        (TileKind.SHIM_NOC, StreamDirection.SLAVE, StreamPort.SOUTH)
    ] == (2, 8)
    assert port_ranges[(TileKind.MEMORY, StreamDirection.MASTER, StreamPort.DMA)] == (
        0,
        6,
    )
    assert port_ranges[(TileKind.COMPUTE, StreamDirection.SLAVE, StreamPort.TRACE)] == (
        23,
        2,
    )


def test_npu1_validator_rejects_npu2_only_misconfigurations() -> None:
    family = NPU1_ARRAY_FAMILY
    bad = replace(family, column_count=(1 << 16) - 1)
    with pytest.raises(ValueError, match="physical-plan carrier overflows"):
        validate_array_family(bad)
    with pytest.raises(ValueError, match="array native carrier overflows"):
        validate_array_family(replace(family, physical_column_origin=1 << 16))
    with pytest.raises(ValueError, match="configuration address overflows"):
        validate_array_family(replace(family, physical_column_origin=1 << 15))
    compute = family.tiles[-1]
    assert compute.dma is not None
    invalid = replace(
        compute,
        dma=replace(compute.dma, stream_to_memory_channels=(0, 0)),
    )
    with pytest.raises(ValueError, match="invalid DMA stream channels"):
        validate_array_family(replace(family, tiles=(*family.tiles[:-1], invalid)))
    padded = replace(compute, dma=replace(compute.dma, supports_padding=True))
    with pytest.raises(ValueError, match="AIE2 DMA does not support padding"):
        validate_array_family(replace(family, tiles=(*family.tiles[:-1], padded)))
    wide = replace(
        compute,
        memory=replace(compute.memory, vector_alignment=64),
    )
    with pytest.raises(ValueError, match="AIE2 tile alignment exceeds 256 bits"):
        validate_array_family(replace(family, tiles=(*family.tiles[:-1], wide)))


def test_npu1_validator_requires_shim_mux_fields_for_dma_channels() -> None:
    family = NPU1_ARRAY_FAMILY
    missing_mux = replace(
        next(
            pattern
            for pattern in family.registers
            if pattern.key == "shim_noc.mux_config"
        ),
        fields=tuple(
            field
            for field in next(
                pattern
                for pattern in family.registers
                if pattern.key == "shim_noc.mux_config"
            ).fields
            if field.name != "south7"
        ),
    )
    with pytest.raises(ValueError, match="shim DMA channel 7 has no mux"):
        validate_array_family(
            replace(
                family,
                registers=tuple(
                    missing_mux if pattern.key == "shim_noc.mux_config" else pattern
                    for pattern in family.registers
                ),
            )
        )
    missing_demux = replace(
        next(
            pattern
            for pattern in family.registers
            if pattern.key == "shim_noc.demux_config"
        ),
        fields=tuple(
            field
            for field in next(
                pattern
                for pattern in family.registers
                if pattern.key == "shim_noc.demux_config"
            ).fields
            if field.name != "south2"
        ),
    )
    with pytest.raises(ValueError, match="shim DMA channel 2 has no demux"):
        validate_array_family(
            replace(
                family,
                registers=tuple(
                    missing_demux if pattern.key == "shim_noc.demux_config" else pattern
                    for pattern in family.registers
                ),
            )
        )


def test_npu1_stream_port_ranges_match_aie_rt_port_maps() -> None:
    family = NPU1_ARRAY_FAMILY
    assert HAS_SHIM_PL_TILE is False
    assert {row.tile_kind for row in family.stream_ports} == {
        TileKind.COMPUTE,
        TileKind.MEMORY,
        TileKind.SHIM_NOC,
    }
    assert {
        (row.tile_kind, row.direction, row.port): (row.ordinal, row.count)
        for row in family.stream_ports
    } == {
        (TileKind.COMPUTE, StreamDirection.MASTER, StreamPort.CORE): (0, 1),
        (TileKind.COMPUTE, StreamDirection.MASTER, StreamPort.DMA): (1, 2),
        (TileKind.COMPUTE, StreamDirection.MASTER, StreamPort.TILE_CONTROL): (
            3,
            1,
        ),
        (TileKind.COMPUTE, StreamDirection.MASTER, StreamPort.FIFO): (4, 1),
        (TileKind.COMPUTE, StreamDirection.MASTER, StreamPort.SOUTH): (5, 4),
        (TileKind.COMPUTE, StreamDirection.MASTER, StreamPort.WEST): (9, 4),
        (TileKind.COMPUTE, StreamDirection.MASTER, StreamPort.NORTH): (13, 6),
        (TileKind.COMPUTE, StreamDirection.MASTER, StreamPort.EAST): (19, 4),
        (TileKind.COMPUTE, StreamDirection.SLAVE, StreamPort.CORE): (0, 1),
        (TileKind.COMPUTE, StreamDirection.SLAVE, StreamPort.DMA): (1, 2),
        (TileKind.COMPUTE, StreamDirection.SLAVE, StreamPort.TILE_CONTROL): (
            3,
            1,
        ),
        (TileKind.COMPUTE, StreamDirection.SLAVE, StreamPort.FIFO): (4, 1),
        (TileKind.COMPUTE, StreamDirection.SLAVE, StreamPort.SOUTH): (5, 6),
        (TileKind.COMPUTE, StreamDirection.SLAVE, StreamPort.WEST): (11, 4),
        (TileKind.COMPUTE, StreamDirection.SLAVE, StreamPort.NORTH): (15, 4),
        (TileKind.COMPUTE, StreamDirection.SLAVE, StreamPort.EAST): (19, 4),
        (TileKind.COMPUTE, StreamDirection.SLAVE, StreamPort.TRACE): (23, 2),
        (TileKind.MEMORY, StreamDirection.MASTER, StreamPort.DMA): (0, 6),
        (TileKind.MEMORY, StreamDirection.MASTER, StreamPort.TILE_CONTROL): (
            6,
            1,
        ),
        (TileKind.MEMORY, StreamDirection.MASTER, StreamPort.SOUTH): (7, 4),
        (TileKind.MEMORY, StreamDirection.MASTER, StreamPort.NORTH): (11, 6),
        (TileKind.MEMORY, StreamDirection.SLAVE, StreamPort.DMA): (0, 6),
        (TileKind.MEMORY, StreamDirection.SLAVE, StreamPort.TILE_CONTROL): (
            6,
            1,
        ),
        (TileKind.MEMORY, StreamDirection.SLAVE, StreamPort.SOUTH): (7, 6),
        (TileKind.MEMORY, StreamDirection.SLAVE, StreamPort.NORTH): (13, 4),
        (TileKind.MEMORY, StreamDirection.SLAVE, StreamPort.TRACE): (17, 1),
        (TileKind.SHIM_NOC, StreamDirection.MASTER, StreamPort.TILE_CONTROL): (
            0,
            1,
        ),
        (TileKind.SHIM_NOC, StreamDirection.MASTER, StreamPort.FIFO): (1, 1),
        (TileKind.SHIM_NOC, StreamDirection.MASTER, StreamPort.SOUTH): (2, 6),
        (TileKind.SHIM_NOC, StreamDirection.MASTER, StreamPort.WEST): (8, 4),
        (TileKind.SHIM_NOC, StreamDirection.MASTER, StreamPort.NORTH): (12, 6),
        (TileKind.SHIM_NOC, StreamDirection.MASTER, StreamPort.EAST): (18, 4),
        (TileKind.SHIM_NOC, StreamDirection.SLAVE, StreamPort.TILE_CONTROL): (
            0,
            1,
        ),
        (TileKind.SHIM_NOC, StreamDirection.SLAVE, StreamPort.FIFO): (1, 1),
        (TileKind.SHIM_NOC, StreamDirection.SLAVE, StreamPort.SOUTH): (2, 8),
        (TileKind.SHIM_NOC, StreamDirection.SLAVE, StreamPort.WEST): (10, 4),
        (TileKind.SHIM_NOC, StreamDirection.SLAVE, StreamPort.NORTH): (14, 4),
        (TileKind.SHIM_NOC, StreamDirection.SLAVE, StreamPort.EAST): (18, 4),
        (TileKind.SHIM_NOC, StreamDirection.SLAVE, StreamPort.TRACE): (22, 1),
    }
    # Hardware DMA oracle relies on these exact shim ordinals:
    #   master SOUTH2 -> 0x3F000 + 4*4 = 0x3F010
    #   slave SOUTH3  -> 0x3F100 + 5*4 = 0x3F114
    assert (
        npu1_stream_port_ordinal(
            TileKind.SHIM_NOC, StreamDirection.MASTER, StreamPort.SOUTH, 2
        )
        == 4
    )
    assert (
        npu1_stream_port_ordinal(
            TileKind.SHIM_NOC, StreamDirection.SLAVE, StreamPort.SOUTH, 3
        )
        == 5
    )


@pytest.mark.parametrize(
    ("tile_kind", "expected"),
    [
        (
            TileKind.COMPUTE,
            (
                0x007FFFFE,
                0x007FFFFB,
                0x007FFFFD,
                0x007FFFF1,
                0x007FFFFF,
                0x007FFE3F,
                0x007FFE5F,
                0x007FFE9F,
                0x007FFF1F,
                0x007FFE1F,
                0x007FFE1F,
                0x007FE3FF,
                0x007FE5FF,
                0x007FE9FF,
                0x007FF1FF,
                0x00783FFF,
                0x00785FFF,
                0x00789FFF,
                0x00791FFF,
                0x000FFFFF,
                0x0017FFFF,
                0x0027FFFF,
                0x0047FFFF,
                0x000001F2,
                0x000001F2,
            ),
        ),
        (
            TileKind.MEMORY,
            (
                0x0001FFC1,
                0x0001FFC2,
                0x0001FFC4,
                0x0001FFC8,
                0x0001FFD0,
                0x0001FFE0,
                0x0001FFA0,
                0x000008FF,
                0x0000117F,
                0x0000227F,
                0x0000447F,
                0x0000807F,
                0x0001007F,
                0x000008FF,
                0x0000117F,
                0x0000227F,
                0x0000447F,
                0x000007A0,
            ),
        ),
        (
            TileKind.SHIM_NOC,
            (
                0x003FFFFE,
                0x003FFFFF,
                0x003FFFFF,
                0x003FFFFF,
                0x003FFFFF,
                0x003FFFFF,
                0x003FFFFF,
                0x003FFFFF,
                0x003FFFFF,
                0x003FFFFF,
                0x003FF1FF,
                0x003FF2FF,
                0x003FF4FF,
                0x003FF8FF,
                0x003C1FFF,
                0x003C2FFF,
                0x003C4FFF,
                0x003C8FFF,
                0x0007FFFF,
                0x000BFFFF,
                0x0013FFFF,
                0x0023FFFF,
                0x000401FE,
            ),
        ),
    ],
)
def test_npu1_stream_connectivity_masks_match_aie_rt(
    tile_kind: TileKind, expected: tuple[int, ...]
) -> None:
    actual = tuple(
        mask
        for row in NPU1_ARRAY_FAMILY.stream_ports
        if row.tile_kind is tile_kind and row.direction is StreamDirection.SLAVE
        for mask in row.connections
    )
    assert actual == expected


def test_npu1_stream_helpers_implement_aie_rt_validity_rules() -> None:
    # _XAieMl_AieTile_StrmSwCheckPortValidity: DMA loopback requires same channel;
    # CORE cannot feed CORE; TRACE feeds FIFO/SOUTH/DMA0 only.
    assert (
        npu1_stream_destination_channels(
            TileKind.COMPUTE, StreamPort.DMA, 1, StreamPort.DMA
        )
        == 0x2
    )
    assert not npu1_stream_connection_legal(
        TileKind.COMPUTE, StreamPort.DMA, 1, StreamPort.DMA, 0
    )
    assert not npu1_stream_connection_legal(
        TileKind.COMPUTE, StreamPort.CORE, 0, StreamPort.CORE, 0
    )
    assert npu1_stream_connection_legal(
        TileKind.COMPUTE, StreamPort.CORE, 0, StreamPort.DMA, 1
    )
    assert (
        npu1_stream_destination_channels(
            TileKind.COMPUTE, StreamPort.TRACE, 1, StreamPort.DMA
        )
        == 0x1
    )
    assert not npu1_stream_connection_legal(
        TileKind.COMPUTE, StreamPort.SOUTH, 0, StreamPort.SOUTH, 1
    )
    # MemTile NORTH/SOUTH pass-through couples channels; CTRL allows DMA5 only.
    assert (
        npu1_stream_destination_channels(
            TileKind.MEMORY, StreamPort.NORTH, 3, StreamPort.SOUTH
        )
        == 0x8
    )
    assert (
        npu1_stream_destination_channels(
            TileKind.MEMORY, StreamPort.TRACE, 0, StreamPort.DMA
        )
        == 0x20
    )
    assert npu1_stream_connection_legal(
        TileKind.MEMORY, StreamPort.TILE_CONTROL, 0, StreamPort.DMA, 5
    )
    assert not npu1_stream_connection_legal(
        TileKind.MEMORY, StreamPort.TILE_CONTROL, 0, StreamPort.DMA, 4
    )
    # Shim SOUTH allows any-to-any routing; TRACE0 reaches WEST0/EAST0 only.
    assert (
        npu1_stream_destination_channels(
            TileKind.SHIM_NOC, StreamPort.SOUTH, 7, StreamPort.SOUTH
        )
        == 0x3F
    )
    assert npu1_stream_connection_legal(
        TileKind.SHIM_NOC, StreamPort.SOUTH, 0, StreamPort.SOUTH, 5
    )
    assert (
        npu1_stream_destination_channels(
            TileKind.SHIM_NOC, StreamPort.TRACE, 0, StreamPort.EAST
        )
        == 0x1
    )
    assert not npu1_stream_connection_legal(
        TileKind.SHIM_NOC, StreamPort.TRACE, 0, StreamPort.EAST, 1
    )
    # Route-hop validation derives tile kind from the NPU1 coordinate.
    assert npu1_route_hop_legal(0, 0, StreamPort.TILE_CONTROL, 0, StreamPort.SOUTH, 0)
    assert not npu1_route_hop_legal(0, 2, StreamPort.CORE, 0, StreamPort.CORE, 0)
    with pytest.raises(ValueError, match="illegal NPU1 compute stream connection"):
        npu1_validate_stream_connection(
            TileKind.COMPUTE, StreamPort.DMA, 1, StreamPort.DMA, 0
        )
    assert (
        npu1_stream_port_range(
            TileKind.COMPUTE, StreamDirection.MASTER, StreamPort.CORE
        ).count
        == 1
    )
    with pytest.raises(ValueError, match="channel 1 is out of range"):
        npu1_stream_port_ordinal(
            TileKind.COMPUTE, StreamDirection.MASTER, StreamPort.CORE, 1
        )


def test_npu1_event_module_facts_and_named_ids_match_aieml() -> None:
    family = NPU1_ARRAY_FAMILY
    events = {event.module: event for event in family.events}
    assert {
        module: (event.event_count, event.named_event_count, len(event.named_events))
        for module, event in events.items()
    } == {
        RegisterModule.CORE: (128, 127, 127),
        RegisterModule.COMPUTE_MEMORY: (128, 122, 122),
        RegisterModule.MEMORY_TILE: (161, 161, 161),
        RegisterModule.SHIM_PL: (128, 128, 128),
    }
    assert [
        event_id
        for event_id in range(events[RegisterModule.CORE].event_count)
        if event_id
        not in {named.event_id for named in events[RegisterModule.CORE].named_events}
    ] == [54]
    assert [
        event_id
        for event_id in range(events[RegisterModule.COMPUTE_MEMORY].event_count)
        if event_id
        not in {
            named.event_id
            for named in events[RegisterModule.COMPUTE_MEMORY].named_events
        }
    ] == [13, 14, 85, 103, 104, 105]
    # Pinned AIE-RT AIEML IDs and names, including AIE2-only shim domain size.
    assert npu1_event_id(RegisterModule.CORE, "TRUE") == 1
    assert npu1_event_id(RegisterModule.CORE, "DECOMPRESSION_UNDERFLOW") == 70
    assert npu1_event_id(RegisterModule.CORE, "USER_EVENT_3") == 127
    assert npu1_event_id(RegisterModule.COMPUTE_MEMORY, "GROUP_WATCHPOINT") == 15
    assert npu1_event_id(RegisterModule.COMPUTE_MEMORY, "CONFLICT_DM_BANK_7") == 84
    assert npu1_event_id(RegisterModule.COMPUTE_MEMORY, "DM_PARITY_ERROR_BANK_2") == 91
    assert npu1_event_id(RegisterModule.MEMORY_TILE, "CONFLICT_DM_BANK_15") == 127
    assert npu1_event_id(RegisterModule.MEMORY_TILE, "GROUP_ERRORS") == 128
    assert npu1_event_id(RegisterModule.MEMORY_TILE, "USER_EVENT_1") == 160
    assert npu1_event_id(RegisterModule.SHIM_PL, "GROUP_ERRORS") == 63
    assert npu1_event_id(RegisterModule.SHIM_PL, "GROUP_BROADCAST_A") == 109
    assert npu1_event_id(RegisterModule.SHIM_PL, "BROADCAST_A_15") == 125
    assert npu1_event_id(RegisterModule.SHIM_PL, "USER_EVENT_1") == 127
    assert events[RegisterModule.SHIM_PL].event_count == 128  # not NPU2's 184
    assert npu1_event_name(RegisterModule.CORE, 70) == "DECOMPRESSION_UNDERFLOW"
    with pytest.raises(ValueError, match="unknown shim_pl event"):
        npu1_event_id(RegisterModule.SHIM_PL, "BROADCAST_A_16")
    with pytest.raises(ValueError, match="unknown core event"):
        npu1_event_id(RegisterModule.CORE, "SPARSITY_OVERFLOW")
    with pytest.raises(ValueError, match="unnamed core event 54"):
        npu1_event_name(RegisterModule.CORE, 54)


def test_npu1_validator_rejects_invalid_named_event_tables() -> None:
    family = NPU1_ARRAY_FAMILY
    core, *remaining = family.events
    short = replace(core, named_events=core.named_events[:-1])
    with pytest.raises(ValueError, match="named event count disagrees"):
        validate_array_family(replace(family, events=(short, *remaining)))
    duplicate = replace(
        core,
        named_events=(
            core.named_events[0],
            core.named_events[0],
            *core.named_events[2:],
        ),
    )
    with pytest.raises(ValueError, match="invalid named event"):
        validate_array_family(replace(family, events=(duplicate, *remaining)))
    out_of_range = replace(
        core,
        named_events=(
            *core.named_events[:-1],
            replace(core.named_events[-1], event_id=128),
        ),
    )
    with pytest.raises(ValueError, match="invalid named event"):
        validate_array_family(replace(family, events=(out_of_range, *remaining)))


def test_npu1_tile_geometry_and_shimpl_absence_helpers() -> None:
    assert HAS_SHIM_PL_TILE is False
    assert [npu1_physical_column(column) for column in range(4)] == [
        1,
        2,
        3,
        4,
    ]
    assert [npu1_relative_column(column) for column in range(1, 5)] == [
        0,
        1,
        2,
        3,
    ]
    with pytest.raises(ValueError, match="ShimPL"):
        npu1_relative_column(0)
    with pytest.raises(ValueError, match="outside the compiler array"):
        npu1_relative_column(5)
    with pytest.raises(ValueError, match=r"outside 0\.\.3"):
        npu1_physical_column(4)
    with pytest.raises(ValueError, match="outside the compiler array"):
        npu1_relative_column(8)  # Rejects NPU2 eight-column coordinates.
    with pytest.raises(ValueError, match="ShimPL"):
        npu1_tile_kind_at_physical(0, 0)
    with pytest.raises(ValueError, match="column 4 is outside the family"):
        npu1_tile_kind_at_relative(4, 0)
    assert [npu1_tile_kind_at_physical(1, row) for row in range(6)] == [
        TileKind.SHIM_NOC,
        TileKind.MEMORY,
        TileKind.COMPUTE,
        TileKind.COMPUTE,
        TileKind.COMPUTE,
        TileKind.COMPUTE,
    ]
    assert npu1_tile_kind_at_relative(3, 5) is TileKind.COMPUTE
    assert npu1_tile_address(0, 0) == 0x02000000
    assert npu1_tile_address(0, 2, 0x20000) == 0x02220000
    assert npu1_tile_address(3, 5) == 0x08500000
    assert npu1_physical_tile_address(1, 2, 0x20000) == 0x02220000
    with pytest.raises(ValueError, match="row 6"):
        npu1_tile_address(0, 6)
    with pytest.raises(ValueError, match="row aperture"):
        npu1_tile_address(0, 2, 1 << 20)
