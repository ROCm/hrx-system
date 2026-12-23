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
    tile_address_rows,
    tile_resource_totals,
    validate_array_family,
)
from loom.target.arch.amd.xdna.array.npu2 import NPU2_ARRAY_FAMILY


@pytest.mark.parametrize("tile_kind", tuple(TileKind))
def test_validator_rejects_dma_mapping_outside_stream_ports(
    tile_kind: TileKind,
) -> None:
    family = NPU2_ARRAY_FAMILY
    port = StreamPort.SOUTH if tile_kind is TileKind.SHIM_NOC else StreamPort.DMA
    capacity = next(
        row.count
        for row in family.stream_ports
        if row.tile_kind is tile_kind
        and row.direction is StreamDirection.SLAVE
        and row.port is port
    )
    tiles = tuple(
        replace(
            tile,
            dma=replace(
                tile.dma,
                memory_to_stream_channels=(
                    capacity,
                    *tile.dma.memory_to_stream_channels[1:],
                ),
            ),
        )
        if tile.kind is tile_kind and tile.dma is not None
        else tile
        for tile in family.tiles
    )
    with pytest.raises(ValueError, match="DMA mapping exceeds"):
        validate_array_family(replace(family, tiles=tiles))


def test_validator_rejects_missing_routing_port() -> None:
    family = NPU2_ARRAY_FAMILY
    # The last ordinal row can disappear without breaking ordinal density.
    ports = tuple(
        row
        for row in family.stream_ports
        if not (
            row.tile_kind is TileKind.COMPUTE
            and row.direction is StreamDirection.MASTER
            and row.port is StreamPort.EAST
        )
    )
    with pytest.raises(ValueError, match="missing routing port east"):
        validate_array_family(replace(family, stream_ports=ports))


def test_npu2_topology_and_resource_domains_are_complete() -> None:
    family = NPU2_ARRAY_FAMILY

    assert family.key == "amd.xdna.npu2"
    assert (family.column_count, family.row_count) == (8, 6)
    assert family.physical_column_origin == 0
    assert (family.column_shift, family.row_shift) == (25, 20)
    assert tuple(
        (tile.kind, tile.first_row, tile.row_count) for tile in family.tiles
    ) == (
        (TileKind.SHIM_NOC, 0, 1),
        (TileKind.MEMORY, 1, 1),
        (TileKind.COMPUTE, 2, 4),
    )
    # The three-bit arbiter encoding includes two unimplemented values.
    assert tuple(
        (tile.packet_arbiter_count, tile.packet_master_select_count)
        for tile in family.tiles
    ) == ((6, 4), (6, 4), (6, 4))
    assert {event.module: event.event_count for event in family.events} == {
        RegisterModule.CORE: 128,
        RegisterModule.COMPUTE_MEMORY: 128,
        RegisterModule.MEMORY_TILE: 161,
        RegisterModule.SHIM_PL: 128,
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
        (8, 128, (16, 16), 128),
        (8, 512, (48, 48), 384),
        (32, 512, (64, 64), 512),
    )


def test_validator_rejects_physical_plan_carrier_overflow() -> None:
    with pytest.raises(ValueError, match="physical-plan carrier overflows"):
        validate_array_family(replace(NPU2_ARRAY_FAMILY, column_count=(1 << 16) - 1))


@pytest.mark.parametrize("tile_kind", tuple(TileKind))
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("packet_arbiter_count", 0),
        ("packet_arbiter_count", 9),
        ("packet_master_select_count", 0),
        ("packet_master_select_count", 5),
    ],
)
def test_validator_rejects_unencodable_packet_resources(
    tile_kind: TileKind, field: str, value: int
) -> None:
    family = NPU2_ARRAY_FAMILY
    tiles = tuple(
        replace(tile, **{field: value}) if tile.kind is tile_kind else tile
        for tile in family.tiles
    )
    with pytest.raises(ValueError, match="invalid packet-switch resources"):
        validate_array_family(replace(family, tiles=tiles))


def test_npu2_memory_distinguishes_local_storage_from_load_apertures() -> None:
    compute = next(
        tile for tile in NPU2_ARRAY_FAMILY.tiles if tile.kind is TileKind.COMPUTE
    )
    memory = next(
        tile for tile in NPU2_ARRAY_FAMILY.tiles if tile.kind is TileKind.MEMORY
    )

    assert (
        compute.memory.data_configuration_offset,
        compute.memory.local_capacity,
        compute.memory.local_load_base,
    ) == (0, 64 * 1024, 0x70000)
    assert (compute.memory.program_base, compute.memory.program_capacity) == (
        0,
        16 * 1024,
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
    assert (
        memory.memory.local_capacity,
        memory.memory.local_load_base,
        memory.memory.bank_count,
    ) == (512 * 1024, 0x80000, 8)


def test_validator_requires_complete_self_load_window() -> None:
    compute = NPU2_ARRAY_FAMILY.tiles[-1]
    invalid_compute = replace(
        compute,
        memory=replace(
            compute.memory,
            load_windows=tuple(
                window
                for window in compute.memory.load_windows
                if window.owner_column_delta != 0 or window.owner_row_delta != 0
            ),
        ),
    )

    with pytest.raises(ValueError, match="no self load window covers local memory"):
        validate_array_family(
            replace(
                NPU2_ARRAY_FAMILY,
                tiles=(*NPU2_ARRAY_FAMILY.tiles[:-1], invalid_compute),
            )
        )


def test_validator_requires_canonical_self_load_base() -> None:
    compute = NPU2_ARRAY_FAMILY.tiles[-1]
    invalid_compute = replace(
        compute,
        memory=replace(compute.memory, local_load_base=0x30000),
    )

    with pytest.raises(ValueError, match="no self load window covers local memory"):
        validate_array_family(
            replace(
                NPU2_ARRAY_FAMILY,
                tiles=(*NPU2_ARRAY_FAMILY.tiles[:-1], invalid_compute),
            )
        )


def test_validator_rejects_self_load_range_outside_core_address_space() -> None:
    compute = NPU2_ARRAY_FAMILY.tiles[-1]
    *other_windows, self_window = compute.memory.load_windows
    overflowing_base = (
        (1 << NPU2_ARRAY_FAMILY.core_data_address_bits) - self_window.capacity + 1
    )
    invalid_compute = replace(
        compute,
        memory=replace(
            compute.memory,
            local_load_base=overflowing_base,
            load_windows=(*other_windows, replace(self_window, base=overflowing_base)),
        ),
    )

    with pytest.raises(ValueError, match="exceeds core data address space"):
        validate_array_family(
            replace(
                NPU2_ARRAY_FAMILY,
                tiles=(*NPU2_ARRAY_FAMILY.tiles[:-1], invalid_compute),
            )
        )


def test_address_rows_follow_placement_and_tile_span() -> None:
    shim, memory, compute = NPU2_ARRAY_FAMILY.tiles
    # Two memory rows in a deliberately reordered resource table. A memory
    # tile's SRAM and registers share one five-row configuration aperture.
    memory = replace(
        memory,
        row_count=2,
        address_row_span=5,
        memory=replace(memory.memory, data_configuration_offset=1 << 20),
    )
    compute = replace(compute, first_row=3)
    family = replace(NPU2_ARRAY_FAMILY, row_count=7, tiles=(compute, shim, memory))
    validate_array_family(family)
    assert tile_address_rows(family) == (
        (1, range(1)),
        (2, range(1, 6)),
        (2, range(6, 11)),
        (0, range(11, 12)),
        (0, range(12, 13)),
        (0, range(13, 14)),
        (0, range(14, 15)),
    )


def test_validator_bounds_configuration_and_dma_independently() -> None:
    shim, memory, compute = NPU2_ARRAY_FAMILY.tiles
    dma = memory.dma
    assert dma is not None
    # Swap the local and east DMA windows. Local data now lies entirely
    # outside the configuration address range when addressed by DMA.
    west, own, east = memory.memory.load_windows
    shifted = replace(
        memory.memory,
        local_load_base=east.base,
        load_windows=(west, replace(own, base=east.base), replace(east, base=own.base)),
    )
    memory = replace(memory, memory=shifted)
    family = replace(NPU2_ARRAY_FAMILY, tiles=(shim, memory, compute))
    validate_array_family(family)

    narrow = replace(dma, address_maximum=dma.address_maximum - 4)
    invalid = replace(memory, dma=narrow)
    with pytest.raises(ValueError, match="exceeds DMA address space"):
        validate_array_family(replace(family, tiles=(shim, invalid, compute)))

    last_base = (1 << family.row_shift) - shifted.local_capacity
    data = replace(shifted, data_configuration_offset=last_base + 4)
    invalid = replace(memory, memory=data)
    with pytest.raises(ValueError, match="data SRAM exceeds configuration aperture"):
        validate_array_family(replace(family, tiles=(shim, invalid, compute)))

    data = replace(
        compute.memory, program_configuration_offset=compute.memory.local_capacity - 4
    )
    invalid = replace(compute, memory=data)
    with pytest.raises(ValueError, match="data and program apertures overlap"):
        validate_array_family(replace(family, tiles=(shim, memory, invalid)))


def test_validator_bounds_the_partition_address_space() -> None:
    shim, memory, compute = NPU2_ARRAY_FAMILY.tiles
    for span, reason in (
        (0, "empty configuration aperture"),
        (28, "overlap the next column"),
    ):
        with pytest.raises(ValueError, match=reason):
            validate_array_family(
                replace(
                    NPU2_ARRAY_FAMILY,
                    tiles=(shim, replace(memory, address_row_span=span), compute),
                )
            )
    with pytest.raises(ValueError, match="configuration address overflows"):
        validate_array_family(replace(NPU2_ARRAY_FAMILY, column_shift=30))


def test_validator_rejects_load_window_displacement_outside_native_carrier() -> None:
    compute = NPU2_ARRAY_FAMILY.tiles[-1]
    south, *remaining_windows = compute.memory.load_windows
    invalid_compute = replace(
        compute,
        memory=replace(
            compute.memory,
            load_windows=(
                replace(south, owner_row_delta=-(1 << 7) - 1),
                *remaining_windows,
            ),
        ),
    )

    with pytest.raises(ValueError, match="load-window native carrier overflows"):
        validate_array_family(
            replace(
                NPU2_ARRAY_FAMILY,
                tiles=(*NPU2_ARRAY_FAMILY.tiles[:-1], invalid_compute),
            )
        )


def test_validator_requires_unique_load_window_owner() -> None:
    compute = NPU2_ARRAY_FAMILY.tiles[-1]
    south, west, north, self_window = compute.memory.load_windows
    invalid_compute = replace(
        compute,
        memory=replace(
            compute.memory,
            load_windows=(
                south,
                west,
                replace(
                    north,
                    owner_column_delta=south.owner_column_delta,
                    owner_row_delta=south.owner_row_delta,
                ),
                self_window,
            ),
        ),
    )

    with pytest.raises(ValueError, match="duplicate load-window owner"):
        validate_array_family(
            replace(
                NPU2_ARRAY_FAMILY,
                tiles=(*NPU2_ARRAY_FAMILY.tiles[:-1], invalid_compute),
            )
        )


def test_validator_requires_complete_visible_compute_window() -> None:
    compute = NPU2_ARRAY_FAMILY.tiles[-1]
    south, *remaining_windows = compute.memory.load_windows
    invalid_compute = replace(
        compute,
        memory=replace(
            compute.memory,
            load_windows=(
                replace(south, capacity=compute.memory.local_capacity - 1),
                *remaining_windows,
            ),
        ),
    )

    with pytest.raises(ValueError, match="does not cover owner local memory"):
        validate_array_family(
            replace(
                NPU2_ARRAY_FAMILY,
                tiles=(*NPU2_ARRAY_FAMILY.tiles[:-1], invalid_compute),
            )
        )


def test_validator_requires_vertical_neighbor_load_windows() -> None:
    compute = NPU2_ARRAY_FAMILY.tiles[-1]
    south, west, _north, self_window = compute.memory.load_windows
    invalid_compute = replace(
        compute,
        memory=replace(
            compute.memory,
            load_windows=(south, west, self_window),
        ),
    )

    with pytest.raises(ValueError, match="vertical neighbor load window"):
        validate_array_family(
            replace(
                NPU2_ARRAY_FAMILY,
                tiles=(*NPU2_ARRAY_FAMILY.tiles[:-1], invalid_compute),
            )
        )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"lock_count": 1 << 8}, "invalid lock count"),
        ({"lock_value_minimum": -(1 << 7) - 1}, "native carrier overflows"),
        ({"lock_value_maximum": 1 << 7}, "native carrier overflows"),
        ({"lock_value_maximum": 0}, "invalid lock domain"),
    ],
)
def test_validator_rejects_locks_outside_native_planning_domain(
    changes: dict[str, int], message: str
) -> None:
    compute = NPU2_ARRAY_FAMILY.tiles[-1]
    invalid_compute = replace(compute, **changes)

    with pytest.raises(ValueError, match=message):
        validate_array_family(
            replace(
                NPU2_ARRAY_FAMILY,
                tiles=(*NPU2_ARRAY_FAMILY.tiles[:-1], invalid_compute),
            )
        )


def test_npu2_compute_lock_domain_admits_ready_and_credit_values() -> None:
    compute = NPU2_ARRAY_FAMILY.tiles[-1]

    assert compute.kind is TileKind.COMPUTE
    assert (compute.lock_value_minimum, compute.lock_value_maximum) == (-64, 63)


def test_npu2_stream_ordinals_match_programmable_register_order() -> None:
    port_ranges = {
        (row.tile_kind, row.direction, row.port): (row.ordinal, row.count)
        for row in NPU2_ARRAY_FAMILY.stream_ports
    }

    assert port_ranges[
        (TileKind.COMPUTE, StreamDirection.MASTER, StreamPort.NORTH)
    ] == (13, 6)
    assert port_ranges[(TileKind.COMPUTE, StreamDirection.SLAVE, StreamPort.SOUTH)] == (
        5,
        6,
    )
    assert port_ranges[(TileKind.MEMORY, StreamDirection.MASTER, StreamPort.DMA)] == (
        0,
        6,
    )
    assert port_ranges[
        (TileKind.SHIM_NOC, StreamDirection.SLAVE, StreamPort.SOUTH)
    ] == (2, 8)


@pytest.mark.parametrize(
    ("tile_kind", "prefix"),
    [
        (TileKind.COMPUTE, "core"),
        (TileKind.MEMORY, "memory_tile"),
        (TileKind.SHIM_NOC, "shim_noc"),
    ],
)
@pytest.mark.parametrize("direction", list(StreamDirection))
def test_npu2_stream_ports_cover_configuration_registers(
    tile_kind: TileKind, prefix: str, direction: StreamDirection
) -> None:
    patterns = {pattern.key: pattern for pattern in NPU2_ARRAY_FAMILY.registers}
    configuration = patterns[f"{prefix}.stream.{direction.value}_config"]
    port_count = sum(
        port.count
        for port in NPU2_ARRAY_FAMILY.stream_ports
        if port.tile_kind is tile_kind and port.direction is direction
    )
    assert port_count == configuration.dimensions[0].count
    if direction is StreamDirection.SLAVE:
        assert port_count == patterns[f"{prefix}.stream.slave_slot"].dimensions[0].count


def test_npu2_dma_encoding_and_stream_port_mappings_are_exact() -> None:
    dma = {tile.kind: tile.dma for tile in NPU2_ARRAY_FAMILY.tiles}

    shim = dma[TileKind.SHIM_NOC]
    compute = dma[TileKind.COMPUTE]
    assert shim is not None
    assert compute is not None
    assert (
        shim.address_encoding_shift,
        shim.transfer_length_granularity,
        shim.transfer_length_offset,
        shim.maximum_task_repeat_count,
    ) == (0, 4, 0, 256)
    assert shim.memory_to_stream_channels == (3, 7)
    assert shim.stream_to_memory_channels == (2, 3)
    assert compute.address_encoding_shift == 2
    assert compute.memory_to_stream_channels == (0, 1)
    assert compute.stream_to_memory_channels == (0, 1)

    assert {
        tile.kind: (
            tile.dma.transfer_length_field.bit_width,
            maximum_encoded_dma_transfer_length(tile),
        )
        for tile in NPU2_ARRAY_FAMILY.tiles
        if tile.dma is not None
    } == {
        TileKind.SHIM_NOC: (
            32,
            0xFFFFFFFF,
        ),
        TileKind.MEMORY: (
            17,
            0x1FFFF,
        ),
        TileKind.COMPUTE: (
            14,
            0x3FFF,
        ),
    }


def test_validator_rejects_dma_length_field_from_another_tile_kind() -> None:
    shim = NPU2_ARRAY_FAMILY.tiles[0]
    compute = NPU2_ARRAY_FAMILY.tiles[-1]
    assert shim.dma is not None
    assert compute.dma is not None
    invalid_compute = replace(
        compute,
        dma=replace(
            compute.dma,
            transfer_length_field=shim.dma.transfer_length_field,
        ),
    )

    with pytest.raises(ValueError, match="unavailable register module"):
        validate_array_family(
            replace(
                NPU2_ARRAY_FAMILY,
                tiles=(*NPU2_ARRAY_FAMILY.tiles[:-1], invalid_compute),
            )
        )


def test_validator_rejects_unregistered_dma_length_field() -> None:
    compute = NPU2_ARRAY_FAMILY.tiles[-1]
    assert compute.dma is not None
    invalid_compute = replace(
        compute,
        dma=replace(
            compute.dma,
            transfer_length_field=replace(compute.dma.transfer_length_field),
        ),
    )

    with pytest.raises(ValueError, match="unavailable canonical register field"):
        validate_array_family(
            replace(
                NPU2_ARRAY_FAMILY,
                tiles=(*NPU2_ARRAY_FAMILY.tiles[:-1], invalid_compute),
            )
        )


def test_validator_rejects_signed_dma_length_field() -> None:
    compute = NPU2_ARRAY_FAMILY.tiles[-1]
    assert compute.dma is not None
    signed_field = next(
        field
        for pattern in NPU2_ARRAY_FAMILY.registers
        if pattern.key == "compute_memory.dma.bd.word5"
        for field in pattern.fields
        if field.name == "lock_acquire_value"
    )
    invalid_compute = replace(
        compute,
        dma=replace(compute.dma, transfer_length_field=signed_field),
    )

    with pytest.raises(ValueError, match="DMA length field must be unsigned"):
        validate_array_family(
            replace(
                NPU2_ARRAY_FAMILY,
                tiles=(*NPU2_ARRAY_FAMILY.tiles[:-1], invalid_compute),
            )
        )


def test_validator_rejects_dma_length_field_without_descriptor_coverage() -> None:
    compute = NPU2_ARRAY_FAMILY.tiles[-1]
    assert compute.dma is not None
    invalid_compute = replace(
        compute,
        dma=replace(
            compute.dma,
            buffer_descriptor_count=compute.dma.buffer_descriptor_count + 1,
        ),
    )

    with pytest.raises(ValueError, match="does not cover buffer descriptors"):
        validate_array_family(
            replace(
                NPU2_ARRAY_FAMILY,
                tiles=(*NPU2_ARRAY_FAMILY.tiles[:-1], invalid_compute),
            )
        )


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("maximum_task_repeat_count", 1 << 16, "u16 resource limit overflows"),
        ("address_dimension_count", 1 << 8, "u8 fact overflows"),
        ("address_maximum", 1 << 64, "address range exceeds u64"),
        ("step_size_bits", 32, "address dimension exceeds its u32 carrier"),
    ],
)
def test_validator_rejects_dma_facts_outside_native_domains(
    field_name: str, value: int, message: str
) -> None:
    shim = NPU2_ARRAY_FAMILY.tiles[0]
    assert shim.dma is not None
    invalid_shim = replace(
        shim,
        dma=replace(shim.dma, **{field_name: value}),
    )

    with pytest.raises(ValueError, match=message):
        validate_array_family(
            replace(
                NPU2_ARRAY_FAMILY,
                tiles=(invalid_shim, *NPU2_ARRAY_FAMILY.tiles[1:]),
            )
        )


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("address_dimension_count", 4, "step fields disagree"),
        ("step_size_bits", 19, "step fields disagree"),
        ("wrap_bits", 9, "wrap fields disagree"),
    ],
)
def test_validator_rejects_dma_facts_disagreeing_with_descriptor_fields(
    field_name: str, value: int, message: str
) -> None:
    shim = NPU2_ARRAY_FAMILY.tiles[0]
    assert shim.dma is not None
    invalid_shim = replace(
        shim,
        dma=replace(shim.dma, **{field_name: value}),
    )

    with pytest.raises(ValueError, match=message):
        validate_array_family(
            replace(
                NPU2_ARRAY_FAMILY,
                tiles=(invalid_shim, *NPU2_ARRAY_FAMILY.tiles[1:]),
            )
        )


def test_validator_rejects_dma_repeat_fact_outside_queue_field() -> None:
    shim = NPU2_ARRAY_FAMILY.tiles[0]
    assert shim.dma is not None
    invalid_shim = replace(
        shim,
        dma=replace(shim.dma, maximum_task_repeat_count=257),
    )

    with pytest.raises(ValueError, match="queue repeat field does not cover tasks"):
        validate_array_family(
            replace(
                NPU2_ARRAY_FAMILY,
                tiles=(invalid_shim, *NPU2_ARRAY_FAMILY.tiles[1:]),
            )
        )


def test_dma_loopbacks_follow_switch_lanes_in_both_directions() -> None:
    family = NPU2_ARRAY_FAMILY
    shim, memory, _ = family.tiles
    assert dma_loopbacks(family, shim) == ((0, 0), (0, 0))

    # Project three senders and two receivers onto the actual memory switch.
    # Lane 5 connects sender 0 to receiver 1. Lane 0 has no receiver.
    assert memory.dma is not None
    memory = replace(
        memory,
        dma=replace(
            memory.dma,
            memory_to_stream_channels=(5, 0, 3),
            stream_to_memory_channels=(3, 5),
        ),
    )
    assert dma_loopbacks(family, memory) == ((2, 0, 1), (4, 1))


@pytest.mark.parametrize("mapping", [(0, 0), ()])
def test_validator_rejects_duplicate_or_missing_dma_lanes(
    mapping: tuple[int, ...],
) -> None:
    family = NPU2_ARRAY_FAMILY
    compute = family.tiles[-1]
    assert compute.dma is not None
    compute = replace(
        compute, dma=replace(compute.dma, stream_to_memory_channels=mapping)
    )
    with pytest.raises(ValueError, match="invalid DMA stream channels"):
        validate_array_family(replace(family, tiles=(*family.tiles[:-1], compute)))


@pytest.mark.parametrize(
    ("key", "address"), [("core", 0x3FF30), ("memory_tile", 0xB0F30)]
)
def test_tile_control_status_reports_all_transfer_errors(
    key: str, address: int
) -> None:
    patterns = {pattern.key: pattern for pattern in NPU2_ARRAY_FAMILY.registers}
    status = patterns[f"{key}.tile_control.status"]
    assert status.base_offset == address
    assert not status.dimensions
    assert {field.name: field.mask for field in status.fields} == {
        "first_header_parity_error": 1,
        "second_header_parity_error": 2,
        "slave_error": 4,
        "tlast_error": 8,
    }
    assert all(field.access is RegisterAccess.READ_ONLY for field in status.fields)


def test_register_patterns_cover_complete_seed_resource_families() -> None:
    family = NPU2_ARRAY_FAMILY

    assert all(
        pattern.provenance & (Provenance.AIE_RT | Provenance.REGISTER_DATABASE)
        == (Provenance.AIE_RT | Provenance.REGISTER_DATABASE)
        for pattern in family.registers
    )
    patterns = {pattern.key: pattern for pattern in family.registers}
    core_bd = patterns["compute_memory.dma.bd.word5"]
    assert core_bd.base_offset == 0x1D014
    assert core_bd.dimensions[0].count == 16
    assert core_bd.dimensions[0].stride == 0x20
    assert {field.name: field.mask for field in core_bd.fields}[
        "lock_acquire_value"
    ] == 0x00000FE0
    assert tuple(
        (dimension.name, dimension.count, dimension.stride)
        for dimension in patterns["memory_tile.stream.slave_slot"].dimensions
    ) == (("slave_port", 18, 0x10), ("slot", 4, 4))


@pytest.mark.parametrize(
    ("key", "event_mask", "switch_count"),
    [
        ("core", 0x7F, 1),
        ("compute_memory", 0x7F, 1),
        ("memory_tile", 0xFF, 2),
        ("shim_pl", 0x7F, 2),
    ],
)
def test_trace_and_timer_modules_preserve_hardware_differences(
    key: str,
    event_mask: int,
    switch_count: int,
) -> None:
    # XAIE2PGBL_*_MODULE definitions and AM025 agree on the event domains,
    # mixed timer access, and one versus two broadcast switches.
    patterns = {pattern.key: pattern for pattern in NPU2_ARRAY_FAMILY.registers}
    control = patterns[f"{key}.trace_control0"]
    expected_masks = {"stop_event": event_mask << 24, "start_event": event_mask << 16}
    if key == "core":
        expected_masks["mode"] = 0x3
    assert {field.name: field.mask for field in control.fields} == expected_masks
    assert {
        field.name: (field.mask, field.access)
        for field in patterns[f"{key}.timer_control"].fields
    } == {
        "reset": (0x80000000, RegisterAccess.WRITE_ONLY),
        "reset_event": (event_mask << 8, RegisterAccess.READ_WRITE),
    }
    assert {
        field.name: (field.mask, field.access)
        for field in patterns[f"{key}.trace_status"].fields
    } == {
        "state": (0x300, RegisterAccess.READ_ONLY),
        "mode": (0x7, RegisterAccess.READ_ONLY),
    }
    for direction in ("south", "west", "north", "east"):
        pattern = patterns[f"{key}.event_broadcast.{direction}.value"]
        assert [
            (dimension.count, dimension.stride) for dimension in pattern.dimensions
        ] == [(switch_count, 0x40)]
        assert pattern.fields[0].access is RegisterAccess.READ_ONLY


@pytest.mark.parametrize(
    ("key", "channel_count", "s2mm_base", "mm2s_base"),
    [
        ("compute_memory", 2, 0x1DF00, 0x1DF10),
        ("memory_tile", 6, 0xA0660, 0xA0680),
        ("shim_noc", 2, 0x1D220, 0x1D228),
    ],
)
def test_dma_idle_status_covers_queued_running_and_stalled_tasks(
    key: str, channel_count: int, s2mm_base: int, mm2s_base: int
) -> None:
    # XAIE2PGBL_*_MODULE_DMA_*_STATUS and _XAieMl_DmaWaitForDone agree
    # on these fields. Idle is the simultaneous zero value of all six.
    patterns = {pattern.key: pattern for pattern in NPU2_ARRAY_FAMILY.registers}
    for direction, base in (("s2mm", s2mm_base), ("mm2s", mm2s_base)):
        status = patterns[f"{key}.dma.channel.{direction}.status"]
        assert status.base_offset == base
        assert tuple(
            (dimension.name, dimension.count, dimension.stride)
            for dimension in status.dimensions
        ) == (("channel", channel_count, 4),)
        expected_masks = {
            "task_queue_size": 0x00700000,
            "channel_running": 0x00080000,
            "stalled_lock_acquire": 0x00000004,
            "stalled_lock_release": 0x00000008,
        }
        if direction == "s2mm":
            expected_masks.update(
                stalled_stream_starvation=0x00000010,
                stalled_token_or_count_fifo=0x00000020,
            )
        else:
            expected_masks.update(
                stalled_stream_backpressure=0x00000010,
                stalled_completion_token=0x00000020,
            )
        assert {field.name: field.mask for field in status.fields} == expected_masks
        assert all(field.access is RegisterAccess.READ_ONLY for field in status.fields)


def test_validator_rejects_register_provenance_claims_missing_an_oracle() -> None:
    pattern = NPU2_ARRAY_FAMILY.registers[0]
    invalid_pattern = replace(pattern, provenance=Provenance.AIE_RT)
    invalid_family = replace(
        NPU2_ARRAY_FAMILY,
        registers=(invalid_pattern, *NPU2_ARRAY_FAMILY.registers[1:]),
    )

    with pytest.raises(ValueError, match="register provenance is incomplete"):
        validate_array_family(invalid_family)


def test_validator_rejects_register_offsets_outside_tile_aperture() -> None:
    pattern = NPU2_ARRAY_FAMILY.registers[0]
    invalid_pattern = replace(pattern, base_offset=1 << NPU2_ARRAY_FAMILY.row_shift)
    invalid_family = replace(
        NPU2_ARRAY_FAMILY,
        registers=(invalid_pattern, *NPU2_ARRAY_FAMILY.registers[1:]),
    )

    with pytest.raises(ValueError, match="register offset exceeds tile aperture"):
        validate_array_family(invalid_family)


# Exact masks from the pinned aie-rt _XAieMl_*_StrmSwCheckPortValidity
# functions, enumerated over each tile's complete slave/master port domains.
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
def test_npu2_stream_connectivity_matches_aie_rt(
    tile_kind: TileKind,
    expected: tuple[int, ...],
) -> None:
    actual = tuple(
        mask
        for row in NPU2_ARRAY_FAMILY.stream_ports
        if row.tile_kind is tile_kind and row.direction is StreamDirection.SLAVE
        for mask in row.connections
    )
    assert actual == expected


@pytest.mark.parametrize("change", ["missing", "overflow", "master"])
def test_validator_rejects_invalid_connection_masks(change: str) -> None:
    rows = list(NPU2_ARRAY_FAMILY.stream_ports)
    index = next(
        index
        for index, row in enumerate(rows)
        if row.direction
        is (StreamDirection.MASTER if change == "master" else StreamDirection.SLAVE)
    )
    row = rows[index]
    connections = () if change == "missing" else ((1 << 32,) * row.count)
    rows[index] = replace(row, connections=connections)
    with pytest.raises(ValueError, match="invalid stream connection masks"):
        validate_array_family(replace(NPU2_ARRAY_FAMILY, stream_ports=tuple(rows)))


def test_architecture_identity_and_multi_family_registry() -> None:
    assert Architecture.AIE2.value == "aie2"
    assert Architecture.AIE2P.value == "aie2p"
    registry = ArrayFamilyRegistry((NPU2_ARRAY_FAMILY,))
    assert registry.for_architecture(Architecture.AIE2P) is NPU2_ARRAY_FAMILY
    assert registry.for_architecture(Architecture.AIE2) is None
    assert registry.for_key(NPU2_ARRAY_FAMILY.key) is NPU2_ARRAY_FAMILY
    synthetic_tiles = tuple(
        replace(
            tile,
            memory=replace(
                tile.memory,
                vector_alignment=min(tile.memory.vector_alignment, 32),
                accumulator_alignment=min(tile.memory.accumulator_alignment, 32),
            ),
            dma=replace(tile.dma, supports_padding=False),
        )
        for tile in NPU2_ARRAY_FAMILY.tiles
    )
    synthetic_npu1 = replace(
        NPU2_ARRAY_FAMILY,
        key="test.npu1",
        architecture=Architecture.AIE2,
        tiles=synthetic_tiles,
    )
    multi = ArrayFamilyRegistry((NPU2_ARRAY_FAMILY, synthetic_npu1))
    assert multi.for_architecture(Architecture.AIE2P) is NPU2_ARRAY_FAMILY
    assert multi.for_architecture(Architecture.AIE2) is synthetic_npu1
    with pytest.raises(ValueError, match="duplicate array family architecture"):
        ArrayFamilyRegistry(
            (
                NPU2_ARRAY_FAMILY,
                replace(
                    synthetic_npu1, key="test.other", architecture=Architecture.AIE2P
                ),
            )
        )
    duplicate_key = replace(synthetic_npu1, architecture=Architecture.AIE4)
    with pytest.raises(ValueError, match="duplicate array family key"):
        ArrayFamilyRegistry((synthetic_npu1, duplicate_key))
