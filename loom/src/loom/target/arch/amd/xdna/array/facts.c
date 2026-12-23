// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/array/facts.h"

#include "loom/target/arch/amd/xdna/array_facts_tables.inl"

const loom_xdna_array_family_t* loom_xdna_npu1_array_family(void) {
  return &loom_xdna_npu1_partitions[IREE_ARRAYSIZE(loom_xdna_npu1_partitions) -
                                    1];
}

const loom_xdna_array_family_t* loom_xdna_npu2_array_family(void) {
  return &loom_xdna_npu2_partitions[IREE_ARRAYSIZE(loom_xdna_npu2_partitions) -
                                    1];
}

const loom_xdna_array_family_t* loom_xdna_array_family_for_architecture(
    loom_xdna_architecture_t architecture) {
  switch (architecture) {
    case LOOM_XDNA_ARCHITECTURE_AIE2:
      return loom_xdna_npu1_array_family();
    case LOOM_XDNA_ARCHITECTURE_AIE2P:
      return loom_xdna_npu2_array_family();
    case LOOM_XDNA_ARCHITECTURE_AIE4:
      return NULL;
    default:
      return NULL;
  }
}

uint64_t loom_xdna_array_tile_address_extent(
    const loom_xdna_array_family_t* family, uint16_t column_count,
    uint32_t address) {
  const uint32_t column_offset =
      address & ((UINT32_C(1) << family->column_shift) - 1);
  const uint32_t row = column_offset >> family->row_shift;
  const uint32_t column = address >> family->column_shift;
  if (column < family->physical_column_origin ||
      column - family->physical_column_origin >= column_count ||
      row >= family->address_row_count) {
    return 0;
  }
  const uint64_t end_row = family->last_address_rows[row] + 1u;
  return (end_row << family->row_shift) - column_offset;
}

const loom_xdna_tile_facts_t* loom_xdna_array_tile_facts(
    const loom_xdna_array_family_t* family,
    loom_xdna_tile_coordinate_t coordinate) {
  return &family->tiles[family->rows[coordinate.row].tile_index];
}

const loom_xdna_tile_facts_t* loom_xdna_array_tile_kind_facts(
    const loom_xdna_array_family_t* family, loom_xdna_tile_kind_t tile_kind) {
  for (uint8_t i = 0; i < family->tile_count; ++i) {
    const loom_xdna_tile_facts_t* facts = &family->tiles[i];
    if (facts->kind == tile_kind) {
      return facts;
    }
  }
  IREE_ASSERT_UNREACHABLE("generated tile kinds cover target planning");
  return NULL;
}

loom_xdna_tile_resource_totals_t loom_xdna_array_resource_totals(
    const loom_xdna_array_family_t* family, loom_xdna_tile_kind_t tile_kind) {
  const loom_xdna_tile_facts_t* tile =
      loom_xdna_array_tile_kind_facts(family, tile_kind);
  const uint32_t count = (uint32_t)family->column_count * tile->row_count;
  return (loom_xdna_tile_resource_totals_t){
      .physical_tile_count = count,
      .lock_count = count * tile->lock_count,
      .dma_channel_counts = {count * tile->dma.channel_counts[0],
                             count * tile->dma.channel_counts[1]},
      .dma_buffer_descriptor_count = count * tile->dma.buffer_descriptor_count,
  };
}

const loom_xdna_event_id_facts_t* loom_xdna_array_named_event_by_id(
    const loom_xdna_array_family_t* family, loom_xdna_register_module_t module,
    uint16_t event_id) {
  if (family == NULL) {
    return NULL;
  }
  for (uint16_t i = 0; i < family->event_id_count; ++i) {
    const loom_xdna_event_id_facts_t* event = &family->event_ids[i];
    if (event->module == module && event->event_id == event_id) {
      return event;
    }
  }
  return NULL;
}

const loom_xdna_event_id_facts_t* loom_xdna_array_named_event_by_name(
    const loom_xdna_array_family_t* family, loom_xdna_register_module_t module,
    iree_string_view_t name) {
  if (family == NULL) {
    return NULL;
  }
  for (uint16_t i = 0; i < family->event_id_count; ++i) {
    const loom_xdna_event_id_facts_t* event = &family->event_ids[i];
    if (event->module == module &&
        iree_string_view_equal(iree_make_cstring_view(event->name), name)) {
      return event;
    }
  }
  return NULL;
}

const loom_xdna_stream_port_range_t* loom_xdna_array_stream_port_range_lookup(
    const loom_xdna_array_family_t* family, loom_xdna_tile_kind_t tile_kind,
    loom_xdna_stream_direction_t direction, loom_xdna_stream_port_t port) {
  if (family == NULL) {
    return NULL;
  }
  for (uint8_t i = 0; i < family->stream_port_count; ++i) {
    const loom_xdna_stream_port_range_t* range = &family->stream_ports[i];
    if (range->tile_kind == tile_kind && range->direction == direction &&
        range->port == port) {
      return range;
    }
  }
  return NULL;
}

const loom_xdna_stream_port_range_t* loom_xdna_array_stream_port_range(
    const loom_xdna_array_family_t* family, loom_xdna_tile_kind_t tile_kind,
    loom_xdna_stream_direction_t direction, loom_xdna_stream_port_t port) {
  const loom_xdna_stream_port_range_t* range =
      loom_xdna_array_stream_port_range_lookup(family, tile_kind, direction,
                                               port);
  IREE_ASSERT(range != NULL, "generated stream ports cover target routing");
  return range;
}

uint32_t loom_xdna_array_stream_destination_channels(
    const loom_xdna_array_family_t* family,
    const loom_xdna_stream_port_range_t* source, uint8_t source_channel,
    const loom_xdna_stream_port_range_t* destination) {
  return (family->stream_connections[source->connection_offset +
                                     source_channel] >>
          destination->ordinal) &
         (UINT32_MAX >> (32 - destination->count));
}

const loom_xdna_address_window_t* loom_xdna_array_load_window(
    const loom_xdna_array_family_t* family,
    loom_xdna_tile_coordinate_t accessor, loom_xdna_tile_coordinate_t owner) {
  const loom_xdna_tile_facts_t* accessor_tile =
      loom_xdna_array_tile_facts(family, accessor);
  const loom_xdna_tile_facts_t* owner_tile =
      loom_xdna_array_tile_facts(family, owner);
  for (uint8_t i = 0; i < accessor_tile->memory.window_count; ++i) {
    const loom_xdna_address_window_t* window =
        &family->address_windows[accessor_tile->memory.window_start + i];
    if ((int32_t)accessor.column + window->owner_column_delta == owner.column &&
        (int32_t)accessor.row + window->owner_row_delta == owner.row &&
        window->owner_kind == owner_tile->kind) {
      return window;
    }
  }
  return NULL;
}
