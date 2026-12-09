// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2p/pipeline/connectivity.h"

#include "iree/base/checked_math.h"
#include "iree/base/internal/math.h"

// Switch ordinals fit in five bits, the NPU2 shim mux has eight lanes,
// and packet filtering can either retain or remove the one source header.
enum {
  LOOM_AIE2P_CONNECTIVITY_MUX_LANES = 8,
  LOOM_AIE2P_CONNECTIVITY_ARRIVALS_PER_TILE = 64,
};

typedef struct loom_aie2p_native_connection_arrival_t {
  // Switch input reached by the selected hardware configuration.
  loom_aie2p_native_connection_endpoint_t endpoint;
  // The source packet header is still present at this input.
  bool framed;
} loom_aie2p_native_connection_arrival_t;

typedef struct loom_aie2p_native_connectivity_tile_t {
  // Completed switch bank values, or NULL for an untouched tile.
  const loom_aie2p_native_switch_t* state;
  // Tile role and DMA wiring used to project the intended endpoints.
  const loom_xdna_tile_facts_t* facts;
  // Selected switch-input lane masks per shim DMA sender.
  uint8_t ingress[LOOM_AIE2P_CONNECTIVITY_MUX_LANES];
  // Selected DMA receiver masks per shim switch-output lane.
  uint8_t egress[LOOM_AIE2P_CONNECTIVITY_MUX_LANES];
  // Arrivals already encountered by the current source trace.
  uint64_t visited;
  // Expected switch outputs (low 32 bits) and muxed DMA engines (high 32).
  uint64_t remaining;
} loom_aie2p_native_connectivity_tile_t;

struct loom_aie2p_native_connectivity_t {
  // Immutable selected array geometry and port facts.
  const loom_xdna_array_family_t* family;
  // Column-major physical network view and per-query scratch.
  loom_aie2p_native_connectivity_tile_t* tiles;
  // Number of physical tiles in that view.
  iree_host_size_t tile_count;
  // Physical switch outputs indexed by tile kind minus one and master ordinal.
  loom_aie2p_native_connection_endpoint_t outputs[3][32];
  // First ordinal of each architectural port in the same domains.
  uint8_t ordinals[3][2][10];
  // Bounded worklist: each switch input and framing state enters once.
  loom_aie2p_native_connection_arrival_t* arrivals;
  // Number of populated worklist entries for this source.
  iree_host_size_t arrival_count;
  // First connection failure in this source's traversal.
  loom_aie2p_native_connectivity_result_t result;
};

static loom_aie2p_native_connectivity_tile_t* loom_aie2p_connectivity_tile(
    loom_aie2p_native_connectivity_t* connectivity,
    loom_xdna_tile_coordinate_t coordinate) {
  return &connectivity->tiles[loom_xdna_array_physical_tile_index(
      connectivity->family, coordinate)];
}

iree_status_t loom_aie2p_native_connectivity_allocate(
    const loom_xdna_array_family_t* family,
    const loom_aie2p_native_switch_t* switches,
    const loom_aie2p_array_route_plan_t* routes, iree_host_size_t route_count,
    iree_arena_allocator_t* arena,
    loom_aie2p_native_connectivity_t** out_connectivity) {
  loom_aie2p_native_connectivity_t* connectivity;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, sizeof(*connectivity), (void**)&connectivity));
  *connectivity = (loom_aie2p_native_connectivity_t){
      .family = family,
      .tile_count = loom_xdna_array_physical_tile_count(family)};
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, connectivity->tile_count, sizeof(*connectivity->tiles),
      (void**)&connectivity->tiles));
  memset(connectivity->tiles, 0,
         connectivity->tile_count * sizeof(*connectivity->tiles));
  iree_host_size_t arrival_capacity = 0;
  if (!iree_host_size_checked_mul(connectivity->tile_count,
                                  LOOM_AIE2P_CONNECTIVITY_ARRIVALS_PER_TILE,
                                  &arrival_capacity)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "connectivity arrival capacity overflow");
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, arrival_capacity, sizeof(*connectivity->arrivals),
      (void**)&connectivity->arrivals));
  for (uint16_t column = 0; column < family->column_count; ++column) {
    for (uint16_t row = 0; row < family->row_count; ++row) {
      const loom_xdna_tile_coordinate_t coordinate = {column, row};
      loom_aie2p_connectivity_tile(connectivity, coordinate)->facts =
          loom_xdna_array_tile_facts(family, coordinate);
    }
  }
  for (const loom_aie2p_native_switch_t* state = switches; state;
       state = state->next) {
    loom_aie2p_connectivity_tile(connectivity, state->coordinate)->state =
        state;
  }
  for (uint16_t i = 0; i < family->stream_port_count; ++i) {
    const loom_xdna_stream_port_range_t* range = &family->stream_ports[i];
    connectivity
        ->ordinals[range->tile_kind - 1][range->direction - 1][range->port] =
        range->ordinal;
    if (range->direction != LOOM_XDNA_STREAM_DIRECTION_MASTER) {
      continue;
    }
    for (uint8_t channel = 0; channel < range->count; ++channel) {
      connectivity->outputs[range->tile_kind - 1][range->ordinal + channel] =
          (loom_aie2p_native_connection_endpoint_t){.port = range->port,
                                                    .channel = channel};
    }
  }
  // These selected mux edges are the configuration emitter's input. Stream
  // edges are deliberately ignored: their realized banks are the oracle here.
  for (iree_host_size_t i = 0; i < route_count; ++i) {
    const loom_aie2p_array_route_plan_t* edge = &routes[i];
    if (edge->switch_kind != LOOM_AIE2P_ARRAY_SWITCH_KIND_SHIM_MUX) {
      continue;
    }
    loom_aie2p_native_connectivity_tile_t* tile =
        loom_aie2p_connectivity_tile(connectivity, edge->coordinate);
    if (edge->source_port == LOOM_XDNA_STREAM_PORT_DMA) {
      tile->ingress[edge->source_channel] |= 1u << edge->destination_channel;
    } else {
      tile->egress[edge->source_channel] |= 1u << edge->destination_channel;
    }
  }
  *out_connectivity = connectivity;
  return iree_ok_status();
}

static void loom_aie2p_connectivity_fail(
    loom_aie2p_native_connectivity_t* connectivity,
    loom_aie2p_native_connectivity_failure_t failure,
    loom_aie2p_native_connection_endpoint_t endpoint) {
  if (connectivity->result.failure == LOOM_AIE2P_NATIVE_CONNECTIVITY_NONE) {
    connectivity->result =
        (loom_aie2p_native_connectivity_result_t){failure, endpoint};
  }
}

static void loom_aie2p_connectivity_enqueue(
    loom_aie2p_native_connectivity_t* connectivity,
    loom_aie2p_native_connection_endpoint_t endpoint, bool framed) {
  loom_aie2p_native_connectivity_tile_t* tile =
      loom_aie2p_connectivity_tile(connectivity, endpoint.coordinate);
  const uint8_t ordinal =
      connectivity
          ->ordinals[tile->facts->kind - 1]
                    [LOOM_XDNA_STREAM_DIRECTION_SLAVE - 1][endpoint.port] +
      endpoint.channel;
  const uint64_t bit = UINT64_C(1) << (ordinal + (framed ? 32 : 0));
  if (tile->visited & bit) {
    loom_aie2p_connectivity_fail(
        connectivity, LOOM_AIE2P_NATIVE_CONNECTIVITY_REPEATED_ARRIVAL,
        endpoint);
    return;
  }
  tile->visited |= bit;
  connectivity->arrivals[connectivity->arrival_count++] =
      (loom_aie2p_native_connection_arrival_t){endpoint, framed};
}

// A direct receiver occupies one switch output. A muxed receiver sits
// downstream of the switch and has its own terminal identity.
static uint64_t loom_aie2p_connectivity_output_bit(
    const loom_aie2p_native_connectivity_t* connectivity,
    const loom_xdna_tile_facts_t* facts,
    loom_aie2p_native_connection_endpoint_t endpoint) {
  const uint8_t base =
      endpoint.port == LOOM_XDNA_STREAM_PORT_DMA &&
              facts->dma.stream_port == LOOM_XDNA_STREAM_PORT_SOUTH
          ? 32
          : connectivity
                ->ordinals[facts->kind - 1][LOOM_XDNA_STREAM_DIRECTION_MASTER -
                                            1][endpoint.port];
  return UINT64_C(1) << (base + endpoint.channel);
}

// Intent names an engine. Completed switch banks independently name lanes.
static uint64_t loom_aie2p_connectivity_expected_bit(
    const loom_aie2p_native_connectivity_t* connectivity,
    const loom_xdna_tile_facts_t* facts,
    loom_aie2p_native_connection_endpoint_t endpoint) {
  if (endpoint.port == LOOM_XDNA_STREAM_PORT_DMA &&
      facts->dma.stream_port == LOOM_XDNA_STREAM_PORT_DMA) {
    endpoint.channel = facts->dma.channels[1][endpoint.channel].stream_channel;
  }
  return loom_aie2p_connectivity_output_bit(connectivity, facts, endpoint);
}

static void loom_aie2p_connectivity_deliver(
    loom_aie2p_native_connectivity_t* connectivity,
    loom_aie2p_native_connection_endpoint_t endpoint, bool framed,
    bool retain_header) {
  loom_aie2p_native_connectivity_tile_t* tile =
      loom_aie2p_connectivity_tile(connectivity, endpoint.coordinate);
  const uint64_t bit =
      loom_aie2p_connectivity_output_bit(connectivity, tile->facts, endpoint);
  if (!(tile->remaining & bit)) {
    loom_aie2p_connectivity_fail(
        connectivity, LOOM_AIE2P_NATIVE_CONNECTIVITY_UNEXPECTED_DESTINATION,
        endpoint);
  } else if (framed != retain_header) {
    loom_aie2p_connectivity_fail(
        connectivity, LOOM_AIE2P_NATIVE_CONNECTIVITY_HEADER, endpoint);
  }
  tile->remaining &= ~bit;
}

static void loom_aie2p_connectivity_follow(
    loom_aie2p_native_connectivity_t* connectivity,
    loom_aie2p_native_connection_endpoint_t endpoint, bool framed,
    bool retain_header) {
  loom_aie2p_native_connectivity_tile_t* tile =
      loom_aie2p_connectivity_tile(connectivity, endpoint.coordinate);
  if (tile->facts->kind == LOOM_XDNA_TILE_KIND_SHIM_NOC &&
      endpoint.port == LOOM_XDNA_STREAM_PORT_SOUTH) {
    uint8_t engines = tile->egress[endpoint.channel];
    if (!engines) {
      // Configuration completion can terminate at an external shim port.
      loom_aie2p_connectivity_deliver(connectivity, endpoint, framed,
                                      retain_header);
    }
    while (engines) {
      endpoint.port = LOOM_XDNA_STREAM_PORT_DMA;
      endpoint.channel = (uint8_t)iree_math_count_trailing_zeros_u32(engines);
      engines &= engines - 1;
      loom_aie2p_connectivity_deliver(connectivity, endpoint, framed,
                                      retain_header);
    }
    return;
  }
  switch (endpoint.port) {
    case LOOM_XDNA_STREAM_PORT_NORTH:
      ++endpoint.coordinate.row;
      endpoint.port = LOOM_XDNA_STREAM_PORT_SOUTH;
      break;
    case LOOM_XDNA_STREAM_PORT_SOUTH:
      --endpoint.coordinate.row;
      endpoint.port = LOOM_XDNA_STREAM_PORT_NORTH;
      break;
    case LOOM_XDNA_STREAM_PORT_EAST:
      ++endpoint.coordinate.column;
      endpoint.port = LOOM_XDNA_STREAM_PORT_WEST;
      break;
    case LOOM_XDNA_STREAM_PORT_WEST:
      --endpoint.coordinate.column;
      endpoint.port = LOOM_XDNA_STREAM_PORT_EAST;
      break;
    case LOOM_XDNA_STREAM_PORT_FIFO:
      break;
    default:
      loom_aie2p_connectivity_deliver(connectivity, endpoint, framed,
                                      retain_header);
      return;
  }
  if (endpoint.coordinate.column >= connectivity->family->column_count ||
      endpoint.coordinate.row >= connectivity->family->row_count) {
    loom_aie2p_connectivity_fail(
        connectivity, LOOM_AIE2P_NATIVE_CONNECTIVITY_ARRAY_BOUNDARY, endpoint);
    return;
  }
  loom_aie2p_connectivity_enqueue(connectivity, endpoint, framed);
}

static void loom_aie2p_connectivity_visit(
    loom_aie2p_native_connectivity_t* connectivity,
    loom_aie2p_native_connection_arrival_t arrival, uint8_t packet,
    bool retain_header) {
  loom_aie2p_native_connectivity_tile_t* tile =
      loom_aie2p_connectivity_tile(connectivity, arrival.endpoint.coordinate);
  const uint8_t slave =
      connectivity
          ->ordinals[tile->facts->kind - 1][LOOM_XDNA_STREAM_DIRECTION_SLAVE -
                                            1][arrival.endpoint.port] +
      arrival.endpoint.channel;
  const uint32_t slave_word =
      tile->state ? tile->state->banks[LOOM_AIE2P_NATIVE_SWITCH_BANK_SLAVES]
                        .words[slave]
                  : 0;
  if (!(slave_word & (UINT32_C(1) << 31))) {
    loom_aie2p_connectivity_fail(connectivity,
                                 LOOM_AIE2P_NATIVE_CONNECTIVITY_DEAD_END,
                                 arrival.endpoint);
    return;
  }
  const bool packet_mode = (slave_word & (UINT32_C(1) << 30)) != 0;
  uint8_t arbiter = UINT8_MAX;
  uint8_t selection = 0;
  if (packet_mode) {
    if (!arrival.framed) {
      loom_aie2p_connectivity_fail(connectivity,
                                   LOOM_AIE2P_NATIVE_CONNECTIVITY_HEADER,
                                   arrival.endpoint);
      return;
    }
    const loom_aie2p_native_register_bank_t* filters =
        &tile->state->banks[LOOM_AIE2P_NATIVE_SWITCH_BANK_FILTERS];
    const uint32_t slot_count =
        filters->word_count /
        tile->state->banks[LOOM_AIE2P_NATIVE_SWITCH_BANK_SLAVES].word_count;
    for (uint32_t slot = 0; slot < slot_count; ++slot) {
      const uint32_t word = filters->words[slave * slot_count + slot];
      if ((word & (1u << 8)) &&
          (((word >> 24) ^ packet) & ((word >> 16) & 31)) == 0) {
        arbiter = word & 7;
        selection = (word >> 4) & 3;
        break;
      }
    }
  }
  const loom_aie2p_native_register_bank_t* masters =
      &tile->state->banks[LOOM_AIE2P_NATIVE_SWITCH_BANK_MASTERS];
  uint32_t output_count = 0;
  for (uint32_t master = 0; master < masters->word_count; ++master) {
    const uint32_t word = masters->words[master];
    if (!(word & (UINT32_C(1) << 31)) ||
        ((word & (UINT32_C(1) << 30)) != 0) != packet_mode) {
      continue;
    }
    if (packet_mode
            ? ((word & 7) != arbiter || !(word & (1u << (selection + 3))))
            : (word & 127) != slave) {
      continue;
    }
    ++output_count;
    loom_aie2p_native_connection_endpoint_t endpoint =
        connectivity->outputs[tile->facts->kind - 1][master];
    endpoint.coordinate = arrival.endpoint.coordinate;
    loom_aie2p_connectivity_follow(
        connectivity, endpoint,
        arrival.framed && !(packet_mode && (word & (1u << 7))), retain_header);
  }
  if (!output_count) {
    loom_aie2p_connectivity_fail(connectivity,
                                 LOOM_AIE2P_NATIVE_CONNECTIVITY_DEAD_END,
                                 arrival.endpoint);
  }
}

loom_aie2p_native_connectivity_result_t loom_aie2p_native_connectivity_check(
    loom_aie2p_native_connectivity_t* connectivity,
    loom_aie2p_native_connection_endpoint_t source, uint8_t packet,
    const loom_aie2p_native_connection_endpoint_t* destinations,
    iree_host_size_t destination_count, bool retain_header) {
  connectivity->arrival_count = 0;
  connectivity->result = (loom_aie2p_native_connectivity_result_t){0};
  for (iree_host_size_t i = 0; i < connectivity->tile_count; ++i) {
    connectivity->tiles[i].visited = 0;
    connectivity->tiles[i].remaining = 0;
  }
  for (iree_host_size_t i = 0; i < destination_count; ++i) {
    const loom_aie2p_native_connection_endpoint_t endpoint = destinations[i];
    loom_aie2p_native_connectivity_tile_t* receiver =
        loom_aie2p_connectivity_tile(connectivity, endpoint.coordinate);
    receiver->remaining |= loom_aie2p_connectivity_expected_bit(
        connectivity, receiver->facts, endpoint);
  }
  const loom_aie2p_native_connectivity_tile_t* tile =
      loom_aie2p_connectivity_tile(connectivity, source.coordinate);
  if (tile->facts->dma.stream_port == LOOM_XDNA_STREAM_PORT_SOUTH &&
      source.port == LOOM_XDNA_STREAM_PORT_DMA) {
    uint8_t lanes = tile->ingress[source.channel];
    if (!lanes) {
      loom_aie2p_connectivity_fail(
          connectivity, LOOM_AIE2P_NATIVE_CONNECTIVITY_DEAD_END, source);
    }
    while (lanes) {
      source.port = LOOM_XDNA_STREAM_PORT_SOUTH;
      source.channel = (uint8_t)iree_math_count_trailing_zeros_u32(lanes);
      lanes &= lanes - 1;
      loom_aie2p_connectivity_enqueue(connectivity, source,
                                      packet != UINT8_MAX);
    }
  } else {
    if (source.port == LOOM_XDNA_STREAM_PORT_DMA) {
      source.channel =
          tile->facts->dma.channels[0][source.channel].stream_channel;
    }
    loom_aie2p_connectivity_enqueue(connectivity, source, packet != UINT8_MAX);
  }
  for (iree_host_size_t i = 0;
       i < connectivity->arrival_count &&
       connectivity->result.failure == LOOM_AIE2P_NATIVE_CONNECTIVITY_NONE;
       ++i) {
    loom_aie2p_connectivity_visit(connectivity, connectivity->arrivals[i],
                                  packet, retain_header);
  }
  for (iree_host_size_t i = 0;
       i < destination_count &&
       connectivity->result.failure == LOOM_AIE2P_NATIVE_CONNECTIVITY_NONE;
       ++i) {
    const loom_aie2p_native_connection_endpoint_t endpoint = destinations[i];
    const loom_aie2p_native_connectivity_tile_t* receiver =
        loom_aie2p_connectivity_tile(connectivity, endpoint.coordinate);
    if (receiver->remaining & loom_aie2p_connectivity_expected_bit(
                                  connectivity, receiver->facts, endpoint)) {
      loom_aie2p_connectivity_fail(
          connectivity, LOOM_AIE2P_NATIVE_CONNECTIVITY_MISSING_DESTINATION,
          endpoint);
    }
  }
  return connectivity->result;
}

static const char* loom_aie2p_connectivity_port_name(
    loom_xdna_stream_port_t port) {
  static const char* const names[] = {
      "invalid", "core", "dma",   "tile-control", "fifo",
      "south",   "west", "north", "east",         "trace"};
  return names[port];
}

static void loom_aie2p_connectivity_verify_delivery(
    loom_aie2p_native_connectivity_t* connectivity,
    loom_aie2p_native_connection_endpoint_t source, uint8_t packet,
    const loom_aie2p_native_connection_endpoint_t* destinations,
    iree_host_size_t destination_count, bool retain_header) {
  const loom_aie2p_native_connectivity_result_t result =
      loom_aie2p_native_connectivity_check(connectivity, source, packet,
                                           destinations, destination_count,
                                           retain_header);
  if (result.failure != LOOM_AIE2P_NATIVE_CONNECTIVITY_NONE) {
    static const char* const failures[] = {"none",
                                           "dead end",
                                           "repeated arrival",
                                           "unexpected destination",
                                           "missing destination",
                                           "incorrect header framing",
                                           "array boundary"};
    iree_status_abort(iree_make_status(
        IREE_STATUS_INTERNAL,
        "AIE2P connection invariant: source (%u,%u) %s[%u], packet %u: "
        "%s at (%u,%u) %s[%u]",
        source.coordinate.column, source.coordinate.row,
        loom_aie2p_connectivity_port_name(source.port), source.channel, packet,
        failures[result.failure], result.endpoint.coordinate.column,
        result.endpoint.coordinate.row,
        loom_aie2p_connectivity_port_name(result.endpoint.port),
        result.endpoint.channel));
  }
}

iree_status_t loom_aie2p_native_connections_verify(
    const loom_aie2p_array_route_builder_t* routing,
    const loom_aie2p_native_switch_t* switches,
    const loom_aie2p_native_connections_t* connections,
    iree_arena_allocator_t* arena) {
  const iree_arena_checkpoint_t checkpoint = iree_arena_checkpoint_save(arena);
  loom_aie2p_native_connectivity_t* connectivity = NULL;
  iree_status_t status = loom_aie2p_native_connectivity_allocate(
      routing->family, switches, routing->routes, routing->route_count, arena,
      &connectivity);
  if (iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < connections->group_count; ++i) {
      const loom_aie2p_native_connection_t* group = &connections->groups[i];
      loom_aie2p_connectivity_verify_delivery(
          connectivity, group->source, group->packet,
          &connections->destinations[group->destination_offset],
          group->destination_count, group->retain_header);
    }
  }
  iree_arena_checkpoint_restore(&checkpoint);
  return status;
}
