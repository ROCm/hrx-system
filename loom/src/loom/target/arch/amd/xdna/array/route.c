// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/array/route.h"

#include "iree/base/internal/math.h"

typedef enum loom_xdna_array_route_direction_e {
  LOOM_XDNA_ARRAY_ROUTE_NORTH = 0,
  LOOM_XDNA_ARRAY_ROUTE_SOUTH = 1,
  LOOM_XDNA_ARRAY_ROUTE_WEST = 2,
  LOOM_XDNA_ARRAY_ROUTE_EAST = 3,
  LOOM_XDNA_ARRAY_ROUTE_DIRECTION_COUNT = 4,
} loom_xdna_array_route_direction_t;

typedef struct loom_xdna_array_route_domain_t {
  // Owned lane masks in north/south/west/east order, indexed by tile.
  uint32_t* links;
} loom_xdna_array_route_domain_t;

// One physical arrival in a canonical source's prefix tree. Separate sources
// own distinct lanes except within an explicitly admitted packet domain.
// Each source retains its complete filter path through shared lanes.
typedef struct loom_xdna_array_route_node_t {
  // Tile reached by this prefix.
  loom_xdna_tile_coordinate_t coordinate;
  // Switch slave port carrying this source's stream.
  loom_xdna_stream_port_t incoming_port;
  // Channel ordinal within incoming_port.
  uint8_t incoming_channel;
  // Builder-local sharing domain, or zero for an exclusive link. Other
  // classes cannot follow a shared prefix.
  iree_host_size_t sharing;
  // Retained next-hop node per direction, or IREE_HOST_SIZE_MAX before use.
  iree_host_size_t children[LOOM_XDNA_ARRAY_ROUTE_DIRECTION_COUNT];
} loom_xdna_array_route_node_t;

// One uncommitted hop after the source's already reserved multicast prefix.
typedef struct loom_xdna_array_route_step_t {
  // Tile reached by crossing this hop's physical link.
  loom_xdna_tile_coordinate_t destination;
  // Source tile's incoming slave range.
  const loom_xdna_stream_port_range_t* input;
  // Source tile's outgoing master range.
  const loom_xdna_stream_port_range_t* output;
  // Destination tile's incoming slave range.
  const loom_xdna_stream_port_range_t* next_input;
  // Occupied channels on the directed physical link.
  uint32_t* occupied;
  // Borrowable lanes owned by this packet domain, or NULL without sharing.
  uint32_t* sharing_lanes;
  // Admitted link channels that can reach the requested final destination.
  uint32_t feasible;
  // Lanes that continue a merged path to its terminal. These follow the
  // borrowed carrier through its receiver, then use this domain's controls.
  uint32_t shared;
  // Prefix-tree child selected by the hop.
  loom_xdna_array_route_direction_t direction;
} loom_xdna_array_route_step_t;

iree_status_t loom_xdna_array_route_builder_initialize(
    const loom_xdna_array_family_t* family, iree_host_size_t route_capacity,
    iree_arena_allocator_t* arena,
    loom_xdna_array_route_builder_t* out_builder) {
  if (family == NULL || family->column_count == 0 || family->row_count == 0 ||
      arena == NULL || out_builder == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "array route builder requires an admitted family");
  }
  *out_builder =
      (loom_xdna_array_route_builder_t){.arena = arena, .family = family};
  if (route_capacity == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, route_capacity,
                                                 sizeof(*out_builder->routes),
                                                 (void**)&out_builder->routes));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, route_capacity, sizeof(*out_builder->prefixes.nodes),
      (void**)&out_builder->prefixes.nodes));

  const iree_host_size_t tile_count =
      loom_xdna_array_physical_tile_count(family);
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, tile_count, sizeof(*out_builder->tile_route_counts),
      (void**)&out_builder->tile_route_counts));
  memset(out_builder->tile_route_counts, 0,
         tile_count * sizeof(*out_builder->tile_route_counts));
  uint32_t* occupied_channels = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, tile_count * LOOM_XDNA_ARRAY_ROUTE_DIRECTION_COUNT,
      sizeof(*occupied_channels), (void**)&occupied_channels));
  memset(occupied_channels, 0,
         tile_count * LOOM_XDNA_ARRAY_ROUTE_DIRECTION_COUNT *
             sizeof(*occupied_channels));
  out_builder->link_channels.northbound = occupied_channels;
  out_builder->link_channels.southbound = occupied_channels + tile_count;
  out_builder->link_channels.westbound = occupied_channels + tile_count * 2u;
  out_builder->link_channels.eastbound = occupied_channels + tile_count * 3u;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, family->column_count + 2 * family->row_count - 3,
      sizeof(*out_builder->steps), (void**)&out_builder->steps));
  return iree_ok_status();
}

void loom_xdna_array_route_builder_reset(
    loom_xdna_array_route_builder_t* builder) {
  if (builder->route_count) {
    const iree_host_size_t count =
        loom_xdna_array_physical_tile_count(builder->family);
    memset(builder->tile_route_counts, 0,
           count * sizeof(*builder->tile_route_counts));
    memset(builder->link_channels.northbound, 0,
           count * LOOM_XDNA_ARRAY_ROUTE_DIRECTION_COUNT * sizeof(uint32_t));
  }
  builder->route_count = 0;
  builder->prefixes.node_count = 0;
  builder->domain_count = 0;
}

static iree_status_t loom_xdna_array_route_domain_create(
    loom_xdna_array_route_builder_t* builder, iree_host_size_t* out_domain) {
  IREE_RETURN_IF_ERROR(iree_arena_grow_array(
      builder->arena, builder->domain_count, builder->domain_count + 1,
      sizeof(*builder->domains), &builder->domain_capacity,
      (void**)&builder->domains));
  const iree_host_size_t count =
      loom_xdna_array_physical_tile_count(builder->family) *
      LOOM_XDNA_ARRAY_ROUTE_DIRECTION_COUNT;
  uint32_t* links = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      builder->arena, count, sizeof(*links), (void**)&links));
  memset(links, 0, count * sizeof(*links));
  builder->domains[builder->domain_count].links = links;
  *out_domain = ++builder->domain_count;
  return iree_ok_status();
}

iree_status_t loom_xdna_array_route_builder_clone(
    const loom_xdna_array_route_builder_t* source,
    iree_host_size_t route_capacity, iree_arena_allocator_t* arena,
    loom_xdna_array_route_builder_t* out_builder) {
  IREE_ASSERT(route_capacity >= source->route_count &&
              route_capacity >= source->prefixes.node_count);
  IREE_RETURN_IF_ERROR(loom_xdna_array_route_builder_initialize(
      source->family, route_capacity, arena, out_builder));
  out_builder->route_count = source->route_count;
  out_builder->prefixes.node_count = source->prefixes.node_count;
  if (source->route_count) {
    memcpy(out_builder->routes, source->routes,
           source->route_count * sizeof(*source->routes));
    memcpy(out_builder->prefixes.nodes, source->prefixes.nodes,
           source->prefixes.node_count * sizeof(*source->prefixes.nodes));
    const iree_host_size_t tile_count =
        loom_xdna_array_physical_tile_count(source->family);
    memcpy(out_builder->tile_route_counts, source->tile_route_counts,
           tile_count * sizeof(*source->tile_route_counts));
    memcpy(
        out_builder->link_channels.northbound, source->link_channels.northbound,
        tile_count * LOOM_XDNA_ARRAY_ROUTE_DIRECTION_COUNT * sizeof(uint32_t));
  }
  out_builder->domain_count = source->domain_count;
  out_builder->domain_capacity = source->domain_count;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, source->domain_count, sizeof(*out_builder->domains),
      (void**)&out_builder->domains));
  const iree_host_size_t link_count =
      loom_xdna_array_physical_tile_count(source->family) *
      LOOM_XDNA_ARRAY_ROUTE_DIRECTION_COUNT;
  for (iree_host_size_t i = 0; i < source->domain_count; ++i) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, link_count, sizeof(uint32_t),
                                  (void**)&out_builder->domains[i].links));
    memcpy(out_builder->domains[i].links, source->domains[i].links,
           link_count * sizeof(uint32_t));
  }
  return iree_ok_status();
}

static iree_host_size_t loom_xdna_array_create_route_node(
    loom_xdna_array_route_builder_t* builder,
    loom_xdna_tile_coordinate_t coordinate,
    loom_xdna_stream_port_t incoming_port, uint8_t incoming_channel) {
  const iree_host_size_t node_index = builder->prefixes.node_count++;
  builder->prefixes.nodes[node_index] = (loom_xdna_array_route_node_t){
      .coordinate = coordinate,
      .incoming_port = incoming_port,
      .incoming_channel = incoming_channel,
      .children = {IREE_HOST_SIZE_MAX, IREE_HOST_SIZE_MAX, IREE_HOST_SIZE_MAX,
                   IREE_HOST_SIZE_MAX},
  };
  return node_index;
}

static const loom_xdna_stream_port_range_t* loom_xdna_array_port_range(
    const loom_xdna_array_route_builder_t* builder,
    loom_xdna_tile_coordinate_t coordinate,
    loom_xdna_stream_direction_t direction, loom_xdna_stream_port_t port) {
  const loom_xdna_tile_facts_t* facts =
      loom_xdna_array_tile_facts(builder->family, coordinate);
  return loom_xdna_array_stream_port_range(builder->family, facts->kind,
                                           direction, port);
}

static void loom_xdna_array_append_route(
    loom_xdna_array_route_builder_t* builder, uint32_t channel_index,
    loom_xdna_tile_coordinate_t coordinate,
    loom_xdna_array_switch_kind_t switch_kind,
    loom_xdna_stream_port_t source_port, uint8_t source_channel,
    loom_xdna_stream_port_t destination_port, uint8_t destination_channel) {
  builder->routes[builder->route_count++] = (loom_xdna_array_route_plan_t){
      .channel_index = channel_index,
      .coordinate = coordinate,
      .switch_kind = switch_kind,
      .source_port = source_port,
      .source_channel = source_channel,
      .destination_port = destination_port,
      .destination_channel = destination_channel,
      .dma_destination =
          switch_kind == LOOM_XDNA_ARRAY_SWITCH_KIND_STREAM_SWITCH &&
          destination_port == LOOM_XDNA_STREAM_PORT_DMA,
  };
  ++builder->tile_route_counts[loom_xdna_array_physical_tile_index(
      builder->family, coordinate)];
}

// Project a physical sender without reserving a prefix or programming its mux.
typedef struct loom_xdna_array_sender_t {
  // First tile on the route.
  loom_xdna_tile_coordinate_t coordinate;
  // Input port on this tile's stream switch.
  loom_xdna_stream_port_t port;
  // Switch lane carrying the payload.
  uint8_t channel;
  // DMA channel driving a shim mux, or UINT8_MAX for a direct switch input.
  uint8_t mux_channel;
} loom_xdna_array_sender_t;

static bool loom_xdna_array_route_port_admitted(
    const loom_xdna_array_family_t* family,
    loom_xdna_tile_coordinate_t coordinate,
    loom_xdna_stream_direction_t direction, loom_xdna_stream_port_t port,
    uint8_t channel) {
  const loom_xdna_tile_facts_t* tile =
      loom_xdna_array_tile_facts(family, coordinate);
  const loom_xdna_stream_port_range_t* range =
      loom_xdna_array_stream_port_range_lookup(family, tile->kind, direction,
                                               port);
  return range != NULL && channel < range->count;
}

static bool loom_xdna_array_route_sender(
    const loom_xdna_array_route_builder_t* builder,
    loom_xdna_tile_coordinate_t coordinate, loom_xdna_stream_port_t port,
    uint8_t channel, loom_xdna_array_sender_t* out_sender) {
  if (builder == NULL || builder->family == NULL ||
      !loom_xdna_array_coordinate_admitted(builder->family, coordinate)) {
    return false;
  }
  const loom_xdna_tile_facts_t* tile =
      loom_xdna_array_tile_facts(builder->family, coordinate);
  uint8_t mux_channel = UINT8_MAX;
  if (port == LOOM_XDNA_STREAM_PORT_DMA) {
    const loom_xdna_dma_facts_t* dma = &tile->dma;
    if (channel >= dma->channel_counts[0]) {
      return false;
    }
    if (dma->stream_port == LOOM_XDNA_STREAM_PORT_SOUTH) {
      mux_channel = channel;
    }
    port = dma->stream_port;
    channel = dma->channels[0][channel].stream_channel;
  }
  if (!loom_xdna_array_route_port_admitted(builder->family, coordinate,
                                           LOOM_XDNA_STREAM_DIRECTION_SLAVE,
                                           port, channel)) {
    return false;
  }
  *out_sender =
      (loom_xdna_array_sender_t){coordinate, port, channel, mux_channel};
  return true;
}

static iree_host_size_t loom_xdna_array_vertical_link_index(
    const loom_xdna_array_route_builder_t* builder, uint16_t column,
    uint16_t lower_row) {
  return (iree_host_size_t)lower_row * builder->family->column_count + column;
}

static iree_host_size_t loom_xdna_array_horizontal_link_index(
    const loom_xdna_array_route_builder_t* builder, uint16_t lower_column,
    uint16_t row) {
  return (iree_host_size_t)row * builder->family->column_count + lower_column;
}

static loom_xdna_array_route_direction_t loom_xdna_array_route_direction(
    loom_xdna_tile_coordinate_t source, loom_xdna_tile_coordinate_t destination,
    uint16_t horizontal_row) {
  uint16_t next_row = destination.row;
  if (source.column != destination.column) {
    if (source.row == horizontal_row) {
      return source.column > destination.column ? LOOM_XDNA_ARRAY_ROUTE_WEST
                                                : LOOM_XDNA_ARRAY_ROUTE_EAST;
    }
    next_row = horizontal_row;
  }
  return source.row < next_row ? LOOM_XDNA_ARRAY_ROUTE_NORTH
                               : LOOM_XDNA_ARRAY_ROUTE_SOUTH;
}

static loom_xdna_array_route_step_t loom_xdna_array_route_step(
    loom_xdna_array_route_builder_t* builder,
    loom_xdna_tile_coordinate_t source, loom_xdna_stream_port_t incoming_port,
    loom_xdna_array_route_direction_t direction, uint32_t* sharing_links) {
  static const loom_xdna_stream_port_t outputs[] = {
      LOOM_XDNA_STREAM_PORT_NORTH, LOOM_XDNA_STREAM_PORT_SOUTH,
      LOOM_XDNA_STREAM_PORT_WEST, LOOM_XDNA_STREAM_PORT_EAST};
  static const loom_xdna_stream_port_t inputs[] = {
      LOOM_XDNA_STREAM_PORT_SOUTH, LOOM_XDNA_STREAM_PORT_NORTH,
      LOOM_XDNA_STREAM_PORT_EAST, LOOM_XDNA_STREAM_PORT_WEST};
  loom_xdna_tile_coordinate_t destination = source;
  uint32_t* occupied;
  iree_host_size_t index;
  if (direction <= LOOM_XDNA_ARRAY_ROUTE_SOUTH) {
    const bool north = direction == LOOM_XDNA_ARRAY_ROUTE_NORTH;
    destination.row += north ? 1 : -1;
    index = loom_xdna_array_vertical_link_index(
        builder, source.column, iree_min(source.row, destination.row));
    occupied = north ? &builder->link_channels.northbound[index]
                     : &builder->link_channels.southbound[index];
  } else {
    const bool west = direction == LOOM_XDNA_ARRAY_ROUTE_WEST;
    destination.column += west ? -1 : 1;
    index = loom_xdna_array_horizontal_link_index(
        builder, iree_min(source.column, destination.column), source.row);
    occupied = west ? &builder->link_channels.westbound[index]
                    : &builder->link_channels.eastbound[index];
  }
  const loom_xdna_stream_port_range_t* output = loom_xdna_array_port_range(
      builder, source, LOOM_XDNA_STREAM_DIRECTION_MASTER, outputs[direction]);
  const loom_xdna_stream_port_range_t* next_input = loom_xdna_array_port_range(
      builder, destination, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
      inputs[direction]);
  const iree_host_size_t tile_count =
      loom_xdna_array_physical_tile_count(builder->family);
  const uint32_t shared =
      sharing_links ? sharing_links[direction * tile_count + index] : 0;
  return (loom_xdna_array_route_step_t){
      .destination = destination,
      .input = loom_xdna_array_port_range(
          builder, source, LOOM_XDNA_STREAM_DIRECTION_SLAVE, incoming_port),
      .output = output,
      .next_input = next_input,
      .occupied = occupied,
      .sharing_lanes =
          sharing_links ? &sharing_links[direction * tile_count + index] : NULL,
      .feasible =
          (UINT32_MAX >> (32 - iree_min(output->count, next_input->count))) &
          (~*occupied | shared),
      .shared = shared,
      .direction = direction,
  };
}

static uint32_t loom_xdna_array_route_inputs(
    const loom_xdna_array_route_builder_t* builder,
    const loom_xdna_stream_port_range_t* input,
    const loom_xdna_stream_port_range_t* output, uint32_t destinations) {
  uint32_t sources = 0;
  for (uint8_t i = 0; i < input->count; ++i) {
    if (loom_xdna_array_stream_destination_channels(builder->family, input, i,
                                                    output) &
        destinations) {
      sources |= UINT32_C(1) << i;
    }
  }
  return sources;
}

// Packet filters on a reserved prefix are tentative until its suffix fits.
// Physical links and prefix-tree nodes have not been allocated at this point.
static void loom_xdna_array_discard_route_prefix(
    loom_xdna_array_route_builder_t* builder, iree_host_size_t first_route) {
  while (builder->route_count != first_route) {
    const loom_xdna_tile_coordinate_t tile =
        builder->routes[--builder->route_count].coordinate;
    --builder->tile_route_counts[loom_xdna_array_physical_tile_index(
        builder->family, tile)];
  }
}

static bool loom_xdna_array_plan_route(
    loom_xdna_array_route_builder_t* builder, uint32_t channel_index,
    loom_xdna_array_route_tree_t* tree, loom_xdna_array_sender_t sender,
    loom_xdna_tile_coordinate_t destination,
    loom_xdna_stream_port_t destination_port, uint8_t destination_channel,
    uint16_t horizontal_row, bool packet,
    loom_xdna_array_route_sharing_t* sharing,
    loom_xdna_array_route_multicast_t* multicast) {
  const iree_host_size_t first_route = builder->route_count;
  const iree_host_size_t sharing_owner = sharing     ? sharing->domain
                                         : multicast ? multicast->domain
                                                     : 0;
  uint32_t* sharing_links =
      sharing_owner ? builder->domains[sharing_owner - 1].links : NULL;
  const bool command_carrier =
      sharing &&
      sharing->carrier == LOOM_XDNA_ARRAY_ROUTE_CARRIER_HARDWARE_COMMAND;
  iree_host_size_t shared_step_count = IREE_HOST_SIZE_MAX;
  // Existing multicast prefixes retain their physical arrival and lane. Only
  // the unreserved suffix participates in lane selection.
  loom_xdna_array_route_node_t* prefix =
      tree->root_index ? &builder->prefixes.nodes[tree->root_index - 1] : NULL;
  // A different sender would silently wire a branch to the wrong input.
  IREE_ASSERT(!prefix ||
              (prefix->coordinate.column == sender.coordinate.column &&
               prefix->coordinate.row == sender.coordinate.row &&
               prefix->incoming_port == sender.port &&
               prefix->incoming_channel == sender.channel));
  while (prefix && (prefix->coordinate.column != destination.column ||
                    prefix->coordinate.row != destination.row)) {
    const loom_xdna_array_route_node_t* node = prefix;
    const loom_xdna_array_route_direction_t direction =
        loom_xdna_array_route_direction(node->coordinate, destination,
                                        horizontal_row);
    if (node->children[direction] == IREE_HOST_SIZE_MAX) {
      break;
    }
    loom_xdna_array_route_node_t* child =
        &builder->prefixes.nodes[node->children[direction]];
    if (child->sharing && child->sharing != sharing_owner) {
      loom_xdna_array_discard_route_prefix(builder, first_route);
      return false;
    }
    // Once the reserved prefix passes the convergence tile, its new suffix
    // may extend the carrier onto free lanes.
    if (sharing && node->coordinate.column == sharing->destination.column &&
        node->coordinate.row == sharing->destination.row) {
      shared_step_count = 0;
    }
    if (packet) {
      // Packet classes share the physical source tree to preserve stream
      // order. Every class retains its complete path so its filters also
      // admit that class on links already allocated for another branch.
      static const loom_xdna_stream_port_t outputs[] = {
          LOOM_XDNA_STREAM_PORT_NORTH, LOOM_XDNA_STREAM_PORT_SOUTH,
          LOOM_XDNA_STREAM_PORT_WEST, LOOM_XDNA_STREAM_PORT_EAST};
      loom_xdna_array_append_route(builder, channel_index, node->coordinate,
                                   LOOM_XDNA_ARRAY_SWITCH_KIND_STREAM_SWITCH,
                                   node->incoming_port, node->incoming_channel,
                                   outputs[direction], child->incoming_channel);
    }
    prefix = child;
  }
  loom_xdna_tile_coordinate_t coordinate =
      prefix ? prefix->coordinate : sender.coordinate;
  loom_xdna_stream_port_t incoming_port =
      prefix ? prefix->incoming_port : sender.port;
  const uint8_t start_channel =
      prefix ? prefix->incoming_channel : sender.channel;
  iree_host_size_t step_count = 0;
  while (coordinate.column != destination.column ||
         coordinate.row != destination.row) {
    if (sharing && coordinate.column == sharing->destination.column &&
        coordinate.row == sharing->destination.row) {
      shared_step_count = step_count;
    }
    const loom_xdna_array_route_direction_t direction =
        loom_xdna_array_route_direction(coordinate, destination,
                                        horizontal_row);
    loom_xdna_array_route_step_t* step = &builder->steps[step_count++];
    *step = loom_xdna_array_route_step(builder, coordinate, incoming_port,
                                       direction, sharing_links);
    coordinate = step->destination;
    incoming_port = step->next_input->port;
  }
  const loom_xdna_stream_port_range_t* input = loom_xdna_array_port_range(
      builder, destination, LOOM_XDNA_STREAM_DIRECTION_SLAVE, incoming_port);
  const loom_xdna_stream_port_range_t* output = loom_xdna_array_port_range(
      builder, destination, LOOM_XDNA_STREAM_DIRECTION_MASTER,
      destination_port);
  uint32_t feasible = loom_xdna_array_route_inputs(
      builder, input, output, UINT32_C(1) << destination_channel);
  uint32_t shared_feasible = feasible;
  if (sharing) {
    for (iree_host_size_t i = step_count; i > 0; --i) {
      loom_xdna_array_route_step_t* step = &builder->steps[i - 1];
      if (i > shared_step_count) {
        // Past the payload receiver, free lanes and this domain's control
        // continuations participate in reachability. Other traffic is excluded.
        step->shared = step->feasible;
      }
      step->shared &= shared_feasible;
      shared_feasible = loom_xdna_array_route_inputs(
          builder, step->input, step->output, step->shared);
      step->feasible &= ~*step->occupied | step->shared;
    }
  }
  // Propagate reachability before reserving any link. Memory-tile north/south
  // passthrough, for example, couples the lanes on both sides of that tile.
  for (iree_host_size_t i = step_count; i > 0; --i) {
    loom_xdna_array_route_step_t* step = &builder->steps[i - 1];
    step->feasible &= feasible;
    feasible = loom_xdna_array_route_inputs(builder, step->input, step->output,
                                            step->feasible);
  }
  if (!(feasible & (UINT32_C(1) << start_channel))) {
    loom_xdna_array_discard_route_prefix(builder, first_route);
    return false;
  }
  bool joined = sharing && prefix && prefix->sharing && shared_step_count != 0;
  if (joined && !(shared_feasible & (UINT32_C(1) << start_channel))) {
    loom_xdna_array_discard_route_prefix(builder, first_route);
    return false;
  }
  if (!prefix) {
    if (sender.mux_channel != UINT8_MAX) {
      loom_xdna_array_append_route(
          builder, channel_index, sender.coordinate,
          LOOM_XDNA_ARRAY_SWITCH_KIND_SHIM_MUX, LOOM_XDNA_STREAM_PORT_DMA,
          sender.mux_channel, LOOM_XDNA_STREAM_PORT_NORTH, sender.channel);
    }
    const iree_host_size_t root = loom_xdna_array_create_route_node(
        builder, sender.coordinate, sender.port, sender.channel);
    tree->root_index = root + 1;
    prefix = &builder->prefixes.nodes[root];
  }
  for (iree_host_size_t i = 0; i < step_count; ++i) {
    if (i == shared_step_count) {
      joined = false;
    }
    loom_xdna_array_route_node_t* node = prefix;
    const loom_xdna_array_route_step_t* step = &builder->steps[i];
    const uint32_t channels =
        (joined ? step->shared : step->feasible) &
        loom_xdna_array_stream_destination_channels(
            builder->family, step->input, node->incoming_channel, step->output);
    const uint32_t free_channels = channels & ~*step->occupied;
    const uint32_t shared_channels = channels & step->shared;
    // Control-only carriers and serialized multicast converge before scarce
    // downstream switches. Granted payloads retain free-lane bandwidth.
    const bool converge = multicast || command_carrier;
    const uint32_t preferred = converge && shared_channels ? shared_channels
                               : free_channels             ? free_channels
                                                           : channels;
    const uint8_t channel = iree_math_count_trailing_zeros_u32(preferred);
    const bool borrowed = (*step->occupied & (UINT32_C(1) << channel)) != 0;
    *step->occupied |= UINT32_C(1) << channel;
    if (command_carrier || i >= shared_step_count ||
        (multicast && step->direction != LOOM_XDNA_ARRAY_ROUTE_NORTH)) {
      // Record only domain-owned lanes. Multicast source prefixes stay private;
      // granted control can extend its domain beyond the payload receiver.
      // Complete commands also own new upstream links: a later source must
      // be able to join an earlier source's extension of the same carrier.
      *step->sharing_lanes |= UINT32_C(1) << channel;
    }
    loom_xdna_array_append_route(builder, channel_index, node->coordinate,
                                 LOOM_XDNA_ARRAY_SWITCH_KIND_STREAM_SWITCH,
                                 node->incoming_port, node->incoming_channel,
                                 step->output->port, channel);
    node->children[step->direction] = loom_xdna_array_create_route_node(
        builder, step->destination, step->next_input->port, channel);
    prefix = &builder->prefixes.nodes[node->children[step->direction]];
    if (borrowed ||
        (multicast && step->direction != LOOM_XDNA_ARRAY_ROUTE_NORTH)) {
      prefix->sharing = sharing_owner;
      if (sharing) {
        sharing->used |= i < shared_step_count;
        joined = true;
      }
    }
  }
  loom_xdna_array_append_route(builder, channel_index, prefix->coordinate,
                               LOOM_XDNA_ARRAY_SWITCH_KIND_STREAM_SWITCH,
                               prefix->incoming_port, prefix->incoming_channel,
                               destination_port, destination_channel);
  return true;
}

bool loom_xdna_array_route_stream(loom_xdna_array_route_builder_t* builder,
                                  uint32_t channel_index,
                                  loom_xdna_array_route_tree_t* tree,
                                  loom_xdna_tile_coordinate_t source,
                                  loom_xdna_stream_port_t source_port,
                                  uint8_t source_channel,
                                  loom_xdna_tile_coordinate_t destination,
                                  loom_xdna_stream_port_t destination_port,
                                  uint8_t destination_channel, bool packet) {
  if (builder == NULL || builder->family == NULL || tree == NULL ||
      !loom_xdna_array_coordinate_admitted(builder->family, source) ||
      !loom_xdna_array_coordinate_admitted(builder->family, destination)) {
    return false;
  }
  loom_xdna_array_sender_t sender;
  if (!loom_xdna_array_route_sender(builder, source, source_port,
                                    source_channel, &sender)) {
    return false;
  }
  const loom_xdna_tile_kind_t source_kind =
      loom_xdna_array_tile_facts(builder->family, source)->kind;
  const loom_xdna_tile_facts_t* sink =
      loom_xdna_array_tile_facts(builder->family, destination);
  const loom_xdna_tile_kind_t destination_kind = sink->kind;
  const bool shim_dma = destination_kind == LOOM_XDNA_TILE_KIND_SHIM_NOC &&
                        destination_port == LOOM_XDNA_STREAM_PORT_DMA;
  // External writes prefer the shim row, preserving compute-row lanes for
  // payloads and controls that terminate within the array.
  // SRAM switches have only north/south links. Cross-column traffic turns on
  // the receiving core's row, or on the first compute row for SRAM-to-SRAM
  // copies. These are switch hops, not additional DMA or core execution.
  uint16_t horizontal_row = shim_dma ? destination.row : source.row;
  if (source.column != destination.column &&
      source_kind == LOOM_XDNA_TILE_KIND_MEMORY) {
    horizontal_row = destination_kind == LOOM_XDNA_TILE_KIND_MEMORY
                         ? loom_xdna_array_tile_kind_facts(
                               builder->family, LOOM_XDNA_TILE_KIND_COMPUTE)
                               ->first_row
                         : destination.row;
  }
  // Shims with direct DMA ports can feed more concurrent inputs than a
  // horizontal link can carry. Branch their circuits on the receiver's row,
  // reusing the vertical prefix just as a control broadcast does. Muxed
  // DMA payloads keep their horizontal prefix on the shim row.
  const bool direct_branch = sender.port == LOOM_XDNA_STREAM_PORT_DMA &&
                             destination_port == LOOM_XDNA_STREAM_PORT_DMA &&
                             tree->root_index != 0 && !packet;
  if (source.column != destination.column &&
      source_kind == LOOM_XDNA_TILE_KIND_SHIM_NOC &&
      (direct_branch || source_port == LOOM_XDNA_STREAM_PORT_TILE_CONTROL ||
       (source_port == LOOM_XDNA_STREAM_PORT_DMA &&
        destination_port == LOOM_XDNA_STREAM_PORT_TILE_CONTROL && !packet)) &&
      destination_kind == LOOM_XDNA_TILE_KIND_COMPUTE) {
    horizontal_row = destination.row;
  }
  // Core packet fanout likewise shares a vertical prefix at its sender. A
  // horizontal-first broadcast would consume a tensor-transfer lane in every
  // receiving column instead of turning onto each core's row.
  if (packet && source_port == LOOM_XDNA_STREAM_PORT_CORE &&
      destination_port == LOOM_XDNA_STREAM_PORT_CORE) {
    horizontal_row = destination.row;
  }
  const uint8_t receiver = destination_channel;
  if (destination_port == LOOM_XDNA_STREAM_PORT_DMA) {
    const loom_xdna_dma_facts_t* dma = &sink->dma;
    if (receiver >= dma->channel_counts[1]) {
      return false;
    }
    destination_port = dma->stream_port;
    destination_channel = dma->channels[1][receiver].stream_channel;
  }
  if (!loom_xdna_array_route_port_admitted(
          builder->family, destination, LOOM_XDNA_STREAM_DIRECTION_MASTER,
          destination_port, destination_channel)) {
    return false;
  }
  if (!loom_xdna_array_plan_route(
          builder, channel_index, tree, sender, destination, destination_port,
          destination_channel, horizontal_row, packet, NULL, NULL)) {
    // The other orthogonal turn order may avoid a saturated row or column.
    // Both choices have the same hop count; the failed admission above leaves
    // physical reservations unchanged and discards tentative packet filters.
    const uint16_t alternate_row =
        horizontal_row == source.row ? destination.row : source.row;
    if (source_kind != LOOM_XDNA_TILE_KIND_COMPUTE ||
        (!shim_dma && destination_kind != LOOM_XDNA_TILE_KIND_COMPUTE) ||
        source.column == destination.column ||
        horizontal_row == alternate_row ||
        !loom_xdna_array_plan_route(
            builder, channel_index, tree, sender, destination, destination_port,
            destination_channel, alternate_row, packet, NULL, NULL)) {
      return false;
    }
  }
  if (shim_dma && destination_port == LOOM_XDNA_STREAM_PORT_SOUTH) {
    builder->routes[builder->route_count - 1].dma_destination = true;
    loom_xdna_array_append_route(
        builder, channel_index, destination,
        LOOM_XDNA_ARRAY_SWITCH_KIND_SHIM_MUX, LOOM_XDNA_STREAM_PORT_NORTH,
        destination_channel, LOOM_XDNA_STREAM_PORT_DMA, receiver);
  }
  return true;
}

iree_status_t loom_xdna_array_route_multicast_initialize(
    loom_xdna_array_route_builder_t* builder,
    loom_xdna_array_route_multicast_t* out_multicast) {
  if (builder == NULL || builder->family == NULL || out_multicast == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid XDNA multicast domain request");
  }
  return loom_xdna_array_route_domain_create(builder, &out_multicast->domain);
}

bool loom_xdna_array_route_multicast(
    loom_xdna_array_route_builder_t* builder, uint32_t channel_index,
    loom_xdna_array_route_tree_t* tree, loom_xdna_tile_coordinate_t source,
    uint8_t source_channel, loom_xdna_tile_coordinate_t destination,
    uint8_t destination_channel, loom_xdna_array_route_multicast_t* multicast) {
  if (builder == NULL || builder->family == NULL || tree == NULL ||
      !loom_xdna_array_coordinate_admitted(builder->family, source) ||
      !loom_xdna_array_coordinate_admitted(builder->family, destination)) {
    return false;
  }
  loom_xdna_array_sender_t sender;
  if (!loom_xdna_array_route_sender(builder, source, LOOM_XDNA_STREAM_PORT_DMA,
                                    source_channel, &sender)) {
    return false;
  }
  const loom_xdna_dma_facts_t* receiver =
      &loom_xdna_array_tile_facts(builder->family, destination)->dma;
  if (destination_channel >= receiver->channel_counts[1]) {
    return false;
  }
  const uint8_t receiver_channel =
      receiver->channels[1][destination_channel].stream_channel;
  if (!loom_xdna_array_route_port_admitted(
          builder->family, destination, LOOM_XDNA_STREAM_DIRECTION_MASTER,
          receiver->stream_port, receiver_channel)) {
    return false;
  }
  const loom_xdna_tile_facts_t* compute = loom_xdna_array_tile_kind_facts(
      builder->family, LOOM_XDNA_TILE_KIND_COMPUTE);
  return loom_xdna_array_plan_route(
      builder, channel_index, tree, sender, destination, receiver->stream_port,
      receiver_channel, compute->first_row + compute->row_count - 1, true, NULL,
      multicast);
}

iree_status_t loom_xdna_array_route_sharing_initialize(
    loom_xdna_array_route_builder_t* builder, iree_host_size_t first,
    iree_host_size_t count, loom_xdna_tile_coordinate_t destination,
    loom_xdna_array_route_carrier_t carrier,
    loom_xdna_array_route_sharing_t* out_sharing) {
  if (builder == NULL || builder->family == NULL || out_sharing == NULL ||
      !loom_xdna_array_coordinate_admitted(builder->family, destination)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid XDNA route sharing destination");
  }
  if (first > builder->route_count || count > builder->route_count - first) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "XDNA route sharing interval [%" PRIhsz ", %" PRIhsz
                            ") exceeds %" PRIhsz " routes",
                            first, first + count, builder->route_count);
  }
  if (carrier != LOOM_XDNA_ARRAY_ROUTE_CARRIER_GRANTED_PAYLOAD &&
      carrier != LOOM_XDNA_ARRAY_ROUTE_CARRIER_HARDWARE_COMMAND) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unknown XDNA route sharing carrier");
  }
  *out_sharing = (loom_xdna_array_route_sharing_t){.carrier = carrier,
                                                   .destination = destination};
  IREE_RETURN_IF_ERROR(
      loom_xdna_array_route_domain_create(builder, &out_sharing->domain));
  uint32_t* links = builder->domains[out_sharing->domain - 1].links;
  const iree_host_size_t tile_count =
      loom_xdna_array_physical_tile_count(builder->family);
  for (iree_host_size_t i = first; i < first + count; ++i) {
    const loom_xdna_array_route_plan_t* edge = &builder->routes[i];
    loom_xdna_array_route_direction_t direction;
    iree_host_size_t index;
    switch (edge->destination_port) {
      case LOOM_XDNA_STREAM_PORT_NORTH:
        direction = LOOM_XDNA_ARRAY_ROUTE_NORTH;
        index = loom_xdna_array_vertical_link_index(
            builder, edge->coordinate.column, edge->coordinate.row);
        break;
      case LOOM_XDNA_STREAM_PORT_SOUTH:
        direction = LOOM_XDNA_ARRAY_ROUTE_SOUTH;
        index = loom_xdna_array_vertical_link_index(
            builder, edge->coordinate.column, edge->coordinate.row - 1);
        break;
      case LOOM_XDNA_STREAM_PORT_WEST:
        direction = LOOM_XDNA_ARRAY_ROUTE_WEST;
        index = loom_xdna_array_horizontal_link_index(
            builder, edge->coordinate.column - 1, edge->coordinate.row);
        break;
      case LOOM_XDNA_STREAM_PORT_EAST:
        direction = LOOM_XDNA_ARRAY_ROUTE_EAST;
        index = loom_xdna_array_horizontal_link_index(
            builder, edge->coordinate.column, edge->coordinate.row);
        break;
      default:
        continue;
    }
    links[direction * tile_count + index] |= UINT32_C(1)
                                             << edge->destination_channel;
  }
  return iree_ok_status();
}

bool loom_xdna_array_route_control(loom_xdna_array_route_builder_t* builder,
                                   uint32_t channel_index,
                                   loom_xdna_array_route_tree_t* tree,
                                   loom_xdna_tile_coordinate_t source,
                                   loom_xdna_stream_port_t source_port,
                                   uint8_t source_channel,
                                   loom_xdna_tile_coordinate_t destination,
                                   loom_xdna_array_route_sharing_t* sharing) {
  if (builder == NULL || builder->family == NULL || tree == NULL ||
      !loom_xdna_array_coordinate_admitted(builder->family, source) ||
      !loom_xdna_array_coordinate_admitted(builder->family, destination)) {
    return false;
  }
  loom_xdna_array_sender_t sender;
  if (!loom_xdna_array_route_sender(builder, source, source_port,
                                    source_channel, &sender)) {
    return false;
  }
  if (!loom_xdna_array_route_port_admitted(
          builder->family, destination, LOOM_XDNA_STREAM_DIRECTION_MASTER,
          LOOM_XDNA_STREAM_PORT_TILE_CONTROL, 0)) {
    return false;
  }
  const loom_xdna_tile_kind_t source_kind =
      loom_xdna_array_tile_facts(builder->family, source)->kind;
  uint16_t horizontal_row = source.row;
  if (source.column != destination.column &&
      source_kind == LOOM_XDNA_TILE_KIND_MEMORY) {
    horizontal_row =
        loom_xdna_array_tile_facts(builder->family, destination)->kind ==
                LOOM_XDNA_TILE_KIND_MEMORY
            ? loom_xdna_array_tile_kind_facts(builder->family,
                                              LOOM_XDNA_TILE_KIND_COMPUTE)
                  ->first_row
            : destination.row;
  }
  return loom_xdna_array_plan_route(builder, channel_index, tree, sender,
                                    destination,
                                    LOOM_XDNA_STREAM_PORT_TILE_CONTROL, 0,
                                    horizontal_row, true, sharing, NULL);
}

bool loom_xdna_array_route_dma(loom_xdna_array_route_builder_t* builder,
                               uint32_t channel_index,
                               loom_xdna_array_route_tree_t* tree,
                               loom_xdna_tile_coordinate_t sender_coordinate,
                               uint8_t sender_dma_channel,
                               loom_xdna_tile_coordinate_t receiver_coordinate,
                               uint8_t receiver_dma_channel, bool packet) {
  return loom_xdna_array_route_stream(
      builder, channel_index, tree, sender_coordinate,
      LOOM_XDNA_STREAM_PORT_DMA, sender_dma_channel, receiver_coordinate,
      LOOM_XDNA_STREAM_PORT_DMA, receiver_dma_channel, packet);
}
