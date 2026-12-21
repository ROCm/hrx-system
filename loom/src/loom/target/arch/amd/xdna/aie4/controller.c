// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/controller.h"

#include "loom/error/parameter.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amd/xdna/aie4/array_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/controller_dma.h"
#include "loom/target/arch/amd/xdna/aie4/controller_list.h"
#include "loom/target/arch/amd/xdna/aie4/controller_page.h"
#include "loom/target/arch/amd/xdna/aie4/layout.h"
#include "loom/target/arch/amd/xdna/aie4/shim.h"
#include "loom/target/arch/amd/xdna/array/abi_layout.h"
#include "loom/target/arch/amd/xdna/array/route.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"

enum {
  AIE4_ACCUMULATOR_CONTROL = 0xa1060,
  AIE4_CASCADE_FROM_WEST = 1u,
  AIE4_CASCADE_TO_EAST = 2u,
  AIE4_CORE_CONTROL = 0xa3000,
  AIE4_CORE_STATUS = 0xa3004,
  AIE4_CORE_ENABLE = 1u,
  AIE4_CORE_RESET = 2u,
  AIE4_CORE_DONE = 1u << 20,
  AIE4_REMOTE_BARRIER_BYTES = 8,
};

static_assert(LOOM_XDNA_ARRAY_MAX_BINDING_SLOT_COUNT <= UINT16_MAX,
              "binding ordinals must fit in a transfer");

typedef struct loom_aie4_switch_t {
  // Data outputs of this switch, indexed by dense destination ordinal.
  const loom_aie4_switch_port_t* masters;
  // Array aperture address of this tile.
  uint32_t base;
  // Page stream owning this switch's configuration registers.
  uint32_t controller;
  // Sources already put into circuit mode by this entry.
  uint32_t enabled;
  // Programmable masters with unknown selections on first use.
  uint32_t inherited;
  // Masters left connected by this entry, including idle circuits.
  uint32_t connected;
  // Physical slave selected by each connected master.
  uint8_t selectors[32];
  // Masters needed by the group being established.
  uint32_t requested;
  // Slaves that will carry traffic in that group.
  uint32_t flowing;
} loom_aie4_switch_t;

typedef struct loom_aie4_array_builder_t {
  // Invocation-wide bindings and the controller programs being emitted.
  loom_aie4_program_t* program;
  // Allocator shared by the controller streams and the circuit planner.
  iree_arena_allocator_t* arena;
  // One primary or one primary per logical column.
  loom_aie4_controller_t controllers[LOOM_AIE4_COLUMN_LIMIT];
  // Controller V1 participants, or zero for single-controller execution.
  uint32_t participants;
  // Remote barrier resource ordinal, alternating between zero and one.
  uint32_t barrier;
  // Opening declaration of independent column sequences, or NULL.
  const loom_op_t* column_begin;
  // Circuit planner reused after each group of transfers drains.
  loom_xdna_array_route_builder_t routes;
  // Reused for the issuing column's temporary selector-to-SRAM circuit.
  loom_xdna_array_route_builder_t writer_routes;
  // Scratch plans for one group's selected shim engines, reused at joins.
  loom_aie4_list_t* lists;
  // Switches with connected masters, indexed by physical tile.
  uint64_t connected_switches;
  // Shim, memory and compute switch state across successive drained groups.
  loom_aie4_switch_t
      switches[LOOM_AIE4_COLUMN_LIMIT * (2 + LOOM_AIE4_COMPUTE_ROWS)];
  // Instruction image still resident on each physical core.
  const loom_aie4_worker_image_t* installed[LOOM_AIE4_COLUMN_LIMIT]
                                           [LOOM_AIE4_COMPUTE_ROWS];
  // Exclusive upper bound on binding indices in the selected ABI.
  uint32_t binding_limit;
  // Capacity of the dense binding table, including inferred slots.
  iree_host_size_t binding_capacity;
} loom_aie4_array_builder_t;

static uint32_t loom_aie4_controller_index(const loom_aie4_array_builder_t* job,
                                           uint32_t column) {
  return job->participants ? column : 0;
}

// Even an otherwise idle controller participates. Alternate resources so a
// controller leaving one barrier cannot reenter it before its peers leave.
static iree_status_t loom_aie4_synchronize(loom_aie4_array_builder_t* job) {
  if (!job->participants) {
    return iree_ok_status();
  }
  const uint32_t resource = 1 + job->barrier;
  for (uint32_t i = 0; i < job->program->controller_count; ++i) {
    loom_aie4_page_builder_t* page = &job->controllers[i].page;
    IREE_RETURN_IF_ERROR(loom_aie4_reserve(page, AIE4_REMOTE_BARRIER_BYTES, 0));
    loom_aie4_word(page, AIE4_REMOTE_BARRIER | (resource << 16));
    loom_aie4_word(page, job->participants);
  }
  job->barrier ^= 1;
  return iree_ok_status();
}

// Each direction has up to 3 columns of 18 channels. The route builder
// owns link reservations, and an endpoint is busy only after the route fits.
static bool loom_aie4_connect(loom_aie4_array_builder_t* job,
                              uint64_t occupied[2],
                              uint8_t (*slots)[LOOM_AIE4_SHIM_POOLS],
                              uint8_t count, loom_xdna_array_route_tree_t* tree,
                              loom_aie4_endpoint_t endpoints[2]) {
  const loom_xdna_array_family_t* family = job->routes.family;
  const loom_xdna_tile_facts_t* src = endpoints[0].facts;
  const loom_xdna_tile_facts_t* dst = endpoints[1].facts;
  const iree_host_size_t send_base = loom_xdna_array_dma_channel_index(
      family, endpoints[0].tile, LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM, 0);
  const iree_host_size_t receive_base = loom_xdna_array_dma_channel_index(
      family, endpoints[1].tile, LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY, 0);
  // A nonempty tree extends the existing sender's route. Its engine and
  // descriptor stay reserved, including a memory engine with a private pool.
  const bool extend = tree->root_index != 0;
  const uint8_t first =
      extend ? (uint8_t)(endpoints[0].ordinal - send_base) : 0;
  const uint8_t end = extend ? first + 1 : src->dma.channel_counts[0];
  for (uint8_t i = first; i < end; ++i) {
    const uint64_t sender = UINT64_C(1) << (send_base + i);
    if (!extend && (sender & occupied[0])) {
      continue;
    }
    for (uint8_t j = 0; j < dst->dma.channel_counts[1]; ++j) {
      const uint64_t receiver = UINT64_C(1) << (receive_base + j);
      if (receiver & occupied[1]) {
        continue;
      }
      // Two shim senders and one receiver share each pool. Route only
      // through engines with room for the entire chain.
      uint8_t* available = NULL;
      const bool input = src->kind == LOOM_XDNA_TILE_KIND_SHIM_NOC;
      if (slots && input && !extend) {
        available = &slots[endpoints[0].tile.column][i / 2];
      } else if (slots && dst->kind == LOOM_XDNA_TILE_KIND_SHIM_NOC) {
        available = &slots[endpoints[1].tile.column][j];
      }
      if (available && *available + count > LOOM_AIE4_SHIM_POOL_SLOTS) {
        continue;
      }
      if (!loom_xdna_array_route_dma(&job->routes, 0, tree, endpoints[0].tile,
                                     i, endpoints[1].tile, j, false)) {
        continue;
      }
      occupied[0] |= sender;
      occupied[1] |= receiver;
      endpoints[0].ordinal = (uint8_t)(send_base + i);
      endpoints[1].ordinal = (uint8_t)(receive_base + j);
      endpoints[0].engine = loom_aie4_dma_engine(
          src->kind, LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM, i);
      endpoints[1].engine = loom_aie4_dma_engine(
          dst->kind, LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY, j);
      // Number senders before receivers on shims and cores, where channels
      // share a pool. A memory tile channel can link BDs in its own pool.
      if (!extend) {
        endpoints[0].slot = src->kind == LOOM_XDNA_TILE_KIND_MEMORY ? 0 : i;
      }
      endpoints[1].slot = dst->kind == LOOM_XDNA_TILE_KIND_MEMORY
                              ? 0
                              : dst->dma.channel_counts[0] + j;
      if (available) {
        endpoints[!input].slot = *available;
        *available += count;
      }
      return true;
    }
  }
  return false;
}

static iree_status_t loom_aie4_disable_masters(loom_aie4_array_builder_t* job,
                                               loom_aie4_switch_t* ports,
                                               uint32_t mask) {
  loom_aie4_page_builder_t* page = &job->controllers[ports->controller].page;
  IREE_RETURN_IF_ERROR(
      loom_aie4_reserve(page, 12 * iree_math_count_ones_u32(mask), 0));
  ports->connected &= ~mask;
  for (; mask; mask &= mask - 1) {
    const uint32_t dst = iree_math_count_trailing_zeros_u32(mask);
    loom_aie4_write(page, ports->base + ports->masters[dst].offset, 0);
  }
  return iree_ok_status();
}

// Between drained groups the controller is the sole writer of switch
// configuration. Each flowing slave must reach exactly the requested masters:
// even one extra, idle receiver can backpressure the whole multicast.
static iree_status_t loom_aie4_establish_routes(
    loom_aie4_array_builder_t* job,
    const loom_xdna_array_route_builder_t* routes, bool* out_crosses_columns) {
  *out_crosses_columns = false;
  const loom_xdna_array_family_t* family = job->routes.family;
  const uint32_t edges = (uint32_t)routes->route_count;
  uint64_t traversed = 0;
  for (uint32_t i = 0; i < edges; ++i) {
    const loom_xdna_array_route_plan_t* edge = &routes->routes[i];
    const loom_xdna_tile_kind_t kind =
        loom_xdna_array_tile_facts(family, edge->coordinate)->kind;
    const iree_host_size_t tile =
        loom_xdna_array_physical_tile_index(family, edge->coordinate);
    loom_aie4_switch_t* ports = &job->switches[tile];
    *out_crosses_columns |=
        edge->destination_port == LOOM_XDNA_STREAM_PORT_EAST ||
        edge->destination_port == LOOM_XDNA_STREAM_PORT_WEST;
    traversed |= UINT64_C(1) << tile;
    if (!ports->masters) {
      ports->controller =
          loom_aie4_controller_index(job, edge->coordinate.column);
      ports->masters = loom_aie4_switch_masters(kind, &ports->inherited);
      ports->base = loom_xdna_array_tile_address(family, edge->coordinate, 0);
    }
    const loom_xdna_stream_port_range_t* destinations =
        loom_xdna_array_stream_port_range(family, kind,
                                          LOOM_XDNA_STREAM_DIRECTION_MASTER,
                                          edge->destination_port);
    const uint32_t dst = destinations->ordinal + edge->destination_channel;
    const loom_aie4_switch_port_t src = loom_aie4_switch_port(
        loom_xdna_array_stream_port_range(
            family, kind, LOOM_XDNA_STREAM_DIRECTION_SLAVE, edge->source_port),
        edge->source_channel);
    const uint32_t master_bit = 1u << dst;
    const uint32_t source_bit = 1u << src.selector;
    ports->requested |= master_bit;
    ports->flowing |= source_bit;
    if ((ports->connected & master_bit) &&
        ports->selectors[dst] == src.selector) {
      continue;
    }
    loom_aie4_page_builder_t* page = &job->controllers[ports->controller].page;
    IREE_RETURN_IF_ERROR(loom_aie4_reserve(page, 24, 0));
    loom_aie4_write(page, ports->base + ports->masters[dst].offset,
                    0x80000000u | src.selector);
    ports->connected |= master_bit;
    ports->selectors[dst] = src.selector;
    if (!(ports->enabled & source_bit)) {
      loom_aie4_write(page, ports->base + src.offset, 0x80000000u);
      ports->enabled |= source_bit;
    }
  }
  job->connected_switches |= traversed;
  for (; traversed; traversed &= traversed - 1) {
    loom_aie4_switch_t* ports =
        &job->switches[iree_math_count_trailing_zeros_u64(traversed)];
    // On first use overwrite every inherited data selection. Later, an
    // unused master can stay connected as long as its source is silent.
    uint32_t unwanted = ports->inherited & ~ports->requested;
    for (uint32_t idle = ports->connected & ~ports->requested; idle;
         idle &= idle - 1) {
      const uint32_t dst = iree_math_count_trailing_zeros_u32(idle);
      if (ports->flowing & (1u << ports->selectors[dst])) {
        unwanted |= 1u << dst;
      }
    }
    if (unwanted) {
      IREE_RETURN_IF_ERROR(loom_aie4_disable_masters(job, ports, unwanted));
    }
    ports->inherited = ports->requested = ports->flowing = 0;
  }
  return iree_ok_status();
}

// Leave no connected data masters at return or on entry to standalone cores.
static iree_status_t loom_aie4_close_circuits(loom_aie4_array_builder_t* job) {
  for (uint64_t mask = job->connected_switches; mask; mask &= mask - 1) {
    loom_aie4_switch_t* ports =
        &job->switches[iree_math_count_trailing_zeros_u64(mask)];
    IREE_RETURN_IF_ERROR(
        loom_aie4_disable_masters(job, ports, ports->connected));
  }
  job->connected_switches = 0;
  return iree_ok_status();
}

static iree_status_t loom_aie4_reject(const loom_target_emit_request_t* request,
                                      const loom_op_t* op,
                                      iree_string_view_t requirement) {
  const loom_diagnostic_param_t params[] = {loom_param_string(requirement)};
  const loom_diagnostic_emission_t error = {
      .op = op,
      .error = LOOM_ERR_XDNA_051,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params)};
  return iree_diagnostic_emit(request->diagnostic_emitter, &error);
}

static loom_aie4_endpoint_t loom_aie4_endpoint(
    const loom_xdna_array_family_t* family, loom_xdna_tile_coordinate_t tile,
    uint32_t offset) {
  return (loom_aie4_endpoint_t){
      .tile = tile,
      .facts = loom_xdna_array_tile_facts(family, tile),
      .base = loom_xdna_array_tile_address(family, tile, 0),
      .offset = offset};
}

static iree_status_t loom_aie4_require_binding(loom_aie4_array_builder_t* job,
                                               uint32_t binding,
                                               uint64_t byte_length,
                                               uint32_t access) {
  loom_aie4_program_t* program = job->program;
  // An omitted ABI layout infers the minimal dense binding table. Holes
  // have kind NONE and consume no address during invocation.
  if (binding >= program->binding_count) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        job->arena, program->binding_count, binding + 1,
        sizeof(*program->bindings), &job->binding_capacity,
        (void**)&program->bindings));
    memset(&program->bindings[program->binding_count], 0,
           (binding + 1 - program->binding_count) * sizeof(*program->bindings));
    program->binding_count = binding + 1;
  }
  iree_xdna_elf_binding_record_t* argument = &program->bindings[binding];
  argument->kind = IREE_XDNA_ELF_BINDING_KIND_BUFFER;
  argument->address_space = IREE_XDNA_ELF_BINDING_ADDRESS_SPACE_GLOBAL;
  argument->usage = IREE_XDNA_ELF_BINDING_USAGE_DEVICE_VISIBLE;
  // A binding used only for its address still needs a device mapping.
  // Once DMA uses the binding, the transfers alone define its permissions.
  if (!argument->minimum_byte_length) {
    argument->access = access ? access : IREE_XDNA_ELF_BINDING_ACCESS_READ;
  } else {
    argument->access |= access;
  }
  argument->minimum_byte_length =
      iree_max(argument->minimum_byte_length, byte_length);
  argument->minimum_alignment = 4;
  argument->maximum_byte_offset = UINT64_MAX;
  return iree_ok_status();
}

static iree_status_t loom_aie4_bind_transfer(
    loom_aie4_array_builder_t* job, bool ingress, uint32_t binding,
    uint64_t external, loom_xdna_tile_coordinate_t coordinate, uint32_t local,
    loom_aie4_transfer_t* transfer) {
  const loom_xdna_array_family_t* family = job->routes.family;
  IREE_RETURN_IF_ERROR(loom_aie4_require_binding(
      job, binding, external + transfer->origin.shim.span,
      ingress ? IREE_XDNA_ELF_BINDING_ACCESS_READ
              : IREE_XDNA_ELF_BINDING_ACCESS_WRITE));
  const loom_xdna_tile_coordinate_t shim = {coordinate.column, 0};
  transfer->endpoints[!ingress] = loom_aie4_endpoint(family, shim, 0);
  transfer->endpoints[ingress] = loom_aie4_endpoint(family, coordinate, local);
  transfer->origin.binding = (uint16_t)binding;
  transfer->origin.offset = external;
  return iree_ok_status();
}

static iree_status_t loom_aie4_prepare_transfer(
    const loom_target_emit_request_t* request, loom_aie4_array_builder_t* job,
    const loom_op_t* op, loom_aie4_transfer_t* transfer, bool* out_valid) {
  const loom_xdna_array_family_t* family = job->routes.family;
  const bool ingress =
      loom_low_op_descriptor(op) == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD;
  const loom_named_attr_slice_t attributes = loom_low_op_attrs(op);
#define FIELD(name) \
  ((uint64_t)loom_aie4_array_array_dma_load_##name(attributes).i64)
  const uint32_t binding = (uint32_t)FIELD(binding);
  const uint64_t external = FIELD(binding_offset);
  const uint32_t column = (uint32_t)FIELD(column);
  const uint32_t row = (uint32_t)FIELD(row);
  const uint32_t local = (uint32_t)FIELD(tile_offset);
  const uint32_t length = (uint32_t)FIELD(length);
#undef FIELD
  if (binding >= job->binding_limit || column >= family->column_count || !row ||
      row >= family->row_count || ((external | local | length) & 3)) {
    return loom_aie4_reject(request, op,
                            IREE_SV("an admitted SRAM coordinate, declared "
                                    "binding and word-aligned DMA span"));
  }
  const loom_xdna_tile_coordinate_t coordinate = {(uint16_t)column,
                                                  (uint16_t)row};
  const loom_xdna_tile_facts_t* tile =
      loom_xdna_array_tile_facts(family, coordinate);
  if ((uint64_t)local + length > tile->memory.local_capacity) {
    return loom_aie4_reject(request, op, IREE_SV("an in-bounds SRAM transfer"));
  }
  const loom_xdna_dma_facts_t* shim =
      &loom_xdna_array_tile_facts(
           family, (loom_xdna_tile_coordinate_t){coordinate.column, 0})
           ->dma;
  const iree_string_view_t reason =
      loom_aie4_plan_shim(request->module, op, shim, external, length, 1, 0, 0,
                          false, &transfer->origin.shim, NULL);
  if (!iree_string_view_is_empty(reason)) {
    return loom_aie4_reject(request, op, reason);
  }
  transfer->remaining = length;
  transfer->memory_records = 1;
  transfer->selection = NULL;
  if (!length) {
    *out_valid = true;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_aie4_bind_transfer(job, ingress, binding, external,
                                               coordinate, local, transfer));
  // A full compute tile exceeds one encoded length by a single word.
  transfer->issue_length =
      iree_min(length, tile->dma.maximum_encoded_transfer_length * 4);
  transfer->followers = 0;
  *out_valid = true;
  return iree_ok_status();
}

// External transfers outside worker execution can use several issue windows.
// Skip transfers waiting for engines so other columns can still progress.
static iree_status_t loom_aie4_transfer_window(
    const loom_target_emit_request_t* request, loom_aie4_array_builder_t* job,
    const loom_op_t* first, loom_aie4_transfer_t* window, uint32_t pending,
    bool chained, bool* out_valid) {
  while (pending) {
    uint64_t occupied[2] = {0};
    uint8_t pools[LOOM_AIE4_COLUMN_LIMIT][LOOM_AIE4_SHIM_POOLS] = {{0}};
    loom_xdna_array_route_builder_reset(&job->routes);
    loom_aie4_transfer_batch_t batches[LOOM_AIE4_COLUMN_LIMIT] = {{0}};
    uint32_t active = 0;
    for (uint32_t candidates = pending; candidates;
         candidates &= candidates - 1) {
      const uint32_t i = iree_math_count_trailing_zeros_u32(candidates);
      loom_aie4_transfer_t* transfer = &window[i];
      loom_xdna_array_route_tree_t tree = {0};
      if (!loom_aie4_connect(job, occupied, chained ? pools : NULL,
                             1 + transfer->followers, &tree,
                             transfer->endpoints)) {
        continue;
      }
      const uint32_t controller =
          loom_aie4_controller_index(job, transfer->endpoints[0].tile.column);
      active |= 1u << controller;
      loom_aie4_add_transfer(&batches[controller], i, transfer);
      if (transfer->remaining <= transfer->issue_length) {
        pending &= ~(UINT32_C(1) << i);
      }
    }
    if (!active) {
      return loom_aie4_reject(
          request, first, IREE_SV("a legal circuit between the shim and SRAM"));
    }
    bool crosses_columns = false;
    IREE_RETURN_IF_ERROR(
        loom_aie4_establish_routes(job, &job->routes, &crosses_columns));
    if (crosses_columns) {
      IREE_RETURN_IF_ERROR(loom_aie4_synchronize(job));
    }
    for (; active; active &= active - 1) {
      const uint32_t i = iree_math_count_trailing_zeros_u32(active);
      IREE_RETURN_IF_ERROR(
          loom_aie4_issue_transfers(&job->controllers[i], &batches[i], window));
    }
    // The issuing controller drains local routes before reuse. Remote
    // dependencies join at the end of the window or the enclosing region.
    if (crosses_columns || (!pending && !job->column_begin)) {
      IREE_RETURN_IF_ERROR(loom_aie4_synchronize(job));
    }
  }
  *out_valid = true;
  return iree_ok_status();
}

// A finite group declares independent copies. Consecutive pieces of
// one local range can share a single engine pair and one queue entry
// on each side. Every external address generator remains independent.
static bool loom_aie4_append_piece(loom_aie4_transfer_t* head,
                                   const loom_aie4_transfer_t* piece) {
  const uint32_t side = head->endpoints[0].tile.row == 0;
  const loom_aie4_endpoint_t* local = &head->endpoints[side];
  const loom_aie4_endpoint_t* next = &piece->endpoints[side];
  if (local->base != next->base ||
      local->offset + head->issue_length != next->offset ||
      head->followers + 1 == LOOM_AIE4_SHIM_POOL_SLOTS ||
      head->issue_length + piece->remaining >
          local->facts->dma.maximum_encoded_transfer_length * 4) {
    return false;
  }
  ++head->followers;
  head->issue_length += piece->remaining;
  return true;
}

static iree_status_t loom_aie4_run_transfers(
    const loom_target_emit_request_t* request, loom_aie4_array_builder_t* job,
    const loom_op_t** command, bool* out_valid) {
  const loom_op_t* first = *command;
  const loom_op_t* op = first;
  uint32_t count = 1;
  if (loom_low_op_descriptor(op) == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_GROUP) {
    count =
        (uint32_t)loom_aie4_array_array_dma_group_count(loom_low_op_attrs(op))
            .i64;
    if (!count) {
      return loom_aie4_reject(request, op, IREE_SV("a nonempty DMA group"));
    }
    op = op->next_op;
  }
  loom_aie4_transfer_t window[LOOM_AIE4_TRANSFER_LIMIT];
  while (count) {
    const uint32_t width = iree_min(count, LOOM_AIE4_TRANSFER_LIMIT);
    uint32_t pending = 0;
    bool chained = false;
    loom_aie4_transfer_t* head = NULL;
    for (uint32_t i = 0; i < width; ++i) {
      if (!op || !loom_low_op_isa(op) ||
          (loom_low_op_descriptor(op) !=
               AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD &&
           loom_low_op_descriptor(op) !=
               AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_STORE)) {
        return loom_aie4_reject(
            request, first,
            IREE_SV("one dma.load or dma.store per group member"));
      }
      bool valid = false;
      IREE_RETURN_IF_ERROR(
          loom_aie4_prepare_transfer(request, job, op, &window[i], &valid));
      if (!valid) {
        return iree_ok_status();
      }
      if (!window[i].remaining) {
        head = NULL;
      } else if (head && loom_aie4_append_piece(head, &window[i])) {
        chained = true;
      } else {
        pending |= UINT32_C(1) << i;
        head = &window[i];
      }
      *command = op;
      op = op->next_op;
    }
    bool valid = false;
    IREE_RETURN_IF_ERROR(loom_aie4_transfer_window(request, job, first, window,
                                                   pending, chained, &valid));
    if (!valid) {
      return iree_ok_status();
    }
    count -= width;
  }
  *out_valid = true;
  return iree_ok_status();
}

static bool loom_aie4_is_fifo(const loom_op_t* op) {
  if (!op || !loom_low_op_isa(op)) {
    return false;
  }
  switch (loom_low_op_descriptor(op)) {
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LIMIT:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_TRANSPOSE:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_INDEXED:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_REPLAY_INDEXED:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_DRAIN_INDEXED:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_SEGMENTS:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_CHAIN:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_LIST:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_REPLAY:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_PRELOAD:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_RECEIVE:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_INDEXED:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_SEGMENTS:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_CHAIN:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_LIST:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_DRAIN:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_INTERLEAVE:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_SEND:
      return true;
    default:
      return false;
  }
}

// Commands, completion tokens, and payloads are all live during the
// group. Compare local DMA byte addresses regardless of declaration order.
static bool loom_aie4_column_range_free(const loom_aie4_fifos_t* fifos,
                                        uint32_t column, uint32_t base,
                                        uint32_t begin, uint32_t end) {
  for (uint64_t mask = fifos->lists; mask; mask &= mask - 1) {
    const loom_aie4_list_t* list =
        fifos->members[iree_math_count_trailing_zeros_u64(mask)].list;
    if (list->tile.column == column && list->start * 4 < end &&
        begin <= loom_aie4_list_token_word(list) * 4) {
      return false;
    }
  }
  for (uint64_t mask =
           fifos->column_masks[0] | fifos->column_masks[1] | fifos->relays;
       mask; mask &= mask - 1) {
    const loom_aie4_fifo_t* prior =
        &fifos->members[iree_math_count_trailing_zeros_u64(mask)];
    const loom_aie4_endpoint_t* scratch =
        &prior->transfer.endpoints[!prior->ingress];
    const uint32_t start = base + scratch->offset;
    const uint32_t bytes =
        prior->transfer.memory_records * prior->transfer.remaining;
    if (scratch->tile.column == column && start < end &&
        begin < start + bytes) {
      return false;
    }
  }
  return true;
}

// A column allocation serves either one transfer before/after the group
// or a live pair of circuits sharing credits on the same memory tile.
static iree_status_t loom_aie4_bind_column(
    const loom_target_emit_request_t* request, loom_aie4_array_builder_t* job,
    const loom_op_t* op, loom_aie4_fifos_t* fifos, uint64_t records,
    uint64_t packed_records, loom_aie4_replay_t replay, bool packed,
    bool* out_valid) {
  const loom_xdna_array_family_t* family = job->routes.family;
  const loom_xdna_tile_facts_t* memory =
      loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_MEMORY);
  const loom_xdna_dma_facts_t* shim =
      &loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_SHIM_NOC)
           ->dma;
  const loom_named_attr_slice_t attributes = loom_low_op_attrs(op);
  loom_aie4_fifo_t* fifo = &fifos->members[fifos->count - 1];
  const uint32_t offset =
      fifo->list ? (loom_aie4_list_token_word(fifo->list) + 1) * 4 -
                       memory->memory.local_load_base
      : fifo->index.offset_address
          ? (uint32_t)loom_aie4_array_array_fifo_replay_indexed_via_offset(
                attributes)
                .i64
          : (uint32_t)loom_aie4_array_array_fifo_replay_via_offset(attributes)
                .i64;
  const bool ingress = fifo->ingress;
  const loom_xdna_tile_coordinate_t coordinate =
      fifo->transfer.endpoints[ingress].tile;
  const uint32_t length = fifo->transfer.remaining;
  const uint64_t panels = packed ? replay.windows : 1;
  const uint64_t executions = records / packed_records / replay.visits;
  packed_records *= panels;
  if ((offset & 3u) || packed_records > UINT32_MAX ||
      offset + packed_records * length > memory->memory.local_capacity ||
      (packed &&
       (packed_records / fifo->transfer.origin.shim.records_per_issue >
            loom_xdna_dma_queued_repetitions(shim) ||
        executions > loom_xdna_dma_queued_repetitions(&memory->dma)))) {
    return loom_aie4_reject(
        request, op,
        IREE_SV("a word-aligned packed stream and finite task "
                "within the column memory tile"));
  }
  const uint32_t bytes = (uint32_t)packed_records * length;
  uint8_t credits = 2;
  if (replay.windows > 1) {
    credits = loom_aie4_plan_panel(memory, (uint32_t)(bytes / 4 / panels),
                                   replay.visits, panels, &fifo->panel);
    if (!credits) {
      return loom_aie4_reject(
          request, op,
          IREE_SV("complete panel replays within the memory "
                  "tile DMA dimensions, length and credits"));
    }
  }
  const uint32_t base = memory->memory.local_load_base;
  if (!loom_aie4_column_range_free(fifos, coordinate.column, base,
                                   base + offset, base + offset + bytes)) {
    return loom_aie4_reject(request, op,
                            IREE_SV("disjoint stream storage in a column"));
  }
  const loom_xdna_tile_coordinate_t column = {coordinate.column,
                                              memory->first_row};
  loom_aie4_endpoint_t endpoint = loom_aie4_endpoint(family, column, offset);
  const uint64_t bit = UINT64_C(1) << (fifos->count - 1);
  if (packed) {
    endpoint.repeats = (uint16_t)(executions - 1);
    fifos->column_masks[!ingress] |= bit;
  } else {
    // Two locks per producer or advancing input. Four writers and
    // eight inputs per column fit within the 32 local locks.
    loom_aie4_relay_t* relay;
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(job->arena, sizeof(*relay), (void**)&relay));
    *relay = (loom_aie4_relay_t){.transfer = fifo->transfer,
                                 .free_lock = fifos->next_lock[column.column],
                                 .credits = credits};
    fifos->next_lock[column.column] += ingress || fifo->list ? 2 : 4;
    relay->transfer.endpoints[ingress] = endpoint;
    if (fifo->list) {
      relay->credits = 1;
      // One circuit moves all selected segments. The other traverses
      // their transposed bands under the core's ordinary FIFO credits.
      relay->transfer.remaining =
          (uint32_t)loom_aie4_array_array_fifo_load_list_length(attributes).i64;
      if (fifo->list->bound) {
        uint32_t* arguments = fifo->list->arguments;
        arguments[AIE4_PANEL_ORIGIN] =
            (fifo->transfer.endpoints[ingress].offset / 4) << 16;
        arguments[AIE4_PANEL_PIECE_WORDS] = relay->transfer.remaining / 4;
        arguments[AIE4_PANEL_ACQUIRE] = 127u << 25;
        arguments[AIE4_PANEL_SEGMENT_WORDS] = arguments[AIE4_LIST_FULL_LENGTH];
      }
      endpoint.repeats = (uint16_t)(replay.visits - 1);
      fifo->index.segments = 0;
    } else if (!ingress) {
      relay->transfer.remaining = 2 * length;
      fifo->part =
          (uint8_t)loom_aie4_array_array_fifo_interleave_via_part(attributes)
              .i64;
      fifos->unpaired |= bit;
    }
    if (!fifo->list && !fifo->cyclic) {
      const uint64_t count = ingress ? executions : records;
      endpoint.repeats = (uint16_t)(count * (ingress ? relay->credits : 1) - 1);
      relay->transfer.endpoints[ingress].repeats = (uint16_t)(count - 1);
    }
    fifo->relay = relay;
    fifos->relays |= bit;
  }
  fifo->transfer.endpoints[!ingress] = endpoint;
  fifo->transfer.memory_records = (uint32_t)packed_records;
  *out_valid = true;
  return iree_ok_status();
}

// Each shim descriptor advances its own iterator. The core receives or
// sends their concatenation under one credit and advances once per record.
static iree_status_t loom_aie4_prepare_fifo_chain(
    const loom_target_emit_request_t* request, loom_aie4_array_builder_t* job,
    const loom_op_t** command, const loom_op_t* limit, bool ingress,
    const loom_xdna_tile_facts_t* tile, const loom_xdna_dma_facts_t* shim,
    loom_aie4_core_usage_t* usage, loom_aie4_fifos_t* fifos, bool* out_valid) {
  const loom_op_t* head = *command;
  const loom_named_attr_slice_t attributes = loom_low_op_attrs(head);
#define CHAIN(name) loom_aie4_array_array_fifo_load_chain_##name(attributes).i64
  const uint64_t records = (uint64_t)CHAIN(records);
  const uint32_t count = (uint32_t)CHAIN(pieces);
  const uint32_t local = (uint32_t)CHAIN(tile_offset);
  const uint32_t capacity = (uint32_t)CHAIN(capacity);
  const uint32_t tile_stride = (uint32_t)CHAIN(tile_stride);
  const uint32_t free_lock = (uint32_t)CHAIN(free_lock);
#undef CHAIN
  if (!records || records > loom_xdna_dma_queued_repetitions(shim) ||
      count < 2 || count > LOOM_AIE4_SHIM_POOL_SLOTS) {
    return loom_aie4_reject(
        request, head,
        IREE_SV("a finite chain of two or more pieces in one shim pool"));
  }
  loom_aie4_shim_piece_t first;
  loom_aie4_shim_piece_t* pieces = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      job->arena, count - 1, sizeof(*pieces), (void**)&pieces));
  uint32_t total = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const loom_op_t* op = (*command)->next_op;
    if (!op || !loom_low_op_isa(op) ||
        loom_low_op_descriptor(op) !=
            AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_PIECE) {
      return loom_aie4_reject(
          request, head, IREE_SV("each declared fifo.piece after the chain"));
    }
    *command = op;
    const loom_named_attr_slice_t part = loom_low_op_attrs(op);
#define PIECE(name) loom_aie4_array_array_fifo_piece_##name(part).i64
    const uint32_t binding = (uint32_t)PIECE(binding);
    const uint64_t offset = (uint64_t)PIECE(binding_offset);
    const uint32_t length = (uint32_t)PIECE(length);
    const uint32_t period = (uint32_t)PIECE(period);
    const uint32_t stride = (uint32_t)PIECE(binding_stride);
#undef PIECE
    if (binding >= job->binding_limit || !period || records % period ||
        !length || length > UINT32_MAX - total ||
        ((length | offset | stride) & 3u)) {
      return loom_aie4_reject(
          request, op,
          IREE_SV("complete word-aligned FIFO pieces in the binding"));
    }
    loom_aie4_shim_piece_t* piece = i ? &pieces[i - 1] : &first;
    piece->binding = (uint16_t)binding;
    piece->offset = offset;
    piece->length = length;
    const iree_string_view_t reason =
        loom_aie4_plan_shim(request->module, op, shim, offset, length, period,
                            stride, 0, true, &piece->shim, NULL);
    if (!iree_string_view_is_empty(reason)) {
      return loom_aie4_reject(request, op, reason);
    }
    if (i) {
      IREE_RETURN_IF_ERROR(loom_aie4_require_binding(
          job, binding, offset + piece->shim.span,
          ingress ? IREE_XDNA_ELF_BINDING_ACCESS_READ
                  : IREE_XDNA_ELF_BINDING_ACCESS_WRITE));
    }
    total += length;
  }
  loom_aie4_core_ring_t ring;
  const iree_string_view_t error =
      loom_aie4_plan_core_ring(tile, usage, ingress, local, total, capacity,
                               tile_stride, free_lock, &ring);
  if (!iree_string_view_is_empty(error)) {
    return loom_aie4_reject(request, head, error);
  }
  loom_aie4_fifo_t* fifo = &fifos->members[fifos->count];
  *fifo = (loom_aie4_fifo_t){
      .transfer = {.remaining = total, .origin = first},
      .pieces = pieces,
      .limit = limit,
      .index = {.segments = count},
      .source = (uint8_t)fifos->count,
      .ingress = ingress,
      .cyclic = limit || records > loom_xdna_dma_queued_repetitions(&tile->dma),
  };
  fifo->rings[ingress] = ring;
  IREE_RETURN_IF_ERROR(loom_aie4_bind_transfer(job, ingress, first.binding,
                                               first.offset, usage->tile, local,
                                               &fifo->transfer));
  fifo->transfer.endpoints[!ingress].repeats = (uint16_t)(records - 1);
  fifo->transfer.endpoints[ingress].repeats =
      fifo->cyclic ? 0 : (uint16_t)(records - 1);
  ++fifos->count;
  fifos->segmented = true;
  *out_valid = true;
  return iree_ok_status();
}

// The core's placement determines both the ring and its shim column.
// A group must admit all its streams at once. Splitting one into a later
// window could leave a running core waiting for that window forever.
static iree_status_t loom_aie4_prepare_fifo(
    const loom_target_emit_request_t* request, loom_aie4_array_builder_t* job,
    const loom_op_t** command, loom_aie4_core_usage_t* usage,
    loom_aie4_fifos_t* fifos, bool* out_valid) {
  const loom_op_t* limit = NULL;
  uint32_t visits = 0;
  if (loom_low_op_descriptor(*command) ==
      AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LIMIT) {
    limit = *command;
    const loom_op_t* next = limit->next_op;
    if (!loom_aie4_is_fifo(next)) {
      return loom_aie4_reject(request, limit,
                              IREE_SV("a FIFO following its record limit"));
    }
    *command = next;
    fifos->limits |= UINT64_C(1) << fifos->count;
  } else if (loom_low_op_descriptor(*command) ==
             AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_TRANSPOSE) {
    visits = (uint32_t)loom_aie4_array_array_fifo_transpose_visits(
                 loom_low_op_attrs(*command))
                 .i64;
    const loom_op_t* next = (*command)->next_op;
    if (!visits || !loom_aie4_is_fifo(next) ||
        (loom_low_op_descriptor(next) !=
             AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_LIST &&
         loom_low_op_descriptor(next) !=
             AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_LIST)) {
      return loom_aie4_reject(
          request, *command,
          IREE_SV("a positive visit count followed by a task list"));
    }
    *command = next;
  }
  const loom_op_t* op = *command;
  const loom_xdna_tile_coordinate_t coordinate = usage->tile;
  const loom_xdna_array_family_t* family = job->routes.family;
  const loom_xdna_tile_facts_t* tile =
      loom_xdna_array_tile_facts(family, coordinate);
  const loom_xdna_dma_facts_t* shim =
      &loom_xdna_array_tile_facts(
           family, (loom_xdna_tile_coordinate_t){coordinate.column, 0})
           ->dma;
  const uint16_t descriptor = loom_low_op_descriptor(op);
  if (descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_CHAIN ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_CHAIN) {
    return loom_aie4_prepare_fifo_chain(
        request, job, command, limit,
        descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_CHAIN, tile,
        shim, usage, fifos, out_valid);
  }
  if (limit && descriptor != AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD &&
      descriptor != AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE &&
      descriptor != AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_INTERLEAVE) {
    return loom_aie4_reject(
        request, limit, IREE_SV("a record limit on a direct shim traversal"));
  }
  const bool receive =
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_RECEIVE;
  const bool send = descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_SEND;
  const bool interleave =
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_INTERLEAVE;
  const bool selected =
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_REPLAY_INDEXED ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_DRAIN_INDEXED;
  const bool segmented =
      selected ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_SEGMENTS ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_SEGMENTS;
  const bool list =
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_LIST ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_LIST;
  const bool preload =
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_PRELOAD;
  const bool replay =
      preload || descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_REPLAY;
  const bool ingress =
      receive || replay ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_REPLAY_INDEXED ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_LIST ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_SEGMENTS ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_INDEXED;
  const loom_named_attr_slice_t attributes = loom_low_op_attrs(op);
  uint32_t peer = fifos->count;
  if (receive) {
    peer = (uint32_t)loom_aie4_array_array_fifo_receive_source(attributes).i64;
    if (peer >= fifos->count || fifos->members[peer].source != peer ||
        !fifos->members[peer].ingress ||
        (fifos->members[peer].transfer.endpoints[1].tile.column ==
             coordinate.column &&
         fifos->members[peer].transfer.endpoints[1].tile.row ==
             coordinate.row)) {
      return loom_aie4_reject(request, op,
                              IREE_SV("an earlier binding input on a different "
                                      "core in the same program group"));
    }
  } else if (send) {
    peer = (uint32_t)loom_aie4_array_array_fifo_send_sink(attributes).i64;
    if (peer >= fifos->count || !(fifos->unpaired & (UINT64_C(1) << peer)) ||
        fifos->members[peer].transfer.endpoints[0].tile.column !=
            coordinate.column) {
      return loom_aie4_reject(
          request, op,
          IREE_SV("an unmatched fifo.interleave in the same column and group"));
    }
    fifos->unpaired &= ~(UINT64_C(1) << peer);
  }
#define FIELD(name) \
  ((uint64_t)loom_aie4_array_array_fifo_load_##name(attributes).i64)
#define SLOT(name)                                                           \
  ((receive || send)                                                         \
       ? (uint32_t)loom_aie4_array_array_fifo_receive_##name(attributes).i64 \
       : (uint32_t)FIELD(name))
  const uint32_t local = SLOT(tile_offset);
  const uint32_t capacity = SLOT(capacity);
  const uint32_t tile_stride = SLOT(tile_stride);
  const uint32_t free_lock = SLOT(free_lock);
#undef SLOT
  const uint32_t length = receive || send
                              ? fifos->members[peer].transfer.remaining
                              : (uint32_t)FIELD(length);
  uint32_t local_length = length;
  if (visits) {
    const uint64_t period = FIELD(period);
    const loom_xdna_tile_facts_t* memory =
        loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_MEMORY);
    const uint32_t wrap = 1u << memory->dma.wrap_bits;
    if (!period || !length || (length & 3u) ||
        FIELD(records) > memory->memory.local_capacity / length ||
        (period > 1 && (period >= wrap || length / 4 >= wrap)) ||
        visits > loom_xdna_dma_queued_repetitions(&memory->dma) ||
        (!ingress && visits != 1) ||
        loom_aie4_array_array_fifo_load_list_value_unit(attributes).i64) {
      return loom_aie4_reject(request, op,
                              IREE_SV("whole selected bands within the memory "
                                      "tile and its DMA dimensions"));
    }
    local_length = length * (uint32_t)(FIELD(records) / period);
  }
  loom_aie4_core_ring_t ring;
  const iree_string_view_t error =
      loom_aie4_plan_core_ring(tile, usage, ingress, local, local_length,
                               capacity, tile_stride, free_lock, &ring);
  if (!iree_string_view_is_empty(error)) {
    return loom_aie4_reject(request, op, error);
  }
  loom_aie4_fifo_t* fifo = &fifos->members[fifos->count];
  *fifo =
      (loom_aie4_fifo_t){.transfer = {.remaining = length},
                         .limit = limit,
                         .ingress = ingress,
                         .source = (uint8_t)(receive ? peer : fifos->count)};
  fifo->rings[ingress] = ring;
  if (receive || send) {
    const loom_aie4_fifo_t* first = &fifos->members[peer];
    fifo->cyclic = first->cyclic;
    fifo->transfer.endpoints[ingress] =
        loom_aie4_endpoint(family, coordinate, local);
    fifo->transfer.endpoints[ingress].repeats =
        first->transfer.endpoints[ingress].repeats;
    if (send) {
      fifo->relay = first->relay;
      fifo->part = !first->part;
      fifo->transfer.endpoints[1] = first->transfer.endpoints[1];
    }
    ++fifos->count;
    *out_valid = true;
    return iree_ok_status();
  }
  const uint32_t binding = (uint32_t)FIELD(binding);
  const uint64_t external = FIELD(binding_offset);
  const uint64_t records = FIELD(records);
  const uint32_t period = (uint32_t)FIELD(period);
  const uint32_t binding_stride = (uint32_t)FIELD(binding_stride);
#undef FIELD
  if (!records || !period || records % period ||
      binding >= job->binding_limit || ((external | binding_stride) & 3u)) {
    return loom_aie4_reject(request, op,
                            IREE_SV("complete word-aligned FIFO periods "
                                    "in the binding"));
  }
  const uint32_t binding_length = interleave ? 2 * length : length;
  loom_aie4_replay_t traversal = {.windows = 1, .visits = 1};
  if (list) {
    const uint32_t engines = family->column_count * (LOOM_AIE4_SHIM_SENDERS +
                                                     LOOM_AIE4_SHIM_RECEIVERS);
    const uint32_t index = iree_math_count_ones_u64(fifos->lists);
    if (index == engines) {
      return loom_aie4_reject(request, op,
                              IREE_SV("one shim engine per task list"));
    }
    if (!job->lists) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          job->arena, engines, sizeof(*job->lists), (void**)&job->lists));
      IREE_RETURN_IF_ERROR(loom_xdna_array_route_builder_initialize(
          family, family->row_count, job->arena, &job->writer_routes));
    }
    fifo->list = &job->lists[index];
    const iree_string_view_t reason =
        loom_aie4_plan_list(request->module, family, op, coordinate.column,
                            external, period, binding_stride, records, fifo);
    if (!iree_string_view_is_empty(reason)) {
      return loom_aie4_reject(request, op, reason);
    }
    const uint32_t base =
        loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_MEMORY)
            ->memory.local_load_base;
    if (!loom_aie4_column_range_free(
            fifos, coordinate.column, base, fifo->list->start * 4,
            (loom_aie4_list_token_word(fifo->list) + 1) * 4)) {
      return loom_aie4_reject(request, op,
                              IREE_SV("disjoint stream storage in a column"));
    }
    fifos->lists |= UINT64_C(1) << fifos->count;
    fifos->segmented = true;
  } else if (!segmented) {
    const iree_string_view_t reason = loom_aie4_plan_shim(
        request->module, op, shim, external, binding_length, period,
        binding_stride, records, limit != NULL, &fifo->transfer.origin.shim,
        replay ? &traversal : NULL);
    if (!iree_string_view_is_empty(reason)) {
      return loom_aie4_reject(request, op, reason);
    }
  }
  if (segmented ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_INDEXED ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_INDEXED) {
    if (selected && !ingress && records != period) {
      return loom_aie4_reject(
          request, op, IREE_SV("one selected output period per column drain"));
    }
    const loom_aie4_index_kind_t kind = selected    ? LOOM_AIE4_INDEX_COLUMN
                                        : segmented ? LOOM_AIE4_INDEX_SEGMENTS
                                                    : LOOM_AIE4_INDEX_ORIGIN;
    const iree_string_view_t reason =
        loom_aie4_plan_index(request->module, family, op, shim, external,
                             length, period, binding_stride, records, kind,
                             &fifo->transfer.origin.shim, &fifo->index);
    if (!iree_string_view_is_empty(reason)) {
      return loom_aie4_reject(request, op, reason);
    }
    if (segmented) {
      fifos->segmented = true;
    }
  }
  IREE_RETURN_IF_ERROR(loom_aie4_bind_transfer(
      job, ingress, binding, external, coordinate, local, &fifo->transfer));
  const uint64_t admissions = visits ? (uint64_t)visits * period : records;
  fifo->cyclic = limit || (list && !visits) || fifo->index.words_address ||
                 admissions > loom_xdna_dma_queued_repetitions(&tile->dma);
  fifo->transfer.endpoints[ingress].repeats =
      fifo->cyclic ? 0 : (uint16_t)(admissions - 1);
  const uint32_t per_issue = fifo->transfer.origin.shim.records_per_issue;
  const bool packed = selected || preload ||
                      (replay && traversal.windows == 1) ||
                      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_DRAIN;
  if (!packed && !list) {
    const uint64_t executions =
        records / (segmented ? fifo->index.segments : traversal.visits) /
        per_issue;
    if (executions > loom_xdna_dma_queued_repetitions(shim)) {
      return loom_aie4_reject(
          request, op,
          IREE_SV("a finite binding traversal within the shim DMA queue"));
    }
    fifo->transfer.endpoints[!ingress].repeats = (uint16_t)(executions - 1);
  }
  ++fifos->count;
  if (visits) {
    fifo->transfer.remaining = local_length;
    traversal.visits = visits;
    return loom_aie4_bind_column(request, job, op, fifos, admissions, period,
                                 traversal, false, out_valid);
  }
  if (packed || interleave || replay) {
    const uint64_t packed_records = interleave ? 4u
                                    : ingress  ? (binding_stride ? period : 1u)
                                               : records;
    return loom_aie4_bind_column(request, job, op, fifos, records,
                                 packed_records, traversal, packed, out_valid);
  }
  *out_valid = true;
  return iree_ok_status();
}

// The shim gathers packed input windows before the group or scatters output
// records after it. In either direction the memory tile walks the same packed
// bytes once. No shim engine or route stays reserved across these phases.
static iree_status_t loom_aie4_column_transfers(
    const loom_target_emit_request_t* request, loom_aie4_array_builder_t* job,
    const loom_op_t* first, const loom_aie4_fifos_t* fifos, uint32_t side,
    bool* out_valid) {
  const loom_xdna_array_family_t* family = job->routes.family;
  // Consider every stream in this direction together so one column need
  // not wait for a free shim in another. Core admission bounds the window
  // to 24 inputs or 12 outputs, even when all 36 rings are active.
  loom_aie4_transfer_t window[LOOM_AIE4_CORE_LIMIT * LOOM_AIE4_CORE_RECEIVERS];
  uint32_t count = 0;
  for (uint64_t mask = fifos->column_masks[side]; mask; mask &= mask - 1) {
    const uint32_t f = iree_math_count_trailing_zeros_u64(mask);
    loom_aie4_transfer_t* transfer = &window[count++];
    *transfer = fifos->members[f].transfer;
    const loom_aie4_shim_index_t* index = &fifos->members[f].index;
    transfer->selection = index->offset_address ? index : NULL;
    transfer->issue_length = transfer->remaining;
    const loom_xdna_tile_coordinate_t shim = {
        transfer->endpoints[side].tile.column, 0};
    transfer->endpoints[!side] = transfer->endpoints[side];
    transfer->endpoints[!side].repeats = 0;
    transfer->endpoints[side] = loom_aie4_endpoint(family, shim, 0);
    transfer->endpoints[side].repeats =
        (uint16_t)(transfer->memory_records /
                       transfer->origin.shim.records_per_issue -
                   1);
  }
  return loom_aie4_transfer_window(request, job, first, window,
                                   (1u << count) - 1, false, out_valid);
}

static void loom_aie4_reset_core(loom_aie4_page_builder_t* page,
                                 uint32_t base) {
  loom_aie4_masked(page, AIE4_MASK_WRITE32, base + AIE4_CORE_CONTROL,
                   AIE4_CORE_ENABLE | AIE4_CORE_RESET, AIE4_CORE_RESET);
  loom_aie4_masked(page, AIE4_MASK_WRITE32, base + AIE4_CORE_CONTROL,
                   AIE4_CORE_RESET, 0);
}

typedef struct loom_aie4_worker_address_t {
  // Next address in the order declared for this run.
  struct loom_aie4_worker_address_t* next;
  // Configuration address of the eight-byte slot in compute SRAM.
  uint32_t destination;
  // Invocation binding supplying the address.
  uint32_t binding;
} loom_aie4_worker_address_t;

typedef struct loom_aie4_placement_t {
  // Configuration aperture used to enable, join and reset this core.
  uint32_t base;
  // Configuration address of the first byte of core data memory.
  uint32_t data_base;
  // First instruction byte in the core program aperture.
  uint32_t program_base;
  // Controller that owns this core's program, data and control apertures.
  uint32_t controller;
  // Cache entry for the instruction image currently on this tile.
  const loom_aie4_worker_image_t** installed;
  // Address slots to initialize even when the instructions remain resident.
  loom_aie4_worker_address_t* addresses;
  // Worker required for the coming run.
  const loom_aie4_worker_image_t* install;
  // Engines and locks reserved by this worker and its connected peers.
  loom_aie4_core_usage_t usage;
} loom_aie4_placement_t;

// Instruction memory survives a joined group. Pipeline phases can reuse
// data SRAM between runs of the very same worker.
static iree_status_t loom_aie4_install_workers(
    loom_aie4_array_builder_t* job, uint32_t count,
    loom_aie4_placement_t* placements, loom_aie4_pending_program_t* deferred) {
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t controller = placements[i].controller;
    // A task writer can borrow this core's SRAM until it joins. Populate
    // each run's slots here, independently of instruction image reuse.
    if (placements[i].addresses) {
      const loom_xdna_tile_coordinate_t shim = {placements[i].usage.tile.column,
                                                0};
      const uint64_t maximum =
          loom_xdna_array_tile_facts(job->routes.family, shim)
              ->dma.address_maximum;
      for (const loom_aie4_worker_address_t* slot = placements[i].addresses;
           slot; slot = slot->next) {
        IREE_RETURN_IF_ERROR(loom_aie4_install_address(
            &job->controllers[controller], slot->destination, slot->binding,
            maximum));
      }
    }
    const loom_aie4_worker_image_t* image = placements[i].install;
    if (!image || (*placements[i].installed == image && !image->data_count)) {
      continue;
    }
    loom_aie4_page_builder_t* page = &job->controllers[controller].page;
    loom_aie4_pending_program_t* pending =
        deferred ? &deferred[controller] : NULL;
    uint32_t programs[LOOM_AIE4_CORE_LIMIT];
    uint32_t program_count = 0;
    uint32_t tiles[LOOM_AIE4_CORE_LIMIT];
    uint32_t tile_count = 0;
    for (uint32_t j = i; j < count; ++j) {
      if (placements[j].install == image &&
          placements[j].controller == controller) {
        if (*placements[j].installed != image) {
          programs[program_count++] = placements[j].program_base;
          *placements[j].installed = image;
        }
        tiles[tile_count++] = placements[j].data_base;
        placements[j].install = NULL;
      }
    }
    // Defer only the first missing instruction image. Data initializers
    // and other workers can be installed before any FIFO is configured.
    if (program_count && pending && !pending->count) {
      pending->contents = image->contents;
      pending->count = program_count;
      memcpy(pending->bases, programs, program_count * sizeof(*programs));
    } else if (program_count) {
      IREE_RETURN_IF_ERROR(loom_aie4_install_bytes(
          page, program_count, programs, 0, image->contents));
    }
    for (uint32_t j = 0; j < image->data_count; ++j) {
      IREE_RETURN_IF_ERROR(loom_aie4_install_bytes(page, tile_count, tiles,
                                                   image->data[j].offset,
                                                   image->data[j].contents));
    }
  }
  return iree_ok_status();
}

typedef struct loom_aie4_group_tiles_t {
  // Occupied physical tiles in column-major order.
  uint64_t occupied;
  // Tiles that read the cascade port during this launch.
  uint64_t receivers;
  // Tiles that write the cascade port during this launch.
  uint64_t senders;
} loom_aie4_group_tiles_t;

// In the first column every receive must come from the north. This leaves
// exactly the sends to the east, fixing the west inputs of the next column.
// Repeating the rule gives the only possible pairing, including turns.
static bool loom_aie4_pair_cascades(const loom_xdna_array_family_t* family,
                                    const loom_aie4_group_tiles_t* tiles,
                                    uint64_t* out_east) {
  const uint32_t rows = family->row_count;
  const uint64_t slice = (UINT64_C(1) << rows) - 1;
  uint64_t west = 0;
  for (uint32_t c = 0; c < family->column_count; ++c) {
    const uint64_t receivers = (tiles->receivers >> (c * rows)) & slice;
    const uint64_t senders = (tiles->senders >> (c * rows)) & slice;
    const uint64_t south = (receivers & ~west) << 1;
    if ((west & ~receivers) || (south & ~senders)) {
      return false;
    }
    west = senders & ~south;
    *out_east |= west << (c * rows);
  }
  return !west;
}

static iree_status_t loom_aie4_prepare_worker(
    const loom_target_emit_request_t* request, loom_aie4_array_builder_t* job,
    loom_aie4_workers_t* workers, const loom_op_t** command,
    loom_aie4_group_tiles_t* tiles, loom_aie4_fifos_t* fifos,
    loom_aie4_placement_t* placement, bool* out_prepared) {
  const loom_op_t* op = *command;
  const loom_xdna_array_family_t* family = job->routes.family;
  const loom_named_attr_slice_t attributes = loom_low_op_attrs(op);
  const uint32_t column =
      (uint32_t)loom_aie4_array_array_program_run_column(attributes).i64;
  const uint32_t row =
      (uint32_t)loom_aie4_array_array_program_run_row(attributes).i64;
  const loom_xdna_tile_coordinate_t coord = {(uint16_t)column, (uint16_t)row};
  const loom_xdna_tile_facts_t* tile =
      column < family->column_count && row < family->row_count
          ? loom_xdna_array_tile_facts(family, coord)
          : NULL;
  if (!tile || tile->kind != LOOM_XDNA_TILE_KIND_COMPUTE) {
    return loom_aie4_reject(
        request, op, IREE_SV("a compute tile in the selected partition"));
  }
  const uint64_t bit = loom_aie4_tile_bit(family, coord);
  if (tiles->occupied & bit) {
    return loom_aie4_reject(
        request, op, IREE_SV("distinct compute tiles in a program group"));
  }
  const loom_attribute_t entry =
      loom_aie4_array_array_program_run_entry(attributes);
  if (entry.kind != LOOM_ATTR_SYMBOL) {
    return loom_aie4_reject(request, op,
                            IREE_SV("a symbolic core worker reference"));
  }
  const loom_aie4_worker_image_t* image;
  IREE_RETURN_IF_ERROR(loom_aie4_worker_image(
      request, workers, op, loom_attr_as_symbol(entry), &tile->memory, &image));
  if (!image) {
    return iree_ok_status();
  }
  const uint64_t resident =
      loom_aie4_array_array_program_run_storage_bytes(attributes).i64;
  if (resident > image->resident_capacity) {
    const uint32_t capacity = tile->memory.local_capacity;
    const loom_diagnostic_param_t params[] = {
        loom_param_u32(column), loom_param_u32(row),
        loom_param_u64(resident + capacity - image->resident_capacity),
        loom_param_u64(capacity)};
    const loom_diagnostic_emission_t error = {
        .op = op,
        .error = LOOM_ERR_XDNA_049,
        .params = params,
        .param_count = IREE_ARRAYSIZE(params)};
    return iree_diagnostic_emit(request->diagnostic_emitter, &error);
  }
  const uint32_t base = loom_xdna_array_tile_address(family, coord, 0);
  const loom_aie4_worker_image_t** installed =
      &job->installed[column][row - tile->first_row];
  // Joined groups already reset their cores. A reset restarts execution
  // without clearing program memory. Only installations modify that memory.
  const uint32_t controller = loom_aie4_controller_index(job, column);
  if (!*installed) {
    loom_aie4_page_builder_t* page = &job->controllers[controller].page;
    IREE_RETURN_IF_ERROR(loom_aie4_reserve(page, 32, 0));
    loom_aie4_reset_core(page, base);
  }
  *placement = (loom_aie4_placement_t){
      .base = base,
      .controller = controller,
      .data_base = base + tile->memory.data_configuration_offset,
      .program_base = base + tile->memory.program_configuration_offset,
      .installed = installed,
      .install = image,
      .usage = {.tile = coord, .resident_capacity = image->resident_capacity}};
  loom_aie4_worker_address_t** address = &placement->addresses;
  while ((*command)->next_op && loom_low_op_isa((*command)->next_op) &&
         loom_low_op_descriptor((*command)->next_op) ==
             AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_ADDRESS) {
    *command = (*command)->next_op;
    const loom_named_attr_slice_t slot = loom_low_op_attrs(*command);
    const uint32_t binding =
        (uint32_t)loom_aie4_array_array_program_address_binding(slot).i64;
    const uint64_t offset =
        (uint64_t)loom_aie4_array_array_program_address_tile_offset(slot).i64;
    if (binding >= job->binding_limit || offset % 8 || offset + 8 > resident) {
      return loom_aie4_reject(
          request, *command,
          IREE_SV("a declared binding and an aligned eight-byte slot "
                  "in the core's reserved storage"));
    }
    IREE_RETURN_IF_ERROR(loom_aie4_require_binding(job, binding, 0, 0));
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(job->arena, sizeof(**address), (void**)address));
    **address = (loom_aie4_worker_address_t){
        .destination = placement->data_base + (uint32_t)offset,
        .binding = binding};
    address = &(*address)->next;
  }
  while (loom_aie4_is_fifo((*command)->next_op)) {
    *command = (*command)->next_op;
    bool valid = false;
    IREE_RETURN_IF_ERROR(loom_aie4_prepare_fifo(
        request, job, command, &placement->usage, fifos, &valid));
    if (!valid) {
      return iree_ok_status();
    }
  }
  tiles->occupied |= bit;
  if (image->cascade & LOOM_AIE4_CASCADE_RECEIVE) {
    tiles->receivers |= bit;
  }
  if (image->cascade & LOOM_AIE4_CASCADE_SEND) {
    tiles->senders |= bit;
  }
  *out_prepared = true;
  return iree_ok_status();
}

// Links follow the group's workers so both SRAM budgets and all previously
// assigned locks and engines are known before admitting the transfer.
static iree_string_view_t loom_aie4_prepare_link(
    const loom_xdna_array_family_t* family, const loom_op_t* op, uint32_t count,
    loom_aie4_placement_t* placements, loom_aie4_fifos_t* fifos) {
  const loom_named_attr_slice_t attrs = loom_low_op_attrs(op);
#define LINK(field) \
  ((uint32_t)loom_aie4_array_array_fifo_link_##field(attrs).i64)
  const uint32_t source = LINK(source);
  const uint32_t sink = LINK(sink);
  const uint32_t length = LINK(length);
  const uint64_t records = loom_aie4_array_array_fifo_link_records(attrs).i64;
  if (source >= count || sink >= count || !records) {
    return IREE_SV("a nonempty FIFO link between members of one program group");
  }
  loom_aie4_core_ring_t rings[2];
  loom_aie4_endpoint_t endpoints[2];
  for (uint32_t side = 0; side < 2; ++side) {
    loom_aie4_core_usage_t* usage = &placements[side ? sink : source].usage;
    const uint32_t offset = side ? LINK(sink_offset) : LINK(source_offset);
    endpoints[side] = loom_aie4_endpoint(family, usage->tile, offset);
    const iree_string_view_t error = loom_aie4_plan_core_ring(
        endpoints[side].facts, usage, side, offset, length,
        side ? LINK(sink_capacity) : LINK(source_capacity),
        side ? LINK(sink_stride) : LINK(source_stride),
        side ? LINK(sink_lock) : LINK(source_lock), &rings[side]);
    if (!iree_string_view_is_empty(error)) {
      return error;
    }
  }
#undef LINK
  const bool cyclic =
      records > loom_xdna_dma_queued_repetitions(&endpoints[0].facts->dma);
  endpoints[0].repeats = endpoints[1].repeats =
      cyclic ? 0 : (uint16_t)(records - 1);
  fifos->members[fifos->count] =
      (loom_aie4_fifo_t){.transfer = {.endpoints = {endpoints[0], endpoints[1]},
                                      .remaining = length},
                         .rings = {rings[0], rings[1]},
                         .cyclic = cyclic,
                         .ingress = true,
                         .source = (uint8_t)fifos->count};
  ++fifos->count;
  return iree_string_view_empty();
}

// A selector may share its tile with a payload worker. Run its writer
// before installing payload programs. A list needs a private circuit to
// column SRAM. A single repeat returns the queue write in core SRAM.
static iree_status_t loom_aie4_run_writer(
    const loom_target_emit_request_t* request, loom_aie4_array_builder_t* job,
    loom_aie4_workers_t* workers, const loom_aie4_fifo_t* fifo,
    bool* out_valid) {
  const loom_aie4_list_t* list = fifo->list;
  const loom_xdna_array_family_t* family = job->routes.family;
  const loom_op_t* op = list ? list->op : fifo->limit;
  loom_xdna_tile_coordinate_t coord;
  uint32_t repeat[AIE4_REPEAT_ARGUMENTS];
  if (list) {
    coord = list->tile;
  } else {
    const iree_string_view_t reason =
        loom_aie4_plan_repeat(family, fifo, &coord, repeat);
    if (!iree_string_view_is_empty(reason)) {
      return loom_aie4_reject(request, op, reason);
    }
  }
  const loom_xdna_tile_facts_t* tile =
      loom_xdna_array_tile_facts(family, coord);
  const loom_attribute_t entry =
      list ? loom_aie4_array_array_fifo_load_list_value_program(
                 loom_low_op_attrs(op))
           : loom_aie4_array_array_fifo_limit_value_program(
                 loom_low_op_attrs(op));
  const loom_aie4_worker_image_t* image = NULL;
  IREE_RETURN_IF_ERROR(loom_aie4_worker_image(
      request, workers, op, loom_attr_as_symbol(entry), &tile->memory, &image));
  if (!image) {
    return iree_ok_status();
  }
  if (image->resident_capacity != tile->memory.local_capacity ||
      image->cascade) {
    return loom_aie4_reject(
        request, op,
        IREE_SV("a task writer without private data or cascade ports"));
  }
  if (list) {
    loom_xdna_array_route_builder_t* routes = &job->writer_routes;
    loom_xdna_array_route_builder_reset(routes);
    loom_xdna_array_route_tree_t tree = {0};
    const loom_xdna_tile_coordinate_t memory = {coord.column, 1};
    const uint8_t channel = list->receiver;
    if (!loom_xdna_array_route_stream(
            routes, 0, &tree, coord, LOOM_XDNA_STREAM_PORT_CORE, 0, memory,
            LOOM_XDNA_STREAM_PORT_DMA, channel, false)) {
      return loom_aie4_reject(
          request, op,
          IREE_SV("a circuit from the selector core to column SRAM"));
    }
    bool crosses_columns;
    IREE_RETURN_IF_ERROR(
        loom_aie4_establish_routes(job, routes, &crosses_columns));
  }
  loom_aie4_controller_t* controller =
      &job->controllers[loom_aie4_controller_index(job, coord.column)];
  loom_aie4_page_builder_t* page = &controller->page;
  const uint32_t base = loom_xdna_array_tile_address(family, coord, 0);
  const loom_aie4_worker_image_t** installed =
      &job->installed[coord.column][coord.row - tile->first_row];
  if (!*installed) {
    IREE_RETURN_IF_ERROR(loom_aie4_reserve(page, 32, 0));
    loom_aie4_reset_core(page, base);
  }
  if (*installed != image) {
    const uint32_t address = base + tile->memory.program_configuration_offset;
    IREE_RETURN_IF_ERROR(
        loom_aie4_install_bytes(page, 1, &address, 0, image->contents));
    *installed = image;
  }
  if (list) {
    IREE_RETURN_IF_ERROR(
        loom_aie4_receive_list(controller, fifo, list->receiver));
  } else {
    IREE_RETURN_IF_ERROR(
        loom_aie4_reserve(page, 12 * AIE4_REPEAT_ARGUMENTS + 64 + 28, 0));
    for (uint32_t i = 0; i < AIE4_REPEAT_ARGUMENTS; ++i) {
      loom_aie4_write(page, repeat[AIE4_REPEAT_SCRATCH] + 4 * i, repeat[i]);
    }
  }
  loom_aie4_masked(page, AIE4_MASK_WRITE32, base + AIE4_CORE_CONTROL,
                   AIE4_CORE_ENABLE, AIE4_CORE_ENABLE);
  loom_aie4_masked(page, AIE4_MASK_POLL32, base + AIE4_CORE_STATUS,
                   AIE4_CORE_DONE, AIE4_CORE_DONE);
  if (list) {
    loom_aie4_join_list_writer(page, list, list->receiver);
  } else {
    loom_aie4_issue_repeat(page, repeat[AIE4_REPEAT_SCRATCH]);
  }
  loom_aie4_reset_core(page, base);
  if (list && fifo->relay) {
    IREE_RETURN_IF_ERROR(loom_aie4_prepare_list_panel(
        controller, fifo, list->bound ? list->argument_base : 0));
  }
  *out_valid = true;
  return iree_ok_status();
}

// A standalone run is a group of one. Prepare every program before
// enabling any core. The enables and DONE polls fit on one page so page
// loading never interrupts the launch of a group.
static iree_status_t loom_aie4_run_workers(
    const loom_target_emit_request_t* request, loom_aie4_array_builder_t* job,
    loom_aie4_workers_t* workers, const loom_op_t** command, bool* out_valid) {
  const loom_op_t* first = *command;
  const loom_op_t* op = first;
  const uint32_t controllers = job->program->controller_count;
  uint32_t core_bytes[LOOM_AIE4_COLUMN_LIMIT] = {0};
  uint32_t count = 1;
  loom_aie4_group_tiles_t tiles = {0};
  loom_aie4_placement_t placements[LOOM_AIE4_CORE_LIMIT];
  loom_aie4_fifos_t fifos;
  fifos.count = 0;
  fifos.column_masks[0] = fifos.column_masks[1] = 0;
  fifos.limits = fifos.lists = fifos.relays = fifos.unpaired = 0;
  memset(fifos.next_lock, 0, sizeof(fifos.next_lock));
  fifos.segmented = false;
  if (loom_low_op_descriptor(op) ==
      AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_GROUP) {
    count = (uint32_t)loom_aie4_array_array_program_group_count(
                loom_low_op_attrs(op))
                .i64;
    const uint32_t cores =
        job->routes.family->column_count * LOOM_AIE4_COMPUTE_ROWS;
    if (!count || count > cores) {
      return loom_aie4_reject(request, op,
                              IREE_SV("a nonempty group within the partition"));
    }
    op = op->next_op;
  }
  for (uint32_t i = 0; i < count; ++i) {
    if (!op || !loom_low_op_isa(op) ||
        loom_low_op_descriptor(op) !=
            AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_RUN) {
      return loom_aie4_reject(request, first,
                              IREE_SV("one program.run per group member"));
    }
    bool prepared = false;
    IREE_RETURN_IF_ERROR(loom_aie4_prepare_worker(
        request, job, workers, &op, &tiles, &fifos, &placements[i], &prepared));
    if (!prepared) {
      return iree_ok_status();
    }
    // One enable, one DONE poll and two reset writes per core.
    core_bytes[placements[i].controller] += 64;
    *command = op;
    op = op->next_op;
  }
  if (fifos.unpaired) {
    return loom_aie4_reject(request, first,
                            IREE_SV("one fifo.send per fifo.interleave"));
  }
  uint64_t east = 0;
  const uint64_t cascade = tiles.receivers | tiles.senders;
  if (cascade) {
    const loom_xdna_array_family_t* family = job->routes.family;
    if (!loom_aie4_pair_cascades(family, &tiles, &east)) {
      return loom_aie4_reject(
          request, first,
          IREE_SV("paired cascade ports in one program group, with each "
                  "receiver immediately south or east of its sender"));
    }
    const uint64_t west = east << family->row_count;
    for (uint32_t i = 0; i < count; ++i) {
      const loom_aie4_placement_t* placement = &placements[i];
      const uint64_t bit = loom_aie4_tile_bit(family, placement->usage.tile);
      if (!(cascade & bit)) {
        continue;
      }
      loom_aie4_page_builder_t* page =
          &job->controllers[placement->controller].page;
      IREE_RETURN_IF_ERROR(loom_aie4_reserve(page, 12, 0));
      loom_aie4_write(page, placement->base + AIE4_ACCUMULATOR_CONTROL,
                      ((bit & west) ? AIE4_CASCADE_FROM_WEST : 0) |
                          ((bit & east) ? AIE4_CASCADE_TO_EAST : 0));
    }
  }
  while (op && loom_low_op_isa(op) &&
         loom_low_op_descriptor(op) ==
             AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LINK) {
    const iree_string_view_t error = loom_aie4_prepare_link(
        job->routes.family, op, count, placements, &fifos);
    if (!iree_string_view_is_empty(error)) {
      return loom_aie4_reject(request, op, error);
    }
    *command = op;
    op = op->next_op;
  }
  loom_aie4_fifo_plan_t plans[LOOM_AIE4_COLUMN_LIMIT] = {0};
  loom_aie4_pending_program_t pending[LOOM_AIE4_COLUMN_LIMIT] = {0};
  if (!fifos.lists && !fifos.limits) {
    IREE_RETURN_IF_ERROR(loom_aie4_install_workers(
        job, count, placements, fifos.segmented ? pending : NULL));
  }
  bool crosses_columns = false;
  if (fifos.count) {
    if (fifos.column_masks[0]) {
      bool valid = false;
      IREE_RETURN_IF_ERROR(
          loom_aie4_column_transfers(request, job, first, &fifos, 0, &valid));
      if (!valid) {
        return iree_ok_status();
      }
    }
    uint64_t engines[2] = {0};
    uint8_t pools[LOOM_AIE4_COLUMN_LIMIT][LOOM_AIE4_SHIM_POOLS] = {{0}};
    uint8_t (*slots)[LOOM_AIE4_SHIM_POOLS] = fifos.segmented ? pools : NULL;
    loom_xdna_array_route_tree_t trees[LOOM_AIE4_FIFO_LIMIT];
    loom_xdna_array_route_builder_reset(&job->routes);
    if (fifos.lists &&
        !loom_aie4_reserve_requests(&job->routes, &engines[0], &fifos)) {
      return loom_aie4_reject(request, first,
                              IREE_SV("one request path per task list"));
    }
    for (uint32_t i = 0; i < fifos.count; ++i) {
      loom_aie4_fifo_t* fifo = &fifos.members[i];
      if (fifo->source == i) {
        trees[i] = (loom_xdna_array_route_tree_t){0};
      } else {
        fifo->transfer.endpoints[0] =
            fifos.members[fifo->source].transfer.endpoints[0];
      }
      if (!loom_aie4_connect(job, engines, slots,
                             fifo->index.segments ? fifo->index.segments : 1,
                             &trees[fifo->source], fifo->transfer.endpoints)) {
        return loom_aie4_reject(request, first,
                                IREE_SV("concurrent FIFO circuits"));
      }
      for (uint32_t side = fifo->source != i; side < 2; ++side) {
        const uint32_t owner = loom_aie4_controller_index(
            job, fifo->transfer.endpoints[side].tile.column);
        loom_aie4_add_fifo_endpoint(&plans[owner], i, fifo, side);
      }
    }
    for (uint64_t mask = fifos.relays; mask; mask &= mask - 1) {
      const uint32_t f = iree_math_count_trailing_zeros_u64(mask);
      const loom_aie4_fifo_t* fifo = &fifos.members[f];
      loom_aie4_relay_t* relay = fifo->relay;
      loom_xdna_array_route_tree_t tree = {0};
      if (!loom_aie4_connect(job, engines, slots,
                             fifo->list ? AIE4_LIST_SLOTS : 1, &tree,
                             relay->transfer.endpoints)) {
        return loom_aie4_reject(request, first,
                                IREE_SV("a column circuit per relayed stream"));
      }
      const uint32_t owner = loom_aie4_controller_index(
          job, relay->transfer.endpoints[0].tile.column);
      loom_aie4_add_relay(&plans[owner], f, fifo);
    }
    if (fifos.lists) {
      if (!loom_aie4_connect_lists(job->routes.family, engines[1], &fifos)) {
        return loom_aie4_reject(request, first,
                                IREE_SV("one token receiver and credit lock "
                                        "per task list"));
      }
      for (uint64_t mask = fifos.lists; mask; mask &= mask - 1) {
        const loom_aie4_fifo_t* fifo =
            &fifos.members[iree_math_count_trailing_zeros_u64(mask)];
        bool valid = false;
        IREE_RETURN_IF_ERROR(
            loom_aie4_run_writer(request, job, workers, fifo, &valid));
        if (!valid) {
          return iree_ok_status();
        }
      }
      IREE_RETURN_IF_ERROR(loom_aie4_close_circuits(job));
      if (!fifos.limits) {
        IREE_RETURN_IF_ERROR(
            loom_aie4_install_workers(job, count, placements, pending));
      }
    }
    IREE_RETURN_IF_ERROR(
        loom_aie4_establish_routes(job, &job->routes, &crosses_columns));
    if (crosses_columns && fifos.relays) {
      // An early relay may start moving data while core BDs are installed.
      IREE_RETURN_IF_ERROR(loom_aie4_synchronize(job));
    }
    for (uint32_t c = 0; c < controllers; ++c) {
      IREE_RETURN_IF_ERROR(loom_aie4_prepare_fifos(&job->controllers[c], &fifos,
                                                   &plans[c], &pending[c]));
    }
    // A sender can only start once every controller on its route has
    // installed the switch selections and receivers.
    if (crosses_columns) {
      IREE_RETURN_IF_ERROR(loom_aie4_synchronize(job));
    }
    if (fifos.limits) {
      for (uint64_t mask = fifos.limits; mask; mask &= mask - 1) {
        const loom_aie4_fifo_t* fifo =
            &fifos.members[iree_math_count_trailing_zeros_u64(mask)];
        bool valid = false;
        IREE_RETURN_IF_ERROR(
            loom_aie4_run_writer(request, job, workers, fifo, &valid));
        if (!valid) {
          return iree_ok_status();
        }
      }
      IREE_RETURN_IF_ERROR(
          loom_aie4_install_workers(job, count, placements, NULL));
    }
  } else {
    IREE_RETURN_IF_ERROR(loom_aie4_close_circuits(job));
  }
  // Keep launch, DONE and teardown together. A group starts only after
  // installation and joins before any resources can be reused. On local
  // circuits every consumer is already DONE when its sender is reset.
  crosses_columns |= east != 0;
  const uint32_t barriers =
      job->participants && (!job->column_begin || crosses_columns)
          ? 1 + (count > 1) + crosses_columns
          : 0;
  const bool join = barriers != 0;
  for (uint32_t c = 0; c < controllers; ++c) {
    const uint32_t bytes = core_bytes[c] + barriers * AIE4_REMOTE_BARRIER_BYTES;
    if (fifos.count) {
      if (plans[c].lists) {
        IREE_RETURN_IF_ERROR(loom_aie4_start_lists(&job->controllers[c].page,
                                                   &fifos, plans[c].lists));
      }
      IREE_RETURN_IF_ERROR(loom_aie4_start_fifos(&job->controllers[c], &fifos,
                                                 &plans[c], bytes));
    } else {
      IREE_RETURN_IF_ERROR(
          loom_aie4_reserve(&job->controllers[c].page, bytes, 0));
    }
  }
  if (count > 1 && join) {
    IREE_RETURN_IF_ERROR(loom_aie4_synchronize(job));
  }
  for (uint32_t i = 0; i < count; ++i) {
    loom_aie4_masked(&job->controllers[placements[i].controller].page,
                     AIE4_MASK_WRITE32, placements[i].base + AIE4_CORE_CONTROL,
                     AIE4_CORE_ENABLE, AIE4_CORE_ENABLE);
  }
  for (uint32_t i = 0; i < count; ++i) {
    loom_aie4_masked(&job->controllers[placements[i].controller].page,
                     AIE4_MASK_POLL32, placements[i].base + AIE4_CORE_STATUS,
                     AIE4_CORE_DONE, AIE4_CORE_DONE);
  }
  // Remote consumers must also finish before the sender can be reset.
  if (crosses_columns) {
    IREE_RETURN_IF_ERROR(loom_aie4_synchronize(job));
  }
  if (fifos.count) {
    for (uint32_t c = 0; c < controllers; ++c) {
      if (plans[c].lists) {
        loom_aie4_join_lists(&job->controllers[c].page, &fifos, plans[c].lists);
      }
      loom_aie4_finish_fifos(&job->controllers[c], &fifos, &plans[c]);
    }
  }
  for (uint32_t i = 0; i < count; ++i) {
    loom_aie4_reset_core(&job->controllers[placements[i].controller].page,
                         placements[i].base);
  }
  for (uint32_t c = 0; c < controllers; ++c) {
    if (plans[c].lists) {
      IREE_RETURN_IF_ERROR(loom_aie4_stop_lists(&job->controllers[c].page,
                                                &fifos, plans[c].lists));
    }
  }
  if (join) {
    IREE_RETURN_IF_ERROR(loom_aie4_synchronize(job));
  }
  if (fifos.column_masks[1]) {
    return loom_aie4_column_transfers(request, job, first, &fifos, 1,
                                      out_valid);
  }
  *out_valid = true;
  return iree_ok_status();
}

iree_status_t loom_aie4_build_controller(
    const loom_target_emit_request_t* request,
    const loom_xdna_array_family_t* family, uint32_t controller_count,
    loom_aie4_workers_t* workers, const loom_xdna_entry_t* entry,
    loom_aie4_program_t* program, bool* out_valid) {
  *out_valid = false;
  *program = (loom_aie4_program_t){.controller_count = controller_count};
  iree_arena_allocator_t* arena = request->scratch_arena;
  const loom_op_t* function = entry->function_op;
  const loom_xdna_array_abi_layout_t layout =
      loom_xdna_array_abi_layout_from_verified(function);
  program->binding_count = layout.binding_slot_count;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, program->binding_count,
                                                 sizeof(*program->bindings),
                                                 (void**)&program->bindings));
  if (program->binding_count) {
    memset(program->bindings, 0,
           program->binding_count * sizeof(*program->bindings));
  }
  loom_aie4_array_builder_t job = {
      .program = program,
      .arena = arena,
      .participants =
          controller_count > 1
              ? iree_xdna_elf_column_controller_mask(controller_count)
              : 0,
      .binding_limit = layout.has_binding_slot_count
                           ? layout.binding_slot_count
                           : LOOM_XDNA_ARRAY_MAX_BINDING_SLOT_COUNT,
      .binding_capacity = program->binding_count};
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, controller_count, sizeof(*program->controllers),
      (void**)&program->controllers));
  for (uint32_t c = 0; c < controller_count; ++c) {
    loom_aie4_page_builder_t* page = &job.controllers[c].page;
    page->arena = arena;
    page->program = &program->controllers[c];
    *page->program = (loom_aie4_controller_program_t){0};
    page->text_size = AIE4_PREFIX_BYTES;
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(arena, AIE4_PAGE_BYTES, (void**)&page->bytes));
  }
  const loom_region_t* region = loom_low_func_def_body(function);
  const loom_block_t* block = loom_region_const_entry_block(region);
  if (region->block_count != 1) {
    return loom_aie4_reject(request, function,
                            IREE_SV("a straight-line AIE4 array program"));
  }
  IREE_ASSERT_LE(family->column_count * family->dma_channels_per_column[0], 64);
  IREE_ASSERT_LE(family->column_count * family->dma_channels_per_column[1], 64);
  // Paths from column SRAM to the successive cores cross 2, 3, 4 and 5
  // switches. Each live shim channel adds at most one edge. This bounds a
  // column at 48 local edges and also covers six standalone paths of six
  // edges. A branched input may additionally cross the whole partition.
  const uint32_t core_switches =
      LOOM_AIE4_COMPUTE_ROWS * (LOOM_AIE4_COMPUTE_ROWS + 3) / 2;
  const uint32_t span = family->column_count - 1;
  const uint32_t column_edges =
      core_switches * LOOM_AIE4_CORE_STREAM_LIMIT + LOOM_AIE4_SHIM_SENDERS +
      LOOM_AIE4_SHIM_RECEIVERS +
      LOOM_AIE4_COMPUTE_ROWS * LOOM_AIE4_CORE_RECEIVERS * span;
  const uint32_t edges =
      (uint32_t)iree_min((uint64_t)block->op_count * (family->row_count + span),
                         family->column_count * column_edges);
  IREE_RETURN_IF_ERROR(loom_xdna_array_route_builder_initialize(
      family, edges, arena, &job.routes));
  for (const loom_op_t* op = block->first_op; op; op = op->next_op) {
    if (loom_low_return_isa(op)) {
      continue;
    }
    if (!loom_low_op_isa(op)) {
      return loom_aie4_reject(request, op,
                              IREE_SV("a finite AIE4 controller instruction"));
    }
    if (loom_low_op_descriptor(op) ==
        AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_COLUMN_BEGIN) {
      if (job.column_begin) {
        return loom_aie4_reject(request, op,
                                IREE_SV("unnested column regions"));
      }
      job.column_begin = op;
      continue;
    }
    if (loom_low_op_descriptor(op) ==
        AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_COLUMN_END) {
      if (!job.column_begin) {
        return loom_aie4_reject(request, op,
                                IREE_SV("a matching column.begin"));
      }
      job.column_begin = NULL;
      IREE_RETURN_IF_ERROR(loom_aie4_synchronize(&job));
      continue;
    }
    if (loom_aie4_is_fifo(op)) {
      return loom_aie4_reject(request, op,
                              IREE_SV("a program.run to own each FIFO"));
    }
    if (loom_low_op_descriptor(op) ==
        AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_PIECE) {
      return loom_aie4_reject(request, op,
                              IREE_SV("a FIFO chain to own each piece"));
    }
    if (loom_low_op_descriptor(op) ==
        AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_ADDRESS) {
      return loom_aie4_reject(request, op,
                              IREE_SV("program.address after its program.run "
                                      "and before any FIFO declarations"));
    }
    if (loom_low_op_descriptor(op) ==
            AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_RUN ||
        loom_low_op_descriptor(op) ==
            AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_GROUP) {
      bool valid = false;
      IREE_RETURN_IF_ERROR(
          loom_aie4_run_workers(request, &job, workers, &op, &valid));
      if (!valid) {
        return iree_ok_status();
      }
      continue;
    }
    bool valid = false;
    IREE_RETURN_IF_ERROR(loom_aie4_run_transfers(request, &job, &op, &valid));
    if (!valid) {
      return iree_ok_status();
    }
  }
  if (job.column_begin) {
    return loom_aie4_reject(request, job.column_begin,
                            IREE_SV("a matching column.end"));
  }
  IREE_RETURN_IF_ERROR(loom_aie4_close_circuits(&job));
  for (uint32_t c = 0; c < controller_count; ++c) {
    IREE_RETURN_IF_ERROR(loom_aie4_seal(&job.controllers[c].page));
    const loom_aie4_controller_program_t* column = &program->controllers[c];
    program->page_count += column->page_count;
    program->stride_pages = iree_max(program->stride_pages, column->page_count);
    program->relocation_count += column->relocation_count;
  }
  *out_valid = true;
  return iree_ok_status();
}
