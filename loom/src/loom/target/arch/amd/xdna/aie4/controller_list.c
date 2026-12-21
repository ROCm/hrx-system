// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/controller_list.h"

#include "loom/ops/low/ops.h"
#include "loom/target/arch/amd/xdna/aie4/array_descriptors.h"

static const loom_aie4_endpoint_t* loom_aie4_external_endpoint(
    const loom_aie4_fifo_t* fifo) {
  const loom_aie4_transfer_t* external =
      fifo->relay ? &fifo->relay->transfer : &fifo->transfer;
  return &external->endpoints[!fifo->ingress];
}

// Unit conversion is exact. The bound counts whole steps, so dividing
// out the power of two and multiplying by the inverse of the odd factor
// modulo 2^32 replaces an integer division in every task.
static uint32_t loom_aie4_step_inverse(uint32_t unit, uint32_t* out_shift) {
  const uint32_t shift = iree_math_count_trailing_zeros_u32(unit);
  const uint32_t odd = unit >> shift;
  uint32_t inverse = 1;
  for (uint32_t i = 0; i < 5; ++i) {
    inverse *= 2u - odd * inverse;
  }
  *out_shift = 0u - shift;
  return inverse;
}

static void loom_aie4_length_scale(uint32_t unit, uint32_t words,
                                   uint32_t row_runs, uint32_t* arguments) {
  if (!unit || (!row_runs && unit == words)) {
    arguments[AIE4_LIST_LENGTH_SCALE] = 1;
    return;
  }
  const uint32_t inverse =
      loom_aie4_step_inverse(unit, &arguments[AIE4_LIST_LENGTH_SHIFT]);
  arguments[AIE4_LIST_LENGTH_SCALE] = inverse * words;
  if (row_runs) {
    arguments[AIE4_LIST_WRAP_SCALE] =
        inverse * (row_runs << LOOM_AIE4_SHIM_WRAP_BITS);
  }
}

iree_string_view_t loom_aie4_plan_repeat(const loom_xdna_array_family_t* family,
                                         const loom_aie4_fifo_t* fifo,
                                         loom_xdna_tile_coordinate_t* out_tile,
                                         uint32_t* out_arguments) {
  const loom_aie4_endpoint_t* shim = loom_aie4_external_endpoint(fifo);
  const loom_named_attr_slice_t attributes = loom_low_op_attrs(fifo->limit);
#define VALUE(name) loom_aie4_array_array_fifo_limit_value_##name(attributes)
  const uint32_t row = (uint32_t)VALUE(row).i64;
  if (VALUE(column).i64 != shim->tile.column || row < 2 ||
      row >= family->row_count || VALUE(program).kind != LOOM_ATTR_SYMBOL) {
    return IREE_SV("a task writer and selector core in the issuing column");
  }
  const loom_xdna_tile_coordinate_t tile = {shim->tile.column, (uint16_t)row};
  const loom_xdna_tile_memory_facts_t* core =
      &loom_xdna_array_tile_facts(family, tile)->memory;
  const uint32_t tail = core->local_capacity - AIE4_LIST_ARGUMENT_BYTES;
  const uint32_t offset = (uint32_t)VALUE(limit).i64;
  const uint32_t unit = (uint32_t)VALUE(unit).i64;
#undef VALUE
  if ((offset & 3u) || offset >= tail || !unit ||
      shim->repeats >= LOOM_AIE4_TASK_REPEAT_LIMIT ||
      (uint64_t)unit * (shim->repeats + 1u) > UINT32_MAX) {
    return IREE_SV("a core word counting whole records within one shim task");
  }
  const uint32_t scratch = loom_xdna_array_tile_address(
      family, tile, core->data_configuration_offset + tail);
  // A shim task encodes (visits - 1) above the descriptor number. Fold
  // the field shift into the unit conversion and the bias into the slot.
  out_arguments[AIE4_REPEAT_LENGTH] = core->local_load_base + offset;
  out_arguments[AIE4_REPEAT_SCALE] =
      loom_aie4_step_inverse(unit, &out_arguments[AIE4_REPEAT_SHIFT]) << 16;
  out_arguments[AIE4_REPEAT_FIRST_SLOT] = 0xffff0000u | shim->slot;
  out_arguments[AIE4_REPEAT_SCRATCH] = scratch;
  out_arguments[AIE4_REPEAT_QUEUE_DELTA] =
      shim->base + shim->engine.control + 4u - scratch;
  *out_tile = tile;
  return iree_string_view_empty();
}

void loom_aie4_issue_repeat(loom_aie4_page_builder_t* page, uint32_t scratch) {
  // The worker returned the write destination and value in argument words
  // zero and one. An empty traversal targets scratch and never kicks the DMA.
  loom_aie4_word(page, AIE4_READ32);
  loom_aie4_word(page, scratch);
  loom_aie4_word(page, AIE4_READ32 | (1u << 16));
  loom_aie4_word(page, scratch + 4u);
  loom_aie4_word(page, AIE4_WRITE32_D | (1u << 16));
  loom_aie4_word(page, 0);
  loom_aie4_word(page, 1);
}

static bool loom_aie4_list_field(uint32_t limit, uint32_t segments,
                                 uint32_t offset, uint32_t stride,
                                 uint32_t width) {
  return !((offset | stride) & 3u) &&
         offset + (uint64_t)(segments - 1) * stride + width <= limit;
}

iree_string_view_t loom_aie4_plan_list(const loom_module_t* module,
                                       const loom_xdna_array_family_t* family,
                                       const loom_op_t* op, uint32_t column,
                                       uint64_t external, uint32_t period,
                                       uint32_t stride, uint64_t records,
                                       loom_aie4_fifo_t* fifo) {
  const loom_named_attr_slice_t attributes = loom_low_op_attrs(op);
#define FIELD(name) loom_aie4_array_array_fifo_load_list_##name(attributes)
#define VALUE(name) ((uint32_t)FIELD(value_##name).i64)
  const uint32_t row = VALUE(row);
  if (VALUE(column) != column || row < 2 || row >= family->row_count ||
      FIELD(value_program).kind != LOOM_ATTR_SYMBOL) {
    return IREE_SV("a task writer and selector core in the issuing column");
  }
  const loom_xdna_tile_coordinate_t tile = {(uint16_t)column, (uint16_t)row};
  const loom_xdna_tile_coordinate_t sram = {(uint16_t)column, 1};
  const loom_xdna_dma_facts_t* shim =
      &loom_xdna_array_tile_facts(
           family, (loom_xdna_tile_coordinate_t){(uint16_t)column, 0})
           ->dma;
  const loom_xdna_tile_memory_facts_t* core =
      &loom_xdna_array_tile_facts(family, tile)->memory;
  const loom_xdna_tile_memory_facts_t* memory =
      &loom_xdna_array_tile_facts(family, sram)->memory;
  const uint32_t length = fifo->transfer.remaining;
  const uint64_t words = (uint64_t)period * (length / 4);
  const uint32_t unit = VALUE(unit);
  const uint32_t step = VALUE(step);
  if (records / period > AIE4_LIST_MAX_SEGMENTS) {
    return IREE_SV("a segment count fitting the column DMA list");
  }
  loom_aie4_shim_task_t* task = &fifo->transfer.origin.shim;
  loom_aie4_segment_t segment;
  const iree_string_view_t reason =
      loom_aie4_plan_segment(module, op, shim, external, length, period, stride,
                             LOOM_AIE4_INDEX_LIST, task, &segment);
  if (!iree_string_view_is_empty(reason)) {
    return reason;
  }
  const uint32_t rows = segment.rows;
  const uint32_t group = segment.group;
  const bool pitched = rows > 1;
  const uint32_t width = VALUE(width);
  const uint32_t segments = (uint32_t)(records / period);
  const uint32_t limit = core->local_capacity - AIE4_LIST_ARGUMENT_BYTES;
  if ((width && width != 4 && width != 8) ||
      (step && (!loom_aie4_list_field(limit, 1, VALUE(count), 0, 4) ||
                segments > UINT32_MAX / step)) ||
      (width && !loom_aie4_list_field(limit, segments, VALUE(offset),
                                      VALUE(stride), width)) ||
      (unit && (!loom_aie4_list_field(limit, segments, VALUE(limit),
                                      VALUE(limit_stride), 4) ||
                period / rows > UINT32_MAX / unit))) {
    return IREE_SV("bounded aligned selectors below the task writer arguments");
  }
  const uint32_t offset = (uint32_t)FIELD(via_offset).i64;
  const uint32_t bytes =
      loom_aie4_task_list_bytes(segments, pitched ? AIE4_LIST_PITCHED : 0);
  if ((offset & 3u) || offset > memory->local_capacity - bytes) {
    return IREE_SV("private task list storage in column SRAM");
  }
  const uint32_t base = loom_xdna_array_tile_address(
      family, tile, core->data_configuration_offset);
  const uint32_t local = core->local_load_base;
  loom_aie4_list_t* list = fifo->list;
  *list = (loom_aie4_list_t){
      .op = op,
      .tile = tile,
      .column_base = loom_xdna_array_tile_address(family, sram, 0),
      .argument_base = base + limit,
      .bound = step ? base + VALUE(count) : 0,
      .start = (memory->local_load_base + offset) / 4,
      .capacity = (uint16_t)(segments + AIE4_LIST_DEPTH),
      .words = AIE4_LIST_TASK_WORDS + pitched,
      .arguments = {
          [AIE4_LIST_BOUND] = segments,
          [AIE4_LIST_STEP] = step ? step : 1,
          [AIE4_LIST_OFFSETS] =
              local + (width ? VALUE(offset) : limit + 4 * AIE4_LIST_ZERO),
          [AIE4_LIST_OFFSET_STRIDE] = width ? VALUE(stride) : 0,
          [AIE4_LIST_LENGTHS] =
              local + (unit ? VALUE(limit) : limit + 4 * AIE4_LIST_FULL_LENGTH),
          [AIE4_LIST_LENGTH_STRIDE] = unit ? VALUE(limit_stride) : 0,
          [AIE4_LIST_FULL_LENGTH] = (uint32_t)words,
      }};
  const uint32_t group_words = length / 4 * group;
  loom_aie4_length_scale(unit * group, group_words * rows,
                         pitched ? group_words / task->wraps[0] : 0,
                         list->arguments);
  fifo->index.segments = AIE4_LIST_SLOTS;
#undef VALUE
#undef FIELD
  return iree_string_view_empty();
}

enum {
  // Two physical switches separated by one bank aperture. Requests from
  // either bank terminate at the single shim control master.
  AIE4_BANK_BYTES = 0x40000,
  AIE4_REQUEST_CHANNELS = 5,
  AIE4_TOKEN_CHANNELS = 4,
  AIE4_CONTROL_MASTER = 1u,
  AIE4_REQUEST_LINK = 2u,
  AIE4_TOKEN_LINK = 4u,
};

// Register offsets in one switch bank. Configuration words are consecutive
// within each port family. Each packet input has four consecutive rule slots.
enum {
  AIE4_SHIM_CONTROL_OUTPUT = 0x8038,
  AIE4_SHIM_NORTH_INPUT = 0x8064,
  AIE4_SHIM_NORTH_RULES = 0x8110,
  AIE4_SHIM_NARROW_NORTH = 0x8198,
  AIE4_SHIM_NARROW_RESPONSE = 0x81b0,
  AIE4_MEMORY_DMA_OUTPUT = 0x20000,
  AIE4_MEMORY_SOUTH_OUTPUT = 0x20014,
  AIE4_MEMORY_DMA_INPUT = 0x20040,
  AIE4_MEMORY_FROM_NARROW = 0x2007c,
  AIE4_MEMORY_DMA_RULES = 0x20080,
  AIE4_MEMORY_NARROW_RULES = 0x20170,
  AIE4_MEMORY_TO_WIDE = 0x201b0,
  AIE4_MEMORY_NARROW_SOUTH = 0x201c8,
  AIE4_PACKET_RULE_BYTES = 4 * 4,
  AIE4_REQUEST_LANE = 1,
};

// A bank has two lanes down to the shim. Senders 1, 3 and 4 reach
// its second lane. Reserve that lane for requests, leaving a payload
// path to each of the two shim receivers.
// Sender 4 has the least northbound connectivity. Assign it first so
// column replay can take any of the eight fully connected senders.
bool loom_aie4_reserve_requests(loom_xdna_array_route_builder_t* routes,
                                uint64_t* senders, loom_aie4_fifos_t* fifos) {
  static const uint8_t kSenders[] = {4, 1, 3};
  uint8_t counts[LOOM_AIE4_COLUMN_LIMIT] = {0};
  for (uint64_t mask = fifos->lists; mask; mask &= mask - 1) {
    loom_aie4_list_t* list =
        fifos->members[iree_math_count_trailing_zeros_u64(mask)].list;
    const uint16_t column = list->tile.column;
    const uint8_t index = counts[column]++;
    const uint8_t bank = index % LOOM_AIE4_SHIM_POOLS;
    const uint8_t slot = index / LOOM_AIE4_SHIM_POOLS;
    if (slot >= IREE_ARRAYSIZE(kSenders)) {
      return false;
    }
    list->sender = bank * AIE4_REQUEST_CHANNELS + kSenders[slot];
    if (!index) {
      list->paths |= AIE4_CONTROL_MASTER;
    }
    if (!slot) {
      list->paths |= AIE4_REQUEST_LINK;
      routes->link_channels.southbound[column] |=
          1u << (2 * bank + AIE4_REQUEST_LANE);
    }
    const loom_xdna_tile_coordinate_t tile = {column, 1};
    *senders |= UINT64_C(1) << loom_xdna_array_dma_channel_index(
                    routes->family, tile,
                    LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM, list->sender);
  }
  return true;
}

bool loom_aie4_connect_lists(const loom_xdna_array_family_t* family,
                             uint64_t busy, loom_aie4_fifos_t* fifos) {
  uint8_t active[LOOM_AIE4_COLUMN_LIMIT] = {0};
  for (uint64_t mask = fifos->lists; mask; mask &= mask - 1) {
    loom_aie4_fifo_t* fifo =
        &fifos->members[iree_math_count_trailing_zeros_u64(mask)];
    loom_aie4_list_t* list = fifo->list;
    const loom_aie4_endpoint_t* shim = loom_aie4_external_endpoint(fifo);
    const uint16_t column = shim->tile.column;
    const loom_xdna_tile_coordinate_t tile = {column, 1};
    const uint32_t bank = shim->engine.pool_base / AIE4_BANK_BYTES;
    const iree_host_size_t base = loom_xdna_array_dma_channel_index(
        family, tile, LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY, 0);
    const uint32_t mask_per_bank = (1u << AIE4_TOKEN_CHANNELS) - 1;
    const uint32_t tokens = (uint32_t)(~busy >> base) &
                            (mask_per_bank << (AIE4_TOKEN_CHANNELS * bank));
    if (!tokens || fifos->next_lock[column] ==
                       loom_xdna_array_tile_facts(family, tile)->lock_count) {
      return false;
    }
    list->lock = fifos->next_lock[column]++;
    list->receiver = (uint8_t)iree_math_count_trailing_zeros_u32(tokens);
    busy |= UINT64_C(1) << (base + list->receiver);
    if (!(active[column] & (1u << bank))) {
      list->paths |= AIE4_TOKEN_LINK;
      active[column] |= 1u << bank;
    }
    const uint32_t first =
        (shim->engine.pool_base + AIE4_COLUMN_BD_BYTES * shim->slot) / 4;
    list->arguments[AIE4_LIST_DESCRIPTOR] =
        first | ((uint32_t)(list->words - 4) << 21);
    list->arguments[AIE4_LIST_QUEUE] = (shim->engine.control + 4) / 4;
    list->arguments[AIE4_LIST_FIRST_SLOT] = (1u << 31) | shim->slot;
    list->arguments[AIE4_LIST_MARKER] =
        first + AIE4_LIST_DEPTH * (AIE4_COLUMN_BD_BYTES / 4) + 2;
  }
  return true;
}

static loom_aie4_dma_engine_t loom_aie4_memory_receiver(uint8_t channel) {
  return loom_aie4_dma_engine(LOOM_XDNA_TILE_KIND_MEMORY,
                              LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY,
                              channel);
}

static loom_aie4_dma_engine_t loom_aie4_memory_sender(uint8_t channel) {
  return loom_aie4_dma_engine(LOOM_XDNA_TILE_KIND_MEMORY,
                              LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM,
                              channel);
}

iree_status_t loom_aie4_receive_list(loom_aie4_controller_t* job,
                                     const loom_aie4_fifo_t* fifo,
                                     uint32_t channel) {
  const loom_aie4_list_t* list = fifo->list;
  const loom_aie4_endpoint_t* shim = loom_aie4_external_endpoint(fifo);
  const loom_aie4_dma_engine_t engine = loom_aie4_memory_receiver(channel);
  loom_aie4_page_builder_t* page = &job->page;
  const uint32_t bytes = AIE4_COLUMN_BD_BYTES + AIE4_LIST_ARGUMENT_BYTES;
  IREE_RETURN_IF_ERROR(loom_aie4_reserve_addresses(job, 1));
  // Include the writer's enable/DONE/reset and receiver's idle/mode writes.
  IREE_RETURN_IF_ERROR(loom_aie4_reserve(page, 4 + 20 + 24 + 64 + 28,
                                         2 * AIE4_UC_DMA_BD_BYTES + bytes));
  loom_aie4_chain_t chain = loom_aie4_begin_chain(page, 2, bytes);
  loom_aie4_bind_origin(job, chain.offset, &fifo->transfer.origin,
                        &shim->facts->dma);
  uint8_t* record = loom_aie4_next_image(&chain, list->argument_base,
                                         AIE4_LIST_ARGUMENT_BYTES);
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(list->arguments); ++i) {
    iree_unaligned_store_le_u32(record + 4 * i, list->arguments[i]);
  }
  uint8_t* bd = loom_aie4_next_image(
      &chain, list->column_base + engine.pool_base, 11 * 4);
  iree_unaligned_store_le_u32(bd, list->start);
  iree_unaligned_store_le_u32(bd + 4, list->words * list->capacity);
  iree_unaligned_store_le_u32(
      bd + 8, (AIE4_MEMORY_LOCK_WINDOW << 20) | (AIE4_MEMORY_LOCK_WINDOW << 1));
  loom_aie4_issue_chain(page, &chain);
  if (list->bound) {
    loom_aie4_word(page, AIE4_READ32);
    loom_aie4_word(page, list->bound);
    loom_aie4_word(page, AIE4_WRITE32_D);
    loom_aie4_word(page, list->argument_base + 4 * AIE4_LIST_BOUND);
    loom_aie4_word(page, 0);
  }
  const uint32_t control = list->column_base + engine.control;
  loom_aie4_write(page, control, 1u << 16);  // Finish on TLAST.
  loom_aie4_write(page, control + 4, 0);
  return iree_ok_status();
}

void loom_aie4_join_list_writer(loom_aie4_page_builder_t* page,
                                const loom_aie4_list_t* list,
                                uint32_t channel) {
  const loom_aie4_dma_engine_t engine = loom_aie4_memory_receiver(channel);
  loom_aie4_join_engine(page, list->column_base, engine);
  loom_aie4_write(page, list->column_base + engine.control, 0);
}

// Control requests preserve their routing header through the memory
// switch. Only the single shim control master strips it. Completion
// tokens take the narrow return path and select one private receiver by
// packet ID. All four arbiters (request/return on each bank) are distinct.
static void loom_aie4_list_paths(loom_aie4_page_builder_t* page,
                                 const loom_aie4_list_t* list, uint32_t shim,
                                 bool enable) {
  const uint32_t circuit = 1u << 31;
  const uint32_t packet = 3u << 30;
  const uint32_t exact_id = (31u << 16) | (1u << 8);
  const uint32_t drop_header = 1u << 7;
  const uint32_t first_output = 1u << 3;
  const uint32_t origin = list->sender / AIE4_REQUEST_CHANNELS;
  const uint32_t sender = list->sender % AIE4_REQUEST_CHANNELS;
  const uint32_t lane = AIE4_REQUEST_LANE;
  const uint32_t request_switch = list->column_base + origin * AIE4_BANK_BYTES;
  const uint32_t request_arbiter = 3 * origin;
  if (list->paths & AIE4_CONTROL_MASTER) {
    loom_aie4_write(page, shim + AIE4_SHIM_CONTROL_OUTPUT,
                    enable ? packet | drop_header | first_output : 0);
  }
  if (list->paths & AIE4_REQUEST_LINK) {
    const uint32_t north = shim + origin * AIE4_BANK_BYTES;
    loom_aie4_write(
        page, north + AIE4_SHIM_NORTH_RULES + AIE4_PACKET_RULE_BYTES * lane,
        enable ? exact_id : 0);
    loom_aie4_write(page, north + AIE4_SHIM_NORTH_INPUT + 4 * lane,
                    enable ? packet : circuit);
    loom_aie4_write(page, request_switch + AIE4_MEMORY_SOUTH_OUTPUT + 4 * lane,
                    enable ? packet | first_output | request_arbiter : 0);
  }
  loom_aie4_write(
      page,
      request_switch + AIE4_MEMORY_DMA_RULES + AIE4_PACKET_RULE_BYTES * sender,
      enable ? exact_id | request_arbiter : 0);
  loom_aie4_write(page, request_switch + AIE4_MEMORY_DMA_INPUT + 4 * sender,
                  enable ? packet : circuit);

  const uint32_t bank = list->receiver / AIE4_TOKEN_CHANNELS;
  const uint32_t receiver = list->receiver % AIE4_TOKEN_CHANNELS;
  const uint32_t token_switch = list->column_base + bank * AIE4_BANK_BYTES;
  const uint32_t token_arbiter = 1 + bank;
  const uint32_t filters = token_switch + AIE4_MEMORY_NARROW_RULES;
  if (list->paths & AIE4_TOKEN_LINK) {
    const uint32_t south = shim + bank * AIE4_BANK_BYTES;
    // The shim response inputs have selectors 0 and 1. The corresponding
    // memory south inputs have selectors 4 and 5 on the narrow switch.
    loom_aie4_write(page, south + AIE4_SHIM_NARROW_RESPONSE,
                    enable ? circuit : 0);
    loom_aie4_write(page, south + AIE4_SHIM_NARROW_NORTH,
                    enable ? circuit | bank : 0);
    loom_aie4_write(page, token_switch + AIE4_MEMORY_NARROW_SOUTH,
                    enable ? circuit : 0);
    loom_aie4_write(page, token_switch + AIE4_MEMORY_TO_WIDE,
                    enable ? circuit | (4 + bank) : 0);
    loom_aie4_write(page, token_switch + AIE4_MEMORY_FROM_NARROW,
                    enable ? packet : 0);
    if (enable) {
      for (uint32_t j = 0; j < AIE4_TOKEN_CHANNELS; ++j) {
        loom_aie4_write(page, filters + 4 * j, 0);
      }
    }
  }
  loom_aie4_write(page, filters + 4 * receiver,
                  enable ? ((receiver + 1) << 24) | exact_id | (receiver << 4) |
                               token_arbiter
                         : 0);
  loom_aie4_write(
      page, token_switch + AIE4_MEMORY_DMA_OUTPUT + 4 * receiver,
      enable ? packet | (first_output << receiver) | token_arbiter : 0);
}

enum {
  // One control master, three carrier writes, two sender writes, five
  // narrow-link writes, four inherited filters and two receiver writes.
  AIE4_LIST_PATH_BYTES = (1 + 3 + 2 + 5 + AIE4_TOKEN_CHANNELS + 2) * 12,
};

static iree_status_t loom_aie4_install_list(loom_aie4_page_builder_t* page,
                                            const loom_aie4_fifo_t* fifo) {
  const loom_aie4_list_t* list = fifo->list;
  const loom_aie4_endpoint_t* shim = loom_aie4_external_endpoint(fifo);
  const uint32_t memory = list->column_base;
  const loom_aie4_dma_engine_t tx = loom_aie4_memory_sender(list->sender);
  const loom_aie4_dma_engine_t rx = loom_aie4_memory_receiver(list->receiver);
  const uint32_t stripes =
      iree_host_size_ceil_div(list->capacity, AIE4_LIST_ITERATIONS);
  const uint32_t count = AIE4_LIST_DEPTH + 1 + stripes;
  IREE_RETURN_IF_ERROR(
      loom_aie4_reserve(page, AIE4_LIST_PATH_BYTES + 5 * 12 + 4,
                        count * (AIE4_UC_DMA_BD_BYTES + AIE4_COLUMN_BD_BYTES)));
  loom_aie4_list_paths(page, list, shim->base, true);
  const uint32_t id = list->receiver % AIE4_TOKEN_CHANNELS + 1u;
  loom_aie4_write(page, shim->base + shim->engine.control, id << 8);
  loom_aie4_write(page, shim->base + 4 * list->arguments[AIE4_LIST_MARKER], 0);
  loom_aie4_write(
      page, memory + AIE4_MEMORY_LOCK_BASE + AIE4_LOCK_STRIDE * list->lock,
      AIE4_LIST_DEPTH);
  loom_aie4_write(page, memory + rx.control, 0);
  loom_aie4_write(page, memory + tx.control, 0);
  loom_aie4_chain_t chain =
      loom_aie4_begin_chain(page, count, count * AIE4_COLUMN_BD_BYTES);
  for (uint32_t i = 0; i < AIE4_LIST_DEPTH; ++i) {
    const uint32_t destination = shim->base + shim->engine.pool_base +
                                 AIE4_COLUMN_BD_BYTES * (shim->slot + i);
    uint8_t* bd = loom_aie4_next_image(&chain, destination, 9 * 4);
    loom_aie4_shim_dimensions(bd, &fifo->transfer.origin.shim, 0);
  }

  // Each token increments the same lock that the sender decrements.
  // Token contents go to one word beyond the last possible packet.
  const uint32_t lock = AIE4_MEMORY_LOCK_WINDOW + list->lock;
  const uint32_t locks = (lock << 20) | (lock << 1);
  uint8_t* token = loom_aie4_next_image(&chain, memory + rx.pool_base, 11 * 4);
  iree_unaligned_store_le_u32(token, loom_aie4_list_token_word(list));
  iree_unaligned_store_le_u32(token + 4, 1);
  iree_unaligned_store_le_u32(token + 8, locks | (1u << 11));
  iree_unaligned_store_le_u32(token + 40, 1u << 26);

  // Task i belongs to BD i % stripes. Each BD advances independently by
  // a full stripe on every visit and blocks before reading without credit.
  for (uint32_t i = 0; i < stripes; ++i) {
    const uint32_t destination =
        memory + tx.pool_base + AIE4_COLUMN_BD_BYTES * i;
    const uint32_t next = i + 1 == stripes ? 0 : i + 1;
    uint8_t* bd = loom_aie4_next_image(&chain, destination, 11 * 4);
    iree_unaligned_store_le_u32(bd, list->start + i * list->words);
    iree_unaligned_store_le_u32(bd + 4, (127u << 25) | list->words);
    iree_unaligned_store_le_u32(bd + 8, locks | 1);
    iree_unaligned_store_le_u32(bd + 24, stripes * list->words);
    iree_unaligned_store_le_u32(bd + 28, 1u << 21);  // Packet header.
    iree_unaligned_store_le_u32(
        bd + 40, (next << 27) | (1u << 26) | (AIE4_LIST_ITERATIONS - 1));
  }
  loom_aie4_issue_chain(page, &chain);
  return iree_ok_status();
}

iree_status_t loom_aie4_start_lists(loom_aie4_page_builder_t* page,
                                    const loom_aie4_fifos_t* fifos,
                                    uint64_t members) {
  for (uint64_t mask = members; mask; mask &= mask - 1) {
    IREE_RETURN_IF_ERROR(loom_aie4_install_list(
        page, &fifos->members[iree_math_count_trailing_zeros_u64(mask)]));
  }
  IREE_RETURN_IF_ERROR(
      loom_aie4_reserve(page, 24 * iree_math_count_ones_u64(members), 0));
  for (uint64_t mask = members; mask; mask &= mask - 1) {
    const loom_aie4_list_t* list =
        fifos->members[iree_math_count_trailing_zeros_u64(mask)].list;
    const uint32_t memory = list->column_base;
    loom_aie4_write(
        page, memory + loom_aie4_memory_receiver(list->receiver).control + 4,
        0);
    loom_aie4_write(
        page, memory + loom_aie4_memory_sender(list->sender).control + 4, 0);
  }
  return iree_ok_status();
}

void loom_aie4_join_lists(loom_aie4_page_builder_t* page,
                          const loom_aie4_fifos_t* fifos, uint64_t members) {
  for (uint64_t mask = members; mask; mask &= mask - 1) {
    const loom_aie4_fifo_t* fifo =
        &fifos->members[iree_math_count_trailing_zeros_u64(mask)];
    const loom_aie4_endpoint_t* shim = loom_aie4_external_endpoint(fifo);
    const uint32_t marker =
        shim->base + 4 * fifo->list->arguments[AIE4_LIST_MARKER];
    loom_aie4_masked(page, AIE4_MASK_POLL32, marker, 1, 1);
    loom_aie4_join_engine(page, shim->base, shim->engine);
  }
}

iree_status_t loom_aie4_stop_lists(loom_aie4_page_builder_t* page,
                                   const loom_aie4_fifos_t* fifos,
                                   uint64_t members) {
  for (uint64_t mask = members; mask; mask &= mask - 1) {
    const loom_aie4_fifo_t* fifo =
        &fifos->members[iree_math_count_trailing_zeros_u64(mask)];
    const loom_aie4_endpoint_t* shim = loom_aie4_external_endpoint(fifo);
    const loom_aie4_list_t* list = fifo->list;
    IREE_RETURN_IF_ERROR(
        loom_aie4_reserve(page, 2 * 40 + 12 + AIE4_LIST_PATH_BYTES, 0));
    loom_aie4_stop_engine(page, list->column_base,
                          loom_aie4_memory_sender(list->sender));
    loom_aie4_stop_engine(page, list->column_base,
                          loom_aie4_memory_receiver(list->receiver));
    loom_aie4_write(page, shim->base + shim->engine.control, 0);
    loom_aie4_list_paths(page, list, shim->base, false);
  }
  return iree_ok_status();
}
