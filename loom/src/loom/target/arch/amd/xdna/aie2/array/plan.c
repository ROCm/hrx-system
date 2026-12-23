// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/array/plan.h"

#include <string.h>

#include "iree/base/checked_math.h"
#include "iree/base/internal/math.h"
#include "loom/error/parameter.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amd/xdna/aie2/array_descriptors.h"
#include "loom/target/arch/amd/xdna/array/abi_layout.h"
#include "loom/target/arch/amd/xdna/array/registers.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"

enum {
  LOOM_AIE2_CORE_CONTROL_STATUS_OFFSET = 0x32004,
  LOOM_AIE2_CORE_DONE_BIT = 1u << 20,
};

typedef struct loom_aie2_plan_route_cache_entry_t {
  loom_xdna_tile_coordinate_t sender;
  loom_xdna_tile_coordinate_t receiver;
  uint8_t sender_channel;
  uint8_t receiver_channel;
  uint32_t route_first;
  uint32_t route_count;
} loom_aie2_plan_route_cache_entry_t;

typedef struct loom_aie2_plan_builder_t {
  const loom_module_t* module;
  const loom_xdna_array_family_t* family;
  iree_arena_allocator_t* arena;
  iree_diagnostic_emitter_t emitter;
  loom_aie2_array_plan_t* plan;
  iree_host_size_t tile_count;
  // Per-group concurrent resource occupancy, reset at every group.
  uint8_t* group_core_used;
  uint8_t* group_channel_used[2];
  uint16_t* group_tile_direction_descriptors;
  uint16_t* group_tile_descriptors;
  // Reusable routing path keys across serial groups.
  struct loom_aie2_plan_route_cache_entry_t* route_cache;
  iree_host_size_t route_cache_capacity;
  iree_host_size_t route_cache_count;
  iree_host_size_t binding_capacity;
  uint32_t binding_limit;
} loom_aie2_plan_builder_t;

static iree_status_t loom_aie2_plan_reject(loom_aie2_plan_builder_t* builder,
                                           const loom_op_t* op,
                                           iree_string_view_t requirement) {
  const loom_diagnostic_param_t params[] = {loom_param_string(requirement)};
  const loom_diagnostic_emission_t emission = {
      .module = builder->module,
      .op = op,
      .error = LOOM_ERR_XDNA_051,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params),
  };
  IREE_RETURN_IF_ERROR(iree_diagnostic_emit(builder->emitter, &emission));
  return iree_status_from_code(IREE_STATUS_ABORTED);
}

static loom_attribute_t loom_aie2_plan_attr_by_name(
    const loom_module_t* module, loom_named_attr_slice_t attrs,
    const char* name) {
  const iree_string_view_t key = iree_make_cstring_view(name);
  for (iree_host_size_t i = 0; i < attrs.count; ++i) {
    const iree_string_view_t actual =
        loom_string_table_get(&module->strings, attrs.entries[i].name_id);
    if (iree_string_view_equal(actual, key)) {
      return attrs.entries[i].value;
    }
  }
  return loom_attr_absent();
}

static uint64_t loom_aie2_plan_optional_i64(const loom_module_t* module,
                                            loom_named_attr_slice_t attrs,
                                            const char* name,
                                            uint64_t default_value) {
  const loom_attribute_t value =
      loom_aie2_plan_attr_by_name(module, attrs, name);
  return value.kind == LOOM_ATTR_I64 ? (uint64_t)value.i64 : default_value;
}

static iree_status_t loom_aie2_plan_ensure_binding(
    loom_aie2_plan_builder_t* builder, const loom_op_t* op, uint32_t binding,
    uint64_t byte_length, loom_aie2_array_binding_access_t access) {
  if (binding >= builder->binding_limit) {
    return loom_aie2_plan_reject(builder, op,
                                 IREE_SV("an admitted invocation binding "
                                         "ordinal"));
  }
  loom_aie2_array_plan_t* plan = builder->plan;
  if (binding >= plan->binding_count) {
    const uint32_t new_count = binding + 1;
    iree_host_size_t capacity = builder->binding_capacity;
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        builder->arena, plan->binding_count, new_count, sizeof(*plan->bindings),
        &capacity, (void**)&plan->bindings));
    for (uint32_t i = plan->binding_count; i < new_count; ++i) {
      plan->bindings[i] = (loom_aie2_array_binding_plan_t){
          .ordinal = i,
          .kind = LOOM_AIE2_ARRAY_BINDING_KIND_NONE,
      };
    }
    plan->binding_count = new_count;
    builder->binding_capacity = capacity;
  }
  loom_aie2_array_binding_plan_t* row = &plan->bindings[binding];
  row->ordinal = binding;
  row->kind = LOOM_AIE2_ARRAY_BINDING_KIND_BUFFER;
  row->access = (loom_aie2_array_binding_access_t)(row->access | access);
  row->minimum_byte_length = iree_max(row->minimum_byte_length, byte_length);
  row->minimum_alignment = iree_max(row->minimum_alignment, 4);
  return iree_ok_status();
}

static iree_host_size_t loom_aie2_plan_tile_index(
    const loom_aie2_plan_builder_t* builder, loom_xdna_tile_coordinate_t tile) {
  return loom_xdna_array_physical_tile_index(builder->family, tile);
}

static iree_status_t loom_aie2_plan_validate_coordinate(
    loom_aie2_plan_builder_t* builder, const loom_op_t* op, uint32_t column,
    uint32_t row, loom_xdna_tile_coordinate_t* out_tile,
    const loom_xdna_tile_facts_t** out_facts) {
  if (column > UINT16_MAX || row > UINT16_MAX) {
    return loom_aie2_plan_reject(builder, op,
                                 IREE_SV("an admitted NPU1 tile coordinate"));
  }
  const loom_xdna_tile_coordinate_t tile = {(uint16_t)column, (uint16_t)row};
  if (!loom_xdna_array_coordinate_admitted(builder->family, tile)) {
    return loom_aie2_plan_reject(builder, op,
                                 IREE_SV("an admitted NPU1 tile coordinate"));
  }
  *out_tile = tile;
  *out_facts = loom_xdna_array_tile_facts(builder->family, tile);
  return iree_ok_status();
}

static iree_status_t loom_aie2_plan_lock_init(loom_aie2_plan_builder_t* builder,
                                              const loom_op_t* op,
                                              loom_named_attr_slice_t attrs) {
  if (builder->plan->group_count != 0 || builder->plan->action_count != 0) {
    return loom_aie2_plan_reject(
        builder, op,
        IREE_SV("all AIE2 lock initialization before execution groups"));
  }
  const uint32_t column =
      (uint32_t)loom_aie2_array_array_lock_init_column(attrs).i64;
  const uint32_t row = (uint32_t)loom_aie2_array_array_lock_init_row(attrs).i64;
  const uint32_t lock =
      (uint32_t)loom_aie2_array_array_lock_init_lock(attrs).i64;
  const int64_t value = loom_aie2_array_array_lock_init_value(attrs).i64;
  loom_xdna_tile_coordinate_t tile;
  const loom_xdna_tile_facts_t* facts = NULL;
  IREE_RETURN_IF_ERROR(loom_aie2_plan_validate_coordinate(builder, op, column,
                                                          row, &tile, &facts));
  if (lock >= facts->lock_count) {
    return loom_aie2_plan_reject(
        builder, op, IREE_SV("a tile-local NPU1 semaphore identifier"));
  }
  if (value < facts->lock_value_minimum || value > facts->lock_value_maximum) {
    return loom_aie2_plan_reject(
        builder, op, IREE_SV("a semaphore value within the NPU1 lock range"));
  }
  const iree_host_size_t tile_index = loom_aie2_plan_tile_index(builder, tile);
  loom_aie2_array_tile_plan_t* tile_plan = &builder->plan->tiles[tile_index];
  const uint64_t bit = UINT64_C(1) << lock;
  if (tile_plan->initialized_locks > 0 &&
      (tile_plan->initialized_lock_mask & bit)) {
    return loom_aie2_plan_reject(
        builder, op, IREE_SV("one initialization per NPU1 semaphore"));
  }
  tile_plan->initialized_lock_mask |= bit;
  ++tile_plan->initialized_locks;
  loom_aie2_array_plan_t* plan = builder->plan;
  plan->locks[plan->lock_count++] = (loom_aie2_array_lock_plan_t){
      .tile = tile,
      .lock = (uint16_t)lock,
      .value = (int8_t)value,
  };
  return iree_ok_status();
}

static bool loom_aie2_plan_lock_initialized(
    const loom_aie2_plan_builder_t* builder, loom_xdna_tile_coordinate_t tile,
    uint32_t lock) {
  const iree_host_size_t tile_index =
      loom_xdna_array_physical_tile_index(builder->family, tile);
  const loom_aie2_array_tile_plan_t* tile_plan =
      &builder->plan->tiles[tile_index];
  return lock < 64 &&
         (tile_plan->initialized_lock_mask & (UINT64_C(1) << lock)) != 0;
}

static bool loom_aie2_plan_decode_word_dimensions(
    const loom_xdna_dma_facts_t* shim, uint32_t length,
    const uint32_t word_values[6], loom_xdna_dma_dimension_t* out_dimensions,
    uint8_t* out_dimension_count, uint32_t* out_span_byte_length) {
  const uint64_t extent_words = length / 4;
  if (!extent_words) {
    return false;
  }
  const uint64_t max_wrap = (UINT64_C(1) << shim->wrap_bits) - 1;
  const uint64_t max_step = UINT64_C(1) << shim->step_size_bits;
  uint64_t extent = extent_words;
  uint64_t step = 1;
  uint64_t last_word = 0;
  uint8_t dimension_count = 0;
  bool any = false;
  for (uint8_t pair = 0; pair < 3; ++pair) {
    const uint32_t wrap = word_values[2 * pair];
    const uint32_t next_step = word_values[2 * pair + 1];
    if (!wrap && !next_step) {
      for (uint8_t rest = pair + 1; rest < 3; ++rest) {
        if (word_values[2 * rest] || word_values[2 * rest + 1]) {
          return false;
        }
      }
      break;
    }
    any = true;
    if (!wrap || !next_step || wrap > max_wrap || next_step > max_step ||
        !extent || extent % wrap) {
      return false;
    }
    if (dimension_count + 1 >= shim->address_dimension_count + 1) {
      return false;
    }
    out_dimensions[dimension_count++] = (loom_xdna_dma_dimension_t){
        .step_size = (uint32_t)step,
        .wrap = wrap,
    };
    last_word += (uint64_t)(wrap - 1) * step;
    extent /= wrap;
    step = next_step;
  }
  if (any) {
    if (!extent) {
      return false;
    }
    if (dimension_count + 1 > shim->address_dimension_count) {
      return false;
    }
    out_dimensions[dimension_count++] = (loom_xdna_dma_dimension_t){
        .step_size = (uint32_t)step,
        .wrap = 0,
    };
    last_word += (extent - 1) * step;
  } else {
    last_word = extent_words - 1;
  }
  const uint64_t span_bytes = (last_word + 1) * 4;
  if (span_bytes > UINT32_MAX) {
    return false;
  }
  *out_dimension_count = dimension_count;
  *out_span_byte_length = (uint32_t)span_bytes;
  return true;
}

static void loom_aie2_plan_encode_compute_descriptor(
    const loom_xdna_tile_facts_t* tile, uint32_t local_offset, uint32_t length,
    uint16_t acquire_lock, uint16_t release_lock, uint32_t words[8]) {
  memset(words, 0, 8 * sizeof(*words));
  const loom_xdna_dma_facts_t* dma = &tile->dma;
  const uint32_t encoded_length =
      length / dma->transfer_length_granularity - dma->transfer_length_offset;
  const uint32_t encoded_address =
      (local_offset >> dma->address_encoding_shift);
  words[0] =
      loom_xdna_register_field_encode(
          LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD0_BUFFER_LENGTH,
          encoded_length) |
      loom_xdna_register_field_encode(
          LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD0_BASE_ADDRESS,
          encoded_address);
  words[5] =
      loom_xdna_register_field_encode(
          LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_VALID_BD, 1) |
      loom_xdna_register_field_encode(
          LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_LOCK_ACQUIRE_ENABLE,
          1) |
      loom_xdna_register_field_encode(
          LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_LOCK_ACQUIRE_ID,
          acquire_lock) |
      loom_xdna_register_field_encode(
          LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_LOCK_ACQUIRE_VALUE,
          -1) |
      loom_xdna_register_field_encode(
          LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_LOCK_RELEASE_ID,
          release_lock) |
      loom_xdna_register_field_encode(
          LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_LOCK_RELEASE_VALUE,
          1);
}

static void loom_aie2_plan_encode_shim_descriptor(
    const loom_xdna_dma_facts_t* dma, uint32_t length, uint8_t dimension_count,
    const loom_xdna_dma_dimension_t* dimensions, uint32_t words[8]) {
  memset(words, 0, 8 * sizeof(*words));
  const uint32_t encoded_length =
      length / dma->transfer_length_granularity - dma->transfer_length_offset;
  words[0] = loom_xdna_register_field_encode(
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD0_BUFFER_LENGTH,
      encoded_length);
  const loom_xdna_register_field_id_t step_fields[] = {
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD3_D0_STEP_SIZE,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD4_D1_STEP_SIZE,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD5_D2_STEP_SIZE,
  };
  const loom_xdna_register_field_id_t wrap_fields[] = {
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD3_D0_WRAP,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD4_D1_WRAP,
  };
  for (uint8_t i = 0; i < dimension_count; ++i) {
    words[3 + i] |= loom_xdna_register_field_encode(
        step_fields[i], (int64_t)dimensions[i].step_size - 1);
    if (i + 1 < dimension_count) {
      words[3 + i] |=
          loom_xdna_register_field_encode(wrap_fields[i], dimensions[i].wrap);
    }
  }
  // NPU1 shim burst encoding 2 is 256 bytes; AXI cache encoding 2 matches
  // the Phoenix shim DMA hardware oracle.
  words[4] |= loom_xdna_register_field_encode(
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD4_BURST_LENGTH, 2);
  words[5] |= loom_xdna_register_field_encode(
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD5_AXI_CACHE, 2);
  words[7] = loom_xdna_register_field_encode(
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD7_VALID_BD, 1);
}

static bool loom_aie2_plan_route_cache_find(
    const loom_aie2_plan_builder_t* builder, loom_xdna_tile_coordinate_t sender,
    loom_xdna_tile_coordinate_t receiver, uint8_t sender_channel,
    uint8_t receiver_channel, uint32_t* out_first, uint32_t* out_count) {
  for (iree_host_size_t i = 0; i < builder->route_cache_count; ++i) {
    const loom_aie2_plan_route_cache_entry_t* entry = &builder->route_cache[i];
    if (entry->sender.column == sender.column &&
        entry->sender.row == sender.row &&
        entry->receiver.column == receiver.column &&
        entry->receiver.row == receiver.row &&
        entry->sender_channel == sender_channel &&
        entry->receiver_channel == receiver_channel) {
      *out_first = entry->route_first;
      *out_count = entry->route_count;
      return true;
    }
  }
  return false;
}

static void loom_aie2_plan_route_cache_record(
    loom_aie2_plan_builder_t* builder, loom_xdna_tile_coordinate_t sender,
    loom_xdna_tile_coordinate_t receiver, uint8_t sender_channel,
    uint8_t receiver_channel, uint32_t route_first, uint32_t route_count) {
  if (builder->route_cache_count == builder->route_cache_capacity) {
    return;
  }
  builder->route_cache[builder->route_cache_count++] =
      (loom_aie2_plan_route_cache_entry_t){
          .sender = sender,
          .receiver = receiver,
          .sender_channel = sender_channel,
          .receiver_channel = receiver_channel,
          .route_first = route_first,
          .route_count = route_count,
  };
}

static iree_status_t loom_aie2_plan_dma(loom_aie2_plan_builder_t* builder,
                                        const loom_op_t* op,
                                        loom_named_attr_slice_t attrs,
                                        uint32_t group_index, bool load,
                                        uint32_t* out_program_dma_index) {
  const bool is_load = load;
  const uint32_t binding =
      (uint32_t)loom_aie2_array_array_dma_load_binding(attrs).i64;
  const uint64_t binding_offset =
      (uint64_t)loom_aie2_array_array_dma_load_binding_offset(attrs).i64;
  const uint32_t column =
      (uint32_t)loom_aie2_array_array_dma_load_column(attrs).i64;
  const uint32_t row = (uint32_t)loom_aie2_array_array_dma_load_row(attrs).i64;
  const uint32_t local_offset =
      (uint32_t)loom_aie2_array_array_dma_load_tile_offset(attrs).i64;
  const uint32_t length =
      (uint32_t)loom_aie2_array_array_dma_load_length(attrs).i64;
  const uint32_t acquire_lock =
      (uint32_t)loom_aie2_array_array_dma_load_acquire_lock(attrs).i64;
  const uint32_t release_lock =
      (uint32_t)loom_aie2_array_array_dma_load_release_lock(attrs).i64;
  if (binding_offset > INT64_MAX || (binding_offset & 3u) || !length ||
      (length & 3u) || (local_offset & 3u)) {
    return loom_aie2_plan_reject(
        builder, op,
        IREE_SV("a nonzero word-aligned external DMA span and local offset"));
  }
  const uint32_t word_values[6] = {
      (uint32_t)loom_aie2_plan_optional_i64(builder->module, attrs,
                                            "word_d0_wrap", 0),
      (uint32_t)loom_aie2_plan_optional_i64(builder->module, attrs,
                                            "word_d1_step", 0),
      (uint32_t)loom_aie2_plan_optional_i64(builder->module, attrs,
                                            "word_d1_wrap", 0),
      (uint32_t)loom_aie2_plan_optional_i64(builder->module, attrs,
                                            "word_d2_step", 0),
      (uint32_t)loom_aie2_plan_optional_i64(builder->module, attrs,
                                            "word_d2_wrap", 0),
      (uint32_t)loom_aie2_plan_optional_i64(builder->module, attrs,
                                            "word_d3_step", 0),
  };
  loom_xdna_tile_coordinate_t tile;
  const loom_xdna_tile_facts_t* tile_facts = NULL;
  IREE_RETURN_IF_ERROR(loom_aie2_plan_validate_coordinate(
      builder, op, column, row, &tile, &tile_facts));
  if (tile_facts->kind != LOOM_XDNA_TILE_KIND_COMPUTE) {
    return loom_aie2_plan_reject(
        builder, op, IREE_SV("a compute tile for an AIE2 local DMA endpoint"));
  }
  if ((uint64_t)local_offset + length > tile_facts->memory.local_capacity) {
    return loom_aie2_plan_reject(
        builder, op, IREE_SV("a word-aligned in-bounds local DMA span"));
  }
  if (acquire_lock >= tile_facts->lock_count ||
      release_lock >= tile_facts->lock_count ||
      !loom_aie2_plan_lock_initialized(builder, tile, acquire_lock) ||
      !loom_aie2_plan_lock_initialized(builder, tile, release_lock)) {
    return loom_aie2_plan_reject(
        builder, op,
        IREE_SV("initialized NPU1 semaphores on the local DMA "
                "tile"));
  }
  const loom_xdna_tile_coordinate_t shim_tile = {tile.column, 0};
  const loom_xdna_tile_facts_t* shim_facts =
      loom_xdna_array_tile_facts(builder->family, shim_tile);
  if (!shim_facts || shim_facts->kind != LOOM_XDNA_TILE_KIND_SHIM_NOC) {
    return loom_aie2_plan_reject(
        builder, op, IREE_SV("an NPU1 shim endpoint in the local DMA column"));
  }
  const loom_xdna_dma_facts_t* shim_dma = &shim_facts->dma;
  if (length / shim_dma->transfer_length_granularity >
      shim_dma->maximum_encoded_transfer_length +
          shim_dma->transfer_length_offset) {
    return loom_aie2_plan_reject(
        builder, op, IREE_SV("a length within the encoded shim DMA field"));
  }
  if (length / tile_facts->dma.transfer_length_granularity >
      tile_facts->dma.maximum_encoded_transfer_length +
          tile_facts->dma.transfer_length_offset) {
    return loom_aie2_plan_reject(
        builder, op, IREE_SV("a length within the encoded local DMA field"));
  }
  loom_xdna_dma_dimension_t dimensions[4] = {0};
  uint8_t dimension_count = 0;
  uint32_t span_byte_length = 0;
  if (!loom_aie2_plan_decode_word_dimensions(shim_dma, length, word_values,
                                             dimensions, &dimension_count,
                                             &span_byte_length)) {
    return loom_aie2_plan_reject(
        builder, op,
        IREE_SV("complete NPU1 shim word-dimension wrap and step fields"));
  }
  if ((uint64_t)span_byte_length > shim_dma->address_maximum ||
      binding_offset > shim_dma->address_maximum - span_byte_length) {
    return loom_aie2_plan_reject(
        builder, op,
        IREE_SV("a complete external span in the 48-bit DMA address domain"));
  }
  IREE_RETURN_IF_ERROR(loom_aie2_plan_ensure_binding(
      builder, op, binding, binding_offset + span_byte_length,
      is_load ? LOOM_AIE2_ARRAY_BINDING_ACCESS_READ
              : LOOM_AIE2_ARRAY_BINDING_ACCESS_WRITE));

  const loom_xdna_dma_direction_t shim_direction =
      is_load ? LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM
              : LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY;
  const loom_xdna_dma_direction_t compute_direction =
      is_load ? LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY
              : LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM;
  const uint8_t shim_channel_count =
      (uint8_t)shim_dma->channel_counts[shim_direction - 1];
  const uint8_t compute_channel_count =
      (uint8_t)tile_facts->dma.channel_counts[compute_direction - 1];
  const uint8_t shim_channel_mask = (uint8_t)((1u << shim_channel_count) - 1u);
  const uint8_t compute_channel_mask =
      (uint8_t)((1u << compute_channel_count) - 1u);
  const iree_host_size_t local_tile_index =
      loom_aie2_plan_tile_index(builder, tile);
  const iree_host_size_t shim_tile_index =
      loom_aie2_plan_tile_index(builder, shim_tile);
  uint8_t* group_shim_used =
      &builder->group_channel_used[shim_direction - 1][shim_tile_index];
  uint8_t* group_compute_used =
      &builder->group_channel_used[compute_direction - 1][local_tile_index];
  const uint8_t shim_used = *group_shim_used & shim_channel_mask;
  const uint8_t compute_used = *group_compute_used & compute_channel_mask;
  bool routed = false;
  uint8_t shim_engine = UINT8_MAX;
  uint8_t compute_engine = UINT8_MAX;
  uint32_t route_first = 0;
  uint32_t route_count = 0;
  const loom_xdna_tile_coordinate_t sender = is_load ? shim_tile : tile;
  const loom_xdna_tile_coordinate_t receiver = is_load ? tile : shim_tile;
  const uint32_t action_index = (uint32_t)builder->plan->action_count;
  for (uint8_t s = 0; s < shim_channel_count && !routed; ++s) {
    if (shim_used & (1u << s)) {
      continue;
    }
    for (uint8_t c = 0; c < compute_channel_count && !routed; ++c) {
      if (compute_used & (1u << c)) {
        continue;
      }
      const uint8_t sender_channel = is_load ? s : c;
      const uint8_t receiver_channel = is_load ? c : s;
      if (loom_aie2_plan_route_cache_find(builder, sender, receiver,
                                          sender_channel, receiver_channel,
                                          &route_first, &route_count)) {
        shim_engine = s;
        compute_engine = c;
        routed = true;
        break;
      }
      const uint32_t before = (uint32_t)builder->plan->routing.route_count;
      loom_xdna_array_route_tree_t tree = {0};
      if (!loom_xdna_array_route_dma(&builder->plan->routing, action_index,
                                     &tree, sender, sender_channel, receiver,
                                     receiver_channel, false)) {
        continue;
      }
      shim_engine = s;
      compute_engine = c;
      route_first = before;
      route_count = (uint32_t)builder->plan->routing.route_count - route_first;
      routed = true;
      loom_aie2_plan_route_cache_record(builder, sender, receiver,
                                        sender_channel, receiver_channel,
                                        route_first, route_count);
    }
  }
  if (!routed) {
    return loom_aie2_plan_reject(
        builder, op,
        IREE_SV("an available NPU1 DMA engine pair and stream-switch route"));
  }
  const uint16_t shim_descriptor =
      builder->group_tile_descriptors[shim_tile_index];
  const uint16_t compute_descriptor =
      builder->group_tile_descriptors[local_tile_index];
  if (shim_descriptor >= shim_facts->dma.buffer_descriptor_count ||
      compute_descriptor >= tile_facts->dma.buffer_descriptor_count) {
    return loom_aie2_plan_reject(
        builder, op, IREE_SV("available NPU1 DMA buffer descriptors"));
  }
  ++builder->group_tile_descriptors[shim_tile_index];
  ++builder->group_tile_descriptors[local_tile_index];
  ++builder->group_tile_direction_descriptors[shim_tile_index * 2 +
                                              (shim_direction - 1)];
  ++builder->group_tile_direction_descriptors[local_tile_index * 2 +
                                              (compute_direction - 1)];
  *group_shim_used = (uint8_t)(*group_shim_used | (1u << shim_engine));
  *group_compute_used = (uint8_t)(*group_compute_used | (1u << compute_engine));

  const int8_t acquire_value = -1;
  const int8_t release_value = 1;
  uint32_t compute_words[8];
  uint32_t shim_words[8];
  loom_aie2_plan_encode_compute_descriptor(
      tile_facts, local_offset, length, (uint16_t)acquire_lock,
      (uint16_t)release_lock, compute_words);
  loom_aie2_plan_encode_shim_descriptor(shim_dma, length, dimension_count,
                                        dimensions, shim_words);

  loom_aie2_array_tile_plan_t* compute_tile_plan =
      &builder->plan->tiles[local_tile_index];
  loom_aie2_array_tile_plan_t* shim_tile_plan =
      &builder->plan->tiles[shim_tile_index];
  const uint32_t shim_direction_index = shim_direction - 1;
  const uint32_t compute_direction_index = compute_direction - 1;
  shim_tile_plan->max_dma_channels[shim_direction_index] =
      iree_max(shim_tile_plan->max_dma_channels[shim_direction_index],
               (uint16_t)iree_math_count_ones_u32(*group_shim_used));
  compute_tile_plan->max_dma_channels[compute_direction_index] =
      iree_max(compute_tile_plan->max_dma_channels[compute_direction_index],
               (uint16_t)iree_math_count_ones_u32(*group_compute_used));
  shim_tile_plan->max_descriptors[shim_direction_index] =
      iree_max(shim_tile_plan->max_descriptors[shim_direction_index],
               builder->group_tile_direction_descriptors[shim_tile_index * 2 +
                                                         shim_direction_index]);
  compute_tile_plan->max_descriptors[compute_direction_index] = iree_max(
      compute_tile_plan->max_descriptors[compute_direction_index],
      builder->group_tile_direction_descriptors[local_tile_index * 2 +
                                                compute_direction_index]);
  shim_tile_plan->max_descriptor_total =
      iree_max(shim_tile_plan->max_descriptor_total, shim_descriptor + 1);
  compute_tile_plan->max_descriptor_total =
      iree_max(compute_tile_plan->max_descriptor_total, compute_descriptor + 1);
  if (shim_tile_plan->max_descriptor_total >
          shim_facts->dma.buffer_descriptor_count ||
      compute_tile_plan->max_descriptor_total >
          tile_facts->dma.buffer_descriptor_count) {
    return loom_aie2_plan_reject(
        builder, op, IREE_SV("available NPU1 DMA buffer descriptors"));
  }

  loom_aie2_array_plan_t* plan = builder->plan;
  const uint32_t dma_index = plan->dma_count++;
  loom_aie2_array_dma_plan_t* dma = &plan->dmas[dma_index];
  *dma = (loom_aie2_array_dma_plan_t){
      .action_index = action_index,
      .group_index = group_index,
      .transport = LOOM_AIE2_ARRAY_DMA_EXTERNAL,
      .load = is_load,
      .local_tile = tile,
      .local_offset = local_offset,
      .length = length,
      .binding = (uint16_t)binding,
      .binding_offset = binding_offset,
      .span_byte_length = span_byte_length,
      .dimension_count = dimension_count,
      .relocation_addend = binding_offset,
      .acquire_lock = (uint16_t)acquire_lock,
      .acquire_value = acquire_value,
      .release_lock = (uint16_t)release_lock,
      .release_value = release_value,
      .route_first = route_first,
      .route_count = route_count,
      .completion = LOOM_AIE2_ARRAY_COMPLETION_DMA_IDLE,
  };
  memcpy(dma->dimensions, dimensions, sizeof(dma->dimensions));
  memcpy(dma->word_values, word_values, sizeof(dma->word_values));
  dma->shim_endpoint = (loom_aie2_array_dma_endpoint_plan_t){
      .tile = shim_tile,
      .tile_kind = LOOM_XDNA_TILE_KIND_SHIM_NOC,
      .direction = shim_direction,
      .engine = shim_engine,
      .descriptor = shim_descriptor,
      .descriptor_word_count = 8,
  };
  memcpy(dma->shim_endpoint.descriptor_words, shim_words, sizeof(shim_words));
  dma->compute_endpoint = (loom_aie2_array_dma_endpoint_plan_t){
      .tile = tile,
      .tile_kind = LOOM_XDNA_TILE_KIND_COMPUTE,
      .direction = compute_direction,
      .engine = compute_engine,
      .descriptor = compute_descriptor,
      .descriptor_word_count = 6,
  };
  memcpy(dma->compute_endpoint.descriptor_words, compute_words,
         sizeof(compute_words));
  *out_program_dma_index = dma_index;
  return iree_ok_status();
}

static iree_status_t loom_aie2_plan_program(loom_aie2_plan_builder_t* builder,
                                            const loom_op_t* op,
                                            loom_named_attr_slice_t attrs,
                                            uint32_t group_index,
                                            uint32_t* out_program_index) {
  const loom_attribute_t entry_attr =
      loom_aie2_array_array_program_run_entry(attrs);
  if (entry_attr.kind != LOOM_ATTR_SYMBOL) {
    return loom_aie2_plan_reject(builder, op,
                                 IREE_SV("a module-local core program entry "
                                         "symbol"));
  }
  const loom_symbol_ref_t entry = loom_attr_as_symbol(entry_attr);
  if (!loom_symbol_ref_is_valid(entry) ||
      entry.symbol_id >= builder->module->symbols.count) {
    return loom_aie2_plan_reject(builder, op,
                                 IREE_SV("a module-local core program entry "
                                         "symbol"));
  }
  const loom_symbol_t* symbol =
      &builder->module->symbols.entries[entry.symbol_id];
  if (!symbol->defining_op || !loom_low_func_def_isa(symbol->defining_op)) {
    return loom_aie2_plan_reject(builder, op,
                                 IREE_SV("a defined AIE2 core Low entry"));
  }
  const loom_string_id_t descriptor_set =
      loom_low_func_def_descriptor_set(symbol->defining_op);
  if (descriptor_set >= builder->module->strings.count ||
      !iree_string_view_equal(
          loom_string_table_get(&builder->module->strings, descriptor_set),
          IREE_SV("amd.xdna.aie2.core"))) {
    return loom_aie2_plan_reject(
        builder, op, IREE_SV("an amd.xdna.aie2.core program entry"));
  }
  const uint32_t column =
      (uint32_t)loom_aie2_array_array_program_run_column(attrs).i64;
  const uint32_t row =
      (uint32_t)loom_aie2_array_array_program_run_row(attrs).i64;
  const loom_attribute_t storage_attr =
      loom_aie2_array_array_program_run_storage_bytes(attrs);
  const uint64_t storage_bytes =
      loom_attr_is_absent(storage_attr) ? 0 : (uint64_t)storage_attr.i64;
  loom_xdna_tile_coordinate_t tile;
  const loom_xdna_tile_facts_t* facts = NULL;
  IREE_RETURN_IF_ERROR(loom_aie2_plan_validate_coordinate(builder, op, column,
                                                          row, &tile, &facts));
  if (facts->kind != LOOM_XDNA_TILE_KIND_COMPUTE) {
    return loom_aie2_plan_reject(
        builder, op, IREE_SV("a compute tile for an AIE2 program entry"));
  }
  if (storage_bytes > facts->memory.local_capacity) {
    return loom_aie2_plan_reject(
        builder, op,
        IREE_SV("program-reserved storage within compute-tile SRAM"));
  }
  const iree_host_size_t tile_index = loom_aie2_plan_tile_index(builder, tile);
  if (builder->group_core_used[tile_index]) {
    return loom_aie2_plan_reject(
        builder, op,
        IREE_SV("one concurrent AIE2 core program per compute tile"));
  }
  builder->group_core_used[tile_index] = 1;
  loom_aie2_array_plan_t* plan = builder->plan;
  loom_aie2_array_tile_plan_t* tile_plan = &plan->tiles[tile_index];
  const bool resident =
      loom_symbol_ref_is_valid(tile_plan->resident_program) &&
      tile_plan->resident_program.module_id == entry.module_id &&
      tile_plan->resident_program.symbol_id == entry.symbol_id;
  const bool needs_load = !resident;
  if (needs_load) {
    tile_plan->resident_program = entry;
    tile_plan->resident_program_name =
        loom_string_table_get(&builder->module->strings, symbol->name_id);
    ++tile_plan->program_load_count;
    ++plan->program_load_count;
  }
  tile_plan->max_storage_bytes =
      iree_max(tile_plan->max_storage_bytes, (uint32_t)storage_bytes);
  const loom_xdna_register_field_id_t control_field =
      LOOM_XDNA_REGISTER_FIELD_CORE_CONTROL_ENABLE;
  const uint32_t program_index = plan->program_count++;
  loom_aie2_array_program_plan_t* program = &plan->programs[program_index];
  *program = (loom_aie2_array_program_plan_t){
      .action_index = (uint32_t)plan->action_count,
      .group_index = group_index,
      .tile = tile,
      .entry = entry,
      .entry_name = tile_plan->resident_program_name,
      .storage_bytes = (uint32_t)storage_bytes,
      .needs_program_load = needs_load,
      .completion = LOOM_AIE2_ARRAY_COMPLETION_CORE_DONE,
      .core_control_address = loom_xdna_register_field_address(
          builder->family, control_field, tile, NULL),
      .core_status_address = loom_xdna_array_tile_address(
          builder->family, tile, LOOM_AIE2_CORE_CONTROL_STATUS_OFFSET),
  };
  (void)LOOM_AIE2_CORE_DONE_BIT;
  *out_program_index = program_index;
  return iree_ok_status();
}

static iree_status_t loom_aie2_plan_action(
    loom_aie2_plan_builder_t* builder, const loom_op_t* op,
    uint32_t group_index, loom_aie2_array_action_kind_t* out_kind,
    uint32_t* out_plan_index, loom_xdna_tile_coordinate_t* out_tile) {
  const uint16_t descriptor = loom_low_op_descriptor(op);
  const loom_named_attr_slice_t attrs = loom_low_op_attrs(op);
  loom_aie2_array_plan_t* plan = builder->plan;
  if (descriptor == AIE2_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_RUN) {
    uint32_t program_index = 0;
    IREE_RETURN_IF_ERROR(loom_aie2_plan_program(builder, op, attrs, group_index,
                                                &program_index));
    *out_kind = LOOM_AIE2_ARRAY_ACTION_PROGRAM_RUN;
    *out_plan_index = program_index;
    *out_tile = plan->programs[program_index].tile;
    return iree_ok_status();
  }
  if (descriptor == AIE2_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD ||
      descriptor == AIE2_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_STORE) {
    const bool load = descriptor == AIE2_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD;
    // The load/store attribute dictionaries have identical field names and
    // canonical order, so one accessor macro covers both shapes.
    uint32_t dma_index = 0;
    IREE_RETURN_IF_ERROR(
        loom_aie2_plan_dma(builder, op, attrs, group_index, load, &dma_index));
    *out_kind = load ? LOOM_AIE2_ARRAY_ACTION_DMA_LOAD
                     : LOOM_AIE2_ARRAY_ACTION_DMA_STORE;
    *out_plan_index = dma_index;
    *out_tile = plan->dmas[dma_index].local_tile;
    return iree_ok_status();
  }
  return loom_aie2_plan_reject(builder, op,
                               IREE_SV("AIE2 array program run or DMA action"));
}

static iree_status_t loom_aie2_plan_group(loom_aie2_plan_builder_t* builder,
                                          const loom_op_t** inout_op,
                                          uint32_t group_index) {
  const loom_op_t* op = *inout_op;
  const uint32_t count =
      (uint32_t)loom_aie2_array_array_group_count(loom_low_op_attrs(op)).i64;
  if (!count) {
    return loom_aie2_plan_reject(builder, op,
                                 IREE_SV("a nonempty AIE2 completion group"));
  }
  const iree_host_size_t tile_count = builder->tile_count;
  memset(builder->group_core_used, 0, tile_count);
  for (uint32_t dir = 0; dir < 2; ++dir) {
    memset(builder->group_channel_used[dir], 0, tile_count);
  }
  memset(builder->group_tile_direction_descriptors, 0,
         tile_count * 2 * sizeof(uint16_t));
  memset(builder->group_tile_descriptors, 0, tile_count * sizeof(uint16_t));
  loom_aie2_array_plan_t* plan = builder->plan;
  loom_aie2_array_group_plan_t* group = &plan->groups[group_index];
  group->action_start = (uint32_t)plan->action_count;
  group->action_count = count;
  group->completion = LOOM_AIE2_ARRAY_COMPLETION_NONE;
  bool has_program = false;
  bool has_dma = false;
  for (uint32_t i = 0; i < count; ++i) {
    op = op->next_op;
    if (!op || !loom_low_op_isa(op)) {
      return loom_aie2_plan_reject(
          builder, op ? op : (*inout_op),
          IREE_SV("a complete AIE2 array completion group"));
    }
    const uint16_t descriptor = loom_low_op_descriptor(op);
    if (descriptor == AIE2_ARRAY_DESCRIPTOR_REF_ARRAY_GROUP ||
        descriptor == AIE2_ARRAY_DESCRIPTOR_REF_ARRAY_LOCK_INIT) {
      return loom_aie2_plan_reject(
          builder, op,
          IREE_SV("only array actions inside an AIE2 completion "
                  "group"));
    }
    loom_aie2_array_action_kind_t kind;
    uint32_t plan_index = 0;
    loom_xdna_tile_coordinate_t tile = {0, 0};
    IREE_RETURN_IF_ERROR(loom_aie2_plan_action(builder, op, group_index, &kind,
                                               &plan_index, &tile));
    has_program |= kind == LOOM_AIE2_ARRAY_ACTION_PROGRAM_RUN;
    has_dma |= kind != LOOM_AIE2_ARRAY_ACTION_PROGRAM_RUN;
    const uint32_t action_index = (uint32_t)plan->action_count++;
    plan->actions[action_index] = (loom_aie2_array_action_plan_t){
        .kind = kind,
        .group_index = group_index,
        .plan_index = plan_index,
        .location = op->location,
    };
  }
  if (has_program && has_dma) {
    group->completion = LOOM_AIE2_ARRAY_COMPLETION_GROUP;
  } else if (has_program) {
    group->completion = LOOM_AIE2_ARRAY_COMPLETION_CORE_DONE;
  } else {
    group->completion = LOOM_AIE2_ARRAY_COMPLETION_DMA_IDLE;
  }
  *inout_op = op;
  return iree_ok_status();
}

static iree_status_t loom_aie2_array_plan_build_impl(
    const loom_module_t* module, loom_op_t* entry_op,
    const loom_xdna_array_family_t* family, iree_arena_allocator_t* arena,
    iree_diagnostic_emitter_t emitter, loom_aie2_array_plan_t* out_plan) {
  loom_aie2_plan_builder_t builder = {
      .module = module,
      .family = family,
      .arena = arena,
      .emitter = emitter,
      .plan = out_plan,
  };
  if (!entry_op || !loom_low_func_def_isa(entry_op) || !family || !arena) {
    return loom_aie2_plan_reject(&builder, entry_op,
                                 IREE_SV("a verified AIE2 array Low entry"));
  }
  const loom_string_id_t descriptor_set =
      loom_low_func_def_descriptor_set(entry_op);
  if (descriptor_set >= module->strings.count ||
      !iree_string_view_equal(
          loom_string_table_get(&module->strings, descriptor_set),
          IREE_SV("amd.xdna.aie2.array"))) {
    return loom_aie2_plan_reject(&builder, entry_op,
                                 IREE_SV("an amd.xdna.aie2.array entry"));
  }
  const loom_xdna_array_abi_layout_t layout =
      loom_xdna_array_abi_layout_from_verified(entry_op);
  builder.binding_limit =
      layout.has_binding_slot_count ? layout.binding_slot_count : UINT32_MAX;
  out_plan->family = family;
  const iree_host_size_t tile_count =
      loom_xdna_array_physical_tile_count(family);
  builder.tile_count = tile_count;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, tile_count, sizeof(*out_plan->tiles), (void**)&out_plan->tiles));
  for (uint16_t column = 0; column < family->column_count; ++column) {
    for (uint16_t row = 0; row < family->row_count; ++row) {
      const loom_xdna_tile_coordinate_t tile = {column, row};
      const iree_host_size_t index =
          loom_xdna_array_physical_tile_index(family, tile);
      out_plan->tiles[index] = (loom_aie2_array_tile_plan_t){
          .coordinate = tile,
          .kind = loom_xdna_array_tile_facts(family, tile)->kind,
          .resident_program = loom_symbol_ref_null(),
      };
    }
  }
  out_plan->tile_count = (uint32_t)tile_count;

  const loom_block_t* body =
      loom_region_entry_block(loom_low_func_def_body(entry_op));
  iree_host_size_t op_count = 0;
  for (const loom_op_t* op = body->first_op; op; op = op->next_op) {
    ++op_count;
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, op_count ? op_count : 1,
                                                 sizeof(*out_plan->locks),
                                                 (void**)&out_plan->locks));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, op_count ? op_count : 1,
                                                 sizeof(*out_plan->groups),
                                                 (void**)&out_plan->groups));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, op_count ? op_count : 1,
                                                 sizeof(*out_plan->actions),
                                                 (void**)&out_plan->actions));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, op_count ? op_count : 1,
                                                 sizeof(*out_plan->programs),
                                                 (void**)&out_plan->programs));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, op_count ? op_count : 1,
                                                 sizeof(*out_plan->dmas),
                                                 (void**)&out_plan->dmas));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, tile_count ? tile_count : 1, sizeof(*builder.group_core_used),
      (void**)&builder.group_core_used));
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(arena, tile_count ? tile_count : 1,
                                sizeof(*builder.group_channel_used[0]),
                                (void**)&builder.group_channel_used[0]));
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(arena, tile_count ? tile_count : 1,
                                sizeof(*builder.group_channel_used[1]),
                                (void**)&builder.group_channel_used[1]));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, tile_count ? tile_count * 2 : 1,
      sizeof(*builder.group_tile_direction_descriptors),
      (void**)&builder.group_tile_direction_descriptors));
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(arena, tile_count ? tile_count : 1,
                                sizeof(*builder.group_tile_descriptors),
                                (void**)&builder.group_tile_descriptors));
  builder.route_cache_capacity = op_count ? op_count : 1;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, builder.route_cache_capacity, sizeof(*builder.route_cache),
      (void**)&builder.route_cache));
  IREE_RETURN_IF_ERROR(loom_xdna_array_route_builder_initialize(
      family, op_count ? op_count * 8 : 1, arena, &out_plan->routing));

  const loom_op_t* op = body->first_op;
  bool saw_return = false;
  while (op) {
    if (loom_low_return_isa(op)) {
      if (op->next_op) {
        return loom_aie2_plan_reject(
            &builder, op, IREE_SV("a single terminal AIE2 array return"));
      }
      saw_return = true;
      break;
    }
    if (!loom_low_op_isa(op)) {
      return loom_aie2_plan_reject(&builder, op,
                                   IREE_SV("a verified AIE2 array Low entry"));
    }
    const uint16_t descriptor = loom_low_op_descriptor(op);
    if (descriptor == AIE2_ARRAY_DESCRIPTOR_REF_ARRAY_LOCK_INIT) {
      IREE_RETURN_IF_ERROR(
          loom_aie2_plan_lock_init(&builder, op, loom_low_op_attrs(op)));
      op = op->next_op;
      continue;
    }
    if (descriptor == AIE2_ARRAY_DESCRIPTOR_REF_ARRAY_GROUP) {
      const uint32_t group_index = (uint32_t)out_plan->group_count++;
      IREE_RETURN_IF_ERROR(loom_aie2_plan_group(&builder, &op, group_index));
      op = op->next_op;
      continue;
    }
    return loom_aie2_plan_reject(
        &builder, op,
        IREE_SV("initialized semaphore, completion group, or array action"));
  }
  if (!saw_return) {
    return loom_aie2_plan_reject(&builder, entry_op,
                                 IREE_SV("a terminal AIE2 array return"));
  }
  return iree_ok_status();
}

iree_status_t loom_aie2_array_plan_build(const loom_module_t* module,
                                         loom_op_t* entry_op,
                                         const loom_xdna_array_family_t* family,
                                         iree_arena_allocator_t* arena,
                                         iree_diagnostic_emitter_t emitter,
                                         loom_aie2_array_plan_t* out_plan,
                                         bool* out_valid) {
  *out_valid = false;
  *out_plan = (loom_aie2_array_plan_t){0};
  iree_status_t status = loom_aie2_array_plan_build_impl(
      module, entry_op, family, arena, emitter, out_plan);
  if (iree_status_is_aborted(status)) {
    iree_status_ignore(status);
    return iree_ok_status();
  }
  if (iree_status_is_ok(status)) {
    *out_valid = true;
  }
  return status;
}
