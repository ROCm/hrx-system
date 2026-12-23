// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2p/array/program.h"

#include <inttypes.h>
#include <string.h>

#include "loom/target/arch/amd/xdna/array/registers.h"

enum {
  LOOM_AIE2P_COMPUTE_DMA_BUFFER_DESCRIPTOR_WORD_COUNT = 6,
  LOOM_AIE2P_SHIM_DMA_BUFFER_DESCRIPTOR_WORD_COUNT = 8,
  // The native AIE2P runtime initializes shim descriptors with a 128-byte AXI
  // burst and cache encoding 2. These values reproduce that linear DMA policy.
  LOOM_AIE2P_SHIM_DMA_BURST_LENGTH_ENCODING = 3,
  LOOM_AIE2P_SHIM_DMA_AXI_CACHE_ENCODING = 2,
  // Shim mux fields select DMA with value one.
  LOOM_AIE2P_SHIM_MUX_DMA_SELECTION = 1,
  // The shim DMA controller field contains the selected packet identity.
  LOOM_AIE2P_TASK_COMPLETION_CONTROLLER_MASK = 0x00001F00,
  // Master-select enables follow the arbiter bits in a master configuration.
  LOOM_AIE2P_TASK_COMPLETION_ROUTE_MASTER_SELECT_SHIFT = 3,
  LOOM_AIE2P_TASK_COMPLETION_PACKET_MASK = 31,
};

typedef enum loom_aie2p_compute_dma_reset_state_e {
  LOOM_AIE2P_COMPUTE_DMA_RESET_RELEASED = 0,
  LOOM_AIE2P_COMPUTE_DMA_RESET_ASSERTED = 1,
} loom_aie2p_compute_dma_reset_state_t;

// Compute-memory DMA reset fields indexed by transfer direction minus one.
static const loom_xdna_register_field_id_t
    loom_aie2p_compute_dma_reset_fields[] = {
        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_CONTROL_RESET,
        LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_CONTROL_RESET,
};

typedef struct loom_aie2p_program_record_builder_t {
  loom_aie2p_program_record_t* records;
  iree_host_size_t record_capacity;
  iree_host_size_t record_count;
  uint32_t* words;
  iree_host_size_t word_capacity;
  iree_host_size_t word_count;
} loom_aie2p_program_record_builder_t;

typedef struct loom_aie2p_register_update_t {
  uint32_t address;
  uint32_t mask;
  uint32_t value;
  bool requires_mask;
} loom_aie2p_register_update_t;

typedef struct loom_aie2p_array_program_builder_t {
  const loom_aie2p_array_plan_t* plan;
  loom_aie2p_program_record_builder_t array;
  loom_aie2p_program_record_builder_t control;
  loom_aie2p_program_relocation_t* relocations;
  iree_host_size_t relocation_capacity;
  iree_host_size_t relocation_count;
  loom_aie2p_register_update_t* route_updates;
  iree_host_size_t route_update_capacity;
  iree_host_size_t route_update_count;
} loom_aie2p_array_program_builder_t;

static iree_status_t loom_aie2p_program_allocate_array(
    iree_arena_allocator_t* arena, iree_host_size_t count,
    iree_host_size_t element_size, void** out_ptr) {
  *out_ptr = NULL;
  if (count == 0) {
    return iree_ok_status();
  }
  return iree_arena_allocate_array(arena, count, element_size, out_ptr);
}

static iree_status_t loom_aie2p_program_add_capacity(
    iree_host_size_t amount, iree_host_size_t* inout_capacity) {
  iree_host_size_t capacity = 0;
  if (!iree_host_size_checked_add(*inout_capacity, amount, &capacity)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "AIE2P program cardinality overflows");
  }
  *inout_capacity = capacity;
  return iree_ok_status();
}

static iree_status_t loom_aie2p_program_add_scaled_capacity(
    iree_host_size_t count, iree_host_size_t scale,
    iree_host_size_t* inout_capacity) {
  iree_host_size_t amount = 0;
  if (!iree_host_size_checked_mul(count, scale, &amount)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "AIE2P program cardinality overflows");
  }
  return loom_aie2p_program_add_capacity(amount, inout_capacity);
}

static loom_aie2p_register_update_t loom_aie2p_program_resolve_field_update(
    const loom_aie2p_array_plan_t* plan, loom_xdna_register_field_id_t field_id,
    loom_xdna_tile_coordinate_t coordinate, const uint16_t* indices,
    int64_t value) {
  const loom_xdna_register_field_info_t field_info =
      loom_xdna_register_field_info(field_id);
  const uint32_t value_mask = field_info.bit_width == 32
                                  ? UINT32_MAX
                                  : (UINT32_C(1) << field_info.bit_width) - 1;
  return (loom_aie2p_register_update_t){
      .address = (uint32_t)loom_xdna_register_field_address(
          plan->family, field_id, coordinate, indices),
      .mask = value_mask << field_info.least_significant_bit,
      .value = loom_xdna_register_field_encode(field_id, value),
  };
}

static iree_status_t loom_aie2p_program_merge_register_update(
    const loom_aie2p_register_update_t* source,
    loom_aie2p_register_update_t* target) {
  if (target->address != source->address) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "AIE2P register fields expected in one word resolve to 0x%08" PRIx32
        " and 0x%08" PRIx32,
        target->address, source->address);
  }
  const uint32_t overlap = target->mask & source->mask;
  if (((target->value ^ source->value) & overlap) != 0) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "AIE2P register updates conflict at 0x%08" PRIx32,
                            target->address);
  }
  target->value = (target->value & ~source->mask) | source->value;
  target->mask |= source->mask;
  target->requires_mask |= source->requires_mask;
  return iree_ok_status();
}

static iree_status_t loom_aie2p_program_merge_field_update(
    const loom_aie2p_array_plan_t* plan, loom_xdna_register_field_id_t field_id,
    loom_xdna_tile_coordinate_t coordinate, const uint16_t* indices,
    int64_t value, loom_aie2p_register_update_t* target) {
  const loom_aie2p_register_update_t field =
      loom_aie2p_program_resolve_field_update(plan, field_id, coordinate,
                                              indices, value);
  return loom_aie2p_program_merge_register_update(&field, target);
}

static iree_status_t loom_aie2p_program_accumulate_route_update(
    loom_aie2p_array_program_builder_t* builder,
    const loom_aie2p_register_update_t* update) {
  for (iree_host_size_t i = 0; i < builder->route_update_count; ++i) {
    loom_aie2p_register_update_t* existing = &builder->route_updates[i];
    if (existing->address == update->address) {
      return loom_aie2p_program_merge_register_update(update, existing);
    }
  }
  IREE_ASSERT_LT(builder->route_update_count, builder->route_update_capacity);
  builder->route_updates[builder->route_update_count++] = *update;
  return iree_ok_status();
}

static loom_aie2p_program_record_t* loom_aie2p_program_append_record(
    loom_aie2p_program_record_builder_t* builder,
    loom_aie2p_program_record_type_t type) {
  IREE_ASSERT_LT(builder->record_count, builder->record_capacity);
  loom_aie2p_program_record_t* record =
      &builder->records[builder->record_count++];
  *record = (loom_aie2p_program_record_t){.type = type};
  return record;
}

static void loom_aie2p_program_append_register_write32(
    loom_aie2p_program_record_builder_t* builder, uint32_t address,
    uint32_t value) {
  loom_aie2p_program_record_t* record = loom_aie2p_program_append_record(
      builder, LOOM_AIE2P_PROGRAM_RECORD_REGISTER_WRITE32);
  record->value.register_write32 = (loom_aie2p_program_register_write32_t){
      .address = address,
      .value = value,
  };
}

static void loom_aie2p_program_append_register_mask_write32(
    loom_aie2p_program_record_builder_t* builder, uint32_t address,
    uint32_t mask, uint32_t value) {
  loom_aie2p_program_record_t* record = loom_aie2p_program_append_record(
      builder, LOOM_AIE2P_PROGRAM_RECORD_REGISTER_MASK_WRITE32);
  record->value.register_mask_write32 =
      (loom_aie2p_program_register_mask_write32_t){
          .address = address,
          .mask = mask,
          .value = value,
  };
}

static uint32_t* loom_aie2p_program_append_register_block_write32(
    loom_aie2p_program_record_builder_t* builder, uint32_t address,
    iree_host_size_t word_count) {
  IREE_ASSERT_LE(word_count, builder->word_capacity - builder->word_count);
  uint32_t* words = &builder->words[builder->word_count];
  builder->word_count += word_count;
  loom_aie2p_program_record_t* record = loom_aie2p_program_append_record(
      builder, LOOM_AIE2P_PROGRAM_RECORD_REGISTER_BLOCK_WRITE32);
  record->value.register_block_write32 =
      (loom_aie2p_program_register_block_write32_t){
          .address = address,
          .words = words,
          .word_count = word_count,
  };
  return words;
}

static void loom_aie2p_program_append_tile_program_load(
    loom_aie2p_program_record_builder_t* builder, uint32_t tile_program_index) {
  loom_aie2p_program_record_t* record = loom_aie2p_program_append_record(
      builder, LOOM_AIE2P_PROGRAM_RECORD_TILE_PROGRAM_LOAD);
  record->value.tile_program_load = (loom_aie2p_program_tile_program_load_t){
      .tile_program_index = tile_program_index,
  };
}

static void loom_aie2p_program_append_dma_task_wait(
    loom_aie2p_program_record_builder_t* builder,
    loom_xdna_tile_coordinate_t coordinate, loom_xdna_dma_direction_t direction,
    uint8_t dma_channel) {
  loom_aie2p_program_record_t* record = loom_aie2p_program_append_record(
      builder, LOOM_AIE2P_PROGRAM_RECORD_DMA_TASK_WAIT);
  record->value.dma_task_wait = (loom_aie2p_program_dma_task_wait_t){
      .coordinate = coordinate,
      .direction = direction,
      .dma_channel = dma_channel,
      .column_count = 1,
      .row_count = 1,
  };
}

static loom_xdna_register_field_id_t
loom_aie2p_program_stream_master_enable_field(loom_xdna_tile_kind_t tile_kind) {
  switch (tile_kind) {
    case LOOM_XDNA_TILE_KIND_SHIM_NOC:
      return LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_STREAM_MASTER_CONFIG_ENABLE;
    case LOOM_XDNA_TILE_KIND_MEMORY:
      return LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_STREAM_MASTER_CONFIG_ENABLE;
    case LOOM_XDNA_TILE_KIND_COMPUTE:
      return LOOM_XDNA_REGISTER_FIELD_CORE_STREAM_MASTER_CONFIG_ENABLE;
  }
  IREE_ASSERT_UNREACHABLE("validated AIE2P tile kind");
  return LOOM_XDNA_REGISTER_FIELD_INVALID;
}

static loom_xdna_register_field_id_t
loom_aie2p_program_stream_master_configuration_field(
    loom_xdna_tile_kind_t tile_kind) {
  switch (tile_kind) {
    case LOOM_XDNA_TILE_KIND_SHIM_NOC:
      return LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_STREAM_MASTER_CONFIG_CONFIGURATION;
    case LOOM_XDNA_TILE_KIND_MEMORY:
      return LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_STREAM_MASTER_CONFIG_CONFIGURATION;
    case LOOM_XDNA_TILE_KIND_COMPUTE:
      return LOOM_XDNA_REGISTER_FIELD_CORE_STREAM_MASTER_CONFIG_CONFIGURATION;
  }
  IREE_ASSERT_UNREACHABLE("validated AIE2P tile kind");
  return LOOM_XDNA_REGISTER_FIELD_INVALID;
}

static loom_xdna_register_field_id_t
loom_aie2p_program_stream_slave_enable_field(loom_xdna_tile_kind_t tile_kind) {
  switch (tile_kind) {
    case LOOM_XDNA_TILE_KIND_SHIM_NOC:
      return LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_STREAM_SLAVE_CONFIG_ENABLE;
    case LOOM_XDNA_TILE_KIND_MEMORY:
      return LOOM_XDNA_REGISTER_FIELD_MEMORY_TILE_STREAM_SLAVE_CONFIG_ENABLE;
    case LOOM_XDNA_TILE_KIND_COMPUTE:
      return LOOM_XDNA_REGISTER_FIELD_CORE_STREAM_SLAVE_CONFIG_ENABLE;
  }
  IREE_ASSERT_UNREACHABLE("validated AIE2P tile kind");
  return LOOM_XDNA_REGISTER_FIELD_INVALID;
}

static loom_xdna_register_field_id_t loom_aie2p_program_compute_dma_queue_field(
    loom_xdna_dma_direction_t direction) {
  switch (direction) {
    case LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM:
      return LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_MM2S_START_QUEUE_START_BD_ID;
    case LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY:
      return LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_CHANNEL_S2MM_START_QUEUE_START_BD_ID;
  }
  IREE_ASSERT_UNREACHABLE("validated AIE2P DMA direction");
  return LOOM_XDNA_REGISTER_FIELD_INVALID;
}

static loom_xdna_register_field_id_t
loom_aie2p_program_shim_dma_queue_start_field(
    loom_xdna_dma_direction_t direction) {
  switch (direction) {
    case LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM:
      return LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_TASK_QUEUE_START_BD_ID;
    case LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY:
      return LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_TASK_QUEUE_START_BD_ID;
  }
  IREE_ASSERT_UNREACHABLE("validated AIE2P DMA direction");
  return LOOM_XDNA_REGISTER_FIELD_INVALID;
}

static loom_xdna_register_field_id_t
loom_aie2p_program_shim_dma_queue_token_field(
    loom_xdna_dma_direction_t direction) {
  switch (direction) {
    case LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM:
      return LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_TASK_QUEUE_ENABLE_TOKEN_ISSUE;
    case LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY:
      return LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_TASK_QUEUE_ENABLE_TOKEN_ISSUE;
  }
  IREE_ASSERT_UNREACHABLE("validated AIE2P DMA direction");
  return LOOM_XDNA_REGISTER_FIELD_INVALID;
}

static loom_xdna_register_field_id_t
loom_aie2p_program_shim_dma_queue_repeat_field(
    loom_xdna_dma_direction_t direction) {
  switch (direction) {
    case LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM:
      return LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_MM2S_TASK_QUEUE_REPEAT_COUNT;
    case LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY:
      return LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_TASK_QUEUE_REPEAT_COUNT;
  }
  IREE_ASSERT_UNREACHABLE("validated AIE2P DMA direction");
  return LOOM_XDNA_REGISTER_FIELD_INVALID;
}

static void loom_aie2p_program_append_masked_field(
    const loom_aie2p_array_plan_t* plan,
    loom_aie2p_program_record_builder_t* records,
    loom_xdna_register_field_id_t field_id,
    loom_xdna_tile_coordinate_t coordinate, const uint16_t* indices,
    int64_t value) {
  const loom_aie2p_register_update_t update =
      loom_aie2p_program_resolve_field_update(plan, field_id, coordinate,
                                              indices, value);
  loom_aie2p_program_append_register_mask_write32(records, update.address,
                                                  update.mask, update.value);
}

static iree_status_t loom_aie2p_program_append_core_reset(
    loom_aie2p_array_program_builder_t* builder,
    loom_xdna_tile_coordinate_t coordinate) {
  loom_aie2p_register_update_t reset = {0};
  loom_aie2p_register_update_t disable = {0};
  reset = loom_aie2p_program_resolve_field_update(
      builder->plan, LOOM_XDNA_REGISTER_FIELD_CORE_CONTROL_RESET, coordinate,
      NULL, 1);
  disable = loom_aie2p_program_resolve_field_update(
      builder->plan, LOOM_XDNA_REGISTER_FIELD_CORE_CONTROL_ENABLE, coordinate,
      NULL, 0);
  IREE_RETURN_IF_ERROR(
      loom_aie2p_program_merge_register_update(&disable, &reset));
  loom_aie2p_program_append_register_mask_write32(
      &builder->array, reset.address, reset.mask, reset.value);
  return iree_ok_status();
}

static void loom_aie2p_program_append_compute_dma_reset(
    loom_aie2p_array_program_builder_t* builder,
    loom_xdna_tile_coordinate_t coordinate,
    loom_aie2p_compute_dma_reset_state_t reset_state) {
  const loom_xdna_tile_facts_t* tile =
      loom_xdna_array_tile_facts(builder->plan->family, coordinate);
  // Reset receivers before senders, in register address order.
  for (unsigned direction = LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY;
       direction >= LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM; --direction) {
    const uint8_t count = tile->dma.channel_counts[direction - 1];
    for (uint16_t channel = 0; channel < count; ++channel) {
      const uint16_t indices[] = {channel};
      loom_aie2p_program_append_masked_field(
          builder->plan, &builder->array,
          loom_aie2p_compute_dma_reset_fields[direction - 1], coordinate,
          indices, reset_state);
    }
  }
}

static void loom_aie2p_program_append_lock_initialization(
    loom_aie2p_array_program_builder_t* builder,
    const loom_aie2p_array_lock_plan_t* lock) {
  const uint16_t indices[] = {lock->lock_id};
  const loom_aie2p_register_update_t update =
      loom_aie2p_program_resolve_field_update(
          builder->plan,
          LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_LOCK_VALUE_VALUE,
          lock->coordinate, indices, lock->initial_value);
  loom_aie2p_program_append_register_write32(&builder->array, update.address,
                                             update.value);
}

static iree_status_t loom_aie2p_program_stream_ordinal(
    const loom_aie2p_array_plan_t* plan, loom_xdna_tile_kind_t tile_kind,
    loom_xdna_stream_direction_t direction, loom_xdna_stream_port_t port,
    uint8_t channel, uint16_t* out_ordinal) {
  const loom_xdna_stream_port_range_t* range =
      loom_xdna_array_stream_port_range(plan->family, tile_kind, direction,
                                        port);
  if (channel >= range->count) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "AIE2P stream port %u channel %u exceeds %u channels", (unsigned)port,
        (unsigned)channel, (unsigned)range->count);
  }
  *out_ordinal = range->ordinal + channel;
  return iree_ok_status();
}

static iree_status_t loom_aie2p_program_accumulate_stream_route(
    loom_aie2p_array_program_builder_t* builder,
    const loom_xdna_array_route_plan_t* route) {
  const loom_xdna_tile_facts_t* tile =
      loom_xdna_array_tile_facts(builder->plan->family, route->coordinate);
  uint16_t source_ordinal = 0;
  uint16_t destination_ordinal = 0;
  IREE_RETURN_IF_ERROR(loom_aie2p_program_stream_ordinal(
      builder->plan, tile->kind, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
      route->source_port, route->source_channel, &source_ordinal));
  IREE_RETURN_IF_ERROR(loom_aie2p_program_stream_ordinal(
      builder->plan, tile->kind, LOOM_XDNA_STREAM_DIRECTION_MASTER,
      route->destination_port, route->destination_channel,
      &destination_ordinal));

  const uint16_t master_indices[] = {destination_ordinal};
  loom_aie2p_register_update_t master = loom_aie2p_program_resolve_field_update(
      builder->plan, loom_aie2p_program_stream_master_enable_field(tile->kind),
      route->coordinate, master_indices, 1);
  const loom_aie2p_register_update_t field =
      loom_aie2p_program_resolve_field_update(
          builder->plan,
          loom_aie2p_program_stream_master_configuration_field(tile->kind),
          route->coordinate, master_indices, source_ordinal);
  IREE_RETURN_IF_ERROR(
      loom_aie2p_program_merge_register_update(&field, &master));
  IREE_RETURN_IF_ERROR(
      loom_aie2p_program_accumulate_route_update(builder, &master));

  const uint16_t slave_indices[] = {source_ordinal};
  const loom_aie2p_register_update_t slave =
      loom_aie2p_program_resolve_field_update(
          builder->plan,
          loom_aie2p_program_stream_slave_enable_field(tile->kind),
          route->coordinate, slave_indices, 1);
  return loom_aie2p_program_accumulate_route_update(builder, &slave);
}

static iree_status_t loom_aie2p_program_build_completion_route(
    loom_aie2p_array_program_builder_t* builder,
    const loom_aie2p_array_completion_route_t* route) {
  const loom_xdna_tile_coordinate_t coordinate = route->coordinate;
  const uint16_t master_indices[] = {route->destination_ordinal};
  loom_aie2p_register_update_t master = loom_aie2p_program_resolve_field_update(
      builder->plan,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_STREAM_MASTER_CONFIG_ENABLE, coordinate,
      master_indices, 1);
  IREE_RETURN_IF_ERROR(loom_aie2p_program_merge_field_update(
      builder->plan,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_STREAM_MASTER_CONFIG_PACKET_ENABLE,
      coordinate, master_indices, 1, &master));
  const uint32_t master_select_enable = UINT32_C(1) << route->master_select;
  const uint32_t master_configuration =
      route->arbiter |
      (master_select_enable
       << LOOM_AIE2P_TASK_COMPLETION_ROUTE_MASTER_SELECT_SHIFT);
  IREE_RETURN_IF_ERROR(loom_aie2p_program_merge_field_update(
      builder->plan,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_STREAM_MASTER_CONFIG_CONFIGURATION,
      coordinate, master_indices, master_configuration, &master));
  loom_aie2p_program_append_register_write32(&builder->array, master.address,
                                             master.value);

  const uint16_t slave_indices[] = {route->source_ordinal};
  loom_aie2p_register_update_t slave = loom_aie2p_program_resolve_field_update(
      builder->plan,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_STREAM_SLAVE_CONFIG_ENABLE, coordinate,
      slave_indices, 1);
  IREE_RETURN_IF_ERROR(loom_aie2p_program_merge_field_update(
      builder->plan,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_STREAM_SLAVE_CONFIG_PACKET_ENABLE,
      coordinate, slave_indices, 1, &slave));
  loom_aie2p_program_append_register_write32(&builder->array, slave.address,
                                             slave.value);

  const uint16_t slot_indices[] = {route->source_ordinal, route->rule_slot};
  loom_aie2p_register_update_t slot = loom_aie2p_program_resolve_field_update(
      builder->plan,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_STREAM_SLAVE_SLOT_PACKET_ID, coordinate,
      slot_indices, route->packet_id);
  IREE_RETURN_IF_ERROR(loom_aie2p_program_merge_field_update(
      builder->plan,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_STREAM_SLAVE_SLOT_PACKET_MASK,
      coordinate, slot_indices, LOOM_AIE2P_TASK_COMPLETION_PACKET_MASK, &slot));
  IREE_RETURN_IF_ERROR(loom_aie2p_program_merge_field_update(
      builder->plan, LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_STREAM_SLAVE_SLOT_ENABLE,
      coordinate, slot_indices, 1, &slot));
  IREE_RETURN_IF_ERROR(loom_aie2p_program_merge_field_update(
      builder->plan,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_STREAM_SLAVE_SLOT_MASTER_SELECT,
      coordinate, slot_indices, route->master_select, &slot));
  IREE_RETURN_IF_ERROR(loom_aie2p_program_merge_field_update(
      builder->plan,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_STREAM_SLAVE_SLOT_ARBITER, coordinate,
      slot_indices, route->arbiter, &slot));
  loom_aie2p_program_append_register_write32(&builder->array, slot.address,
                                             slot.value);
  return iree_ok_status();
}

static iree_status_t loom_aie2p_program_accumulate_shim_mux_route(
    loom_aie2p_array_program_builder_t* builder,
    const loom_xdna_array_route_plan_t* route) {
  loom_xdna_register_field_id_t field_id = LOOM_XDNA_REGISTER_FIELD_INVALID;
  if (route->source_port == LOOM_XDNA_STREAM_PORT_DMA &&
      route->destination_port == LOOM_XDNA_STREAM_PORT_NORTH) {
    field_id = loom_xdna_shim_dma_mux_field(
        builder->plan->family, LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM,
        route->destination_channel);
  } else if (route->source_port == LOOM_XDNA_STREAM_PORT_NORTH &&
             route->destination_port == LOOM_XDNA_STREAM_PORT_DMA) {
    field_id = loom_xdna_shim_dma_mux_field(
        builder->plan->family, LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY,
        route->source_channel);
  }
  if (field_id == LOOM_XDNA_REGISTER_FIELD_INVALID) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "AIE2P shim mux route has unsupported ports %u[%u] -> %u[%u]",
        (unsigned)route->source_port, (unsigned)route->source_channel,
        (unsigned)route->destination_port,
        (unsigned)route->destination_channel);
  }
  loom_aie2p_register_update_t update = loom_aie2p_program_resolve_field_update(
      builder->plan, field_id, route->coordinate, NULL,
      LOOM_AIE2P_SHIM_MUX_DMA_SELECTION);
  update.requires_mask = true;
  return loom_aie2p_program_accumulate_route_update(builder, &update);
}

static iree_status_t loom_aie2p_program_build_routes(
    loom_aie2p_array_program_builder_t* builder) {
  for (iree_host_size_t i = 0; i < builder->plan->route_count; ++i) {
    const loom_xdna_array_route_plan_t* route = &builder->plan->routes[i];
    switch (route->switch_kind) {
      case LOOM_XDNA_ARRAY_SWITCH_KIND_STREAM_SWITCH: {
        IREE_RETURN_IF_ERROR(
            loom_aie2p_program_accumulate_stream_route(builder, route));
        break;
      }
      case LOOM_XDNA_ARRAY_SWITCH_KIND_SHIM_MUX: {
        IREE_RETURN_IF_ERROR(
            loom_aie2p_program_accumulate_shim_mux_route(builder, route));
        break;
      }
      default:
        return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                "unknown AIE2P route switch kind %u",
                                (unsigned)route->switch_kind);
    }
  }
  for (iree_host_size_t i = 0; i < builder->route_update_count; ++i) {
    const loom_aie2p_register_update_t* update = &builder->route_updates[i];
    // Stream-switch writes describe the complete supported register value.
    // Shim mux registers share selectors not necessarily owned by one route.
    if (update->requires_mask) {
      loom_aie2p_program_append_register_mask_write32(
          &builder->array, update->address, update->mask, update->value);
    } else {
      loom_aie2p_program_append_register_write32(
          &builder->array, update->address, update->value);
    }
  }
  for (iree_host_size_t i = 0; i < builder->plan->completion_route_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_aie2p_program_build_completion_route(
        builder, &builder->plan->completion_routes[i]));
  }
  return iree_ok_status();
}

static void loom_aie2p_program_encode_admitted_field(
    loom_xdna_register_field_id_t field_id, int64_t value,
    uint32_t* inout_word) {
  *inout_word |= loom_xdna_register_field_encode(field_id, value);
}

static const loom_xdna_register_field_id_t
    loom_aie2p_program_shim_dma_step_fields[] = {
        LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD3_D0_STEP_SIZE,
        LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD4_D1_STEP_SIZE,
        LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD5_D2_STEP_SIZE,
};

static const loom_xdna_register_field_id_t
    loom_aie2p_program_shim_dma_wrap_fields[] = {
        LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD3_D0_WRAP,
        LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD4_D1_WRAP,
};

static_assert(IREE_ARRAYSIZE(loom_aie2p_program_shim_dma_step_fields) <=
                  LOOM_XDNA_DMA_DIMENSION_CAPACITY,
              "retained dimensions must fit every shim DMA step field");
static_assert(IREE_ARRAYSIZE(loom_aie2p_program_shim_dma_wrap_fields) + 1u ==
                  IREE_ARRAYSIZE(loom_aie2p_program_shim_dma_step_fields),
              "the outermost shim DMA address dimension does not wrap");

static uint32_t loom_aie2p_program_compute_dma_buffer_descriptor_address(
    const loom_aie2p_array_plan_t* plan, loom_xdna_tile_coordinate_t coordinate,
    uint16_t buffer_descriptor) {
  const uint16_t indices[] = {buffer_descriptor};
  return (uint32_t)loom_xdna_register_field_address(
      plan->family,
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD0_BUFFER_LENGTH,
      coordinate, indices);
}

static void loom_aie2p_program_build_compute_dma_descriptor(
    loom_aie2p_array_program_builder_t* builder,
    const loom_aie2p_array_dma_plan_t* dma, uint32_t slot_ordinal) {
  const loom_aie2p_array_plan_t* plan = builder->plan;
  const loom_aie2p_array_channel_t* channel =
      &plan->channels[dma->channel_index];
  const loom_aie2p_array_channel_slot_t* slot =
      &plan->channel_slots[channel->first_channel_slot + slot_ordinal];
  const loom_aie2p_array_endpoint_direction_t ring_endpoint_direction =
      dma->direction == LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM
          ? LOOM_AIE2P_ARRAY_ENDPOINT_DIRECTION_SEND
          : LOOM_AIE2P_ARRAY_ENDPOINT_DIRECTION_RECEIVE;
  const loom_aie2p_array_lock_plan_t* credit_lock =
      &plan->locks[dma->credit_lock_index];
  const loom_aie2p_array_lock_plan_t* ready_lock =
      &plan->locks[dma->credit_lock_index + 1u];
  const loom_aie2p_array_lock_plan_t* acquire_lock =
      dma->direction == LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY ? credit_lock
                                                                 : ready_lock;
  const loom_aie2p_array_lock_plan_t* release_lock =
      dma->direction == LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY ? ready_lock
                                                                 : credit_lock;
  // Compute DMA descriptors address the engine tile's own local memory. Core
  // loads use the separately planned tile aperture (for example 0x70000 for
  // self-memory), which is not a valid DMA descriptor address.
  const loom_aie2p_array_channel_storage_plan_t* storage =
      ring_endpoint_direction == LOOM_AIE2P_ARRAY_ENDPOINT_DIRECTION_SEND
          ? &slot->sender_storage
          : &slot->receiver_storage;
  IREE_ASSERT_EQ(storage->owner.column, dma->coordinate.column);
  IREE_ASSERT_EQ(storage->owner.row, dma->coordinate.row);
  const uint32_t local_address = storage->owner_offset;
  const loom_xdna_tile_facts_t* tile =
      loom_xdna_array_tile_facts(plan->family, dma->coordinate);

  const uint16_t buffer_descriptor =
      dma->buffer_descriptor_start + (uint16_t)slot_ordinal;
  const uint32_t descriptor_address =
      loom_aie2p_program_compute_dma_buffer_descriptor_address(
          plan, dma->coordinate, buffer_descriptor);
  uint32_t* words = loom_aie2p_program_append_register_block_write32(
      &builder->array, descriptor_address,
      LOOM_AIE2P_COMPUTE_DMA_BUFFER_DESCRIPTOR_WORD_COUNT);
  memset(words, 0,
         LOOM_AIE2P_COMPUTE_DMA_BUFFER_DESCRIPTOR_WORD_COUNT * sizeof(*words));
  loom_aie2p_program_encode_admitted_field(
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD0_BASE_ADDRESS,
      local_address >> tile->dma.address_encoding_shift, &words[0]);
  loom_aie2p_program_encode_admitted_field(
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD0_BUFFER_LENGTH,
      channel->encoded_dma_record_length, &words[0]);
  const uint16_t next_buffer_descriptor =
      dma->buffer_descriptor_start +
      (uint16_t)((slot_ordinal + 1) % dma->buffer_descriptor_count);
  loom_aie2p_program_encode_admitted_field(
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_NEXT_BD,
      next_buffer_descriptor, &words[5]);
  loom_aie2p_program_encode_admitted_field(
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_USE_NEXT_BD, 1,
      &words[5]);
  loom_aie2p_program_encode_admitted_field(
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_VALID_BD, 1,
      &words[5]);
  loom_aie2p_program_encode_admitted_field(
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_LOCK_RELEASE_VALUE,
      1, &words[5]);
  loom_aie2p_program_encode_admitted_field(
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_LOCK_RELEASE_ID,
      release_lock->lock_id, &words[5]);
  loom_aie2p_program_encode_admitted_field(
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_LOCK_ACQUIRE_ENABLE,
      1, &words[5]);
  loom_aie2p_program_encode_admitted_field(
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_LOCK_ACQUIRE_VALUE,
      -1, &words[5]);
  loom_aie2p_program_encode_admitted_field(
      LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_DMA_BD_WORD5_LOCK_ACQUIRE_ID,
      acquire_lock->lock_id, &words[5]);
}

static void loom_aie2p_program_build_compute_dma_descriptors(
    loom_aie2p_array_program_builder_t* builder,
    const loom_aie2p_array_dma_plan_t* dma) {
  for (uint32_t slot = 0; slot < dma->buffer_descriptor_count; ++slot) {
    loom_aie2p_program_build_compute_dma_descriptor(builder, dma, slot);
  }
}

static void loom_aie2p_program_start_compute_dma(
    loom_aie2p_array_program_builder_t* builder,
    const loom_aie2p_array_dma_plan_t* dma) {
  const uint16_t indices[] = {dma->dma_channel};
  const loom_aie2p_register_update_t queue =
      loom_aie2p_program_resolve_field_update(
          builder->plan,
          loom_aie2p_program_compute_dma_queue_field(dma->direction),
          dma->coordinate, indices, dma->buffer_descriptor_start);
  loom_aie2p_program_append_register_write32(&builder->array, queue.address,
                                             queue.value);
}

static uint32_t loom_aie2p_program_shim_dma_buffer_descriptor_address(
    const loom_aie2p_array_plan_t* plan, loom_xdna_tile_coordinate_t coordinate,
    uint16_t buffer_descriptor) {
  const uint16_t indices[] = {buffer_descriptor};
  return (uint32_t)loom_xdna_register_field_address(
      plan->family,
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD0_BUFFER_LENGTH, coordinate,
      indices);
}

static void loom_aie2p_program_append_relocation(
    loom_aie2p_array_program_builder_t* builder, uint32_t target_record_index,
    uint32_t binding_ordinal, int64_t addend, uint64_t binding_span_byte_length,
    const loom_xdna_dma_facts_t* dma_facts) {
  IREE_ASSERT_LT(builder->relocation_count, builder->relocation_capacity);
  builder->relocations[builder->relocation_count++] =
      (loom_aie2p_program_relocation_t){
          .target_record_index = target_record_index,
          .target_word_index = 1,
          .binding_ordinal = binding_ordinal,
          .addend = addend,
          .minimum_value = 0,
          .maximum_value =
              dma_facts->address_maximum - binding_span_byte_length,
          .required_alignment = dma_facts->address_alignment,
  };
}

static void loom_aie2p_program_build_shim_dma_descriptor(
    loom_aie2p_array_program_builder_t* builder,
    const loom_aie2p_array_binding_plan_t* binding_plan,
    const loom_aie2p_array_dma_plan_t* dma) {
  const loom_xdna_tile_facts_t* tile =
      loom_xdna_array_tile_facts(builder->plan->family, dma->coordinate);
  const uint32_t descriptor_address =
      loom_aie2p_program_shim_dma_buffer_descriptor_address(
          builder->plan, dma->coordinate, dma->buffer_descriptor_start);
  const uint32_t target_record_index = (uint32_t)builder->control.record_count;
  uint32_t* words = loom_aie2p_program_append_register_block_write32(
      &builder->control, descriptor_address,
      LOOM_AIE2P_SHIM_DMA_BUFFER_DESCRIPTOR_WORD_COUNT);
  memset(words, 0,
         LOOM_AIE2P_SHIM_DMA_BUFFER_DESCRIPTOR_WORD_COUNT * sizeof(*words));
  const uint32_t encoded_length = binding_plan->transfer.byte_length /
                                      tile->dma.transfer_length_granularity -
                                  tile->dma.transfer_length_offset;
  loom_aie2p_program_encode_admitted_field(
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD0_BUFFER_LENGTH,
      encoded_length, &words[0]);
  for (uint8_t i = 0; i < binding_plan->transfer.dimension_count; ++i) {
    const loom_xdna_dma_dimension_t* dimension =
        &binding_plan->transfer.dimensions[i];
    const uint8_t word_index = i + 3u;
    loom_aie2p_program_encode_admitted_field(
        loom_aie2p_program_shim_dma_step_fields[i], dimension->step_size - 1u,
        &words[word_index]);
    if (dimension->wrap != 0) {
      loom_aie2p_program_encode_admitted_field(
          loom_aie2p_program_shim_dma_wrap_fields[i], dimension->wrap,
          &words[word_index]);
    }
  }
  loom_aie2p_program_encode_admitted_field(
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD4_BURST_LENGTH,
      LOOM_AIE2P_SHIM_DMA_BURST_LENGTH_ENCODING, &words[4]);
  loom_aie2p_program_encode_admitted_field(
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD5_AXI_CACHE,
      LOOM_AIE2P_SHIM_DMA_AXI_CACHE_ENCODING, &words[5]);
  loom_aie2p_program_encode_admitted_field(
      LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD7_VALID_BD, 1, &words[7]);

  const uint32_t binding_ordinal =
      builder->plan->bindings[binding_plan->binding_index].ordinal;
  loom_aie2p_program_append_relocation(
      builder, target_record_index, binding_ordinal,
      (int64_t)binding_plan->transfer.byte_offset,
      binding_plan->transfer.span_byte_length, &tile->dma);
}

static void loom_aie2p_program_build_shim_dma_queue(
    loom_aie2p_array_program_builder_t* builder,
    const loom_aie2p_array_binding_plan_t* binding_plan,
    const loom_aie2p_array_dma_plan_t* dma) {
  const uint16_t indices[] = {dma->dma_channel};
  const bool issues_completion =
      dma->direction == LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY;
  if (issues_completion) {
    const loom_aie2p_array_completion_route_t* route =
        &builder->plan->completion_routes[binding_plan->completion_route_index];
    const loom_xdna_register_field_id_t controller_field =
        LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_CHANNEL_S2MM_CONTROL_CONTROLLER_ID;
    const uint32_t controller_address =
        (uint32_t)loom_xdna_register_field_address(
            builder->plan->family, controller_field, dma->coordinate, indices);
    const uint32_t controller_value =
        loom_xdna_register_field_encode(controller_field, route->packet_id);
    loom_aie2p_program_append_register_mask_write32(
        &builder->control, controller_address,
        LOOM_AIE2P_TASK_COMPLETION_CONTROLLER_MASK, controller_value);
  }

  const loom_xdna_register_field_id_t start_field =
      loom_aie2p_program_shim_dma_queue_start_field(dma->direction);
  const uint32_t queue_address = (uint32_t)loom_xdna_register_field_address(
      builder->plan->family, start_field, dma->coordinate, indices);
  uint32_t queue_value = loom_xdna_register_field_encode(
      start_field, dma->buffer_descriptor_start);
  queue_value |= loom_xdna_register_field_encode(
      loom_aie2p_program_shim_dma_queue_repeat_field(dma->direction),
      binding_plan->transfer.task_repeat_count - 1u);
  if (issues_completion) {
    queue_value |= loom_xdna_register_field_encode(
        loom_aie2p_program_shim_dma_queue_token_field(dma->direction), 1);
  }
  loom_aie2p_program_append_register_write32(&builder->control, queue_address,
                                             queue_value);
}

static void loom_aie2p_program_build_control(
    loom_aie2p_array_program_builder_t* builder) {
  for (iree_host_size_t i = 0; i < builder->plan->binding_plan_count; ++i) {
    const loom_aie2p_array_binding_plan_t* binding_plan =
        &builder->plan->binding_plans[i];
    const loom_aie2p_array_dma_plan_t* dma =
        &builder->plan->dma_channels[binding_plan->dma_index];
    loom_aie2p_program_build_shim_dma_descriptor(builder, binding_plan, dma);
    loom_aie2p_program_build_shim_dma_queue(builder, binding_plan, dma);
  }
  for (iree_host_size_t i = 0; i < builder->plan->binding_plan_count; ++i) {
    const loom_aie2p_array_binding_plan_t* binding_plan =
        &builder->plan->binding_plans[i];
    const loom_aie2p_array_dma_plan_t* dma =
        &builder->plan->dma_channels[binding_plan->dma_index];
    if (dma->direction != LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY) {
      continue;
    }
    loom_aie2p_program_append_dma_task_wait(&builder->control, dma->coordinate,
                                            dma->direction, dma->dma_channel);
  }
}

static iree_status_t loom_aie2p_program_append_dma_service_core_resets(
    loom_aie2p_array_program_builder_t* builder) {
  for (iree_host_size_t i = 0; i < builder->plan->dma_channel_count; ++i) {
    const loom_aie2p_array_dma_plan_t* dma = &builder->plan->dma_channels[i];
    if (!iree_any_bit_set(dma->flags,
                          LOOM_AIE2P_ARRAY_DMA_FLAG_SERVICE_TILE_LIFECYCLE)) {
      continue;
    }
    IREE_RETURN_IF_ERROR(
        loom_aie2p_program_append_core_reset(builder, dma->coordinate));
  }
  return iree_ok_status();
}

static void loom_aie2p_program_append_owned_compute_dma_resets(
    loom_aie2p_array_program_builder_t* builder,
    loom_aie2p_compute_dma_reset_state_t reset_state) {
  for (iree_host_size_t i = 0; i < builder->plan->worker_plan_count; ++i) {
    loom_aie2p_program_append_compute_dma_reset(
        builder, builder->plan->worker_plans[i].coordinate, reset_state);
  }
  for (iree_host_size_t i = 0; i < builder->plan->dma_channel_count; ++i) {
    const loom_aie2p_array_dma_plan_t* dma = &builder->plan->dma_channels[i];
    if (!iree_any_bit_set(dma->flags,
                          LOOM_AIE2P_ARRAY_DMA_FLAG_SERVICE_TILE_LIFECYCLE)) {
      continue;
    }
    loom_aie2p_program_append_compute_dma_reset(builder, dma->coordinate,
                                                reset_state);
  }
}

static iree_status_t loom_aie2p_program_count_storage(
    const loom_aie2p_array_plan_t* plan,
    iree_host_size_t* out_array_record_capacity,
    iree_host_size_t* out_array_word_capacity,
    iree_host_size_t* out_control_record_capacity,
    iree_host_size_t* out_control_word_capacity,
    iree_host_size_t* out_route_update_capacity) {
  iree_host_size_t compute_dma_count = 0;
  iree_host_size_t compute_buffer_descriptor_count = 0;
  iree_host_size_t compute_dma_lifecycle_record_count = 0;
  iree_host_size_t dma_service_tile_count = 0;
  for (iree_host_size_t i = 0; i < plan->dma_channel_count; ++i) {
    const loom_aie2p_array_dma_plan_t* dma = &plan->dma_channels[i];
    if (!iree_any_bit_set(dma->flags, LOOM_AIE2P_ARRAY_DMA_FLAG_SHIM)) {
      IREE_RETURN_IF_ERROR(
          loom_aie2p_program_add_capacity(1, &compute_dma_count));
      IREE_RETURN_IF_ERROR(loom_aie2p_program_add_capacity(
          dma->buffer_descriptor_count, &compute_buffer_descriptor_count));
      if (iree_any_bit_set(dma->flags,
                           LOOM_AIE2P_ARRAY_DMA_FLAG_SERVICE_TILE_LIFECYCLE)) {
        IREE_RETURN_IF_ERROR(
            loom_aie2p_program_add_capacity(1, &dma_service_tile_count));
        const loom_xdna_tile_facts_t* tile =
            loom_xdna_array_tile_facts(plan->family, dma->coordinate);
        IREE_RETURN_IF_ERROR(loom_aie2p_program_add_scaled_capacity(
            tile->dma.channel_counts[0] + tile->dma.channel_counts[1], 2,
            &compute_dma_lifecycle_record_count));
      }
    }
  }
  for (iree_host_size_t i = 0; i < plan->worker_plan_count; ++i) {
    const loom_xdna_tile_facts_t* tile = loom_xdna_array_tile_facts(
        plan->family, plan->worker_plans[i].coordinate);
    // Each reset field is emitted once to assert and once to release reset.
    IREE_RETURN_IF_ERROR(loom_aie2p_program_add_scaled_capacity(
        tile->dma.channel_counts[0] + tile->dma.channel_counts[1], 2,
        &compute_dma_lifecycle_record_count));
  }
  // Clear every permit in the establishing range and grant it in control.
  iree_host_size_t array_record_capacity = plan->source_lock_count;
  IREE_RETURN_IF_ERROR(loom_aie2p_program_add_scaled_capacity(
      plan->worker_plan_count, 4, &array_record_capacity));
  IREE_RETURN_IF_ERROR(loom_aie2p_program_add_capacity(dma_service_tile_count,
                                                       &array_record_capacity));
  IREE_RETURN_IF_ERROR(loom_aie2p_program_add_capacity(
      compute_dma_lifecycle_record_count, &array_record_capacity));
  IREE_RETURN_IF_ERROR(loom_aie2p_program_add_capacity(plan->lock_count,
                                                       &array_record_capacity));
  IREE_RETURN_IF_ERROR(loom_aie2p_program_add_scaled_capacity(
      plan->route_count, 2, &array_record_capacity));
  IREE_RETURN_IF_ERROR(loom_aie2p_program_add_scaled_capacity(
      plan->completion_route_count, 3, &array_record_capacity));
  IREE_RETURN_IF_ERROR(loom_aie2p_program_add_capacity(
      compute_buffer_descriptor_count, &array_record_capacity));
  IREE_RETURN_IF_ERROR(loom_aie2p_program_add_capacity(compute_dma_count,
                                                       &array_record_capacity));

  iree_host_size_t array_word_capacity = 0;
  IREE_RETURN_IF_ERROR(loom_aie2p_program_add_scaled_capacity(
      compute_buffer_descriptor_count,
      LOOM_AIE2P_COMPUTE_DMA_BUFFER_DESCRIPTOR_WORD_COUNT,
      &array_word_capacity));

  iree_host_size_t control_record_capacity = plan->source_lock_count;
  IREE_RETURN_IF_ERROR(loom_aie2p_program_add_scaled_capacity(
      plan->binding_plan_count, 4, &control_record_capacity));
  iree_host_size_t control_word_capacity = 0;
  IREE_RETURN_IF_ERROR(loom_aie2p_program_add_scaled_capacity(
      plan->binding_plan_count,
      LOOM_AIE2P_SHIM_DMA_BUFFER_DESCRIPTOR_WORD_COUNT,
      &control_word_capacity));
  iree_host_size_t route_update_capacity = 0;
  IREE_RETURN_IF_ERROR(loom_aie2p_program_add_scaled_capacity(
      plan->route_count, 2, &route_update_capacity));

  *out_array_record_capacity = array_record_capacity;
  *out_array_word_capacity = array_word_capacity;
  *out_control_record_capacity = control_record_capacity;
  *out_control_word_capacity = control_word_capacity;
  *out_route_update_capacity = route_update_capacity;
  return iree_ok_status();
}

static iree_status_t loom_aie2p_program_build_array(
    loom_aie2p_array_program_builder_t* builder) {
  for (iree_host_size_t i = 0; i < builder->plan->worker_plan_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_aie2p_program_append_core_reset(
        builder, builder->plan->worker_plans[i].coordinate));
  }
  IREE_RETURN_IF_ERROR(
      loom_aie2p_program_append_dma_service_core_resets(builder));
  loom_aie2p_program_append_owned_compute_dma_resets(
      builder, LOOM_AIE2P_COMPUTE_DMA_RESET_ASSERTED);
  for (iree_host_size_t i = 0; i < builder->plan->lock_count; ++i) {
    loom_aie2p_program_append_lock_initialization(builder,
                                                  &builder->plan->locks[i]);
  }
  IREE_RETURN_IF_ERROR(loom_aie2p_program_build_routes(builder));
  for (iree_host_size_t i = 0; i < builder->plan->dma_channel_count; ++i) {
    const loom_aie2p_array_dma_plan_t* dma = &builder->plan->dma_channels[i];
    if (!iree_any_bit_set(dma->flags, LOOM_AIE2P_ARRAY_DMA_FLAG_SHIM)) {
      loom_aie2p_program_build_compute_dma_descriptors(builder, dma);
    }
  }
  for (iree_host_size_t i = 0; i < builder->plan->worker_plan_count; ++i) {
    if (builder->plan->workers[i].source_record_count) {
      // Clear stale permits under reset. Both establishing and continuation
      // commands grant a single invocation before queuing their shim tasks.
      const loom_aie2p_array_worker_plan_t* worker =
          &builder->plan->worker_plans[i];
      const uint16_t indices[] = {worker->source_lock};
      const loom_aie2p_register_update_t permit =
          loom_aie2p_program_resolve_field_update(
              builder->plan,
              LOOM_XDNA_REGISTER_FIELD_COMPUTE_MEMORY_LOCK_VALUE_VALUE,
              worker->coordinate, indices, 1);
      loom_aie2p_program_append_register_write32(&builder->array,
                                                 permit.address, 0);
      loom_aie2p_program_append_register_write32(&builder->control,
                                                 permit.address, permit.value);
    }
    loom_aie2p_program_append_tile_program_load(&builder->array, (uint32_t)i);
  }
  loom_aie2p_program_append_owned_compute_dma_resets(
      builder, LOOM_AIE2P_COMPUTE_DMA_RESET_RELEASED);
  for (iree_host_size_t i = 0; i < builder->plan->dma_channel_count; ++i) {
    const loom_aie2p_array_dma_plan_t* dma = &builder->plan->dma_channels[i];
    if (!iree_any_bit_set(dma->flags, LOOM_AIE2P_ARRAY_DMA_FLAG_SHIM)) {
      loom_aie2p_program_start_compute_dma(builder, dma);
    }
  }
  for (iree_host_size_t i = 0; i < builder->plan->worker_plan_count; ++i) {
    loom_aie2p_program_append_masked_field(
        builder->plan, &builder->array,
        LOOM_XDNA_REGISTER_FIELD_CORE_CONTROL_RESET,
        builder->plan->worker_plans[i].coordinate, NULL, 0);
  }
  for (iree_host_size_t i = 0; i < builder->plan->worker_plan_count; ++i) {
    loom_aie2p_program_append_masked_field(
        builder->plan, &builder->array,
        LOOM_XDNA_REGISTER_FIELD_CORE_CONTROL_ENABLE,
        builder->plan->worker_plans[i].coordinate, NULL, 1);
  }
  return iree_ok_status();
}

iree_status_t loom_aie2p_array_program_build(
    const loom_aie2p_array_plan_t* plan, iree_arena_allocator_t* arena,
    loom_aie2p_array_program_t* out_program) {
  IREE_ASSERT_ARGUMENT(plan);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_program);
  *out_program = (loom_aie2p_array_program_t){0};
  if (plan->family == NULL ||
      plan->family->architecture != LOOM_XDNA_ARCHITECTURE_AIE2P) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "AIE2P program requires an AIE2P array plan");
  }
  if (plan->worker_plan_count > UINT32_MAX ||
      plan->binding_plan_count > UINT32_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "AIE2P program cardinality exceeds its ABI");
  }

  iree_host_size_t array_record_capacity = 0;
  iree_host_size_t array_word_capacity = 0;
  iree_host_size_t control_record_capacity = 0;
  iree_host_size_t control_word_capacity = 0;
  iree_host_size_t route_update_capacity = 0;
  IREE_RETURN_IF_ERROR(loom_aie2p_program_count_storage(
      plan, &array_record_capacity, &array_word_capacity,
      &control_record_capacity, &control_word_capacity,
      &route_update_capacity));

  loom_aie2p_array_program_builder_t builder = {.plan = plan};
  builder.array.record_capacity = array_record_capacity;
  builder.array.word_capacity = array_word_capacity;
  builder.control.record_capacity = control_record_capacity;
  builder.control.word_capacity = control_word_capacity;
  builder.relocation_capacity = plan->binding_plan_count;
  builder.route_update_capacity = route_update_capacity;
  IREE_RETURN_IF_ERROR(loom_aie2p_program_allocate_array(
      arena, builder.array.record_capacity, sizeof(*builder.array.records),
      (void**)&builder.array.records));
  IREE_RETURN_IF_ERROR(loom_aie2p_program_allocate_array(
      arena, builder.array.word_capacity, sizeof(*builder.array.words),
      (void**)&builder.array.words));
  IREE_RETURN_IF_ERROR(loom_aie2p_program_allocate_array(
      arena, builder.control.record_capacity, sizeof(*builder.control.records),
      (void**)&builder.control.records));
  IREE_RETURN_IF_ERROR(loom_aie2p_program_allocate_array(
      arena, builder.control.word_capacity, sizeof(*builder.control.words),
      (void**)&builder.control.words));
  IREE_RETURN_IF_ERROR(loom_aie2p_program_allocate_array(
      arena, builder.relocation_capacity, sizeof(*builder.relocations),
      (void**)&builder.relocations));
  IREE_RETURN_IF_ERROR(loom_aie2p_program_allocate_array(
      arena, builder.route_update_capacity, sizeof(*builder.route_updates),
      (void**)&builder.route_updates));

  IREE_RETURN_IF_ERROR(loom_aie2p_program_build_array(&builder));
  loom_aie2p_program_build_control(&builder);
  *out_program = (loom_aie2p_array_program_t){
      .array_records = builder.array.records,
      .array_record_count = builder.array.record_count,
      .control_records = builder.control.records,
      .control_record_count = builder.control.record_count,
      .relocations = builder.relocations,
      .relocation_count = builder.relocation_count,
      // Array setup activates resident workers before invocation begins.
      // The finite invocation issues shim transfers and waits for their output
      // tokens; these records preserve one partition-shim timer epoch.
      .measurement =
          {
              .present = true,
              .begin_record = 0,
              .end_record = (uint32_t)builder.control.record_count,
          },
  };
  return iree_ok_status();
}
