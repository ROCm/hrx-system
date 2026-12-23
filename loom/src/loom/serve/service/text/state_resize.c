// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string.h>

#include "loom/serve/service/text/state.h"

// A capacity change can append storage to a model-owned root. Retained
// histories and compiled packet and feedback layouts keep their offsets.
static iree_status_t loom_serve_text_state_validate_resize(
    loom_serve_text_state_t* state, iree_host_size_t row_count,
    const loom_serve_text_storage_t* storage) {
  const loom_serve_text_storage_t* previous = &state->storage;
  const uint64_t required_slots =
      state->checkpoints.capacity
          ? 2 * (uint64_t)row_count + state->checkpoints.capacity
          : row_count;
  if (storage->block_size != previous->block_size ||
      storage->blocks_per_row != previous->blocks_per_row ||
      storage->carry_stride != previous->carry_stride ||
      storage->feedback_split != previous->feedback_split ||
      storage->recurrent.origin != previous->recurrent.origin ||
      storage->recurrent.stride != previous->recurrent.stride ||
      storage->recurrent.length != previous->recurrent.length ||
      storage->recurrent.capacity < previous->recurrent.capacity ||
      storage->recurrent.capacity < required_slots ||
      storage->region_count != previous->region_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "source resize must preserve retained geometry");
  }
  for (iree_host_size_t i = 0; i < storage->region_count; ++i) {
    const loom_serve_text_cache_region_t* a = &previous->regions[i];
    const loom_serve_text_cache_region_t* b = &storage->regions[i];
    if (a->allocation != b->allocation ||
        a->blocks.origin != b->blocks.origin ||
        a->blocks.count != b->blocks.count ||
        a->blocks.stride != b->blocks.stride ||
        a->blocks.block_bytes != b->blocks.block_bytes) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source resize changes cache plane %zu", i);
    }
  }
  const uint32_t bindings[] = {TEXT_CONTROL, TEXT_ATTENTION, TEXT_TOKENS,
                               TEXT_PROGRESS};
  for (iree_host_size_t i = 0; i < state->row_count; ++i) {
    for (iree_host_size_t j = 0; j < IREE_ARRAYSIZE(bindings); ++j) {
      iree_hal_buffer_t* view = state->rows[i]->buffers[bindings[j]];
      const uint8_t* record =
          storage->bytes[LOOM_SERVE_TEXT_STORAGE_VIEWS].data +
          (i * IREE_ARRAYSIZE(bindings) + j) * 16;
      const uint64_t origin = iree_unaligned_load_le_u64(record);
      const uint64_t length = iree_unaligned_load_le_u64(record + 8);
      if (length != (view ? iree_hal_buffer_byte_length(view) : 0) ||
          (view && origin != iree_hal_buffer_byte_offset(view))) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "source resize moves private view %zu:%zu", i,
                                j);
      }
    }
  }
  for (iree_host_size_t i = 0; i < LOOM_SERVE_TEXT_STORAGE_ALLOCATION_COUNT;
       ++i) {
    // The native reservation can be rounded up to a mapping boundary.
    // Source layout compares logical byte lengths across generations.
    const iree_device_size_t previous_length = previous->allocations[i].length;
    const iree_device_size_t length = storage->allocations[i].length;
    const bool resizable = i <= 1 || i == 3 || i == 6 || i >= 9;
    if (length != previous_length &&
        (!resizable || !previous_length || length < previous_length)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source resize changes allocation role %zu", i);
    }
  }
  if (storage->carry_stride &&
      row_count + state->checkpoints.capacity > storage->carry_capacity) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "source resize lacks checkpoint carry space");
  }
  return iree_ok_status();
}

// Metadata follows amortized cold capacity growth, never a token or epoch.
static iree_status_t loom_serve_text_resize_directory(
    iree_allocator_t host_allocator, iree_host_size_t old_count,
    iree_host_size_t new_count, iree_host_size_t element_size,
    void** directory) {
  void* replacement = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(host_allocator, new_count,
                                                   element_size, &replacement));
  if (old_count) {
    memcpy(replacement, *directory, old_count * element_size);
  }
  iree_allocator_free(host_allocator, *directory);
  *directory = replacement;
  return iree_ok_status();
}

static iree_status_t loom_serve_text_state_resize_directories(
    loom_serve_text_state_t* state, iree_host_size_t row_count,
    uint32_t slot_count) {
  IREE_RETURN_IF_ERROR(loom_serve_text_resize_directory(
      state->host_allocator, state->row_count, row_count, sizeof(*state->rows),
      (void**)&state->rows));
  if (state->cache.capacity) {
    IREE_RETURN_IF_ERROR(loom_serve_text_resize_directory(
        state->host_allocator, state->row_count, row_count,
        state->storage.blocks_per_row * sizeof(*state->cache.maps),
        (void**)&state->cache.maps));
    IREE_RETURN_IF_ERROR(loom_serve_text_resize_directory(
        state->host_allocator, 0, row_count,
        2 * (sizeof(*state->cache.uploads) +
             sizeof(iree_hal_transfer_region_t)),
        (void**)&state->cache.uploads));
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_resize_directory(
      state->host_allocator, state->recurrent.pool.capacity, slot_count,
      sizeof(*state->recurrent.buffers), (void**)&state->recurrent.buffers));
  const uint32_t previous_slot_count = state->recurrent.pool.capacity;
  IREE_RETURN_IF_ERROR(
      loom_runtime_block_pool_grow(&state->recurrent.pool, slot_count));
  loom_serve_text_state_backing_extend(state, state->cache.pool.capacity,
                                       previous_slot_count);
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = state->row_count;
       i < row_count && iree_status_is_ok(status); ++i) {
    status = iree_arena_allocate(&state->row_records, sizeof(**state->rows),
                                 (void**)&state->rows[i]);
    if (iree_status_is_ok(status)) {
      *state->rows[i] = (loom_serve_text_state_row_t){
          .owner = state,
          .index = i,
          .recurrent = {.slot = UINT32_MAX, .anchor = UINT32_MAX},
          .retiring_tail = UINT32_MAX};
      ++state->row_count;
    }
  }
  return status;
}

static iree_status_t loom_serve_text_state_resize_views(
    loom_serve_text_state_t* state) {
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0;
       i < state->recurrent.pool.capacity && iree_status_is_ok(status); ++i) {
    if (!state->recurrent.buffers[i]) {
      continue;
    }
    iree_hal_buffer_t* replacement = NULL;
    status = iree_hal_buffer_subspan(
        state->row_arena,
        state->storage.recurrent.origin + i * state->storage.recurrent.stride,
        state->storage.recurrent.length, state->host_allocator, &replacement);
    if (iree_status_is_ok(status)) {
      iree_hal_buffer_release(state->recurrent.buffers[i]);
      state->recurrent.buffers[i] = replacement;
    }
  }
  const uint32_t bindings[] = {TEXT_CONTROL, TEXT_ATTENTION, TEXT_TOKENS,
                               TEXT_PROGRESS};
  for (iree_host_size_t i = 0;
       i < state->row_count && iree_status_is_ok(status); ++i) {
    loom_serve_text_state_row_t* row = state->rows[i];
    row->buffers[TEXT_RESIDUAL] = state->residual;
    for (iree_host_size_t j = 0;
         j < IREE_ARRAYSIZE(bindings) && iree_status_is_ok(status); ++j) {
      const uint8_t* view =
          state->storage.bytes[LOOM_SERVE_TEXT_STORAGE_VIEWS].data +
          (i * IREE_ARRAYSIZE(bindings) + j) * 16;
      const uint64_t origin = iree_unaligned_load_le_u64(view);
      const uint64_t length = iree_unaligned_load_le_u64(view + 8);
      iree_hal_buffer_t* replacement = NULL;
      if (length) {
        status = iree_hal_buffer_subspan(state->row_arena, origin, length,
                                         state->host_allocator, &replacement);
      }
      if (iree_status_is_ok(status)) {
        iree_hal_buffer_release(row->buffers[bindings[j]]);
        row->buffers[bindings[j]] = replacement;
      }
    }
    if (row->recurrent.slot != UINT32_MAX) {
      row->buffers[TEXT_RECURRENT] =
          state->recurrent.buffers[row->recurrent.slot];
      state->recurrent.dirty_count += !row->recurrent.dirty;
      row->recurrent.dirty = true;
    }
  }
  if (iree_any_bit_set(state->flags, LOOM_SERVE_TEXT_STATE_FLAG_PACKED)) {
    state->epoch.buffers[0] = state->residual;
    state->epoch.buffers[3] = state->row_arena;
  }
  return status;
}

iree_status_t loom_serve_text_state_acquire_resize(
    loom_serve_text_state_t* state, loom_runtime_residency_t* residency,
    iree_host_size_t row_count, const loom_serve_text_storage_t* storage,
    iree_hal_buffer_t** replacements, bool* out_admitted,
    loom_runtime_storage_acquisition_t** out_acquisition) {
  *out_acquisition = NULL;
  *out_admitted = false;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_state_validate_resize(state, row_count, storage));
  iree_hal_pool_reservation_request_t
      requests[LOOM_SERVE_TEXT_STORAGE_ALLOCATION_COUNT];
  iree_hal_buffer_t** targets[IREE_ARRAYSIZE(requests)];
  loom_runtime_storage_batch_t batch = {.requests = requests,
                                        .targets = targets};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(requests); ++i) {
    iree_hal_buffer_t* root = *loom_serve_text_state_allocation(state, i);
    const loom_serve_text_allocation_t* record = &storage->allocations[i];
    // A dedicated carry bank moves as two disjoint spans. A bank with a
    // cache plane preserves that plane and shifts live endpoints in place.
    const bool move_carry =
        i == 6 && !record->cache && state->checkpoints.capacity;
    if (!root || state->memory.buffers[i] ||
        (!move_carry && record->length <= iree_hal_buffer_byte_length(root))) {
      continue;
    }
    requests[batch.count] = iree_hal_make_pool_reservation_request(
        record->length, record->alignment);
    targets[batch.count++] = &replacements[i];
  }
  if (state->memory.pool) {
    // The first cache plane has a stable origin past all carry records, so
    // the old reservation already covers these destinations. Cold endpoints
    // reconstruct from snapshots and require no backing during migration.
    loom_runtime_memory_range_t* ranges = NULL;
    const uint32_t occupied =
        state->checkpoints.pool.capacity - state->checkpoints.pool.available;
    if (state->memory.buffers[6] && occupied) {
      IREE_RETURN_IF_ERROR(iree_allocator_malloc_array_uninitialized(
          state->host_allocator, occupied, sizeof(*ranges), (void**)&ranges));
      for (uint32_t i = 0; i < state->checkpoints.pool.capacity; ++i) {
        if (state->checkpoints.values[i].recurrent_slot != UINT32_MAX) {
          ranges[batch.range_count++] =
              loom_serve_text_state_carry_range(state, row_count + i);
        }
      }
      batch.ranges = ranges;
    }
    iree_status_t status = loom_runtime_residency_try_grow_storage(
        residency, &state->retirement, batch, out_admitted, out_acquisition);
    iree_allocator_free(state->host_allocator, ranges);
    return status;
  }
  IREE_RETURN_IF_ERROR(loom_runtime_storage_allocate_fixed(
      state->execution, loom_runtime_pool_storage(state->pool),
      &state->retirement, batch, state->host_allocator));
  *out_admitted = true;
  return iree_ok_status();
}

iree_status_t loom_serve_text_state_resize(loom_serve_text_state_t* state,
                                           iree_host_size_t row_count,
                                           loom_serve_text_storage_t* storage,
                                           iree_hal_buffer_t** replacements) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_ASSERT(!state->prepared_reservations);
  loom_serve_text_state_complete_backing(state);
  const iree_host_size_t previous_count = state->row_count;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, loom_serve_text_state_resize_directories(
              state, row_count, storage->recurrent.capacity));
  loom_serve_text_storage_deinitialize(&state->storage);
  state->storage = *storage;
  memset(storage, 0, sizeof(*storage));

  iree_hal_transfer_operation_t
      transfers[2 * LOOM_SERVE_TEXT_STORAGE_ALLOCATION_COUNT + 4];
  iree_hal_transfer_region_t transfers_regions[IREE_ARRAYSIZE(transfers)];
  iree_host_size_t transfer_count = 0;
  iree_hal_buffer_t* previous[LOOM_SERVE_TEXT_STORAGE_ALLOCATION_COUNT] = {0};
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(previous) && iree_status_is_ok(status); ++i) {
    iree_hal_buffer_t** root = loom_serve_text_state_allocation(state, i);
    const loom_serve_text_allocation_t* record = &state->storage.allocations[i];
    const iree_device_size_t length = record->length;
    iree_hal_buffer_t* replacement = replacements[i];
    replacements[i] = NULL;
    if (!replacement && !state->memory.buffers[i]) {
      continue;
    }
    if (state->memory.buffers[i]) {
      if (length <= iree_hal_buffer_byte_length(*root)) {
        // The cache can expose new bytes without changing its mappings.
        status = loom_runtime_virtual_buffer_grow_async(
            state->memory.buffers[i], length, NULL, 0, NULL, 0,
            &state->memory.growth.operations[i]);
        continue;
      }
      status = iree_hal_semaphore_create(
          state->device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
          IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &state->memory.growth.semaphores[i]);
      if (iree_status_is_ok(status)) {
        // Snapshot prior GPU work so the relocation unbind host-waits for it
        // before unmapping the old address. Without this, in-flight kernels
        // using the old translation can observe a page fault (DEVICE_LOST).
        const loom_runtime_execution_frontier_t frontier =
            loom_runtime_execution_frontier(state->execution);
        status = loom_runtime_virtual_buffer_grow_async(
            state->memory.buffers[i], length, frontier.semaphores[0],
            frontier.values[0], state->memory.growth.semaphores[i], 1,
            &state->memory.growth.operations[i]);
      }
      if (iree_status_is_ok(status)) {
        uint64_t value = 1;
        status = loom_runtime_execution_barrier(
            state->execution,
            (iree_hal_semaphore_list_t){1, &state->memory.growth.semaphores[i],
                                        &value});
        replacement =
            loom_runtime_virtual_buffer_handle(state->memory.buffers[i]);
        iree_hal_buffer_retain(replacement);
      }
      if (iree_status_is_ok(status)) {
        status = loom_runtime_retirement_track(&state->retirement, &replacement,
                                               state->host_allocator);
      }
    }
    if (iree_status_is_ok(status)) {
      previous[i] = *root;
      *root = replacement;
      replacement = NULL;
      if (i == 6 && !record->cache) {
        // Endpoint carry follows the resident bank, so only that small tail
        // changes offset. The large recurrent arena remains append-only.
        const uint64_t offset = previous_count * state->storage.carry_stride;
        transfers_regions[transfer_count] = (iree_hal_transfer_region_t){
            .row_length = offset, .row_count = 1, .slice_count = 1};
        transfers[transfer_count] = (iree_hal_transfer_operation_t){
            .type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY,
            .copy = {.source_buffer = previous[i],
                     .target_buffer = *root,
                     .region = &transfers_regions[transfer_count]}};
        ++transfer_count;
        if (state->checkpoints.capacity) {
          transfers_regions[transfer_count] = (iree_hal_transfer_region_t){
              .row_length =
                  state->checkpoints.capacity * state->storage.carry_stride,
              .row_count = 1,
              .slice_count = 1};
          transfers[transfer_count] = (iree_hal_transfer_operation_t){
              .type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY,
              .copy = {.source_buffer = previous[i],
                       .source_offset = offset,
                       .target_buffer = *root,
                       .target_offset = row_count * state->storage.carry_stride,
                       .region = &transfers_regions[transfer_count]}};
          ++transfer_count;
        }
      } else if (!state->memory.buffers[i] && i != 3 && i != 10) {
        transfers_regions[transfer_count] = (iree_hal_transfer_region_t){
            .row_length = iree_hal_buffer_byte_length(previous[i]),
            .row_count = 1,
            .slice_count = 1};
        transfers[transfer_count] = (iree_hal_transfer_operation_t){
            .type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY,
            .copy = {.source_buffer = previous[i],
                     .target_buffer = *root,
                     .region = &transfers_regions[transfer_count]}};
        ++transfer_count;
      }
    }
    iree_hal_buffer_release(replacement);
  }
  if (iree_status_is_ok(status)) {
    const iree_host_size_t slots[] = {3, 10};
    for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(slots); ++i) {
      iree_hal_buffer_t* table =
          *loom_serve_text_state_allocation(state, slots[i]);
      const iree_const_byte_span_t origins =
          state->storage.bytes[LOOM_SERVE_TEXT_STORAGE_TARGET_ORIGINS + i];
      if (table && origins.data_length) {
        transfers_regions[transfer_count] =
            (iree_hal_transfer_region_t){.row_length = origins.data_length,
                                         .row_count = 1,
                                         .slice_count = 1};
        transfers[transfer_count] = (iree_hal_transfer_operation_t){
            .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
            .upload = {.source = origins.data,
                       .target_buffer = table,
                       .region = &transfers_regions[transfer_count]}};
        ++transfer_count;
      }
      if (table && state->cache.capacity) {
        transfers_regions[transfer_count] = (iree_hal_transfer_region_t){
            .row_length = previous_count * state->storage.blocks_per_row *
                          sizeof(*state->cache.maps),
            .row_count = 1,
            .slice_count = 1};
        transfers[transfer_count] = (iree_hal_transfer_operation_t){
            .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
            .upload = {.source = state->cache.maps,
                       .target_buffer = table,
                       .target_offset = state->storage.map_origin,
                       .region = &transfers_regions[transfer_count]}};
        ++transfer_count;
      }
    }
    uint64_t completion = 0;
    status = loom_runtime_execution_transfer(state->execution, transfer_count,
                                             transfers, &completion);
  }
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(previous); ++i) {
    iree_hal_buffer_release(previous[i]);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_state_resize_views(state);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_state_backing_initialize(state);
  }
  if (state->storage.allocations[6].cache) {
    // Overlapping banks need disjoint copies in reverse order. Report the
    // old positions in the new geometry so trim can release vacated pages.
    for (uint32_t i = state->checkpoints.pool.capacity;
         i && iree_status_is_ok(status); --i) {
      const iree_host_size_t source = previous_count + i - 1;
      if (state->checkpoints.values[i - 1].recurrent_slot != UINT32_MAX) {
        status =
            loom_serve_text_state_copy_carry(state, source, row_count + i - 1);
      }
      if (source < row_count) {
        loom_serve_text_state_backing_row_changed(state->rows[source]);
      } else {
        loom_serve_text_state_backing_checkpoint_changed(
            &state->checkpoints.values[source - row_count]);
      }
    }
  }
  IREE_RETURN_AND_END_ZONE(z0, status);
}

void loom_serve_text_state_complete_resize(loom_serve_text_state_t* state) {
  for (iree_host_size_t i = 0; i < LOOM_SERVE_TEXT_STORAGE_ALLOCATION_COUNT;
       ++i) {
    const bool complete = loom_runtime_memory_operation_is_complete(
        state->memory.growth.operations[i]);
    IREE_ASSERT(complete);
    loom_runtime_memory_operation_free(state->memory.growth.operations[i]);
    state->memory.growth.operations[i] = NULL;
    iree_hal_semaphore_release(state->memory.growth.semaphores[i]);
    state->memory.growth.semaphores[i] = NULL;
  }
  loom_serve_text_storage_release_payloads(&state->storage);
}
