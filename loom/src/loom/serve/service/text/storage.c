// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/storage.h"

#include <string.h>

void loom_serve_text_storage_release_payloads(
    loom_serve_text_storage_t* storage) {
  for (iree_host_size_t i = 0; i < LOOM_SERVE_TEXT_STORAGE_RESULT_COUNT; ++i) {
    iree_vm_buffer_release(storage->buffers[i]);
  }
  memset(storage->buffers, 0, sizeof(storage->buffers));
  memset(storage->bytes, 0, sizeof(storage->bytes));
}

void loom_serve_text_storage_deinitialize(loom_serve_text_storage_t* storage) {
  loom_serve_text_storage_release_payloads(storage);
  iree_allocator_free(storage->host_allocator, storage->regions);
  memset(storage, 0, sizeof(*storage));
}

// Source records cross the external model boundary once. Native consumers use
// the established sizes directly; HAL owns allocation and subspan validation.
iree_status_t loom_serve_text_storage_initialize(
    const iree_vm_ref_types_t* types, iree_vm_variant_t* results,
    iree_host_size_t row_count, iree_host_size_t context_capacity,
    iree_host_size_t pool_capacity, iree_allocator_t host_allocator,
    loom_serve_text_storage_t* out_storage) {
  *out_storage = (loom_serve_text_storage_t){.host_allocator = host_allocator};
  const iree_host_size_t lengths[] = {
      LOOM_SERVE_TEXT_STORAGE_ALLOCATION_COUNT * 3 * sizeof(int64_t),
      row_count * 4 * 2 * sizeof(int64_t),
      0,
      0,
      8 * sizeof(int64_t),
  };
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < LOOM_SERVE_TEXT_STORAGE_RESULT_COUNT && iree_status_is_ok(status);
       ++i) {
    status = iree_vm_buffer_ptr_from_variant_move(types, &results[i],
                                                  &out_storage->buffers[i]);
    const iree_host_size_t length =
        out_storage->buffers[i] ? iree_vm_buffer_length(out_storage->buffers[i])
                                : 0;
    const bool geometry = i == LOOM_SERVE_TEXT_STORAGE_GEOMETRY;
    const bool origins = i == LOOM_SERVE_TEXT_STORAGE_TARGET_ORIGINS ||
                         i == LOOM_SERVE_TEXT_STORAGE_DRAFT_ORIGINS;
    if (iree_status_is_ok(status) &&
        (!out_storage->buffers[i] ||
         (!origins &&
          (geometry ? (length < lengths[i] || (length - lengths[i]) % 40)
                    : length != lengths[i])))) {
      status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "source storage result %zu has invalid size", i);
    }
    if (iree_status_is_ok(status)) {
      status = iree_vm_buffer_map_read(out_storage->buffers[i], 0, length,
                                       &out_storage->bytes[i]);
    }
  }
  IREE_RETURN_IF_ERROR(status);
  for (iree_host_size_t i = 0; i < LOOM_SERVE_TEXT_STORAGE_ALLOCATION_COUNT &&
                               iree_status_is_ok(status);
       ++i) {
    const uint8_t* record =
        out_storage->bytes[LOOM_SERVE_TEXT_STORAGE_ALLOCATIONS].data + i * 24;
    loom_serve_text_allocation_t* allocation = &out_storage->allocations[i];
    allocation->length = iree_unaligned_load_le_u64(record);
    allocation->alignment = iree_unaligned_load_le_u64(record + 8);
    allocation->clear_length = iree_unaligned_load_le_u64(record + 16);
    if (allocation->length > INT64_MAX ||
        allocation->clear_length > allocation->length ||
        !allocation->alignment ||
        !iree_is_power_of_two_uint64(allocation->alignment)) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "invalid source allocation record %zu", i);
    }
  }
  IREE_RETURN_IF_ERROR(status);
  const uint8_t* geometry =
      out_storage->bytes[LOOM_SERVE_TEXT_STORAGE_GEOMETRY].data;
  const uint64_t block_size = iree_unaligned_load_le_u64(geometry);
  const uint64_t map_origin = iree_unaligned_load_le_u64(geometry + 8);
  const uint64_t carry_stride = iree_unaligned_load_le_u64(geometry + 16);
  const uint64_t feedback_split = iree_unaligned_load_le_u64(geometry + 24);
  if (!block_size || block_size > UINT32_MAX || pool_capacity % block_size ||
      pool_capacity / block_size > UINT32_MAX || map_origin > INT64_MAX ||
      carry_stride > INT64_MAX / row_count || !feedback_split ||
      feedback_split > INT64_MAX) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "source cache geometry cannot represent this pool");
  }
  out_storage->block_size = (iree_host_size_t)block_size;
  out_storage->map_origin = map_origin;
  out_storage->blocks_per_row =
      iree_host_size_ceil_div(context_capacity, (iree_host_size_t)block_size);
  out_storage->carry_stride = carry_stride;
  if (carry_stride) {
    out_storage->carry_capacity =
        out_storage->allocations[6].length / carry_stride;
  }
  out_storage->feedback_split = feedback_split;
  const uint64_t slot_origin = iree_unaligned_load_le_u64(geometry + 32);
  const uint64_t slot_stride = iree_unaligned_load_le_u64(geometry + 40);
  const uint64_t slot_length = iree_unaligned_load_le_u64(geometry + 48);
  const uint64_t slot_count = iree_unaligned_load_le_u64(geometry + 56);
  const uint64_t arena_length = out_storage->allocations[1].length;
  if (!slot_length || slot_stride < slot_length || slot_count < row_count ||
      slot_count > UINT32_MAX || slot_origin > arena_length ||
      slot_length > arena_length - slot_origin ||
      slot_count - 1 >
          (arena_length - slot_origin - slot_length) / slot_stride) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "source recurrent slots exceed private storage");
  }
  out_storage->recurrent.origin = slot_origin;
  out_storage->recurrent.stride = slot_stride;
  out_storage->recurrent.length = slot_length;
  out_storage->recurrent.capacity = (uint32_t)slot_count;
  uint64_t private_begin = slot_origin;
  uint64_t private_end =
      slot_origin + (slot_count - 1) * slot_stride + slot_length;
  // Row-private views must not alias any independently reusable state slot.
  for (iree_host_size_t i = 0; i < row_count * 4; ++i) {
    const uint8_t* view =
        out_storage->bytes[LOOM_SERVE_TEXT_STORAGE_VIEWS].data + i * 16;
    const uint64_t origin = iree_unaligned_load_le_u64(view);
    const uint64_t length = iree_unaligned_load_le_u64(view + 8);
    const bool required = i % 4 != 1 || !pool_capacity;
    if ((length != 0) != required || origin > arena_length ||
        length > arena_length - origin) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source private view %zu exceeds storage", i);
    }
    uint64_t slot = 0;
    if (origin >= slot_origin) {
      slot = (origin - slot_origin) / slot_stride;
      slot += (origin - slot_origin) % slot_stride >= slot_length;
    }
    if (length && slot < slot_count &&
        slot_origin + slot * slot_stride < origin + length) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source private view %zu aliases recurrent state",
                              i);
    }
    if (length) {
      private_begin = iree_min(private_begin, origin);
      private_end = iree_max(private_end, origin + length);
    }
  }
  // The native owner interprets page maps, not the model's preceding origin
  // records. Optional unallocated tables have no upload or map consumers.
  const iree_host_size_t table_allocations[] = {3, 10};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(table_allocations); ++i) {
    const uint64_t length =
        out_storage->allocations[table_allocations[i]].length;
    if (!length) {
      continue;
    }
    const iree_host_size_t payload_length =
        out_storage->bytes[LOOM_SERVE_TEXT_STORAGE_TARGET_ORIGINS + i]
            .data_length;
    if (payload_length > length ||
        (pool_capacity &&
         (map_origin < payload_length || map_origin > length ||
          out_storage->blocks_per_row >
              (length - map_origin) / (row_count * sizeof(uint32_t))))) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source table %zu cannot fit its origin "
                              "payload and page maps",
                              i);
    }
  }
  out_storage->region_count =
      (out_storage->bytes[LOOM_SERVE_TEXT_STORAGE_GEOMETRY].data_length - 64) /
      40;
  if ((out_storage->region_count != 0) != (pool_capacity != 0)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "pooled state requires source cache regions");
  }
  if (!out_storage->region_count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      host_allocator, out_storage->region_count, sizeof(*out_storage->regions),
      (void**)&out_storage->regions));
  for (iree_host_size_t i = 0; i < out_storage->region_count; ++i) {
    const uint8_t* record = geometry + 64 + i * 40;
    const uint64_t allocation = iree_unaligned_load_le_u64(record);
    const uint64_t origin = iree_unaligned_load_le_u64(record + 8);
    const uint64_t count = iree_unaligned_load_le_u64(record + 16);
    const uint64_t stride = iree_unaligned_load_le_u64(record + 24);
    const uint64_t block_bytes = iree_unaligned_load_le_u64(record + 32);
    if (allocation >= LOOM_SERVE_TEXT_STORAGE_ALLOCATION_COUNT || !count ||
        !stride || !block_bytes) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid cache region %zu", i);
    }
    uint64_t region_page_bytes = 0;
    if (!iree_checked_mul_u64(count, block_bytes, &region_page_bytes) ||
        !iree_checked_add_u64(out_storage->page_bytes, region_page_bytes,
                              &out_storage->page_bytes)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "cache page byte size is not representable");
    }
    const uint64_t length = out_storage->allocations[allocation].length;
    const uint64_t clear_length =
        out_storage->allocations[allocation].clear_length;
    const uint64_t blocks = pool_capacity / block_size;
    if (origin < clear_length || origin > length ||
        count - 1 > (length - origin) / stride ||
        block_bytes > (length - origin - (count - 1) * stride) / blocks ||
        block_bytes > stride / blocks) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "cache region %zu exceeds its allocation", i);
    }
    // Cache planes may precede or follow private storage. Initialization's
    // clear extent is independent of that placement: demand-backed private
    // views are initialized when acquired, not when reserving the arena.
    const uint64_t end = origin + (count - 1) * stride + block_bytes * blocks;
    if (allocation == 1 && origin < private_end && private_begin < end) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "cache region %zu overlaps private storage", i);
    }
    out_storage->allocations[allocation].cache = true;
    if (allocation == 6 && carry_stride) {
      out_storage->carry_capacity =
          iree_min(out_storage->carry_capacity, origin / carry_stride);
    }
    out_storage->regions[i] = (loom_serve_text_cache_region_t){
        .allocation = allocation,
        .blocks = {origin, count, stride, block_bytes}};
  }
  return iree_ok_status();
}

typedef struct loom_serve_text_storage_block_run_t {
  // First physical page in this logical-order run.
  uint32_t first;
  // Number of consecutive physical pages.
  uint32_t count;
} loom_serve_text_storage_block_run_t;

iree_status_t loom_serve_text_storage_plan_snapshot(
    const loom_serve_text_storage_t* storage, iree_host_size_t carry_index,
    iree_hal_buffer_t* const* private_views, bool include_carry,
    iree_host_size_t span_count, const loom_serve_text_storage_blocks_t* spans,
    iree_allocator_t host_allocator, iree_host_size_t* out_count,
    loom_runtime_snapshot_range_t** out_ranges) {
  *out_count = 0;
  *out_ranges = NULL;
  include_carry &= storage->carry_stride != 0;
  uint32_t run_count = 0;
  uint64_t previous = UINT64_MAX;
  for (iree_host_size_t span = 0; span < span_count; ++span) {
    for (uint32_t i = 0; i < spans[span].count; ++i) {
      const uint32_t block = spans[span].values[i];
      run_count += !run_count || previous + 1 != block;
      previous = block;
    }
  }
  iree_host_size_t capacity = include_carry ? 1 : 0;
  for (iree_host_size_t i = 0; i < 5; ++i) {
    capacity += private_views[i] != NULL;
  }
  for (iree_host_size_t r = 0; r < storage->region_count; ++r) {
    if (run_count && storage->regions[r].blocks.count >
                         (IREE_HOST_SIZE_MAX - capacity) / run_count) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "snapshot transfer plan exceeds host size");
    }
    capacity += storage->regions[r].blocks.count * run_count;
  }
  if (!capacity) {
    return iree_ok_status();
  }
  // All planes consume the same ordered runs. Keep their construction scratch
  // in the plan allocation instead of rediscovering adjacency for each plane.
  iree_host_size_t allocation_size = 0, runs_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      0, &allocation_size,
      IREE_STRUCT_FIELD(capacity, loom_runtime_snapshot_range_t, NULL),
      IREE_STRUCT_FIELD(run_count, loom_serve_text_storage_block_run_t,
                        &runs_offset)));
  loom_runtime_snapshot_range_t* ranges = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, allocation_size, (void**)&ranges));
  loom_serve_text_storage_block_run_t* runs =
      (loom_serve_text_storage_block_run_t*)((uint8_t*)ranges + runs_offset);
  uint32_t run_index = 0;
  for (iree_host_size_t span = 0; span < span_count; ++span) {
    for (uint32_t i = 0; i < spans[span].count; ++i) {
      const uint32_t block = spans[span].values[i];
      if (!run_index ||
          (uint64_t)runs[run_index - 1].first + runs[run_index - 1].count !=
              block) {
        runs[run_index++] = (loom_serve_text_storage_block_run_t){block, 1};
      } else {
        ++runs[run_index - 1].count;
      }
    }
  }
  iree_host_size_t count = 0;
  for (iree_host_size_t i = 0; i < 5; ++i) {
    if (private_views[i]) {
      ranges[count++] = (loom_runtime_snapshot_range_t){
          1, iree_hal_buffer_byte_offset(private_views[i]),
          iree_hal_buffer_byte_length(private_views[i])};
    }
  }
  if (include_carry) {
    ranges[count++] = (loom_runtime_snapshot_range_t){
        6, carry_index * storage->carry_stride, storage->carry_stride};
  }
  for (iree_host_size_t r = 0; r < storage->region_count; ++r) {
    const loom_serve_text_cache_region_t* region = &storage->regions[r];
    for (iree_host_size_t plane = 0; plane < region->blocks.count; ++plane) {
      for (uint32_t run = 0; run < run_count; ++run) {
        ranges[count++] = (loom_runtime_snapshot_range_t){
            region->allocation,
            region->blocks.origin + plane * region->blocks.stride +
                runs[run].first * region->blocks.block_bytes,
            runs[run].count * region->blocks.block_bytes};
      }
    }
  }
  *out_count = count;
  *out_ranges = ranges;
  return iree_ok_status();
}
