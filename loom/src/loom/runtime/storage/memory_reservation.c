// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/memory_reservation.h"

static void loom_runtime_memory_add_class_demand(
    loom_runtime_memory_demand_t* demand, loom_runtime_backing_kind_t kind,
    uint64_t count, uint64_t bytes, uint64_t cost) {
  switch (kind) {
    case LOOM_RUNTIME_BACKING_PACKED:
      demand->packed_bytes += bytes;
      demand->packed_count += count;
      break;
    case LOOM_RUNTIME_BACKING_WEIGHT:
      demand->weight_bytes += bytes;
      break;
    default:
      demand->dedicated_bytes += bytes;
      demand->dedicated_cost += cost;
      break;
  }
}

// Physical matching is independent of the reservation's role. In particular,
// a bulk root's short tail can share sparse state backing.
static loom_runtime_backing_kind_t loom_runtime_memory_pool_kind(
    const loom_runtime_memory_pool_t* pool, iree_device_size_t size,
    iree_device_size_t alignment) {
  if (size <= pool->packed_request.allocation_size &&
      alignment <= pool->packed_request.min_alignment) {
    return LOOM_RUNTIME_BACKING_PACKED;
  }
  if (size == pool->weight_request.allocation_size &&
      alignment <= pool->weight_request.min_alignment) {
    return LOOM_RUNTIME_BACKING_WEIGHT;
  }
  return LOOM_RUNTIME_BACKING_DEDICATED;
}

static iree_status_t loom_runtime_virtual_buffer_allocate_metadata(
    loom_runtime_memory_pool_t* pool, loom_runtime_memory_geometry_t geometry,
    iree_device_size_t length, iree_device_size_t alignment,
    loom_runtime_storage_statistics_t* statistics,
    loom_runtime_memory_arena_t* arena,
    loom_runtime_virtual_buffer_t** out_buffer) {
  *out_buffer = NULL;
  if (!length || length > INT64_MAX - geometry.mapping_size) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "invalid virtual buffer extent");
  }
  if (!alignment || geometry.granularity % alignment) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "virtual reservation cannot guarantee alignment %" PRIdsz, alignment);
  }
  const uint64_t count =
      (length + geometry.mapping_size - 1) / geometry.mapping_size;
  const iree_device_size_t tail = length % geometry.mapping_size;
  const iree_device_size_t byte_length =
      length - tail +
      (tail ? iree_device_align(iree_max(tail, geometry.minimum_size),
                                geometry.granularity)
            : 0);
  if (byte_length > geometry.maximum_reservation_size) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "virtual reservation %" PRIdsz
                            " exceeds geometry maximum %" PRIdsz,
                            byte_length, geometry.maximum_reservation_size);
  }
  const iree_host_size_t base_size =
      sizeof(loom_runtime_virtual_buffer_t) +
      (arena ? 0 : sizeof(loom_runtime_memory_target_t));
  if (count > IREE_HOST_SIZE_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "virtual buffer has too many physical slots");
  }
  loom_runtime_virtual_buffer_t* buffer = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(pool->host_allocator, base_size, (void**)&buffer));
  buffer->pool = pool;
  loom_runtime_backing_directory_initialize(pool->host_allocator,
                                            &buffer->backing);
  buffer->statistics = statistics;
  buffer->arena = arena;
  buffer->target =
      arena ? &arena->target : (loom_runtime_memory_target_t*)(buffer + 1);
  buffer->geometry = geometry;
  buffer->alignment = alignment;
  buffer->byte_length = byte_length;
  buffer->user_length = length;
  buffer->slab_count = (iree_host_size_t)count;
  buffer->regular_kind = loom_runtime_memory_pool_kind(
      pool, geometry.mapping_size, geometry.granularity);
  buffer->tail_kind = loom_runtime_memory_pool_kind(
      pool, loom_runtime_memory_slab_length(buffer, count - 1),
      geometry.granularity);
  iree_status_t status = iree_ok_status();
  if (buffer->regular_kind == LOOM_RUNTIME_BACKING_DEDICATED) {
    const iree_hal_pool_reservation_request_t request =
        iree_hal_make_pool_reservation_request(geometry.mapping_size,
                                               geometry.granularity);
    status = iree_hal_slab_pool_query_allocation_cost(
        pool->source.pool, 1, &request, &buffer->regular_cost);
  }
  if (iree_status_is_ok(status) &&
      buffer->tail_kind == LOOM_RUNTIME_BACKING_DEDICATED) {
    const iree_hal_pool_reservation_request_t request =
        iree_hal_make_pool_reservation_request(
            loom_runtime_memory_slab_length(buffer, count - 1),
            geometry.granularity);
    status = iree_hal_slab_pool_query_allocation_cost(
        pool->source.pool, 1, &request, &buffer->tail_cost);
  }
  if (iree_status_is_ok(status)) {
    *out_buffer = buffer;
  } else {
    iree_allocator_free(pool->host_allocator, buffer);
  }
  return status;
}

const iree_hal_asan_pool_options_t* loom_runtime_memory_pool_asan(
    const loom_runtime_memory_pool_t* pool) {
  return &pool->asan;
}

void loom_runtime_memory_address_deinitialize(
    loom_runtime_memory_address_t* address) {
  iree_hal_resource_release(address->asan_owner);
  iree_hal_buffer_release(address->handle);
  *address = (loom_runtime_memory_address_t){0};
}

void loom_runtime_memory_address_advise(
    const loom_runtime_memory_address_t* address,
    iree_device_size_t user_length) {
  const iree_hal_buffer_t* handle = address->handle;
  const iree_hal_buffer_range_advice_t* advice = handle->memory.backing->advice;
  const iree_hal_asan_allocation_layout_t layout = {
      .backing_length = iree_hal_buffer_byte_length(handle),
      .user_length = user_length,
  };
  advice->advise_asan(advice->user_data, handle->memory.offset,
                      user_length ? IREE_HAL_ASAN_RANGE_ADVICE_FLAG_ALLOCATED
                                  : IREE_HAL_ASAN_RANGE_ADVICE_FLAG_RELEASED,
                      &layout);
}

// Consumes the new handle, including on failure. Each independently owned
// range needs only whole-range updates. A child allocator prepares finer
// updates on the actual parent range it acquires.
static iree_status_t loom_runtime_memory_address_initialize(
    loom_runtime_memory_pool_t* pool, iree_hal_buffer_t* handle,
    iree_device_size_t user_length,
    loom_runtime_memory_address_t* out_address) {
  *out_address = (loom_runtime_memory_address_t){.handle = handle};
  if (!iree_hal_asan_pool_options_is_enabled(&pool->asan)) {
    return iree_ok_status();
  }
  const iree_hal_buffer_range_advice_t* advice = handle->memory.backing->advice;
  iree_hal_buffer_asan_preparation_t preparation = {
      .range = iree_hal_make_buffer_range(handle->memory.offset,
                                          iree_hal_buffer_byte_length(handle)),
      .flags = IREE_HAL_ASAN_PREPARE_FLAG_NONE,
  };
  iree_status_t status =
      advice
          ? advice->prepare_asan(advice->user_data, &pool->asan, &preparation)
          : iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                             "virtual storage has no native ASAN range advice");
  if (iree_status_is_ok(status)) {
    out_address->asan_owner = preparation.owner;
    loom_runtime_memory_address_advise(out_address, user_length);
  } else {
    loom_runtime_memory_address_deinitialize(out_address);
  }
  return status;
}

iree_status_t loom_runtime_memory_address_reserve(
    loom_runtime_memory_pool_t* pool,
    const iree_hal_virtual_buffer_options_t* options,
    iree_device_size_t user_length,
    loom_runtime_memory_address_t* out_address) {
  iree_hal_buffer_t* handle = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_virtual_buffer_create(
      pool->group, pool->scope,
      (iree_hal_virtual_buffer_sources_t){1, &pool->source.pool}, options,
      pool->host_allocator, &handle));
  return loom_runtime_memory_address_initialize(pool, handle, user_length,
                                                out_address);
}

iree_status_t loom_runtime_virtual_buffer_allocate(
    loom_runtime_memory_pool_t* pool, loom_runtime_memory_geometry_t geometry,
    iree_device_size_t length, iree_device_size_t alignment,
    loom_runtime_storage_statistics_t* statistics,
    loom_runtime_virtual_buffer_t** out_buffer) {
  *out_buffer = NULL;
  loom_runtime_virtual_buffer_t* buffer = NULL;
  IREE_RETURN_IF_ERROR(loom_runtime_virtual_buffer_allocate_metadata(
      pool, geometry, length, alignment, statistics, NULL, &buffer));
  // Loom replaces regular slots in mapping_size units, but packed tails may
  // source any native-granularity slice from a shared physical parent.
  const iree_hal_virtual_buffer_options_t options = {
      .byte_length = buffer->byte_length,
      .min_alignment = alignment,
      .mapping_granularity = geometry.granularity,
  };
  iree_status_t status = loom_runtime_memory_address_reserve(
      pool, &options, length, &buffer->address);
  if (iree_status_is_ok(status)) {
    pool->statistics.reserved_bytes += buffer->byte_length;
    statistics->reserved_bytes += buffer->byte_length;
    *out_buffer = buffer;
  } else {
    loom_runtime_backing_directory_deinitialize(&buffer->backing);
    iree_allocator_free(pool->host_allocator, buffer);
  }
  return status;
}

iree_status_t loom_runtime_memory_arena_allocate(
    loom_runtime_memory_pool_t* pool, loom_runtime_memory_geometry_t geometry,
    iree_device_size_t length, loom_runtime_memory_arena_t** out_arena) {
  *out_arena = NULL;
  if (!length || length > INT64_MAX - geometry.granularity) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "invalid virtual arena extent");
  }
  length = iree_device_align(length, geometry.granularity);
  if (length > geometry.maximum_reservation_size) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "virtual arena %" PRIdsz
                            " exceeds geometry maximum %" PRIdsz,
                            length, geometry.maximum_reservation_size);
  }
  loom_runtime_memory_arena_t* arena = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(pool->host_allocator,
                                             sizeof(*arena), (void**)&arena));
  arena->pool = pool;
  arena->geometry = geometry;
  const iree_hal_memory_tlsf_options_t range_options = {
      .range_length = length,
      .alignment = geometry.granularity,
      // Range allocation is registration work; metadata grows with live banks.
      .initial_block_capacity = 8,
      // Ranges are returned only after their complete consumer lease retires.
      .frontier_capacity = 1,
  };
  iree_status_t status = iree_hal_memory_tlsf_initialize(
      range_options, pool->host_allocator, &arena->ranges);
  if (iree_status_is_ok(status)) {
    const iree_hal_virtual_buffer_options_t options = {
        .byte_length = length,
        .min_alignment = geometry.granularity,
        .mapping_granularity = geometry.granularity,
    };
    status =
        loom_runtime_memory_address_reserve(pool, &options, 0, &arena->address);
    if (!iree_status_is_ok(status)) {
      iree_hal_memory_tlsf_deinitialize(&arena->ranges);
    }
  }
  if (iree_status_is_ok(status)) {
    pool->statistics.reserved_bytes += length;
    *out_arena = arena;
  } else {
    iree_allocator_free(pool->host_allocator, arena);
  }
  return status;
}

iree_hal_buffer_t* loom_runtime_memory_arena_handle(
    const loom_runtime_memory_arena_t* arena) {
  return arena->address.handle;
}

iree_status_t loom_runtime_virtual_buffer_try_allocate_in_arena(
    loom_runtime_memory_arena_t* arena, iree_device_size_t length,
    iree_device_size_t alignment, loom_runtime_storage_statistics_t* statistics,
    loom_runtime_virtual_buffer_t** out_buffer) {
  *out_buffer = NULL;
  IREE_RETURN_IF_ERROR(iree_status_clone(arena->target.failure));
  IREE_ASSERT(!arena->target.detached);
  loom_runtime_virtual_buffer_t* buffer = NULL;
  IREE_RETURN_IF_ERROR(loom_runtime_virtual_buffer_allocate_metadata(
      arena->pool, arena->geometry, length, alignment, statistics, arena,
      &buffer));
  iree_hal_memory_tlsf_allocation_t allocation;
  iree_hal_memory_tlsf_allocate_result_t result;
  iree_status_t status = iree_hal_memory_tlsf_try_allocate(
      &arena->ranges, buffer->byte_length, &allocation, &result);
  if (iree_status_is_ok(status) && result == IREE_HAL_MEMORY_TLSF_ALLOCATE_OK) {
    buffer->block_index = allocation.block_index;
    iree_hal_buffer_t* handle = NULL;
    status = iree_hal_buffer_subspan(arena->address.handle, allocation.offset,
                                     buffer->byte_length,
                                     arena->pool->host_allocator, &handle);
    if (iree_status_is_ok(status)) {
      status = loom_runtime_memory_address_initialize(arena->pool, handle,
                                                      length, &buffer->address);
    }
    if (iree_status_is_ok(status)) {
      statistics->reserved_bytes += buffer->byte_length;
      *out_buffer = buffer;
    } else {
      iree_hal_memory_tlsf_free(&arena->ranges, allocation.block_index, NULL);
    }
  }
  if (!*out_buffer) {
    loom_runtime_backing_directory_deinitialize(&buffer->backing);
    iree_allocator_free(arena->pool->host_allocator, buffer);
  }
  return status;
}

iree_status_t loom_runtime_virtual_buffer_allocate_in_arena(
    loom_runtime_memory_arena_t* arena, iree_device_size_t length,
    iree_device_size_t alignment, loom_runtime_storage_statistics_t* statistics,
    loom_runtime_virtual_buffer_t** out_buffer) {
  IREE_RETURN_IF_ERROR(loom_runtime_virtual_buffer_try_allocate_in_arena(
      arena, length, alignment, statistics, out_buffer));
  if (!*out_buffer) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "no arena range for %" PRIdsz " bytes (largest free block %" PRIdsz
        " bytes)",
        length, iree_hal_memory_tlsf_largest_free_block(&arena->ranges));
  }
  return iree_ok_status();
}

void loom_runtime_memory_arena_free(loom_runtime_memory_arena_t* arena) {
  if (!arena) {
    return;
  }
  IREE_ASSERT(!arena->ranges.allocation_count);
  IREE_ASSERT(!arena->target.mapping_completion);
  arena->pool->statistics.reserved_bytes -=
      iree_hal_buffer_byte_length(arena->address.handle);
  loom_runtime_memory_address_deinitialize(&arena->address);
  iree_status_free(arena->target.failure);
  iree_hal_memory_tlsf_deinitialize(&arena->ranges);
  iree_allocator_free(arena->pool->host_allocator, arena);
}

void loom_runtime_memory_range_add_demand(
    loom_runtime_memory_demand_t* demand,
    const loom_runtime_virtual_buffer_t* buffer, iree_host_size_t index,
    iree_host_size_t count) {
  if (index + count == buffer->slab_count) {
    const iree_host_size_t tail = buffer->slab_count - 1;
    loom_runtime_memory_add_class_demand(
        demand, buffer->tail_kind, 1,
        loom_runtime_memory_slab_length(buffer, tail), buffer->tail_cost);
    --count;
  }
  loom_runtime_memory_add_class_demand(demand, buffer->regular_kind, count,
                                       count * buffer->geometry.mapping_size,
                                       count * buffer->regular_cost);
}

iree_status_t loom_runtime_memory_assign_backing(
    loom_runtime_virtual_buffer_t* buffer, iree_host_size_t index,
    iree_host_size_t count, loom_runtime_backing_slot_t slot) {
  const iree_host_size_t end = index + count;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = index; i < end && iree_status_is_ok(status);) {
    loom_runtime_backing_group_t* group = loom_runtime_backing_directory_find(
        &buffer->backing, i / LOOM_RUNTIME_BACKING_GROUP_SIZE);
    const uint64_t mask = loom_runtime_backing_group_mask(i, end);
    const loom_runtime_backing_slot_t first = {
        slot.parent, slot.offset + (i - index) * buffer->geometry.mapping_size};
    status = loom_runtime_backing_group_assign(
        group, buffer->backing.host_allocator, mask,
        buffer->geometry.mapping_size, first);
    i += iree_math_count_ones_u64(mask);
  }
  return status;
}

void loom_runtime_memory_clear_backing(loom_runtime_virtual_buffer_t* buffer,
                                       iree_host_size_t index,
                                       iree_host_size_t count) {
  const iree_host_size_t end = index + count;
  for (iree_host_size_t i = index; i < end;) {
    loom_runtime_backing_group_t* group = loom_runtime_backing_directory_find(
        &buffer->backing, i / LOOM_RUNTIME_BACKING_GROUP_SIZE);
    const uint64_t mask = loom_runtime_backing_group_mask(i, end);
    loom_runtime_backing_group_clear(group, buffer->backing.host_allocator,
                                     mask, buffer->geometry.mapping_size);
    i += iree_math_count_ones_u64(mask);
  }
}

iree_hal_buffer_t* loom_runtime_virtual_buffer_handle(
    const loom_runtime_virtual_buffer_t* buffer) {
  return buffer->address.handle;
}

iree_device_size_t loom_runtime_virtual_buffer_mapping_size(
    const loom_runtime_virtual_buffer_t* buffer) {
  return buffer->geometry.mapping_size;
}

iree_host_size_t loom_runtime_virtual_buffer_slab_count(
    const loom_runtime_virtual_buffer_t* buffer) {
  return buffer->slab_count;
}

iree_hal_buffer_binding_t loom_runtime_virtual_buffer_backing(
    const loom_runtime_virtual_buffer_t* buffer, iree_host_size_t slab_index) {
  const loom_runtime_backing_group_t* group =
      loom_runtime_backing_directory_find_const(
          &buffer->backing, slab_index / LOOM_RUNTIME_BACKING_GROUP_SIZE);
  const loom_runtime_backing_slot_t slot = loom_runtime_backing_group_slot(
      group, (int)(slab_index % LOOM_RUNTIME_BACKING_GROUP_SIZE),
      buffer->geometry.mapping_size);
  return (iree_hal_buffer_binding_t){
      loom_runtime_backing_pages_buffer(slot), slot.offset,
      loom_runtime_memory_slab_length(buffer, slab_index)};
}

loom_runtime_memory_demand_t loom_runtime_virtual_buffer_missing_demand(
    const loom_runtime_virtual_buffer_t* buffer) {
  loom_runtime_memory_demand_t demand = {0};
  const uint64_t regular_count =
      buffer->byte_length / buffer->geometry.mapping_size;
  const uint64_t regular_bytes =
      (regular_count - buffer->backed_regular_count) *
      buffer->geometry.mapping_size;
  switch (buffer->regular_kind) {
    case LOOM_RUNTIME_BACKING_PACKED:
      demand.packed_bytes = regular_bytes;
      demand.packed_count = regular_count - buffer->backed_regular_count;
      break;
    case LOOM_RUNTIME_BACKING_WEIGHT:
      demand.weight_bytes = regular_bytes;
      break;
    default:
      demand.dedicated_bytes = regular_bytes;
      demand.dedicated_cost =
          (regular_count - buffer->backed_regular_count) * buffer->regular_cost;
      break;
  }
  if (regular_count < buffer->slab_count) {
    const loom_runtime_backing_group_t* group =
        loom_runtime_backing_directory_find_const(
            &buffer->backing, regular_count / LOOM_RUNTIME_BACKING_GROUP_SIZE);
    const uint64_t bit = UINT64_C(1)
                         << (regular_count % LOOM_RUNTIME_BACKING_GROUP_SIZE);
    if (!group || !((group->published | group->in_flight) & bit)) {
      loom_runtime_memory_range_add_demand(&demand, buffer, regular_count, 1);
    }
  }
  return demand;
}

bool loom_runtime_virtual_buffer_is_backed(
    const loom_runtime_virtual_buffer_t* buffer, iree_device_size_t offset,
    iree_device_size_t length) {
  if (!length) {
    return true;
  }
  const uint64_t begin = offset / buffer->geometry.mapping_size;
  const uint64_t end =
      (offset + length - 1) / buffer->geometry.mapping_size + 1;
  for (iree_host_size_t index = begin; index < end;) {
    const loom_runtime_backing_group_t* group =
        loom_runtime_backing_directory_find_const(
            &buffer->backing, index / LOOM_RUNTIME_BACKING_GROUP_SIZE);
    const uint64_t mask = loom_runtime_backing_group_mask(index, end);
    if (!group || (group->published & mask) != mask) {
      return false;
    }
    index += iree_math_count_ones_u64(mask);
  }
  return true;
}

void loom_runtime_virtual_buffer_select_backing(
    loom_runtime_virtual_buffer_t* buffer, iree_device_size_t offset,
    iree_device_size_t length) {
  loom_runtime_backing_cursor_t cursor = loom_runtime_memory_range_iterate(
      &(loom_runtime_memory_range_t){buffer, offset, length});
  uint64_t mask;
  loom_runtime_backing_group_t* group;
  while ((group = loom_runtime_backing_directory_next(&cursor, &mask))) {
    group->selected |= mask & (group->published | group->in_flight);
  }
}

iree_status_t loom_runtime_virtual_buffer_visit_backing(
    loom_runtime_virtual_buffer_t* buffer,
    iree_status_t (*visitor)(void* user_data, iree_device_size_t offset,
                             iree_device_size_t length),
    void* user_data) {
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < buffer->backing.capacity; ++i) {
    loom_runtime_backing_group_t* group = &buffer->backing.groups[i];
    uint64_t selected = group->selected;
    group->selected = 0;
    while (selected && visitor && iree_status_is_ok(status)) {
      int position;
      const iree_host_size_t count =
          loom_runtime_backing_take_run(&selected, &position);
      const iree_host_size_t index =
          group->index * LOOM_RUNTIME_BACKING_GROUP_SIZE + position;
      status = visitor(user_data, index * buffer->geometry.mapping_size,
                       loom_runtime_memory_range_length(buffer, index, count));
    }
  }
  return status;
}

// A short final page contributes its actual byte length to every observation.
static uint64_t loom_runtime_memory_mask_bytes(
    const loom_runtime_virtual_buffer_t* buffer, iree_host_size_t group_index,
    uint64_t mask) {
  const uint64_t stride = buffer->geometry.mapping_size;
  const iree_host_size_t last = buffer->slab_count - 1;
  uint64_t bytes = (uint64_t)iree_math_count_ones_u64(mask) * stride;
  if (group_index == last / LOOM_RUNTIME_BACKING_GROUP_SIZE &&
      (mask & (UINT64_C(1) << (last % LOOM_RUNTIME_BACKING_GROUP_SIZE)))) {
    bytes -= stride - loom_runtime_memory_slab_length(buffer, last);
  }
  return bytes;
}

iree_status_t loom_runtime_memory_ranges_footprint(
    iree_host_size_t range_count, const loom_runtime_memory_range_t* ranges,
    loom_runtime_memory_footprint_t* out_footprint) {
  *out_footprint = (loom_runtime_memory_footprint_t){0};
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t r = 0; r < range_count && iree_status_is_ok(status);
       ++r) {
    loom_runtime_virtual_buffer_t* buffer = ranges[r].buffer;
    const iree_host_size_t end = loom_runtime_memory_range_end(&ranges[r]);
    for (iree_host_size_t i = ranges[r].offset / buffer->geometry.mapping_size;
         i < end && iree_status_is_ok(status);) {
      const uint64_t mask = loom_runtime_backing_group_mask(i, end);
      loom_runtime_backing_group_t* group = NULL;
      status = loom_runtime_backing_directory_insert(
          &buffer->backing, i / LOOM_RUNTIME_BACKING_GROUP_SIZE, &group);
      if (iree_status_is_ok(status)) {
        const uint64_t selected = mask & ~group->selected;
        group->selected |= selected;
        const uint64_t total =
            loom_runtime_memory_mask_bytes(buffer, group->index, selected);
        const uint64_t missing = loom_runtime_memory_mask_bytes(
            buffer, group->index,
            selected & ~(group->published | group->in_flight));
        out_footprint->total_bytes +=
            iree_min(total, UINT64_MAX - out_footprint->total_bytes);
        out_footprint->missing_bytes +=
            iree_min(missing, UINT64_MAX - out_footprint->missing_bytes);
      }
      i += iree_math_count_ones_u64(mask);
    }
  }
  for (iree_host_size_t r = 0; r < range_count; ++r) {
    loom_runtime_virtual_buffer_t* buffer = ranges[r].buffer;
    loom_runtime_backing_cursor_t cursor =
        loom_runtime_memory_range_iterate(&ranges[r]);
    loom_runtime_backing_group_t* group;
    uint64_t mask;
    while ((group = loom_runtime_backing_directory_next(&cursor, &mask))) {
      group->selected &= ~mask;
      loom_runtime_backing_directory_prune(&buffer->backing, group);
    }
    if (iree_status_is_ok(status)) {
      status = loom_runtime_backing_directory_shrink(&buffer->backing);
    }
  }
  return status;
}
