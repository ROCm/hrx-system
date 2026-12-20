// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/rows.h"

#include "loom/runtime/storage/native_batch.h"

void loom_runtime_rows_initialize(iree_allocator_t host_allocator,
                                  loom_runtime_rows_t* out_state) {
  *out_state = (loom_runtime_rows_t){.host_allocator = host_allocator};
  loom_runtime_retirement_initialize(&out_state->retirement);
}

// Requests share a stable fixed prefix. Sparse memory needs independent
// mappings between the prefix and every pair of planes. A fixed device packs
// each row's live planes together and aligns only the next row.
static iree_status_t loom_runtime_rows_prepare_layout(
    loom_runtime_rows_t* state, loom_runtime_pool_t* pool,
    loom_runtime_rows_layout_t layout, iree_device_size_t* out_stream_length) {
  state->rows.bit_count = layout.row_count;
  state->strides[LOOM_RUNTIME_ROWS_INPUT] = layout.input_stride;
  state->strides[LOOM_RUNTIME_ROWS_CONDITIONING] = layout.conditioning_length;
  state->strides[LOOM_RUNTIME_ROWS_STREAM] = layout.stream_stride;
  const iree_device_size_t prefix = layout.row_count * layout.stream_stride;
  *out_stream_length = prefix;
  loom_runtime_row_growth_t growth = {0};
  iree_host_size_t span_count = 0;
  iree_host_size_t range_count = 0;
  if (layout.variable_capacity) {
    span_count = layout.row_count;
    growth.variable_capacity = layout.variable_capacity;
    growth.plane_count = layout.plane_count;
    growth.alignment = layout.alignment;
    const iree_device_size_t quantum =
        state->pool ? loom_runtime_pool_state_geometry(pool).mapping_size
                    : layout.alignment;
    const iree_host_size_t regions = state->pool ? layout.plane_count : 1;
    iree_device_size_t region_stride = 0;
    iree_device_size_t maximum = 0;
    if (!iree_device_size_checked_align(prefix, quantum, &growth.span_origin) ||
        !iree_device_size_checked_align(layout.variable_capacity / regions,
                                        quantum, &region_stride) ||
        !iree_device_size_checked_mul(region_stride, regions,
                                      &growth.span_stride) ||
        !iree_device_size_checked_mul_add(growth.span_origin, span_count,
                                          growth.span_stride, &maximum) ||
        maximum > INT64_MAX) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "stream layout exceeds device address range");
    }
    if (state->pool) {
      *out_stream_length = maximum;
      growth.plane_stride = region_stride;
      if (!iree_host_size_checked_mul_add(LOOM_RUNTIME_ROWS_BUFFER_COUNT + 1,
                                          span_count, regions, &range_count)) {
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "too many stream plane ranges");
      }
    } else {
      growth.fixed_pool = loom_runtime_pool_storage(pool);
    }
  }

  iree_host_size_t length, words, descriptor, current, planned, ranges;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      0, &length,
      IREE_STRUCT_FIELD(iree_bitmap_calculate_words(layout.row_count), uint64_t,
                        &words),
      IREE_STRUCT_FIELD(span_count != 0, loom_runtime_row_growth_t,
                        &descriptor),
      IREE_STRUCT_FIELD(span_count, loom_runtime_row_span_t, &current),
      IREE_STRUCT_FIELD(span_count, loom_runtime_row_span_t, &planned),
      IREE_STRUCT_FIELD(range_count, loom_runtime_memory_range_t, &ranges)));
  uint8_t* data = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(state->host_allocator, length, (void**)&data));
  state->rows.words = (uint64_t*)(data + words);
  if (span_count) {
    growth.spans = (loom_runtime_row_span_t*)(data + current);
    growth.next_spans = (loom_runtime_row_span_t*)(data + planned);
    if (range_count) {
      growth.ranges = (loom_runtime_memory_range_t*)(data + ranges);
    }
    state->growth = (loom_runtime_row_growth_t*)(data + descriptor);
    *state->growth = growth;
  }
  return iree_ok_status();
}

iree_status_t loom_runtime_rows_allocate(
    loom_runtime_rows_t* state, loom_runtime_device_t* device,
    loom_runtime_pool_t* pool, loom_runtime_execution_t* execution,
    iree_host_size_t row_count, iree_device_size_t input_stride,
    iree_device_size_t stream_stride, iree_device_size_t conditioning_length,
    iree_device_size_t alignment, loom_runtime_storage_load_t* load) {
  const loom_runtime_rows_layout_t layout = {
      .row_count = row_count,
      .input_stride = input_stride,
      .stream_stride = stream_stride,
      .conditioning_length = conditioning_length,
      .alignment = alignment,
  };
  return loom_runtime_rows_allocate_layout(state, device, pool, execution,
                                           layout, NULL, load);
}

iree_status_t loom_runtime_rows_allocate_layout(
    loom_runtime_rows_t* state, loom_runtime_device_t* device,
    loom_runtime_pool_t* pool, loom_runtime_execution_t* execution,
    loom_runtime_rows_layout_t layout,
    loom_runtime_memory_arena_t* conditioning_arena,
    loom_runtime_storage_load_t* load) {
  const iree_allocator_t host_allocator = state->host_allocator;
  state->pool = loom_runtime_pool_memory(pool);
  state->execution = execution;
  if (state->pool) {
    IREE_RETURN_IF_ERROR(iree_hal_semaphore_create(
        loom_runtime_device_handle(device), IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
        0, IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &state->backing.semaphore));
  }

  iree_device_size_t stream_length = 0;
  IREE_RETURN_IF_ERROR(
      loom_runtime_rows_prepare_layout(state, pool, layout, &stream_length));
  const iree_device_size_t lengths[LOOM_RUNTIME_ROWS_BUFFER_COUNT] = {
      layout.row_count * layout.input_stride, layout.conditioning_length,
      stream_length};
  if (!state->pool) {
    const loom_runtime_native_batch_t rows = {
        .source = loom_runtime_pool_fixed_source(pool),
        .count = LOOM_RUNTIME_ROWS_BUFFER_COUNT,
        .next = load->bindings,
    };
    IREE_RETURN_IF_ERROR(loom_runtime_native_acquisition_allocate(
        &rows, &state->retirement, load->observer, host_allocator,
        &load->native));
    load->bindings = NULL;
  }
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < LOOM_RUNTIME_ROWS_BUFFER_COUNT && iree_status_is_ok(status); ++i) {
    // Stages take three bindings even if a model uses no separate input or
    // conditioning storage. An unused elastic root never needs backing.
    const iree_device_size_t length = iree_max(lengths[i], 1);
    if (!state->pool) {
      loom_runtime_native_acquisition_set(
          load->native, i,
          iree_hal_make_pool_reservation_request(length, layout.alignment),
          &state->buffers[i]);
      continue;
    }
    iree_hal_buffer_t* root = NULL;
    if (i == LOOM_RUNTIME_ROWS_CONDITIONING && conditioning_arena) {
      if (layout.conditioning_length) {
        status = loom_runtime_virtual_buffer_allocate_in_arena(
            conditioning_arena, length, layout.alignment, &state->statistics,
            &state->reservations[i]);
      }
      root = loom_runtime_memory_arena_handle(conditioning_arena);
    } else {
      status = loom_runtime_virtual_buffer_allocate(
          state->pool, loom_runtime_pool_state_geometry(pool), length,
          layout.alignment, &state->statistics, &state->reservations[i]);
      if (iree_status_is_ok(status)) {
        root = loom_runtime_virtual_buffer_handle(state->reservations[i]);
      }
    }
    if (iree_status_is_ok(status)) {
      state->buffers[i] = root;
      iree_hal_buffer_retain(root);
      status = loom_runtime_retirement_track(
          &state->retirement, &state->buffers[i], host_allocator);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_storage_load_acquire_fixed(
        load, loom_runtime_device_allocation_group(device), host_allocator);
  }
  return status;
}

iree_hal_buffer_t* loom_runtime_rows_buffer(const loom_runtime_rows_t* state,
                                            iree_host_size_t index) {
  return state->buffers[index];
}

// Fixed devices keep the fixed rows at stable offsets and pack the variable
// prefixes into a single binding. In-flight copies retain the previous root.
static iree_status_t loom_runtime_rows_replace_fixed(
    loom_runtime_rows_t* state, iree_device_size_t length) {
  loom_runtime_row_growth_t* growth = state->growth;
  iree_hal_buffer_t** binding = &state->buffers[LOOM_RUNTIME_ROWS_STREAM];
  iree_hal_buffer_t* next = NULL;
  const iree_hal_pool_reservation_request_t request =
      iree_hal_make_pool_reservation_request(length, growth->alignment);
  IREE_RETURN_IF_ERROR(loom_runtime_execution_alloca_from_pool(
      state->execution, growth->fixed_pool, 1, &request, &next));
  iree_status_t status = loom_runtime_retirement_track(
      &state->retirement, &next, state->host_allocator);
  for (iree_host_size_t i = 0;
       i < state->rows.bit_count && iree_status_is_ok(status); ++i) {
    if (!iree_bitmap_test(state->rows, i)) {
      continue;
    }
    const iree_device_size_t stride = state->strides[LOOM_RUNTIME_ROWS_STREAM];
    const loom_runtime_row_span_t* span = &growth->spans[i];
    const iree_hal_transfer_region_t regions[2] = {
        {.row_length = stride, .row_count = 1, .slice_count = 1},
        {.row_length = span->length / growth->plane_count,
         .row_count = growth->plane_count,
         .slice_count = 1,
         .source_strides = {.row_stride = span->length / growth->plane_count},
         .target_strides = {.row_stride = growth->next_spans[i].length /
                                          growth->plane_count}}};
    const iree_hal_transfer_operation_t copies[2] = {
        {.type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY,
         .copy = {.source_buffer = *binding,
                  .source_offset = i * stride,
                  .target_buffer = next,
                  .target_offset = i * stride,
                  .region = &regions[0]}},
        {.type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY,
         .copy = {.source_buffer = *binding,
                  .source_offset = span->offset,
                  .target_buffer = next,
                  .target_offset = growth->next_spans[i].offset,
                  .region = &regions[1]}}};
    uint64_t value = 0;
    status = loom_runtime_execution_transfer(
        state->execution, span->length ? 2 : 1, copies, &value);
  }
  if (iree_status_is_ok(status)) {
    iree_hal_buffer_release(*binding);
    *binding = next;
  } else {
    iree_hal_buffer_release(next);
  }
  return status;
}

static void loom_runtime_rows_publish(loom_runtime_rows_t* state) {
  loom_runtime_row_growth_t* growth = state->growth;
  loom_runtime_row_span_t* old = growth->spans;
  growth->spans = growth->next_spans;
  growth->next_spans = old;
  growth->pending = false;
}

static void loom_runtime_rows_copy_directory(loom_runtime_rows_t* state) {
  loom_runtime_row_growth_t* growth = state->growth;
  memcpy(growth->next_spans, growth->spans,
         state->rows.bit_count * sizeof(*growth->spans));
}

static iree_device_size_t loom_runtime_rows_pack(loom_runtime_rows_t* state) {
  loom_runtime_row_growth_t* growth = state->growth;
  iree_device_size_t cursor = growth->span_origin;
  for (iree_host_size_t i = 0; i < state->rows.bit_count; ++i) {
    if (growth->next_spans[i].length) {
      growth->next_spans[i].offset = cursor;
      cursor +=
          iree_device_align(growth->next_spans[i].length, growth->alignment);
    }
  }
  return cursor;
}

static iree_status_t loom_runtime_rows_reserve_fixed_span(
    loom_runtime_rows_t* state, iree_host_size_t row,
    iree_device_size_t length) {
  loom_runtime_row_growth_t* growth = state->growth;
  iree_hal_buffer_t* buffer = state->buffers[LOOM_RUNTIME_ROWS_STREAM];
  const iree_device_size_t capacity =
      buffer ? iree_hal_buffer_byte_length(buffer) : 0;
  iree_device_size_t end = growth->span_origin;
  for (iree_host_size_t i = 0; i < state->rows.bit_count; ++i) {
    if (growth->spans[i].length) {
      end = iree_max(end, growth->spans[i].offset +
                              iree_device_align(growth->spans[i].length,
                                                growth->alignment));
    }
  }
  if (end <= capacity && length <= capacity - end) {
    growth->spans[row] = (loom_runtime_row_span_t){end, length};
    return iree_ok_status();
  }
  loom_runtime_rows_copy_directory(state);
  growth->next_spans[row].length = length;
  const iree_device_size_t size = loom_runtime_rows_pack(state);
  IREE_RETURN_IF_ERROR(loom_runtime_rows_replace_fixed(state, size));
  loom_runtime_rows_publish(state);
  return iree_ok_status();
}

void loom_runtime_rows_request_length(loom_runtime_rows_t* state,
                                      iree_host_size_t row,
                                      iree_device_size_t length) {
  loom_runtime_row_growth_t* growth = state->growth;
  if (!length || length <= growth->spans[row].length) {
    return;
  }
  if (!growth->pending) {
    loom_runtime_rows_copy_directory(state);
    growth->pending = true;
  }
  if (!state->pool) {
    const iree_device_size_t current = growth->spans[row].length;
    length = iree_max(
        length,
        current + iree_min(current, growth->variable_capacity - current));
  }
  growth->next_spans[row].length =
      iree_max(growth->next_spans[row].length, length);
}

const loom_runtime_row_span_t* loom_runtime_rows_plan(
    loom_runtime_rows_t* state) {
  loom_runtime_row_growth_t* growth = state->growth;
  if (!growth) {
    return NULL;
  }
  if (!growth->pending) {
    return growth->spans;
  }
  if (!state->pool) {
    loom_runtime_rows_pack(state);
  }
  return growth->next_spans;
}

void loom_runtime_rows_discard_plan(loom_runtime_rows_t* state) {
  loom_runtime_row_growth_t* growth = state->growth;
  if (growth) {
    growth->pending = false;
  }
}

// Every plane owns complete mappings, even for a short or unaligned context.
static iree_host_size_t loom_runtime_rows_plane_ranges(
    const loom_runtime_rows_t* state, iree_device_size_t origin,
    iree_device_size_t before, iree_device_size_t after,
    loom_runtime_memory_range_t* ranges) {
  loom_runtime_row_growth_t* growth = state->growth;
  loom_runtime_virtual_buffer_t* buffer =
      state->reservations[LOOM_RUNTIME_ROWS_STREAM];
  const iree_device_size_t mapping =
      loom_runtime_virtual_buffer_mapping_size(buffer);
  const iree_device_size_t start =
      iree_device_align(before / growth->plane_count, mapping);
  const iree_device_size_t end =
      iree_device_align(after / growth->plane_count, mapping);
  if (start == end) {
    return 0;
  }
  for (iree_host_size_t plane = 0; plane < growth->plane_count; ++plane) {
    ranges[plane] = (loom_runtime_memory_range_t){
        buffer, origin + plane * growth->plane_stride + start, end - start};
  }
  return growth->plane_count;
}

// Commit and trim signal inline when their ranges need no mapping changes.
static iree_status_t loom_runtime_rows_import_backing(
    loom_runtime_rows_t* state) {
  ++state->backing.value;
  if (!state->backing.operation) {
    return iree_ok_status();
  }
  return loom_runtime_execution_barrier(
      state->execution,
      (iree_hal_semaphore_list_t){1, &state->backing.semaphore,
                                  &state->backing.value});
}

// The admitted rows already protect the parameters. Obtain the current
// shared workspace bound without joining new requests waiting for those rows.
static iree_status_t loom_runtime_rows_grow_planes(
    loom_runtime_rows_t* state, loom_runtime_residency_t* residency,
    iree_host_size_t range_count,
    loom_runtime_memory_admission_t* out_admission) {
  loom_runtime_row_growth_t* growth = state->growth;
  loom_runtime_memory_headroom_t workspace;
  loom_runtime_residency_admission_t activation;
  IREE_RETURN_IF_ERROR(loom_runtime_residency_try_acquire_epoch(
      residency, NULL, NULL, &activation, &workspace));
  if (activation != LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
    *out_admission = activation == LOOM_RUNTIME_RESIDENCY_ADMISSION_DEFERRED
                         ? LOOM_RUNTIME_MEMORY_ADMISSION_DEFERRED
                         : LOOM_RUNTIME_MEMORY_ADMISSION_CAPACITY;
    return iree_ok_status();
  }
  loom_runtime_memory_commit_t commit;
  iree_status_t status = loom_runtime_memory_pool_prepare_commit(
      state->pool, range_count, growth->ranges, out_admission, &commit);
  if (iree_status_is_ok(status) &&
      *out_admission == LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE) {
    status = loom_runtime_memory_pool_commit_prepared_async(
        state->pool, &commit, (loom_runtime_memory_demand_t){0}, workspace,
        state->backing.semaphore, state->backing.value + 1, out_admission,
        &state->backing.operation);
  }
  if (iree_status_is_ok(status) &&
      *out_admission == LOOM_RUNTIME_MEMORY_ADMISSION_CAPACITY &&
      loom_runtime_residency_cache_is_reclaiming(
          loom_runtime_residency_cache(residency))) {
    *out_admission = LOOM_RUNTIME_MEMORY_ADMISSION_DEFERRED;
  }
  loom_runtime_residency_release(residency);
  return status;
}

iree_status_t loom_runtime_rows_try_grow(
    loom_runtime_rows_t* state, loom_runtime_residency_t* residency,
    loom_runtime_memory_admission_t* out_admission) {
  loom_runtime_row_growth_t* growth = state->growth;
  *out_admission = LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE;
  if (!growth || !growth->pending) {
    return iree_ok_status();
  }
  iree_host_size_t count = 0;
  iree_device_size_t end = growth->span_origin;
  for (iree_host_size_t i = 0; i < state->rows.bit_count; ++i) {
    const loom_runtime_row_span_t next = growth->next_spans[i];
    const iree_device_size_t before = growth->spans[i].length;
    if (!state->pool) {
      end = iree_max(end, next.offset + next.length);
    } else if (next.length > before) {
      count += loom_runtime_rows_plane_ranges(
          state, next.offset, before, next.length, growth->ranges + count);
    }
  }
  if (count) {
    IREE_RETURN_IF_ERROR(
        loom_runtime_rows_grow_planes(state, residency, count, out_admission));
    if (*out_admission != LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_runtime_rows_import_backing(state));
  } else if (!state->pool) {
    IREE_RETURN_IF_ERROR(loom_runtime_rows_replace_fixed(state, end));
  }
  loom_runtime_rows_publish(state);
  return iree_ok_status();
}

iree_status_t loom_runtime_rows_try_reserve(
    loom_runtime_rows_t* state, iree_host_size_t row_index,
    loom_runtime_residency_t* residency,
    loom_runtime_residency_admission_t* out_admission) {
  return loom_runtime_rows_try_reserve_state(state, row_index, 0, residency,
                                             NULL, out_admission);
}

iree_status_t loom_runtime_rows_try_reserve_state(
    loom_runtime_rows_t* state, iree_host_size_t row_index,
    iree_device_size_t variable_length, loom_runtime_residency_t* residency,
    loom_runtime_virtual_buffer_t* checkpoint,
    loom_runtime_residency_admission_t* out_admission) {
  loom_runtime_row_growth_t* growth = state->growth;
  loom_runtime_memory_range_t fixed_ranges[LOOM_RUNTIME_ROWS_BUFFER_COUNT + 1];
  loom_runtime_memory_range_t* ranges =
      growth && growth->ranges ? growth->ranges : fixed_ranges;
  iree_host_size_t range_count = 0;
  const iree_device_size_t origin =
      growth ? growth->span_origin + row_index * growth->span_stride : 0;
  if (state->pool) {
    for (iree_host_size_t i = 0; i < LOOM_RUNTIME_ROWS_BUFFER_COUNT; ++i) {
      if (!state->strides[i]) {
        continue;
      }
      ranges[range_count++] = (loom_runtime_memory_range_t){
          .buffer = state->reservations[i],
          .offset = i == LOOM_RUNTIME_ROWS_CONDITIONING
                        ? 0
                        : row_index * state->strides[i],
          .length = state->strides[i],
      };
    }
    if (variable_length) {
      range_count += loom_runtime_rows_plane_ranges(
          state, origin, 0, variable_length, ranges + range_count);
    }
    if (checkpoint) {
      ranges[range_count++] = (loom_runtime_memory_range_t){
          .buffer = checkpoint,
          .length = iree_hal_buffer_byte_length(
              loom_runtime_virtual_buffer_handle(checkpoint)),
      };
    }
  }
  IREE_ASSERT(!state->backing.operation);
  IREE_RETURN_IF_ERROR(loom_runtime_residency_try_admit_state(
      residency, range_count, ranges, NULL, state->backing.semaphore,
      state->backing.value + 1, out_admission, &state->backing.operation));
  if (*out_admission != LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
    return iree_ok_status();
  }
  if (state->pool) {
    IREE_RETURN_IF_ERROR(loom_runtime_rows_import_backing(state));
    if (growth) {
      growth->spans[row_index] =
          (loom_runtime_row_span_t){origin, variable_length};
    }
  } else if (growth) {
    // After admission, a platform failure leaves the activation pin owned
    // through terminal teardown, including any accepted transfers.
    IREE_RETURN_IF_ERROR(loom_runtime_rows_reserve_fixed_span(state, row_index,
                                                              variable_length));
  }
  iree_bitmap_set(state->rows, row_index);
  return iree_ok_status();
}

void loom_runtime_rows_complete_backing(loom_runtime_rows_t* state) {
  const bool complete =
      loom_runtime_memory_operation_is_complete(state->backing.operation);
  IREE_ASSERT(complete);
  loom_runtime_memory_operation_free(state->backing.operation);
  state->backing.operation = NULL;
}

// Contiguous rows share only their boundary mappings. Limit each query to the
// rows overlapping that boundary rather than scanning the source capacity.
static bool loom_runtime_rows_any_reserved(const loom_runtime_rows_t* state,
                                           iree_host_size_t begin,
                                           iree_host_size_t end) {
  return begin < end &&
         iree_bitmap_find_first_set((iree_bitmap_t){end, state->rows.words},
                                    begin) < end;
}

iree_status_t loom_runtime_rows_release_row(loom_runtime_rows_t* state,
                                            iree_host_size_t row_index,
                                            bool* out_complete) {
  loom_runtime_row_growth_t* growth = state->growth;
  *out_complete = false;
  if (state->backing.operation) {
    loom_runtime_rows_complete_backing(state);
    *out_complete = true;
    return iree_ok_status();
  }
  iree_bitmap_reset(state->rows, row_index);
  loom_runtime_memory_range_t fixed_ranges[2];
  loom_runtime_memory_range_t* ranges =
      growth && growth->ranges ? growth->ranges : fixed_ranges;
  iree_host_size_t count = 0;
  for (iree_host_size_t i = 0;
       state->pool && i < LOOM_RUNTIME_ROWS_BUFFER_COUNT; ++i) {
    if (i == LOOM_RUNTIME_ROWS_CONDITIONING || !state->strides[i]) {
      continue;
    }
    loom_runtime_virtual_buffer_t* buffer = state->reservations[i];
    const iree_device_size_t mapping_size =
        loom_runtime_virtual_buffer_mapping_size(buffer);
    const iree_device_size_t length =
        iree_hal_buffer_byte_length(state->buffers[i]);
    const iree_device_size_t stride = state->strides[i];
    const iree_device_size_t row_begin = row_index * stride;
    const iree_device_size_t row_end = row_begin + stride;
    iree_device_size_t begin = row_begin - row_begin % mapping_size;
    iree_device_size_t end =
        row_end +
        iree_min((mapping_size - row_end % mapping_size) % mapping_size,
                 length - row_end);
    if (loom_runtime_rows_any_reserved(state, begin / stride, row_index)) {
      begin = row_begin +
              iree_min((mapping_size - row_begin % mapping_size) % mapping_size,
                       end - row_begin);
    }
    const iree_host_size_t end_row =
        iree_min(end / stride + (end % stride != 0), state->rows.bit_count);
    if (loom_runtime_rows_any_reserved(state, row_index + 1, end_row)) {
      end = row_end - row_end % mapping_size;
    }
    if (begin < end) {
      ranges[count++] =
          (loom_runtime_memory_range_t){buffer, begin, end - begin};
    }
  }
  if (growth) {
    const loom_runtime_row_span_t span = growth->spans[row_index];
    growth->spans[row_index] = (loom_runtime_row_span_t){0};
    if (state->pool && span.length) {
      count += loom_runtime_rows_plane_ranges(state, span.offset, 0,
                                              span.length, ranges + count);
    } else if (!state->pool && iree_bitmap_none_set(state->rows)) {
      iree_hal_buffer_release(state->buffers[LOOM_RUNTIME_ROWS_STREAM]);
      state->buffers[LOOM_RUNTIME_ROWS_STREAM] = NULL;
    }
  }
  if (count) {
    IREE_RETURN_IF_ERROR(loom_runtime_memory_pool_trim_async(
        state->pool, count, ranges, state->backing.semaphore,
        state->backing.value + 1, &state->backing.operation));
    IREE_RETURN_IF_ERROR(loom_runtime_rows_import_backing(state));
  }
  *out_complete = state->backing.operation == NULL;
  return iree_ok_status();
}

void loom_runtime_rows_retire(loom_runtime_rows_t* state,
                              void (*wake)(void* user_data), void* user_data) {
  loom_runtime_retirement_set_observer(&state->retirement, wake, user_data);
  loom_runtime_memory_operation_set_observer(state->backing.operation, wake,
                                             user_data);
  for (iree_host_size_t i = 0; i < LOOM_RUNTIME_ROWS_BUFFER_COUNT; ++i) {
    iree_hal_buffer_release(state->buffers[i]);
    state->buffers[i] = NULL;
  }
}

bool loom_runtime_rows_is_retired(loom_runtime_rows_t* state) {
  return loom_runtime_memory_operation_is_complete(state->backing.operation) &&
         loom_runtime_retirement_is_idle(&state->retirement);
}

void loom_runtime_rows_await_retirement(loom_runtime_rows_t* state) {
  loom_runtime_memory_operation_await(state->backing.operation);
  loom_runtime_retirement_await(&state->retirement);
}

iree_status_t loom_runtime_rows_deinitialize(loom_runtime_rows_t* state) {
  IREE_ASSERT(loom_runtime_rows_is_retired(state));
  loom_runtime_memory_operation_free(state->backing.operation);
  state->backing.operation = NULL;
  iree_hal_semaphore_release(state->backing.semaphore);
  state->backing.semaphore = NULL;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < LOOM_RUNTIME_ROWS_BUFFER_COUNT && iree_status_is_ok(status); ++i) {
    status = loom_runtime_virtual_buffer_free(state->reservations[i]);
    if (iree_status_is_ok(status)) {
      state->reservations[i] = NULL;
    }
  }
  if (iree_status_is_ok(status)) {
    loom_runtime_retirement_deinitialize(&state->retirement);
    iree_allocator_free(state->host_allocator, state->rows.words);
    state->rows = (iree_bitmap_t){0};
    state->growth = NULL;
  }
  return status;
}
