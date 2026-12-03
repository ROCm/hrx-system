// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string.h>

#include "iree/vm/sync.h"
#include "loom/serve/service/text/model_instance.h"

struct loom_serve_text_resize_t {
  // Allocator for this prepared source result.
  iree_allocator_t host_allocator;
  // New resident directory capacity, independent of dispatch geometry.
  iree_host_size_t row_count;
  // Owned replacement source policy state, moved into the model at submission.
  iree_vm_buffer_t* control_state;
  // Validated source storage records; preparation acquires no device memory.
  loom_serve_text_storage_t storage;
};

void loom_serve_text_resize_free(loom_serve_text_resize_t* resize) {
  if (!resize) {
    return;
  }
  iree_vm_buffer_release(resize->control_state);
  loom_serve_text_storage_deinitialize(&resize->storage);
  iree_allocator_free(resize->host_allocator, resize);
}

// Only resident bindings and origins scale here. Epoch packet/feedback buffers
// stay bounded by the compiled cohort, not the number of retained histories.
static iree_status_t loom_serve_text_resize_host_buffer(
    loom_serve_text_model_t* model, iree_host_size_t slot,
    iree_host_size_t length, const void* initial) {
  iree_vm_buffer_t* buffer = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_create(length, iree_alignof(int64_t),
                                             model->host_allocator, &buffer));
  iree_byte_span_t bytes = iree_byte_span_empty();
  iree_status_t status = iree_vm_buffer_map_write(buffer, 0, length, &bytes);
  if (iree_status_is_ok(status)) {
    if (length && initial) {
      memcpy(bytes.data, initial, length);
    }
    iree_vm_buffer_release(model->control.host.buffers[slot]);
    model->control.host.buffers[slot] = buffer;
    model->control.host.bytes[slot] = bytes;
  } else {
    iree_vm_buffer_release(buffer);
  }
  return status;
}

iree_status_t loom_serve_text_model_prepare_resize(
    loom_serve_text_model_t* model, iree_host_size_t row_count,
    loom_serve_text_resize_t** out_resize) {
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_resize = NULL;
  if (row_count <= model->row_count || row_count > INT32_MAX) {
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "resident growth requires a larger i32 capacity"));
  }
  if (model->state.prepared_reservations ||
      loom_serve_text_model_is_reclaiming(model)) {
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }
  loom_serve_text_resize_t* resize = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(model->host_allocator, sizeof(*resize),
                                (void**)&resize));
  resize->host_allocator = model->host_allocator;
  resize->row_count = row_count;
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->source.vm_types,
                                               model->source.control_state),
      iree_vm_variant_from_i64((int64_t)row_count)};
  iree_vm_variant_t results[1 + LOOM_SERVE_TEXT_STORAGE_RESULT_COUNT] = {0};
  iree_status_t status = iree_vm_invoke(
      loom_runtime_program_invocation(model->control.program),
      model->control.resize_state, iree_vm_variant_span_from_array(arguments),
      iree_vm_variant_span_from_array(results));
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(
        &model->source.vm_types, &results[0], &resize->control_state);
  }
  if (iree_status_is_ok(status) && !resize->control_state) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "resized source control state must not be null");
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_storage_initialize(
        &model->source.vm_types, results + 1, row_count,
        model->context_capacity, model->state.cache.capacity,
        model->host_allocator, &resize->storage);
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  if (iree_status_is_ok(status)) {
    *out_resize = resize;
  } else {
    loom_serve_text_resize_free(resize);
  }
  IREE_RETURN_AND_END_ZONE(z0, status);
}

iree_status_t loom_serve_text_model_submit_resize(
    loom_serve_text_model_t* model, loom_serve_text_resize_t* resize,
    loom_runtime_execution_frontier_t* out_frontier) {
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  const iree_host_size_t row_count = resize->row_count;
  iree_status_t status =
      loom_serve_text_state_resize(&model->state, row_count, &resize->storage);
  if (iree_status_is_ok(status)) {
    iree_vm_buffer_release(model->source.control_state);
    model->source.control_state = resize->control_state;
    resize->control_state = NULL;
    status = loom_serve_text_resize_host_buffer(
        model, TEXT_HOST_STATE_BINDINGS, row_count * 4 * sizeof(int64_t), NULL);
  }
  if (iree_status_is_ok(status)) {
    const iree_const_byte_span_t origins =
        model->state.storage.bytes[LOOM_SERVE_TEXT_STORAGE_TARGET_ORIGINS];
    status = loom_serve_text_resize_host_buffer(
        model, TEXT_HOST_STATE_ORIGINS, origins.data_length, origins.data);
  }
  loom_serve_text_row_t** rows = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(model->host_allocator, row_count,
                                         sizeof(*rows), (void**)&rows);
  }
  if (iree_status_is_ok(status)) {
    memcpy(rows, model->rows, model->row_count * sizeof(*rows));
    iree_allocator_free(model->host_allocator, model->rows);
    model->rows = rows;
  }
  for (iree_host_size_t i = model->row_count;
       i < row_count && iree_status_is_ok(status); ++i) {
    status = iree_arena_allocate(&model->row_records, sizeof(**model->rows),
                                 (void**)&model->rows[i]);
    if (iree_status_is_ok(status)) {
      *model->rows[i] = (loom_serve_text_row_t){.model = model,
                                                .state = model->state.rows[i]};
      ++model->row_count;
    }
  }
  if (iree_status_is_ok(status)) {
    *out_frontier = loom_runtime_execution_frontier(model->execution);
  }
  IREE_RETURN_AND_END_ZONE(z0, status);
}

void loom_serve_text_model_complete_resize(loom_serve_text_model_t* model) {
  loom_serve_text_state_complete_resize(&model->state);
}

iree_host_size_t loom_serve_text_model_row_count(
    const loom_serve_text_model_t* model) {
  return model->row_count;
}

iree_hal_buffer_t* loom_serve_text_model_shard_root(
    const loom_serve_text_model_t* model, iree_host_size_t ordinal) {
  if (model->shards < 2 || ordinal > LOOM_SERVE_TEXT_SHARD_RECEIVED_ROOT ||
      model->state.declared_storage.count <= ordinal) {
    return NULL;
  }
  return model->state.declared_storage.buffers[ordinal];
}

enum {
  // The reduce records a disagreement or an expired await as a sticky code in
  // word 18 and this step's flag in word 22, and clears neither afterwards.
  TEXT_SHARD_FAULT_STICKY_WORD = 18,
  TEXT_SHARD_FAULT_STEP_WORD = 22,
  // Through word 23, so each slot's read is a 16-byte multiple.
  TEXT_SHARD_FAULT_WORD_COUNT = 24,
};

iree_status_t loom_serve_text_model_read_shard_faults(
    loom_serve_text_model_t* model,
    loom_serve_text_shard_faults_t* out_faults) {
  memset(out_faults, 0, sizeof(*out_faults));
  iree_hal_buffer_t* flags =
      loom_serve_text_model_shard_root(model, LOOM_SERVE_TEXT_SHARD_FLAG_ROOT);
  if (!flags) {
    return iree_ok_status();
  }
  const iree_host_size_t count =
      iree_min(model->shards, LOOM_SERVE_TEXT_SHARD_FAULT_SLOTS);
  if (iree_hal_buffer_byte_length(flags) <
      (iree_device_size_t)count * LOOM_RUNTIME_POOL_FLAG_STRIDE) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "ring flag reservation is shorter than %" PRIhsz " slots", count);
  }
  uint32_t words[LOOM_SERVE_TEXT_SHARD_FAULT_SLOTS]
                [TEXT_SHARD_FAULT_WORD_COUNT];
  const iree_hal_transfer_region_t region = {
      .row_length = sizeof(words[0]),
      .row_count = 1,
      .slice_count = 1,
  };
  iree_hal_transfer_operation_t downloads[LOOM_SERVE_TEXT_SHARD_FAULT_SLOTS];
  for (iree_host_size_t i = 0; i < count; ++i) {
    downloads[i] = (iree_hal_transfer_operation_t){
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download = {.source_buffer = flags,
                     .source_offset = loom_runtime_pool_flag_offset(i),
                     .target = words[i],
                     .region = &region},
    };
  }
  uint64_t completion = 0;
  IREE_RETURN_IF_ERROR(loom_runtime_execution_feedback(model->execution, count,
                                                       downloads, &completion));
  IREE_RETURN_IF_ERROR(
      loom_runtime_execution_feedback_wait(model->execution, completion));
  out_faults->shards = model->shards;
  out_faults->shard = model->shard;
  out_faults->count = count;
  for (iree_host_size_t i = 0; i < count; ++i) {
    out_faults->sticky[i] = words[i][TEXT_SHARD_FAULT_STICKY_WORD];
    out_faults->step[i] = words[i][TEXT_SHARD_FAULT_STEP_WORD];
  }
  return iree_ok_status();
}
