// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/pm4/terminal_observation.h"

#include <inttypes.h>
#include <stdarg.h>
#include <string.h>

#include "iree/base/printf.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/state.h"

typedef struct iree_hal_amd_gpu_pm4_terminal_details_builder_t {
  char* buffer;
  iree_host_size_t capacity;
  iree_host_size_t length;
} iree_hal_amd_gpu_pm4_terminal_details_builder_t;

static void iree_hal_amd_gpu_pm4_terminal_details_append(
    iree_hal_amd_gpu_pm4_terminal_details_builder_t* builder,
    const char* format, ...) {
  if (builder->length >= builder->capacity - 1) {
    return;
  }
  va_list varargs;
  va_start(varargs, format);
  const int written =
      iree_vsnprintf(builder->buffer + builder->length,
                     builder->capacity - builder->length, format, varargs);
  va_end(varargs);
  if (written <= 0) {
    return;
  }
  const iree_host_size_t available = builder->capacity - builder->length - 1;
  builder->length += iree_min((iree_host_size_t)written, available);
}

static iree_hal_amd_gpu_pm4_terminal_observation_entry_kind_t
iree_hal_amd_gpu_pm4_terminal_entry_kind(
    iree_hal_amd_gpu_pm4_entry_kind_t kind) {
  switch (kind) {
    case IREE_HAL_AMD_GPU_PM4_ENTRY_BARRIER:
      return IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_BARRIER;
    case IREE_HAL_AMD_GPU_PM4_ENTRY_DISPATCH:
      return IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_DISPATCH;
    case IREE_HAL_AMD_GPU_PM4_ENTRY_TRANSFER:
      return IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_TRANSFER;
    case IREE_HAL_AMD_GPU_PM4_ENTRY_CONTROL:
      return IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_CONTROL;
    case IREE_HAL_AMD_GPU_PM4_ENTRY_ALLOCATION:
      return IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_ALLOCATION;
    case IREE_HAL_AMD_GPU_PM4_ENTRY_EXECUTE:
      return IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_EXECUTE;
    default:
      return IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_UNKNOWN;
  }
}

static const char* iree_hal_amd_gpu_pm4_terminal_entry_kind_string(
    iree_hal_amd_gpu_pm4_terminal_observation_entry_kind_t kind) {
  switch (kind) {
    case IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_BARRIER:
      return "barrier";
    case IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_DISPATCH:
      return "dispatch";
    case IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_TRANSFER:
      return "transfer";
    case IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_CONTROL:
      return "control";
    case IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_ALLOCATION:
      return "allocation";
    case IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_EXECUTE:
      return "execute";
    default:
      return "unknown";
  }
}

static const char* iree_hal_amd_gpu_pm4_terminal_preemption_string(
    amdf_gpu_wddm_compute_preemption_granularity_t granularity) {
  switch (granularity) {
    case AMDF_GPU_WDDM_COMPUTE_PREEMPTION_GRANULARITY_NONE:
      return "none";
    case AMDF_GPU_WDDM_COMPUTE_PREEMPTION_GRANULARITY_DMA_BUFFER:
      return "DMA-buffer";
    case AMDF_GPU_WDDM_COMPUTE_PREEMPTION_GRANULARITY_DISPATCH:
      return "dispatch";
    case AMDF_GPU_WDDM_COMPUTE_PREEMPTION_GRANULARITY_THREAD_GROUP:
      return "thread-group";
    case AMDF_GPU_WDDM_COMPUTE_PREEMPTION_GRANULARITY_THREAD:
      return "thread";
    case AMDF_GPU_WDDM_COMPUTE_PREEMPTION_GRANULARITY_SHADER:
      return "shader";
    default:
      return "unknown";
  }
}

static const iree_hal_amd_gpu_pm4_retirement_t*
iree_hal_amd_gpu_pm4_terminal_action(const iree_hal_amd_gpu_pm4_queue_t* queue,
                                     uint64_t position) {
  return &queue->issued[position & queue->retirement.capacity_mask].action;
}

static bool iree_hal_amd_gpu_pm4_terminal_piece_is_outstanding(
    const iree_hal_amd_gpu_pm4_queue_t* queue,
    const iree_hal_amd_gpu_pm4_kmq_storage_t* kernel, uint64_t position,
    uint64_t native_retired, bool native_retirement_available) {
  const uint64_t native_submission =
      kernel->points[position & queue->retirement.capacity_mask];
  return !native_retirement_available || !native_submission ||
         native_submission > native_retired;
}

static bool iree_hal_amd_gpu_pm4_terminal_capture_is_first(
    const iree_hal_amd_gpu_pm4_queue_t* queue,
    const iree_hal_amd_gpu_pm4_kmq_storage_t* kernel, uint64_t begin,
    uint64_t position, uint64_t native_retired,
    bool native_retirement_available,
    const iree_hal_amd_gpu_pm4_submission_t* submission) {
  for (uint64_t i = begin; i < position; ++i) {
    if (!iree_hal_amd_gpu_pm4_terminal_piece_is_outstanding(
            queue, kernel, i, native_retired, native_retirement_available)) {
      continue;
    }
    if (iree_hal_amd_gpu_pm4_retirement_submission(
            iree_hal_amd_gpu_pm4_terminal_action(queue, i)) == submission) {
      return false;
    }
  }
  return true;
}

static iree_host_size_t iree_hal_amd_gpu_pm4_terminal_find_capture(
    const iree_hal_amd_gpu_pm4_submission_t* submission, iree_host_size_t count,
    const iree_hal_amd_gpu_pm4_submission_t* const* captures) {
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (captures[i] == submission) {
      return i;
    }
  }
  return count;
}

static void iree_hal_amd_gpu_pm4_terminal_initialize_entry(
    const iree_hal_amd_gpu_pm4_submission_t* submission,
    iree_hal_amd_gpu_pm4_terminal_observation_entry_t* entry) {
  *entry = (iree_hal_amd_gpu_pm4_terminal_observation_entry_t){
      .record_length = sizeof(*entry),
      .kind = iree_hal_amd_gpu_pm4_terminal_entry_kind(submission->entry.kind),
      .signal_count = (uint32_t)submission->signals.count,
      .first_signal_value =
          submission->signals.count ? submission->signals.payload_values[0] : 0,
  };
  if (submission->entry.kind == IREE_HAL_AMD_GPU_PM4_ENTRY_EXECUTE) {
    entry->command_buffer_profile_id =
        iree_hal_command_buffer_profile_id(submission->execute.command_buffer);
  } else if (submission->entry.kind == IREE_HAL_AMD_GPU_PM4_ENTRY_DISPATCH) {
    const iree_string_view_t function_name =
        submission->dispatch.function->base.metadata->reflection_name;
    const iree_host_size_t stored_length = iree_min(
        function_name.size,
        (iree_host_size_t)
            IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_FUNCTION_NAME_CAPACITY);
    if (stored_length) {
      memcpy(entry->function_name, function_name.data, stored_length);
      entry->function_name_length = (uint32_t)stored_length;
      entry->flags |=
          IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_FLAG_FUNCTION_NAME;
    }
    if (stored_length != function_name.size) {
      entry->flags |=
          IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_FLAG_FUNCTION_NAME_TRUNCATED;
    }
  }
}

static void iree_hal_amd_gpu_pm4_terminal_append_entry_details(
    iree_host_size_t index,
    const iree_hal_amd_gpu_pm4_terminal_observation_entry_t* entry,
    iree_hal_amd_gpu_pm4_terminal_details_builder_t* builder) {
  iree_hal_amd_gpu_pm4_terminal_details_append(
      builder,
      "; capture %" PRIhsz " %s, HAL pieces [%" PRIu64 ", %" PRIu64
      "] (%" PRIu64 " piece%s)",
      index, iree_hal_amd_gpu_pm4_terminal_entry_kind_string(entry->kind),
      entry->first_hal_piece, entry->last_hal_piece, entry->hal_piece_count,
      entry->hal_piece_count == 1 ? "" : "s");
  if (entry->flags &
      IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_FLAG_NATIVE_SUBMISSION) {
    iree_hal_amd_gpu_pm4_terminal_details_append(
        builder, ", native submissions [%" PRIu64 ", %" PRIu64 "]",
        entry->first_native_submission, entry->last_native_submission);
  } else {
    iree_hal_amd_gpu_pm4_terminal_details_append(builder,
                                                 ", native point unavailable");
  }
  if (entry->kind ==
      IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_EXECUTE) {
    iree_hal_amd_gpu_pm4_terminal_details_append(
        builder, ", command buffer profile=%" PRIu64,
        entry->command_buffer_profile_id);
  } else if (
      entry->flags &
      IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_FLAG_FUNCTION_NAME) {
    iree_hal_amd_gpu_pm4_terminal_details_append(
        builder, ", function=%.*s%s", (int)entry->function_name_length,
        entry->function_name,
        entry->flags &
                IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_FLAG_FUNCTION_NAME_TRUNCATED
            ? "..."
            : "");
  }
  iree_hal_amd_gpu_pm4_terminal_details_append(builder, ", signals=%u",
                                               entry->signal_count);
  if (entry->signal_count) {
    iree_hal_amd_gpu_pm4_terminal_details_append(
        builder, " (first value=%" PRIu64 ")", entry->first_signal_value);
  }
  iree_hal_amd_gpu_pm4_terminal_details_append(
      builder, ", terminal piece=%s",
      entry->flags &
              IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_FLAG_TERMINAL_PIECE
          ? "yes"
          : "no");
}

void iree_hal_amd_gpu_pm4_terminal_observation_initialize(
    const iree_hal_amd_gpu_pm4_queue_t* queue,
    const iree_hal_amd_gpu_pm4_kmq_storage_t* kernel,
    uint64_t hal_completed_piece_count, uint64_t hal_published_piece_count,
    uint64_t native_checked_retired_submission,
    bool native_retirement_available,
    iree_hal_amd_gpu_pm4_terminal_observation_storage_t* storage,
    iree_hal_amd_gpu_execution_failure_observation_t* out_observation) {
  memset(storage, 0, sizeof(*storage));
  iree_hal_amd_gpu_pm4_terminal_observation_payload_t* payload =
      &storage->payload;
  payload->abi_version =
      IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ABI_VERSION_0;
  payload->queue_ordinal = queue->options.queue_ordinal;
  payload->hal_completed_piece_count = hal_completed_piece_count;
  payload->hal_published_piece_count = hal_published_piece_count;
  payload->native_last_accepted_submission = (uint64_t)iree_atomic_load(
      &kernel->last_submission, iree_memory_order_acquire);
  if (payload->native_last_accepted_submission) {
    payload->flags |=
        IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_FLAG_NATIVE_ACCEPTED;
  }
  if (native_retirement_available) {
    payload->flags |=
        IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_FLAG_NATIVE_RETIREMENT;
    payload->native_checked_retired_submission =
        native_checked_retired_submission;
  }
  payload->wddm_info_status = kernel->wddm_info_status;
  payload->compute_preemption_status = kernel->wddm_info_status;
  if (amdf_status_is_ok(kernel->wddm_info_status)) {
    payload->flags |= IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_FLAG_WDDM_INFO;
    payload->compute_preemption_status =
        kernel->wddm_info.compute_preemption_status;
    payload->compute_preemption_granularity =
        kernel->wddm_info.compute_preemption_granularity;
    payload->scheduler_id = kernel->wddm_info.scheduler_id;
    payload->node_ordinal = kernel->wddm_info.node_ordinal;
    payload->wddm_flags = kernel->wddm_info.flags;
  }

  const iree_hal_amd_gpu_pm4_submission_t*
      captures[IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_CAPACITY] = {0};
  // This exact first-occurrence scan runs only after terminal failure. Its
  // interval cannot exceed the fixed native retirement capacity.
  for (uint64_t position = hal_completed_piece_count;
       position < hal_published_piece_count; ++position) {
    if (!iree_hal_amd_gpu_pm4_terminal_piece_is_outstanding(
            queue, kernel, position, native_checked_retired_submission,
            native_retirement_available)) {
      continue;
    }
    const iree_hal_amd_gpu_pm4_retirement_t* action =
        iree_hal_amd_gpu_pm4_terminal_action(queue, position);
    const iree_hal_amd_gpu_pm4_submission_t* submission =
        iree_hal_amd_gpu_pm4_retirement_submission(action);
    iree_host_size_t entry_index = iree_hal_amd_gpu_pm4_terminal_find_capture(
        submission, payload->entry_count, captures);
    if (entry_index == payload->entry_count) {
      if (!iree_hal_amd_gpu_pm4_terminal_capture_is_first(
              queue, kernel, hal_completed_piece_count, position,
              native_checked_retired_submission, native_retirement_available,
              submission)) {
        continue;
      }
      if (payload->entry_count ==
          IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_CAPACITY) {
        ++payload->omitted_entry_count;
        continue;
      }
      captures[entry_index] = submission;
      iree_hal_amd_gpu_pm4_terminal_initialize_entry(
          submission, &payload->entries[entry_index]);
      ++payload->entry_count;
    }
    iree_hal_amd_gpu_pm4_terminal_observation_entry_t* entry =
        &payload->entries[entry_index];
    if (!entry->hal_piece_count) {
      entry->first_hal_piece = position;
    }
    entry->last_hal_piece = position;
    ++entry->hal_piece_count;
    const uint64_t native_submission =
        kernel->points[position & queue->retirement.capacity_mask];
    if (native_submission) {
      if (!(entry->flags &
            IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_FLAG_NATIVE_SUBMISSION)) {
        entry->first_native_submission = native_submission;
      }
      entry->last_native_submission = native_submission;
      entry->flags |=
          IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_FLAG_NATIVE_SUBMISSION;
    }
    if (iree_hal_amd_gpu_pm4_retirement_is_terminal(action)) {
      entry->flags |=
          IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_FLAG_TERMINAL_PIECE;
    }
  }
  payload->record_length =
      (uint32_t)(offsetof(iree_hal_amd_gpu_pm4_terminal_observation_payload_t,
                          entries) +
                 payload->entry_count * sizeof(payload->entries[0]));

  iree_hal_amd_gpu_pm4_terminal_details_builder_t details = {
      .buffer = storage->details,
      .capacity = sizeof(storage->details),
  };
  iree_hal_amd_gpu_pm4_terminal_details_append(
      &details,
      "queue %u terminal observation: HAL completed=%" PRIu64
      ", published=%" PRIu64,
      payload->queue_ordinal, payload->hal_completed_piece_count,
      payload->hal_published_piece_count);
  if (native_retirement_available) {
    iree_hal_amd_gpu_pm4_terminal_details_append(
        &details, ", checked native retired=%" PRIu64,
        payload->native_checked_retired_submission);
  } else {
    iree_hal_amd_gpu_pm4_terminal_details_append(
        &details, ", checked native retirement unavailable");
  }
  if (payload->flags &
      IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_FLAG_NATIVE_ACCEPTED) {
    iree_hal_amd_gpu_pm4_terminal_details_append(
        &details, ", latest native accepted=%" PRIu64,
        payload->native_last_accepted_submission);
  }
  if (payload->flags &
      IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_FLAG_WDDM_INFO) {
    iree_hal_amd_gpu_pm4_terminal_details_append(
        &details,
        "; WDDM/DXG scheduler=%u, node=%u, hardware scheduling=%s, firmware "
        "state shadowing=%s, compute preemption=%s (status=0x%016" PRIx64 ")",
        payload->scheduler_id, payload->node_ordinal,
        payload->wddm_flags &
                AMDF_GPU_WDDM_KERNEL_QUEUE_FLAG_HARDWARE_SCHEDULING
            ? "yes"
            : "no",
        payload->wddm_flags &
                AMDF_GPU_WDDM_KERNEL_QUEUE_FLAG_FIRMWARE_STATE_SHADOWING
            ? "yes"
            : "no",
        iree_hal_amd_gpu_pm4_terminal_preemption_string(
            payload->compute_preemption_granularity),
        payload->compute_preemption_status);
  } else {
    iree_hal_amd_gpu_pm4_terminal_details_append(
        &details,
        "; WDDM/DXG queue facts unavailable (status=0x%016" PRIx64 ")",
        payload->wddm_info_status);
  }
  iree_hal_amd_gpu_pm4_terminal_details_append(
      &details,
      "; %u distinct capture%s not proven natively retired (%u shown, %u "
      "omitted). This work is observational context and is not identified as "
      "the reset cause",
      payload->entry_count + payload->omitted_entry_count,
      payload->entry_count + payload->omitted_entry_count == 1 ? "" : "s",
      payload->entry_count, payload->omitted_entry_count);
  for (iree_host_size_t i = 0; i < payload->entry_count; ++i) {
    iree_hal_amd_gpu_pm4_terminal_append_entry_details(i, &payload->entries[i],
                                                       &details);
  }

  *out_observation = (iree_hal_amd_gpu_execution_failure_observation_t){
      .queue_ordinal = payload->queue_ordinal,
      .details = iree_make_string_view(storage->details, details.length),
      .implementation_payload =
          iree_make_const_byte_span(payload, payload->record_length),
  };
}
