// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_TERMINAL_OBSERVATION_H_
#define IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_TERMINAL_OBSERVATION_H_

#include "iree/hal/driver/amd/gpu/context.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct iree_hal_amd_gpu_pm4_queue_t iree_hal_amd_gpu_pm4_queue_t;
typedef struct iree_hal_amd_gpu_pm4_kmq_storage_t
    iree_hal_amd_gpu_pm4_kmq_storage_t;

enum {
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ABI_VERSION_0 = 0,
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_CAPACITY = 8,
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_FUNCTION_NAME_CAPACITY = 64,
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_DETAILS_CAPACITY = 4096,
};

typedef uint32_t iree_hal_amd_gpu_pm4_terminal_observation_flags_t;
enum iree_hal_amd_gpu_pm4_terminal_observation_flag_bits_t {
  // A native submission was accepted before the terminal observation.
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_FLAG_NATIVE_ACCEPTED = 1u << 0,
  // The terminal status query returned an authoritative retired point.
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_FLAG_NATIVE_RETIREMENT = 1u << 1,
  // Immutable WDDM/DXG queue scheduling facts were available.
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_FLAG_WDDM_INFO = 1u << 2,
};

// Stable capture kinds encoded in a terminal observation payload.
typedef uint32_t iree_hal_amd_gpu_pm4_terminal_observation_entry_kind_t;
enum iree_hal_amd_gpu_pm4_terminal_observation_entry_kind_e {
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_UNKNOWN = 0,
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_BARRIER = 1,
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_DISPATCH = 2,
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_TRANSFER = 3,
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_CONTROL = 4,
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_ALLOCATION = 5,
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_EXECUTE = 6,
};

typedef uint32_t iree_hal_amd_gpu_pm4_terminal_observation_entry_flags_t;
enum iree_hal_amd_gpu_pm4_terminal_observation_entry_flag_bits_t {
  // At least one published piece has an accepted native submission point.
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_FLAG_NATIVE_SUBMISSION = 1u
                                                                           << 0,
  // The complete capture was published before the terminal observation.
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_FLAG_TERMINAL_PIECE = 1u << 1,
  // A direct-dispatch reflection name is present in function_name.
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_FLAG_FUNCTION_NAME = 1u << 2,
  // The complete direct-dispatch reflection name exceeded payload capacity.
  IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_FLAG_FUNCTION_NAME_TRUNCATED =
      1u << 3,
};

// One distinct capture with at least one HAL piece not proven natively retired.
// The record contains no pointers and can be copied independently of the event.
typedef struct iree_hal_amd_gpu_pm4_terminal_observation_entry_t {
  // Size of this entry record in bytes.
  uint32_t record_length;
  // Stable IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_KIND_* value.
  iree_hal_amd_gpu_pm4_terminal_observation_entry_kind_t kind;
  // IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_FLAG_* bits.
  iree_hal_amd_gpu_pm4_terminal_observation_entry_flags_t flags;
  // Number of signal timelines owned by the capture.
  uint32_t signal_count;
  // First zero-based HAL publication position represented by this entry.
  uint64_t first_hal_piece;
  // Last zero-based HAL publication position represented by this entry.
  uint64_t last_hal_piece;
  // Number of represented HAL pieces, which need not be contiguous.
  uint64_t hal_piece_count;
  // First represented native submission point, or 0 when unavailable.
  uint64_t first_native_submission;
  // Last represented native submission point, or 0 when unavailable.
  uint64_t last_native_submission;
  // Stable command-buffer profile identity for EXECUTE, or 0.
  uint64_t command_buffer_profile_id;
  // First signal timeline value, or 0 when signal_count is zero.
  uint64_t first_signal_value;
  // Number of valid bytes in function_name.
  uint32_t function_name_length;
  // Embedded direct-dispatch reflection name, without a required NUL
  // terminator.
  char function_name
      [IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_FUNCTION_NAME_CAPACITY];
} iree_hal_amd_gpu_pm4_terminal_observation_entry_t;

// Self-contained backend payload attached to one terminal KERNEL queue event.
// entry_count entries are present; omitted_entry_count records the exact
// remainder when more distinct captures were outstanding than fit in entries.
typedef struct iree_hal_amd_gpu_pm4_terminal_observation_payload_t {
  // Populated payload extent through the final present entry.
  uint32_t record_length;
  // IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ABI_VERSION_* value.
  uint32_t abi_version;
  // IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_FLAG_* bits.
  iree_hal_amd_gpu_pm4_terminal_observation_flags_t flags;
  // Exact HAL queue ordinal observing the terminal native status.
  uint32_t queue_ordinal;
  // HAL publication positions already consumed by the completion owner.
  uint64_t hal_completed_piece_count;
  // HAL publication positions visible to the completion owner.
  uint64_t hal_published_piece_count;
  // Latest native submission accepted when sampled, or 0.
  uint64_t native_last_accepted_submission;
  // Native retired point returned with the terminal status, or 0.
  uint64_t native_checked_retired_submission;
  // Result of the cold optional WDDM/DXG queue-information query.
  amdf_status_t wddm_info_status;
  // Result of the adapter compute-preemption capability query.
  amdf_status_t compute_preemption_status;
  // AMDF_GPU_WDDM_COMPUTE_PREEMPTION_GRANULARITY_* value, or UNKNOWN.
  amdf_gpu_wddm_compute_preemption_granularity_t compute_preemption_granularity;
  // Native WDDM/DXG scheduler identity, or 0 when unavailable.
  uint32_t scheduler_id;
  // D3DKMT engine node selected for this queue, or 0 when unavailable.
  uint32_t node_ordinal;
  // AMDF_GPU_WDDM_KERNEL_QUEUE_FLAG_* bits, or 0 when unavailable.
  amdf_gpu_wddm_kernel_queue_flags_t wddm_flags;
  // Number of populated entries.
  uint32_t entry_count;
  // Number of additional distinct captures excluded by the fixed capacity.
  uint32_t omitted_entry_count;
  // Bounded distinct capture observations.
  iree_hal_amd_gpu_pm4_terminal_observation_entry_t
      entries[IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_ENTRY_CAPACITY];
} iree_hal_amd_gpu_pm4_terminal_observation_payload_t;

// Caller-owned stack storage for a terminal observation and its human view.
typedef struct iree_hal_amd_gpu_pm4_terminal_observation_storage_t {
  // Self-contained structured backend payload.
  iree_hal_amd_gpu_pm4_terminal_observation_payload_t payload;
  // Bounded human-readable rendering of the same observation.
  char details[IREE_HAL_AMD_GPU_PM4_TERMINAL_OBSERVATION_DETAILS_CAPACITY];
} iree_hal_amd_gpu_pm4_terminal_observation_storage_t;

// Captures one exact terminal KERNEL observation without allocating, locking,
// polling, or making a native call. queue and kernel are already joined under
// the completion owner. All returned storage borrows |storage| synchronously.
void iree_hal_amd_gpu_pm4_terminal_observation_initialize(
    const iree_hal_amd_gpu_pm4_queue_t* queue,
    const iree_hal_amd_gpu_pm4_kmq_storage_t* kernel,
    uint64_t hal_completed_piece_count, uint64_t hal_published_piece_count,
    uint64_t native_checked_retired_submission,
    bool native_retirement_available,
    iree_hal_amd_gpu_pm4_terminal_observation_storage_t* storage,
    iree_hal_amd_gpu_execution_failure_observation_t* out_observation);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_TERMINAL_OBSERVATION_H_
