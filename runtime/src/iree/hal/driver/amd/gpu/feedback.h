// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_FEEDBACK_H_
#define IREE_HAL_DRIVER_AMD_GPU_FEEDBACK_H_

#include "iree/hal/driver/amd/fabric/memory.h"
#include "iree/hal/driver/amd/gpu/completion.h"
#include "iree/hal/driver/amd/gpu/source_context.h"

#ifdef __cplusplus
extern "C" {
#endif

// Loom's existing device feedback ABI. These records contain device addresses;
// the host uses its own mappings instead of assuming unified pointer values.
typedef struct iree_hal_amd_gpu_feedback_config_t {
  // Complete configuration size in bytes.
  uint32_t record_length;
  // Configuration ABI version, currently zero.
  uint32_t abi_version;
  // Bit zero enables shared-channel publication.
  uint32_t flags;
  // Zero padding preserving native 64-bit alignment.
  uint32_t reserved0;
  // Device address of the shared channel control block.
  uint64_t channel_base;
  // Device address of the native 64-byte notification signal ABI.
  uint64_t notify_signal;
  // Opaque host context copied by the shader, never dereferenced on device.
  uint64_t source_context;
  // Zero reserved configuration fields.
  uint64_t reserved[3];
} iree_hal_amd_gpu_feedback_config_t;
static_assert(sizeof(iree_hal_amd_gpu_feedback_config_t) == 64,
              "device feedback configuration ABI");

typedef struct iree_hal_amd_gpu_feedback_control_t {
  // Complete control size in bytes.
  uint32_t record_length;
  // Channel ABI version, currently zero.
  uint32_t abi_version;
  // Bit zero enables publication.
  uint32_t flags;
  // Zero padding preserving native 64-bit alignment.
  uint32_t reserved0;
  // Device base of a twice-mapped circular allocation.
  uint64_t ring_base;
  // Power-of-two physical capacity, excluding the alias.
  uint64_t ring_capacity;
  // Host release-published byte position available for producer reuse.
  uint64_t read_tail;
  // GPU CAS-reserved byte position; reservation does not imply publication.
  uint64_t reservation_head;
  // GPU count of reports dropped because the finite channel was full.
  uint64_t dropped_packet_count;
  // Zero reserved control field.
  uint64_t reserved;
} iree_hal_amd_gpu_feedback_control_t;
static_assert(sizeof(iree_hal_amd_gpu_feedback_control_t) == 64,
              "device feedback control ABI");

typedef struct iree_hal_amd_gpu_feedback_packet_t {
  // Complete 64-byte-aligned packet extent, including payload and padding.
  uint32_t record_length;
  // Header extent, at least 64 bytes.
  uint16_t header_length;
  // Existing schema: ASAN=1, printf=2, host call=3, TSAN=4, UBSAN=5.
  uint16_t kind;
  // Packet behavior; bit zero denotes an asynchronous report.
  uint32_t flags;
  // Release-published READY=1; other values are not consumable.
  uint32_t state;
  // Monotonic reservation byte position, distinguishing wrap generations.
  uint64_t sequence;
  // Shader dispatch pointer supplied as diagnostic context only.
  uint64_t source_dispatch_ptr;
  // Source workgroup X coordinate.
  uint32_t source_workgroup_id_x;
  // Source workitem X coordinate.
  uint32_t source_workitem_id_x;
  // Opaque retained source context from the executable's configuration.
  uint64_t source_context;
  // Zero reserved packet fields.
  uint64_t reserved[2];
} iree_hal_amd_gpu_feedback_packet_t;
static_assert(sizeof(iree_hal_amd_gpu_feedback_packet_t) == 64,
              "device feedback packet ABI");

typedef enum iree_hal_amd_gpu_sanitizer_report_policy_e {
  // Publish the diagnostic and allow subsequent device work.
  IREE_HAL_AMD_GPU_SANITIZER_REPORT_POLICY_REPORT_ONLY = 0,
  // Publish the diagnostic and fail subsequent completion/admission.
  IREE_HAL_AMD_GPU_SANITIZER_REPORT_POLICY_FAIL_DEVICE = 1,
} iree_hal_amd_gpu_sanitizer_report_policy_t;

// One physical device's shared channel. The feedback completion source is
// the sole live consumer and owns each packet through synchronous delivery.
// Producers reserve with CAS, publish READY, and notify the native event.
// Executable registration is cold and independently synchronized.
typedef struct iree_hal_amd_gpu_feedback_t {
  // Borrowed native owner, alive through all shader and host accesses.
  iree_hal_amd_gpu_context_t* context;
  // Borrowed public source identity, alive through completion-worker shutdown.
  iree_hal_device_t* device;
  // Borrowed immutable display name, captured during device construction.
  iree_string_view_t device_id;
  // Native control block and notification signal, with a coherent host view.
  iree_hal_amd_fabric_memory_t control_memory;
  // Physical report storage shared by both circular aliases.
  iree_hal_amd_fabric_memory_t ring_memory;
  // Owned host/GPU aliases, removed before physical backing is released.
  amdf_memory_reservation_t* reservation;
  // Host control pointer within control_memory.
  iree_hal_amd_gpu_feedback_control_t* control;
  // Borrowed coherent host notification counter within control_memory.
  iree_atomic_int64_t* notification_value;
  // Host base of the twice-mapped ring, independent of its device address.
  uint8_t* ring;
  // Immutable device-global values, specialized with each source context.
  iree_hal_amd_gpu_feedback_config_t config;
  // Owned source metadata surviving early executable release.
  iree_hal_amd_gpu_source_context_registry_t sources;
  // ASAN report behavior selected during device construction.
  iree_hal_amd_gpu_sanitizer_report_policy_t asan_report_policy;
  // Logical failure policy for race reports, independent of native retirement.
  iree_hal_amd_gpu_sanitizer_report_policy_t tsan_report_policy;
  // First logical device failure, independent of native retirement ownership.
  iree_atomic_int32_t failure_code;
  // Decoder failure published after the sink and logical failure latch. A
  // corrupt packet prevents further advancement of the shared read tail.
  iree_atomic_int32_t channel_failure;
  // Wakes device queue continuations after the first logical failure.
  void(IREE_API_PTR* failure_callback)(void* user_data);
  // Borrowed device owner for failure_callback.
  void* failure_user_data;
  // Cumulative drop count acknowledged after the sink returns.
  iree_atomic_int64_t reported_drops;
} iree_hal_amd_gpu_feedback_t;

// One compute queue's outstanding delivery requirement. FIFO retirement
// needs at most one, regardless of the number of accepted dispatches.
typedef struct iree_hal_amd_gpu_feedback_checkpoint_t {
  // End of the reserved packet prefix observed after native completion.
  uint64_t reservation_head;
  // Cumulative loss observed at the same completion boundary.
  uint64_t dropped_packet_count;
  // True until delivery catches up to this fixed prefix.
  bool pending;
} iree_hal_amd_gpu_feedback_checkpoint_t;

// Reads the device's first logical failure without consuming reports or
// changing native retirement. Devices without shader feedback have no latch.
static inline iree_status_code_t iree_hal_amd_gpu_feedback_failure(
    const iree_hal_amd_gpu_feedback_t* feedback) {
  return feedback ? (iree_status_code_t)iree_atomic_load(
                        &feedback->failure_code, iree_memory_order_acquire)
                  : IREE_STATUS_OK;
}

// Cold device construction on the memory service. Uses the existing feedback
// ABI and requires qualified native shader-wake operands. On failure, rolls
// back acquired resources; a failed native removal preserves its backing and
// latches context->cleanup_blocked. Disabled devices need no channel
// allocation.
iree_status_t iree_hal_amd_gpu_feedback_initialize(
    iree_hal_amd_gpu_context_t* context, iree_hal_device_t* device,
    const iree_hal_amd_fabric_memory_options_t* memory,
    uint32_t address_domain_ordinal, iree_allocator_t host_allocator,
    iree_hal_amd_gpu_feedback_t* out_feedback);

// Called after all queues and the sole drain consumer join. False indicates
// failed native alias removal, which preserves the remaining ownership graph.
bool iree_hal_amd_gpu_feedback_deinitialize(
    iree_hal_amd_gpu_feedback_t* feedback);

// Latches a logical device failure and wakes admission/dependency processing.
// Native completion continues to own retirement of already-published work.
void iree_hal_amd_gpu_feedback_fail(void* user_data,
                                    iree_status_code_t status_code);

// Drains a bounded ready prefix during live polling. The terminal round
// publishes the entire observed ready prefix before notifying queues of
// native failure. Neither path waits for an unpublished reservation.
bool iree_hal_amd_gpu_feedback_poll(
    void* user_data, amdf_status_t wait_status,
    iree_hal_amd_gpu_completion_scope_t* scope,
    iree_hal_amd_gpu_completion_wait_t* out_wait,
    iree_hal_amd_gpu_completion_copy_t* out_copy);

// Called only for work that can issue reports, after native completion.
// Returns false until delivery covers the first observed prefix, even across
// a reservation whose producer has yet to publish READY. A broken channel
// instead allows retirement with feedback_failure. No sink runs here.
bool iree_hal_amd_gpu_feedback_retirement_ready(
    const iree_hal_amd_gpu_feedback_t* feedback,
    iree_hal_amd_gpu_feedback_checkpoint_t* checkpoint);

// Drains the final ready prefix with normal report policy after the live
// completion source has joined. Never waits for an unpublished reservation.
void iree_hal_amd_gpu_feedback_drain(iree_hal_amd_gpu_feedback_t* feedback);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVER_AMD_GPU_FEEDBACK_H_
