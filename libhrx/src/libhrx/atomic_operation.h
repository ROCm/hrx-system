// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef LIBHRX_SRC_LIBHRX_ATOMIC_OPERATION_H_
#define LIBHRX_SRC_LIBHRX_ATOMIC_OPERATION_H_

#include "hrx_atomic.h"
#include "hrx_device.h"
#include "iree/base/internal/arena.h"
#include "iree/hal/api.h"

struct hrx_graph_schedule_t;

#ifdef __cplusplus
extern "C" {
#endif

// Operation kind after public semantics and target access are resolved.
typedef enum hrx_resolved_atomic_operation_kind_e {
  HRX_RESOLVED_ATOMIC_OPERATION_WAIT = 0,
  HRX_RESOLVED_ATOMIC_OPERATION_STORE = 1,
  HRX_RESOLVED_ATOMIC_OPERATION_RMW = 2,
} hrx_resolved_atomic_operation_kind_t;

// Native parameters for one resolved atomic operation.
typedef union hrx_resolved_atomic_operation_params_u {
  // Parameters used by HRX_RESOLVED_ATOMIC_OPERATION_WAIT.
  iree_hal_atomic_wait_params_t wait;
  // Parameters used by HRX_RESOLVED_ATOMIC_OPERATION_STORE.
  iree_hal_atomic_store_params_t store;
  // Parameters used by HRX_RESOLVED_ATOMIC_OPERATION_RMW.
  iree_hal_atomic_rmw_params_t rmw;
} hrx_resolved_atomic_operation_params_t;

// Fully resolved operation ready for direct submission or recording.
typedef struct hrx_resolved_atomic_operation_t {
  // Operation performed by this entry.
  hrx_resolved_atomic_operation_kind_t kind;
  // HAL allocation containing the naturally aligned target cell.
  iree_hal_buffer_t* target_buffer;
  // Byte offset of the target cell in |target_buffer|.
  iree_device_size_t target_offset;
  // Parameters selected by |kind|.
  hrx_resolved_atomic_operation_params_t params;
} hrx_resolved_atomic_operation_t;

// Validates queue-independent semantics, logical range, and natural alignment.
// Device accessibility and operation capabilities are resolved separately for
// the selected queue family.
iree_status_t hrx_atomic_operation_validate(
    const hrx_atomic_operation_t* operation);

// Resolves and validates one public descriptor for |queue_family| and its
// already selected capabilities. Target capability failures are reported as
// PERMISSION_DENIED; malformed descriptors and ranges retain their public
// status classifications.
iree_status_t hrx_atomic_operation_resolve(
    const hrx_atomic_operation_t* operation, hrx_device_group_t expected_group,
    const iree_hal_queue_family_t* queue_family,
    iree_hal_memory_scope_t queue_memory_scope,
    const iree_hal_atomic_capabilities_t* capabilities,
    const iree_hal_atomic_capabilities_t* zero_compute_capabilities,
    hrx_resolved_atomic_operation_t* out_operation);

// Resolves queue-dependent capabilities for a descriptor already validated and
// retained at the graph API boundary.
iree_status_t hrx_atomic_operation_resolve_validated(
    const hrx_atomic_operation_t* operation,
    const iree_hal_queue_family_t* queue_family,
    iree_hal_memory_scope_t queue_memory_scope,
    const iree_hal_atomic_capabilities_t* capabilities,
    const iree_hal_atomic_capabilities_t* zero_compute_capabilities,
    hrx_resolved_atomic_operation_t* out_operation);

// Returns raw family capabilities, optionally restricted to zero-compute
// implementations and filtered for exact-queue independent wait support.
iree_hal_atomic_capabilities_t hrx_atomic_queue_capabilities(
    hrx_queue_t queue, bool zero_compute, bool filter_independent_wait);

// Submits a nonempty batch. A caller that has isolated the primary queue
// through the accepted wait may use it without acquiring another lane.
// |out_timepoint| receives the accepted value or zero on rejection.
iree_status_t hrx_stream_submit_atomic_batch(
    hrx_stream_t stream, size_t operation_count,
    const hrx_atomic_operation_t* operations, bool isolated,
    uint64_t* out_timepoint);

// Replaces semantic atomic batches in |schedule| with queue-family-resolved
// recording payloads allocated from |temporary_arena|. Other source entries
// remain unchanged. Every batch is resolved before command recording begins.
iree_status_t hrx_graph_schedule_resolve_atomic_commands(
    hrx_device_t device, const iree_hal_queue_family_t* queue_family,
    iree_arena_allocator_t* temporary_arena,
    struct hrx_graph_schedule_t* schedule);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LIBHRX_SRC_LIBHRX_ATOMIC_OPERATION_H_
