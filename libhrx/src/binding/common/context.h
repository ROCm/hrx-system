// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LIBHRX_SRC_BINDING_COMMON_CONTEXT_H_
#define LIBHRX_SRC_BINDING_COMMON_CONTEXT_H_

#include "buffer_table.h"
#include "common/capture_admission.h"
#include "common/completion.h"
#include "common/event.h"
#include "common/queue_pool.h"
#include "common/registry.h"
#include "hrx_runtime.h"
#include "iree/base/api.h"
#include "iree/base/threading/mutex.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct iree_hal_streaming_context_t iree_hal_streaming_context_t;
typedef struct iree_hal_streaming_buffer_t iree_hal_streaming_buffer_t;
typedef struct iree_hal_streaming_deferred_device_free_t
    iree_hal_streaming_deferred_device_free_t;
typedef struct iree_hal_streaming_device_t iree_hal_streaming_device_t;
typedef struct iree_hal_streaming_stream_t iree_hal_streaming_stream_t;

typedef iree_host_size_t iree_hal_streaming_device_ordinal_t;

//===----------------------------------------------------------------------===//
// Context types
//===----------------------------------------------------------------------===//

// Scheduling policy.
typedef enum iree_hal_streaming_scheduling_mode_e {
  // Favor active progress for low-latency stream synchronization. Callers that
  // prefer to release the CPU select YIELD or BLOCKING_SYNC explicitly.
  IREE_HAL_STREAMING_SCHEDULING_MODE_AUTO = 0,
  // Spin wait (busy wait).
  IREE_HAL_STREAMING_SCHEDULING_MODE_SPIN,
  // Yield to OS scheduler.
  IREE_HAL_STREAMING_SCHEDULING_MODE_YIELD,
  // Blocking synchronization.
  IREE_HAL_STREAMING_SCHEDULING_MODE_BLOCKING_SYNC,
} iree_hal_streaming_scheduling_mode_t;

// Context scheduling and behavior flags.
typedef struct iree_hal_streaming_context_flags_t {
  // Scheduling policy.
  iree_hal_streaming_scheduling_mode_t scheduling_mode;

  // Memory mapping: can map host memory.
  uint64_t map_host_memory : 1;
  // Memory mapping: resize local memory to max.
  uint64_t resize_local_mem_to_max : 1;
} iree_hal_streaming_context_flags_t;

// Context resource limits.
typedef struct iree_hal_streaming_limits_t {
  size_t stack_size;                        // Stack size per GPU thread.
  size_t printf_fifo_size;                  // Printf FIFO buffer size.
  size_t malloc_heap_size;                  // Device malloc heap size.
  size_t dev_runtime_sync_depth;            // Device runtime sync depth.
  size_t dev_runtime_pending_launch_count;  // Pending launch count.
  size_t max_l2_fetch_granularity;          // L2 cache fetch granularity.
  size_t persisting_l2_cache_size;          // Persistent L2 cache size.
} iree_hal_streaming_limits_t;

// Stream context mapped to HAL device.
struct iree_hal_streaming_context_t {
  // Reference counting.
  iree_atomic_ref_count_t ref_count;

  // Associated device.
  iree_hal_device_t* device;
  iree_hal_streaming_device_ordinal_t device_ordinal;
  iree_hal_streaming_device_t* device_entry;

  // Owned primary streaming queue, preferring host-local command storage.
  // Released after stream teardown and before the retained device.
  iree_hal_queue_t* queue;
  // Borrowed HRX view of the same provisioned family and queue ordinal as
  // |queue|. The registry-owned device group outlives every context.
  hrx_queue_t hrx_queue;
  // HAL resources.
  iree_hal_allocator_t* device_allocator;
  iree_status_t loop_status;

  // Encoded context flags, accessed atomically through the flag accessors.
  iree_atomic_uint32_t flags;

  // Default stream for this context. It is also a normal registered member of
  // |streams| and participates in every context snapshot exactly once.
  iree_hal_streaming_stream_t* default_stream;

  // Next non-zero stream capture identifier assigned under |stream_list_mutex|.
  unsigned long long next_capture_id;

  // Peer access list.
  iree_hal_streaming_context_t** peer_contexts;
  iree_host_size_t peer_count;
  iree_host_size_t peer_capacity;

  // Buffer mapping table (pyre unified implementation).
  hrx_buffer_table_t buffer_table;

  // Stream-ordered frees available for dependency-aware reuse in this context.
  // Protected by |pending_free_mutex|.
  iree_hal_streaming_deferred_device_free_t* pending_free_head;

  // Serializes access to |pending_free_head| and terminal free callbacks.
  iree_slim_mutex_t pending_free_mutex;

  // Number of streams in this context with capture state other than NONE.
  iree_atomic_int32_t capture_stream_count;
  // Coordinates capture-state transitions with operations whose stream
  // ordering and capture disposition must be decided as one transaction.
  iree_hal_streaming_capture_admission_t capture_admission;

  // Context resource limits.
  iree_hal_streaming_limits_t limits;

  // Synchronization.
  iree_slim_mutex_t mutex;

  // Host allocator.
  iree_allocator_t host_allocator;

  // Streams retained by the context until explicitly unregistered. Streams
  // retain no context reference, so this ownership is acyclic.
  iree_hal_streaming_stream_t** streams;
  // Number of retained streams in |streams|.
  iree_host_size_t stream_count;
  // Number of allocated entries in |streams|.
  iree_host_size_t stream_capacity;

  // Latest context coordination point inherited by newly registered streams.
  // Guarded by |stream_list_mutex| and retained independently of the stream.
  iree_hal_streaming_recorded_point_t stream_wait_point;

  // Dedicated mutex for stream list access.
  iree_slim_mutex_t stream_list_mutex;

  // Canonical stream joining context-wide waits and records. Its primary is
  // the provisioned queue; unresolved fan-in borrows at most one independent
  // lane from HRX and publishes the result on this one retained timeline.
  hrx_stream_t event_coordination_stream;
  // Serializes use of |event_coordination_stream|.
  iree_slim_mutex_t event_record_mutex;

  // Lazily selected bulk-transfer placement, retained until joined context
  // teardown. It participates in the same bounded pool as logical streams.
  iree_hal_streaming_queue_lease_t transfer_queue_lease;
  // Guards construction and borrowing of |transfer_queue_lease|. Pool growth
  // happens outside stream locks; execution callbacks never take this mutex.
  iree_slim_mutex_t transfer_queue_mutex;

  // Lazily acquired queue-pool leases for concurrent graph workstreams
  // matching the launch queue's priority, placement, features, and execution
  // resources. Acquiring through the device queue pool preserves HRX's
  // reserved independent-wait headroom. Guarded by
  // |graph_workstream_queue_mutex|.
  iree_hal_streaming_queue_lease_t graph_workstream_leases[16];
  uint32_t graph_workstream_lease_count;
  iree_slim_mutex_t graph_workstream_queue_mutex;

  // Global context list node pointers for cleanup tracking.
  // These are used to link all contexts in a global list for proper cleanup.
  // Guarded by the context list mutex.
  struct {
    iree_hal_streaming_context_t* next;
    iree_hal_streaming_context_t* prev;
  } context_list_entry;

  // Symbol map for compiler-generated host registration functions. Lazily
  // initialized on first use. Explicit module-management paths bypass it.
  iree_hal_streaming_context_symbol_map_t symbol_map;
};

static inline bool iree_hal_streaming_context_has_capture_streams(
    const iree_hal_streaming_context_t* context) {
  return iree_atomic_load(&context->capture_stream_count,
                          iree_memory_order_acquire) > 0;
}

static inline void iree_hal_streaming_context_enter_capture(
    iree_hal_streaming_context_t* context) {
  iree_atomic_fetch_add(&context->capture_stream_count, 1,
                        iree_memory_order_acq_rel);
}

static inline void iree_hal_streaming_context_leave_capture(
    iree_hal_streaming_context_t* context) {
  iree_atomic_fetch_sub(&context->capture_stream_count, 1,
                        iree_memory_order_acq_rel);
}

//===----------------------------------------------------------------------===//
// Context management
//===----------------------------------------------------------------------===//

// Synchronization: none (creates new context).
iree_status_t iree_hal_streaming_context_create(
    iree_hal_streaming_device_t* device_entry,
    iree_hal_streaming_context_flags_t flags, iree_allocator_t host_allocator,
    iree_hal_streaming_context_t** out_context);

// Synchronization: none (reference counting).
void iree_hal_streaming_context_retain(iree_hal_streaming_context_t* context);
void iree_hal_streaming_context_release(iree_hal_streaming_context_t* context);

// Attempts to form a reference without resurrecting a context whose final
// release has begun. Returns false when the reference count has reached zero.
bool iree_hal_streaming_context_try_retain(
    iree_hal_streaming_context_t* context);

// Loads one coherent snapshot of the caller-selected context flags.
iree_hal_streaming_context_flags_t iree_hal_streaming_context_flags(
    iree_hal_streaming_context_t* context);

// Publishes caller-selected context flags atomically for subsequent waits.
void iree_hal_streaming_context_set_flags(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_context_flags_t flags);

// Resolves the current scheduling policy to the HAL's progress preference.
// The backend owns progression; this does not change completion guarantees.
iree_async_wait_flags_t iree_hal_streaming_context_wait_flags(
    iree_hal_streaming_context_t* context);

// Synchronization: none (thread-local access).
uintptr_t iree_hal_streaming_current_thread_token(void);

// Adopts a current context after registering thread-exit cleanup. A native
// thread-storage failure preserves the previous context. NULL clears it.
// Synchronization: none (thread-local modification).
iree_status_t iree_hal_streaming_context_set_current(
    iree_hal_streaming_context_t* context);

// Clears the current context without changing stacked context ownership.
void iree_hal_streaming_context_clear_current(void);

// Releases the calling thread's context references and stack storage. Used as
// the registry-owned TLS destructor and before global registry teardown.
void iree_hal_streaming_context_cleanup_thread(void* state);

// Synchronization: none (thread-local stack operation).
iree_status_t iree_hal_streaming_context_push(
    iree_hal_streaming_context_t* context);

// Synchronization: none (thread-local stack operation).
iree_status_t iree_hal_streaming_context_pop(
    iree_hal_streaming_context_t** out_context);

// Limit types for context resource limits.
typedef enum iree_hal_streaming_context_limit_e {
  IREE_HAL_STREAMING_CONTEXT_LIMIT_STACK_SIZE = 0,
  IREE_HAL_STREAMING_CONTEXT_LIMIT_PRINTF_FIFO_SIZE,
  IREE_HAL_STREAMING_CONTEXT_LIMIT_MALLOC_HEAP_SIZE,
  IREE_HAL_STREAMING_CONTEXT_LIMIT_DEV_RUNTIME_SYNC_DEPTH,
  IREE_HAL_STREAMING_CONTEXT_LIMIT_DEV_RUNTIME_PENDING_LAUNCH_COUNT,
  IREE_HAL_STREAMING_CONTEXT_LIMIT_MAX_L2_FETCH_GRANULARITY,
  IREE_HAL_STREAMING_CONTEXT_LIMIT_PERSISTING_L2_CACHE_SIZE,
} iree_hal_streaming_context_limit_t;

// Synchronization: none (queries limit value).
iree_status_t iree_hal_streaming_context_limit(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_context_limit_t limit, size_t* out_value);

// Synchronization: none (sets limit value).
iree_status_t iree_hal_streaming_context_set_limit(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_context_limit_t limit, size_t value);

// Synchronization: none (configures peer access).
iree_status_t iree_hal_streaming_context_enable_peer_access(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_context_t* peer_context);

// Synchronization: none (disables peer access).
iree_status_t iree_hal_streaming_context_disable_peer_access(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_context_t* peer_context);

// Registers a stream and retains it for the context's stream list. Callers
// must hold a reference to |context| across the call: context destruction
// zeroes the count under the list mutex and then walks the emptied extent and
// frees the array without holding it. A registration landing in that window
// writes into the array that walk is reading and about to free, and the
// reference it takes for the list outlives both. Any outstanding context-wide
// event waits are appended to |stream| before the call succeeds. A failure
// leaves the stream unregistered.
// Synchronization: thread-safe internal locking.
iree_status_t iree_hal_streaming_context_register_stream(
    iree_hal_streaming_context_t* context, iree_hal_streaming_stream_t* stream);

// Select membership before retaining or flushing any streams. Legacy queries
// and host waits observe the default stream itself as well as its producers.
// A legacy submission already follows its own tail.
typedef enum iree_hal_streaming_stream_set_e {
  IREE_HAL_STREAMING_STREAM_SET_ALL,
  IREE_HAL_STREAMING_STREAM_SET_LEGACY,
  IREE_HAL_STREAMING_STREAM_SET_LEGACY_PRODUCERS,
} iree_hal_streaming_stream_set_t;

// Takes a retained snapshot of the members of |set| in |context|. Release
// it with iree_hal_streaming_context_release_stream_snapshot. Both outputs
// are unchanged on failure.
iree_status_t iree_hal_streaming_context_snapshot_streams(
    iree_hal_streaming_context_t* context, iree_hal_streaming_stream_set_t set,
    iree_hal_streaming_stream_t*** out_streams, iree_host_size_t* out_count);

// Releases every retained stream in |streams| and frees the snapshot storage.
void iree_hal_streaming_context_release_stream_snapshot(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_stream_t** streams, iree_host_size_t stream_count);

// Removes a registered stream, clears its borrowed context pointer, and
// releases the stream-list reference. Operations that can outlive removal
// retain the context independently. A missing stream is a no-op; public handle
// validity is owned by the binding's handle registry rather than this list.
// Synchronization: thread-safe internal locking.
void iree_hal_streaming_context_unregister_stream(
    iree_hal_streaming_context_t* context, iree_hal_streaming_stream_t* stream);

// Records |event| after the captured tails of all streams currently registered
// with |context|. Each stream is flushed before its tail is captured and the
// context coordination stream joins them on at most one independent lane. The
// event must have been created by |context|.
iree_status_t iree_hal_streaming_context_record_event(
    iree_hal_streaming_context_t* context, iree_hal_streaming_event_t* event);

// Orders all current and future streams registered with |context| after the
// point currently recorded on |event|. Current streams receive device-side
// barriers and later registrations inherit the latest context coordination
// point; the call does not wait for host-visible completion. Events from other
// contexts and devices are accepted when the destination queues support their
// semaphores.
iree_status_t iree_hal_streaming_context_wait_event(
    iree_hal_streaming_context_t* context, iree_hal_streaming_event_t* event);

iree_status_t iree_hal_streaming_context_allocate_capture_id(
    iree_hal_streaming_context_t* context, unsigned long long* out_capture_id);

// Returns true when another context is present in the global context list.
bool iree_hal_streaming_context_has_peer_contexts(
    iree_hal_streaming_context_t* context);

// Waits for all streams in the context to become idle.
// Synchronization: all streams in context (blocking wait).
iree_status_t iree_hal_streaming_context_wait_idle(
    iree_hal_streaming_context_t* context, iree_timeout_t timeout);

// Synchronization: all streams (blocks until all streams idle).
// This flushes and waits for all streams and context-wide event records on the
// device.
iree_status_t iree_hal_streaming_context_synchronize(
    iree_hal_streaming_context_t* context);

// Waits for every context-wide coordination operation accepted before this
// call acquires the coordination mutex.
iree_status_t iree_hal_streaming_context_synchronize_event_records(
    iree_hal_streaming_context_t* context);

// Synchronizes streams that participate in legacy default stream ordering.
// Non-blocking streams are excluded. The legacy default stream itself is always
// synchronized.
iree_status_t iree_hal_streaming_context_synchronize_legacy_default(
    iree_hal_streaming_context_t* context);

// Orders an immediate submission. The legacy stream follows earlier blocking
// streams, which in turn follow earlier legacy work. Non-blocking streams
// participate only through explicit dependencies. Capture has its own edges.
iree_status_t iree_hal_streaming_context_order_stream(
    iree_hal_streaming_context_t* context, iree_hal_streaming_stream_t* stream);

// Queries whether any stream participating in legacy default-stream ordering
// still has queued work. Non-blocking streams are excluded. On failure
// |out_completion_state| is unchanged.
iree_status_t iree_hal_streaming_context_query_legacy_default(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_completion_state_t* out_completion_state);

// Returns the current thread's borrowed streaming context, or NULL when no
// context has been selected.
iree_hal_streaming_context_t* iree_hal_streaming_context_current(void);

// Flushes and waits for every stream in every active context. Destructive
// operations use this when device pointers may be hidden from host-side
// resource tracking.
iree_status_t iree_hal_streaming_context_synchronize_all(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LIBHRX_SRC_BINDING_COMMON_CONTEXT_H_
