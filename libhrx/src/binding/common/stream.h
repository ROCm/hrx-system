// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_EXPERIMENTAL_STREAMING_STREAM_H_
#define IREE_EXPERIMENTAL_STREAMING_STREAM_H_

#include "common/completion.h"
#include "common/queue_pool.h"
#include "hrx_runtime.h"
#include "iree/base/threading/mutex.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct iree_hal_streaming_stream_t iree_hal_streaming_stream_t;
typedef struct iree_hal_streaming_context_t iree_hal_streaming_context_t;
typedef struct iree_hal_streaming_event_t iree_hal_streaming_event_t;
typedef struct iree_hal_streaming_graph_t iree_hal_streaming_graph_t;
typedef struct iree_hal_streaming_graph_node_t iree_hal_streaming_graph_node_t;
typedef struct iree_hal_streaming_symbol_t iree_hal_streaming_symbol_t;
struct ihipExecutionCtx_t;

typedef enum iree_hal_streaming_stream_flag_bits_e {
  IREE_HAL_STREAMING_STREAM_FLAG_NONE = 0ull,
  IREE_HAL_STREAMING_STREAM_FLAG_NON_BLOCKING = 1ull << 0,
} iree_hal_streaming_stream_flags_t;

// Stream membership lifecycle in its parent context registry.
typedef enum iree_hal_streaming_stream_registration_state_e {
  IREE_HAL_STREAMING_STREAM_REGISTRATION_STATE_UNREGISTERED = 0,
  IREE_HAL_STREAMING_STREAM_REGISTRATION_STATE_REGISTERED = 1,
  IREE_HAL_STREAMING_STREAM_REGISTRATION_STATE_DETACHING = 2,
} iree_hal_streaming_stream_registration_state_t;

// Stream capture status enum.
typedef enum iree_hal_streaming_capture_status_e {
  IREE_HAL_STREAMING_CAPTURE_STATUS_NONE = 0,
  IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE = 1,
  IREE_HAL_STREAMING_CAPTURE_STATUS_INVALIDATED = 2,
} iree_hal_streaming_capture_status_t;

// Stream capture mode.
typedef enum iree_hal_streaming_capture_mode_e {
  IREE_HAL_STREAMING_CAPTURE_MODE_GLOBAL = 0,
  IREE_HAL_STREAMING_CAPTURE_MODE_THREAD_LOCAL = 1,
  IREE_HAL_STREAMING_CAPTURE_MODE_RELAXED = 2,
} iree_hal_streaming_capture_mode_t;

// Stream capture dependencies update mode.
typedef enum iree_hal_streaming_capture_dependencies_mode_e {
  // Replace the current dependencies with new ones.
  IREE_HAL_STREAMING_CAPTURE_DEPENDENCIES_SET = 0,
  // Add new dependencies to existing ones.
  IREE_HAL_STREAMING_CAPTURE_DEPENDENCIES_ADD = 1,
} iree_hal_streaming_capture_dependencies_mode_t;

// A source-stream timeline point that orders all later work on a stream.
typedef struct iree_hal_streaming_memory_reuse_dependency_t {
  // Stable identifier of the source stream that recorded the event.
  unsigned long long source_stream_id;
  // Source timeline value the event is known to follow.
  uint64_t source_timeline_value;
  // Admission transactions that reserved this entry but have not finalized.
  iree_host_size_t pending_reservation_count;
} iree_hal_streaming_memory_reuse_dependency_t;

// Stream for asynchronous execution.
typedef struct iree_hal_streaming_stream_t {
  // Reference counting.
  iree_atomic_ref_count_t ref_count;

  // Parent context, unowned to keep stream/context ownership acyclic. Access is
  // serialized by |mutex| and operations retain it with
  // iree_hal_streaming_stream_retain_context before dereferencing it.
  iree_hal_streaming_context_t* context;
  // Membership in |context->streams|. REGISTERED -> DETACHING ->
  // UNREGISTERED transitions are serialized by context stream-list -> stream
  // locking, nested below the capture graph mutex when a session is active.
  iree_hal_streaming_stream_registration_state_t registration_state;

  // HIP stream creation flags.
  iree_hal_streaming_stream_flags_t flags;
  // HIP stream scheduling priority hint.
  int priority;
  // Stable process-wide stream identifier used by timeline dependencies.
  unsigned long long stream_id;

  // True while this object is published as a live explicit HIP stream handle.
  bool is_public_handle_attached;
  // Execution-context membership owning one reference, or NULL.
  struct ihipExecutionCtx_t* execution_context;
  // Next stream in the execution context's intrusive membership list.
  iree_hal_streaming_stream_t* next_execution_context_stream;

  // Canonical HRX owner of queue ordering, recording, and completion.
  hrx_stream_t hrx_stream;
  // Stable exact-queue assignment retained through final HRX stream release.
  iree_hal_streaming_queue_lease_t queue_lease;
  // Lazily selected cooperative queue class from the same bounded pool.
  iree_hal_streaming_queue_lease_t cooperative_queue_lease;

  // Event dependencies that establish safe cross-stream allocation reuse.
  iree_hal_streaming_memory_reuse_dependency_t* memory_reuse_dependencies;
  // Number of valid entries in |memory_reuse_dependencies|.
  iree_host_size_t memory_reuse_dependency_count;
  // Allocated entry capacity of |memory_reuse_dependencies|.
  iree_host_size_t memory_reuse_dependency_capacity;

  // Current capture lifecycle state.
  iree_hal_streaming_capture_status_t capture_status;
  // Capture visibility policy selected when the session began.
  iree_hal_streaming_capture_mode_t capture_mode;
  // Graph receiving captured operations, or NULL outside capture.
  iree_hal_streaming_graph_t* capture_graph;
  // True when |capture_graph| is retained by this stream and must be released.
  bool capture_graph_owned;
  // True when this stream began the capture and is allowed to end it.
  bool capture_origin;
  // Context-unique identifier of the current capture session.
  unsigned long long capture_id;
  // Host thread that began this capture sequence.
  uintptr_t capture_owner_thread_id;
  // Owned array containing the current captured dependency frontier.
  iree_hal_streaming_graph_node_t** capture_dependencies;
  // Number of valid entries in |capture_dependencies|.
  iree_host_size_t capture_dependency_count;
  // Allocated entry capacity of |capture_dependencies|.
  iree_host_size_t capture_dependency_capacity;

  // Serializes mutable stream, capture, and context-association state.
  iree_slim_mutex_t mutex;

  // Host allocator owning this stream and its variable-sized arrays.
  iree_allocator_t host_allocator;
} iree_hal_streaming_stream_t;

// Updates capture status while keeping the owning context's capture-stream
// count in sync. Callers serialize access to the stream capture fields.
void iree_hal_streaming_stream_set_capture_status(
    iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_capture_status_t new_status);

// Creates a stream on one stable exact queue selected by the context placement
// pool. NULL params request the primary queue's ordinary class.
// Synchronization: none (creates new stream).
iree_status_t iree_hal_streaming_stream_create(
    iree_hal_streaming_context_t* context,
    const hrx_queue_params_t* queue_params,
    iree_hal_streaming_stream_flags_t flags, int priority,
    iree_allocator_t host_allocator, iree_hal_streaming_stream_t** out_stream);

// Synchronization: none (reference counting).
void iree_hal_streaming_stream_retain(iree_hal_streaming_stream_t* stream);
void iree_hal_streaming_stream_release(iree_hal_streaming_stream_t* stream);

// Submits pending commands and publishes native writes to the system before
// the resulting stream timeline point completes.
// Synchronization: none (submits to queue, non-blocking).
iree_status_t iree_hal_streaming_stream_flush(
    iree_hal_streaming_stream_t* stream);

// Queries whether every operation accepted by |stream| has completed, flushing
// pending commands for submission without waiting for them. On failure
// |out_completion_state| is unchanged.
// Synchronization: none (queries stream status, non-blocking).
iree_status_t iree_hal_streaming_stream_query(
    iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_completion_state_t* out_completion_state);

// Publishes and waits for the accepted tail of this stream only.
iree_status_t iree_hal_streaming_stream_synchronize(
    iree_hal_streaming_stream_t* stream);
// Drains a retained stream, including after detachment or a failed flush.
// A caller draining a set of streams handles profile collection once.
iree_status_t iree_hal_streaming_stream_synchronize_flushed(
    iree_hal_streaming_stream_t* stream);

// A failed queue publication fixes the accepted stream point. Retire any
// borrow of caller storage before returning the error. The caller must have
// released the stream mutex and any capture admission guard.
static inline iree_status_t iree_hal_streaming_stream_retire_on_error(
    iree_hal_streaming_stream_t* stream, bool accepted, iree_status_t status) {
  if (accepted && !iree_status_is_ok(status)) {
    status = iree_status_join(
        status, iree_hal_streaming_stream_synchronize_flushed(stream));
  }
  return status;
}

// Waits for an event on a stream.
// Synchronization: none (enqueues wait operation, non-blocking).
iree_status_t iree_hal_streaming_stream_wait_event(
    iree_hal_streaming_stream_t* stream, iree_hal_streaming_event_t* event,
    bool capture_external_wait);

// Returns whether work on |stream| is ordered after |source_timeline_value|
// from the stream identified by |source_stream_id|.
bool iree_hal_streaming_stream_has_memory_reuse_dependency(
    iree_hal_streaming_stream_t* stream, unsigned long long source_stream_id,
    uint64_t source_timeline_value);

// Synchronous host work executed at a reserved stream timeline point.
typedef iree_status_t (*iree_hal_streaming_host_operation_fn_t)(
    void* user_data);

// Dispatch flags for kernel launches.
typedef enum iree_hal_streaming_dispatch_flag_bits_e {
  IREE_HAL_STREAMING_DISPATCH_FLAG_NONE = 0ull,
  // Launches a cooperative grid whose workgroups may synchronize globally.
  IREE_HAL_STREAMING_DISPATCH_FLAG_COOPERATIVE = 1ull << 0,
  // Treats the parameter buffer as an array of pointers to argument values.
  IREE_HAL_STREAMING_DISPATCH_FLAG_ARGS_ARRAY = 1ull << 1,
  // Treats the parameter buffer as a target-native argument byte image.
  IREE_HAL_STREAMING_DISPATCH_FLAG_PRE_PACKED = 1ull << 2,
} iree_hal_streaming_dispatch_flags_t;

// Parameters describing one kernel launch.
typedef struct iree_hal_streaming_dispatch_params_t {
  // Grid dimensions measured in workgroups.
  uint32_t grid_dim[3];
  // Workgroup dimensions measured in workitems.
  uint32_t block_dim[3];
  // Dynamic workgroup-local memory available to each workgroup, in bytes.
  uint32_t shared_memory_bytes;
  // Parameter storage interpreted according to |flags|.
  void* buffer;
  // Length of |buffer| in bytes when it contains a packed byte image.
  size_t buffer_size;
  // Flags controlling parameter interpretation and dispatch behavior.
  iree_hal_streaming_dispatch_flags_t flags;
  // Exact workitem dimensions, or zeroes when every workgroup is full.
  uint32_t workitem_count[3];
  // Opaque function token preserved for binding-level graph parameter queries.
  void* binding_function;
} iree_hal_streaming_dispatch_params_t;

// One member of a kernel launch batch.
typedef struct iree_hal_streaming_kernel_launch_t {
  // Function symbol dispatched by this launch.
  iree_hal_streaming_symbol_t* symbol;
  // Launch parameters copied into the batch record.
  iree_hal_streaming_dispatch_params_t params;
  // Stream receiving the dispatch.
  iree_hal_streaming_stream_t* stream;
} iree_hal_streaming_kernel_launch_t;

// Selects the exact hardware queue on which a cooperative operation submitted
// to |stream| must execute. Lazily acquires and retains a queue with the same
// family, priority, and execution-resource set as the stream's ordinary queue.
// The returned pointer is borrowed from |stream| and unchanged on failure.
//
// Synchronization: caller must hold |stream->mutex|.
IREE_MUST_USE_RESULT iree_status_t
iree_hal_streaming_stream_select_cooperative_queue_locked(
    iree_hal_streaming_stream_t* stream, hrx_queue_t* out_queue);

// Submits pending commands and publishes native writes to the system before
// the resulting stream timeline point completes.
// Synchronization: caller must hold |stream->mutex|.
IREE_MUST_USE_RESULT iree_status_t
iree_hal_streaming_stream_flush_locked(iree_hal_streaming_stream_t* stream);

// Retains the stream's context for one operation. Returns false after context
// teardown has detached the stream. The caller releases |*out_context|.
bool iree_hal_streaming_stream_retain_context(
    iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_context_t** out_context);

// Orders future work on |stream| after work already enqueued on
// |source_stream|. Both streams are flushed on the calling thread, but the
// dependency itself is submitted to the device queue without waiting for
// completion. Both streams must belong to one context and must not be
// capturing.
iree_status_t iree_hal_streaming_stream_wait_stream(
    iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_stream_t* source_stream);

// Joins a snapshot of distinct source streams with one barrier. The join
// inherits the progress requirement of every unresolved source point. All
// streams must belong to one context and must not be capturing.
iree_status_t iree_hal_streaming_stream_wait_streams(
    iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_stream_t* const* sources, iree_host_size_t source_count);

// Tries to reserve the primary queue for blocking work when HRX does not
// already own a progress lane. The caller holds |stream->mutex|.
bool iree_hal_streaming_stream_try_isolate_locked(
    iree_hal_streaming_stream_t* stream);

// Commits the exact accepted wait or rolls back a rejected reservation.
void iree_hal_streaming_stream_finish_isolation_locked(
    iree_hal_streaming_stream_t* stream, uint64_t accepted_value,
    iree_hal_streaming_queue_lease_t* out_prefix_lease);

// Orders future work on |stream| after all |wait_semaphores| with one queue
// barrier. The stream is flushed before the barrier is appended and must not
// be capturing. The semaphore list is borrowed for the duration of the call.
iree_status_t iree_hal_streaming_stream_wait_semaphores(
    iree_hal_streaming_stream_t* stream,
    iree_hal_semaphore_list_t wait_semaphores);

// Orders |stream| after context coordination points without acquiring another
// independent lane. Every point must have been accepted on the context's
// isolated coordination stream; arbitrary external points require
// iree_hal_streaming_stream_wait_semaphores instead.
iree_status_t iree_hal_streaming_stream_wait_coordination_points(
    iree_hal_streaming_stream_t* stream,
    iree_hal_semaphore_list_t wait_semaphores);

// Enqueues a HAL host call at the current stream timeline point.
// Synchronization: flushes pending stream commands before enqueueing.
iree_status_t iree_hal_streaming_queue_host_call(
    iree_hal_streaming_stream_t* stream, iree_hal_host_call_t call,
    const uint64_t args[4], iree_hal_host_call_flags_t flags,
    uint64_t* out_stream_value);

// Submits a host function outside capture. A nonzero |user_data_size| copies
// the invocation arguments into the queue job. Otherwise |user_data| is
// borrowed. |out_stream_value| is nonzero on acceptance, including when
// publication fails. The caller then retires the borrow outside admission.
iree_status_t iree_hal_streaming_enqueue_host_function(
    iree_hal_streaming_stream_t* stream, void (*fn)(void*), void* user_data,
    iree_host_size_t user_data_size, uint64_t* out_stream_value);

// Captures a replayable function or submits it immediately. The application
// owns |user_data| through the invocation and all subsequent graph replays.
iree_status_t iree_hal_streaming_launch_host_function(
    iree_hal_streaming_stream_t* stream, void (*fn)(void*), void* user_data);

// Executes blocking host work in stream order. The caller waits for all prior
// work, invokes |fn|, and publishes success or failure to a timeline point
// reserved before the wait. Concurrent later submissions therefore remain
// ordered after the operation. Used for caller-owned host copies and operations
// spanning devices without a common queue. |fn| executes without the stream
// mutex held and must not submit to or wait on |stream| because its reserved
// point remains unsignaled until |fn| returns.
iree_status_t iree_hal_streaming_execute_host_operation(
    iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_host_operation_fn_t fn, void* user_data);

// Enqueues one kernel launch on |stream| without waiting for completion.
// Pointer-array arguments are copied into an owned native argument image before
// the function returns. Outside capture the queue accepts the launch before
// return, so progress does not depend on another call to this stream. Graph
// capture is supported by the single-launch path.
iree_status_t iree_hal_streaming_launch_kernel(
    iree_hal_streaming_symbol_t* symbol,
    const iree_hal_streaming_dispatch_params_t* params,
    iree_hal_streaming_stream_t* stream);

// Enqueues all |launches| as one host-side transaction. All pointer-array
// arguments are copied before any stream is mutated, then every participating
// stream is locked in stable identifier order until all dispatches have been
// appended. Other threads therefore cannot interleave stream operations inside
// the launch set. Every successfully recorded stream is submitted before the
// call returns, without waiting for completion. Repeated streams and graph
// capture are not supported, and each member must use pointer-array arguments.
iree_status_t iree_hal_streaming_launch_kernel_batch(
    iree_host_size_t launch_count,
    const iree_hal_streaming_kernel_launch_t* launches);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_EXPERIMENTAL_STREAMING_STREAM_H_
