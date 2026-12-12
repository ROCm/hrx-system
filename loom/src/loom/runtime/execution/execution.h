// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_EXECUTION_EXECUTION_H_
#define LOOM_RUNTIME_EXECUTION_EXECUTION_H_

#include "loom/runtime/execution/queues.h"
#include "loom/runtime/execution/workspace.h"

#ifdef __cplusplus
extern "C" {
#endif

// Ordered model work with an independent feedback branch. Commands and input
// transfers serialize scratch reuse across the exact queues. Feedback waits
// on its producer and previous feedback, but never orders later model work.
// Neither queue order nor buffer aliasing establishes dependencies implicitly.
// A submission lock protects timeline assignment and enqueue as one operation.
// Completion values belong to this object and the method's named timeline.
typedef struct loom_runtime_execution_t loom_runtime_execution_t;

// Acquires a cold model queue binding and retains the shared workspace. Binding
// may acquire an additional exact dispatch queue or wait for a previously
// returned generation to retire; request submission does neither. The queue
// owner serializes binding; final releases may occur on other threads. Both
// selected families must be admitted by the workspace's backing scope. Other
// domains may use different devices in that scope.
// The queues' device belongs to the workspace's live group, whose lifetime
// encloses the execution domain and all its work. The binding returns only
// when the last execution reference is released, including constructor failure.
iree_status_t loom_runtime_execution_create(
    loom_runtime_execution_queues_t* queues,
    loom_runtime_workspace_t* workspace, iree_allocator_t host_allocator,
    loom_runtime_execution_t** out_execution);

// Retains the execution domain. NULL is accepted.
void loom_runtime_execution_retain(loom_runtime_execution_t* execution);

// Releases ownership without an implicit host wait. The owner first retires
// all model-visible consumers and observes their terminal outcome. Raw
// allocation/deallocation bookkeeping can remain pending: it contains no model
// payloads and stays owned by the shared workspace. External buffers and host
// payloads require their own retirement when not covered by execution_alloca.
// NULL is accepted.
void loom_runtime_execution_release(loom_runtime_execution_t* execution);

// Borrows the immutable family of this domain's dispatch queue. Its timestamp
// frequency and valid-bit width describe all samples captured on the work
// timeline. The family remains live through execution release.
const iree_hal_queue_family_t* loom_runtime_execution_dispatch_family(
    const loom_runtime_execution_t* execution);

// Borrows the immutable transfer family for qualifying shared buffer access.
// The family remains live through execution release.
const iree_hal_queue_family_t* loom_runtime_execution_transfer_family(
    const loom_runtime_execution_t* execution);

// Terminal model-consumer observation, independent of semaphore readiness.
// Stop submissions, attach the nonblocking wake, release caller-owned views,
// and query is_retired. A callback only schedules the owner, never reenters
// this object or tears down resources. Detaching joins its final payload
// access. This covers roots returned by execution_alloca and their dependent
// views; weights and other externally owned buffers have their own retirement
// scopes. Raw alloca/dealloca bookkeeping may outlive the model at the shared
// workspace.
void loom_runtime_execution_set_retirement_observer(
    loom_runtime_execution_t* execution, void (*wake)(void* user_data),
    void* user_data);
bool loom_runtime_execution_is_retired(loom_runtime_execution_t* execution);

// Registers an actual allocation requirement before submitting work. Grows the
// shared pool's slab geometry without draining any domain or committing device
// memory; later allocations back that full geometry. Use reflected command
// workspace or prepared input/output extents, not admission ceilings. Existing
// roots retain their original pool through queue retirement.
iree_status_t loom_runtime_execution_reserve_workspace(
    loom_runtime_execution_t* execution, iree_device_size_t length,
    iree_device_size_t alignment);

// Enqueues one all-or-nothing workspace allocation batch on the work timeline.
// The caller owns each returned tracked view and orders its consumers through
// this domain. Buffers required together at this boundary belong in one batch;
// a capacity wait cannot hold only a prefix of that allocation transaction.
// Work-only storage can enqueue execution_dealloca for early ordered reuse.
// Storage escaping onto feedback or another consumer instead remains allocated
// until its final queue/caller borrow retires. Release tracked views before
// draining the domain. The shared workspace separately retains the original
// roots and source pool. A failed view allocation after accepted alloca leaves
// every output NULL, but the accepted timeline and allocation bookkeeping
// remain protected. Count must be nonzero.
iree_status_t loom_runtime_execution_alloca(
    loom_runtime_execution_t* execution, iree_host_size_t count,
    const iree_hal_pool_reservation_request_t* requests,
    iree_hal_buffer_t** out_buffers);

// Enqueues a batch from caller-selected persistent storage on the work
// timeline. The caller owns each returned buffer. The shared workspace captures
// the raw roots and their source pool through final queue/buffer retirement,
// including early failed readiness, in a storage scope that does not affect
// workspace idle expiry. Subsequent domain work observes backing readiness.
// Model-specific retirement tracking wraps these buffers separately.
iree_status_t loom_runtime_execution_alloca_from_pool(
    loom_runtime_execution_t* execution, iree_hal_pool_t* pool,
    iree_host_size_t count, const iree_hal_pool_reservation_request_t* requests,
    iree_hal_buffer_t** out_buffers);

// Enqueues release after all preceding accepted work. Caller ownership is not
// consumed. A synchronous rejection leaves the allocation live until its final
// queue/caller release; it does not tear down shared queues or pools.
iree_status_t loom_runtime_execution_dealloca(
    loom_runtime_execution_t* execution, iree_hal_buffer_t* buffer,
    uint64_t* out_value);

// Coherent snapshot of accepted work/feedback frontiers. Semaphores are
// borrowed through execution release. Owners may register asynchronous ANY/ALL
// waits on these values; subsequent submissions do not change this snapshot.
// Failure readiness is not proof that queue-captured buffers have retired.
typedef struct loom_runtime_execution_frontier_t {
  // Model work followed by its independent host feedback branch.
  iree_hal_semaphore_t* semaphores[2];
  // Selected accepted submission on each corresponding branch.
  uint64_t values[2];
} loom_runtime_execution_frontier_t;

loom_runtime_execution_frontier_t loom_runtime_execution_frontier(
    loom_runtime_execution_t* execution);

// Snapshots the latest accepted allocation on the work timeline. Successful
// readiness establishes backing for that allocation and every earlier one,
// including persistent storage. Later commands and feedback do not extend it.
// Semaphores remain borrowed through execution release, as above. Rejected
// allocations never advance this value; accepted allocations do even if later
// host view tracking fails. This is readiness, not buffer retirement.
loom_runtime_execution_frontier_t loom_runtime_execution_allocation_frontier(
    loom_runtime_execution_t* execution);

// Imports external dependencies into the model timeline without a host wait.
// Used at cross-domain boundaries such as parameter activation and composed
// model stages. Subsequent model work depends on both prior work and waits.
// Semaphore storage is borrowed only during this call; HAL retains handles.
iree_status_t loom_runtime_execution_barrier(
    loom_runtime_execution_t* execution, iree_hal_semaphore_list_t waits);

// Enqueues reusable commands. HAL captures the binding table and retains its
// buffers before returning; the table itself may immediately be reused.
// Success returns an accepted submission value, not a completed result.
iree_status_t loom_runtime_execution_execute(
    loom_runtime_execution_t* execution,
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_buffer_binding_table_t bindings, uint64_t* out_value);

// Enqueues a raw 64-bit queue-clock capture after preceding accepted work.
// HAL retains the target through terminal completion. The aligned destination
// must permit an 8-byte TRANSFER_TARGET write. Subsequent work and feedback
// observe the capture through the ordinary execution timelines and visibility
// rules; this does not wait on the host. Success returns an accepted work
// value, not the captured tick. The caller keeps each sample unchanged until
// all its readers retire, independently of later work or other sample slots.
iree_status_t loom_runtime_execution_timestamp(
    loom_runtime_execution_t* execution, iree_hal_buffer_t* target,
    iree_device_size_t offset, uint64_t* out_value);

// Enqueues a buffer-only native stage without a command buffer. The executable
// belongs to the exact dispatch queue family. HAL captures bindings and retains
// the executable and buffers until terminal completion; no host wait occurs.
iree_status_t loom_runtime_execution_dispatch(
    loom_runtime_execution_t* execution, iree_hal_executable_t* executable,
    iree_hal_executable_function_t function, iree_hal_dispatch_config_t config,
    iree_hal_buffer_ref_list_t bindings, uint64_t* out_value);

// Enqueues one transfer batch on the work timeline. UPDATE captures its source
// before return. Small control batches also capture UPLOAD sources. Callers
// supplying UPLOAD keep the source readable through completion to admit bulk
// borrowing. DOWNLOAD destinations remain borrowed through completion.
iree_status_t loom_runtime_execution_transfer(
    loom_runtime_execution_t* execution, iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations, uint64_t* out_value);

// Enqueues feedback downloads after all preceding accepted work and feedback.
// Returns a feedback completion, without advancing the model work timeline.
// Operations must be downloads; host destinations remain borrowed and device
// sources must not be overwritten until this completion retires. Independent
// later commands may read the same sources or consume other model state.
iree_status_t loom_runtime_execution_feedback(
    loom_runtime_execution_t* execution, iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations, uint64_t* out_value);

// Waits for a command/input-transfer value and propagates failure.
iree_status_t loom_runtime_execution_wait(loom_runtime_execution_t* execution,
                                          uint64_t value);

// Waits for a feedback value and propagates failure. This does not join work
// submitted after the feedback fork.
iree_status_t loom_runtime_execution_feedback_wait(
    loom_runtime_execution_t* execution, uint64_t value);

// Joins both accepted frontiers and their failures. A synchronous rejection
// never advances either frontier to an unsignaled value. A failed semaphore is
// not proof of final queue resource retirement; terminal owners also join their
// tracked buffer views before freeing borrowed payloads or virtual mappings.
// Model-visible workspace views are joined after all callers release them;
// raw allocation bookkeeping transfers on release to the shared workspace.
iree_status_t loom_runtime_execution_drain(loom_runtime_execution_t* execution);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_EXECUTION_EXECUTION_H_
