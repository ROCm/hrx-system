// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_HOST_HOST_H_
#define LOOM_RUNTIME_HOST_HOST_H_

#include "iree/async/util/proactor_pool.h"
#include "iree/base/internal/arena.h"
#include "iree/base/threading/affinity.h"
#include "iree/hal/api.h"
#include "iree/task/executor.h"
#include "loom/runtime/wake.h"
#include "loomc/target.h"
#include "loomc/task.h"
#include "loomc/task_pool.h"
#include "loomc/workspace.h"

#ifdef __cplusplus
extern "C" {
#endif

// Application-owned CPU workers and asynchronous I/O infrastructure. Devices,
// compiler queues, media jobs and scheduler processes share this host; models
// never create private worker populations. Devices retain the host. Callers
// retire all attached work before releasing its final owner.
typedef struct loom_runtime_host_t loom_runtime_host_t;

struct loomc_iree_hal_target_provider_t;
struct loom_runtime_native_cache_t;

// Creates one immutable compiler target environment for an application host.
typedef loomc_status_t(
    LOOMC_API_PTR* loom_runtime_target_environment_create_fn_t)(
    loomc_allocator_t allocator,
    loomc_target_environment_t** out_target_environment);

// Application-global compiler target composition. The environment factory and
// provider descriptors are process-lifetime functions/data from linked LoomC
// target leaves. The host composes the supplied packages with VM preparation
// support, owns the resulting environment, and copies the provider pointer
// list. Device-only hosts may omit this configuration.
typedef struct loom_runtime_compiler_options_t {
  // Factory for the linked native compiler packages; VM support is added once.
  loom_runtime_target_environment_create_fn_t target_environment_create;
  // Ordered HAL target routes borrowed for host creation.
  const struct loomc_iree_hal_target_provider_t* const* target_providers;
  // Number of entries in target_providers.
  iree_host_size_t target_provider_count;
  // Optional immutable environment already composed by an embedding tool,
  // including VM support. Mutually exclusive with target_environment_create.
  // Retained by the host; the caller may release its reference after creation.
  loomc_target_environment_t* target_environment;
} loom_runtime_compiler_options_t;

// Creates up to worker_count physical-core workers with compiler-sized stacks.
// Worker count must be positive. Proactors are created lazily per NUMA node
// with CPUs in the host's processor budget. Physical memory topology remains
// independent of this execution-resource selection.
// The host always owns a task driver backed by this exact executor; that
// runtime capability is independent of optional native x86 compiler support.
// compiler_options may be NULL when the host will never compile model sources.
// processor_set bounds the shared Task and I/O workers by native CPU ID. It is
// borrowed only through creation; the host's proactor pool retains a copy for
// later I/O entry creation. NULL captures the constructing thread's effective
// affinity once on Linux/Android; other platforms use their default placement
// policy. An explicit empty set is an error. An explicit budget permits
// creation from a thread already pinned more narrowly.
iree_status_t loom_runtime_host_create(
    iree_host_size_t worker_count,
    const iree_thread_affinity_set_t* processor_set,
    const loom_runtime_compiler_options_t* compiler_options,
    iree_allocator_t host_allocator, loom_runtime_host_t** out_host);

// Releases I/O infrastructure and joins the final executor owner. This is an
// outer application teardown operation, never a task or completion callback.
// All dependent operations have already retired. NULL is permitted.
void loom_runtime_host_release(loom_runtime_host_t* host);

// Retains shared host resources for a dependent owner. NULL is permitted.
void loom_runtime_host_retain(loom_runtime_host_t* host);

// Borrowed interfaces valid through final host release. The task-pool adapter
// uses exactly this executor; it does not create another worker population.
iree_task_executor_t* loom_runtime_host_executor(
    const loom_runtime_host_t* host);
loomc_task_pool_t* loom_runtime_host_task_pool(const loom_runtime_host_t* host);

// Target-independent compiler scratch owned once per physical worker, shared
// across catalogs and both host queues. A compiler-enabled host is required.
// Only the task executing at worker_ordinal starts compiler operations on this
// workspace. Retained results keep their own arena blocks until release; reuse
// never recycles live results. Host teardown releases its workspace ownership.
loomc_workspace_t* loom_runtime_host_compiler_workspace(
    const loom_runtime_host_t* host, iree_host_size_t worker_ordinal);

// Returns idle compiler scratch after a preparation burst, then requests unused
// storage reclamation once from the host allocator. Active compiler operations
// and retained modules remain valid; blocks returned after a pool is trimmed
// remain available for subsequent work. Safe while other models compile.
// This is cold-path reclamation and propagates allocator control failures.
// Device-only hosts forward the allocator hint without compiler scratch.
iree_status_t loom_runtime_host_trim_compiler(loom_runtime_host_t* host);

// One caller-owned preparation observer. Registration and final detachment
// serialize with callbacks; the observer only schedules its consumer.
typedef struct loom_runtime_host_preparation_observer_t {
  // Borrowed wake target through unobserve.
  loom_runtime_wake_callback_t callback;
  // Host-owned intrusive linkage while registered.
  struct loom_runtime_host_preparation_observer_t* next;
} loom_runtime_host_preparation_observer_t;

// Nested preparation intent, shared by workflows and accepted compiler jobs.
// The caller keeps host alive and ends only after its last actual borrower.
void loom_runtime_host_preparation_begin(loom_runtime_host_t* host);
void loom_runtime_host_preparation_end(loom_runtime_host_t* host);

// Observers are stable while registered. Detachment joins the last callback.
void loom_runtime_host_observe_preparation(
    loom_runtime_host_t* host,
    loom_runtime_host_preparation_observer_t* observer);
void loom_runtime_host_unobserve_preparation(
    loom_runtime_host_t* host,
    loom_runtime_host_preparation_observer_t* observer);

// Earliest reclamation time after the last preparation ends. Infinite means
// preparation is active, another trim owns reclamation, or no new work
// occurred. timeout is nonnegative and selected by the owner's idle policy;
// an infinite duration disables automatic reclamation.
iree_time_t loom_runtime_host_compiler_idle_deadline(loom_runtime_host_t* host,
                                                     iree_duration_t timeout);

// Rechecks current host activity at execution time and claims eligible scratch
// once across independent observers. Allocation control runs outside the host
// lock. A new arrival never waits for reclamation; any later-returned scratch
// becomes eligible after that activity ends. Allocator failures return to the
// invoking owner, and are not retried until another preparation occurs.
iree_status_t loom_runtime_host_trim_compiler_idle(loom_runtime_host_t* host,
                                                   iree_duration_t timeout,
                                                   iree_time_t now);

// Shared backing for short-lived CPU work arenas. Each invocation owns its
// arena and returns its blocks after all borrowers retire. The thread-safe pool
// is shared across models and workers, and may be trimmed independently of live
// arenas. Borrowed through host release; arena-backed values must not outlive
// their invocation.
iree_arena_block_pool_t* loom_runtime_host_block_pool(
    loom_runtime_host_t* host);

// Task driver sharing the host executor, borrowed through host release.
iree_hal_driver_t* loom_runtime_host_task_driver(
    const loom_runtime_host_t* host);

// Shared compiler scheduling domain, borrowed through host release. Catalogs
// retire their own jobs, not this queue; only outer host teardown drains it.
// Worker ordinals match the shared task pool and executor.
loomc_task_sink_t loom_runtime_host_compiler_sink(
    const loom_runtime_host_t* host);

// Model preparation chains use an independent ready queue so bulk native
// compilation cannot strand the work that makes weight I/O runnable. Shares
// the same executor, worker ordinals, and retirement contract as compiler_sink;
// dependent native preparer compilation uses this sink as well.
loomc_task_sink_t loom_runtime_host_preparation_sink(
    const loom_runtime_host_t* host);

// Shared native and VM compiler environment, or NULL for a device-only host.
// Borrowed through host release. All model source catalogs use this grammar.
loomc_target_environment_t* loom_runtime_host_target_environment(
    const loom_runtime_host_t* host);

// Exact native compilation rendezvous shared by device catalogs, or NULL for
// a device-only host. The host outlives every domain, artifact, and callback.
struct loom_runtime_native_cache_t* loom_runtime_host_native_cache(
    const loom_runtime_host_t* host);

// Ordered HAL target routes paired with the host environment. Returns NULL and
// zero routes for a device-only host. The returned array is borrowed through
// host release.
const struct loomc_iree_hal_target_provider_t* const*
loom_runtime_host_target_providers(const loom_runtime_host_t* host,
                                   iree_host_size_t* out_provider_count);

iree_async_proactor_pool_t* loom_runtime_host_proactor_pool(
    const loom_runtime_host_t* host);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_HOST_HOST_H_
