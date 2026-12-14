// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_PARAMETER_WEIGHTS_H_
#define LOOM_RUNTIME_PARAMETER_WEIGHTS_H_

#include "loom/runtime/execution/execution.h"
#include "loom/runtime/execution/workspace.h"
#include "loom/runtime/parameter/activity.h"
#include "loom/runtime/parameter/sources.h"
#include "loom/runtime/program/jit.h"
#include "loom/runtime/program/preparation.h"
#include "loom/runtime/storage/memory.h"

#ifdef __cplusplus
extern "C" {
#endif

// One compiled parameter root selected from a checkpoint domain.
typedef struct loom_runtime_weight_root_t {
  // Borrowed command reflection, valid throughout plan creation.
  const loom_cmd_program_t* program;
  // Selected root's placement requirement from program reflection.
  loom_cmd_program_parameter_root_t root;
  // Initially null output slot. A populated slot owns one reference, including
  // on failure; the model releases it during teardown.
  iree_hal_buffer_t** buffer;
} loom_runtime_weight_root_t;

// Retained checkpoint, placement, and source preparation plan. A single owner
// serializes activation/deactivation with all consuming models. Device, queues,
// and optional physical pool outlive this object. The plan owns its resolved
// parameter keys and preparations independently of the compiler.
typedef struct loom_runtime_weights_t loom_runtime_weights_t;

// Resolves final weight roots on the serialized pool owner, without waiting,
// indexing files, or compiling source. The first shared_root_count roots have
// identical parameter placement and share one retained view. Zero shared roots
// is valid. Complete roots are placed before contained views, independently of
// caller order. Roots in one checkpoint domain either contain only new tensors
// or are compatible subviews of one complete root. Conflicting placement and
// partial overlaps are rejected before storage allocation or I/O. Only selected
// roots are populated; other roots of their programs are untouched. Each output
// slot is initially null.
//
// A call covers one checkpoint domain. Sharing and key identity are scoped to
// that call. A command using base and adapter checkpoints supplies its selected
// roots in separate calls, then records with both populated slots. The same
// tensor name in distinct checkpoint domains does not imply shared storage.
//
// With pool, roots have stable virtual addresses and start without physical
// backing. geometry is the device's qualified weight replacement geometry.
// A NULL pool selects explicitly fixed storage (including device ASAN use);
// deactivation is unavailable in that mode. Fixed roots use one queued
// allocation batch. Source preparation joins its readiness before consumer
// commands can be recorded, and activation imports it before file reads.
// Successful source preparation is required before activation, and activation
// before any consumer executes.
// storage_pool supplies fixed roots, is qualified for dispatch and transfer,
// and outlives the plan and every resolved root. workspace supplies bounded
// transient staging for out-of-place preparation and outlives the plan.
// An optional arena supplies independently owned ranges within one shared
// address interval instead of separate reservations. It belongs to pool and
// outlives the plan and every resolved root. Layout and source preparation are
// unchanged; the plan owns only its ranges' backing and accounting.
// Arena-backed plans complete deactivation after their consumers retire and
// before freeing the plan. Shared workers advance this release asynchronously;
// terminal native-target failure instead requires arena-owner checked detach.
//
// On failure both populated root slots and a non-NULL *out_weights remain
// caller-owned for teardown. Release consumer commands and root slots before
// destroying this plan.
iree_status_t loom_runtime_weights_allocate(
    iree_hal_device_t* device, iree_hal_queue_t* transfer,
    iree_hal_queue_t* dispatch, iree_hal_pool_t* storage_pool,
    loom_runtime_memory_pool_t* pool, loom_runtime_memory_geometry_t geometry,
    loom_runtime_memory_arena_t* arena, loom_runtime_workspace_t* workspace,
    iree_host_size_t shared_root_count, iree_host_size_t root_count,
    const loom_runtime_weight_root_t* roots, iree_allocator_t host_allocator,
    loom_runtime_weights_t** out_weights);

// Binds the same immutable checkpoint recipes in dispatch-visible host RAM.
// The domain stays installed through device eviction. Registration release
// retires the buffers and their host pool together. Partial results follow
// the ownership rules of loom_runtime_weights_allocate.
iree_status_t loom_runtime_weights_allocate_host(
    iree_hal_device_group_t* group, iree_hal_queue_t* transfer,
    iree_hal_queue_t* dispatch, loom_runtime_workspace_t* workspace,
    iree_host_size_t shared_root_count, iree_host_size_t root_count,
    const loom_runtime_weight_root_t* roots, iree_allocator_t host_allocator,
    loom_runtime_weights_t** out_weights);

// Total bytes of distinct fixed host roots, excluding subviews and slab
// padding. Read once at registration. Elastic device usage is tracked
// separately through loom_runtime_weights_statistics.
uint64_t loom_runtime_weights_host_bytes(const loom_runtime_weights_t* weights);

// Folds the missing backing of unique roots, excluding accepted commitments.
// Shared root bindings contribute once; fixed backing has no elastic demand.
loom_runtime_memory_demand_t loom_runtime_weights_missing_demand(
    const loom_runtime_weights_t* weights);

// Receives terminal source preparation and fixed-root allocation status.
// All preparation tasks/compiler accesses have retired before this callback,
// which runs on the completing task or allocation publication path.
// Successful completion permits reusable command recording with the roots.
// Pool mutation and activation return to the serialized model owner.
typedef void (*loom_runtime_weights_completion_fn_t)(void* user_data,
                                                     iree_status_t status);

// Exclusively prepares a newly created plan without mutating its pool or
// submitting device work. CPU source policy and native compilation
// run on the shared host. Payload reads wait for activation; open checkpoint
// handles and recorded preparers remain cached, not a second weight copy.
//
// indexed_sources retains the already opened immutable source catalog. The
// declaration maps policy-local inputs to its source ordinals. Source indexes
// and imported-file caches are shared, while each plan owns its input recipes.
// The declaration's policy uses the source environment's package when present;
// absolute paths name server-local files. The environment, declaration, and
// indexed_sources are borrowed until completion; the plan retains its selected
// indexes/providers independently after preparation, not unused catalog peers.
// The policy names a text or bytecode source with the VM export:
//   prepare_weight(buffer key) -> i64 byte_length
// The key is a read-only, non-NUL-terminated tensor name. The policy declares
// at most one command through prepare.stage and its config/config_i64 imports.
// No declaration and zero byte_length preserve file bytes. Otherwise
// byte_length equals the reflected final tensor size. Checkpoint declarations
// are unavailable inside weight policies.
// The "weights" capability exposes source metadata, captures checkpoint ranges,
// and snapshots computed host buffers into input recipes (see inputs.h).
// Snapshots remain immutable after the policy VM retires and are reused on
// reactivation alongside checkpoint ranges. The "json" and "input" capabilities
// support source-owned metadata interpretation and requirements. A preparer has
// no fixed buffers or global scratch. It binds final storage alone for in-place
// preparation, or final storage followed by the captured input blob for
// out-of-place preparation. Each distinct declaration is JITed once; activation
// prepares each tensor once using bounded staging shared across tensors. The
// temporary VM policy is released before JIT.
//
// Every explicit input range and implicit source-zero read must fit its indexed
// checkpoint entry before preparation succeeds. This does not impose an
// encoding or exact-size identity check.
//
// Success accepts exclusive access to weights until completion, which may run
// before return. Independent compilations may share jit; policy evidence is
// accumulated privately and merged through its report lock. The caller keeps
// both, declaration, and user_data alive through that callback. The host also
// supplies activation tasks and outlives the plan. Rejection owes no callback.
// Preparation is attempted once per plan; failure returns ownership for
// destruction, not activation.
iree_status_t loom_runtime_weights_prepare_async(
    loom_runtime_weights_t* weights, loom_runtime_host_t* host,
    loom_runtime_jit_t* jit, iree_hal_command_buffer_mode_t command_mode,
    const loom_runtime_sources_t* sources,
    const loom_runtime_preparation_parameter_t* parameter,
    loom_runtime_parameter_sources_t* indexed_sources,
    loom_runtime_weights_completion_fn_t completion, void* user_data);

// Cold outer-application join over the same preparation. Never called by a
// shared worker; live model loading consumes prepare_async completion instead.
iree_status_t loom_runtime_weights_prepare(
    loom_runtime_weights_t* weights, loom_runtime_host_t* host,
    loom_runtime_jit_t* jit, iree_hal_command_buffer_mode_t command_mode,
    const loom_runtime_sources_t* sources,
    const loom_runtime_preparation_parameter_t* parameter,
    loom_runtime_parameter_sources_t* indexed_sources);

// Borrowed placement facts retained independently of the original compiler
// product. Rows remain in construction order; index is below parameter_count.
// No source decoding, search, or allocation occurs in these queries.
iree_host_size_t loom_runtime_weights_parameter_count(
    const loom_runtime_weights_t* weights);
loom_cmd_program_parameter_t loom_runtime_weights_parameter_at(
    const loom_runtime_weights_t* weights, iree_host_size_t index);

// Complete captured-input staging allocation for one cold activation. Source
// preparation has finalized the lane geometry before this query. All tensors
// reuse these lanes; the extent is independent of tensor count. Canonical and
// in-place preparation require zero bytes. Consumers can import the final
// staging release while workers are still submitting reads and kernels.
iree_hal_pool_reservation_request_t loom_runtime_weights_activation_workspace(
    const loom_runtime_weights_t* weights);

// Priced reservation for a cold activation or the most recently collected
// live staging allocation. Host weights that remain installed across eviction
// need no new staging. Does not query device readiness.
uint64_t loom_runtime_weights_staging_bytes(
    const loom_runtime_weights_t* weights, bool cold);

// Collects captured-input workspace credit for a submitted activation without
// waiting. Returns whether deallocation is still pending, and writes retained
// credit to out_bytes. Successful completion returns zero credit. Failure
// retains credit but promises no future capacity wake; the consuming execution
// owns its error and payload retirement. Completed activations need no query.
bool loom_runtime_weights_query_activation_workspace(
    loom_runtime_weights_t* weights, uint64_t* out_bytes);

// Commits storage and streams directly into final roots through four read
// lanes. Four preparation lanes join each tensor's reads and captured inputs.
// An already active plan does not reload or prepare again. Success means
// producer acceptance, not completion or consumer ordering. Native backing
// runs on the shared cold-memory executor and gates file loading with each
// slab's readiness. Reusable tasks on the host preparation pool admit bounded
// read/preparation windows, replenished by earlier completion while later work
// remains queued. Final readiness is published before those producers start;
// their ownership retires independently of readiness failure.
// Neither native preparation nor device completion blocks the submitting
// owner. The caller pins backing until every
// consuming domain retires. A failed load is terminal: later consumers receive
// its error without replaying accepted I/O, whose ownership remains protected
// through plan destruction.
iree_status_t loom_runtime_weights_activate(loom_runtime_weights_t* weights);

// Retrieves the first available failure from submitting or streaming these
// immutable weights. Returns OK while healthy or pending. Never waits for
// activation or queries the consuming execution.
iree_status_t loom_runtime_weights_query_activation_status(
    const loom_runtime_weights_t* weights);

// Imports successfully submitted activation into a consuming execution.
// Each execution must acquire this dependency before consuming a new
// activation; already-dependent warm residencies need no call. Does not reload
// or reprepare. Rejected readiness import leaves a successfully submitted load
// active; it does not cancel or replay the producer or other consumers.
iree_status_t loom_runtime_weights_import_readiness(
    loom_runtime_weights_t* weights, loom_runtime_execution_t* execution);

// Cold outer-thread join for an activation already submitted above. Joins
// accepted read/preparation ownership even on failure. Task workers observe the
// execution frontier asynchronously instead of calling this function.
iree_status_t loom_runtime_weights_await(loom_runtime_weights_t* weights);

// Advances native backing release, preserving parameter roots and replay plans.
// Includes backing accepted by an activation whose later submission failed.
// The caller first retires all consuming work and excludes new submission.
// Activation retirement wakes its observer before native release can begin;
// the pool owner receives native completion. Repeated calls advance this
// release without resubmitting accepted work. Retained mutable state is
// independent. Reactivation requires terminal completion. Retirement joins
// pending release.
iree_status_t loom_runtime_weights_deactivate(loom_runtime_weights_t* weights,
                                              bool* out_complete);

// Cold outer-thread deactivation, including activation ownership and native
// unmapping. Producer readiness errors belong to their consumers and do not
// prevent releasing that model's backing. Shared task workers use deactivate
// and the owner wake instead of waiting here.
iree_status_t loom_runtime_weights_deactivate_wait(
    loom_runtime_weights_t* weights);

// Observes activation ownership independently of final model retirement. The
// exclusive residency owner attaches before activation and keeps the observer
// through every accepted release. NULL wake detaches and joins payload access.
// The callback only schedules an owner turn and must not reenter the plan.
void loom_runtime_weights_set_activation_observer(
    loom_runtime_weights_t* weights, loom_runtime_wake_callback_t observer);

// Collects completed native activation records on the serialized owner and
// reports parameter accounting, separate from state sharing the physical pool.
// Fixed storage reports zero virtual-pool statistics.
loom_runtime_storage_statistics_t loom_runtime_weights_statistics(
    loom_runtime_weights_t* weights);

// Copies already-published reservation accounting without collecting native
// operations. Admission can combine multiple plans and the shared range ledger
// in one owner snapshot; callbacks do not mutate any of these counters.
loom_runtime_storage_usage_t loom_runtime_weights_memory_usage(
    const loom_runtime_weights_t* weights);

// Copies cumulative submission counters on the serialized activation owner.
loom_runtime_parameter_activity_t loom_runtime_weights_activity(
    const loom_runtime_weights_t* weights);

// Observes final ownership of both parameter consumers and activation I/O.
// The serialized owner stops new activation/submission, attaches the wake,
// releases cached commands/root references, then queries is_retired. The wake
// only schedules an owner turn; it may not reenter the plan or tear down state.
// NULL detaches and joins the callback's final payload access. A NULL plan is
// already retired and accepts observer/await operations as no-ops.
void loom_runtime_weights_set_retirement_observer(
    loom_runtime_weights_t* weights, void (*wake)(void* user_data),
    void* user_data);
bool loom_runtime_weights_is_retired(loom_runtime_weights_t* weights);

// Cold outer-thread join of the ownership above, independent of readiness.
// Live owners use the wake and query instead of waiting on a shared worker.
// Cold workspace progress failures return only after all views have retired.
iree_status_t loom_runtime_weights_await_retirement(
    loom_runtime_weights_t* weights);

// Destruction after is_retired or await_retirement proved every consumer and
// activation view retired. Native unmapping/release is synchronous; no queue or
// callback completion is waited on here. A platform cleanup failure preserves
// the plan and outstanding reservations. NULL is accepted.
iree_status_t loom_runtime_weights_free(loom_runtime_weights_t* weights);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_PARAMETER_WEIGHTS_H_
