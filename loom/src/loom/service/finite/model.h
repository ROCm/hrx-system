// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVICE_FINITE_MODEL_H_
#define LOOM_SERVICE_FINITE_MODEL_H_

#include "iree/tokenizer/tokenizer.h"
#include "iree/vm/buffer.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/program/compilation.h"
#include "loom/runtime/program/sources.h"
#include "loom/service/execution_reconfiguration.h"
#include "loom/service/finite/generator.h"
#include "loom/service/finite/result.h"
#include "loom/service/prepared_request.h"

#ifdef __cplusplus
extern "C" {
#endif

// One cached source program for finite vector-producing invocations. Calls are
// serialized by its service; independent requests are data, not VM processes.
typedef struct loom_service_finite_model_t loom_service_finite_model_t;

// Borrows this source model's producer operations. The model outlives the
// service and its accepted CPU/device captures.
loom_service_finite_generator_t loom_service_finite_model_generator(
    loom_service_finite_model_t* model);

// Replaces command/direct execution over the same prepared parameters and VM
// packet contract. A prepared batch retains the generation it captured;
// selection at an owner boundary affects subsequent batches only.
loom_service_execution_update_t loom_service_finite_model_execution_update(
    loom_service_finite_model_t* model);

// Base alignment guaranteed for the source program's device input/output
// packets. Interior records retain their source-defined alignment.
#define LOOM_SERVICE_FINITE_BUFFER_ALIGNMENT 16

typedef struct loom_service_finite_model_options_t {
  // Explicit program inputs and local base, borrowed through load completion.
  loom_runtime_sources_t sources;
  // Asset directory interpreted by the cold source program.
  iree_string_view_t asset_directory;
  // Source-owned JSON object configuring capacity and model policy.
  iree_string_view_t options;
  // Bounded idle reuse of source-declared request executables.
  loom_runtime_variant_cache_options_t specialization_cache;
} loom_service_finite_model_options_t;

// Owner-driven preparation. Private CPU/JIT work runs on the shared host;
// advance alone binds shared memory, residency and runtime capabilities.
typedef struct loom_service_finite_load_t loom_service_finite_load_t;

// Called after accepted preparation work retires. May only notify/schedule
// the serialized owner; it must not call back into the load or block. Payload
// and borrowed device/options remain live through the load's terminal advance.
typedef void (*loom_service_finite_load_wake_fn_t)(void* user_data);

// Allocates an unstarted operation without model storage reservation, source
// I/O or work submission. Options' views are borrowed, not copied. A registered
// but drained deployment can defer creating this operation altogether. Device
// and pool are separate borrowed bindings; the pool's complete access scope
// includes the device's execution and transfer families.
iree_status_t loom_service_finite_load_allocate(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_service_finite_model_options_t* options,
    loom_service_finite_load_wake_fn_t wake, void* user_data,
    iree_allocator_t host_allocator, loom_service_finite_load_t** out_load);

enum loom_service_finite_load_flag_bits_e {
  // Stops subsequent phases, retiring any accepted CPU/JIT work before the
  // terminal CANCELLED result. No callback tears down shared resources.
  LOOM_SERVICE_FINITE_LOAD_FLAG_CANCEL = 1u << 0,
};
typedef uint32_t loom_service_finite_load_flags_t;

// Serialized pool-owner turn. Never waits for tasks or device work. After a
// nonterminal result, wake schedules another turn. A terminal result transfers
// exclusive access to the owner, including on failure; no callbacks remain.
// Call until *out_complete, then inspect evidence and take or destroy the load.
iree_status_t loom_service_finite_load_advance(
    loom_service_finite_load_t* load, loom_service_finite_load_flags_t flags,
    bool* out_complete);

// Terminal-only queries. Evidence is borrowed until take_model or destruction;
// take_model transfers a successfully prepared, still-unactivated model.
const loom_runtime_compilation_report_t* loom_service_finite_load_report(
    const loom_service_finite_load_t* load);
loom_service_finite_model_t* loom_service_finite_load_take_model(
    loom_service_finite_load_t* load);

// Destroys a terminal operation and any untaken model after advance has joined
// accepted preparation work, including backing allocation and failed-load
// retirement. A platform release failure preserves the operation and remaining
// ownership.
iree_status_t loom_service_finite_load_free(loom_service_finite_load_t* load);

// Source ABI (all metadata integers and F32 results are little-endian):
// prepare.loom: prepare(asset_root, options: buffer) ->
//   (batch_units, upload_capacity, output_capacity, result_capacity: i64,
//    tokenizer_asset, name, state: buffer).
// control.loom:
//   prepare_request(state, input: buffer) -> (request_state: buffer, units,
//   tag: i64)
//   prepare_batch(state, stage_tags: buffer, batch: ptr<finite.batch>) ->
//     (stage: i32, payload, result_plan: buffer)
//   collect_batch(state: buffer, batch: ptr<finite.batch>)
//   run(state: buffer, stage: i32, input, output: hal.buffer,
//       batch: ptr<finite.batch>)
// Cold prepare imports declare command or direct-dispatch stages and their
// configuration. Command stages can also declare checkpoint parameter domains.
// prepare_batch may use the same stage/config imports to declare request
// executables, with ordinals following the cold table. Explicit checkpoint
// declarations reuse retained placement or prepare independent banks on demand;
// omitted declarations preserve the cold checkpoint layout.
// Tokenizer asset is relative to asset_root; empty omits tokenization support.
// Model state is shared across serialized calls; request state retains its
// identity until that request ends. Positive units bound the next epoch; equal
// tags permit batching. The finite module exposes stable members without
// copying their state. Source may explicitly call finite.batch_pack for the
// ordinary [offset, length] directory followed by concatenated states.
// Successful device readiness authorizes collect_batch to commit progress and
// publish next offers. Each epoch can publish an ordered prefix of the
// remaining rows. Zero units finishes a member and requires all remaining rows;
// positive units leave at least one row for a later epoch. Completed rows
// retain independent storage while the source releases and reuses its numerical
// cohort scratch. An empty output alone does not finish work. Both stage kinds
// have input/output roots followed by cold-declared retained storage roots.
// Input/output are aligned to LOOM_SERVICE_FINITE_BUFFER_ALIGNMENT. Commands
// may additionally have compiler-reflected private workspace; direct stages use
// their compiled launch configuration without a command buffer or runner
// workspace. Command stages declared by one request share a parameter binding
// map; retained request choices can bind different checkpoint banks. Direct
// stages have no checkpoint parameters. Source run uses runner.execute_N with
// every declared root and publishes device results. Native consumers choose
// whether to compose device work or explicitly download a host snapshot. Cold
// prepare may call prepare.memory_forecast(root) to select a synchronous
// control entry with signature (state, ranges, descriptors: buffer) ->
// (private_peak, retained, expanded: i64). It forecasts the complete descriptor
// set across all producer cohorts, before pixel decoding or device work. The
// consumer defines descriptor contents; ranges use the same offset/length pairs
// as finite.batch_pack. Values are trusted byte estimates, not limits checked
// against later compilation or allocation. Negative values are invalid. The
// cold outer-application constructor drives the same asynchronous load and
// joins it outside the shared worker pool. Creation indexes weights without
// loading them. The shared device outlives this model. Failure releases partial
// ownership and leaves *out_model NULL. Compilation evidence is available
// through load_report; this wrapper performs no process-global output. Live
// owners use load_advance instead.
iree_status_t loom_service_finite_model_allocate(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_service_finite_model_options_t* options,
    iree_allocator_t host_allocator, loom_service_finite_model_t** out_model);

// Begins irreversible removal after service CPU tasks, waits and external
// tokenizer borrowers retire. No further invocation/admission is allowed.
// Attaches nonblocking ownership wakes before releasing cached VM/command/root
// consumers. Payloads and residency protection remain until actual
// queue ownership retires, independently of success/failure readiness. The wake
// only schedules the serialized owner; it must not reenter or destroy
// resources.
void loom_service_finite_model_retire(loom_service_finite_model_t* model,
                                      void (*wake)(void* user_data),
                                      void* user_data);

// Query after retire. A true result authorizes free_retired; no device wait,
// new submission or retry is needed. NULL is already retired.
bool loom_service_finite_model_is_retired(loom_service_finite_model_t* model);

// Final owner-side destruction after is_retired. Never waits for worker/device
// work. On platform cleanup failure the model and remaining reservations stay
// owned by the caller; otherwise the model is consumed. NULL is accepted.
iree_status_t loom_service_finite_model_free_retired(
    loom_service_finite_model_t* model);

// Cold outer-owner teardown after service CPU tasks and waits retire. Begins
// retirement and joins actual queue ownership before free_retired. Live
// model removal uses the wake/query path instead of blocking a shared worker.
iree_status_t loom_service_finite_model_free(
    loom_service_finite_model_t* model);

uint64_t loom_service_finite_model_batch_limit(
    const loom_service_finite_model_t* model);
// Source-declared maximum upload extent, independent of prepared host packets.
iree_host_size_t loom_service_finite_model_input_capacity(
    const loom_service_finite_model_t* model);
const iree_tokenizer_t* loom_service_finite_model_tokenizer(
    const loom_service_finite_model_t* model);
loom_runtime_residency_t* loom_service_finite_model_residency(
    const loom_service_finite_model_t* model);

// Source-owned forecast for producing one complete logical request, possibly
// through several cohorts. Estimates exclude unrelated peers and host storage.
typedef struct loom_service_finite_memory_forecast_t {
  // Peak producer parameters, activation staging, input, and private workspace;
  // excludes outputs accounted by retained_bytes.
  uint64_t private_peak_bytes;
  // Aggregate output backing retained until downstream consumption. Counts
  // complete cohort roots, including padding and shared peer rows when needed.
  uint64_t retained_bytes;
  // Total expanded feature storage if every output row is gathered separately,
  // including 16-byte row alignment. Aliases need not occupy distinct backing
  // in retained_bytes; source-private metadata stays on the host.
  uint64_t expanded_bytes;
} loom_service_finite_memory_forecast_t;

// Whether cold source preparation declared the optional forecast entry.
bool loom_service_finite_model_has_memory_forecast(
    const loom_service_finite_model_t* model);

// Configured physical ceiling, not current native availability. UINT64_MAX
// denotes an unbounded domain. Immutable and safe for a CPU planning loan.
uint64_t loom_service_finite_model_memory_limit(
    const loom_service_finite_model_t* model);

// CPU-only source invocation, serialized with this model's other calls. Borrows
// descriptor buffers through return and submits no device work. A missing
// declaration reports UNIMPLEMENTED rather than inventing a bound. Source
// failures and invalid estimates leave the output zeroed.
iree_status_t loom_service_finite_model_forecast_memory(
    loom_service_finite_model_t* model, iree_vm_buffer_t* ranges,
    iree_vm_buffer_t* descriptors,
    loom_service_finite_memory_forecast_t* out_forecast);

// Model-wide checkpoint accounting and policy, including idle cached banks.
loom_runtime_residency_snapshot_t loom_service_finite_model_parameters(
    const loom_service_finite_model_t* model);
void loom_service_finite_model_set_pinned(loom_service_finite_model_t* model,
                                          bool pinned);
iree_status_t loom_service_finite_model_deactivate(
    loom_service_finite_model_t* model, bool* out_complete);
// Owner-side idle retirement; native failures retain ownership for teardown.
iree_status_t loom_service_finite_model_query_status(
    loom_service_finite_model_t* model);
bool loom_service_finite_model_is_pending(
    const loom_service_finite_model_t* model);

// CPU-only calls, serialized with other model calls; suitable for finite task
// processes. Source input.require failures transfer through out_rejection while
// the function returns OK; terminal VM/host failures return through the
// function result. Preparation does not acquire residency or submit device
// work. Successful requests are retained by their owner while admission waits,
// without repeated preparation.
iree_status_t loom_service_finite_model_prepare_request(
    loom_service_finite_model_t* model, iree_vm_buffer_t* input,
    loom_service_prepared_request_t* out_prepared,
    loom_service_input_rejection_t* out_rejection);

// Reserves source-requested retained capacity before cohort selection. A
// capacity miss leaves the request pending while admitted continuations run.
iree_status_t loom_service_finite_model_try_admit_request(
    loom_service_finite_model_t* model,
    loom_service_prepared_request_t* request, bool* out_acquired,
    loom_service_input_rejection_t* out_rejection);
uint64_t loom_service_finite_model_capacity_generation(
    loom_service_finite_model_t* model);

// Builds one retained cohort from prepared requests in stable client order.
// expected_rows is protocol-derived, one count per request. The source result
// plan is checked once at this boundary: header [device_output_bytes,
// result_bytes, request_count, row_count], request records
// [first_row, row_count, input_tokens], then rows [byte_offset, f32_count].
// Device extent may exceed the live result prefix; it is never inferred from
// rows. A prior cohort must have been released. Failure leaves no prepared
// cohort.
iree_status_t loom_service_finite_model_prepare_batch(
    loom_service_finite_model_t* model, iree_host_size_t count,
    loom_service_prepared_request_t* requests,
    const iree_host_size_t* expected_rows);

// CPU-only collection after successful device readiness, including cancelled
// members in their original order. Commits source state and replaces next-work
// offers. Failure retains the submitted payload for normal model retirement.
iree_status_t loom_service_finite_model_collect_batch(
    loom_service_finite_model_t* model, iree_host_size_t count,
    loom_service_prepared_request_t* requests,
    const loom_service_finite_result_t* result);

// Wake-only observer for request compilation and retained-capacity return.
// Installed before advance_batch or admission; detachment joins callbacks.
void loom_service_finite_model_set_observer(
    loom_service_finite_model_t* model, loom_runtime_wake_callback_t observer);

// Resolves and binds the prepared batch's captured executable choice before
// parameter admission. A cache miss compiles asynchronously and wakes the
// owner. Call again until the result is complete, including after cancellation.
// Rejection permits release_batch and leaves the model reusable; function
// failure identifies shared model failure. Successful completion without
// cancellation permits admission/submit. No worker/device wait or checkpoint
// admission occurs here.
iree_status_t loom_service_finite_model_advance_batch(
    loom_service_finite_model_t* model,
    loom_service_specialization_flags_t flags,
    loom_service_specialization_result_t* out_result);

// Scheduler-only submission after residency_try_admit/acquire succeeds. Ends
// this cohort's admission interest without releasing its parameter pin.
// Acquires input/output roots from the shared queue pool, uploads and invokes
// source, then releases input after work. Success transfers a device result
// that can be composed before host completion by importing its ready frontier.
// Results retain neither model parameters nor command programs. Failure is
// terminal; payload and parameter protection remain until producer retirement.
iree_status_t loom_service_finite_model_submit(
    loom_service_finite_model_t* model,
    loom_service_finite_result_t** out_result,
    loom_runtime_execution_frontier_t* out_frontier);

// Scheduler consumes successful producer readiness, releasing the residency pin
// and uploaded payload. Independent results may remain live across subsequent
// cohorts, parameter eviction, reconfiguration, and model destruction.
void loom_service_finite_model_complete(loom_service_finite_model_t* model);

// Releases an unsubmitted cohort. Never used after
// partial submission failure, where outer teardown must join real ownership.
void loom_service_finite_model_release_batch(
    loom_service_finite_model_t* model);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // LOOM_SERVICE_FINITE_MODEL_H_
