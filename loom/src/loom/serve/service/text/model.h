// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_MODEL_H_
#define LOOM_SERVE_SERVICE_TEXT_MODEL_H_

#include "iree/base/api.h"
#include "iree/tokenizer/tokenizer.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/parameter/weights.h"
#include "loom/runtime/program/compilation.h"
#include "loom/runtime/program/sources.h"
#include "loom/runtime/program/variant_pool.h"
#include "loom/runtime/storage/memory.h"
#include "loom/runtime/storage/snapshot.h"
#include "loom/serve/service/text/cache_policy.h"
#include "loom/serve/service/text/capture.h"
#include "loom/serve/service/text/chat.h"
#include "loom/serve/service/text/media_input.h"
#include "loom/serve/service/text/nonspecial_tokens.h"
#include "loom/serve/service/text/warmup.h"
#include "loom/service/text/schedule.h"
#include "loomc/sanitizer.h"

#ifdef __cplusplus
extern "C" {
#endif

// One packed autoregressive model residency. A single host owner multiplexes
// retained rows through the same VM process, commands and weights. Private
// command workspace is borrowed from the explicitly bound storage pool.
// Packed epochs separate submission from successful completion; no row-local
// VM or thread is required. The owner excludes other model mutation until
// completion, but independent models may execute concurrently. Synchronous
// convenience calls join only on an outer application thread.
// This runner-private interface exposes model work and shared source policy,
// not network sessions. Input-capacity rejection submits no work. An execution
// or submission failure ends the run: destroy drains accepted work before any
// host payload is reused.
typedef struct loom_serve_text_model_t loom_serve_text_model_t;
typedef struct loom_serve_text_row_t loom_serve_text_row_t;
typedef struct loom_serve_text_checkpoint_t loom_serve_text_checkpoint_t;

// Independently JITed native stages bound to one model's original parameters.
// The author asserts that existing KV/recurrent state retains its meaning.
// Candidates retain commands and weight-root references, never weight copies.
typedef struct loom_serve_text_variant_t loom_serve_text_variant_t;

// Compiles the native providers in sources against this model's original
// stage roots/configuration. Cold preparation and warm control VM code remain
// unchanged; sources.prepare/control are not consumed. A new catalog snapshots
// native inputs independently while the model continues executing.
//
// Success accepts work and invokes completion once, possibly before return;
// rejection owes no callback. The caller retains model, sources, sanitizer and
// user_data through completion, and joins accepted jobs before model
// retirement. Independent candidates may compile concurrently on the shared
// compiler pool. No parameters are allocated, read, prepared or activated by
// this operation.
iree_status_t loom_serve_text_model_compile_variant_async(
    loom_serve_text_model_t* model, const loom_runtime_sources_t* sources,
    const loomc_sanitizer_options_t* sanitizer,
    loom_runtime_variant_completion_fn_t completion, void* user_data);

// Selects a ready same-model candidate at a completed model boundary, excluding
// concurrent VM invocation. NULL restores the initial native stages. Existing
// rows, pinned checkpoints, request policies and pending predictions survive.
// Private workspace may grow through the ordinary execution pool when its
// replacement peak fits beside accepted peers. Failure preserves current code
// and its admission allowance. Selection does not wait or copy retained state.
// The native module retains selected commands independently of variant
// lifetime.
iree_status_t loom_serve_text_model_select_variant(
    loom_serve_text_model_t* model, const loom_serve_text_variant_t* variant);

// Releases candidate code and references, including after failed compilation.
// Join candidate compilation and release every candidate before model_retire;
// candidate root references otherwise prevent parameter retirement.
void loom_serve_text_variant_free(loom_serve_text_variant_t* variant);

// Borrowed immutable terminal compilation evidence, retained with the variant.
const loom_runtime_compilation_report_t* loom_serve_text_variant_report(
    const loom_serve_text_variant_t* variant);

typedef enum loom_serve_text_mode_e {
  // Tokenizer/chat policy and optional local token prediction.
  LOOM_SERVE_TEXT_MODE_GENERATE = 0,
  // Known IDs advance retained state and produce opaque activation bytes.
  // No tokenizer, chat policy, vocabulary head, or proposal stage is required.
  LOOM_SERVE_TEXT_MODE_ENCODE = 1,
} loom_serve_text_mode_t;

// Immutable source contract selected at registration.
loom_serve_text_mode_t loom_serve_text_model_mode(
    const loom_serve_text_model_t* model);

// Source-owned known-input validation and options before row admission. Tokens
// are immutable parsed nonnegative int32 IDs; source owns their semantic
// validity. The caller exclusively borrows the model VM and receives one owned
// options reference. Source may retain body or tokens but cannot mutate
// retained row state during request preparation.
iree_status_t loom_serve_text_model_prepare_request(
    loom_serve_text_model_t* model, iree_string_view_t body,
    uint64_t request_id, iree_vm_buffer_t* tokens,
    iree_vm_buffer_t** out_options);

typedef struct loom_serve_text_options_t {
  // Source root contract and request semantics, fixed for this residency.
  loom_serve_text_mode_t mode;
  // Explicit program inputs and local base, borrowed through load completion.
  loom_runtime_sources_t sources;
  // Maximum input positions admitted in a device epoch or an isolated prefill.
  iree_host_size_t prefill_capacity;
  // Logical attention-position ceiling per row, not a pooled reservation.
  iree_host_size_t context_capacity;
  // Resolved cache addressability in token positions. The server derives this
  // from backing policy; direct internal callers may select dense addressing
  // with zero or supply a source-valid explicit test geometry. Nonzero requires
  // epochs and must be divisible by the source-declared page size. The count
  // fits signed i64 for source bootstrap; source geometry must fit UINT32_MAX
  // physical pages before native page IDs are allocated.
  iree_host_size_t pool_capacity;
  // Resident cache addressability from the shared elastic pool's physical
  // capacity and optional budget, not currently free memory. Source page
  // geometry converts this byte bound to token positions without committing
  // backing. Nonzero is mutually exclusive with pool_capacity.
  uint64_t cache_limit_bytes;
  // Maximum source-declared extent of any independently reserved cache root.
  // This is an address-space bound, independent of cache_limit_bytes' shared
  // physical backing budget. Zero leaves the source without a reservation
  // bound; production elastic pools always supply their qualified geometry.
  uint64_t cache_reservation_limit_bytes;
  // Fixed pool holding every mutable state allocation, apart from the pool
  // holding weights and command workspace. NULL keeps state in that pool.
  loom_runtime_pool_t* state_pool;
  // Bytes of state_pool this model commits when it loads. The K/V page count
  // is the largest whose state fits. Nonzero requires state_pool and is
  // mutually exclusive with pool_capacity, cache_limit_bytes and
  // cache_reservation_limit_bytes.
  uint64_t state_bytes;
  // Maximum distinct rows in a submitted epoch. Zero reserves no epoch
  // storage for a model used exclusively through its isolated row entry points.
  iree_host_size_t span_capacity;
  // Maximum proposals after an anchor. The complete verifier must fit both
  // prefill_capacity and LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS. Zero disables
  // drafting. Source preparation validates which nonzero depths it supports.
  iree_host_size_t draft_depth;
  // Device assertion classes/reporting applied to every JIT kernel pipeline.
  // Initialize structure type and size even when no checks are enabled.
  loomc_sanitizer_options_t kernel_sanitizer;
  // Parameter file indexed here and streamed on activation.
  iree_string_view_t weights_path;
  // Hugging Face tokenizer.json loaded once during creation.
  iree_string_view_t tokenizer_path;
  // JSON array of tokens the tokenizer marks special that decoded output keeps
  // as text, or empty for none. Each must exist in the tokenizer vocabulary.
  iree_string_view_t nonspecial_tokens;
  // Initial addressable resident capacity, independent of the maximum spans per
  // epoch. Service demand grows it; source-visible identities fit a positive
  // i32.
  iree_host_size_t row_count;
  // Maximum explicitly retained endpoints; zero keeps no checkpoint reserve.
  // Requires pooled execution. Source reserves reader/writer slot headroom;
  // elastic backing commits only used ranges, fixed backing reserves it all.
  iree_host_size_t checkpoint_capacity;
  // Service-owned automatic histories, additional to explicit checkpoints.
  // Zero initialization retains the exact checkpoint-only native contract.
  loom_serve_text_cache_options_t cache;
  // Opaque bootstrap JSON object interpreted by source; empty means {}.
  // Borrowed through load completion, independently of per-request options.
  iree_string_view_t options;
  // Tensor-parallel card count this residency computes one shard of. Zero and
  // one both describe a whole-model residency, which allocates every declared
  // root from its own storage owner exactly as an unsharded deployment does.
  iree_host_size_t shards;
  // Zero-based index of this residency's shard, below shards.
  iree_host_size_t shard;
  // Reserves this residency's three ring regions: the partial it publishes,
  // the one it consumes, and the ring's ordering words. All three belong to the
  // ring rather than to either shard's model, which is what removes the
  // dependency between shards - a shard adopts them instead of allocating one
  // and waiting for its peer to allocate the other.
  //
  // Called once, from a PREPARATION WORKER, as soon as the source's
  // declarations exist. It must not be called from the serialized owner turn:
  // reserving from a device pool submits a materialize transaction that needs
  // device progress, and on the owner that is the very thread which would have
  // had to make it. NULL leaves every root to this residency's own pool.
  iree_status_t (*shard_regions)(void* user_data, iree_device_size_t extent,
                                 iree_device_size_t alignment,
                                 iree_hal_buffer_t** out_published,
                                 iree_hal_buffer_t** out_consumed,
                                 iree_hal_buffer_t** out_flags);
  // Borrowed payload for the call above, outliving terminal advance.
  void* shard_user_data;
  // Two-tier home for parked row and checkpoint snapshots. An empty directory
  // keeps every parked snapshot in host memory. Strings are borrowed through
  // load completion; the store belongs to this model's shard alone.
  loom_runtime_snapshot_store_options_t spill;
} loom_serve_text_options_t;

// Cold declaration ordinals a tensor-parallel text model program publishes, in
// its own declaration order: its own partial first, then the one it consumes.
// These name that declaration order, not a storage layout. A whole-model
// program declares neither and they are never consulted.
//
// Both roots are ordinarily allocated from this residency's own storage owner
// and a copy exchange moves each shard's published partial into its
// successor's received root, which also supplies the ordering the consumer
// waits on. The received root may instead be satisfied by the predecessor's
// published region, which skips the copy and binds the peer's memory in the
// consuming dispatch; the service adopts it in that case and allocates
// nothing.
enum {
  // This shard's own partial, written here and consumed by the next shard.
  LOOM_SERVE_TEXT_SHARD_PUBLISHED_ROOT = 0,
  // The predecessor's partial, received by copy or adopted in place.
  LOOM_SERVE_TEXT_SHARD_RECEIVED_ROOT = 1,
  // The ring's whole flag reservation: one page-granular slot per shard, slot
  // i at i * LOOM_RUNTIME_POOL_FLAG_STRIDE. A card publishes its readiness in
  // its own slot and observes the slots it consumes from, so the ring
  // direction stays a property of the model program rather than of the service
  // that supplies the region. Writing another card's slot is a convention this
  // binding cannot enforce, since a slot owns a whole page.
  LOOM_SERVE_TEXT_SHARD_FLAG_ROOT = 2,
};

// Cold resolved cache counts retained independently of resident growth.
loom_serve_text_cache_selection_t loom_serve_text_model_cache_selection(
    const loom_serve_text_model_t* model);

enum loom_serve_text_span_flag_bits_e {
  // Select the next token after consuming this span. An intermediate input
  // chunk can omit this flag; its previous prediction then becomes invalid.
  LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT = 1u << 0,
  // Generate candidates on device before verification. The span reserves
  // draft_depth + 1 inputs but token_ids supplies only the pending anchor.
  // Requires SELECT and a nonzero output limit in the epoch plan.
  LOOM_SERVICE_TEXT_SPAN_FLAG_PROPOSE = 1u << 1,
};
typedef uint32_t loom_serve_text_span_flags_t;

// Number of distinct token IDs that a capable source can recognize as
// speculative-verification boundaries for one span.
enum { LOOM_SERVE_TEXT_VERIFICATION_STOP_CAPACITY = 4 };

// Per-first-span speculative-verification boundaries. The selected stop token
// remains the final pending output and is not consumed into retained model
// state. Empty records preserve ordinary greedy acceptance. Token IDs are
// distinct, nonnegative, and different from the source terminal token.
typedef struct loom_serve_text_verification_stops_t {
  // Number of active token IDs in token_ids.
  uint32_t count;
  // Fixed-capacity token IDs; entries at and beyond count are ignored.
  int32_t token_ids[LOOM_SERVE_TEXT_VERIFICATION_STOP_CAPACITY];
} loom_serve_text_verification_stops_t;

// One ready input span. Decode is an ordinary length-one span containing the
// row's previously selected token; model math does not distinguish its source.
typedef struct loom_serve_text_span_t {
  // Resident row index, independent of this span's packed activation position.
  iree_host_size_t row_index;
  // Nonempty prefix appended at the row's current consumed position.
  iree_host_size_t token_count;
  // Borrowed known IDs, copied before submission. PROPOSE supplies one anchor;
  // the remaining reserved inputs are generated and consumed on device.
  const int32_t* token_ids;
  // Output selection and optional device proposal generation for this span.
  loom_serve_text_span_flags_t flags;
  // Absolute first input in the owning request's prepared token array.
  iree_host_size_t input_offset;
  // Borrowed projected request media, or NULL for ordinary text/decode input.
  // Submission copies metadata and queue-captures device views before return.
  const loom_serve_text_media_input_t* media;
} loom_serve_text_span_t;

// A pre-issued second plan borrowing rows from the first plan. Known spans
// append new input after an unselected first chunk. Speculative spans require
// SELECT|PROPOSE and consume the first result's final prediction on device;
// their token_ids is unused. The producer compacts survivors without a host
// wait. Counts reserve input positions before EOS and output-credit filtering.
typedef struct loom_serve_text_continuation_t {
  // Nonempty subset of distinct rows present in the first plan.
  iree_host_size_t span_count;
  // Borrowed next input chunks or device-produced speculative anchors.
  const loom_serve_text_span_t* spans;
  // Zero for known input; otherwise total output credit including the first
  // plan's outputs, at least three. Device acceptance subtracts the first
  // result and continues speculation only when at least two outputs remain.
  const uint32_t* output_limits;
} loom_serve_text_continuation_t;

// Committed progress for one known or speculative span. A speculative span
// consumes its pending anchor plus matched drafts; its final output stays
// pending. Consumed and output counts therefore agree for speculative spans.
typedef struct loom_serve_text_result_t {
  // Inputs consumed into retained target and draft state.
  uint32_t consumed_count;
  // Consumed caller-supplied inputs, excluding speculative anchor/draft work.
  // This separates prompt progress when a cohort also starts generation.
  uint32_t known_count;
  // Selected output IDs, including an EOS or the first rejected replacement.
  uint32_t output_count;
  // Number of speculative verifications that advanced this span.
  uint32_t verification_count;
  // Candidates presented to the target, including rejected and lookup-supplied
  // tokens, excluding pending anchors. UINT32_MAX if the publisher performed
  // verification without reporting its candidate count.
  uint32_t proposal_count;
  // Valid prefix of output_count IDs across at most two device-fed epochs.
  int32_t tokens[LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS];
} loom_serve_text_result_t;

typedef struct loom_serve_text_metrics_t {
  // Active input tokens consumed since the last reset.
  uint64_t prefill_tokens;
  // Completed prefill invocations, including non-final chunks.
  uint64_t prefill_steps;
  // Host-observed upload, VM submission, execution and readback nanoseconds.
  iree_duration_t prefill_duration;
  // Completed decode invocations; excludes predictions made by prefill.
  uint64_t decode_steps;
  // Host-observed decode submission, execution and readback nanoseconds.
  iree_duration_t decode_duration;
} loom_serve_text_metrics_t;

// Logical pool capacity measured in token positions, including page
// rounding. Dense comparison storage reports zero capacity and availability.
typedef struct loom_serve_text_pool_usage_t {
  // Number of positions in one indivisible cache page.
  iree_host_size_t block_size;
  // Device bytes one cache page holds across every cache plane.
  uint64_t page_bytes;
  // Total addressable positions in target and optional draft storage.
  iree_host_size_t capacity;
  // Positions in pages not owned by a row, checkpoint, prepared continuation,
  // or retiring use.
  iree_host_size_t available;
  // Owned positions beyond consumed frontiers, reserved for active requests.
  // These are disjoint from available and from positions retaining live KV.
  iree_host_size_t pending;
} loom_serve_text_pool_usage_t;

// Starting frontier of a request-scoped completion reservation.
typedef enum loom_serve_text_reserve_mode_e {
  LOOM_SERVE_TEXT_RESERVE_FRESH,
  LOOM_SERVE_TEXT_RESERVE_CONTINUE,
  LOOM_SERVE_TEXT_RESERVE_CHECKPOINT,
} loom_serve_text_reserve_mode_t;

typedef enum loom_serve_text_reserve_result_e {
  // Shared parameter/state capacity cannot fit now; nothing was acquired.
  LOOM_SERVE_TEXT_RESERVE_CAPACITY,
  // Local KV/recurrent IDs cannot fit; eligible history may be evicted.
  LOOM_SERVE_TEXT_RESERVE_STATE_CAPACITY,
  // An older admission or pending release must progress before retrying.
  LOOM_SERVE_TEXT_RESERVE_DEFERRED,
  // The complete parameter/state unit was submitted and owns its pin/IDs.
  LOOM_SERVE_TEXT_RESERVE_ACQUIRED,
} loom_serve_text_reserve_result_t;

// Submits the complete consumed-position high-water for one request, including
// caller-computed speculative slack. CHECKPOINT supplies a same-model endpoint;
// other modes supply NULL. Fresh replaces the selected row, CONTINUE preserves
// it, and CHECKPOINT restores then branches. Starts at a successfully completed
// model frontier. No model-completion or native backing wait occurs. Only one
// reservation may own a row.
//
// CAPACITY/STATE_CAPACITY/DEFERRED mean admission is pending without a pin,
// partial load, or state change; abandoning the request cancels its residency
// admission interest. ACQUIRED owns a parameter pin and state through
// successful ALL readiness on the borrowed frontier and complete_reserve. The
// owner excludes model mutation until then; request cancellation defers storage
// release until completion. Submission or readiness failure is terminal and
// retains ownership for outer destruction. Checkpoint semantic inputs are
// copied before return. Physical backing is committed at this cold boundary,
// not per epoch; extent is not a context-size allocation.
iree_status_t loom_serve_text_row_submit_reserve(
    loom_serve_text_row_t* row, loom_serve_text_reserve_mode_t mode,
    const loom_serve_text_checkpoint_t* checkpoint, iree_host_size_t extent,
    loom_serve_text_reserve_result_t* out_result,
    loom_runtime_execution_frontier_t* out_frontier);

// Consumes an ACQUIRED reservation after successful ALL readiness. The
// parameter pin, exact target/draft pages, private views, and recurrent writer
// remain owned until release_reservation. No allocation or wait occurs. An
// already-cancelled request completes normally, then releases its reservation.
void loom_serve_text_row_complete_reserve(loom_serve_text_row_t* row);

// Copies source-validated request options into source-owned row state before
// its next epoch. The caller excludes outstanding model work and other model
// mutation. Options are borrowed only for the synchronous source invocation.
iree_status_t loom_serve_text_row_bind_request(loom_serve_text_row_t* row,
                                               iree_vm_buffer_t* options);

// Synchronous outer-thread wrapper over reservation submission/completion.
iree_status_t loom_serve_text_row_try_reserve(
    loom_serve_text_row_t* row, loom_serve_text_reserve_mode_t mode,
    const loom_serve_text_checkpoint_t* checkpoint, iree_host_size_t extent,
    bool* out_admitted);

// After all request work retires, returns unused page credit and the parameter
// pin. Retains the consumed frontier for later continuation. No allocation or
// wait occurs. Reset/destruction also retire reservation ownership.
void loom_serve_text_row_release_reservation(loom_serve_text_row_t* row);

typedef struct loom_serve_text_trim_result_t {
  // Logical blocks moved across every target/draft plane.
  uint32_t moved_blocks;
  // Device bytes copied to compact surviving state.
  uint64_t copied_bytes;
  // Physical bytes returned to the allocator during this maintenance cut.
  uint64_t released_bytes;
} loom_serve_text_trim_result_t;

// Publishes completed backing and COW ownership before submitting new model
// work. This bounded logical retirement does not plan or submit native release.
// Returns whether released ownership still requires capture afterward.
bool loom_serve_text_model_prepare_reclaim(loom_serve_text_model_t* model);

// Captures accepted allocation readiness independently of later device work.
// The semaphores remain borrowed through model retirement.
loom_runtime_execution_frontier_t loom_serve_text_model_allocation_frontier(
    loom_serve_text_model_t* model);

// Captures dead backing without making execution wait for native retirement.
// May follow submission of the next epoch: its new owners remain live,
// including COW sources awaiting completion. Overlapping admissions defer;
// disjoint ready data stays usable. No prior reclaim may remain uncollected.
iree_status_t loom_serve_text_model_submit_reclaim(
    loom_serve_text_model_t* model);

// Collects completed release and reports native failures on the serialized
// model owner. May overlap disjoint device work, but not a CPU source borrower.
iree_status_t loom_serve_text_model_collect_reclaim(
    loom_serve_text_model_t* model);

// An accepted dead-page release remains owned until collect_reclaim consumes
// it. Source resize, checkpoint controls, and live compaction exclude this cut;
// ordinary request admission and ready execution remain independent.
bool loom_serve_text_model_is_reclaiming(const loom_serve_text_model_t* model);

// New ownership, backing, or source geometry permits another cold compaction
// attempt. Prepared continuations defer relocation until their IDs retire.
bool loom_serve_text_model_needs_compaction(
    const loom_serve_text_model_t* model);

// Starts maintenance at a successfully completed model frontier, releasing
// unowned slabs and enqueuing compaction when the temporary destination union
// fits. Target/draft map uploads follow the copies on the model timeline;
// native release and allocation run asynchronously. The owner excludes other
// model mutation until complete_trim finishes all returned frontiers and joins
// independent reclaim before starting. Live rows and cached commands survive;
// reset rows can regrow in the same VA. Fixed/dense backing is unchanged and
// reports zero reclamation. Submission failure is terminal and preserves
// accepted work for outer model destruction.
iree_status_t loom_serve_text_model_submit_trim(
    loom_serve_text_model_t* model, loom_serve_text_trim_result_t* out_result,
    loom_runtime_execution_frontier_t* out_frontier);

// After successful ALL readiness, advances relocation or old-backing release.
// False returns the next borrowed frontier to await before advancing again.
// True finalizes the unchanged submission record. Failed readiness never calls
// this entry; native failures remain terminal and preserve retirement owners.
iree_status_t loom_serve_text_model_complete_trim(
    loom_serve_text_model_t* model, loom_serve_text_trim_result_t* result,
    bool* out_complete, loom_runtime_execution_frontier_t* out_frontier);

// Synchronous outer-thread wrapper over submission and completion. Explicit
// maintenance, not ordinary decoding or a task-worker entry point.
iree_status_t loom_serve_text_model_trim(
    loom_serve_text_model_t* model, loom_serve_text_trim_result_t* out_result);

// Owned source layout and control state for one retired-frontier growth.
typedef struct loom_serve_text_resize_t loom_serve_text_resize_t;

// Evaluates append-stable source storage without changing model directories,
// device bindings, or shared pool accounting. May run on a CPU worker with an
// exclusive model VM borrow. Prepared continuations and uncollected reclaim
// defer growth by returning NULL. The caller excludes other model mutation
// through submission/completion or frees the prepared result without submitting
// it.
iree_status_t loom_serve_text_model_prepare_resize(
    loom_serve_text_model_t* model, iree_host_size_t row_count,
    loom_serve_text_resize_t** out_resize);

// Releases unconsumed source results. Safe after submission on success/failure;
// accepted native work retains everything it borrowed independently.
void loom_serve_text_resize_free(loom_serve_text_resize_t* resize);

// Applies a prepared growth on the serialized server/pool owner. Programs,
// parameters, submission limits, and existing handles survive. Virtual backing
// retains slabs; fixed backing copies at this cold boundary. Returns accepted
// queue readiness without waiting. Submission failure retains accepted work
// for normal model retirement. The prepared result is consumed, not freed.
iree_status_t loom_serve_text_model_submit_resize(
    loom_serve_text_model_t* model, loom_serve_text_resize_t* resize,
    loom_runtime_execution_frontier_t* out_frontier);

// Called after ALL resize readiness succeeds, before admitting new residents.
void loom_serve_text_model_complete_resize(loom_serve_text_model_t* model);

// Published resident capacity, independent of compiled epoch width.
iree_host_size_t loom_serve_text_model_row_count(
    const loom_serve_text_model_t* model);

// Borrowed cold shard root of a sharded residency, for the owner that builds
// the ring from both of them. |ordinal| is one of the shard root ordinals
// above. NULL until the model links its declared roots, for a residency that
// is not sharded, and for a program that declared no such root.
iree_hal_buffer_t* loom_serve_text_model_shard_root(
    const loom_serve_text_model_t* model, iree_host_size_t ordinal);

// Ring slots one fault read reports. A wider exchange is legal; its first
// slots are reported and the published record stays a fixed extent.
enum { LOOM_SERVE_TEXT_SHARD_FAULT_SLOTS = 8 };

// Fault words of the ring's slots as the reduce left them.
typedef struct loom_serve_text_shard_faults_t {
  // Ring size, zero for a residency with no flag reservation to read.
  iree_host_size_t shards;
  // Slot this residency publishes its own words in.
  iree_host_size_t shard;
  // Slots read, bounded by LOOM_SERVE_TEXT_SHARD_FAULT_SLOTS.
  iree_host_size_t count;
  // Each slot's sticky fault code, which the ring never clears.
  uint32_t sticky[LOOM_SERVE_TEXT_SHARD_FAULT_SLOTS];
  // Each slot's fault flag for the last step that card ran.
  uint32_t step[LOOM_SERVE_TEXT_SHARD_FAULT_SLOTS];
} loom_serve_text_shard_faults_t;

// Reads those words on the feedback branch and joins it, which orders the read
// after accepted work without ordering later work behind it. A residency that
// is not sharded reports no slots and submits nothing.
iree_status_t loom_serve_text_model_read_shard_faults(
    loom_serve_text_model_t* model, loom_serve_text_shard_faults_t* out_faults);

// Owner-driven preparation on shared CPU/JIT workers and proactor waits.
typedef struct loom_serve_text_load_t loom_serve_text_load_t;

// Nonblocking notification only: schedules the serialized owner without
// reentering the load. Payload and borrowed options outlive terminal advance.
typedef void (*loom_serve_text_load_wake_fn_t)(void* user_data);

// Allocates an unstarted operation without source I/O, device reservation or
// task submission. Option views remain borrowed until terminal advance.
iree_status_t loom_serve_text_load_allocate(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_serve_text_options_t* options,
    loom_serve_text_load_wake_fn_t wake, void* user_data,
    iree_allocator_t host_allocator, loom_serve_text_load_t** out_load);

enum loom_serve_text_load_flag_bits_e {
  // Irreversible cancellation stops new phases after accepted work returns.
  LOOM_SERVE_TEXT_LOAD_FLAG_CANCEL = 1u << 0,
  // Current inference or explicit warmup allows prepared weights to activate
  // on any owner turn while other preparation work remains pending. Ordinary
  // registration stays cold; cancellation and failure prevent new activation.
  LOOM_SERVE_TEXT_LOAD_FLAG_DEMAND = 1u << 1,
};
typedef uint32_t loom_serve_text_load_flags_t;

// Serialized owner turn. Never joins CPU or device work. Terminal advance
// joins every preparation callback, but a failed initialization can still own
// queue consumers. Success means state initialization and a fully linked model;
// demanded parameter I/O may remain owned by model_warmup. The service can
// admit actual requests while those weights load; execution still imports
// readiness.
iree_status_t loom_serve_text_load_advance(loom_serve_text_load_t* load,
                                           loom_serve_text_load_flags_t flags,
                                           bool* out_complete);

// Terminal-only evidence, borrowed until take_model or destruction.
const loom_runtime_compilation_report_t* loom_serve_text_load_report(
    const loom_serve_text_load_t* load);

// Transfers partial or complete model ownership on EVERY terminal outcome.
// Failure/cancellation still requires model_retire and free_retired; neither
// a failed readiness wait nor a cancelled load proves consumer retirement.
loom_serve_text_model_t* loom_serve_text_load_take_model(
    loom_serve_text_load_t* load);

// Releases terminal operation metadata after take_model, without any wait.
void loom_serve_text_load_free(loom_serve_text_load_t* load);

// Cold outer-thread wrapper drives the same asynchronous preparation. Compiles
// stages, records commands and indexes parameters without loading weight
// payloads. The execution device and storage pool outlive the model; the caller
// serializes model calls. The pool supplies elastic backing or explicit fixed
// allocations. Pooled state grows on row/page activation. Options strings are
// borrowed only for this call. Failure releases partial ownership. Compilation
// evidence is available through the owner-driven load interface; this wrapper
// performs no process-global output.
iree_status_t loom_serve_text_model_allocate(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_serve_text_options_t* options, iree_allocator_t host_allocator,
    loom_serve_text_model_t** out_model);

// Begins irreversible removal after service CPU tasks, waits, candidate jobs
// and external tokenizer borrowers retire, and candidate handles are released.
// No model, row or checkpoint mutation is allowed afterward. Installs
// nonblocking wakes before releasing cached VM/command and
// buffer consumers. Host packets and backing survive actual queue retirement.
// The wake only schedules the serialized owner, never reenters or tears down.
void loom_serve_text_model_retire(loom_serve_text_model_t* model,
                                  void (*wake)(void* user_data),
                                  void* user_data);

// Query after retire; NULL is retired. True authorizes free_retired without
// any semaphore wait. Failed readiness alone does not satisfy this condition.
bool loom_serve_text_model_is_retired(loom_serve_text_model_t* model);

// Consumes a retired model on success. A platform release failure preserves
// remaining handles and metadata for owner-side retry. Load/service owners
// collect warmup outcomes before retirement; those are not release failures.
// NULL is accepted.
iree_status_t loom_serve_text_model_free_retired(
    loom_serve_text_model_t* model);

// Cold outer-owner teardown. Begins retirement and joins actual queue ownership
// before final destruction; live removal uses the wake/query path. All borrowed
// row/tokenizer pointers become invalid. Includes terminal warmup/execution
// outcomes even when resource release succeeds. NULL is accepted.
iree_status_t loom_serve_text_model_free(loom_serve_text_model_t* model);

// Borrowed execution device, outliving model work and asynchronous preparation.
loom_runtime_device_t* loom_serve_text_model_device(
    const loom_serve_text_model_t* model);

// Borrowed storage and residency owner, independent of the execution device.
// Its pressure operations share the serialized host owner with model work.
loom_runtime_pool_t* loom_serve_text_model_pool(
    const loom_serve_text_model_t* model);

// At a serialized model boundary, release/reload parameter backing while
// preserving compiled commands and all retained row state. Deactivation
// requires unpinned elastic backing. Inference pins through retirement and
// activates on demand; explicit activation warms without retaining a pin.
// Admission can reclaim idle weights of other models, never mutable state.
// Activation is an outer-thread join. Deactivation advances without waiting;
// out_complete joins native release. Execution/I/O failure is terminal.
iree_status_t loom_serve_text_model_activate(loom_serve_text_model_t* model);
iree_status_t loom_serve_text_model_deactivate(loom_serve_text_model_t* model,
                                               bool* out_complete);

// Borrowed admission/retention handle. A caller can try_acquire before choosing
// work, retaining the returned pin across invocations until release. Ordinary
// capacity backpressure leaves all model state unchanged.
loom_runtime_residency_t* loom_serve_text_model_residency(
    const loom_serve_text_model_t* model);

// Borrowed demanded parameter warmup, or NULL for cold preparation. The service
// transfers its observer and polls it on owner turns; model retirement joins
// it.
loom_serve_text_warmup_t* loom_serve_text_model_warmup(
    const loom_serve_text_model_t* model);

// Parameter-only virtual/physical statistics, excluding mutable state.
loom_runtime_storage_usage_t loom_serve_text_model_weight_statistics(
    const loom_serve_text_model_t* model);

// Accepted parameter streaming/preparation work, including reactivation.
loom_runtime_parameter_activity_t loom_serve_text_model_parameter_activity(
    const loom_serve_text_model_t* model);

// Queries return borrowed state owned by model. The row index is below the
// configured row count. The tokenizer can be shared by independent encoders.
loom_serve_text_row_t* loom_serve_text_model_row(loom_serve_text_model_t* model,
                                                 iree_host_size_t index);
const iree_tokenizer_t* loom_serve_text_model_tokenizer(
    loom_serve_text_model_t* model);
// Special tokens the tokenizer decodes as text, resolved once the tokenizer is
// linked and valid for generation models.
const loom_serve_text_nonspecial_tokens_t*
loom_serve_text_model_nonspecial_tokens(const loom_serve_text_model_t* model);
// Borrowed source policy; uses the same serialized invocation as model work.
const loom_serve_text_chat_policy_t* loom_serve_text_model_chat_policy(
    const loom_serve_text_model_t* model);
iree_host_size_t loom_serve_text_model_context_capacity(
    const loom_serve_text_model_t* model);

// Shards this model is split across; one when unsharded.
iree_host_size_t loom_serve_text_model_shards(
    const loom_serve_text_model_t* model);

// This model's index within its ring; zero when unsharded.
iree_host_size_t loom_serve_text_model_shard(
    const loom_serve_text_model_t* model);

// Prepared proposal count after each anchor; zero disables drafting.
iree_host_size_t loom_serve_text_model_draft_depth(
    const loom_serve_text_model_t* model);
// Maximum verification-stop IDs accepted for each speculative span. Zero
// means the selected source package exposes only ordinary greedy acceptance.
iree_host_size_t loom_serve_text_model_verification_stop_capacity(
    const loom_serve_text_model_t* model);
// Number of distinct native endpoints reserved at model creation. Several
// logical owners may retain one endpoint without consuming additional slots.
iree_host_size_t loom_serve_text_model_checkpoint_capacity(
    const loom_serve_text_model_t* model);
// Copies logical page ownership at the single owner's completed-stage boundary,
// separating consumed state from assigned request-completion capacity.
loom_serve_text_pool_usage_t loom_serve_text_model_pool_usage(
    const loom_serve_text_model_t* model);
// Whether mutable state lives in the pool holding weights and workspace, where
// reclaiming it can make room for them.
bool loom_serve_text_model_state_shares_pool(
    const loom_serve_text_model_t* model);
// Mutable virtual state only; immutable weights and shared workspace are
// separate allocations. Fixed backing reports zero virtual-pool statistics.
loom_runtime_storage_statistics_t loom_serve_text_model_memory_statistics(
    const loom_serve_text_model_t* model);
// Positions in the row's owned pages; zero for dense comparison storage.
iree_host_size_t loom_serve_text_row_pool_usage(
    const loom_serve_text_row_t* row);
// Additional physical positions required to reach a page-rounded final extent,
// including detachment of a shared partial tail. The caller supplies an extent
// at or beyond the resident row's current position. Dense storage returns zero.
// This completed-boundary query is constant time and does not reserve credit.
iree_host_size_t loom_serve_text_row_pool_growth(
    const loom_serve_text_row_t* row, iree_host_size_t extent);
// Physical positions whose last owner is this row. Reset would release exactly
// these IDs; other shared pages remain live. Cold admission query walks the
// row's logical map; it belongs outside ordinary epoch scheduling.
iree_host_size_t loom_serve_text_row_pool_reclaimable(
    const loom_serve_text_row_t* row);
// Physical positions whose last owner is this endpoint, which a suspension
// would release. Zero while suspended. Cold admission query walks the
// endpoint's logical map.
iree_host_size_t loom_serve_text_checkpoint_pool_reclaimable(
    const loom_serve_text_checkpoint_t* checkpoint);
// Source-declared maximum chunk accepted by row_prefill.
iree_host_size_t loom_serve_text_model_prefill_capacity(
    const loom_serve_text_model_t* model);
// Deployment budget for submitted input positions, including verifier inputs.
iree_host_size_t loom_serve_text_model_token_capacity(
    const loom_serve_text_model_t* model);
// Maximum number of distinct rows in a submitted epoch.
iree_host_size_t loom_serve_text_model_span_capacity(
    const loom_serve_text_model_t* model);

// Enqueues distinct resident rows in one packed traversal without a host wait.
// The nonempty span list and total token count must fit the submission budgets,
// and each span must fit its row's remaining context. Validation rejects the
// whole plan before submission. NULL output_limits selects ordinary known
// input and requires NULL continuation. Non-NULL output_limits requires
// drafting and mixes known input with spans of draft_depth + 1 speculative
// inputs. An optional continuation enqueues a second mixed plan without an
// intermediate host wait. A zero output limit denotes known input. Limits 1
// through draft_depth + 1 (twice that with continuation, capped at the shared
// result capacity) denote speculative input. They require SELECT and a pending
// non-EOS prediction and cap the number of new selected outputs. PROPOSE spans
// supply only the pending token: source draft commands publish directly into
// the verifier input buffer. Other speculative spans supply the pending token
// followed by proposals themselves. Greedy acceptance stops at the first
// mismatch, EOS, or limit. Only accepted state is published; catch-up pairs
// accepted inputs with target hidden state. Proposal, verification, commit and
// catch-up have no intermediate host wait or readback. Each known input chunk
// executes once. Continuation advances known chunks or promotes a selected
// first result to speculation, stopping speculative work at EOS, output credit
// or context bound.
//
// Known-input models require out_capture and reject selection, proposal, media,
// and continuation. Their source capture plan is checked before row mutation;
// successful submission transfers independent output ownership to the caller.
// Generative models require out_capture=NULL and preserve the token contract.
//
// Accepted token IDs and publication metadata are copied before return. Their
// caller storage may be reused immediately, even on submission failure. Media
// metadata is also copied, and queue submission retains every device view it
// uses; caller result ownership may be released after return. There is no host
// feature payload. Success returns a borrowed work/feedback frontier, not
// completed row state. The model owns one outstanding invocation and its
// parameter pin until complete_epoch. The owner excludes other model mutation
// and retains the model through both the asynchronous ALL wait and completion
// consumption. Failure preserves accepted work and ownership for outer model
// destruction; it never waits or releases pins from this call. Weights,
// commands and VM state are reused. Elastic backing grows only when activating
// new row/page ranges; ordinary resident text work allocates no physical
// memory. A media epoch uses one exact transient workspace root. try_submit
// reports accepted-work capacity arbitration explicitly: ACQUIRED owns the
// invocation described above, while CAPACITY and DEFERRED submit no work and
// acquire no model or row ownership. Reusable planning payloads may be
// overwritten and are safe to replace on retry. The ordinary submit entry maps
// both refusals to a terminal capacity error for callers without a scheduler.
iree_status_t loom_serve_text_model_try_submit_epoch(
    loom_serve_text_model_t* model, iree_host_size_t span_count,
    const loom_serve_text_span_t* spans, const uint32_t* output_limits,
    const loom_serve_text_continuation_t* continuation,
    loom_runtime_residency_admission_t* out_admission,
    loom_serve_text_capture_t** out_capture,
    loom_runtime_execution_frontier_t* out_frontier);

iree_status_t loom_serve_text_model_submit_epoch(
    loom_serve_text_model_t* model, iree_host_size_t span_count,
    const loom_serve_text_span_t* spans, const uint32_t* output_limits,
    const loom_serve_text_continuation_t* continuation,
    loom_serve_text_capture_t** out_capture,
    loom_runtime_execution_frontier_t* out_frontier);

// Stop-aware speculative submission. verification_stops is indexed by the
// first-plan spans; NULL or all-empty records are exactly submit_epoch. A
// nonempty record requires speculative work owned by that first-plan span and
// a capable source package. If the pending anchor is already a stop, submission
// fails before mutation so the caller can enter its controlled path directly.
// Continuations inherit the first span's record and do not run after a stop is
// selected.
iree_status_t loom_serve_text_model_try_submit_epoch_with_verification_stops(
    loom_serve_text_model_t* model, iree_host_size_t span_count,
    const loom_serve_text_span_t* spans, const uint32_t* output_limits,
    const loom_serve_text_verification_stops_t* verification_stops,
    const loom_serve_text_continuation_t* continuation,
    loom_runtime_residency_admission_t* out_admission,
    loom_serve_text_capture_t** out_capture,
    loom_runtime_execution_frontier_t* out_frontier);

iree_status_t loom_serve_text_model_submit_epoch_with_verification_stops(
    loom_serve_text_model_t* model, iree_host_size_t span_count,
    const loom_serve_text_span_t* spans, const uint32_t* output_limits,
    const loom_serve_text_verification_stops_t* verification_stops,
    const loom_serve_text_continuation_t* continuation,
    loom_serve_text_capture_t** out_capture,
    loom_runtime_execution_frontier_t* out_frontier);

// Consumes one successfully completed epoch after both submitted frontiers
// signal success. Source VM publication commits row positions, returns rejected
// state, and releases the invocation's parameter pin. Optional out_results has
// the submitted span count and receives progress in caller order. No device
// wait occurs. A failed wait must not call this entry; a VM publication error
// also ends the run and preserves ownership for outer model destruction.
iree_status_t loom_serve_text_model_complete_epoch(
    loom_serve_text_model_t* model, loom_serve_text_result_t* out_results);

// Synchronous outer-thread joins over submit_epoch and complete_epoch. Epoch
// selects ordinary input; verify requires drafting and returns semantic
// progress. These entry points are for CLI consumers, not task-worker
// execution.
iree_status_t loom_serve_text_model_epoch(loom_serve_text_model_t* model,
                                          iree_host_size_t span_count,
                                          const loom_serve_text_span_t* spans);
iree_status_t loom_serve_text_model_verify(
    loom_serve_text_model_t* model, iree_host_size_t span_count,
    const loom_serve_text_span_t* spans, const uint32_t* output_limits,
    const loom_serve_text_continuation_t* continuation,
    loom_serve_text_result_t* out_results);
iree_status_t loom_serve_text_model_verify_with_verification_stops(
    loom_serve_text_model_t* model, iree_host_size_t span_count,
    const loom_serve_text_span_t* spans, const uint32_t* output_limits,
    const loom_serve_text_verification_stops_t* verification_stops,
    const loom_serve_text_continuation_t* continuation,
    loom_serve_text_result_t* out_results);

// Releases the row's recurrent/KV references, request pin and host frontier at
// a successfully completed model boundary. No allocation or wait occurs.
// Physical backing stays warm until model_trim. Attention beyond the new prefix
// is inaccessible and need not clear before its pages are assigned again.
void loom_serve_text_row_reset_retired(loom_serve_text_row_t* row);

// Synchronous outer-thread join followed by reset_retired.
iree_status_t loom_serve_text_row_reset(loom_serve_text_row_t* row);

// Retains the exact consumed endpoint by sharing recurrent state and KV.
// The pending prediction, if any, remains unconsumed. Requires a nonempty
// resident row at a successfully completed model boundary. An active request
// keeps its completion reservation: the pin admits a private recurrent writer
// and partial-tail COW before sharing consumed state. Unused reserved pages are
// not retained by the endpoint. Capacity refusal succeeds with a null output,
// empty frontier and no mutation, including the active reservation.
// Optional source-sized draft carry is copied on the existing queue timeline.
// A returned handle is pending: the owner excludes model mutation and waits
// asynchronously for successful ALL readiness before publishing, querying,
// restoring or releasing it. No completion call is needed. Cancellation also
// defers release until readiness. Submission/readiness failure is terminal and
// retains accepted ownership for outer model destruction. The ready handle
// belongs to the caller until release and borrows the model; destruction
// invalidates all outstanding handles.
iree_status_t loom_serve_text_row_submit_pin(
    loom_serve_text_row_t* row, loom_serve_text_checkpoint_t** out_checkpoint,
    loom_runtime_execution_frontier_t* out_frontier);

// Synchronous outer-thread join over pin submission. Publishes a ready handle
// only on successful completion; capacity denial and failure leave NULL.
iree_status_t loom_serve_text_row_try_pin(
    loom_serve_text_row_t* row, loom_serve_text_checkpoint_t** out_checkpoint);

// Restores an endpoint into any row of the same model, replacing that row's
// continuation. A suspended endpoint first materializes into fresh pool IDs.
// Both owners then share immutable state until advancement. Logical/physical
// admission refusal succeeds with restored=false and leaves both the row and
// cold image intact. Admission includes the destination's private storage and
// requires free capacity before replacing its existing continuation.
// Metrics continue to count effort already spent; they are not rewound.
// Source/transfer/platform failures remain terminal, as with model_epoch.
iree_status_t loom_serve_text_row_try_restore(
    loom_serve_text_row_t* row, const loom_serve_text_checkpoint_t* checkpoint,
    bool* out_restored);

// Shares a ready immutable endpoint at the serialized completed-call boundary.
// No device transfer occurs. Aliases share physical suspension/wake state, not
// mutable row advancement. Each owner releases once; null is accepted.
void loom_serve_text_checkpoint_retain(
    loom_serve_text_checkpoint_t* checkpoint);

// Drops one handle owner at the serialized completed-call boundary. The last
// release returns endpoint storage; live row branches retain independent refs.
// Null is accepted. The last release invalidates the reusable handle.
void loom_serve_text_checkpoint_release(
    loom_serve_text_checkpoint_t* checkpoint);

// Queues capture of immutable recurrence, target/draft KV and source-sized
// carry into DRAM at a successfully completed model boundary. Source IDs stay
// retained until complete_suspend. Requires elastic pooled storage; an already
// suspended endpoint submits no transfer. The owner excludes model mutation
// until successful ALL readiness and completion, including on cancellation.
// Submission/readiness failure retains source backing for outer destruction.
// With a spill directory the image is charged to its RAM budget first: it
// fails with RESOURCE_EXHAUSTED while the budget lacks room, unless
// |required|, which charges it anyway.
iree_status_t loom_serve_text_checkpoint_submit_suspend(
    loom_serve_text_checkpoint_t* checkpoint, bool required,
    loom_runtime_execution_frontier_t* out_frontier);

// Consumes successful ALL readiness and releases this endpoint's device IDs.
// Other branches retain their own references. No allocation or wait occurs.
// The DRAM image occupies no active row. model_trim can reclaim dead backing.
void loom_serve_text_checkpoint_complete_suspend(
    loom_serve_text_checkpoint_t* checkpoint);

// Synchronous outer-thread join over capture submission/completion.
iree_status_t loom_serve_text_checkpoint_suspend(
    loom_serve_text_checkpoint_t* checkpoint);

// Host bytes suspending a resident endpoint would take; zero once suspended.
uint64_t loom_serve_text_checkpoint_snapshot_bytes(
    const loom_serve_text_checkpoint_t* checkpoint);

// Starts making the host snapshot of a suspended endpoint resident without
// waiting on its spill file; see loom_runtime_snapshot_prefetch. Reports a
// resident or warm endpoint as resident.
iree_status_t loom_serve_text_checkpoint_prefetch(
    const loom_serve_text_checkpoint_t* checkpoint, bool* out_resident);

// Retained host payload bytes, separate from device pool accounting. Warm
// restore or release destroys the image. Resident endpoints report zero.
iree_host_size_t loom_serve_text_checkpoint_suspended_bytes(
    const loom_serve_text_checkpoint_t* checkpoint);

// A suspended endpoint held by one owner, reduced to what waking it needs.
typedef struct loom_serve_text_parked_state_t {
  loom_runtime_snapshot_t* snapshot;
  uint32_t position;
  uint32_t source_position;
  bool has_prediction;
  int32_t token;
} loom_serve_text_parked_state_t;

// Reads what parking a suspended endpoint keeps, without changing it.
void loom_serve_text_checkpoint_describe(
    const loom_serve_text_checkpoint_t* checkpoint,
    loom_serve_text_parked_state_t* out_parked);

// Takes the snapshot out of a suspended endpoint and releases the endpoint
// record. The caller owns the only reference.
void loom_serve_text_checkpoint_detach(loom_serve_text_checkpoint_t* checkpoint,
                                       loom_serve_text_parked_state_t* out_parked);

// Gives a parked state a free endpoint record again, with one reference.
// *out_checkpoint is NULL, and parked unchanged, when none is free.
iree_status_t loom_serve_text_checkpoint_adopt(
    loom_serve_text_model_t* model, loom_serve_text_parked_state_t* parked,
    loom_serve_text_checkpoint_t** out_checkpoint);

// Whether a suspended endpoint's snapshot currently lives in the spill
// directory rather than host memory. Resident endpoints report false.
bool loom_serve_text_checkpoint_is_spilled(
    const loom_serve_text_checkpoint_t* checkpoint);

// Handle owners of this endpoint. More than one means another cache, pin or
// live branch retains the same native state.
iree_host_size_t loom_serve_text_checkpoint_references(
    const loom_serve_text_checkpoint_t* checkpoint);

// Total host snapshot payload across unique native endpoints, independent of
// the number of names/owners retaining each handle. Cold observation query at
// the serialized completed-call boundary; walks the fixed endpoint table.
iree_host_size_t loom_serve_text_model_checkpoint_suspended_bytes(
    const loom_serve_text_model_t* model);

// Exact tier accounting of the parked snapshots of this model. Returns false
// and zeroes the result when no spill directory is configured. Cold
// observation query at the serialized completed-call boundary.
bool loom_serve_text_model_spill_stats(
    const loom_serve_text_model_t* model,
    loom_runtime_snapshot_store_stats_t* out_stats);

// Whether capturing |bytes| more must wait for spill writes in flight to
// return RAM budget. Queues the oldest parks to disk when the budget lacks
// room. False without a spill directory or with no write in flight, since
// nothing would then return budget.
bool loom_serve_text_model_spill_waits(loom_serve_text_model_t* model,
                                       uint64_t bytes);

// Hands the caller the oldest parked snapshot a previous process left in the
// spill directory, or NULL when none remain or there is no spill directory.
loom_runtime_snapshot_t* loom_serve_text_model_recover_snapshot(
    loom_serve_text_model_t* model);

// Wakes |observer| as spill reads finish; no-op without a spill directory.
void loom_serve_text_model_set_spill_observer(
    loom_serve_text_model_t* model, loom_runtime_wake_callback_t observer);

// Releases the row's completion reservation, then captures its retained
// private/target/draft state into one DRAM image and returns its physical
// block IDs. Host frontier, pending prediction and metrics survive; a CONTINUE
// reservation after try_resume restores completion capacity. Requires elastic
// pooled storage; reset/empty rows are already inactive. model_trim can reclaim
// the released device backing. Suspended rows cannot be scheduled until
// try_resume succeeds. Calls retire their transfers before returning;
// platform/IO failures remain terminal. With a spill store the image is parked
// there as live, so the disk budget never discards it, and charged to its RAM
// budget first: submit_suspend fails with RESOURCE_EXHAUSTED, submitting
// nothing, while the image does not fit.
iree_status_t loom_serve_text_row_suspend(loom_serve_text_row_t* row);

// Halves of row_suspend for the service owner, which awaits the returned
// frontier and then completes. The row stays out of every packet between them.
iree_status_t loom_serve_text_row_submit_suspend(
    loom_serve_text_row_t* row,
    loom_runtime_execution_frontier_t* out_frontier);
void loom_serve_text_row_complete_suspend(loom_serve_text_row_t* row);

// Halves of row_try_resume for the service owner. out_submitted false is
// capacity backpressure, as for try_resume; the snapshot must be resident.
iree_status_t loom_serve_text_row_submit_resume(
    loom_serve_text_row_t* row, bool* out_submitted,
    loom_runtime_execution_frontier_t* out_frontier);
void loom_serve_text_row_complete_resume(loom_serve_text_row_t* row);

// Starts making a suspended row's snapshot resident without blocking on a
// disk, and reports whether it is resident now. A resident or unsuspended row
// reports true without work; a snapshot the store lost is NOT_FOUND.
iree_status_t loom_serve_text_row_prefetch(const loom_serve_text_row_t* row,
                                           bool* out_resident);

// Admits fresh logical IDs and physical slabs, restores logical-order contents
// and publishes the maps before making the row runnable. False is ordinary
// capacity backpressure and preserves the image, frontier and prediction.
// Already resident rows report true without work. The single host owner
// excludes other admission/mutation until return; no weights are required.
iree_status_t loom_serve_text_row_try_resume(loom_serve_text_row_t* row,
                                             bool* out_resumed);

// Retained DRAM payload bytes while suspended, or zero while resident/empty.
// This is separate from device pool statistics, not extra machine capacity on
// unified-memory devices. Reset and successful resume release the image.
iree_host_size_t loom_serve_text_row_suspended_bytes(
    const loom_serve_text_row_t* row);

// Submits one active chunk at the retained absolute position and selects the
// next token. Input count is in [1, prefill_capacity] and fits the context.
// Input is copied into model-owned storage and not borrowed after return, even
// on failure. Pooled/draft storage uses one packed span; dense storage uses the
// source's isolated prefill command. The model owns one outstanding invocation
// and its parameter pin through successful ALL readiness and complete_step.
// The owner excludes model mutation and prediction queries until completion.
// Position and metrics remain at their last completed boundary. Failure
// retains accepted ownership for outer model destruction, never worker waits.
// try_submit reports capacity arbitration explicitly and changes no row
// submission facts on refusal. The ordinary submit entry maps either refusal
// to a terminal capacity error.
// The selected token is not consumed into KV/recurrent state. A later prefill
// may discard that prediction; decode consumes it.
iree_status_t loom_serve_text_row_try_submit_prefill(
    loom_serve_text_row_t* row, iree_host_size_t count,
    const int32_t* token_ids, loom_runtime_residency_admission_t* out_admission,
    loom_runtime_execution_frontier_t* out_frontier);

iree_status_t loom_serve_text_row_submit_prefill(
    loom_serve_text_row_t* row, iree_host_size_t count,
    const int32_t* token_ids, loom_runtime_execution_frontier_t* out_frontier);

// Consumes the previously selected token and selects its successor using the
// same ownership contract as submit_prefill. The caller has consumed successful
// completion and chosen to continue; EOS policy belongs to it. Dense storage
// uses the source's isolated decode command, not a one-token prefill.
iree_status_t loom_serve_text_row_try_submit_decode(
    loom_serve_text_row_t* row,
    loom_runtime_residency_admission_t* out_admission,
    loom_runtime_execution_frontier_t* out_frontier);

iree_status_t loom_serve_text_row_submit_decode(
    loom_serve_text_row_t* row,
    loom_runtime_execution_frontier_t* out_frontier);

// Publishes a submitted single-row step after successful ALL readiness and
// releases its parameter pin. No device wait occurs. Failure is terminal and
// preserves accepted ownership for outer destruction.
iree_status_t loom_serve_text_row_complete_step(loom_serve_text_row_t* row);

// Synchronous outer-thread joins over submission and complete_step. Task
// workers use the phases above, not these CLI convenience entry points.
iree_status_t loom_serve_text_row_prefill(loom_serve_text_row_t* row,
                                          iree_host_size_t count,
                                          const int32_t* token_ids);

iree_status_t loom_serve_text_row_decode(loom_serve_text_row_t* row);

// Token/EOS queries require a successfully selected prediction, not a reset or
// an epoch span that omitted SELECT. Position counts consumed tokens, excluding
// the currently selected token. Metrics cover isolated prefill/decode calls;
// a shared epoch's duration belongs to the batch, not to each constituent row.
int32_t loom_serve_text_row_token(const loom_serve_text_row_t* row);
bool loom_serve_text_row_is_eos(const loom_serve_text_row_t* row);
// Stable source-visible identity, independent of handle allocation and cohort.
iree_host_size_t loom_serve_text_row_index(const loom_serve_text_row_t* row);

iree_host_size_t loom_serve_text_row_position(const loom_serve_text_row_t* row);
loom_serve_text_metrics_t loom_serve_text_row_metrics(
    const loom_serve_text_row_t* row);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_MODEL_H_
