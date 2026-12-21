// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_EPOCH_H_
#define LOOM_SERVE_SERVICE_TEXT_EPOCH_H_

#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/packing.h"
#include "loom/service/text/schedule.h"

#ifdef __cplusplus
extern "C" {
#endif

// Immutable model scheduling choices. Admission and output transport credit are
// settled by the caller before preparing an epoch.
typedef struct loom_serve_text_epoch_options_t {
  // Whether known spans end in prediction or independently captured output.
  loom_serve_text_mode_t model_mode;
  // Logical context bound of every resident row.
  iree_host_size_t context_capacity;
  // Maximum known input tokens granted to one row in an epoch.
  iree_host_size_t chunk_size;
  // One or two pre-issued device epochs per host publication boundary.
  iree_host_size_t continuation_epochs;
  // Proposed tokens after the known anchor; zero disables drafting.
  iree_host_size_t draft_depth;
  // Packed, isolated or matched execution of the selected partition.
  loom_service_text_schedule_mode_t schedule_mode;
  // Whether known inputs and verifiers may share a cohort.
  loom_service_text_packing_mode_t packing_mode;
  // Maximum input positions the service can admit in one device epoch.
  iree_host_size_t token_capacity;
  // Maximum distinct rows the service can admit in one device epoch.
  iree_host_size_t span_capacity;
} loom_serve_text_epoch_options_t;

// Maximum prefill advance of one row between host publications.
static inline iree_host_size_t loom_serve_text_prefill_window(
    const loom_serve_text_epoch_options_t* options) {
  return options->chunk_size * options->continuation_epochs;
}

// Snapshot of a credited participant at a completed model boundary. Snapshots
// are in packed partition order, not indexed by resident identity. Zero
// input_count identifies decode; a nonzero count is remaining prefill,
// including a one-token prompt tail.
typedef struct loom_serve_text_epoch_row_t {
  // Borrowed input IDs, stable until all cohort spans have been submitted.
  const int32_t* input_tokens;
  // Number of unconsumed known input IDs; zero for decode.
  iree_host_size_t input_count;
  // Absolute first unconsumed input in the request's prepared token array.
  iree_host_size_t input_offset;
  // Borrowed projected request media, or NULL for an ordinary text request.
  const loom_serve_text_media_input_t* media;
  // Remaining client output allowance, including terminal selection.
  iree_host_size_t output_count;
  // Current consumed position in the model's retained state.
  iree_host_size_t position;
  // Selected but unconsumed anchor for a decode row.
  int32_t token;
  // True when this request uses per-step token masking.
  bool constrained;
  // Active host bitmask for the selected emission step, or NULL if unmasked.
  const uint32_t* token_mask;
} loom_serve_text_epoch_row_t;

// Immutable publication-group admission produced before scheduling policy
// selects an aggregate token limit. The wide endpoint is prepared and retained
// in the epoch; reduced endpoints reuse the fixed first and continuation
// memberships in the epoch's planning storage.
typedef struct loom_serve_text_publication_admission_t {
  // First-packet resident membership and indivisible token floor.
  loom_serve_packing_admission_t first;
  // Reduced continuation membership and indivisible token floor.
  loom_serve_packing_admission_t continuation;
  // Fixed compact priority used to derive every reduced continuation.
  iree_host_size_t continuation_cursor;
  // Device-epoch topology shared by the wide and every reduced endpoint.
  iree_host_size_t device_epoch_count;
  // Complete first-plus-continuation semantic token floor.
  iree_host_size_t minimum_token_count;
  // Exact current work-conserving first-plus-continuation token count.
  iree_host_size_t maximum_token_count;
  // Number of spans in the retained exact-wide continuation.
  iree_host_size_t wide_continuation_span_count;
  // Next resident priority after the retained exact-wide publication.
  iree_host_size_t wide_next_row;
} loom_serve_text_publication_admission_t;

// One immutable cohort and its completed feedback. The owner retains this
// storage until successful device readiness and response CPU release. Planning
// has no HTTP side effects, allocations, native mutation or synchronization.
// Span anchors borrow the stable allocation containing decode_tokens.
typedef struct loom_serve_text_epoch_t {
  // Allocator owning the reusable host allocation, never used by planning.
  iree_allocator_t host_allocator;
  // Owned backing for retained arrays and publication-group planning.
  void* storage;
  // Number of admitted spans; zero when no cohort is retained.
  iree_host_size_t count;
  // Current span in isolated/matched execution.
  iree_host_size_t cursor;
  // First issued epoch identity and host-observed submission time.
  struct {
    // First device epoch identity, including pre-issued continuations.
    uint64_t serial;
    // Host observation timestamp in nanoseconds.
    iree_time_t time;
  } start;
  // Number of verifier spans in the first epoch.
  iree_host_size_t proposal_count;
  // Number of pre-issued model traversals for packed execution.
  iree_host_size_t device_epochs;
  // Input tokens scheduled for the device-fed continuation before acceptance.
  iree_host_size_t continuation_token_count;
  // Known inputs scheduled in the second device epoch.
  iree_host_size_t continued_prefill_count;
  // Prompt inputs scheduled across the first and continuation packets.
  iree_host_size_t prefill_token_count;
  // Total first-epoch input slots, including speculative proposals.
  iree_host_size_t input_count;
  // Retained row associations, known IDs and selection flags.
  loom_serve_text_span_t* spans;
  // Per-span feedback filled only after successful readiness.
  loom_serve_text_result_t* results;
  // Stable anchors for later isolated submissions.
  int32_t* decode_tokens;
  // Consumed positions before submission, used by accounting.
  iree_host_size_t* positions;
  // Total output credit, including the optional second epoch.
  uint32_t* output_limits;
  // Original input phase, independent of length-one span shape.
  bool* prefill;
  // Set by epoch_prepare if a constrained selecting span lacks token_mask.
  bool invalid_unmasked_constraint;
  // Submission-only storage reused after the native model captures a plan.
  struct {
    // Compact participant snapshots filled by the service before planning.
    loom_serve_text_epoch_row_t* rows;
    // Remaining work indexed by the first cohort's ordinal.
    loom_serve_ready_span_t* ready;
    // First-packet minima, expanded in place after policy selection.
    loom_serve_packed_span_t* first;
    // Continuation minima, expanded in place after policy selection.
    loom_serve_packed_span_t* continuation;
    // Following spans retaining the original resident identities.
    loom_serve_text_span_t* spans;
    // Following per-span output limits across both epochs.
    uint32_t* output_limits;
  } planning;
} loom_serve_text_epoch_t;

// Allocates one reusable host block for up to span_capacity spans in a single
// submission. The planner reuses this storage for each admitted cohort.
// Zero-initialized or partially initialized state can be deinitialized.
iree_status_t loom_serve_text_epoch_initialize(
    iree_host_size_t span_capacity, iree_allocator_t host_allocator,
    loom_serve_text_epoch_t* out_epoch);

// All submitted work and response CPU borrowers must have retired first.
void loom_serve_text_epoch_deinitialize(loom_serve_text_epoch_t* epoch);

// Admits one complete immutable publication group before policy selection.
// first_spans contains first->span_count resident identities and indivisible
// minima in the same compact order as rows. row_count is the complete resident
// domain. The function retains the exact work-conserving endpoint in epoch and
// the reduced endpoint's fixed memberships in epoch planning storage. It does
// not allocate, query the model, mutate native state or synchronize.
loom_serve_text_publication_admission_t loom_serve_text_epoch_admit(
    const loom_serve_text_epoch_options_t* options,
    const loom_serve_text_epoch_row_t* rows, iree_host_size_t row_count,
    const loom_serve_packing_admission_t* first,
    const loom_serve_packed_span_t* first_spans,
    loom_serve_text_epoch_t* epoch);

// Finalizes the admitted group under one aggregate token limit. token_limit is
// in [admission->minimum_token_count, admission->maximum_token_count]. The
// maximum selects the retained exact-wide endpoint. Every smaller limit keeps
// the admitted residents and semantic continuation topology fixed, then spends
// optional work first in the first packet and then in its continuation. Returns
// the next resident priority after the complete publication group.
iree_host_size_t loom_serve_text_epoch_prepare_publication(
    const loom_serve_text_epoch_options_t* options,
    const loom_serve_text_epoch_row_t* rows, iree_host_size_t row_count,
    const loom_serve_text_publication_admission_t* admission,
    iree_host_size_t token_limit, loom_serve_text_epoch_t* epoch,
    loom_serve_text_continuation_t* continuation);

// Converts an already credited, nonempty packed partition into model inputs.
// The partition, source capacities and compact snapshots are trusted owner
// state. rows has plan->span_count entries in scheduled order, independent of
// row IDs. row_count is the complete resident domain, including unleased rows.
// Caller supplies start identity/time after planning and before submission.
// epoch has capacity for the cohort. continuation borrows epoch's reusable
// planning storage until the native submission captures it. Returns the next
// resident priority after both planned epochs; a first-epoch deferred resident
// retains precedence over rotation within the leased cohort.
iree_host_size_t loom_serve_text_epoch_prepare(
    const loom_serve_text_epoch_options_t* options,
    const loom_serve_text_epoch_row_t* rows, iree_host_size_t row_count,
    const loom_serve_packing_plan_t* plan,
    const loom_serve_packed_span_t* scheduled, loom_serve_text_epoch_t* epoch,
    loom_serve_text_continuation_t* continuation);

// Tries to submit a packed cohort or the current isolated span without waiting.
// continuation is required for packed execution and unused for isolated modes.
// Known-input sequences request an owned host snapshot of their packed cohort.
// The owner consumes successful readiness before advancing the isolated cursor
// or publishing results. CAPACITY and DEFERRED submit no work; failed
// submission retains accepted model ownership.
iree_status_t loom_serve_text_epoch_try_submit(
    loom_serve_text_model_t* model, loom_service_text_schedule_mode_t mode,
    const loom_serve_text_epoch_t* epoch,
    const loom_serve_text_continuation_t* continuation,
    loom_runtime_residency_admission_t* out_admission,
    loom_serve_text_capture_snapshot_t** out_snapshot,
    loom_runtime_execution_frontier_t* out_frontier);

// Submits a packed cohort or the current isolated span without waiting.
// This terminal form is for callers that cannot retain scheduler state across
// a transient refusal. It maps both CAPACITY and DEFERRED to
// RESOURCE_EXHAUSTED.
iree_status_t loom_serve_text_epoch_submit(
    loom_serve_text_model_t* model, loom_service_text_schedule_mode_t mode,
    const loom_serve_text_epoch_t* epoch,
    const loom_serve_text_continuation_t* continuation,
    loom_serve_text_capture_snapshot_t** out_snapshot,
    loom_runtime_execution_frontier_t* out_frontier);

// Consumes successful ALL readiness and publishes authoritative model progress
// into results. Isolated execution completes exactly the current span and
// advances cursor; it never synthesizes progress for unsubmitted spans. The
// owner still decides whether to issue another span or stop on cancellation.
iree_status_t loom_serve_text_epoch_complete(
    loom_serve_text_model_t* model, loom_service_text_schedule_mode_t mode,
    loom_serve_text_epoch_t* epoch);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_EPOCH_H_
