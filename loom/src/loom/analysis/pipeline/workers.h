// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_ANALYSIS_PIPELINE_WORKERS_H_
#define LOOM_ANALYSIS_PIPELINE_WORKERS_H_

#include "loom/analysis/channel_completion.h"
#include "loom/analysis/kernel_synchronization_legality.h"
#include "loom/analysis/pipeline/arguments.h"
#include "loom/analysis/pipeline/resources.h"
#include "loom/analysis/storage_access.h"
#include "loom/ir/intern_table.h"
#include "loom/util/cfg_execution.h"
#include "loom/util/cfg_graph.h"
#include "loom/util/fact_cfg.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum loom_pipeline_transport_step_kind_e {
  LOOM_PIPELINE_TRANSPORT_STEP_CHANNEL,
  LOOM_PIPELINE_TRANSPORT_STEP_TRANSFER,
  LOOM_PIPELINE_TRANSPORT_STEP_WAIT,
} loom_pipeline_transport_step_kind_t;

// An observable communication site. Pure address calculations remain
// represented by the movement endpoint facts.
typedef struct loom_pipeline_transport_step_t {
  // Source effect retained for this communication site.
  const loom_op_t* op;
  // Which retained communication plan supplies this step's operands.
  loom_pipeline_transport_step_kind_t kind;
  // Innermost natural loop containing this site, or LOOP_NEST_NONE.
  // Exact execution counts are retained separately by the worker CFG owner.
  uint16_t scope;
  // Canonical action or movement, borrowed through physical selection.
  union {
    // Channel obligation established by membership analysis.
    const loom_channel_plan_action_t* channel;
    // Borrowed movement established by asynchronous-access analysis.
    const loom_kernel_async_transfer_t* transfer;
  } source;
} loom_pipeline_transport_step_t;

// One destination whose reservation and source obligation are transferred to
// asynchronous channel transport. Both actions belong to the same immutable
// worker invocation as their enclosing cohort.
typedef struct loom_pipeline_transport_destination_t {
  // Destination FIFO reservation consumed by copy.
  const loom_op_t* reservation;
  // Copy consuming one source obligation and the destination reservation.
  const loom_op_t* copy;
  // Destination protocol identity established by channel membership analysis.
  const loom_channel_identity_t* channel;
} loom_pipeline_transport_destination_t;

// One admitted source record distributed to independently completing
// destination records. Fanout preserves one source-record identity across all
// obligations; the source FIFO receives one reclamation credit only after the
// transport has consumed every obligation. Each destination publishes
// independently when its own copy completes.
typedef struct loom_pipeline_transport_cohort_t {
  // Source FIFO admission supplying the record.
  const loom_channel_plan_action_t* admission;
  // Arena-owned copy sites in structural execution order.
  const loom_pipeline_transport_destination_t* destinations;
  // Number of copy sites, including revisits to the same destination channel.
  iree_host_size_t destination_count;
  // Final release of a retained source after replay, or NULL when copy alone
  // consumes all source obligations in the admission's execution scope.
  const loom_op_t* release;
  // Exact number of distinct source records admitted by this source site.
  uint64_t admissions;
  // Common number of copies per destination site over the invocation, or zero
  // when the sites have different counts or loop scopes.
  uint64_t transfers;
  // Natural loop admitting/releasing this record, or LOOP_NEST_NONE.
  uint16_t admission_scope;
  // Natural loop containing its copies, or LOOP_NEST_NONE. Independent replay
  // loops remain separate batches even when their execution counts agree.
  uint16_t copy_scope;
  // Consecutive source admissions before any copy or release. Separate
  // ownership intervals stay distinct even when their loop scopes agree.
  uint32_t admission_sequence;
} loom_pipeline_transport_cohort_t;

// One copy in structural execution order. Source identity is independent of
// visit order: a retained record may be revisited after other records.
typedef struct loom_pipeline_transport_copy_t {
  // Admitted source record supplying this copy's obligation.
  const loom_pipeline_transport_cohort_t* source;
  // Reservation, copy operation, and destination channel owned by the cohort.
  const loom_pipeline_transport_destination_t* destination;
  // Exact execution count of this copy site over the invocation.
  uint64_t executions;
  // Innermost natural loop containing this copy, or LOOP_NEST_NONE.
  uint16_t scope;
} loom_pipeline_transport_copy_t;

// Copy span of one exact natural loop. The worker analysis owns its extent;
// consumers never reconstruct loop membership from source operations.
typedef struct loom_pipeline_transport_loop_t {
  // First copy within this loop, or NULL when the loop has no copies.
  const loom_pipeline_transport_copy_t* begin;
  // One past the last copy, including nested loops.
  const loom_pipeline_transport_copy_t* end;
  // Exact iterations per entry into this loop.
  uint64_t iterations;
  // Immediately enclosing loop index, or LOOP_NEST_NONE.
  uint16_t parent;
} loom_pipeline_transport_loop_t;

// Consecutive source admissions sharing one ownership interval. Copies retain
// their independent order and loop scopes; uniform replay is a compact subset.
typedef struct loom_pipeline_transport_batch_t {
  // Consecutive source-record cohorts in acquisition order.
  const loom_pipeline_transport_cohort_t* records;
  // Number of distinct source records in one sequence.
  iree_host_size_t record_count;
  // Copy sites in structural execution order within this ownership interval.
  const loom_pipeline_transport_copy_t* copies;
  // Number of copy sites, including independently publishing fanout branches.
  iree_host_size_t copy_count;
  // Complete uniform replays, or zero for a nonuniform ordered copy program.
  uint64_t replays;
} loom_pipeline_transport_batch_t;

// One FIFO whose records are acquired and completely transferred in order.
// Unlike retained replay, each source lifetime ends before the next begins.
// Several individually uniform batches may interleave within one exact cycle.
typedef struct loom_pipeline_transport_copy_stream_t {
  // Common source identity of every independently reclaimed record.
  const loom_channel_identity_t* source;
  // Complete structural copy span, including all destination phases.
  const loom_pipeline_transport_copy_t* copies;
  // Number of structural copy sites, independent of dynamic visits.
  iree_host_size_t copy_count;
  // Source records consumed by one cycle of the complete copy span.
  uint64_t records;
  // Exact repetitions of that cycle within this invocation.
  uint64_t repetitions;
  // Enclosing loop excluded from per-cycle interpretation, or LOOP_NEST_NONE.
  uint16_t scope;
} loom_pipeline_transport_copy_stream_t;

// An invocation-invariant contribution to a transfer's byte address.
typedef struct loom_pipeline_transport_capture_t {
  // Position in the source worker's original formal argument tuple.
  uint16_t argument;
  // Byte displacement multiplied by that captured scalar value.
  int64_t coefficient;
} loom_pipeline_transport_capture_t;

// An outer address coordinate that changes only after complete periods.
// For record i the window index is (i / period / periods) % count.
typedef struct loom_pipeline_transport_window_t {
  // Number of visits to a complete inner address period in one window.
  uint64_t periods;
  // Number of distinct windows before returning to the original base.
  uint64_t count;
  // Byte displacement from one window's base to the next.
  int64_t byte_stride;
} loom_pipeline_transport_window_t;

// One projection of a borrowed record. The other endpoint traverses an
// enclosing allocation or longer-lived record. A single admission may own
// several ordered copies, with independent addresses and one completion.
typedef struct loom_pipeline_transport_phase_t {
  // Destination reservation or source acquisition for each transfer.
  const loom_channel_plan_action_t* admission;
  // Destination publication or source release after the copy completes.
  const loom_channel_plan_action_t* completion;
  // Canonical movement site executed throughout this sequence.
  const loom_kernel_async_transfer_t* transfer;
  // Number of completed transfers within each enclosing lifetime, or the
  // upper bound when an indexed transport retains a loaded limit.
  uint64_t transfers;
  // Inner period in records, or the maximum period for a loaded limit.
  // Zero denotes an affine prefix with a captured length and no address wrap.
  uint64_t period;
  // First byte relative to the enclosing record or storage root.
  int64_t base_byte_offset;
  // Invariant captured terms added to base_byte_offset at each invocation.
  const loom_pipeline_transport_capture_t* captures;
  // Number of captured terms; zero preserves a completely static origin.
  iree_host_size_t capture_count;
  // Byte displacement per transfer within the address period.
  int64_t byte_stride;
  // Movement of the period's base, or NULL when all periods share a base.
  const loom_pipeline_transport_window_t* window;
  // Constant byte displacement within the record admitted for this transfer.
  int64_t record_byte_offset;
  // Innermost natural loop containing this phase, or LOOP_NEST_NONE.
  uint16_t scope;
  // Length of the slice of projections sharing this admission, in copy
  // order. Only a single-phase transport can own trailing projections.
  uint32_t piece_count;
} loom_pipeline_transport_phase_t;

// A field of a scalar or regularly spaced entries in one borrowed record.
typedef struct loom_pipeline_transport_field_t {
  // Byte location of the first value within the borrowed record.
  int64_t offset;
  // Distance between successive loads of this field, in bytes.
  int64_t stride;
  // Scalar width in bytes. Zero denotes an absent field.
  uint32_t width;
} loom_pipeline_transport_field_t;

// A borrowed record can select a prefix of a list, a byte displacement
// for each segment, and a prefix of records within each segment. Targets
// without a native realization execute the transfer worker itself.
typedef struct loom_pipeline_indexed_transport_t {
  // One outer read held for the entire phase.
  const loom_channel_plan_action_t* acquisition;
  // Load selecting a segment, its displacement if present.
  const loom_op_t* load;
  // Exclusive bound of the outer selection loop, loaded once if present.
  loom_pipeline_transport_field_t count;
  // Units of the outer bound per selected segment.
  uint64_t count_step;
  // Optional byte displacement of each independent traversal.
  loom_pipeline_transport_field_t displacement;
  // Optional loaded upper bound of the innermost counted loop.
  loom_pipeline_transport_field_t limit;
  // Units in the loaded bound consumed by one FIFO record.
  uint64_t step;
  // Proven divisor of the loaded bound. May exceed the induction step.
  uint64_t limit_multiple;
  // Maximum number of segments, exact when count is absent.
  uint64_t segments;
  // Inclusive lower bound on the displacement in the address expression.
  int64_t minimum;
  // Inclusive upper bound on the displacement in the address expression.
  int64_t maximum;
  // Proven divisor of every selected byte displacement.
  uint64_t displacement_multiple;
  // Independent consumers of each complete input record when this worker
  // immediately copies the published record to other FIFOs.
  const loom_channel_identity_t* const* destinations;
  // Number of copies per record. Zero leaves the transfer on its own FIFO.
  iree_host_size_t destination_count;
  // The selected inner prefix can have no records.
  bool limit_may_be_empty;
  // Selection fills successive pieces of each admitted record. Otherwise
  // each segment traverses a sequence of complete records.
  bool within_record;
  // Record projections relative to the selected origin, in transfer order.
  loom_pipeline_transport_phase_t phases[];
} loom_pipeline_indexed_transport_t;

// One source lifetime feeding independently published records in ordered
// phases. Source stability and physical transport support are separate gates.
typedef struct loom_pipeline_transport_input_t {
  // Acquired source record, or NULL for views with enclosing storage lifetime.
  const loom_channel_plan_action_t* acquisition;
  // Final source release after every phase in that acquisition, or NULL.
  const loom_channel_plan_action_t* release;
  // Number of source acquisitions; one for enclosing storage lifetimes.
  uint64_t admissions;
  // Complete transfer patterns in structural execution order. Loop scopes
  // distinguish repeated interleaving from consecutive phase loops.
  const loom_pipeline_transport_phase_t* phases;
  // Number of structural phases, independent of dynamic visits.
  iree_host_size_t phase_count;
} loom_pipeline_transport_input_t;

typedef struct loom_pipeline_transport_t {
  // One traversal controlled by a borrowed displacement and optional
  // length, including any distribution of each record. Excludes steps.
  const loom_pipeline_indexed_transport_t* indexed;
  // All observable sites in structural execution order. Counts in this plan
  // describe one iteration when the worker has a captured channel repeat,
  // or the complete invocation otherwise. The traversal visits loop bodies
  // before their continuations; NULL when ordinary execution is required.
  // Borrowed movement retains each site's execution scope, including admission
  // and release outside inner transfer loops. Record-batch lifetime and replay
  // order are retained separately below.
  const loom_pipeline_transport_step_t* steps;
  // Number of structural communication sites, independent of dynamic visits.
  iree_host_size_t count;
  // Borrowed movement streams in CFG execution order, independent of block
  // storage order. Each stream completes its groups before the next block.
  const loom_kernel_async_stream_t* const* streams;
  // Number of movement-bearing blocks on the execution chain.
  iree_host_size_t stream_count;
  // Complete borrowed-input lifetime and address proof, or NULL when the
  // sequence needs more general instruction execution. Borrowed from arena.
  const loom_pipeline_transport_input_t* input;
  // One independently acquired record, split among one or more destinations
  // in transfer order. A selected output borrows the indexed phase.
  const loom_pipeline_transport_phase_t* output;
  // Source-record cohorts whose complete ownership is transferred through
  // channel.copy. Empty for ordinary instruction-executing channel use.
  const loom_pipeline_transport_cohort_t* cohorts;
  // Number of channel transport cohorts in one ordered execution.
  iree_host_size_t cohort_count;
  // Ordered record sequences retaining a common lifetime and destination set.
  const loom_pipeline_transport_batch_t* batches;
  // Number of independently owned source sequences.
  iree_host_size_t batch_count;
  // Independently reclaimed records requiring ordered copies, or NULL.
  // Fixed-destination one-pass streams use their existing batches directly.
  const loom_pipeline_transport_copy_stream_t* copy_stream;
  // Exact cycles consisting of one record from each prefix batch followed by
  // a complete run of the final batch. Every copy consumes one blocking read
  // admission; zero when that ordered, non-retained shape is not established.
  uint64_t prefix_cycles;
  // Exact copy spans indexed by natural loop, retained for nonuniform programs
  // and for ordering between several batches.
  const loom_pipeline_transport_loop_t* copy_loops;
  // Number of copy-loop spans; zero for a single uniform batch or
  // straight-line.
  iree_host_size_t copy_loop_count;
  // Number of uniform repetitions of the whole borrowed-movement sequence, or
  // zero when sites have different loop scopes or execution counts. A
  // straight-line invocation has one; a single body has its exact trip count.
  // Channel-copy batches instead retain their own admission and replay counts.
  uint64_t repetitions;
  // Controlling recurrence when all borrowed-movement sites belong to one
  // repeated body; NULL for straight-line or nonuniform scoped execution.
  // Borrowed from the worker's retained CFG snapshot.
  const loom_value_fact_induction_t* induction;
  // Every external source byte read by this worker stays stable across all
  // constructions that can coexist with it. Other bytes may be outputs.
  bool sources_stable;
  // Each output record has sole access to its external bytes until this
  // construction joins. External writes must finish before that join.
  bool destination_exclusive;
  // Concatenating each batch's complete dynamic visits preserves copy order.
  // Otherwise a repeated loop interleaves batches; physical sharing must use
  // the retained stream or prefix-cycle order instead of whole-batch repeats.
  bool batches_in_order;
} loom_pipeline_transport_t;

// One independently advancing FIFO endpoint and its enclosing memory views.
// Retained source records and ordered phases have a wider ownership interval.
static inline const loom_pipeline_transport_phase_t*
loom_pipeline_transport_single_phase(
    const loom_pipeline_transport_t* transport) {
  if (transport->indexed) {
    return NULL;
  }
  const loom_pipeline_transport_input_t* input = transport->input;
  return input && !input->acquisition && input->phase_count == 1
             ? &input->phases[0]
             : transport->output;
}

// Finite interpretation of one retained lifetime or independent-record cycle.
// Iteration stops at the owning scope; outer repetitions remain separate.
typedef struct loom_pipeline_transport_copy_cursor_t {
  // Next dynamic copy visit, or end when this source lifetime is complete.
  const loom_pipeline_transport_copy_t* next;
  // One past this lifetime or cycle's structural copy span.
  const loom_pipeline_transport_copy_t* end;
  // Borrowed exact loop spans owned by the transport analysis.
  const loom_pipeline_transport_loop_t* loops;
  // Arena-owned remaining iterations, indexed by loop.
  uint64_t* remaining;
  // Admission scope excluded from expansion, or LOOP_NEST_NONE.
  uint16_t scope;
} loom_pipeline_transport_copy_cursor_t;

// Initializes a cursor for a transport containing a nonuniform copy program.
// Only mutable loop counters allocate; straight-line programs need no storage.
iree_status_t loom_pipeline_transport_copy_cursor_initialize(
    const loom_pipeline_transport_t* transport,
    const loom_pipeline_transport_batch_t* batch, iree_arena_allocator_t* arena,
    loom_pipeline_transport_copy_cursor_t* out_cursor);

// Initializes interpretation of one complete independent-record stream cycle.
// The transport owns a copy_stream; its enclosing repetitions remain separate.
iree_status_t loom_pipeline_transport_stream_cursor_initialize(
    const loom_pipeline_transport_t* transport, iree_arena_allocator_t* arena,
    loom_pipeline_transport_copy_cursor_t* out_cursor);

// Returns the next copy in exact execution order, or NULL after one lifetime.
const loom_pipeline_transport_copy_t* loom_pipeline_transport_copy_cursor_next(
    loom_pipeline_transport_copy_cursor_t* cursor);

// A strand that visits every channel action once per unit of one captured
// value. The range bounds storage and descriptor selection. The capture
// determines the number of actions actually executed in each invocation.
typedef struct loom_pipeline_channel_repeat_t {
  // SSA identity in the construction containing the strand call.
  loom_value_id_t count;
  // Position of the count in the strand's original formal argument tuple.
  uint16_t argument;
  // Inclusive lower bound on the number of iterations, possibly zero.
  uint64_t minimum;
  // Inclusive upper bound on the number of iterations.
  uint64_t maximum;
  // Every possible iteration count is divisible by this positive value.
  uint64_t multiple;
} loom_pipeline_channel_repeat_t;

typedef struct loom_pipeline_worker_t {
  // Authored strand and its ordinary call, borrowed through consuming rewrite.
  const loom_pipeline_resource_strand_t* source;
  // Visible body bound by the call's actual captures. Shared definitions remain
  // immutable until the materialization owner has assigned distinct instances.
  loom_func_like_t function;
  // Borrowed construction-owned geometry in source axis order.
  const loom_pipeline_worker_axis_t* axes;
  // Number of worker axes.
  iree_host_size_t rank;
  // Arena-owned channel bindings, indexed by ascending formal value ID.
  const loom_pipeline_channel_binding_t* bindings;
  // Number of channel formals in bindings.
  iree_host_size_t binding_count;
  // Immutable solution for this body, target, and captured argument facts.
  const loom_value_fact_table_t* facts;
  // Closed constant producers not representable by scalar facts, indexed by
  // formal argument. NULL when every capture uses facts or runtime bindings.
  // Producers remain immutable through the consuming worker rewrite.
  const loom_op_t* const* literal_captures;
  // Ordinal domain shared by workers with the same solution. Restore it
  // before querying plans and release it before inspecting another worker.
  loom_local_value_domain_t* value_domain;
  // Communication membership and actions established in this occurrence.
  loom_channel_plan_t channels;
  // Shared runtime multiplicity of all channel sites, or NULL for fixed
  // counts, control-dependent rates, or a count unavailable at the call.
  const loom_pipeline_channel_repeat_t* channel_repeat;
  // FIFO credit deltas and borrowed-payload record correspondence, or the
  // record-aware realization requirement.
  loom_channel_completion_t completion;
  // Shared movement and completion edges. Transport planning may intern
  // additional element projections in the movement's expression context.
  loom_kernel_synchronization_legality_result_t* asynchronous;
  // Complete communication-only execution when no residual effects or control
  // require a processor. Physical owners consume this instead of walking IR.
  loom_pipeline_transport_t transport;
  // CFG topology retained for scheduling and handoff analysis.
  const loom_cfg_graph_t* graph;
  // Structural block order, with loop bodies before their continuations.
  // Conditional alternatives retain structural order, not a promise of visits;
  // execution_counts qualifies which sites have an exact dynamic frequency.
  // NULL for cyclic control without a reducible channel execution model.
  const uint16_t* block_order;
  // Per-block bounds for channel completion, even when part of the CFG is
  // unbounded. NULL when the body has no channel actions.
  const uint64_t* block_execution_bounds;
  // Retained block multiplicity, including visits on return at reconvergence
  // when an unknown trip count prevents a whole-worker progress proof.
  loom_cfg_execution_counts_t execution_counts;
  // Loop trip bounds retained with execution_counts. A header with an exact
  // positive execution count has an exact trip count. NULL when block counts
  // are unavailable.
  const uint64_t* loop_trip_bounds;
  // Locally variable trip counts, independent of how often an outer loop
  // enters the header. NULL when all finite trips are exact.
  const bool* variable_trips;
} loom_pipeline_worker_t;

// Exact invocations per block when all paths and loop trips are fixed.
static inline const uint64_t* loom_pipeline_worker_exact_counts(
    const loom_pipeline_worker_t* worker) {
  return worker->execution_counts.path == LOOM_CFG_EXECUTION_PATH_FIXED
             ? worker->execution_counts.values
             : NULL;
}

// Analysis of one pipeline and its child constructions. The sources and fact
// resolvers are immutable throughout analysis. The arena retains the selected
// workers and their solutions through the consuming rewrite.
typedef struct loom_pipeline_worker_scope_t {
  // Owns the shared source access graphs and borrows the module and arena.
  loom_storage_access_scope_t storage_access;
  // Immutable channel-aware helper summaries, indexed by symbol, or NULL.
  const loom_channel_plan_callable_t* const* callables;
  // One plan per occurrence, indexed by the pipeline's worker ordinal.
  loom_pipeline_worker_t* workers;
  // Maps each distinct set of inference inputs to its first worker ordinal.
  loom_intern_table_t solutions;
} loom_pipeline_worker_scope_t;

// Reserves all worker occurrences. Each range is built exactly once.
iree_status_t loom_pipeline_worker_scope_initialize(
    loom_module_t* module, iree_arena_allocator_t* arena,
    iree_host_size_t worker_count,
    const loom_channel_plan_callable_t* const* callables,
    loom_pipeline_worker_scope_t* out_scope);

// Binds every outlined strand in one construction occurrence. The construction
// facts and local resources are already computed. incoming is indexed in
// ascending value_id order. Incoming channels retain
// their originating construction instead of being reconstructed from addresses
// or payload types. The scope supplies visible channel-aware helper summaries.
// Each worker has its own communication plan. Workers with the same inference
// inputs share body facts, forwarding classes, and movement proofs. Target
// selection consumes these results without rewalking source.
// functions optionally supplies an independent callable instance per strand;
// NULL analyzes the original definitions. Instances preserve the source call
// signature. The realization owner creates them before this analysis, so all
// facts and selected sites already name the bodies that will be consumed.
// Writes resources->strand_count entries beginning at first_worker in scope.
// No source mutation occurs. All plans and their domains live in arena, while
// the module ordinal scratch is available on return. Rejected authored input
// emits a diagnostic and leaves out_valid false; status carries allocation or
// diagnostic emission failure. The caller admits all resources before mutation.
iree_status_t loom_pipeline_workers_build(
    loom_pipeline_worker_scope_t* scope, iree_host_size_t first_worker,
    const loom_pipeline_resources_t* resources,
    const loom_value_fact_table_t* construction_facts,
    const loom_pipeline_channel_binding_t* incoming,
    iree_host_size_t incoming_count, const loom_func_like_t* functions,
    iree_diagnostic_emitter_t diagnostic_emitter, bool* out_valid);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_ANALYSIS_PIPELINE_WORKERS_H_
