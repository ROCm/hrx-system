// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_SERVICE_OWNER_H_
#define LOOM_SERVE_SERVICE_TEXT_SERVICE_OWNER_H_

#include "iree/base/internal/arena.h"
#include "loom/runtime/execution/wait.h"
#include "loom/runtime/host/readiness.h"
#include "loom/runtime/telemetry/sample.h"
#include "loom/serve/service/text/checkpoint_request.h"
#include "loom/serve/service/text/epoch.h"
#include "loom/serve/service/text/eviction.h"
#include "loom/serve/service/text/heartbeat.h"
#include "loom/serve/service/text/input_count.h"
#include "loom/serve/service/text/parked.h"
#include "loom/serve/service/text/pending_queue.h"
#include "loom/serve/service/text/ring_control.h"
#include "loom/serve/service/text/scheduling_quantum.h"
#include "loom/serve/service/text/service.h"
#include "loom/serve/service/text/service_capacity.h"
#include "loom/serve/service/text/telemetry.h"
#include "loom/service/execution_reconfiguration.h"
#include "loom/service/telemetry/tracing.h"

// Device work retained until readiness is consumed by the model owner.
typedef enum loom_serve_text_work_e {
  TEXT_WORK_NONE,
  TEXT_WORK_EPOCH,
  // Accepted epoch allocations precede independent native reclamation.
  TEXT_WORK_EPOCH_ALLOCATIONS,
  TEXT_WORK_CHECKPOINT,
  TEXT_WORK_TRIM,
  TEXT_WORK_RESERVE,
  TEXT_WORK_RETAIN,
  TEXT_WORK_PREFIX,
  TEXT_WORK_GROW,
  // Suspension of idle detached histories chosen to make room for admission.
  TEXT_WORK_PARK,
  // Capture of a running request's K/V for suspension, and its restore.
  TEXT_WORK_SUSPEND,
  TEXT_WORK_RESUME,
} loom_serve_text_work_t;

// Exclusive host/VM borrow; input preparation may overlap an accepted epoch.
typedef enum loom_serve_text_cpu_work_e {
  TEXT_CPU_WORK_NONE,
  TEXT_CPU_WORK_PREPARE,
  TEXT_CPU_WORK_OUTPUT,
  TEXT_CPU_WORK_INPUT_COUNT,
  TEXT_CPU_WORK_GROW,
} loom_serve_text_cpu_work_t;

// An HTTP request waiting for its checkpoint to be read back from disk on
// every shard of its ring. Its request claim is retained.
typedef struct loom_serve_text_held_t {
  loom_serve_http_claim_t* claim;
  loom_serve_text_receipt_t receipt;
} loom_serve_text_held_t;

// Serialized service ownership shared by request admission, device epochs,
// and retirement. CPU jobs borrow only the fields described by their phase.
struct loom_serve_text_service_t {
  // Allocator for the service's host-only storage.
  iree_allocator_t host_allocator;
  // Borrowed model residency and its single host execution owner.
  loom_serve_text_model_t* model;
  // Borrowed optional image computation with independent preparation/residency.
  loom_service_finite_component_t* image;
  // Lazy independent projection owner; text-only requests allocate no window.
  loom_serve_text_media_projector_t* projector;
  // Last receipt in the current finite lookahead window; later arrivals do not
  // postpone a gathered cohort. Zero means no lookahead is pending.
  uint64_t media_preparation_end;
  // Native choice pool and text policy, joined before model retirement.
  loom_service_execution_reconfiguration_t* reconfiguration;
  // Borrowed deployment name, independent of the source policy identity.
  iree_string_view_t name;
  // Borrowed ring membership; count below two leaves every sharded path inert.
  loom_serve_text_shard_t shard;
  // A round its ring decided that this shard cannot follow yet, while a peer
  // is ahead of it; it follows it before anything else. Zero value when none.
  loom_serve_text_shard_decision_t ring_owed;
  // This shard's submissions and the time when it first owed ring_owed; zero
  // time while it owes nothing.
  struct {
    uint64_t submission;
    iree_time_t time;
  } ring_owed_since;
  // This admission pass found the spill RAM budget too full to park and is
  // waiting for disk writes to return it; their completion wakes the owner.
  bool spill_paused;
  // Epochs this shard has submitted; every shard of a ring submits the same
  // sequence, so the count names the same packet on every card.
  uint64_t ring_submissions;
  // Identity of the packet the last submission planned; see submitted in
  // shard.h.
  uint64_t ring_plan;
  // Number of allocated device/session rows.
  iree_host_size_t row_count;
  // Resident owner ceiling, independent of active epoch size; zero is
  // unbounded.
  iree_host_size_t max_sessions;
  // Cold replacement directory, private to its CPU task until readiness joins.
  loom_serve_text_service_capacity_t growth;
  // Output bound when the client omits one.
  iree_host_size_t default_max_tokens;
  // Immutable model epoch geometry and execution choices.
  loom_serve_text_epoch_options_t scheduling;
  // Owner-local policy and the immutable decision retained through completion.
  struct {
    // Deployment objective and bounded feedback state.
    loom_serve_text_scheduling_quantum_t policy;
    // Demand and selection for the currently submitted publication group.
    loom_serve_text_scheduling_quantum_publication_t publication;
  } scheduling_quantum;
  // Rotating admission priority, independent of row or request identity.
  iree_host_size_t cursor;
  // Irreversible admission seal after stop or a terminal service failure.
  bool stopping;
  // Proactor-timed reporting of copied state, independent of model readiness.
  loom_serve_text_heartbeat_t heartbeat;
  // Independent CPU/device publication; only the owner mutates model state.
  loom_runtime_readiness_t readiness;
  // Independent finite CPU borrower, reusable after final release.
  loom_runtime_readiness_task_t cpu_task;
  // Captured device dependency, independent of CPU preparation.
  loom_runtime_execution_wait_t device_wait;
  // Owner's device operation, retained until readiness is consumed.
  struct {
    // Owner-only operation discriminator; NONE means no callback is accepted.
    loom_serve_text_work_t work;
    // Exact work and feedback values captured by submission.
    loom_runtime_execution_frontier_t frontier;
    // Host observation before registering this operation's readiness wait.
    iree_time_t start_time;
    // Accepted epoch through readiness collection; zero for maintenance work.
    IREE_TRACE(iree_section_id_t section;)
  } completion;
  // Exclusive host/VM borrow, cleared only after task process release. Input
  // preparation selects among idle rows and may overlap device epoch work on
  // active rows; the owner leaves all idle completions unchanged until release.
  loom_serve_text_cpu_work_t cpu_work;
  // Owned request rejection published separately from terminal CPU failure.
  iree_status_t cpu_rejection;
  // Retained cohort inputs and feedback through response CPU release.
  loom_serve_text_epoch_t epoch;
  // Independent known-input output bytes retained through response CPU release.
  loom_serve_text_capture_snapshot_t* capture;
  // One delivery receipt retaining validated names through device readiness.
  loom_serve_text_checkpoint_operation_t control;
  // Client control being applied to every shard of the ring, answered once they
  // agree; NULL outside a ring or while none is outstanding.
  loom_serve_text_ring_control_t* ring_control;
  // Stateless CPU input queries, independent of generation rows and capacity.
  loom_serve_text_input_count_t input_counts;
  // Requests asked again on each owner turn until fan-out stops deferring.
  struct {
    iree_host_size_t count;
    iree_host_size_t capacity;
    loom_serve_text_held_t* values;
  } held;
  // Single-owner observation; CPU jobs never publish into this stream.
  loom_serve_text_telemetry_t telemetry;
  // Stable queued claims and selected-attempt bookkeeping, not device rows.
  loom_serve_text_pending_queue_t pending;
  // Request policy over the logical pool, not a second block allocator.
  struct {
    // Immutable logical geometry; availability is queried at observation.
    loom_serve_text_pool_usage_t geometry;
    // One maintenance cut, retained through independent release or exclusive
    // relocation. They cannot overlap and share this observation record.
    struct {
      // Retired rows released storage since the last accepted capture.
      bool pending;
      // Host observation time before submitting maintenance.
      iree_time_t start_time;
      // Exclusive relocation result, or the independent release counter origin
      // until collection replaces it with the completed delta.
      loom_serve_text_trim_result_t result;
    } trim;
  } pool;
  // Named native endpoints and their immutable host continuation state.
  loom_serve_text_checkpoint_registry_t checkpoints;
  // Evictable idle histories, independent of execution rows and explicit pins.
  loom_serve_text_session_cache_t cache;
  // Conversations parked out of the cache, holding only store snapshots.
  loom_serve_text_parked_list_t parked;
  // Size-aware parking of those histories under pool pressure; off unless the
  // model parks into a snapshot store.
  loom_serve_text_eviction_t eviction;
  // Shared consumed-token frontiers, independent of completed chat histories.
  loom_serve_text_prefix_cache_t prefixes;
  // Shared CPU encoding scratch, copied into consumer-owned staged output.
  iree_string_builder_t scratch;
  // Shared validated tool records used after complete source parsing.
  loom_serve_text_tool_calls_t tool_calls;
  // Completion parser/formatter backing reused by all serialized output jobs.
  loom_serve_text_chat_scratch_t completion_scratch;
  // Stable retained records backed by the shared application host block pool.
  iree_arena_allocator_t session_records;
  // Owned directory sharing one model, command set and timeline.
  loom_serve_text_session_t** sessions;
  // Reusable readiness entries, indexed by resident identity, not span ordinal.
  loom_serve_ready_span_t* ready;
  // Suspension of running requests; see preemption.h.
  struct {
    // Request whose resumed reservation the owner awaits, or NULL.
    loom_serve_text_session_t* reserving;
    // Request whose suspension or restore the owner awaits, or NULL.
    loom_serve_text_session_t* moving;
    // Rows the ring had placed on every card as of the last pass.
    uint64_t placed;
    // Victim selection scratch with capacity entries each.
    iree_host_size_t capacity;
    loom_runtime_spill_entry_t* entries;
    size_t* victims;
    // Rounds catch_up skips, with pending capacity plus two per row; see
    // loom_serve_text_preemption_held.
    loom_serve_text_shard_sequence_t* held;
    // Completed suspensions and resumes since the service started.
    uint64_t suspensions;
    uint64_t resumes;
  } preemption;
};

// Whether a CPU or device loan excludes another model-owner operation.
bool loom_serve_text_has_work(const loom_serve_text_service_t* service);

// Registers readiness for the just-submitted frontier without waiting.
iree_status_t loom_serve_text_await_work(loom_serve_text_service_t* service,
                                         loom_serve_text_work_t work);

// Lends the model and phase-specific host payload to one finite CPU job.
void loom_serve_text_schedule_cpu(loom_serve_text_service_t* service,
                                  loom_serve_text_cpu_work_t work,
                                  loom_runtime_cpu_work_fn_t run);

// Ends an admitted request without output, with its diagnostic code if any,
// and releases its row to the ring. The caller resets the row.
void loom_serve_text_request_cancel(loom_serve_text_service_t* service,
                                    loom_serve_text_session_t* session);

// Records a park or wake of |histories| idle histories with the spill store's
// totals after it.
void loom_serve_text_record_spill(loom_serve_text_service_t* service,
                                  const loom_runtime_telemetry_event_t* event,
                                  uint64_t histories, uint64_t bytes);
// Samples published counters and retained operations on the serialized owner.
iree_status_t loom_serve_text_sample(void* self,
                                     loom_runtime_telemetry_sample_sink_t sink);

// Publishes owner-only model/session facts to the heartbeat snapshot.
void loom_serve_text_observe(loom_serve_text_service_t* service,
                             const char* phase);

#endif  // LOOM_SERVE_SERVICE_TEXT_SERVICE_OWNER_H_
