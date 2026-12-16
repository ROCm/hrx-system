// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVER_REGISTRY_H_
#define LOOM_SERVE_SERVER_REGISTRY_H_

#include "loom/runtime/parameter/activation.h"
#include "loom/runtime/parameter/residency.h"
#include "loom/runtime/program/compilation.h"
#include "loom/runtime/wake.h"
#include "loom/serve/server/configuration.h"
#include "loom/serve/server/model_resolution.h"
#include "loom/serve/service/service.h"
#include "loom/service/telemetry/record.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_serve_registry_t loom_serve_registry_t;

// Optional owner-side observation after service progress and before model
// retirement. It copies terminal observations without retaining model storage.
typedef struct loom_serve_registry_observer_t {
  // Borrowed adapter state for the synchronous service traversal.
  void* self;
  // Reports actual progress. Failure is an application failure.
  iree_status_t (*observe)(void* self, iree_host_size_t index, bool stopping,
                           bool* out_progress);
} loom_serve_registry_observer_t;

// Independently controlled roles declared by the model document. Primary is
// the default for unqualified parameter controls. Image denotes a text input
// projector, not the primary computation of an image-generation service.
typedef enum loom_serve_model_component_e {
  LOOM_SERVE_MODEL_COMPONENT_PRIMARY = 0,
  LOOM_SERVE_MODEL_COMPONENT_IMAGE,
  LOOM_SERVE_MODEL_COMPONENT_COUNT,
} loom_serve_model_component_t;

// Facts the registration owner can publish about the first failure. Later
// failures may join the owned status without changing this description.
typedef struct loom_serve_registration_error_t {
  // Primary operation code, or OK when no failure was recorded.
  iree_status_code_t code;
  // Static explanation safe for any observer. Present for every failure.
  const char* summary;
  // Primary message borrowed from a configuration or management operation.
  // Empty for execution errors, which can originate in a caller's request.
  iree_string_view_t management_detail;
} loom_serve_registration_error_t;

// Owner-only observation of one component. Snapshots copy accounting; strings,
// diagnostics, and compilation evidence remain borrowed through this owner
// turn. Observation never prepares or activates a component.
typedef struct loom_serve_registration_parameters_t {
  // Static preparation/lifetime phase name, separate from weight activation.
  const char* phase;
  // A residency exists and parameters below describes it.
  bool prepared;
  // Quiescent release is supported, possibly by retiring an optional model.
  bool deactivatable;
  // Copied parameter-only accounting, meaningful only when prepared is true.
  loom_runtime_residency_snapshot_t parameters;
  // Failure of this component, independent of the parent service.
  loom_serve_registration_error_t error;
  // Borrowed cumulative compilation evidence, or NULL for no separate report.
  const loom_runtime_compilation_report_t* compilation;
  // Optional-component preparation elapsed in ns; primary timing is
  // registry-owned.
  uint64_t preparation_duration_ns;
} loom_serve_registration_parameters_t;

// One owner-turn inventory shared by status and manual eviction.
typedef struct loom_serve_parameter_inventory_t {
  // Per-component observations; a NULL phase means no preparation evidence.
  loom_serve_registration_parameters_t
      components[LOOM_SERVE_MODEL_COMPONENT_COUNT];
  // Bitset of resident components eligible for this model's manual trim.
  uint32_t trimmable;
  // Static explanation when trim conflicts with current ownership or policy.
  // No blocker and no eligible components means the weights are already cold.
  const char* trim_blocker;
} loom_serve_parameter_inventory_t;

enum loom_serve_registration_prepare_flag_bits_e {
  // Irrevocably stops preparation while joining accepted work.
  LOOM_SERVE_REGISTRATION_PREPARE_FLAG_CANCEL = 1u << 0,
  // Current inference or explicit primary warmup permits early parameter
  // admission. Registration and retention policy alone never supply demand.
  LOOM_SERVE_REGISTRATION_PREPARE_FLAG_DEMAND = 1u << 1,
};
typedef uint32_t loom_serve_registration_prepare_flags_t;

// A modality's owned preparation/retirement operation. All methods run on the
// serialized serving owner and never wait. Wake callbacks only schedule that
// owner. The declaration and factory remain borrowed through destruction.
typedef struct loom_serve_registration_t {
  // Owned modality operation, independent of any management connection.
  void* self;
  // Advances preparation or irrevocable cancellation. A nonterminal result
  // owes a wake after accepted work retires. Only terminal success publishes
  // a service using the supplied stream, cumulative counters and terminal
  // latency distributions; terminal failure still requires retire.
  // Copies compilation evidence on terminal completion, including failure.
  iree_status_t (*prepare)(void* self,
                           loom_serve_registration_prepare_flags_t flags,
                           bool* out_complete,
                           loom_serve_service_t* out_service,
                           loom_runtime_compilation_report_t* out_report);
  // Called after preparation terminates and service/tokenizer borrowers retire.
  // Drops service consumers, then waits by ownership wake, not readiness value.
  // Terminal success releases all model resources. Terminal failure retains
  // quiescent ownership for an explicit retry; no callback remains on failure.
  iree_status_t (*retire)(void* self, bool* out_complete);
  // Optional copied parameter state, queried only after successful prepare and
  // before retire. The adapter owns its actual parameter groups; neither the
  // registry nor the HTTP client gains a borrowed model or pool handle.
  loom_serve_registration_parameters_t (*parameters)(
      void* self, loom_serve_model_component_t component);
  // Optional, owned evidence from the immutable parameter loader. Queried
  // once on service failure, before releasing the model. OK includes pending.
  // This must never return a consuming invocation's status.
  iree_status_t (*query_activation_status)(
      void* self, loom_serve_model_component_t component);
  // Optional weight-only eviction policy. Applied on successful preparation
  // and ready policy changes, without allocation, submission or waiting.
  // Unpinning preserves operation-owned protection and all mutable state.
  void (*set_pinned)(void* self, loom_serve_model_component_t component,
                     bool pinned);
  // Advances explicit warmup after admitted service activity has retired.
  // Capacity waiting owns no device work; submitted readiness owes an owner
  // wake. Cancellation withdraws admission or joins accepted work. Terminal
  // native failure preserves resources until that registration retires. A
  // source preparation failure instead transfers a diagnostic to
  // out_component_status and completes without failing the parent service;
  // the component retains its own diagnostic for observation. The registry
  // checks the factory's shared failure channel before keeping service open.
  // Paired with parameters; no model handle escapes the adapter.
  iree_status_t (*activate)(void* self, loom_serve_model_component_t component,
                            loom_runtime_activation_flags_t flags,
                            loom_runtime_activation_phase_t* out_phase,
                            iree_status_t* out_component_status);
  // Releases reloadable parameter storage after admitted service activity has
  // retired. Preserves primary mutable state. Optional models may retire and
  // recreate fixed backing. Nonterminal success owes an owner wake after native
  // release or ownership retirement; repeated calls join that operation.
  // Called only when its snapshot permits deactivation. No wait.
  // Failure retires the registration; shared-resource failure is reported
  // independently by the factory.
  iree_status_t (*deactivate)(void* self,
                              loom_serve_model_component_t component,
                              bool* out_complete);
  // Frees the operation after successful retirement; no model resources remain.
  void (*destroy)(void* self);
} loom_serve_registration_t;

typedef struct loom_serve_registration_factory_t {
  // Borrowed application capabilities, live through registry destruction.
  void* self;
  // Supported configuration kinds as bit positions; zero disables management.
  uint32_t kinds;
  // Borrowed immutable group keys, live through registry destruction.
  iree_string_view_list_t device_names;
  // Number of immutable storage owners, independent of device count.
  iree_host_size_t pool_count;
  // Borrowed pool keys and qualified consumer membership through destruction.
  const loom_runtime_pool_binding_t* pools;
  // Shared cold-work sink for resolving local model cards before create.
  // An empty sink supports direct declarations only.
  loomc_task_sink_t resolution_sink;
  // Allocates an unstarted operation; performs no source I/O, model allocation
  // or submission. Failure returns no operation. Invoked after admission opens
  // or explicit activation, never for metadata-only registration alone.
  iree_status_t (*create)(void* self,
                          const loom_serve_model_configuration_t* configuration,
                          loom_runtime_wake_callback_t observer,
                          loom_runtime_telemetry_stream_t* stream,
                          iree_allocator_t host_allocator,
                          loom_serve_registration_t* out_registration);
  // Optional shared-resource failure query after a model operation fails.
  // Returns owned terminal failure if shared backing was disturbed, otherwise
  // OK so the registration retires independently. Never guesses from codes,
  // clears failure, waits or releases ownership. The factory owns this evidence
  // independently of any model that may have failed before service publication.
  iree_status_t (*query_status)(void* self);
} loom_serve_registration_factory_t;

typedef enum loom_serve_registration_phase_e {
  LOOM_SERVE_REGISTRATION_DECLARED = 0,
  LOOM_SERVE_REGISTRATION_PREPARING,
  LOOM_SERVE_REGISTRATION_READY,
  LOOM_SERVE_REGISTRATION_RETIRING,
  LOOM_SERVE_REGISTRATION_FAILED,
  LOOM_SERVE_REGISTRATION_RELEASE_FAILED,
} loom_serve_registration_phase_t;

typedef enum loom_serve_removal_e {
  LOOM_SERVE_REMOVAL_NONE = 0,
  LOOM_SERVE_REMOVAL_DRAIN,
  LOOM_SERVE_REMOVAL_ABORT,
} loom_serve_removal_t;

typedef enum loom_serve_parameter_operation_e {
  LOOM_SERVE_PARAMETER_OPERATION_NONE = 0,
  // Explicit warmup waiting for preparation, admitted work or physical
  // capacity.
  LOOM_SERVE_PARAMETER_OPERATION_WAITING,
  // Warmup has submitted its asynchronous parameter-readiness wait.
  LOOM_SERVE_PARAMETER_OPERATION_ACTIVATING,
  // Release waiting for admitted model work to retire.
  LOOM_SERVE_PARAMETER_OPERATION_DEACTIVATING,
} loom_serve_parameter_operation_t;

// Stable owner-only slot. Empty service.name marks an unused slot. A slot is
// reused only after every held claim, tokenizer task and model borrower
// retires. Service callbacks exist only while phase is READY. Other phases
// expose just immutable route/capacity-domain metadata and copied counters,
// never model pointers. The opaque capacity owner survives native retirement.
typedef struct loom_serve_registered_model_t {
  // Owning stable table, including while this slot is vacant or retiring.
  loom_serve_registry_t* registry;
  // Borrowed ready interface or metadata-only description for an owned model.
  loom_serve_service_t service;
  // Owned declaration for managed entries; empty name denotes borrowed service.
  loom_serve_model_configuration_t configuration;
  // Accepted cold card resolution, joined before modality construction or
  // removal. Borrows configuration until its terminal publication.
  loom_serve_model_resolution_t* resolution;
  // Owned modality operation, created lazily by admission or explicit
  // activation.
  loom_serve_registration_t registration;
  // Preparation/publication/retirement state, independent of admission.
  loom_serve_registration_phase_t phase;
  // Monotonic start of the current PREPARING interval; phase owns its validity.
  iree_time_t preparation_start;
  // Completed PREPARING intervals, excluding declared gaps and retirement.
  uint64_t preparation_duration_ns;
  // Irreversible unregister intent; drain can be escalated explicitly to abort.
  loom_serve_removal_t removal;
  // Reversible admission gate, not a residency or cancellation flag.
  bool closed;
  // Weight-only retention bits indexed by loom_serve_model_component_t.
  // Applied after preparation without activating parameters, retaining
  // sessions, or promising admission progress.
  uint8_t pinned_components;
  // loom_serve_model_component_t selected by the current or last operation.
  uint8_t parameter_component;
  // Components still owned by an accepted release, including the current one.
  uint32_t deactivating_components;
  // Mutually exclusive residency intent, independent of its HTTP connection.
  // Removal withdraws waiting admission and joins submitted activation first.
  loom_serve_parameter_operation_t parameter_operation;
  // Requests parked outside service admission on transport-owned storage.
  iree_host_size_t held_count;
  // Held inference requests, excluding tokenizer and retained-state utilities.
  iree_host_size_t parameter_demand_count;
  // Independent tokenizer processes still borrowing the model.
  iree_host_size_t tokenizer_count;
  // Copied scheduler observation for one response; never a readiness signal.
  loom_service_snapshot_t snapshot;
  // Final work totals after service destruction, or zero before publication.
  loom_service_telemetry_counters_t counters;
  // Final duration distributions after service destruction, or zero before
  // publication. Separate from counters copied into compact event records.
  loom_service_telemetry_latency_t latency;
  // Owned history shared with the live service; identity survives preparation.
  loom_runtime_telemetry_stream_t* stream;
  // Terminal failure and any joined causes, owned until removal.
  iree_status_t status;
  // First failure's operation and any authorized detail borrowed from status.
  loom_serve_registration_error_t error;
  // Independent immutable weight failures retained through service teardown.
  iree_status_t activation_status[LOOM_SERVE_MODEL_COMPONENT_COUNT];
  // Copied source diagnostics, independent of compiler and operation lifetimes.
  loom_runtime_compilation_report_t compilation;
  // Monotonic registration identity; zero denotes an externally owned service.
  uint64_t incarnation;
  // Changes on each admission transition, even when a later transition
  // restores the original gate. Scoped to this incarnation.
  uint64_t admission_revision;
  // Wall-clock Unix seconds at registration, fixed until deployment retirement.
  int64_t registered_unix_seconds;
  // Elapsed operations follow the serialized owner across worker handoffs.
  IREE_TRACE(struct {
    // Preparation or retirement, ending at its terminal result.
    iree_section_id_t lifecycle;
    // Explicit warmup or deactivation, including admission and readiness waits.
    iree_section_id_t parameters;
  } trace;)
} loom_serve_registered_model_t;

// Copies borrowed service interfaces into stable slots and reserves metadata
// capacity for managed registrations. Borrowed services remain externally owned
// and cannot be unregistered here. No source work or model allocation occurs.
iree_status_t loom_serve_registry_allocate(
    iree_host_size_t service_count, const loom_serve_service_t* services,
    iree_host_size_t managed_capacity,
    loom_serve_registration_factory_t factory, iree_allocator_t host_allocator,
    loom_serve_registry_t** out_registry);

// Requires the router to have retired. A failed model release preserves the
// entire registry and its borrowed factory/device owners; it is not permission
// to destroy their queues or pools. Successful destruction consumes registry.
iree_status_t loom_serve_registry_free(loom_serve_registry_t* registry);

iree_host_size_t loom_serve_registry_capacity(
    const loom_serve_registry_t* registry);
iree_host_size_t loom_serve_registry_count(
    const loom_serve_registry_t* registry);
// Appends the restartable managed deployments in one serialized registry turn.
// In-memory source packages have no durable locator and fail the whole export.
iree_status_t loom_serve_registry_write_catalog(
    const loom_serve_registry_t* registry, iree_string_builder_t* output);

// Monotonic epoch covering aggregate work, including retired registrations and
// borrowed services' earlier history. Fixed at construction: the earliest of
// registry creation and borrowed stream creation. Zero if any borrowed service
// lacks a counter epoch. This is not the start of an individual model's work.
iree_time_t loom_serve_registry_counters_since_ns(
    const loom_serve_registry_t* registry);
loom_serve_registered_model_t* loom_serve_registry_at(
    loom_serve_registry_t* registry, iree_host_size_t index);

// Borrows the compact runtime progression slots. Each occupied capability
// composes model service progress with this registry's preparation, parameter
// control, observation, and retirement; vacant slots have no vtable.
loom_runtime_service_t* loom_serve_registry_services(
    loom_serve_registry_t* registry);

// Supplies owner context for the next synchronous service traversal. The wake
// remains valid through accepted preparation/retirement; the observation is
// borrowed only during that traversal and never runs from asynchronous work.
void loom_serve_registry_set_advance_observer(
    loom_serve_registry_t* registry, loom_runtime_wake_callback_t wake,
    loom_serve_registry_observer_t observer);

// Snapshots service state only after publication and before retirement.
// Other states report their registration phase without calling a service.
// The registry owner serializes this query with model advancement/removal.
loom_service_snapshot_t loom_serve_registry_snapshot(
    const loom_serve_registered_model_t* model);

// Admission as seen by new requests. Accepted model and tokenizer work keep a
// closed gate draining; held requests wait outside it. Uses the same owner
// snapshot as the accompanying scheduler phase.
const char* loom_serve_registry_admission_phase(
    const loom_serve_registered_model_t* model,
    const loom_service_snapshot_t* snapshot);

// Whether new work can enter now. A weight release briefly holds arrivals
// even when the operator's admission gate is open.
bool loom_serve_registry_can_admit(const loom_serve_registered_model_t* model);

// Applies a validated drain or reopen on the serialized owner. Repeating the
// current state preserves outstanding confirmations for this registration.
void loom_serve_registry_set_admission_closed(
    loom_serve_registered_model_t* model, bool closed);

// Moves a validated declaration, including its owning allocator, into a
// stable slot on success, zeroing the caller's value. Failure changes neither.
// Resolves device binding before moving the declaration. Rejects unsupported
// kinds, ambiguous/missing devices, duplicate names and exhausted credit.
iree_status_t loom_serve_registry_register(
    loom_serve_registry_t* registry,
    loom_serve_model_configuration_t* configuration,
    iree_host_size_t* out_index);

// Resolves the current named speech registration and tries native admission
// on the serialized serving owner. Success with a stream moves the initialized
// request; NULL success is preparation/admission/queue pressure and leaves it
// with the caller. Waiting HTTP admissions retain priority. Failure leaves the
// request untouched. An accepted stream never rebinds to a later registration;
// its copied output/status can outlive model removal and registry destruction.
iree_status_t loom_serve_registry_try_open_speech(
    loom_serve_registry_t* registry, iree_string_view_t name,
    loom_serve_speech_request_t* request,
    loom_serve_speech_stream_t** out_stream);

// Uses the same speech admission and ownership policy for one-time uploads.
// The receipt publishes success only after the named voice is ready to use.
iree_status_t loom_serve_registry_try_upload_voice(
    loom_serve_registry_t* registry, iree_string_view_t name,
    loom_serve_speech_voice_request_t* request,
    loom_serve_speech_voice_upload_t** out_upload);

// Removes a published voice without activating a cold or drained model. Already
// accepted speech retains its captured voice through physical retirement.
iree_status_t loom_serve_registry_remove_voice(loom_serve_registry_t* registry,
                                               iree_string_view_t name,
                                               iree_string_view_t id);

// Resolves the current recognition registration under the same admission
// policy. A stream copies request options and accepts continuing normalized PCM
// with bounded frame credit. The caller owns its result until close; graceful
// removal waits for input completion/cancellation and physical retirement,
// while finalized documents can outlive the registration and registry.
iree_status_t loom_serve_registry_try_open_recognition(
    loom_serve_registry_t* registry, iree_string_view_t name,
    const loom_serve_recognition_request_t* request,
    loom_serve_recognition_stream_t** out_stream);

// Resolves the current text registration under the same admission policy.
// Success with a stream moves the JSON input and resolves its selectors.
// Pressure or failure leaves it untouched. Accepted requests use ordinary
// source policy, retained history, and packed execution. Ordered spans and
// validated final results belong to the caller until close, independently of
// removal.
iree_status_t loom_serve_registry_try_open_text(
    loom_serve_registry_t* registry, iree_string_view_t name,
    loom_serve_text_request_t* request, loom_serve_text_stream_t** out_stream);

// Resolves the current text registration and enqueues PIN, SUSPEND, or RELEASE
// against that incarnation's retained history. PIN/SUSPEND obey inference
// admission. RELEASE bypasses drain and held inference but uses the same
// bounded control slot; an unprepared model has no retained state and returns
// NOT_FOUND without preparing it. Success with a handle copies identifiers;
// NULL means preparation/queue pressure. Completion/status survive removal and
// same-name replacement. Named pins belong to their original registration,
// independently of control handles.
iree_status_t loom_serve_registry_try_open_text_checkpoint(
    loom_serve_registry_t* registry, iree_string_view_t name,
    const loom_serve_text_checkpoint_request_t* request,
    loom_serve_text_checkpoint_control_t** out_control);

// Seals admission; callers resolve held claims before the next advance.
// Repeated removal is idempotent, with abort escalation and explicit
// release-failure retry.
iree_status_t loom_serve_registry_remove(loom_serve_registered_model_t* model,
                                         loom_serve_removal_t mode);

// Requests selected-component release while preserving primary mutable state
// and retained sessions/checkpoints. Requires closed admission and an unpinned
// component whose adapter supports release; a metadata-only declaration is
// already cold. Elastic primary backing releases weights without re-JIT;
// optional fixed-backed components may instead retire and prepare on demand.
// Repeated requests for the same component are idempotent. Advance completes
// after admitted work, native release, and component ownership retire, without
// blocking the owner or unrelated services.
iree_status_t loom_serve_registry_deactivate(
    loom_serve_registered_model_t* model,
    loom_serve_model_component_t component);

// Borrows component diagnostics and snapshots residency without loading
// weights.
loom_serve_parameter_inventory_t loom_serve_registry_parameters(
    const loom_serve_registered_model_t* model);

// Releases eligible idle weight components while retaining the admission
// policy, programs, and mutable model state. An already cold model succeeds.
iree_status_t loom_serve_registry_trim(loom_serve_registered_model_t* model);

// Warms a healthy managed registration while leaving admission closed. Declared
// models first prepare; ready models finish admitted work before activation.
// Primary activation does not prepare optional components. Image activation
// prepares that component lazily and retains source failures locally.
// Duplicates for the same component are idempotent. Other residency operations
// conflict; removal cancels intent but joins accepted work before retirement.
iree_status_t loom_serve_registry_activate(
    loom_serve_registered_model_t* model,
    loom_serve_model_component_t component);

// Changes idempotent parameter-eviction policy on a healthy managed model,
// including metadata-only declarations. Does not load, allocate, alter
// admission or cancel accepted work. Pinning conflicts with deactivation;
// unregister discards policy only with the model's normal resource retirement.
iree_status_t loom_serve_registry_set_pinned(
    loom_serve_registered_model_t* model,
    loom_serve_model_component_t component, bool pinned);

// Cold declaration queries. No source access is needed to name these roles.
const char* loom_serve_model_component_name(
    loom_serve_model_component_t component);
bool loom_serve_registry_has_component(
    const loom_serve_registered_model_t* model,
    loom_serve_model_component_t component);

// Returns STOPPING for failure, abort, or completed graceful work.
// The router still owns held claims and external tokenizer lifetimes.
loom_runtime_service_flags_t loom_serve_registry_service_flags(
    const loom_serve_registered_model_t* model);

// Advances one lifecycle after the router advances its ready service. Package
// and native operation errors remain in the slot unless the factory reports
// shared-resource failure. Accepted borrowers retire before model destruction.
// Reports actual progress; otherwise waits for an installed ownership wake.
iree_status_t loom_serve_registry_advance(loom_serve_registry_t* registry,
                                          iree_host_size_t index,
                                          loom_runtime_wake_callback_t observer,
                                          bool* out_progress);
bool loom_serve_registry_pending(const loom_serve_registered_model_t* model);
const char* loom_serve_registry_phase(
    const loom_serve_registered_model_t* model);

// Cumulative preparation elapsed time, including its open interval. Zero
// before preparation; declared idle gaps and later parameter activation add
// none. Called only by the serialized owner; observation never advances
// preparation.
uint64_t loom_serve_registry_preparation_duration_ns(
    const loom_serve_registered_model_t* model);

// Totals include removed incarnations. False means a borrowed service omitted
// counters; unavailable totals are never presented as a complete partial sum.
bool loom_serve_registry_counters(
    const loom_serve_registry_t* registry,
    loom_service_telemetry_counters_t* out_counters);

// Latency totals include removed incarnations. False means a borrowed
// service omitted latency observations; the partial result must not be exposed
// as a complete server distribution.
bool loom_serve_registry_latency(const loom_serve_registry_t* registry,
                                 loom_service_telemetry_latency_t* out_latency);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // LOOM_SERVE_SERVER_REGISTRY_H_
