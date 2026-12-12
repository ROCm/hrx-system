// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_SCHEDULING_QUANTUM_H_
#define LOOM_SERVE_SERVICE_TEXT_SCHEDULING_QUANTUM_H_

#include "loom/runtime/program/variant_pool.h"

#ifdef __cplusplus
extern "C" {
#endif

// Service-owned scheduling state that produced one immutable publication.
typedef enum loom_serve_text_scheduling_quantum_state_e {
  // The deployment target is zero; exact wide scheduling is selected.
  LOOM_SERVE_TEXT_SCHEDULING_QUANTUM_DISABLED = 0,
  // No decode-versus-prefill contention exists; exact wide scheduling is
  // selected without discarding a learned contended limit.
  LOOM_SERVE_TEXT_SCHEDULING_QUANTUM_WIDE,
  // The first contended publication is establishing a desired token limit.
  LOOM_SERVE_TEXT_SCHEDULING_QUANTUM_SEARCH,
  // A learned desired token limit is active for this publication.
  LOOM_SERVE_TEXT_SCHEDULING_QUANTUM_TRACK,
  // An indivisible semantic minimum raised the desired token limit.
  LOOM_SERVE_TEXT_SCHEDULING_QUANTUM_FLOOR,
} loom_serve_text_scheduling_quantum_state_t;

// Complete publication demand at one legal host scheduling boundary.
typedef struct loom_serve_text_scheduling_quantum_demand_t {
  // Whether credited generation and ready prefill work coexist.
  bool contended;
  // Sum of indivisible work across the complete publication group.
  iree_host_size_t minimum_token_count;
  // Exact work-conserving first-plus-continuation token count.
  iree_host_size_t maximum_token_count;
  // Number of device epochs in this immutable publication group.
  iree_host_size_t device_epoch_count;
} loom_serve_text_scheduling_quantum_demand_t;

// One immutable token-limit decision retained through model completion.
typedef struct loom_serve_text_scheduling_quantum_selection_t {
  // Controller state that produced this selection.
  loom_serve_text_scheduling_quantum_state_t state;
  // Unclamped controller request used to attribute a legal bound.
  iree_host_size_t requested_token_limit;
  // Total input limit across the complete publication group.
  iree_host_size_t token_limit;
  // Whether saturation can contribute low-duration growth evidence.
  bool growth_eligible;
} loom_serve_text_scheduling_quantum_selection_t;

// Completed publication feedback. Only successfully retired groups are
// observed; failures never manufacture controller evidence.
typedef struct loom_serve_text_scheduling_quantum_observation_t {
  // Whether credited generation and ready prefill work coexisted.
  bool contended;
  // Controller state that produced the retired publication.
  loom_serve_text_scheduling_quantum_state_t state;
  // Sum of indivisible work in the immutable publication group.
  iree_host_size_t minimum_token_count;
  // Exact work-conserving endpoint for the immutable publication group.
  iree_host_size_t maximum_token_count;
  // Unclamped request retained from selection.
  iree_host_size_t requested_token_limit;
  // Selected total input limit across the complete publication group.
  iree_host_size_t token_limit;
  // Inputs actually scheduled across the first and continuation packets.
  iree_host_size_t scheduled_token_count;
  // Prompt inputs actually scheduled across both packets.
  iree_host_size_t prefill_token_count;
  // Number of pre-issued device epochs in the publication group.
  iree_host_size_t device_epoch_count;
  // Whether selection was unclamped at either demand bound.
  bool growth_eligible;
  // Host submission-to-owner-readiness duration in nanoseconds.
  iree_duration_t duration;
} loom_serve_text_scheduling_quantum_observation_t;

// Allocation-free state owned and mutated only by the serialized text service.
typedef struct loom_serve_text_scheduling_quantum_t {
  // Immutable target duration in nanoseconds; zero disables the controller.
  iree_duration_t target;
  // Desired aggregate token limit; zero means no contended observation yet.
  iree_host_size_t desired_token_limit;
  // Largest useful exact-wide observation for each supported device topology.
  // Entries are indexed by device epoch count minus one. Selection prefers its
  // exact topology and uses the other only when no exact prefill was observed.
  struct {
    // Whether all fields in this observation are available.
    bool valid;
    // Inputs actually scheduled by the exact-wide publication.
    iree_host_size_t scheduled_token_count;
    // Host submission-to-owner-readiness duration in nanoseconds.
    iree_duration_t duration;
  } wide[2];
  // One low-duration observation awaiting compatible confirmation.
  struct {
    // Whether a compatible saturated low observation is pending.
    bool pending;
    // Device-epoch topology that must match the confirming observation.
    iree_host_size_t device_epoch_count;
  } low;
  // Process-lifetime identity of the execution that produced learned state.
  loom_runtime_variant_id_t execution_variant;
} loom_serve_text_scheduling_quantum_t;

// Initializes policy for a nonnegative finite target and current execution.
// The controller starts uncalibrated; target zero keeps exact-wide behavior.
void loom_serve_text_scheduling_quantum_initialize(
    iree_duration_t target, loom_runtime_variant_id_t execution_variant,
    loom_serve_text_scheduling_quantum_t* out_policy);

// Updates the selected native execution identity. An actual identity change
// clears learned limits and observations; publishing the same identity is a
// no-op. The immutable deployment target is retained.
void loom_serve_text_scheduling_quantum_set_execution_variant(
    loom_serve_text_scheduling_quantum_t* policy,
    loom_runtime_variant_id_t execution_variant);

// Selects an aggregate token limit at a complete legal publication boundary.
// Disabled and uncontended demand return the exact maximum immediately.
loom_serve_text_scheduling_quantum_selection_t
loom_serve_text_scheduling_quantum_select(
    loom_serve_text_scheduling_quantum_t* policy,
    const loom_serve_text_scheduling_quantum_demand_t* demand);

// Updates bounded controller state from one successfully retired publication.
// The caller retains the exact selection facts through completion.
void loom_serve_text_scheduling_quantum_observe(
    loom_serve_text_scheduling_quantum_t* policy,
    const loom_serve_text_scheduling_quantum_observation_t* observation);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_SCHEDULING_QUANTUM_H_
