// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Shared component planning for shape-preserving vector packet legalization.

#ifndef LOOM_TRANSFORMS_VECTOR_COMPONENT_PACKET_LEGALIZATION_H_
#define LOOM_TRANSFORMS_VECTOR_COMPONENT_PACKET_LEGALIZATION_H_

#include "iree/base/api.h"
#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Function-local placement decisions retained across rewrite worklists.
typedef struct loom_vector_component_deferrals_t {
  // Function storage that outlives the planner's worklist scratch arena.
  iree_arena_allocator_t* arena;
  // Eager producers whose sole store can still stream the computation.
  loom_target_deferred_values_t* producers;
  // Eager producers and stores preserved until the physical rows are known.
  loom_target_deferred_values_t* transfers;
  // Pure conversions waiting for the actual users of their captured packets.
  struct loom_vector_deferred_conversion_t* conversions;
} loom_vector_component_deferrals_t;

typedef struct loom_vector_component_packet_callbacks_t {
  // Callback state borrowed for each planner observation.
  void* user_data;
  // Optional observer for cold reporting and accounting after a completed
  // source rewrite. The authored contract result is borrowed for the duration
  // of the call.
  iree_status_t (*rewritten_fn)(
      void* user_data, const loom_op_t* source_op,
      const loom_target_contract_query_result_t* authored_query_result,
      uint64_t created_op_count, uint64_t erased_op_count);
  // Borrowed decisions for this function and legalization mode.
  loom_vector_component_deferrals_t* deferrals;
} loom_vector_component_packet_callbacks_t;

typedef struct loom_vector_component_plan_t loom_vector_component_plan_t;

// Borrowed authored contract results retained by one completed component plan.
// The cache remains valid until the legalization query scope or source IR is
// changed. An empty cache has no retained plan.
typedef struct loom_vector_component_packet_query_cache_t {
  // Arena-owned component plan retaining the indexed authored query results.
  const loom_vector_component_plan_t* plan;
} loom_vector_component_packet_query_cache_t;

// Returns an empty component packet query cache.
static inline loom_vector_component_packet_query_cache_t
loom_vector_component_packet_query_cache_empty(void) {
  return (loom_vector_component_packet_query_cache_t){0};
}

// Returns whether |op| is a locally eligible component packet root or memory
// input with at least one multi-lane width under the active target contract.
// The authored contract result must describe |op| in its current shape. Graph
// ownership, shared producer constraints, and the component expansion limit can
// still reject every locally admitted width.
iree_status_t loom_vector_component_packet_op_has_vector_candidate(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    const loom_target_contract_query_result_t* authored_query_result,
    bool* out_has_candidate);

// Looks up the authored target contract result retained for |op|. Returns NULL
// when |op| was outside the decomposable component family covered by the plan.
const loom_target_contract_query_result_t*
loom_vector_component_packet_query_cache_lookup(
    const loom_vector_component_packet_query_cache_t* cache,
    const loom_op_t* op);

// Plans and rewrites every profitable decomposable vector component in the
// function-local value domain carried by |context|. The target contributes
// candidate lane counts through |context->vector_packet_policy|; the target
// contract remains the sole source of native legality. Authored-legal producers
// with target carriers remain snapshots available to narrower consumers. An
// edge with no carrier retains packets and constrains its producer and consumer
// to one common width. A contract that consumes whole-vector lane provenance
// similarly retains its complete producer closure so each projected packet
// establishes a complete local origin. Components requiring legalization are
// emitted packet-major so direct SSA edges remain packet-local across mixed
// operations and fanout.
//
// |callbacks| observes completed packet rewrites and hands eager deferrals to
// the enclosing legalization pipeline. A component awaiting view
// linearization can preserve its stores along with its arithmetic. A large
// expression may instead leave its sole store free to stream the packets.
//
// |out_query_cache| retains every authored target contract result established
// by the plan so later legalization consumes the same classification. The
// caller clears the cache before changing the IR or query scope.
// Store decisions indexed by stable value ID remain in |context| for the
// ensuing worklist. The next plan replaces them.
//
// Returns the number of authored operations replaced through
// |out_rewritten_op_count|. A zero count means that no component admitted a
// native candidate under the active legalization policy.
iree_status_t loom_vector_component_packet_legalize(
    loom_target_legalization_context_t* context,
    loom_vector_component_packet_callbacks_t callbacks,
    loom_vector_component_packet_query_cache_t* out_query_cache,
    uint32_t* out_rewritten_op_count);

// Places deferred conversions once window and transfer rewrites have finished.
// Their reads remain at the original observation point.
void loom_vector_component_place_conversions(
    const loom_module_t* module,
    const loom_vector_component_deferrals_t* deferrals);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_COMPONENT_PACKET_LEGALIZATION_H_
