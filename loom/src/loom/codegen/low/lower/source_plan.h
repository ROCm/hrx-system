// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Retained source-to-Low lowering plans.
//
// Source planning resolves representations and checks executable legality
// before selecting a rule, shared structural plan, descriptor-matrix row,
// or target callback for each planned source op in traversal order.
// A backward demand walk marks every source value needed by emission and elides
// pure plans whose results have no materialized use. The retained plan is
// immutable during emission except for its monotonic consumption cursor.

#ifndef LOOM_CODEGEN_LOW_LOWER_SOURCE_PLAN_H_
#define LOOM_CODEGEN_LOW_LOWER_SOURCE_PLAN_H_

#include "loom/codegen/low/lower/rules.h"
#include "loom/codegen/low/lower/source_memory.h"
#include "loom/codegen/low/lower/structural_plan.h"
#include "loom/target/low_legality.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_low_lower_resolved_emit_t loom_low_lower_resolved_emit_t;
typedef struct loom_low_representation_plan_t loom_low_representation_plan_t;
typedef struct loom_low_lower_realizations_t loom_low_lower_realizations_t;
typedef struct loom_low_lower_source_call_plan_t
    loom_low_lower_source_call_plan_t;
typedef struct loom_low_lower_source_invoke_plan_t
    loom_low_lower_source_invoke_plan_t;
typedef struct loom_low_lower_projected_call_plan_t
    loom_low_lower_projected_call_plan_t;
typedef struct loom_low_lower_source_rejection_t
    loom_low_lower_source_rejection_t;

enum loom_low_lower_value_flag_bits_e {
  // The source value must be materialized as a target-Low SSA value.
  LOOM_LOW_LOWER_VALUE_STORAGE_REQUIRED = (uint8_t)1u << 0,
  // One selected memory plan can reuse this source realization. A second plan
  // requires storage so shared authored arithmetic is not rebuilt per access.
  LOOM_LOW_LOWER_VALUE_STORAGE_MEMORY_REALIZATION_SEEN = (uint8_t)1u << 1,
  // A selected rule addresses this source value through a retained fact.
  // Source-DAG rules must preserve a Low mapping for the value even though the
  // fact reference is not an ordinary SSA use visible while matching the DAG.
  LOOM_LOW_LOWER_VALUE_STORAGE_FACT_REFERENCE = (uint8_t)1u << 2,
  // Storage was required before backward selected-plan demand analysis.
  // Refinement retains these structural and function-boundary requirements.
  LOOM_LOW_LOWER_VALUE_STORAGE_BASELINE_REQUIRED = (uint8_t)1u << 3,
  // The binding slot contains an emitted value instead of a selected type.
  LOOM_LOW_LOWER_VALUE_MATERIALIZED = (uint8_t)1u << 4,
  // The planned binding inherits its carrier from one flattened source ordinal.
  LOOM_LOW_LOWER_VALUE_INHERITED_TYPE = (uint8_t)1u << 5,
  // Source observation retained this exact product as a memory recurrence
  // producer. The fact survives storage-demand refinement.
  LOOM_LOW_LOWER_VALUE_MEMORY_RECURRENCE_PRODUCER = (uint8_t)1u << 6,
};
typedef uint8_t loom_low_lower_value_flags_t;

enum loom_low_lower_selected_plan_flag_bits_e {
  // The selected source op is intentionally skipped because none of its
  // results require a target-Low SSA value.
  LOOM_LOW_LOWER_SELECTED_PLAN_ELIDED = (uint8_t)1u << 0,
  // The source op is emitted by another plan spanning a source DAG or shared
  // physical realization.
  LOOM_LOW_LOWER_SELECTED_PLAN_CLAIMED = (uint8_t)1u << 1,
  // Target-dependent rule payload finalization is complete for this plan.
  LOOM_LOW_LOWER_SELECTED_PLAN_RULE_FINALIZED = (uint8_t)1u << 2,
  // A memory packet in the rule preserves the source volatile observation.
  LOOM_LOW_LOWER_SELECTED_PLAN_RULE_VOLATILE = (uint8_t)1u << 3,
  // The rule's memory packets implement the requested locality preference.
  LOOM_LOW_LOWER_SELECTED_PLAN_RULE_CACHE_POLICY = (uint8_t)1u << 4,
  // A nonzero issue interval follows the resolved emit array as a u32.
  LOOM_LOW_LOWER_SELECTED_PLAN_FRAGMENT_INTERVAL = (uint8_t)1u << 5,
};
typedef uint8_t loom_low_lower_selected_plan_flags_t;

enum loom_low_lower_selected_plan_kind_e {
  // Selection came from a table-driven source-to-Low rule.
  LOOM_LOW_LOWER_SELECTED_PLAN_RULE = 0,
  // Selection came from a shared descriptor-matrix contract row.
  LOOM_LOW_LOWER_SELECTED_PLAN_DESCRIPTOR_MATRIX = 1,
  // Selection came from a target-owned callback plan.
  LOOM_LOW_LOWER_SELECTED_PLAN_CALLBACK = 2,
  // Selection reserves bounded function storage using a target space mapping.
  LOOM_LOW_LOWER_SELECTED_PLAN_FUNCTION_STORAGE = 3,
  // Shared normalization of a semantic invocation into a native helper call.
  LOOM_LOW_LOWER_SELECTED_PLAN_INVOKE = 4,
  // Shared physical projection of a direct source-ABI call edge.
  LOOM_LOW_LOWER_SELECTED_PLAN_PROJECTED_CALL = 5,
  // Shared structural lowering retained as an exact-cover alternative.
  LOOM_LOW_LOWER_SELECTED_PLAN_STRUCTURAL = 6,
  // No target recipe exists. A runtime demand, including every observable
  // operation, is rejected before any Low IR is constructed. Only pure plans
  // with no materialized result can be elided.
  LOOM_LOW_LOWER_SELECTED_PLAN_UNAVAILABLE = 7,
  // Direct semantic call with prepared receiving-carrier conversions.
  LOOM_LOW_LOWER_SELECTED_PLAN_CALL = 8,
};
typedef uint8_t loom_low_lower_selected_plan_kind_t;

// Canonical source-memory data retained with a selected table rule.
typedef struct loom_low_lower_selected_source_memory_t {
  // Root-adjusted canonical access consumed by the selected rule.
  loom_low_source_memory_access_plan_t access;
  // Function-owned canonical facts captured from the unadjusted source access.
  const loom_low_lower_source_memory_record_t* record;
} loom_low_lower_selected_source_memory_t;

// Sparse retained source graph for a multi-node table rule.
typedef struct loom_low_lower_selected_rule_source_graph_t {
  // Canonical source-memory selection, or NULL when unused.
  const loom_low_lower_selected_source_memory_t* source_memory;
  // Function-arena-owned source operations in root-first order.
  const loom_op_t* source_nodes[];
} loom_low_lower_selected_rule_source_graph_t;

// One source operation's lowering decision retained between planning and
// emission.
typedef struct loom_low_lower_selected_plan_t {
  // Source op this selected plan lowers.
  const loom_op_t* source_op;
  // Selected-plan-specific retained payload.
  union {
    struct {
      // Immutable policy rule set owning the selected rule ordinal.
      const loom_low_lower_rule_set_t* rule_set;
      // Resolved emit rows, or NULL before rule finalization.
      const loom_low_lower_resolved_emit_t* resolved_emits;
      union {
        // Canonical memory for a root-only rule, or NULL when unused.
        const loom_low_lower_selected_source_memory_t* source_memory;
        // Sparse retained graph for a multi-node rule.
        const loom_low_lower_selected_rule_source_graph_t* source_graph;
      } source;
    } rule;
    struct {
      // Target-owned dense plan ID selected during planning.
      loom_low_lower_plan_id_t id;
      // Arena-owned target plan payload, or NULL when |id| is sufficient.
      const void* target_data;
    } target;
    // Direct callee signature and operand conversions finalized before
    // emission.
    loom_low_lower_source_call_plan_t* call;
    // Helper signature and proved preconditions owned by the function plan.
    loom_low_lower_source_invoke_plan_t* invoke;
    // Physical callee projection and proved logical preconditions.
    const loom_low_lower_projected_call_plan_t* projected_call;
    // Shared bounded-allocation plan owned by the function lowering arena.
    loom_low_lower_function_storage_plan_t* function_storage;
    struct {
      // Cold diagnostic detail, or NULL when no target contract exists.
      const loom_low_lower_source_rejection_t* rejection;
      // Canonical address retained independently of the rejection reason.
      const loom_low_lower_source_memory_record_t* memory;
    } unavailable;
  } data;
  // Selected plan representation.
  loom_low_lower_selected_plan_kind_t kind;
  // Selection lifecycle and retained packet properties.
  loom_low_lower_selected_plan_flags_t flags;
  union {
    struct {
      // Number of source nodes owned by the rule, including the root. Zero for
      // claimed placeholders.
      uint8_t source_node_count;
      // Source-node ordinal that triggers emission. Zero emits at |source_op|.
      uint8_t emission_source_node_index;
      // Policy rule-set ordinal.
      uint16_t rule_set_index;
      // Rule-table ordinal.
      uint16_t rule_index;
    } rule;
    struct {
      // Source memory semantics preserved by a target-owned callback plan.
      loom_memory_access_flags_t access_flags;
    } target;
  } selection;
} loom_low_lower_selected_plan_t;

static_assert(sizeof(loom_low_lower_selected_plan_t) <= 40u,
              "dense selected plans must remain compact");

// Returns the immutable rule set selected by |selected_plan|, or NULL for a
// non-rule plan or claimed placeholder.
static inline const loom_low_lower_rule_set_t*
loom_low_lower_selected_plan_rule_set(
    const loom_low_lower_selected_plan_t* selected_plan) {
  return selected_plan->kind == LOOM_LOW_LOWER_SELECTED_PLAN_RULE
             ? selected_plan->data.rule.rule_set
             : NULL;
}

// Returns the immutable table rule selected by |selected_plan|, or NULL for a
// non-rule plan or claimed placeholder.
static inline const loom_low_lower_rule_t* loom_low_lower_selected_plan_rule(
    const loom_low_lower_selected_plan_t* selected_plan) {
  const loom_low_lower_rule_set_t* rule_set =
      loom_low_lower_selected_plan_rule_set(selected_plan);
  if (rule_set == NULL) {
    return NULL;
  }
  IREE_ASSERT_LT(selected_plan->selection.rule.rule_index,
                 rule_set->rule_count);
  return &rule_set->rules[selected_plan->selection.rule.rule_index];
}

// Returns the canonical memory selection retained by a table rule, or NULL.
static inline const loom_low_lower_selected_source_memory_t*
loom_low_lower_selected_plan_source_memory(
    const loom_low_lower_selected_plan_t* selected_plan) {
  if (selected_plan->kind != LOOM_LOW_LOWER_SELECTED_PLAN_RULE) {
    return NULL;
  } else if (selected_plan->selection.rule.source_node_count > 1) {
    return selected_plan->data.rule.source.source_graph->source_memory;
  }
  return selected_plan->data.rule.source.source_memory;
}

// Returns the root-first source graph retained by a multi-node rule, or NULL.
static inline const loom_op_t* const* loom_low_lower_selected_plan_source_nodes(
    const loom_low_lower_selected_plan_t* selected_plan) {
  if (selected_plan->kind != LOOM_LOW_LOWER_SELECTED_PLAN_RULE ||
      selected_plan->selection.rule.source_node_count <= 1) {
    return NULL;
  }
  return selected_plan->data.rule.source.source_graph->source_nodes;
}

// Returns the source position that emits the selected plan, including fused
// rules scheduled at a related source node.
static inline const loom_op_t* loom_low_lower_selected_plan_emission_op(
    const loom_low_lower_selected_plan_t* selected_plan) {
  if (selected_plan->selection.rule.emission_source_node_index == 0) {
    return selected_plan->source_op;
  }
  const loom_op_t* const* source_nodes =
      loom_low_lower_selected_plan_source_nodes(selected_plan);
  IREE_ASSERT(source_nodes != NULL);
  IREE_ASSERT_LT(selected_plan->selection.rule.emission_source_node_index,
                 selected_plan->selection.rule.source_node_count);
  return source_nodes[selected_plan->selection.rule.emission_source_node_index];
}

// Returns a selected target-owned plan in the public callback representation.
static inline loom_low_lower_plan_t loom_low_lower_selected_plan_target(
    const loom_low_lower_selected_plan_t* selected_plan) {
  return (loom_low_lower_plan_t){
      .id = selected_plan->data.target.id,
      .target_data = selected_plan->data.target.target_data,
      .access_flags = selected_plan->selection.target.access_flags,
  };
}

// Projects selected plans for entry resource planning and source reporting.
static inline loom_low_lower_selected_plan_view_t
loom_low_lower_selected_plan_view(
    const loom_low_lower_selected_plan_t* selected_plan) {
  const loom_low_lower_rule_t* rule =
      loom_low_lower_selected_plan_rule(selected_plan);
  return (loom_low_lower_selected_plan_view_t){
      .source_op = selected_plan->source_op,
      .plan = selected_plan->kind == LOOM_LOW_LOWER_SELECTED_PLAN_CALLBACK ||
                      selected_plan->kind ==
                          LOOM_LOW_LOWER_SELECTED_PLAN_DESCRIPTOR_MATRIX
                  ? loom_low_lower_selected_plan_target(selected_plan)
                  : loom_low_lower_plan_empty(),
      .rule_emit_count = rule ? rule->emit_count : (uint16_t)0,
      .elided = iree_any_bit_set(selected_plan->flags,
                                 LOOM_LOW_LOWER_SELECTED_PLAN_ELIDED |
                                     LOOM_LOW_LOWER_SELECTED_PLAN_CLAIMED),
  };
}

// Shared descriptor-matrix plan retained between contract selection and
// emission.
typedef struct loom_low_lower_descriptor_matrix_plan_t {
  // Shared source adapter used by this matrix descriptor plan.
  loom_target_contract_descriptor_matrix_source_t source;
  // Exact source-to-native transform selected with the descriptor.
  loom_target_contract_descriptor_matrix_transform_flags_t transform_flags;
  // Descriptor row selected by the target matrix projection.
  loom_low_lower_resolved_descriptor_t descriptor;
  // Target-independent request facts used to materialize descriptor operands.
  loom_contract_request_t contract_request;
  // Target-owned immediate attributes materialized from request facts.
  loom_named_attr_slice_t attrs;
  // Native contraction placement selected by the target query.
  const loom_native_contraction_facts_t* native_contraction_facts;
} loom_low_lower_descriptor_matrix_plan_t;

// Function-local retained plan and source-value materialization state.
typedef struct loom_low_lower_source_plan_t {
  // Shared structural type and branch decisions consumed without value facts.
  loom_low_lower_structural_plan_t structural;
  // Required visibility on mutable global reads; thread scope keeps the
  // ordinary eager acquisition recipe. Fixed before per-operation selection.
  uint8_t read_visibility_scope;
  // Owned source-body permutation in definition-before-use order, copied from
  // dominance. Unreachable blocks follow in storage order. NULL preserves the
  // single-block structured path.
  const uint16_t* block_order;
  // Function-local physical-representation plan, or NULL when the target has
  // no representation observer or before that observer begins.
  loom_low_representation_plan_t* representation_plan;
  // Shared pure-value placement, initialization and supplemental CFG payloads.
  loom_low_lower_realizations_t* realizations;
  // Borrowed construction storage through selected-plan finalization. Memory
  // or arithmetic preparation creates the placement owner lazily.
  iree_arena_allocator_t* realization_construction_arena;
  // Storage demands and binding states indexed by source value ordinal.
  loom_low_lower_value_flags_t* value_flags;
  // Policy rule sets requiring per-rule primary descriptor feature queries,
  // stored as a dense bitset. NULL when generated summaries prove every
  // primary descriptor available for the active profile.
  uint64_t* primary_descriptor_query_rule_set_bits;
  // Number of values addressed through selected fact-derived references.
  // Zero keeps ordinary rule selection and demand analysis on the direct path.
  loom_value_ordinal_t fact_storage_demand_count;
  // True only while backward selected-plan storage demands are being marked.
  // Requirements established before this phase survive plan refinement.
  bool is_analyzing_storage_demands;
  // True when source observation retained at least one memory recurrence.
  bool has_source_memory_recurrences;
  // True when a retained recurrence replaces an authored source producer and
  // therefore needs the transient value-to-plan index during finalization.
  bool has_source_memory_producer_recurrences;
  // True when selected rule finalization produces canonical-term offers that
  // must be recorded before realization selection closes.
  bool has_source_memory_rule_term_recurrences;
  // Selection encountered a pure operation without a target recipe. Only
  // those functions need the post-demand check before consumer finalization.
  bool has_unavailable_plans;
  // Canonical accesses joined across observation and selection without an op
  // lookup table or a second address-analysis walk.
  struct {
    // First retained access in shared source traversal order.
    loom_low_lower_source_memory_record_t* first;
    // Next access to consume during selection or emission.
    const loom_low_lower_source_memory_record_t* cursor;
    // Access visible to the current observer, selector, or emitter, or NULL.
    const loom_low_lower_source_memory_record_t* current;
  } memory;
  // Selected plans in source traversal order.
  loom_low_lower_selected_plan_t* selected_plans;
  // Number of populated selected plans.
  iree_host_size_t selected_plan_count;
  // Number of allocated selected plan slots.
  iree_host_size_t selected_plan_capacity;
  // Next selected plan consumed by the emission walk.
  iree_host_size_t selected_plan_emit_index;
} loom_low_lower_source_plan_t;

// Builds and finalizes the retained source plan for |source_body|.
//
// The caller must have initialized the function value domain, selected a
// descriptor set, composed the target contract index, and validated the source
// function arguments. Discovery establishes target-neutral result mappings;
// targets with a physical representation plan refine those mappings after the
// plan is solved. The function owns its planning scratch arena lifetime and
// retains plan data in the lowering context's function arena.
iree_status_t loom_low_lower_source_plan_build(
    loom_low_lower_context_t* context, loom_region_t* source_body,
    const loom_target_low_legality_options_t* legality_options);

// Returns true when structured Low control flow is selected.
bool loom_low_lower_source_plan_uses_structured_control_flow(
    const loom_low_lower_context_t* context);

// Returns true when |kind| carries source-only metadata and emits no Low op.
bool loom_low_lower_source_plan_op_is_metadata(loom_op_kind_t kind);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_LOWER_SOURCE_PLAN_H_
