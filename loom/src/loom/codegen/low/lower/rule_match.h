// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Generated source-to-Low rule matching and rejection diagnostics.
//
// The matcher interprets immutable guard tables against source IR, value facts,
// target features, and descriptor availability. It returns a stable selected
// rule row or the best structured rejection; it never emits target-Low IR.

#ifndef LOOM_CODEGEN_LOW_LOWER_RULE_MATCH_H_
#define LOOM_CODEGEN_LOW_LOWER_RULE_MATCH_H_

#include "iree/base/api.h"
#include "loom/codegen/low/lower/rules.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_low_lower_rule_match_context_t
    loom_low_lower_rule_match_context_t;
typedef struct loom_low_lower_rule_source_memory_state_t
    loom_low_lower_rule_source_memory_state_t;
typedef struct loom_consumption_region_query_t loom_consumption_region_query_t;
typedef struct loom_symbolic_expr_context_t loom_symbolic_expr_context_t;

typedef iree_status_t (*loom_low_lower_rule_match_map_value_fn_t)(
    void* user_data, const loom_low_lower_rule_match_context_t* context,
    const loom_op_t* source_op, loom_value_id_t source_value_id,
    loom_low_lower_rule_mapped_value_t* out_mapped_value);

typedef struct loom_low_lower_rule_match_map_value_callback_t {
  // Callback invoked to map one source value into target-low register metadata.
  loom_low_lower_rule_match_map_value_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_rule_match_map_value_callback_t;

typedef iree_status_t (*loom_low_lower_rule_match_can_materialize_value_fn_t)(
    void* user_data, const loom_low_lower_rule_match_context_t* context,
    const loom_low_lower_rule_set_t* rule_set, const loom_op_t* source_op,
    uint16_t value_ref_index, loom_value_id_t source_value_id,
    bool* out_can_materialize);

typedef struct loom_low_lower_rule_match_can_materialize_value_callback_t {
  // Callback invoked for VALUE_MATERIALIZABLE guards.
  loom_low_lower_rule_match_can_materialize_value_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_rule_match_can_materialize_value_callback_t;

typedef iree_status_t (*loom_low_lower_rule_match_descriptor_ref_fn_t)(
    void* user_data, const loom_low_lower_rule_match_context_t* context,
    const loom_low_lower_rule_set_t* rule_set,
    loom_low_lower_descriptor_ref_t descriptor_ref,
    const loom_low_descriptor_t** out_descriptor);

typedef struct loom_low_lower_rule_match_descriptor_ref_callback_t {
  // Callback invoked to resolve a rule-set-local descriptor ref.
  loom_low_lower_rule_match_descriptor_ref_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_rule_match_descriptor_ref_callback_t;

typedef uint64_t (
    *loom_low_lower_rule_match_source_memory_root_byte_offset_fn_t)(
    void* user_data,
    const loom_low_source_memory_access_plan_t* source_memory_access);

typedef struct
    loom_low_lower_rule_match_source_memory_root_byte_offset_callback_t {
  // Optional physical allocation-root offset query. Mutable lowering installs
  // an adapter to its target policy; read-only contract queries leave this
  // empty because they test source semantic support, not selected placement.
  loom_low_lower_rule_match_source_memory_root_byte_offset_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_low_lower_rule_match_source_memory_root_byte_offset_callback_t;

typedef uint16_t loom_low_lower_rule_match_flags_t;

// Match contract-only rule rows that are visible to read-only legality queries
// but never execute as source-to-low emission programs.
#define LOOM_LOW_LOWER_RULE_MATCH_FLAG_CONTRACT_ONLY \
  ((loom_low_lower_rule_match_flags_t)1u << 0)

// Primary descriptor refs come from the policy paired with descriptor_set.
// Selection may consume generated feature classes without resolving presence.
#define LOOM_LOW_LOWER_RULE_MATCH_FLAG_PRIMARY_DESCRIPTORS_BOUND \
  ((loom_low_lower_rule_match_flags_t)1u << 1)

// Retain the weakest alignment that would admit a rejected vector transfer.
#define LOOM_LOW_LOWER_RULE_MATCH_FLAG_OBSERVE_ALIGNMENT \
  ((loom_low_lower_rule_match_flags_t)1u << 2)

struct loom_low_lower_rule_match_context_t {
  // Source module being matched.
  const loom_module_t* module;
  // Source function whose body is being matched.
  loom_func_like_t function;
  // Target bundle selected for this match.
  const loom_target_bundle_t* bundle;
  // Descriptor set selected for the target-low contract.
  const loom_low_descriptor_set_t* descriptor_set;
  // Feature bits selected by the target-low contract.
  uint64_t feature_bits;
  // Optional scoped vector lane projection used for value-type and
  // source-memory candidate matching.
  loom_target_contract_vector_lane_projection_t vector_lane_projection;
  // Source-value to target-low register metadata mapper.
  loom_low_lower_rule_match_map_value_callback_t map_value;
  // Optional source value materializer predicate bridge.
  loom_low_lower_rule_match_can_materialize_value_callback_t can_materialize;
  // Optional rule-local descriptor-ref resolver. Missing uses descriptor keys
  // directly and is intended for tests and cold standalone queries.
  loom_low_lower_rule_match_descriptor_ref_callback_t descriptor_ref;
  // Optional target physical allocation-root placement query.
  loom_low_lower_rule_match_source_memory_root_byte_offset_callback_t
      source_memory_root_byte_offset;
  // Optional dense source value facts used by fact-backed guard rows.
  const loom_value_fact_table_t* fact_table;
  // Optional precomputed view summaries used by source-memory guard rows.
  const loom_view_region_table_t* view_regions;
  // Optional immutable-snapshot owner used only by source-memory matches.
  loom_target_contract_function_analysis_callback_t function_analysis;
  // Caller-owned state retaining the canonical source-memory plan for the
  // source op being matched. Required for rule sets with source-memory rows.
  loom_low_lower_rule_source_memory_state_t* source_memory_state;
  // Optional symbolic proof context used as a cold fallback for fact-backed
  // guard rows whose scalar intervals are inconclusive.
  loom_symbolic_expr_context_t* symbolic_expr_context;
  // Optional reusable path-sensitive value-consumption query. Source planning
  // supplies one for the source operation's region; standalone queries omit it
  // and conservatively reject consumption-dependent optimization guards.
  loom_consumption_region_query_t* consumption_query;
  // Source planning supplies loop placement facts. Standalone queries omit it.
  const loom_low_lower_context_t* lowering_context;
  // Optional first related source operation retained while matching the exact
  // single-rule graph candidate that established it.
  const loom_op_t* resolved_first_source_node;
  // Match behavior flags.
  loom_low_lower_rule_match_flags_t flags;
  // One-based policy rule-set ordinal supplied by composed contract selection;
  // zero when no policy owner is known.
  uint16_t policy_rule_set_ordinal;
};

// Returns the source-value type visible to this match.
static inline loom_type_t loom_low_lower_rule_match_value_type(
    const loom_low_lower_rule_match_context_t* context,
    loom_value_id_t value_id) {
  return loom_target_contract_query_value_type(context->vector_lane_projection,
                                               context->module, value_id);
}

typedef struct loom_low_lower_rule_failure_t {
  // Source op carrying the best rejection diagnostic. Defaults to the rule
  // root when a root guard or source-memory constraint rejected the rule.
  const loom_op_t* diagnostic_source_op;
  // Diagnostic row describing the best failed guard, or
  // LOOM_LOW_LOWER_DIAGNOSTIC_NONE.
  uint16_t diagnostic_index;
  // Number of guards matched by the best failed rule candidate.
  uint16_t matched_guard_count;
  // True when a descriptor guard rejected a rule whose source-memory
  // constraints matched the source access.
  bool source_memory_compatible;
  // True when the rule set had at least one eligible rule for the source kind.
  bool has_source_op_span;
} loom_low_lower_rule_failure_t;

typedef struct loom_low_lower_rule_selection_t {
  // Selected rule row, or NULL when no rule accepted the source op.
  const loom_low_lower_rule_t* rule;
  // Best rejection to report when no rule accepted the source op.
  loom_low_lower_rule_failure_t failure;
  // Selected rule row ordinal, or UINT16_MAX when no rule accepted the source
  // op.
  uint16_t rule_index;
  // True when the selected rule consumes the canonical source-memory plan.
  bool uses_source_memory_access;
  // Number of populated source_nodes entries for the selected rule.
  uint8_t source_node_count;
  // Source-node ordinal where the rule can emit after every source-backed
  // operand is available. Zero preserves root emission.
  uint8_t emission_source_node_index;
  // Resolved source graph for the selected rule. Entry zero is the rule root;
  // only the first source_node_count entries are initialized. Keep this
  // capacity-only storage last so copying a selection touches its live prefix.
  const loom_op_t* source_nodes[LOOM_LOW_LOWER_MAX_SOURCE_NODES];
} loom_low_lower_rule_selection_t;

// Initializes an empty selection without touching unused source-node storage.
void loom_low_lower_rule_selection_initialize(
    loom_low_lower_rule_selection_t* out_selection);

// Copies the selection header and its populated source graph.
void loom_low_lower_rule_selection_copy(
    const loom_low_lower_rule_selection_t* source,
    loom_low_lower_rule_selection_t* target);

// Returns true when |candidate| carries a more useful selection failure than
// |incumbent|. Actionable diagnostics win over structural non-matches, then
// source-memory compatibility and matched guard depth break ties.
bool loom_low_lower_rule_failure_is_better(
    loom_low_lower_rule_failure_t candidate,
    loom_low_lower_rule_failure_t incumbent);

// Returns true when two matched rules cover the same resolved source graph.
// Rules with different graph coverage are independent lowering choices even
// when they share a root source op.
bool loom_low_lower_rule_selections_have_same_source_graph(
    const loom_low_lower_rule_selection_t* lhs,
    const loom_low_lower_rule_selection_t* rhs);

// Resolves the first related node of |rule| from |source_op|. This is an exact
// necessary condition used to prune source-graph candidates. Callers may retain
// the result in the match context for the authoritative match; every related
// node guard is still evaluated there.
bool loom_low_lower_rule_resolve_first_source_node(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_low_lower_rule_set_t* rule_set, const loom_op_t* source_op,
    const loom_low_lower_rule_t* rule, const loom_op_t** out_source_node);

// Initializes a rule match context backed by a mutable lowering context.
// |source_memory_state| retains the canonical source-memory plan across every
// candidate rule inspected for one source op.
void loom_low_lower_rule_match_context_initialize_from_lowering(
    loom_low_lower_context_t* context,
    const loom_view_region_table_t* view_regions,
    loom_low_lower_rule_source_memory_state_t* source_memory_state,
    loom_low_lower_rule_match_context_t* out_match_context);

// Resolves descriptor refs through the scope's shared immutable table bindings.
// This adapts the mutable lowering lifecycle to the read-only match callback.
iree_status_t loom_low_lower_rule_match_descriptor_ref_from_lowering(
    void* user_data, const loom_low_lower_rule_match_context_t* match_context,
    const loom_low_lower_rule_set_t* rule_set,
    loom_low_lower_descriptor_ref_t descriptor_ref,
    const loom_low_descriptor_t** out_descriptor);

// Selects the exact lowering rule for |source_op| without emitting user
// diagnostics. Callers that compose rule tables with custom target callbacks
// can use the recorded failure detail if every lowering path rejects the op.
iree_status_t loom_low_lower_rule_set_select(
    loom_low_lower_context_t* context,
    const loom_low_lower_rule_set_t* rule_set, const loom_op_t* source_op,
    loom_low_lower_rule_selection_t* out_selection);

// Selects the exact target contract rule for |source_op| using the mutable
// lowering context, including contract-only rows.
iree_status_t loom_low_lower_rule_set_select_contract(
    loom_low_lower_context_t* context,
    const loom_low_lower_rule_set_t* rule_set, const loom_op_t* source_op,
    loom_low_lower_rule_selection_t* out_selection);

// Selects a lowering rule from a caller-selected rule range using the mutable
// lowering context.
iree_status_t loom_low_lower_rule_set_select_rule_range(
    loom_low_lower_context_t* context,
    const loom_low_lower_rule_set_t* rule_set, const loom_op_t* source_op,
    uint16_t rule_start, uint16_t rule_count,
    loom_low_lower_rule_selection_t* out_selection);

// Selects the exact lowering rule using a read-only match context.
iree_status_t loom_low_lower_rule_set_select_with_match_context(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_low_lower_rule_set_t* rule_set, const loom_op_t* source_op,
    loom_low_lower_rule_selection_t* out_selection);

// Selects a rule from a caller-selected range using a read-only match context.
iree_status_t loom_low_lower_rule_set_select_rule_range_with_match_context(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_low_lower_rule_set_t* rule_set, const loom_op_t* source_op,
    uint16_t rule_start, uint16_t rule_count,
    loom_low_lower_rule_selection_t* out_selection);

// Returns the diagnostic row for a failed selection, or NULL when unavailable.
const loom_low_lower_diagnostic_t* loom_low_lower_rule_set_failure_diagnostic(
    const loom_low_lower_rule_set_t* rule_set,
    loom_low_lower_rule_failure_t failure);

// Materializes generated diagnostic parameter projections for a rejected rule.
iree_status_t loom_low_lower_rule_materialize_diagnostic_params(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_low_lower_rule_set_t* rule_set, const loom_op_t* source_op,
    const loom_low_lower_diagnostic_t* diagnostic,
    loom_diagnostic_param_t* out_params);

// Resolves a rule-set-local descriptor ref against the selected descriptor set.
// Missing optional descriptors return NULL.
iree_status_t loom_low_lower_rule_resolve_descriptor_ref(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_low_lower_rule_set_t* rule_set,
    loom_low_lower_descriptor_ref_t descriptor_ref,
    const loom_low_descriptor_t** out_descriptor);

// Returns the descriptor ref authored as |rule|'s primary action, or
// LOOM_LOW_LOWER_DESCRIPTOR_REF_NONE when none is emitted.
loom_low_lower_descriptor_ref_t loom_low_lower_rule_primary_descriptor_ref(
    const loom_low_lower_rule_set_t* rule_set,
    const loom_low_lower_rule_t* rule);

// Returns whether every target feature in |feature_class| is available.
// Zero is the featureless class; the dynamic class is not accepted here.
bool loom_low_lower_rule_primary_feature_class_available(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_low_lower_rule_set_t* rule_set, uint8_t feature_class);

typedef uint8_t loom_low_lower_rule_primary_descriptor_status_t;
enum loom_low_lower_rule_primary_descriptor_status_e {
  // The rule has no primary descriptor or it is ready for selection.
  LOOM_LOW_LOWER_RULE_PRIMARY_DESCRIPTOR_AVAILABLE = 0,
  // The descriptor key is absent from an externally supplied descriptor set.
  LOOM_LOW_LOWER_RULE_PRIMARY_DESCRIPTOR_MISSING = 1,
  // The descriptor is present but requires unavailable target features.
  LOOM_LOW_LOWER_RULE_PRIMARY_DESCRIPTOR_FEATURES_UNAVAILABLE = 2,
};

// Queries the selected rule's primary descriptor status. Bound policy rule
// sets use their generated feature class; external queries resolve the
// complete descriptor mask and distinguish missing descriptor keys.
iree_status_t loom_low_lower_rule_query_primary_descriptor(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_low_lower_rule_set_t* rule_set,
    const loom_low_lower_rule_t* rule,
    loom_low_lower_rule_primary_descriptor_status_t* out_status);

// Emits the structured diagnostic for a failed selection.
iree_status_t loom_low_lower_rule_set_emit_selection_failure(
    loom_low_lower_context_t* context,
    const loom_low_lower_rule_set_t* rule_set, const loom_op_t* source_op,
    loom_low_lower_rule_failure_t failure,
    loom_low_lower_rule_source_memory_state_t* source_memory_state);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_LOWER_RULE_MATCH_H_
