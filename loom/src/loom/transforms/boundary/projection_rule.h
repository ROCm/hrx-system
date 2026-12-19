// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Static semantic rules composed by the boundary projection engine.
//
// A rule claims an original logical boundary slot and selects its final
// physical component schema. Rules may depend on other original slots, but
// generated components are never recursively dispatched. A pass supplies one
// complete rule list so the engine can plan and apply every projection in one
// traversal without constructing transiently invalid signatures.

#ifndef LOOM_TRANSFORMS_BOUNDARY_PROJECTION_RULE_H_
#define LOOM_TRANSFORMS_BOUNDARY_PROJECTION_RULE_H_

#include "iree/base/api.h"
#include "loom/ir/location.h"
#include "loom/ir/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_block_t loom_block_t;
typedef struct loom_op_t loom_op_t;

typedef enum loom_boundary_projection_slot_role_e {
  LOOM_BOUNDARY_PROJECTION_SLOT_FUNCTION_ARGUMENT = 0,
  LOOM_BOUNDARY_PROJECTION_SLOT_FUNCTION_RESULT = 1,
  LOOM_BOUNDARY_PROJECTION_SLOT_BLOCK_ARGUMENT = 2,
  LOOM_BOUNDARY_PROJECTION_SLOT_CALL_RESULT = 3,
  // One logical column of LoopLike recurring state. The planning value is the
  // loop result; the selected schema also applies to its condition-entry and
  // body-entry definitions.
  LOOM_BOUNDARY_PROJECTION_SLOT_LOOP_STATE = 4,
  // One structured result and its column in each contributing yield.
  LOOM_BOUNDARY_PROJECTION_SLOT_REGION_RESULT = 5,
} loom_boundary_projection_slot_role_t;

// Boundary slot roles that a projection rule may claim. Bit i corresponds to
// loom_boundary_projection_slot_role_t value i.
typedef uint8_t loom_boundary_projection_slot_role_bits_t;

#define LOOM_BOUNDARY_PROJECTION_SLOT_ROLE_BIT(role) \
  ((loom_boundary_projection_slot_role_bits_t)1u << (role))

// How physical components realize the destination logical definition.
typedef enum loom_boundary_projection_destination_mode_e {
  // Reconstructs one logical value consumed by the original body uses.
  LOOM_BOUNDARY_PROJECTION_DESTINATION_RECONSTRUCT = 0,
  // Rewrites admitted body uses to consume components directly and removes the
  // original logical definition. Supported for CFG block arguments, structured
  // branch results, and all definitions of a LoopLike recurrence column.
  LOOM_BOUNDARY_PROJECTION_DESTINATION_ELIMINATE = 1,
} loom_boundary_projection_destination_mode_t;

// Cheap candidate domain for a projection rule. Bit i corresponds to
// loom_type_kind_t value i.
typedef uint32_t loom_boundary_projection_type_kind_bits_t;

#define LOOM_BOUNDARY_PROJECTION_TYPE_KIND_BIT(kind) \
  ((loom_boundary_projection_type_kind_bits_t)1u << (kind))

typedef struct loom_boundary_projection_plan_t loom_boundary_projection_plan_t;
typedef struct loom_boundary_projection_function_t
    loom_boundary_projection_function_t;
typedef struct loom_boundary_projection_slot_t loom_boundary_projection_slot_t;
typedef struct loom_boundary_projection_source_t
    loom_boundary_projection_source_t;
typedef struct loom_boundary_projection_rule_t loom_boundary_projection_rule_t;
typedef struct loom_boundary_projection_schema_t
    loom_boundary_projection_schema_t;

// Initializes invocation-wide state retained by a rule in the shared plan.
typedef iree_status_t (*loom_boundary_projection_initialize_fn_t)(
    const loom_boundary_projection_rule_t* rule,
    loom_boundary_projection_plan_t* plan);

// Prepares function-local semantic analysis for a selected function after all
// candidate slots have been discovered and indexed. The callback must retain
// every recipe needed by source planning and application; later callbacks must
// not walk the IR to rediscover it.
typedef iree_status_t (*loom_boundary_projection_prepare_function_fn_t)(
    const loom_boundary_projection_rule_t* rule,
    loom_boundary_projection_plan_t* plan,
    loom_boundary_projection_function_t* function);

// Finalizes invocation-wide rule decisions after every outgoing source has
// been planned and before cross-function rejection propagation. The callback
// consumes only retained plan state and may deselect functions whose connected
// signature contract could not be resolved consistently.
typedef void (*loom_boundary_projection_finalize_plan_fn_t)(
    const loom_boundary_projection_rule_t* rule,
    loom_boundary_projection_plan_t* plan);

// Returns whether |rule| participates in |function| before signature discovery.
// Only the function and version fields are populated. This is a bounded policy
// query over that header; it must not inspect later plan fields or walk IR.
typedef bool (*loom_boundary_projection_function_applies_fn_t)(
    const loom_boundary_projection_rule_t* rule,
    const loom_boundary_projection_plan_t* plan,
    const loom_boundary_projection_function_t* function);

// Returns whether |rule| may claim one slot after the type-kind filter. This is
// a bounded structural/type query used to avoid preparing analyses for
// irrelevant functions; it must not walk IR or require prepared rule state.
typedef bool (*loom_boundary_projection_slot_matches_fn_t)(
    const loom_boundary_projection_rule_t* rule,
    const loom_boundary_projection_plan_t* plan,
    const loom_boundary_projection_function_t* function,
    loom_boundary_projection_slot_role_t role, loom_value_id_t value_id,
    loom_block_t* block);

// Selects the final physical schema for one logical boundary slot. A false
// result leaves the original slot unchanged. Exactly one active rule may claim
// any slot. LOOP_STATE is queried once with the LoopLike result identity; the
// engine applies the selected schema to every definition in that recurrence
// column.
// REGION_RESULT is queried once per local result. Every normal yield
// supplies that same schema even when the regions execute in sequence.
typedef iree_status_t (*loom_boundary_projection_plan_slot_fn_t)(
    const loom_boundary_projection_rule_t* rule,
    loom_boundary_projection_plan_t* plan,
    loom_boundary_projection_function_t* function,
    loom_boundary_projection_slot_role_t role, loom_value_id_t value_id,
    loom_block_t* block, loom_boundary_projection_schema_t* out_schema,
    bool* out_claimed);

// Plans the physical components supplied by one outgoing call, return, CFG
// payload, loop feedback edge, or local yield. |destination| is present
// for CFG, loop, and region result slots and absent for callable
// signature slots. A false result rejects the connected projection.
typedef iree_status_t (*loom_boundary_projection_plan_source_fn_t)(
    const loom_boundary_projection_rule_t* rule,
    loom_boundary_projection_plan_t* plan,
    loom_boundary_projection_function_t* function,
    const loom_boundary_projection_slot_t* destination,
    const loom_boundary_projection_schema_t* schema,
    loom_value_id_t source_value_id, loom_op_t* boundary_op,
    loom_boundary_projection_source_t* out_source, bool* out_planned);

// Materializes physical components planned for one outgoing boundary. The
// caller establishes the active boundary insertion point and the rule preserves
// it across the call. A rule may temporarily use an earlier dominating anchor
// retained by its plan. The output is NULL when the selected schema has no
// components.
typedef iree_status_t (*loom_boundary_projection_materialize_source_fn_t)(
    const loom_boundary_projection_rule_t* rule,
    loom_boundary_projection_plan_t* plan,
    loom_boundary_projection_function_t* function,
    const loom_boundary_projection_source_t* source,
    loom_value_id_t* out_component_values);

// Reconstructs one semantic definition from already-defined components at the
// active builder insertion point.
typedef iree_status_t (*loom_boundary_projection_reconstruct_fn_t)(
    const loom_boundary_projection_rule_t* rule,
    loom_boundary_projection_plan_t* plan,
    loom_boundary_projection_function_t* function,
    loom_boundary_projection_slot_t* slot, loom_type_t logical_type,
    loom_location_id_t location, loom_value_id_t* out_logical_value);

// Source operations retired with their rewritten boundary definitions. The
// owning rule proves that their remaining uses are confined to that closed set.
typedef struct loom_boundary_projection_elimination_t {
  // Borrowed retained operations, each occurring once in the retirement set.
  loom_op_t* const* operations;
  // Number of entries in operations.
  iree_host_size_t count;
} loom_boundary_projection_elimination_t;

// Rewrites retained destination uses to consume physical components after all
// incoming boundary transfers exist. Returns source operations whose remaining
// uses belong to the replaced boundaries; the engine retires that closed set.
// The output starts empty and borrows rule-owned storage through retirement.
typedef iree_status_t (*loom_boundary_projection_eliminate_fn_t)(
    const loom_boundary_projection_rule_t* rule,
    loom_boundary_projection_plan_t* plan,
    loom_boundary_projection_function_t* function,
    loom_boundary_projection_slot_t* slot,
    loom_boundary_projection_elimination_t* out_elimination);

// Coherent source and destination behavior for a compiler-owned rule.
typedef struct loom_boundary_projection_transport_vtable_t {
  // Plans one outgoing payload for a claimed destination schema.
  loom_boundary_projection_plan_source_fn_t plan_source;
  // Materializes one planned outgoing payload.
  loom_boundary_projection_materialize_source_fn_t materialize_source;
  // Reconstructs the semantic value for RECONSTRUCT schemas.
  loom_boundary_projection_reconstruct_fn_t reconstruct;
  // Rewrites semantic uses for ELIMINATE schemas.
  loom_boundary_projection_eliminate_fn_t eliminate;
} loom_boundary_projection_transport_vtable_t;

// Compiler-owned semantic projection rule.
struct loom_boundary_projection_rule_t {
  // Stable rule name used by diagnostics and compile reports.
  iree_string_view_t name;
  // Built-in type kinds that may be claimed by this rule.
  loom_boundary_projection_type_kind_bits_t type_kind_bits;
  // Boundary slot roles that may be claimed by this rule.
  loom_boundary_projection_slot_role_bits_t slot_role_bits;
  // Optional cheap function applicability query. NULL means all functions.
  loom_boundary_projection_function_applies_fn_t function_applies;
  // Optional cheap slot filter after type-kind dispatch. NULL admits the kind.
  loom_boundary_projection_slot_matches_fn_t slot_matches;
  // Optional invocation-wide initialization before any slots are queried.
  loom_boundary_projection_initialize_fn_t initialize;
  // Optional function-local semantic analysis after candidate discovery. The
  // function local-value domain is acquired only while this callback and later
  // planning callbacks run.
  loom_boundary_projection_prepare_function_fn_t prepare_function;
  // Optional invocation-wide validation after all source recipes are planned.
  loom_boundary_projection_finalize_plan_fn_t finalize_plan;
  // Bounded semantic query and schema planner.
  loom_boundary_projection_plan_slot_fn_t plan_slot;
  // Source transport plus the destination callbacks selected by each schema.
  loom_boundary_projection_transport_vtable_t transport;
};

// Borrowed compiler-owned projection rules composed by one pass invocation.
typedef struct loom_boundary_projection_rule_list_t {
  // Static descriptors in diagnostic order only; ordering grants no priority.
  const loom_boundary_projection_rule_t* const* values;
  // Number of descriptors in values.
  iree_host_size_t count;
} loom_boundary_projection_rule_list_t;

// Generic work performed by one rule during application.
typedef struct loom_boundary_projection_rule_statistics_t {
  // Semantic values projected to a physical component schema.
  int64_t projections;
  // Physical components materialized for projected semantic values.
  int64_t components;
  // Rule-owned destination uses rewritten to consume components directly.
  int64_t destination_uses_rewritten;
  // Rule-owned source operations removed after their physical values were
  // forwarded directly.
  int64_t source_operations_eliminated;
} loom_boundary_projection_rule_statistics_t;

// Final physical component schema selected by one rule for one logical slot.
// A NULL rule is the identity projection and has one implicit component with
// the original logical type.
struct loom_boundary_projection_schema_t {
  // Sole rule claiming the logical slot, or NULL for identity.
  const loom_boundary_projection_rule_t* rule;
  // Physical component types in boundary order, or NULL when count is zero.
  const loom_type_t* component_types;
  // Optional derived-name suffixes parallel to component_types.
  const iree_string_view_t* component_name_suffixes;
  // Number of physical components when rule is non-NULL. Zero is valid when
  // reconstruction synthesizes the logical value or elimination removes it.
  uint16_t component_count;
  // How the destination consumes the physical components.
  loom_boundary_projection_destination_mode_t destination_mode;
  // Arena-owned semantic recipe retained by the claiming rule.
  void* rule_plan;
};

// Returns true when a semantic rule replaces the logical slot.
static inline bool loom_boundary_projection_schema_is_projected(
    const loom_boundary_projection_schema_t* schema) {
  return schema->rule != NULL;
}

// One rule-owned outgoing projection recipe. Identity slots leave this zeroed.
struct loom_boundary_projection_source_t {
  // Rule that planned this source; matches the destination slot schema.
  const loom_boundary_projection_rule_t* rule;
  // Arena-owned semantic recipe interpreted by rule.
  void* rule_plan;
  // Original outgoing boundary operation supplying materialization location.
  loom_op_t* boundary_op;
};

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_BOUNDARY_PROJECTION_RULE_H_
