// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Typed static target-applicability conditions over immutable target facts.

#ifndef LOOM_TARGET_CONDITION_H_
#define LOOM_TARGET_CONDITION_H_

#include "iree/base/api.h"
#include "loom/ir/attribute_schema.h"
#include "loom/target/facts.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_context_t loom_context_t;
typedef struct iree_arena_allocator_t iree_arena_allocator_t;

typedef uint8_t loom_target_condition_outcome_t;

enum loom_target_condition_outcome_e {
  // No target facts are bound at this application site.
  LOOM_TARGET_CONDITION_UNBOUND = 0,
  // The right fact family is bound but does not establish the queried value.
  LOOM_TARGET_CONDITION_UNKNOWN = 1,
  // Bound facts disprove the condition or have an incompatible family.
  LOOM_TARGET_CONDITION_REJECT = 2,
  // Bound facts prove the condition.
  LOOM_TARGET_CONDITION_MATCH = 3,
};

// Validates family-specific value constraints at the authored IR boundary.
// Generic structural verification has already established the family schema.
// Returns an empty view when valid or a borrowed process-lifetime description
// of the violated constraint when invalid.
typedef iree_string_view_t (*loom_target_condition_validate_fn_t)(
    loom_attribute_t condition);

// Evaluates one structurally and semantically verified condition.
//
// |facts| is non-null and has the descriptor-required static fact type. The
// callback performs direct typed reads and cannot fail.
typedef loom_target_condition_outcome_t (*loom_target_condition_evaluate_fn_t)(
    const loom_target_facts_t* facts, loom_attribute_t condition);

// Refines an execution root's immutable target facts to satisfy one condition.
// Returns the original or arena-owned refined facts when the target can select
// a satisfying mode, or NULL when it cannot. Template applicability never
// invokes this callback: provider requirements remain filters over facts that
// an execution root has already selected.
typedef iree_status_t (*loom_target_condition_specialize_fn_t)(
    const loom_target_facts_t* facts, loom_attribute_t condition,
    iree_arena_allocator_t* arena, const loom_target_facts_t** out_facts);

// Projects one typed static condition into the ordinary predicate it places
// on a matching contextual query result. Returns false when |query_key|
// identifies a different projection within the same family. The authored
// condition and compiler-produced query origin are already verified.
typedef bool (*loom_target_condition_project_query_predicate_fn_t)(
    loom_attribute_t condition, loom_attribute_t query_key,
    loom_value_id_t query_value_id, loom_predicate_t* out_predicate);

// Static semantics attached to one parameterized attribute family.
struct loom_target_condition_descriptor_t {
  // Required static target fact-family type, or NULL for normalized common
  // target facts.
  const loom_target_fact_type_t* required_fact_type;

  // Optional cold authored-value validator.
  loom_target_condition_validate_fn_t validate;

  // Infallible hot evaluator over immutable facts.
  loom_target_condition_evaluate_fn_t evaluate;

  // Optional cold execution-root mode selection.
  loom_target_condition_specialize_fn_t specialize;

  // Optional projection into the shared SSA fact-predicate domain.
  loom_target_condition_project_query_predicate_fn_t project_query_predicate;
};

static_assert(sizeof(loom_target_condition_descriptor_t) ==
                  (IREE_PTR_SIZE == 8 ? 40 : 20),
              "target condition descriptor must remain compact");

// One semantically resolved authored target condition.
typedef struct loom_target_condition_t {
  // Static family-owned semantics.
  const loom_target_condition_descriptor_t* descriptor;

  // Borrowed self-contained parameterized value. Storage may belong to a
  // source module, but target-condition semantics never depend on its module
  // identity.
  loom_attribute_t value;
} loom_target_condition_t;

static_assert(sizeof(loom_target_condition_t) == 24,
              "resolved target condition must remain 24 bytes");

// Resolves one structurally verified parameterized attribute family to its
// target-condition semantics. Returns NULL when the registered family is not a
// target condition. The returned descriptor has process lifetime.
const loom_target_condition_descriptor_t* loom_target_condition_resolve(
    const loom_context_t* context, loom_attribute_t condition);

// Validates the family-specific value domain of one resolved target condition.
// Returns an empty view when valid or a borrowed process-lifetime description
// of the violated constraint when invalid.
iree_string_view_t loom_target_condition_validate(
    const loom_target_condition_descriptor_t* descriptor,
    loom_attribute_t condition);

// Selects a supported execution-root mode satisfying |condition|. A condition
// already proven by |facts| returns |facts| directly. An incompatible fact
// family, a condition with no selectable mode, or an unsupported requirement
// returns NULL without changing |facts|. Only allocation may fail.
iree_status_t loom_target_condition_specialize(
    const loom_target_condition_descriptor_t* descriptor,
    loom_attribute_t condition, const loom_target_facts_t* facts,
    iree_arena_allocator_t* arena, const loom_target_facts_t** out_facts);

// Applies an ordered set of execution-root conditions before target defaults
// are selected. Returns the original or successively refined facts when every
// condition is satisfiable. An unsupported condition returns NULL facts and a
// pointer to the rejecting condition; only allocation may fail.
iree_status_t loom_target_conditions_specialize(
    const loom_target_condition_t* conditions, uint16_t condition_count,
    const loom_target_facts_t* facts, iree_arena_allocator_t* arena,
    const loom_target_facts_t** out_facts,
    const loom_target_condition_t** out_rejected_condition);

// Evaluates one resolved descriptor/value pair against bound facts.
// Provider summaries preserve this pair so selection performs only this
// static type check and one direct callback.
static inline loom_target_condition_outcome_t loom_target_condition_evaluate(
    const loom_target_condition_descriptor_t* descriptor,
    loom_attribute_t condition, const loom_target_facts_t* facts) {
  if (facts == NULL) {
    return LOOM_TARGET_CONDITION_UNBOUND;
  }
  if (descriptor->required_fact_type != NULL &&
      facts->fact_type != descriptor->required_fact_type) {
    return LOOM_TARGET_CONDITION_REJECT;
  }
  return descriptor->evaluate(facts, condition);
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_CONDITION_H_
