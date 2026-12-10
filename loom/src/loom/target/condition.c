// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/condition.h"

#include "loom/ir/context.h"

const loom_target_condition_descriptor_t* loom_target_condition_resolve(
    const loom_context_t* context, loom_attribute_t condition) {
  const loom_parameterized_attr_kind_t family_kind =
      loom_attr_as_parameterized_kind(condition);
  const loom_parameterized_attr_descriptor_t* family =
      loom_context_resolve_parameterized_attr(context, family_kind);
  return family->target_condition;
}

iree_string_view_t loom_target_condition_validate(
    const loom_target_condition_descriptor_t* descriptor,
    loom_attribute_t condition) {
  return descriptor->validate != NULL ? descriptor->validate(condition)
                                      : iree_string_view_empty();
}

iree_status_t loom_target_condition_specialize(
    const loom_target_condition_descriptor_t* descriptor,
    loom_attribute_t condition, const loom_target_facts_t* facts,
    iree_arena_allocator_t* arena, const loom_target_facts_t** out_facts) {
  IREE_ASSERT_ARGUMENT(descriptor);
  IREE_ASSERT_ARGUMENT(facts);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_facts);
  *out_facts = NULL;
  if (descriptor->required_fact_type != NULL &&
      facts->fact_type != descriptor->required_fact_type) {
    return iree_ok_status();
  }
  if (descriptor->evaluate(facts, condition) == LOOM_TARGET_CONDITION_MATCH) {
    *out_facts = facts;
    return iree_ok_status();
  }
  if (descriptor->specialize == NULL) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      descriptor->specialize(facts, condition, arena, out_facts));
  IREE_ASSERT(*out_facts == NULL ||
              descriptor->evaluate(*out_facts, condition) ==
                  LOOM_TARGET_CONDITION_MATCH);
  return iree_ok_status();
}
