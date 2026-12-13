// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/low/capture.h"

#include "loom/ir/module.h"

loom_value_id_t loom_low_capture_identity_source(const loom_value_t* value) {
  if (loom_value_is_block_arg(value)) {
    return LOOM_VALUE_ID_INVALID;
  }
  const loom_op_t* definition = loom_value_def_op(value);
  if (!definition || !loom_traits_have_storage_relation(definition->traits) ||
      !(loom_traits_are_fact_identity(definition->traits) ||
        loom_traits_are_value_alias(definition->traits))) {
    return LOOM_VALUE_ID_INVALID;
  }
  return loom_op_const_operands(definition)[loom_value_def_index(value)];
}

bool loom_low_capture_source_is_stable(const loom_module_t* module,
                                       loom_value_id_t source) {
  const loom_value_t* source_value = loom_module_value(module, source);
  // A required alias cannot see its source's consumers in its own use list.
  return loom_low_capture_identity_source(source_value) ==
             LOOM_VALUE_ID_INVALID &&
         loom_value_ownership_use_count(source_value) == 0;
}

bool loom_low_capture_can_forward(const loom_module_t* module,
                                  loom_value_id_t source,
                                  loom_value_id_t result,
                                  uint16_t source_occurrences) {
  const loom_value_t* source_value = loom_module_value(module, source);
  if (loom_low_capture_identity_source(source_value) != LOOM_VALUE_ID_INVALID) {
    return false;
  }
  const loom_value_t* result_value = loom_module_value(module, result);
  if (loom_value_ownership_use_count(source_value) == 0 &&
      loom_value_ownership_use_count(result_value) == 0) {
    return true;
  }
  // A sole observation can transfer ownership only when block entry recreates
  // both owners. A capture in a descendant loop may execute repeatedly while
  // its source is created once, even though that source has one textual use.
  const loom_block_t* source_block =
      loom_value_is_block_arg(source_value)
          ? loom_value_def_block(source_value)
          : loom_value_def_op(source_value)->parent_block;
  return source_value->use_count == source_occurrences &&
         source_block == loom_value_def_op(result_value)->parent_block &&
         !loom_value_has_attribute_uses(source_value) &&
         !loom_module_value_has_type_uses(module, source);
}
