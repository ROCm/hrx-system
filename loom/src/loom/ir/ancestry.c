// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ir/ancestry.h"

#include "loom/ir/module.h"

bool loom_op_is_ancestor_of(const loom_op_t* ancestor_op, const loom_op_t* op) {
  if (!ancestor_op) {
    return false;
  }
  for (const loom_op_t* current_op = op; current_op;
       current_op = current_op->parent_op) {
    if (current_op == ancestor_op) {
      return true;
    }
  }
  return false;
}

uint8_t loom_op_region_index_for_block(const loom_op_t* ancestor_op,
                                       const loom_block_t* block) {
  const loom_region_t* region = block ? block->parent_region : NULL;
  const loom_op_t* parent = loom_region_parent_op(region);
  if (!ancestor_op || !parent) {
    return LOOM_REGION_INDEX_NONE;
  }
  if (parent == ancestor_op) {
    return region->parent_index;
  }
  while (parent && parent->parent_op != ancestor_op) {
    parent = parent->parent_op;
  }
  return parent ? parent->parent_block->parent_region->parent_index
                : LOOM_REGION_INDEX_NONE;
}

bool loom_op_contains_block(const loom_op_t* ancestor_op,
                            const loom_block_t* block) {
  if (!ancestor_op || !block ||
      !loom_region_try_block_index(block->parent_region, block, NULL)) {
    return false;
  }
  const loom_op_t* parent_op = loom_region_parent_op(block->parent_region);
  return parent_op && loom_op_is_ancestor_of(ancestor_op, parent_op);
}

bool loom_op_subtree_defines_value(const loom_module_t* module,
                                   const loom_op_t* ancestor_op,
                                   loom_value_id_t value_id) {
  if (!module || !ancestor_op || value_id >= module->values.count) {
    return false;
  }
  const loom_value_t* value = loom_module_value(module, value_id);
  return loom_value_is_block_arg(value)
             ? loom_op_contains_block(ancestor_op, loom_value_def_block(value))
             : loom_op_is_ancestor_of(ancestor_op, loom_value_def_op(value));
}
