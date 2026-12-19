// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Structural ancestry queries over stable constructed IR.

#ifndef LOOM_IR_ANCESTRY_H_
#define LOOM_IR_ANCESTRY_H_

#include "loom/ir/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

// Returns true when |ancestor_op| is |op| or transitively owns a region
// containing it. Queries walk the maintained parent_op chain in O(depth).
bool loom_op_is_ancestor_of(const loom_op_t* ancestor_op, const loom_op_t* op);

// Returns the slot of the region of |ancestor_op| containing |block|, or
// LOOM_REGION_INDEX_NONE if the block is outside the operation. Queries are
// independent of the number of sibling regions at every level.
uint8_t loom_op_region_index_for_block(const loom_op_t* ancestor_op,
                                       const loom_block_t* block);

// Returns true when |ancestor_op| transitively owns |block| through one of its
// regions. Queries follow the region owner and maintained operation ancestry
// in O(depth), including for empty regions.
bool loom_op_contains_block(const loom_op_t* ancestor_op,
                            const loom_block_t* block);

// Returns true when |value_id|'s definition is |ancestor_op| or is nested in
// one of its regions. Invalid value IDs and declaration arguments return false.
bool loom_op_subtree_defines_value(const loom_module_t* module,
                                   const loom_op_t* ancestor_op,
                                   loom_value_id_t value_id);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_IR_ANCESTRY_H_
