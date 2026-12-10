// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_CMD_LOWER_LAUNCH_COUNT_VALUES_H_
#define LOOM_TARGET_ARCH_CMD_LOWER_LAUNCH_COUNT_VALUES_H_

#include "loom/rewrite/remap.h"
#include "loom/util/fact_table.h"

#ifdef __cplusplus
extern "C" {
#endif

// Value identities within a single admitted launch-count producer. Source SSA
// from sibling command scopes may compute the same integer in this producer.
typedef struct loom_cmd_launch_count_values_t {
  // Sparse source-to-source representatives for equivalent captured values.
  loom_ir_remap_t equivalents;
  // Representative for an explicit index one, or INVALID if none was captured.
  loom_value_id_t one;
} loom_cmd_launch_count_values_t;

// Numbers the exact materialized constants and the dependency-ordered source
// operations already captured for one producer. Reads and their observations,
// structured operations, and independently owned values keep their identities.
// The result is scratch for assigning XYZ slots, never a rewrite of source SSA.
iree_status_t loom_cmd_launch_count_values_build(
    loom_module_t* module, const loom_value_fact_table_t* facts,
    const loom_value_id_t* constants, iree_host_size_t constant_count,
    loom_op_t* const* operations, iree_host_size_t operation_count,
    iree_arena_allocator_t* arena, loom_cmd_launch_count_values_t* out_values);

// Returns the first captured value with this identity in the producer.
static inline loom_value_id_t loom_cmd_launch_count_value_identity(
    const loom_cmd_launch_count_values_t* values, loom_value_id_t value) {
  loom_value_id_t representative;
  return loom_ir_remap_try_lookup_value(&values->equivalents, value,
                                        &representative)
             ? representative
             : value;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_CMD_LOWER_LAUNCH_COUNT_VALUES_H_
