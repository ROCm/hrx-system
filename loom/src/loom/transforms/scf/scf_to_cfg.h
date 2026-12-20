// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Lowers structured SCF control flow into explicit CFG block structure.

#ifndef LOOM_TRANSFORMS_SCF_TO_CFG_H_
#define LOOM_TRANSFORMS_SCF_TO_CFG_H_

#include "iree/base/api.h"
#include "loom/ir/ir.h"
#include "loom/ops/builder.h"
#include "loom/pass/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// Scope destinations assigned during the ordinary SCF frontier walk.
// The module pass completes the transfers before publishing the new CFG.
typedef struct loom_scf_cfg_scope_t {
  // Whether the protected body can enter this catch.
  bool catches;
  // Whether an early return can leave the protected arms.
  bool returns;
  // Return and yield can forward a single tuple with sibling type references.
  bool matching;
  // Block preceding the protected arms. Its values dominate the cleanup.
  loom_block_t* before;
  // Catch entry with its original error argument, or NULL.
  loom_block_t* handler;
  // Shared finally entry, or NULL.
  loom_block_t* cleanup;
  // Continuation with the ordinary yield tuple as block arguments.
  loom_block_t* join;
  // Normal exits of the body and reachable catch, if present.
  loom_op_t* yields[2];
  // The cleanup's normal exit, or NULL if it cannot resume a transfer.
  loom_op_t* resume;
} loom_scf_cfg_scope_t;

typedef struct loom_raise_plan_t loom_raise_plan_t;
typedef struct loom_value_fact_table_t loom_value_fact_table_t;

// Returns the destinations for a protected operation indexed by the module
// pass. Only the frontier assigns their blocks.
loom_scf_cfg_scope_t* loom_expand_raises_scope(loom_raise_plan_t* plan,
                                               const loom_op_t* op);

// Flattens one body, preserving protected transfers for |plan|. A NULL plan
// requires a function already known to have only ordinary exits. Borrows the
// original facts for loops and mixed integer transfers in protected bodies.
iree_status_t loom_scf_to_cfg_expand(
    loom_pass_t* pass, loom_module_t* module, loom_func_like_t function,
    loom_raise_plan_t* plan, const loom_value_fact_table_t* source_facts);

// Rebinds the ordinary fields on the successful return edge of a mixed
// cleanup. The structured signature identifies sibling shape dimensions.
iree_status_t loom_scf_cfg_refine_return(loom_builder_t* builder,
                                         iree_arena_allocator_t* scratch,
                                         const loom_value_id_t* signature,
                                         uint16_t count,
                                         const loom_value_facts_t* facts,
                                         loom_location_id_t location,
                                         const loom_value_id_t** inout_fields);

const loom_pass_info_t* loom_expand_raises_pass_info(void);
iree_status_t loom_expand_raises_run(loom_pass_t* pass, loom_module_t* module);

const loom_pass_info_t* loom_scf_to_cfg_pass_info(void);

iree_status_t loom_scf_to_cfg_run(loom_pass_t* pass, loom_module_t* module,
                                  loom_func_like_t function);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_SCF_TO_CFG_H_
