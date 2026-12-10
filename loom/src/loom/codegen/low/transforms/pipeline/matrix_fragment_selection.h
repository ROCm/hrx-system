// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Whole-component matrix-fragment representation selection.

#ifndef LOOM_CODEGEN_LOW_TRANSFORMS_PIPELINE_MATRIX_FRAGMENT_SELECTION_H_
#define LOOM_CODEGEN_LOW_TRANSFORMS_PIPELINE_MATRIX_FRAGMENT_SELECTION_H_

#include "loom/analysis/matrix_fragment_layout.h"
#include "loom/rewrite/greedy.h"
#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Canonical distributed layouts selected for contraction result value IDs in
// one fixed-point iteration. Entries retain only selected contraction roots;
// all other values remain target-owned.
typedef struct loom_low_matrix_fragment_layout_table_t {
  // Stable contraction result value IDs parallel to |layouts|.
  const loom_value_id_t* roots;
  // Canonical distributed layouts parallel to |roots|.
  const loom_matrix_fragment_layout_t** layouts;
  // Number of initialized root-layout pairs.
  uint32_t count;
} loom_low_matrix_fragment_layout_table_t;

typedef struct loom_low_matrix_fragment_selection_callbacks_t {
  // Pipeline-owned state forwarded to all callbacks.
  void* user_data;
  // Rewrites one operation through ordinary target-legalizer dispatch.
  iree_status_t (*rewrite_op)(void* user_data,
                              loom_greedy_rewrite_driver_t* driver,
                              loom_op_t* op,
                              loom_greedy_rewrite_result_t* result,
                              bool* out_changed);
  // Invalidates pipeline-owned target contract query state after mutation.
  void (*reset_query_scope)(void* user_data);
  // Records common rewrites not dispatched through |rewrite_op|.
  void (*record_rewrites)(void* user_data, uint32_t rewrite_count);
} loom_low_matrix_fragment_selection_callbacks_t;

// Applies the selected common representation to a contract query. Returns
// true when |out_result| is complete and target-owned query dispatch must stop.
bool loom_low_matrix_fragment_selection_query_contract(
    const loom_low_matrix_fragment_layout_table_t* layout_table,
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* source_op,
    loom_target_contract_query_result_t* out_result);

// Selects and incrementally realizes one coherent native-or-distributed
// representation for every connected matrix expression before ordinary
// packet planning. Boundary stores and fragment aliases are consumed only
// after all contractions in the component agree on the common realization.
//
// |preflight_succeeded| gates all mutation while still clearing stale layout
// selections. |out_stop_iteration| requests an immediate fact-table rebuild
// before any ordinary legalization work runs.
iree_status_t loom_low_matrix_fragment_selection_begin_iteration(
    loom_target_legalization_context_t* context,
    loom_low_matrix_fragment_layout_table_t* layout_table,
    loom_low_matrix_fragment_selection_callbacks_t callbacks,
    bool preflight_succeeded, loom_greedy_rewrite_driver_t* driver,
    loom_region_t* region, loom_greedy_rewrite_result_t* result,
    bool* out_changed, bool* out_stop_iteration);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_CODEGEN_LOW_TRANSFORMS_PIPELINE_MATRIX_FRAGMENT_SELECTION_H_
