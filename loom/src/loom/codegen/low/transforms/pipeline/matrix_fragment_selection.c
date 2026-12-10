// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/transforms/pipeline/matrix_fragment_selection.h"

#include <string.h>

#include "iree/base/internal/arena.h"
#include "loom/analysis/contract.h"
#include "loom/ir/local_value_domain.h"
#include "loom/ir/module.h"
#include "loom/ir/types.h"
#include "loom/ops/vector/fragment.h"
#include "loom/ops/vector/ops.h"
#include "loom/transforms/vector/matrix_fragment_legalization.h"
#include "loom/transforms/vector/to_scalar.h"
#include "loom/util/fact_table.h"
#include "loom/util/walk.h"

typedef struct loom_low_matrix_fragment_iteration_t {
  // Mutable target legalization context shared with ordinary dispatch.
  loom_target_legalization_context_t* context;
  // Pipeline callbacks for mutation bookkeeping and query invalidation.
  loom_low_matrix_fragment_selection_callbacks_t callbacks;
  // Active greedy driver whose facts and rewriter remain authoritative.
  loom_greedy_rewrite_driver_t* driver;
  // Shared mutation accounting for the enclosing fixed-point iteration.
  loom_greedy_rewrite_result_t* result;
} loom_low_matrix_fragment_iteration_t;

typedef enum loom_low_target_legalize_matrix_boundary_phase_e {
  LOOM_LOW_TARGET_LEGALIZE_MATRIX_BOUNDARY_STORES = 0,
  LOOM_LOW_TARGET_LEGALIZE_MATRIX_BOUNDARY_FRAGMENTS = 1,
  LOOM_LOW_TARGET_LEGALIZE_MATRIX_BOUNDARY_AUDIT = 2,
} loom_low_target_legalize_matrix_boundary_phase_t;

typedef struct loom_low_target_legalize_matrix_boundary_t {
  // Shared state for the current fixed-point iteration.
  loom_low_matrix_fragment_iteration_t* iteration;
  // Matrix boundary family visited by the current walk.
  loom_low_target_legalize_matrix_boundary_phase_t phase;
  // Whether at least one boundary operation was rewritten.
  bool changed;
  // Whether a live matrix semantic remains after boundary realization.
  bool unresolved;
} loom_low_target_legalize_matrix_boundary_t;

static bool loom_low_target_legalize_matrix_semantic_is_live(
    const loom_module_t* module, const loom_op_t* op) {
  if (op->result_count == 0) {
    return true;
  }
  const loom_value_id_t* results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    if (loom_module_value(module, results[i])->use_count != 0) {
      return true;
    }
  }
  return false;
}

static bool loom_low_target_legalize_is_matrix_semantic(const loom_op_t* op) {
  return loom_vector_mma_isa(op) || loom_vector_fragment_isa(op) ||
         loom_vector_fragment_load_isa(op) ||
         loom_vector_fragment_repack_isa(op) ||
         loom_vector_fragment_store_isa(op) ||
         loom_vector_fragment_store_clip_isa(op);
}

// Realizes matrix-specific boundaries before ordinary carrier legalization.
// Distributed facts are still authoritative during this walk, so publication
// can bake canonical logical coordinates into scalar stores. Once no live
// matrix semantic remains, distributed aliases are compile-time markers only
// and can be erased before packetizing ordinary vectors.
static iree_status_t loom_low_target_legalize_matrix_boundary(
    void* user_data, loom_op_t* op, const loom_walk_context_t* walk_context,
    loom_walk_result_t* out_result) {
  (void)walk_context;
  *out_result = LOOM_WALK_CONTINUE;
  loom_low_target_legalize_matrix_boundary_t* boundary = user_data;
  loom_low_matrix_fragment_iteration_t* iteration = boundary->iteration;
  loom_target_legalization_context_t* legalization_context = iteration->context;
  loom_greedy_rewrite_driver_t* driver = iteration->driver;
  if (loom_vector_fragment_op_storage_family(driver->fact_table, op) !=
      LOOM_VECTOR_FRAGMENT_STORAGE_FAMILY_DISTRIBUTED) {
    return iree_ok_status();
  }
  const bool phase_matches =
      (boundary->phase == LOOM_LOW_TARGET_LEGALIZE_MATRIX_BOUNDARY_STORES &&
       (loom_vector_fragment_store_isa(op) ||
        loom_vector_fragment_store_clip_isa(op))) ||
      (boundary->phase == LOOM_LOW_TARGET_LEGALIZE_MATRIX_BOUNDARY_FRAGMENTS &&
       loom_vector_fragment_isa(op));
  if (!phase_matches) {
    if (boundary->phase == LOOM_LOW_TARGET_LEGALIZE_MATRIX_BOUNDARY_AUDIT &&
        loom_low_target_legalize_is_matrix_semantic(op) &&
        loom_low_target_legalize_matrix_semantic_is_live(driver->module, op)) {
      boundary->unresolved = true;
    }
    return iree_ok_status();
  }

  legalization_context->fact_table = driver->fact_table;
  legalization_context->rewriter = &driver->rewriter;
  legalization_context->arena = driver->scratch_arena;
  bool changed = false;
  if (boundary->phase == LOOM_LOW_TARGET_LEGALIZE_MATRIX_BOUNDARY_FRAGMENTS) {
    IREE_RETURN_IF_ERROR(loom_vector_fragment_distributed_rewrite(
        legalization_context, op, &changed));
    if (changed) {
      loom_greedy_rewrite_result_record_change(
          boundary->iteration->result, &driver->rewriter,
          LOOM_GREEDY_REWRITE_CHANGE_FLAG_COUNT_MODIFIED_OP);
      iteration->callbacks.record_rewrites(iteration->callbacks.user_data, 1);
    }
  } else {
    IREE_RETURN_IF_ERROR(
        iteration->callbacks.rewrite_op(iteration->callbacks.user_data, driver,
                                        op, iteration->result, &changed));
  }
  if (!changed) {
    boundary->unresolved = true;
    return iree_ok_status();
  }

  boundary->changed = true;
  iteration->callbacks.reset_query_scope(iteration->callbacks.user_data);
  IREE_RETURN_IF_ERROR(loom_rewriter_propagate_value_facts(&driver->rewriter));
  loom_greedy_rewrite_result_record_rewriter_flags(boundary->iteration->result,
                                                   &driver->rewriter);
  return iree_ok_status();
}

static iree_status_t loom_low_target_legalize_elide_distributed_alias(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  (void)context;
  *out_result = LOOM_WALK_CONTINUE;
  if (!loom_vector_fragment_distributed_isa(op)) {
    return iree_ok_status();
  }
  loom_low_target_legalize_matrix_boundary_t* boundary = user_data;
  const loom_value_id_t replacement = loom_vector_fragment_distributed_data(op);
  IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_and_erase(
      &boundary->iteration->driver->rewriter, op, &replacement, 1));
  boundary->changed = true;
  return iree_ok_status();
}

typedef struct loom_low_target_legalize_matrix_selection_t {
  // Shared state for the current fixed-point iteration.
  loom_low_matrix_fragment_iteration_t* iteration;
  // Function-local identity domain used by dense selection tables.
  const loom_local_value_domain_t* value_domain;
  // Stable result value of each source vector.mma in the function.
  loom_value_id_t* roots;
  // Canonical distributed layout derived for each selected contraction root.
  const loom_matrix_fragment_layout_t** layouts;
  // Dense root index keyed by function-local value ordinal. Only contraction
  // result values have initialized entries.
  uint32_t* root_indices;
  // Union-find parent index for connected contraction roots.
  uint32_t* parents;
  // Whether each root component needs a physical fragment layout before the
  // common reference lowering can consume it.
  bool* requires_layout;
  // Contraction root reached upstream from each matrix-shaped source value,
  // indexed by function-local value ordinal. Entries retain root indices and
  // are canonicalized through |parents|.
  uint32_t* value_roots;
  // Whether one operation rejected native storage in each root component.
  bool* requires_distribution;
  // Whether one matrix semantic in each component lacks a common distributed
  // realization, requiring the complete component to remain target-owned.
  bool* prevents_distribution;
  // Number of initialized contraction roots.
  uint32_t root_count;
  // Next root slot filled by the collection walk.
  uint32_t next_root;
  // Whether at least one rejected contraction selected common distribution.
  bool changed;
  // Whether a rejected contraction could not yet select a representation.
  bool unresolved;
} loom_low_target_legalize_matrix_selection_t;

static iree_status_t loom_low_target_legalize_count_matrix_roots(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  (void)op;
  (void)context;
  *out_result = LOOM_WALK_CONTINUE;
  if (loom_vector_mma_isa(op)) {
    ++*(uint32_t*)user_data;
  }
  return iree_ok_status();
}

static iree_status_t loom_low_target_legalize_collect_matrix_roots(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  (void)context;
  *out_result = LOOM_WALK_CONTINUE;
  if (loom_vector_mma_isa(op)) {
    loom_low_target_legalize_matrix_selection_t* selection = user_data;
    const uint32_t index = selection->next_root++;
    selection->roots[index] = loom_vector_mma_result(op);
    selection->parents[index] = index;
    selection->requires_layout[index] =
        loom_vector_matrix_reference_requires_layout(
            selection->iteration->context, op);
  }
  return iree_ok_status();
}

static uint32_t loom_low_target_legalize_matrix_root_index(
    const loom_low_target_legalize_matrix_selection_t* selection,
    loom_value_id_t root) {
  const loom_value_ordinal_t ordinal =
      loom_local_value_domain_try_ordinal(selection->value_domain, root);
  return ordinal != LOOM_VALUE_ORDINAL_INVALID
             ? selection->root_indices[ordinal]
             : UINT32_MAX;
}

static uint32_t loom_low_target_legalize_matrix_find(
    loom_low_target_legalize_matrix_selection_t* selection, uint32_t index) {
  uint32_t root = index;
  while (selection->parents[root] != root) {
    root = selection->parents[root];
  }
  while (selection->parents[index] != index) {
    const uint32_t parent = selection->parents[index];
    selection->parents[index] = root;
    index = parent;
  }
  return root;
}

static uint32_t loom_low_target_legalize_matrix_union(
    loom_low_target_legalize_matrix_selection_t* selection, uint32_t lhs,
    uint32_t rhs) {
  lhs = loom_low_target_legalize_matrix_find(selection, lhs);
  rhs = loom_low_target_legalize_matrix_find(selection, rhs);
  if (lhs == rhs) {
    return lhs;
  }
  if (selection->roots[rhs] < selection->roots[lhs]) {
    const uint32_t swap = lhs;
    lhs = rhs;
    rhs = swap;
  }
  selection->parents[rhs] = lhs;
  selection->requires_layout[lhs] |= selection->requires_layout[rhs];
  selection->requires_distribution[lhs] |=
      selection->requires_distribution[rhs];
  selection->prevents_distribution[lhs] |=
      selection->prevents_distribution[rhs];
  return lhs;
}

static bool loom_low_target_legalize_matrix_component_selects_distribution(
    loom_low_target_legalize_matrix_selection_t* selection, uint32_t index) {
  const uint32_t component =
      loom_low_target_legalize_matrix_find(selection, index);
  return selection->requires_distribution[component] &&
         !selection->prevents_distribution[component];
}

static bool loom_low_target_legalize_matrix_value_has_shape(
    const loom_value_fact_table_t* fact_table, loom_value_id_t value);

static bool loom_low_target_legalize_value_carries_matrix_storage(
    const loom_value_fact_table_t* fact_table, loom_value_id_t value) {
  const loom_value_facts_t facts =
      loom_value_fact_table_lookup(fact_table, value);
  return loom_vector_fragment_facts_storage_family(&fact_table->context,
                                                   facts) !=
             LOOM_VECTOR_FRAGMENT_STORAGE_FAMILY_UNRESOLVED ||
         loom_low_target_legalize_matrix_value_has_shape(fact_table, value);
}

// Indexes the source side of a contraction once while the complete value-fact
// table is available. Later representation selection consumes this map
// directly instead of rediscovering transitive load users after mutation.
static void loom_low_target_legalize_map_matrix_source_value(
    loom_low_target_legalize_matrix_selection_t* selection,
    loom_value_id_t value, uint32_t root) {
  if (value == LOOM_VALUE_ID_INVALID ||
      !loom_low_target_legalize_value_carries_matrix_storage(
          selection->iteration->driver->fact_table, value)) {
    return;
  }
  const loom_value_ordinal_t ordinal =
      loom_local_value_domain_try_ordinal(selection->value_domain, value);
  if (ordinal == LOOM_VALUE_ORDINAL_INVALID) {
    return;
  }

  uint32_t mapped_root = selection->value_roots[ordinal];
  if (mapped_root != UINT32_MAX) {
    if (mapped_root != root) {
      loom_low_target_legalize_matrix_union(selection, mapped_root, root);
    }
    return;
  }
  selection->value_roots[ordinal] = root;

  const loom_value_t* value_record =
      loom_module_value(selection->iteration->driver->module, value);
  if (value_record == NULL || loom_value_is_block_arg(value_record)) {
    return;
  }
  loom_op_t* def_op = loom_value_def_op(value_record);
  if (def_op == NULL || loom_vector_fragment_load_isa(def_op)) {
    return;
  }
  if (loom_vector_mma_isa(def_op)) {
    const uint32_t producer_root = loom_low_target_legalize_matrix_root_index(
        selection, loom_vector_mma_result(def_op));
    if (producer_root != UINT32_MAX && producer_root != root) {
      loom_low_target_legalize_matrix_union(selection, producer_root, root);
    }
    return;
  }

  const loom_value_id_t* operands = loom_op_const_operands(def_op);
  for (uint16_t i = 0; i < def_op->operand_count; ++i) {
    loom_low_target_legalize_map_matrix_source_value(selection, operands[i],
                                                     root);
  }
}

static iree_status_t loom_low_target_legalize_map_matrix_sources(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  (void)context;
  *out_result = LOOM_WALK_CONTINUE;
  if (!loom_vector_mma_isa(op)) {
    return iree_ok_status();
  }
  loom_low_target_legalize_matrix_selection_t* selection = user_data;
  const uint32_t root = loom_low_target_legalize_matrix_root_index(
      selection, loom_vector_mma_result(op));
  if (root == UINT32_MAX) {
    return iree_ok_status();
  }
  loom_low_target_legalize_map_matrix_source_value(
      selection, loom_vector_mma_lhs(op), root);
  loom_low_target_legalize_map_matrix_source_value(
      selection, loom_vector_mma_rhs(op), root);
  loom_low_target_legalize_map_matrix_source_value(
      selection, loom_vector_mma_init(op), root);
  return iree_ok_status();
}

static uint32_t loom_low_target_legalize_matrix_value_root(
    loom_low_target_legalize_matrix_selection_t* selection,
    loom_value_id_t value) {
  const loom_value_fact_table_t* fact_table =
      selection->iteration->driver->fact_table;
  const loom_value_ordinal_t ordinal =
      loom_local_value_domain_try_ordinal(selection->value_domain, value);
  const uint32_t mapped_root = ordinal != LOOM_VALUE_ORDINAL_INVALID
                                   ? selection->value_roots[ordinal]
                                   : UINT32_MAX;
  const loom_value_id_t origin =
      loom_vector_fragment_facts_representation_origin(
          &fact_table->context,
          loom_value_fact_table_lookup(fact_table, value));
  const uint32_t origin_root =
      loom_low_target_legalize_matrix_root_index(selection, origin);
  if (mapped_root == UINT32_MAX) {
    return origin_root;
  }
  if (origin_root == UINT32_MAX || mapped_root == origin_root) {
    return mapped_root;
  }
  return loom_low_target_legalize_matrix_union(selection, mapped_root,
                                               origin_root);
}

static bool loom_low_target_legalize_matrix_value_has_shape(
    const loom_value_fact_table_t* fact_table, loom_value_id_t value) {
  loom_vector_fragment_fact_t fragment;
  return loom_vector_fragment_fact_query_value_facts(
             &fact_table->context,
             loom_value_fact_table_lookup(fact_table, value), &fragment) &&
         loom_vector_fragment_fact_has_matrix_shape(fragment);
}

// Unions contraction origins at every operation carrying their representation
// and marks a complete component when one matrix-shaped operation rejects its
// native contract. Aggregate storage summaries retain the origin across large
// vector containers; the union keeps multi-contraction expressions coherent.
static iree_status_t loom_low_target_legalize_classify_matrix_component(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  (void)context;
  *out_result = LOOM_WALK_CONTINUE;
  loom_low_target_legalize_matrix_selection_t* selection = user_data;
  const loom_value_fact_table_t* fact_table =
      selection->iteration->driver->fact_table;
  uint32_t component = UINT32_MAX;
  bool has_matrix_shape = false;
  const loom_value_id_t* operands = loom_op_const_operands(op);
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const uint32_t root =
        loom_low_target_legalize_matrix_value_root(selection, operands[i]);
    if (root != UINT32_MAX) {
      component = component == UINT32_MAX
                      ? root
                      : loom_low_target_legalize_matrix_union(selection,
                                                              component, root);
    }
    has_matrix_shape |= loom_low_target_legalize_matrix_value_has_shape(
        fact_table, operands[i]);
  }
  const loom_value_id_t* results = loom_op_const_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    uint32_t root =
        loom_low_target_legalize_matrix_value_root(selection, results[i]);
    if (loom_vector_mma_isa(op) && i == 0) {
      root = loom_low_target_legalize_matrix_root_index(selection, results[i]);
    }
    if (root != UINT32_MAX) {
      component = component == UINT32_MAX
                      ? root
                      : loom_low_target_legalize_matrix_union(selection,
                                                              component, root);
    }
    has_matrix_shape |=
        loom_low_target_legalize_matrix_value_has_shape(fact_table, results[i]);
  }
  if (component == UINT32_MAX || !has_matrix_shape) {
    return iree_ok_status();
  }
  component = loom_low_target_legalize_matrix_find(selection, component);
  if (!selection->requires_layout[component]) {
    return iree_ok_status();
  }
  // Distribution is a component-wide representation decision. Prove every
  // matrix boundary before rewriting any source: a single unsupported schema,
  // role, shape, conversion, predicate, or ownership transform keeps the
  // complete connected expression target-owned.
  bool supports_distribution = true;
  switch (op->kind) {
    case LOOM_OP_VECTOR_FRAGMENT_REPACK:
      supports_distribution = false;
      break;
    case LOOM_OP_VECTOR_FRAGMENT_LOAD: {
      IREE_RETURN_IF_ERROR(loom_vector_fragment_load_distributed_can_rewrite(
          selection->iteration->context, op, &supports_distribution));
      break;
    }
    case LOOM_OP_VECTOR_FRAGMENT:
      supports_distribution = loom_vector_fragment_distributed_can_rewrite(
          selection->iteration->context, op);
      break;
    case LOOM_OP_VECTOR_FRAGMENT_STORE:
    case LOOM_OP_VECTOR_FRAGMENT_STORE_CLIP: {
      IREE_RETURN_IF_ERROR(loom_vector_fragment_store_distributed_can_rewrite(
          selection->iteration->context, op, &supports_distribution));
      break;
    }
    default:
      break;
  }
  if (!supports_distribution) {
    selection->prevents_distribution[component] = true;
  }
  if (selection->iteration->context->policy ==
      LOOM_TARGET_LEGALIZATION_POLICY_REFERENCE_ONLY) {
    selection->requires_distribution[component] = true;
    return iree_ok_status();
  }
  const loom_vector_fragment_storage_family_t family =
      loom_vector_fragment_op_storage_family(fact_table, op);
  if (family == LOOM_VECTOR_FRAGMENT_STORAGE_FAMILY_DISTRIBUTED) {
    // A prior fixed-point iteration already selected this representation at
    // an authored source. Carry that choice forward until every connected
    // matrix semantic has consumed it.
    selection->requires_distribution[component] = true;
    return iree_ok_status();
  }
  if (family != LOOM_VECTOR_FRAGMENT_STORAGE_FAMILY_NATIVE &&
      family != LOOM_VECTOR_FRAGMENT_STORAGE_FAMILY_MIXED) {
    return iree_ok_status();
  }

  loom_target_contract_query_result_t query_result =
      loom_target_contract_query_result_empty();
  IREE_RETURN_IF_ERROR(loom_target_legalization_query_contract(
      selection->iteration->context, op, &query_result));
  if (query_result.outcome == LOOM_TARGET_CONTRACT_QUERY_UNSUPPORTED ||
      loom_target_contract_query_result_is_terminal_rejection(&query_result)) {
    selection->requires_distribution[component] = true;
  }
  return iree_ok_status();
}

// Realizes each selected fragment-load source at its authored memory position
// before any contraction emits subgroup communication. A shared source then
// remains one SSA snapshot across every connected contraction.
static iree_status_t loom_low_target_legalize_select_matrix_sources(
    void* user_data, loom_op_t* op, const loom_walk_context_t* walk_context,
    loom_walk_result_t* out_result) {
  (void)walk_context;
  *out_result = LOOM_WALK_CONTINUE;
  if (!loom_vector_fragment_load_isa(op)) {
    return iree_ok_status();
  }

  loom_low_target_legalize_matrix_selection_t* selection = user_data;
  loom_low_matrix_fragment_iteration_t* iteration = selection->iteration;
  loom_target_legalization_context_t* legalization_context = iteration->context;
  loom_greedy_rewrite_driver_t* driver = iteration->driver;
  const uint32_t root = loom_low_target_legalize_matrix_value_root(
      selection, loom_vector_fragment_load_result(op));
  if (root == UINT32_MAX ||
      !loom_low_target_legalize_matrix_component_selects_distribution(selection,
                                                                      root)) {
    return iree_ok_status();
  }

  legalization_context->fact_table = driver->fact_table;
  legalization_context->rewriter = &driver->rewriter;
  legalization_context->arena = driver->scratch_arena;
  bool changed = false;
  IREE_RETURN_IF_ERROR(loom_vector_fragment_load_distributed_rewrite(
      legalization_context, op, &changed));
  if (!changed) {
    selection->unresolved = true;
    return iree_ok_status();
  }

  selection->changed = true;
  IREE_RETURN_IF_ERROR(loom_rewriter_propagate_value_facts(&driver->rewriter));
  loom_greedy_rewrite_result_record_rewriter_flags(selection->iteration->result,
                                                   &driver->rewriter);
  return iree_ok_status();
}

// Rewrites every contraction root in a component whose complete source and
// consumer expression selected common distribution, before component packet
// planning can independently claim a downstream operation.
static iree_status_t loom_low_target_legalize_select_matrix_contractions(
    void* user_data, loom_op_t* op, const loom_walk_context_t* walk_context,
    loom_walk_result_t* out_result) {
  (void)walk_context;
  *out_result = LOOM_WALK_CONTINUE;
  if (!loom_vector_mma_isa(op)) {
    return iree_ok_status();
  }

  loom_low_target_legalize_matrix_selection_t* selection = user_data;
  loom_low_matrix_fragment_iteration_t* iteration = selection->iteration;
  loom_target_legalization_context_t* legalization_context = iteration->context;
  loom_greedy_rewrite_driver_t* driver = iteration->driver;
  legalization_context->fact_table = driver->fact_table;
  legalization_context->rewriter = &driver->rewriter;
  legalization_context->arena = driver->scratch_arena;

  const uint32_t root_index = loom_low_target_legalize_matrix_root_index(
      selection, loom_vector_mma_result(op));
  if (root_index == UINT32_MAX ||
      !loom_low_target_legalize_matrix_component_selects_distribution(
          selection, root_index)) {
    return iree_ok_status();
  }

  bool changed = false;
  IREE_RETURN_IF_ERROR(iteration->callbacks.rewrite_op(
      iteration->callbacks.user_data, driver, op, iteration->result, &changed));
  if (!changed) {
    selection->unresolved = true;
    return iree_ok_status();
  }

  selection->changed = true;
  IREE_RETURN_IF_ERROR(loom_rewriter_propagate_value_facts(&driver->rewriter));
  loom_greedy_rewrite_result_record_rewriter_flags(selection->iteration->result,
                                                   &driver->rewriter);
  return iree_ok_status();
}

bool loom_low_matrix_fragment_selection_query_contract(
    const loom_low_matrix_fragment_layout_table_t* layout_table,
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* source_op,
    loom_target_contract_query_result_t* out_result) {
  const loom_vector_fragment_storage_family_t storage_family =
      loom_vector_fragment_op_storage_family(environment->fact_table,
                                             source_op);
  if (storage_family == LOOM_VECTOR_FRAGMENT_STORAGE_FAMILY_DISTRIBUTED &&
      (loom_vector_fragment_isa(source_op) ||
       loom_vector_fragment_store_isa(source_op) ||
       loom_vector_fragment_store_clip_isa(source_op))) {
    *out_result = loom_target_contract_query_result_empty();
    out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_UNSUPPORTED;
    out_result->source_rejection_bits = LOOM_CONTRACT_REJECTION_FRAGMENT;
    return true;
  }
  if (loom_vector_mma_isa(source_op)) {
    const loom_value_id_t result = loom_vector_mma_result(source_op);
    for (uint32_t i = 0; i < layout_table->count; ++i) {
      if (layout_table->roots[i] == result) {
        *out_result = loom_target_contract_query_result_empty();
        out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_UNSUPPORTED;
        out_result->selected_matrix_fragment_layout = layout_table->layouts[i];
        out_result->source_rejection_bits = LOOM_CONTRACT_REJECTION_FRAGMENT;
        return true;
      }
    }
  }
  return false;
}

iree_status_t loom_low_matrix_fragment_selection_begin_iteration(
    loom_target_legalization_context_t* context,
    loom_low_matrix_fragment_layout_table_t* layout_table,
    loom_low_matrix_fragment_selection_callbacks_t callbacks,
    bool preflight_succeeded, loom_greedy_rewrite_driver_t* driver,
    loom_region_t* region, loom_greedy_rewrite_result_t* result,
    bool* out_changed, bool* out_stop_iteration) {
  *out_changed = false;
  *out_stop_iteration = false;
  loom_low_matrix_fragment_iteration_t iteration = {
      .context = context,
      .callbacks = callbacks,
      .driver = driver,
      .result = result,
  };
  context->fact_table = driver->fact_table;
  context->rewriter = &driver->rewriter;
  context->arena = driver->scratch_arena;
  // A contraction chooses the storage family for every fragment-preserving
  // consumer reached from its result. Make that choice before the component
  // planner asks targets about individual lanewise operations. This phase is
  // common across targets: target contracts retain first claim, while a
  // rejection selects the subgroup-size-dependent reference realization.
  *layout_table = (loom_low_matrix_fragment_layout_table_t){0};
  if (preflight_succeeded &&
      context->mode == LOOM_TARGET_LEGALIZATION_MODE_FINAL &&
      context->policy != LOOM_TARGET_LEGALIZATION_POLICY_REQUIRE_NATIVE) {
    uint32_t root_count = 0;
    loom_walk_result_t walk_result = LOOM_WALK_CONTINUE;
    IREE_RETURN_IF_ERROR(
        loom_walk_region(driver->module, region, LOOM_WALK_PRE_ORDER,
                         (loom_walk_callback_t){
                             .fn = loom_low_target_legalize_count_matrix_roots,
                             .user_data = &root_count,
                         },
                         &walk_result));
    loom_low_target_legalize_matrix_selection_t matrix_selection = {
        .iteration = &iteration,
        .root_count = root_count,
    };
    if (root_count != 0) {
      IREE_RETURN_IF_ERROR(
          loom_target_legalization_resolve_function_analysis(context));
      IREE_ASSERT(context->value_domain != NULL);
      matrix_selection.value_domain = context->value_domain;
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          driver->scratch_arena, root_count, sizeof(*matrix_selection.roots),
          (void**)&matrix_selection.roots));
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          driver->scratch_arena, root_count, sizeof(*matrix_selection.layouts),
          (void**)&matrix_selection.layouts));
      memset(matrix_selection.layouts, 0,
             root_count * sizeof(*matrix_selection.layouts));
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          driver->scratch_arena, root_count, sizeof(*matrix_selection.parents),
          (void**)&matrix_selection.parents));
      IREE_RETURN_IF_ERROR(
          iree_arena_allocate_array(driver->scratch_arena, root_count,
                                    sizeof(*matrix_selection.requires_layout),
                                    (void**)&matrix_selection.requires_layout));
      memset(matrix_selection.requires_layout, 0,
             root_count * sizeof(*matrix_selection.requires_layout));
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          driver->scratch_arena, root_count,
          sizeof(*matrix_selection.requires_distribution),
          (void**)&matrix_selection.requires_distribution));
      memset(matrix_selection.requires_distribution, 0,
             root_count * sizeof(*matrix_selection.requires_distribution));
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          driver->scratch_arena, root_count,
          sizeof(*matrix_selection.prevents_distribution),
          (void**)&matrix_selection.prevents_distribution));
      memset(matrix_selection.prevents_distribution, 0,
             root_count * sizeof(*matrix_selection.prevents_distribution));
      IREE_RETURN_IF_ERROR(loom_walk_region(
          driver->module, region, LOOM_WALK_PRE_ORDER,
          (loom_walk_callback_t){
              .fn = loom_low_target_legalize_collect_matrix_roots,
              .user_data = &matrix_selection,
          },
          &walk_result));
      const loom_value_ordinal_t value_count =
          matrix_selection.value_domain->value_count;
      IREE_RETURN_IF_ERROR(
          iree_arena_allocate_array(driver->scratch_arena, value_count,
                                    sizeof(*matrix_selection.root_indices),
                                    (void**)&matrix_selection.root_indices));
      memset(matrix_selection.root_indices, 0xFF,
             value_count * sizeof(*matrix_selection.root_indices));
      IREE_RETURN_IF_ERROR(
          iree_arena_allocate_array(driver->scratch_arena, value_count,
                                    sizeof(*matrix_selection.value_roots),
                                    (void**)&matrix_selection.value_roots));
      memset(matrix_selection.value_roots, 0xFF,
             value_count * sizeof(*matrix_selection.value_roots));
      for (uint32_t i = 0; i < root_count; ++i) {
        const loom_value_ordinal_t ordinal = loom_local_value_domain_ordinal(
            matrix_selection.value_domain, matrix_selection.roots[i]);
        matrix_selection.root_indices[ordinal] = i;
        matrix_selection.value_roots[ordinal] = i;
      }
      IREE_RETURN_IF_ERROR(loom_walk_region(
          driver->module, region, LOOM_WALK_PRE_ORDER,
          (loom_walk_callback_t){
              .fn = loom_low_target_legalize_map_matrix_sources,
              .user_data = &matrix_selection,
          },
          &walk_result));
      IREE_RETURN_IF_ERROR(loom_walk_region(
          driver->module, region, LOOM_WALK_PRE_ORDER,
          (loom_walk_callback_t){
              .fn = loom_low_target_legalize_classify_matrix_component,
              .user_data = &matrix_selection,
          },
          &walk_result));
      // Prove every contraction in a selected component before mutating any
      // of its sources. Layout construction alone is insufficient: numeric,
      // saturation, schema, and transport semantics must all be accepted by
      // the exact common reference lowering that will perform the rewrite.
      for (uint32_t i = 0; i < root_count; ++i) {
        if (!loom_low_target_legalize_matrix_component_selects_distribution(
                &matrix_selection, i)) {
          continue;
        }
        const loom_value_t* root_value =
            loom_module_value(driver->module, matrix_selection.roots[i]);
        loom_op_t* root_op = loom_value_def_op(root_value);
        IREE_RETURN_IF_ERROR(loom_vector_matrix_distributed_mma_layout_allocate(
            context, root_op, &matrix_selection.layouts[i]));
        loom_vector_matrix_to_scalar_options_t options =
            loom_vector_matrix_to_scalar_options_empty();
        options.flags |=
            LOOM_VECTOR_TO_SCALAR_FLAG_ALLOW_SUBGROUP_COMMUNICATION;
        options.matrix_fragment_layout = matrix_selection.layouts[i];
        const loom_contract_rejection_bits_t rejection_bits =
            matrix_selection.layouts[i] == NULL
                ? LOOM_CONTRACT_REJECTION_FRAGMENT
                : loom_vector_mma_to_scalar_reference_rejection_bits(
                      context->pass, &driver->rewriter, root_op, options);
        if (rejection_bits != LOOM_CONTRACT_REJECTION_NONE) {
          const uint32_t component =
              loom_low_target_legalize_matrix_find(&matrix_selection, i);
          matrix_selection.prevents_distribution[component] = true;
        }
      }
      uint32_t distributed_root_count = 0;
      for (uint32_t i = 0; i < root_count; ++i) {
        distributed_root_count +=
            loom_low_target_legalize_matrix_component_selects_distribution(
                &matrix_selection, i) &&
            matrix_selection.layouts[i] != NULL;
      }
      if (distributed_root_count != 0) {
        loom_value_id_t* selected_roots = NULL;
        IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
            driver->scratch_arena, distributed_root_count,
            sizeof(*selected_roots), (void**)&selected_roots));
        const loom_matrix_fragment_layout_t** selected_layouts = NULL;
        IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
            driver->scratch_arena, distributed_root_count,
            sizeof(*selected_layouts), (void**)&selected_layouts));
        uint32_t selected_root_index = 0;
        for (uint32_t i = 0; i < root_count; ++i) {
          if (loom_low_target_legalize_matrix_component_selects_distribution(
                  &matrix_selection, i) &&
              matrix_selection.layouts[i] != NULL) {
            selected_roots[selected_root_index] = matrix_selection.roots[i];
            selected_layouts[selected_root_index] = matrix_selection.layouts[i];
            ++selected_root_index;
          }
        }
        IREE_ASSERT_EQ(selected_root_index, distributed_root_count);
        *layout_table = (loom_low_matrix_fragment_layout_table_t){
            .roots = selected_roots,
            .layouts = selected_layouts,
            .count = distributed_root_count,
        };
        IREE_RETURN_IF_ERROR(loom_walk_region(
            driver->module, region, LOOM_WALK_PRE_ORDER,
            (loom_walk_callback_t){
                .fn = loom_low_target_legalize_select_matrix_sources,
                .user_data = &matrix_selection,
            },
            &walk_result));
        if (!matrix_selection.changed && !matrix_selection.unresolved) {
          IREE_RETURN_IF_ERROR(loom_walk_region(
              driver->module, region, LOOM_WALK_PRE_ORDER,
              (loom_walk_callback_t){
                  .fn = loom_low_target_legalize_select_matrix_contractions,
                  .user_data = &matrix_selection,
              },
              &walk_result));
        }
      }
    }
    if (matrix_selection.changed) {
      callbacks.reset_query_scope(callbacks.user_data);
      *out_changed = true;
      *out_stop_iteration = true;
      // Rebuild the complete fact table before any component packet plan can
      // claim the newly distributed source or contraction. Continuing in this
      // iteration would expose downstream ops to facts computed for the erased
      // native value and could split one expression across families.
      while (loom_rewriter_pop(&driver->rewriter) != NULL) {
      }
      return iree_ok_status();
    }
    if (matrix_selection.unresolved) {
      *out_stop_iteration = true;
      return iree_ok_status();
    }
  }

  if (preflight_succeeded &&
      context->mode == LOOM_TARGET_LEGALIZATION_MODE_FINAL) {
    loom_low_target_legalize_matrix_boundary_t matrix_boundary = {
        .iteration = &iteration,
    };
    loom_walk_result_t walk_result = LOOM_WALK_CONTINUE;
    const loom_low_target_legalize_matrix_boundary_phase_t phases[] = {
        LOOM_LOW_TARGET_LEGALIZE_MATRIX_BOUNDARY_STORES,
        LOOM_LOW_TARGET_LEGALIZE_MATRIX_BOUNDARY_FRAGMENTS,
    };
    for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(phases); ++i) {
      matrix_boundary.phase = phases[i];
      matrix_boundary.changed = false;
      matrix_boundary.unresolved = false;
      IREE_RETURN_IF_ERROR(
          loom_walk_region(driver->module, region, LOOM_WALK_PRE_ORDER,
                           (loom_walk_callback_t){
                               .fn = loom_low_target_legalize_matrix_boundary,
                               .user_data = &matrix_boundary,
                           },
                           &walk_result));
      if (matrix_boundary.changed) {
        *out_changed = true;
        *out_stop_iteration = true;
        while (loom_rewriter_pop(&driver->rewriter) != NULL) {
        }
        return iree_ok_status();
      }
      if (matrix_boundary.unresolved) {
        break;
      }
    }

    if (!matrix_boundary.unresolved) {
      matrix_boundary.phase = LOOM_LOW_TARGET_LEGALIZE_MATRIX_BOUNDARY_AUDIT;
      IREE_RETURN_IF_ERROR(
          loom_walk_region(driver->module, region, LOOM_WALK_PRE_ORDER,
                           (loom_walk_callback_t){
                               .fn = loom_low_target_legalize_matrix_boundary,
                               .user_data = &matrix_boundary,
                           },
                           &walk_result));
    }
    if (!matrix_boundary.unresolved) {
      matrix_boundary.changed = false;
      IREE_RETURN_IF_ERROR(loom_walk_region(
          driver->module, region, LOOM_WALK_PRE_ORDER,
          (loom_walk_callback_t){
              .fn = loom_low_target_legalize_elide_distributed_alias,
              .user_data = &matrix_boundary,
          },
          &walk_result));
      if (matrix_boundary.changed) {
        *out_stop_iteration = true;
        loom_greedy_rewrite_result_record_change(
            result, &driver->rewriter,
            LOOM_GREEDY_REWRITE_CHANGE_FLAG_COUNT_MODIFIED_OP);
        *out_changed = true;
        while (loom_rewriter_pop(&driver->rewriter) != NULL) {
        }
        return iree_ok_status();
      }
    }
  }

  uint32_t neutral_materialization_count = 0;
  if (preflight_succeeded && loom_value_fact_table_has_result_type_kind(
                                 driver->fact_table, LOOM_TYPE_VECTOR)) {
    IREE_RETURN_IF_ERROR(
        loom_vector_fragment_distributed_materialize_neutral_operands(
            context, region, &neutral_materialization_count));
    if (neutral_materialization_count != 0) {
      loom_greedy_rewrite_result_record_change(
          result, &driver->rewriter,
          LOOM_GREEDY_REWRITE_CHANGE_FLAG_COUNT_MODIFIED_OP);
      callbacks.record_rewrites(callbacks.user_data,
                                neutral_materialization_count);
      *out_changed = true;
      callbacks.reset_query_scope(callbacks.user_data);
      IREE_RETURN_IF_ERROR(
          loom_rewriter_propagate_value_facts(&driver->rewriter));
    }
  }

  return iree_ok_status();
}
