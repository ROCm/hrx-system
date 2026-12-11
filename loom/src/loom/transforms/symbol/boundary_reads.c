// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/symbol/boundary_reads.h"

#include "loom/ops/callable_effects.h"
#include "loom/ops/global/ops.h"
#include "loom/transforms/cleanup/expression_scope.h"

bool loom_boundary_reads_are_invariant(const loom_module_t* module,
                                       const loom_value_fact_table_t* facts,
                                       const loom_op_t* op) {
  if (iree_any_bit_set(op->traits, LOOM_TRAIT_CONTEXTUAL)) {
    return false;
  }
  switch (loom_callable_effects_classify_traits(op->traits)) {
    case LOOM_CALLABLE_EFFECT_CONTRACT_PURE:
      return true;
    case LOOM_CALLABLE_EFFECT_CONTRACT_READONLY:
      break;
    default:
      return false;
  }
  if (loom_global_load_isa(op)) {
    // A value-global load reads its slot, even if the value names immutable
    // storage. A rodata symbol materializes the address of the payload itself.
    const loom_symbol_ref_t symbol = loom_global_load_global(op);
    return symbol.module_id == 0 &&
           loom_symbol_implements(&module->symbols.entries[symbol.symbol_id],
                                  LOOM_SYMBOL_INTERFACE_RODATA);
  }
  const loom_memory_access_t access = loom_memory_access_cast(module, op);
  if (loom_memory_access_operation_kind(access) !=
      LOOM_MEMORY_ACCESS_OPERATION_LOAD) {
    return false;
  }
  const loom_value_facts_t reference =
      loom_value_fact_table_lookup(facts, loom_memory_access_view(access));
  return loom_value_facts_reference_memory_space(&facts->context, reference) ==
         LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT;
}

static iree_status_t loom_boundary_reads_reuse_region(
    const loom_refine_boundaries_graph_t* graph, loom_region_t* region,
    uint32_t call_count, int64_t* eliminated) {
  iree_arena_reset(graph->scratch_arena);
  loom_expression_walk_t* walk = NULL;
  IREE_RETURN_IF_ERROR(loom_expression_walk_allocate(
      graph->module, region, /*identity_policy=*/NULL, call_count,
      graph->scratch_arena, &walk));
  loom_expression_hash_cache_t hash_cache;
  loom_expression_hash_cache_initialize(&hash_cache);
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status)) {
    loom_expression_cursor_t cursor;
    status = loom_expression_walk_next(walk, &cursor);
    if (!iree_status_is_ok(status) || !cursor.op) {
      break;
    }
    if (!iree_any_bit_set(cursor.op->flags, LOOM_OP_FLAG_SOURCE_CALL) ||
        !iree_any_bit_set(cursor.traits, LOOM_TRAIT_READS_MEMORY)) {
      continue;
    }
    const loom_call_like_t call = loom_call_like_cast(graph->module, cursor.op);
    iree_host_size_t node = 0;
    if (!loom_call_like_is_direct_semantic(call) ||
        !loom_refine_boundaries_callee_node(graph, loom_call_like_callee(call),
                                            &node) ||
        graph->functions[node].read_stability !=
            LOOM_BOUNDARY_READ_STABILITY_INVARIANT ||
        loom_op_requires_source_context(graph->module, cursor.op) ||
        !loom_expression_op_is_reusable(graph->module, cursor.op,
                                        cursor.traits)) {
      continue;
    }
    bool reused = false;
    status = loom_expression_scope_reuse_or_record(
        &cursor, &hash_cache, /*flags=*/0, /*minimum_epoch=*/0, &reused);
    *eliminated += reused;
  }
  return status;
}

iree_status_t loom_boundary_reads_reuse_calls(
    const loom_refine_boundaries_graph_t* graph, int64_t* out_eliminated) {
  *out_eliminated = 0;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < graph->function_count && iree_status_is_ok(status); ++i) {
    const loom_refine_boundaries_function_t* info = &graph->functions[i];
    if (info->invariant_read_call_count < 2) {
      continue;
    }
    for (uint8_t j = 0; j < loom_func_like_region_count(info->function) &&
                        iree_status_is_ok(status);
         ++j) {
      loom_region_t* region = loom_func_like_region(info->function, j);
      if (region) {
        status = loom_boundary_reads_reuse_region(
            graph, region, info->invariant_read_call_count, out_eliminated);
      }
    }
  }
  return status;
}
