// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/array/kernel_realization.h"

#include <string.h>

#include "iree/base/checked_math.h"
#include "loom/analysis/loop_domain.h"
#include "loom/analysis/storage_access.h"
#include "loom/analysis/symbolic_expr.h"
#include "loom/analysis/view_regions.h"
#include "loom/codegen/low/source_memory_plan.h"
#include "loom/error/parameter.h"
#include "loom/ir/context.h"
#include "loom/ir/local_value_domain.h"
#include "loom/ir/module.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/channel/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/launch_config.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/pipeline/ops.h"
#include "loom/ops/type_builders.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/pass/value_facts.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/arch/amd/xdna/array/facts.h"
#include "loom/target/arch/amd/xdna/array/kernel_binding.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/target/function_version.h"
#include "loom/util/adaptive_sort.h"
#include "loom/util/fact_loop.h"

typedef struct loom_xdna_kernel_access_binding_t {
  // Binding referenced by this source memory operation.
  uint16_t binding_index;

  // Aggregate read/write effects through the binding at this operation.
  loom_view_access_flags_t access;

  // Mutable channel obligation held while the source operation executes.
  loom_value_id_t read;

  // Borrowed complete record used for coherent egress.
  loom_value_id_t view;
} loom_xdna_kernel_access_binding_t;

typedef struct loom_xdna_kernel_access_plan_t {
  // Source memory operation surrounded by coherent transfers.
  loom_op_t* operation;

  // First row in the realization plan's access_bindings table.
  iree_host_size_t binding_start;

  // Number of distinct external bindings referenced by the operation.
  uint16_t binding_count;
} loom_xdna_kernel_access_plan_t;

// An external field can be aligned by the sum of a binding displacement
// and a view offset. The local allocation replaces only the former.
typedef struct loom_xdna_kernel_packed_access_t {
  // Next access whose original alignment does not survive relocation.
  struct loom_xdna_kernel_packed_access_t* next;
  // Source operation needing a packed view of its local storage.
  loom_op_t* operation;
  // MemoryAccess operand that names the view.
  uint8_t operand_index;
  // Alignment is weakened only when this binding can move by a DMA word.
  bool mobile_only;
} loom_xdna_kernel_packed_access_t;

typedef enum loom_xdna_kernel_realization_mode_e {
  // Bulk transfers surround a worker using independent or shared slots.
  LOOM_XDNA_KERNEL_REALIZATION_SNAPSHOT = 0,

  // Each source memory operation refreshes and flushes its local mirrors.
  LOOM_XDNA_KERNEL_REALIZATION_COHERENT = 1,
} loom_xdna_kernel_realization_mode_t;

typedef struct loom_xdna_kernel_realization_plan_t {
  // Source kernel being replaced.
  loom_func_like_t function;

  // The sole possible conflict. Cleared for independent or per-access DMA.
  loom_xdna_kernel_binding_pair_t pair;

  // One plan entry per source kernel argument.
  loom_xdna_kernel_binding_plan_t* bindings;

  // Number of source kernel arguments and binding entries.
  uint16_t binding_count;

  // Ordered source operations, retained only when bindings may conflict.
  loom_xdna_kernel_access_plan_t* accesses;

  // Number of source memory operations in accesses.
  iree_host_size_t access_count;

  // Allocated entry capacity for accesses during planning.
  iree_host_size_t access_capacity;

  // Flat per-operation binding effects in source walk order.
  loom_xdna_kernel_access_binding_t* access_bindings;

  // Number of initialized rows in access_bindings.
  iree_host_size_t access_binding_count;

  // Allocated row capacity for access_bindings during planning.
  iree_host_size_t access_binding_capacity;

  // Sparse list of accesses with a weaker local alignment.
  loom_xdna_kernel_packed_access_t* packed_accesses;

  // Assumption results whose byte origins move to tile-local storage.
  loom_view_storage_relocation_t relocation;

  // Selected alias-preserving realization mechanics.
  loom_xdna_kernel_realization_mode_t mode;

  // Rows selected from the exact physical array profile.
  uint16_t dma_row;
  uint16_t compute_row;

  // Required endpoint and local-allocation alignment.
  uint64_t byte_alignment;

  // Common address and length unit for both DMA endpoints.
  uint64_t transfer_granularity;

  // True only after every admission requirement has been proven.
  bool admitted;

  // True when binding analysis emitted an admission diagnostic.
  bool rejected;
} loom_xdna_kernel_realization_plan_t;

typedef struct loom_xdna_kernel_realization_builder_t {
  loom_pass_t* pass;
  loom_module_t* module;
  loom_rewriter_t rewriter;
  loom_xdna_kernel_realization_plan_t* plan;
  loom_location_id_t location;
  loom_value_id_t byte_origin;
  loom_value_id_t capacity;
  loom_value_id_t memory;
  loom_type_t async_token_type;
  loom_type_t async_group_type;
} loom_xdna_kernel_realization_builder_t;

static iree_status_t loom_xdna_kernel_reject(loom_pass_t* pass,
                                             const loom_op_t* op,
                                             iree_string_view_t requirement) {
  const loom_diagnostic_param_t params[] = {loom_param_string(requirement)};
  const loom_diagnostic_emission_t emission = {
      .op = op,
      .error = LOOM_ERR_XDNA_051,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params),
  };
  return iree_diagnostic_emit(pass->diagnostic_emitter, &emission);
}

static bool loom_xdna_kernel_is_unit_launch(
    const loom_target_dispatch_workgroup_count_t* count,
    const loom_target_workgroup_size_t* size) {
  return count->x == 1 && count->y == 1 && count->z == 1 && size->x == 1 &&
         size->y == 1 && size->z == 1;
}

static loom_value_id_t loom_xdna_kernel_byte_origin(
    const loom_value_fact_table_t* facts, loom_value_id_t value_id) {
  const loom_value_facts_t value_facts =
      loom_value_fact_table_lookup(facts, value_id);
  const loom_fact_context_t* context = &facts->context;
  loom_value_fact_buffer_reference_t buffer_reference;
  if (loom_value_facts_query_buffer_reference(context, value_facts,
                                              &buffer_reference)) {
    return loom_value_fact_reference_resolve(
        buffer_reference.byte_origin_value_id, value_id);
  }
  loom_value_fact_view_reference_t view_reference;
  if (loom_value_facts_query_view_reference(context, value_facts,
                                            &view_reference)) {
    return loom_value_fact_reference_resolve(
        view_reference.byte_origin_value_id, value_id);
  }
  return LOOM_VALUE_ID_INVALID;
}

static uint16_t loom_xdna_kernel_find_binding(
    const loom_module_t* module,
    const loom_xdna_kernel_realization_plan_t* plan,
    loom_value_id_t root_value_id) {
  if (root_value_id == LOOM_VALUE_ID_INVALID) {
    return UINT16_MAX;
  }
  const loom_value_t* root = loom_module_value(module, root_value_id);
  if (!loom_value_is_block_arg(root)) {
    return UINT16_MAX;
  }
  const uint16_t index = loom_value_def_index(root);
  return index < plan->binding_count &&
                 plan->bindings[index].source_argument == root_value_id
             ? index
             : UINT16_MAX;
}

static iree_status_t loom_xdna_kernel_append_access(
    loom_pass_t* pass, loom_xdna_kernel_realization_plan_t* plan,
    loom_op_t* operation, uint16_t binding_index,
    loom_view_access_flags_t access) {
  loom_xdna_kernel_access_plan_t* operation_plan = NULL;
  if (plan->access_count != 0 &&
      plan->accesses[plan->access_count - 1].operation == operation) {
    operation_plan = &plan->accesses[plan->access_count - 1];
  } else {
    IREE_RETURN_IF_ERROR(
        iree_arena_grow_array(pass->arena, plan->access_count,
                              plan->access_count + 1, sizeof(*plan->accesses),
                              &plan->access_capacity, (void**)&plan->accesses));
    operation_plan = &plan->accesses[plan->access_count++];
    *operation_plan = (loom_xdna_kernel_access_plan_t){
        .operation = operation,
        .binding_start = plan->access_binding_count,
    };
  }
  for (uint16_t i = 0; i < operation_plan->binding_count; ++i) {
    loom_xdna_kernel_access_binding_t* existing =
        &plan->access_bindings[operation_plan->binding_start + i];
    if (existing->binding_index == binding_index) {
      existing->access |= access;
      return iree_ok_status();
    }
  }
  IREE_RETURN_IF_ERROR(iree_arena_grow_array(
      pass->arena, plan->access_binding_count, plan->access_binding_count + 1,
      sizeof(*plan->access_bindings), &plan->access_binding_capacity,
      (void**)&plan->access_bindings));
  plan->access_bindings[plan->access_binding_count++] =
      (loom_xdna_kernel_access_binding_t){
          .binding_index = binding_index,
          .access = access,
      };
  ++operation_plan->binding_count;
  return iree_ok_status();
}

static bool loom_xdna_kernel_bindings_are_nonconflicting(
    const loom_xdna_kernel_realization_plan_t* plan, uint16_t left,
    uint16_t right) {
  const loom_view_region_observation_t left_observation = {
      .region = &plan->bindings[left].root_region,
      .flags = plan->bindings[left].access,
  };
  const loom_view_region_observation_t right_observation = {
      .region = &plan->bindings[right].root_region,
      .flags = plan->bindings[right].access,
  };
  return loom_view_region_observations_are_nonconflicting(&left_observation,
                                                          &right_observation);
}

// Independent snapshots need neither the operation list nor its order.
// Keep a single unresolved pair for shared placement. More than one
// conflict can require transitive placement across three or more origins.
static bool loom_xdna_kernel_needs_access_order(
    loom_xdna_kernel_realization_plan_t* plan) {
  bool alias_sensitive = false;
  for (uint16_t i = 0; i < plan->binding_count; ++i) {
    if (!plan->bindings[i].used) {
      continue;
    }
    for (uint16_t j = (uint16_t)(i + 1); j < plan->binding_count; ++j) {
      if (!plan->bindings[j].used ||
          !iree_any_bit_set(plan->bindings[i].access | plan->bindings[j].access,
                            LOOM_VIEW_ACCESS_WRITE) ||
          loom_xdna_kernel_bindings_are_nonconflicting(plan, i, j)) {
        continue;
      }
      if (!alias_sensitive) {
        loom_xdna_kernel_binding_plan_t* left = &plan->bindings[i];
        loom_xdna_kernel_binding_plan_t* right = &plan->bindings[j];
        // Moving the smaller binding limits the SRAM overhang. On a tie
        // prefer a reader so the result can drain from its final position.
        const bool move_left =
            left->byte_length < right->byte_length ||
            (left->byte_length == right->byte_length &&
             !iree_any_bit_set(left->access, LOOM_VIEW_ACCESS_WRITE));
        plan->pair.mobile = move_left ? left : right;
        plan->pair.fixed = move_left ? right : left;
        alias_sensitive = true;
      } else {
        plan->pair.mobile = plan->pair.fixed = NULL;
      }
      if (iree_any_bit_set(plan->bindings[i].access & plan->bindings[j].access,
                           LOOM_VIEW_ACCESS_WRITE)) {
        plan->mode = LOOM_XDNA_KERNEL_REALIZATION_COHERENT;
      }
      if (!plan->pair.mobile &&
          plan->mode == LOOM_XDNA_KERNEL_REALIZATION_COHERENT) {
        return true;
      }
    }
  }
  return alias_sensitive;
}

// A read through one alias must observe earlier writes through another.
static bool loom_xdna_kernel_needs_refresh(
    loom_xdna_kernel_realization_plan_t* plan,
    const loom_view_region_table_t* regions) {
  const loom_block_t* entry =
      loom_region_entry_block(loom_func_like_body(plan->function));
  for (iree_host_size_t i = 0; i < plan->access_count; ++i) {
    const loom_xdna_kernel_access_plan_t* access = &plan->accesses[i];
    // This load sees the snapshot on every execution, even when nested.
    if (loom_view_region_table_reads_entry_contents(regions,
                                                    access->operation)) {
      continue;
    }
    const bool nested = access->operation->parent_block != entry;
    if (nested &&
        loom_traits_have_observable_effects(access->operation->traits)) {
      return true;
    }
    for (uint16_t j = 0; j < access->binding_count; ++j) {
      const loom_xdna_kernel_access_binding_t* binding =
          &plan->access_bindings[access->binding_start + j];
      if (!iree_any_bit_set(binding->access, LOOM_VIEW_ACCESS_READ)) {
        continue;
      }
      // Walk order suffices in the single entry block. A nested read with
      // no entry proof could follow a later store on the next iteration.
      if (nested) {
        return true;
      }
      for (uint16_t k = 0; k < plan->binding_count; ++k) {
        if (k != binding->binding_index && plan->bindings[k].written &&
            !loom_xdna_kernel_bindings_are_nonconflicting(
                plan, binding->binding_index, k)) {
          return true;
        }
      }
    }
    // Count nested stores as possible writes even on conditional paths.
    for (uint16_t j = 0; j < access->binding_count; ++j) {
      const loom_xdna_kernel_access_binding_t* binding =
          &plan->access_bindings[access->binding_start + j];
      if (iree_any_bit_set(binding->access, LOOM_VIEW_ACCESS_WRITE)) {
        plan->bindings[binding->binding_index].written = true;
      }
    }
  }
  return false;
}

typedef struct loom_xdna_kernel_store_axis_t {
  // Counted induction contributing to the address.
  loom_value_id_t induction;
  // Sum over all address terms naming this induction.
  int64_t coefficient;
  // Shared outer term in the two bounds, or NULL for an absolute range.
  const loom_symbolic_term_t* origin;
  // Exact sequence relative to the origin.
  loom_counted_range_t range;
} loom_xdna_kernel_store_axis_t;

// Consecutive stores commonly use the same axes. Reuse their fixed ranges
// while collecting a new set of coefficients for each store.
typedef struct loom_xdna_kernel_store_domain_t {
  // Number of initialized range entries.
  uint8_t cached_count;
  // Number of coefficients accumulated for the current store.
  uint8_t count;
  // Distinct inductions in canonical address-term order.
  loom_xdna_kernel_store_axis_t
      axes[LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_CAPACITY];
} loom_xdna_kernel_store_domain_t;

static bool loom_xdna_kernel_resolve_store_axis(
    const loom_symbolic_expr_context_t* context, loom_value_id_t induction,
    loom_xdna_kernel_store_axis_t* out_axis) {
  const loom_value_fact_table_t* facts = context->fact_table;
  const loom_loop_domain_t* loop =
      loom_value_fact_table_lookup_counted_loop_domain(facts, context->module,
                                                       induction);
  if (!loop) {
    return false;
  }
  int64_t first, limit;
  const loom_symbolic_term_t* origin = NULL;
  if (!loom_value_facts_as_exact_i64(
          loom_value_fact_table_lookup(facts, loop->lower_bound), &first) ||
      !loom_value_facts_as_exact_i64(
          loom_value_fact_table_lookup(facts, loop->upper_bound), &limit)) {
    origin = loom_symbolic_expr_lookup_relative_bounds(
        context, loop->lower_bound, loop->upper_bound, &first, &limit);
    if (!origin) {
      return false;
    }
  }
  if (!loom_value_fact_table_resolve_counted_range(facts, loop, first, limit,
                                                   &out_axis->range)) {
    return false;
  }
  out_axis->induction = induction;
  out_axis->origin = origin;
  return true;
}

static bool loom_xdna_kernel_add_store_axis(
    const loom_symbolic_expr_context_t* context,
    loom_xdna_kernel_store_domain_t* domain, loom_value_id_t induction,
    int64_t coefficient) {
  for (;;) {
    uint8_t i = 0;
    while (i < domain->count && domain->axes[i].induction != induction) {
      ++i;
    }
    loom_xdna_kernel_store_axis_t* axis = &domain->axes[i];
    if (i < domain->count) {
      if (!iree_checked_add_i64(axis->coefficient, coefficient,
                                &axis->coefficient)) {
        return false;
      }
    } else {
      if (i == IREE_ARRAYSIZE(domain->axes)) {
        return false;
      }
      if (i == domain->cached_count || axis->induction != induction) {
        if (!loom_xdna_kernel_resolve_store_axis(context, induction, axis)) {
          return false;
        }
        domain->cached_count = iree_max(domain->cached_count, i + 1);
      }
      axis->coefficient = coefficient;
      ++domain->count;
    }
    if (!axis->origin) {
      return true;
    }
    // For j in [s*i + first, s*i + limit), write j = s*i + k.
    // k is independent. Accumulate s*i with every other use of i.
    if (!iree_checked_mul_i64(coefficient, axis->origin->coefficient,
                              &coefficient)) {
      return false;
    }
    induction = axis->origin->value_id;
  }
}

// A signed scale or displacement may be cheaper as part of a materialized
// index than as an addressing mode. Use the retained symbolic expression
// for coverage without changing the offset chosen for code generation.
static bool loom_xdna_kernel_loop_store_rows(
    loom_xdna_kernel_store_domain_t* domain,
    const loom_symbolic_expr_context_t* context,
    const loom_low_source_memory_access_plan_t* store, int64_t width,
    int64_t* out_begin, loom_counted_rows_t* out_rows) {
  int64_t base = store->static_byte_offset;
  domain->count = 0;
  for (uint8_t i = 0; i < store->dynamic_term_count; ++i) {
    const loom_low_source_memory_dynamic_term_t* term =
        &store->dynamic_terms[i];
    if (term->stride_value_count) {
      return false;
    }
    if (loom_value_is_block_arg(
            loom_module_value(context->module, term->index))) {
      if (!loom_xdna_kernel_add_store_axis(context, domain, term->index,
                                           term->byte_stride)) {
        return false;
      }
      continue;
    }
    loom_symbolic_expr_summary_t summary;
    if (!loom_symbolic_expr_context_try_lookup_summary(context, term->index,
                                                       &summary) ||
        !loom_symbolic_expr_is_linear(&summary.expression) ||
        !iree_checked_mul_add_i64(base, term->byte_stride,
                                  summary.expression.constant, &base)) {
      return false;
    }
    for (iree_host_size_t j = 0; j < summary.expression.term_count; ++j) {
      const loom_symbolic_term_t* position = &summary.expression.terms[j];
      int64_t coefficient;
      if (!iree_checked_mul_i64(term->byte_stride, position->coefficient,
                                &coefficient) ||
          !loom_xdna_kernel_add_store_axis(context, domain, position->value_id,
                                           coefficient)) {
        return false;
      }
    }
  }
  loom_counted_axis_t axes[LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_CAPACITY];
  for (uint8_t i = 0; i < domain->count; ++i) {
    const loom_xdna_kernel_store_axis_t* source = &domain->axes[i];
    if (!loom_counted_range_project(&source->range, source->coefficient, &base,
                                    &axes[i])) {
      return false;
    }
  }
  *out_begin = base;
  return loom_counted_axes_project_rows(axes, domain->count, width, out_rows);
}

typedef struct loom_xdna_kernel_write_t {
  // Binding whose entry contents these stores replace.
  uint16_t binding_index;
  // First byte written relative to the binding.
  int64_t begin;
  // One dense interval or the same interval in each of several rows.
  loom_counted_rows_t rows;
} loom_xdna_kernel_write_t;

// Bound every possible access to the snapshot. For an unconditional store,
// also retain the exact rows it overwrites. A range of possible addresses
// alone cannot establish that the bytes between its endpoints are written.
static bool loom_xdna_kernel_project_access(
    loom_xdna_kernel_binding_plan_t* binding,
    const loom_view_region_table_t* regions,
    loom_xdna_kernel_store_domain_t* domain, const loom_op_t* op,
    loom_xdna_kernel_write_t* out_write) {
  const loom_symbolic_expr_context_t* context = regions->expression_context;
  const bool fragment_load = loom_vector_fragment_load_isa(op);
  const bool fragment = fragment_load || loom_vector_fragment_store_isa(op);
  loom_low_source_memory_axis_byte_stride_t strides[LOOM_TYPE_MAX_RANK];
  loom_low_source_memory_access_plan_t access;
  loom_low_source_memory_access_diagnostic_t diagnostic;
  if (!loom_low_source_memory_access_plan_build(
          regions, op, fragment ? strides : NULL, &access, &diagnostic) ||
      access.byte_origin_value_id != binding->source_argument ||
      access.materialized_base_region ||
      access.vector_offset_kind != LOOM_LOW_SOURCE_MEMORY_VECTOR_OFFSET_NONE ||
      access.vector_lane_byte_stride != access.element_byte_count) {
    return false;
  }
  int64_t width;
  if (fragment) {
    const loom_value_id_t rows = fragment_load
                                     ? loom_vector_fragment_load_rows(op)
                                     : loom_vector_fragment_store_rows(op);
    int64_t row_count;
    if (access.address_layout !=
            LOOM_LOW_SOURCE_MEMORY_ADDRESS_LAYOUT_COMPACT_ROW_MAJOR ||
        !loom_value_facts_as_exact_i64(
            loom_value_fact_table_lookup(context->fact_table, rows),
            &row_count) ||
        !iree_checked_mul_i64(
            row_count, strides[access.view_rank - 2].static_byte_coefficient,
            &width)) {
      return false;
    }
  } else if (!iree_checked_mul_i64(access.vector_lane_count,
                                   access.element_byte_count, &width)) {
    return false;
  }

  int64_t begin = access.static_byte_offset;
  int64_t last = begin;
  if (out_write) {
    loom_counted_rows_t rows = {.width = width};
    if (access.dynamic_term_count &&
        (!loom_xdna_kernel_loop_store_rows(domain, context, &access, width,
                                           &begin, &rows) ||
         !iree_checked_add_i64(begin, rows.last_offset, &last))) {
      return false;
    }
    width = rows.width;
    out_write->begin = begin;
    out_write->rows = rows;
  } else if (access.dynamic_term_count) {
    const loom_value_facts_t offsets =
        loom_low_source_memory_dynamic_offset_facts(&access, begin);
    begin = offsets.range_lo;
    last = offsets.range_hi;
  }
  if (begin < 0 || last > binding->byte_length - width) {
    return false;
  }
  binding->transfer_begin = iree_min(binding->transfer_begin, begin);
  binding->transfer_end = iree_max(binding->transfer_end, last + width);
  return true;
}

// A dense prefix needs no scratch. Return true only for a guaranteed
// store that could extend it once all of the rows and bounds are known.
static bool loom_xdna_kernel_record_transfer(
    loom_xdna_kernel_realization_plan_t* plan, uint16_t binding_index,
    const loom_view_region_table_t* regions,
    loom_xdna_kernel_store_domain_t* domain, loom_memory_access_t access,
    loom_memory_access_operation_kind_t kind,
    loom_xdna_kernel_write_t* out_pending) {
  loom_xdna_kernel_binding_plan_t* binding = &plan->bindings[binding_index];
  const bool overwrite =
      kind == LOOM_MEMORY_ACCESS_OPERATION_STORE &&
      binding->access == LOOM_VIEW_ACCESS_WRITE &&
      binding->initialized_end != binding->byte_length &&
      loom_memory_access_mask(access) == LOOM_VALUE_ID_INVALID &&
      loom_view_region_table_block_must_execute(regions,
                                                access.op->parent_block);
  if (!overwrite && binding->transfer_begin == 0 &&
      binding->transfer_end == binding->byte_length) {
    return false;
  }
  if ((plan->mode == LOOM_XDNA_KERNEL_REALIZATION_COHERENT &&
       !plan->pair.mobile) ||
      (kind != LOOM_MEMORY_ACCESS_OPERATION_LOAD &&
       kind != LOOM_MEMORY_ACCESS_OPERATION_STORE) ||
      !loom_xdna_kernel_project_access(binding, regions, domain, access.op,
                                       overwrite ? out_pending : NULL)) {
    binding->transfer_begin = 0;
    binding->transfer_end = binding->byte_length;
    return false;
  }
  if (!overwrite) {
    return false;
  }
  if (!out_pending->rows.stride &&
      out_pending->begin <= binding->initialized_end) {
    binding->initialized_end = iree_max(
        binding->initialized_end, out_pending->begin + out_pending->rows.width);
    return false;
  }
  out_pending->binding_index = binding_index;
  return true;
}

static bool loom_xdna_kernel_write_less(const loom_xdna_kernel_write_t* left,
                                        const loom_xdna_kernel_write_t* right) {
  if (left->binding_index != right->binding_index) {
    return left->binding_index < right->binding_index;
  }
  return left->begin < right->begin;
}

LOOM_DEFINE_ADAPTIVE_SORT(loom_xdna_kernel_sort_writes,
                          loom_xdna_kernel_write_t, loom_xdna_kernel_write_less)

// Different planes may be interleaved in program order. Join first-row
// intervals in address order. When their union reaches the next row start,
// every repetition is contiguous provided the pitch and final row match.
static void loom_xdna_kernel_join_writes(
    loom_xdna_kernel_binding_plan_t* bindings, loom_xdna_kernel_write_t* writes,
    iree_host_size_t count) {
  loom_xdna_kernel_sort_writes(writes, count);
  iree_host_size_t i = 0;
  while (i < count) {
    const loom_xdna_kernel_write_t* first = &writes[i++];
    loom_xdna_kernel_binding_plan_t* binding = &bindings[first->binding_index];
    if (first->begin > binding->initialized_end) {
      continue;
    }
    int64_t end = first->begin + first->rows.width;
    while (end - first->begin < first->rows.stride && i < count) {
      const loom_xdna_kernel_write_t* next = &writes[i];
      if (next->binding_index != first->binding_index || next->begin > end ||
          next->rows.stride != first->rows.stride ||
          next->rows.last_offset != first->rows.last_offset) {
        break;
      }
      end = iree_max(end, next->begin + next->rows.width);
      ++i;
    }
    if (end - first->begin >= first->rows.stride) {
      end += first->rows.last_offset;
    }
    binding->initialized_end = iree_max(binding->initialized_end, end);
  }
}

// SRAM placement can satisfy native register alignment independently of
// the caller's buffer. Any padding stays between allocations, outside the
// logical DMA footprint.
static uint32_t loom_xdna_kernel_access_alignment(
    const loom_module_t* module, loom_memory_access_t access,
    loom_memory_access_operation_kind_t kind,
    const loom_xdna_tile_memory_facts_t* memory) {
  loom_value_id_t value;
  if (kind == LOOM_MEMORY_ACCESS_OPERATION_LOAD &&
      access.op->result_count == 1) {
    value = loom_op_const_results(access.op)[0];
  } else if (kind == LOOM_MEMORY_ACCESS_OPERATION_STORE) {
    value = loom_memory_access_value(access);
  } else {
    return 1;
  }
  const loom_type_t type = loom_module_value_type(module, value);
  uint64_t lanes;
  if (!loom_type_is_vector(type) ||
      loom_memory_access_offsets(access) != LOOM_VALUE_ID_INVALID ||
      !loom_type_static_element_count(type, &lanes)) {
    return 1;
  }
  // Flat vectors and compact fragments can carry an 8x8 accumulator.
  const loom_scalar_type_t element = loom_type_element_type(type);
  if (lanes == 64 && loom_memory_access_mask(access) == LOOM_VALUE_ID_INVALID &&
      (element == LOOM_SCALAR_TYPE_I32 || element == LOOM_SCALAR_TYPE_F32)) {
    return iree_max(memory->accumulator_alignment, memory->vector_alignment);
  }
  // Align for the largest packet the load or store can transfer. A short
  // tail does not reduce the alignment available to a full-width prefix.
  const int32_t bits = loom_scalar_type_bitwidth(element);
  uint64_t width;
  if (bits <= 0 || !iree_checked_mul_u64(lanes, (uint32_t)bits, &width)) {
    return 1;
  }
  uint32_t alignment = memory->vector_alignment;
  while (alignment > 1 && width < 8u * alignment) {
    alignment >>= 1;
  }
  return alignment;
}

static iree_status_t loom_xdna_kernel_plan_bindings(
    loom_pass_t* pass, loom_module_t* module,
    loom_xdna_kernel_realization_plan_t* plan,
    const loom_value_fact_table_t* facts,
    const loom_xdna_tile_memory_facts_t* memory) {
  loom_region_t* body = loom_func_like_body(plan->function);
  loom_local_value_domain_t domain = {0};
  IREE_RETURN_IF_ERROR(loom_local_value_domain_acquire_for_region_tree(
      module, body, pass->arena, &domain));

  loom_symbolic_expr_context_t expressions;
  loom_symbolic_expr_context_initialize(module, &domain, facts, pass->arena,
                                        &expressions);
  loom_view_region_table_t regions;
  iree_status_t status =
      loom_view_region_table_initialize(&domain, &expressions, &regions);
  if (iree_status_is_ok(status)) {
    regions.relocation = &plan->relocation;
    status = loom_view_region_table_analyze(&regions);
  }

  for (uint16_t i = 0;
       i < plan->binding_count && iree_status_is_ok(status) && !plan->rejected;
       ++i) {
    loom_xdna_kernel_binding_plan_t* binding = &plan->bindings[i];
    const loom_value_t* argument =
        loom_module_value(module, binding->source_argument);
    if (loom_value_has_no_uses(argument)) {
      continue;
    }
    if (loom_view_region_table_root_has_opaque_uses(&regions,
                                                    binding->source_argument)) {
      plan->rejected = true;
      status = loom_xdna_kernel_reject(
          pass, plan->function.op,
          IREE_SV("buffer arguments reaching only typed views through "
                  "root-preserving refinements"));
      break;
    }

    int64_t maximum_end = 0;
    bool has_region = false;
    binding->byte_alignment = plan->byte_alignment;
    for (iree_host_size_t r = 0; r < regions.region_count; ++r) {
      const loom_view_region_t* region = &regions.regions[r];
      if (region->byte_origin_value_id != binding->source_argument ||
          region->access_flags == 0) {
        continue;
      }
      if (!loom_symbolic_expr_is_constant(&region->begin_byte_offset) ||
          !loom_symbolic_expr_is_constant(&region->end_byte_offset) ||
          region->begin_byte_offset.constant < 0 ||
          region->end_byte_offset.constant <=
              region->begin_byte_offset.constant) {
        plan->rejected = true;
        status = loom_xdna_kernel_reject(
            pass, plan->function.op,
            IREE_SV("statically bounded nonempty typed-view footprints"));
        break;
      }
      maximum_end = iree_max(maximum_end, region->end_byte_offset.constant);
      if (!has_region) {
        binding->root_region = *region;
        has_region = true;
      } else {
        if (binding->root_region.alias_scope_id != region->alias_scope_id) {
          binding->root_region.alias_scope_id =
              LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE;
        }
        if (binding->root_region.restrict_access.domain_id !=
                region->restrict_access.domain_id ||
            binding->root_region.restrict_access.scope_id !=
                region->restrict_access.scope_id) {
          binding->root_region.restrict_access =
              (loom_value_fact_restrict_access_t){0};
        }
        if (binding->root_region.memory_space != region->memory_space) {
          binding->root_region.memory_space =
              LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN;
        }
        binding->root_region.origin = loom_value_fact_reference_origin_meet(
            binding->root_region.origin, region->origin);
      }
    }
    if (!iree_status_is_ok(status) || plan->rejected) {
      break;
    }
    binding->access = loom_view_region_table_root_access_flags(
        &regions, binding->source_argument);
    if (binding->access == 0 || maximum_end == 0 || !has_region) {
      plan->rejected = true;
      status = loom_xdna_kernel_reject(
          pass, plan->function.op,
          IREE_SV("an observable statically bounded access for each used "
                  "buffer argument"));
      break;
    }
    binding->used = true;
    binding->byte_length = maximum_end;
    binding->transfer_begin = maximum_end;
    binding->root_region.access_flags = binding->access;
  }

  const loom_storage_access_function_t* storage_access = NULL;
  if (iree_status_is_ok(status) && !plan->rejected) {
    loom_storage_access_scope_t storage_scope;
    loom_storage_access_scope_initialize(module, pass->arena, &storage_scope);
    status = loom_storage_access_require_function(
        &storage_scope, plan->function, &domain, &storage_access);
  }
  if (iree_status_is_ok(status) && !plan->rejected &&
      storage_access->has_unbounded_memory_access) {
    plan->rejected = true;
    status = loom_xdna_kernel_reject(
        pass, plan->function.op,
        IREE_SV("fully described external memory effects"));
  }
  const bool needs_access_order = loom_xdna_kernel_needs_access_order(plan);
  // A snapshot cannot stand in for independently observable executions,
  // even when the worker can preserve all read-after-write dependencies.
  if (loom_region_has_observable_effects(body)) {
    plan->pair.mobile = plan->pair.fixed = NULL;
  }
  loom_xdna_kernel_store_domain_t store_domain;
  store_domain.cached_count = 0;
  loom_xdna_kernel_write_t* pending_writes = NULL;
  iree_host_size_t pending_count = 0;
  iree_host_size_t pending_capacity = 0;
  for (const loom_storage_access_use_t* use =
           storage_access && !plan->rejected ? storage_access->uses : NULL;
       use && iree_status_is_ok(status); use = use->next_in_function) {
    const loom_view_region_t* region = NULL;
    const loom_value_id_t root =
        loom_view_region_table_try_lookup(&regions, use->value_id, &region)
            ? region->byte_origin_value_id
            : loom_xdna_kernel_byte_origin(facts, use->value_id);
    const uint16_t binding_index =
        loom_xdna_kernel_find_binding(module, plan, root);
    if (binding_index == UINT16_MAX) {
      continue;
    }
    const loom_storage_access_effects_t effects =
        loom_storage_access_use_effects(use);
    if (iree_any_bit_set(
            effects, LOOM_STORAGE_ACCESS_ESCAPE | LOOM_STORAGE_ACCESS_ASYNC)) {
      plan->rejected = true;
      status = loom_xdna_kernel_reject(
          pass, plan->function.op,
          IREE_SV("synchronous nonescaping external buffer accesses"));
      break;
    }
    const loom_memory_access_t memory_access =
        loom_memory_access_cast(module, use->operation);
    const loom_memory_access_operation_kind_t kind =
        loom_memory_access_operation_kind(memory_access);
    if (loom_memory_access_operation_kind_is_atomic(kind)) {
      plan->rejected = true;
      status = loom_xdna_kernel_reject(
          pass, plan->function.op,
          IREE_SV("non-atomic external buffer accesses"));
      break;
    }
    loom_xdna_kernel_binding_plan_t* binding = &plan->bindings[binding_index];
    if (region &&
        region->static_element_byte_count > (int64_t)plan->byte_alignment &&
        loom_memory_access_isa(memory_access)) {
      const uint8_t alignment = loom_type_view_alignment(
          loom_module_value_type(module, use->value_id));
      if (alignment > plan->byte_alignment) {
        // A typed access aligns the field. When its displacement is aligned,
        // align local byte zero too. Otherwise the caller supplies part of
        // the alignment. Replacing one DMA-aligned root with another preserves
        // only DMA alignment for that access.
        const bool aligned =
            (region->begin_byte_offset.constant & (alignment - 1)) == 0;
        if (aligned) {
          binding->byte_alignment =
              iree_max(binding->byte_alignment, alignment);
        }
        if (!aligned || binding == plan->pair.mobile) {
          loom_xdna_kernel_packed_access_t* packed = NULL;
          status = iree_arena_allocate(pass->arena, sizeof(*packed),
                                       (void**)&packed);
          if (!iree_status_is_ok(status)) {
            break;
          }
          *packed = (loom_xdna_kernel_packed_access_t){
              .next = plan->packed_accesses,
              .operation = (loom_op_t*)use->operation,
              .operand_index =
                  memory_access.op_vtable->memory_access->view_operand_index,
              .mobile_only = aligned,
          };
          plan->packed_accesses = packed;
        }
      }
    }
    if (binding->byte_alignment <
        iree_max(memory->vector_alignment, memory->accumulator_alignment)) {
      const uint32_t alignment = loom_xdna_kernel_access_alignment(
          module, memory_access, kind, memory);
      binding->byte_alignment = iree_max(binding->byte_alignment, alignment);
    }
    loom_view_access_flags_t access = 0;
    if (iree_any_bit_set(effects, LOOM_STORAGE_ACCESS_READ)) {
      access |= LOOM_VIEW_ACCESS_READ;
    }
    if (iree_any_bit_set(effects, LOOM_STORAGE_ACCESS_WRITE)) {
      access |= LOOM_VIEW_ACCESS_WRITE;
    }
    if (!access) {
      continue;
    }
    if (needs_access_order) {
      status = loom_xdna_kernel_append_access(
          pass, plan, (loom_op_t*)use->operation, binding_index, access);
      if (!iree_status_is_ok(status)) {
        break;
      }
    }
    loom_xdna_kernel_write_t write;
    if (loom_xdna_kernel_record_transfer(plan, binding_index, &regions,
                                         &store_domain, memory_access, kind,
                                         &write)) {
      status = iree_arena_grow_array(
          pass->arena, pending_count, pending_count + 1,
          sizeof(*pending_writes), &pending_capacity, (void**)&pending_writes);
      if (!iree_status_is_ok(status)) {
        break;
      }
      pending_writes[pending_count++] = write;
    }
  }
  if (iree_status_is_ok(status) && !plan->rejected) {
    if (needs_access_order &&
        plan->mode == LOOM_XDNA_KERNEL_REALIZATION_SNAPSHOT &&
        loom_xdna_kernel_needs_refresh(plan, &regions)) {
      plan->mode = LOOM_XDNA_KERNEL_REALIZATION_COHERENT;
    }
    if (plan->mode == LOOM_XDNA_KERNEL_REALIZATION_SNAPSHOT) {
      plan->pair.mobile = plan->pair.fixed = NULL;
    } else if (plan->pair.mobile) {
      // The pass arena owns these rows after the value domain is released.
      // The worker rewrites exactly the base views identified by analysis.
      plan->pair.regions = regions.regions;
      plan->pair.region_count = regions.region_count;
    }
    for (uint16_t i = 0; i < plan->binding_count; ++i) {
      loom_xdna_kernel_binding_plan_t* binding = &plan->bindings[i];
      if (!binding->used) {
        continue;
      }
      if (!binding->transfer_end) {
        plan->rejected = true;
        status = loom_xdna_kernel_reject(
            pass, plan->function.op,
            IREE_SV("indexed external buffer accesses"));
        break;
      }
      if (plan->mode == LOOM_XDNA_KERNEL_REALIZATION_COHERENT &&
          !plan->pair.mobile) {
        binding->transfer_begin = 0;
        binding->transfer_end = binding->byte_length;
        continue;
      }
      // Keep boundary words in the transfer. Start the overwrite proof at
      // the rounded address so untouched bytes in those words stay live.
      binding->transfer_begin &= -(int64_t)plan->transfer_granularity;
      binding->transfer_end =
          (int64_t)iree_min(iree_align_uint64((uint64_t)binding->transfer_end,
                                              plan->transfer_granularity),
                            (uint64_t)binding->byte_length);
      binding->initialized_end =
          iree_max(binding->initialized_end, binding->transfer_begin);
    }
  }
  if (iree_status_is_ok(status) && !plan->rejected) {
    if (pending_count && (plan->mode == LOOM_XDNA_KERNEL_REALIZATION_SNAPSHOT ||
                          plan->pair.mobile)) {
      loom_xdna_kernel_join_writes(plan->bindings, pending_writes,
                                   pending_count);
    }
    // Resolve each assumption against the original byte origins before any
    // rewrite. A local allocation's promises survive even in a mixed tuple.
    loom_view_storage_relocation_t* relocation = &plan->relocation;
    iree_host_size_t count = 0;
    for (iree_host_size_t i = 0; i < relocation->count; ++i) {
      const loom_value_id_t result = relocation->results[i];
      const loom_value_id_t origin =
          loom_xdna_kernel_byte_origin(facts, result);
      if (loom_xdna_kernel_find_binding(module, plan, origin) != UINT16_MAX) {
        relocation->results[count++] = result;
      }
    }
    relocation->count = count;
  }

  loom_local_value_domain_release(&domain);
  return status;
}

// The ordinary admission already bounded each footprint by core capacity.
// Place the mobile home slot first, then the fixed slot. An overlapping
// mobile record can extend at most to the last fixed word plus its width.
static bool loom_xdna_kernel_place_pair(
    loom_xdna_kernel_realization_plan_t* plan, uint32_t capacity) {
  loom_xdna_kernel_binding_pair_t* pair = &plan->pair;
  const loom_xdna_kernel_binding_plan_t* mobile = pair->mobile;
  const loom_xdna_kernel_binding_plan_t* fixed = pair->fixed;
  if ((mobile->transfer_end | fixed->transfer_end) &
      ((int64_t)plan->transfer_granularity - 1)) {
    return false;
  }
  pair->pivot = (int64_t)iree_align_uint64((uint64_t)mobile->byte_length,
                                           fixed->byte_alignment);
  const int64_t last_origin = pair->pivot + fixed->transfer_end -
                              mobile->transfer_begin -
                              (int64_t)plan->byte_alignment;
  pair->byte_length = iree_max(pair->pivot + fixed->byte_length,
                               last_origin + mobile->byte_length);
  uint64_t length = (uint64_t)pair->byte_length;
  for (uint16_t i = 0; i < plan->binding_count; ++i) {
    const loom_xdna_kernel_binding_plan_t* binding = &plan->bindings[i];
    if (binding->used && binding != fixed && binding != mobile) {
      length = iree_align_uint64(length, binding->byte_alignment) +
               (uint64_t)binding->byte_length;
    }
  }
  return iree_align_uint64(length, 8) + 2 * sizeof(uint64_t) <= capacity;
}

static iree_status_t loom_xdna_kernel_plan(
    const loom_xdna_array_family_t* family, loom_pass_t* pass,
    loom_module_t* module, loom_func_like_t function,
    loom_xdna_kernel_realization_plan_t* out_plan) {
  *out_plan = (loom_xdna_kernel_realization_plan_t){.function = function};
  const loom_target_facts_t* function_target_facts =
      loom_target_function_version_target_facts(pass->function_version);
  if (!family) {
    return loom_xdna_kernel_reject(pass, function.op,
                                   IREE_SV("an exact deployment profile"));
  }
  const loom_xdna_tile_facts_t* compute_facts =
      loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_COMPUTE);
  const loom_xdna_tile_facts_t* shim_facts =
      loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_SHIM_NOC);
  if (family->column_count == 0 || compute_facts->row_count < 2) {
    return loom_xdna_kernel_reject(
        pass, function.op,
        IREE_SV("two compute rows in the selected array partition"));
  }
  out_plan->dma_row = compute_facts->first_row;
  out_plan->compute_row = (uint16_t)(compute_facts->first_row + 1);
  out_plan->byte_alignment =
      iree_max((uint64_t)compute_facts->dma.address_alignment,
               (uint64_t)shim_facts->dma.address_alignment);
  out_plan->transfer_granularity =
      iree_max(out_plan->byte_alignment,
               iree_max(compute_facts->dma.transfer_length_granularity,
                        shim_facts->dma.transfer_length_granularity));

  const loom_value_slice_t workload =
      loom_kernel_workload_arg_ids(module, function.op);
  if (workload.count != 0) {
    return loom_xdna_kernel_reject(
        pass, function.op, IREE_SV("a kernel without configuration arguments"));
  }
  uint8_t export_linkage = 0;
  if (loom_func_like_export_symbol(function) != LOOM_STRING_ID_INVALID ||
      loom_func_like_export_linkage(function, &export_linkage)) {
    return loom_xdna_kernel_reject(
        pass, function.op,
        IREE_SV("the default kernel export name and linkage"));
  }
  loom_region_t* body = loom_func_like_body(function);
  if (body == NULL || body->block_count != 1 ||
      !loom_kernel_return_isa(loom_region_entry_block(body)->last_op)) {
    return loom_xdna_kernel_reject(
        pass, function.op, IREE_SV("a single-block result-free kernel body"));
  }

  loom_value_fact_table_t* facts = NULL;
  IREE_RETURN_IF_ERROR(loom_pass_value_facts_acquire(
      pass, module,
      loom_pass_value_fact_scope_function_for_target(function,
                                                     function_target_facts),
      &facts));
  loom_target_dispatch_workgroup_count_t workgroup_count = {0};
  loom_target_workgroup_size_t workgroup_size = {0};
  if (!loom_kernel_def_static_workgroup_count_from_facts(
          module, function.op, facts, &workgroup_count) ||
      !loom_kernel_def_static_workgroup_size_from_facts(
          module, function.op, facts, &workgroup_size) ||
      !loom_xdna_kernel_is_unit_launch(&workgroup_count, &workgroup_size)) {
    return loom_xdna_kernel_reject(
        pass, function.op,
        IREE_SV("a static one-workgroup, one-workitem launch"));
  }
  const loom_op_t* launch_config =
      loom_kernel_def_launch_config_op(function.op);
  if (loom_kernel_launch_config_has_workgroup_cluster_size(launch_config)) {
    loom_target_workgroup_cluster_size_t cluster_size = {0};
    if (!loom_kernel_def_static_workgroup_cluster_size_from_facts(
            module, function.op, facts, &cluster_size) ||
        cluster_size.x != 1 || cluster_size.y != 1 || cluster_size.z != 1) {
      return loom_xdna_kernel_reject(pass, function.op,
                                     IREE_SV("a unit workgroup cluster"));
    }
  }

  const loom_value_id_t* arguments =
      loom_func_like_arg_ids(function, &out_plan->binding_count);
  if (out_plan->binding_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        pass->arena, out_plan->binding_count, sizeof(*out_plan->bindings),
        (void**)&out_plan->bindings));
    memset(out_plan->bindings, 0,
           out_plan->binding_count * sizeof(*out_plan->bindings));
  }
  for (uint16_t i = 0; i < out_plan->binding_count; ++i) {
    if (!loom_type_is_buffer(loom_module_value_type(module, arguments[i]))) {
      return loom_xdna_kernel_reject(
          pass, function.op,
          IREE_SV("buffer-only invocation arguments after specialization"));
    }
    out_plan->bindings[i].source_argument = arguments[i];
  }
  IREE_RETURN_IF_ERROR(loom_xdna_kernel_plan_bindings(
      pass, module, out_plan, facts, &compute_facts->memory));
  if (out_plan->rejected) {
    return iree_ok_status();
  }

  uint64_t local_byte_length = 0;
  for (uint16_t i = 0; i < out_plan->binding_count; ++i) {
    const loom_xdna_kernel_binding_plan_t* binding = &out_plan->bindings[i];
    if (!binding->used) {
      continue;
    }
    if (!iree_checked_align_u64(local_byte_length, binding->byte_alignment,
                                &local_byte_length) ||
        !iree_checked_add_u64(local_byte_length, (uint64_t)binding->byte_length,
                              &local_byte_length)) {
      return loom_xdna_kernel_reject(
          pass, function.op,
          IREE_SV("staged binding footprints representable in local memory"));
    }
  }
  if (local_byte_length > compute_facts->memory.local_capacity) {
    return loom_xdna_kernel_reject(
        pass, function.op,
        IREE_SV("enough tile-local memory for staged kernel bindings"));
  }
  if (out_plan->pair.mobile) {
    if (loom_xdna_kernel_place_pair(out_plan,
                                    compute_facts->memory.local_capacity)) {
      out_plan->mode = LOOM_XDNA_KERNEL_REALIZATION_SNAPSHOT;
    } else {
      // Without room for the shared image, retain per-access coherence.
      out_plan->pair.mobile = out_plan->pair.fixed = NULL;
      for (uint16_t i = 0; i < out_plan->binding_count; ++i) {
        out_plan->bindings[i].transfer_begin = 0;
        out_plan->bindings[i].transfer_end = out_plan->bindings[i].byte_length;
      }
    }
  }
  out_plan->admitted = true;
  return iree_ok_status();
}

static iree_status_t loom_xdna_kernel_build_constant(
    loom_builder_t* builder, int64_t value, loom_type_t type,
    loom_location_id_t location, loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(builder, loom_attr_i64(value),
                                                 type, location, &op));
  *out_value = loom_index_constant_result(op);
  return iree_ok_status();
}

static iree_status_t loom_xdna_kernel_make_opaque_type(loom_builder_t* builder,
                                                       iree_string_view_t name,
                                                       loom_type_t* out_type) {
  loom_string_id_t name_id = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_builder_intern_string(builder, name, &name_id));
  *out_type = loom_type_dialect_opaque(name_id);
  return loom_module_intern_type(builder->module, *out_type, out_type);
}

static iree_status_t loom_xdna_kernel_build_async_transfer(
    loom_xdna_kernel_realization_builder_t* builder, loom_value_id_t source,
    loom_value_id_t target, loom_kernel_direction_t direction) {
  loom_op_t* copy_op = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_async_copy_build(
      &builder->rewriter.builder, source, target, LOOM_CACHE_SCOPE_WORKGROUP,
      LOOM_CACHE_TEMPORAL_REGULAR, direction, builder->async_token_type,
      builder->location, &copy_op));
  const loom_value_id_t token = loom_kernel_async_copy_token(copy_op);
  loom_op_t* group_op = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_async_group_build(
      &builder->rewriter.builder, &token, 1, builder->async_group_type,
      builder->location, &group_op));
  loom_op_t* wait_op = NULL;
  return loom_kernel_async_wait_build(&builder->rewriter.builder,
                                      loom_kernel_async_group_group(group_op),
                                      0, builder->location, &wait_op);
}

static iree_status_t loom_xdna_kernel_allocate(
    loom_xdna_kernel_realization_builder_t* builder, int64_t length,
    uint64_t alignment, loom_value_id_t* out_buffer) {
  loom_builder_t* ir = &builder->rewriter.builder;
  loom_value_id_t byte_length = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_xdna_kernel_build_constant(
      ir, length, loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET), builder->location,
      &byte_length));
  loom_op_t* allocation_op = NULL;
  IREE_RETURN_IF_ERROR(loom_buffer_alloca_build(
      ir, LOOM_BUFFER_ALLOCA_BUILD_FLAG_HAS_POOL,
      LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP, builder->memory, alignment,
      byte_length, loom_type_buffer(), builder->location, &allocation_op));
  *out_buffer = loom_buffer_alloca_result(allocation_op);
  return iree_ok_status();
}

static iree_status_t loom_xdna_kernel_build_channels(
    loom_xdna_kernel_realization_builder_t* builder,
    loom_xdna_kernel_binding_plan_t* binding) {
  loom_builder_t* ir = &builder->rewriter.builder;
  // DMA always uses a static slot, including for an interior slice.
  binding->record_offset = builder->byte_origin;
  if (binding->transfer_begin) {
    IREE_RETURN_IF_ERROR(loom_xdna_kernel_build_constant(
        ir, binding->transfer_begin, loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET),
        builder->location, &binding->record_offset));
  }
  const uint64_t length =
      loom_dim_pack_static(binding->transfer_end - binding->transfer_begin);
  const loom_type_t record_view_type =
      loom_type_shaped_1d(LOOM_TYPE_VIEW, LOOM_SCALAR_TYPE_I8, length, 0);
  IREE_RETURN_IF_ERROR(loom_module_intern_type(
      builder->module, record_view_type, &binding->record_view_type));
  const loom_type_t slot_view_type = loom_type_shaped_2d(
      LOOM_TYPE_VIEW, LOOM_SCALAR_TYPE_I8, loom_dim_pack_static(1), length, 0);
  loom_type_t interned_slot_view_type = slot_view_type;
  IREE_RETURN_IF_ERROR(loom_module_intern_type(builder->module, slot_view_type,
                                               &interned_slot_view_type));
  loom_value_id_t slot_offset = binding->record_offset;
  const loom_xdna_kernel_binding_pair_t* pair = &builder->plan->pair;
  if (binding == pair->fixed) {
    IREE_RETURN_IF_ERROR(loom_xdna_kernel_build_constant(
        ir, pair->pivot + binding->transfer_begin,
        loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET), builder->location,
        &slot_offset));
  }
  loom_op_t* slots_op = NULL;
  IREE_RETURN_IF_ERROR(loom_buffer_view_build(
      ir, binding->local_buffer, slot_offset, interned_slot_view_type,
      builder->location, &slots_op));

  const loom_type_t payload_type =
      loom_type_shaped_1d(LOOM_TYPE_TILE, LOOM_SCALAR_TYPE_I8, length, 0);
  loom_type_id_t payload_type_id = LOOM_TYPE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_module_intern_type_id(builder->module, payload_type,
                                                  &payload_type_id));
  loom_type_t channel_type = loom_type_none();
  IREE_RETURN_IF_ERROR(
      loom_channel_type_make(builder->module, payload_type_id, &channel_type));
  const bool coherent =
      builder->plan->mode == LOOM_XDNA_KERNEL_REALIZATION_COHERENT;
  IREE_RETURN_IF_ERROR(loom_read_type_make(
      builder->module, coherent ? LOOM_READ_TYPE_BUILD_FLAG_HAS_MODE : 0,
      payload_type_id, coherent ? LOOM_READ_TYPE_MODE_MUTABLE : 0,
      &binding->read_type));
  IREE_RETURN_IF_ERROR(loom_write_type_make(builder->module, payload_type_id,
                                            &binding->write_type));

  loom_op_t* channel_op = NULL;
  binding->input_channel = LOOM_VALUE_ID_INVALID;
  if (coherent || binding->initialized_end != binding->transfer_end) {
    IREE_RETURN_IF_ERROR(loom_channel_bind_build(
        ir, LOOM_CHANNEL_BIND_DISCIPLINE_FIFO,
        loom_buffer_view_result(slots_op), builder->capacity, channel_type,
        builder->location, &channel_op));
    binding->input_channel = loom_channel_bind_result(channel_op);
  }
  if (!coherent && iree_any_bit_set(binding->access, LOOM_VIEW_ACCESS_WRITE)) {
    IREE_RETURN_IF_ERROR(loom_channel_bind_build(
        ir, LOOM_CHANNEL_BIND_DISCIPLINE_FIFO,
        loom_buffer_view_result(slots_op), builder->capacity, channel_type,
        builder->location, &channel_op));
    binding->output_channel = loom_channel_bind_result(channel_op);
  }
  return iree_ok_status();
}

static iree_status_t loom_xdna_kernel_build_storage(
    loom_xdna_kernel_realization_builder_t* builder,
    loom_block_t* pipeline_entry) {
  loom_builder_t* ir = &builder->rewriter.builder;
  const int64_t memory_coordinates[] = {0, builder->plan->compute_row};
  loom_op_t* memory_op = NULL;
  IREE_RETURN_IF_ERROR(loom_pipeline_memory_build(
      ir, LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP, NULL, 0, memory_coordinates,
      IREE_ARRAYSIZE(memory_coordinates), loom_type_pool(), builder->location,
      &memory_op));
  builder->memory = loom_pipeline_memory_result(memory_op);

  loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  loom_type_t offset_type = loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET);
  IREE_RETURN_IF_ERROR(
      loom_module_intern_type(builder->module, index_type, &index_type));
  IREE_RETURN_IF_ERROR(
      loom_module_intern_type(builder->module, offset_type, &offset_type));
  IREE_RETURN_IF_ERROR(loom_xdna_kernel_build_constant(
      ir, 0, offset_type, builder->location, &builder->byte_origin));
  IREE_RETURN_IF_ERROR(loom_xdna_kernel_build_constant(
      ir, 1, index_type, builder->location, &builder->capacity));

  loom_xdna_kernel_binding_pair_t* pair = &builder->plan->pair;
  if (pair->mobile) {
    IREE_RETURN_IF_ERROR(loom_xdna_kernel_allocate(
        builder, pair->byte_length,
        iree_max(pair->fixed->byte_alignment, pair->mobile->byte_alignment),
        &pair->fixed->local_buffer));
    pair->mobile->local_buffer = pair->fixed->local_buffer;
  }
  for (uint16_t i = 0; i < builder->plan->binding_count; ++i) {
    loom_xdna_kernel_binding_plan_t* binding = &builder->plan->bindings[i];
    binding->external_binding = pipeline_entry->arg_ids[i];
    if (!binding->used) {
      continue;
    }
    const loom_type_t buffer_type = loom_type_buffer();
    loom_op_t* alignment_op = NULL;
    IREE_RETURN_IF_ERROR(loom_buffer_assume_alignment_build(
        ir, &binding->external_binding, 1, builder->plan->byte_alignment,
        &buffer_type, 1, builder->location, &alignment_op));
    binding->external_buffer = loom_op_results(alignment_op)[0];
    if (binding == pair->mobile || binding == pair->fixed) {
      loom_op_t* address;
      IREE_RETURN_IF_ERROR(loom_buffer_to_address_build(
          ir, binding->external_buffer, loom_type_scalar(LOOM_SCALAR_TYPE_I64),
          builder->location, &address));
      if (binding == pair->mobile) {
        pair->mobile_address = loom_buffer_to_address_result(address);
      } else {
        pair->fixed_address = loom_buffer_to_address_result(address);
      }
    } else {
      IREE_RETURN_IF_ERROR(loom_xdna_kernel_allocate(
          builder, binding->byte_length, binding->byte_alignment,
          &binding->local_buffer));
    }
    IREE_RETURN_IF_ERROR(loom_xdna_kernel_build_channels(builder, binding));
  }
  return iree_ok_status();
}

static iree_status_t loom_xdna_kernel_build_dma_strand(
    loom_xdna_kernel_realization_builder_t* builder) {
  loom_builder_t* ir = &builder->rewriter.builder;
  const int64_t origins[] = {0, builder->plan->dma_row};
  const int64_t counts[] = {1, 1};
  const int64_t strides[] = {1, 1};
  loom_op_t* strand_op = NULL;
  IREE_RETURN_IF_ERROR(loom_pipeline_strand_build(
      ir, 0, 0, loom_symbol_ref_null(), NULL, 0, origins,
      IREE_ARRAYSIZE(origins), NULL, 0, counts, IREE_ARRAYSIZE(counts), NULL, 0,
      strides, IREE_ARRAYSIZE(strides), builder->location, &strand_op));
  const loom_builder_ip_t pipeline_ip = loom_builder_enter_region(
      ir, strand_op, loom_pipeline_strand_body(strand_op));

  // Admit every input before waiting for any output so several bindings cannot
  // form a producer/consumer cycle across the two finite strands.
  for (uint16_t i = 0; i < builder->plan->binding_count; ++i) {
    loom_xdna_kernel_binding_plan_t* binding = &builder->plan->bindings[i];
    if (!binding->used) {
      continue;
    }
    loom_op_t* external_view_op = NULL;
    IREE_RETURN_IF_ERROR(loom_buffer_view_build(
        ir, binding->external_buffer, binding->record_offset,
        binding->record_view_type, builder->location, &external_view_op));
    binding->external_view = loom_buffer_view_result(external_view_op);
    if (binding->input_channel == LOOM_VALUE_ID_INVALID) {
      continue;
    }
    loom_op_t* reserve_op = NULL;
    IREE_RETURN_IF_ERROR(loom_channel_reserve_build(
        ir, binding->input_channel, binding->write_type,
        binding->record_view_type, builder->location, &reserve_op));
    IREE_RETURN_IF_ERROR(loom_xdna_kernel_build_async_transfer(
        builder, binding->external_view, loom_channel_reserve_view(reserve_op),
        LOOM_KERNEL_DIRECTION_GLOBAL_TO_WORKGROUP));
    loom_op_t* publish_op = NULL;
    IREE_RETURN_IF_ERROR(
        loom_channel_publish_build(ir, loom_channel_reserve_write(reserve_op),
                                   builder->location, &publish_op));
  }

  for (uint16_t i = 0; i < builder->plan->binding_count; ++i) {
    loom_xdna_kernel_binding_plan_t* binding = &builder->plan->bindings[i];
    if (!binding->used ||
        !iree_any_bit_set(binding->access, LOOM_VIEW_ACCESS_WRITE)) {
      continue;
    }
    loom_op_t* acquire_op = NULL;
    IREE_RETURN_IF_ERROR(loom_channel_acquire_build(
        ir, 0, 0, binding->output_channel, binding->read_type,
        binding->record_view_type, builder->location, &acquire_op));
    IREE_RETURN_IF_ERROR(loom_xdna_kernel_build_async_transfer(
        builder, loom_channel_acquire_view(acquire_op), binding->external_view,
        LOOM_KERNEL_DIRECTION_WORKGROUP_TO_GLOBAL));
    loom_op_t* release_op = NULL;
    IREE_RETURN_IF_ERROR(
        loom_channel_release_build(ir, loom_channel_acquire_read(acquire_op),
                                   builder->location, &release_op));
  }
  loom_op_t* end_op = NULL;
  IREE_RETURN_IF_ERROR(loom_pipeline_end_build(ir, builder->location, &end_op));
  loom_builder_restore(ir, pipeline_ip);
  return iree_ok_status();
}

// A storage assumption refines each operand independently. Forward the moved
// addresses to their users and keep a single assumption on any other operands.
static iree_status_t loom_xdna_kernel_retire_assumption(
    loom_rewriter_t* rewriter, loom_op_t* op, const loom_value_id_t* moved,
    uint16_t moved_count) {
  const loom_value_id_t* operands = loom_op_const_operands(op);
  if (moved_count == op->result_count) {
    return loom_rewriter_replace_all_uses_and_erase(rewriter, op, operands,
                                                    op->result_count);
  }

  const uint16_t retained_count = op->result_count - moved_count;
  loom_value_id_t* replacements = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(rewriter->arena, op->result_count,
                                sizeof(*replacements), (void**)&replacements));
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  loom_op_t* retained = NULL;
  IREE_RETURN_IF_ERROR(loom_builder_allocate_op(
      builder, op->kind, retained_count, retained_count, 0, 0,
      op->attribute_count, op->location, &retained));
  memcpy(loom_op_attrs(retained), loom_op_attrs(op),
         op->attribute_count * sizeof(loom_attribute_t));
  uint16_t next_moved = 0;
  for (uint16_t i = 0; i < op->result_count; ++i) {
    const loom_value_id_t result = loom_op_const_results(op)[i];
    if (next_moved < moved_count && moved[next_moved] == result) {
      replacements[i] = operands[i];
      ++next_moved;
    } else {
      const uint16_t j = i - next_moved;
      loom_op_operands(retained)[j] = operands[i];
      IREE_RETURN_IF_ERROR(loom_builder_define_result(
          builder, loom_module_value_type(rewriter->module, result),
          &loom_op_results(retained)[j]));
      replacements[i] = loom_op_results(retained)[j];
      IREE_RETURN_IF_ERROR(
          loom_rewriter_copy_value_name(rewriter, result, replacements[i]));
    }
  }
  IREE_RETURN_IF_ERROR(loom_builder_finalize_op(builder, retained));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, replacements,
                                                  op->result_count);
}

static iree_status_t loom_xdna_kernel_move_source_body(
    loom_xdna_kernel_realization_builder_t* builder, loom_op_t* end_op) {
  loom_block_t* source_block =
      loom_region_entry_block(loom_func_like_body(builder->plan->function));
  loom_op_t* first_op = source_block->first_op;
  for (loom_op_t* op = first_op; op != NULL;) {
    loom_op_t* next_op = op->next_op;
    if (!loom_kernel_return_isa(op)) {
      IREE_RETURN_IF_ERROR(
          loom_rewriter_move_before(&builder->rewriter, op, end_op));
    }
    op = next_op;
  }
  if (builder->plan->pair.mobile) {
    loom_builder_set_before(&builder->rewriter.builder, first_op);
    IREE_RETURN_IF_ERROR(loom_xdna_kernel_pair_prepare(
        &builder->rewriter, &builder->plan->pair,
        (uint32_t)builder->plan->byte_alignment, builder->location));
  }
  for (uint16_t i = 0; i < builder->plan->binding_count; ++i) {
    loom_xdna_kernel_binding_plan_t* binding = &builder->plan->bindings[i];
    if (!binding->used) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_except(
        &builder->rewriter, binding->source_argument, binding->local_buffer,
        builder->plan->function.op));
  }
  // Original spaces and alignments informed the transfer plan. The moved
  // body now derives both from its workgroup allocations and displacements.
  const loom_view_storage_relocation_t* relocation = &builder->plan->relocation;
  for (iree_host_size_t i = 0; i < relocation->count;) {
    const loom_value_id_t* moved = &relocation->results[i];
    loom_op_t* op =
        loom_value_def_op(loom_module_value(builder->module, moved[0]));
    uint16_t count = 1;
    while (count < op->result_count && i + count < relocation->count &&
           loom_value_def_op(
               loom_module_value(builder->module, moved[count])) == op) {
      ++count;
    }
    IREE_RETURN_IF_ERROR(loom_xdna_kernel_retire_assumption(&builder->rewriter,
                                                            op, moved, count));
    i += count;
  }
  for (const loom_xdna_kernel_packed_access_t* packed =
           builder->plan->packed_accesses;
       packed; packed = packed->next) {
    if (packed->mobile_only && !builder->plan->pair.mobile) {
      continue;
    }
    loom_op_t* access = packed->operation;
    const loom_value_id_t view =
        loom_op_const_operands(access)[packed->operand_index];
    const loom_type_t type = loom_type_view_with_alignment(
        loom_module_value_type(builder->module, view),
        (uint8_t)builder->plan->byte_alignment);
    loom_builder_t* ir = &builder->rewriter.builder;
    loom_builder_set_before(ir, access);
    loom_op_t* refinement = NULL;
    IREE_RETURN_IF_ERROR(
        loom_view_refine_build(ir, view, type, access->location, &refinement));
    IREE_RETURN_IF_ERROR(loom_rewriter_set_operand(
        &builder->rewriter, access, packed->operand_index,
        loom_view_refine_result(refinement)));
  }
  return iree_ok_status();
}

static iree_status_t loom_xdna_kernel_build_compute_strand(
    loom_xdna_kernel_realization_builder_t* builder) {
  loom_builder_t* ir = &builder->rewriter.builder;
  const loom_xdna_kernel_binding_pair_t* pair = &builder->plan->pair;
  const int64_t origins[] = {0, builder->plan->compute_row};
  const int64_t counts[] = {1, 1};
  const int64_t strides[] = {1, 1};
  loom_op_t* strand_op = NULL;
  IREE_RETURN_IF_ERROR(loom_pipeline_strand_build(
      ir, 0, 0, loom_symbol_ref_null(), NULL, 0, origins,
      IREE_ARRAYSIZE(origins), NULL, 0, counts, IREE_ARRAYSIZE(counts), NULL, 0,
      strides, IREE_ARRAYSIZE(strides), builder->location, &strand_op));
  const loom_builder_ip_t pipeline_ip = loom_builder_enter_region(
      ir, strand_op, loom_pipeline_strand_body(strand_op));

  for (uint16_t i = 0; i < builder->plan->binding_count; ++i) {
    loom_xdna_kernel_binding_plan_t* binding = &builder->plan->bindings[i];
    if (!binding->used) {
      continue;
    }
    const bool writes =
        iree_any_bit_set(binding->access, LOOM_VIEW_ACCESS_WRITE);
    if (binding->input_channel != LOOM_VALUE_ID_INVALID) {
      loom_op_t* acquire_op = NULL;
      IREE_RETURN_IF_ERROR(loom_channel_acquire_build(
          ir, 0, 0, binding->input_channel, binding->read_type,
          binding->record_view_type, builder->location, &acquire_op));
      binding->obligation = loom_channel_acquire_read(acquire_op);
      if (writes || binding == pair->mobile || binding == pair->fixed) {
        // Ingress publishes exactly once per invocation. End that immutable
        // borrow before granting write access to the same slot. Egress has
        // its own credits and cannot read the slot until we publish it.
        loom_op_t* release_op = NULL;
        IREE_RETURN_IF_ERROR(loom_channel_release_build(
            ir, binding->obligation, builder->location, &release_op));
      }
    }
    if (writes) {
      loom_op_t* reserve_op = NULL;
      IREE_RETURN_IF_ERROR(loom_channel_reserve_build(
          ir, binding->output_channel, binding->write_type,
          binding->record_view_type, builder->location, &reserve_op));
      binding->obligation = loom_channel_reserve_write(reserve_op);
    }
  }

  loom_op_t* end_op = NULL;
  IREE_RETURN_IF_ERROR(loom_pipeline_end_build(ir, builder->location, &end_op));
  loom_builder_restore(ir, pipeline_ip);
  IREE_RETURN_IF_ERROR(loom_xdna_kernel_move_source_body(builder, end_op));

  loom_builder_set_before(ir, end_op);
  if (pair->mobile) {
    IREE_RETURN_IF_ERROR(
        loom_xdna_kernel_pair_finish(ir, pair, builder->location));
  }
  for (uint16_t i = 0; i < builder->plan->binding_count; ++i) {
    loom_xdna_kernel_binding_plan_t* binding = &builder->plan->bindings[i];
    if (!binding->used) {
      continue;
    }
    if (iree_any_bit_set(binding->access, LOOM_VIEW_ACCESS_WRITE)) {
      loom_op_t* publish_op = NULL;
      IREE_RETURN_IF_ERROR(loom_channel_publish_build(
          ir, binding->obligation, builder->location, &publish_op));
    } else if (binding != pair->fixed && binding != pair->mobile) {
      loom_op_t* release_op = NULL;
      IREE_RETURN_IF_ERROR(loom_channel_release_build(
          ir, binding->obligation, builder->location, &release_op));
    }
  }
  loom_builder_restore(ir, pipeline_ip);
  return iree_ok_status();
}

static iree_status_t loom_xdna_kernel_build_coherent_strand(
    loom_xdna_kernel_realization_builder_t* builder) {
  loom_builder_t* ir = &builder->rewriter.builder;
  const int64_t origins[] = {0, builder->plan->compute_row};
  const int64_t counts[] = {1, 1};
  const int64_t strides[] = {1, 1};
  loom_op_t* strand_op = NULL;
  IREE_RETURN_IF_ERROR(loom_pipeline_strand_build(
      ir, 0, 0, loom_symbol_ref_null(), NULL, 0, origins,
      IREE_ARRAYSIZE(origins), NULL, 0, counts, IREE_ARRAYSIZE(counts), NULL, 0,
      strides, IREE_ARRAYSIZE(strides), builder->location, &strand_op));
  const loom_builder_ip_t pipeline_ip = loom_builder_enter_region(
      ir, strand_op, loom_pipeline_strand_body(strand_op));

  for (uint16_t i = 0; i < builder->plan->binding_count; ++i) {
    loom_xdna_kernel_binding_plan_t* binding = &builder->plan->bindings[i];
    if (!binding->used) {
      continue;
    }
    loom_op_t* external_view_op = NULL;
    IREE_RETURN_IF_ERROR(loom_buffer_view_build(
        ir, binding->external_buffer, builder->byte_origin,
        binding->record_view_type, builder->location, &external_view_op));
    binding->external_view = loom_buffer_view_result(external_view_op);
  }

  loom_op_t* end_op = NULL;
  IREE_RETURN_IF_ERROR(loom_pipeline_end_build(ir, builder->location, &end_op));
  loom_builder_restore(ir, pipeline_ip);
  IREE_RETURN_IF_ERROR(loom_xdna_kernel_move_source_body(builder, end_op));

  for (iree_host_size_t i = 0; i < builder->plan->access_count; ++i) {
    loom_xdna_kernel_access_plan_t* access = &builder->plan->accesses[i];
    loom_builder_set_before(ir, access->operation);
    for (uint16_t j = 0; j < access->binding_count; ++j) {
      loom_xdna_kernel_access_binding_t* access_binding =
          &builder->plan->access_bindings[access->binding_start + j];
      loom_xdna_kernel_binding_plan_t* binding =
          &builder->plan->bindings[access_binding->binding_index];
      loom_op_t* reserve_op = NULL;
      IREE_RETURN_IF_ERROR(loom_channel_reserve_build(
          ir, binding->input_channel, binding->write_type,
          binding->record_view_type, builder->location, &reserve_op));
      IREE_RETURN_IF_ERROR(loom_xdna_kernel_build_async_transfer(
          builder, binding->external_view,
          loom_channel_reserve_view(reserve_op),
          LOOM_KERNEL_DIRECTION_GLOBAL_TO_WORKGROUP));
      loom_op_t* publish_op = NULL;
      IREE_RETURN_IF_ERROR(
          loom_channel_publish_build(ir, loom_channel_reserve_write(reserve_op),
                                     builder->location, &publish_op));
      loom_op_t* acquire_op = NULL;
      IREE_RETURN_IF_ERROR(loom_channel_acquire_build(
          ir, LOOM_CHANNEL_ACQUIRE_BUILD_FLAG_HAS_MODE,
          LOOM_CHANNEL_MODE_MUTABLE, binding->input_channel, binding->read_type,
          binding->record_view_type, builder->location, &acquire_op));
      access_binding->read = loom_channel_acquire_read(acquire_op);
      access_binding->view = loom_channel_acquire_view(acquire_op);
    }
    loom_builder_set_after(ir, access->operation);
    for (uint16_t j = 0; j < access->binding_count; ++j) {
      const loom_xdna_kernel_access_binding_t* access_binding =
          &builder->plan->access_bindings[access->binding_start + j];
      if (!iree_any_bit_set(access_binding->access, LOOM_VIEW_ACCESS_WRITE)) {
        continue;
      }
      loom_xdna_kernel_binding_plan_t* binding =
          &builder->plan->bindings[access_binding->binding_index];
      IREE_RETURN_IF_ERROR(loom_xdna_kernel_build_async_transfer(
          builder, access_binding->view, binding->external_view,
          LOOM_KERNEL_DIRECTION_WORKGROUP_TO_GLOBAL));
    }
    for (uint16_t j = 0; j < access->binding_count; ++j) {
      const loom_xdna_kernel_access_binding_t* access_binding =
          &builder->plan->access_bindings[access->binding_start + j];
      loom_op_t* release_op = NULL;
      IREE_RETURN_IF_ERROR(loom_channel_release_build(
          ir, access_binding->read, builder->location, &release_op));
    }
  }
  loom_builder_restore(ir, pipeline_ip);
  return iree_ok_status();
}

static iree_status_t loom_xdna_kernel_remap_predicates(
    loom_module_t* module, const loom_value_id_t* source_arguments,
    const loom_value_id_t* target_arguments, uint16_t argument_count,
    loom_func_like_t target) {
  if (target.vtable->predicates_attr_index == LOOM_ATTR_INDEX_NONE) {
    return iree_ok_status();
  }
  const uint8_t attribute_index = target.vtable->predicates_attr_index;
  for (uint16_t i = 0; i < argument_count; ++i) {
    loom_attribute_t remapped = loom_op_const_attrs(target.op)[attribute_index];
    bool changed = false;
    IREE_RETURN_IF_ERROR(loom_module_replace_attribute_value_references(
        module, remapped, source_arguments[i], target_arguments[i], &remapped,
        &changed));
    if (changed) {
      IREE_RETURN_IF_ERROR(
          loom_op_set_attr(module, target.op, attribute_index, remapped));
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_xdna_kernel_apply(
    loom_pass_t* pass, loom_module_t* module,
    loom_xdna_kernel_realization_plan_t* plan) {
  loom_xdna_kernel_realization_builder_t builder = {
      .pass = pass,
      .module = module,
      .plan = plan,
      .location = plan->function.op->location,
      .byte_origin = LOOM_VALUE_ID_INVALID,
      .capacity = LOOM_VALUE_ID_INVALID,
      .memory = LOOM_VALUE_ID_INVALID,
  };
  loom_rewriter_initialize(&builder.rewriter, module, pass->arena);
  loom_builder_t* ir = &builder.rewriter.builder;

  const loom_symbol_ref_t callee = loom_func_like_callee(plan->function);
  uint16_t source_argument_count = 0;
  const loom_value_id_t* source_arguments =
      loom_func_like_arg_ids(plan->function, &source_argument_count);
  loom_type_t* binding_types = NULL;
  iree_status_t status = iree_ok_status();
  if (source_argument_count != 0) {
    status = iree_arena_allocate_array(pass->arena, source_argument_count,
                                       sizeof(*binding_types),
                                       (void**)&binding_types);
    if (iree_status_is_ok(status)) {
      for (uint16_t i = 0; i < source_argument_count; ++i) {
        binding_types[i] = loom_type_buffer();
      }
    }
  }

  uint16_t predicate_count = 0;
  const loom_predicate_t* predicates =
      loom_func_like_predicates(plan->function, &predicate_count);
  const loom_symbol_ref_t target = loom_func_like_target(plan->function);
  loom_pipeline_def_build_flags_t build_flags =
      LOOM_PIPELINE_DEF_BUILD_FLAG_HAS_SCOPE |
      LOOM_PIPELINE_DEF_BUILD_FLAG_HAS_VISIBILITY;
  const bool retained = pass->function_version != NULL &&
                        iree_any_bit_set(pass->function_version->flags,
                                         LOOM_FUNCTION_VERSION_FLAG_RETAIN);
  if (retained) {
    build_flags |= LOOM_PIPELINE_DEF_BUILD_FLAG_HAS_RETAIN;
  }
  if (loom_symbol_ref_is_valid(target)) {
    build_flags |= LOOM_PIPELINE_DEF_BUILD_FLAG_HAS_TARGET;
  }
  const loom_parameterized_attr_array_t requirements =
      loom_func_like_requires(plan->function);
  if (loom_func_like_has_requires(plan->function)) {
    build_flags |= LOOM_PIPELINE_DEF_BUILD_FLAG_HAS_REQUIRES;
  }
  if (predicate_count != 0) {
    build_flags |= LOOM_PIPELINE_DEF_BUILD_FLAG_HAS_PREDICATES;
  }
  loom_op_t* pipeline_op = NULL;
  if (iree_status_is_ok(status)) {
    status = loom_pipeline_def_build(
        ir, build_flags, LOOM_PIPELINE_SCOPE_KERNEL,
        LOOM_PIPELINE_VISIBILITY_PUBLIC,
        retained ? LOOM_PIPELINE_RETAIN_RETAIN : 0, target, callee, NULL, 0,
        binding_types, source_argument_count, requirements, predicates,
        predicate_count, builder.location, &pipeline_op);
  }
  loom_func_like_t pipeline = {0};
  const loom_value_id_t* target_arguments = NULL;
  if (iree_status_is_ok(status)) {
    pipeline = loom_func_like_cast(module, pipeline_op);
    target_arguments = loom_func_like_arg_ids(pipeline, &source_argument_count);
  }
  if (iree_status_is_ok(status)) {
    status = loom_xdna_kernel_remap_predicates(module, source_arguments,
                                               target_arguments,
                                               source_argument_count, pipeline);
  }

  if (iree_status_is_ok(status)) {
    iree_host_size_t comment_count = 0;
    const iree_string_view_t* comments =
        loom_module_op_comments(module, plan->function.op, &comment_count);
    if (comment_count != 0) {
      status = loom_module_attach_op_comments(module, pipeline_op, comments,
                                              comment_count);
    }
  }

  loom_builder_ip_t module_ip = {0};
  bool entered_pipeline = false;
  if (iree_status_is_ok(status)) {
    module_ip = loom_builder_enter_region(ir, pipeline_op,
                                          loom_pipeline_def_body(pipeline_op));
    entered_pipeline = true;
    status = loom_xdna_kernel_make_opaque_type(
        ir, IREE_SV("kernel.async.token"), &builder.async_token_type);
  }
  if (iree_status_is_ok(status)) {
    status = loom_xdna_kernel_make_opaque_type(
        ir, IREE_SV("kernel.async.group"), &builder.async_group_type);
  }
  if (iree_status_is_ok(status)) {
    status = loom_xdna_kernel_build_storage(
        &builder, loom_region_entry_block(loom_pipeline_def_body(pipeline_op)));
  }
  if (iree_status_is_ok(status)) {
    if (plan->mode == LOOM_XDNA_KERNEL_REALIZATION_SNAPSHOT) {
      status = loom_xdna_kernel_build_dma_strand(&builder);
      if (iree_status_is_ok(status)) {
        status = loom_xdna_kernel_build_compute_strand(&builder);
      }
    } else {
      status = loom_xdna_kernel_build_coherent_strand(&builder);
    }
  }
  if (iree_status_is_ok(status)) {
    loom_op_t* finish_op = NULL;
    status = loom_pipeline_finish_build(ir, builder.location, &finish_op);
  }
  if (entered_pipeline) {
    loom_builder_restore(ir, module_ip);
  }
  if (iree_status_is_ok(status)) {
    status = loom_rewriter_erase(&builder.rewriter, plan->function.op);
  }
  if (iree_status_is_ok(status)) {
    loom_module_link_symbol_defining_op(module, pipeline_op,
                                        loom_op_vtable(module, pipeline_op));
    loom_function_version_update(pass->function_version, pipeline);
    loom_pass_mark_changed(pass);
  }
  loom_rewriter_deinitialize(&builder.rewriter);
  return status;
}

iree_status_t loom_xdna_kernel_realize(const loom_xdna_array_family_t* family,
                                       loom_pass_t* pass, loom_module_t* module,
                                       loom_func_like_t function) {
  loom_xdna_kernel_realization_plan_t plan;
  IREE_RETURN_IF_ERROR(
      loom_xdna_kernel_plan(family, pass, module, function, &plan));
  if (!plan.admitted) {
    return iree_ok_status();
  }
  return loom_xdna_kernel_apply(pass, module, &plan);
}
