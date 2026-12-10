// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/matrix_fragment_legalization.h"

#include <stdint.h>

#include "loom/analysis/contract_vector.h"
#include "loom/analysis/matrix_fragment_layout.h"
#include "loom/ir/module.h"
#include "loom/ir/types.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/rewrite/rewriter.h"
#include "loom/transforms/vector/to_scalar.h"
#include "loom/util/fact_table.h"
#include "loom/util/walk.h"

static bool loom_vector_matrix_exact_u16(
    const loom_value_fact_table_t* fact_table, loom_value_id_t value,
    uint16_t* out_value) {
  int64_t exact_value = 0;
  if (value == LOOM_VALUE_ID_INVALID ||
      !loom_value_facts_as_exact_i64(
          loom_value_fact_table_lookup(fact_table, value), &exact_value) ||
      exact_value <= 0 || exact_value > UINT16_MAX) {
    return false;
  }
  *out_value = (uint16_t)exact_value;
  return true;
}

static bool loom_vector_matrix_physical_role(
    const loom_module_t* module, loom_value_id_t value,
    loom_matrix_fragment_distributed_role_t* out_role) {
  const loom_type_t type = loom_module_value_type(module, value);
  uint64_t payload_element_count = 0;
  const int32_t element_bit_count =
      loom_scalar_type_bitwidth(loom_type_element_type(type));
  if (!loom_type_is_vector(type) || loom_type_rank(type) != 1 ||
      !loom_type_static_element_count(type, &payload_element_count) ||
      payload_element_count == 0 || payload_element_count > UINT16_MAX ||
      element_bit_count <= 0 || element_bit_count > UINT16_MAX) {
    return false;
  }
  *out_role = (loom_matrix_fragment_distributed_role_t){
      .element_bit_count = (uint16_t)element_bit_count,
      .payload_element_count = (uint16_t)payload_element_count,
  };
  return true;
}

static bool loom_vector_matrix_contract_shape(
    const loom_contract_request_t* contract_request,
    loom_matrix_fragment_tile_shape_t* out_shape) {
  if (contract_request->shape.block_count <= 0 ||
      contract_request->shape.block_count > UINT16_MAX ||
      contract_request->shape.m <= 0 ||
      contract_request->shape.m > UINT16_MAX ||
      contract_request->shape.n <= 0 ||
      contract_request->shape.n > UINT16_MAX ||
      contract_request->shape.k <= 0 ||
      contract_request->shape.k > UINT16_MAX) {
    return false;
  }
  *out_shape = (loom_matrix_fragment_tile_shape_t){
      .block_count = (uint16_t)contract_request->shape.block_count,
      .result_row_count = (uint16_t)contract_request->shape.m,
      .result_column_count = (uint16_t)contract_request->shape.n,
      .reduction_count = (uint16_t)contract_request->shape.k,
  };
  return true;
}

static bool loom_vector_matrix_subgroup_size(
    const loom_target_legalization_context_t* context,
    uint16_t* out_subgroup_size) {
  const loom_target_bundle_t* bundle =
      loom_target_legalization_context_bundle(context);
  if (bundle == NULL || bundle->snapshot == NULL ||
      bundle->snapshot->subgroup_size == 0 ||
      bundle->snapshot->subgroup_size > UINT16_MAX) {
    return false;
  }
  *out_subgroup_size = (uint16_t)bundle->snapshot->subgroup_size;
  return true;
}

static bool loom_vector_matrix_contract_role(
    loom_vector_role_t role, loom_contract_operand_role_t* out_role) {
  switch (role) {
    case LOOM_VECTOR_ROLE_LHS:
      *out_role = LOOM_CONTRACT_OPERAND_ROLE_LHS;
      return true;
    case LOOM_VECTOR_ROLE_RHS:
      *out_role = LOOM_CONTRACT_OPERAND_ROLE_RHS;
      return true;
    case LOOM_VECTOR_ROLE_INIT:
      *out_role = LOOM_CONTRACT_OPERAND_ROLE_ACCUMULATOR;
      return true;
    case LOOM_VECTOR_ROLE_RESULT:
      *out_role = LOOM_CONTRACT_OPERAND_ROLE_RESULT;
      return true;
    case LOOM_VECTOR_ROLE_COUNT_:
    default:
      return false;
  }
}

iree_status_t loom_vector_matrix_distributed_mma_layout_allocate(
    const loom_target_legalization_context_t* context, const loom_op_t* op,
    const loom_matrix_fragment_layout_t** out_layout) {
  *out_layout = NULL;
  uint16_t subgroup_size = 0;
  if (!loom_vector_mma_isa(op) ||
      !loom_vector_matrix_subgroup_size(context, &subgroup_size)) {
    return iree_ok_status();
  }
  const loom_contract_vector_mma_options_t contract_options = {
      .k_group_size = 1,
      .fragment =
          {
              .atom_bits = LOOM_CONTRACT_FRAGMENT_SUBGROUP_LANE,
              .subgroup_size = subgroup_size,
          },
      .capability_class = LOOM_CONTRACT_CAPABILITY_CLASS_MATRIX,
      .policy = LOOM_LOWERING_POLICY_REFERENCE_ALLOWED,
  };
  loom_contract_request_t contract_request;
  loom_contract_diagnostic_t contract_diagnostic;
  if (!loom_contract_request_from_vector_mma_op(
          context->module, context->fact_table, op, &contract_options,
          &contract_request, &contract_diagnostic)) {
    return iree_ok_status();
  }

  loom_matrix_fragment_distributed_request_t request = {
      .subgroup_size = subgroup_size,
  };
  if (!loom_vector_matrix_contract_shape(&contract_request,
                                         &request.tile_shape) ||
      !loom_vector_matrix_physical_role(
          context->module, loom_vector_mma_lhs(op), &request.lhs) ||
      !loom_vector_matrix_physical_role(
          context->module, loom_vector_mma_rhs(op), &request.rhs) ||
      !loom_vector_matrix_physical_role(
          context->module, loom_vector_mma_init(op), &request.accumulator) ||
      !loom_vector_matrix_physical_role(
          context->module, loom_vector_mma_result(op), &request.result)) {
    return iree_ok_status();
  }
  return loom_matrix_fragment_distributed_layout_allocate(context->arena,
                                                          &request, out_layout);
}

static iree_status_t loom_vector_matrix_distributed_load_layout_allocate(
    const loom_target_legalization_context_t* context, const loom_op_t* op,
    uint16_t subgroup_size, const loom_matrix_fragment_layout_t** out_layout) {
  *out_layout = NULL;
  uint16_t block_count = 1;
  uint16_t row_count = 0;
  uint16_t column_count = 0;
  loom_contract_operand_role_t role = LOOM_CONTRACT_OPERAND_ROLE_UNKNOWN;
  loom_matrix_fragment_distributed_role_t carrier = {0};
  if (!loom_vector_fragment_load_isa(op) ||
      (loom_vector_fragment_load_blocks_is_present(op) &&
       !loom_vector_matrix_exact_u16(context->fact_table,
                                     loom_vector_fragment_load_blocks(op),
                                     &block_count)) ||
      !loom_vector_matrix_exact_u16(context->fact_table,
                                    loom_vector_fragment_load_rows(op),
                                    &row_count) ||
      !loom_vector_matrix_exact_u16(context->fact_table,
                                    loom_vector_fragment_load_columns(op),
                                    &column_count) ||
      !loom_vector_matrix_contract_role(loom_vector_fragment_load_role(op),
                                        &role) ||
      !loom_vector_matrix_physical_role(
          context->module, loom_vector_fragment_load_result(op), &carrier)) {
    return iree_ok_status();
  }
  return loom_matrix_fragment_distributed_role_layout_allocate(
      context->arena, subgroup_size, role, block_count, row_count, column_count,
      carrier, out_layout);
}

static iree_status_t loom_vector_matrix_distributed_store_layout_allocate(
    const loom_target_legalization_context_t* context, const loom_op_t* op,
    uint16_t subgroup_size, const loom_matrix_fragment_layout_t** out_layout) {
  *out_layout = NULL;
  const bool is_full_store = loom_vector_fragment_store_isa(op);
  const loom_value_id_t value = is_full_store
                                    ? loom_vector_fragment_store_value(op)
                                    : loom_vector_fragment_store_clip_value(op);
  const loom_value_id_t blocks =
      is_full_store ? loom_vector_fragment_store_blocks(op)
                    : loom_vector_fragment_store_clip_blocks(op);
  const loom_value_id_t rows = is_full_store
                                   ? loom_vector_fragment_store_rows(op)
                                   : loom_vector_fragment_store_clip_rows(op);
  const loom_value_id_t columns =
      is_full_store ? loom_vector_fragment_store_columns(op)
                    : loom_vector_fragment_store_clip_columns(op);
  const bool has_blocks =
      is_full_store ? loom_vector_fragment_store_blocks_is_present(op)
                    : loom_vector_fragment_store_clip_blocks_is_present(op);
  uint16_t block_count = 1;
  uint16_t row_count = 0;
  uint16_t column_count = 0;
  loom_matrix_fragment_distributed_role_t result = {0};
  if ((has_blocks && !loom_vector_matrix_exact_u16(context->fact_table, blocks,
                                                   &block_count)) ||
      !loom_vector_matrix_exact_u16(context->fact_table, rows, &row_count) ||
      !loom_vector_matrix_exact_u16(context->fact_table, columns,
                                    &column_count) ||
      !loom_vector_matrix_physical_role(context->module, value, &result)) {
    return iree_ok_status();
  }
  return loom_matrix_fragment_distributed_result_layout_allocate(
      context->arena, subgroup_size, block_count, row_count, column_count,
      result, out_layout);
}

iree_status_t loom_vector_matrix_to_scalar_options_initialize(
    const loom_target_legalization_context_t* context, const loom_op_t* op,
    loom_vector_matrix_to_scalar_options_t* out_options) {
  *out_options = loom_vector_matrix_to_scalar_options_empty();
  if (!loom_kernel_def_isa(context->function.op)) {
    return iree_ok_status();
  }
  out_options->flags |= LOOM_VECTOR_TO_SCALAR_FLAG_ALLOW_SUBGROUP_COMMUNICATION;
  const loom_target_contract_query_result_t* query_result =
      context->contract_query_result;
  if (query_result != NULL &&
      query_result->selected_matrix_fragment_layout != NULL) {
    out_options->matrix_fragment_layout =
        query_result->selected_matrix_fragment_layout;
    return iree_ok_status();
  }
  uint16_t subgroup_size = 0;
  if (!loom_vector_matrix_subgroup_size(context, &subgroup_size)) {
    return iree_ok_status();
  }
  if (loom_vector_fragment_store_isa(op) ||
      loom_vector_fragment_store_clip_isa(op)) {
    if (loom_vector_fragment_op_storage_family(context->fact_table, op) !=
        LOOM_VECTOR_FRAGMENT_STORAGE_FAMILY_DISTRIBUTED) {
      return iree_ok_status();
    }
    return loom_vector_matrix_distributed_store_layout_allocate(
        context, op, subgroup_size, &out_options->matrix_fragment_layout);
  }
  return iree_ok_status();
}

bool loom_vector_matrix_reference_requires_layout(
    const loom_target_legalization_context_t* context, const loom_op_t* op) {
  if (!loom_vector_mma_isa(op) || context->rewriter == NULL) {
    return false;
  }
  const loom_contract_rejection_bits_t rejection_bits =
      loom_vector_mma_to_scalar_reference_rejection_bits(
          context->pass, context->rewriter, (loom_op_t*)op,
          loom_vector_matrix_to_scalar_options_empty());
  return iree_any_bit_set(rejection_bits, LOOM_CONTRACT_REJECTION_FRAGMENT);
}

iree_status_t loom_vector_fragment_load_distributed_rewrite(
    loom_target_legalization_context_t* context, loom_op_t* op,
    bool* out_rewritten) {
  *out_rewritten = false;
  uint16_t subgroup_size = 0;
  if (!loom_vector_fragment_load_isa(op) ||
      !loom_vector_matrix_subgroup_size(context, &subgroup_size)) {
    return iree_ok_status();
  }
  loom_vector_matrix_to_scalar_options_t options =
      loom_vector_matrix_to_scalar_options_empty();
  options.flags |= LOOM_VECTOR_TO_SCALAR_FLAG_ALLOW_SUBGROUP_COMMUNICATION;
  IREE_RETURN_IF_ERROR(loom_vector_matrix_distributed_load_layout_allocate(
      context, op, subgroup_size, &options.matrix_fragment_layout));
  if (options.matrix_fragment_layout == NULL) {
    return iree_ok_status();
  }
  return loom_vector_fragment_load_to_distributed_rewrite_op(
      context->pass, context->rewriter, op, options, out_rewritten);
}

iree_status_t loom_vector_fragment_load_distributed_can_rewrite(
    const loom_target_legalization_context_t* context, const loom_op_t* op,
    bool* out_supported) {
  *out_supported = false;
  uint16_t subgroup_size = 0;
  if (!loom_vector_fragment_load_isa(op) ||
      !loom_vector_matrix_subgroup_size(context, &subgroup_size)) {
    return iree_ok_status();
  }
  loom_vector_matrix_to_scalar_options_t options =
      loom_vector_matrix_to_scalar_options_empty();
  options.flags |= LOOM_VECTOR_TO_SCALAR_FLAG_ALLOW_SUBGROUP_COMMUNICATION;
  IREE_RETURN_IF_ERROR(loom_vector_matrix_distributed_load_layout_allocate(
      context, op, subgroup_size, &options.matrix_fragment_layout));
  *out_supported = loom_vector_fragment_load_to_distributed_is_supported(
      context->rewriter, op, options);
  return iree_ok_status();
}

bool loom_vector_fragment_distributed_can_rewrite(
    const loom_target_legalization_context_t* context, const loom_op_t* op) {
  if (!loom_vector_fragment_isa(op) ||
      loom_vector_fragment_params(op).count != 0 ||
      loom_vector_fragment_predicates(op).kind != LOOM_ATTR_ABSENT) {
    return false;
  }

  uint16_t subgroup_size = 0;
  uint16_t block_count = 1;
  uint16_t row_count = 0;
  uint16_t column_count = 0;
  const bool has_blocks = loom_vector_fragment_blocks_is_present(op);
  if (!loom_vector_matrix_subgroup_size(context, &subgroup_size) ||
      (has_blocks && !loom_vector_matrix_exact_u16(
                         context->fact_table, loom_vector_fragment_blocks(op),
                         &block_count)) ||
      !loom_vector_matrix_exact_u16(
          context->fact_table, loom_vector_fragment_rows(op), &row_count) ||
      !loom_vector_matrix_exact_u16(context->fact_table,
                                    loom_vector_fragment_columns(op),
                                    &column_count)) {
    return false;
  }

  loom_contract_operand_role_t role = LOOM_CONTRACT_OPERAND_ROLE_UNKNOWN;
  loom_matrix_fragment_distributed_role_t carrier = {0};
  return loom_vector_matrix_contract_role(loom_vector_fragment_role(op),
                                          &role) &&
         loom_vector_matrix_physical_role(
             context->module, loom_vector_fragment_data(op), &carrier) &&
         loom_matrix_fragment_distributed_role_is_supported(
             subgroup_size, role, block_count, row_count, column_count,
             carrier);
}

iree_status_t loom_vector_fragment_distributed_rewrite(
    loom_target_legalization_context_t* context, loom_op_t* op,
    bool* out_rewritten) {
  *out_rewritten = false;
  if (!loom_vector_fragment_distributed_can_rewrite(context, op)) {
    return iree_ok_status();
  }

  const bool has_blocks = loom_vector_fragment_blocks_is_present(op);
  loom_builder_set_before(&context->rewriter->builder, op);
  loom_op_t* distributed_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_fragment_distributed_build(
      &context->rewriter->builder,
      has_blocks ? LOOM_VECTOR_FRAGMENT_DISTRIBUTED_BUILD_FLAG_HAS_BLOCKS : 0,
      loom_vector_fragment_role(op), loom_vector_fragment_data(op),
      loom_vector_fragment_blocks(op), loom_vector_fragment_rows(op),
      loom_vector_fragment_columns(op),
      loom_module_value_type(context->module, loom_vector_fragment_result(op)),
      op->location, &distributed_op));
  const loom_value_id_t replacement =
      loom_vector_fragment_distributed_result(distributed_op);
  IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_and_erase(
      context->rewriter, op, &replacement, 1));
  *out_rewritten = true;
  return iree_ok_status();
}

iree_status_t loom_vector_fragment_store_distributed_can_rewrite(
    const loom_target_legalization_context_t* context, const loom_op_t* op,
    bool* out_supported) {
  *out_supported = false;
  if (!loom_vector_fragment_store_isa(op) &&
      !loom_vector_fragment_store_clip_isa(op)) {
    return iree_ok_status();
  }
  uint16_t subgroup_size = 0;
  if (!loom_vector_matrix_subgroup_size(context, &subgroup_size)) {
    return iree_ok_status();
  }
  loom_vector_matrix_to_scalar_options_t options =
      loom_vector_matrix_to_scalar_options_empty();
  options.flags |= LOOM_VECTOR_TO_SCALAR_FLAG_ALLOW_SUBGROUP_COMMUNICATION;
  IREE_RETURN_IF_ERROR(loom_vector_matrix_distributed_store_layout_allocate(
      context, op, subgroup_size, &options.matrix_fragment_layout));
  *out_supported = loom_vector_fragment_store_planned_distributed_is_supported(
      context->pass, context->rewriter, (loom_op_t*)op, options);
  return iree_ok_status();
}

typedef struct loom_vector_fragment_neutral_materialization_t {
  loom_target_legalization_context_t* context;
  uint32_t rewritten_op_count;
} loom_vector_fragment_neutral_materialization_t;

static iree_status_t loom_vector_fragment_materialize_neutral_operands_walk(
    void* user_data, loom_op_t* op, const loom_walk_context_t* walk_context,
    loom_walk_result_t* out_result) {
  (void)walk_context;
  *out_result = LOOM_WALK_CONTINUE;
  loom_vector_fragment_neutral_materialization_t* state = user_data;
  loom_target_legalization_context_t* context = state->context;
  if (loom_vector_fragment_op_storage_family(context->fact_table, op) !=
      LOOM_VECTOR_FRAGMENT_STORAGE_FAMILY_DISTRIBUTED) {
    return iree_ok_status();
  }

  const loom_value_id_t* operands = loom_op_const_operands(op);
  bool rewritten = false;
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const loom_value_t* value = loom_module_value(context->module, operands[i]);
    if (loom_value_is_block_arg(value)) {
      continue;
    }
    loom_op_t* fragment_op = loom_value_def_op(value);
    if (fragment_op == NULL || !loom_vector_fragment_isa(fragment_op) ||
        loom_vector_fragment_params(fragment_op).count != 0 ||
        loom_vector_fragment_predicates(fragment_op).kind != LOOM_ATTR_ABSENT) {
      continue;
    }
    loom_vector_fragment_fact_t fragment;
    if (!loom_vector_fragment_fact_query_value_facts(
            &context->fact_table->context,
            loom_value_fact_table_lookup(context->fact_table, operands[i]),
            &fragment) ||
        !iree_any_bit_set(fragment.flags,
                          LOOM_VECTOR_FRAGMENT_FACT_FLAG_ALL_EQUAL_ELEMENTS) ||
        iree_any_bit_set(
            fragment.flags,
            LOOM_VECTOR_FRAGMENT_FACT_FLAG_HAS_DISTRIBUTED_STORAGE)) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_rewriter_set_operand(
        context->rewriter, op, i, loom_vector_fragment_data(fragment_op)));
    rewritten = true;
  }
  if (rewritten) {
    ++state->rewritten_op_count;
  }
  return iree_ok_status();
}

iree_status_t loom_vector_fragment_distributed_materialize_neutral_operands(
    loom_target_legalization_context_t* context, loom_region_t* region,
    uint32_t* out_rewritten_op_count) {
  loom_vector_fragment_neutral_materialization_t state = {
      .context = context,
  };
  loom_walk_result_t walk_result = LOOM_WALK_CONTINUE;
  IREE_RETURN_IF_ERROR(loom_walk_region(
      context->module, region, LOOM_WALK_PRE_ORDER,
      (loom_walk_callback_t){
          .fn = loom_vector_fragment_materialize_neutral_operands_walk,
          .user_data = &state,
      },
      &walk_result));
  *out_rewritten_op_count = state.rewritten_op_count;
  return iree_ok_status();
}

iree_status_t loom_vector_fragment_distributed_elide_region(
    loom_module_t* module, loom_region_t* region,
    iree_arena_allocator_t* scratch_arena, bool* out_changed) {
  *out_changed = false;
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, scratch_arena);
  iree_status_t status = loom_rewriter_seed_region(&rewriter, region);
  loom_op_t* op = NULL;
  while (iree_status_is_ok(status) &&
         (op = loom_rewriter_pop(&rewriter)) != NULL) {
    if (!loom_vector_fragment_distributed_isa(op)) {
      continue;
    }
    const loom_value_id_t replacement =
        loom_vector_fragment_distributed_data(op);
    status = loom_rewriter_replace_all_uses_and_erase(&rewriter, op,
                                                      &replacement, 1);
    *out_changed = true;
  }
  loom_rewriter_deinitialize(&rewriter);
  return status;
}
