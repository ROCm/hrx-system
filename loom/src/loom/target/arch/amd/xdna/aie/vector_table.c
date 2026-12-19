// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie/vector_table.h"

#include "loom/ir/module.h"
#include "loom/ops/vector/ops.h"
#include "loom/transforms/vector/packet_legalization.h"
#include "loom/transforms/vector/packet_plan.h"
#include "loom/transforms/vector/shape_legalization.h"
#include "loom/transforms/vector/to_scalar.h"
#include "loom/util/fact_table.h"

iree_status_t loom_aie_legalize_transpose_shuffle(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT};
  const loom_attribute_t lanes = loom_vector_shuffle_source_lanes(op);
  // Output lane 1 selects the start of source row 1. Its source index
  // fixes both dimensions of a dense rectangular transpose.
  if (lanes.count < 4 || lanes.count > 128 ||
      !iree_is_power_of_two_uint64(lanes.count) || lanes.i64_array[0] != 0) {
    return iree_ok_status();
  }
  const int64_t columns = lanes.i64_array[1];
  if (columns < 2 || !iree_is_power_of_two_uint64(columns)) {
    return iree_ok_status();
  }
  const loom_value_id_t source = loom_vector_shuffle_source(op);
  const loom_type_t flat_type = loom_module_value_type(context->module, source);
  if (!loom_target_legalization_has_source_vector_carrier(context, flat_type,
                                                          source)) {
    return iree_ok_status();
  }
  const int64_t rows = lanes.count / columns;
  for (int64_t column = 0; column < columns; ++column) {
    for (int64_t row = 0; row < rows; ++row) {
      if (lanes.i64_array[column * rows + row] != row * columns + column) {
        return iree_ok_status();
      }
    }
  }
  const loom_type_t matrix_type = loom_type_shaped_2d(
      LOOM_TYPE_VECTOR, loom_type_element_type(flat_type),
      loom_dim_pack_static(rows), loom_dim_pack_static(columns), 0);
  const loom_type_t transposed_type =
      loom_type_shaped_2d(LOOM_TYPE_VECTOR, loom_type_element_type(flat_type),
                          matrix_type.dims[1], matrix_type.dims[0], 0);
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  loom_op_t* matrix_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(&rewriter->builder, source,
                                                 flat_type, matrix_type,
                                                 op->location, &matrix_op));
  const int64_t permutation[] = {1, 0};
  loom_op_t* transpose_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_transpose_build(
      &rewriter->builder, permutation, IREE_ARRAYSIZE(permutation),
      loom_vector_bitcast_result(matrix_op), transposed_type, op->location,
      &transpose_op));
  loom_op_t* flat_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(
      &rewriter->builder, loom_vector_transpose_result(transpose_op),
      transposed_type, flat_type, op->location, &flat_op));
  const loom_value_id_t replacement = loom_vector_bitcast_result(flat_op);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  return iree_ok_status();
}

enum {
  LOOM_AIE_TABLE_LOOKUP_MAX_LEVEL_COUNT = 7,
  LOOM_AIE_TABLE_LOOKUP_BYTE_LANES = 64,
  LOOM_AIE_TABLE_LOOKUP_MAX_TABLE_REGISTERS = 2,
  LOOM_AIE_TABLE_LOOKUP_MAX_PART_COUNT = 2,
};

typedef struct loom_aie_table_lookup_tree_t {
  // Builder positioned immediately before the source lookup.
  loom_builder_t* builder;
  // Source location retained by the complete selection tree.
  loom_location_id_t location;
  // One payload register, or two registers of zero-extended predicates.
  loom_value_id_t tables[LOOM_AIE_TABLE_LOOKUP_MAX_TABLE_REGISTERS];
  // Number of defined entries in the original table.
  uint32_t table_count;
  // Number of X-sized parts in one native result packet.
  uint32_t part_count;
  // Index lanes steering one part of the result.
  loom_type_t index_type;
  // Payload lanes that fit in one X register.
  loom_type_t result_type;
  // Packed masks for each index bit and result part.
  loom_value_id_t selectors[LOOM_AIE_TABLE_LOOKUP_MAX_LEVEL_COUNT]
                           [LOOM_AIE_TABLE_LOOKUP_MAX_PART_COUNT];
} loom_aie_table_lookup_tree_t;

static loom_type_t loom_aie_table_vector_type(loom_type_t type,
                                              loom_scalar_type_t element) {
  type.header = loom_type_make_header(
      LOOM_TYPE_VECTOR, element, loom_type_rank(type), loom_type_flags(type));
  return type;
}

static iree_status_t loom_aie_table_lookup_prepare_table(
    loom_aie_table_lookup_tree_t* tree, loom_value_id_t table,
    loom_type_t table_type) {
  if (loom_type_element_type(table_type) != LOOM_SCALAR_TYPE_I1) {
    tree->tables[0] = table;
    return iree_ok_status();
  }
  const uint32_t packet_lane_count = LOOM_AIE_TABLE_LOOKUP_BYTE_LANES;
  const uint32_t packet_count =
      (tree->table_count - 1u) / packet_lane_count + 1u;
  for (uint32_t packet_index = 0; packet_index < packet_count; ++packet_index) {
    const uint32_t lane_offset = packet_index * packet_lane_count;
    const uint32_t lane_count =
        iree_min(tree->table_count - lane_offset, packet_lane_count);
    loom_type_t predicate_packet_type = table_type;
    predicate_packet_type.dims[0] = loom_dim_pack_static(lane_count);
    loom_value_id_t predicate_packet = table;
    if (lane_offset != 0 || lane_count != tree->table_count) {
      const int64_t static_offset = lane_offset;
      loom_op_t* slice_op = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_slice_build(
          tree->builder, table, /*offsets=*/NULL, /*offsets_count=*/0,
          &static_offset, /*static_offsets_count=*/1, predicate_packet_type,
          tree->location, &slice_op));
      predicate_packet = loom_vector_slice_result(slice_op);
    }
    const loom_type_t byte_packet_type =
        loom_aie_table_vector_type(predicate_packet_type, LOOM_SCALAR_TYPE_I8);
    loom_op_t* extend_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_extui_build(
        tree->builder, predicate_packet, predicate_packet_type,
        byte_packet_type, tree->location, &extend_op));
    tree->tables[packet_index] = loom_vector_extui_result(extend_op);
  }
  return iree_ok_status();
}

static iree_status_t loom_aie_table_lookup_build_leaf(
    const loom_aie_table_lookup_tree_t* tree, uint32_t table_index,
    loom_value_id_t out_values[LOOM_AIE_TABLE_LOOKUP_MAX_PART_COUNT]) {
  // Numeric tables fit in one X. Only byte-expanded predicates can
  // reach another register.
  const uint32_t lanes = LOOM_AIE_TABLE_LOOKUP_BYTE_LANES;
  const loom_value_id_t table = tree->tables[table_index / lanes];
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_vector_splati_build(tree->builder, table_index % lanes,
                               tree->index_type, tree->location, &op));
  IREE_RETURN_IF_ERROR(loom_vector_table_lookup_build(
      tree->builder, table, loom_vector_splati_result(op), tree->result_type,
      tree->location, &op));
  out_values[0] = loom_vector_table_lookup_result(op);
  out_values[1] = out_values[0];
  return iree_ok_status();
}

static iree_status_t loom_aie_table_lookup_build_subtree(
    const loom_aie_table_lookup_tree_t* tree, uint32_t first, uint32_t span,
    uint32_t level,
    loom_value_id_t out_values[LOOM_AIE_TABLE_LOOKUP_MAX_PART_COUNT]) {
  if (span == 1) {
    return loom_aie_table_lookup_build_leaf(tree, first, out_values);
  }

  IREE_RETURN_IF_ERROR(loom_aie_table_lookup_build_subtree(
      tree, first, span / 2, level - 1, out_values));
  if (first + span / 2 >= tree->table_count) {
    // Out-of-range indices have no defined table lane. A partial final subtree
    // needs only its defined leaves, without padding the source table.
    return iree_ok_status();
  }
  loom_value_id_t high[LOOM_AIE_TABLE_LOOKUP_MAX_PART_COUNT];
  IREE_RETURN_IF_ERROR(loom_aie_table_lookup_build_subtree(
      tree, first + span / 2, span / 2, level - 1, high));
  for (uint32_t i = 0; i < tree->part_count; ++i) {
    loom_op_t* op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_select_build(
        tree->builder, tree->selectors[level - 1][i], high[i], out_values[i],
        tree->result_type, tree->location, &op));
    out_values[i] = loom_vector_select_result(op);
  }
  return iree_ok_status();
}

static iree_status_t loom_aie_table_lookup_build_selectors(
    loom_aie_table_lookup_tree_t* tree, loom_value_id_t indices,
    uint32_t lane_count, uint32_t levels) {
  loom_value_id_t parts[LOOM_AIE_TABLE_LOOKUP_MAX_PART_COUNT] = {indices};
  loom_op_t* op = NULL;
  if (tree->part_count == 2) {
    for (uint32_t i = 0; i < tree->part_count; ++i) {
      const int64_t offset = i ? lane_count / 2 : 0;
      IREE_RETURN_IF_ERROR(loom_vector_slice_build(
          tree->builder, indices, /*offsets=*/NULL, 0, &offset, 1,
          tree->index_type, tree->location, &op));
      parts[i] = loom_vector_slice_result(op);
    }
  }
  const loom_type_t predicate_type =
      loom_aie_table_vector_type(tree->index_type, LOOM_SCALAR_TYPE_I1);
  IREE_RETURN_IF_ERROR(loom_vector_splati_build(
      tree->builder, 0, tree->index_type, tree->location, &op));
  const loom_value_id_t zero = loom_vector_splati_result(op);
  for (uint32_t level = 0; level < levels; ++level) {
    IREE_RETURN_IF_ERROR(
        loom_vector_splati_build(tree->builder, INT64_C(1) << level,
                                 tree->index_type, tree->location, &op));
    const loom_value_id_t mask = loom_vector_splati_result(op);
    for (uint32_t i = 0; i < tree->part_count; ++i) {
      IREE_RETURN_IF_ERROR(loom_vector_andi_build(tree->builder, parts[i], mask,
                                                  tree->index_type,
                                                  tree->location, &op));
      IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
          tree->builder, LOOM_VECTOR_CMPI_PREDICATE_ULT, zero,
          loom_vector_andi_result(op), tree->index_type, predicate_type,
          tree->location, &op));
      tree->selectors[level][i] = loom_vector_cmpi_result(op);
    }
  }
  return iree_ok_status();
}

// VEXTBCST indexes one X register. Predicate tables use up to two X
// registers of zero-extended bytes.
static uint32_t loom_aie_table_capacity(uint32_t width) {
  if (width == 1) {
    return LOOM_AIE_TABLE_LOOKUP_BYTE_LANES *
           LOOM_AIE_TABLE_LOOKUP_MAX_TABLE_REGISTERS;
  }
  return width == 8 || width == 16 || width == 32 || width == 64 ? 512 / width
                                                                 : 0;
}

static iree_status_t loom_aie_table_lookup_rewrite(
    loom_target_legalization_context_t* context, loom_op_t* op,
    bool* out_rewritten) {
  *out_rewritten = false;
  const loom_target_vector_packet_policy_t* policy =
      context->vector_packet_policy;
  const loom_value_id_t table = loom_vector_table_lookup_table(op);
  const loom_value_id_t indices = loom_vector_table_lookup_indices(op);
  const loom_value_id_t result = loom_vector_table_lookup_result(op);
  const loom_type_t table_type = loom_module_value_type(context->module, table);
  const loom_type_t index_type =
      loom_module_value_type(context->module, indices);
  const loom_type_t result_type =
      loom_module_value_type(context->module, result);
  const uint32_t entry_width = loom_vector_packet_element_bit_count(
      policy, loom_type_element_type(table_type));
  const uint32_t index_bit_count = loom_vector_packet_element_bit_count(
      policy, loom_type_element_type(index_type));
  uint64_t table_count = 0;
  uint64_t result_count = 0;
  if (!loom_type_static_element_count(table_type, &table_count) ||
      !loom_type_static_element_count(result_type, &result_count) ||
      !table_count || !result_count ||
      table_count > loom_aie_table_capacity(entry_width) ||
      !loom_aie_table_capacity(index_bit_count)) {
    return iree_ok_status();
  }
  const bool paired =
      result_count > 512 / iree_max(entry_width, index_bit_count);
  if (paired) {
    if (loom_type_rank(result_type) != 1 ||
        !loom_target_legalization_has_source_vector_carrier(
            context, result_type, result)) {
      return iree_ok_status();
    }
    // Respect the target packet shape before splitting a native Y packet.
    loom_vector_packet_shape_t shape;
    if (loom_vector_packet_table_lookup_shape(policy, index_type, result_type,
                                              &shape)) {
      return loom_vector_packet_legalize_table_lookup(context, op, policy,
                                                      shape, out_rewritten);
    }
  }
  const loom_value_facts_t index_facts =
      loom_value_fact_table_lookup(context->fact_table, indices);
  loom_value_fact_uniform_element_t uniform = {0};
  int64_t uniform_index = 0;
  const bool has_uniform_index =
      loom_value_facts_query_uniform_element(&context->fact_table->context,
                                             index_facts, &uniform) &&
      loom_value_facts_as_exact_i64(uniform.element, &uniform_index);
  if (has_uniform_index && !paired &&
      loom_type_element_type(table_type) != LOOM_SCALAR_TYPE_I1) {
    // One exact value shared by every lane maps directly to one native indexed
    // broadcast. A non-exact uniform element is only a common lane envelope
    // and does not prove equal runtime indices.
    return iree_ok_status();
  }
  if (has_uniform_index &&
      (uniform_index < 0 || (uint64_t)uniform_index >= table_count)) {
    return iree_ok_status();
  }
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_value_id_t selection_indices = indices;
  loom_type_t selection_index_type = index_type;
  const loom_scalar_type_t index_element_type =
      loom_type_element_type(index_type);
  if (!has_uniform_index && index_element_type == LOOM_SCALAR_TYPE_INDEX) {
    // Defined table indices fit the at-most-128-lane table extent. Make the
    // native word carrier explicit before constructing bit tests.
    selection_index_type =
        loom_aie_table_vector_type(index_type, LOOM_SCALAR_TYPE_I32);
    loom_op_t* cast_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_index_cast_build(
        &rewriter->builder, indices, index_type, selection_index_type,
        op->location, &cast_op));
    selection_indices = loom_vector_index_cast_result(cast_op);
  } else if (!has_uniform_index && index_bit_count == 64) {
    // Every defined lookup index is below the at-most-128-lane table extent.
    // Narrowing to the native word comparison width therefore preserves all
    // defined executions and avoids expanding each selector into a double-word
    // comparison.
    selection_index_type =
        loom_aie_table_vector_type(index_type, LOOM_SCALAR_TYPE_I32);
    loom_op_t* narrow_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_trunci_build(
        &rewriter->builder, indices, index_type, selection_index_type,
        op->location, &narrow_op));
    selection_indices = loom_vector_trunci_result(narrow_op);
  }
  loom_aie_table_lookup_tree_t tree = {
      .builder = &rewriter->builder,
      .location = op->location,
      .table_count = (uint32_t)table_count,
      .part_count = paired ? 2 : 1,
  };
  const loom_type_t payload_type =
      entry_width == 1
          ? loom_aie_table_vector_type(result_type, LOOM_SCALAR_TYPE_I8)
          : result_type;
  IREE_RETURN_IF_ERROR(
      loom_aie_table_lookup_prepare_table(&tree, table, table_type));
  uint32_t levels = 0;
  uint32_t span = 1;
  while (!has_uniform_index && span < table_count) {
    span *= 2;
    ++levels;
  }
  // Keep both parts the same shape so each leaf is one shared SSA value.
  // An odd-length result repeats the middle index and discards it at the join.
  const uint32_t lanes_per_part = ((uint32_t)result_count + 1u) / 2u;
  tree.index_type =
      paired ? loom_vector_packet_type(selection_index_type, lanes_per_part)
             : selection_index_type;
  tree.result_type = paired
                         ? loom_vector_packet_type(payload_type, lanes_per_part)
                         : payload_type;
  if (levels) {
    IREE_RETURN_IF_ERROR(loom_aie_table_lookup_build_selectors(
        &tree, selection_indices, (uint32_t)result_count, levels));
  }
  // Consume each broadcast in both X halves before visiting the next pair
  // of leaves. Completing one tree first keeps all broadcasts live for the
  // second half, which can exceed the register file even for a small table.
  loom_value_id_t values[LOOM_AIE_TABLE_LOOKUP_MAX_PART_COUNT];
  IREE_RETURN_IF_ERROR(loom_aie_table_lookup_build_subtree(
      &tree, has_uniform_index ? (uint32_t)uniform_index : 0, span, levels,
      values));
  if (loom_type_element_type(table_type) == LOOM_SCALAR_TYPE_I1) {
    const loom_type_t bytes = tree.result_type;
    const loom_type_t predicates =
        loom_aie_table_vector_type(bytes, LOOM_SCALAR_TYPE_I1);
    loom_op_t* value_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_splati_build(tree.builder, 0, bytes,
                                                  op->location, &value_op));
    const loom_value_id_t zero = loom_vector_splati_result(value_op);
    for (uint32_t i = 0; i < tree.part_count; ++i) {
      IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
          tree.builder, LOOM_VECTOR_CMPI_PREDICATE_ULT, zero, values[i], bytes,
          predicates, op->location, &value_op));
      values[i] = loom_vector_cmpi_result(value_op);
    }
  }
  loom_value_id_t replacement = values[0];
  if (paired) {
    if (result_count & 1u) {
      const int64_t offset = 1;
      loom_op_t* slice = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_slice_build(
          tree.builder, values[1], NULL, 0, &offset, 1,
          loom_vector_packet_type(result_type, lanes_per_part - 1u),
          tree.location, &slice));
      values[1] = loom_vector_slice_result(slice);
    }
    loom_op_t* concat = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_concat_build(
        tree.builder, /*axis=*/0, values, tree.part_count, result_type,
        tree.location, &concat));
    replacement = loom_vector_concat_result(concat);
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  *out_rewritten = true;
  return iree_ok_status();
}

iree_status_t loom_aie_legalize_vector_table_lookup(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  bool rewritten = false;
  IREE_RETURN_IF_ERROR(loom_aie_table_lookup_rewrite(context, op, &rewritten));
  if (!rewritten) {
    IREE_RETURN_IF_ERROR(
        loom_vector_static_shape_rewrite_op(context, op, &rewritten));
  }
  if (!rewritten &&
      loom_target_legalization_op_has_source_vector_carriers(context, op)) {
    if (context->mode == LOOM_TARGET_LEGALIZATION_MODE_EAGER) {
      *out_result = (loom_target_legalizer_result_t){
          .action = LOOM_TARGET_LEGALIZER_ACTION_DEFER};
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_rewrite_op(
        context->pass, context->rewriter, op, &rewritten));
  }
  *out_result = (loom_target_legalizer_result_t){
      .action = rewritten ? LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN
                          : LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT};
  return iree_ok_status();
}
