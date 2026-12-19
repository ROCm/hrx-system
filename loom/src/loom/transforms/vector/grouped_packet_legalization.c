// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/grouped_packet_legalization.h"

#include <string.h>

#include "iree/base/internal/arena.h"
#include "loom/ir/module.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/vector/transpose.h"
#include "loom/rewrite/rewriter.h"
#include "loom/transforms/vector/packet_plan.h"
#include "loom/transforms/vector/packet_transfer.h"
#include "loom/transforms/vector/target_legalization.h"
#include "loom/util/fact_vector_partition.h"

static loom_type_t loom_vector_grouped_packet_flat_type(loom_type_t type,
                                                        uint32_t lane_count) {
  return loom_type_shaped_1d(LOOM_TYPE_VECTOR, loom_type_element_type(type),
                             loom_dim_pack_static(lane_count),
                             loom_type_rank(type) == 1 ? type.encoding_id : 0);
}

// Leading batches can be folded into the interleaved axis. The trailing
// dimensions form an indivisible row, so both query and emission retain them
// and present the original axis number to the target.
typedef struct loom_vector_packet_rows_t {
  // Combined and half packet shapes, respectively.
  loom_type_t shapes[2];
  // Borrowed by shapes with more than two dimensions until module interning.
  uint64_t dimensions[2][LOOM_TYPE_MAX_RANK];
  // Dimension whose extent varies with the proposed packet size.
  uint8_t axis;
  // Contiguous lanes contributed by one side per row.
  uint32_t row_lane_count;
} loom_vector_packet_rows_t;

static uint64_t* loom_vector_packet_row_dims(loom_vector_packet_rows_t* rows,
                                             uint32_t i) {
  return loom_type_has_inline_dims(rows->shapes[i]) ? rows->shapes[i].dims
                                                    : rows->dimensions[i];
}

static void loom_vector_packet_rows_initialize(
    loom_type_t type, uint8_t axis, loom_vector_packet_rows_t* rows) {
  rows->axis = axis;
  rows->row_lane_count = 1;
  type.encoding_id = 0;
  type.encoding_flags = 0;
  for (uint32_t i = 0; i < 2; ++i) {
    rows->shapes[i] = type;
    if (!loom_type_has_inline_dims(type)) {
      rows->shapes[i].dims[0] = (uint64_t)(uintptr_t)rows->dimensions[i];
    }
  }
  for (uint8_t i = 0; i < loom_type_rank(type); ++i) {
    uint64_t dim = loom_dim_pack_static(1);
    if (i > axis) {
      dim = loom_type_dim(type, i);
      rows->row_lane_count *= loom_dim_static_size(dim);
    }
    loom_vector_packet_row_dims(rows, 0)[i] = dim;
    loom_vector_packet_row_dims(rows, 1)[i] = dim;
  }
}

static void loom_vector_packet_rows_resize(loom_vector_packet_rows_t* rows,
                                           uint32_t lane_count) {
  const uint32_t count = lane_count / rows->row_lane_count;
  loom_vector_packet_row_dims(rows, 0)[rows->axis] =
      loom_dim_pack_static(count);
  loom_vector_packet_row_dims(rows, 1)[rows->axis] =
      loom_dim_pack_static(count / 2);
}

static iree_status_t loom_vector_grouped_reshape(
    loom_target_legalization_context_t* context, loom_location_id_t location,
    loom_type_t type, loom_value_id_t* value) {
  loom_op_t* bitcast = NULL;
  IREE_RETURN_IF_ERROR(
      loom_vector_bitcast_build(&context->rewriter->builder, *value,
                                loom_module_value_type(context->module, *value),
                                type, location, &bitcast));
  *value = loom_vector_bitcast_result(bitcast);
  return iree_ok_status();
}

static iree_status_t loom_vector_grouped_slice(
    loom_builder_t* builder, loom_location_id_t location, loom_value_id_t value,
    loom_type_t type, int64_t offset, uint32_t count, loom_value_id_t* out) {
  if (count == loom_type_dim_static_size_at(type, 0)) {
    *out = value;
    return iree_ok_status();
  }
  loom_op_t* slice;
  IREE_RETURN_IF_ERROR(loom_vector_slice_build(
      builder, value, NULL, 0, &offset, 1,
      loom_vector_grouped_packet_flat_type(type, count), location, &slice));
  *out = loom_vector_slice_result(slice);
  return iree_ok_status();
}

// Rotate the address of a cell within a band. Interleaving the two halves
// moves the high bit to the low end. Joining the even and odd streams moves
// the low bit to the high end. Moving all row bits down or all column bits
// up exchanges [row, column] for [column, row].
static iree_status_t loom_vector_transpose_rotate_band(
    loom_builder_t* builder, loom_location_id_t location, loom_type_t type,
    uint32_t cells, uint32_t stages, bool zip, loom_value_id_t* value) {
  const uint32_t half_count = cells / 2;
  const loom_type_t half =
      loom_vector_grouped_packet_flat_type(type, half_count);
  for (uint32_t i = 0; i < stages; ++i) {
    loom_value_id_t parts[2];
    loom_op_t* joined = NULL;
    if (zip) {
      for (uint32_t j = 0; j < 2; ++j) {
        IREE_RETURN_IF_ERROR(
            loom_vector_grouped_slice(builder, location, *value, type,
                                      j * half_count, half_count, &parts[j]));
      }
      IREE_RETURN_IF_ERROR(loom_vector_interleave_build(
          builder, 0, parts[0], parts[1], type, location, &joined));
      *value = loom_vector_interleave_result(joined);
    } else {
      loom_op_t* split = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_deinterleave_build(
          builder, 0, *value, half, half, location, &split));
      parts[0] = loom_vector_deinterleave_even(split);
      parts[1] = loom_vector_deinterleave_odd(split);
      IREE_RETURN_IF_ERROR(loom_vector_concat_build(builder, 0, parts, 2, type,
                                                    location, &joined));
      *value = loom_vector_concat_result(joined);
    }
  }
  return iree_ok_status();
}

// A register can contain several complete matrices and a shorter final
// register can reuse the corresponding prefix of the same shuffle.
static iree_status_t loom_vector_transpose_within_packets(
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_value_id_t source, loom_type_t flat_type, uint32_t packet_lanes,
    uint32_t part_count, loom_value_id_t* parts) {
  const loom_type_t input_type =
      loom_module_value_type(context->module, loom_vector_transpose_source(op));
  const loom_type_t result_type =
      loom_module_value_type(context->module, loom_vector_transpose_result(op));
  const int64_t* permutation = loom_vector_transpose_permutation(op).i64_array;
  int64_t* indices = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->arena, packet_lanes, sizeof(*indices), (void**)&indices));
  for (uint32_t i = 0; i < packet_lanes; ++i) {
    indices[i] = (int64_t)loom_vector_transpose_source_lane(
        input_type, result_type, permutation, i);
  }
  loom_builder_t* builder = &context->rewriter->builder;
  const uint32_t lane_count =
      (uint32_t)loom_type_dim_static_size_at(flat_type, 0);
  for (uint32_t i = 0; i < part_count; ++i) {
    const uint32_t first = i * packet_lanes;
    const uint32_t count = iree_min(packet_lanes, lane_count - first);
    loom_value_id_t chunk = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_vector_grouped_slice(
        builder, op->location, source, flat_type, first, count, &chunk));
    loom_op_t* shuffle = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_shuffle_build(
        builder, indices, count, chunk,
        loom_vector_grouped_packet_flat_type(flat_type, count), op->location,
        &shuffle));
    parts[i] = loom_vector_shuffle_result(shuffle);
  }
  return iree_ok_status();
}

// Transpose consecutive bands of rows, then place each output column's
// pieces side by side. A one-row band exchanges whole cells by slice order
// alone. All slices read the original SSA value.
static iree_status_t loom_vector_transpose_across_packets(
    loom_builder_t* builder, loom_location_id_t location,
    loom_value_id_t source, loom_type_t flat_type,
    const loom_vector_transpose_matrix_t* matrix, uint32_t band_rows,
    uint32_t cell_lanes, loom_value_id_t* parts) {
  const uint32_t bands = (uint32_t)matrix->row_count / band_rows;
  const uint32_t columns = (uint32_t)matrix->column_count;
  const uint32_t stages =
      iree_math_count_trailing_zeros_u64(iree_min(band_rows, columns));
  const uint32_t column_lanes = band_rows * cell_lanes;
  const uint32_t band_lanes = column_lanes * columns;
  const loom_type_t band_type =
      loom_vector_grouped_packet_flat_type(flat_type, band_lanes);
  for (uint32_t batch = 0; batch < matrix->batch_count; ++batch) {
    for (uint32_t i = 0; i < bands; ++i) {
      loom_value_id_t band = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_vector_grouped_slice(
          builder, location, source, flat_type,
          (batch * bands + i) * band_lanes, band_lanes, &band));
      IREE_RETURN_IF_ERROR(loom_vector_transpose_rotate_band(
          builder, location, band_type, band_lanes, stages,
          band_rows <= columns, &band));
      if (bands == 1) {
        parts[batch] = band;
      } else {
        for (uint32_t column = 0; column < columns; ++column) {
          const uint32_t position = (batch * columns + column) * bands + i;
          IREE_RETURN_IF_ERROR(loom_vector_grouped_slice(
              builder, location, band, band_type, column * column_lanes,
              column_lanes, &parts[position]));
        }
      }
    }
  }
  return iree_ok_status();
}

// Route a batched exchange of adjacent axes. The batch count can be
// arbitrary. Binary rows, columns, and cells tile the registers exactly.
static iree_status_t loom_vector_transpose_packets(
    loom_target_legalization_context_t* context, loom_op_t* op,
    bool* out_rewritten) {
  const loom_target_vector_packet_policy_t* policy =
      context->vector_packet_policy;
  loom_value_id_t source = loom_vector_transpose_source(op);
  const loom_type_t type = loom_module_value_type(context->module, source);
  const bool predicate = loom_type_element_type(type) == LOOM_SCALAR_TYPE_I1;
  const loom_scalar_type_t element =
      predicate ? LOOM_SCALAR_TYPE_I8 : loom_type_element_type(type);
  const int32_t bits = loom_scalar_type_bitwidth(element);
  uint32_t packet_lanes;
  uint64_t lane_count;
  if (!policy || bits < 8 ||
      !loom_vector_packet_maximum_chunk_lane_count(policy, type,
                                                   &packet_lanes) ||
      !loom_type_static_element_count(type, &lane_count) ||
      lane_count > packet_lanes * LOOM_VECTOR_PACKET_STATIC_OP_LIMIT ||
      !lane_count || (!predicate && lane_count <= packet_lanes)) {
    return iree_ok_status();
  }
  loom_vector_transpose_matrix_t matrix;
  if (!loom_vector_transpose_as_matrix(
          type, loom_vector_transpose_permutation(op).i64_array, &matrix) ||
      matrix.row_count == 1) {
    return iree_ok_status();
  }
  // If every lane already has an SSA value, one fixed permutation can
  // forward those values directly to the consumers.
  const loom_op_t* producer =
      loom_rewriter_value_defining_op(context->rewriter, source);
  if (producer && loom_vector_from_elements_isa(producer)) {
    return iree_ok_status();
  }
  const uint32_t rows = (uint32_t)matrix.row_count;
  const uint32_t columns = (uint32_t)matrix.column_count;
  const uint32_t cell_lanes = (uint32_t)matrix.cell_lane_count;
  const uint32_t tile_lanes = rows * columns * cell_lanes;
  if (!iree_is_power_of_two_uint64(tile_lanes)) {
    return iree_ok_status();
  }
  const bool within_packet = tile_lanes <= packet_lanes;
  const bool whole_cells = cell_lanes * bits > 64;
  const uint32_t packet_cells = packet_lanes / cell_lanes;
  // Keep the output from each column of a band in one register. Adjacent
  // minor lanes move as one integer up to 64 bits, or a whole slice above.
  const uint32_t band_rows = whole_cells ? 1u : iree_min(rows, packet_cells);
  uint32_t part_count = (uint32_t)matrix.batch_count;
  if (within_packet) {
    part_count = (uint32_t)iree_host_size_ceil_div((iree_host_size_t)lane_count,
                                                   packet_lanes);
  } else if (band_rows < rows) {
    part_count *= columns * (rows / band_rows);
  }
  // Bound the static output join and each grouped zip (two input slices
  // and an interleave per packet) before constructing any IR.
  if (part_count > LOOM_VECTOR_PACKET_STATIC_OP_LIMIT ||
      (!whole_cells && 3u * band_rows * columns >
                           LOOM_VECTOR_PACKET_STATIC_OP_LIMIT * packet_cells)) {
    return iree_ok_status();
  }
  const loom_type_t result =
      loom_module_value_type(context->module, loom_vector_transpose_result(op));
  const bool pack = !within_packet && !whole_cells && cell_lanes > 1;
  const loom_scalar_type_t payload =
      pack ? loom_vector_transfer_integer_type(cell_lanes * bits / 8) : element;
  const loom_type_t full = loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, payload,
      loom_dim_pack_static(pack ? lane_count / cell_lanes : lane_count), 0);
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_type_t mask_type;
  loom_type_t byte_type;
  if (predicate) {
    // Like a predicate join, a shuffle can use signed truth bytes in
    // ordinary SIMD registers without extracting individual mask bits.
    mask_type =
        loom_vector_grouped_packet_flat_type(type, (uint32_t)lane_count);
    byte_type = loom_type_shaped_1d(LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_I8,
                                    loom_dim_pack_static(lane_count), 0);
    IREE_RETURN_IF_ERROR(
        loom_vector_grouped_reshape(context, op->location, mask_type, &source));
    loom_op_t* extension = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_extsi_build(
        builder, source, mask_type, byte_type, op->location, &extension));
    source = loom_vector_extsi_result(extension);
  }
  if (!predicate || pack) {
    IREE_RETURN_IF_ERROR(
        loom_vector_grouped_reshape(context, op->location, full, &source));
  }
  loom_value_id_t parts[LOOM_VECTOR_PACKET_STATIC_OP_LIMIT];
  if (within_packet) {
    IREE_RETURN_IF_ERROR(loom_vector_transpose_within_packets(
        context, op, source, full, iree_min(packet_lanes, (uint32_t)lane_count),
        part_count, parts));
  } else {
    IREE_RETURN_IF_ERROR(loom_vector_transpose_across_packets(
        builder, op->location, source, full, &matrix, band_rows,
        pack ? 1u : cell_lanes, parts));
  }
  loom_value_id_t replacement = parts[0];
  if (part_count > 1) {
    loom_op_t* joined = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_concat_build(builder, 0, parts, part_count,
                                                  full, op->location, &joined));
    replacement = loom_vector_concat_result(joined);
  }
  if (predicate) {
    if (pack) {
      IREE_RETURN_IF_ERROR(loom_vector_grouped_reshape(
          context, op->location, byte_type, &replacement));
    }
    loom_op_t* truncation = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_trunci_build(
        builder, replacement, byte_type, mask_type, op->location, &truncation));
    replacement = loom_vector_trunci_result(truncation);
  }
  IREE_RETURN_IF_ERROR(
      loom_vector_grouped_reshape(context, op->location, result, &replacement));
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  *out_rewritten = true;
  return iree_ok_status();
}

iree_status_t loom_vector_legalize_packet_transpose(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  bool rewritten = false;
  IREE_RETURN_IF_ERROR(loom_vector_transpose_packets(context, op, &rewritten));
  if (!rewritten) {
    IREE_RETURN_IF_ERROR(loom_vector_transpose_to_shuffle_rewrite_op(
        context->rewriter, op, &rewritten));
  }
  *out_result = (loom_target_legalizer_result_t){
      .action = rewritten ? LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN
                          : LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };
  return iree_ok_status();
}

static iree_status_t loom_vector_grouped_packet_is_legal(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    uint32_t expanded_lane_count, uint32_t group_lane_count,
    uint32_t packet_expanded_lane_count, loom_vector_packet_rows_t* rows,
    bool* out_legal) {
  if (rows) {
    loom_vector_packet_rows_resize(rows, packet_expanded_lane_count);
  }
  const loom_target_contract_vector_companion_t group = {
      .source_lane_count = group_lane_count,
      .projected_lane_count =
          packet_expanded_lane_count / (expanded_lane_count / group_lane_count),
      .packet_shapes = rows ? rows->shapes : NULL,
  };
  const loom_target_contract_vector_lane_projection_t projection = {
      .source_lane_count = expanded_lane_count,
      .projected_lane_count = packet_expanded_lane_count,
      .companion = &group,
  };
  loom_target_contract_query_result_t query_result =
      loom_target_contract_query_result_empty();
  IREE_RETURN_IF_ERROR(
      loom_target_legalization_query_contract_with_vector_lane_projection(
          context, op, projection, &query_result));
  *out_legal = query_result.outcome == LOOM_TARGET_CONTRACT_QUERY_LEGAL;
  return iree_ok_status();
}

// Map (side, row, packet) onto (row, side, packet), or its inverse.
// All slices refer to the original SSA snapshots.
static iree_status_t loom_vector_grouped_route_rows(
    loom_target_legalization_context_t* context, loom_op_t* op,
    const loom_value_id_t* sources, uint32_t packet_lanes,
    uint32_t packets_per_row, uint32_t packets_per_side,
    loom_value_id_t* results) {
  const bool zip = loom_vector_interleave_isa(op);
  for (uint32_t side = 0; side < 2; ++side) {
    const loom_value_id_t source = sources[zip ? side : 0];
    const loom_type_t type = loom_module_value_type(context->module, source);
    for (uint32_t row = 0; row < packets_per_side; row += packets_per_row) {
      const uint32_t combined = 2 * row + side * packets_per_row;
      const uint32_t input = zip ? row : combined;
      const uint32_t result = zip ? combined : side * packets_per_side + row;
      for (uint32_t i = 0; i < packets_per_row; ++i) {
        IREE_RETURN_IF_ERROR(loom_vector_grouped_slice(
            &context->rewriter->builder, op->location, source, type,
            (input + i) * packet_lanes, packet_lanes, &results[result + i]));
      }
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_vector_grouped_packetize(
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_type_t expanded_type, loom_type_t group_type, int64_t axis,
    bool* out_rewritten) {
  *out_rewritten = false;
  const loom_target_vector_packet_policy_t* policy =
      context->vector_packet_policy;
  if (policy == NULL ||
      context->source_function_has_unsupported_vector_carrier) {
    return iree_ok_status();
  }
  const loom_value_id_t* operands = loom_op_const_operands(op);
  uint64_t expanded_lane_count = 0;
  uint64_t group_lane_count = 0;
  if (!loom_type_static_element_count(expanded_type, &expanded_lane_count) ||
      !loom_type_static_element_count(group_type, &group_lane_count) ||
      expanded_lane_count == 0 || expanded_lane_count > UINT32_MAX) {
    return iree_ok_status();
  }
  // A bitcast can expose or pack a group. Project both directions in
  // units of the smaller element so that the packet boundaries agree
  // with those of a contraction consuming the same payload.
  if (loom_vector_bitcast_isa(op)) {
    if (expanded_type.encoding_id != 0 || group_type.encoding_id != 0 ||
        expanded_lane_count == group_lane_count || group_lane_count == 0 ||
        group_lane_count > UINT32_MAX) {
      return iree_ok_status();
    }
    if (expanded_lane_count < group_lane_count) {
      const uint64_t source_lane_count = expanded_lane_count;
      expanded_lane_count = group_lane_count;
      group_lane_count = source_lane_count;
    }
    if (expanded_lane_count % group_lane_count != 0) {
      return iree_ok_status();
    }
    // A legal packet type alone cannot make a slice of an unsplit producer
    // available. Preserve the original bitcast until its input exposes a
    // captured partition that the window legalizer can project.
    const loom_value_fact_vector_partition_t partition =
        loom_value_fact_table_query_vector_partition(context->fact_table,
                                                     operands[0]);
    if (!partition.count && !partition.snapshot_count) {
      return iree_ok_status();
    }
  }
  const uint32_t group_size = expanded_lane_count / group_lane_count;
  const bool ranked =
      loom_type_rank(expanded_type) != 1 || loom_type_rank(group_type) != 1;
  loom_vector_packet_rows_t packet_rows;
  loom_vector_packet_rows_t* rows = NULL;
  if (ranked && axis >= 0) {
    rows = &packet_rows;
    loom_vector_packet_rows_initialize(expanded_type, (uint8_t)axis, rows);
  }
  const uint32_t packet_multiple =
      rows ? group_size * rows->row_lane_count : group_size;
  const bool flatten = ranked && !rows;
  const uint32_t io_count = op->operand_count + op->result_count;
  const uint32_t fixed_ops = op->result_count + (ranked ? io_count : 0);
  const uint32_t packet_ops = op->operand_count + 1u + (rows ? io_count : 0);
  const uint32_t operation_limit =
      policy->maximum_component_expansion_op_count != 0
          ? policy->maximum_component_expansion_op_count
          : 64u;
  // Each run consumes as many whole packets of one width as will fit.
  // Query the exact remainder first, including widths absent from the
  // policy (such as a single group). If it has no recipe, the next smaller
  // native widths can still cover it without scalarizing the prefix.
  uint32_t widths[LOOM_TARGET_VECTOR_PACKET_LANE_COUNT_LIMIT + 1];
  uint32_t width_count = 0;
  uint32_t packet_op_count = 0;
  uint32_t remaining = expanded_lane_count;
  // Only a rank change can make a full-width query legal here.
  for (int i = flatten ? -1 : 0;
       remaining && i < policy->native_lane_count_count; ++i) {
    const uint32_t candidate =
        i < 0 ? (uint32_t)expanded_lane_count : policy->native_lane_counts[i];
    if (candidate % packet_multiple != 0 ||
        (i >= 0 && candidate == remaining)) {
      continue;
    }
    // A non-divisor can tile the original vector differently. For example,
    // two triples can cover six lanes when a quad leaves an illegal pair.
    if (width_count && widths[width_count - 1] % candidate != 0) {
      width_count = 0;
      packet_op_count = 0;
      remaining = expanded_lane_count;
    }
    if (candidate > remaining) {
      continue;
    }
    const uint32_t packet_count = remaining / candidate;
    const uint32_t tail = remaining % candidate;
    if ((uint64_t)(packet_op_count + packet_count + (tail != 0)) * packet_ops +
            fixed_ops >
        operation_limit) {
      break;
    }
    bool legal = false;
    IREE_RETURN_IF_ERROR(loom_vector_grouped_packet_is_legal(
        context, op, expanded_lane_count, group_lane_count, candidate, rows,
        &legal));
    if (!legal) {
      continue;
    }
    widths[width_count++] = candidate;
    packet_op_count += packet_count;
    remaining = tail;
    if (tail != 0) {
      IREE_RETURN_IF_ERROR(loom_vector_grouped_packet_is_legal(
          context, op, expanded_lane_count, group_lane_count, tail, rows,
          &legal));
      if (legal) {
        widths[width_count++] = tail;
        ++packet_op_count;
        remaining = 0;
      }
    }
  }
  // A group with just one pair is a concatenation or two slices. Larger
  // rows can also be routed directly when native packets tile them exactly.
  uint32_t row_packet_lanes = 0;
  if (!remaining && rows && widths[0] == packet_multiple) {
    row_packet_lanes = rows->row_lane_count;
  } else if (remaining) {
    if (!rows ||
        !loom_vector_packet_maximum_chunk_lane_count(policy, expanded_type,
                                                     &row_packet_lanes) ||
        rows->row_lane_count % row_packet_lanes != 0 ||
        expanded_lane_count / row_packet_lanes + fixed_ops > operation_limit ||
        !loom_target_legalization_has_source_vector_carrier(
            context,
            loom_vector_grouped_packet_flat_type(expanded_type,
                                                 row_packet_lanes),
            LOOM_VALUE_ID_INVALID)) {
      return iree_ok_status();
    }
  }

  if (row_packet_lanes) {
    packet_op_count = 0;
  }
  const uint32_t packets_per_result =
      row_packet_lanes
          ? expanded_lane_count / (op->result_count * row_packet_lanes)
          : packet_op_count;
  const iree_host_size_t packet_result_count =
      (iree_host_size_t)packets_per_result * op->result_count;
  loom_value_id_t* packet_results = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->arena, packet_result_count, sizeof(*packet_results),
      (void**)&packet_results));
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  // These grouped operations have at most three inputs and two outputs.
  loom_value_id_t sources[3];
  uint32_t operand_divisors[3];
  uint32_t result_divisors[2];
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    sources[i] = operands[i];
    const loom_type_t source_type =
        loom_module_value_type(context->module, sources[i]);
    uint64_t source_lane_count = 0;
    (void)loom_type_static_element_count(source_type, &source_lane_count);
    operand_divisors[i] = expanded_lane_count / source_lane_count;
    if (loom_type_rank(source_type) != 1) {
      const loom_type_t flat_type =
          loom_vector_grouped_packet_flat_type(source_type, source_lane_count);
      IREE_RETURN_IF_ERROR(loom_vector_grouped_reshape(context, op->location,
                                                       flat_type, &sources[i]));
    }
  }

  for (uint16_t i = 0; i < op->result_count; ++i) {
    const loom_type_t type =
        loom_module_value_type(context->module, loom_op_const_results(op)[i]);
    uint64_t lane_count = 0;
    (void)loom_type_static_element_count(type, &lane_count);
    result_divisors[i] = expanded_lane_count / lane_count;
  }

  if (row_packet_lanes) {
    IREE_RETURN_IF_ERROR(loom_vector_grouped_route_rows(
        context, op, sources, row_packet_lanes,
        rows->row_lane_count / row_packet_lanes,
        group_lane_count / row_packet_lanes, packet_results));
  }
  uint32_t expanded_offset = 0;
  uint32_t run = 0;
  for (uint32_t i = 0; i < packet_op_count; ++i) {
    const bool next_width = expanded_lane_count - expanded_offset < widths[run];
    if (next_width) {
      ++run;
    }
    const uint32_t expanded_count = widths[run];
    if (rows && (i == 0 || next_width)) {
      loom_vector_packet_rows_resize(rows, expanded_count);
    }
    loom_value_id_t packet_operands[3];
    for (uint16_t j = 0; j < op->operand_count; ++j) {
      const loom_type_t source_type =
          loom_module_value_type(context->module, sources[j]);
      const uint32_t divisor = operand_divisors[j];
      IREE_RETURN_IF_ERROR(loom_vector_grouped_slice(
          builder, op->location, sources[j], source_type,
          expanded_offset / divisor, expanded_count / divisor,
          &packet_operands[j]));
      if (rows) {
        IREE_RETURN_IF_ERROR(loom_vector_grouped_reshape(
            context, op->location, rows->shapes[divisor - 1],
            &packet_operands[j]));
      }
    }
    loom_op_t* packet_op = NULL;
    IREE_RETURN_IF_ERROR(loom_builder_allocate_op(
        builder, op->kind, op->operand_count, op->result_count,
        /*region_count=*/0, /*tied_result_count=*/0, op->attribute_count,
        op->location, &packet_op));
    packet_op->instance_flags = op->instance_flags;
    memcpy(loom_op_operands(packet_op), packet_operands,
           op->operand_count * sizeof(*packet_operands));
    memcpy(loom_op_attrs(packet_op), loom_op_const_attrs(op),
           op->attribute_count * sizeof(loom_attribute_t));
    for (uint16_t j = 0; j < op->result_count; ++j) {
      const loom_type_t type =
          loom_module_value_type(context->module, loom_op_const_results(op)[j]);
      const uint32_t divisor = result_divisors[j];
      const loom_type_t packet_type =
          rows ? rows->shapes[divisor - 1]
               : loom_vector_grouped_packet_flat_type(type,
                                                      expanded_count / divisor);
      loom_value_id_t* result = &packet_results[j * packets_per_result + i];
      IREE_RETURN_IF_ERROR(
          loom_builder_define_value(builder, packet_type, result));
      loom_op_results(packet_op)[j] = *result;
    }
    IREE_RETURN_IF_ERROR(loom_builder_finalize_op(builder, packet_op));
    if (rows) {
      for (uint16_t j = 0; j < op->result_count; ++j) {
        const loom_type_t flat_type = loom_vector_grouped_packet_flat_type(
            expanded_type, expanded_count / result_divisors[j]);
        IREE_RETURN_IF_ERROR(loom_vector_grouped_reshape(
            context, op->location, flat_type,
            &packet_results[j * packets_per_result + i]));
      }
    }
    expanded_offset += expanded_count;
  }
  loom_value_id_t replacements[2];
  for (uint16_t i = 0; i < op->result_count; ++i) {
    const loom_type_t type =
        loom_module_value_type(context->module, loom_op_const_results(op)[i]);
    const uint32_t lane_count = expanded_lane_count / result_divisors[i];
    const loom_type_t flat_type =
        loom_vector_grouped_packet_flat_type(type, lane_count);
    replacements[i] = packet_results[i * packets_per_result];
    if (packets_per_result > 1) {
      loom_op_t* concat = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_concat_build(
          builder, 0, &packet_results[i * packets_per_result],
          packets_per_result, flat_type, op->location, &concat));
      replacements[i] = loom_vector_concat_result(concat);
    }
    if (loom_type_rank(type) != 1) {
      IREE_RETURN_IF_ERROR(loom_vector_grouped_reshape(context, op->location,
                                                       type, &replacements[i]));
    }
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, replacements, op->result_count, checkpoint));
  IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_and_erase(
      rewriter, op, replacements, op->result_count));
  *out_rewritten = true;
  return iree_ok_status();
}

static iree_status_t loom_vector_legalize_lane_groups(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  bool rewritten = false;
  IREE_RETURN_IF_ERROR(loom_vector_grouped_packetize(
      context, op,
      loom_module_value_type(context->module, loom_op_const_operands(op)[0]),
      loom_module_value_type(context->module, loom_op_const_results(op)[0]),
      /*axis=*/-1, &rewritten));
  *out_result = (loom_target_legalizer_result_t){
      .action = rewritten ? LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN
                          : LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };
  return iree_ok_status();
}

static iree_status_t loom_vector_legalize_interleave_packets(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  const bool is_zip = entry->root_kind == LOOM_OP_VECTOR_INTERLEAVE;
  const loom_type_t full_type = loom_module_value_type(
      context->module,
      is_zip ? loom_op_const_results(op)[0] : loom_op_const_operands(op)[0]);
  const loom_type_t half_type = loom_module_value_type(
      context->module,
      is_zip ? loom_op_const_operands(op)[0] : loom_op_const_results(op)[0]);
  bool rewritten = false;
  const int64_t axis = is_zip ? loom_vector_interleave_axis(op)
                              : loom_vector_deinterleave_axis(op);
  IREE_RETURN_IF_ERROR(loom_vector_grouped_packetize(
      context, op, full_type, half_type, axis, &rewritten));
  *out_result = (loom_target_legalizer_result_t){
      .action = rewritten ? LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN
                          : LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };
  return iree_ok_status();
}

static const loom_target_legalizer_rule_t kGroupedPacketLegalizerRules[] = {
    {.root_kind = LOOM_OP_VECTOR_INTERLEAVE,
     .legalize = loom_vector_legalize_interleave_packets},
    {.root_kind = LOOM_OP_VECTOR_DEINTERLEAVE,
     .legalize = loom_vector_legalize_interleave_packets},
    {.root_kind = LOOM_OP_VECTOR_BITCAST,
     .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
     .legalize = loom_vector_legalize_lane_groups},
    {.root_kind = LOOM_OP_VECTOR_DOT2F,
     .legalize = loom_vector_legalize_lane_groups},
    {.root_kind = LOOM_OP_VECTOR_DOT4I,
     .legalize = loom_vector_legalize_lane_groups},
    {.root_kind = LOOM_OP_VECTOR_DOT8I4,
     .legalize = loom_vector_legalize_lane_groups},
    {.root_kind = LOOM_OP_VECTOR_DOT4F8,
     .legalize = loom_vector_legalize_lane_groups},
    {.root_kind = LOOM_OP_VECTOR_FPTRUNC,
     .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
     .legalize = loom_vector_legalize_lane_groups},
    {.root_kind = LOOM_OP_VECTOR_EXTF,
     .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
     .legalize = loom_vector_legalize_lane_groups},
    // Each input lane contributes a fraction and a signed exponent. Both
    // follow the same packet boundaries even though their element types
    // differ. The reference legalizer widens narrow formats first.
    {.root_kind = LOOM_OP_VECTOR_FREXPF,
     .first_operand_element_types =
         LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64,
     .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REQUIRE_CONTRACT_REJECTION,
     .legalize = loom_vector_legalize_lane_groups},
};

static const loom_target_legalizer_provider_t kGroupedPacketLegalizerProvider =
    {
        .name = IREE_SVL("vector-grouped-packet"),
        .scope = LOOM_LOW_DESCRIPTOR_SCOPE_SHARED,
        .strategy = LOOM_TARGET_LEGALIZER_STRATEGY_TARGET,
        .rules = kGroupedPacketLegalizerRules,
        .rule_count = IREE_ARRAYSIZE(kGroupedPacketLegalizerRules),
};

const loom_target_legalizer_provider_t*
loom_vector_grouped_packet_legalizer_provider(void) {
  return &kGroupedPacketLegalizerProvider;
}
