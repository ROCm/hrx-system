// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/x86/vector_insert.h"

#include <stdint.h>

#include "loom/ir/module.h"
#include "loom/ir/scalar_type.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/transforms/vector/packet_insert_legalization.h"

// The packet owner has already established a physical register carrier.
// Use an equal-width integer compare so the mask can blend the payload
// directly, including a subregister. Predicates use byte comparisons.
static loom_scalar_type_t loom_x86_insert_ordinal_type(loom_type_t type) {
  switch (loom_scalar_type_bitwidth(loom_type_element_type(type))) {
    case 1:
    case 8:
      return LOOM_SCALAR_TYPE_I8;
    case 16:
      return LOOM_SCALAR_TYPE_I16;
    case 32:
      return LOOM_SCALAR_TYPE_I32;
    default:
      return LOOM_SCALAR_TYPE_I64;
  }
}

// One insertion has a single payload and position. An irregular tail can
// change the broadcast width without changing the position's ordinal window.
typedef struct loom_x86_insert_broadcasts_t {
  // Packet width in lanes, or zero before the first packet.
  uint32_t lane_count;
  // Absolute lane represented by comparison ordinal zero.
  uint32_t origin;
  // Bounded scalar position relative to origin.
  loom_value_id_t distance;
  // Broadcast of distance to lane_count lanes.
  loom_value_id_t positions;
  // Broadcast of the replacement payload.
  loom_value_id_t values;
} loom_x86_insert_broadcasts_t;

enum {
  LOOM_X86_INSERT_REBASE = 1u << 0,
  LOOM_X86_INSERT_RESIZE = 1u << 1,
};

// Reserve the sign bit for positions outside the window. A packet that
// straddles a boundary starts a window at its first lane.
static uint8_t loom_x86_insert_advance(loom_x86_insert_broadcasts_t* broadcasts,
                                       uint32_t lane_offset,
                                       uint32_t lane_count, int32_t bits) {
  const uint64_t window = UINT64_C(1) << (bits - 1);
  const uint32_t local = (uint32_t)(lane_offset & (window - 1));
  const uint32_t origin =
      local + lane_count <= window ? lane_offset - local : lane_offset;
  uint8_t changes = 0;
  if (!broadcasts->lane_count || broadcasts->origin != origin) {
    changes |= LOOM_X86_INSERT_REBASE;
    broadcasts->origin = origin;
  }
  if (broadcasts->lane_count != lane_count) {
    changes |= LOOM_X86_INSERT_RESIZE;
    broadcasts->lane_count = lane_count;
  }
  return changes;
}

static uint8_t loom_x86_dynamic_insert_operation_count(
    void* user_data, const loom_target_legalization_context_t* context,
    loom_type_t result_type, uint32_t lane_offset) {
  (void)context;
  if (loom_type_is_scalar(result_type)) {
    return 3u;
  }
  const uint32_t lane_count =
      (uint32_t)loom_type_dim_static_size_at(result_type, 0);
  if (lane_count == 1) {
    return 5u;
  }
  // Each packet needs ordinals, a comparison and a select. Charge for
  // forming the two broadcasts only where construction will emit them.
  loom_x86_insert_broadcasts_t* broadcasts = user_data;
  const int32_t bits =
      loom_scalar_type_bitwidth(loom_x86_insert_ordinal_type(result_type));
  uint8_t count =
      loom_type_element_type(result_type) == LOOM_SCALAR_TYPE_I1 ? 5u : 3u;
  const uint8_t changes =
      loom_x86_insert_advance(broadcasts, lane_offset, lane_count, bits);
  if (changes & LOOM_X86_INSERT_REBASE) {
    count += 1u + (bits < 64 ? 3u : 0u) + (broadcasts->origin ? 2u : 0u);
  }
  if (changes) {
    ++count;
  }
  if (changes & LOOM_X86_INSERT_RESIZE) {
    ++count;
  }
  return count;
}

static iree_status_t loom_x86_materialize_dynamic_scalar_insert(
    loom_target_legalization_context_t* context, loom_value_id_t value,
    loom_value_id_t dest, loom_value_id_t position, uint32_t lane_offset,
    loom_type_t result_type, loom_location_id_t location,
    loom_value_id_t* out_result) {
  loom_builder_t* builder = &context->rewriter->builder;
  const loom_type_t index_type =
      loom_module_value_type(context->module, position);
  loom_op_t* lane_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(
      builder, loom_attr_i64(lane_offset), index_type, location, &lane_op));
  loom_op_t* condition_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_cmp_build(
      builder, LOOM_INDEX_CMP_PREDICATE_EQ, position,
      loom_index_constant_result(lane_op), location, &condition_op));

  loom_op_t* select_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_select_build(builder, loom_index_cmp_result(condition_op), value,
                            dest, result_type, location, &select_op));
  *out_result = loom_scf_select_result(select_op);
  return iree_ok_status();
}

// Saturate the full unsigned distance before narrowing. Underflow and distant
// lanes map to an ordinal with the sign bit set.
static iree_status_t loom_x86_materialize_insert_distance(
    loom_target_legalization_context_t* context, loom_value_id_t position,
    uint32_t origin, loom_scalar_type_t element, loom_location_id_t location,
    loom_value_id_t* out_distance) {
  loom_builder_t* builder = &context->rewriter->builder;
  const int32_t bits = loom_scalar_type_bitwidth(element);
  const loom_type_t position_type = loom_type_scalar(LOOM_SCALAR_TYPE_I64);
  loom_op_t* cast_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_cast_build(
      builder, position, loom_module_value_type(context->module, position),
      position_type, location, &cast_op));
  loom_value_id_t distance = loom_index_cast_result(cast_op);
  if (origin != 0) {
    loom_op_t* origin_op = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
        builder, loom_attr_i64(origin), position_type, location, &origin_op));
    loom_op_t* relative_op = NULL;
    IREE_RETURN_IF_ERROR(
        loom_scalar_subi_build(builder, /*instance_flags=*/0, distance,
                               loom_scalar_constant_result(origin_op),
                               position_type, location, &relative_op));
    distance = loom_scalar_subi_result(relative_op);
  }
  if (bits < 64) {
    loom_op_t* limit_op = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
        builder, loom_attr_i64(INT64_C(1) << (bits - 1)), position_type,
        location, &limit_op));
    loom_op_t* bounded_op = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_minui_build(
        builder, distance, loom_scalar_constant_result(limit_op), position_type,
        location, &bounded_op));
    loom_op_t* truncate_op = NULL;
    IREE_RETURN_IF_ERROR(loom_scalar_trunci_build(
        builder, loom_scalar_minui_result(bounded_op), position_type,
        loom_type_scalar(element), location, &truncate_op));
    distance = loom_scalar_trunci_result(truncate_op);
  }
  *out_distance = distance;
  return iree_ok_status();
}

static iree_status_t loom_x86_materialize_insert_mask(
    loom_builder_t* builder, loom_type_t ordinal_type, uint32_t lane_offset,
    loom_location_id_t location, const loom_x86_insert_broadcasts_t* broadcasts,
    loom_value_id_t* out_condition) {
  const uint32_t lane_count = broadcasts->lane_count;
  // A native packet contains at most 64 byte lanes in a ZMM register.
  int64_t ordinals[64];
  for (uint32_t i = 0; i < lane_count; ++i) {
    ordinals[i] = lane_offset - broadcasts->origin + i;
  }
  loom_op_t* lanes_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_constanti_build(
      builder, ordinals, lane_count, ordinal_type, location, &lanes_op));
  const loom_type_t condition_type =
      loom_type_shaped_1d(LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_I1,
                          loom_dim_pack_static(lane_count), 0);
  loom_op_t* condition_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
      builder, LOOM_VECTOR_CMPI_PREDICATE_EQ, broadcasts->positions,
      loom_vector_constanti_result(lanes_op), ordinal_type, condition_type,
      location, &condition_op));
  *out_condition = loom_vector_cmpi_result(condition_op);
  return iree_ok_status();
}

// Materializes a runtime-indexed scalar insertion as a total component-mask
// operation. x86 lane-insert instructions take immediate indices, while the
// comparison, splat, and select families accept runtime values across every
// native vector carrier. An out-of-range index preserves |dest|.
static iree_status_t loom_x86_materialize_dynamic_insert_component(
    void* user_data, loom_target_legalization_context_t* context,
    loom_value_id_t value, loom_value_id_t dest, loom_value_id_t position,
    uint32_t lane_offset, loom_type_t result_type, loom_location_id_t location,
    loom_value_id_t* out_result) {
  loom_x86_insert_broadcasts_t* broadcasts = user_data;
  // Planning and construction visit the same ordered partition. Start
  // construction with no broadcasts, including after a scalar prefix.
  if (lane_offset == 0) {
    broadcasts->lane_count = 0;
  }
  if (loom_type_is_scalar(result_type)) {
    return loom_x86_materialize_dynamic_scalar_insert(
        context, value, dest, position, lane_offset, result_type, location,
        out_result);
  }

  const uint32_t lane_count =
      (uint32_t)loom_type_dim_static_size_at(result_type, 0);
  loom_builder_t* builder = &context->rewriter->builder;
  if (lane_count == 1) {
    const int64_t zero_index = 0;
    const loom_type_t element_type =
        loom_type_scalar(loom_type_element_type(result_type));
    loom_op_t* previous_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_extract_build(
        builder, dest, /*indices=*/NULL, /*indices_count=*/0, &zero_index,
        /*static_indices_count=*/1, element_type, location, &previous_op));
    loom_value_id_t selected = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_x86_materialize_dynamic_scalar_insert(
        context, value, loom_vector_extract_result(previous_op), position,
        lane_offset, element_type, location, &selected));
    loom_op_t* result_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_splat_build(builder, selected, result_type,
                                                 location, &result_op));
    *out_result = loom_vector_splat_result(result_op);
    return iree_ok_status();
  }

  const loom_scalar_type_t element = loom_x86_insert_ordinal_type(result_type);
  const loom_type_t ordinal_type = loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, element, loom_dim_pack_static(lane_count), 0);
  const uint8_t changes = loom_x86_insert_advance(
      broadcasts, lane_offset, lane_count, loom_scalar_type_bitwidth(element));
  if (changes & LOOM_X86_INSERT_REBASE) {
    IREE_RETURN_IF_ERROR(loom_x86_materialize_insert_distance(
        context, position, broadcasts->origin, element, location,
        &broadcasts->distance));
  }
  if (changes) {
    loom_op_t* positions_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_splat_build(
        builder, broadcasts->distance, ordinal_type, location, &positions_op));
    broadcasts->positions = loom_vector_splat_result(positions_op);
  }
  if (changes & LOOM_X86_INSERT_RESIZE) {
    loom_op_t* values_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_splat_build(builder, value, result_type,
                                                 location, &values_op));
    broadcasts->values = loom_vector_splat_result(values_op);
  }
  loom_value_id_t condition = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_x86_materialize_insert_mask(
      builder, ordinal_type, lane_offset, location, broadcasts, &condition));
  if (loom_type_element_type(result_type) == LOOM_SCALAR_TYPE_I1) {
    loom_op_t* delta_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_xori_build(
        builder, dest, broadcasts->values, result_type, location, &delta_op));
    loom_op_t* masked_delta_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_andi_build(
        builder, loom_vector_xori_result(delta_op), condition, result_type,
        location, &masked_delta_op));
    loom_op_t* result_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_xori_build(
        builder, dest, loom_vector_andi_result(masked_delta_op), result_type,
        location, &result_op));
    *out_result = loom_vector_xori_result(result_op);
  } else {
    loom_op_t* select_op = NULL;
    IREE_RETURN_IF_ERROR(
        loom_vector_select_build(builder, condition, broadcasts->values, dest,
                                 result_type, location, &select_op));
    *out_result = loom_vector_select_result(select_op);
  }
  return iree_ok_status();
}

iree_status_t loom_x86_vector_insert_legalize(
    loom_target_legalization_context_t* context, loom_op_t* op,
    bool* out_rewritten) {
  loom_x86_insert_broadcasts_t broadcasts = {0};
  const loom_vector_packet_insert_materializer_t materializer = {
      .user_data = &broadcasts,
      .operation_count = loom_x86_dynamic_insert_operation_count,
      .materialize_dynamic = loom_x86_materialize_dynamic_insert_component,
  };
  IREE_RETURN_IF_ERROR(loom_vector_packet_legalize_insert(
      context, op, context->vector_packet_policy, &materializer,
      out_rewritten));
  if (*out_rewritten || loom_vector_insert_indices(op).count == 0) {
    return iree_ok_status();
  }

  // A whole x86 carrier has static rank one. A verified dynamic insert
  // into such a carrier has exactly one position and one scalar value.
  const loom_value_id_t result = loom_vector_insert_result(op);
  const loom_type_t result_type =
      loom_module_value_type(context->module, result);
  if (!loom_target_legalization_has_source_vector_carrier(context, result_type,
                                                          result)) {
    return iree_ok_status();
  }

  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);
  loom_value_id_t replacement = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_x86_materialize_dynamic_insert_component(
      &broadcasts, context, loom_vector_insert_value(op),
      loom_vector_insert_dest(op), loom_vector_insert_indices(op).values[0],
      /*lane_offset=*/0, result_type, op->location, &replacement));
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, value_checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  *out_rewritten = true;
  return iree_ok_status();
}
