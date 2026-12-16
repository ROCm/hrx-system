// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/packet_transfer.h"

#include "loom/codegen/low/source_memory_plan.h"
#include "loom/ir/module.h"
#include "loom/ops/vector/memory.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/rewrite/rewriter.h"

loom_scalar_type_t loom_vector_transfer_integer_type(uint32_t bytes) {
  switch (bytes) {
    case 1:
      return LOOM_SCALAR_TYPE_I8;
    case 2:
      return LOOM_SCALAR_TYPE_I16;
    case 4:
      return LOOM_SCALAR_TYPE_I32;
    default:
      return LOOM_SCALAR_TYPE_I64;
  }
}

// Address lanes have target-dependent widths. Only fixed-width scalar
// payloads have the same bit representation in memory and in a vector.
uint32_t loom_vector_transfer_lane_bytes(loom_type_t type) {
  const loom_scalar_type_t element = loom_type_element_type(type);
  if (loom_type_rank(type) != 1 || !loom_type_is_all_static(type) ||
      !loom_scalar_type_set_contains(
          LOOM_SCALAR_TYPE_SET_INTEGER_PAYLOAD | LOOM_SCALAR_TYPE_SET_FLOAT,
          element)) {
    return 0;
  }
  return loom_scalar_type_bitwidth(element) / 8u;
}

// An unencoded rank-one payload covers a dense interval. Repartitioning its
// bits must not change the number or width of volatile element accesses.
static bool loom_vector_transfer_is_dense(const loom_module_t* module,
                                          const loom_op_t* op) {
  const loom_memory_access_t access = loom_memory_access_cast(module, op);
  const loom_type_t type =
      loom_module_value_type(module, loom_memory_access_view(access));
  return loom_type_rank(type) == 1 && !loom_type_has_encoding(type) &&
         !iree_any_bit_set(loom_memory_access_flags(access),
                           LOOM_MEMORY_ACCESS_FLAG_VOLATILE);
}

static uint32_t loom_vector_transfer_alignment(
    loom_target_legalization_context_t* context, const loom_op_t* op) {
  loom_low_source_memory_access_plan_t plan;
  loom_low_source_memory_access_diagnostic_t diagnostic;
  if (loom_low_source_memory_access_plan_build(context->view_regions, op, NULL,
                                               &plan, &diagnostic)) {
    return plan.minimum_alignment;
  }
  return 1;
}

// Move the origin into the subview before changing its element units. Only
// the exact window is retyped, so the containing view can have an odd extent.
iree_status_t loom_vector_transfer_build_window(loom_builder_t* builder,
                                                const loom_op_t* op,
                                                uint64_t lane_count,
                                                loom_value_id_t* out_window) {
  const loom_memory_access_t access =
      loom_memory_access_cast(builder->module, op);
  const loom_value_id_t view = loom_memory_access_view(access);
  const loom_type_t view_type = loom_module_value_type(builder->module, view);
  const loom_value_slice_t dynamic = loom_memory_access_dynamic_indices(access);
  const loom_attribute_t indices = loom_memory_access_static_indices(access);
  const loom_type_t window = loom_type_view_with_alignment(
      loom_type_shaped_1d(LOOM_TYPE_VIEW, loom_type_element_type(view_type),
                          lane_count, 0),
      loom_type_view_alignment(view_type));
  loom_op_t* subview = NULL;
  IREE_RETURN_IF_ERROR(loom_view_subview_build(
      builder, view, dynamic.values, dynamic.count, indices.i64_array,
      indices.count, &window, 1, op->location, &subview));
  *out_window = loom_view_subview_result(subview);
  return iree_ok_status();
}

iree_status_t loom_vector_transfer_build_piece(
    loom_builder_t* builder, loom_value_id_t window, int64_t lane_offset,
    loom_type_t packed, uint32_t alignment, loom_location_id_t location,
    loom_value_id_t* out_view) {
  const loom_type_t view_type = loom_module_value_type(builder->module, window);
  const uint32_t lane_bytes = loom_type_view_natural_alignment(view_type);
  const uint32_t packed_bytes =
      loom_scalar_type_bitwidth(loom_type_element_type(packed)) / 8u;
  const int64_t count =
      loom_type_dim_static_size_at(packed, 0) * (packed_bytes / lane_bytes);
  if (count != loom_type_dim_static_size_at(view_type, 0)) {
    const loom_type_t piece = loom_type_view_with_alignment(
        loom_type_shaped_1d(LOOM_TYPE_VIEW, loom_type_element_type(view_type),
                            count, 0),
        loom_type_view_alignment(view_type));
    loom_op_t* subview = NULL;
    IREE_RETURN_IF_ERROR(loom_view_subview_build(builder, window, NULL, 0,
                                                 &lane_offset, 1, &piece, 1,
                                                 location, &subview));
    window = loom_view_subview_result(subview);
  }
  const loom_type_t words = loom_type_view_with_alignment(
      loom_type_shaped_1d(LOOM_TYPE_VIEW, loom_type_element_type(packed),
                          loom_type_dim_static_size_at(packed, 0), 0),
      (uint8_t)iree_min(
          packed_bytes,
          iree_max(loom_type_view_alignment(view_type), alignment)));
  loom_op_t* cast = NULL;
  IREE_RETURN_IF_ERROR(
      loom_view_bitcast_build(builder, window, words, location, &cast));
  *out_view = loom_view_bitcast_result(cast);
  return iree_ok_status();
}

static iree_status_t loom_vector_transfer_build(
    loom_builder_t* builder, loom_op_t* op, loom_value_id_t window,
    int64_t lane_offset, loom_type_t packed, uint32_t alignment,
    loom_value_id_t* value) {
  loom_builder_set_before(builder, op);
  loom_value_id_t words_view = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_vector_transfer_build_piece(builder, window, lane_offset, packed,
                                       alignment, op->location, &words_view));
  const loom_memory_access_t access =
      loom_memory_access_cast(builder->module, op);
  const loom_memory_access_flags_t flags =
      loom_memory_access_flags(access) & ~LOOM_MEMORY_ACCESS_FLAG_TYPE_DISJOINT;
  loom_vector_memory_cache_policy_t cache;
  loom_vector_memory_cache_policy_from_op(builder->module, op, &cache);
  const int64_t zero = 0;
  loom_op_t* transfer = NULL;
  if (loom_vector_load_isa(op)) {
    IREE_RETURN_IF_ERROR(loom_vector_load_build(
        builder, cache.build_flags, flags, words_view, NULL, 0, &zero, 1,
        cache.cache_scope, cache.cache_temporal, packed, op->location,
        &transfer));
    *value = loom_vector_load_result(transfer);
    return iree_ok_status();
  }
  return loom_vector_store_build(
      builder, cache.build_flags, flags, *value, words_view, NULL, 0, &zero, 1,
      cache.cache_scope, cache.cache_temporal, op->location, &transfer);
}

// Emit the full-width prefix as one vector, then at most one access at each
// remaining width. Insert at the original two positions so even for
// overlapping views every piece is read before the first write.
static iree_status_t loom_vector_transfer_copy(
    loom_rewriter_t* rewriter, loom_op_t* load, loom_op_t* store,
    int64_t lane_count, uint32_t lane_bytes, uint32_t width,
    uint32_t alignment) {
  loom_builder_t* builder = &rewriter->builder;
  loom_value_id_t source, destination;
  loom_builder_set_before(builder, load);
  IREE_RETURN_IF_ERROR(
      loom_vector_transfer_build_window(builder, load, lane_count, &source));
  loom_builder_set_before(builder, store);
  IREE_RETURN_IF_ERROR(loom_vector_transfer_build_window(
      builder, store, lane_count, &destination));
  int64_t offset = 0;
  for (; offset < lane_count; width >>= 1) {
    const uint32_t lanes_per_word = width / lane_bytes;
    const int64_t count = (lane_count - offset) / lanes_per_word;
    if (!count) {
      continue;
    }
    const loom_type_t packed = loom_type_shaped_1d(
        LOOM_TYPE_VECTOR, loom_vector_transfer_integer_type(width), count, 0);
    loom_value_id_t value;
    IREE_RETURN_IF_ERROR(loom_vector_transfer_build(
        builder, load, source, offset, packed, alignment, &value));
    IREE_RETURN_IF_ERROR(loom_vector_transfer_build(
        builder, store, destination, offset, packed, alignment, &value));
    offset += count * lanes_per_word;
  }
  return loom_rewriter_erase(rewriter, store);
}

iree_status_t loom_vector_packet_widen_transfer(
    loom_target_legalization_context_t* context, loom_op_t* op,
    uint32_t word_bytes, uint32_t required_alignment, bool* out_rewritten) {
  *out_rewritten = false;
  loom_module_t* module = context->module;
  const bool load = loom_vector_load_isa(op);
  const loom_value_id_t payload =
      load ? loom_vector_load_result(op) : loom_vector_store_value(op);
  const loom_type_t type = loom_module_value_type(module, payload);
  const uint32_t bytes = loom_vector_transfer_lane_bytes(type);
  if (bytes == 0 || bytes >= word_bytes ||
      loom_type_dim_static_size_at(type, 0) <= 1) {
    return iree_ok_status();
  }

  // A read can change representation at its sole consumer. A write can
  // reuse the original wide value even if other users need the narrow cast.
  loom_rewriter_t* rewriter = context->rewriter;
  loom_op_t* peer = NULL;
  if (load) {
    const loom_value_t* value = loom_module_value(module, payload);
    const loom_use_t* use = loom_value_single_use(value);
    if (!use || loom_value_has_attribute_uses(value) ||
        loom_module_value_has_type_uses(module, payload)) {
      return iree_ok_status();
    }
    peer = loom_use_user_op(*use);
  } else {
    peer = loom_rewriter_value_defining_op(rewriter, payload);
  }
  const bool copy = load && loom_vector_store_isa(peer);
  if ((!copy && (!peer || !loom_vector_bitcast_isa(peer))) ||
      !loom_vector_transfer_is_dense(module, op) ||
      (copy && !loom_vector_transfer_is_dense(module, peer))) {
    return iree_ok_status();
  }

  loom_value_id_t word = LOOM_VALUE_ID_INVALID;
  loom_type_t packed = {0};
  if (!copy) {
    word = load ? loom_vector_bitcast_result(peer)
                : loom_vector_bitcast_input(peer);
    packed = loom_module_value_type(module, word);
    const uint32_t packed_bytes = loom_vector_transfer_lane_bytes(packed);
    if (packed_bytes <= bytes || packed_bytes > word_bytes) {
      return iree_ok_status();
    }
  }

  // Copies need a common width. An explicit cast instead fixes the register
  // width and can use several smaller transfers, provided they still widen
  // the authored lanes. Unaligned-capable targets need no address analysis.
  uint32_t alignment = 1;
  if (required_alignment > 1) {
    IREE_RETURN_IF_ERROR(
        loom_target_legalization_resolve_function_analysis(context));
    alignment = loom_vector_transfer_alignment(context, op);
    if (copy) {
      const uint32_t store_alignment =
          loom_vector_transfer_alignment(context, peer);
      alignment = iree_min(alignment, store_alignment);
    }
    if (alignment < required_alignment) {
      word_bytes = alignment;
    }
    if (word_bytes <= bytes) {
      return iree_ok_status();
    }
  }
  const int64_t lane_count = loom_type_dim_static_size_at(type, 0);
  if (copy) {
    IREE_RETURN_IF_ERROR(loom_vector_transfer_copy(
        rewriter, op, peer, lane_count, bytes, word_bytes, alignment));
  } else {
    loom_builder_t* builder = &rewriter->builder;
    loom_builder_set_before(builder, op);
    loom_value_id_t window;
    IREE_RETURN_IF_ERROR(
        loom_vector_transfer_build_window(builder, op, lane_count, &window));
    IREE_RETURN_IF_ERROR(loom_vector_transfer_build(builder, op, window, 0,
                                                    packed, alignment, &word));
    if (load) {
      IREE_RETURN_IF_ERROR(loom_rewriter_move_value_name(
          rewriter, loom_vector_bitcast_result(peer), word));
      IREE_RETURN_IF_ERROR(
          loom_rewriter_replace_all_uses_and_erase(rewriter, peer, &word, 1));
    }
  }
  *out_rewritten = true;
  return loom_rewriter_erase(rewriter, op);
}
