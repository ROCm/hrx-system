// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/packet_transfer.h"

#include "loom/ir/module.h"
#include "loom/ops/scalar/combining.h"
#include "loom/ops/vector/combining.h"
#include "loom/ops/vector/memory.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/ops/view/reference.h"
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
bool loom_vector_transfer_can_project(
    const loom_target_legalization_context_t* context, const loom_op_t* op,
    int64_t lane_count) {
  const loom_memory_access_t access =
      loom_memory_access_cast(context->module, op);
  const loom_type_t type =
      loom_module_value_type(context->module, loom_memory_access_view(access));
  if (loom_type_rank(type) != 1 || loom_type_has_encoding(type) ||
      iree_any_bit_set(loom_memory_access_flags(access),
                       LOOM_MEMORY_ACCESS_FLAG_VOLATILE)) {
    return false;
  }

  // After projection the footprint verifier sees a zero-based access in the
  // smaller view. Keep the original coordinates when containment depends on
  // path conditions or symbolic relationships that only it can prove.
  const int64_t index = loom_memory_access_static_indices(access).i64_array[0];
  const bool dynamic_extent = loom_type_dim_is_dynamic_at(type, 0);
  const loom_value_fact_table_t* table = context->fact_table;
  if (!table && (index == INT64_MIN || dynamic_extent)) {
    return false;
  }
  const int64_t extent = dynamic_extent
                             ? loom_value_fact_table_lookup(
                                   table, loom_type_dim_value_id_at(type, 0))
                                   .range_lo
                             : loom_type_dim_static_size_at(type, 0);
  const loom_value_facts_t origin =
      index == INT64_MIN
          ? loom_value_fact_table_lookup(
                table, loom_memory_access_dynamic_indices(access).values[0])
          : loom_value_facts_exact_i64(index);
  return extent >= lane_count && origin.range_lo >= 0 &&
         origin.range_hi <= extent - lane_count;
}

static uint32_t loom_vector_transfer_alignment(
    const loom_target_legalization_context_t* context, const loom_op_t* op,
    uint32_t maximum) {
  const loom_memory_access_t access =
      loom_memory_access_cast(context->module, op);
  const uint64_t alignment = loom_view_reference_indexed_alignment(
      context->fact_table, context->module, loom_memory_access_view(access),
      loom_memory_access_static_indices(access),
      loom_memory_access_dynamic_indices(access));
  return (uint32_t)iree_min(alignment, maximum);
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

static loom_combining_kind_t loom_vector_transfer_bitwise_kind(
    loom_op_kind_t kind) {
  switch (kind) {
    case LOOM_OP_VECTOR_ANDI:
      return LOOM_COMBINING_KIND_ANDI;
    case LOOM_OP_VECTOR_ORI:
      return LOOM_COMBINING_KIND_ORI;
    case LOOM_OP_VECTOR_XORI:
      return LOOM_COMBINING_KIND_XORI;
    default:
      return LOOM_COMBINING_KIND_COUNT_;
  }
}

static loom_op_t* loom_vector_transfer_single_user(const loom_module_t* module,
                                                   loom_value_id_t id) {
  const loom_value_t* value = loom_module_value(module, id);
  const loom_use_t* use = loom_value_single_use(value);
  return use && !loom_value_has_attribute_uses(value) &&
                 !loom_module_value_has_type_uses(module, id)
             ? loom_use_user_op(*use)
             : NULL;
}

// The input is a snapshot read, a uniform bit pattern, or a register
// value that was unpacked into smaller lanes.
static iree_status_t loom_vector_transfer_input(
    loom_builder_t* builder, loom_op_t* input, loom_value_id_t window,
    int64_t offset, loom_type_t packed, uint32_t lane_bytes, uint32_t alignment,
    loom_value_id_t* out_value) {
  if (loom_vector_load_isa(input)) {
    return loom_vector_transfer_build(builder, input, window, offset, packed,
                                      alignment, out_value);
  }
  loom_builder_set_before(builder, input);
  if (loom_vector_splati_isa(input)) {
    // Double the period while preserving sign extension above the high lane.
    uint64_t bits = (uint64_t)loom_vector_splati_value(input);
    const uint32_t width =
        loom_scalar_type_bitwidth(loom_type_element_type(packed));
    for (uint32_t shift = 8u * lane_bytes; shift < width; shift *= 2u) {
      bits = (bits << shift) | (bits & ((UINT64_C(1) << shift) - 1));
    }
    loom_op_t* splat = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_splati_build(
        builder, (int64_t)bits, packed, input->location, &splat));
    *out_value = loom_vector_splati_result(splat);
    return iree_ok_status();
  }

  // The partition divides the original register's lane width. Such an
  // operand always supplies the entire interval and has no tail.
  *out_value = loom_vector_bitcast_input(input);
  const loom_type_t type = loom_module_value_type(builder->module, *out_value);
  if (!loom_type_equal(type, packed)) {
    loom_op_t* cast = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(
        builder, *out_value, type, packed, input->location, &cast));
    *out_value = loom_vector_bitcast_result(cast);
  }
  return iree_ok_status();
}

// A one-word piece is a scalar even when the target can perform the
// operation on a partial vector. Its memory operands already occupy GPRs.
static iree_status_t loom_vector_transfer_combine(loom_builder_t* builder,
                                                  loom_combining_kind_t kind,
                                                  loom_value_id_t values[2],
                                                  loom_type_t packed,
                                                  loom_location_id_t location,
                                                  loom_value_id_t* out_value) {
  if (loom_type_dim_static_size_at(packed, 0) > 1) {
    return loom_vector_combining_build(builder, kind, 0, values[0], values[1],
                                       packed, location, out_value);
  }
  const loom_type_t scalar = loom_type_scalar(loom_type_element_type(packed));
  const int64_t zero = 0;
  for (uint16_t i = 0; i < 2; ++i) {
    loom_op_t* lane = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_extract_build(
        builder, values[i], NULL, 0, &zero, 1, scalar, location, &lane));
    values[i] = loom_vector_extract_result(lane);
  }
  loom_value_id_t combined;
  IREE_RETURN_IF_ERROR(loom_scalar_combining_build(
      builder, kind, 0, values[0], values[1], scalar, location, &combined));
  loom_op_t* splat = NULL;
  IREE_RETURN_IF_ERROR(
      loom_vector_splat_build(builder, combined, packed, location, &splat));
  *out_value = loom_vector_splat_result(splat);
  return iree_ok_status();
}

// AND, OR and XOR commute with any repartition of the bits. Use the same
// prefix and tails as a copy when each operand can supply that partition.
static iree_status_t loom_vector_transfer_snapshot(
    loom_target_legalization_context_t* context, loom_op_t* producer,
    loom_op_t* store, loom_combining_kind_t kind, int64_t lane_count,
    uint32_t lane_bytes, uint32_t width, uint32_t required_alignment,
    bool* out_rewritten) {
  loom_rewriter_t* rewriter = context->rewriter;
  loom_module_t* module = context->module;
  if (!loom_vector_transfer_can_project(context, store, lane_count)) {
    return iree_ok_status();
  }
  loom_op_t* inputs[2] = {producer};
  const uint16_t input_count = kind == LOOM_COMBINING_KIND_COUNT_ ? 1 : 2;
  if (input_count == 1) {
    if (!loom_vector_transfer_can_project(context, producer, lane_count)) {
      return iree_ok_status();
    }
  } else {
    if (!loom_vector_transfer_single_user(module,
                                          loom_vector_store_value(store))) {
      return iree_ok_status();
    }
    for (uint16_t i = 0; i < input_count; ++i) {
      const loom_value_id_t value = loom_op_const_operands(producer)[i];
      loom_op_t* input = loom_rewriter_value_defining_op(rewriter, value);
      if (!input) {
        return iree_ok_status();
      }
      if (loom_vector_load_isa(input)) {
        if (!loom_vector_transfer_single_user(module, value) ||
            !loom_vector_transfer_can_project(context, input, lane_count)) {
          return iree_ok_status();
        }
      } else if (loom_vector_bitcast_isa(input)) {
        // Reuse existing words without joining them into a larger value.
        const uint32_t original_bytes = loom_vector_transfer_lane_bytes(
            loom_module_value_type(module, loom_vector_bitcast_input(input)));
        if (original_bytes <= lane_bytes) {
          return iree_ok_status();
        }
        width = iree_min(width, original_bytes);
      } else if (!loom_vector_splati_isa(input)) {
        return iree_ok_status();
      }
      inputs[i] = input;
    }
  }
  uint32_t alignment = 1;
  if (required_alignment > 1) {
    alignment = loom_vector_transfer_alignment(context, store, width);
    for (uint16_t i = 0; i < input_count; ++i) {
      if (loom_vector_load_isa(inputs[i])) {
        alignment =
            loom_vector_transfer_alignment(context, inputs[i], alignment);
      }
    }
    if (alignment < required_alignment) {
      width = iree_min(width, alignment);
    }
    if (width <= lane_bytes) {
      return iree_ok_status();
    }
  }

  loom_builder_t* builder = &rewriter->builder;
  loom_value_id_t windows[2] = {LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID};
  for (uint16_t i = 0; i < input_count; ++i) {
    if (loom_vector_load_isa(inputs[i])) {
      loom_builder_set_before(builder, inputs[i]);
      IREE_RETURN_IF_ERROR(loom_vector_transfer_build_window(
          builder, inputs[i], lane_count, &windows[i]));
    }
  }
  loom_builder_set_before(builder, store);
  loom_value_id_t destination;
  IREE_RETURN_IF_ERROR(loom_vector_transfer_build_window(
      builder, store, lane_count, &destination));

  // Emit the full-width prefix followed by at most one piece at each
  // remaining width. Keep all reads and writes at their original positions
  // even if the views overlap or another write separates the inputs.
  int64_t offset = 0;
  for (; offset < lane_count; width >>= 1) {
    const uint32_t lanes_per_word = width / lane_bytes;
    const int64_t count = (lane_count - offset) / lanes_per_word;
    if (!count) {
      continue;
    }
    const loom_type_t packed = loom_type_shaped_1d(
        LOOM_TYPE_VECTOR, loom_vector_transfer_integer_type(width), count, 0);
    loom_value_id_t values[2];
    for (uint16_t i = 0; i < input_count; ++i) {
      IREE_RETURN_IF_ERROR(loom_vector_transfer_input(
          builder, inputs[i], windows[i], offset, packed, lane_bytes, alignment,
          &values[i]));
    }
    loom_value_id_t value = values[0];
    if (input_count == 2) {
      loom_builder_set_before(builder, producer);
      IREE_RETURN_IF_ERROR(loom_vector_transfer_combine(
          builder, kind, values, packed, producer->location, &value));
    }
    IREE_RETURN_IF_ERROR(loom_vector_transfer_build(
        builder, store, destination, offset, packed, alignment, &value));
    offset += count * lanes_per_word;
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, store));
  if (input_count == 2) {
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, producer));
  }
  for (uint16_t i = 0; i < input_count; ++i) {
    if (loom_vector_load_isa(inputs[i])) {
      IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, inputs[i]));
    }
  }
  *out_rewritten = true;
  return iree_ok_status();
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
  loom_op_t* peer = load ? loom_vector_transfer_single_user(module, payload)
                         : loom_rewriter_value_defining_op(rewriter, payload);
  if (!peer) {
    return iree_ok_status();
  }
  const int64_t lane_count = loom_type_dim_static_size_at(type, 0);
  if (!loom_vector_bitcast_isa(peer)) {
    const loom_combining_kind_t kind =
        load ? LOOM_COMBINING_KIND_COUNT_
             : loom_vector_transfer_bitwise_kind(peer->kind);
    if ((load && !loom_vector_store_isa(peer)) ||
        (!load && kind == LOOM_COMBINING_KIND_COUNT_)) {
      return iree_ok_status();
    }
    return loom_vector_transfer_snapshot(
        context, load ? op : peer, load ? peer : op, kind, lane_count, bytes,
        word_bytes, required_alignment, out_rewritten);
  }

  // An explicit cast fixes the register width. It can use several smaller
  // transfers, provided they still widen the authored memory lanes.
  loom_value_id_t word =
      load ? loom_vector_bitcast_result(peer) : loom_vector_bitcast_input(peer);
  const loom_type_t packed = loom_module_value_type(module, word);
  const uint32_t packed_bytes = loom_vector_transfer_lane_bytes(packed);
  if (packed_bytes <= bytes || packed_bytes > word_bytes ||
      !loom_vector_transfer_can_project(context, op, lane_count)) {
    return iree_ok_status();
  }
  uint32_t alignment = 1;
  if (required_alignment > 1) {
    alignment = loom_vector_transfer_alignment(context, op, packed_bytes);
    if (alignment < required_alignment && alignment <= bytes) {
      return iree_ok_status();
    }
  }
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
  *out_rewritten = true;
  return loom_rewriter_erase(rewriter, op);
}
