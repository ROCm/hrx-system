// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/packet_window.h"

#include "loom/ir/module.h"
#include "loom/ops/vector/ops.h"
#include "loom/transforms/vector/packet_plan.h"

loom_vector_packet_window_demand_t loom_vector_packet_shared_window_demand(
    const loom_module_t* module, loom_value_id_t source,
    const loom_block_t* consumer_block) {
  const loom_value_t* value = loom_module_value(module, source);
  if (value->use_count < 2 || loom_value_has_attribute_uses(value) ||
      loom_module_value_has_type_uses(module, source)) {
    return (loom_vector_packet_window_demand_t){0};
  }
  // Charge overlap each time. A collection of disjoint or overlapping
  // windows must read and compute at most the original number of lanes.
  const uint32_t lane_count = loom_type_dim_static_size_at(value->type, 0);
  uint32_t remaining = lane_count;
  uint32_t widest = 0;
  const loom_use_t* use = NULL;
  loom_value_for_each_use(value, use) {
    const loom_op_t* slice = loom_use_user_op(*use);
    if (!loom_vector_slice_isa(slice) ||
        loom_vector_slice_offsets(slice).count != 0 ||
        (consumer_block && slice->parent_block != consumer_block)) {
      return (loom_vector_packet_window_demand_t){0};
    }
    const loom_type_t type =
        loom_module_value_type(module, loom_vector_slice_result(slice));
    if (loom_type_dim_is_dynamic_at(type, 0)) {
      return (loom_vector_packet_window_demand_t){0};
    }
    const uint32_t width = loom_type_dim_static_size_at(type, 0);
    if (!width || width > remaining) {
      return (loom_vector_packet_window_demand_t){0};
    }
    remaining -= width;
    widest = iree_max(widest, width);
  }
  // Joining the complete snapshot costs one operation. Rebuilding a window
  // needs both a transfer and a selection for each packet before the join.
  const uint32_t packets = LOOM_VECTOR_PACKET_STATIC_OP_LIMIT - 1u;
  uint32_t minimum_width =
      iree_max((lane_count - 1u) / packets, (widest - 1u) / (packets / 2u)) +
      1u;
  // A balanced tuple already forms pairs of neighboring packets. Allow a
  // window to reuse a pair. Regrouping more packets across the entire
  // tuple can cost another join at each use.
  const uint32_t pair_width = (widest - 1u) / 2u + 1u;
  if (!remaining && minimum_width < pair_width) {
    const uint32_t transfers =
        packets - iree_min(packets - 1u, value->use_count);
    const uint32_t grouped_width = (lane_count - 1u) / transfers + 1u;
    minimum_width =
        iree_max(minimum_width, iree_min(pair_width, grouped_width));
  }
  return (loom_vector_packet_window_demand_t){
      .minimum_width = minimum_width,
      .full_window_width = remaining ? 0 : widest,
  };
}

// Advances through the retained tuple in lane order. For a multi-level
// concat tree each piece must occupy an aligned subtree. For example,
// a four-lane window over 1 + 2 + 1 lanes needs two pairs, never a triple.
typedef struct loom_vector_packet_window_t {
  // Next exact scalar or vector component, or regular snapshot packet.
  const loom_value_fact_vector_partition_component_t* component;
  // First unconsumed lane within that component.
  uint32_t offset;
  // Number of lanes already contributed to the output.
  uint32_t position;
  // Take whole fragments when one window or an unequal pair is native.
  bool native_widths;
} loom_vector_packet_window_t;

static uint32_t loom_vector_packet_window_take(
    loom_vector_packet_window_t* window, uint32_t lane_count) {
  const uint32_t available =
      iree_min(window->component->lane_count - window->offset,
               lane_count - window->position);
  uint32_t width = available;
  if (!window->native_widths) {
    int exponent = iree_math_floor_log2_u64(available);
    if (window->position != 0) {
      exponent = iree_min(exponent,
                          iree_math_count_trailing_zeros_u32(window->position));
    }
    width = 1u << exponent;
  }
  window->position += width;
  window->offset += width;
  if (window->offset == window->component->lane_count) {
    ++window->component;
    window->offset = 0;
  }
  return width;
}

static iree_status_t loom_vector_packet_window_emit(
    loom_builder_t* builder, loom_vector_packet_window_t window,
    loom_type_t result_type, loom_location_id_t location,
    loom_value_id_t* out_result) {
  const uint32_t lane_count = loom_type_dim_static_size_at(result_type, 0);
  // Each set bit of the position holds one complete subtree of that width.
  // Fold equal neighbors immediately and join the short suffix right to left.
  loom_value_id_t pieces[32];
  uint32_t depth = 0;
  while (window.position < lane_count) {
    const loom_value_fact_vector_partition_component_t component =
        *window.component;
    const int64_t offset = window.offset;
    const uint32_t width = loom_vector_packet_window_take(&window, lane_count);
    loom_value_id_t value = component.value;
    if (offset != 0 || width != component.lane_count) {
      loom_op_t* slice = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_slice_build(
          builder, value, NULL, 0, &offset, 1,
          loom_vector_packet_type(result_type, width), location, &slice));
      value = loom_vector_slice_result(slice);
    } else if (width == 1 && loom_type_is_scalar(loom_module_value_type(
                                 builder->module, value))) {
      loom_op_t* splat = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_splat_build(
          builder, value, loom_vector_packet_type(result_type, 1), location,
          &splat));
      value = loom_vector_splat_result(splat);
    }
    uint32_t joined = width;
    while (depth &&
           (window.position == lane_count || (window.position & joined) == 0)) {
      const loom_value_id_t left = pieces[--depth];
      joined += loom_type_dim_static_size_at(
          loom_module_value_type(builder->module, left), 0);
      const loom_value_id_t pair[] = {left, value};
      loom_op_t* concat = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_concat_build(
          builder, 0, pair, 2, loom_vector_packet_type(result_type, joined),
          location, &concat));
      value = loom_vector_concat_result(concat);
    }
    pieces[depth++] = value;
  }
  *out_result = pieces[0];
  return iree_ok_status();
}

iree_status_t loom_vector_packet_materialize_partition_slice(
    loom_target_legalization_context_t* context,
    loom_value_fact_vector_partition_t partition, uint32_t lane_offset,
    loom_type_t result_type, uint32_t piece_limit, loom_location_id_t location,
    loom_value_id_t* out_result) {
  const uint32_t lane_count = loom_type_dim_static_size_at(result_type, 0);
  partition = loom_value_fact_vector_partition_for_slice(partition, lane_offset,
                                                         lane_count);
  loom_vector_packet_window_t window = {0};
  if (partition.snapshot_lane_count) {
    window.component = partition.snapshot_components +
                       lane_offset / partition.snapshot_lane_count;
    window.offset = lane_offset % partition.snapshot_lane_count;
  } else {
    // Only the bounded exact tuple can be irregular. Its components already
    // account for nested concatenations and shape-only aliases.
    window.component = partition.components;
    window.offset = lane_offset;
    while (window.offset >= window.component->lane_count) {
      window.offset -= window.component->lane_count;
      ++window.component;
    }
  }
  // A suffix and prefix need no intermediate carrier. For example, a
  // target with native triples can slice four lanes as 3 + 1 directly.
  const uint32_t first = window.component->lane_count - window.offset;
  if (first >= lane_count) {
    // A slice inside a native register can still have a non-native width.
    window.native_widths =
        (window.offset == 0 && first == lane_count) ||
        !context->vector_packet_policy ||
        !loom_vector_component_splits_tail(context->vector_packet_policy);
  } else if (lane_count - first <= window.component[1].lane_count &&
             first != lane_count - first) {
    window.native_widths =
        loom_target_legalization_has_source_vector_carrier(
            context, loom_vector_packet_type(result_type, first),
            LOOM_VALUE_ID_INVALID) &&
        loom_target_legalization_has_source_vector_carrier(
            context, loom_vector_packet_type(result_type, lane_count - first),
            LOOM_VALUE_ID_INVALID);
  }
  // Even one leaf per lane is within budget for small windows.
  // Preflight larger ones before emitting any operations.
  if (lane_count > piece_limit) {
    loom_vector_packet_window_t probe = window;
    for (uint32_t i = 0; i < piece_limit && probe.position < lane_count; ++i) {
      loom_vector_packet_window_take(&probe, lane_count);
    }
    if (probe.position != lane_count) {
      *out_result = LOOM_VALUE_ID_INVALID;
      return iree_ok_status();
    }
  }

  return loom_vector_packet_window_emit(&context->rewriter->builder, window,
                                        result_type, location, out_result);
}

// The aligned group containing a window can be too wide to index even
// when each input and the entire result fit. Project each output packet
// from a single captured input or a pair of adjacent register fragments.
iree_status_t loom_vector_legalize_indexed_slice(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT};
  const loom_type_t type =
      loom_module_value_type(context->module, loom_vector_slice_result(op));
  if (loom_type_rank(type) != 1 || !loom_type_is_all_static(type) ||
      type.encoding_id != 0 || loom_vector_slice_offsets(op).count) {
    return iree_ok_status();
  }
  const loom_value_fact_vector_partition_t partition =
      loom_value_fact_table_query_vector_partition(
          context->fact_table, loom_vector_slice_source(op));
  // Retain individual inputs even if the coarsest snapshot contains
  // concatenations that the target cannot index.
  const uint32_t input_width = partition.regular_lane_count
                                   ? partition.regular_lane_count
                                   : partition.snapshot_lane_count;
  if (!input_width) {
    return iree_ok_status();
  }
  const uint32_t offset = loom_vector_slice_static_offsets(op).i64_array[0];
  const uint32_t length = loom_type_dim_static_size_at(type, 0);
  const uint32_t first_lane = offset % input_width;
  if (length <= input_width - first_lane) {
    return iree_ok_status();
  }
  // Keep selections within one indexable group intact. An accumulator
  // may support a larger group for word lanes than for byte lanes.
  const loom_target_vector_packet_policy_t* policy =
      context->vector_packet_policy;
  const int32_t bits = loom_vector_packet_element_bit_count(
      policy, loom_type_element_type(type));
  if (bits <= 0) {
    return iree_ok_status();
  }
  uint32_t capacity = policy->maximum_indexed_bit_count / (uint32_t)bits;
  while (capacity >= input_width &&
         !loom_target_legalization_has_source_vector_carrier(
             context, loom_vector_packet_type(type, capacity),
             LOOM_VALUE_ID_INVALID)) {
    capacity /= 2;
  }
  if (capacity < input_width || length <= capacity - offset % capacity) {
    return iree_ok_status();
  }
  const uint32_t width =
      first_lane ? iree_min(input_width, capacity / 2u) : input_width;
  const uint32_t count = (length - 1u) / width + 1u;
  const uint32_t crossings =
      first_lane ? (first_lane + length - 1u) / input_width : 0u;
  // A crossing adds a register pair and, for larger inputs, two selections
  // of its halves. Reserve one selection per result and the final tuple.
  const uint64_t operation_count =
      count + (uint64_t)crossings * (input_width == width ? 1u : 3u) + 1u;
  if (operation_count > LOOM_VECTOR_PACKET_STATIC_OP_LIMIT) {
    return iree_ok_status();
  }

  const loom_value_fact_vector_partition_component_t* components =
      partition.regular_lane_count ? partition.components
                                   : partition.snapshot_components;
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_value_id_t pieces[LOOM_VECTOR_PACKET_STATIC_OP_LIMIT];
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t start = offset + i * width;
    const uint32_t lanes = iree_min(length - i * width, width);
    const uint32_t lane = start % input_width;
    const uint32_t available = input_width - lane;
    // A contained selection names its source directly. For a crossing,
    // join complete neighbors first so a register shift can extract the
    // result. A short final input contributes only its remaining lanes.
    const uint32_t shift = lanes > available ? width - available : 0;
    const loom_vector_packet_window_t window = {
        .component = components + start / input_width,
        .offset = lane - shift,
        .native_widths = true,
    };
    const uint32_t extent =
        shift ? width + iree_min(width, window.component[1].lane_count) : lanes;
    IREE_RETURN_IF_ERROR(loom_vector_packet_window_emit(
        builder, window, loom_vector_packet_type(type, extent), op->location,
        &pieces[i]));
    if (shift) {
      const int64_t begin = shift;
      loom_op_t* slice = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_slice_build(
          builder, pieces[i], NULL, 0, &begin, 1,
          loom_vector_packet_type(type, lanes), op->location, &slice));
      pieces[i] = loom_vector_slice_result(slice);
    }
  }
  loom_value_id_t replacement = pieces[0];
  if (count > 1) {
    loom_op_t* joined = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_concat_build(builder, 0, pieces, count,
                                                  type, op->location, &joined));
    replacement = loom_vector_concat_result(joined);
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  return iree_ok_status();
}
