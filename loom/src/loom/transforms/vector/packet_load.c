// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/packet_load.h"

#include <string.h>

#include "iree/base/internal/math.h"
#include "loom/ir/module.h"
#include "loom/ops/vector/memory.h"
#include "loom/ops/vector/ops.h"
#include "loom/transforms/vector/packet_legalization.h"
#include "loom/transforms/vector/packet_materialization.h"
#include "loom/transforms/vector/packet_window.h"
#include "loom/util/fact_vector_partition.h"

static iree_status_t loom_vector_packet_exact_memory_load_plan(
    loom_target_legalization_context_t* context, const loom_op_t* load_op,
    const loom_target_vector_packet_policy_t* policy, loom_type_t vector_type,
    const loom_vector_packet_shape_t* shape,
    loom_vector_packet_load_partition_t partition, uint32_t* lane_counts,
    uint32_t* out_component_count, uint32_t* out_scalar_lane_count,
    uint32_t* out_split_tail_start) {
  *out_component_count = 0;
  const bool keep_singleton =
      loom_vector_packet_keeps_singleton(policy, vector_type);
  uint32_t vector_count = 0;
  uint32_t scalar_count = 0;
  uint32_t full_packet_count = 0;
  uint32_t remaining_lane_count = shape->lane_count;
  while (remaining_lane_count != 0) {
    uint32_t packet_lane_count =
        partition == LOOM_VECTOR_PACKET_LOAD_COMPONENT
            ? loom_vector_component_packet_width(policy, remaining_lane_count,
                                                 shape->chunk_lane_count)
            : iree_min(remaining_lane_count, shape->chunk_lane_count);
    IREE_RETURN_IF_ERROR(loom_vector_packet_memory_chunk_lane_count_select(
        context, load_op, policy, vector_type, packet_lane_count,
        &packet_lane_count));
    if (packet_lane_count <= 1u && !keep_singleton) {
      // Leave scalar-only loads to ordinary legalization.
      if (vector_count == 0 ||
          remaining_lane_count >
              LOOM_VECTOR_PACKET_STATIC_OP_LIMIT - vector_count) {
        return iree_ok_status();
      }
      lane_counts[vector_count] = 0;
      scalar_count = remaining_lane_count;
      break;
    }
    // A vector-only element needs an admitted transfer even for its last lane.
    if (packet_lane_count == 0) {
      return iree_ok_status();
    }
    // All full packets project the same authored load to the same width.
    // Query it once and select the shorter transfers separately.
    uint32_t run_count = 1u;
    if (packet_lane_count == shape->chunk_lane_count) {
      full_packet_count = remaining_lane_count / packet_lane_count;
      run_count = full_packet_count;
    }
    if (run_count > LOOM_VECTOR_PACKET_STATIC_OP_LIMIT - vector_count) {
      return iree_ok_status();
    }
    for (uint32_t i = 0; i < run_count; ++i) {
      lane_counts[vector_count++] = packet_lane_count;
    }
    remaining_lane_count -= run_count * packet_lane_count;
  }

  // Scalar reads contribute one from_elements to the concatenation but
  // remain separate components of the expanded value fact.
  const uint32_t component_count = vector_count + (scalar_count != 0);
  const uint32_t split_tail_start =
      component_count > full_packet_count + 1u ? full_packet_count : 0;
  const uint32_t operation_count = component_count + scalar_count +
                                   (component_count > 1u) +
                                   (split_tail_start != 0);
  if (vector_count + scalar_count >
          LOOM_VALUE_FACT_VECTOR_PARTITION_EXPANSION_LIMIT ||
      operation_count > LOOM_VECTOR_PACKET_STATIC_OP_LIMIT) {
    return iree_ok_status();
  }
  *out_component_count = component_count;
  *out_scalar_lane_count = scalar_count;
  *out_split_tail_start = split_tail_start;
  return iree_ok_status();
}

iree_status_t loom_vector_packet_load_plan_allocate(
    loom_target_legalization_context_t* context, loom_op_t* source_op,
    const loom_target_vector_packet_policy_t* policy, loom_type_t vector_type,
    const loom_vector_packet_memory_t* memory,
    const loom_vector_packet_shape_t* shape,
    loom_vector_packet_load_partition_t partition,
    loom_vector_packet_load_plan_t** out_plan) {
  *out_plan = NULL;
  uint32_t lane_counts[LOOM_VECTOR_PACKET_STATIC_OP_LIMIT];
  uint32_t component_count = shape->chunk_count;
  uint32_t scalar_lane_count = 0;
  uint32_t split_tail_start = 0;
  const bool regular = partition == LOOM_VECTOR_PACKET_LOAD_REGULAR ||
                       partition == LOOM_VECTOR_PACKET_LOAD_GROUPED;
  if (!regular) {
    IREE_RETURN_IF_ERROR(loom_vector_packet_exact_memory_load_plan(
        context, source_op, policy, vector_type, shape, partition, lane_counts,
        &component_count, &scalar_lane_count, &split_tail_start));
    if (component_count == 0) {
      return iree_ok_status();
    }
  } else if (loom_vector_packet_is_scalar_lane(policy, vector_type,
                                               shape->chunk_lane_count)) {
    component_count = 1u;
    scalar_lane_count = shape->lane_count;
  } else if (loom_vector_packet_is_scalar_lane(
                 policy, vector_type,
                 shape->lane_count % shape->chunk_lane_count)) {
    scalar_lane_count = 1u;
  }

  iree_host_size_t allocation_size = 0;
  iree_host_size_t lane_counts_offset = 0;
  iree_host_size_t components_offset = 0;
  iree_host_size_t scalar_values_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(loom_vector_packet_load_plan_t), &allocation_size,
      IREE_STRUCT_FIELD(component_count, uint32_t, &lane_counts_offset),
      IREE_STRUCT_FIELD(component_count, loom_value_id_t, &components_offset),
      IREE_STRUCT_FIELD(scalar_lane_count, loom_value_id_t,
                        &scalar_values_offset)));
  loom_vector_packet_load_plan_t* plan = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(context->arena, allocation_size, (void**)&plan));
  uint32_t* retained_lane_counts =
      (uint32_t*)((uint8_t*)plan + lane_counts_offset);
  *plan = (loom_vector_packet_load_plan_t){
      .source_op = source_op,
      .split_tail_start = split_tail_start,
      .vector_type = vector_type,
      .memory = *memory,
      .component_count = component_count,
      .scalar_lane_count = scalar_lane_count,
      .grouped_component_count =
          partition == LOOM_VECTOR_PACKET_LOAD_GROUPED
              ? component_count -
                    component_count % LOOM_VECTOR_PACKET_TRANSFER_GROUP_LIMIT
              : 0,
      .lane_counts = retained_lane_counts,
      .components = (loom_value_id_t*)((uint8_t*)plan + components_offset),
      .scalar_values =
          (loom_value_id_t*)((uint8_t*)plan + scalar_values_offset),
  };
  if (!regular) {
    memcpy(retained_lane_counts, lane_counts,
           component_count * sizeof(*lane_counts));
  } else {
    for (uint32_t i = 0; i < component_count; ++i) {
      retained_lane_counts[i] =
          iree_min(shape->lane_count - i * shape->chunk_lane_count,
                   shape->chunk_lane_count);
    }
    if (scalar_lane_count != 0) {
      retained_lane_counts[component_count - 1u] = 0;
    }
  }
  *out_plan = plan;
  return iree_ok_status();
}

// Fixed windows are all captured at the original read, even when their
// consumers sit in different blocks. Volatile reads observe the whole value.
static uint32_t loom_vector_packet_load_window_minimum_width(
    const loom_module_t* module, const loom_op_t* load) {
  if (iree_any_bit_set(loom_vector_load_memory_flags(load),
                       LOOM_MEMORY_ACCESS_FLAG_VOLATILE)) {
    return 0;
  }
  return loom_vector_packet_shared_window_demand(
             module, loom_vector_load_result(load), /*consumer_block=*/NULL)
      .minimum_width;
}

iree_status_t loom_vector_packet_load_plan_select(
    loom_target_legalization_context_t* context, loom_op_t* op,
    const loom_target_vector_packet_policy_t* policy,
    uint32_t maximum_lane_count, loom_vector_packet_load_partition_t partition,
    loom_vector_packet_load_selection_t* out_selection) {
  out_selection->memory.address.view = LOOM_VALUE_ID_INVALID;
  out_selection->plan = NULL;

  loom_vector_memory_footprint_t footprint = {0};
  if (!loom_vector_memory_footprint_describe(
          loom_vector_packet_fact_context(context), context->module, op,
          &footprint) ||
      footprint.kind != LOOM_VECTOR_MEMORY_FOOTPRINT_DENSE) {
    return iree_ok_status();
  }
  loom_vector_packet_shape_t shape = {0};
  if (!loom_vector_packet_shape_from_type(context, policy,
                                          footprint.vector_type, &shape)) {
    uint32_t lane_count = 0;
    if (maximum_lane_count == 0 ||
        !loom_vector_packet_static_lane_count(footprint.vector_type,
                                              &lane_count) ||
        maximum_lane_count >= lane_count) {
      return iree_ok_status();
    }
    shape = (loom_vector_packet_shape_t){
        .lane_count = lane_count,
        .chunk_lane_count = maximum_lane_count,
        .chunk_count = (lane_count - 1u) / maximum_lane_count + 1u,
    };
  } else if (maximum_lane_count != 0 &&
             maximum_lane_count < shape.chunk_lane_count) {
    shape.chunk_lane_count = maximum_lane_count;
    shape.chunk_count = (shape.lane_count - 1u) / shape.chunk_lane_count + 1u;
  }
  const uint32_t preferred_width = shape.chunk_lane_count;
  loom_vector_packet_memory_support_t support;
  IREE_RETURN_IF_ERROR(loom_vector_packet_memory_shape_constrain(
      context, op, policy, footprint.vector_type, &shape, &support));
  if (support == LOOM_VECTOR_PACKET_MEMORY_UNSUPPORTED ||
      (partition == LOOM_VECTOR_PACKET_LOAD_NATIVE &&
       support != LOOM_VECTOR_PACKET_MEMORY_NATIVE) ||
      !loom_vector_packet_memory_select(context->module, op, &footprint,
                                        shape.lane_count,
                                        &out_selection->memory)) {
    return iree_ok_status();
  }

  // A producer can fit while rebuilding one of its consumers cannot.
  // Keep a register-only snapshot intact whenever an exact plan exists.
  const uint32_t minimum_width =
      partition == LOOM_VECTOR_PACKET_LOAD_MEMORY
          ? loom_vector_packet_load_window_minimum_width(context->module, op)
          : 0;
  if (minimum_width > preferred_width &&
      loom_vector_packet_private_staging_allowed(policy)) {
    return iree_ok_status();
  }
  if (partition == LOOM_VECTOR_PACKET_LOAD_GROUPED &&
      (support != LOOM_VECTOR_PACKET_MEMORY_NATIVE ||
       iree_any_bit_set(loom_vector_load_memory_flags(op),
                        LOOM_MEMORY_ACCESS_FLAG_VOLATILE))) {
    partition = LOOM_VECTOR_PACKET_LOAD_REGULAR;
  }
  IREE_RETURN_IF_ERROR(loom_vector_packet_load_plan_allocate(
      context, op, policy, footprint.vector_type, &out_selection->memory,
      &shape, partition, &out_selection->plan));
  if (!minimum_width) {
    out_selection->memory.address.view = LOOM_VALUE_ID_INVALID;
  }
  return iree_ok_status();
}

// Advances the shared origin for a packet, residual lane, or canonical slice.
IREE_ATTRIBUTE_NOINLINE static iree_status_t loom_vector_packet_read_window(
    loom_builder_t* builder, const loom_op_t* load,
    const loom_vector_packet_memory_t* memory, uint32_t lane_offset,
    loom_type_t type, loom_value_id_t* out_value) {
  loom_vector_packet_memory_t window = *memory;
  IREE_RETURN_IF_ERROR(loom_vector_packet_advance_address(
      builder, load->location, lane_offset, LOOM_VALUE_ID_INVALID,
      &window.address));
  return loom_vector_packet_read(builder, &window,
                                 loom_vector_load_memory_flags(load), type,
                                 load->location, out_value);
}

iree_status_t loom_vector_packet_load_plan_emit(
    loom_target_legalization_context_t* context,
    loom_vector_packet_load_plan_t* plan) {
  loom_op_t* load_op = plan->source_op;
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, load_op);
  loom_value_id_t* components = plan->components;
  loom_value_id_t* scalar_tail = plan->scalar_values;
  uint32_t component_count = plan->component_count;
  uint32_t lane_offset = 0;
  for (uint32_t i = 0; i < component_count; ++i) {
    // Issue the first consumed packet last in each group. On an ordered
    // load queue its wait also retires the other reads in the group. Keep
    // the logical tuple in lane order for both packed and split consumers.
    uint32_t index = i;
    uint32_t offset = lane_offset;
    if (index < plan->grouped_component_count) {
      const uint32_t group = LOOM_VECTOR_PACKET_TRANSFER_GROUP_LIMIT;
      index = (i / group) * group + (group - 1u - i % group);
      offset = index * plan->lane_counts[0];
    }
    const uint32_t packet_lane_count = plan->lane_counts[index];
    if (packet_lane_count == 0) {
      const loom_type_t scalar_type =
          loom_type_scalar(loom_type_element_type(plan->vector_type));
      for (uint32_t lane = 0; lane < plan->scalar_lane_count; ++lane) {
        IREE_RETURN_IF_ERROR(loom_vector_packet_read_window(
            builder, load_op, &plan->memory, offset + lane, scalar_type,
            &scalar_tail[lane]));
      }
      const loom_type_t tail_type =
          loom_vector_packet_type(plan->vector_type, plan->scalar_lane_count);
      loom_op_t* tail_op = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_from_elements_build(
          builder, scalar_tail, plan->scalar_lane_count, tail_type,
          load_op->location, &tail_op));
      components[index] = loom_vector_from_elements_result(tail_op);
      lane_offset += plan->scalar_lane_count;
      continue;
    }

    IREE_RETURN_IF_ERROR(loom_vector_packet_read_window(
        builder, load_op, &plan->memory, offset,
        loom_vector_packet_type(plan->vector_type, packet_lane_count),
        &components[index]));
    lane_offset += packet_lane_count;
  }

  // Keep the terminal packet intact before balancing the concatenation.
  // Otherwise a consumer of that packet may straddle two branches and
  // require the whole snapshot, even if it exceeds the target register size.
  const uint32_t tail = plan->split_tail_start;
  if (tail) {
    const uint32_t tail_lanes =
        (uint32_t)loom_type_dim_static_size_at(plan->vector_type, 0) -
        tail * plan->lane_counts[0];
    loom_op_t* suffix = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_concat_build(
        builder, /*axis=*/0, components + tail, component_count - tail,
        loom_vector_packet_type(plan->vector_type, tail_lanes),
        load_op->location, &suffix));
    components[tail] = loom_vector_concat_result(suffix);
    component_count = tail + 1u;
  }
  loom_value_id_t replacement = components[0];
  if (component_count > 1) {
    loom_op_t* concat_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_concat_build(
        builder, /*axis=*/0, components, component_count, plan->vector_type,
        load_op->location, &concat_op));
    replacement = loom_vector_concat_result(concat_op);
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_copy_value_name(
      rewriter, loom_vector_load_result(load_op), replacement));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, load_op,
                                                  &replacement, 1);
}

static loom_op_t* loom_vector_packet_load_window(
    loom_target_legalization_context_t* context, loom_op_t* op) {
  loom_op_t* slice = loom_vector_memory_load_projection(context->module, op);
  if (!slice || !loom_vector_slice_isa(slice) ||
      loom_vector_slice_offsets(slice).count != 0 ||
      loom_vector_slice_static_offsets(slice).count != 1) {
    return NULL;
  }
  return slice;
}

// Selection proved that the origin can advance through the entire rank-one
// read. All offsets are fixed, so even windows used after an aliasing write
// or inside a nested region can be read at the original observation point.
IREE_ATTRIBUTE_COLD static iree_status_t
loom_vector_packet_capture_load_windows(
    loom_rewriter_t* rewriter, loom_op_t* load,
    const loom_vector_packet_memory_t* memory, bool* out_rewritten) {
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, load);
  const loom_value_id_t source = loom_vector_load_result(load);
  uint32_t count = loom_module_value(rewriter->module, source)->use_count;
  while (count) {
    // Erasing a slice removes its use. Consume the tail so that no other
    // operand needs a new use index.
    const loom_value_t* value = loom_module_value(rewriter->module, source);
    loom_op_t* slice = loom_use_user_op(loom_value_uses(value)[--count]);
    const uint32_t offset =
        (uint32_t)loom_vector_slice_static_offsets(slice).i64_array[0];
    const loom_value_id_t result = loom_vector_slice_result(slice);
    const loom_type_t type = loom_module_value_type(rewriter->module, result);
    loom_value_id_t replacement;
    IREE_RETURN_IF_ERROR(loom_vector_packet_read_window(
        builder, load, memory, offset, type, &replacement));
    IREE_RETURN_IF_ERROR(
        loom_rewriter_copy_value_name(rewriter, result, replacement));
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_and_erase(
        rewriter, slice, &replacement, 1));
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, load));
  *out_rewritten = true;
  return iree_ok_status();
}

iree_status_t loom_vector_packet_project_deferred_load(
    loom_target_legalization_context_t* context, loom_op_t* op,
    bool* out_rewritten) {
  *out_rewritten = false;
  loom_op_t* slice = loom_vector_packet_load_window(context, op);
  const loom_target_vector_packet_policy_t* policy =
      context->vector_packet_policy;
  if (!slice) {
    const loom_value_t* value =
        loom_module_value(context->module, loom_vector_load_result(op));
    loom_vector_packet_shape_t shape;
    if (!loom_vector_packet_private_staging_allowed(policy) ||
        value->use_count < 2 ||
        !loom_vector_slice_isa(loom_use_user_op(loom_value_uses(value)[0])) ||
        !loom_vector_packet_shape_from_type(context, policy, value->type,
                                            &shape) ||
        shape.chunk_count < LOOM_VECTOR_PACKET_STATIC_OP_LIMIT / 2u ||
        loom_vector_packet_load_window_minimum_width(context->module, op) <=
            shape.chunk_lane_count) {
      return iree_ok_status();
    }
    loom_vector_memory_footprint_t footprint;
    loom_vector_packet_memory_t memory;
    if (!loom_vector_memory_footprint_describe(
            loom_vector_packet_fact_context(context), context->module, op,
            &footprint) ||
        footprint.kind != LOOM_VECTOR_MEMORY_FOOTPRINT_DENSE ||
        !loom_vector_packet_memory_select(context->module, op, &footprint,
                                          shape.lane_count, &memory)) {
      return iree_ok_status();
    }
    return loom_vector_packet_capture_load_windows(context->rewriter, op,
                                                   &memory, out_rewritten);
  }
  // A deferred window can require a read and selection per packet plus
  // the tuple joining them. Exposing a small input early can turn a
  // register snapshot into a private copy and loop. Keep that choice with
  // the consumer while the snapshot fits. Without staging the consumer
  // needs to see the actual input width to preserve it in registers.
  if (loom_vector_packet_private_staging_allowed(policy)) {
    const loom_type_t type = loom_module_value_type(
        context->module, loom_vector_slice_result(slice));
    loom_vector_packet_shape_t shape;
    if (!loom_vector_packet_shape_from_type(context, policy, type, &shape) ||
        shape.chunk_count <= (LOOM_VECTOR_PACKET_STATIC_OP_LIMIT - 1u) / 2u) {
      return iree_ok_status();
    }
  }
  return loom_vector_memory_project_load(context->rewriter, op, slice,
                                         out_rewritten);
}

iree_status_t loom_vector_packet_legalize_load(
    loom_target_legalization_context_t* context, loom_op_t* op,
    const loom_target_vector_packet_policy_t* policy,
    bool require_native_memory, bool* out_rewritten) {
  *out_rewritten = false;
  loom_vector_packet_load_selection_t selection;
  IREE_RETURN_IF_ERROR(loom_vector_packet_load_plan_select(
      context, op, policy, /*maximum_lane_count=*/0,
      require_native_memory ? LOOM_VECTOR_PACKET_LOAD_NATIVE
                            : LOOM_VECTOR_PACKET_LOAD_MEMORY,
      &selection));
  loom_vector_packet_load_plan_t* plan = selection.plan;
  loom_op_t* slice = loom_vector_packet_load_window(context, op);
  if (slice) {
    const uint64_t offset =
        loom_vector_slice_static_offsets(slice).i64_array[0];
    const uint64_t length = loom_type_dim_static_size_at(
        loom_module_value_type(context->module,
                               loom_vector_slice_result(slice)),
        0);
    // A prefix in one complete transfer needs no shift. Trimming it to
    // an irregular width can turn one read into several smaller reads.
    if (!plan && !offset && !iree_math_is_power_of_two_i64(length)) {
      const loom_type_t input =
          loom_module_value_type(context->module, loom_vector_load_result(op));
      uint32_t capacity = 0;
      if (loom_vector_packet_maximum_chunk_lane_count(policy, input,
                                                      &capacity) &&
          (uint64_t)loom_type_dim_static_size_at(input, 0) <= capacity) {
        return iree_ok_status();
      }
    }
    // Keep the last aligned packet intact for a short suffix. A shifted
    // origin would need to reassemble packets unless the target can index
    // a group of adjacent registers.
    const uint32_t width = plan ? plan->lane_counts[0] : 1;
    const bool project = offset % width ? !policy->maximum_indexed_bit_count
                                        : length % width == 0;
    if (project) {
      IREE_RETURN_IF_ERROR(loom_vector_memory_project_load(
          context->rewriter, op, slice, out_rewritten));
      if (*out_rewritten) {
        return iree_ok_status();
      }
    }
  }
  if (!plan) {
    if (selection.memory.address.view != LOOM_VALUE_ID_INVALID) {
      return loom_vector_packet_capture_load_windows(
          context->rewriter, op, &selection.memory, out_rewritten);
    }
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_vector_packet_load_plan_emit(context, plan));
  *out_rewritten = true;
  return iree_ok_status();
}
