// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string.h>

#include "iree/base/internal/math.h"
#include "loom/analysis/view_regions.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/memory.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/ops/view/reference.h"
#include "loom/transforms/vector/packet_legalization.h"
#include "loom/transforms/vector/packet_materialization.h"
#include "loom/transforms/vector/packet_plan.h"

static bool loom_vector_packet_footprints_match(
    const loom_vector_memory_footprint_t* left,
    const loom_vector_memory_footprint_t* right) {
  return left->view == right->view &&
         loom_type_equal(left->vector_type, right->vector_type) &&
         loom_attribute_equal(&left->static_indices, &right->static_indices) &&
         left->dynamic_indices.count == right->dynamic_indices.count &&
         (left->dynamic_indices.count == 0 ||
          memcmp(left->dynamic_indices.values, right->dynamic_indices.values,
                 left->dynamic_indices.count * sizeof(loom_value_id_t)) == 0);
}

static bool loom_vector_packet_views_are_nonconflicting(
    const loom_target_legalization_context_t* context, loom_value_id_t left,
    loom_value_id_t right) {
  loom_value_fact_view_reference_t left_reference = {0};
  loom_value_fact_view_reference_t right_reference = {0};
  if (!loom_value_facts_query_view_reference(
          &context->fact_table->context,
          loom_value_fact_table_lookup(context->fact_table, left),
          &left_reference) ||
      !loom_value_facts_query_view_reference(
          &context->fact_table->context,
          loom_value_fact_table_lookup(context->fact_table, right),
          &right_reference)) {
    return false;
  }
  if (loom_value_fact_reference_origins_are_disjoint(left_reference.origin,
                                                     right_reference.origin)) {
    return true;
  }
  if (loom_value_fact_restrict_accesses_are_independent(
          left_reference.restrict_access, right_reference.restrict_access)) {
    return true;
  }
  if (left_reference.root_value_id == LOOM_VALUE_ID_INVALID ||
      right_reference.root_value_id == LOOM_VALUE_ID_INVALID ||
      left_reference.root_value_id == right_reference.root_value_id) {
    return false;
  }
  return loom_view_memory_spaces_are_disjoint(left_reference.memory_space,
                                              right_reference.memory_space) ||
         (left_reference.alias_scope_id !=
              LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE &&
          right_reference.alias_scope_id !=
              LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE &&
          left_reference.alias_scope_id != right_reference.alias_scope_id);
}

// Contiguous rank-one accesses to the same dense view can have disjoint
// physical intervals even though they share an allocation. Sub-byte fields
// could still touch the same storage byte.
static bool loom_vector_packet_transfers_are_disjoint(
    const loom_target_legalization_context_t* context,
    const loom_vector_memory_footprint_t* left,
    const loom_vector_memory_footprint_t* right) {
  if (left->view != right->view) {
    return loom_vector_packet_views_are_nonconflicting(context, left->view,
                                                       right->view);
  }
  const int64_t zero = 0;
  int64_t left_start, right_start;
  if (left->vector_access.layout_kind != LOOM_VECTOR_MEMORY_LAYOUT_DENSE ||
      left->vector_access.static_element_byte_count <= 0 ||
      !loom_vector_memory_access_static_lane_element_offset(
          &left->vector_access, left->static_indices, &zero, 1, &left_start) ||
      !loom_vector_memory_access_static_lane_element_offset(
          &right->vector_access, right->static_indices, &zero, 1,
          &right_start)) {
    return false;
  }
  // Both intervals span the selected graph's logical lane count.
  const uint64_t distance = (uint64_t)iree_max(left_start, right_start) -
                            (uint64_t)iree_min(left_start, right_start);
  return distance >=
         (uint64_t)loom_type_dim_static_size_at(left->vector_type, 0);
}

static bool loom_vector_packet_store_can_interleave(
    const loom_vector_packetization_t* packetization,
    const loom_vector_memory_footprint_t* first,
    const loom_vector_memory_footprint_t* second) {
  const loom_target_legalization_context_t* context = packetization->context;
  if (second &&
      !loom_vector_packet_transfers_are_disjoint(context, first, second)) {
    return false;
  }
  for (uint32_t i = 0; i < packetization->value_count; ++i) {
    const loom_vector_packetized_value_t* value = &packetization->values[i];
    if (value->source_action != LOOM_VECTOR_PACKET_SOURCE_ACTION_MEMORY_LOAD) {
      continue;
    }
    const loom_op_t* op =
        loom_value_def_op(loom_module_value(context->module, value->source));
    loom_vector_memory_footprint_t load = {0};
    const bool described = loom_vector_memory_footprint_describe(
        loom_vector_packet_fact_context(context), context->module, op, &load);
    IREE_ASSERT_TRUE(described);
    if (!loom_vector_packet_footprints_match(&load, first) &&
        !loom_vector_packet_transfers_are_disjoint(context, &load, first)) {
      return false;
    }
    if (second && !loom_vector_packet_footprints_match(&load, second) &&
        !loom_vector_packet_transfers_are_disjoint(context, &load, second)) {
      return false;
    }
  }
  return true;
}

static iree_status_t loom_vector_packet_store_lane_count_is_supported(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    const loom_target_vector_packet_policy_t* policy,
    const loom_vector_memory_footprint_t* footprint, uint32_t store_lane_count,
    uint32_t lane_count, bool allow_narrow_transfers, bool* out_supported) {
  *out_supported = false;
  if (lane_count == 0 || lane_count > store_lane_count) {
    return iree_ok_status();
  }
  if (loom_vector_packet_is_scalar_lane(policy, footprint->vector_type,
                                        lane_count)) {
    *out_supported = true;
    return iree_ok_status();
  }

  const loom_type_t packet_type =
      loom_vector_packet_type(footprint->vector_type, lane_count);
  if (!loom_target_legalization_has_source_vector_carrier(
          context, packet_type, LOOM_VALUE_ID_INVALID)) {
    return iree_ok_status();
  }
  const bool scalar_memory_for_compute = iree_any_bit_set(
      policy->flags,
      LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_SCALAR_MEMORY_FOR_COMPUTE);
  if (allow_narrow_transfers) {
    // Store legalization can split a computed packet without replaying its
    // producer at the memory instruction width.
    *out_supported = true;
    return iree_ok_status();
  }
  const loom_target_contract_vector_lane_projection_t projection = {
      .source_lane_count = store_lane_count,
      .projected_lane_count = lane_count,
  };
  loom_target_contract_query_result_t query_result =
      loom_target_contract_query_result_empty();
  IREE_RETURN_IF_ERROR(
      loom_target_legalization_query_contract_with_vector_lane_projection(
          context, op, projection, &query_result));
  if (query_result.outcome == LOOM_TARGET_CONTRACT_QUERY_LEGAL) {
    *out_supported = true;
    return iree_ok_status();
  }
  if (scalar_memory_for_compute ||
      query_result.outcome != LOOM_TARGET_CONTRACT_QUERY_UNHANDLED) {
    return iree_ok_status();
  }

  uint32_t selected_lane_count = 0;
  IREE_RETURN_IF_ERROR(loom_vector_packet_memory_chunk_lane_count_select(
      context, op, policy, footprint->vector_type, lane_count,
      &selected_lane_count));
  *out_supported = selected_lane_count == lane_count;
  return iree_ok_status();
}

iree_status_t loom_vector_packet_store_supports_partition(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    const loom_target_vector_packet_policy_t* policy, uint32_t lane_count,
    bool* out_supported) {
  *out_supported = false;
  loom_vector_memory_footprint_t footprint = {0};
  if (!loom_vector_memory_footprint_describe(
          loom_vector_packet_fact_context(context), context->module, op,
          &footprint) ||
      footprint.kind != LOOM_VECTOR_MEMORY_FOOTPRINT_DENSE) {
    return iree_ok_status();
  }
  loom_vector_memory_cache_policy_t cache_policy = {0};
  if (!loom_vector_memory_cache_policy_from_op(context->module, op,
                                               &cache_policy)) {
    return iree_ok_status();
  }
  uint32_t store_lane_count = 0;
  if (!loom_vector_packet_static_lane_count(footprint.vector_type,
                                            &store_lane_count)) {
    return iree_ok_status();
  }
  const loom_vector_packet_shape_t scalar_origin_shape = {
      .lane_count = store_lane_count,
      .chunk_lane_count = 1u,
      .chunk_count = store_lane_count,
  };
  if (!loom_vector_packet_memory_can_build_chunk_origins(
          context, &footprint, &scalar_origin_shape)) {
    return iree_ok_status();
  }
  if (loom_vector_packet_keeps_singleton(policy, footprint.vector_type)) {
    IREE_RETURN_IF_ERROR(loom_vector_packet_store_lane_count_is_supported(
        context, op, policy, &footprint, store_lane_count, 1u,
        /*allow_narrow_transfers=*/false, out_supported));
    if (*out_supported) {
      return iree_ok_status();
    }
  }
  const uint32_t tail = store_lane_count % lane_count;
  // An uneven component may own the store only when its full packets and
  // tail are all vector transfers. Otherwise the store planner can choose a
  // wider prefix and handle the remaining scalar lanes at the end.
  if (tail == 1) {
    return iree_ok_status();
  }
  const bool allow_narrow_transfers =
      tail == 0 &&
      iree_any_bit_set(
          policy->flags,
          LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_SCALAR_MEMORY_FOR_COMPUTE);
  IREE_RETURN_IF_ERROR(loom_vector_packet_store_lane_count_is_supported(
      context, op, policy, &footprint, store_lane_count, lane_count,
      allow_narrow_transfers, out_supported));
  if (*out_supported && tail != 0) {
    return loom_vector_packet_store_lane_count_is_supported(
        context, op, policy, &footprint, store_lane_count, tail,
        /*allow_narrow_transfers=*/false, out_supported);
  }
  return iree_ok_status();
}

// Stores an exact retained partition without rebuilding and re-slicing its
// logical aggregate. This is both the terminal consumer for mixed native and
// scalar load tails and the ownership boundary for packetized computations
// whose logical result already fits a target carrier.
static iree_status_t loom_vector_packet_legalize_partition_store(
    loom_target_legalization_context_t* context, loom_op_t* op,
    const loom_target_vector_packet_policy_t* policy,
    const loom_vector_memory_footprint_t* footprint,
    loom_vector_memory_cache_policy_t cache_policy,
    loom_value_fact_vector_partition_t partition, bool allow_narrow_transfers,
    bool* out_rewritten) {
  *out_rewritten = false;
  uint32_t store_lane_count = 0;
  if (partition.count == 0 ||
      !loom_vector_packet_static_lane_count(footprint->vector_type,
                                            &store_lane_count) ||
      partition.lane_count != store_lane_count) {
    return iree_ok_status();
  }
  // Partition components begin at a subset of scalar lane origins. Proving the
  // final scalar origin representable proves every component origin without
  // assuming that the partition has a regular packet width.
  const loom_vector_packet_shape_t scalar_origin_shape = {
      .lane_count = store_lane_count,
      .chunk_lane_count = 1u,
      .chunk_count = store_lane_count,
  };
  if (!loom_vector_packet_memory_can_build_chunk_origins(
          context, footprint, &scalar_origin_shape)) {
    return iree_ok_status();
  }

  iree_host_size_t operation_count = partition.count;
  if (footprint->static_indices.count != 0 &&
      footprint->static_indices
              .i64_array[footprint->static_indices.count - 1u] == INT64_MIN &&
      partition.count > 1) {
    iree_host_size_t origin_operation_count = 0;
    if (!iree_host_size_checked_mul(partition.count - 1u, 2u,
                                    &origin_operation_count) ||
        !iree_host_size_checked_add(operation_count, origin_operation_count,
                                    &operation_count)) {
      return iree_ok_status();
    }
  }
  if (operation_count > LOOM_VECTOR_PACKET_STATIC_OP_LIMIT) {
    return iree_ok_status();
  }

  const loom_type_t element_type =
      loom_type_scalar(loom_type_element_type(footprint->vector_type));
  uint32_t lane_offset = 0;
  for (uint32_t i = 0; i < partition.count; ++i) {
    const loom_value_fact_vector_partition_component_t component =
        partition.components[i];
    const loom_type_t component_type =
        loom_module_value_type(context->module, component.value);
    if (loom_type_is_scalar(component_type)) {
      if (component.lane_count != 1 ||
          !loom_type_equal(component_type, element_type)) {
        return iree_ok_status();
      }
    } else {
      uint32_t component_lane_count = 0;
      if (!loom_vector_packet_static_lane_count(component_type,
                                                &component_lane_count) ||
          component_lane_count != component.lane_count ||
          !loom_type_element_type_equals(component_type,
                                         footprint->vector_type)) {
        return iree_ok_status();
      }
      bool component_supported = false;
      IREE_RETURN_IF_ERROR(loom_vector_packet_store_lane_count_is_supported(
          context, op, policy, footprint, store_lane_count,
          component_lane_count, allow_narrow_transfers, &component_supported));
      if (!component_supported) {
        return iree_ok_status();
      }
    }
    if (lane_offset > store_lane_count ||
        component.lane_count > store_lane_count - lane_offset) {
      return iree_ok_status();
    }
    lane_offset += component.lane_count;
  }
  if (lane_offset != store_lane_count) {
    return iree_ok_status();
  }

  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_set_before(&rewriter->builder, op);
  lane_offset = 0;
  for (uint32_t i = 0; i < partition.count; ++i) {
    const loom_value_fact_vector_partition_component_t component =
        partition.components[i];
    const loom_type_t component_type =
        loom_module_value_type(context->module, component.value);
    const loom_value_id_t* dynamic_indices = NULL;
    iree_host_size_t dynamic_index_count = 0;
    const int64_t* static_indices = NULL;
    iree_host_size_t static_index_count = 0;
    bool origin_built = false;
    IREE_RETURN_IF_ERROR(loom_vector_packet_memory_build_chunk_origin(
        context, footprint->dynamic_indices, footprint->static_indices, op,
        lane_offset, &dynamic_indices, &dynamic_index_count, &static_indices,
        &static_index_count, &origin_built));
    IREE_ASSERT_TRUE(origin_built);
    if (loom_type_is_scalar(component_type)) {
      loom_op_t* store_op = NULL;
      IREE_RETURN_IF_ERROR(loom_view_store_build(
          &rewriter->builder, cache_policy.build_flags,
          loom_vector_store_memory_flags(op), component.value, footprint->view,
          dynamic_indices, dynamic_index_count, static_indices,
          static_index_count, cache_policy.cache_scope,
          cache_policy.cache_temporal, op->location, &store_op));
    } else {
      loom_op_t* store_op = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_store_build(
          &rewriter->builder, cache_policy.build_flags,
          loom_vector_store_memory_flags(op), component.value, footprint->view,
          dynamic_indices, dynamic_index_count, static_indices,
          static_index_count, cache_policy.cache_scope,
          cache_policy.cache_temporal, op->location, &store_op));
    }
    lane_offset += component.lane_count;
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, op));
  *out_rewritten = true;
  return iree_ok_status();
}

// Returns true when an exact partition already provides multiple vector
// packets. Terminal memory operations consume these producer-selected packets
// directly instead of rebuilding them at a wider memory-preferred shape. Pure
// scalar partitions stay on the ordinary packet path so targets can regroup
// their elements into native memory carriers.
static bool loom_vector_packet_partition_has_vector_packets(
    const loom_module_t* module, loom_value_fact_vector_partition_t partition) {
  if (partition.count < 2) {
    return false;
  }
  for (uint32_t i = 0; i < partition.count; ++i) {
    if (loom_type_is_vector(
            loom_module_value_type(module, partition.components[i].value))) {
      return true;
    }
  }
  return false;
}

// Returns true when an exact partition exposes vector packets that the regular
// snapshot view cannot reproduce directly. These partitions are consumed only
// after the ordinary packet graph has enforced shared-snapshot staging.
static bool loom_vector_packet_partition_has_distinct_vector_packets(
    const loom_module_t* module, loom_value_fact_vector_partition_t partition) {
  if (!loom_vector_packet_partition_has_vector_packets(module, partition)) {
    return false;
  }
  if (partition.count != partition.snapshot_count) {
    return true;
  }
  for (uint32_t i = 0; i < partition.count; ++i) {
    if (partition.components[i].value !=
            partition.snapshot_components[i].value ||
        partition.components[i].lane_count !=
            partition.snapshot_components[i].lane_count) {
      return true;
    }
  }
  return false;
}

// Returns true when |root_op| is the only semantic consumer of |value_id|.
// Exact-only partitions have no regular snapshot to enter the packet graph,
// so direct consumption is limited to this ownership shape.
static bool loom_vector_packet_value_is_exclusive_to_op(
    const loom_module_t* module, loom_value_id_t value_id,
    const loom_op_t* root_op) {
  const loom_value_t* value = loom_module_value(module, value_id);
  if (!value || !loom_value_has_single_use(value) ||
      loom_value_has_attribute_uses(value) ||
      loom_module_value_has_type_uses(module, value_id)) {
    return false;
  }
  return loom_use_user_op(*loom_value_single_use(value)) == root_op;
}

typedef struct loom_vector_packet_destination_t {
  // Authored store, including its access flags and source location.
  loom_op_t* op;
  // Memory coordinates and logical vector consumed by the store.
  const loom_vector_memory_footprint_t* footprint;
  // Cache hints retained on every projected transfer.
  loom_vector_memory_cache_policy_t cache;
} loom_vector_packet_destination_t;

static iree_status_t loom_vector_packet_store_interval(
    loom_vector_packetization_t* packetization,
    const loom_vector_packet_destination_t* first,
    const loom_vector_packet_destination_t* second,
    const loom_vector_packet_slice_t* slice) {
  loom_vector_packetized_value_t* value = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_packet_materialize(
      packetization, first->footprint->value, slice, &value));
  IREE_RETURN_IF_ERROR(loom_vector_packet_store(packetization, first->footprint,
                                                slice, value->packet,
                                                first->cache, first->op));
  if (second) {
    value = loom_vector_packet_find(packetization, second->footprint->value);
    IREE_RETURN_IF_ERROR(
        loom_vector_packet_store(packetization, second->footprint, slice,
                                 value->packet, second->cache, second->op));
  }
  return iree_ok_status();
}

static iree_status_t loom_vector_packet_stream_stores(
    loom_vector_packetization_t* packetization,
    const loom_vector_packet_shape_t* shape,
    const loom_vector_packet_destination_t* first,
    const loom_vector_packet_destination_t* second, bool overlap_bitcasts,
    bool* out_rewritten) {
  loom_op_t* op = first->op;
  loom_rewriter_t* rewriter = packetization->context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  const uint32_t full_chunks = shape->lane_count / shape->chunk_lane_count;
  const uint32_t loop_lane_count = full_chunks * shape->chunk_lane_count;
  // Keep up to four independent transfers in a scheduling region. Each
  // packet adds a graph and a store, and each after the first also needs
  // a constant/add pair. Stay within the dynamic window budget and divide
  // the full packets evenly so the short suffix is unchanged.
  uint32_t loop_chunks = 1;
  if (overlap_bitcasts) {
    for (uint32_t group = LOOM_VECTOR_PACKET_TRANSFER_GROUP_LIMIT; group > 1;
         group >>= 1) {
      if (full_chunks % group == 0 &&
          packetization->value_count <=
              (LOOM_VECTOR_PACKET_DYNAMIC_WINDOW_OP_LIMIT + 2u) / group - 3u) {
        loop_chunks = group;
        break;
      }
    }
  }
  loom_op_t* lower_bound_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(
      builder, loom_attr_i64(0), index_type, op->location, &lower_bound_op));
  loom_op_t* upper_bound_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_index_constant_build(builder, loom_attr_i64(loop_lane_count),
                                index_type, op->location, &upper_bound_op));
  loom_op_t* step_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(
      builder, loom_attr_i64(loop_chunks * shape->chunk_lane_count), index_type,
      op->location, &step_op));
  loom_op_t* loop_op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_for_build(
      builder, /*build_flags=*/0, loom_index_constant_result(lower_bound_op),
      loom_index_constant_result(upper_bound_op),
      loom_index_constant_result(step_op), /*iter_args=*/NULL,
      /*iter_args_count=*/0, /*result_types=*/NULL, /*tied_results=*/NULL,
      /*tied_result_count=*/0,
      /*pipeline_depth=*/LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID,
      /*unroll_policy=*/0, /*unroll_schedule=*/0, op->location, &loop_op));

  loom_builder_ip_t saved_ip =
      loom_builder_enter_region(builder, loop_op, loom_scf_for_body(loop_op));
  const loom_value_id_t origin =
      loom_region_entry_arg_id(loom_scf_for_body(loop_op), 0);
  for (uint32_t chunk = 0; chunk < loop_chunks; ++chunk) {
    loom_vector_packet_slice_t loop_slice;
    IREE_RETURN_IF_ERROR(loom_vector_packet_build_dynamic_slice(
        builder, shape, origin, chunk, op->location, &loop_slice));
    IREE_RETURN_IF_ERROR(loom_vector_packet_store_interval(
        packetization, first, second, &loop_slice));
  }
  loom_op_t* yield_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scf_yield_build(builder, NULL, 0, op->location, &yield_op));
  loom_builder_restore(builder, saved_ip);

  if (loop_lane_count < shape->lane_count) {
    const loom_vector_packet_slice_t tail_slice = {
        .dynamic_lane_offset = LOOM_VALUE_ID_INVALID,
        .static_lane_offset = loop_lane_count,
        .lane_count = shape->lane_count - loop_lane_count,
    };
    IREE_RETURN_IF_ERROR(loom_vector_packet_store_interval(
        packetization, first, second, &tail_slice));
  }

  if (second) {
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, second->op));
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, op));
  IREE_RETURN_IF_ERROR(
      loom_vector_packet_erase_dead_sources(packetization, NULL));
  *out_rewritten = true;
  return iree_ok_status();
}

// A tuple can feed one expression or two consecutive stores. Interleave
// only if the entire computation moves together and every read and write
// retains its authored observation. Otherwise the producer owns its split.
static iree_status_t loom_vector_packet_try_stream_tuple(
    loom_vector_packetization_t* packetization,
    const loom_vector_packet_shape_t* shape,
    const loom_vector_packet_destination_t* first, bool* out_rewritten) {
  loom_target_legalization_context_t* context = packetization->context;
  if (loom_traits_have_observable_effects(
          loom_op_effective_traits(context->module, first->op))) {
    return iree_ok_status();
  }
  loom_op_t* next = first->op->next_op;
  if (!next || !loom_vector_store_isa(next) ||
      !loom_vector_packet_find(packetization, loom_vector_store_value(next))) {
    next = NULL;
  }
  if (!loom_vector_packet_tuple_is_exclusive(packetization, first->op, next)) {
    return iree_ok_status();
  }
  loom_vector_memory_footprint_t footprint;
  loom_vector_packet_destination_t second = {.op = next,
                                             .footprint = &footprint};
  if (next) {
    if (loom_traits_have_observable_effects(
            loom_op_effective_traits(context->module, next)) ||
        !loom_vector_memory_footprint_describe(
            loom_vector_packet_fact_context(context), context->module, next,
            &footprint) ||
        footprint.kind != LOOM_VECTOR_MEMORY_FOOTPRINT_DENSE ||
        !loom_vector_memory_cache_policy_from_op(context->module, next,
                                                 &second.cache) ||
        !loom_vector_packet_memory_can_build_chunk_origins(context, &footprint,
                                                           shape)) {
      return iree_ok_status();
    }
    loom_vector_packet_memory_support_t support;
    loom_vector_packet_shape_t selected = *shape;
    IREE_RETURN_IF_ERROR(loom_vector_packet_memory_shape_constrain(
        context, next, packetization->policy, footprint.vector_type, &selected,
        &support));
    if (support == LOOM_VECTOR_PACKET_MEMORY_UNSUPPORTED ||
        selected.chunk_lane_count != shape->chunk_lane_count) {
      return iree_ok_status();
    }
  }
  if (!loom_vector_packet_store_can_interleave(packetization, first->footprint,
                                               next ? &footprint : NULL)) {
    return iree_ok_status();
  }
  return loom_vector_packet_stream_stores(
      packetization, shape, first, next ? &second : NULL,
      /*overlap_bitcasts=*/false, out_rewritten);
}

// Project the original SSA snapshot at the store. Each packet adds just a
// slice and a store, independent of the size or effects of its producer.
static iree_status_t loom_vector_packet_store_captured_value(
    loom_vector_packetization_t* packetization,
    const loom_vector_packet_shape_t* shape,
    const loom_vector_packet_destination_t* destination, bool* out_rewritten) {
  loom_rewriter_t* rewriter = packetization->context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, destination->op);
  for (uint32_t chunk_index = 0; chunk_index < shape->chunk_count;
       ++chunk_index) {
    const uint32_t lane_offset = chunk_index * shape->chunk_lane_count;
    const loom_vector_packet_slice_t slice = {
        .dynamic_lane_offset = LOOM_VALUE_ID_INVALID,
        .static_lane_offset = lane_offset,
        .lane_count =
            iree_min(shape->lane_count - lane_offset, shape->chunk_lane_count),
    };
    const int64_t static_offset = lane_offset;
    const loom_type_t packet_type = loom_vector_packet_type(
        destination->footprint->vector_type, slice.lane_count);
    loom_op_t* slice_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_slice_build(
        builder, destination->footprint->value, /*offsets=*/NULL,
        /*offsets_count=*/0, &static_offset, /*static_offsets_count=*/1,
        packet_type, destination->op->location, &slice_op));
    IREE_RETURN_IF_ERROR(loom_vector_packet_store(
        packetization, destination->footprint, &slice,
        (loom_vector_packet_value_t){
            .vector = loom_vector_slice_result(slice_op),
            .scalar = LOOM_VALUE_ID_INVALID,
        },
        destination->cache, destination->op));
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, destination->op));
  *out_rewritten = true;
  return iree_ok_status();
}

// Count only full packets. The suffix is emitted once even in a loop.
static bool loom_vector_packet_prefix_fits(
    const loom_vector_packet_shape_t* shape, uint32_t groups) {
  return shape->lane_count <
         (groups * LOOM_VECTOR_PACKET_TRANSFER_GROUP_LIMIT + 1u) *
             shape->chunk_lane_count;
}

iree_status_t loom_vector_packet_legalize_store(
    loom_target_legalization_context_t* context, loom_op_t* op,
    const loom_target_vector_packet_policy_t* policy, bool* out_rewritten) {
  *out_rewritten = false;

  loom_vector_memory_footprint_t store_footprint = {0};
  if (!loom_vector_memory_footprint_describe(
          loom_vector_packet_fact_context(context), context->module, op,
          &store_footprint) ||
      store_footprint.kind != LOOM_VECTOR_MEMORY_FOOTPRINT_DENSE) {
    return iree_ok_status();
  }

  loom_vector_memory_cache_policy_t store_cache_policy = {0};
  if (!loom_vector_memory_cache_policy_from_op(context->module, op,
                                               &store_cache_policy)) {
    return iree_ok_status();
  }
  const loom_value_fact_vector_partition_t source_partition =
      loom_value_fact_table_query_vector_partition(
          context->rewriter->fact_table, store_footprint.value);
  const bool has_vector_packet_components =
      loom_vector_packet_partition_has_vector_packets(context->module,
                                                      source_partition);
  const bool scalar_memory_for_compute = iree_all_bits_set(
      policy->flags,
      LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_SCALAR_MEMORY_FOR_COMPUTE);
  const bool partition_has_computed_packets =
      iree_all_bits_set(source_partition.flags,
                        LOOM_VALUE_FACT_VECTOR_PARTITION_FLAG_COMPUTED_PACKETS);
  if (scalar_memory_for_compute && has_vector_packet_components &&
      !partition_has_computed_packets) {
    // A captured load can be stored in pieces when each piece selects an
    // actual vector transfer. Keep scalar-only copies with the normal fallback.
    return loom_vector_packet_legalize_partition_store(
        context, op, policy, &store_footprint, store_cache_policy,
        source_partition, /*allow_narrow_transfers=*/false, out_rewritten);
  }
  loom_vector_packet_shape_t shape = {0};
  bool requires_packet_shape = loom_vector_packet_shape_from_type(
      context, policy, store_footprint.vector_type, &shape);
  // When a legal native-width store opts into rewriting, consume an existing
  // packet tuple directly. An intact register can already be stored whole.
  if (requires_packet_shape && context->contract_query_result &&
      context->contract_query_result->outcome ==
          LOOM_TARGET_CONTRACT_QUERY_LEGAL) {
    uint32_t native_lane_count = 0;
    if (loom_vector_packet_maximum_chunk_lane_count(
            policy, store_footprint.vector_type, &native_lane_count) &&
        shape.lane_count <= native_lane_count) {
      requires_packet_shape = false;
    }
  }
  const bool allow_narrow_transfers =
      partition_has_computed_packets &&
      (scalar_memory_for_compute ||
       loom_vector_packet_keeps_singleton(policy, store_footprint.vector_type));
  if (has_vector_packet_components &&
      (!requires_packet_shape || allow_narrow_transfers)) {
    const loom_value_t* source_value =
        loom_module_value(context->module, store_footprint.value);
    loom_op_t* source_op = loom_value_is_block_arg(source_value)
                               ? NULL
                               : loom_value_def_op(source_value);
    IREE_RETURN_IF_ERROR(loom_vector_packet_legalize_partition_store(
        context, op, policy, &store_footprint, store_cache_policy,
        source_partition, allow_narrow_transfers, out_rewritten));
    if (*out_rewritten) {
      if (source_op != NULL) {
        bool erased = false;
        IREE_RETURN_IF_ERROR(
            loom_rewriter_erase_if_dead(context->rewriter, source_op, &erased));
      }
      return iree_ok_status();
    }
  }

  if (!requires_packet_shape) {
    return iree_ok_status();
  }
  loom_vector_packet_memory_support_t support;
  IREE_RETURN_IF_ERROR(loom_vector_packet_memory_shape_constrain(
      context, op, policy, store_footprint.vector_type, &shape, &support));
  if (support == LOOM_VECTOR_PACKET_MEMORY_UNSUPPORTED) {
    return iree_ok_status();
  }

  if (!loom_vector_packet_memory_can_build_chunk_origins(
          context, &store_footprint, &shape)) {
    return iree_ok_status();
  }

  loom_vector_packetization_t packetization = {0};
  loom_vector_packetization_initialize(context, policy, &packetization);
  packetization.selection_flags =
      LOOM_VECTOR_PACKET_SELECTION_FLAG_CAPTURE_NON_DECOMPOSABLE |
      LOOM_VECTOR_PACKET_SELECTION_FLAG_CONSUME_ALL_LANES;
  if (policy->maximum_indexed_bit_count) {
    const uint32_t bits = loom_vector_packet_element_bit_count(
        policy, loom_type_element_type(store_footprint.vector_type));
    if ((uint64_t)shape.lane_count * bits > policy->maximum_indexed_bit_count) {
      packetization.selection_flags |=
          LOOM_VECTOR_PACKET_SELECTION_FLAG_BOUNDED_LANES;
    }
    if (loom_vector_packet_prefix_fits(&shape, /*groups=*/2)) {
      packetization.selection_flags |=
          LOOM_VECTOR_PACKET_SELECTION_FLAG_STATIC_PREFIX;
    }
  }
  packetization.captured_value_location = op->location;
  const loom_vector_packet_destination_t destination = {
      .op = op, .footprint = &store_footprint, .cache = store_cache_policy};
  const bool bounded_slices =
      loom_vector_packet_static_operation_count_is_bounded(
          /*operations_per_chunk=*/2, &shape);
  if (scalar_memory_for_compute &&
      support == LOOM_VECTOR_PACKET_MEMORY_NATIVE && bounded_slices) {
    // A native store can consume slices of the original SSA value. Its
    // transfer width is independent of the graph that computed those lanes.
    return loom_vector_packet_store_captured_value(&packetization, &shape,
                                                   &destination, out_rewritten);
  }
  // Scalar memory legalization can consume the original register tuple.
  // For packet transfers the producer graph determines the cost of a
  // static store, including arithmetic on either side of a lane bitcast.
  const bool prefer_static_bitcasts = iree_any_bit_set(
      policy->flags,
      LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_STATIC_BITCAST_STORES);
  if (prefer_static_bitcasts && scalar_memory_for_compute) {
    packetization.selection_flags |=
        LOOM_VECTOR_PACKET_SELECTION_FLAG_CAPTURE_BITCASTS;
  }
  bool producer_selected = false;
  IREE_RETURN_IF_ERROR(loom_vector_packet_select_value_shape(
      &packetization, store_footprint.value, &shape, &producer_selected));
  if (scalar_memory_for_compute && !has_vector_packet_components &&
      (!producer_selected || !packetization.maximum_result_count)) {
    return iree_ok_status();
  }
  if (producer_selected) {
    IREE_RETURN_IF_ERROR(
        loom_vector_packet_classify_memory_loads(&packetization, op,
                                                 /*allow_streaming=*/true));
  }

  if (producer_selected &&
      !loom_vector_packet_can_materialize(&packetization, &shape)) {
    return iree_ok_status();
  }
  if (!producer_selected) {
    if (loom_vector_packet_partition_has_distinct_vector_packets(
            context->module, source_partition) &&
        source_partition.snapshot_count == 0 &&
        loom_vector_packet_value_is_exclusive_to_op(
            context->module, store_footprint.value, op)) {
      IREE_RETURN_IF_ERROR(loom_vector_packet_legalize_partition_store(
          context, op, policy, &store_footprint, store_cache_policy,
          source_partition, allow_narrow_transfers, out_rewritten));
      if (*out_rewritten) {
        return iree_ok_status();
      }
    }
    const loom_value_t* source_value =
        loom_module_value(context->module, store_footprint.value);
    if (!loom_value_is_block_arg(source_value)) {
      const loom_op_t* source_op = loom_value_def_op(source_value);
      loom_target_contract_query_result_t source_result =
          loom_target_contract_query_result_empty();
      IREE_RETURN_IF_ERROR(loom_target_legalization_query_contract(
          context, source_op, &source_result));
      if (source_result.outcome != LOOM_TARGET_CONTRACT_QUERY_LEGAL) {
        return iree_ok_status();
      }
    }
    if (!bounded_slices) {
      return iree_ok_status();
    }
    // A legal producer already owns its target snapshot. Producer
    // decomposition is only needed to stream oversized computations; native
    // memory packets can consume slices of a captured value without replaying
    // its reads.
    return loom_vector_packet_store_captured_value(&packetization, &shape,
                                                   &destination, out_rewritten);
  }
  if (packetization.maximum_result_count > 1) {
    return loom_vector_packet_try_stream_tuple(&packetization, &shape,
                                               &destination, out_rewritten);
  }
  bool source_reads_preserved = false;
  IREE_RETURN_IF_ERROR(loom_vector_packet_preserve_memory_loads(
      &packetization, &shape, &source_reads_preserved));
  if (source_reads_preserved) {
    *out_rewritten = true;
    return iree_ok_status();
  }
  if (packetization.can_stage_snapshots &&
      loom_vector_packet_shared_snapshot_requires_staging(&packetization,
                                                          &shape, op)) {
    IREE_RETURN_IF_ERROR(loom_vector_packet_canonicalize_snapshots(
        &packetization, &shape, /*dynamic_windows_only=*/false));
    *out_rewritten = true;
    return iree_ok_status();
  }

  const bool static_expansion_is_bounded =
      loom_vector_packet_static_expansion_is_bounded(&packetization, &shape);
  if (static_expansion_is_bounded &&
      loom_vector_packet_partition_has_distinct_vector_packets(
          context->module, source_partition)) {
    IREE_RETURN_IF_ERROR(loom_vector_packet_legalize_partition_store(
        context, op, policy, &store_footprint, store_cache_policy,
        source_partition, allow_narrow_transfers, out_rewritten));
    if (*out_rewritten) {
      IREE_RETURN_IF_ERROR(
          loom_vector_packet_erase_dead_sources(&packetization, NULL));
      return iree_ok_status();
    }
  }

  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const bool can_interleave = loom_vector_packet_store_can_interleave(
      &packetization, &store_footprint, NULL);
  const bool has_snapshots = loom_vector_packet_has_snapshots(&packetization);
  const bool has_captured_values =
      loom_vector_packet_has_captured_values(&packetization);
  const bool requires_static_slices =
      loom_vector_packet_requires_static_slices(&packetization);
  const bool overlap_bitcasts =
      prefer_static_bitcasts && packetization.contains_lane_bitcast;
  // A short native prefix leaves the independent transfers visible to
  // scheduling. Its partial tail is emitted once in either case.
  const bool short_native =
      iree_any_bit_set(packetization.selection_flags,
                       LOOM_VECTOR_PACKET_SELECTION_FLAG_STATIC_PREFIX) &&
      loom_vector_packet_prefix_fits(&shape, /*groups=*/2);
  const bool needs_snapshot = !can_interleave || has_snapshots ||
                              has_captured_values || requires_static_slices;
  if (static_expansion_is_bounded &&
      (needs_snapshot || overlap_bitcasts || short_native)) {
    // Retain at most one group of results across ordinary aligned stores.
    // Larger prefixes and split transfers need extra registers. Store each
    // result immediately while still exposing straight-line scheduling.
    const bool consume_immediately =
        short_native && can_interleave &&
        (!loom_vector_packet_prefix_fits(&shape, /*groups=*/1) ||
         loom_view_reference_indexed_alignment(
             context->fact_table, context->module, store_footprint.view,
             store_footprint.static_indices, store_footprint.dynamic_indices) <
             ((uint64_t)shape.chunk_lane_count *
                  store_footprint.vector_access.element_bit_count +
              7u) /
                 8u);
    if (can_interleave &&
        (has_snapshots || has_captured_values || consume_immediately)) {
      IREE_RETURN_IF_ERROR(loom_vector_packet_static_interleaved_store(
          &packetization, &store_footprint, &shape, store_cache_policy, op));
    } else {
      IREE_RETURN_IF_ERROR(loom_vector_packet_static_store(
          &packetization, &store_footprint, &shape, store_cache_policy, op));
    }
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, op));
    IREE_RETURN_IF_ERROR(
        loom_vector_packet_erase_dead_sources(&packetization, NULL));
    *out_rewritten = true;
    return iree_ok_status();
  }
  if (needs_snapshot && !loom_vector_packet_private_staging_allowed(policy) &&
      support == LOOM_VECTOR_PACKET_MEMORY_NATIVE && bounded_slices &&
      loom_target_legalization_store_has_deferred_packets(
          context, store_footprint.value)) {
    // The whole graph cannot stream or expand here. Slices let the final
    // component planner split its arithmetic and preserve the original reads.
    return loom_vector_packet_store_captured_value(&packetization, &shape,
                                                   &destination, out_rewritten);
  }
  if (has_captured_values || requires_static_slices) {
    return iree_ok_status();
  }
  if (has_snapshots) {
    if (!packetization.can_stage_snapshots) {
      return iree_ok_status();
    }
    // This rewrite owns both the private snapshot and its consuming loop.
    // Publishing oversized staging loads would let later legalization capture
    // and stage them again without reducing the producer graph.
    IREE_RETURN_IF_ERROR(
        loom_vector_packet_stage_snapshots(&packetization, &shape));
  }
  if (!can_interleave) {
    if (!loom_vector_packet_private_staging_allowed(policy)) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_vector_packet_staged_store(
        &packetization, &store_footprint, &shape, store_cache_policy, op));
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, op));
    IREE_RETURN_IF_ERROR(
        loom_vector_packet_erase_dead_sources(&packetization, NULL));
    *out_rewritten = true;
    return iree_ok_status();
  }

  return loom_vector_packet_stream_stores(
      &packetization, &shape, &destination, NULL,
      overlap_bitcasts && !has_snapshots, out_rewritten);
}

iree_status_t loom_vector_packet_partition_computation_store(
    loom_rewriter_t* rewriter, loom_op_t* store, uint16_t packet_bits,
    loom_motion_read_barrier_table_t** read_barriers, bool* out_rewritten) {
  const loom_target_vector_packet_policy_t policy = {
      .native_bit_counts = &packet_bits,
      .native_bit_count_count = 1,
      .maximum_unpacketized_bit_count = packet_bits,
      .flags = LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_NO_PRIVATE_STAGING};
  // Work at source level. Capturing an otherwise native operation between
  // the expensive producer and its store would require the whole wide result.
  loom_target_legalization_context_t context = {
      .module = rewriter->module,
      .rewriter = rewriter,
      .fact_table = rewriter->fact_table,
      .arena = rewriter->arena,
      .read_motion_barriers = *read_barriers,
      .vector_packet_policy = &policy};
  iree_status_t status = loom_vector_packet_legalize_store(
      &context, store, &policy, out_rewritten);
  *read_barriers = context.read_motion_barriers;
  return status;
}
