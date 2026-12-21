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
#include "loom/transforms/vector/packet_transfer.h"

// Contiguous rank-one accesses to the same dense view can have disjoint
// physical intervals even though they share an allocation. Sub-byte fields
// could still touch the same storage byte.
static bool loom_vector_packet_transfers_are_disjoint(
    const loom_target_legalization_context_t* context,
    const loom_vector_memory_footprint_t* left, loom_value_id_t right_view,
    loom_attribute_t right_indices) {
  if (left->view != right_view) {
    return loom_vector_packet_views_are_nonconflicting(context, left->view,
                                                       right_view);
  }
  // The same view supplies one layout for both rank-one origins.
  const int64_t zero = 0;
  int64_t left_start, right_start;
  if (left->vector_access.layout_kind != LOOM_VECTOR_MEMORY_LAYOUT_DENSE ||
      left->vector_access.static_element_byte_count <= 0 ||
      !loom_vector_memory_access_static_lane_element_offset(
          &left->vector_access, left->static_indices, &zero, 1, &left_start) ||
      !loom_vector_memory_access_static_lane_element_offset(
          &left->vector_access, right_indices, &zero, 1, &right_start)) {
    return false;
  }
  // Both intervals span the selected graph's logical lane count.
  const uint64_t distance = (uint64_t)iree_max(left_start, right_start) -
                            (uint64_t)iree_min(left_start, right_start);
  return distance >=
         (uint64_t)loom_type_dim_static_size_at(left->vector_type, 0);
}

// A load and store may also address exactly the same interval: each packet
// reads the source before overwriting it.
static bool loom_vector_packet_load_can_interleave(
    const loom_target_legalization_context_t* context,
    const loom_vector_packetized_value_t* load,
    const loom_vector_memory_footprint_t* store) {
  const loom_vector_packet_address_t* address = &load->memory.address;
  const loom_op_t* op =
      loom_value_def_op(loom_module_value(context->module, load->source));
  const loom_attribute_t indices = loom_vector_load_static_indices(op);
  if (address->view == store->view &&
      loom_type_equal(load->source_type, store->vector_type) &&
      loom_attribute_equal(&indices, &store->static_indices) &&
      address->dynamic_count == store->dynamic_indices.count &&
      (address->dynamic_count == 0 ||
       memcmp(address->dynamic_indices, store->dynamic_indices.values,
              address->dynamic_count * sizeof(loom_value_id_t)) == 0)) {
    return true;
  }
  return loom_vector_packet_transfers_are_disjoint(context, store,
                                                   address->view, indices);
}

static bool loom_vector_packet_store_can_interleave(
    const loom_vector_packetization_t* packetization,
    const loom_vector_memory_footprint_t* first,
    const loom_vector_memory_footprint_t* second) {
  const loom_target_legalization_context_t* context = packetization->context;
  if (second && !loom_vector_packet_transfers_are_disjoint(
                    context, first, second->view, second->static_indices)) {
    return false;
  }
  for (uint32_t i = 0; i < packetization->value_count; ++i) {
    const loom_vector_packetized_value_t* value = &packetization->values[i];
    if (value->source_action != LOOM_VECTOR_PACKET_SOURCE_ACTION_MEMORY_LOAD) {
      continue;
    }
    if (!loom_vector_packet_load_can_interleave(context, value, first) ||
        (second &&
         !loom_vector_packet_load_can_interleave(context, value, second))) {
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
  const bool scalar_memory_for_compute =
      loom_vector_packet_retains_compute_width(policy);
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

// A store consuming the original value needs one slice and one transfer per
// packet. Use the same bound before and after selecting the computation.
static bool loom_vector_packet_store_slices_fit(uint32_t packet_count) {
  return packet_count <= LOOM_VECTOR_PACKET_STATIC_OP_LIMIT / 2u;
}

iree_status_t loom_vector_packet_store_partition_support(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    uint32_t lane_count, uint32_t packet_count, bool shared_snapshot,
    loom_vector_packet_memory_t* out_memory,
    loom_vector_packet_memory_support_t* out_support) {
  const loom_target_vector_packet_policy_t* policy =
      context->vector_packet_policy;
  *out_support = LOOM_VECTOR_PACKET_MEMORY_UNSUPPORTED;
  loom_vector_memory_footprint_t footprint = {0};
  if (!loom_vector_memory_footprint_describe(
          loom_vector_packet_fact_context(context), context->module, op,
          &footprint) ||
      footprint.kind != LOOM_VECTOR_MEMORY_FOOTPRINT_DENSE) {
    return iree_ok_status();
  }
  uint32_t store_lane_count = 0;
  if (!loom_vector_packet_static_lane_count(footprint.vector_type,
                                            &store_lane_count) ||
      !loom_vector_packet_memory_select(context->module, op, &footprint,
                                        store_lane_count, out_memory)) {
    return iree_ok_status();
  }
  bool supported = false;
  if (loom_vector_packet_keeps_singleton(policy, footprint.vector_type)) {
    IREE_RETURN_IF_ERROR(loom_vector_packet_store_lane_count_is_supported(
        context, op, policy, &footprint, store_lane_count, 1u,
        /*allow_narrow_transfers=*/false, &supported));
    if (supported) {
      *out_support = LOOM_VECTOR_PACKET_MEMORY_POLICY;
      return iree_ok_status();
    }
  }
  uint32_t tail = store_lane_count % lane_count;
  const bool retain_width = loom_vector_packet_retains_compute_width(policy);
  const bool shared =
      retain_width && !loom_value_has_single_use(
                          loom_module_value(context->module, footprint.value));
  if (retain_width && (!tail || shared || shared_snapshot)) {
    // Selection proved carriers for every piece. A shared computation must
    // keep one partition across its stores. Each can split its transfers.
    *out_support = LOOM_VECTOR_PACKET_MEMORY_POLICY;
    if (shared && packet_count >= LOOM_VECTOR_PACKET_TRANSFER_GROUP_LIMIT &&
        iree_any_bit_set(
            policy->flags,
            LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_GROUP_NATIVE_READS)) {
      IREE_RETURN_IF_ERROR(loom_vector_packet_store_lane_count_is_supported(
          context, op, policy, &footprint, store_lane_count, lane_count,
          /*allow_narrow_transfers=*/false, &supported));
      if (supported) {
        *out_support = LOOM_VECTOR_PACKET_MEMORY_NATIVE;
      }
    }
    return iree_ok_status();
  }
  // A bounded native store will slice the original value anyway. Keep the
  // selected arithmetic for its prefix and singleton. Larger eager stores
  // can stream the computation before committing to a static partition.
  const bool has_singleton =
      loom_vector_component_splits_tail(policy) ? (tail & 1u) != 0 : tail == 1u;
  if (has_singleton && (packet_count > LOOM_VECTOR_PACKET_STATIC_OP_LIMIT ||
                        (context->mode != LOOM_TARGET_LEGALIZATION_MODE_FINAL &&
                         !(retain_width && loom_vector_packet_store_slices_fit(
                                               packet_count))))) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_vector_packet_store_lane_count_is_supported(
      context, op, policy, &footprint, store_lane_count, lane_count,
      /*allow_narrow_transfers=*/false, &supported));
  while (supported && tail != 0) {
    const uint32_t width =
        loom_vector_component_packet_width(policy, tail, lane_count);
    IREE_RETURN_IF_ERROR(loom_vector_packet_store_lane_count_is_supported(
        context, op, policy, &footprint, store_lane_count, width,
        /*allow_narrow_transfers=*/false, &supported));
    tail -= width;
  }
  if (supported) {
    *out_support = LOOM_VECTOR_PACKET_MEMORY_POLICY;
  }
  return iree_ok_status();
}

// A dynamic last index clones a constant and an add after the first store.
// One shared subview leaves only the stores to expand per packet.
static bool loom_vector_packet_store_needs_window(
    const loom_vector_memory_footprint_t* footprint, uint32_t packet_count,
    uint32_t extract_count) {
  const uint32_t origin_op_count = 2u * (packet_count - 1u);
  return packet_count + extract_count + origin_op_count >
             LOOM_VECTOR_PACKET_STATIC_OP_LIMIT &&
         footprint->static_indices.count != 0 &&
         footprint->static_indices
                 .i64_array[footprint->static_indices.count - 1u] == INT64_MIN;
}

// Stores an exact retained partition without rebuilding and re-slicing its
// logical aggregate. This is both the terminal consumer for mixed native and
// scalar load tails and the ownership boundary for packetized computations
// whose logical result already fits a target carrier.
static iree_status_t loom_vector_packet_legalize_partition_store(
    loom_vector_packetization_t* packetization, loom_op_t* op,
    const loom_vector_memory_footprint_t* footprint,
    loom_vector_memory_cache_policy_t cache_policy,
    loom_value_fact_vector_partition_t partition, bool allow_narrow_transfers,
    bool* out_rewritten) {
  loom_target_legalization_context_t* context = packetization->context;
  const loom_target_vector_packet_policy_t* policy = packetization->policy;
  *out_rewritten = false;
  uint32_t store_lane_count = 0;
  // A regular computed snapshot on a register-only target already owns
  // each packet. Consuming it needs no slices or additional live packets.
  const bool direct_snapshot =
      allow_narrow_transfers && partition.regular_lane_count > 1u &&
      loom_vector_packet_requires_register_snapshot(policy);
  if ((!direct_snapshot &&
       partition.count > LOOM_VECTOR_PACKET_STATIC_OP_LIMIT) ||
      !loom_vector_packet_static_lane_count(footprint->vector_type,
                                            &store_lane_count)) {
    return iree_ok_status();
  }
  if (!loom_vector_packet_memory_can_build_chunk_origins(footprint,
                                                         store_lane_count)) {
    return iree_ok_status();
  }

  // The exact partition already proves the component types and extents.
  // Each run of equal vector widths needs only one transfer query.
  uint32_t supported_width = 0;
  uint32_t extract_count = 0;
  for (uint32_t i = 0; i < partition.count; ++i) {
    const loom_value_fact_vector_partition_component_t component =
        partition.components[i];
    if (component.lane_count == 1) {
      if (loom_type_is_scalar(
              loom_module_value_type(context->module, component.value))) {
        continue;
      }
      if (!loom_vector_packet_keeps_singleton(policy, footprint->vector_type)) {
        // A regular run of wider vectors extracts only the final suffix
        // once. Singleton packets elsewhere clone the extract per store.
        extract_count += partition.regular_lane_count <= 1;
        continue;
      }
    }
    if (component.lane_count == supported_width) {
      continue;
    }
    bool component_supported = false;
    const bool partial_tail =
        component.lane_count < partition.regular_lane_count &&
        !loom_vector_packet_private_staging_allowed(policy);
    IREE_RETURN_IF_ERROR(loom_vector_packet_store_lane_count_is_supported(
        context, op, policy, footprint, store_lane_count, component.lane_count,
        allow_narrow_transfers || partial_tail, &component_supported));
    if (!component_supported) {
      return iree_ok_status();
    }
    supported_width = component.lane_count;
  }
  if (extract_count &&
      partition.count + extract_count > LOOM_VECTOR_PACKET_STATIC_OP_LIMIT) {
    return iree_ok_status();
  }
  const bool needs_window = loom_vector_packet_store_needs_window(
      footprint, partition.count, extract_count);
  if (needs_window &&
      !loom_vector_transfer_can_project(context, op, store_lane_count)) {
    return iree_ok_status();
  }

  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_set_before(&rewriter->builder, op);
  int64_t lane_offset = 0;
  loom_vector_memory_footprint_t window;
  if (needs_window) {
    window = *footprint;
    IREE_RETURN_IF_ERROR(loom_vector_transfer_build_window(
        &rewriter->builder, op, store_lane_count, &window.view));
    window.dynamic_indices = (loom_value_slice_t){0};
    window.static_indices.i64_array = &lane_offset;
    footprint = &window;
  }
  for (uint32_t i = 0; i < partition.count; ++i) {
    const loom_value_fact_vector_partition_component_t component =
        partition.components[i];
    const bool scalar =
        component.lane_count == 1 && loom_type_is_scalar(loom_module_value_type(
                                         context->module, component.value));
    const loom_vector_packet_value_t packet = {
        .scalar = scalar ? component.value : LOOM_VALUE_ID_INVALID,
        .vector = scalar ? LOOM_VALUE_ID_INVALID : component.value,
    };
    const loom_vector_packet_slice_t slice = {
        .dynamic_lane_offset = LOOM_VALUE_ID_INVALID,
        .static_lane_offset = needs_window ? 0 : (uint32_t)lane_offset,
        .lane_count = component.lane_count,
    };
    IREE_RETURN_IF_ERROR(loom_vector_packet_store(
        packetization, footprint, &slice, packet, cache_policy, op));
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
    const loom_vector_packet_slice_t* slice, loom_value_id_t staging_view,
    bool commit) {
  loom_vector_packet_value_t packet;
  if (commit) {
    IREE_RETURN_IF_ERROR(loom_vector_packet_staging_load(
        packetization, staging_view, first->footprint->vector_type, slice,
        first->op, &packet));
  } else {
    loom_vector_packetized_value_t* value = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_packet_materialize(
        packetization, first->footprint->value, slice, &value));
    if (staging_view != LOOM_VALUE_ID_INVALID) {
      return loom_vector_packet_staging_store(packetization, staging_view,
                                              slice, value->packet, first->op);
    }
    packet = value->packet;
  }
  IREE_RETURN_IF_ERROR(loom_vector_packet_store(
      packetization, first->footprint, slice, packet, first->cache, first->op));
  if (second) {
    const loom_vector_packetized_value_t* value =
        loom_vector_packet_find(packetization, second->footprint->value);
    IREE_RETURN_IF_ERROR(
        loom_vector_packet_store(packetization, second->footprint, slice,
                                 value->packet, second->cache, second->op));
  }
  return iree_ok_status();
}

// Overlap independent bitcast transfers while bounding each loop iteration.
// Every packet after the first needs an extra index constant and add.
static uint32_t loom_vector_packet_bitcast_group_size(
    const loom_vector_packetization_t* packetization,
    const loom_vector_packet_shape_t* shape) {
  const uint32_t full_chunks = shape->lane_count / shape->chunk_lane_count;
  for (uint32_t group = LOOM_VECTOR_PACKET_TRANSFER_GROUP_LIMIT; group > 1;
       group >>= 1) {
    if (full_chunks % group == 0 &&
        packetization->value_count <=
            (LOOM_VECTOR_PACKET_DYNAMIC_WINDOW_OP_LIMIT + 2u) / group - 3u) {
      return group;
    }
  }
  return 1;
}

// A regular row address varies with a work item and a workgroup. Retain
// the workgroup coordinate for the traversal and the low bits that can
// differ between rows. The constant offset of the first row is immaterial.
static loom_value_id_t loom_vector_packet_row_workgroup(
    const loom_target_legalization_context_t* context,
    const loom_view_region_t* region, uint32_t maximum_group_count,
    uint64_t* out_stride_bits) {
  const loom_symbolic_expr_t* offset = &region->begin_byte_offset;
  loom_value_id_t workgroup = LOOM_VALUE_ID_INVALID;
  uint64_t workitem_stride_bits = 0;
  uint64_t other_stride_bits = 0;
  for (iree_host_size_t i = 0; i < offset->term_count; ++i) {
    const loom_symbolic_term_t* term = &offset->terms[i];
    const loom_value_id_t value_id = term->relation_value_id;
    const loom_value_facts_t facts =
        loom_value_fact_table_lookup(context->fact_table, value_id);
    const loom_value_fact_topology_domain_t* domain =
        loom_value_facts_topology_domain(facts);
    if (domain &&
        domain->value_kind == LOOM_VALUE_FACT_TOPOLOGY_VALUE_WORKITEM_ID) {
      workitem_stride_bits |= (uint64_t)term->coefficient;
      continue;
    }
    other_stride_bits |= (uint64_t)term->coefficient;
    // Use a live index from the address. Adding the loop ordinal must
    // preserve the full coordinate even on a 32-bit index target.
    if (domain &&
        domain->value_kind == LOOM_VALUE_FACT_TOPOLOGY_VALUE_WORKGROUP_ID &&
        loom_value_facts_is_workgroup_uniform(facts) &&
        facts.range_hi <= INT32_MAX - (int64_t)maximum_group_count &&
        loom_type_equal(loom_module_value_type(context->module, value_id),
                        loom_type_scalar(LOOM_SCALAR_TYPE_INDEX)) &&
        loom_module_value(context->module, value_id)->use_count) {
      workgroup = value_id;
    }
  }
  *out_stride_bits = workitem_stride_bits | other_stride_bits;
  return workitem_stride_bits ? workgroup : LOOM_VALUE_ID_INVALID;
}

// Align a run of consecutive stores by peeling whole packets. Either the
// view itself or its byte origin and all variable offsets must prove the
// residue. A binding of unknown alignment supplies no such guarantee.
static uint32_t loom_vector_packet_group_prefix(
    const loom_view_region_t* region, uint64_t stride_bits,
    const loom_vector_memory_footprint_t* store, uint64_t chunk_bytes,
    uint64_t group_bytes) {
  if (!iree_is_power_of_two_uint64(chunk_bytes) || chunk_bytes >= group_bytes) {
    return 0;
  }
  uint64_t start = 0;
  if (region->address_alignment < group_bytes) {
    if (region->root_minimum_alignment < group_bytes ||
        (stride_bits & (group_bytes - 1u))) {
      return 0;
    }
    start = (uint64_t)region->begin_byte_offset.constant;
  }
  const int64_t zero = 0;
  int64_t first_element;
  if (!loom_vector_memory_access_static_lane_element_offset(
          &store->vector_access, store->static_indices, &zero, 1,
          &first_element)) {
    return 0;
  }
  start += (uint64_t)first_element *
           (uint64_t)store->vector_access.static_element_byte_count;
  if (start & (chunk_bytes - 1u)) {
    return 0;
  }
  const uint64_t distance = (0u - start) & (group_bytes - 1u);
  return (uint32_t)(distance >>
                    iree_math_count_trailing_zeros_u64(chunk_bytes));
}

// Narrow packets may need twice as many slots to cover the same byte span.
#define LOOM_VECTOR_PACKET_ROW_GROUP_LIMIT \
  (2u * LOOM_VECTOR_PACKET_TRANSFER_GROUP_LIMIT)

typedef struct loom_vector_packet_stream_group_t {
  // Number of independent packets in a full iteration.
  uint8_t count;
  // Initial packets completing a partially occupied aligned group.
  uint8_t prefix_count;
  // One wider source and a bounded window of concurrent reads per iteration.
  bool narrowing;
  // Workgroup coordinate shifting the full groups, or INVALID for linear order.
  loom_value_id_t phase;
} loom_vector_packet_stream_group_t;

// Bound the repeated packet graph and its worst-case static suffix, including
// the constant and add for each additional dynamic origin.
static loom_vector_packet_stream_group_t loom_vector_packet_plan_stream_group(
    const loom_vector_packetization_t* packetization,
    const loom_vector_packet_shape_t* shape,
    const loom_vector_memory_footprint_t* store, uint32_t full_chunks) {
  loom_vector_packet_stream_group_t plan = {.count = 1,
                                            .phase = LOOM_VALUE_ID_INVALID};
  if (!packetization->streamed_load_count ||
      packetization->value_count >= LOOM_VECTOR_PACKET_STATIC_OP_LIMIT / 4u ||
      !iree_any_bit_set(packetization->selection_flags,
                        LOOM_VECTOR_PACKET_SELECTION_FLAG_NATIVE_GROUP)) {
    return plan;
  }
  // Allow two native packets of additional inputs. Split transfers also
  // need lane temporaries, so reserve one packet for those.
  const bool native =
      iree_any_bit_set(packetization->selection_flags,
                       LOOM_VECTOR_PACKET_SELECTION_FLAG_NATIVE_TRANSFERS);
  const loom_target_vector_packet_policy_t* policy = packetization->policy;
  const uint32_t extra_bits = (native ? 2u : 1u) * policy->native_bit_counts[0];
  // A stream that retires each packet immediately needs no read-ahead slots.
  const bool read_ahead = iree_any_bit_set(
      policy->flags, LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_GROUP_NATIVE_READS);
  const uint64_t input_bits =
      (uint64_t)packetization->maximum_load_element_bit_count *
      shape->chunk_lane_count * packetization->streamed_load_count;
  const loom_target_legalization_context_t* context = packetization->context;
  const loom_view_region_t* region = NULL;
  uint64_t stride_bits = 0;
  const uint64_t chunk_bytes =
      (uint64_t)store->vector_access.static_element_byte_count *
      shape->chunk_lane_count;
  const bool can_reorder =
      read_ahead && policy->row_store_bytes && chunk_bytes &&
      store->vector_access.layout_kind == LOOM_VECTOR_MEMORY_LAYOUT_DENSE &&
      !iree_any_bit_set(loom_memory_access_flags(store->access),
                        LOOM_MEMORY_ACCESS_FLAG_VOLATILE);
  // Interleaving a read of a different width requires disjoint regions.
  plan.narrowing = can_reorder && packetization->streamed_load_count == 1 &&
                   packetization->maximum_load_element_bit_count >
                       store->vector_access.element_bit_count;
  uint64_t window_bytes =
      plan.narrowing && native ? policy->row_store_bytes : 0;
  loom_value_id_t workgroup = LOOM_VALUE_ID_INVALID;
  loom_value_id_t phase = LOOM_VALUE_ID_INVALID;
  if (can_reorder && full_chunks >= 4 && input_bits <= extra_bits &&
      !store->dynamic_indices.count && context->view_regions &&
      loom_view_region_table_try_lookup(context->view_regions, store->view,
                                        &region) &&
      loom_symbolic_expr_is_linear(&region->begin_byte_offset)) {
    workgroup = loom_vector_packet_row_workgroup(
        context, region, full_chunks / 2u, &stride_bits);
    if (workgroup != LOOM_VALUE_ID_INVALID) {
      window_bytes = policy->row_store_bytes;
      if (iree_math_count_trailing_zeros_u64(stride_bits) >=
          policy->row_stagger_bits) {
        // Stagger even the widest packets to overlap competing row accesses.
        phase = workgroup;
        window_bytes =
            iree_max(window_bytes,
                     LOOM_VECTOR_PACKET_TRANSFER_GROUP_LIMIT * chunk_bytes);
      }
    }
  }
  const uint32_t limit = window_bytes ? LOOM_VECTOR_PACKET_ROW_GROUP_LIMIT
                                      : LOOM_VECTOR_PACKET_TRANSFER_GROUP_LIMIT;
  const uint32_t expansion_limit =
      window_bytes ? loom_vector_component_expansion_op_limit(policy)
                   : LOOM_VECTOR_PACKET_STATIC_OP_LIMIT;
  for (uint32_t group = limit; group > 1; group >>= 1) {
    // Hold one window of results and at most two windows of input bytes.
    if (window_bytes) {
      if (group * chunk_bytes > window_bytes ||
          group * input_bits >
              LOOM_VECTOR_PACKET_INPUT_WINDOWS * 8u * window_bytes) {
        continue;
      }
    } else if (read_ahead && (group - 1u) * input_bits > extra_bits) {
      continue;
    }
    const uint32_t operations = 2u * group * (1u + packetization->value_count);
    const uint32_t total = operations + 2u * (group - 1u) +
                           (phase != LOOM_VALUE_ID_INVALID ? 4u : 0u);
    if (full_chunks < group ||
        operations > LOOM_VECTOR_PACKET_STATIC_OP_LIMIT ||
        total > expansion_limit) {
      continue;
    }
    plan.count = (uint8_t)group;
    if (workgroup != LOOM_VALUE_ID_INVALID && full_chunks >= 2u * group) {
      plan.phase = phase;
      const uint32_t prefix = loom_vector_packet_group_prefix(
          region, stride_bits, store, chunk_bytes,
          iree_min(policy->row_store_bytes, group * chunk_bytes));
      if (full_chunks >= 2u * group + prefix &&
          total + 2u + prefix * (1u + packetization->value_count) <=
              expansion_limit) {
        plan.prefix_count = (uint8_t)prefix;
      }
    }
    break;
  }
  return plan;
}

// Issue one group of reads before its stores. An invalid origin selects
// a bounded static prefix or suffix.
static iree_status_t loom_vector_packet_store_read_group(
    loom_vector_packetization_t* packetization,
    const loom_vector_packet_shape_t* shape,
    const loom_vector_packet_destination_t* destination, loom_value_id_t origin,
    uint32_t first, uint32_t count) {
  loom_builder_t* builder = &packetization->context->rewriter->builder;
  loom_vector_packet_slice_t slices[LOOM_VECTOR_PACKET_ROW_GROUP_LIMIT];
  loom_vector_packet_value_t results[LOOM_VECTOR_PACKET_ROW_GROUP_LIMIT];
  // Adjacent native reads can merge. For split transfers issue the first
  // result last so its wait covers the whole group on an ordered queue.
  const bool native =
      iree_any_bit_set(packetization->selection_flags,
                       LOOM_VECTOR_PACKET_SELECTION_FLAG_NATIVE_TRANSFERS);
  // Keep each input's reads together if even a full row group fits in
  // one native packet. Use the same order in the prefix and suffix.
  // For wider inputs, retire each packet's operands before the next reads.
  const bool group_inputs =
      native && count > 1 && packetization->streamed_load_count > 1 &&
      (uint64_t)LOOM_VECTOR_PACKET_ROW_GROUP_LIMIT * shape->chunk_lane_count *
              packetization->maximum_load_element_bit_count <=
          packetization->policy->native_bit_counts[0];
  for (uint32_t slot = 0; slot < count; ++slot) {
    const uint32_t i = native ? slot : count - 1u - slot;
    if (origin == LOOM_VALUE_ID_INVALID) {
      slices[i] = loom_vector_packet_static_slice(shape, first + i);
    } else {
      IREE_RETURN_IF_ERROR(loom_vector_packet_build_dynamic_slice(
          builder, shape, origin, first + i, destination->op->location,
          &slices[i]));
    }
    if (!group_inputs) {
      loom_vector_packetized_value_t* value = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_packet_materialize(
          packetization, destination->footprint->value, &slices[i], &value));
      results[i] = value->packet;
    }
  }
  if (group_inputs) {
    const loom_vector_packetized_value_t* root =
        loom_vector_packet_find(packetization, destination->footprint->value);
    IREE_RETURN_IF_ERROR(loom_vector_packet_capture_group(
        packetization, root, shape, /*base=*/0, count, slices, results));
  }
  for (uint32_t i = 0; i < count; ++i) {
    IREE_RETURN_IF_ERROR(loom_vector_packet_store(
        packetization, destination->footprint, &slices[i], results[i],
        destination->cache, destination->op));
  }
  return iree_ok_status();
}

// A direct transfer needs one loop. A possible overlap requires two
// traversals of the same partition: compute into private storage, then
// commit the saved results after the last source read.
static iree_status_t loom_vector_packet_stream_stores(
    loom_vector_packetization_t* packetization,
    const loom_vector_packet_shape_t* shape,
    const loom_vector_packet_destination_t* first,
    const loom_vector_packet_destination_t* second, uint32_t loop_chunks,
    loom_value_id_t staging_view, bool* out_rewritten) {
  loom_op_t* op = first->op;
  loom_rewriter_t* rewriter = packetization->context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  const uint32_t full_chunks = shape->lane_count / shape->chunk_lane_count;
  loom_vector_packet_stream_group_t group = {.count = 1,
                                             .phase = LOOM_VALUE_ID_INVALID};
  if (!second && staging_view == LOOM_VALUE_ID_INVALID) {
    group = loom_vector_packet_plan_stream_group(packetization, shape,
                                                 first->footprint, full_chunks);
  }
  if (group.count > 1) {
    loop_chunks = group.count;
  }
  const bool read_ahead =
      group.count > 1 &&
      iree_any_bit_set(
          packetization->policy->flags,
          LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_GROUP_NATIVE_READS);
  if (group.prefix_count) {
    IREE_RETURN_IF_ERROR(loom_vector_packet_store_read_group(
        packetization, shape, first, LOOM_VALUE_ID_INVALID, /*first=*/0,
        group.prefix_count));
  }
  const uint32_t group_count = (full_chunks - group.prefix_count) / loop_chunks;
  const uint32_t loop_end = group.prefix_count + group_count * loop_chunks;
  const uint32_t group_lanes = loop_chunks * shape->chunk_lane_count;
  const uint32_t step = group.phase == LOOM_VALUE_ID_INVALID ? group_lanes : 1u;
  loom_op_t* lower_bound_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(
      builder, loom_attr_i64(0), index_type, op->location, &lower_bound_op));
  loom_op_t* upper_bound_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_index_constant_build(builder, loom_attr_i64(group_count * step),
                                index_type, op->location, &upper_bound_op));
  loom_op_t* step_op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(
      builder, loom_attr_i64(step), index_type, op->location, &step_op));
  const uint32_t pass_count = staging_view == LOOM_VALUE_ID_INVALID ? 1u : 2u;
  // Unrolling the narrowing stream lets a downstream scheduler hoist wide
  // inputs from multiple groups and defeat the register bound above.
  const loom_value_id_t zero = loom_index_constant_result(lower_bound_op);
  const loom_scf_for_build_flags_t flags =
      group.narrowing ? LOOM_SCF_FOR_BUILD_FLAG_HAS_UNROLL_FACTOR : 0;
  for (uint32_t pass = 0; pass < pass_count; ++pass) {
    const bool commit = pass != 0;
    loom_op_t* loop_op = NULL;
    IREE_RETURN_IF_ERROR(loom_scf_for_build(
        builder, flags, zero, loom_index_constant_result(upper_bound_op),
        loom_index_constant_result(step_op), /*iter_args=*/NULL,
        /*iter_args_count=*/0, /*result_types=*/NULL, /*tied_results=*/NULL,
        /*tied_result_count=*/0,
        /*pipeline_depth=*/LOOM_VALUE_ID_INVALID, /*unroll_factor=*/zero,
        /*unroll_policy=*/0, /*unroll_schedule=*/0, op->location, &loop_op));

    loom_builder_ip_t saved_ip =
        loom_builder_enter_region(builder, loop_op, loom_scf_for_body(loop_op));
    loom_value_id_t origin =
        loom_region_entry_arg_id(loom_scf_for_body(loop_op), 0);
    if (group.phase != LOOM_VALUE_ID_INVALID) {
      // Shift the complete groups by a uniform coordinate. Modulo the
      // group count this is a permutation within each work item's own row.
      loom_op_t* add_op = NULL;
      IREE_RETURN_IF_ERROR(loom_index_add_build(
          builder, origin, group.phase, index_type, op->location, &add_op));
      loom_op_t* rem_op = NULL;
      IREE_RETURN_IF_ERROR(loom_index_rem_build(
          builder, loom_index_add_result(add_op),
          loom_index_constant_result(upper_bound_op), op->location, &rem_op));
      loom_op_t* scale_op = NULL;
      IREE_RETURN_IF_ERROR(
          loom_index_constant_build(builder, loom_attr_i64(group_lanes),
                                    index_type, op->location, &scale_op));
      loom_op_t* mul_op = NULL;
      IREE_RETURN_IF_ERROR(loom_index_mul_build(
          builder, loom_index_rem_result(rem_op),
          loom_index_constant_result(scale_op), op->location, &mul_op));
      origin = loom_index_mul_result(mul_op);
    }
    if (read_ahead) {
      IREE_RETURN_IF_ERROR(loom_vector_packet_store_read_group(
          packetization, shape, first, origin, group.prefix_count,
          group.count));
    } else {
      for (uint32_t chunk = 0; chunk < loop_chunks; ++chunk) {
        loom_vector_packet_slice_t loop_slice;
        IREE_RETURN_IF_ERROR(loom_vector_packet_build_dynamic_slice(
            builder, shape, origin, chunk, op->location, &loop_slice));
        IREE_RETURN_IF_ERROR(loom_vector_packet_store_interval(
            packetization, first, second, &loop_slice, staging_view, commit));
      }
    }
    loom_op_t* yield_op = NULL;
    IREE_RETURN_IF_ERROR(
        loom_scf_yield_build(builder, NULL, 0, op->location, &yield_op));
    loom_builder_restore(builder, saved_ip);

    if (read_ahead && loop_end < shape->chunk_count) {
      // Issue a native short group first to retire its addresses before the
      // loop. A split transfer keeps its scalar suffix after the full groups.
      if (group.narrowing &&
          iree_any_bit_set(
              packetization->selection_flags,
              LOOM_VECTOR_PACKET_SELECTION_FLAG_NATIVE_TRANSFERS)) {
        loom_builder_set_before(builder, loop_op);
      }
      IREE_RETURN_IF_ERROR(loom_vector_packet_store_read_group(
          packetization, shape, first, LOOM_VALUE_ID_INVALID, loop_end,
          shape->chunk_count - loop_end));
      loom_builder_restore(builder, saved_ip);
      continue;
    }
    for (uint32_t i = loop_end; i < shape->chunk_count; ++i) {
      const loom_vector_packet_slice_t tail_slice =
          loom_vector_packet_static_slice(shape, i);
      IREE_RETURN_IF_ERROR(loom_vector_packet_store_interval(
          packetization, first, second, &tail_slice, staging_view, commit));
    }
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
        !loom_vector_packet_memory_can_build_chunk_origins(&footprint,
                                                           shape->lane_count)) {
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
      /*loop_chunks=*/1, LOOM_VALUE_ID_INVALID, out_rewritten);
}

// Consume whole register packets and clip only at the edges of the window.
// A shifted cut then stays local to one packet instead of forcing every
// transfer to combine lanes from different producers.
IREE_ATTRIBUTE_COLD static iree_status_t
loom_vector_packet_store_snapshot_window(
    loom_vector_packetization_t* packetization,
    const loom_vector_packet_destination_t* destination,
    const loom_value_fact_vector_partition_t* partition, uint32_t first_lane,
    uint32_t lane_count, bool* out_rewritten) {
  loom_rewriter_t* rewriter = packetization->context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, destination->op);
  const uint32_t width = partition->snapshot_lane_count;
  const loom_value_fact_vector_partition_component_t* component =
      partition->snapshot_components + first_lane / width;
  int64_t skip = first_lane % width;
  for (uint32_t offset = 0; offset < lane_count; ++component) {
    const uint32_t count =
        iree_min(lane_count - offset, component->lane_count - (uint32_t)skip);
    loom_value_id_t value = component->value;
    if (count != component->lane_count) {
      loom_op_t* slice_op = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_slice_build(
          builder, value, NULL, 0, &skip, 1,
          loom_vector_packet_type(destination->footprint->vector_type, count),
          destination->op->location, &slice_op));
      value = loom_vector_slice_result(slice_op);
    }
    const loom_vector_packet_slice_t slice = {
        .dynamic_lane_offset = LOOM_VALUE_ID_INVALID,
        .static_lane_offset = offset,
        .lane_count = count,
    };
    IREE_RETURN_IF_ERROR(loom_vector_packet_store(
        packetization, destination->footprint, &slice,
        (loom_vector_packet_value_t){.vector = value,
                                     .scalar = LOOM_VALUE_ID_INVALID},
        destination->cache, destination->op));
    skip = 0;
    offset += count;
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, destination->op));
  *out_rewritten = true;
  return iree_ok_status();
}

// Each packet reads a window of the SSA snapshot and writes the corresponding
// interval of the destination. Only the source starts at |first_lane|.
static iree_status_t loom_vector_packet_store_captured_value(
    loom_vector_packetization_t* packetization,
    const loom_vector_packet_shape_t* shape,
    const loom_vector_packet_destination_t* destination, loom_value_id_t source,
    int64_t first_lane, bool* out_rewritten) {
  loom_rewriter_t* rewriter = packetization->context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, destination->op);
  const loom_target_vector_packet_policy_t* policy = packetization->policy;
  const uint32_t width = shape->chunk_lane_count;
  uint32_t prefix = 0;
  bool split_tail = false;
  if (loom_vector_component_splits_tail(policy)) {
    const uint32_t head =
        iree_min(shape->lane_count, (0u - (uint32_t)first_lane) & (width - 1u));
    const uint32_t count = (uint32_t)iree_math_count_ones_u32(head) +
                           loom_vector_component_packet_count(
                               policy, shape->lane_count - head, width);
    if (loom_vector_packet_store_slices_fit(count)) {
      prefix = head;
      split_tail = true;
    }
  }
  for (uint32_t offset = 0; offset < shape->lane_count;) {
    const uint32_t remaining = shape->lane_count - offset;
    uint32_t lanes = iree_min(remaining, width);
    // Peel the leading fragments smallest first to reach whole source
    // packets. Split a partial suffix largest first, like a component.
    if (prefix) {
      lanes = prefix & (0u - prefix);
      prefix -= lanes;
    } else if (split_tail && remaining < width) {
      lanes = loom_vector_component_packet_width(policy, remaining, width);
    }
    const loom_vector_packet_slice_t slice = {
        .dynamic_lane_offset = LOOM_VALUE_ID_INVALID,
        .static_lane_offset = offset,
        .lane_count = lanes,
    };
    const int64_t static_offset = first_lane + offset;
    const loom_type_t packet_type = loom_vector_packet_type(
        destination->footprint->vector_type, slice.lane_count);
    loom_op_t* slice_op = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_slice_build(
        builder, source, /*offsets=*/NULL, /*offsets_count=*/0, &static_offset,
        /*static_offsets_count=*/1, packet_type, destination->op->location,
        &slice_op));
    IREE_RETURN_IF_ERROR(loom_vector_packet_store(
        packetization, destination->footprint, &slice,
        (loom_vector_packet_value_t){
            .vector = loom_vector_slice_result(slice_op),
            .scalar = LOOM_VALUE_ID_INVALID,
        },
        destination->cache, destination->op));
    offset += lanes;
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
  loom_vector_packetization_t packetization;
  loom_vector_packetization_initialize(context, policy, &packetization);
  const loom_value_fact_vector_partition_t source_partition =
      loom_value_fact_table_query_vector_partition(
          context->rewriter->fact_table, store_footprint.value);
  const bool has_vector_packet_components =
      loom_vector_packet_partition_has_vector_packets(context->module,
                                                      source_partition);
  const bool scalar_memory_for_compute =
      loom_vector_packet_retains_compute_width(policy);
  const bool partition_has_computed_packets =
      iree_all_bits_set(source_partition.flags,
                        LOOM_VALUE_FACT_VECTOR_PARTITION_FLAG_COMPUTED_PACKETS);
  if (scalar_memory_for_compute && has_vector_packet_components &&
      !partition_has_computed_packets) {
    // A captured load can be stored in pieces when each piece selects an
    // actual vector transfer. Keep scalar-only copies with the normal fallback.
    return loom_vector_packet_legalize_partition_store(
        &packetization, op, &store_footprint, store_cache_policy,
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
      (!requires_packet_shape || allow_narrow_transfers ||
       !loom_vector_packet_private_staging_allowed(policy))) {
    const loom_value_t* source_value =
        loom_module_value(context->module, store_footprint.value);
    loom_op_t* source_op = loom_value_is_block_arg(source_value)
                               ? NULL
                               : loom_value_def_op(source_value);
    IREE_RETURN_IF_ERROR(loom_vector_packet_legalize_partition_store(
        &packetization, op, &store_footprint, store_cache_policy,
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

  if (!loom_vector_packet_memory_can_build_chunk_origins(&store_footprint,
                                                         shape.lane_count)) {
    return iree_ok_status();
  }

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
      loom_vector_packet_store_slices_fit(shape.chunk_count);
  const bool native_slices =
      bounded_slices && support == LOOM_VECTOR_PACKET_MEMORY_NATIVE;
  const bool deferred = loom_target_legalization_store_has_deferred_packets(
      context, store_footprint.value);
  const bool prefer_stream = iree_any_bit_set(
      policy->flags,
      LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_PREFER_NATIVE_STREAMS);
  const bool group_native_reads = iree_any_bit_set(
      policy->flags, LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_GROUP_NATIVE_READS);
  const bool deferred_group = deferred && group_native_reads;
  if (group_native_reads || prefer_stream) {
    packetization.selection_flags |=
        LOOM_VECTOR_PACKET_SELECTION_FLAG_NATIVE_GROUP;
    if (support == LOOM_VECTOR_PACKET_MEMORY_NATIVE) {
      packetization.selection_flags |=
          LOOM_VECTOR_PACKET_SELECTION_FLAG_NATIVE_TRANSFERS;
    }
  }
  if (scalar_memory_for_compute && !deferred_group && native_slices) {
    // A native store can consume slices of the original SSA value. Its
    // transfer width is independent of the graph that computed those lanes.
    return loom_vector_packet_store_captured_value(
        &packetization, &shape, &destination, store_footprint.value,
        /*first_lane=*/0, out_rewritten);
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
  if (producer_selected &&
      !loom_vector_packet_can_materialize(&packetization, &shape)) {
    return iree_ok_status();
  }
  if (!producer_selected) {
    if (has_vector_packet_components && source_partition.snapshot_count == 0 &&
        loom_vector_packet_value_is_exclusive_to_op(
            context->module, store_footprint.value, op)) {
      IREE_RETURN_IF_ERROR(loom_vector_packet_legalize_partition_store(
          &packetization, op, &store_footprint, store_cache_policy,
          source_partition, allow_narrow_transfers, out_rewritten));
      if (*out_rewritten) {
        return iree_ok_status();
      }
    }
    if (!bounded_slices) {
      return iree_ok_status();
    }
    loom_value_id_t source = store_footprint.value;
    int64_t first_lane = 0;
    const loom_value_t* source_value =
        loom_module_value(context->module, source);
    if (!loom_value_is_block_arg(source_value)) {
      const loom_op_t* source_op = loom_value_def_op(source_value);
      loom_target_contract_query_result_t source_result =
          loom_target_contract_query_result_empty();
      IREE_RETURN_IF_ERROR(loom_target_legalization_query_contract(
          context, source_op, &source_result));
      if (!policy->maximum_indexed_bit_count &&
          (source_result.outcome == LOOM_TARGET_CONTRACT_QUERY_UNHANDLED ||
           source_result.outcome == LOOM_TARGET_CONTRACT_QUERY_UNSUPPORTED) &&
          loom_vector_slice_isa(source_op) &&
          loom_vector_slice_offsets(source_op).count == 0 &&
          loom_target_vector_packet_policy_requires_packets(
              policy, store_footprint.vector_type)) {
        // Indexed targets legalize a window within their register groups.
        // Otherwise select each transfer from the original tuple. This
        // preserves every payload bit without a carrier for the window.
        source = loom_vector_slice_source(source_op);
        const loom_value_fact_vector_partition_t partition =
            loom_value_fact_table_query_vector_partition(context->fact_table,
                                                         source);
        if (!partition.snapshot_count) {
          return iree_ok_status();
        }
        first_lane = loom_vector_slice_static_offsets(source_op).i64_array[0];
        if (iree_any_bit_set(
                partition.flags,
                LOOM_VALUE_FACT_VECTOR_PARTITION_FLAG_COMPUTED_PACKETS) &&
            !loom_vector_component_splits_tail(policy) &&
            partition.snapshot_lane_count >= shape.chunk_lane_count &&
            !loom_target_vector_packet_policy_requires_packets(
                policy,
                loom_vector_packet_type(store_footprint.vector_type,
                                        partition.snapshot_lane_count))) {
          return loom_vector_packet_store_snapshot_window(
              &packetization, &destination, &partition, (uint32_t)first_lane,
              shape.lane_count, out_rewritten);
        }
      } else if (source_result.outcome != LOOM_TARGET_CONTRACT_QUERY_LEGAL) {
        return iree_ok_status();
      }
    }
    return loom_vector_packet_store_captured_value(&packetization, &shape,
                                                   &destination, source,
                                                   first_lane, out_rewritten);
  }
  IREE_RETURN_IF_ERROR(
      loom_vector_packet_classify_memory_loads(&packetization, op));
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
  if (static_expansion_is_bounded && has_vector_packet_components &&
      source_partition.components != source_partition.snapshot_components) {
    IREE_RETURN_IF_ERROR(loom_vector_packet_legalize_partition_store(
        &packetization, op, &store_footprint, store_cache_policy,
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
  // The component planner can defer a resident computation when its result
  // competes with the inputs. Multiple inputs can also fill the bank alone.
  // Keep the original budget for partial packets that may need extra slices.
  const uint32_t read_count = packetization.streamed_load_count;
  const bool bounded_snapshot =
      ((deferred && read_count &&
        shape.chunk_count <= policy->packet_register_count) ||
       loom_vector_packet_snapshots_fill_registers(policy, shape.chunk_count,
                                                   read_count)) &&
      (uint64_t)shape.chunk_count * shape.chunk_lane_count ==
          shape.lane_count &&
      loom_vector_packet_static_operation_count_is_bounded(
          iree_max(read_count, packetization.value_count - read_count + 1u),
          &shape);
  const bool resident_results =
      bounded_snapshot && shape.chunk_count <= policy->packet_register_count;
  bool capture_packets = !native_slices || deferred_group;
  if (prefer_stream && deferred && !can_interleave && !capture_packets) {
    // Overlap rules out streaming. A composed producer may use a different
    // width at each stage. Leave those partitions to the component planner.
    if (!iree_any_bit_set(packetization.selection_flags,
                          LOOM_VECTOR_PACKET_SELECTION_FLAG_NATIVE_GROUP)) {
      return iree_ok_status();
    }
    // A narrow destination can fit the slice budget before selection while
    // the wider arithmetic requires many more packets. Capture that actual
    // partition so a late cut cannot scalarize the entire expression.
    capture_packets = !loom_vector_packet_store_slices_fit(shape.chunk_count);
  }
  // Without staging or an indexed carrier, overlap requires one SSA result
  // per packet. A closed graph can retire its inputs in groups instead of
  // retaining every input (or scalarizing when the join exceeds the budget).
  // The source-level math partition has only a suggested width. Wait for
  // actual target limits before expanding beyond the static budget.
  const bool capture_results =
      !can_interleave && capture_packets && read_count &&
      context->target_facts &&
      loom_vector_packet_requires_register_snapshot(policy) &&
      shape.lane_count <= UINT16_MAX &&
      loom_vector_packet_tuple_is_exclusive(&packetization, op, NULL);
  if (resident_results || capture_results ||
      (static_expansion_is_bounded &&
       (needs_snapshot || overlap_bitcasts || short_native))) {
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
    IREE_RETURN_IF_ERROR(loom_vector_packet_static_store(
        &packetization, &store_footprint, &shape, store_cache_policy, op,
        can_interleave && (has_snapshots || has_captured_values ||
                           consume_immediately || resident_results)));
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, op));
    IREE_RETURN_IF_ERROR(
        loom_vector_packet_erase_dead_sources(&packetization, NULL));
    *out_rewritten = true;
    return iree_ok_status();
  }
  if (needs_snapshot && !loom_vector_packet_private_staging_allowed(policy) &&
      native_slices && deferred) {
    // The whole graph cannot stream or expand here. Slices let the final
    // component planner split its arithmetic and preserve the original reads.
    return loom_vector_packet_store_captured_value(
        &packetization, &shape, &destination, store_footprint.value,
        /*first_lane=*/0, out_rewritten);
  }
  // Overlap forbids replay. If the extra slice per store would overflow the
  // static budget, capture the inputs once at the loads. Final arithmetic
  // can then pass exact SSA packets all the way to the destination.
  if (!can_interleave && !bounded_slices &&
      shape.chunk_count <= LOOM_VECTOR_PACKET_STATIC_OP_LIMIT &&
      !loom_vector_packet_private_staging_allowed(policy) &&
      (scalar_memory_for_compute || packetization.maximum_result_count == 0 ||
       deferred) &&
      (!loom_vector_packet_store_needs_window(&store_footprint,
                                              shape.chunk_count, 0) ||
       loom_vector_transfer_can_project(context, op, shape.lane_count))) {
    return loom_vector_packet_preserve_memory_load_components(
        &packetization, &shape, out_rewritten);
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
  loom_value_id_t staging_view = LOOM_VALUE_ID_INVALID;
  if (!can_interleave) {
    if (!loom_vector_packet_private_staging_allowed(policy)) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_vector_packet_build_staging_view(
        &packetization, store_footprint.vector_type, &shape, op,
        &staging_view));
  }

  // If even the results outgrow the bank, pair packets in each loop
  // iteration. The same static budget limits the size of the paired body.
  uint32_t loop_chunks = bounded_snapshot ? 2u : 1u;
  if (can_interleave && overlap_bitcasts && !has_snapshots) {
    loop_chunks = loom_vector_packet_bitcast_group_size(&packetization, &shape);
  }
  return loom_vector_packet_stream_stores(&packetization, &shape, &destination,
                                          NULL, loop_chunks, staging_view,
                                          out_rewritten);
}

iree_status_t loom_vector_packet_partition_computation_store(
    loom_rewriter_t* rewriter, loom_op_t* store, uint16_t packet_bits,
    const loom_view_region_table_t* view_regions,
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
      .view_regions = view_regions,
      .read_motion_barriers = *read_barriers,
      .vector_packet_policy = &policy};
  iree_status_t status = loom_vector_packet_legalize_store(
      &context, store, &policy, out_rewritten);
  *read_barriers = context.read_motion_barriers;
  return status;
}
