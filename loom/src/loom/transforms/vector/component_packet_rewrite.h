// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Private plan shared by vector component selection and packet rewriting.

#ifndef LOOM_TRANSFORMS_VECTOR_COMPONENT_PACKET_REWRITE_H_
#define LOOM_TRANSFORMS_VECTOR_COMPONENT_PACKET_REWRITE_H_

#include "loom/ir/local_value_domain.h"
#include "loom/ops/vector/construction.h"
#include "loom/ops/vector/ops.h"
#include "loom/transforms/vector/component_packet_legalization.h"
#include "loom/transforms/vector/packet_load.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LOOM_VECTOR_COMPONENT_INDEX_INVALID UINT32_MAX
#define LOOM_VECTOR_COMPONENT_SHARED_TERMINAL UINT32_MAX

// The strongest requirement of any member governs the proposed union.
typedef uint8_t loom_vector_component_partition_t;
enum loom_vector_component_partition_e {
  // One store or static extract can consume the entire expression.
  LOOM_VECTOR_COMPONENT_PREFER_TERMINAL = 0,
  // Preserve shared calculations in bounded packets during final legalization.
  LOOM_VECTOR_COMPONENT_PREFER_PACKETS,
  // Additional static subdivisions would replicate costly target operations.
  LOOM_VECTOR_COMPONENT_PREFER_AGGREGATE,
  // Consumer contracts require packet-local producer provenance.
  LOOM_VECTOR_COMPONENT_REQUIRE_PACKETS,
};

typedef struct loom_vector_component_record_t {
  // Authored decomposable operation.
  loom_op_t* op;
  // Union-find parent record.
  uint32_t parent_index;
  // Next member in the union-find root's circular member list.
  uint32_t union_next_member_index;
  // Number of members owned by this union-find root.
  uint32_t union_member_count;
  // Sole stored value reached through zero or more shape-only casts.
  loom_value_id_t store_value;
  // Latest block ordinal owned by this union-find root.
  uint64_t union_last_block_ordinal;
  // Compact component ordinal assigned after classification.
  uint32_t component_index;
  // Next member of the early store batch, then of the compact component.
  uint32_t next_member_index;
  // Previous component member in dominance order.
  uint32_t previous_member_index;
  // Packet result produced while materializing one chunk.
  loom_value_id_t packet;
  // Logical lane count shared by the component.
  uint32_t lane_count;
  // One-based record feeding the sole packet terminal, SHARED_TERMINAL for
  // multiple terminals, or zero if any path escapes the packet consumers.
  uint32_t packet_terminal;
  // Target-native packet candidates for this operation, by policy ordinal.
  uint64_t candidate_bits;
  // Candidate widths whose contract requires packet-local producer provenance.
  uint64_t producer_closure_candidate_bits;
  // Operations created while materializing packets and an escaping aggregate.
  uint64_t created_op_count;
  // Authored target-contract result retained for downstream legalization.
  loom_target_contract_query_result_t authored_query_result;
  // True when non-operand references prevent ordinary SSA replacement.
  bool blocked;
  // True when this root contains an operation requiring packet legalization.
  bool demanded;
  // True when the result escapes the selected component.
  bool escapes;
  // True when the operation only aliases the row-major shape of its operand.
  uint8_t shape_alias : 1;
  // The exact origin consumed by the authored contract requires packets.
  uint8_t origin_requires_packets : 1;
  // Strongest partition requirement in the union.
  loom_vector_component_partition_t union_partition;
  // Minimum cost of one packet when an input needs a separate selection.
  uint8_t minimum_packet_op_count;
  // Transfer width selected by a composed producer before compaction.
  uint16_t store_packet_bits;
} loom_vector_component_record_t;

typedef struct loom_vector_component_producer_closure_t {
  // Union-find parent record for the packet-local producer closure.
  uint32_t parent_index;
  // Offset of retained cross-component producer indices, or invalid.
  uint32_t retained_producer_offset;
  // Packet results retained for consumers in later closure components.
  loom_value_id_t* retained_packets;
  // Logical lane width of each retained packet.
  uint32_t retained_packet_lane_count;
  // Number of entries in |retained_packets|.
  uint32_t retained_packet_count;
  // True when the operation belongs to this packet-local producer closure.
  bool demanded;
  // True when whole-vector provenance requires the complete producer chain.
  bool provenance_demanded;
  // True when any component cannot materialize the shared partition.
  bool selection_rejected;
} loom_vector_component_producer_closure_t;

typedef uint8_t loom_vector_component_action_t;
enum loom_vector_component_action_e {
  LOOM_VECTOR_COMPONENT_RETAIN = 0,
  LOOM_VECTOR_COMPONENT_DEFER_TO_STORE,
  LOOM_VECTOR_COMPONENT_MATERIALIZE,
};

typedef struct loom_vector_component_t {
  // Unique source loads selected before mutation, in emission order.
  loom_vector_packet_load_plan_t* load_plans;
  // First member in dominance order.
  uint32_t first_member_index;
  // Last member in dominance order.
  uint32_t last_member_index;
  // Number of member operations.
  uint32_t member_count;
  // Logical lane count shared by all members.
  uint32_t lane_count;
  // Selected packet lane count, or zero when the component remains authored.
  uint32_t packet_lane_count;
  // Number of packets required by |packet_lane_count|.
  uint32_t packet_count;
  // Target-native packet candidates shared by every member.
  uint64_t candidate_bits;
  // True when a member violates source IR rather than target capability.
  bool blocked;
  // Disposition after native width, static budget, and memory root selection.
  loom_vector_component_action_t action;
} loom_vector_component_t;

typedef struct loom_vector_component_retained_load_t {
  // Native lane candidates admitted by the memory root.
  uint64_t candidate_bits;
  // First component record consuming the root, one-based.
  uint32_t first_consumer_record_index;
  // A preceding component already owns this load's selected emission plan.
  bool planned;
} loom_vector_component_retained_load_t;

struct loom_vector_component_plan_t {
  // Active target legalization context.
  loom_target_legalization_context_t* context;
  // Optional callbacks for authored-operation rewrites and deferrals.
  loom_vector_component_packet_callbacks_t callbacks;
  // Dense one-based record index keyed by local value ordinal.
  uint32_t* value_record_indices;
  // Retained memory roots keyed by local value ordinal.
  loom_vector_component_retained_load_t* retained_loads;
  // Original producer records retained across component rewrites.
  uint32_t* retained_producer_record_indices;
  // Optional state for packet-local producer closures.
  loom_vector_component_producer_closure_t* producer_closures;
  // Dominance-ordered decomposable operation records.
  loom_vector_component_record_t* records;
  // Number of initialized records.
  uint32_t record_count;
  // Maximum number of records backed by |records|.
  uint32_t record_capacity;
  // Compact components in reverse insertion-anchor order.
  loom_vector_component_t* components;
  // Number of initialized components.
  uint32_t component_count;
  // Number of authored operations requiring packet legalization.
  uint32_t demanded_record_count;
  // First terminal in the batch of stores with a selected computation width.
  uint32_t first_computation_store_index;
};

static inline bool loom_vector_component_static_lane_count(
    loom_type_t type, uint32_t* out_lane_count) {
  *out_lane_count = 0;
  uint64_t lane_count = 0;
  if (!loom_type_is_vector(type) || !loom_type_is_all_static(type) ||
      !loom_type_static_element_count(type, &lane_count) || lane_count < 1 ||
      lane_count > UINT32_MAX) {
    return false;
  }
  *out_lane_count = (uint32_t)lane_count;
  return true;
}

static inline loom_type_t loom_vector_component_packet_type(
    loom_type_t source_type, uint32_t lane_count) {
  return loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, loom_type_element_type(source_type),
      loom_dim_pack_static(lane_count),
      loom_type_rank(source_type) == 1 ? source_type.encoding_id : 0);
}

// Uniform inputs need only one splat per distinct packet width.
static inline bool loom_vector_component_is_uniform(const loom_op_t* op) {
  return op && (loom_vector_literal_splat_isa(op) || loom_vector_splat_isa(op));
}

static inline uint32_t loom_vector_component_record_for_value(
    const loom_vector_component_plan_t* plan, loom_value_id_t value_id) {
  const loom_value_ordinal_t ordinal = loom_local_value_domain_try_ordinal(
      plan->context->value_domain, value_id);
  if (ordinal == LOOM_VALUE_ORDINAL_INVALID ||
      ordinal >= plan->context->value_domain->definition_count) {
    return LOOM_VECTOR_COMPONENT_INDEX_INVALID;
  }
  const uint32_t one_based_index = plan->value_record_indices[ordinal];
  return one_based_index == 0 ? LOOM_VECTOR_COMPONENT_INDEX_INVALID
                              : one_based_index - 1u;
}

// Returns the direct same-block, same-lane decomposable producer while the
// authored operand is still present. Component materialization may replace an
// earlier producer use, so cross-component provenance edges are retained
// separately before rewriting begins.
static inline uint32_t loom_vector_component_direct_producer_record(
    const loom_vector_component_plan_t* plan,
    const loom_vector_component_record_t* record, uint16_t operand_index) {
  const loom_value_id_t operand =
      loom_op_const_operands(record->op)[operand_index];
  const uint32_t producer_index =
      loom_vector_component_record_for_value(plan, operand);
  if (producer_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    return LOOM_VECTOR_COMPONENT_INDEX_INVALID;
  }
  const loom_vector_component_record_t* producer =
      &plan->records[producer_index];
  return producer->op->parent_block == record->op->parent_block &&
                 producer->lane_count == record->lane_count
             ? producer_index
             : LOOM_VECTOR_COMPONENT_INDEX_INVALID;
}

static inline bool loom_vector_component_producer_closure_demanded(
    const loom_vector_component_plan_t* plan, uint32_t record_index) {
  return plan->producer_closures != NULL &&
         plan->producer_closures[record_index].demanded;
}

static inline bool loom_vector_component_record_is_internal_operand(
    const loom_vector_component_plan_t* plan,
    const loom_vector_component_t* component, uint32_t producer_record_index) {
  return producer_record_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID &&
         plan->records[producer_record_index].component_index ==
             plan->records[component->first_member_index].component_index;
}

// Applies a component in dominance order. All memory queries and producer
// closure decisions for the function must be complete before the first call.
// Replacements may invalidate the authored graph and its target queries.
iree_status_t loom_vector_component_materialize(
    loom_vector_component_plan_t* plan, loom_vector_component_t* component,
    uint32_t* out_rewritten_op_count);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_COMPONENT_PACKET_REWRITE_H_
