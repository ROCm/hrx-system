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
  // Deferral would lose packet-local provenance or widen a shared conversion.
  LOOM_VECTOR_COMPONENT_REQUIRE_PACKETS,
};

// Register-only targets must keep the same packets for all consumers of a
// computed result or an input load. A single terminal can stream instead.
typedef uint8_t loom_vector_component_snapshot_flags_t;
enum loom_vector_component_snapshot_flag_bits_e {
  LOOM_VECTOR_COMPONENT_SNAPSHOT_STORED = 1u << 0,
  LOOM_VECTOR_COMPONENT_SNAPSHOT_MULTIPLE_TERMINALS = 1u << 1,
  LOOM_VECTOR_COMPONENT_SNAPSHOT_CONVERSION = 1u << 2,
  LOOM_VECTOR_COMPONENT_SNAPSHOT_SHARED =
      LOOM_VECTOR_COMPONENT_SNAPSHOT_STORED |
      LOOM_VECTOR_COMPONENT_SNAPSHOT_MULTIPLE_TERMINALS,
};

typedef struct loom_vector_component_store_t {
  // Earliest store that can retire groups of computed packets.
  loom_op_t* op;
  // Escaping component member consumed by this store.
  uint32_t member_index;
  // Number of results to collect before each set of writes.
  uint32_t group_size;
  // Borrowed coordinates and cache hints for the selected native packets.
  loom_vector_packet_memory_t memory;
  // Optional authored contract retained for rewrite reporting.
  const loom_target_contract_query_result_t* authored_query_result;
} loom_vector_component_store_t;

typedef struct loom_vector_component_record_t {
  // Authored decomposable operation.
  loom_op_t* op;
  // Union-find parent record.
  uint32_t parent_index;
  // Next member in the union-find root's circular member list.
  uint32_t union_next_member_index;
  // Number of members owned by this union-find root.
  uint16_t union_member_count;
  // Members emitting an operation per packet. Shape aliases only forward SSA.
  uint16_t union_op_count;
  // Sole stored value reached through zero or more shape-only casts.
  loom_value_id_t store_value;
  union {
    // Latest block ordinal of this root while forming components.
    uint64_t union_last_block_ordinal;
    // After memory selection, optional store owned by the final member.
    loom_vector_component_store_t* grouped_store;
  };
  // Compact component ordinal, remapped to the emission owner after selection.
  uint32_t component_index;
  // Next member of the early terminal batch, then of the compact component.
  uint32_t next_member_index;
  // Previous component member in producer-before-consumer order.
  uint32_t previous_member_index;
  // Packet result produced while materializing one chunk.
  loom_value_id_t packet;
  // Logical lane count shared by the component.
  uint32_t lane_count;
  // One-based record feeding the sole packet terminal, SHARED_TERMINAL for
  // multiple terminals, or zero if any path escapes the packet consumers.
  uint32_t packet_terminal;
  // Admitted packet widths for this operation, by policy ordinal.
  uint64_t candidate_bits;
  // Candidate widths whose contract requires packet-local producer provenance.
  uint64_t producer_closure_candidate_bits;
  // Operations created while materializing packets and an escaping aggregate.
  uint64_t created_op_count;
  // Authored target-contract result retained for downstream legalization.
  loom_target_contract_query_result_t authored_query_result;
  // Lanes per packet of the widest input or result along a pure pointwise
  // chain. Zero if this expression does not participate in window selection.
  uint16_t window_packet_lanes;
  // Result transfer width for large-window planning, or the widest
  // aligned static slice within the target's native width otherwise.
  uint16_t result_packet_lanes;
  // Transfer width selected by a composed producer before compaction.
  uint16_t store_packet_bits;
  // True when non-operand references prevent ordinary SSA replacement.
  uint8_t blocked : 1;
  // True when this root contains an operation requiring packet legalization.
  uint8_t demanded : 1;
  // True when the result escapes the selected component.
  uint8_t escapes : 1;
  // True when the operation only aliases the row-major shape of its operand.
  uint8_t shape_alias : 1;
  // The exact origin consumed by the authored contract requires packets.
  uint8_t origin_requires_packets : 1;
  // A window consumer requested whole packets at the narrowing producer.
  uint8_t compact_requested : 1;
  // A single computation also needs an input selection per packet.
  uint8_t selects_input : 1;
  // The authored unary conversion already has multiple uses before a
  // downstream projection can split a single arithmetic consumer.
  uint8_t shared_conversion : 1;
  // Strongest partition requirement in the union.
  loom_vector_component_partition_t union_partition : 4;
  // Every use selects a fixed scalar lane, or one use selects a dynamic lane.
  uint8_t scalar_extracts : 1;
  // Register requirements of the terminal paths and their retained closure.
  loom_vector_component_snapshot_flags_t snapshot_flags : 3;
} loom_vector_component_record_t;

typedef struct loom_vector_component_producer_closure_t {
  // Union-find parent record for the packet-local producer closure.
  uint32_t parent_index;
  // First per-operand producer index for a materialized closure member.
  uint32_t retained_producer_offset;
  // Packet results retained for consumers in later closure components.
  loom_value_id_t* retained_packets;
  // Earliest claimed read in the local domain's definition order.
  loom_value_ordinal_t first_load_ordinal;
  // Distinct input loads first claimed by this record.
  uint16_t retained_load_count;
  // True when the operation belongs to this packet-local producer closure.
  uint8_t demanded : 1;
  // True when whole-vector provenance requires the complete producer chain.
  uint8_t provenance_demanded : 1;
  // A member of this closure already uses the widest of two tied partitions.
  uint8_t preserve_widest : 1;
  // An owned transfer has not yet exposed its physical row boundaries.
  uint8_t linearize_memory : 1;
  // A shared result can issue stores at its first use.
  uint8_t group_stores : 1;
  // True when any component cannot materialize the shared partition.
  uint8_t selection_rejected : 1;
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
  // First member in producer-before-consumer order.
  uint32_t first_member_index;
  // Final member and insertion point for the component's arithmetic.
  uint32_t last_member_index;
  // Logical lane count shared by all members.
  uint32_t lane_count;
  // Number of packets in either minimum-cost partition.
  uint32_t packet_count;
  // Widest admitted partition, or zero when the component must stay authored.
  uint16_t widest_lanes;
  // Narrower uniform split with the same packet count, or zero.
  uint16_t uniform_lanes;
  // Selected packet lane count, or zero when the component remains authored.
  uint16_t packet_lane_count;
  // Members up to the join limit, or zero after joining a consumer.
  uint8_t member_count;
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
  // One root per demanded record, decremented by each successful union.
  uint32_t component_count;
  // First terminal with a selected computation width or scalar projection.
  uint32_t first_computation_terminal;
};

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
  return producer->op->parent_block == record->op->parent_block
             ? producer_index
             : LOOM_VECTOR_COMPONENT_INDEX_INVALID;
}

static inline bool loom_vector_component_producer_closure_demanded(
    const loom_vector_component_plan_t* plan, uint32_t record_index) {
  return plan->producer_closures != NULL &&
         plan->producer_closures[record_index].demanded;
}

// Records the limiting transfer widths for large-window planning.
void loom_vector_component_classify_window_widths(
    const loom_vector_component_plan_t* plan,
    loom_vector_component_record_t* record, const loom_value_t* result);

// Records a static slice's requested width on the preceding producer.
void loom_vector_component_record_window(loom_vector_component_plan_t* plan,
                                         const loom_op_t* slice);

// Projects fixed windows and propagates their remaining terminal demands to
// producers in reverse definition order. A projection invalidates the plan.
iree_status_t loom_vector_component_prepare_terminals(
    loom_vector_component_plan_t* plan, uint32_t* out_rewritten_op_count);

// When no native packet exists, an extract can project the observed lanes
// and a store can stream the computation at the recipe's working width.
void loom_vector_component_select_computation(
    loom_vector_component_plan_t* plan, uint32_t record_index);

// Applies the queued partitions before the consumer claims a native width.
iree_status_t loom_vector_component_rewrite_terminals(
    loom_vector_component_plan_t* plan, uint32_t* out_rewritten_op_count);

// Places closed partial expressions at their first consumers and uses
// overlapping windows when doing so eliminates more than |expansion_limit|
// arithmetic copies. A rewrite invalidates this iteration's plan.
iree_status_t loom_vector_component_pack_overlapping_windows(
    const loom_vector_component_plan_t* plan, uint32_t expansion_limit,
    uint32_t* out_rewritten_op_count);

// Selects placement for the admitted packet computations and materializes
// them in dominance order. All memory and provenance decisions must be final
// before replacements invalidate the authored graph and its target queries.
iree_status_t loom_vector_component_rewrite(loom_vector_component_plan_t* plan,
                                            uint32_t* out_rewritten_op_count);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_COMPONENT_PACKET_REWRITE_H_
