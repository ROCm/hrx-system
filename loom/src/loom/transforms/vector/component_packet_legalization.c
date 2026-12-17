// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/component_packet_legalization.h"

#include <string.h>

#include "loom/ir/local_value_domain.h"
#include "loom/ir/module.h"
#include "loom/ir/scalar_type.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/vector/construction.h"
#include "loom/ops/vector/ops.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/contract.h"
#include "loom/transforms/vector/packet_legalization.h"
#include "loom/transforms/vector/packet_load.h"
#include "loom/transforms/vector/packet_materialization.h"
#include "loom/transforms/vector/packet_plan.h"
#include "loom/util/fact_origin.h"
#include "loom/util/fact_vector_partition.h"

#define LOOM_VECTOR_COMPONENT_INDEX_INVALID UINT32_MAX
#define LOOM_VECTOR_COMPONENT_SHARED_TERMINAL UINT32_MAX

// Limit the number of statically emitted packet operations per component.
// A terminal can consume a larger expression with a single packet loop.
#define LOOM_VECTOR_COMPONENT_PACKET_OP_LIMIT 64u
#define LOOM_VECTOR_COMPONENT_MEMBER_LIMIT \
  (LOOM_VECTOR_COMPONENT_PACKET_OP_LIMIT / 2u)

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
  // Next component member in dominance order.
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
  bool shape_alias;
  // The exact origin consumed by the authored contract requires packets.
  bool origin_requires_packets;
  // Strongest partition requirement in the union.
  loom_vector_component_partition_t union_partition;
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

typedef enum loom_vector_component_candidate_scope_e {
  LOOM_VECTOR_COMPONENT_CANDIDATE_SCOPE_REJECTED_ROOTS = 0,
  LOOM_VECTOR_COMPONENT_CANDIDATE_SCOPE_LEGAL_PRODUCERS = 1,
} loom_vector_component_candidate_scope_t;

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
};

typedef struct loom_vector_component_external_t {
  // Current SSA value captured outside the component.
  loom_value_id_t source;
  // First packet offset requiring a new value from this source.
  uint32_t next_offset;
  // Uniform source or rank-one row-major vector used for packet slicing.
  loom_value_id_t linear_source;
  // Materialized packet valid up to |next_offset|.
  loom_value_id_t packet;
} loom_vector_component_external_t;

static bool loom_vector_component_static_lane_count(loom_type_t type,
                                                    uint32_t* out_lane_count) {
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

static loom_type_t loom_vector_component_packet_type(loom_type_t source_type,
                                                     uint32_t lane_count) {
  return loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, loom_type_element_type(source_type),
      loom_dim_pack_static(lane_count),
      loom_type_rank(source_type) == 1 ? source_type.encoding_id : 0);
}

static uint32_t loom_vector_component_expansion_op_limit(
    const loom_target_vector_packet_policy_t* policy) {
  return policy->maximum_component_expansion_op_count != 0
             ? policy->maximum_component_expansion_op_count
             : LOOM_VECTOR_COMPONENT_PACKET_OP_LIMIT;
}

// Keep widths whose static expansion fits one component. Applying this before
// union preserves the opportunity to select each smaller group independently.
static uint64_t loom_vector_component_bounded_candidates(
    const loom_target_vector_packet_policy_t* policy, uint32_t lane_count,
    uint32_t member_count, uint64_t candidate_bits) {
  const uint32_t packet_count_limit =
      loom_vector_component_expansion_op_limit(policy) / member_count;
  for (uint8_t i = 0; i < policy->native_lane_count_count; ++i) {
    const uint64_t candidate_bit = (uint64_t)1u << i;
    if ((candidate_bits & candidate_bit) == 0) {
      continue;
    }
    const uint32_t packet_count =
        (lane_count - 1u) / policy->native_lane_counts[i] + 1u;
    if (packet_count > packet_count_limit) {
      candidate_bits &= ~candidate_bit;
    }
  }
  return candidate_bits;
}

// A decomposable op shares one row-major lane interval across its result
// and vector operands. A shape-only bitcast shares the packet type too,
// so it can forward its operand without regrouping any element bits.
static bool loom_vector_component_describe(const loom_module_t* module,
                                           const loom_op_t* op,
                                           uint32_t* out_lane_count,
                                           bool* out_shape_alias) {
  *out_lane_count = 0;
  *out_shape_alias = false;
  const bool bitcast = loom_vector_bitcast_isa(op);
  if (op->result_count != 1 || op->region_count != 0 ||
      op->successor_count != 0 ||
      (!bitcast && !iree_all_bits_set(loom_op_effective_traits(module, op),
                                      LOOM_TRAIT_DECOMPOSABLE))) {
    return false;
  }
  const loom_type_t result_type =
      loom_module_value_type(module, loom_op_const_results(op)[0]);
  uint32_t lane_count = 0;
  if (!loom_vector_component_static_lane_count(result_type, &lane_count) ||
      lane_count <= 1) {
    return false;
  }
  const loom_value_id_t* operands = loom_op_const_operands(op);
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const loom_type_t operand_type =
        loom_module_value_type(module, operands[i]);
    if (!loom_type_is_vector(operand_type)) {
      continue;
    }
    uint32_t operand_lane_count = 0;
    if (!loom_vector_component_static_lane_count(operand_type,
                                                 &operand_lane_count) ||
        operand_lane_count != lane_count) {
      return false;
    }
    if (bitcast) {
      // Equal lane counts in a verified bitcast preserve each element's
      // bits. A type-changing cast still needs a cast in each packet.
      *out_shape_alias = loom_type_equal(
          loom_vector_component_packet_type(operand_type, lane_count),
          loom_vector_component_packet_type(result_type, lane_count));
    }
  }
  *out_lane_count = lane_count;
  return true;
}

// Each packet forwards one SSA value through a row-major shape alias. There
// is no instruction to select, but both the packet and its tail need carriers.
static uint64_t loom_vector_component_alias_candidates(
    const loom_target_legalization_context_t* context, const loom_op_t* op,
    uint32_t lane_count) {
  const loom_type_t type = loom_vector_component_packet_type(
      loom_module_value_type(context->module, loom_vector_bitcast_result(op)),
      lane_count);
  const loom_target_vector_packet_policy_t* policy =
      context->vector_packet_policy;
  uint64_t candidates = 0;
  for (uint8_t i = 0; i < policy->native_lane_count_count; ++i) {
    const uint32_t width = policy->native_lane_counts[i];
    if (width == 0 || width >= lane_count) {
      continue;
    }
    const loom_vector_packet_shape_t shape = {.lane_count = lane_count,
                                              .chunk_lane_count = width};
    if (loom_vector_packet_shape_has_source_carriers(context, type, &shape)) {
      candidates |= (uint64_t)1u << i;
    }
  }
  return candidates;
}

iree_status_t loom_vector_component_packet_op_has_vector_candidate(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    const loom_target_contract_query_result_t* authored_query_result,
    bool* out_has_candidate) {
  *out_has_candidate = false;
  uint32_t lane_count = 0;
  bool shape_alias = false;
  const bool is_load = loom_vector_load_isa(op);
  if (is_load) {
    if (!iree_any_bit_set(
            context->vector_packet_policy->flags,
            LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_MEMORY_ROOT_COMPONENTS) ||
        !loom_vector_component_static_lane_count(
            loom_module_value_type(context->module,
                                   loom_vector_load_result(op)),
            &lane_count)) {
      return iree_ok_status();
    }
  } else if (!loom_vector_component_describe(context->module, op, &lane_count,
                                             &shape_alias)) {
    return iree_ok_status();
  }
  const loom_value_id_t result = loom_op_const_results(op)[0];
  const loom_value_t* result_value = loom_module_value(context->module, result);
  if (loom_value_has_attribute_uses(result_value) ||
      loom_module_value_has_type_uses(context->module, result) ||
      authored_query_result->outcome == LOOM_TARGET_CONTRACT_QUERY_INVALID_IR ||
      (authored_query_result->outcome == LOOM_TARGET_CONTRACT_QUERY_LEGAL &&
       loom_target_legalization_op_has_source_vector_carriers(context, op))) {
    return iree_ok_status();
  }
  uint64_t candidate_bits = 0;
  if (is_load) {
    IREE_RETURN_IF_ERROR(loom_vector_packet_load_candidate_bits(
        context, op, context->vector_packet_policy,
        loom_module_value_type(context->module, result), &candidate_bits));
  } else if (shape_alias) {
    // The next component plan decides whether the new edge can forward
    // these packets or needs a target contract at an opaque boundary.
    candidate_bits =
        loom_vector_component_alias_candidates(context, op, lane_count);
  } else {
    uint64_t producer_closure_candidate_bits = 0;
    IREE_RETURN_IF_ERROR(loom_vector_packet_component_candidate_bits(
        context, op, lane_count, &candidate_bits,
        &producer_closure_candidate_bits));
  }
  for (uint8_t i = 0;
       i < context->vector_packet_policy->native_lane_count_count; ++i) {
    if (context->vector_packet_policy->native_lane_counts[i] > 1u &&
        iree_any_bit_set(candidate_bits, (uint64_t)1u << i)) {
      *out_has_candidate = true;
      break;
    }
  }
  return iree_ok_status();
}

static const loom_op_t* loom_vector_component_user_anchor(
    const loom_op_t* user_op, const loom_block_t* source_block) {
  const loom_op_t* anchor = user_op;
  while (anchor != NULL && anchor->parent_block != source_block) {
    anchor = anchor->parent_op;
  }
  return anchor;
}

static uint32_t loom_vector_component_find_root(
    loom_vector_component_plan_t* plan, uint32_t record_index) {
  uint32_t root_index = record_index;
  while (plan->records[root_index].parent_index != root_index) {
    root_index = plan->records[root_index].parent_index;
  }
  while (record_index != root_index) {
    const uint32_t parent_index = plan->records[record_index].parent_index;
    plan->records[record_index].parent_index = root_index;
    record_index = parent_index;
  }
  return root_index;
}

static uint32_t loom_vector_component_record_for_value(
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
static uint32_t loom_vector_component_direct_producer_record(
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

// Preserves an authored native contract when packetizing its origin would
// otherwise discard the whole-vector provenance it consumes. The exact-origin
// fact names that producer directly, and dominance-order classification has
// already retained its packet demand. An origin left authored needs no closure.
static bool loom_vector_component_origin_requires_packets(
    const loom_vector_component_plan_t* plan,
    const loom_vector_component_record_t* record) {
  if (record->blocked ||
      !iree_any_bit_set(
          record->authored_query_result.projection_flags,
          LOOM_TARGET_CONTRACT_PROJECTION_FLAG_ROOT_PRODUCER_CLOSURE)) {
    return false;
  }
  for (uint16_t i = 0; i < record->op->operand_count; ++i) {
    // A retained native operand keeps its whole-value provenance even when
    // its own input is assembled from packets. Its consumers need not inherit
    // the packet width of that input's producer.
    const uint32_t operand_index = loom_vector_component_record_for_value(
        plan, loom_op_const_operands(record->op)[i]);
    if (operand_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
      const loom_vector_component_record_t* operand =
          &plan->records[operand_index];
      if (!operand->demanded &&
          operand->authored_query_result.outcome ==
              LOOM_TARGET_CONTRACT_QUERY_LEGAL &&
          operand->authored_query_result.selected_descriptor != NULL) {
        continue;
      }
    }
    loom_value_fact_exact_lane_origin_t origin;
    if (!loom_value_fact_table_query_exact_lane_origin(
            plan->context->fact_table, plan->context->module,
            loom_op_const_operands(record->op)[i], &origin)) {
      continue;
    }
    const uint32_t producer_index =
        loom_vector_component_record_for_value(plan, origin.source_value_id);
    if (producer_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
      continue;
    }
    const loom_vector_component_record_t* producer =
        &plan->records[producer_index];
    if (!producer->blocked && producer->demanded &&
        producer->op->parent_block == record->op->parent_block &&
        producer->lane_count == record->lane_count) {
      return true;
    }
  }
  return false;
}

static iree_status_t loom_vector_component_classify_op(
    loom_vector_component_plan_t* plan, loom_op_t* op) {
  uint32_t lane_count = 0;
  bool shape_alias = false;
  if (!loom_vector_component_describe(plan->context->module, op, &lane_count,
                                      &shape_alias)) {
    return iree_ok_status();
  }
  IREE_ASSERT_LT(plan->record_count, plan->record_capacity);
  const uint32_t record_index = plan->record_count++;
  loom_vector_component_record_t* record = &plan->records[record_index];
  const loom_value_id_t result = loom_op_const_results(op)[0];
  const loom_value_t* result_value =
      loom_module_value(plan->context->module, result);
  *record = (loom_vector_component_record_t){
      .op = op,
      .parent_index = record_index,
      .union_next_member_index = record_index,
      .union_member_count = 1,
      .store_value = LOOM_VALUE_ID_INVALID,
      .union_last_block_ordinal = op->block_ordinal,
      .component_index = LOOM_VECTOR_COMPONENT_INDEX_INVALID,
      .next_member_index = LOOM_VECTOR_COMPONENT_INDEX_INVALID,
      .previous_member_index = LOOM_VECTOR_COMPONENT_INDEX_INVALID,
      .packet = LOOM_VALUE_ID_INVALID,
      .lane_count = lane_count,
      .shape_alias = shape_alias,
  };
  IREE_RETURN_IF_ERROR(loom_target_legalization_query_contract(
      plan->context, op, &record->authored_query_result));
  record->blocked =
      loom_value_has_attribute_uses(result_value) ||
      loom_module_value_has_type_uses(plan->context->module, result) ||
      record->authored_query_result.outcome ==
          LOOM_TARGET_CONTRACT_QUERY_INVALID_IR;
  record->origin_requires_packets =
      loom_vector_component_origin_requires_packets(plan, record);
  record->demanded = record->origin_requires_packets ||
                     (record->authored_query_result.outcome !=
                          LOOM_TARGET_CONTRACT_QUERY_INVALID_IR &&
                      (record->authored_query_result.outcome !=
                           LOOM_TARGET_CONTRACT_QUERY_LEGAL ||
                       !loom_target_legalization_op_has_source_vector_carriers(
                           plan->context, op)));
  if (record->demanded) {
    ++plan->demanded_record_count;
  }

  const loom_value_ordinal_t result_ordinal =
      loom_local_value_domain_ordinal(plan->context->value_domain, result);
  IREE_ASSERT_EQ(plan->value_record_indices[result_ordinal], 0u);
  plan->value_record_indices[result_ordinal] = record_index + 1u;
  return iree_ok_status();
}

// A store consumes successive packets. A static scalar extract consumes one
// known lane in one packet. A single such use names its source record as the
// terminal. Inheriting the identity in reverse dominance order distinguishes
// repeated operands and reconverging paths from independent consumers. Only
// a shape alias passes the exact stored value back to its producer.
static void loom_vector_component_classify_packet_terminal_ownership(
    loom_vector_component_plan_t* plan) {
  for (uint32_t record_index = plan->record_count; record_index > 0;
       --record_index) {
    loom_vector_component_record_t* record = &plan->records[record_index - 1u];
    if (record->blocked) {
      continue;
    }
    const loom_value_id_t result = loom_op_const_results(record->op)[0];
    const loom_value_t* result_value =
        loom_module_value(plan->context->module, result);
    uint32_t terminal = 0;
    const loom_use_t* use = NULL;
    loom_value_for_each_use(result_value, use) {
      const loom_op_t* user_op = loom_use_user_op(*use);
      if (user_op->parent_block != record->op->parent_block) {
        terminal = 0;
        break;
      }
      const bool store = loom_vector_store_isa(user_op) &&
                         loom_vector_store_value(user_op) == result;
      if (store ||
          (loom_vector_extract_isa(user_op) &&
           loom_vector_extract_indices(user_op).count == 0 &&
           loom_type_is_scalar(loom_module_value_type(
               plan->context->module, loom_vector_extract_result(user_op))))) {
        terminal = result_value->use_count == 1
                       ? record_index
                       : LOOM_VECTOR_COMPONENT_SHARED_TERMINAL;
        if (store && result_value->use_count == 1) {
          record->store_value = result;
        }
        continue;
      }
      if (user_op->result_count != 1) {
        terminal = 0;
        break;
      }
      const uint32_t consumer_index = loom_vector_component_record_for_value(
          plan, loom_op_const_results(user_op)[0]);
      if (consumer_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID ||
          plan->records[consumer_index].lane_count != record->lane_count ||
          !plan->records[consumer_index].packet_terminal) {
        terminal = 0;
        break;
      }
      const loom_vector_component_record_t* consumer =
          &plan->records[consumer_index];
      if (consumer->shape_alias && result_value->use_count == 1) {
        record->store_value = consumer->store_value;
      }
      const uint32_t consumer_terminal = consumer->packet_terminal;
      terminal = terminal && terminal != consumer_terminal
                     ? LOOM_VECTOR_COMPONENT_SHARED_TERMINAL
                     : consumer_terminal;
    }
    record->packet_terminal = terminal;
  }
}

static uint32_t loom_vector_component_operand_root(
    loom_vector_component_plan_t* plan,
    const loom_vector_component_record_t* record, uint16_t operand_index) {
  const uint32_t producer_index =
      loom_vector_component_direct_producer_record(plan, record, operand_index);
  if (producer_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    return LOOM_VECTOR_COMPONENT_INDEX_INVALID;
  }
  return loom_vector_component_find_root(plan, producer_index);
}

static bool loom_vector_component_root_is_first_operand(
    loom_vector_component_plan_t* plan,
    const loom_vector_component_record_t* record, uint16_t operand_index,
    uint32_t root_index) {
  for (uint16_t i = 0; i < operand_index; ++i) {
    if (loom_vector_component_operand_root(plan, record, i) == root_index) {
      return false;
    }
  }
  return true;
}

static bool loom_vector_component_root_is_selected(
    loom_vector_component_plan_t* plan,
    const loom_vector_component_record_t* record, uint32_t component_root_index,
    uint32_t root_index) {
  if (root_index == component_root_index) {
    return true;
  }
  // An undemanded operand remains at its authored position. It can consume
  // another operand's result before the proposed component insertion point.
  if (!plan->records[root_index].demanded) {
    return false;
  }
  for (uint16_t i = 0; i < record->op->operand_count; ++i) {
    if (loom_vector_component_operand_root(plan, record, i) == root_index) {
      return true;
    }
  }
  return false;
}

// Returns true when moving |root_index| to the prospective component's final
// operation would place a replacement after an external use. Demand has
// already identified every required producer; direct demanded roots become
// internal if the merge succeeds.
static bool loom_vector_component_root_has_early_external_use(
    loom_vector_component_plan_t* plan, uint32_t root_index,
    const loom_vector_component_record_t* record, uint32_t component_root_index,
    uint64_t insertion_ordinal) {
  uint32_t member_index = root_index;
  do {
    const loom_vector_component_record_t* member = &plan->records[member_index];
    const loom_value_id_t result = loom_op_const_results(member->op)[0];
    const loom_value_t* value =
        loom_module_value(plan->context->module, result);
    const loom_use_t* use = NULL;
    loom_value_for_each_use(value, use) {
      const loom_op_t* user_op = loom_use_user_op(*use);
      if (user_op->result_count == 1) {
        const uint32_t user_index = loom_vector_component_record_for_value(
            plan, loom_op_const_results(user_op)[0]);
        if (user_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
          const uint32_t user_root_index =
              loom_vector_component_find_root(plan, user_index);
          if (loom_vector_component_root_is_selected(
                  plan, record, component_root_index, user_root_index)) {
            continue;
          }
        }
      }
      const loom_op_t* anchor =
          loom_vector_component_user_anchor(user_op, record->op->parent_block);
      if (anchor != NULL && anchor->block_ordinal < insertion_ordinal) {
        return true;
      }
    }
    member_index = member->union_next_member_index;
  } while (member_index != root_index);
  return false;
}

static void loom_vector_component_merge_roots(
    loom_vector_component_plan_t* plan, uint32_t target_root_index,
    uint32_t source_root_index) {
  loom_vector_component_record_t* target = &plan->records[target_root_index];
  loom_vector_component_record_t* source = &plan->records[source_root_index];
  const uint32_t target_next_index = target->union_next_member_index;
  target->union_next_member_index = source->union_next_member_index;
  source->union_next_member_index = target_next_index;
  source->parent_index = target_root_index;
}

// Reshaping preserves the lane sequence of a packetized producer, a load we
// can split, or an input whose exact packets were retained by value analysis.
static bool loom_vector_component_can_forward_alias(
    const loom_vector_component_plan_t* plan,
    const loom_vector_component_record_t* record) {
  if (!record->packet_terminal) {
    return false;
  }
  const uint32_t producer_index =
      loom_vector_component_direct_producer_record(plan, record, 0);
  if (producer_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    return plan->records[producer_index].packet_terminal != 0;
  }
  const loom_value_id_t input_id = loom_vector_bitcast_input(record->op);
  const loom_value_t* input =
      loom_module_value(plan->context->module, input_id);
  const loom_op_t* producer =
      loom_value_is_block_arg(input) ? NULL : loom_value_def_op(input);
  if (producer && producer->parent_block == record->op->parent_block &&
      loom_vector_load_isa(producer)) {
    return true;
  }
  const loom_value_fact_vector_partition_t partition =
      loom_value_fact_table_query_vector_partition(plan->context->fact_table,
                                                   input_id);
  return partition.snapshot_lane_count != 0;
}

// Resolves projected packet contracts for one phase of demanded operations.
static iree_status_t loom_vector_component_classify_candidates(
    loom_vector_component_plan_t* plan,
    loom_vector_component_candidate_scope_t scope) {
  for (uint32_t record_index = 0; record_index < plan->record_count;
       ++record_index) {
    loom_vector_component_record_t* record = &plan->records[record_index];
    const bool authored_legal = record->authored_query_result.outcome ==
                                LOOM_TARGET_CONTRACT_QUERY_LEGAL;
    const bool scope_is_legal =
        scope == LOOM_VECTOR_COMPONENT_CANDIDATE_SCOPE_LEGAL_PRODUCERS;
    if (!record->demanded || record->blocked ||
        authored_legal != scope_is_legal) {
      continue;
    }
    if (record->shape_alias) {
      // Projection flattens both sides of a reshape into the same type.
      // That identity says nothing about access to the original shape at
      // an opaque boundary. Use its authored contract unless every packet
      // can flow directly from a producer to its terminal uses.
      if (authored_legal ||
          loom_vector_component_can_forward_alias(plan, record)) {
        record->candidate_bits = loom_vector_component_alias_candidates(
            plan->context, record->op, record->lane_count);
      }
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_vector_packet_component_candidate_bits(
        plan->context, record->op, record->lane_count, &record->candidate_bits,
        &record->producer_closure_candidate_bits));
  }
  return iree_ok_status();
}

static bool loom_vector_component_producer_closure_demanded(
    const loom_vector_component_plan_t* plan, uint32_t record_index) {
  return plan->producer_closures != NULL &&
         plan->producer_closures[record_index].demanded;
}

static bool loom_vector_component_result_requires_packet_retention(
    const loom_vector_component_plan_t* plan, uint32_t record_index) {
  const loom_op_t* op = plan->records[record_index].op;
  const loom_value_id_t result = loom_op_const_results(op)[0];
  return !loom_target_legalization_has_source_vector_carrier(
      plan->context, loom_module_value_type(plan->context->module, result),
      result);
}

static bool loom_vector_component_has_retained_packet_edge(
    loom_vector_component_plan_t* plan, uint32_t consumer_index,
    uint32_t producer_index) {
  return producer_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID &&
         !plan->records[consumer_index].blocked &&
         !plan->records[producer_index].blocked &&
         loom_vector_component_result_requires_packet_retention(plan,
                                                                producer_index);
}

static bool loom_vector_component_load_is_component_owned(
    const loom_vector_component_plan_t* plan, const loom_op_t* load_op,
    loom_value_id_t result) {
  const loom_value_t* result_value =
      loom_module_value(plan->context->module, result);
  if (loom_value_has_attribute_uses(result_value) ||
      loom_module_value_has_type_uses(plan->context->module, result)) {
    return false;
  }
  const loom_use_t* use = NULL;
  loom_value_for_each_use(result_value, use) {
    const loom_op_t* user_op = loom_use_user_op(*use);
    if (user_op->result_count != 1) {
      return false;
    }
    const uint32_t user_record_index = loom_vector_component_record_for_value(
        plan, loom_op_const_results(user_op)[0]);
    if (user_record_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID ||
        user_op->parent_block != load_op->parent_block ||
        !plan->records[user_record_index].packet_terminal) {
      return false;
    }
  }
  return true;
}

static loom_op_t* loom_vector_component_retained_load_for_operand(
    const loom_vector_component_plan_t* plan,
    const loom_vector_component_record_t* consumer, uint16_t operand_index,
    loom_value_ordinal_t* out_ordinal) {
  *out_ordinal = LOOM_VALUE_ORDINAL_INVALID;
  if (!iree_any_bit_set(
          plan->context->vector_packet_policy->flags,
          LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_MEMORY_ROOT_COMPONENTS)) {
    return NULL;
  }
  const loom_value_id_t operand =
      loom_op_const_operands(consumer->op)[operand_index];
  const loom_type_t operand_type =
      loom_module_value_type(plan->context->module, operand);
  uint32_t operand_lane_count = 0;
  if (!loom_vector_component_static_lane_count(operand_type,
                                               &operand_lane_count) ||
      operand_lane_count != consumer->lane_count) {
    return NULL;
  }
  const loom_value_t* operand_value =
      loom_module_value(plan->context->module, operand);
  if (loom_value_is_block_arg(operand_value)) {
    return NULL;
  }
  loom_op_t* operand_op = loom_value_def_op(operand_value);
  if (operand_op == NULL || !loom_vector_load_isa(operand_op)) {
    return NULL;
  }
  if (!loom_vector_component_load_is_component_owned(plan, operand_op,
                                                     operand)) {
    return NULL;
  }
  *out_ordinal =
      loom_local_value_domain_try_ordinal(plan->context->value_domain, operand);
  return *out_ordinal == LOOM_VALUE_ORDINAL_INVALID ? NULL : operand_op;
}

static bool loom_vector_component_requires_producer_closure(
    const loom_vector_component_record_t* record) {
  const uint64_t independent_candidate_bits =
      record->candidate_bits & ~record->producer_closure_candidate_bits;
  return (independent_candidate_bits == 0 &&
          record->producer_closure_candidate_bits != 0) ||
         record->origin_requires_packets;
}

// Marks rejected roots and native roots whose selected contracts depend on
// producer provenance that packetization must preserve. Exact-lane
// provenance contracts must rebuild their producer chain at packet width;
// slicing an authored aggregate would retain an offset into the wide origin
// instead of establishing a complete packet-local origin.
static iree_status_t loom_vector_component_mark_producer_closures(
    loom_vector_component_plan_t* plan) {
  bool has_producer_closure = false;
  bool has_retained_load = false;
  for (uint32_t record_index = 0; record_index < plan->record_count;
       ++record_index) {
    const loom_vector_component_record_t* record = &plan->records[record_index];
    if (!record->demanded || record->blocked) {
      continue;
    }
    has_producer_closure |=
        loom_vector_component_requires_producer_closure(record);
    has_producer_closure |=
        loom_vector_component_result_requires_packet_retention(plan,
                                                               record_index);
    for (uint16_t i = 0; i < record->op->operand_count; ++i) {
      const uint32_t producer_index =
          loom_vector_component_direct_producer_record(plan, record, i);
      has_producer_closure |= loom_vector_component_has_retained_packet_edge(
          plan, record_index, producer_index);
      loom_value_ordinal_t load_ordinal = LOOM_VALUE_ORDINAL_INVALID;
      has_retained_load |= loom_vector_component_retained_load_for_operand(
                               plan, record, i, &load_ordinal) != NULL;
    }
  }
  if (!has_producer_closure && !has_retained_load) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      plan->context->arena, plan->record_count,
      sizeof(*plan->producer_closures), (void**)&plan->producer_closures));
  for (uint32_t record_index = 0; record_index < plan->record_count;
       ++record_index) {
    const loom_vector_component_record_t* record = &plan->records[record_index];
    const bool provenance_demanded =
        record->demanded && !record->blocked &&
        loom_vector_component_requires_producer_closure(record);
    plan->producer_closures[record_index] =
        (loom_vector_component_producer_closure_t){
            .parent_index = record_index,
            .retained_producer_offset = LOOM_VECTOR_COMPONENT_INDEX_INVALID,
            .demanded = provenance_demanded,
            .provenance_demanded = provenance_demanded,
        };
  }
  return iree_ok_status();
}

// Carries a packet-local provenance requirement through the complete
// same-lane producer closure. Each producer is projected into the component so
// its packet result establishes a fresh whole-packet origin for the consumer.
static void loom_vector_component_propagate_producer_closures(
    loom_vector_component_plan_t* plan) {
  for (uint32_t record_index = plan->record_count; record_index > 0;
       --record_index) {
    loom_vector_component_record_t* record = &plan->records[record_index - 1u];
    if (!loom_vector_component_producer_closure_demanded(plan,
                                                         record_index - 1u)) {
      continue;
    }
    for (uint16_t i = 0; i < record->op->operand_count; ++i) {
      const uint32_t producer_index =
          loom_vector_component_operand_root(plan, record, i);
      if (producer_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
        continue;
      }
      loom_vector_component_record_t* producer = &plan->records[producer_index];
      if (!producer->demanded) {
        producer->demanded = true;
        ++plan->demanded_record_count;
      }
      plan->producer_closures[producer_index].demanded = true;
      plan->producer_closures[producer_index].provenance_demanded = true;
    }
  }
}

static iree_status_t loom_vector_component_prepare_retained_load_tables(
    loom_vector_component_plan_t* plan) {
  if (plan->retained_loads != NULL) {
    return iree_ok_status();
  }
  const loom_value_ordinal_t definition_count =
      plan->context->value_domain->definition_count;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      plan->context->arena, definition_count, sizeof(*plan->retained_loads),
      (void**)&plan->retained_loads));
  memset(plan->retained_loads, 0,
         definition_count * sizeof(*plan->retained_loads));
  return iree_ok_status();
}

static void loom_vector_component_enqueue_retained_record(
    loom_vector_component_plan_t* plan, uint32_t record_index,
    uint32_t* worklist, uint32_t* worklist_count) {
  plan->producer_closures[record_index].demanded = true;
  loom_vector_component_record_t* record = &plan->records[record_index];
  if (record->demanded) {
    return;
  }
  record->demanded = true;
  ++plan->demanded_record_count;
  worklist[(*worklist_count)++] = record_index;
}

// Expands from rejected roots through every edge that cannot preserve an
// authored aggregate. A retained result reaches both its direct producers and
// consumers; a retained load reaches all decomposable consumers that share its
// packet tuple. The worklist keeps disconnected legal graphs untouched and
// visits each newly demanded operation once.
static iree_status_t loom_vector_component_expand_retained_packet_closures(
    loom_vector_component_plan_t* plan) {
  if (plan->producer_closures == NULL) {
    return iree_ok_status();
  }

  uint32_t* worklist = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(plan->context->arena, plan->record_count,
                                sizeof(*worklist), (void**)&worklist));
  uint32_t worklist_count = 0;
  for (uint32_t record_index = 0; record_index < plan->record_count;
       ++record_index) {
    if (plan->records[record_index].demanded) {
      worklist[worklist_count++] = record_index;
    }
  }

  uint32_t worklist_index = 0;
  while (worklist_index < worklist_count) {
    const uint32_t record_index = worklist[worklist_index++];
    loom_vector_component_record_t* record = &plan->records[record_index];
    for (uint16_t i = 0; i < record->op->operand_count; ++i) {
      const uint32_t producer_index =
          loom_vector_component_direct_producer_record(plan, record, i);
      if (loom_vector_component_has_retained_packet_edge(plan, record_index,
                                                         producer_index)) {
        plan->producer_closures[record_index].demanded = true;
        loom_vector_component_enqueue_retained_record(
            plan, producer_index, worklist, &worklist_count);
      }

      loom_value_ordinal_t load_ordinal = LOOM_VALUE_ORDINAL_INVALID;
      loom_op_t* load_op = loom_vector_component_retained_load_for_operand(
          plan, record, i, &load_ordinal);
      if (load_op == NULL) {
        continue;
      }
      IREE_RETURN_IF_ERROR(
          loom_vector_component_prepare_retained_load_tables(plan));
      loom_vector_component_retained_load_t* retained_load =
          &plan->retained_loads[load_ordinal];
      if (retained_load->first_consumer_record_index == 0) {
        retained_load->first_consumer_record_index = record_index + 1u;
        const loom_type_t load_type = loom_module_value_type(
            plan->context->module, loom_op_const_results(load_op)[0]);
        IREE_RETURN_IF_ERROR(loom_vector_packet_load_candidate_bits(
            plan->context, load_op, plan->context->vector_packet_policy,
            load_type, &retained_load->candidate_bits));
      }
      plan->producer_closures[record_index].demanded = true;

      const loom_value_id_t load_result = loom_op_const_results(load_op)[0];
      const loom_value_t* load_value =
          loom_module_value(plan->context->module, load_result);
      const loom_use_t* use = NULL;
      loom_value_for_each_use(load_value, use) {
        const loom_op_t* user_op = loom_use_user_op(*use);
        if (user_op->result_count != 1) {
          continue;
        }
        const uint32_t consumer_index = loom_vector_component_record_for_value(
            plan, loom_op_const_results(user_op)[0]);
        if (consumer_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID ||
            plan->records[consumer_index].blocked) {
          continue;
        }
        loom_vector_component_enqueue_retained_record(
            plan, consumer_index, worklist, &worklist_count);
      }
    }

    if (!loom_vector_component_result_requires_packet_retention(plan,
                                                                record_index)) {
      continue;
    }
    const loom_value_id_t result = loom_op_const_results(record->op)[0];
    const loom_value_t* result_value =
        loom_module_value(plan->context->module, result);
    const loom_use_t* use = NULL;
    loom_value_for_each_use(result_value, use) {
      const loom_op_t* user_op = loom_use_user_op(*use);
      if (user_op->result_count != 1) {
        continue;
      }
      const uint32_t consumer_index = loom_vector_component_record_for_value(
          plan, loom_op_const_results(user_op)[0]);
      if (consumer_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID ||
          !loom_vector_component_has_retained_packet_edge(plan, consumer_index,
                                                          record_index)) {
        continue;
      }
      plan->producer_closures[record_index].demanded = true;
      loom_vector_component_enqueue_retained_record(plan, consumer_index,
                                                    worklist, &worklist_count);
    }
  }
  return iree_ok_status();
}

// Prefers contracts that consume slices of authored target-native producers.
// Producer replay remains available only when every legal candidate requires
// packet-local provenance.
static void loom_vector_component_select_independent_candidates(
    loom_vector_component_plan_t* plan) {
  for (uint32_t record_index = 0; record_index < plan->record_count;
       ++record_index) {
    loom_vector_component_record_t* record = &plan->records[record_index];
    if (!record->demanded ||
        loom_vector_component_producer_closure_demanded(plan, record_index)) {
      continue;
    }
    const uint64_t independent_candidate_bits =
        record->candidate_bits & ~record->producer_closure_candidate_bits;
    if (independent_candidate_bits != 0) {
      record->candidate_bits = independent_candidate_bits;
    }
  }
}

static uint32_t loom_vector_component_find_producer_closure_root(
    loom_vector_component_plan_t* plan, uint32_t record_index) {
  uint32_t root_index = record_index;
  while (plan->producer_closures[root_index].parent_index != root_index) {
    root_index = plan->producer_closures[root_index].parent_index;
  }
  while (record_index != root_index) {
    const uint32_t parent_index =
        plan->producer_closures[record_index].parent_index;
    plan->producer_closures[record_index].parent_index = root_index;
    record_index = parent_index;
  }
  return root_index;
}

// Intersects candidate widths across each connected packet-local producer
// closure. The separate union-find preserves the component partition so early
// aggregate uses can still keep producers and consumers in distinct rewrite
// components.
static void loom_vector_component_constrain_producer_closures(
    loom_vector_component_plan_t* plan) {
  if (plan->producer_closures == NULL) {
    return;
  }
  if (plan->retained_loads != NULL) {
    for (uint32_t record_index = 0; record_index < plan->record_count;
         ++record_index) {
      loom_vector_component_record_t* record = &plan->records[record_index];
      if (!loom_vector_component_producer_closure_demanded(plan,
                                                           record_index)) {
        continue;
      }
      for (uint16_t i = 0; i < record->op->operand_count; ++i) {
        loom_value_ordinal_t load_ordinal = LOOM_VALUE_ORDINAL_INVALID;
        if (loom_vector_component_retained_load_for_operand(
                plan, record, i, &load_ordinal) == NULL ||
            plan->retained_loads[load_ordinal].first_consumer_record_index ==
                0) {
          continue;
        }
        const loom_vector_component_retained_load_t retained_load =
            plan->retained_loads[load_ordinal];
        record->candidate_bits &= retained_load.candidate_bits;
        const uint32_t first_consumer_index =
            retained_load.first_consumer_record_index - 1u;
        const uint32_t consumer_root_index =
            loom_vector_component_find_producer_closure_root(plan,
                                                             record_index);
        const uint32_t first_consumer_root_index =
            loom_vector_component_find_producer_closure_root(
                plan, first_consumer_index);
        plan->producer_closures[first_consumer_root_index].parent_index =
            consumer_root_index;
      }
    }
  }
  for (uint32_t record_index = 0; record_index < plan->record_count;
       ++record_index) {
    loom_vector_component_record_t* record = &plan->records[record_index];
    if (!loom_vector_component_producer_closure_demanded(plan, record_index)) {
      continue;
    }
    for (uint16_t i = 0; i < record->op->operand_count; ++i) {
      const uint32_t producer_index =
          loom_vector_component_operand_root(plan, record, i);
      if (producer_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID ||
          !loom_vector_component_producer_closure_demanded(plan,
                                                           producer_index)) {
        continue;
      }
      const loom_vector_component_producer_closure_t* consumer_closure =
          &plan->producer_closures[record_index];
      const loom_vector_component_producer_closure_t* producer_closure =
          &plan->producer_closures[producer_index];
      const bool provenance_edge = consumer_closure->provenance_demanded &&
                                   producer_closure->provenance_demanded;
      if (!provenance_edge && !loom_vector_component_has_retained_packet_edge(
                                  plan, record_index, producer_index)) {
        continue;
      }
      const uint32_t consumer_root_index =
          loom_vector_component_find_producer_closure_root(plan, record_index);
      const uint32_t producer_root_index =
          loom_vector_component_find_producer_closure_root(plan,
                                                           producer_index);
      plan->producer_closures[producer_root_index].parent_index =
          consumer_root_index;
    }
  }

  for (uint32_t record_index = 0; record_index < plan->record_count;
       ++record_index) {
    loom_vector_component_record_t* record = &plan->records[record_index];
    if (!loom_vector_component_producer_closure_demanded(plan, record_index)) {
      continue;
    }
    const uint32_t root_index =
        loom_vector_component_find_producer_closure_root(plan, record_index);
    plan->records[root_index].candidate_bits &= record->candidate_bits;
  }
  for (uint32_t record_index = 0; record_index < plan->record_count;
       ++record_index) {
    loom_vector_component_record_t* record = &plan->records[record_index];
    if (!loom_vector_component_producer_closure_demanded(plan, record_index)) {
      continue;
    }
    const uint32_t root_index =
        loom_vector_component_find_producer_closure_root(plan, record_index);
    record->candidate_bits = plan->records[root_index].candidate_bits;
  }
}

static loom_vector_component_partition_t loom_vector_component_partition(
    const loom_vector_component_plan_t* plan, uint32_t index) {
  if (plan->producer_closures &&
      plan->producer_closures[index].provenance_demanded) {
    return LOOM_VECTOR_COMPONENT_REQUIRE_PACKETS;
  }
  const loom_vector_component_record_t* record = &plan->records[index];
  const loom_scalar_type_set_t* costs =
      plan->context->vector_packet_policy->costly_vector_elements;
  const loom_op_kind_t kind = record->op->kind;
  if (costs && loom_op_dialect_id(kind) == LOOM_DIALECT_VECTOR) {
    const loom_scalar_type_set_t elements = costs[loom_op_dialect_index(kind)];
    if (elements) {
      const loom_type_t type = loom_module_value_type(
          plan->context->module, loom_op_const_results(record->op)[0]);
      if (loom_scalar_type_set_contains(elements,
                                        loom_type_element_type(type))) {
        return LOOM_VECTOR_COMPONENT_PREFER_AGGREGATE;
      }
    }
  }
  if (!record->packet_terminal ||
      record->packet_terminal == LOOM_VECTOR_COMPONENT_SHARED_TERMINAL) {
    return LOOM_VECTOR_COMPONENT_PREFER_PACKETS;
  }
  return LOOM_VECTOR_COMPONENT_PREFER_TERMINAL;
}

// Forms demanded components in dominance order. Earlier fanout consumers have
// already joined a producer root when a later sibling considers it. Undemanded
// legal producers remain external target snapshots consumed through slices.
static void loom_vector_component_form(loom_vector_component_plan_t* plan) {
  for (uint32_t record_index = 0; record_index < plan->record_count;
       ++record_index) {
    loom_vector_component_record_t* record = &plan->records[record_index];
    uint32_t component_root_index =
        loom_vector_component_find_root(plan, record_index);
    loom_vector_component_record_t* component_root =
        &plan->records[component_root_index];
    if (!component_root->demanded || component_root->blocked ||
        component_root->candidate_bits == 0) {
      continue;
    }

    uint64_t candidate_bits = component_root->candidate_bits;
    uint32_t member_count = component_root->union_member_count;
    uint64_t insertion_ordinal = component_root->union_last_block_ordinal;
    loom_vector_component_partition_t partition =
        loom_vector_component_partition(plan, record_index);
    component_root->union_partition = partition;
    bool has_producer_root = false;
    bool can_merge = true;
    for (uint16_t i = 0; i < record->op->operand_count; ++i) {
      const uint32_t producer_root_index =
          loom_vector_component_operand_root(plan, record, i);
      if (producer_root_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID ||
          producer_root_index == component_root_index ||
          !loom_vector_component_root_is_first_operand(plan, record, i,
                                                       producer_root_index)) {
        continue;
      }
      const loom_vector_component_record_t* producer_root =
          &plan->records[producer_root_index];
      if (!producer_root->demanded) {
        continue;
      }
      has_producer_root = true;
      if (producer_root->blocked ||
          producer_root->union_member_count >
              LOOM_VECTOR_COMPONENT_MEMBER_LIMIT - member_count) {
        can_merge = false;
        break;
      }
      candidate_bits &= producer_root->candidate_bits;
      partition = iree_max(partition, producer_root->union_partition);
      member_count += producer_root->union_member_count;
      insertion_ordinal =
          iree_max(insertion_ordinal, producer_root->union_last_block_ordinal);
    }
    if (!has_producer_root || !can_merge || candidate_bits == 0) {
      continue;
    }

    // Keep the eager opportunity to form one loop. In the final pass, stop
    // growing a shared computation while both sides can still use packets.
    // Mandatory producer provenance requires bounded groups in both modes.
    if (partition == LOOM_VECTOR_COMPONENT_REQUIRE_PACKETS ||
        (plan->context->mode == LOOM_TARGET_LEGALIZATION_MODE_FINAL &&
         partition == LOOM_VECTOR_COMPONENT_PREFER_PACKETS)) {
      candidate_bits = loom_vector_component_bounded_candidates(
          plan->context->vector_packet_policy, record->lane_count, member_count,
          candidate_bits);
      if (candidate_bits == 0) {
        continue;
      }
    }

    if (loom_vector_component_root_has_early_external_use(
            plan, component_root_index, record, component_root_index,
            insertion_ordinal)) {
      continue;
    }
    for (uint16_t i = 0; i < record->op->operand_count; ++i) {
      const uint32_t producer_root_index =
          loom_vector_component_operand_root(plan, record, i);
      if (producer_root_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID ||
          producer_root_index == component_root_index ||
          !plan->records[producer_root_index].demanded ||
          !loom_vector_component_root_is_first_operand(plan, record, i,
                                                       producer_root_index)) {
        continue;
      }
      if (loom_vector_component_root_has_early_external_use(
              plan, producer_root_index, record, component_root_index,
              insertion_ordinal)) {
        can_merge = false;
        break;
      }
    }
    if (!can_merge) {
      continue;
    }

    for (uint16_t i = 0; i < record->op->operand_count; ++i) {
      const uint32_t producer_root_index =
          loom_vector_component_operand_root(plan, record, i);
      if (producer_root_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID ||
          producer_root_index == component_root_index ||
          !plan->records[producer_root_index].demanded) {
        continue;
      }
      loom_vector_component_merge_roots(plan, component_root_index,
                                        producer_root_index);
    }
    component_root_index =
        loom_vector_component_find_root(plan, component_root_index);
    component_root = &plan->records[component_root_index];
    component_root->candidate_bits = candidate_bits;
    component_root->union_member_count = member_count;
    component_root->union_last_block_ordinal = insertion_ordinal;
    component_root->union_partition = partition;
  }
}

static iree_status_t loom_vector_component_compact(
    loom_vector_component_plan_t* plan) {
  if (plan->demanded_record_count == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      plan->context->arena, plan->demanded_record_count,
      sizeof(*plan->components), (void**)&plan->components));

  // Materialization sinks each component to its final member. Visiting records
  // backward assigns component ordinals by that anchor, even when independent
  // chains interleave. Formation already prevents an anchor from crossing an
  // external use, so reverse component order is also producer-before-consumer
  // order. Prepending keeps each component's own members in dominance order.
  for (uint32_t remaining = plan->record_count; remaining > 0; --remaining) {
    const uint32_t record_index = remaining - 1u;
    if (!plan->records[record_index].demanded) {
      continue;
    }
    const uint32_t root_index =
        loom_vector_component_find_root(plan, record_index);
    uint32_t component_index = plan->records[root_index].component_index;
    if (component_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
      component_index = plan->component_count++;
      plan->records[root_index].component_index = component_index;
      plan->components[component_index] = (loom_vector_component_t){
          .first_member_index = record_index,
          .last_member_index = record_index,
          .member_count = 1,
          .lane_count = plan->records[record_index].lane_count,
          .candidate_bits = plan->records[root_index].candidate_bits,
          .blocked = plan->records[root_index].blocked,
      };
    } else {
      loom_vector_component_t* component = &plan->components[component_index];
      loom_vector_component_record_t* next =
          &plan->records[component->first_member_index];
      next->previous_member_index = record_index;
      plan->records[record_index].next_member_index =
          component->first_member_index;
      component->first_member_index = record_index;
      ++component->member_count;
    }
    plan->records[record_index].component_index = component_index;
  }
  return iree_ok_status();
}

static iree_status_t loom_vector_component_select(
    loom_vector_component_plan_t* plan, loom_vector_component_t* component) {
  if (component->blocked ||
      plan->context->policy == LOOM_TARGET_LEGALIZATION_POLICY_REFERENCE_ONLY) {
    return iree_ok_status();
  }
  bool needs_legalization = false;
  uint32_t member_index = component->first_member_index;
  while (member_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    const loom_vector_component_record_t* record = &plan->records[member_index];
    needs_legalization |=
        record->authored_query_result.outcome !=
            LOOM_TARGET_CONTRACT_QUERY_LEGAL ||
        loom_vector_component_producer_closure_demanded(plan, member_index);
    member_index = record->next_member_index;
  }
  if (!needs_legalization) {
    return iree_ok_status();
  }

  const loom_target_vector_packet_policy_t* policy =
      plan->context->vector_packet_policy;
  if (iree_any_bit_set(
          policy->flags,
          LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_DYNAMIC_WINDOW_REPLAY)) {
    // A rejected dynamic window owns its producer graph and consumer packets.
    // Materializing either side independently loses that shared packet width:
    // producers become an escaping tuple, while consumers reassemble transient
    // carriers before converting them. Native windows keep ordinary components.
    member_index = component->first_member_index;
    while (member_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
      const loom_vector_component_record_t* record =
          &plan->records[member_index];
      for (uint16_t i = 0; i < record->op->operand_count; ++i) {
        const loom_value_t* operand = loom_module_value(
            plan->context->module, loom_op_const_operands(record->op)[i]);
        if (loom_value_is_block_arg(operand)) {
          continue;
        }
        const loom_op_t* producer = loom_value_def_op(operand);
        if (producer == NULL || !loom_vector_slice_isa(producer)) {
          continue;
        }
        bool dynamic_window_owns_consumer_chain = false;
        IREE_RETURN_IF_ERROR(
            loom_vector_packet_dynamic_window_owns_consumer_chain(
                plan->context, policy, producer,
                &dynamic_window_owns_consumer_chain));
        if (dynamic_window_owns_consumer_chain) {
          return iree_ok_status();
        }
      }
      const loom_value_id_t result = loom_op_const_results(record->op)[0];
      const loom_value_t* result_value =
          loom_module_value(plan->context->module, result);
      const loom_use_t* use = NULL;
      loom_value_for_each_use(result_value, use) {
        const loom_op_t* user_op = loom_use_user_op(*use);
        if (!loom_vector_slice_isa(user_op) ||
            loom_vector_slice_source(user_op) != result) {
          continue;
        }
        bool dynamic_window_owns_consumer_chain = false;
        IREE_RETURN_IF_ERROR(
            loom_vector_packet_dynamic_window_owns_consumer_chain(
                plan->context, policy, user_op,
                &dynamic_window_owns_consumer_chain));
        if (dynamic_window_owns_consumer_chain) {
          return iree_ok_status();
        }
      }
      member_index = record->next_member_index;
    }
  }

  const uint64_t candidate_bits = loom_vector_component_bounded_candidates(
      policy, component->lane_count, component->member_count,
      component->candidate_bits);
  if (!candidate_bits) {
    // A native computation that only exceeded the static expansion budget
    // may still feed a streaming store or a bounded store of the snapshot.
    const loom_vector_component_record_t* last =
        &plan->records[component->last_member_index];
    if (component->candidate_bits &&
        last->union_partition == LOOM_VECTOR_COMPONENT_PREFER_TERMINAL &&
        last->store_value != LOOM_VALUE_ID_INVALID &&
        (policy->maximum_indexed_bit_count ||
         !loom_vector_packet_private_staging_allowed(policy))) {
      component->action = LOOM_VECTOR_COMPONENT_DEFER_TO_STORE;
    }
    return iree_ok_status();
  }
  for (uint8_t i = 0; i < policy->native_lane_count_count; ++i) {
    if ((candidate_bits & ((uint64_t)1u << i)) == 0) {
      continue;
    }
    const uint32_t packet_lane_count = policy->native_lane_counts[i];
    const uint32_t packet_count =
        (component->lane_count - 1u) / packet_lane_count + 1u;
    const bool candidate_has_tail =
        component->lane_count % packet_lane_count != 0;
    const bool selected_has_tail =
        component->packet_lane_count != 0 &&
        component->lane_count % component->packet_lane_count != 0;
    const bool is_better_candidate =
        component->packet_count == 0 ||
        packet_count < component->packet_count ||
        (packet_count == component->packet_count && selected_has_tail &&
         !candidate_has_tail) ||
        (packet_count == component->packet_count &&
         selected_has_tail == candidate_has_tail &&
         packet_lane_count > component->packet_lane_count);
    if (!is_better_candidate) {
      continue;
    }
    component->packet_lane_count = packet_lane_count;
    component->packet_count = packet_count;
  }
  return iree_ok_status();
}

// Select native widths and reserve stable store markers before the first
// component mutates the authored graph.
static iree_status_t loom_vector_component_select_partitions(
    loom_vector_component_plan_t* plan) {
  loom_target_legalization_context_t* context = plan->context;
  loom_value_id_t first_store = LOOM_VALUE_ID_INVALID;
  loom_value_id_t last_store = 0;
  for (uint32_t i = 0; i < plan->component_count; ++i) {
    loom_vector_component_t* component = &plan->components[i];
    IREE_RETURN_IF_ERROR(loom_vector_component_select(plan, component));
    if (component->action == LOOM_VECTOR_COMPONENT_DEFER_TO_STORE) {
      const loom_value_id_t value =
          plan->records[component->last_member_index].store_value;
      first_store = iree_min(first_store, value);
      last_store = iree_max(last_store, value);
    }
  }
  // The first rewrite invalidates the contract cache and its local ordinals.
  // Keep just the span of deferred store operands by stable SSA identity.
  if (first_store != LOOM_VALUE_ID_INVALID) {
    const uint32_t bit_count = last_store - first_store + 1u;
    uint64_t* words = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        context->arena, iree_bitmap_calculate_words(bit_count), sizeof(*words),
        (void**)&words));
    context->first_deferred_store_value = first_store;
    context->deferred_packet_stores = (iree_bitmap_t){bit_count, words};
    iree_bitmap_reset_all(context->deferred_packet_stores);
  }
  return iree_ok_status();
}

// A closure commits one partition, including its memory roots. A deferred
// load or a store that needs a different partition leaves the whole closure
// available to the next legalization step.
static void loom_vector_component_reconcile_producer_closure_selections(
    loom_vector_component_plan_t* plan) {
  if (plan->producer_closures == NULL) {
    return;
  }
  for (uint32_t record_index = 0; record_index < plan->record_count;
       ++record_index) {
    loom_vector_component_record_t* record = &plan->records[record_index];
    if (!loom_vector_component_producer_closure_demanded(plan, record_index)) {
      continue;
    }
    const uint32_t root_index =
        loom_vector_component_find_producer_closure_root(plan, record_index);
    const loom_vector_component_t* root_component =
        &plan->components[plan->records[root_index].component_index];
    const loom_vector_component_t* component =
        &plan->components[record->component_index];
    if (component->action != LOOM_VECTOR_COMPONENT_MATERIALIZE ||
        root_component->packet_lane_count != component->packet_lane_count ||
        root_component->packet_count != component->packet_count) {
      plan->producer_closures[root_index].selection_rejected = true;
    }
  }
  for (uint32_t record_index = 0; record_index < plan->record_count;
       ++record_index) {
    const loom_vector_component_record_t* record = &plan->records[record_index];
    if (!loom_vector_component_producer_closure_demanded(plan, record_index)) {
      continue;
    }
    const uint32_t root_index =
        plan->producer_closures[record_index].parent_index;
    if (plan->producer_closures[root_index].selection_rejected) {
      loom_vector_component_t* component =
          &plan->components[record->component_index];
      component->packet_lane_count = 0;
      component->packet_count = 0;
      component->action = LOOM_VECTOR_COMPONENT_RETAIN;
    }
  }
}

// Captures the original producer edges of selected provenance closures before
// rewriting begins. Reconciliation has compressed each selected record to
// its final root, so only edges crossing components within that root need a
// retained packet. Ordinary components allocate no edge storage.
static iree_status_t loom_vector_component_capture_retained_producers(
    loom_vector_component_plan_t* plan) {
  iree_host_size_t retained_operand_count = 0;
  for (uint32_t record_index = 0; record_index < plan->record_count;
       ++record_index) {
    loom_vector_component_record_t* record = &plan->records[record_index];
    if (!loom_vector_component_producer_closure_demanded(plan, record_index) ||
        plan->components[record->component_index].packet_lane_count == 0) {
      continue;
    }
    if (!iree_host_size_checked_add(retained_operand_count,
                                    record->op->operand_count,
                                    &retained_operand_count) ||
        retained_operand_count > UINT32_MAX) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "retained producer table exceeds uint32_t");
    }
  }
  if (retained_operand_count == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      plan->context->arena, retained_operand_count,
      sizeof(*plan->retained_producer_record_indices),
      (void**)&plan->retained_producer_record_indices));

  uint32_t retained_operand_offset = 0;
  for (uint32_t record_index = 0; record_index < plan->record_count;
       ++record_index) {
    loom_vector_component_record_t* record = &plan->records[record_index];
    if (!loom_vector_component_producer_closure_demanded(plan, record_index) ||
        plan->components[record->component_index].packet_lane_count == 0) {
      continue;
    }
    plan->producer_closures[record_index].retained_producer_offset =
        retained_operand_offset;
    for (uint16_t i = 0; i < record->op->operand_count; ++i) {
      const uint32_t producer =
          loom_vector_component_direct_producer_record(plan, record, i);
      const bool crosses_component =
          producer != LOOM_VECTOR_COMPONENT_INDEX_INVALID &&
          plan->producer_closures[producer].demanded &&
          plan->records[producer].component_index != record->component_index &&
          plan->producer_closures[producer].parent_index ==
              plan->producer_closures[record_index].parent_index;
      plan->retained_producer_record_indices[retained_operand_offset++] =
          crosses_component ? producer : LOOM_VECTOR_COMPONENT_INDEX_INVALID;
    }
  }
  IREE_ASSERT_EQ(retained_operand_offset, retained_operand_count);
  return iree_ok_status();
}

static bool loom_vector_component_record_is_internal_operand(
    const loom_vector_component_plan_t* plan,
    const loom_vector_component_t* component, uint32_t producer_record_index) {
  return producer_record_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID &&
         plan->records[producer_record_index].component_index ==
             plan->records[component->first_member_index].component_index;
}

// Returns a packet retained by an earlier producer component in the same
// packet-local provenance closure. Planning has already synchronized the
// selected widths and materialization follows dominance order.
static bool loom_vector_component_retained_producer_packet(
    const loom_vector_component_plan_t* plan,
    const loom_vector_component_t* component, uint32_t consumer_index,
    uint16_t operand_index, uint32_t packet_index,
    loom_value_id_t* out_packet) {
  if (!loom_vector_component_producer_closure_demanded(plan, consumer_index)) {
    return false;
  }
  const loom_vector_component_producer_closure_t* consumer_closure =
      &plan->producer_closures[consumer_index];
  if (consumer_closure->retained_producer_offset ==
      LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    return false;
  }
  const uint32_t producer_index =
      plan->retained_producer_record_indices
          [consumer_closure->retained_producer_offset + operand_index];
  if (producer_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    return false;
  }
  const loom_vector_component_producer_closure_t* producer_closure =
      &plan->producer_closures[producer_index];
  IREE_ASSERT(producer_closure->retained_packets != NULL);
  IREE_ASSERT_EQ(producer_closure->retained_packet_lane_count,
                 component->packet_lane_count);
  IREE_ASSERT_EQ(producer_closure->retained_packet_count,
                 component->packet_count);
  IREE_ASSERT_LT(packet_index, producer_closure->retained_packet_count);
  *out_packet = producer_closure->retained_packets[packet_index];
  IREE_ASSERT_NE(*out_packet, LOOM_VALUE_ID_INVALID);
  return true;
}

static bool loom_vector_component_is_uniform(const loom_op_t* op) {
  return op && (loom_vector_literal_splat_isa(op) || loom_vector_splat_isa(op));
}

static iree_status_t loom_vector_component_external_packet(
    loom_vector_component_plan_t* plan,
    loom_vector_component_external_t* values, iree_host_size_t* value_count,
    iree_host_size_t value_capacity, loom_value_id_t source,
    loom_type_t source_type, uint32_t source_lane_count, uint32_t lane_offset,
    uint32_t lane_count, loom_location_id_t location,
    loom_value_id_t* out_packet) {
  iree_host_size_t value_index = 0;
  for (; value_index < *value_count; ++value_index) {
    if (values[value_index].source == source) {
      if (lane_offset < values[value_index].next_offset) {
        *out_packet = values[value_index].packet;
        return iree_ok_status();
      }
      break;
    }
  }
  loom_vector_component_external_t* external = &values[value_index];
  if (value_index == *value_count) {
    IREE_ASSERT_LT(*value_count, value_capacity);
    ++*value_count;
    *external = (loom_vector_component_external_t){
        .source = source,
        .linear_source = source,
        .packet = LOOM_VALUE_ID_INVALID,
    };
    if (loom_type_rank(source_type) != 1) {
      const loom_type_t linear_type =
          loom_vector_component_packet_type(source_type, source_lane_count);
      const loom_value_t* source_value =
          loom_module_value(plan->context->module, source);
      const loom_op_t* source_op = loom_value_is_block_arg(source_value)
                                       ? NULL
                                       : loom_value_def_op(source_value);
      // Row-tile linearization restores the authored shape with a bitcast.
      // Consume its exact rank-one input so concat packet boundaries remain
      // visible instead of materializing the inverse alias and slicing it.
      if (source_op != NULL && loom_vector_bitcast_isa(source_op) &&
          loom_type_equal(
              loom_module_value_type(plan->context->module,
                                     loom_vector_bitcast_input(source_op)),
              linear_type)) {
        external->linear_source = loom_vector_bitcast_input(source_op);
      } else if (!loom_vector_component_is_uniform(source_op)) {
        loom_op_t* bitcast_op = NULL;
        IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(
            &plan->context->rewriter->builder, source, source_type, linear_type,
            location, &bitcast_op));
        external->linear_source = loom_vector_bitcast_result(bitcast_op);
      }
    }
  }
  const int64_t static_offset = lane_offset;
  external->next_offset = lane_offset + lane_count;
  const loom_type_t packet_type =
      loom_vector_component_packet_type(source_type, lane_count);
  const loom_value_t* linear_value =
      loom_module_value(plan->context->module, external->linear_source);
  const loom_op_t* linear_op = loom_value_is_block_arg(linear_value)
                                   ? NULL
                                   : loom_value_def_op(linear_value);
  if (loom_vector_component_is_uniform(linear_op)) {
    // One uniform packet dominates every subsequent packet of its shape.
    // Only an incomplete terminal packet needs a distinct result type.
    loom_builder_t* builder = &plan->context->rewriter->builder;
    loom_op_t* splat = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_packet_allocate_op(builder, linear_op,
                                                        packet_type, &splat));
    if (loom_vector_splat_isa(linear_op)) {
      loom_op_operands(splat)[0] = loom_vector_splat_scalar(linear_op);
    }
    external->packet = loom_op_const_results(splat)[0];
    external->next_offset =
        source_lane_count - (source_lane_count - lane_offset) % lane_count;
    *out_packet = external->packet;
    return loom_builder_finalize_op(builder, splat);
  }
  if (linear_op != NULL && loom_vector_concat_isa(linear_op) &&
      loom_vector_concat_axis(linear_op) == 0) {
    const loom_value_slice_t inputs = loom_vector_concat_inputs(linear_op);
    uint32_t input_lane_offset = 0;
    iree_host_size_t first_input = IREE_HOST_SIZE_MAX;
    iree_host_size_t input_count = 0;
    const uint32_t lane_end = lane_offset + lane_count;
    for (iree_host_size_t i = 0; i < inputs.count; ++i) {
      uint32_t input_lane_count = 0;
      if (!loom_vector_component_static_lane_count(
              loom_module_value_type(plan->context->module, inputs.values[i]),
              &input_lane_count)) {
        first_input = IREE_HOST_SIZE_MAX;
        break;
      }
      if (input_lane_offset == lane_offset) {
        first_input = i;
      }
      input_lane_offset += input_lane_count;
      if (first_input != IREE_HOST_SIZE_MAX) {
        ++input_count;
        if (input_lane_offset == lane_end) {
          if (input_count == 1) {
            external->packet = inputs.values[first_input];
          } else {
            loom_op_t* concat_op = NULL;
            IREE_RETURN_IF_ERROR(loom_vector_concat_build(
                &plan->context->rewriter->builder, /*axis=*/0,
                &inputs.values[first_input], input_count, packet_type, location,
                &concat_op));
            external->packet = loom_vector_concat_result(concat_op);
          }
          *out_packet = external->packet;
          return iree_ok_status();
        }
        if (input_lane_offset > lane_end) {
          break;
        }
      } else if (input_lane_offset > lane_offset) {
        break;
      }
    }
  }
  loom_op_t* slice_op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_slice_build(
      &plan->context->rewriter->builder, external->linear_source,
      /*offsets=*/NULL,
      /*offsets_count=*/0, &static_offset, /*static_offsets_count=*/1,
      packet_type, location, &slice_op));
  external->packet = loom_vector_slice_result(slice_op);
  *out_packet = external->packet;
  return iree_ok_status();
}

static bool loom_vector_component_result_escapes(
    const loom_vector_component_plan_t* plan,
    const loom_vector_component_t* component, uint32_t record_index) {
  const loom_vector_component_record_t* record = &plan->records[record_index];
  const loom_value_t* result = loom_module_value(
      plan->context->module, loom_op_const_results(record->op)[0]);
  const loom_use_t* use = NULL;
  loom_value_for_each_use(result, use) {
    const loom_op_t* user_op = loom_use_user_op(*use);
    if (user_op->result_count != 1) {
      return true;
    }
    const uint32_t user_record_index = loom_vector_component_record_for_value(
        plan, loom_op_const_results(user_op)[0]);
    if (user_record_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID ||
        plan->records[user_record_index].component_index !=
            record->component_index) {
      return true;
    }
  }
  return false;
}

static iree_status_t loom_vector_component_query_packetized_store_roots(
    const loom_vector_component_plan_t* plan,
    const loom_vector_component_t* component, bool* out_supported) {
  *out_supported = true;
  uint32_t member_index = component->first_member_index;
  while (member_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    const loom_vector_component_record_t* record = &plan->records[member_index];
    const loom_value_id_t result = loom_op_const_results(record->op)[0];
    const loom_value_t* value =
        loom_module_value(plan->context->module, result);
    const loom_use_t* use = NULL;
    loom_value_for_each_use(value, use) {
      const loom_op_t* user_op = loom_use_user_op(*use);
      if (loom_vector_store_isa(user_op) &&
          loom_vector_store_value(user_op) == result &&
          loom_vector_component_result_requires_packet_retention(
              plan, member_index)) {
        IREE_RETURN_IF_ERROR(loom_vector_packet_store_supports_partition(
            plan->context, user_op, plan->context->vector_packet_policy,
            component->packet_lane_count, out_supported));
        if (!*out_supported) {
          return iree_ok_status();
        }
      }
    }
    member_index = record->next_member_index;
  }
  return iree_ok_status();
}

IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD static iree_status_t
loom_vector_component_retain_load_query(
    loom_vector_component_plan_t* plan,
    loom_vector_packet_load_plan_t* load_plan) {
  loom_target_contract_query_result_t* result = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(plan->context->arena,
                                           sizeof(*result), (void**)&result));
  IREE_RETURN_IF_ERROR(loom_target_legalization_query_contract(
      plan->context, load_plan->source_op, result));
  load_plan->authored_query_result = result;
  return iree_ok_status();
}

static iree_status_t loom_vector_component_emit_load_roots(
    loom_vector_component_plan_t* plan, loom_vector_component_t* component,
    uint32_t* out_rewritten_op_count) {
  loom_rewriter_t* rewriter = plan->context->rewriter;
  const bool observe_operation_creation =
      rewriter->operation_creation.callback.fn != NULL;
  for (loom_vector_packet_load_plan_t* load_plan = component->load_plans;
       load_plan != NULL; load_plan = load_plan->next) {
    if (component->action != LOOM_VECTOR_COMPONENT_MATERIALIZE) {
      // All consumers of a retained load share the rejected partition.
      // Leave the load intact so the store can stream it. An independent
      // snapshot may still feed selected components outside this closure.
      const loom_value_ordinal_t ordinal = loom_local_value_domain_ordinal(
          plan->context->value_domain,
          loom_vector_load_result(load_plan->source_op));
      if (plan->retained_loads[ordinal].first_consumer_record_index != 0) {
        continue;
      }
    }
    if (observe_operation_creation) {
      loom_rewriter_set_operation_creation_source(rewriter,
                                                  load_plan->source_op);
    }
    const uint64_t created_op_count_before = rewriter->created_op_count;
    iree_status_t status =
        loom_vector_packet_load_plan_emit(plan->context, load_plan);
    if (observe_operation_creation) {
      loom_rewriter_set_operation_creation_source(rewriter, NULL);
    }
    IREE_RETURN_IF_ERROR(status);
    ++*out_rewritten_op_count;
    if (plan->callbacks.rewritten_fn != NULL) {
      IREE_RETURN_IF_ERROR(plan->callbacks.rewritten_fn(
          plan->callbacks.user_data, load_plan->source_op,
          load_plan->authored_query_result,
          rewriter->created_op_count - created_op_count_before,
          /*erased_op_count=*/1));
    }
  }
  return iree_ok_status();
}

static bool loom_vector_component_shaped_load_root(
    const loom_vector_component_plan_t* plan,
    const loom_vector_component_t* component, loom_value_id_t operand,
    const loom_op_t** out_load_op) {
  *out_load_op = NULL;
  const loom_type_t operand_type =
      loom_module_value_type(plan->context->module, operand);
  uint32_t operand_lane_count = 0;
  if (!loom_vector_component_static_lane_count(operand_type,
                                               &operand_lane_count) ||
      operand_lane_count != component->lane_count ||
      loom_type_rank(operand_type) == 1) {
    return false;
  }
  const loom_value_t* operand_value =
      loom_module_value(plan->context->module, operand);
  const loom_op_t* operand_op = loom_value_is_block_arg(operand_value)
                                    ? NULL
                                    : loom_value_def_op(operand_value);
  if (operand_op == NULL || !loom_vector_load_isa(operand_op)) {
    return false;
  }
  *out_load_op = operand_op;
  return true;
}

// Preserves the complete selected component and its shaped load roots through
// eager legalization. The view linearizer then exposes proven row-contiguous
// packets before complete target legalization revisits the component.
static iree_status_t loom_vector_component_defer_shaped_load_component(
    loom_vector_component_plan_t* plan,
    const loom_vector_component_t* component, bool* out_deferred) {
  *out_deferred = false;
  if (plan->context->mode != LOOM_TARGET_LEGALIZATION_MODE_EAGER ||
      plan->callbacks.deferred_fn == NULL) {
    return iree_ok_status();
  }

  uint32_t member_index = component->first_member_index;
  while (member_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    const loom_vector_component_record_t* record = &plan->records[member_index];
    const loom_value_id_t* operands = loom_op_const_operands(record->op);
    for (uint16_t i = 0; i < record->op->operand_count; ++i) {
      const uint32_t producer_record_index =
          loom_vector_component_direct_producer_record(plan, record, i);
      if (loom_vector_component_record_is_internal_operand(
              plan, component, producer_record_index)) {
        continue;
      }
      const loom_op_t* load_op = NULL;
      if (loom_vector_component_shaped_load_root(plan, component, operands[i],
                                                 &load_op)) {
        *out_deferred = true;
        IREE_RETURN_IF_ERROR(
            plan->callbacks.deferred_fn(plan->callbacks.user_data, load_op));
      }
    }
    member_index = record->next_member_index;
  }
  if (!*out_deferred) {
    return iree_ok_status();
  }

  member_index = component->first_member_index;
  while (member_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    const loom_vector_component_record_t* record = &plan->records[member_index];
    IREE_RETURN_IF_ERROR(
        plan->callbacks.deferred_fn(plan->callbacks.user_data, record->op));
    member_index = record->next_member_index;
  }
  return iree_ok_status();
}

static iree_status_t loom_vector_component_prepare_packetized_load_roots(
    loom_vector_component_plan_t* plan, loom_vector_component_t* component,
    bool* out_ready) {
  *out_ready = true;
  loom_vector_packet_load_plan_t** next_plan = &component->load_plans;
  uint32_t member_index = component->first_member_index;
  while (member_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    const loom_vector_component_record_t* record = &plan->records[member_index];
    const loom_value_id_t* operands = loom_op_const_operands(record->op);
    for (uint16_t i = 0; i < record->op->operand_count; ++i) {
      const loom_value_id_t operand = operands[i];
      uint32_t operand_lane_count = 0;
      if (!loom_vector_component_static_lane_count(
              loom_module_value_type(plan->context->module, operand),
              &operand_lane_count) ||
          operand_lane_count != component->lane_count) {
        continue;
      }
      const uint32_t producer_record_index =
          loom_vector_component_direct_producer_record(plan, record, i);
      if (loom_vector_component_record_is_internal_operand(
              plan, component, producer_record_index)) {
        continue;
      }
      const loom_value_t* operand_value =
          loom_module_value(plan->context->module, operand);
      loom_op_t* operand_op = loom_value_is_block_arg(operand_value)
                                  ? NULL
                                  : loom_value_def_op(operand_value);
      if (operand_op == NULL || !loom_vector_load_isa(operand_op)) {
        continue;
      }
      const loom_value_ordinal_t operand_ordinal =
          loom_local_value_domain_ordinal(plan->context->value_domain, operand);
      if (plan->retained_loads != NULL &&
          plan->retained_loads[operand_ordinal].planned) {
        continue;
      }
      const bool retained_load =
          plan->retained_loads != NULL &&
          plan->retained_loads[operand_ordinal].first_consumer_record_index !=
              0;
      if (!retained_load &&
          loom_target_legalization_has_source_vector_carrier(
              plan->context,
              loom_module_value_type(plan->context->module, operand),
              operand)) {
        continue;
      }
      // Oversized loads retain their ordinary memory-selected packet width.
      // A load owned by a straight-line terminal closure instead uses the
      // component width so its packets remain directly consumable downstream.
      const uint32_t maximum_lane_count =
          retained_load ? component->packet_lane_count : 0;

      loom_vector_packet_load_plan_t* load_plan = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_packet_load_plan_select(
          plan->context, operand_op, plan->context->vector_packet_policy,
          maximum_lane_count, /*require_native_memory=*/false, &load_plan));
      if (load_plan == NULL) {
        *out_ready = false;
        return iree_ok_status();
      }
      if (plan->callbacks.rewritten_fn != NULL) {
        IREE_RETURN_IF_ERROR(
            loom_vector_component_retain_load_query(plan, load_plan));
      }
      IREE_RETURN_IF_ERROR(
          loom_vector_component_prepare_retained_load_tables(plan));
      plan->retained_loads[operand_ordinal].planned = true;
      *next_plan = load_plan;
      next_plan = &load_plan->next;
    }
    member_index = record->next_member_index;
  }
  return iree_ok_status();
}

static iree_status_t loom_vector_component_prepare_memory_roots(
    loom_vector_component_plan_t* plan, loom_vector_component_t* component) {
  if (component->packet_lane_count == 0) {
    return iree_ok_status();
  }
  const loom_target_vector_packet_policy_t* policy =
      plan->context->vector_packet_policy;
  const loom_vector_component_record_t* terminal =
      &plan->records[component->last_member_index];
  // A multi-input root can keep two entire sets of operand packets live.
  // When the two sets exceed one transfer group and the result outgrows
  // an indexed carrier, give the store first claim on the expression.
  // Unary roots can consume two groups in straight-line code. Beyond that
  // the store can reuse one packet body instead of duplicating it.
  if (policy->maximum_indexed_bit_count && terminal->packet_terminal &&
      plan->context->mode == LOOM_TARGET_LEGALIZATION_MODE_EAGER &&
      component->packet_count > LOOM_VECTOR_PACKET_TRANSFER_GROUP_LIMIT / 2 &&
      (component->packet_count > 2 * LOOM_VECTOR_PACKET_TRANSFER_GROUP_LIMIT ||
       plan->records[component->first_member_index].op->operand_count > 1)) {
    const loom_type_t type = loom_module_value_type(
        plan->context->module, loom_op_const_results(terminal->op)[0]);
    const uint32_t bits = loom_vector_packet_element_bit_count(
        policy, loom_type_element_type(type));
    if ((uint64_t)component->lane_count * bits >
        policy->maximum_indexed_bit_count) {
      // Final legalization can still expand the component if an intervening
      // write or another consumer requires a snapshot.
      return iree_ok_status();
    }
  }
  const bool owns_memory_roots = iree_any_bit_set(
      policy->flags,
      LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_MEMORY_ROOT_COMPONENTS);
  if (owns_memory_roots) {
    bool stores_supported = false;
    IREE_RETURN_IF_ERROR(loom_vector_component_query_packetized_store_roots(
        plan, component, &stores_supported));
    if (!stores_supported) {
      // Let the store planner choose another sequence when the transfer
      // cannot consume the component width or its tail directly.
      return iree_ok_status();
    }
  }

  bool deferred = false;
  IREE_RETURN_IF_ERROR(loom_vector_component_defer_shaped_load_component(
      plan, component, &deferred));
  if (deferred) {
    return iree_ok_status();
  }

  if (owns_memory_roots) {
    bool load_roots_ready = false;
    IREE_RETURN_IF_ERROR(loom_vector_component_prepare_packetized_load_roots(
        plan, component, &load_roots_ready));
    if (!load_roots_ready) {
      return iree_ok_status();
    }
  }
  component->action = LOOM_VECTOR_COMPONENT_MATERIALIZE;
  return iree_ok_status();
}

static iree_status_t loom_vector_component_materialize(
    loom_vector_component_plan_t* plan, loom_vector_component_t* component,
    uint32_t* out_rewritten_op_count) {
  *out_rewritten_op_count = 0;
  if (component->action == LOOM_VECTOR_COMPONENT_DEFER_TO_STORE) {
    // Publish only after reconciling consumers that need a common partition.
    const loom_value_id_t value =
        plan->records[component->last_member_index].store_value;
    iree_bitmap_set(plan->context->deferred_packet_stores,
                    value - plan->context->first_deferred_store_value);
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_vector_component_emit_load_roots(
      plan, component, out_rewritten_op_count));
  if (component->action != LOOM_VECTOR_COMPONENT_MATERIALIZE) {
    return iree_ok_status();
  }

  iree_host_size_t external_capacity = 0;
  iree_host_size_t escape_count = 0;
  uint16_t maximum_operand_count = 0;
  uint32_t member_index = component->first_member_index;
  while (member_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    loom_vector_component_record_t* record = &plan->records[member_index];
    external_capacity += record->op->operand_count;
    maximum_operand_count =
        iree_max(maximum_operand_count, record->op->operand_count);
    record->escapes =
        loom_vector_component_result_escapes(plan, component, member_index);
    escape_count += record->escapes ? 1u : 0u;
    member_index = record->next_member_index;
  }

  loom_vector_component_external_t* external_values = NULL;
  if (external_capacity != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        plan->context->arena, external_capacity, sizeof(*external_values),
        (void**)&external_values));
  }
  loom_value_id_t* packet_operands = NULL;
  if (maximum_operand_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        plan->context->arena, maximum_operand_count, sizeof(*packet_operands),
        (void**)&packet_operands));
  }
  iree_host_size_t external_count = 0;
  loom_value_id_t* escape_packets = NULL;
  if (escape_count != 0) {
    // Selection bounds member_count * packet_count to the static expansion
    // limit, and every escaping value is one component member.
    const iree_host_size_t escape_packet_count =
        escape_count * component->packet_count;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        plan->context->arena, escape_packet_count, sizeof(*escape_packets),
        (void**)&escape_packets));
  }
  iree_host_size_t retained_escape_index = 0;
  member_index = component->first_member_index;
  while (member_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    loom_vector_component_record_t* record = &plan->records[member_index];
    if (record->escapes) {
      if (loom_vector_component_producer_closure_demanded(plan, member_index)) {
        loom_vector_component_producer_closure_t* producer_closure =
            &plan->producer_closures[member_index];
        producer_closure->retained_packets =
            &escape_packets[retained_escape_index * component->packet_count];
        producer_closure->retained_packet_lane_count =
            component->packet_lane_count;
        producer_closure->retained_packet_count = component->packet_count;
      }
      ++retained_escape_index;
    }
    member_index = record->next_member_index;
  }
  IREE_ASSERT_EQ(retained_escape_index, escape_count);

  loom_rewriter_t* rewriter = plan->context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  const bool observe_operation_creation =
      rewriter->operation_creation.callback.fn != NULL;
  loom_builder_set_before(builder,
                          plan->records[component->last_member_index].op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);

  for (uint32_t packet_index = 0; packet_index < component->packet_count;
       ++packet_index) {
    const uint32_t lane_offset = packet_index * component->packet_lane_count;
    const uint32_t packet_lane_count = iree_min(
        component->lane_count - lane_offset, component->packet_lane_count);
    iree_host_size_t escape_index = 0;
    member_index = component->first_member_index;
    while (member_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
      loom_vector_component_record_t* record = &plan->records[member_index];
      loom_op_t* source_op = record->op;
      if (observe_operation_creation) {
        loom_rewriter_set_operation_creation_source(rewriter, source_op);
      }
      const uint64_t created_op_count_before = rewriter->created_op_count;
      const loom_value_id_t* source_operands =
          loom_op_const_operands(source_op);
      for (uint16_t i = 0; i < source_op->operand_count; ++i) {
        const loom_value_id_t source_operand = source_operands[i];
        const loom_type_t operand_type =
            loom_module_value_type(plan->context->module, source_operand);
        uint32_t operand_lane_count = 0;
        if (!loom_vector_component_static_lane_count(operand_type,
                                                     &operand_lane_count) ||
            operand_lane_count != component->lane_count) {
          packet_operands[i] = source_operand;
          continue;
        }
        const uint32_t producer_record_index =
            loom_vector_component_direct_producer_record(plan, record, i);
        if (loom_vector_component_record_is_internal_operand(
                plan, component, producer_record_index)) {
          IREE_ASSERT_NE(plan->records[producer_record_index].packet,
                         LOOM_VALUE_ID_INVALID);
          packet_operands[i] = plan->records[producer_record_index].packet;
        } else if (!loom_vector_component_retained_producer_packet(
                       plan, component, member_index, i, packet_index,
                       &packet_operands[i])) {
          IREE_RETURN_IF_ERROR(loom_vector_component_external_packet(
              plan, external_values, &external_count, external_capacity,
              source_operand, operand_type, component->lane_count, lane_offset,
              packet_lane_count, source_op->location, &packet_operands[i]));
        }
      }

      // Resolve and materialize every operand before linking a cloned packet
      // operation so each definition dominates its consumer. Row-major shape
      // aliases have identical packet types and forward the packet SSA value.
      if (record->shape_alias) {
        IREE_ASSERT_EQ(source_op->operand_count, 1u);
        record->packet = packet_operands[0];
      } else if (!loom_vector_splat_isa(source_op) || packet_index == 0 ||
                 packet_lane_count != component->packet_lane_count) {
        // A scalar splat can itself be a component member. Its previous
        // result still dominates this packet until the lane count changes.
        loom_op_t* packet_op = NULL;
        const loom_type_t source_result_type = loom_module_value_type(
            plan->context->module, loom_op_const_results(source_op)[0]);
        IREE_RETURN_IF_ERROR(loom_vector_packet_allocate_op(
            builder, source_op,
            loom_vector_component_packet_type(source_result_type,
                                              packet_lane_count),
            &packet_op));
        if (source_op->operand_count) {
          memcpy(loom_op_operands(packet_op), packet_operands,
                 source_op->operand_count * sizeof(*packet_operands));
        }
        record->packet = loom_op_const_results(packet_op)[0];
        IREE_RETURN_IF_ERROR(loom_builder_finalize_op(builder, packet_op));
      }
      if (record->escapes) {
        escape_packets[escape_index * component->packet_count + packet_index] =
            record->packet;
        ++escape_index;
      }
      record->created_op_count +=
          rewriter->created_op_count - created_op_count_before;
      member_index = record->next_member_index;
    }
  }

  iree_host_size_t escape_index = 0;
  member_index = component->first_member_index;
  while (member_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    loom_vector_component_record_t* record = &plan->records[member_index];
    if (record->escapes) {
      if (observe_operation_creation) {
        loom_rewriter_set_operation_creation_source(rewriter, record->op);
      }
      const uint64_t created_op_count_before = rewriter->created_op_count;
      loom_op_t* concat_op = NULL;
      const loom_value_id_t source_result =
          loom_op_const_results(record->op)[0];
      const loom_type_t source_result_type =
          loom_module_value_type(plan->context->module, source_result);
      const loom_type_t linear_result_type = loom_vector_component_packet_type(
          source_result_type, component->lane_count);
      IREE_RETURN_IF_ERROR(loom_vector_concat_build(
          builder, /*axis=*/0,
          &escape_packets[escape_index * component->packet_count],
          component->packet_count, linear_result_type, record->op->location,
          &concat_op));
      loom_value_id_t replacement = loom_vector_concat_result(concat_op);
      if (!loom_type_equal(linear_result_type, source_result_type)) {
        loom_op_t* bitcast_op = NULL;
        IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(
            builder, replacement, linear_result_type, source_result_type,
            record->op->location, &bitcast_op));
        replacement = loom_vector_bitcast_result(bitcast_op);
      }
      IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
          rewriter, record->op, &replacement, 1, value_checkpoint));
      IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_with(
          rewriter, source_result, replacement));
      record->created_op_count +=
          rewriter->created_op_count - created_op_count_before;
      ++escape_index;
    }
    member_index = record->next_member_index;
  }
  if (observe_operation_creation) {
    loom_rewriter_set_operation_creation_source(rewriter, NULL);
  }

  member_index = component->last_member_index;
  while (member_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    loom_vector_component_record_t* record = &plan->records[member_index];
    const uint32_t previous_member_index = record->previous_member_index;
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, record->op));
    member_index = previous_member_index;
  }
  if (plan->callbacks.rewritten_fn != NULL) {
    member_index = component->first_member_index;
    while (member_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
      const loom_vector_component_record_t* record =
          &plan->records[member_index];
      IREE_RETURN_IF_ERROR(plan->callbacks.rewritten_fn(
          plan->callbacks.user_data, record->op, &record->authored_query_result,
          record->created_op_count,
          /*erased_op_count=*/1));
      member_index = record->next_member_index;
    }
  }
  *out_rewritten_op_count += component->member_count;
  return iree_ok_status();
}

const loom_target_contract_query_result_t*
loom_vector_component_packet_query_cache_lookup(
    const loom_vector_component_packet_query_cache_t* cache,
    const loom_op_t* op) {
  const loom_vector_component_plan_t* plan = cache->plan;
  if (plan == NULL || op->result_count != 1) {
    return NULL;
  }
  const uint32_t record_index = loom_vector_component_record_for_value(
      plan, loom_op_const_results(op)[0]);
  if (record_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    return NULL;
  }
  const loom_vector_component_record_t* record = &plan->records[record_index];
  IREE_ASSERT_EQ(record->op, op);
  return &record->authored_query_result;
}

iree_status_t loom_vector_component_packet_legalize(
    loom_target_legalization_context_t* context,
    loom_vector_component_packet_callbacks_t callbacks,
    loom_vector_component_packet_query_cache_t* out_query_cache,
    uint32_t* out_rewritten_op_count) {
  *out_query_cache = loom_vector_component_packet_query_cache_empty();
  context->deferred_packet_stores = (iree_bitmap_t){0};
  *out_rewritten_op_count = 0;
  if (context->source_function_has_unsupported_vector_carrier) {
    return iree_ok_status();
  }
  const loom_target_vector_packet_policy_t* policy =
      context->vector_packet_policy;
  if (policy->native_lane_count_count == 0) {
    return iree_ok_status();
  }

  if (!iree_any_bit_set(context->value_domain->operation_traits,
                        LOOM_TRAIT_DECOMPOSABLE)) {
    return iree_ok_status();
  }
  const loom_value_ordinal_t definition_count =
      context->value_domain->definition_count;
  if (definition_count == 0) {
    return iree_ok_status();
  }

  uint32_t record_capacity = 0;
  for (loom_value_ordinal_t ordinal = 0; ordinal < definition_count;
       ++ordinal) {
    const loom_value_t* value = loom_module_value(
        context->module, context->value_domain->value_ids[ordinal]);
    if (loom_value_is_block_arg(value)) {
      continue;
    }
    loom_op_t* op = loom_value_def_op(value);
    uint32_t lane_count = 0;
    bool shape_alias = false;
    if (op != NULL && loom_vector_component_describe(
                          context->module, op, &lane_count, &shape_alias)) {
      ++record_capacity;
    }
  }
  if (record_capacity == 0) {
    return iree_ok_status();
  }

  loom_vector_component_plan_t* plan = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(context->arena, sizeof(*plan), (void**)&plan));
  *plan = (loom_vector_component_plan_t){
      .context = context,
      .callbacks = callbacks,
      .record_capacity = record_capacity,
  };
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->arena, definition_count, sizeof(*plan->value_record_indices),
      (void**)&plan->value_record_indices));
  memset(plan->value_record_indices, 0,
         definition_count * sizeof(*plan->value_record_indices));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->arena, record_capacity, sizeof(*plan->records),
      (void**)&plan->records));

  for (loom_value_ordinal_t ordinal = 0; ordinal < definition_count;
       ++ordinal) {
    const loom_value_t* value = loom_module_value(
        context->module, context->value_domain->value_ids[ordinal]);
    if (!loom_value_is_block_arg(value)) {
      loom_op_t* op = loom_value_def_op(value);
      if (op != NULL) {
        IREE_RETURN_IF_ERROR(loom_vector_component_classify_op(plan, op));
      }
    }
  }
  IREE_ASSERT_EQ(plan->record_count, record_capacity);
  out_query_cache->plan = plan;
  if (plan->demanded_record_count == 0) {
    return iree_ok_status();
  }
  loom_vector_component_classify_packet_terminal_ownership(plan);
  IREE_RETURN_IF_ERROR(loom_vector_component_classify_candidates(
      plan, LOOM_VECTOR_COMPONENT_CANDIDATE_SCOPE_REJECTED_ROOTS));
  IREE_RETURN_IF_ERROR(loom_vector_component_mark_producer_closures(plan));
  loom_vector_component_propagate_producer_closures(plan);
  IREE_RETURN_IF_ERROR(
      loom_vector_component_expand_retained_packet_closures(plan));
  IREE_RETURN_IF_ERROR(loom_vector_component_classify_candidates(
      plan, LOOM_VECTOR_COMPONENT_CANDIDATE_SCOPE_LEGAL_PRODUCERS));
  loom_vector_component_select_independent_candidates(plan);
  loom_vector_component_constrain_producer_closures(plan);
  loom_vector_component_form(plan);
  IREE_RETURN_IF_ERROR(loom_vector_component_compact(plan));

  IREE_RETURN_IF_ERROR(loom_vector_component_select_partitions(plan));
  // Source-query analyses are valid only before mutation of the represented
  // function. Retain all memory decisions across the complete component batch.
  for (uint32_t remaining = plan->component_count; remaining > 0; --remaining) {
    IREE_RETURN_IF_ERROR(loom_vector_component_prepare_memory_roots(
        plan, &plan->components[remaining - 1u]));
  }
  loom_vector_component_reconcile_producer_closure_selections(plan);
  IREE_RETURN_IF_ERROR(loom_vector_component_capture_retained_producers(plan));
  for (uint32_t remaining = plan->component_count; remaining > 0; --remaining) {
    uint32_t rewritten_op_count = 0;
    IREE_RETURN_IF_ERROR(loom_vector_component_materialize(
        plan, &plan->components[remaining - 1u], &rewritten_op_count));
    *out_rewritten_op_count += rewritten_op_count;
  }
  return iree_ok_status();
}
