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
#include "loom/ops/vector/ops.h"
#include "loom/target/contract.h"
#include "loom/transforms/vector/component_packet_rewrite.h"
#include "loom/transforms/vector/packet_legalization.h"
#include "loom/transforms/vector/packet_load.h"
#include "loom/transforms/vector/packet_plan.h"
#include "loom/util/fact_origin.h"
#include "loom/util/fact_vector_partition.h"

#define LOOM_VECTOR_COMPONENT_MEMBER_LIMIT \
  (LOOM_VECTOR_PACKET_STATIC_OP_LIMIT / 2u)

typedef enum loom_vector_component_candidate_scope_e {
  LOOM_VECTOR_COMPONENT_CANDIDATE_SCOPE_REJECTED_ROOTS = 0,
  LOOM_VECTOR_COMPONENT_CANDIDATE_SCOPE_LEGAL_PRODUCERS = 1,
} loom_vector_component_candidate_scope_t;

// Keep widths whose static expansion fits one component. Applying this before
// union preserves the opportunity to select each smaller group independently.
static uint64_t loom_vector_component_bounded_candidates(
    const loom_target_vector_packet_policy_t* policy, uint32_t lane_count,
    uint32_t op_count, uint64_t candidate_bits) {
  // Widths are widest first. Once the narrowest remaining width fits,
  // every wider one also fits, including when a suffix splits into powers
  // of two.
  while (candidate_bits) {
    const uint32_t i = iree_math_floor_log2_u64(candidate_bits);
    const uint32_t packet_count = loom_vector_component_packet_count(
        policy, lane_count, policy->native_lane_counts[i]);
    if ((uint64_t)packet_count * op_count <=
        loom_vector_component_expansion_op_limit(policy)) {
      break;
    }
    candidate_bits &= ~(UINT64_C(1) << i);
  }
  return candidate_bits;
}

static uint32_t loom_vector_component_static_lane_count(loom_type_t type) {
  uint64_t lane_count = 0;
  if (!loom_type_is_vector(type) || !loom_type_is_all_static(type) ||
      !loom_type_static_element_count(type, &lane_count) ||
      lane_count > UINT32_MAX) {
    return 0;
  }
  return (uint32_t)lane_count;
}

typedef enum loom_vector_member_kind_e {
  LOOM_VECTOR_MEMBER_ARITHMETIC,
  LOOM_VECTOR_MEMBER_SHAPE_ALIAS,
  LOOM_VECTOR_MEMBER_NUMERIC_CONVERSION,
} loom_vector_member_kind_t;

// Returns the common row-major lane count, or zero for a non-member.
// The capacity pass only needs the count. During collection, retain any
// change in shape or numerical domain while both types are available.
static uint32_t loom_vector_component_describe(
    const loom_module_t* module, const loom_op_t* op,
    loom_vector_member_kind_t* out_kind) {
  const bool bitcast = loom_vector_bitcast_isa(op);
  if (op->result_count != 1 || op->region_count != 0 ||
      op->successor_count != 0 ||
      (!bitcast &&
       !iree_all_bits_set(loom_op_effective_traits(module, op),
                          LOOM_TRAIT_PURE | LOOM_TRAIT_DECOMPOSABLE))) {
    return 0;
  }
  const loom_type_t result_type =
      loom_module_value_type(module, loom_op_const_results(op)[0]);
  const uint32_t lane_count =
      loom_vector_component_static_lane_count(result_type);
  if (!lane_count ||
      (lane_count == 1 && loom_type_rank(result_type) == 1 && !bitcast)) {
    return 0;
  }
  loom_vector_member_kind_t kind = LOOM_VECTOR_MEMBER_ARITHMETIC;
  const loom_value_id_t* operands = loom_op_const_operands(op);
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const loom_type_t operand_type =
        loom_module_value_type(module, operands[i]);
    if (!loom_type_is_vector(operand_type)) {
      continue;
    }
    if (loom_vector_component_static_lane_count(operand_type) != lane_count) {
      return 0;
    }
    if (!out_kind || op->operand_count != 1) {
      continue;
    }
    if (bitcast) {
      // Equal lane counts in a verified bitcast preserve each element's
      // bits. A type-changing cast still needs a cast in each packet.
      if (loom_type_equal(
              loom_vector_component_packet_type(operand_type, lane_count),
              loom_vector_component_packet_type(result_type, lane_count))) {
        kind = LOOM_VECTOR_MEMBER_SHAPE_ALIAS;
      }
    } else {
      // Integer/float conversions can introduce a wider intermediate before
      // final packet selection. A predicate result only classifies the input.
      const loom_scalar_type_t source = loom_type_element_type(operand_type);
      const loom_scalar_type_t result = loom_type_element_type(result_type);
      if ((loom_scalar_type_is_float(source) &&
           loom_scalar_type_is_integer(result) &&
           result != LOOM_SCALAR_TYPE_I1) ||
          (loom_scalar_type_is_integer(source) &&
           loom_scalar_type_is_float(result))) {
        kind = LOOM_VECTOR_MEMBER_NUMERIC_CONVERSION;
      }
    }
  }
  if (out_kind) {
    *out_kind = kind;
  }
  return lane_count;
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
    if (width == 0 || width > lane_count ||
        (width == lane_count &&
         !loom_vector_packet_retains_compute_width(policy))) {
      continue;
    }
    if (loom_target_legalization_has_source_vector_carrier(
            context, loom_vector_packet_type(type, width),
            LOOM_VALUE_ID_INVALID) &&
        loom_vector_component_tail_has_carriers(context, type, lane_count,
                                                width)) {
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
  const bool is_load = loom_vector_load_isa(op);
  if (is_load &&
      !iree_any_bit_set(
          context->vector_packet_policy->flags,
          LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_MEMORY_ROOT_COMPONENTS)) {
    return iree_ok_status();
  }
  loom_vector_member_kind_t kind = LOOM_VECTOR_MEMBER_ARITHMETIC;
  const uint32_t lane_count =
      is_load ? loom_vector_component_static_lane_count(loom_module_value_type(
                    context->module, loom_vector_load_result(op)))
              : loom_vector_component_describe(context->module, op, &kind);
  if (!lane_count) {
    return iree_ok_status();
  }
  const loom_value_id_t result = loom_op_const_results(op)[0];
  const loom_value_t* result_value = loom_module_value(context->module, result);
  if (loom_value_has_attribute_uses(result_value) ||
      loom_module_value_has_type_uses(context->module, result) ||
      authored_query_result->outcome == LOOM_TARGET_CONTRACT_QUERY_INVALID_IR ||
      loom_target_contract_query_result_is_terminal_rejection(
          authored_query_result) ||
      (authored_query_result->outcome == LOOM_TARGET_CONTRACT_QUERY_LEGAL &&
       loom_target_legalization_op_has_source_vector_carriers(context, op))) {
    return iree_ok_status();
  }
  uint64_t candidate_bits = 0;
  if (is_load) {
    IREE_RETURN_IF_ERROR(loom_vector_packet_load_candidate_bits(
        context, op, context->vector_packet_policy,
        loom_module_value_type(context->module, result), &candidate_bits));
  } else if (kind == LOOM_VECTOR_MEMBER_SHAPE_ALIAS) {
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
  if (loom_vector_slice_isa(op) && !loom_vector_slice_offsets(op).count) {
    loom_vector_component_record_window(plan, op);
    return iree_ok_status();
  }
  loom_vector_member_kind_t kind = LOOM_VECTOR_MEMBER_ARITHMETIC;
  const uint32_t lane_count =
      loom_vector_component_describe(plan->context->module, op, &kind);
  if (!lane_count) {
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
      .union_op_count = kind != LOOM_VECTOR_MEMBER_SHAPE_ALIAS,
      .store_value = LOOM_VALUE_ID_INVALID,
      .union_last_block_ordinal = op->block_ordinal,
      .component_index = LOOM_VECTOR_COMPONENT_INDEX_INVALID,
      .next_member_index = LOOM_VECTOR_COMPONENT_INDEX_INVALID,
      .previous_member_index = LOOM_VECTOR_COMPONENT_INDEX_INVALID,
      .packet = LOOM_VALUE_ID_INVALID,
      .lane_count = lane_count,
      .shape_alias = kind == LOOM_VECTOR_MEMBER_SHAPE_ALIAS,
      .snapshot_flags = kind == LOOM_VECTOR_MEMBER_NUMERIC_CONVERSION
                            ? LOOM_VECTOR_COMPONENT_SNAPSHOT_CONVERSION
                            : 0,
  };
  IREE_RETURN_IF_ERROR(loom_target_legalization_query_contract(
      plan->context, op, &record->authored_query_result));
  const bool rejected = record->authored_query_result.outcome ==
                            LOOM_TARGET_CONTRACT_QUERY_INVALID_IR ||
                        loom_target_contract_query_result_is_terminal_rejection(
                            &record->authored_query_result);
  record->blocked =
      rejected || loom_value_has_attribute_uses(result_value) ||
      loom_module_value_has_type_uses(plan->context->module, result);
  record->origin_requires_packets =
      loom_vector_component_origin_requires_packets(plan, record);
  record->demanded =
      record->origin_requires_packets ||
      (!rejected && (record->authored_query_result.outcome !=
                         LOOM_TARGET_CONTRACT_QUERY_LEGAL ||
                     !loom_target_legalization_op_has_source_vector_carriers(
                         plan->context, op)));
  if (record->demanded) {
    ++plan->component_count;
    if (lane_count >= LOOM_VECTOR_PACKET_STATIC_OP_LIMIT / 2u &&
        !record->blocked &&
        loom_vector_packet_private_staging_allowed(
            plan->context->vector_packet_policy)) {
      loom_vector_component_classify_window_widths(plan, record, result_value);
    }
  }

  const loom_value_ordinal_t result_ordinal =
      loom_local_value_domain_ordinal(plan->context->value_domain, result);
  IREE_ASSERT_EQ(plan->value_record_indices[result_ordinal], 0u);
  plan->value_record_indices[result_ordinal] = record_index + 1u;
  return iree_ok_status();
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
  --plan->component_count;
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
    if (!authored_legal && !record->candidate_bits) {
      loom_vector_component_select_computation(plan, record_index);
    }
  }
  return iree_ok_status();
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

// A vector.load is external to the arithmetic component. Classification
// already established that all vector operands have the result's lane count.
static loom_op_t* loom_vector_component_operand_load(
    const loom_vector_component_plan_t* plan, loom_value_id_t operand) {
  const loom_value_t* value = loom_module_value(plan->context->module, operand);
  loom_op_t* op =
      loom_value_is_block_arg(value) ? NULL : loom_value_def_op(value);
  return op && loom_vector_load_isa(op) ? op : NULL;
}

static loom_value_ordinal_t loom_vector_component_retained_load_ordinal(
    const loom_vector_component_plan_t* plan, loom_value_id_t operand) {
  if (!iree_any_bit_set(
          plan->context->vector_packet_policy->flags,
          LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_MEMORY_ROOT_COMPONENTS)) {
    return LOOM_VALUE_ORDINAL_INVALID;
  }
  loom_op_t* load = loom_vector_component_operand_load(plan, operand);
  if (!load) {
    return LOOM_VALUE_ORDINAL_INVALID;
  }
  const loom_value_ordinal_t ordinal =
      loom_local_value_domain_ordinal(plan->context->value_domain, operand);
  if (ordinal >= plan->context->value_domain->definition_count) {
    return LOOM_VALUE_ORDINAL_INVALID;
  }
  if (plan->retained_loads &&
      plan->retained_loads[ordinal].first_consumer_record_index) {
    return ordinal;
  }
  return loom_vector_component_load_is_component_owned(plan, load, operand)
             ? ordinal
             : LOOM_VALUE_ORDINAL_INVALID;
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
  bool needed = false;
  for (uint32_t record_index = 0; !needed && record_index < plan->record_count;
       ++record_index) {
    const loom_vector_component_record_t* record = &plan->records[record_index];
    if (!record->demanded || record->blocked) {
      continue;
    }
    needed = loom_vector_component_requires_producer_closure(record) ||
             loom_vector_component_result_requires_packet_retention(
                 plan, record_index);
    for (uint16_t i = 0; !needed && i < record->op->operand_count; ++i) {
      const uint32_t producer_index =
          loom_vector_component_direct_producer_record(plan, record, i);
      needed = loom_vector_component_has_retained_packet_edge(
                   plan, record_index, producer_index) ||
               loom_vector_component_retained_load_ordinal(
                   plan, loom_op_const_operands(record->op)[i]) !=
                   LOOM_VALUE_ORDINAL_INVALID;
    }
  }
  if (!needed) {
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
            .first_load_ordinal = LOOM_VALUE_ORDINAL_INVALID,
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
        ++plan->component_count;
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
  ++plan->component_count;
  worklist[(*worklist_count)++] = record_index;
}

// With a fixed register bank, defer multi-packet stores until linearization
// exposes the ranges. A disjoint store can then retire packets as they arrive
// instead of keeping the whole result live.
static bool loom_vector_component_spans_registers(
    const loom_target_vector_packet_policy_t* policy,
    const loom_vector_component_record_t* record, loom_type_t type) {
  if (!policy->packet_register_count) {
    return false;
  }
  const uint32_t bits = loom_vector_packet_element_bit_count(
      policy, loom_type_element_type(type));
  return (uint64_t)record->lane_count * bits > policy->native_bit_counts[0];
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
  const loom_target_vector_packet_policy_t* policy =
      plan->context->vector_packet_policy;
  const bool retain_width = loom_vector_packet_retains_compute_width(policy);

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
    loom_vector_component_producer_closure_t* closure =
        &plan->producer_closures[record_index];
    for (uint16_t i = 0; i < record->op->operand_count; ++i) {
      const uint32_t producer_index =
          loom_vector_component_direct_producer_record(plan, record, i);
      if (loom_vector_component_has_retained_packet_edge(plan, record_index,
                                                         producer_index)) {
        closure->demanded = true;
        loom_vector_component_enqueue_retained_record(
            plan, producer_index, worklist, &worklist_count);
      }

      const loom_value_id_t operand = loom_op_const_operands(record->op)[i];
      const loom_value_ordinal_t load_ordinal =
          loom_vector_component_retained_load_ordinal(plan, operand);
      if (load_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
        continue;
      }
      IREE_RETURN_IF_ERROR(
          loom_vector_component_prepare_retained_load_tables(plan));
      loom_vector_component_retained_load_t* retained_load =
          &plan->retained_loads[load_ordinal];
      closure->demanded = true;
      if (retained_load->first_consumer_record_index) {
        // The first encounter already enqueued every consumer.
        continue;
      }
      retained_load->first_consumer_record_index = record_index + 1u;
      ++closure->retained_load_count;
      closure->first_load_ordinal =
          iree_min(closure->first_load_ordinal, load_ordinal);
      const loom_value_t* load_value =
          loom_module_value(plan->context->module, operand);
      closure->linearize_memory |=
          plan->context->mode == LOOM_TARGET_LEGALIZATION_MODE_EAGER &&
          retain_width && loom_type_rank(load_value->type) > 1;
      IREE_RETURN_IF_ERROR(loom_vector_packet_load_candidate_bits(
          plan->context, loom_value_def_op(load_value), policy,
          load_value->type, &retained_load->candidate_bits));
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
        if (plan->context->mode == LOOM_TARGET_LEGALIZATION_MODE_EAGER &&
            loom_type_rank(result_value->type) > 1 &&
            loom_vector_store_isa(user_op) && !record->blocked &&
            (retain_width || loom_vector_component_spans_registers(
                                 policy, record, result_value->type))) {
          closure->demanded = true;
          closure->linearize_memory = true;
        }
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
static iree_status_t loom_vector_component_constrain_producer_closures(
    loom_vector_component_plan_t* plan) {
  if (plan->producer_closures == NULL) {
    return iree_ok_status();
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
        const loom_value_ordinal_t ordinal = loom_local_value_domain_ordinal(
            plan->context->value_domain, loom_op_const_operands(record->op)[i]);
        if (ordinal >= plan->context->value_domain->definition_count) {
          continue;
        }
        const loom_vector_component_retained_load_t retained_load =
            plan->retained_loads[ordinal];
        if (!retained_load.first_consumer_record_index) {
          continue;
        }
        record->candidate_bits &= retained_load.candidate_bits;
        const uint32_t first_consumer_index =
            retained_load.first_consumer_record_index - 1u;
        loom_vector_component_record_t* first =
            &plan->records[first_consumer_index];
        // Independent stores can slice one native input at different widths.
        // Matching operations keep a common partition to share work such as
        // the F32 intermediate of F16 widening to F32 and F64.
        if (plan->context->vector_packet_policy->packet_register_count &&
            record->packet_terminal != first->packet_terminal &&
            record->op->kind != first->op->kind) {
          record->snapshot_flags |=
              LOOM_VECTOR_COMPONENT_SNAPSHOT_MULTIPLE_TERMINALS;
          first->snapshot_flags |=
              LOOM_VECTOR_COMPONENT_SNAPSHOT_MULTIPLE_TERMINALS;
          continue;
        }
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
    loom_vector_component_record_t* root = &plan->records[root_index];
    root->candidate_bits &= record->candidate_bits;
    root->snapshot_flags |= record->snapshot_flags;
    // A common load can join these consumers even when no arithmetic
    // record reaches both terminals.
    if (root->packet_terminal != record->packet_terminal) {
      root->snapshot_flags |= LOOM_VECTOR_COMPONENT_SNAPSHOT_MULTIPLE_TERMINALS;
    }
    plan->producer_closures[root_index].linearize_memory |=
        plan->producer_closures[record_index].linearize_memory;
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
    record->snapshot_flags = plan->records[root_index].snapshot_flags;
    // A shaped store can be several components away from its loads. Keep
    // every observation in place until the row intervals are known.
    if (plan->producer_closures[root_index].linearize_memory) {
      record->candidate_bits = 0;
      loom_vector_component_deferrals_t* deferrals = plan->callbacks.deferrals;
      IREE_RETURN_IF_ERROR(loom_target_defer_value(
          deferrals->arena, loom_op_const_results(record->op)[0],
          &deferrals->transfers));
      const loom_value_id_t* operands = loom_op_const_operands(record->op);
      for (uint16_t i = 0; i < record->op->operand_count; ++i) {
        if (loom_vector_component_operand_load(plan, operands[i])) {
          IREE_RETURN_IF_ERROR(loom_target_defer_value(
              deferrals->arena, operands[i], &deferrals->transfers));
        }
      }
    }
  }
  return iree_ok_status();
}

static bool loom_vector_component_shares_snapshot(
    const loom_vector_component_record_t* record) {
  return iree_all_bits_set(record->snapshot_flags,
                           LOOM_VECTOR_COMPONENT_SNAPSHOT_SHARED);
}

static loom_vector_component_partition_t loom_vector_component_partition(
    const loom_vector_component_plan_t* plan, uint32_t index) {
  const loom_vector_component_record_t* record = &plan->records[index];
  if (iree_all_bits_set(record->snapshot_flags,
                        LOOM_VECTOR_COMPONENT_SNAPSHOT_SHARED |
                            LOOM_VECTOR_COMPONENT_SNAPSHOT_CONVERSION) ||
      (plan->producer_closures &&
       plan->producer_closures[index].provenance_demanded)) {
    return LOOM_VECTOR_COMPONENT_REQUIRE_PACKETS;
  }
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
  const loom_target_vector_packet_policy_t* policy =
      plan->context->vector_packet_policy;
  const bool prefer_snapshots =
      !loom_vector_packet_private_staging_allowed(policy) &&
      plan->context->mode == LOOM_TARGET_LEGALIZATION_MODE_FINAL;
  const bool owns_memory_roots = iree_any_bit_set(
      policy->flags,
      LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_MEMORY_ROOT_COMPONENTS);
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
    uint32_t op_count = component_root->union_op_count;
    uint64_t insertion_ordinal = component_root->union_last_block_ordinal;
    loom_vector_component_partition_t partition =
        loom_vector_component_partition(plan, record_index);
    component_root->union_partition = partition;
    const bool stores_snapshot =
        prefer_snapshots &&
        partition == LOOM_VECTOR_COMPONENT_PREFER_TERMINAL &&
        plan->records[record->packet_terminal - 1u].store_value !=
            LOOM_VALUE_ID_INVALID;
    // Defer for an extra input selection only when a terminal can take over
    // the same lane program. Mixed signatures such as a select and its mask
    // need the projected native contracts even across a component cut.
    const bool price_external_slices =
        !owns_memory_roots && record->packet_terminal &&
        loom_vector_packet_has_indexed_lanes(record->op);
    if (price_external_slices && record->store_packet_bits) {
      // A lone native consumer also needs to select its composed input.
      record->selects_input = true;
    }
    bool has_producer_root = false;
    bool can_merge = true;
    for (uint16_t i = 0; i < record->op->operand_count; ++i) {
      const uint32_t producer_root_index =
          loom_vector_component_operand_root(plan, record, i);
      if (producer_root_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID ||
          !plan->records[producer_root_index].demanded) {
        if (!stores_snapshot && !price_external_slices) {
          continue;
        }
        const loom_value_id_t operand = loom_op_const_operands(record->op)[i];
        if (!loom_type_is_vector(
                loom_module_value_type(plan->context->module, operand))) {
          continue;
        }
        const loom_value_fact_vector_partition_t input =
            loom_value_fact_table_query_vector_partition(
                plan->context->fact_table, operand);
        if (input.snapshot_count) {
          // A store can consume this computation in pieces. Keeping the
          // entire graph for a loop would require staging the snapshot.
          if (stores_snapshot) {
            partition =
                iree_max(partition, LOOM_VECTOR_COMPONENT_PREFER_PACKETS);
          }
        } else if (price_external_slices &&
                   !loom_vector_component_is_uniform(
                       loom_rewriter_value_defining_op(plan->context->rewriter,
                                                       operand))) {
          // Without a memory root plan even a single operator must also
          // select an input per packet. Leave oversized selections intact
          // for the store's streaming or load-capture plan.
          record->selects_input = true;
        }
        continue;
      }
      if (producer_root_index == component_root_index ||
          !loom_vector_component_root_is_first_operand(plan, record, i,
                                                       producer_root_index)) {
        continue;
      }
      const loom_vector_component_record_t* producer_root =
          &plan->records[producer_root_index];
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
      op_count += producer_root->union_op_count;
      insertion_ordinal =
          iree_max(insertion_ordinal, producer_root->union_last_block_ordinal);
    }
    // A budget cut preserves the preference on both sides. The consumer
    // will receive the packets formed by the preceding component.
    if (partition == LOOM_VECTOR_COMPONENT_PREFER_PACKETS) {
      component_root->union_partition = partition;
    }
    if (!has_producer_root || !can_merge || candidate_bits == 0) {
      continue;
    }

    // Keep the eager opportunity to form one loop. In the final pass, stop
    // growing a shared computation while both sides can still use packets.
    // Protect provenance and shared conversions in both modes.
    if (partition == LOOM_VECTOR_COMPONENT_REQUIRE_PACKETS ||
        (plan->context->mode == LOOM_TARGET_LEGALIZATION_MODE_FINAL &&
         partition == LOOM_VECTOR_COMPONENT_PREFER_PACKETS)) {
      candidate_bits = loom_vector_component_bounded_candidates(
          plan->context->vector_packet_policy, record->lane_count, op_count,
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
    component_root->union_member_count = (uint16_t)member_count;
    component_root->union_op_count = (uint16_t)op_count;
    component_root->union_last_block_ordinal = insertion_ordinal;
    component_root->union_partition = partition;
  }
}

// The widest common candidate minimizes packet count. At most one narrower
// width gives an exact split for the same count, sharing uniform operands
// across every packet.
static void loom_vector_component_rank_widths(
    const loom_target_vector_packet_policy_t* policy, uint64_t candidates,
    loom_vector_component_t* component) {
  const uint16_t* widths = policy->native_lane_counts;
  const uint16_t widest =
      widths[iree_math_count_trailing_zeros_u64(candidates)];
  component->widest_lanes = widest;
  const uint32_t packet_count =
      loom_vector_component_packet_count(policy, component->lane_count, widest);
  component->packet_count = packet_count;
  if ((uint64_t)widest * packet_count == component->lane_count) {
    return;
  }
  candidates &= candidates - 1u;
  while (candidates) {
    const uint16_t width =
        widths[iree_math_count_trailing_zeros_u64(candidates)];
    const uint64_t extent = (uint64_t)width * packet_count;
    if (extent <= component->lane_count) {
      if (extent == component->lane_count) {
        component->uniform_lanes = width;
      }
      break;
    }
    candidates &= candidates - 1u;
  }
}

// Only a tie needs to consult packet boundaries outside the component.
// For example, 3+3+3 cuts across the inputs and results of a 4+4+1 math
// recipe, which can force all nine lanes of the recipe back to scalars.
static bool loom_vector_component_uses_width(
    const loom_vector_component_plan_t* plan,
    const loom_vector_component_record_t* record, uint32_t width) {
  if (record->result_packet_lanes == width) {
    return true;
  }
  const loom_value_id_t* operands = loom_op_const_operands(record->op);
  for (uint16_t i = 0; i < record->op->operand_count; ++i) {
    const loom_value_fact_vector_partition_t input =
        loom_value_fact_table_query_vector_partition(plan->context->fact_table,
                                                     operands[i]);
    if (input.snapshot_lane_count == width ||
        input.regular_lane_count == width) {
      return true;
    }
  }
  return false;
}

static iree_status_t loom_vector_component_compact(
    loom_vector_component_plan_t* plan) {
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      plan->context->arena, plan->component_count, sizeof(*plan->components),
      (void**)&plan->components));

  // Materialization sinks each component to its final member. Walking
  // backward assigns ordinals by that anchor, so reverse component order
  // and prepended member lists both visit producers before consumers.
  uint32_t next_index = 0;
  for (uint32_t remaining = plan->record_count; remaining > 0; --remaining) {
    const uint32_t record_index = remaining - 1u;
    loom_vector_component_record_t* record = &plan->records[record_index];
    if (!record->demanded) {
      continue;
    }
    loom_vector_component_record_t* root =
        &plan->records[loom_vector_component_find_root(plan, record_index)];
    loom_vector_component_t* component;
    if (root->component_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
      root->component_index = next_index++;
      component = &plan->components[root->component_index];
      *component = (loom_vector_component_t){
          .last_member_index = record_index,
          .lane_count = record->lane_count,
      };
      record->grouped_store = NULL;
      if (!root->blocked && root->candidate_bits &&
          plan->context->policy !=
              LOOM_TARGET_LEGALIZATION_POLICY_REFERENCE_ONLY) {
        loom_vector_component_rank_widths(plan->context->vector_packet_policy,
                                          root->candidate_bits, component);
      }
    } else {
      component = &plan->components[root->component_index];
      record->next_member_index = component->first_member_index;
      plan->records[record->next_member_index].previous_member_index =
          record_index;
    }
    component->first_member_index = record_index;
    ++component->member_count;
    record->component_index = root->component_index;
    if (component->uniform_lanes &&
        loom_vector_component_uses_width(plan, record,
                                         component->widest_lanes)) {
      component->uniform_lanes = 0;
      // A budget cut can leave an interior component with no fixed inputs
      // or slices of its own. It must still agree with the closure members
      // on both sides of the cut.
      if (loom_vector_component_producer_closure_demanded(plan, record_index)) {
        const uint32_t closure_root =
            plan->producer_closures[record_index].parent_index;
        plan->producer_closures[closure_root].preserve_widest = true;
      }
    }
  }
  return iree_ok_status();
}

// A sole store can retire groups of inputs while capturing just results.
static bool loom_vector_component_prefers_read_groups(
    const loom_target_vector_packet_policy_t* policy,
    const loom_vector_component_t* component, uint32_t load_count,
    const loom_value_t* first_input, const loom_value_t* result) {
  if (load_count > 1) {
    return component->packet_count * (1u + (uint64_t)load_count) >
           LOOM_VECTOR_PACKET_STATIC_OP_LIMIT;
  }
  const uint32_t input_bits = loom_vector_packet_element_bit_count(
      policy, loom_type_element_type(first_input->type));
  const uint32_t output_bits = loom_vector_packet_element_bit_count(
      policy, loom_type_element_type(result->type));
  return loom_vector_packet_narrows_large_input(policy, component->lane_count,
                                                input_bits, output_bits);
}

static iree_status_t loom_vector_component_select(
    loom_vector_component_plan_t* plan, loom_vector_component_t* component) {
  if (!component->widest_lanes) {
    return iree_ok_status();
  }
  const loom_vector_component_record_t* last =
      &plan->records[component->last_member_index];
  const uint32_t op_count = plan->records[last->parent_index].union_op_count;
  // A single packet must flatten a computation. Rebuilding only its
  // boundary aliases at the same width would reproduce the input IR.
  if (component->packet_count == 1 && !op_count) {
    return iree_ok_status();
  }
  const loom_target_vector_packet_policy_t* policy =
      plan->context->vector_packet_policy;
  uint16_t uniform_lanes = component->uniform_lanes;
  bool needs_legalization = false;
  uint32_t retained_load_count = 0;
  loom_value_ordinal_t first_load_ordinal = LOOM_VALUE_ORDINAL_INVALID;
  uint32_t member_index = component->first_member_index;
  while (member_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    const loom_vector_component_record_t* record = &plan->records[member_index];
    const loom_vector_component_producer_closure_t* closure =
        plan->producer_closures ? &plan->producer_closures[member_index] : NULL;
    needs_legalization |= record->authored_query_result.outcome !=
                              LOOM_TARGET_CONTRACT_QUERY_LEGAL ||
                          (closure && closure->demanded);
    if (closure) {
      if (uniform_lanes && closure->demanded &&
          plan->producer_closures[closure->parent_index].preserve_widest) {
        uniform_lanes = 0;
      }
      retained_load_count += closure->retained_load_count;
      first_load_ordinal =
          iree_min(first_load_ordinal, closure->first_load_ordinal);
    }
    member_index = record->next_member_index;
  }
  if (!needs_legalization) {
    return iree_ok_status();
  }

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

  const uint32_t ops_per_packet = iree_max(op_count, 1u + last->selects_input);
  // A shared stored result without an indexed carrier or private storage
  // must keep one value per packet. One operation per such value fits if
  // even the narrowest input tuple fits a concat. Bound additional expansion.
  if ((uint64_t)component->packet_count * ops_per_packet >
          loom_vector_component_expansion_op_limit(policy) &&
      !(loom_vector_component_shares_snapshot(last) && ops_per_packet == 1u &&
        component->lane_count <= UINT16_MAX)) {
    // A native computation that only exceeded the static expansion budget
    // may still feed a streaming store or a bounded store of the snapshot.
    if (last->union_partition == LOOM_VECTOR_COMPONENT_PREFER_TERMINAL &&
        last->store_value != LOOM_VALUE_ID_INVALID &&
        (policy->maximum_indexed_bit_count ||
         !loom_vector_packet_private_staging_allowed(policy))) {
      if (!last->store_packet_bits) {
        component->action = LOOM_VECTOR_COMPONENT_DEFER_TO_STORE;
      } else if (plan->context->mode == LOOM_TARGET_LEGALIZATION_MODE_EAGER) {
        // The composed store could not stream. Preserve this consumer until
        // final legalization can see the producer's actual representation.
        loom_vector_component_deferrals_t* deferrals =
            plan->callbacks.deferrals;
        IREE_RETURN_IF_ERROR(loom_target_defer_value(
            deferrals->arena, loom_op_const_results(last->op)[0],
            &deferrals->producers));
      }
    }
    return iree_ok_status();
  }
  // Retain short independent packets. Beyond two groups let the sole
  // store choose a grouped loop or preserve the original snapshot.
  if (plan->context->mode == LOOM_TARGET_LEGALIZATION_MODE_EAGER &&
      last->union_partition == LOOM_VECTOR_COMPONENT_PREFER_TERMINAL &&
      last->store_value != LOOM_VALUE_ID_INVALID &&
      component->packet_count > 2u * LOOM_VECTOR_PACKET_TRANSFER_GROUP_LIMIT &&
      iree_any_bit_set(
          policy->flags,
          LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_PREFER_NATIVE_STREAMS)) {
    component->action = LOOM_VECTOR_COMPONENT_DEFER_TO_STORE;
    return iree_ok_status();
  }
  component->packet_lane_count =
      uniform_lanes ? uniform_lanes : component->widest_lanes;
  if (plan->context->mode != LOOM_TARGET_LEGALIZATION_MODE_EAGER ||
      last->store_value == LOOM_VALUE_ID_INVALID || !retained_load_count) {
    return iree_ok_status();
  }
  const loom_value_t* first_input = loom_module_value(
      plan->context->module,
      plan->context->value_domain->value_ids[first_load_ordinal]);
  const loom_value_t* result =
      loom_module_value(plan->context->module, last->store_value);
  const bool group_reads =
      iree_any_bit_set(
          policy->flags,
          LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_GROUP_NATIVE_READS) &&
      loom_vector_component_prefers_read_groups(
          policy, component, retained_load_count, first_input, result);
  // A sole store may retire inputs as it computes the result. Shared
  // inputs must remain available through the last consumer instead.
  const bool resident_result =
      op_count && component->packet_count <= policy->packet_register_count &&
      !iree_any_bit_set(last->snapshot_flags,
                        LOOM_VECTOR_COMPONENT_SNAPSHOT_MULTIPLE_TERMINALS);
  // Keep the authored anchor if an intervening barrier requires snapshots.
  if (group_reads || loom_vector_packet_snapshots_fill_registers(
                         policy, component->packet_count,
                         retained_load_count + resident_result)) {
    const loom_op_t* first_load = loom_value_def_op(first_input);
    const loom_op_t* store = loom_use_user_op(*loom_value_single_use(result));
    bool can_move = false;
    IREE_RETURN_IF_ERROR(loom_vector_packet_read_can_cross(
        plan->context, first_load, store, &can_move));
    if (can_move) {
      if (group_reads || resident_result) {
        component->action = LOOM_VECTOR_COMPONENT_DEFER_TO_STORE;
      }
      component->packet_lane_count = 0;
      component->packet_count = 0;
    }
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
    // A closure entirely inside one component has only one decision,
    // including when its sole store should choose the read groups.
    if (component == root_component) {
      continue;
    }
    if (root_component->action != LOOM_VECTOR_COMPONENT_MATERIALIZE ||
        component->action != LOOM_VECTOR_COMPONENT_MATERIALIZE ||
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

IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD static iree_status_t
loom_vector_component_retain_transfer_query(
    const loom_vector_component_plan_t* plan, loom_op_t* op,
    const loom_target_contract_query_result_t** out_result) {
  loom_target_contract_query_result_t* result = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(plan->context->arena,
                                           sizeof(*result), (void**)&result));
  IREE_RETURN_IF_ERROR(
      loom_target_legalization_query_contract(plan->context, op, result));
  *out_result = result;
  return iree_ok_status();
}

static iree_status_t loom_vector_component_query_packetized_store_roots(
    loom_vector_component_plan_t* plan,
    const loom_vector_component_t* component,
    loom_vector_packet_load_partition_t* out_shared_partition,
    bool* out_supported) {
  *out_supported = true;
  loom_vector_component_record_t* last =
      &plan->records[component->last_member_index];
  const loom_target_vector_packet_policy_t* policy =
      plan->context->vector_packet_policy;
  // Budget the shared input and at least two results at this packet width.
  // If they compete, preserve the dense input and retire each pure result
  // at its first use. Only the computation moves, never the observation.
  const bool retain_native_input =
      iree_any_bit_set(last->snapshot_flags,
                       LOOM_VECTOR_COMPONENT_SNAPSHOT_MULTIPLE_TERMINALS) &&
      loom_vector_packet_snapshots_fill_registers(
          policy, component->packet_count, /*snapshot_count=*/3u);
  if (retain_native_input) {
    *out_shared_partition = LOOM_VECTOR_PACKET_LOAD_NATIVE;
  }
  const bool group_transfers =
      component->packet_count > LOOM_VECTOR_PACKET_TRANSFER_GROUP_LIMIT &&
      iree_any_bit_set(
          policy->flags,
          LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_GROUP_NATIVE_READS);
  uint32_t member_index = component->first_member_index;
  while (member_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    const loom_vector_component_record_t* record = &plan->records[member_index];
    const loom_value_id_t result = loom_op_const_results(record->op)[0];
    const loom_value_t* value =
        loom_module_value(plan->context->module, result);
    const bool shared = loom_vector_component_shares_snapshot(record);
    const bool group_result =
        value->use_count == 1 ? retain_native_input : shared && group_transfers;
    uint32_t store_count = 0;
    uint32_t native_count = 0;
    loom_vector_component_store_t first;
    first.op = NULL;
    const loom_use_t* use = NULL;
    loom_value_for_each_use(value, use) {
      loom_op_t* user_op = loom_use_user_op(*use);
      if (!loom_vector_store_isa(user_op) ||
          loom_vector_store_value(user_op) != result ||
          !loom_vector_component_result_requires_packet_retention(
              plan, member_index)) {
        continue;
      }
      loom_vector_packet_memory_support_t support;
      loom_vector_packet_memory_t memory;
      IREE_RETURN_IF_ERROR(loom_vector_packet_store_partition_support(
          plan->context, user_op, component->packet_lane_count,
          component->packet_count, shared, &memory, &support));
      if (support == LOOM_VECTOR_PACKET_MEMORY_UNSUPPORTED) {
        *out_supported = false;
        return iree_ok_status();
      }
      const bool native = support == LOOM_VECTOR_PACKET_MEMORY_NATIVE;
      ++store_count;
      native_count += native;
      if (group_result && user_op->parent_block == last->op->parent_block &&
          (!first.op || user_op->block_ordinal < first.op->block_ordinal)) {
        first = (loom_vector_component_store_t){
            .op = user_op,
            .member_index = member_index,
            .group_size = native && group_transfers
                              ? LOOM_VECTOR_PACKET_TRANSFER_GROUP_LIMIT
                              : 1u,
            .memory = memory,
        };
      }
    }
    const bool mixed = native_count && native_count < store_count;
    if (shared && mixed) {
      // Packed and split transfers keep both forms live. Group native
      // reads without moving the original observation.
      *out_shared_partition = LOOM_VECTOR_PACKET_LOAD_GROUPED;
    }
    // Mixed transfers and arithmetic consumers can keep a second full
    // representation live. Equal transfers already reuse the same packets.
    if (first.op &&
        (value->use_count == 1 || mixed || value->use_count > store_count) &&
        (!last->grouped_store ||
         first.op->block_ordinal < last->grouped_store->op->block_ordinal)) {
      if (!last->grouped_store) {
        IREE_RETURN_IF_ERROR(iree_arena_allocate(
            plan->context->arena, sizeof(first), (void**)&last->grouped_store));
      }
      *last->grouped_store = first;
    }
    member_index = record->next_member_index;
  }
  if (last->grouped_store) {
    const uint32_t member = last->grouped_store->member_index;
    if (loom_vector_component_producer_closure_demanded(plan, member)) {
      const uint32_t root = plan->producer_closures[member].parent_index;
      plan->producer_closures[root].group_stores = true;
    }
    if (plan->callbacks.rewritten_fn) {
      IREE_RETURN_IF_ERROR(loom_vector_component_retain_transfer_query(
          plan, last->grouped_store->op,
          &last->grouped_store->authored_query_result));
    }
  }
  return iree_ok_status();
}

// Preserves the complete selected component and its shaped load roots through
// eager legalization. The view linearizer then exposes proven row-contiguous
// packets before complete target legalization revisits the component.
static iree_status_t loom_vector_component_defer_shaped_load_component(
    loom_vector_component_plan_t* plan,
    const loom_vector_component_t* component, bool* out_deferred) {
  *out_deferred = false;
  if (plan->context->mode != LOOM_TARGET_LEGALIZATION_MODE_EAGER) {
    return iree_ok_status();
  }
  loom_vector_component_deferrals_t* deferrals = plan->callbacks.deferrals;

  uint32_t member_index = component->first_member_index;
  while (member_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    const loom_vector_component_record_t* record = &plan->records[member_index];
    const loom_value_id_t* operands = loom_op_const_operands(record->op);
    for (uint16_t i = 0; i < record->op->operand_count; ++i) {
      const loom_op_t* load_op =
          loom_vector_component_operand_load(plan, operands[i]);
      if (load_op && loom_type_rank(loom_module_value_type(
                         plan->context->module, operands[i])) > 1) {
        *out_deferred = true;
        IREE_RETURN_IF_ERROR(loom_target_defer_value(
            deferrals->arena, operands[i], &deferrals->producers));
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
    IREE_RETURN_IF_ERROR(loom_target_defer_value(
        deferrals->arena, loom_op_const_results(record->op)[0],
        &deferrals->producers));
    member_index = record->next_member_index;
  }
  return iree_ok_status();
}

static iree_status_t loom_vector_component_prepare_packetized_load_roots(
    loom_vector_component_plan_t* plan, loom_vector_component_t* component,
    loom_vector_packet_load_partition_t shared_partition, bool* out_ready) {
  *out_ready = true;
  loom_vector_packet_load_plan_t** next_plan = &component->load_plans;
  // An irregular partition has no single stride into its packets. Before
  // committing the consumer to straight-line code, budget each retained
  // input alongside the computation. Larger graphs can still form a loop
  // at the store or materialize required snapshots in final legalization.
  uint32_t remaining_load_count = UINT32_MAX;
  if (plan->context->mode == LOOM_TARGET_LEGALIZATION_MODE_EAGER &&
      (uint64_t)(component->packet_count - 1u) * component->packet_lane_count >=
          component->lane_count) {
    const uint32_t operation_limit = loom_vector_component_expansion_op_limit(
        plan->context->vector_packet_policy);
    const uint32_t budget = operation_limit / component->packet_count;
    const uint32_t root =
        plan->records[component->last_member_index].parent_index;
    const uint32_t cost = plan->records[root].union_op_count;
    remaining_load_count = budget > cost ? budget - cost : 0u;
  }
  uint32_t member_index = component->first_member_index;
  while (member_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    const loom_vector_component_record_t* record = &plan->records[member_index];
    const loom_value_id_t* operands = loom_op_const_operands(record->op);
    for (uint16_t i = 0; i < record->op->operand_count; ++i) {
      const loom_value_id_t operand = operands[i];
      loom_op_t* operand_op = loom_vector_component_operand_load(plan, operand);
      if (!operand_op) {
        continue;
      }
      const loom_value_ordinal_t operand_ordinal =
          loom_local_value_domain_ordinal(plan->context->value_domain, operand);
      if (operand_ordinal >= plan->context->value_domain->definition_count) {
        // A captured load belongs to its enclosing region's plan.
        continue;
      }
      if (plan->retained_loads != NULL &&
          plan->retained_loads[operand_ordinal].planned) {
        continue;
      }
      const bool retained_load =
          plan->retained_loads != NULL &&
          plan->retained_loads[operand_ordinal].first_consumer_record_index !=
              0;
      loom_vector_packet_load_partition_t partition =
          LOOM_VECTOR_PACKET_LOAD_MEMORY;
      uint32_t maximum_lane_count = 0;
      if (retained_load) {
        if (remaining_load_count == 0) {
          *out_ready = false;
          return iree_ok_status();
        }
        --remaining_load_count;
        // Independent stores slice native memory packets. A common
        // partition can use the arithmetic width for its input as well.
        partition = shared_partition;
        if (partition != LOOM_VECTOR_PACKET_LOAD_NATIVE) {
          maximum_lane_count = component->packet_lane_count;
          if (!loom_vector_component_shares_snapshot(record)) {
            partition = LOOM_VECTOR_PACKET_LOAD_COMPONENT;
          }
        }
      }
      if (!maximum_lane_count &&
          loom_target_legalization_has_source_vector_carrier(
              plan->context,
              loom_module_value_type(plan->context->module, operand),
              operand)) {
        continue;
      }
      loom_vector_packet_load_selection_t selection;
      IREE_RETURN_IF_ERROR(loom_vector_packet_load_plan_select(
          plan->context, operand_op, plan->context->vector_packet_policy,
          maximum_lane_count, partition, &selection));
      loom_vector_packet_load_plan_t* load_plan = selection.plan;
      if (load_plan == NULL) {
        *out_ready = false;
        return iree_ok_status();
      }
      if (plan->callbacks.rewritten_fn != NULL) {
        IREE_RETURN_IF_ERROR(loom_vector_component_retain_transfer_query(
            plan, load_plan->source_op, &load_plan->authored_query_result));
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
  if (component->packet_count == 1) {
    // A rank change consumes the original SSA values at their full width.
    component->action = LOOM_VECTOR_COMPONENT_MATERIALIZE;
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
  loom_vector_packet_load_partition_t shared_partition =
      LOOM_VECTOR_PACKET_LOAD_REGULAR;
  if (owns_memory_roots) {
    bool stores_supported = false;
    IREE_RETURN_IF_ERROR(loom_vector_component_query_packetized_store_roots(
        plan, component, &shared_partition, &stores_supported));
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
        plan, component, shared_partition, &load_roots_ready));
    if (!load_roots_ready) {
      return iree_ok_status();
    }
  }
  component->action = LOOM_VECTOR_COMPONENT_MATERIALIZE;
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
  context->deferred_packet_stores = NULL;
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
    if (op && loom_vector_component_describe(context->module, op, NULL)) {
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
      .first_computation_terminal = LOOM_VECTOR_COMPONENT_INDEX_INVALID,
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
  if (plan->component_count == 0) {
    return iree_ok_status();
  }
  if (iree_any_bit_set(
          policy->flags,
          LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_OVERLAPPING_WINDOWS)) {
    IREE_RETURN_IF_ERROR(loom_vector_component_pack_overlapping_windows(
        plan, loom_vector_component_expansion_op_limit(policy),
        out_rewritten_op_count));
    if (*out_rewritten_op_count) {
      return iree_ok_status();
    }
  }
  IREE_RETURN_IF_ERROR(
      loom_vector_component_prepare_terminals(plan, out_rewritten_op_count));
  if (*out_rewritten_op_count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_vector_component_classify_candidates(
      plan, LOOM_VECTOR_COMPONENT_CANDIDATE_SCOPE_REJECTED_ROOTS));
  if (plan->first_computation_terminal != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    IREE_RETURN_IF_ERROR(
        loom_vector_component_rewrite_terminals(plan, out_rewritten_op_count));
    if (*out_rewritten_op_count) {
      // The next worklist plans the new packets against fresh source facts.
      return iree_ok_status();
    }
  }
  IREE_RETURN_IF_ERROR(loom_vector_component_mark_producer_closures(plan));
  loom_vector_component_propagate_producer_closures(plan);
  IREE_RETURN_IF_ERROR(
      loom_vector_component_expand_retained_packet_closures(plan));
  IREE_RETURN_IF_ERROR(loom_vector_component_classify_candidates(
      plan, LOOM_VECTOR_COMPONENT_CANDIDATE_SCOPE_LEGAL_PRODUCERS));
  loom_vector_component_select_independent_candidates(plan);
  IREE_RETURN_IF_ERROR(loom_vector_component_constrain_producer_closures(plan));
  loom_vector_component_form(plan);
  IREE_RETURN_IF_ERROR(loom_vector_component_compact(plan));

  for (uint32_t i = 0; i < plan->component_count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_vector_component_select(plan, &plan->components[i]));
  }
  // Source-query analyses are valid only before mutation of the represented
  // function. Retain all memory decisions across the complete component batch.
  for (uint32_t remaining = plan->component_count; remaining > 0; --remaining) {
    IREE_RETURN_IF_ERROR(loom_vector_component_prepare_memory_roots(
        plan, &plan->components[remaining - 1u]));
  }
  loom_vector_component_reconcile_producer_closure_selections(plan);
  return loom_vector_component_rewrite(plan, out_rewritten_op_count);
}
