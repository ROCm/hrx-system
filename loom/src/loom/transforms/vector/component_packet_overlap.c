// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string.h>

#include "iree/base/internal/math.h"
#include "loom/transforms/vector/component_packet_rewrite.h"
#include "loom/transforms/vector/packet_materialization.h"

// For H < N < 2H the windows [0,H) and [N-H,N) cover exactly N lanes.
// Concatenating them duplicates the middle lanes. Pure pointwise operations
// preserve equality of both copies, so each result can be stored with the
// same two windows. Memory operations stay at their authored positions.
typedef struct loom_vector_overlap_member_t {
  // Next operation in the component, in discovery order.
  struct loom_vector_overlap_member_t* next;
  // Original operation, retained until all native decisions are complete.
  loom_op_t* op;
  // Prior contract from an unblocked component record, or a report-only query.
  const loom_target_contract_query_result_t* authored;
  union {
    // Earliest terminal consuming this operation in the authored block.
    struct loom_vector_overlap_member_t* terminal;
    // For a fixed terminal, first operation placed immediately before it.
    loom_op_t* cursor;
  };
  // One-based record that owns this exploration.
  uint32_t owner;
  // Authored width, or zero for a declined component.
  uint16_t lanes;
  // Transfer width, or zero to keep the original shape after placement.
  uint16_t half;
} loom_vector_overlap_member_t;

typedef struct loom_vector_overlap_transfer_t {
  // Common prefix of the selected operation and the two window origins.
  loom_vector_overlap_member_t member;
  // Borrowed coordinates and cache policy for both accesses.
  loom_vector_packet_memory_t memory;
} loom_vector_overlap_transfer_t;

typedef struct loom_vector_overlap_queue_t {
  // Component members in discovery order.
  loom_vector_overlap_member_t* first;
  // Append position in the current component.
  loom_vector_overlap_member_t** tail;
  // Indexed by local ordinal of each operation's first result.
  loom_vector_overlap_member_t** members;
  // Component being explored. Zero rejects the current component.
  uint32_t owner;
} loom_vector_overlap_queue_t;

static uint32_t loom_vector_overlap_ordinal(
    const loom_target_legalization_context_t* context, const loom_op_t* op) {
  return loom_local_value_domain_ordinal(context->value_domain,
                                         loom_op_const_results(op)[0]);
}

static void loom_vector_overlap_assign_terminal(
    loom_vector_overlap_member_t* member,
    loom_vector_overlap_member_t* terminal) {
  if (!member->terminal ||
      terminal->op->block_ordinal < member->terminal->op->block_ordinal) {
    member->terminal = terminal;
  }
}

// Each store has a single vector operand. Other operations can be reached
// through any result or operand. An edge into an earlier exploration can
// only reach a rejected component: a successful one claimed all its edges.
static iree_status_t loom_vector_overlap_visit(
    const loom_vector_component_plan_t* plan,
    loom_vector_overlap_queue_t* queue, loom_op_t* op) {
  loom_target_legalization_context_t* context = plan->context;
  if (op->region_count || op->successor_count ||
      (queue->first && op->parent_block != queue->first->op->parent_block)) {
    queue->owner = 0;
    return iree_ok_status();
  }
  const loom_target_contract_query_result_t* authored = NULL;
  loom_vector_overlap_member_t** slot = NULL;
  if (op->result_count) {
    const uint32_t ordinal = loom_vector_overlap_ordinal(context, op);
    slot = &queue->members[ordinal];
    if (*slot) {
      if ((*slot)->owner != queue->owner) {
        queue->owner = 0;
      }
      return iree_ok_status();
    }
    const uint32_t index = plan->value_record_indices[ordinal];
    if (index) {
      const loom_vector_component_record_t* record = &plan->records[index - 1u];
      if (record->blocked) {
        queue->owner = 0;
        return iree_ok_status();
      }
      authored = &record->authored_query_result;
    }
  } else if (!loom_vector_store_isa(op)) {
    queue->owner = 0;
    return iree_ok_status();
  }
  loom_vector_overlap_member_t* member = NULL;
  const iree_host_size_t size =
      loom_vector_load_isa(op) || loom_vector_store_isa(op)
          ? sizeof(loom_vector_overlap_transfer_t)
          : sizeof(*member);
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(context->arena, size, (void**)&member));
  *member = (loom_vector_overlap_member_t){
      .op = op, .authored = authored, .owner = queue->owner};
  if (slot) {
    *slot = member;
  }
  *queue->tail = member;
  queue->tail = &member->next;
  return iree_ok_status();
}

// Both half-width accesses must be ordinary transfers of independent
// contiguous elements. Masked and volatile accesses cannot duplicate lanes.
static bool loom_vector_overlap_select_transfer(
    loom_target_legalization_context_t* context, uint32_t lanes,
    loom_vector_overlap_transfer_t* transfer) {
  const loom_op_t* op = transfer->member.op;
  loom_vector_memory_footprint_t footprint;
  int64_t stride = 0;
  return !loom_traits_have_observable_effects(
             loom_op_effective_traits(context->module, op)) &&
         loom_vector_memory_footprint_describe(
             loom_vector_packet_fact_context(context), context->module, op,
             &footprint) &&
         footprint.vector_access.static_element_byte_count > 0 &&
         loom_vector_memory_access_static_axis_stride(
             &footprint.vector_access,
             footprint.vector_access.first_vector_axis, &stride) &&
         stride == 1 &&
         loom_vector_packet_memory_select(context->module, op, &footprint,
                                          lanes, &transfer->memory);
}

// Ordinary component records describe decomposable one-result operations.
// A common physical lane map must also cover splats, comparisons, and all
// outputs of multi-result arithmetic. Follow both directions of SSA edges
// once, reusing each indexed contract and rejecting any escape.
static IREE_ATTRIBUTE_COLD iree_status_t loom_vector_overlap_select(
    const loom_vector_component_plan_t* plan, uint32_t lanes, uint32_t pieces,
    uint32_t expansion_limit, loom_vector_overlap_queue_t* queue) {
  loom_target_legalization_context_t* context = plan->context;
  const loom_module_t* module = context->module;
  const uint32_t width = iree_math_round_up_to_pow2_u32(lanes);
  const uint32_t half = width / 2;
  uint32_t result_count = 0;
  loom_scalar_type_set_t carriers = 0;
  for (loom_vector_overlap_member_t* member = queue->first;
       member && queue->owner; member = member->next) {
    loom_op_t* op = member->op;
    if (loom_vector_store_isa(op)) {
      // The only vector operand is the result that led us to the store.
      const loom_op_t* producer = loom_value_def_op(
          loom_module_value(module, loom_vector_store_value(op)));
      loom_vector_overlap_assign_terminal(
          queue->members[loom_vector_overlap_ordinal(context, producer)],
          member);
      member->cursor = op;
      continue;
    }
    if (!loom_vector_load_isa(op) && !loom_vector_component_is_uniform(op) &&
        !loom_vector_bitcast_isa(op)) {
      if (!iree_all_bits_set(loom_op_effective_traits(module, op),
                             LOOM_TRAIT_PURE | LOOM_TRAIT_ELEMENTWISE)) {
        queue->owner = 0;
        break;
      }
      result_count += op->result_count;
    }
    for (uint16_t i = 0; i < op->result_count && queue->owner; ++i) {
      const loom_value_id_t result = loom_op_const_results(op)[i];
      const loom_type_t type = loom_module_value_type(module, result);
      const loom_value_t* value = loom_module_value(module, result);
      if (!loom_type_is_vector(type) || type.encoding_id ||
          loom_type_rank(type) != 1 ||
          loom_type_dim(type, 0) != loom_dim_pack_static(lanes) ||
          (!member->authored &&
           (loom_value_has_attribute_uses(value) ||
            loom_module_value_has_type_uses(module, result)))) {
        queue->owner = 0;
        break;
      }
      // Unencoded vectors with one physical width share the same carrier
      // decision for each element type, including predicate results.
      const loom_scalar_type_t element = loom_type_element_type(type);
      if (!loom_scalar_type_set_contains(carriers, element)) {
        if (!loom_target_legalization_has_source_vector_carrier(
                context, loom_vector_component_packet_type(type, width),
                LOOM_VALUE_ID_INVALID)) {
          queue->owner = 0;
          break;
        }
        carriers |= (loom_scalar_type_set_t)(1u << element);
      }
      const loom_use_t* use = NULL;
      loom_value_for_each_use(value, use) {
        loom_op_t* user = loom_use_user_op(*use);
        IREE_RETURN_IF_ERROR(loom_vector_overlap_visit(plan, queue, user));
        if (!queue->owner) {
          break;
        }
      }
    }
    for (uint16_t i = 0; i < op->operand_count && queue->owner; ++i) {
      const loom_value_id_t operand = loom_op_const_operands(op)[i];
      if (!loom_type_is_vector(loom_module_value_type(module, operand))) {
        continue;
      }
      const loom_value_t* value = loom_module_value(module, operand);
      if (loom_value_is_block_arg(value)) {
        queue->owner = 0;
        break;
      }
      IREE_RETURN_IF_ERROR(
          loom_vector_overlap_visit(plan, queue, loom_value_def_op(value)));
    }
  }
  // Each exact piece gets its own copy of every arithmetic result. When
  // that expansion exceeds the static budget, shorten live ranges by
  // placing operations at their first consuming store. Joining and splitting
  // overlapping windows adds latency on store-to-load dependencies. Only
  // widen if the copies it eliminates also exceed the budget.
  if (!queue->owner || (uint64_t)result_count * pieces <= expansion_limit) {
    queue->owner = 0;
    return iree_ok_status();
  }
  const bool widen = (uint64_t)result_count * (pieces - 1u) > expansion_limit;
  for (loom_vector_overlap_member_t* member = queue->first; member && widen;
       member = member->next) {
    loom_op_t* op = member->op;
    const bool transfer = loom_vector_load_isa(op) || loom_vector_store_isa(op);
    if (transfer &&
        !loom_vector_overlap_select_transfer(
            context, lanes, (loom_vector_overlap_transfer_t*)member)) {
      queue->owner = 0;
      break;
    }
    // Carry and borrow expand into the corresponding vector arithmetic and
    // lane comparisons regardless of shape. Other ops need a packed rule.
    if (!loom_vector_addcarryui_isa(op) && !loom_vector_subborrowui_isa(op)) {
      const loom_target_contract_vector_lane_projection_t projection = {
          .source_lane_count = lanes,
          .projected_lane_count = transfer ? half : width,
      };
      loom_target_contract_query_result_t query;
      IREE_RETURN_IF_ERROR(
          loom_target_legalization_query_contract_with_vector_lane_projection(
              context, op, projection, &query));
      if (query.outcome != LOOM_TARGET_CONTRACT_QUERY_LEGAL) {
        queue->owner = 0;
        break;
      }
    }
  }
  if (queue->owner) {
    for (loom_vector_overlap_member_t* member = queue->first; member;
         member = member->next) {
      member->lanes = (uint16_t)lanes;
      member->half = widen ? (uint16_t)half : 0;
      // Operations absent from the arithmetic index still need their
      // original contract in a report. Capture it before changing types.
      if (widen && plan->callbacks.rewritten_fn && !member->authored) {
        loom_target_contract_query_result_t* query = NULL;
        IREE_RETURN_IF_ERROR(iree_arena_allocate(context->arena, sizeof(*query),
                                                 (void**)&query));
        IREE_RETURN_IF_ERROR(loom_target_legalization_query_contract(
            context, member->op, query));
        member->authored = query;
      }
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_vector_overlap_transfer(
    loom_target_legalization_context_t* context,
    const loom_vector_overlap_transfer_t* transfer) {
  loom_op_t* op = transfer->member.op;
  const bool load = loom_vector_load_isa(op);
  const uint32_t half = transfer->member.half;
  const loom_type_t type = loom_module_value_type(
      context->module,
      load ? loom_vector_load_result(op) : loom_vector_store_value(op));
  const loom_type_t half_type = loom_vector_component_packet_type(type, half);
  const loom_memory_access_flags_t flags =
      load ? loom_vector_load_memory_flags(op)
           : loom_vector_store_memory_flags(op);
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  loom_value_id_t halves[2];
  loom_vector_packet_memory_t memory = transfer->memory;
  for (uint32_t i = 0; i < 2; ++i) {
    if (i != 0) {
      IREE_RETURN_IF_ERROR(loom_vector_packet_advance_address(
          builder, op->location, transfer->member.lanes - half,
          LOOM_VALUE_ID_INVALID, &memory.address));
    }
    if (load) {
      IREE_RETURN_IF_ERROR(loom_vector_packet_read(
          builder, &memory, flags, half_type, op->location, &halves[i]));
    } else {
      const int64_t offset = i * half;
      loom_op_t* slice = NULL;
      IREE_RETURN_IF_ERROR(
          loom_vector_slice_build(builder, loom_vector_store_value(op), NULL, 0,
                                  &offset, 1, half_type, op->location, &slice));
      IREE_RETURN_IF_ERROR(loom_vector_packet_write(
          builder, &memory, flags, loom_vector_slice_result(slice),
          op->location));
    }
  }
  if (!load) {
    return loom_rewriter_erase(rewriter, op);
  }
  loom_op_t* joined = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_concat_build(builder, /*axis=*/0, halves, 2,
                                                type, op->location, &joined));
  loom_value_id_t replacement = loom_vector_concat_result(joined);
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement,
                                                  1);
}

static IREE_ATTRIBUTE_COLD iree_status_t loom_vector_overlap_apply(
    const loom_vector_component_plan_t* plan,
    loom_vector_overlap_member_t* const* members,
    loom_vector_overlap_member_t* selected, uint32_t* out_rewritten_op_count) {
  loom_target_legalization_context_t* context = plan->context;
  const uint32_t count = context->value_domain->definition_count;
  // Sink each pure operation to its earliest terminal. Walk definitions in
  // reverse dominance and prepend to the chosen terminal's chain. Keeping
  // authored order within each chain makes placement idempotent even when
  // the component retains its exact shape.
  loom_rewriter_t* rewriter = context->rewriter;
  for (uint32_t remaining = count; remaining > 0; --remaining) {
    loom_vector_overlap_member_t* member = members[remaining - 1];
    if (!member || !member->lanes) {
      continue;
    }
    loom_op_t* op = member->op;
    if (!loom_vector_load_isa(op)) {
      loom_vector_overlap_member_t* terminal = member->terminal;
      if (!terminal) {
        // An unused result and its operands must still obey dominance.
        terminal = member;
      } else if (op->next_op != terminal->cursor) {
        IREE_RETURN_IF_ERROR(
            loom_rewriter_move_before(rewriter, op, terminal->cursor));
        if (!member->half) {
          ++*out_rewritten_op_count;
        }
      }
      terminal->cursor = op;
      for (uint16_t i = 0; i < op->operand_count; ++i) {
        const loom_value_id_t operand = loom_op_const_operands(op)[i];
        if (loom_type_is_vector(
                loom_module_value_type(context->module, operand))) {
          const loom_op_t* producer =
              loom_value_def_op(loom_module_value(context->module, operand));
          loom_vector_overlap_assign_terminal(
              members[loom_vector_overlap_ordinal(context, producer)],
              terminal);
        }
      }
    }
    if (!member->half) {
      continue;
    }
    for (uint16_t i = 0; i < op->result_count; ++i) {
      const loom_value_id_t result = loom_op_const_results(op)[i];
      const loom_type_t type = loom_module_value_type(context->module, result);
      IREE_RETURN_IF_ERROR(loom_rewriter_set_value_type(
          rewriter, result,
          loom_vector_component_packet_type(type, 2u * member->half)));
    }
  }
  for (loom_vector_overlap_member_t* member = selected; member;
       member = member->next) {
    if (!member->half) {
      continue;
    }
    const uint64_t created = rewriter->created_op_count;
    const bool transfer =
        loom_vector_load_isa(member->op) || loom_vector_store_isa(member->op);
    if (transfer) {
      if (rewriter->operation_creation.callback.fn) {
        loom_rewriter_set_operation_creation_source(rewriter, member->op);
      }
      iree_status_t status = loom_vector_overlap_transfer(
          context, (const loom_vector_overlap_transfer_t*)member);
      if (rewriter->operation_creation.callback.fn) {
        loom_rewriter_set_operation_creation_source(rewriter, NULL);
      }
      IREE_RETURN_IF_ERROR(status);
    }
    if (plan->callbacks.rewritten_fn) {
      IREE_RETURN_IF_ERROR(plan->callbacks.rewritten_fn(
          plan->callbacks.user_data, member->op, member->authored,
          rewriter->created_op_count - created, transfer ? 1 : 0));
    }
    ++*out_rewritten_op_count;
  }
  return iree_ok_status();
}

iree_status_t loom_vector_component_pack_overlapping_windows(
    const loom_vector_component_plan_t* plan, uint32_t expansion_limit,
    uint32_t* out_rewritten_op_count) {
  loom_target_legalization_context_t* context = plan->context;
  const uint32_t maximum_lanes =
      context->vector_packet_policy->native_lane_counts[0];
  const uint32_t count = context->value_domain->definition_count;
  loom_vector_overlap_member_t* selected = NULL;
  loom_vector_overlap_member_t** members = NULL;
  for (uint32_t i = 0; i < plan->record_count; ++i) {
    const loom_vector_component_record_t* seed = &plan->records[i];
    if (!seed->demanded || seed->blocked || seed->lane_count >= maximum_lanes) {
      continue;
    }
    // Each set bit needs one exact power-of-two piece. The definition
    // count bounds the number of arithmetic results before discovery.
    const uint32_t pieces = iree_math_count_ones_u32(seed->lane_count);
    if (pieces <= 2 || (uint64_t)count * pieces <= expansion_limit) {
      continue;
    }
    if (!members) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          context->arena, count, sizeof(*members), (void**)&members));
      memset(members, 0, (iree_host_size_t)count * sizeof(*members));
    }
    if (members[loom_vector_overlap_ordinal(context, seed->op)]) {
      continue;
    }
    loom_vector_overlap_queue_t queue = {.members = members, .owner = i + 1};
    queue.tail = &queue.first;
    IREE_RETURN_IF_ERROR(loom_vector_overlap_visit(plan, &queue, seed->op));
    IREE_RETURN_IF_ERROR(loom_vector_overlap_select(
        plan, seed->lane_count, pieces, expansion_limit, &queue));
    if (queue.owner) {
      *queue.tail = selected;
      selected = queue.first;
    }
  }
  if (!selected) {
    return iree_ok_status();
  }
  return loom_vector_overlap_apply(plan, members, selected,
                                   out_rewritten_op_count);
}
