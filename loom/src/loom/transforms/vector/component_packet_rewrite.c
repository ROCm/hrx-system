// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/component_packet_rewrite.h"

#include <string.h>

#include "loom/ir/module.h"
#include "loom/ops/vector/ops.h"
#include "loom/rewrite/rewriter.h"
#include "loom/transforms/vector/packet_materialization.h"
#include "loom/transforms/vector/packet_window.h"

// The original component means no external user yet, and INVALID rules out
// moving it. Mark every result that would escape at the original anchor.
// Multiple users in the same destination can still share a single packet.
static uint32_t loom_vector_component_classify_uses(
    const loom_vector_component_plan_t* plan,
    loom_vector_component_record_t* record, uint32_t destination) {
  const loom_value_t* result = loom_module_value(
      plan->context->module, loom_op_const_results(record->op)[0]);
  const loom_use_t* use = NULL;
  loom_value_for_each_use(result, use) {
    const loom_op_t* user = loom_use_user_op(*use);
    const uint32_t user_index = user->result_count == 1
                                    ? loom_vector_component_record_for_value(
                                          plan, loom_op_const_results(user)[0])
                                    : LOOM_VECTOR_COMPONENT_INDEX_INVALID;
    const uint32_t consumer = user_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID
                                  ? LOOM_VECTOR_COMPONENT_INDEX_INVALID
                                  : plan->records[user_index].component_index;
    if (consumer == record->component_index) {
      continue;
    }
    record->escapes = true;
    if (consumer == LOOM_VECTOR_COMPONENT_INDEX_INVALID ||
        (destination != record->component_index && destination != consumer)) {
      return LOOM_VECTOR_COMPONENT_INDEX_INVALID;
    }
    destination = consumer;
  }
  return destination;
}

// Admission bounds each component's static expansion independently. Once
// widths and memory plans are fixed, a producer used only inside one later
// computation can emit with it, one packet at a time. Walking anchors from
// consumers to producers makes every external use name its final destination.
static uint64_t loom_vector_component_place_packets(
    loom_vector_component_plan_t* plan) {
  const uint32_t join_limit =
      plan->context->vector_packet_policy->maximum_joined_packet_op_count;
  // One uint16_t operand count per uint32_t record fits in uint64_t.
  uint64_t retained_operand_count = 0;
  for (uint32_t i = 0; i < plan->component_count; ++i) {
    loom_vector_component_t* component = &plan->components[i];
    if (component->action != LOOM_VECTOR_COMPONENT_MATERIALIZE) {
      continue;
    }
    uint32_t destination = component->member_count < join_limit
                               ? i
                               : LOOM_VECTOR_COMPONENT_INDEX_INVALID;
    for (uint32_t member = component->first_member_index;
         member != LOOM_VECTOR_COMPONENT_INDEX_INVALID;
         member = plan->records[member].next_member_index) {
      loom_vector_component_record_t* record = &plan->records[member];
      destination =
          loom_vector_component_classify_uses(plan, record, destination);
      if (loom_vector_component_producer_closure_demanded(plan, member)) {
        retained_operand_count += record->op->operand_count;
      }
    }
    if (destination >= i) {
      continue;
    }
    loom_vector_component_t* consumer = &plan->components[destination];
    if (consumer->action != LOOM_VECTOR_COMPONENT_MATERIALIZE ||
        consumer->lane_count != component->lane_count ||
        consumer->packet_lane_count != component->packet_lane_count ||
        consumer->member_count + component->member_count > join_limit ||
        plan->records[consumer->last_member_index].op->parent_block !=
            plan->records[component->last_member_index].op->parent_block) {
      continue;
    }

    // The producer's operands dominate the later anchor and all of its uses
    // are now internal. Prepend only its arithmetic. Loads keep their own
    // plans and execute at the original source locations.
    for (uint32_t member = component->first_member_index;
         member != LOOM_VECTOR_COMPONENT_INDEX_INVALID;
         member = plan->records[member].next_member_index) {
      plan->records[member].component_index = destination;
      plan->records[member].escapes = false;
    }
    plan->records[component->last_member_index].next_member_index =
        consumer->first_member_index;
    plan->records[consumer->first_member_index].previous_member_index =
        component->last_member_index;
    consumer->first_member_index = component->first_member_index;
    consumer->member_count += component->member_count;
    component->member_count = 0;
  }
  return retained_operand_count;
}

// Captures the original producer edges of selected provenance closures before
// rewriting begins. Reconciliation has compressed each selected record to
// its final root, so only edges crossing components within that root need a
// retained packet. Ordinary components allocate no edge storage.
static iree_status_t loom_vector_component_capture_retained_producers(
    loom_vector_component_plan_t* plan, uint64_t retained_operand_count) {
  if (IREE_UNLIKELY(retained_operand_count > UINT32_MAX)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "retained producer table exceeds uint32_t");
  }
  if (retained_operand_count == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      plan->context->arena, (iree_host_size_t)retained_operand_count,
      sizeof(*plan->retained_producer_record_indices),
      (void**)&plan->retained_producer_record_indices));

  uint32_t retained_operand_offset = 0;
  for (uint32_t record_index = 0; record_index < plan->record_count;
       ++record_index) {
    loom_vector_component_record_t* record = &plan->records[record_index];
    if (!loom_vector_component_producer_closure_demanded(plan, record_index) ||
        plan->components[record->component_index].action !=
            LOOM_VECTOR_COMPONENT_MATERIALIZE) {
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

// Returns a packet retained by an earlier producer component in the same
// packet-local provenance closure. Planning has already synchronized the
// selected widths and materialization follows dominance order.
static bool loom_vector_component_retained_producer_packet(
    const loom_vector_component_plan_t* plan, uint32_t consumer_index,
    uint16_t operand_index, uint32_t packet_index,
    loom_value_id_t* out_packet) {
  if (!loom_vector_component_producer_closure_demanded(plan, consumer_index)) {
    return false;
  }
  const loom_vector_component_producer_closure_t* consumer_closure =
      &plan->producer_closures[consumer_index];
  const uint32_t producer_index =
      plan->retained_producer_record_indices
          [consumer_closure->retained_producer_offset + operand_index];
  if (producer_index == LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    return false;
  }
  const loom_vector_component_producer_closure_t* producer_closure =
      &plan->producer_closures[producer_index];
  IREE_ASSERT_LT(packet_index,
                 plan->components[plan->records[producer_index].component_index]
                     .packet_count);
  *out_packet = producer_closure->retained_packets[packet_index];
  IREE_ASSERT_NE(*out_packet, LOOM_VALUE_ID_INVALID);
  return true;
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
    // Each smaller suffix width gets its own result type.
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
  // Consume whole packets by their producer's logical lane index. A
  // component cut can group several smaller packets into one native input.
  const loom_value_fact_vector_partition_t partition =
      loom_value_fact_vector_partition_for_slice(
          loom_value_fact_table_query_vector_partition(
              plan->context->fact_table, external->linear_source),
          lane_offset, lane_count);
  const uint32_t width = partition.snapshot_lane_count;
  if (width && lane_offset % width == 0 &&
      (lane_count % width == 0 ||
       lane_offset + lane_count == partition.lane_count)) {
    if (lane_count <= width) {
      external->packet =
          partition.snapshot_components[lane_offset / width].value;
    } else {
      IREE_RETURN_IF_ERROR(loom_vector_packet_materialize_partition_slice(
          plan->context, partition, lane_offset, packet_type,
          LOOM_VECTOR_PACKET_STATIC_OP_LIMIT, location, &external->packet));
    }
    if (external->packet != LOOM_VALUE_ID_INVALID) {
      *out_packet = external->packet;
      return iree_ok_status();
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

static iree_status_t loom_vector_component_materialize(
    loom_vector_component_plan_t* plan, loom_vector_component_t* component,
    uint32_t* out_rewritten_op_count) {
  if (component->action == LOOM_VECTOR_COMPONENT_DEFER_TO_STORE) {
    // Publish only after reconciling consumers that need a common partition.
    const loom_value_id_t value =
        plan->records[component->last_member_index].store_value;
    return loom_target_defer_value(plan->context->arena, value,
                                   &plan->context->deferred_packet_stores);
  }
  IREE_RETURN_IF_ERROR(loom_vector_component_emit_load_roots(
      plan, component, out_rewritten_op_count));
  if (component->action != LOOM_VECTOR_COMPONENT_MATERIALIZE ||
      component->member_count == 0) {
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
    // Only the original consumer can have escaping results. Its selected
    // member and packet counts still bound this array to the expansion limit.
    const iree_host_size_t escape_packet_count =
        escape_count * component->packet_count;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        plan->context->arena, escape_packet_count, sizeof(*escape_packets),
        (void**)&escape_packets));
  }
  loom_rewriter_t* rewriter = plan->context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  const bool observe_operation_creation =
      rewriter->operation_creation.callback.fn != NULL;
  loom_builder_set_before(builder,
                          plan->records[component->last_member_index].op);
  const loom_value_id_t value_checkpoint =
      loom_rewriter_value_checkpoint(rewriter);

  uint32_t lane_offset = 0;
  for (uint32_t packet_index = 0; packet_index < component->packet_count;
       ++packet_index) {
    const uint32_t packet_lane_count = loom_vector_component_packet_width(
        plan->context->vector_packet_policy,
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
        if (!loom_type_is_vector(operand_type)) {
          packet_operands[i] = source_operand;
          continue;
        }
        const uint32_t producer =
            loom_vector_component_record_for_value(plan, source_operand);
        if (producer != LOOM_VECTOR_COMPONENT_INDEX_INVALID &&
            plan->records[producer].component_index ==
                record->component_index) {
          packet_operands[i] = plan->records[producer].packet;
        } else if (!loom_vector_component_retained_producer_packet(
                       plan, member_index, i, packet_index,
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
    lane_offset += packet_lane_count;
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
      loom_value_id_t* packets =
          &escape_packets[escape_index * component->packet_count];
      if (loom_vector_component_producer_closure_demanded(plan, member_index)) {
        plan->producer_closures[member_index].retained_packets = packets;
      }
      IREE_RETURN_IF_ERROR(loom_vector_concat_build(
          builder, /*axis=*/0, packets, component->packet_count,
          linear_result_type, record->op->location, &concat_op));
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

iree_status_t loom_vector_component_rewrite(loom_vector_component_plan_t* plan,
                                            uint32_t* out_rewritten_op_count) {
  const uint64_t retained_operand_count =
      loom_vector_component_place_packets(plan);
  IREE_RETURN_IF_ERROR(loom_vector_component_capture_retained_producers(
      plan, retained_operand_count));
  for (uint32_t remaining = plan->component_count; remaining > 0; --remaining) {
    IREE_RETURN_IF_ERROR(loom_vector_component_materialize(
        plan, &plan->components[remaining - 1u], out_rewritten_op_count));
  }
  return iree_ok_status();
}
