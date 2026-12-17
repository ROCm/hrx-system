// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/component_packet_rewrite.h"

#include <string.h>

#include "loom/ir/module.h"
#include "loom/ops/vector/construction.h"
#include "loom/ops/vector/ops.h"
#include "loom/rewrite/rewriter.h"
#include "loom/transforms/vector/packet_materialization.h"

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

iree_status_t loom_vector_component_materialize(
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
