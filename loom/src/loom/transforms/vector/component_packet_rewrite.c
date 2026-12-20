// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/component_packet_rewrite.h"

#include <string.h>

#include "iree/base/internal/math.h"
#include "loom/ir/module.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/vector/scalarization.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/math_policy.h"
#include "loom/transforms/vector/packet_legalization.h"
#include "loom/transforms/vector/packet_materialization.h"
#include "loom/transforms/vector/packet_window.h"
#include "loom/util/fact_table.h"

// A use in another block or nested region pins the computation here.
static loom_op_t* loom_vector_component_first_use(loom_op_t* producer,
                                                  loom_op_t* user,
                                                  loom_op_t* first) {
  loom_op_t* limit =
      user->parent_block == producer->parent_block ? user : producer;
  return !first || limit->block_ordinal < first->block_ordinal ? limit : first;
}

// The original component means no external user yet, and INVALID rules out
// joining another component. Mark every result that escapes this computation.
// Multiple users in the same destination can still share a single packet.
static uint32_t loom_vector_component_classify_uses(
    const loom_vector_component_plan_t* plan,
    loom_vector_component_record_t* record, uint32_t destination,
    loom_op_t** first_use) {
  const loom_value_t* result = loom_module_value(
      plan->context->module, loom_op_const_results(record->op)[0]);
  const loom_use_t* use = NULL;
  loom_value_for_each_use(result, use) {
    loom_op_t* user = loom_use_user_op(*use);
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
    if (first_use) {
      *first_use =
          loom_vector_component_first_use(record->op, user, *first_use);
    }
    if (consumer == LOOM_VECTOR_COMPONENT_INDEX_INVALID ||
        (destination != record->component_index && destination != consumer)) {
      if (!first_use) {
        return LOOM_VECTOR_COMPONENT_INDEX_INVALID;
      }
      destination = LOOM_VECTOR_COMPONENT_INDEX_INVALID;
    } else {
      destination = consumer;
    }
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
    loom_vector_component_record_t* last =
        &plan->records[component->last_member_index];
    const loom_vector_component_producer_closure_t* closure =
        plan->producer_closures
            ? &plan->producer_closures[component->last_member_index]
            : NULL;
    const bool place_at_use =
        last->grouped_store ||
        (closure && closure->demanded &&
         plan->producer_closures[closure->parent_index].group_stores);
    loom_op_t* first_use = NULL;
    for (uint32_t member = component->first_member_index;
         member != LOOM_VECTOR_COMPONENT_INDEX_INVALID;
         member = plan->records[member].next_member_index) {
      loom_vector_component_record_t* record = &plan->records[member];
      destination = loom_vector_component_classify_uses(
          plan, record, destination, place_at_use ? &first_use : NULL);
      if (loom_vector_component_producer_closure_demanded(plan, member)) {
        retained_operand_count += record->op->operand_count;
      }
    }
    if (last->grouped_store && first_use != last->grouped_store->op) {
      last->grouped_store = NULL;
    }
    if (first_use && first_use->block_ordinal > last->op->block_ordinal) {
      // Sink only pure calculations. Their original input snapshots stay
      // fixed, and the first write's coordinates dominate its packet groups.
      // Predecessors will see the new positions in their own use lists.
      for (uint32_t member = component->last_member_index;
           member != LOOM_VECTOR_COMPONENT_INDEX_INVALID;
           member = plan->records[member].previous_member_index) {
        loom_op_t* op = plan->records[member].op;
        loom_block_move_before(op, first_use);
        first_use = op;
      }
    }
    if (destination >= i) {
      continue;
    }
    loom_vector_component_t* consumer = &plan->components[destination];
    const uint32_t member_count =
        consumer->member_count + (uint32_t)component->member_count;
    if (consumer->action != LOOM_VECTOR_COMPONENT_MATERIALIZE ||
        consumer->lane_count != component->lane_count ||
        consumer->packet_lane_count != component->packet_lane_count ||
        member_count > join_limit ||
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
    consumer->member_count = (uint8_t)member_count;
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

// Link each projected operation after its operands to preserve dominance.
static iree_status_t loom_vector_component_build_packet(
    loom_builder_t* builder, const loom_op_t* op, loom_type_t type,
    const loom_value_id_t* operands, loom_value_id_t* out_value) {
  loom_op_t* packet = NULL;
  IREE_RETURN_IF_ERROR(
      loom_vector_packet_allocate_op(builder, op, type, &packet));
  if (op->operand_count) {
    memcpy(loom_op_operands(packet), operands,
           op->operand_count * sizeof(*operands));
  }
  *out_value = loom_op_const_results(packet)[0];
  return loom_builder_finalize_op(builder, packet);
}

static iree_status_t loom_vector_component_external_packet(
    loom_vector_component_plan_t* plan,
    loom_vector_component_external_t* values, iree_host_size_t* value_count,
    iree_host_size_t value_capacity, loom_value_id_t source,
    loom_type_t source_type, uint32_t source_lane_count, uint32_t lane_offset,
    uint32_t lane_count, uint32_t piece_limit, loom_location_id_t location,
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
  if (lane_count == source_lane_count &&
      loom_type_rank(linear_value->type) == 1) {
    external->packet = external->linear_source;
    *out_packet = external->packet;
    return iree_ok_status();
  }
  const loom_op_t* linear_op = loom_value_is_block_arg(linear_value)
                                   ? NULL
                                   : loom_value_def_op(linear_value);
  if (loom_vector_component_is_uniform(linear_op)) {
    // One uniform packet dominates every subsequent packet of its shape.
    // Each smaller suffix width gets its own result type.
    IREE_RETURN_IF_ERROR(loom_vector_component_build_packet(
        &plan->context->rewriter->builder, linear_op, packet_type,
        loom_op_const_operands(linear_op), &external->packet));
    external->next_offset =
        source_lane_count - (source_lane_count - lane_offset) % lane_count;
    *out_packet = external->packet;
    return iree_ok_status();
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
          plan->context, partition, lane_offset, packet_type, piece_limit,
          location, &external->packet));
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

// Admission priced at least two windows and one operation per operand per
// window. Reset the packet cache between windows because uses can arrive in
// any order. Repeated inputs in a single expression share one selection.
IREE_ATTRIBUTE_NOINLINE static iree_status_t loom_vector_component_emit_window(
    loom_vector_component_plan_t* plan,
    const loom_vector_component_record_t* record, loom_op_t* slice) {
  loom_rewriter_t* rewriter = plan->context->rewriter;
  const loom_op_t* op = record->op;
  const uint32_t offset = loom_vector_slice_static_offsets(slice).i64_array[0];
  const loom_value_id_t result = loom_vector_slice_result(slice);
  const loom_type_t type = loom_module_value_type(rewriter->module, result);
  const uint32_t lanes = loom_type_dim_static_size_at(type, 0);
  loom_builder_set_before(&rewriter->builder, slice);
  loom_vector_component_external_t
      inputs[LOOM_VECTOR_PACKET_STATIC_OP_LIMIT / 2u];
  loom_value_id_t operands[LOOM_VECTOR_PACKET_STATIC_OP_LIMIT / 2u];
  iree_host_size_t input_count = 0;
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const loom_value_id_t operand = loom_op_const_operands(op)[i];
    const loom_type_t operand_type =
        loom_module_value_type(rewriter->module, operand);
    if (!loom_type_is_vector(operand_type)) {
      operands[i] = operand;
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_vector_component_external_packet(
        plan, inputs, &input_count, IREE_ARRAYSIZE(inputs), operand,
        operand_type, record->lane_count, offset, lanes, /*piece_limit=*/1,
        op->location, &operands[i]));
  }
  loom_value_id_t replacement;
  IREE_RETURN_IF_ERROR(loom_vector_component_build_packet(
      &rewriter->builder, op, type, operands, &replacement));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_copy_value_name(rewriter, result, replacement));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, slice, &replacement,
                                                  1);
}

// Move a pure product to its scalar observation. Operand reads stay attached
// to the original SSA snapshots and dynamic indices dominate the new extracts.
static iree_status_t loom_vector_component_emit_scalar_product(
    loom_rewriter_t* rewriter, const loom_op_t* op, loom_op_t* extract) {
  const loom_value_id_t result = loom_vector_extract_result(extract);
  const loom_type_t type = loom_module_value_type(rewriter->module, result);
  const loom_value_slice_t dynamic = loom_vector_extract_indices(extract);
  const loom_attribute_t fixed = loom_vector_extract_static_indices(extract);
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, extract);
  loom_value_id_t operands[3];
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    loom_op_t* input = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_extract_build(
        builder, loom_op_const_operands(op)[i], dynamic.values, dynamic.count,
        fixed.i64_array, fixed.count, type, extract->location, &input));
    operands[i] = loom_vector_extract_result(input);
  }
  loom_value_id_t replacement;
  IREE_RETURN_IF_ERROR(loom_vector_build_scalar_lane(
      builder, loom_vector_scalarization_lookup(op->kind)->lane_op_kind,
      op->instance_flags, operands, op->operand_count, loom_op_const_attrs(op),
      op->attribute_count, &type, 1, op->location, &replacement));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_copy_value_name(rewriter, result, replacement));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, extract,
                                                  &replacement, 1);
}

static iree_status_t loom_vector_component_project_windows(
    loom_vector_component_plan_t* plan,
    const loom_vector_component_record_t* record) {
  loom_rewriter_t* rewriter = plan->context->rewriter;
  const loom_value_id_t source = loom_op_const_results(record->op)[0];
  const uint32_t count = loom_module_value(rewriter->module, source)->use_count;
  const uint64_t created = rewriter->created_op_count;
  loom_rewriter_set_operation_creation_source(rewriter, record->op);
  iree_status_t status = iree_ok_status();
  for (uint32_t i = count; i && iree_status_is_ok(status); --i) {
    const loom_value_t* value = loom_module_value(rewriter->module, source);
    loom_op_t* user = loom_use_user_op(loom_value_uses(value)[i - 1u]);
    status = record->scalar_extracts
                 ? loom_vector_component_emit_scalar_product(rewriter,
                                                             record->op, user)
                 : loom_vector_component_emit_window(plan, record, user);
  }
  loom_rewriter_set_operation_creation_source(rewriter, NULL);
  IREE_RETURN_IF_ERROR(status);
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, record->op));
  if (plan->callbacks.rewritten_fn) {
    IREE_RETURN_IF_ERROR(plan->callbacks.rewritten_fn(
        plan->callbacks.user_data, record->op, &record->authored_query_result,
        rewriter->created_op_count - created, count + 1u));
  }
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
    const loom_vector_component_store_t* store, uint32_t piece_limit,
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
  iree_host_size_t stored_index = 0;
  uint16_t maximum_operand_count = 0;
  uint32_t member_index = component->first_member_index;
  while (member_index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    loom_vector_component_record_t* record = &plan->records[member_index];
    external_capacity += record->op->operand_count;
    maximum_operand_count =
        iree_max(maximum_operand_count, record->op->operand_count);
    if (store && member_index == store->member_index) {
      stored_index = escape_count;
    }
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
    // A mandatory register snapshot keeps one escaping result per packet.
    // For other components the static expansion budget bounds the product.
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

  uint64_t store_op_count = 0;
  uint32_t stored_lanes = 0;
  uint32_t stored_packets = 0;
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
              packet_lane_count, piece_limit, source_op->location,
              &packet_operands[i]));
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
        const loom_type_t source_result_type = loom_module_value_type(
            plan->context->module, loom_op_const_results(source_op)[0]);
        IREE_RETURN_IF_ERROR(loom_vector_component_build_packet(
            builder, source_op,
            loom_vector_component_packet_type(source_result_type,
                                              packet_lane_count),
            packet_operands, &record->packet));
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
    if (store && (packet_index + 1u - stored_packets == store->group_size ||
                  packet_index + 1u == component->packet_count)) {
      // The first destination consumes one of the escaping members.
      // Finish this group while its intermediates are still local.
      const uint32_t count = packet_index + 1u - stored_packets;
      const loom_value_id_t* packets =
          &escape_packets[stored_index * component->packet_count +
                          stored_packets];
      if (observe_operation_creation) {
        loom_rewriter_set_operation_creation_source(rewriter, store->op);
      }
      const uint64_t before = rewriter->created_op_count;
      IREE_RETURN_IF_ERROR(loom_vector_packet_write_group(
          plan->context, store->op, &store->memory, stored_lanes, packets,
          count));
      store_op_count += rewriter->created_op_count - before;
      stored_lanes = lane_offset;
      stored_packets += count;
    }
  }

  if (store) {
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, store->op));
    ++*out_rewritten_op_count;
    if (plan->callbacks.rewritten_fn) {
      IREE_RETURN_IF_ERROR(plan->callbacks.rewritten_fn(
          plan->callbacks.user_data, store->op, store->authored_query_result,
          store_op_count, /*erased_op_count=*/1));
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
      loom_value_id_t replacement = packets[0];
      if (component->packet_count > 1) {
        loom_op_t* concat_op = NULL;
        IREE_RETURN_IF_ERROR(loom_vector_concat_build(
            builder, /*axis=*/0, packets, component->packet_count,
            linear_result_type, record->op->location, &concat_op));
        replacement = loom_vector_concat_result(concat_op);
      }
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

// A narrow result may still require many wide input packets. Retain the
// limiting width in definition order while the input edges are available.
IREE_ATTRIBUTE_COLD void loom_vector_component_classify_window_widths(
    const loom_vector_component_plan_t* plan,
    loom_vector_component_record_t* record, const loom_value_t* result) {
  const loom_module_t* module = plan->context->module;
  const loom_target_vector_packet_policy_t* policy =
      plan->context->vector_packet_policy;
  const loom_op_t* op = record->op;
  const loom_type_t result_type = result->type;
  uint32_t result_lanes;
  if (loom_type_rank(result_type) != 1 || result_type.encoding_id ||
      op->tied_result_count ||
      !iree_all_bits_set(
          loom_op_effective_traits(module, op),
          LOOM_TRAIT_PURE | LOOM_TRAIT_ELEMENTWISE | LOOM_TRAIT_DECOMPOSABLE) ||
      !loom_vector_packet_maximum_chunk_lane_count(policy, result_type,
                                                   &result_lanes)) {
    return;
  }
  uint32_t lanes = result_lanes;
  bool shared_conversion = false;
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const loom_type_t type =
        loom_module_value_type(module, loom_op_const_operands(op)[i]);
    if (!loom_type_is_vector(type)) {
      continue;
    }
    if (loom_type_rank(type) != 1 || type.encoding_id) {
      return;
    }
    const bool same_element =
        loom_type_element_type(type) == loom_type_element_type(result_type);
    shared_conversion =
        !same_element && op->operand_count == 1 && result->use_count > 1;
    const uint32_t producer =
        loom_vector_component_direct_producer_record(plan, record, i);
    if (producer != LOOM_VECTOR_COMPONENT_INDEX_INVALID &&
        plan->records[producer].window_packet_lanes) {
      lanes = iree_min(lanes, plan->records[producer].window_packet_lanes);
    } else if (!same_element) {
      uint32_t input_lanes;
      if (!loom_vector_packet_maximum_chunk_lane_count(policy, type,
                                                       &input_lanes)) {
        return;
      }
      lanes = iree_min(lanes, input_lanes);
    }
  }
  // A read and a selection per packet plus the join fit directly for
  // smaller expressions. Shared narrowings may still have a target load
  // width that avoids moving the entire input between register banks.
  if ((shared_conversion && lanes < result_lanes &&
       policy->conversion_load_lanes) ||
      record->lane_count >
          lanes * ((LOOM_VECTOR_PACKET_STATIC_OP_LIMIT - 1u) / 2u)) {
    record->window_packet_lanes = (uint16_t)lanes;
    record->result_packet_lanes = (uint16_t)result_lanes;
    record->shared_conversion = shared_conversion;
  }
}

// A widened math recipe can have fixed the input packet boundaries before
// the widening is partitioned. Preserve the widest aligned slice request on
// its producer unless the large-window planner already owns the transfer.
void loom_vector_component_record_window(loom_vector_component_plan_t* plan,
                                         const loom_op_t* slice) {
  const uint32_t index = loom_vector_component_record_for_value(
      plan, loom_vector_slice_source(slice));
  if (index == LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    return;
  }
  loom_vector_component_record_t* source = &plan->records[index];
  uint32_t width = 0;
  if (!source->window_packet_lanes &&
      loom_vector_packet_static_lane_count(
          loom_module_value_type(plan->context->module,
                                 loom_vector_slice_result(slice)),
          &width) &&
      width > source->result_packet_lanes &&
      width <= plan->context->vector_packet_policy->native_lane_counts[0] &&
      loom_vector_slice_static_offsets(slice).i64_array[0] % width == 0) {
    source->result_packet_lanes = (uint16_t)width;
  }
}

typedef enum loom_vector_window_placement_e {
  LOOM_VECTOR_WINDOW_RETAIN,
  LOOM_VECTOR_WINDOW_CAPTURE,
  LOOM_VECTOR_WINDOW_PROJECT,
  LOOM_VECTOR_WINDOW_COMPACT,
} loom_vector_window_placement_t;

// A sparse expression can compute just its visible lanes. Dense windows can
// instead share smaller packets when an upstream operation narrows the data.
static loom_vector_window_placement_t loom_vector_component_window_placement(
    const loom_vector_component_plan_t* plan,
    const loom_vector_component_record_t* record) {
  if (record->compact_requested) {
    return LOOM_VECTOR_WINDOW_COMPACT;
  }
  const loom_value_id_t result = loom_op_const_results(record->op)[0];
  const loom_value_t* value = loom_module_value(plan->context->module, result);
  // One selection per operand and one operation per projected window.
  if (value->use_count >
      LOOM_VECTOR_PACKET_STATIC_OP_LIMIT / (1u + record->op->operand_count)) {
    return LOOM_VECTOR_WINDOW_RETAIN;
  }
  const loom_vector_packet_window_demand_t demand =
      loom_vector_packet_shared_window_demand(plan->context->module, result,
                                              record->op->parent_block);
  if (!demand.minimum_width) {
    return LOOM_VECTOR_WINDOW_RETAIN;
  }
  const uint32_t width = record->window_packet_lanes;
  if (!demand.full_window_width) {
    return width < demand.minimum_width ? LOOM_VECTOR_WINDOW_PROJECT
                                        : LOOM_VECTOR_WINDOW_RETAIN;
  }

  const uint32_t result_width = record->result_packet_lanes;
  // Each window budgets a selection and a transfer per packet. Keep the
  // native conversion shared across cuts. Narrowing can capture whole
  // converted packets at the original read.
  const uint32_t transfers = LOOM_VECTOR_PACKET_STATIC_OP_LIMIT / 2u;
  if (record->shared_conversion &&
      demand.full_window_width <= result_width * transfers) {
    if (width < result_width) {
      return LOOM_VECTOR_WINDOW_CAPTURE;
    }
    return LOOM_VECTOR_WINDOW_RETAIN;
  }
  // Reserve the tuple join. A suffix may require scalar reads followed
  // by one from_elements.
  const uint32_t budget = LOOM_VECTOR_PACKET_STATIC_OP_LIMIT - 1u;
  const uint32_t tail = record->lane_count % width;
  const uint32_t reads = record->lane_count / width + tail + (tail != 0);
  if (reads <= budget && width >= demand.minimum_width) {
    return LOOM_VECTOR_WINDOW_RETAIN;
  }
  if (result_width == width || demand.full_window_width <= result_width) {
    return LOOM_VECTOR_WINDOW_PROJECT;
  }
  if (reads <= budget) {
    // If a window needs multiple logical components, reserve a join at
    // each use unless ordinary lowering can keep the whole result intact.
    const loom_target_vector_packet_policy_t* policy =
        plan->context->vector_packet_policy;
    const uint32_t lanes =
        demand.full_window_width > policy->native_lane_counts[0] &&
                value->use_count > budget - reads
            ? record->lane_count
            : demand.full_window_width;
    if (!loom_target_vector_packet_policy_requires_packets(
            policy, loom_vector_packet_type(value->type, lanes))) {
      return LOOM_VECTOR_WINDOW_RETAIN;
    }
  }
  return LOOM_VECTOR_WINDOW_COMPACT;
}

typedef struct loom_vector_deferred_conversion_t {
  // Pure packet computation. Erased operations remain arena-owned.
  loom_op_t* op;
  // Next snapshot with a packet held in its input bank.
  struct loom_vector_deferred_conversion_t* next;
} loom_vector_deferred_conversion_t;

void loom_vector_component_place_conversions(
    const loom_module_t* module,
    const loom_vector_component_deferrals_t* deferrals) {
  for (const loom_vector_deferred_conversion_t* conversion =
           deferrals->conversions;
       conversion; conversion = conversion->next) {
    loom_op_t* op = conversion->op;
    if (iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
      continue;
    }
    const loom_value_t* result =
        loom_module_value(module, loom_op_const_results(op)[0]);
    loom_op_t* first = NULL;
    const loom_use_t* use = NULL;
    loom_value_for_each_use(result, use) {
      first =
          loom_vector_component_first_use(op, loom_use_user_op(*use), first);
    }
    if (first && first != op) {
      loom_block_move_before(op, first);
    }
  }
}

// A snapshot filling the vector bank leaves no room for store addresses or
// unaligned cuts. Keep the last complete packet exclusive to a large window
// in the input bank until that window consumes it. Small straddling slices
// must name just their contributing packets. Otherwise a live aggregate
// forces every conversion to finish before the first store.
IREE_ATTRIBUTE_COLD static iree_status_t
loom_vector_component_reserve_snapshot_packet(
    loom_vector_component_plan_t* plan, loom_value_id_t result,
    const loom_value_id_t* packets, uint32_t width, uint32_t lanes) {
  static_assert(LOOM_VECTOR_PACKET_STATIC_OP_LIMIT <= 64,
                "snapshot packet sets fit in one word");
  loom_rewriter_t* rewriter = plan->context->rewriter;
  const loom_module_t* module = rewriter->module;
  uint64_t covered = 0;
  uint64_t excluded = 0;
  // Replacing a use removes it from the indexed list. Walk from the end.
  for (uint32_t i = loom_module_value(module, result)->use_count; i; --i) {
    const loom_value_t* value = loom_module_value(module, result);
    loom_op_t* slice = loom_use_user_op(loom_value_uses(value)[i - 1u]);
    const uint32_t begin = loom_vector_slice_static_offsets(slice).i64_array[0];
    const loom_value_id_t window = loom_vector_slice_result(slice);
    const loom_type_t type = loom_module_value_type(module, window);
    const uint32_t end = begin + loom_type_dim_static_size_at(type, 0);
    const uint32_t first = begin / width;
    const uint32_t last = (end - 1u) / width;
    const uint32_t count = last - first + 1u;
    const uint64_t selected = iree_math_mask_low_bits_u64(UINT64_MAX, count)
                              << first;
    if (loom_target_vector_packet_policy_requires_packets(
            plan->context->vector_packet_policy, type)) {
      excluded |= covered & selected;
      if (begin % width) {
        excluded |= UINT64_C(1) << first;
      }
      if (end % width) {
        excluded |= UINT64_C(1) << last;
      }
      covered |= selected;
      continue;
    }
    excluded |= selected;
    if (first == last) {
      continue;
    }
    loom_builder_set_before(&rewriter->builder, slice);
    const uint32_t extent = iree_min(count * width, lanes - first * width);
    loom_op_t* source = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_concat_build(
        &rewriter->builder, 0, packets + first, count,
        loom_vector_packet_type(type, extent), slice->location, &source));
    loom_value_id_t replacement = loom_vector_concat_result(source);
    if (extent != end - begin) {
      const int64_t offset = begin % width;
      loom_op_t* part = NULL;
      IREE_RETURN_IF_ERROR(
          loom_vector_slice_build(&rewriter->builder, replacement, NULL, 0,
                                  &offset, 1, type, slice->location, &part));
      replacement = loom_vector_slice_result(part);
    }
    IREE_RETURN_IF_ERROR(
        loom_rewriter_copy_value_name(rewriter, window, replacement));
    IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_and_erase(
        rewriter, slice, &replacement, 1));
  }
  const uint64_t available = covered & ~excluded;
  if (available) {
    const loom_value_id_t packet = packets[iree_math_floor_log2_u64(available)];
    loom_vector_component_deferrals_t* deferrals = plan->callbacks.deferrals;
    loom_vector_deferred_conversion_t* conversion = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate(
        deferrals->arena, sizeof(*conversion), (void**)&conversion));
    conversion->op = loom_value_def_op(loom_module_value(module, packet));
    conversion->next = deferrals->conversions;
    deferrals->conversions = conversion;
  }
  return iree_ok_status();
}

// A pure unary conversion can follow each piece of its single-use load.
// Finish the snapshot at the read, before any intervening writes.
IREE_ATTRIBUTE_COLD static iree_status_t
loom_vector_component_capture_conversion(
    loom_vector_component_plan_t* plan,
    const loom_vector_component_record_t* record,
    uint32_t* out_rewritten_op_count) {
  loom_target_legalization_context_t* context = plan->context;
  const loom_module_t* module = context->module;
  loom_op_t* op = record->op;
  const loom_value_id_t operand = loom_op_const_operands(op)[0];
  const loom_value_t* input = loom_module_value(module, operand);
  loom_op_t* load =
      loom_value_is_block_arg(input) ? NULL : loom_value_def_op(input);
  if (!load || !loom_vector_load_isa(load) ||
      load->parent_block != op->parent_block ||
      !loom_value_has_single_use(input) ||
      loom_value_has_attribute_uses(input) ||
      loom_module_value_has_type_uses(module, operand) ||
      iree_any_bit_set(loom_vector_load_memory_flags(load),
                       LOOM_MEMORY_ACCESS_FLAG_VOLATILE)) {
    return iree_ok_status();
  }

  // Choose a register carrier that can consume several input transfers
  // and fill at least one result transfer. Each computation has one
  // matching read, with no tuple of wide inputs to join or slice.
  const loom_type_t input_type = input->type;
  const loom_value_id_t result = loom_op_const_results(op)[0];
  const loom_type_t result_type = loom_module_value_type(module, result);
  const uint32_t lanes = record->lane_count;
  const loom_target_vector_packet_policy_t* policy =
      context->vector_packet_policy;
  const uint32_t preferred =
      policy->conversion_load_lanes
          ? policy->conversion_load_lanes(context->descriptor_set,
                                          loom_type_element_type(input_type),
                                          loom_type_element_type(result_type))
          : 0;
  bool uniform = preferred && context->fact_table;
  for (uint16_t i = 0; uniform && i < load->operand_count; ++i) {
    uniform = loom_value_facts_is_subgroup_uniform(
        loom_value_fact_table_lookup_at(context->fact_table, module,
                                        loom_op_const_operands(load)[i], load));
  }
  // Early capture retires a uniform input in its original bank. Keep varying
  // transfers together so they can all issue before consumption.
  if (!uniform && lanes <= record->window_packet_lanes *
                               (LOOM_VECTOR_PACKET_STATIC_OP_LIMIT / 2u)) {
    return iree_ok_status();
  }
  const uint32_t limit =
      iree_min(loom_vector_component_expansion_op_limit(policy),
               LOOM_VECTOR_PACKET_STATIC_OP_LIMIT);
  // Use the target's narrowing carrier unless the snapshot needs a wider one.
  uint32_t width = lanes <= preferred * limit ? preferred : 0;
  for (uint8_t i = 0; !width && i < policy->native_lane_count_count; ++i) {
    const uint32_t candidate = policy->native_lane_counts[i];
    if (candidate < record->result_packet_lanes) {
      break;
    }
    if (!loom_target_vector_packet_policy_requires_packets(
            policy, loom_vector_packet_type(input_type, candidate))) {
      width = candidate;
    }
  }
  if (!width || width >= lanes) {
    return iree_ok_status();
  }
  loom_vector_memory_footprint_t footprint;
  loom_vector_packet_memory_t memory;
  if (!loom_vector_memory_footprint_describe(NULL, module, load, &footprint) ||
      footprint.kind != LOOM_VECTOR_MEMORY_FOOTPRINT_DENSE ||
      !loom_vector_packet_memory_select(module, load, &footprint, lanes,
                                        &memory)) {
    return iree_ok_status();
  }
  if (lanes > width * limit) {
    // Several individually bounded windows can exhaust the whole snapshot
    // budget. Project them so load legalization can stage the input once.
    IREE_RETURN_IF_ERROR(loom_vector_component_project_windows(plan, record));
    ++*out_rewritten_op_count;
    return iree_ok_status();
  }
  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_t* builder = &rewriter->builder;
  const uint64_t before = rewriter->created_op_count;
  const uint64_t erased_before = rewriter->erased_op_count;
  loom_builder_set_before(builder, load);
  loom_value_id_t packets[LOOM_VECTOR_PACKET_STATIC_OP_LIMIT];
  uint32_t count = 0;
  iree_status_t status = iree_ok_status();
  for (uint32_t offset = 0; offset < lanes && iree_status_is_ok(status);
       offset += width) {
    const uint32_t size = iree_min(width, lanes - offset);
    loom_value_id_t read;
    loom_rewriter_set_operation_creation_source(rewriter, load);
    status = loom_vector_packet_read_window(
        builder, load, &memory, offset,
        loom_vector_packet_type(input_type, size), &read);
    if (iree_status_is_ok(status)) {
      loom_rewriter_set_operation_creation_source(rewriter, op);
      status = loom_vector_component_build_packet(
          builder, op, loom_vector_packet_type(result_type, size), &read,
          &packets[count++]);
    }
  }
  if (iree_status_is_ok(status) && uniform && policy->vector_register_units) {
    const loom_low_reg_class_t* bank =
        &context->descriptor_set->reg_classes[policy->vector_register_class];
    const uint32_t capacity =
        (uint32_t)bank->allocatable_count * bank->alloc_unit_bits;
    const uint32_t bits = loom_vector_packet_element_bit_count(
        policy, loom_type_element_type(result_type));
    if (capacity && ((uint64_t)lanes + width) * bits > capacity) {
      status = loom_vector_component_reserve_snapshot_packet(
          plan, result, packets, width, lanes);
      loom_builder_set_before(builder, load);
    }
  }
  loom_op_t* concat = NULL;
  if (iree_status_is_ok(status)) {
    status = loom_vector_concat_build(builder, 0, packets, count, result_type,
                                      op->location, &concat);
  }
  loom_rewriter_set_operation_creation_source(rewriter, NULL);
  IREE_RETURN_IF_ERROR(status);
  const loom_value_id_t replacement = loom_vector_concat_result(concat);
  IREE_RETURN_IF_ERROR(
      loom_rewriter_copy_value_name(rewriter, result, replacement));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, load));
  const uint32_t erased = (uint32_t)(rewriter->erased_op_count - erased_before);
  *out_rewritten_op_count += erased;
  if (plan->callbacks.rewritten_fn) {
    IREE_RETURN_IF_ERROR(plan->callbacks.rewritten_fn(
        plan->callbacks.user_data, op, &record->authored_query_result,
        rewriter->created_op_count - before, erased));
  }
  return iree_ok_status();
}

// The consumer inherited its limiting width from these inputs. Pack at
// the narrowing step so the ordinary component planner is free to choose
// a different width for the arithmetic on the compact results.
static bool loom_vector_component_request_compact_inputs(
    loom_vector_component_plan_t* plan,
    const loom_vector_component_record_t* record, uint32_t operand_limit) {
  // If ordinary lowering cannot join two compact packets, keep the
  // consumer in those same packets instead of rebuilding an aggregate.
  const loom_type_t result_type = loom_module_value_type(
      plan->context->module, loom_op_const_results(record->op)[0]);
  if (loom_target_vector_packet_policy_requires_packets(
          plan->context->vector_packet_policy,
          loom_vector_packet_type(result_type,
                                  2u * record->result_packet_lanes))) {
    return false;
  }
  bool requested = false;
  for (uint16_t i = 0; i < record->op->operand_count; ++i) {
    const uint32_t producer =
        loom_vector_component_direct_producer_record(plan, record, i);
    if (producer == LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
      continue;
    }
    loom_vector_component_record_t* input = &plan->records[producer];
    if (input->result_packet_lanes == record->result_packet_lanes &&
        input->window_packet_lanes == record->window_packet_lanes &&
        input->op->operand_count <= operand_limit) {
      input->compact_requested = true;
      requested = true;
    }
  }
  return requested;
}

IREE_ATTRIBUTE_COLD static iree_status_t loom_vector_component_plan_windows(
    loom_vector_component_plan_t* plan, uint32_t record_index,
    uint32_t* out_rewritten_op_count) {
  loom_vector_component_record_t* record = &plan->records[record_index];
  const loom_vector_window_placement_t placement =
      loom_vector_component_window_placement(plan, record);
  if (placement == LOOM_VECTOR_WINDOW_RETAIN) {
    return iree_ok_status();
  }
  if (placement == LOOM_VECTOR_WINDOW_CAPTURE) {
    return loom_vector_component_capture_conversion(plan, record,
                                                    out_rewritten_op_count);
  }
  if (placement == LOOM_VECTOR_WINDOW_COMPACT) {
    // Pack only if the selections, computation and final join all fit.
    const uint32_t budget = LOOM_VECTOR_PACKET_STATIC_OP_LIMIT - 1u;
    const uint32_t count = loom_vector_component_packet_count(
        plan->context->vector_packet_policy, record->lane_count,
        record->result_packet_lanes);
    if (count <= budget / 2u) {
      const uint32_t operand_limit = budget / count - 1u;
      if (loom_vector_component_request_compact_inputs(plan, record,
                                                       operand_limit)) {
        return iree_ok_status();
      }
      if (record->op->operand_count <= operand_limit) {
        // The same materializer emits this one operation at its definition.
        // All operands are external and its whole result escapes to its uses.
        record->component_index = record_index;
        record->escapes = true;
        loom_vector_component_t component = {
            .first_member_index = record_index,
            .last_member_index = record_index,
            .member_count = 1,
            .lane_count = record->lane_count,
            .packet_lane_count = record->result_packet_lanes,
            .packet_count = count,
            .action = LOOM_VECTOR_COMPONENT_MATERIALIZE,
        };
        return loom_vector_component_materialize(
            plan, &component, /*store=*/NULL, /*piece_limit=*/1,
            out_rewritten_op_count);
      }
    }
  }
  IREE_RETURN_IF_ERROR(loom_vector_component_project_windows(plan, record));
  ++*out_rewritten_op_count;
  return iree_ok_status();
}

// A store consumes successive packets. A static scalar extract consumes one
// known lane in one packet. On targets that can split and rejoin dense
// register windows, a transpose or its projected slices can consume packets
// too. A single such use names its source record as the terminal.
// Inheriting the identity in reverse dominance order distinguishes
// repeated operands and reconverging paths from independent consumers. Only
// a shape alias passes the exact stored value back to its producer. When
// multiple consumers require a whole register snapshot, every producer in
// the expression needs that same partition, including across budget cuts.
iree_status_t loom_vector_component_prepare_terminals(
    loom_vector_component_plan_t* plan, uint32_t* out_rewritten_op_count) {
  const loom_target_vector_packet_policy_t* policy =
      plan->context->vector_packet_policy;
  const bool can_join_windows = iree_any_bit_set(
      policy->flags, LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_OVERLAPPING_WINDOWS);
  const bool register_snapshots =
      loom_vector_packet_requires_register_snapshot(policy) &&
      loom_vector_packet_retains_compute_width(policy);
  for (uint32_t record_index = plan->record_count; record_index > 0;
       --record_index) {
    loom_vector_component_record_t* record = &plan->records[record_index - 1u];
    if (record->blocked) {
      continue;
    }
    const loom_value_id_t result = loom_op_const_results(record->op)[0];
    const loom_value_t* result_value =
        loom_module_value(plan->context->module, result);
    // A projection exposes its producers' windows in the same walk.
    if (record->window_packet_lanes &&
        (record->compact_requested || result_value->use_count > 1)) {
      IREE_RETURN_IF_ERROR(loom_vector_component_plan_windows(
          plan, record_index - 1u, out_rewritten_op_count));
    }
    if (*out_rewritten_op_count) {
      continue;
    }
    uint32_t terminal = 0;
    uint32_t extracts = 0;
    bool stored = false;
    const loom_use_t* use = NULL;
    loom_value_for_each_use(result_value, use) {
      const loom_op_t* user_op = loom_use_user_op(*use);
      if (user_op->parent_block != record->op->parent_block) {
        terminal = 0;
        break;
      }
      const bool store = loom_vector_store_isa(user_op) &&
                         loom_vector_store_value(user_op) == result;
      const bool window =
          can_join_windows &&
          (loom_vector_transpose_isa(user_op) ||
           (record->result_packet_lanes && loom_vector_slice_isa(user_op) &&
            loom_vector_slice_offsets(user_op).count == 0 &&
            loom_type_rank(result_value->type) == 1));
      const bool extract =
          loom_vector_extract_isa(user_op) &&
          loom_type_is_scalar(loom_module_value_type(
              plan->context->module, loom_vector_extract_result(user_op)));
      if (extract && loom_vector_extract_indices(user_op).count) {
        // A lone dynamic read can select a scalar, but has no fixed packet.
        extracts = 1;
        terminal = 0;
        break;
      }
      if (store || window || extract) {
        extracts += extract;
        terminal = result_value->use_count == 1
                       ? record_index
                       : LOOM_VECTOR_COMPONENT_SHARED_TERMINAL;
        stored |= store;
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
      stored |= iree_any_bit_set(consumer->snapshot_flags,
                                 LOOM_VECTOR_COMPONENT_SNAPSHOT_STORED);
      if (consumer->shape_alias && result_value->use_count == 1) {
        record->store_value = consumer->store_value;
      }
      const uint32_t consumer_terminal = consumer->packet_terminal;
      terminal = terminal && terminal != consumer_terminal
                     ? LOOM_VECTOR_COMPONENT_SHARED_TERMINAL
                     : consumer_terminal;
    }
    record->packet_terminal = terminal;
    record->scalar_extracts = extracts && extracts == result_value->use_count;
    if (register_snapshots && terminal) {
      if (stored) {
        record->snapshot_flags |= LOOM_VECTOR_COMPONENT_SNAPSHOT_STORED;
      }
      if (terminal == LOOM_VECTOR_COMPONENT_SHARED_TERMINAL) {
        record->snapshot_flags |=
            LOOM_VECTOR_COMPONENT_SNAPSHOT_MULTIPLE_TERMINALS;
      }
    }
  }
  return iree_ok_status();
}

// Integer product programs have a working width even if no projection
// matches a native instruction.
static uint32_t loom_vector_component_product_lanes(
    const loom_target_legalization_context_t* context, const loom_op_t* op) {
  const loom_target_math_policy_t* math = context->math_policy;
  if (!math || !math->table ||
      !(loom_vector_fmaf_isa(op) || loom_vector_mulf_isa(op))) {
    return 0;
  }
  const loom_target_math_policy_table_t* table = math->table;
  const loom_type_t type =
      loom_module_value_type(context->module, loom_op_const_results(op)[0]);
  const loom_scalar_type_t element = loom_type_element_type(type);
  const uint8_t product_lanes =
      element == LOOM_SCALAR_TYPE_F32 ? table->integer_product_packet_lanes : 0;
  if (loom_vector_mulf_isa(op)) {
    return product_lanes;
  }
  if (!loom_scalar_type_set_contains(table->integer_fma_types, element)) {
    return 0;
  }
  return product_lanes ? product_lanes : table->integer_fma_packet_lanes;
}

static void loom_vector_component_queue_terminal(
    loom_vector_component_plan_t* plan, uint32_t index) {
  plan->records[index].next_member_index = plan->first_computation_terminal;
  plan->first_computation_terminal = index;
}

void loom_vector_component_select_computation(
    loom_vector_component_plan_t* plan, uint32_t record_index) {
  loom_vector_component_record_t* record = &plan->records[record_index];
  const loom_target_vector_packet_policy_t* policy =
      plan->context->vector_packet_policy;
  uint32_t lanes =
      loom_vector_component_product_lanes(plan->context, record->op);
  if (lanes && record->scalar_extracts) {
    const loom_value_t* result = loom_module_value(
        plan->context->module, loom_op_const_results(record->op)[0]);
    const uint8_t scalar_lanes =
        loom_type_element_type(result->type) == LOOM_SCALAR_TYPE_F32
            ? plan->context->math_policy->table->scalar_f32_product_lanes
            : 0;
    if (result->use_count <= iree_max(1u, scalar_lanes)) {
      loom_vector_component_queue_terminal(plan, record_index);
      return;
    }
  }
  if (lanes && record->lane_count > lanes && !record->packet_terminal &&
      plan->context->mode == LOOM_TARGET_LEGALIZATION_MODE_FINAL) {
    // Allow reductions and extracts to select their inputs before granting
    // a static partition to whole-vector consumers such as returns.
    for (uint8_t i = 0; i < policy->native_lane_count_count; ++i) {
      if (policy->native_lane_counts[i] == lanes) {
        record->candidate_bits = (uint64_t)1u << i;
        break;
      }
    }
  }
  if (!record->packet_terminal ||
      record->packet_terminal == LOOM_VECTOR_COMPONENT_SHARED_TERMINAL) {
    return;
  }
  const uint32_t index = record->packet_terminal - 1u;
  loom_vector_component_record_t* terminal = &plan->records[index];
  if (terminal->store_value == LOOM_VALUE_ID_INVALID ||
      terminal->store_packet_bits) {
    return;
  }
  const loom_type_t payload =
      loom_module_value_type(plan->context->module, terminal->store_value);
  if (!lanes) {
    // Components with memory roots or indexed private snapshots already
    // choose a joint width. Otherwise use the ordinary store width when the
    // producer has a same-type lane program at any projected shape.
    if (terminal == record ||
        loom_vector_packet_private_staging_allowed(policy) ||
        iree_any_bit_set(
            policy->flags,
            LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_MEMORY_ROOT_COMPONENTS) ||
        !loom_vector_packet_has_indexed_lanes(record->op) ||
        !loom_vector_packet_maximum_chunk_lane_count(policy, payload, &lanes)) {
      return;
    }
  }
  if (record->lane_count <= lanes) {
    return;
  }
  terminal->store_packet_bits =
      (uint16_t)(lanes *
                 loom_scalar_type_bitwidth(loom_type_element_type(payload)));
  loom_vector_component_queue_terminal(plan, index);
}

// Resolve native packets before selecting a source-level partition. A
// cheaper consumer might otherwise claim its own width and force the
// expensive producer to materialize all lanes at once.
iree_status_t loom_vector_component_rewrite_terminals(
    loom_vector_component_plan_t* plan, uint32_t* out_rewritten_op_count) {
  loom_target_legalization_context_t* context = plan->context;
  uint32_t index = plan->first_computation_terminal;
  while (index != LOOM_VECTOR_COMPONENT_INDEX_INVALID) {
    loom_vector_component_record_t* terminal = &plan->records[index];
    index = terminal->next_member_index;
    terminal->next_member_index = LOOM_VECTOR_COMPONENT_INDEX_INVALID;
    if (terminal->scalar_extracts) {
      IREE_RETURN_IF_ERROR(
          loom_vector_component_project_windows(plan, terminal));
      ++*out_rewritten_op_count;
      continue;
    }
    // Scalar projections use their retained coordinates directly. Only a
    // store needs fresh facts about partitions exposed by earlier terminals.
    if (*out_rewritten_op_count) {
      IREE_RETURN_IF_ERROR(
          loom_rewriter_propagate_value_facts(context->rewriter));
    }
    const loom_value_t* value =
        loom_module_value(context->module, terminal->store_value);
    loom_op_t* store = loom_use_user_op(*loom_value_single_use(value));
    bool changed;
    IREE_RETURN_IF_ERROR(loom_vector_packet_partition_computation_store(
        context->rewriter, store, terminal->store_packet_bits,
        context->view_regions, &context->read_motion_barriers, &changed));
    if (changed) {
      ++*out_rewritten_op_count;
    }
  }
  return iree_ok_status();
}

iree_status_t loom_vector_component_rewrite(loom_vector_component_plan_t* plan,
                                            uint32_t* out_rewritten_op_count) {
  const uint64_t retained_operand_count =
      loom_vector_component_place_packets(plan);
  IREE_RETURN_IF_ERROR(loom_vector_component_capture_retained_producers(
      plan, retained_operand_count));
  for (uint32_t remaining = plan->component_count; remaining > 0; --remaining) {
    loom_vector_component_t* component = &plan->components[remaining - 1u];
    IREE_RETURN_IF_ERROR(loom_vector_component_materialize(
        plan, component,
        plan->records[component->last_member_index].grouped_store,
        LOOM_VECTOR_PACKET_STATIC_OP_LIMIT, out_rewritten_op_count));
  }
  return iree_ok_status();
}
