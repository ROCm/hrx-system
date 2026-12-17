// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/buffer/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/rewrite/remap.h"
#include "loom/rewrite/rewriter.h"
#include "loom/util/dominance.h"

// A same-root assertion can change allocation identity while retaining the
// byte origin and size of the window. Only project an available SSA origin.
static const loom_op_t* loom_buffer_length_origin(
    const loom_rewriter_t* rewriter, const loom_op_t* user,
    loom_value_id_t buffer) {
  loom_value_id_t origin = buffer;
  loom_value_fact_buffer_reference_t reference = {0};
  if (rewriter->fact_table &&
      loom_value_facts_query_buffer_reference(
          &rewriter->fact_table->context,
          loom_rewriter_value_facts(rewriter, buffer), &reference)) {
    origin = loom_value_fact_reference_resolve(reference.byte_origin_value_id,
                                               buffer);
  }
  const loom_op_t* producer = loom_rewriter_value_defining_op(rewriter, origin);
  if (!producer ||
      (loom_scf_select_isa(producer) && !reference.has_byte_bounds)) {
    return NULL;
  }
  const loom_dominance_info_t dominance = {.module = rewriter->module};
  if (origin != buffer &&
      (producer == user || !loom_dominates_op(&dominance, producer, user))) {
    return NULL;
  }
  return producer;
}

// A demanded length follows the same predicates as the buffer. Materialize
// each shared select once, with no recursion or work for unobserved lengths.
typedef struct loom_buffer_length_frame_t {
  // Parent selection awaiting this length.
  struct loom_buffer_length_frame_t* parent;
  // Source of the predicate and both storage alternatives.
  const loom_op_t* select;
  // Materialized length for each arm, in true/false order.
  loom_value_id_t lengths[2];
  // Count of arms already materialized.
  uint8_t count;
} loom_buffer_length_frame_t;

static iree_status_t loom_buffer_project_selected_length(
    loom_rewriter_t* rewriter, const loom_op_t* select,
    loom_location_id_t location, loom_value_id_t* out_length) {
  loom_ir_remap_t lengths;
  IREE_RETURN_IF_ERROR(loom_ir_remap_initialize(
      rewriter->module, rewriter->module, rewriter->arena, NULL, &lengths));
  loom_buffer_length_frame_t first = {.select = select};
  loom_buffer_length_frame_t* frame = &first;
  iree_status_t status = iree_ok_status();
  while (frame && iree_status_is_ok(status)) {
    loom_op_t* op = NULL;
    if (frame->count == 2) {
      status = loom_scf_select_build(
          &rewriter->builder, loom_scf_select_condition(frame->select),
          frame->lengths[0], frame->lengths[1],
          loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET), location, &op);
      if (iree_status_is_ok(status)) {
        *out_length = loom_scf_select_result(op);
        if (frame->parent) {
          status = loom_ir_remap_map_value(
              &lengths, loom_scf_select_result(frame->select), *out_length);
          frame->parent->lengths[frame->parent->count++] = *out_length;
        }
      }
      frame = frame->parent;
      continue;
    }
    const loom_value_id_t arm =
        frame->count == 0 ? loom_scf_select_true_value(frame->select)
                          : loom_scf_select_false_value(frame->select);
    const loom_op_t* producer =
        loom_buffer_length_origin(rewriter, frame->select, arm);
    if (!producer || !loom_scf_select_isa(producer)) {
      status = loom_buffer_length_build(&rewriter->builder, arm, location, &op);
      if (iree_status_is_ok(status)) {
        frame->lengths[frame->count++] = loom_buffer_length_byte_length(op);
      }
    } else if (loom_ir_remap_try_lookup_value(&lengths,
                                              loom_scf_select_result(producer),
                                              &frame->lengths[frame->count])) {
      ++frame->count;
    } else {
      loom_buffer_length_frame_t* child = NULL;
      status =
          iree_arena_allocate(rewriter->arena, sizeof(*child), (void**)&child);
      if (iree_status_is_ok(status)) {
        *child =
            (loom_buffer_length_frame_t){.parent = frame, .select = producer};
        frame = child;
      }
    }
  }
  return status;
}

iree_status_t loom_buffer_length_canonicalize(loom_op_t* op,
                                              loom_rewriter_t* rewriter) {
  const loom_op_t* producer =
      loom_buffer_length_origin(rewriter, op, loom_buffer_length_buffer(op));
  if (!producer) {
    return iree_ok_status();
  }
  loom_value_id_t length;
  if (loom_buffer_from_address_isa(producer)) {
    length = loom_buffer_from_address_byte_length(producer);
  } else if (loom_buffer_alloca_isa(producer)) {
    length = loom_buffer_alloca_byte_length(producer);
  } else if (loom_scf_select_isa(producer)) {
    const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
    loom_builder_set_before(&rewriter->builder, op);
    IREE_RETURN_IF_ERROR(loom_buffer_project_selected_length(
        rewriter, producer, op->location, &length));
    IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
        rewriter, op, &length, 1, checkpoint));
  } else {
    return iree_ok_status();
  }
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &length, 1);
}

iree_status_t loom_buffer_distance_canonicalize(loom_op_t* op,
                                                loom_rewriter_t* rewriter) {
  const loom_value_id_t lhs = loom_buffer_distance_lhs(op);
  const loom_value_id_t rhs = loom_buffer_distance_rhs(op);
  // Allocation provenance alone does not establish a common byte origin.
  // The identity solver retains exact aliases through refinements and CFGs.
  if (loom_rewriter_value_identity(rewriter, lhs) !=
      loom_rewriter_value_identity(rewriter, rhs)) {
    loom_value_fact_buffer_reference_t left = {0};
    loom_value_fact_buffer_reference_t right = {0};
    const loom_fact_context_t* context =
        rewriter->fact_table ? &rewriter->fact_table->context : NULL;
    if (!loom_value_facts_query_buffer_reference(
            context, loom_rewriter_value_facts(rewriter, lhs), &left) ||
        !loom_value_facts_query_buffer_reference(
            context, loom_rewriter_value_facts(rewriter, rhs), &right)) {
      return iree_ok_status();
    }
    const bool both_null =
        left.nullability == LOOM_VALUE_FACT_REFERENCE_NULLABILITY_NULL &&
        right.nullability == LOOM_VALUE_FACT_REFERENCE_NULLABILITY_NULL;
    const bool same_origin =
        loom_rewriter_value_identity(rewriter,
                                     loom_value_fact_reference_resolve(
                                         left.byte_origin_value_id, lhs)) ==
        loom_rewriter_value_identity(
            rewriter,
            loom_value_fact_reference_resolve(right.byte_origin_value_id, rhs));
    if (!both_null && !same_origin) {
      return iree_ok_status();
    }
  }
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  const loom_type_t result_type = loom_module_value_type(
      rewriter->builder.module, loom_buffer_distance_result(op));
  const loom_type_t integer_type =
      loom_scalar_type_bitwidth(loom_type_element_type(result_type)) < 32
          ? loom_type_scalar(LOOM_SCALAR_TYPE_I32)
          : result_type;
  const loom_value_id_t left_position = loom_buffer_distance_lhs_offset(op);
  const loom_value_id_t right_position = loom_buffer_distance_rhs_offset(op);
  loom_op_t* left = NULL;
  loom_op_t* right = NULL;
  loom_op_t* difference = NULL;
  IREE_RETURN_IF_ERROR(loom_index_cast_build(
      &rewriter->builder, left_position,
      loom_module_value_type(rewriter->builder.module, left_position),
      integer_type, op->location, &left));
  IREE_RETURN_IF_ERROR(loom_index_cast_build(
      &rewriter->builder, right_position,
      loom_module_value_type(rewriter->builder.module, right_position),
      integer_type, op->location, &right));
  IREE_RETURN_IF_ERROR(loom_scalar_subi_build(
      &rewriter->builder, 0, loom_index_cast_result(left),
      loom_index_cast_result(right), integer_type, op->location, &difference));
  // The distance must fit its result type. Individual positions need not:
  // narrowing their low bits before subtraction preserves that difference.
  loom_value_id_t replacement = loom_scalar_subi_result(difference);
  if (!loom_type_equal(result_type, integer_type)) {
    loom_op_t* narrowed = NULL;
    IREE_RETURN_IF_ERROR(
        loom_scalar_trunci_build(&rewriter->builder, replacement, integer_type,
                                 result_type, op->location, &narrowed));
    replacement = loom_scalar_trunci_result(narrowed);
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement,
                                                  1);
}

iree_status_t loom_buffer_compare_address_canonicalize(
    loom_op_t* op, loom_rewriter_t* rewriter) {
  // Exact value identity establishes the same byte origin. Sharing an
  // allocation or alias scope alone does not establish that origin.
  if (loom_rewriter_value_identity(rewriter,
                                   loom_buffer_compare_address_lhs(op)) !=
      loom_rewriter_value_identity(rewriter,
                                   loom_buffer_compare_address_rhs(op))) {
    const loom_value_id_t left_offset =
        loom_buffer_compare_address_lhs_offset(op);
    const loom_value_id_t right_offset =
        loom_buffer_compare_address_rhs_offset(op);
    int64_t constant = 0;
    if (loom_rewriter_value_identity(rewriter, left_offset) !=
            loom_rewriter_value_identity(rewriter, right_offset) ||
        (loom_value_facts_as_exact_i64(
             loom_rewriter_value_facts(rewriter, left_offset), &constant) &&
         constant == 0)) {
      return iree_ok_status();
    }
    // Equal displacements cancel without establishing whether the two origins
    // alias. Valid positions cannot overflow the target's address space.
    loom_builder_set_before(&rewriter->builder, op);
    loom_op_t* zero = NULL;
    IREE_RETURN_IF_ERROR(loom_index_constant_build(
        &rewriter->builder, loom_attr_i64(0),
        loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET), op->location, &zero));
    const loom_value_id_t origin = loom_index_constant_result(zero);
    const loom_value_id_t operands[] = {
        loom_buffer_compare_address_lhs(op), origin,
        loom_buffer_compare_address_rhs(op), origin};
    return loom_rewriter_set_operands(rewriter, op, operands);
  }
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  const bool equal = loom_buffer_compare_address_predicate(op) ==
                     LOOM_BUFFER_COMPARE_ADDRESS_PREDICATE_EQ;
  const loom_value_id_t left_position =
      loom_buffer_compare_address_lhs_offset(op);
  const loom_value_id_t right_position =
      loom_buffer_compare_address_rhs_offset(op);
  const loom_type_t left_type =
      loom_module_value_type(rewriter->builder.module, left_position);
  const loom_type_t right_type =
      loom_module_value_type(rewriter->builder.module, right_position);
  loom_op_t* comparison = NULL;
  if (loom_type_equal(left_type, right_type)) {
    IREE_RETURN_IF_ERROR(loom_index_cmp_build(
        &rewriter->builder,
        equal ? LOOM_INDEX_CMP_PREDICATE_EQ : LOOM_INDEX_CMP_PREDICATE_NE,
        left_position, right_position, op->location, &comparison));
  } else {
    // Neither target-selected domain necessarily contains the other. Both
    // source fact domains fit i64, including negative signed positions.
    const loom_type_t integer_type = loom_type_scalar(LOOM_SCALAR_TYPE_I64);
    loom_op_t* left = NULL;
    loom_op_t* right = NULL;
    IREE_RETURN_IF_ERROR(
        loom_index_cast_build(&rewriter->builder, left_position, left_type,
                              integer_type, op->location, &left));
    IREE_RETURN_IF_ERROR(
        loom_index_cast_build(&rewriter->builder, right_position, right_type,
                              integer_type, op->location, &right));
    IREE_RETURN_IF_ERROR(loom_scalar_cmpi_build(
        &rewriter->builder,
        equal ? LOOM_SCALAR_CMPI_PREDICATE_EQ : LOOM_SCALAR_CMPI_PREDICATE_NE,
        loom_index_cast_result(left), loom_index_cast_result(right),
        op->location, &comparison));
  }
  const loom_value_id_t replacement = loom_op_const_results(comparison)[0];
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &replacement, 1, checkpoint));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement,
                                                  1);
}
