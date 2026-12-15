// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/internal/math.h"
#include "loom/codegen/low/lower/rule_match.h"
#include "loom/codegen/low/lower/rule_source_memory.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"

void loom_low_lower_rule_source_memory_state_initialize(
    const loom_op_t* source_op,
    loom_low_source_memory_access_plan_t* access_plan_storage,
    loom_low_lower_rule_source_memory_state_t* out_state) {
  *out_state = (loom_low_lower_rule_source_memory_state_t){
      .source_op = source_op,
      .access_plan = access_plan_storage,
  };
}

static iree_status_t loom_low_lower_rule_source_memory_state_resolve(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_op_t* source_op,
    loom_low_lower_rule_source_memory_state_t* state,
    const loom_low_source_memory_access_plan_t** out_access) {
  IREE_ASSERT_EQ(state->source_op, source_op);
  if (!state->plan_attempted) {
    const loom_view_region_table_t* view_regions = match_context->view_regions;
    if (view_regions == NULL && match_context->function_analysis.fn != NULL) {
      loom_local_value_domain_t* value_domain = NULL;
      IREE_RETURN_IF_ERROR(match_context->function_analysis.fn(
          match_context->function_analysis.user_data, &value_domain,
          &view_regions));
    }
    state->plan_attempted = true;
    if (view_regions != NULL) {
      IREE_ASSERT(state->access_plan != NULL);
      if (state->retained_access != NULL) {
        *state->access_plan = *state->retained_access;
        state->plan_available = true;
      } else {
        state->plan_available = loom_low_source_memory_access_plan_build(
            view_regions, source_op, state->axis_byte_strides,
            state->access_plan, &state->diagnostic);
      }
      if (state->plan_available &&
          match_context->source_memory_root_byte_offset.fn != NULL) {
        const uint64_t root_byte_offset =
            match_context->source_memory_root_byte_offset.fn(
                match_context->source_memory_root_byte_offset.user_data,
                state->access_plan);
        state->plan_available =
            loom_low_source_memory_access_plan_include_root_byte_offset(
                state->access_plan, root_byte_offset);
      }
    }
  }
  *out_access = state->plan_available ? state->access_plan : NULL;
  return iree_ok_status();
}

iree_status_t loom_low_lower_rule_source_memory_minimum_alignment(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_op_t* source_op, uint32_t* out_alignment) {
  loom_low_lower_rule_source_memory_state_t* state =
      match_context->source_memory_state;
  IREE_ASSERT(state != NULL);
  const loom_low_source_memory_access_plan_t* access = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_rule_source_memory_state_resolve(
      match_context, source_op, state, &access));
  *out_alignment = access != NULL ? access->minimum_alignment : 0;
  return iree_ok_status();
}

bool loom_low_lower_rule_memory_space_matches(
    loom_low_lower_memory_space_mask_t memory_space_mask,
    loom_value_fact_memory_space_t memory_space) {
  switch (memory_space) {
    case LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN:
      return iree_any_bit_set(memory_space_mask,
                              LOOM_LOW_LOWER_MEMORY_SPACE_UNKNOWN);
    case LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL:
      return iree_any_bit_set(memory_space_mask,
                              LOOM_LOW_LOWER_MEMORY_SPACE_GLOBAL);
    case LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP:
      return iree_any_bit_set(memory_space_mask,
                              LOOM_LOW_LOWER_MEMORY_SPACE_WORKGROUP);
    case LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE:
      return iree_any_bit_set(memory_space_mask,
                              LOOM_LOW_LOWER_MEMORY_SPACE_PRIVATE);
    case LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT:
      return iree_any_bit_set(memory_space_mask,
                              LOOM_LOW_LOWER_MEMORY_SPACE_CONSTANT);
    case LOOM_VALUE_FACT_MEMORY_SPACE_HOST:
      return iree_any_bit_set(memory_space_mask,
                              LOOM_LOW_LOWER_MEMORY_SPACE_HOST);
    case LOOM_VALUE_FACT_MEMORY_SPACE_DESCRIPTOR:
      return iree_any_bit_set(memory_space_mask,
                              LOOM_LOW_LOWER_MEMORY_SPACE_DESCRIPTOR);
    case LOOM_VALUE_FACT_MEMORY_SPACE_GENERIC:
      return iree_any_bit_set(memory_space_mask,
                              LOOM_LOW_LOWER_MEMORY_SPACE_GENERIC);
    default:
      return false;
  }
}

static bool loom_low_lower_rule_source_memory_dynamic_index_source_matches(
    loom_low_source_memory_dynamic_index_source_t required_source,
    loom_low_source_memory_dynamic_index_source_t actual_source) {
  if (required_source == LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_VALUE) {
    return actual_source == LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_VALUE ||
           actual_source ==
               LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_WORKITEM_ID ||
           actual_source ==
               LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_WORKGROUP_ID;
  }
  return actual_source == required_source;
}

static loom_low_source_memory_rejection_reason_t
loom_low_lower_rule_source_memory_dynamic_terms_rejection_reason(
    const loom_low_lower_source_memory_t* source_memory,
    const loom_low_lower_source_memory_shape_t* source_memory_shape,
    const loom_low_source_memory_access_plan_t* access) {
  if (source_memory->dynamic_term_count ==
      LOOM_LOW_LOWER_SOURCE_MEMORY_DYNAMIC_TERM_COUNT_ANY) {
    return access->dynamic_term_count <
                   source_memory->dynamic_term_count_minimum
               ? LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_INDEX_COUNT
               : LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_COUNT;
  }
  if (access->dynamic_term_count != source_memory->dynamic_term_count) {
    return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_INDEX_COUNT;
  }
  if (source_memory->dynamic_term_count == 0) {
    return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_COUNT;
  }
  const bool any_byte_stride = iree_any_bit_set(
      source_memory->flags,
      LOOM_LOW_LOWER_SOURCE_MEMORY_FLAG_DYNAMIC_BYTE_STRIDE_ANY);
  const bool allow_dynamic_stride_values =
      iree_any_bit_set(source_memory->flags,
                       LOOM_LOW_LOWER_SOURCE_MEMORY_FLAG_DYNAMIC_STRIDE_VALUES);
  for (uint8_t i = 0; i < access->dynamic_term_count; ++i) {
    const loom_low_source_memory_dynamic_term_t* term =
        &access->dynamic_terms[i];
    if (!allow_dynamic_stride_values && term->stride_value_count != 0) {
      return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_STRIDE_VALUES;
    }
    if (!loom_low_lower_rule_source_memory_dynamic_index_source_matches(
            source_memory->dynamic_index_source, term->source)) {
      return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_INDEX_SOURCE;
    }
    if (!any_byte_stride &&
        term->byte_stride != source_memory_shape->dynamic_byte_stride) {
      return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_STRIDE;
    }
  }
  return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_COUNT;
}

static bool loom_low_lower_rule_source_memory_root_matches(
    const loom_module_t* module,
    const loom_low_lower_source_memory_t* source_memory,
    const loom_low_source_memory_access_plan_t* access) {
  switch (source_memory->root_kind) {
    case LOOM_LOW_LOWER_SOURCE_MEMORY_ROOT_ANY:
      return true;
    case LOOM_LOW_LOWER_SOURCE_MEMORY_ROOT_BLOCK_ARGUMENT:
      return loom_low_source_memory_value_is_block_argument(
          module, access->byte_origin_value_id);
    case LOOM_LOW_LOWER_SOURCE_MEMORY_ROOT_ALLOCA: {
      const loom_value_t* root =
          loom_module_value(module, access->byte_origin_value_id);
      return !loom_value_is_block_arg(root) &&
             loom_op_vtable_result_is_frame_owned(
                 loom_op_vtable(module, loom_value_def_op(root)),
                 loom_value_def_index(root));
    }
    default:
      return false;
  }
}

static loom_low_source_memory_rejection_reason_t
loom_low_lower_rule_source_memory_layout_rejection_reason(
    const loom_low_lower_source_memory_t* source_memory,
    const loom_low_source_memory_access_plan_t* access) {
  switch (source_memory->address_layout) {
    case LOOM_LOW_LOWER_SOURCE_MEMORY_ADDRESS_LAYOUT_ANY:
      return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_COUNT;
    case LOOM_LOW_LOWER_SOURCE_MEMORY_ADDRESS_LAYOUT_COMPACT_ROW_MAJOR:
      return access->address_layout ==
                     LOOM_LOW_SOURCE_MEMORY_ADDRESS_LAYOUT_COMPACT_ROW_MAJOR
                 ? LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_COUNT
                 : LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ADDRESS_LAYOUT;
    case LOOM_LOW_LOWER_SOURCE_MEMORY_ADDRESS_LAYOUT_ROW_MAJOR:
    case LOOM_LOW_LOWER_SOURCE_MEMORY_ADDRESS_LAYOUT_COLUMN_MAJOR: {
      if (access->view_rank != 2 || access->axis_byte_strides == NULL) {
        return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ADDRESS_LAYOUT;
      }
      const uint8_t leading_axis =
          source_memory->address_layout ==
                  LOOM_LOW_LOWER_SOURCE_MEMORY_ADDRESS_LAYOUT_ROW_MAJOR
              ? 0
              : 1;
      const loom_low_source_memory_axis_byte_stride_t* contiguous =
          &access->axis_byte_strides[1 - leading_axis];
      const loom_low_source_memory_axis_byte_stride_t* leading =
          &access->axis_byte_strides[leading_axis];
      if (contiguous->kind != LOOM_LOW_SOURCE_MEMORY_AXIS_BYTE_STRIDE_STATIC ||
          contiguous->static_byte_coefficient != access->element_byte_count ||
          (leading->kind != LOOM_LOW_SOURCE_MEMORY_AXIS_BYTE_STRIDE_STATIC &&
           leading->kind != LOOM_LOW_SOURCE_MEMORY_AXIS_BYTE_STRIDE_DYNAMIC)) {
        return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ADDRESS_LAYOUT;
      }
      const int64_t minimum_stride =
          access->operation_kind == LOOM_LOW_SOURCE_MEMORY_OPERATION_LOAD
              ? 0
              : access->element_byte_count;
      if (leading->byte_facts.range_lo < minimum_stride ||
          (source_memory->minimum_alignment != 0 &&
           !loom_value_facts_divisible_by(leading->byte_facts,
                                          source_memory->minimum_alignment))) {
        return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ELEMENT_STRIDE;
      }
      const uint8_t bit_count =
          source_memory->element_stride_unsigned_bit_count;
      if (bit_count != 0 &&
          (uint64_t)leading->byte_facts.range_hi / access->element_byte_count >
              (UINT64_MAX >> (64 - bit_count))) {
        return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ELEMENT_STRIDE;
      }
      return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_COUNT;
    }
  }
  IREE_CHECK_UNREACHABLE("generated source memory address layout");
  return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ADDRESS_LAYOUT;
}

static bool loom_low_lower_rule_source_memory_byte_offset_matches(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_low_lower_source_memory_t* source_memory,
    const loom_low_source_memory_access_plan_t* access) {
  const uint8_t complete_bit_count = source_memory->byte_offset_bit_count;
  const uint8_t dynamic_bit_count =
      source_memory->dynamic_offset_unsigned_bit_count;
  if (complete_bit_count == 0 && dynamic_bit_count == 0) {
    return true;
  }
  const loom_target_snapshot_t* snapshot = match_context->bundle->snapshot;
  const uint32_t address_bitwidth =
      iree_max(snapshot->offset_bitwidth,
               loom_target_snapshot_maximum_index_bitwidth(snapshot));
  // A full address carrier implements the target's arithmetic, including
  // overflow. Only a narrower instruction form needs a range proof.
  const bool needs_complete_range =
      complete_bit_count != 0 && complete_bit_count < address_bitwidth;
  if (!needs_complete_range && dynamic_bit_count == 0) {
    return true;
  }
  loom_value_facts_t byte_facts = loom_low_source_memory_dynamic_offset_facts(
      access, access->static_byte_offset);
  if (needs_complete_range) {
    const int64_t minimum = -(INT64_C(1) << (complete_bit_count - 1));
    const int64_t maximum = (int64_t)(UINT64_MAX >> (64 - complete_bit_count));
    if (byte_facts.range_lo < minimum || byte_facts.range_hi > maximum) {
      return false;
    }
  }
  if (dynamic_bit_count == 0) {
    return true;
  }
  const loom_value_facts_t bias = loom_value_facts_exact_i64(
      loom_low_lower_rule_source_memory_static_byte_offset(source_memory,
                                                           access));
  loom_value_facts_subi(&byte_facts, &bias, &byte_facts);
  return loom_value_facts_fit_unsigned_bit_count(byte_facts, dynamic_bit_count);
}

static bool loom_low_lower_rule_source_memory_address_input_matches(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_low_lower_source_memory_address_materializer_t*
        address_materializer,
    loom_value_id_t source_value_id) {
  const loom_type_t source_type =
      loom_module_value_type(match_context->module, source_value_id);
  const loom_scalar_type_t scalar_type = loom_type_element_type(source_type);
  if (loom_scalar_type_is_integer(scalar_type)) {
    const loom_low_lower_source_memory_integer_conversion_t* conversion =
        &address_materializer
             ->integer_conversions[scalar_type - LOOM_SCALAR_TYPE_I1];
    return conversion->descriptor_ref != LOOM_LOW_LOWER_DESCRIPTOR_REF_NONE &&
           (conversion->required_features & ~match_context->feature_bits) == 0;
  }
  if (scalar_type == LOOM_SCALAR_TYPE_INDEX) {
    // A single-carrier target realizes every index in its native carrier.
    // Targets with a wider carrier must also provide its numeric conversion.
    const loom_target_snapshot_t* snapshot = match_context->bundle->snapshot;
    if (loom_target_snapshot_maximum_index_bitwidth(snapshot) ==
        snapshot->index_bitwidth) {
      return true;
    }
    const loom_value_facts_t facts = loom_value_fact_table_lookup(
        match_context->fact_table, source_value_id);
    if (loom_value_facts_fit_signed_bit_count(
            facts, (uint8_t)match_context->bundle->snapshot->index_bitwidth)) {
      return true;
    }
    const loom_low_lower_source_memory_integer_conversion_t* wide =
        &address_materializer
             ->integer_conversions[LOOM_SCALAR_TYPE_I64 - LOOM_SCALAR_TYPE_I1];
    return loom_target_snapshot_maximum_index_bitwidth(
               match_context->bundle->snapshot) == 64 &&
           wide->descriptor_ref != LOOM_LOW_LOWER_DESCRIPTOR_REF_NONE &&
           (wide->required_features & ~match_context->feature_bits) == 0;
  }
  if (address_materializer->coordinate_type ==
      LOOM_LOW_LOWER_SOURCE_MEMORY_ADDRESS_COORDINATE_INDEX) {
    return false;
  }
  IREE_ASSERT_EQ(address_materializer->coordinate_type,
                 LOOM_LOW_LOWER_SOURCE_MEMORY_ADDRESS_COORDINATE_OFFSET);
  return scalar_type == LOOM_SCALAR_TYPE_OFFSET;
}

static bool loom_low_lower_rule_source_memory_address_facts_fit_byte_range(
    loom_value_facts_t facts, int64_t minimum_byte_offset,
    int64_t maximum_byte_offset) {
  return !loom_value_facts_is_float(facts) &&
         facts.range_lo >= minimum_byte_offset &&
         facts.range_hi <= maximum_byte_offset;
}

static bool loom_low_lower_rule_emit_materializes_source_memory_address(
    const loom_low_lower_rule_set_t* rule_set,
    const loom_low_lower_emit_t* emit) {
  for (uint16_t operand_ordinal = 0; operand_ordinal < emit->operand_ref_count;
       ++operand_ordinal) {
    const uint16_t value_ref_index =
        (uint16_t)(emit->operand_ref_start + operand_ordinal);
    const uint8_t kind = rule_set->value_refs[value_ref_index].kind;
    if (kind == LOOM_LOW_LOWER_VALUE_REF_SOURCE_MEMORY_ADDRESS ||
        kind == LOOM_LOW_LOWER_VALUE_REF_SOURCE_MEMORY_ELEMENT_STRIDE) {
      return true;
    }
  }
  return false;
}

static bool loom_low_lower_rule_source_memory_reject(
    const loom_low_lower_source_memory_diagnostics_t* diagnostics,
    loom_low_source_memory_rejection_reason_t reason,
    uint16_t* out_diagnostic_index) {
  if (out_diagnostic_index != NULL) {
    *out_diagnostic_index = diagnostics->rejection_diagnostic_indices[reason];
  }
  return false;
}

static bool loom_low_lower_rule_source_memory_address_matches(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_low_lower_rule_set_t* rule_set,
    const loom_low_lower_emit_t* emit,
    const loom_low_lower_source_memory_t* source_memory,
    const loom_low_lower_source_memory_diagnostics_t* diagnostics,
    const loom_low_source_memory_access_plan_t* access,
    uint16_t* out_diagnostic_index) {
  if (!loom_low_lower_rule_source_memory_byte_offset_matches(
          match_context, source_memory, access)) {
    return loom_low_lower_rule_source_memory_reject(
        diagnostics, LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_BYTE_OFFSET_WIDTH,
        out_diagnostic_index);
  }
  if (!loom_low_lower_rule_emit_materializes_source_memory_address(rule_set,
                                                                   emit)) {
    return true;
  }
  const loom_low_lower_source_memory_address_materializer_t*
      address_materializer =
          loom_low_lower_rule_set_source_memory_address_materializer(
              rule_set, source_memory);

  const int64_t coordinate_unit_byte_count =
      address_materializer->coordinate_unit_byte_count;
  int64_t minimum_byte_offset = 0;
  int64_t maximum_byte_offset = 0;
  if (coordinate_unit_byte_count <= 0 ||
      !iree_checked_mul_i64(address_materializer->coordinate_minimum,
                            coordinate_unit_byte_count, &minimum_byte_offset) ||
      !iree_checked_mul_i64(address_materializer->coordinate_maximum,
                            coordinate_unit_byte_count, &maximum_byte_offset) ||
      access->static_byte_offset % coordinate_unit_byte_count != 0) {
    return loom_low_lower_rule_source_memory_reject(
        diagnostics,
        LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ADDRESS_MATERIALIZATION,
        out_diagnostic_index);
  }

  const loom_value_facts_t complete_byte_facts =
      loom_low_source_memory_dynamic_offset_facts(access,
                                                  access->static_byte_offset);
  if (!loom_low_lower_rule_source_memory_address_facts_fit_byte_range(
          complete_byte_facts, minimum_byte_offset, maximum_byte_offset)) {
    return loom_low_lower_rule_source_memory_reject(
        diagnostics,
        LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ADDRESS_MATERIALIZATION,
        out_diagnostic_index);
  }

  if (address_materializer->base_kind ==
          LOOM_LOW_LOWER_SOURCE_MEMORY_ADDRESS_BASE_VIEW &&
      loom_low_source_memory_access_base_view_value_id(access) ==
          LOOM_VALUE_ID_INVALID) {
    return loom_low_lower_rule_source_memory_reject(
        diagnostics,
        LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ADDRESS_MATERIALIZATION,
        out_diagnostic_index);
  }

  uint8_t first_canonical_term = 0;
  if (coordinate_unit_byte_count == 1 &&
      address_materializer->coordinate_type ==
          LOOM_LOW_LOWER_SOURCE_MEMORY_ADDRESS_COORDINATE_OFFSET &&
      access->dynamic_view_base_term_count != 0 &&
      access->dynamic_view_base_value_id != LOOM_VALUE_ID_INVALID) {
    if (!loom_low_lower_rule_source_memory_address_input_matches(
            match_context, address_materializer,
            access->dynamic_view_base_value_id)) {
      return loom_low_lower_rule_source_memory_reject(
          diagnostics,
          LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ADDRESS_MATERIALIZATION,
          out_diagnostic_index);
    }
    first_canonical_term = access->dynamic_view_base_term_count;
  }
  for (uint8_t term_ordinal = first_canonical_term;
       term_ordinal < access->dynamic_term_count; ++term_ordinal) {
    const loom_low_source_memory_dynamic_term_t* term =
        &access->dynamic_terms[term_ordinal];
    // Components may be negative or wrap the arithmetic carrier. A narrower
    // coordinate range constrains the complete address, not each summand.
    if (term->byte_stride % coordinate_unit_byte_count != 0 ||
        !loom_low_lower_rule_source_memory_address_input_matches(
            match_context, address_materializer, term->index)) {
      return loom_low_lower_rule_source_memory_reject(
          diagnostics,
          LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ADDRESS_MATERIALIZATION,
          out_diagnostic_index);
    }
    for (uint8_t stride_ordinal = 0; stride_ordinal < term->stride_value_count;
         ++stride_ordinal) {
      if (!loom_low_lower_rule_source_memory_address_input_matches(
              match_context, address_materializer,
              term->stride_values[stride_ordinal])) {
        return loom_low_lower_rule_source_memory_reject(
            diagnostics,
            LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ADDRESS_MATERIALIZATION,
            out_diagnostic_index);
      }
    }
  }
  for (uint16_t i = 0; i < emit->operand_ref_count; ++i) {
    const loom_low_lower_value_ref_t* value_ref =
        &rule_set->value_refs[emit->operand_ref_start + i];
    if (value_ref->kind !=
        LOOM_LOW_LOWER_VALUE_REF_SOURCE_MEMORY_ELEMENT_STRIDE) {
      continue;
    }
    const loom_low_source_memory_axis_byte_stride_t* stride =
        &access->axis_byte_strides[value_ref->index];
    for (uint8_t factor = 0; factor < stride->dynamic_factor_count; ++factor) {
      if (!loom_low_lower_rule_source_memory_address_input_matches(
              match_context, address_materializer,
              stride->dynamic_factors[factor])) {
        return loom_low_lower_rule_source_memory_reject(
            diagnostics,
            LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ADDRESS_MATERIALIZATION,
            out_diagnostic_index);
      }
    }
  }
  return true;
}

static loom_low_source_memory_rejection_reason_t
loom_low_lower_rule_source_memory_rejection_reason(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_low_lower_source_memory_t* source_memory,
    const loom_low_lower_source_memory_shape_t* source_memory_shape,
    const loom_low_source_memory_access_plan_t* access) {
  if (access->operation_kind != source_memory->operation_kind) {
    return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_OPERATION_KIND;
  }
  if (access->byte_origin_value_id == LOOM_VALUE_ID_INVALID) {
    return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ROOT_VALUE;
  }
  if (!loom_low_lower_rule_source_memory_root_matches(match_context->module,
                                                      source_memory, access)) {
    return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ROOT_KIND;
  }
  if (!loom_low_lower_rule_memory_space_matches(
          source_memory->memory_space_mask, access->memory_space)) {
    return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_MEMORY_SPACE;
  }
  if (access->element_byte_count != source_memory->element_byte_count) {
    return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ELEMENT_BYTE_COUNT;
  }
  const uint32_t vector_lane_count =
      loom_target_contract_query_vector_lane_count(
          match_context->vector_lane_projection, access->vector_lane_count);
  if (source_memory->vector_lane_count != 0 &&
      vector_lane_count != source_memory->vector_lane_count) {
    return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VECTOR_LANE_COUNT;
  }
  if (vector_lane_count > 1 &&
      access->vector_lane_byte_stride !=
          source_memory_shape->vector_lane_byte_stride) {
    return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VECTOR_LANE_BYTE_STRIDE;
  }
  // Alignment is an access-safety constraint shared by every address recipe.
  // Diagnose it before recipe-specific offset ranges so an alternate
  // materializer cannot hide a known under-aligned access.
  if (source_memory->minimum_alignment != 0 &&
      access->minimum_alignment < source_memory->minimum_alignment) {
    return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_MINIMUM_ALIGNMENT;
  }
  if (source_memory->shared_displacement_bit_count) {
    if (!access->minimum_shared_displacement_bits ||
        access->minimum_shared_displacement_bits >
            source_memory->shared_displacement_bit_count) {
      return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_STATIC_OFFSET;
    }
    // The center of an aligned window fits the same signed carrier as
    // its members. Complete-address range checks still apply independently.
    const int64_t residual =
        loom_low_lower_rule_source_memory_residual_byte_offset(source_memory,
                                                               access);
    const int64_t maximum =
        (int64_t)(INT64_MAX >> (64 - source_memory->byte_offset_bit_count));
    if (residual < -maximum - 1 || residual > maximum) {
      return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_BYTE_OFFSET_WIDTH;
    }
  }
  const int64_t static_byte_offset =
      loom_low_lower_rule_source_memory_static_byte_offset(source_memory,
                                                           access);
  if (static_byte_offset < source_memory_shape->static_byte_offset_minimum ||
      static_byte_offset > source_memory_shape->static_byte_offset_maximum ||
      (static_byte_offset & source_memory->static_byte_offset_mask) != 0) {
    return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_STATIC_OFFSET;
  }
  if (!iree_any_bit_set(source_memory->flags,
                        LOOM_LOW_LOWER_SOURCE_MEMORY_FLAG_CACHE_POLICY_ANY) &&
      access->cache_policy.build_flags !=
          source_memory->cache_policy_build_flags) {
    return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_CACHE_POLICY;
  }
  if (iree_any_bit_set(
          source_memory->flags,
          LOOM_LOW_LOWER_SOURCE_MEMORY_FLAG_PRESERVE_SOURCE_INDEX) &&
      (access->source_index_static_offset_extracted ||
       access->source_index_byte_stride != access->element_byte_count)) {
    return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_SOURCE_INDEX_PRESERVATION;
  }
  if (source_memory->dynamic_view_base_term_count !=
          LOOM_LOW_LOWER_SOURCE_MEMORY_DYNAMIC_VIEW_BASE_TERM_COUNT_ANY &&
      access->dynamic_view_base_term_count !=
          source_memory->dynamic_view_base_term_count) {
    return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_VIEW_BASE_TERM_COUNT;
  }
  const loom_low_source_memory_rejection_reason_t dynamic_terms_reason =
      loom_low_lower_rule_source_memory_dynamic_terms_rejection_reason(
          source_memory, source_memory_shape, access);
  if (dynamic_terms_reason != LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_COUNT) {
    return dynamic_terms_reason;
  }
  const loom_low_source_memory_rejection_reason_t layout_reason =
      loom_low_lower_rule_source_memory_layout_rejection_reason(source_memory,
                                                                access);
  if (layout_reason != LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_COUNT) {
    return layout_reason;
  }
  if (iree_any_bit_set(source_memory->flags,
                       LOOM_LOW_LOWER_SOURCE_MEMORY_FLAG_SUBGROUP_UNIFORM) &&
      loom_low_source_memory_access_uniform_scope(access) <
          LOOM_VALUE_FACT_UNIFORM_SCOPE_SUBGROUP) {
    return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_UNIFORMITY;
  }
  return LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_COUNT;
}

bool loom_low_lower_rule_source_memory_matches(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_low_lower_source_memory_t* source_memory,
    const loom_low_lower_source_memory_shape_t* source_memory_shape,
    const loom_low_lower_source_memory_diagnostics_t* diagnostics,
    const loom_low_source_memory_access_plan_t* access,
    loom_low_source_memory_access_rejection_flags_t access_rejection_bits,
    uint16_t* out_diagnostic_index) {
  const loom_low_source_memory_rejection_reason_t reason =
      access == NULL
          ? loom_low_source_memory_access_rejection_reason(
                access_rejection_bits)
          : loom_low_lower_rule_source_memory_rejection_reason(
                match_context, source_memory, source_memory_shape, access);
  if (reason == LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_COUNT) {
    return true;
  }
  return loom_low_lower_rule_source_memory_reject(diagnostics, reason,
                                                  out_diagnostic_index);
}

iree_status_t loom_low_lower_rule_source_memory_emits_match(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_low_lower_rule_set_t* rule_set, const loom_op_t* source_op,
    const loom_low_lower_rule_t* rule,
    loom_low_lower_rule_source_memory_match_t* out_match) {
  loom_low_lower_rule_source_memory_match_t match = {
      .has_source_memory = false,
      .constraints_compatible = false,
      .all_emits_match = true,
      .diagnostic_index = LOOM_LOW_LOWER_DIAGNOSTIC_NONE,
  };
  loom_low_lower_rule_source_memory_state_t* state =
      match_context->source_memory_state;
  const loom_low_source_memory_access_plan_t* source_memory_access = NULL;
  bool all_constraints_compatible = true;
  for (uint16_t i = 0; i < rule->emit_count; ++i) {
    const uint16_t emit_ref_index = (uint16_t)(rule->action.emit_start + i);
    const loom_low_lower_emit_t* emit =
        loom_low_lower_rule_set_emit_at(rule_set, emit_ref_index);
    if (emit->source_memory_ordinal == 0) {
      continue;
    }
    if (!match.has_source_memory) {
      IREE_ASSERT(state != NULL);
      IREE_RETURN_IF_ERROR(loom_low_lower_rule_source_memory_state_resolve(
          match_context, source_op, state, &source_memory_access));
    }
    match.has_source_memory = true;
    const uint16_t source_memory_index =
        (uint16_t)(emit->source_memory_ordinal - 1);
    const loom_low_lower_source_memory_t* source_memory =
        &rule_set->source_memories[source_memory_index];
    const loom_low_lower_source_memory_shape_t* source_memory_shape =
        &rule_set->source_memory_shapes[source_memory->shape_index];
    const loom_low_lower_source_memory_diagnostics_t* diagnostics =
        loom_low_lower_rule_set_source_memory_diagnostics(rule_set,
                                                          source_memory);
    uint16_t diagnostic_index = LOOM_LOW_LOWER_DIAGNOSTIC_NONE;
    if (!loom_low_lower_rule_source_memory_matches(
            match_context, source_memory, source_memory_shape, diagnostics,
            source_memory_access, state->diagnostic.rejection_bits,
            &diagnostic_index)) {
      all_constraints_compatible = false;
      match.all_emits_match = false;
    } else if (!loom_low_lower_rule_source_memory_address_matches(
                   match_context, rule_set, emit, source_memory, diagnostics,
                   source_memory_access, &diagnostic_index)) {
      match.all_emits_match = false;
    }
    if (!match.all_emits_match &&
        match.diagnostic_index == LOOM_LOW_LOWER_DIAGNOSTIC_NONE) {
      match.diagnostic_index = diagnostic_index;
    }
  }
  match.constraints_compatible =
      match.has_source_memory && all_constraints_compatible;
  *out_match = match;
  return iree_ok_status();
}
