// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/testing/descriptors_verify.h"

#include <inttypes.h>

static iree_status_t loom_low_verify_pointer_for_count(const void* pointer,
                                                       uint32_t count,
                                                       const char* table_name) {
  if (count != 0 && pointer == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor set table '%s' is required when "
                            "its count is non-zero",
                            table_name);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_span(uint32_t start, uint32_t count,
                                          uint32_t total_count,
                                          const char* table_name) {
  if (start > total_count || count > total_count - start) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "low descriptor set span [%" PRIu32 ", %" PRIu32
                            ") exceeds table '%s' count %" PRIu32,
                            start, start + count, table_name, total_count);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_operand_has_register_part(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_operand_t* operand, bool* out_has_register_part) {
  *out_has_register_part = false;
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      operand->reg_class_alt_start, operand->reg_class_alt_count,
      descriptor_set->reg_class_alt_count, "reg_class_alts"));
  for (uint16_t i = 0; i < operand->reg_class_alt_count; ++i) {
    const loom_low_reg_class_alt_t* alternative =
        &descriptor_set
             ->reg_class_alts[operand->reg_class_alt_start + (uint32_t)i];
    if (alternative->register_part_id != LOOM_LOW_REGISTER_PART_NONE) {
      *out_has_register_part = true;
      break;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_known_flags(uint16_t flags,
                                                 uint16_t known_mask,
                                                 const char* table_name,
                                                 uint32_t table_index) {
  const uint16_t unknown_flags = flags & (uint16_t)~known_mask;
  if (unknown_flags == 0) {
    return iree_ok_status();
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "low %s %" PRIu32
                          " has unknown generic flag bits 0x%04x",
                          table_name, table_index, (unsigned)unknown_flags);
}

static uint64_t loom_low_descriptor_bit_mask(uint16_t bit_count) {
  if (bit_count == 0) {
    return 0;
  }
  if (bit_count >= 64) {
    return UINT64_MAX;
  }
  return (UINT64_C(1) << bit_count) - 1;
}

static bool loom_low_signed_value_is_multiple(int64_t value,
                                              uint64_t multiple) {
  const uint64_t magnitude =
      value < 0 ? (uint64_t)(-(value + 1)) + 1 : (uint64_t)value;
  return magnitude % multiple == 0;
}

static iree_status_t loom_low_descriptor_set_string_impl(
    const loom_low_descriptor_set_t* descriptor_set,
    loom_string_ref_t string_ref, bool allow_none,
    iree_string_view_t* out_string) {
  *out_string = iree_string_view_empty();
  if (string_ref == LOOM_STRING_REF_NONE) {
    if (allow_none) {
      return iree_ok_status();
    }
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "required low descriptor string reference is NONE");
  }
  if (!loom_string_pool_contains(&descriptor_set->string_pool, string_ref)) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "low descriptor string reference 0x%08" PRIx32
        " exceeds string pool length %" PRIu32,
        string_ref,
        descriptor_set->string_pool.data_length[(string_ref >> 23) & 1]);
  }
  *out_string = loom_string_pool_get(&descriptor_set->string_pool, string_ref);
  return iree_ok_status();
}

static iree_status_t loom_low_verify_required_string(
    const loom_low_descriptor_set_t* descriptor_set,
    loom_string_ref_t string_ref, const char* field_name) {
  iree_string_view_t value = iree_string_view_empty();
  iree_status_t status = loom_low_descriptor_set_string_impl(
      descriptor_set, string_ref, /*allow_none=*/false, &value);
  if (!iree_status_is_ok(status)) {
    return iree_status_annotate_f(status, "invalid required string field '%s'",
                                  field_name);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_optional_string(
    const loom_low_descriptor_set_t* descriptor_set,
    loom_string_ref_t string_ref, const char* field_name) {
  iree_string_view_t value = iree_string_view_empty();
  iree_status_t status = loom_low_descriptor_set_string_impl(
      descriptor_set, string_ref, /*allow_none=*/true, &value);
  if (!iree_status_is_ok(status)) {
    return iree_status_annotate_f(status, "invalid optional string field '%s'",
                                  field_name);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_non_empty_required_string(
    const loom_low_descriptor_set_t* descriptor_set,
    loom_string_ref_t string_ref, const char* field_name,
    iree_string_view_t* out_value) {
  iree_string_view_t value = iree_string_view_empty();
  iree_status_t status = loom_low_descriptor_set_string_impl(
      descriptor_set, string_ref, /*allow_none=*/false, &value);
  if (!iree_status_is_ok(status)) {
    return iree_status_annotate_f(status, "invalid required string field '%s'",
                                  field_name);
  }
  if (iree_string_view_is_empty(value)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "required low descriptor string field '%s' is "
                            "empty",
                            field_name);
  }
  if (out_value != NULL) {
    *out_value = value;
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_stable_id_field(uint64_t actual_id,
                                                     iree_string_view_t key,
                                                     const char* field_name) {
  if (iree_string_view_is_empty(key)) {
    if (actual_id != LOOM_LOW_STABLE_ID_NONE) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low descriptor set %s must be NONE when its key is absent",
          field_name);
    }
    return iree_ok_status();
  }
  const uint64_t expected_id = loom_low_descriptor_stable_id_from_key(key);
  if (actual_id != expected_id) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low descriptor set %s 0x%016" PRIx64
        " does not match key-derived stable id 0x%016" PRIx64,
        field_name, actual_id, expected_id);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_schedule_model_tables_present(
    const loom_low_schedule_model_t* schedule_model) {
  if (schedule_model == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low schedule model is required");
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      schedule_model->schedule_classes,
      schedule_model->schedule_class_row_count, "schedule_classes"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      schedule_model->timing_events, schedule_model->timing_event_count,
      "timing_events"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      schedule_model->event_separations, schedule_model->event_separation_count,
      "event_separations"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      schedule_model->issue_uses, schedule_model->issue_use_count,
      "issue_uses"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      schedule_model->resources, schedule_model->resource_count, "resources"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      schedule_model->hazards, schedule_model->hazard_count, "hazards"));
  return loom_low_verify_pointer_for_count(schedule_model->pressure_deltas,
                                           schedule_model->pressure_delta_count,
                                           "pressure_deltas");
}

static iree_status_t loom_low_verify_tables_present(
    const loom_low_descriptor_set_t* descriptor_set) {
  if (descriptor_set->schedule_model_count == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor set has no schedule models");
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->descriptor_identities,
      descriptor_set->descriptor_identity_count, "descriptor_identities"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->descriptor_stable_ids,
      descriptor_set->descriptor_ordinal_count, "descriptor_stable_ids"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->descriptors, descriptor_set->descriptor_ordinal_count,
      "descriptors"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->descriptor_layouts,
      descriptor_set->descriptor_layout_count, "descriptor_layouts"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->descriptor_views,
      descriptor_set->descriptor_ordinal_count, "descriptor_views"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->descriptor_refs, descriptor_set->descriptor_ref_count,
      "descriptor_refs"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->asm_forms, descriptor_set->asm_form_count, "asm_forms"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->asm_native_mnemonic_string_refs,
      descriptor_set->asm_native_mnemonic_count,
      "asm_native_mnemonic_string_refs"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->asm_layouts, descriptor_set->asm_layout_count,
      "asm_layouts"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->asm_tied_results, descriptor_set->asm_tied_result_count,
      "asm_tied_results"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->asm_operand_segments,
      descriptor_set->asm_operand_segment_count, "asm_operand_segments"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->asm_result_types, descriptor_set->asm_result_type_count,
      "asm_result_types"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->asm_immediates, descriptor_set->asm_immediate_count,
      "asm_immediates"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->native_asm_values, descriptor_set->native_asm_value_count,
      "native_asm_values"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->operands, descriptor_set->operand_count, "operands"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->operand_indices, descriptor_set->operand_index_count,
      "operand_indices"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->immediates, descriptor_set->immediate_count,
      "immediates"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->immediate_encoding_slices,
      descriptor_set->immediate_encoding_slice_count,
      "immediate_encoding_slices"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->enum_domains, descriptor_set->enum_domain_count,
      "enum_domains"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->enum_values, descriptor_set->enum_value_count,
      "enum_values"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->effects, descriptor_set->effect_count, "effects"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->constraints, descriptor_set->constraint_count,
      "constraints"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->storage_leases, descriptor_set->storage_lease_count,
      "storage_leases"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->reg_classes, descriptor_set->reg_class_count,
      "reg_classes"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->physical_registers,
      descriptor_set->physical_register_count, "physical_registers"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->physical_register_candidate_ids,
      descriptor_set->physical_register_candidate_count,
      "physical_register_candidate_ids"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->physical_register_atomic_units,
      descriptor_set->physical_register_atomic_unit_count,
      "physical_register_atomic_units"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->physical_register_views,
      descriptor_set->physical_register_view_count, "physical_register_views"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->physical_register_view_unit_candidate_ordinals,
      descriptor_set->physical_register_view_unit_candidate_ordinal_count,
      "physical_register_view_unit_candidate_ordinals"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->register_parts, descriptor_set->register_part_count,
      "register_parts"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->reg_class_alts, descriptor_set->reg_class_alt_count,
      "reg_class_alts"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->schedule_class_name_string_refs,
      descriptor_set->schedule_class_count, "schedule_class_names"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->schedule_models, descriptor_set->schedule_model_count,
      "schedule_models"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->feature_mask_words,
      descriptor_set->feature_mask_word_count, "feature_mask_words"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->encoding_field_values,
      descriptor_set->encoding_field_value_count, "encoding_field_values"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->operand_forms, descriptor_set->operand_form_count,
      "operand_forms"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->operand_form_matches,
      descriptor_set->operand_form_match_count, "operand_form_matches"));
  IREE_RETURN_IF_ERROR(loom_low_verify_pointer_for_count(
      descriptor_set->operand_form_operand_indices,
      descriptor_set->operand_form_operand_index_count,
      "operand_form_operand_indices"));
  return iree_ok_status();
}

static iree_status_t loom_low_verify_descriptor_refs(
    const loom_low_descriptor_set_t* descriptor_set) {
  if (descriptor_set->descriptor_ref_count < descriptor_set->descriptor_count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low descriptor reference map count %" PRIu32
        " is smaller than available descriptor count %" PRIu32,
        descriptor_set->descriptor_ref_count, descriptor_set->descriptor_count);
  }
  uint64_t previous_id = LOOM_LOW_STABLE_ID_NONE;
  uint32_t visible_ref_count = 0;
  for (uint32_t i = 0; i < descriptor_set->descriptor_ref_count; ++i) {
    const uint32_t ordinal = descriptor_set->descriptor_refs[i];
    if (ordinal >= descriptor_set->descriptor_ref_count) {
      return iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "low descriptor reference %" PRIu32
          " points at descriptor ordinal "
          "%" PRIu32 " but backing storage has only %" PRIu32 " descriptors",
          i, ordinal, descriptor_set->descriptor_ref_count);
    }
    const uint64_t stable_id = loom_low_descriptor_stable_id(
        descriptor_set, &descriptor_set->descriptors[ordinal]);
    if (stable_id <= previous_id) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low descriptor reference map is not strictly sorted by stable ID "
          "at reference %" PRIu32,
          i);
    }
    visible_ref_count +=
        loom_low_descriptor_set_has_descriptor(descriptor_set, ordinal);
    previous_id = stable_id;
  }
  if (visible_ref_count != descriptor_set->descriptor_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor reference map exposes %" PRIu32
                            " of %" PRIu32 " visible descriptors",
                            visible_ref_count,
                            descriptor_set->descriptor_count);
  }
  return iree_ok_status();
}

static bool loom_low_operand_role_is_valid(loom_low_operand_role_t role) {
  switch (role) {
    case LOOM_LOW_OPERAND_ROLE_RESULT:
    case LOOM_LOW_OPERAND_ROLE_OPERAND:
    case LOOM_LOW_OPERAND_ROLE_OPERAND_RESULT:
    case LOOM_LOW_OPERAND_ROLE_PREDICATE:
    case LOOM_LOW_OPERAND_ROLE_RESOURCE:
    case LOOM_LOW_OPERAND_ROLE_IMPLICIT:
      return true;
    default:
      return false;
  }
}

static bool loom_low_operand_source_binding_is_valid(
    loom_low_operand_source_binding_t source_binding) {
  switch (source_binding) {
    case LOOM_LOW_OPERAND_SOURCE_BINDING_NONE:
    case LOOM_LOW_OPERAND_SOURCE_BINDING_LHS:
    case LOOM_LOW_OPERAND_SOURCE_BINDING_RHS:
    case LOOM_LOW_OPERAND_SOURCE_BINDING_ACCUMULATOR:
    case LOOM_LOW_OPERAND_SOURCE_BINDING_SPARSE_METADATA:
    case LOOM_LOW_OPERAND_SOURCE_BINDING_LHS_SCALE:
    case LOOM_LOW_OPERAND_SOURCE_BINDING_RHS_SCALE:
      return true;
    default:
      return false;
  }
}

static iree_status_t loom_low_verify_asm_immediates(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_asm_layout_t* layout,
    const loom_low_descriptor_t* descriptor, uint32_t descriptor_index) {
  const loom_low_descriptor_layout_t* descriptor_layout =
      loom_low_descriptor_layout(descriptor_set, descriptor);
  if (layout->explicit_immediate_count > descriptor_layout->immediate_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low asm form for descriptor %" PRIu32
                            " has more explicit immediates than fields",
                            descriptor_index);
  }
  bool has_named_immediates = false;
  bool required_explicit_immediates = false;
  bool required_implicit_immediates = false;
  uint16_t previous_implicit_index = 0;
  for (uint16_t i = 0; i < descriptor_layout->immediate_count; ++i) {
    const uint32_t row_index = layout->immediate_start + i;
    const loom_low_asm_immediate_t* asm_immediate =
        &descriptor_set->asm_immediates[row_index];
    if (asm_immediate->immediate_index >= descriptor_layout->immediate_count) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "low asm form for descriptor %" PRIu32
                              " references immediate %" PRIu16
                              " but descriptor has only %" PRIu16 " immediates",
                              descriptor_index, asm_immediate->immediate_index,
                              descriptor_layout->immediate_count);
    }
    const loom_low_immediate_t* immediate =
        &descriptor_set->immediates[descriptor_layout->immediate_start +
                                    asm_immediate->immediate_index];
    const bool has_default = iree_any_bit_set(
        immediate->flags, LOOM_LOW_IMMEDIATE_FLAG_DEFAULT_VALUE);
    if (i < layout->explicit_immediate_count) {
      required_explicit_immediates |= !has_default;
      has_named_immediates |=
          asm_immediate->name_string_ref != LOOM_STRING_REF_NONE || has_default;
    } else {
      required_implicit_immediates |= !has_default;
      if (asm_immediate->name_string_ref != LOOM_STRING_REF_NONE ||
          (i > layout->explicit_immediate_count &&
           asm_immediate->immediate_index <= previous_implicit_index)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "low asm form for descriptor %" PRIu32
                                " has a named or unordered implicit field",
                                descriptor_index);
      }
      previous_implicit_index = asm_immediate->immediate_index;
    }
    for (uint16_t j = 0; j < i; ++j) {
      const loom_low_asm_immediate_t* previous =
          &descriptor_set->asm_immediates[layout->immediate_start + j];
      if (previous->immediate_index == asm_immediate->immediate_index) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "low asm form for descriptor %" PRIu32
            " references immediate %" PRIu16 " more than once",
            descriptor_index, asm_immediate->immediate_index);
      }
    }

    iree_string_view_t name = iree_string_view_empty();
    IREE_RETURN_IF_ERROR(loom_low_descriptor_set_string_impl(
        descriptor_set, asm_immediate->name_string_ref, /*allow_none=*/true,
        &name));
    if (asm_immediate->name_string_ref != LOOM_STRING_REF_NONE &&
        iree_string_view_is_empty(name)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low asm form for descriptor %" PRIu32
                              " has an empty immediate name",
                              descriptor_index);
    }
    if (!iree_string_view_is_empty(name)) {
      for (uint16_t j = 0; j < i; ++j) {
        const loom_low_asm_immediate_t* previous =
            &descriptor_set->asm_immediates[layout->immediate_start + j];
        iree_string_view_t previous_name = iree_string_view_empty();
        IREE_RETURN_IF_ERROR(loom_low_descriptor_set_string_impl(
            descriptor_set, previous->name_string_ref, /*allow_none=*/true,
            &previous_name));
        if (iree_string_view_equal(previous_name, name)) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "low asm form for descriptor %" PRIu32
                                  " uses immediate name '%.*s' more than once",
                                  descriptor_index, (int)name.size, name.data);
        }
      }
    }
  }
  const bool requires_named_immediates =
      required_implicit_immediates ||
      (has_named_immediates && required_explicit_immediates);
  if (has_named_immediates !=
          iree_any_bit_set(layout->flags,
                           LOOM_LOW_ASM_LAYOUT_FLAG_NAMED_IMMEDIATES) ||
      requires_named_immediates !=
          iree_any_bit_set(
              layout->flags,
              LOOM_LOW_ASM_LAYOUT_FLAG_REQUIRED_NAMED_IMMEDIATES)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low asm form for descriptor %" PRIu32
                            " has inconsistent named-immediate syntax",
                            descriptor_index);
  }
  return iree_ok_status();
}

static bool loom_low_native_asm_value_kind_is_valid(
    loom_low_native_asm_value_kind_t kind) {
  switch (kind) {
    case LOOM_LOW_NATIVE_ASM_VALUE_KIND_LITERAL:
    case LOOM_LOW_NATIVE_ASM_VALUE_KIND_RESULT:
    case LOOM_LOW_NATIVE_ASM_VALUE_KIND_OPERAND:
    case LOOM_LOW_NATIVE_ASM_VALUE_KIND_IMMEDIATE_I64:
    case LOOM_LOW_NATIVE_ASM_VALUE_KIND_IMMEDIATE_UNSIGNED_HEX:
    case LOOM_LOW_NATIVE_ASM_VALUE_KIND_IMMEDIATE_TARGET_FORMAT:
    case LOOM_LOW_NATIVE_ASM_VALUE_KIND_REGISTER_PART:
    case LOOM_LOW_NATIVE_ASM_VALUE_KIND_MODIFIER_LITERAL:
    case LOOM_LOW_NATIVE_ASM_VALUE_KIND_NEGATED_OPERAND:
      return true;
    default:
      return false;
  }
}

static iree_status_t loom_low_verify_native_asm_values(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_asm_layout_t* layout,
    const loom_low_descriptor_t* descriptor, uint32_t descriptor_index) {
  const loom_low_descriptor_layout_t* descriptor_layout =
      loom_low_descriptor_layout(descriptor_set, descriptor);
  bool owns_immediate_syntax = false;
  for (uint16_t i = 0; i < layout->native_assembly_value_count; ++i) {
    const uint32_t row_index = layout->native_assembly_value_start + i;
    const loom_low_native_asm_value_t* value =
        &descriptor_set->native_asm_values[row_index];
    if (!loom_low_native_asm_value_kind_is_valid(value->kind)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low asm form for descriptor %" PRIu32
                              " has invalid native value kind %u",
                              descriptor_index, (unsigned)value->kind);
    }
    if (value->kind == LOOM_LOW_NATIVE_ASM_VALUE_KIND_LITERAL ||
        value->kind == LOOM_LOW_NATIVE_ASM_VALUE_KIND_MODIFIER_LITERAL) {
      iree_string_view_t literal = iree_string_view_empty();
      IREE_RETURN_IF_ERROR(loom_low_verify_non_empty_required_string(
          descriptor_set, value->literal_string_ref, "native_asm_value.literal",
          &literal));
      (void)literal;
      if (value->index != 0 || value->bit_width != 0 ||
          value->target_format_id != 0) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "low asm form for descriptor %" PRIu32
                                " literal native value must "
                                "not set index, bit width, or target format",
                                descriptor_index);
      }
      continue;
    }
    if (value->kind != LOOM_LOW_NATIVE_ASM_VALUE_KIND_IMMEDIATE_TARGET_FORMAT &&
        value->literal_string_ref != LOOM_STRING_REF_NONE) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low asm form for descriptor %" PRIu32
                              " non-literal native value has a literal string",
                              descriptor_index);
    }
    switch (value->kind) {
      case LOOM_LOW_NATIVE_ASM_VALUE_KIND_RESULT: {
        if (value->index >= descriptor->operand_count) {
          return iree_make_status(
              IREE_STATUS_OUT_OF_RANGE,
              "low asm form for descriptor %" PRIu32
              " native result references operand %" PRIu16
              " but descriptor has only %" PRIu16 " operands",
              descriptor_index, value->index, descriptor->operand_count);
        }
        const loom_low_operand_t* operand = loom_low_descriptor_operand(
            descriptor_set, descriptor, value->index);
        if (value->index >= descriptor->result_count ||
            operand->role != LOOM_LOW_OPERAND_ROLE_RESULT) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "low asm form for descriptor %" PRIu32
                                  " native result operand %" PRIu16
                                  " does not name a descriptor result",
                                  descriptor_index, value->index);
        }
        if (value->bit_width != 0) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "low asm form for descriptor %" PRIu32
                                  " native result must not set bit width",
                                  descriptor_index);
        }
        if (value->target_format_id != 0) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "low asm form for descriptor %" PRIu32
                                  " native result must not set target format",
                                  descriptor_index);
        }
        break;
      }
      case LOOM_LOW_NATIVE_ASM_VALUE_KIND_OPERAND:
      case LOOM_LOW_NATIVE_ASM_VALUE_KIND_NEGATED_OPERAND: {
        if (value->index >= descriptor->operand_count) {
          return iree_make_status(
              IREE_STATUS_OUT_OF_RANGE,
              "low asm form for descriptor %" PRIu32
              " native operand references operand %" PRIu16
              " but descriptor has only %" PRIu16 " operands",
              descriptor_index, value->index, descriptor->operand_count);
        }
        const loom_low_operand_t* operand = loom_low_descriptor_operand(
            descriptor_set, descriptor, value->index);
        if (!loom_low_operand_role_is_packet_operand(operand->role)) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "low asm form for descriptor %" PRIu32
                                  " native operand %" PRIu16
                                  " does not name an explicit packet operand",
                                  descriptor_index, value->index);
        }
        if (iree_any_bit_set(operand->flags, LOOM_LOW_OPERAND_FLAG_VARIADIC)) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "low asm form for descriptor %" PRIu32
                                  " cannot reference variadic operand %" PRIu16
                                  " from native assembly",
                                  descriptor_index, value->index);
        }
        if (value->bit_width != 0) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "low asm form for descriptor %" PRIu32
                                  " native operand must not set bit width",
                                  descriptor_index);
        }
        if (value->target_format_id != 0) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "low asm form for descriptor %" PRIu32
                                  " native operand must not set target format",
                                  descriptor_index);
        }
        break;
      }
      case LOOM_LOW_NATIVE_ASM_VALUE_KIND_REGISTER_PART: {
        if (value->index >= descriptor->operand_count) {
          return iree_make_status(
              IREE_STATUS_OUT_OF_RANGE,
              "low asm form for descriptor %" PRIu32
              " native register-part value references operand %" PRIu16
              " but descriptor has only %" PRIu16 " operands",
              descriptor_index, value->index, descriptor->operand_count);
        }
        const loom_low_operand_t* operand = loom_low_descriptor_operand(
            descriptor_set, descriptor, value->index);
        if (operand->role != LOOM_LOW_OPERAND_ROLE_RESULT &&
            !loom_low_operand_role_is_packet_operand(operand->role)) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low asm form for descriptor %" PRIu32
              " native register-part operand %" PRIu16
              " does not name a result or explicit packet operand",
              descriptor_index, value->index);
        }
        bool has_register_part = false;
        IREE_RETURN_IF_ERROR(loom_low_verify_operand_has_register_part(
            descriptor_set, operand, &has_register_part));
        if (!has_register_part) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "low asm form for descriptor %" PRIu32
                                  " native register-part operand %" PRIu16
                                  " names a full-register operand",
                                  descriptor_index, value->index);
        }
        for (uint16_t i = 0; i < operand->reg_class_alt_count; ++i) {
          const loom_low_reg_class_alt_t* alternative =
              &descriptor_set
                   ->reg_class_alts[operand->reg_class_alt_start + (uint32_t)i];
          if (!iree_any_bit_set(alternative->flags,
                                LOOM_LOW_REG_CLASS_ALT_FLAG_IMMEDIATE) &&
              alternative->register_part_id == LOOM_LOW_REGISTER_PART_NONE) {
            return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                    "low asm form for descriptor %" PRIu32
                                    " native register-part operand %" PRIu16
                                    " names a full-register alternative",
                                    descriptor_index, value->index);
          }
        }
        if (value->bit_width != 0 || value->target_format_id != 0) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low asm form for descriptor %" PRIu32
              " native register-part value must not set bit width or target "
              "format",
              descriptor_index);
        }
        break;
      }
      case LOOM_LOW_NATIVE_ASM_VALUE_KIND_IMMEDIATE_I64:
        owns_immediate_syntax = true;
        if (value->index >= descriptor_layout->immediate_count) {
          return iree_make_status(
              IREE_STATUS_OUT_OF_RANGE,
              "low asm form for descriptor %" PRIu32
              " native immediate references immediate %" PRIu16
              " but descriptor has only %" PRIu16 " immediates",
              descriptor_index, value->index,
              descriptor_layout->immediate_count);
        }
        if (value->bit_width != 0) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low asm form for descriptor %" PRIu32
              " native i64 immediate must not set bit width",
              descriptor_index);
        }
        if (value->target_format_id != 0) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low asm form for descriptor %" PRIu32
              " native i64 immediate must not set target format",
              descriptor_index);
        }
        break;
      case LOOM_LOW_NATIVE_ASM_VALUE_KIND_IMMEDIATE_UNSIGNED_HEX:
        owns_immediate_syntax = true;
        if (value->index >= descriptor_layout->immediate_count) {
          return iree_make_status(
              IREE_STATUS_OUT_OF_RANGE,
              "low asm form for descriptor %" PRIu32
              " native immediate references immediate %" PRIu16
              " but descriptor has only %" PRIu16 " immediates",
              descriptor_index, value->index,
              descriptor_layout->immediate_count);
        }
        if (value->bit_width == 0 || value->bit_width > 32) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "low asm form for descriptor %" PRIu32
                                  " native unsigned-hex bit width is invalid",
                                  descriptor_index);
        }
        if (value->target_format_id != 0) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low asm form for descriptor %" PRIu32
              " native unsigned-hex immediate must not set target format",
              descriptor_index);
        }
        break;
      case LOOM_LOW_NATIVE_ASM_VALUE_KIND_IMMEDIATE_TARGET_FORMAT:
        owns_immediate_syntax = true;
        if (value->index >= descriptor_layout->immediate_count) {
          return iree_make_status(
              IREE_STATUS_OUT_OF_RANGE,
              "low asm form for descriptor %" PRIu32
              " native immediate references immediate %" PRIu16
              " but descriptor has only %" PRIu16 " immediates",
              descriptor_index, value->index,
              descriptor_layout->immediate_count);
        }
        if (value->target_format_id == 0) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low asm form for descriptor %" PRIu32
              " native target-format immediate must set target format",
              descriptor_index);
        }
        if (value->literal_string_ref != LOOM_STRING_REF_NONE) {
          iree_string_view_t literal = iree_string_view_empty();
          IREE_RETURN_IF_ERROR(loom_low_verify_non_empty_required_string(
              descriptor_set, value->literal_string_ref,
              "native_asm_value.literal", &literal));
          (void)literal;
        }
        break;
      default:
        IREE_ASSERT_UNREACHABLE("validated above");
        break;
    }
  }
  if (owns_immediate_syntax !=
      iree_any_bit_set(layout->flags,
                       LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_IMMEDIATE_SYNTAX)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low asm form for descriptor %" PRIu32
                            " has inconsistent native immediate syntax",
                            descriptor_index);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_asm_form(
    const loom_low_descriptor_set_t* descriptor_set, uint32_t asm_form_index,
    iree_string_view_t* out_mnemonic) {
  const loom_low_asm_form_t* asm_form =
      &descriptor_set->asm_forms[asm_form_index];
  iree_string_view_t mnemonic = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_low_verify_non_empty_required_string(
      descriptor_set, asm_form->mnemonic_string_ref, "asm_form.mnemonic",
      &mnemonic));
  if (!loom_low_descriptor_set_has_descriptor(descriptor_set,
                                              asm_form->descriptor_ordinal)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "low asm form %" PRIu32
                            " references descriptor ordinal %" PRIu32
                            " not available in the descriptor set",
                            asm_form_index, asm_form->descriptor_ordinal);
  }
  const loom_low_descriptor_t* descriptor =
      &descriptor_set->descriptors[asm_form->descriptor_ordinal];
  const loom_low_descriptor_layout_t* descriptor_layout =
      loom_low_descriptor_layout(descriptor_set, descriptor);
  if (asm_form->layout_index >= descriptor_set->asm_layout_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "low asm form %" PRIu32
                            " references an out-of-range layout",
                            asm_form_index);
  }
  const loom_low_asm_layout_t* layout =
      &descriptor_set->asm_layouts[asm_form->layout_index];
  const loom_low_asm_layout_flags_t native_mnemonic_flags =
      layout->flags & (LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_MNEMONIC_DESCRIPTOR |
                       LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_MNEMONIC_FORM_PREFIX);
  if (native_mnemonic_flags ==
      (LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_MNEMONIC_DESCRIPTOR |
       LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_MNEMONIC_FORM_PREFIX)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low asm form %" PRIu32
                            " selects conflicting native mnemonic recipes",
                            asm_form_index);
  }
  if (native_mnemonic_flags ==
      LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_MNEMONIC_DESCRIPTOR) {
    if (layout->native_mnemonic_data != 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low asm form %" PRIu32
          " descriptor mnemonic recipe has unexpected data %u",
          asm_form_index, (unsigned)layout->native_mnemonic_data);
    }
  } else if (native_mnemonic_flags ==
             LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_MNEMONIC_FORM_PREFIX) {
    if (layout->native_mnemonic_data == 0 ||
        layout->native_mnemonic_data >= mnemonic.size) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low asm form %" PRIu32
          " native mnemonic suffix length %u is invalid for %" PRIhsz " bytes",
          asm_form_index, (unsigned)layout->native_mnemonic_data,
          mnemonic.size);
    }
  } else if (layout->native_mnemonic_data >
             descriptor_set->asm_native_mnemonic_count) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "low asm form %" PRIu32
        " references native mnemonic %u but only %u exist",
        asm_form_index, (unsigned)layout->native_mnemonic_data,
        (unsigned)descriptor_set->asm_native_mnemonic_count);
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      layout->tied_result_start, layout->tied_result_count,
      descriptor_set->asm_tied_result_count, "asm_tied_results"));
  const loom_low_asm_result_type_t* result_types = NULL;
  uint16_t ownership_recipe_count = 0;
  if (layout->result_type_start != LOOM_LOW_ASM_RESULT_TYPE_START_NONE) {
    if (descriptor->result_count == 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low asm form %" PRIu32
                              " declares result recipes but has no results",
                              asm_form_index);
    }
    IREE_RETURN_IF_ERROR(loom_low_verify_span(
        layout->result_type_start, descriptor->result_count,
        descriptor_set->asm_result_type_count, "asm_result_types"));
    result_types = descriptor_set->asm_result_types + layout->result_type_start;
    bool has_recipe = false;
    for (uint16_t i = 0; i < descriptor->result_count; ++i) {
      const loom_low_asm_result_type_t* recipe = &result_types[i];
      has_recipe |= recipe->kind != LOOM_LOW_ASM_RESULT_TYPE_KIND_NONE;
      ownership_recipe_count +=
          recipe->kind == LOOM_LOW_ASM_RESULT_TYPE_KIND_TIED_OPERAND;
      if ((recipe->kind == LOOM_LOW_ASM_RESULT_TYPE_KIND_OPERAND ||
           recipe->kind == LOOM_LOW_ASM_RESULT_TYPE_KIND_TIED_OPERAND) &&
          recipe->operand_index >=
              descriptor_layout->minimum_packet_operand_count) {
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "low asm form %" PRIu32
                                " result recipe references an absent input",
                                asm_form_index);
      }
    }
    if (!has_recipe) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low asm form %" PRIu32
                              " result type span contains only absent rows",
                              asm_form_index);
    }
  }
  if (ownership_recipe_count != layout->tied_result_count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low asm form %" PRIu32
        " ownership recipes disagree with default tie count",
        asm_form_index);
  }
  uint16_t tied_result_count = 0;
  for (uint16_t i = 0; i < descriptor_layout->constraint_count; ++i) {
    const loom_low_constraint_t* constraint =
        &descriptor_set->constraints[descriptor_layout->constraint_start + i];
    if (constraint->kind != LOOM_LOW_CONSTRAINT_KIND_TIED &&
        constraint->kind != LOOM_LOW_CONSTRAINT_KIND_PREFER_TIED &&
        constraint->kind != LOOM_LOW_CONSTRAINT_KIND_DESTRUCTIVE) {
      continue;
    }
    const uint16_t result_index = constraint->lhs_operand_index;
    const loom_low_operand_t* operand = loom_low_descriptor_operand(
        descriptor_set, descriptor, constraint->rhs_operand_index);
    if (result_types == NULL ||
        (result_types[result_index].kind !=
             LOOM_LOW_ASM_RESULT_TYPE_KIND_OPERAND &&
         result_types[result_index].kind !=
             LOOM_LOW_ASM_RESULT_TYPE_KIND_TIED_OPERAND) ||
        result_types[result_index].operand_index !=
            operand->source_value_index) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low asm form %" PRIu32
                              " result recipe disagrees with operand inference",
                              asm_form_index);
    }
    if (constraint->kind != LOOM_LOW_CONSTRAINT_KIND_TIED &&
        constraint->kind != LOOM_LOW_CONSTRAINT_KIND_PREFER_TIED) {
      continue;
    }
    if (tied_result_count >= layout->tied_result_count) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low asm form %" PRIu32 " omits default ties",
                              asm_form_index);
    }
    const loom_tied_result_t* tie =
        &descriptor_set->asm_tied_results[layout->tied_result_start +
                                          tied_result_count++];
    if (tie->result_index != result_index ||
        tie->operand_index != operand->source_value_index ||
        tie->has_type_change ||
        result_types[result_index].kind !=
            LOOM_LOW_ASM_RESULT_TYPE_KIND_TIED_OPERAND) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low asm form %" PRIu32
                              " has inconsistent default ties",
                              asm_form_index);
    }
  }
  if (tied_result_count != layout->tied_result_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low asm form %" PRIu32 " has extra default ties",
                            asm_form_index);
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      layout->operand_segment_start, layout->operand_segment_count,
      descriptor_set->asm_operand_segment_count, "asm_operand_segments"));
  uint32_t segmented_operand_count = 0;
  bool has_variadic_segment = false;
  for (uint16_t i = 0; i < layout->operand_segment_count; ++i) {
    const loom_low_asm_operand_segment_t* segment =
        &descriptor_set
             ->asm_operand_segments[layout->operand_segment_start + i];
    if (segment->delimiter < LOOM_LOW_ASM_OPERAND_SEGMENT_DELIMITER_ANGLE ||
        segment->delimiter > LOOM_LOW_ASM_OPERAND_SEGMENT_DELIMITER_PAREN) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low asm form %" PRIu32
                              " operand segment %" PRIu16
                              " has invalid delimiter %u",
                              asm_form_index, i, (unsigned)segment->delimiter);
    }
    IREE_RETURN_IF_ERROR(loom_low_verify_known_flags(
        segment->flags, LOOM_LOW_ASM_OPERAND_SEGMENT_FLAG_VARIADIC,
        "asm operand segment", layout->operand_segment_start + i));
    if (segment->operand_count == 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low asm form %" PRIu32
                              " operand segment %" PRIu16 " is empty",
                              asm_form_index, i);
    }
    if (iree_any_bit_set(segment->flags,
                         LOOM_LOW_ASM_OPERAND_SEGMENT_FLAG_VARIADIC)) {
      if (has_variadic_segment || i != layout->operand_segment_count - 1) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "low asm form %" PRIu32
            " variadic operand segment must be unique and final",
            asm_form_index);
      }
      has_variadic_segment = true;
    }
    segmented_operand_count += segment->operand_count;
  }
  const uint32_t schema_operand_count =
      descriptor_layout->minimum_packet_operand_count +
      loom_low_descriptor_has_variadic_operands(descriptor);
  if (layout->operand_segment_count != 0 &&
      segmented_operand_count != schema_operand_count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low asm form %" PRIu32 " operand segments cover %" PRIu32
        " descriptor operands but the form contains %" PRIu32,
        asm_form_index, segmented_operand_count, schema_operand_count);
  }
  if (has_variadic_segment !=
      loom_low_descriptor_has_variadic_operands(descriptor)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low asm form %" PRIu32
                            " variadic segment disagrees with descriptor",
                            asm_form_index);
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      layout->immediate_start, descriptor_layout->immediate_count,
      descriptor_set->asm_immediate_count, "asm_immediates"));
  IREE_RETURN_IF_ERROR(loom_low_verify_known_flags(
      layout->flags,
      LOOM_LOW_ASM_LAYOUT_FLAG_NAMED_IMMEDIATES |
          LOOM_LOW_ASM_LAYOUT_FLAG_REQUIRED_NAMED_IMMEDIATES |
          LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_IMMEDIATE_SYNTAX |
          LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_MNEMONIC_DESCRIPTOR |
          LOOM_LOW_ASM_LAYOUT_FLAG_NATIVE_MNEMONIC_FORM_PREFIX,
      "asm_layouts", asm_form->layout_index));
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      layout->native_assembly_value_start, layout->native_assembly_value_count,
      descriptor_set->native_asm_value_count, "native_asm_values"));
  IREE_RETURN_IF_ERROR(loom_low_verify_asm_immediates(
      descriptor_set, layout, descriptor, asm_form->descriptor_ordinal));
  IREE_RETURN_IF_ERROR(loom_low_verify_native_asm_values(
      descriptor_set, layout, descriptor, asm_form->descriptor_ordinal));
  if (out_mnemonic != NULL) {
    *out_mnemonic = mnemonic;
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_asm_result_type(
    const loom_low_asm_result_type_t* value_type, uint32_t value_type_index) {
  switch (value_type->kind) {
    case LOOM_LOW_ASM_RESULT_TYPE_KIND_OPERAND:
    case LOOM_LOW_ASM_RESULT_TYPE_KIND_TIED_OPERAND:
      if (value_type->element_type != LOOM_SCALAR_TYPE_NONE) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "operand-inferred low asm result type %" PRIu32
                                " must not declare a semantic element type",
                                value_type_index);
      }
      return iree_ok_status();
    case LOOM_LOW_ASM_RESULT_TYPE_KIND_NONE:
      if (value_type->element_type != LOOM_SCALAR_TYPE_NONE ||
          value_type->vector_lane_count != 0) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "absent low asm result value type %" PRIu32
                                " must have zero element type and lane count",
                                value_type_index);
      }
      return iree_ok_status();
    case LOOM_LOW_ASM_RESULT_TYPE_KIND_SCALAR:
      if (!loom_scalar_type_is_valid(value_type->element_type) ||
          value_type->vector_lane_count != 0) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "scalar low asm result value type %" PRIu32
            " must have a valid element type and zero lane count",
            value_type_index);
      }
      return iree_ok_status();
    case LOOM_LOW_ASM_RESULT_TYPE_KIND_VECTOR:
      if (!loom_scalar_type_is_valid(value_type->element_type) ||
          value_type->vector_lane_count == 0) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "vector low asm result value type %" PRIu32
            " must have a valid element type and non-zero lane count",
            value_type_index);
      }
      return iree_ok_status();
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low asm result value type %" PRIu32
                              " has unknown kind %u",
                              value_type_index, (unsigned)value_type->kind);
  }
}

static iree_status_t loom_low_verify_asm_forms(
    const loom_low_descriptor_set_t* descriptor_set) {
  for (uint16_t i = 0; i < descriptor_set->asm_native_mnemonic_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_verify_non_empty_required_string(
        descriptor_set, descriptor_set->asm_native_mnemonic_string_refs[i],
        "asm_native_mnemonic_string_refs", NULL));
  }
  for (uint32_t i = 0; i < descriptor_set->asm_result_type_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_verify_asm_result_type(
        &descriptor_set->asm_result_types[i], i));
  }
  if (descriptor_set->asm_form_count == 0) {
    if (descriptor_set->asm_tied_result_count != 0 ||
        descriptor_set->asm_operand_segment_count != 0 ||
        descriptor_set->asm_result_type_count != 0 ||
        descriptor_set->asm_immediate_count != 0 ||
        descriptor_set->asm_native_mnemonic_count != 0 ||
        descriptor_set->native_asm_value_count != 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low descriptor set has asm operand, result type, immediate, native "
          "mnemonic, or native value rows but no asm forms");
    }
    return iree_ok_status();
  }
  iree_string_view_t previous_mnemonic = iree_string_view_empty();
  for (uint32_t i = 0; i < descriptor_set->asm_form_count; ++i) {
    const loom_low_asm_form_t* asm_form = &descriptor_set->asm_forms[i];
    iree_string_view_t mnemonic = iree_string_view_empty();
    if (!loom_low_descriptor_set_has_descriptor(descriptor_set,
                                                asm_form->descriptor_ordinal)) {
      // Shared backing storage may carry rows outside this descriptor-set
      // view. The rows remain sorted for lookup, but a view containing each
      // descriptor owns full payload validation.
      IREE_RETURN_IF_ERROR(loom_low_verify_non_empty_required_string(
          descriptor_set, asm_form->mnemonic_string_ref, "asm_form.mnemonic",
          &mnemonic));
    } else {
      IREE_RETURN_IF_ERROR(
          loom_low_verify_asm_form(descriptor_set, i, &mnemonic));
    }
    if (i > 0 && iree_string_view_compare(previous_mnemonic, mnemonic) >= 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low asm forms are not strictly sorted near "
                              "mnemonic '%.*s'",
                              (int)mnemonic.size, mnemonic.data);
    }
    previous_mnemonic = mnemonic;
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_binary_constraint(
    const loom_low_constraint_t* constraint, const char* constraint_name) {
  if (constraint->rhs_operand_index == LOOM_LOW_ID_NONE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low %s constraint requires an rhs operand",
                            constraint_name);
  }
  if (constraint->lhs_operand_index == constraint->rhs_operand_index) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low %s constraint cannot reference the same operand twice",
        constraint_name);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_storage_continuation_pair(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_operand_t* result, const loom_low_operand_t* source) {
  if (!iree_all_bits_set(result->flags,
                         LOOM_LOW_OPERAND_FLAG_STORAGE_CONTINUATION) ||
      !iree_all_bits_set(source->flags,
                         LOOM_LOW_OPERAND_FLAG_STORAGE_CONTINUATION)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low storage-continuation tie must project the flag onto both "
        "operands");
  }
  if (!iree_all_bits_set(result->flags, LOOM_LOW_OPERAND_FLAG_TIED) ||
      !iree_all_bits_set(source->flags, LOOM_LOW_OPERAND_FLAG_TIED)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low storage-continuation operands must project the tied flag");
  }
  if (!iree_all_bits_set(source->flags, LOOM_LOW_OPERAND_FLAG_IMPLICIT)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low storage-continuation source must be implicit");
  }
  if (result->unit_count != source->unit_count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low storage-continuation result and source must have equal unit "
        "counts");
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      result->reg_class_alt_start, result->reg_class_alt_count,
      descriptor_set->reg_class_alt_count, "reg_class_alts"));
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      source->reg_class_alt_start, source->reg_class_alt_count,
      descriptor_set->reg_class_alt_count, "reg_class_alts"));
  if (result->reg_class_alt_count == 0 ||
      result->reg_class_alt_count != source->reg_class_alt_count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low storage-continuation result and source must name register parts "
        "for the same register classes");
  }
  for (uint16_t i = 0; i < result->reg_class_alt_count; ++i) {
    const loom_low_reg_class_alt_t* result_alternative =
        &descriptor_set
             ->reg_class_alts[result->reg_class_alt_start + (uint32_t)i];
    const loom_low_reg_class_alt_t* source_alternative =
        loom_low_operand_reg_class_alt(descriptor_set, source,
                                       result_alternative->reg_class_id);
    if (source_alternative == NULL ||
        result_alternative->register_part_id >=
            descriptor_set->register_part_count ||
        (source_alternative->register_part_id != LOOM_LOW_REGISTER_PART_NONE &&
         source_alternative->register_part_id >=
             descriptor_set->register_part_count)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low storage-continuation result and source must name valid "
          "register parts for the same register classes");
    }
    const loom_low_register_part_t* result_part =
        &descriptor_set->register_parts[result_alternative->register_part_id];
    if (result_part->reg_class_id != result_alternative->reg_class_id) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low storage-continuation result and source register parts must "
          "belong to their alternative register class");
    }
    if (source_alternative->register_part_id == LOOM_LOW_REGISTER_PART_NONE) {
      continue;
    }
    const loom_low_register_part_t* source_part =
        &descriptor_set->register_parts[source_alternative->register_part_id];
    if (source_part->reg_class_id != result_alternative->reg_class_id) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low storage-continuation source register part must belong to its "
          "alternative register class");
    }
    if ((result_part->mask & source_part->mask) != 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low storage-continuation result and source register parts must be "
          "disjoint");
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_descriptor_constraints(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor) {
  const loom_low_descriptor_layout_t* descriptor_layout =
      loom_low_descriptor_layout(descriptor_set, descriptor);
  for (uint16_t i = 0; i < descriptor_layout->constraint_count; ++i) {
    const loom_low_constraint_t* constraint =
        &descriptor_set->constraints[descriptor_layout->constraint_start + i];
    if (constraint->lhs_operand_index >= descriptor->operand_count) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "low descriptor constraint lhs operand %" PRIu16
                              " exceeds descriptor operand count %" PRIu16,
                              constraint->lhs_operand_index,
                              descriptor->operand_count);
    }
    if (constraint->rhs_operand_index != LOOM_LOW_ID_NONE &&
        constraint->rhs_operand_index >= descriptor->operand_count) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "low descriptor constraint rhs operand %" PRIu16
                              " exceeds descriptor operand count %" PRIu16,
                              constraint->rhs_operand_index,
                              descriptor->operand_count);
    }
    const loom_low_operand_t* lhs = loom_low_descriptor_operand(
        descriptor_set, descriptor, constraint->lhs_operand_index);
    const loom_low_operand_t* rhs = NULL;
    if (constraint->rhs_operand_index != LOOM_LOW_ID_NONE) {
      rhs = loom_low_descriptor_operand(descriptor_set, descriptor,
                                        constraint->rhs_operand_index);
    }
    switch (constraint->kind) {
      case LOOM_LOW_CONSTRAINT_KIND_PREFER_TIED:
      case LOOM_LOW_CONSTRAINT_KIND_TIED: {
        IREE_RETURN_IF_ERROR(
            loom_low_verify_binary_constraint(constraint, "tied"));
        if (lhs->role != LOOM_LOW_OPERAND_ROLE_RESULT ||
            !loom_low_operand_role_is_packet_operand(rhs->role)) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low tied constraint requires a result lhs and packet operand "
              "rhs");
        }
        break;
      }
      case LOOM_LOW_CONSTRAINT_KIND_COMMUTABLE: {
        IREE_RETURN_IF_ERROR(
            loom_low_verify_binary_constraint(constraint, "commutable"));
        if (lhs->role != LOOM_LOW_OPERAND_ROLE_OPERAND ||
            rhs->role != LOOM_LOW_OPERAND_ROLE_OPERAND) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low commutable constraint requires two packet operand rows");
        }
        break;
      }
      case LOOM_LOW_CONSTRAINT_KIND_DESTRUCTIVE: {
        IREE_RETURN_IF_ERROR(
            loom_low_verify_binary_constraint(constraint, "destructive"));
        if (lhs->role != LOOM_LOW_OPERAND_ROLE_RESULT ||
            !loom_low_operand_role_is_packet_operand(rhs->role)) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low destructive constraint requires a result lhs and packet "
              "operand rhs");
        }
        break;
      }
      case LOOM_LOW_CONSTRAINT_KIND_SAME_REGISTER_ORDINAL: {
        IREE_RETURN_IF_ERROR(loom_low_verify_binary_constraint(
            constraint, "same-register-ordinal"));
        break;
      }
      case LOOM_LOW_CONSTRAINT_KIND_SAME_REGISTER_CLASS:
      case LOOM_LOW_CONSTRAINT_KIND_SAME_REGISTER_VALUE_TYPE: {
        IREE_RETURN_IF_ERROR(
            loom_low_verify_binary_constraint(constraint, "register-type"));
        if ((lhs->role != LOOM_LOW_OPERAND_ROLE_RESULT &&
             !loom_low_operand_role_is_packet_operand(lhs->role)) ||
            (rhs->role != LOOM_LOW_OPERAND_ROLE_RESULT &&
             !loom_low_operand_role_is_packet_operand(rhs->role))) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low register-type constraint requires two result "
              "or packet operand rows");
        }
        break;
      }
      case LOOM_LOW_CONSTRAINT_KIND_EARLY_CLOBBER:
        if (constraint->rhs_operand_index != LOOM_LOW_ID_NONE ||
            lhs->role != LOOM_LOW_OPERAND_ROLE_RESULT) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low early-clobber constraint requires one result operand");
        }
        break;
      case LOOM_LOW_CONSTRAINT_KIND_REMATERIALIZABLE:
        if (rhs != NULL) {
          IREE_RETURN_IF_ERROR(loom_low_verify_binary_constraint(
              constraint, "rematerializable"));
        }
        if (lhs->role != LOOM_LOW_OPERAND_ROLE_RESULT ||
            (rhs != NULL &&
             !loom_low_operand_role_is_packet_operand(rhs->role))) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low rematerializable constraint requires a result lhs and "
              "optional packet operand rhs");
        }
        if (!iree_any_bit_set(lhs->flags,
                              LOOM_LOW_OPERAND_FLAG_REMATERIALIZABLE)) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low rematerializable constraint result must project the "
              "rematerializable operand flag");
        }
        const uint16_t expected_source_plus_one =
            rhs == NULL ? 0 : (uint16_t)(rhs->source_value_index + 1u);
        if (lhs->rematerialization_source_operand_plus_one !=
            expected_source_plus_one) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low rematerializable constraint source must project its "
              "packet operand index");
        }
        break;
      case LOOM_LOW_CONSTRAINT_KIND_FOLDABLE:
        if (constraint->rhs_operand_index != LOOM_LOW_ID_NONE ||
            lhs->role != LOOM_LOW_OPERAND_ROLE_RESULT) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low unary descriptor constraint requires one result operand");
        }
        break;
      default:
        break;
    }
  }

  for (uint16_t operand_index = 0; operand_index < descriptor->operand_count;
       ++operand_index) {
    const loom_low_operand_t* operand =
        loom_low_descriptor_operand(descriptor_set, descriptor, operand_index);
    if (!iree_any_bit_set(operand->flags,
                          LOOM_LOW_OPERAND_FLAG_STORAGE_CONTINUATION)) {
      continue;
    }
    uint16_t matching_tie_count = 0;
    for (uint16_t i = 0; i < descriptor_layout->constraint_count; ++i) {
      const loom_low_constraint_t* constraint =
          &descriptor_set->constraints[descriptor_layout->constraint_start + i];
      if (constraint->kind != LOOM_LOW_CONSTRAINT_KIND_TIED ||
          (constraint->lhs_operand_index != operand_index &&
           constraint->rhs_operand_index != operand_index)) {
        continue;
      }
      ++matching_tie_count;
      const loom_low_operand_t* result = loom_low_descriptor_operand(
          descriptor_set, descriptor, constraint->lhs_operand_index);
      const loom_low_operand_t* source = loom_low_descriptor_operand(
          descriptor_set, descriptor, constraint->rhs_operand_index);
      IREE_RETURN_IF_ERROR(loom_low_verify_storage_continuation_pair(
          descriptor_set, result, source));
    }
    if (matching_tie_count != 1) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low storage-continuation operand row %" PRIu16
          " must participate in exactly one tied constraint",
          operand_index);
    }
  }
  return iree_ok_status();
}

static bool loom_low_operand_form_match_kind_is_valid(
    loom_low_operand_form_match_kind_t kind) {
  switch (kind) {
    case LOOM_LOW_OPERAND_FORM_MATCH_ALL_EQUAL_I64:
    case LOOM_LOW_OPERAND_FORM_MATCH_ALL_EQUAL_EXACT_I32:
    case LOOM_LOW_OPERAND_FORM_MATCH_ALL_EQUAL_EXACT_I64:
    case LOOM_LOW_OPERAND_FORM_MATCH_ACCEPTED_REGISTER_CLASS:
      return true;
    default:
      return false;
  }
}

static bool loom_low_operand_form_immediate_action_is_valid(
    loom_low_operand_form_immediate_action_t action) {
  switch (action) {
    case LOOM_LOW_OPERAND_FORM_IMMEDIATE_NONE:
    case LOOM_LOW_OPERAND_FORM_IMMEDIATE_SET_MATCHED_I64:
    case LOOM_LOW_OPERAND_FORM_IMMEDIATE_ADD_MATCHED_I64:
      return true;
    default:
      return false;
  }
}

static uint16_t loom_low_descriptor_packet_operand_count(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor) {
  uint16_t count = 0;
  for (uint16_t i = 0; i < descriptor->operand_count; ++i) {
    if (loom_low_operand_role_is_packet_operand(
            loom_low_descriptor_operand(descriptor_set, descriptor, i)->role)) {
      ++count;
    }
  }
  return count;
}

static iree_status_t loom_low_verify_descriptor_operand_forms(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor, uint32_t descriptor_index) {
  const uint16_t source_packet_operand_count =
      loom_low_descriptor_packet_operand_count(descriptor_set, descriptor);
  const loom_low_descriptor_layout_t* descriptor_layout =
      loom_low_descriptor_layout(descriptor_set, descriptor);
  for (uint16_t i = 0; i < descriptor_layout->operand_form_count; ++i) {
    const uint32_t form_index = descriptor_layout->operand_form_start + i;
    const loom_low_operand_form_t* form =
        &descriptor_set->operand_forms[form_index];
    if (!loom_low_descriptor_set_has_descriptor(
            descriptor_set, form->replacement_descriptor_ordinal)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "low descriptor %" PRIu32 " operand form %" PRIu32
                              " references replacement descriptor %" PRIu32
                              " not available in the descriptor set",
                              descriptor_index, form_index,
                              form->replacement_descriptor_ordinal);
    }
    if (form->match_count == 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low descriptor %" PRIu32 " operand form %" PRIu32
                              " has no match predicates",
                              descriptor_index, form_index);
    }
    IREE_RETURN_IF_ERROR(loom_low_verify_span(
        form->match_start, form->match_count,
        descriptor_set->operand_form_match_count, "operand_form_matches"));
    for (uint16_t match_index = 0; match_index < form->match_count;
         ++match_index) {
      const loom_low_operand_form_match_t* match =
          &descriptor_set
               ->operand_form_matches[form->match_start + match_index];
      if (match->source_operand_index >= descriptor->operand_count) {
        return iree_make_status(
            IREE_STATUS_OUT_OF_RANGE,
            "low descriptor %" PRIu32 " operand form %" PRIu32 " match %" PRIu16
            " references source operand %" PRIu16
            " but descriptor has only %" PRIu16 " operands",
            descriptor_index, form_index, match_index,
            match->source_operand_index, descriptor->operand_count);
      }
      const loom_low_operand_t* source_operand = loom_low_descriptor_operand(
          descriptor_set, descriptor, match->source_operand_index);
      if (!loom_low_operand_role_is_packet_operand(source_operand->role)) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "low descriptor %" PRIu32 " operand form %" PRIu32 " match %" PRIu16
            " source operand %" PRIu16 " is not a packet operand",
            descriptor_index, form_index, match_index,
            match->source_operand_index);
      }
      if (match->source_packet_operand_index >= source_packet_operand_count) {
        return iree_make_status(
            IREE_STATUS_OUT_OF_RANGE,
            "low descriptor %" PRIu32 " operand form %" PRIu32 " match %" PRIu16
            " references source packet operand %" PRIu16
            " but descriptor has only %" PRIu16 " packet operands",
            descriptor_index, form_index, match_index,
            match->source_packet_operand_index, source_packet_operand_count);
      }
      if (match->source_packet_operand_index !=
          source_operand->source_value_index) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "low descriptor %" PRIu32
                                " operand form %" PRIu32 " match %" PRIu16
                                " source coordinate %" PRIu16
                                " does not match operand coordinate %" PRIu16,
                                descriptor_index, form_index, match_index,
                                match->source_packet_operand_index,
                                source_operand->source_value_index);
      }
      if (!loom_low_operand_form_match_kind_is_valid(match->match_kind)) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "low descriptor %" PRIu32 " operand form %" PRIu32 " match %" PRIu16
            " has unknown match kind %u",
            descriptor_index, form_index, match_index, match->match_kind);
      }
      if (match->match_kind ==
          LOOM_LOW_OPERAND_FORM_MATCH_ACCEPTED_REGISTER_CLASS) {
        const loom_low_descriptor_t* replacement =
            &descriptor_set->descriptors[form->replacement_descriptor_ordinal];
        if (match->match_i64 < 0 ||
            match->match_i64 >= replacement->operand_count ||
            !loom_low_operand_role_is_packet_operand(
                loom_low_descriptor_operand(descriptor_set, replacement,
                                            (uint16_t)match->match_i64)
                    ->role) ||
            match_index == form->immediate_match_index) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low descriptor %" PRIu32 " operand form %" PRIu32
              " has an invalid receiving register-class predicate",
              descriptor_index, form_index);
        }
      }
    }
    if (!loom_low_operand_form_immediate_action_is_valid(
            form->immediate_action)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low descriptor %" PRIu32 " operand form %" PRIu32
                              " has unknown immediate action %u",
                              descriptor_index, form_index,
                              form->immediate_action);
    }
    switch (form->immediate_action) {
      case LOOM_LOW_OPERAND_FORM_IMMEDIATE_NONE:
        if (form->source_immediate_index !=
                LOOM_LOW_DESCRIPTOR_SET_ORDINAL_NONE ||
            form->replacement_immediate_index !=
                LOOM_LOW_DESCRIPTOR_SET_ORDINAL_NONE ||
            form->immediate_match_index !=
                LOOM_LOW_DESCRIPTOR_SET_ORDINAL_NONE) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low descriptor %" PRIu32 " operand form %" PRIu32
              " has immediate indexes without an immediate action",
              descriptor_index, form_index);
        }
        break;
      case LOOM_LOW_OPERAND_FORM_IMMEDIATE_SET_MATCHED_I64:
        if (form->source_immediate_index !=
                LOOM_LOW_DESCRIPTOR_SET_ORDINAL_NONE ||
            form->replacement_immediate_index ==
                LOOM_LOW_DESCRIPTOR_SET_ORDINAL_NONE ||
            form->immediate_match_index >= form->match_count) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low descriptor %" PRIu32 " operand form %" PRIu32
              " has malformed SET_MATCHED_I64 immediate indexes",
              descriptor_index, form_index);
        }
        break;
      case LOOM_LOW_OPERAND_FORM_IMMEDIATE_ADD_MATCHED_I64:
        if (form->source_immediate_index ==
                LOOM_LOW_DESCRIPTOR_SET_ORDINAL_NONE ||
            form->replacement_immediate_index ==
                LOOM_LOW_DESCRIPTOR_SET_ORDINAL_NONE ||
            form->immediate_match_index >= form->match_count) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "low descriptor %" PRIu32 " operand form %" PRIu32
              " has malformed ADD_MATCHED_I64 immediate indexes",
              descriptor_index, form_index);
        }
        break;
      default:
        break;
    }

    const loom_low_descriptor_t* replacement =
        &descriptor_set->descriptors[form->replacement_descriptor_ordinal];
    const loom_low_descriptor_layout_t* replacement_layout =
        loom_low_descriptor_layout(descriptor_set, replacement);
    if (form->source_immediate_index != LOOM_LOW_DESCRIPTOR_SET_ORDINAL_NONE &&
        form->source_immediate_index >= descriptor_layout->immediate_count) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "low descriptor %" PRIu32 " operand form %" PRIu32
                              " references source immediate %" PRIu16
                              " but descriptor has only %" PRIu16 " immediates",
                              descriptor_index, form_index,
                              form->source_immediate_index,
                              descriptor_layout->immediate_count);
    }
    if (form->replacement_immediate_index !=
            LOOM_LOW_DESCRIPTOR_SET_ORDINAL_NONE &&
        form->replacement_immediate_index >=
            replacement_layout->immediate_count) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "low descriptor %" PRIu32 " operand form %" PRIu32
                              " references replacement immediate %" PRIu16
                              " but replacement descriptor %" PRIu32
                              " has only %" PRIu16 " immediates",
                              descriptor_index, form_index,
                              form->replacement_immediate_index,
                              form->replacement_descriptor_ordinal,
                              replacement_layout->immediate_count);
    }
    if (replacement->result_count != descriptor->result_count) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low descriptor %" PRIu32 " operand form %" PRIu32
          " replacement descriptor %" PRIu32 " has result count %" PRIu16
          " instead of %" PRIu16,
          descriptor_index, form_index, form->replacement_descriptor_ordinal,
          replacement->result_count, descriptor->result_count);
    }
    const uint16_t replacement_packet_operand_count =
        loom_low_descriptor_packet_operand_count(descriptor_set, replacement);
    if (form->operand_map_count != replacement_packet_operand_count) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low descriptor %" PRIu32 " operand form %" PRIu32 " maps %" PRIu16
          " operands but replacement descriptor %" PRIu32 " has %" PRIu16
          " packet operands",
          descriptor_index, form_index, form->operand_map_count,
          form->replacement_descriptor_ordinal,
          replacement_packet_operand_count);
    }
    IREE_RETURN_IF_ERROR(
        loom_low_verify_span(form->operand_map_start, form->operand_map_count,
                             descriptor_set->operand_form_operand_index_count,
                             "operand_form_operand_indices"));
    for (uint16_t map_index = 0; map_index < form->operand_map_count;
         ++map_index) {
      const uint16_t source_packet_operand_index =
          descriptor_set->operand_form_operand_indices[form->operand_map_start +
                                                       map_index];
      if (source_packet_operand_index >= source_packet_operand_count) {
        return iree_make_status(
            IREE_STATUS_OUT_OF_RANGE,
            "low descriptor %" PRIu32 " operand form %" PRIu32
            " operand map row %" PRIu16
            " references source packet operand "
            "%" PRIu16 " but descriptor has only %" PRIu16 " packet operands",
            descriptor_index, form_index, map_index,
            source_packet_operand_index, source_packet_operand_count);
      }
    }
  }
  return iree_ok_status();
}

static bool loom_low_immediate_kind_is_valid(loom_low_immediate_kind_t kind) {
  switch (kind) {
    case LOOM_LOW_IMMEDIATE_KIND_SIGNED:
    case LOOM_LOW_IMMEDIATE_KIND_UNSIGNED:
    case LOOM_LOW_IMMEDIATE_KIND_ORDINAL:
    case LOOM_LOW_IMMEDIATE_KIND_ENUM:
    case LOOM_LOW_IMMEDIATE_KIND_SYMBOL:
      return true;
    default:
      return false;
  }
}

static bool loom_low_effect_kind_is_valid(loom_low_effect_kind_t kind) {
  switch (kind) {
    case LOOM_LOW_EFFECT_KIND_READ:
    case LOOM_LOW_EFFECT_KIND_WRITE:
    case LOOM_LOW_EFFECT_KIND_CALL:
    case LOOM_LOW_EFFECT_KIND_BARRIER:
    case LOOM_LOW_EFFECT_KIND_COUNTER:
    case LOOM_LOW_EFFECT_KIND_CONVERGENT:
    case LOOM_LOW_EFFECT_KIND_CONTROL:
      return true;
    default:
      return false;
  }
}

static bool loom_low_memory_space_is_valid(loom_low_memory_space_t space) {
  switch (space) {
    case LOOM_LOW_MEMORY_SPACE_NONE:
    case LOOM_LOW_MEMORY_SPACE_GENERIC:
    case LOOM_LOW_MEMORY_SPACE_GLOBAL:
    case LOOM_LOW_MEMORY_SPACE_WORKGROUP:
    case LOOM_LOW_MEMORY_SPACE_STACK:
    case LOOM_LOW_MEMORY_SPACE_WASM_MEMORY:
      return true;
    default:
      return false;
  }
}

static bool loom_low_storage_lease_kind_is_valid(
    loom_low_storage_lease_kind_t kind) {
  return kind == LOOM_LOW_STORAGE_LEASE_SOURCE_READ ||
         kind == LOOM_LOW_STORAGE_LEASE_RESULT_WRITE;
}

static bool loom_low_storage_lease_attachment_is_valid(
    loom_low_storage_lease_attachment_t attachment) {
  return attachment == LOOM_LOW_STORAGE_LEASE_ATTACHMENT_OPERAND ||
         attachment == LOOM_LOW_STORAGE_LEASE_ATTACHMENT_RESULT;
}

static bool loom_low_storage_lease_release_scope_is_valid(
    loom_low_storage_lease_release_scope_t scope) {
  return scope == LOOM_LOW_STORAGE_LEASE_RELEASE_SCOPE_PROGRESS_CLASS;
}

static bool loom_low_constraint_kind_is_valid(loom_low_constraint_kind_t kind) {
  switch (kind) {
    case LOOM_LOW_CONSTRAINT_KIND_PREFER_TIED:
    case LOOM_LOW_CONSTRAINT_KIND_TIED:
    case LOOM_LOW_CONSTRAINT_KIND_COMMUTABLE:
    case LOOM_LOW_CONSTRAINT_KIND_DESTRUCTIVE:
    case LOOM_LOW_CONSTRAINT_KIND_EARLY_CLOBBER:
    case LOOM_LOW_CONSTRAINT_KIND_REMATERIALIZABLE:
    case LOOM_LOW_CONSTRAINT_KIND_FOLDABLE:
    case LOOM_LOW_CONSTRAINT_KIND_SAME_REGISTER_ORDINAL:
    case LOOM_LOW_CONSTRAINT_KIND_SAME_REGISTER_VALUE_TYPE:
    case LOOM_LOW_CONSTRAINT_KIND_SAME_REGISTER_CLASS:
      return true;
    default:
      return false;
  }
}

static bool loom_low_latency_kind_is_valid(loom_low_latency_kind_t kind) {
  switch (kind) {
    case LOOM_LOW_LATENCY_KIND_EXACT:
    case LOOM_LOW_LATENCY_KIND_ESTIMATE:
    case LOOM_LOW_LATENCY_KIND_VARIABLE:
      return true;
    default:
      return false;
  }
}

static bool loom_low_model_quality_is_valid(loom_low_model_quality_t quality) {
  switch (quality) {
    case LOOM_LOW_MODEL_QUALITY_EXACT:
    case LOOM_LOW_MODEL_QUALITY_CALIBRATED:
    case LOOM_LOW_MODEL_QUALITY_ESTIMATED:
    case LOOM_LOW_MODEL_QUALITY_FALLBACK:
      return true;
    default:
      return false;
  }
}

static bool loom_low_resource_kind_is_valid(loom_low_resource_kind_t kind) {
  switch (kind) {
    case LOOM_LOW_RESOURCE_KIND_SCALAR_ALU:
    case LOOM_LOW_RESOURCE_KIND_VECTOR_ALU:
    case LOOM_LOW_RESOURCE_KIND_MATRIX:
    case LOOM_LOW_RESOURCE_KIND_LOAD:
    case LOOM_LOW_RESOURCE_KIND_STORE:
    case LOOM_LOW_RESOURCE_KIND_CONTROL:
    case LOOM_LOW_RESOURCE_KIND_ADDRESS:
    case LOOM_LOW_RESOURCE_KIND_PIPELINE:
      return true;
    default:
      return false;
  }
}

static bool loom_low_hazard_kind_is_valid(loom_low_hazard_kind_t kind) {
  switch (kind) {
    case LOOM_LOW_HAZARD_KIND_MIN_DISTANCE:
    case LOOM_LOW_HAZARD_KIND_WAIT_COUNTER:
    case LOOM_LOW_HAZARD_KIND_BYPASS:
    case LOOM_LOW_HAZARD_KIND_FUSION:
      return true;
    default:
      return false;
  }
}

static bool loom_low_hazard_reference_kind_is_valid(
    loom_low_hazard_reference_kind_t kind) {
  switch (kind) {
    case LOOM_LOW_HAZARD_REFERENCE_KIND_RESOURCE:
    case LOOM_LOW_HAZARD_REFERENCE_KIND_COUNTER:
    case LOOM_LOW_HAZARD_REFERENCE_KIND_TARGET:
      return true;
    default:
      return false;
  }
}

static loom_low_schedule_class_flags_t
loom_low_schedule_flags_required_for_effect(const loom_low_effect_t* effect) {
  switch (effect->kind) {
    case LOOM_LOW_EFFECT_KIND_READ:
      return effect->memory_space == LOOM_LOW_MEMORY_SPACE_NONE
                 ? 0
                 : LOOM_LOW_SCHEDULE_CLASS_FLAG_MAY_LOAD;
    case LOOM_LOW_EFFECT_KIND_WRITE:
      return effect->memory_space == LOOM_LOW_MEMORY_SPACE_NONE
                 ? 0
                 : LOOM_LOW_SCHEDULE_CLASS_FLAG_MAY_STORE;
    case LOOM_LOW_EFFECT_KIND_CALL:
      return LOOM_LOW_SCHEDULE_CLASS_FLAG_MAY_CALL;
    case LOOM_LOW_EFFECT_KIND_CONTROL:
      return LOOM_LOW_SCHEDULE_CLASS_FLAG_CONTROL;
    default:
      return 0;
  }
}

static bool loom_low_effect_kind_requires_side_effecting_flag(
    loom_low_effect_kind_t kind) {
  switch (kind) {
    case LOOM_LOW_EFFECT_KIND_WRITE:
    case LOOM_LOW_EFFECT_KIND_CALL:
    case LOOM_LOW_EFFECT_KIND_BARRIER:
    case LOOM_LOW_EFFECT_KIND_COUNTER:
    case LOOM_LOW_EFFECT_KIND_CONTROL:
      return true;
    default:
      return false;
  }
}

static iree_status_t loom_low_verify_descriptor_encoding_contract(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor, uint32_t descriptor_index) {
  const bool is_pseudo =
      iree_all_bits_set(descriptor->flags, LOOM_LOW_DESCRIPTOR_FLAG_PSEUDO);
  if (is_pseudo && descriptor->encoding_id != LOOM_LOW_ID_NONE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor %" PRIu32
                            " is pseudo but has target encoding id %" PRIu16,
                            descriptor_index, descriptor->encoding_id);
  }
  const loom_low_descriptor_layout_t* descriptor_layout =
      loom_low_descriptor_layout(descriptor_set, descriptor);
  if (is_pseudo && descriptor_layout->encoding_format_id != 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low descriptor %" PRIu32
        " is pseudo but has target encoding format id %" PRIu16,
        descriptor_index, descriptor_layout->encoding_format_id);
  }
  if (!is_pseudo && descriptor->encoding_id == LOOM_LOW_ID_NONE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor %" PRIu32
                            " has no target encoding id but is not pseudo",
                            descriptor_index);
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      descriptor_layout->encoding_field_value_start,
      descriptor_layout->encoding_field_value_count,
      descriptor_set->encoding_field_value_count, "encoding_field_values"));
  for (uint16_t i = 0; i < descriptor_layout->encoding_field_value_count; ++i) {
    const uint32_t field_value_index =
        descriptor_layout->encoding_field_value_start + i;
    const loom_low_encoding_field_value_t* field_value =
        &descriptor_set->encoding_field_values[field_value_index];
    if (field_value->encoding_field_id == 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low descriptor %" PRIu32
                              " fixed encoding field value %" PRIu32
                              " has field id zero",
                              descriptor_index, field_value_index);
    }
    for (uint16_t j = 0; j < i; ++j) {
      const loom_low_encoding_field_value_t* previous =
          &descriptor_set->encoding_field_values
               [descriptor_layout->encoding_field_value_start + j];
      if (previous->encoding_field_id == field_value->encoding_field_id) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "low descriptor %" PRIu32
                                " repeats fixed encoding field id %" PRIu16,
                                descriptor_index,
                                field_value->encoding_field_id);
      }
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_descriptor_operand_encoding_fields(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor, uint32_t descriptor_index) {
  const loom_low_descriptor_layout_t* descriptor_layout =
      loom_low_descriptor_layout(descriptor_set, descriptor);
  for (uint16_t operand_index = 0; operand_index < descriptor->operand_count;
       ++operand_index) {
    const loom_low_operand_t* operand =
        loom_low_descriptor_operand(descriptor_set, descriptor, operand_index);
    if (operand->encoding_field_id == 0) {
      continue;
    }
    for (uint16_t field_index = 0;
         field_index < descriptor_layout->encoding_field_value_count;
         ++field_index) {
      const loom_low_encoding_field_value_t* field_value =
          &descriptor_set->encoding_field_values
               [descriptor_layout->encoding_field_value_start + field_index];
      if (field_value->encoding_field_id == operand->encoding_field_id) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "low descriptor %" PRIu32 " operand row %" PRIu16
            " shares fixed encoding field id %" PRIu16,
            descriptor_index, operand_index, operand->encoding_field_id);
      }
    }
    for (uint16_t previous_index = 0; previous_index < operand_index;
         ++previous_index) {
      const loom_low_operand_t* previous = loom_low_descriptor_operand(
          descriptor_set, descriptor, previous_index);
      if (previous->encoding_field_id != operand->encoding_field_id) {
        continue;
      }
      if (loom_low_descriptor_operands_are_tied(
              descriptor_set, descriptor, previous_index, operand_index)) {
        continue;
      }
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low descriptor %" PRIu32 " operand rows %" PRIu16 " and %" PRIu16
          " share encoding field id %" PRIu16 " without a tied constraint",
          descriptor_index, previous_index, operand_index,
          operand->encoding_field_id);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_descriptor_effect_contract(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_schedule_model_t* schedule_model,
    const loom_low_descriptor_t* descriptor, uint32_t descriptor_index) {
  const loom_low_descriptor_view_t* descriptor_view =
      &descriptor_set->descriptor_views[descriptor_index];
  const bool is_side_effecting = iree_all_bits_set(
      descriptor->flags, LOOM_LOW_DESCRIPTOR_FLAG_SIDE_EFFECTING);
  const bool is_terminator =
      iree_all_bits_set(descriptor->flags, LOOM_LOW_DESCRIPTOR_FLAG_TERMINATOR);
  const bool is_dead_removable = iree_all_bits_set(
      descriptor->flags, LOOM_LOW_DESCRIPTOR_FLAG_DEAD_REMOVABLE);
  if (is_side_effecting && is_dead_removable) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor %" PRIu32
                            " is both side-effecting and dead-removable",
                            descriptor_index);
  }
  if (is_terminator && !is_side_effecting) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor %" PRIu32
                            " is a terminator but is not side-effecting",
                            descriptor_index);
  }
  const loom_low_descriptor_layout_t* descriptor_layout =
      loom_low_descriptor_layout(descriptor_set, descriptor);
  if (descriptor_layout->effect_count == 0 && is_side_effecting) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor %" PRIu32
                            " is side-effecting but has no effect rows",
                            descriptor_index);
  }
  if (descriptor_layout->effect_count == 0) {
    return iree_ok_status();
  }

  bool has_control_effect = false;
  bool has_convergent_effect = false;
  loom_low_schedule_class_flags_t required_schedule_flags = 0;
  for (uint16_t i = 0; i < descriptor_layout->effect_count; ++i) {
    const uint32_t effect_index = descriptor_layout->effect_start + i;
    const loom_low_effect_t* effect = &descriptor_set->effects[effect_index];
    if (effect->kind == LOOM_LOW_EFFECT_KIND_CONTROL) {
      has_control_effect = true;
    }
    if (effect->kind == LOOM_LOW_EFFECT_KIND_CONVERGENT) {
      has_convergent_effect = true;
    }
    if (!is_side_effecting &&
        loom_low_effect_kind_requires_side_effecting_flag(effect->kind)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low descriptor %" PRIu32 " effect %" PRIu32
                              " requires the side-effecting descriptor flag",
                              descriptor_index, effect_index);
    }
    required_schedule_flags |=
        loom_low_schedule_flags_required_for_effect(effect);
  }

  if (is_terminator && !has_control_effect) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor %" PRIu32
                            " is a terminator but has no control effect",
                            descriptor_index);
  }
  if (is_dead_removable && has_convergent_effect) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor %" PRIu32
                            " is convergent but dead-removable",
                            descriptor_index);
  }
  if (has_control_effect && !is_terminator) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor %" PRIu32
                            " has a control effect but is not a terminator",
                            descriptor_index);
  }
  if (descriptor_view->schedule_class_id != LOOM_LOW_SCHEDULE_CLASS_NONE &&
      required_schedule_flags != 0) {
    const loom_low_schedule_class_t* schedule_class =
        loom_low_schedule_model_schedule_class(schedule_model, descriptor_view);
    const loom_low_schedule_class_flags_t missing_flags =
        required_schedule_flags & ~schedule_class->flags;
    if (missing_flags != 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low descriptor %" PRIu32
                              " effect rows require schedule flags 0x%x but "
                              "schedule class %" PRIu16 " is missing 0x%x",
                              descriptor_index, required_schedule_flags,
                              descriptor_view->schedule_class_id,
                              missing_flags);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_descriptor_canonical_asm_form(
    const loom_low_descriptor_set_t* descriptor_set,
    uint32_t descriptor_index) {
  const loom_low_descriptor_view_t* descriptor_view =
      &descriptor_set->descriptor_views[descriptor_index];
  if (descriptor_view->canonical_asm_form_ordinal ==
      LOOM_LOW_ASM_FORM_ORDINAL_NONE) {
    return iree_ok_status();
  }
  if (descriptor_view->canonical_asm_form_ordinal >=
      descriptor_set->asm_form_count) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "low descriptor %" PRIu32 " canonical asm form ordinal %" PRIu32
        " exceeds asm form count %" PRIu32,
        descriptor_index, descriptor_view->canonical_asm_form_ordinal,
        descriptor_set->asm_form_count);
  }
  const loom_low_asm_form_t* asm_form =
      &descriptor_set->asm_forms[descriptor_view->canonical_asm_form_ordinal];
  if (asm_form->descriptor_ordinal != descriptor_index) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low descriptor %" PRIu32 " canonical asm form ordinal %" PRIu32
        " belongs to descriptor %" PRIu32,
        descriptor_index, descriptor_view->canonical_asm_form_ordinal,
        asm_form->descriptor_ordinal);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_descriptor_operand_roles(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor, uint32_t descriptor_index) {
  const loom_low_descriptor_layout_t* descriptor_layout =
      loom_low_descriptor_layout(descriptor_set, descriptor);
  uint16_t packet_operand_index = 0;
  uint16_t minimum_packet_operand_count = 0;
  bool has_variadic_operand = false;
  for (uint16_t i = 0; i < descriptor->operand_count; ++i) {
    const loom_low_operand_t* operand =
        loom_low_descriptor_operand(descriptor_set, descriptor, i);
    if (operand->role == LOOM_LOW_OPERAND_ROLE_OPERAND_RESULT) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low descriptor %" PRIu32 " operand row %" PRIu16
          " uses OPERAND_RESULT, but SSA low packets require separate result "
          "and operand rows plus an explicit constraint",
          descriptor_index, i);
    }
    if (iree_any_bit_set(operand->flags, LOOM_LOW_OPERAND_FLAG_VARIADIC)) {
      has_variadic_operand = true;
      if (i != descriptor->operand_count - 1 ||
          !loom_low_operand_role_is_packet_operand(operand->role)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "low descriptor %" PRIu32
                                " variadic operand row %" PRIu16
                                " must be the final explicit packet operand",
                                descriptor_index, i);
      }
      const loom_low_operand_flags_t unsupported_flags =
          operand->flags & ~LOOM_LOW_OPERAND_FLAG_VARIADIC;
      bool has_register_part = false;
      IREE_RETURN_IF_ERROR(loom_low_verify_operand_has_register_part(
          descriptor_set, operand, &has_register_part));
      if (unsupported_flags != 0 || operand->encoding_field_id != 0 ||
          has_register_part ||
          operand->address_map_kind != LOOM_LOW_OPERAND_ADDRESS_MAP_DIRECT) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "low descriptor %" PRIu32 " variadic operand row %" PRIu16
            " has fixed-operand flags, encoding, register-part, or address "
            "metadata",
            descriptor_index, i);
      }
      if (descriptor_layout->constraint_count != 0 ||
          descriptor_layout->storage_lease_count != 0 ||
          descriptor_layout->operand_form_count != 0) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "low descriptor %" PRIu32
            " with variadic operands cannot declare constraints, storage "
            "leases, or operand forms",
            descriptor_index);
      }
    }
    if (i < descriptor->result_count) {
      if (operand->role != LOOM_LOW_OPERAND_ROLE_RESULT) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "low descriptor %" PRIu32 " result row %" PRIu16
                                " has non-result role %u",
                                descriptor_index, i, (unsigned)operand->role);
      }
      if (operand->source_value_index != i) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "low descriptor %" PRIu32 " result row %" PRIu16
                                " has source value index %" PRIu16,
                                descriptor_index, i,
                                operand->source_value_index);
      }
      continue;
    }
    if (operand->role == LOOM_LOW_OPERAND_ROLE_RESULT) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low descriptor %" PRIu32 " operand row %" PRIu16
                              " appears after the result prefix but has "
                              "result role",
                              descriptor_index, i);
    }
    if (operand->role == LOOM_LOW_OPERAND_ROLE_IMPLICIT &&
        !iree_all_bits_set(operand->flags, LOOM_LOW_OPERAND_FLAG_IMPLICIT)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low descriptor %" PRIu32
                              " implicit operand row %" PRIu16
                              " must set LOOM_LOW_OPERAND_FLAG_IMPLICIT",
                              descriptor_index, i);
    }
    if (operand->role == LOOM_LOW_OPERAND_ROLE_IMPLICIT) {
      if (operand->source_value_index != LOOM_LOW_ID_NONE) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "low descriptor %" PRIu32 " implicit operand row %" PRIu16
            " has source value index %" PRIu16,
            descriptor_index, i, operand->source_value_index);
      }
    } else if (loom_low_operand_role_is_packet_operand(operand->role)) {
      if (operand->source_value_index != packet_operand_index) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "low descriptor %" PRIu32 " packet operand row %" PRIu16
            " has source value index %" PRIu16 " instead of %" PRIu16,
            descriptor_index, i, operand->source_value_index,
            packet_operand_index);
      }
      if (!iree_any_bit_set(operand->flags, LOOM_LOW_OPERAND_FLAG_VARIADIC)) {
        ++minimum_packet_operand_count;
      }
      ++packet_operand_index;
    }
  }
  if (descriptor_layout->minimum_packet_operand_count !=
      minimum_packet_operand_count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low descriptor %" PRIu32 " minimum packet operand count %" PRIu16
        " should be %" PRIu16,
        descriptor_index, descriptor_layout->minimum_packet_operand_count,
        minimum_packet_operand_count);
  }
  if (loom_low_descriptor_has_variadic_operands(descriptor) !=
      has_variadic_operand) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low descriptor %" PRIu32
        " variadic descriptor flag does not match its operand rows",
        descriptor_index);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_descriptor_op_kind(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor, uint32_t descriptor_index) {
  const loom_low_descriptor_layout_t* descriptor_layout =
      loom_low_descriptor_layout(descriptor_set, descriptor);
  switch (descriptor_layout->op_kind) {
    case LOOM_LOW_DESCRIPTOR_OP_KIND_OP:
      return iree_ok_status();
    case LOOM_LOW_DESCRIPTOR_OP_KIND_CONST:
      if (descriptor->result_count != 1) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "low descriptor %" PRIu32
                                " uses low.const but has %" PRIu16 " results",
                                descriptor_index, descriptor->result_count);
      }
      for (uint16_t i = 0; i < descriptor->operand_count; ++i) {
        const loom_low_operand_t* operand =
            loom_low_descriptor_operand(descriptor_set, descriptor, i);
        if (loom_low_operand_role_is_packet_operand(operand->role)) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "low descriptor %" PRIu32
                                  " uses low.const but has packet operands",
                                  descriptor_index);
        }
      }
      if (descriptor_layout->effect_count != 0) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "low descriptor %" PRIu32 " uses low.const but has %" PRIu16
            " effect rows",
            descriptor_index, descriptor_layout->effect_count);
      }
      return iree_ok_status();
    case LOOM_LOW_DESCRIPTOR_OP_KIND_COND_BR:
      if (descriptor->result_count != 0) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "low descriptor %" PRIu32
                                " uses low.op.cond_br but has %" PRIu16
                                " results",
                                descriptor_index, descriptor->result_count);
      }
      if (descriptor_layout->effect_count != 1 ||
          descriptor_set->effects[descriptor_layout->effect_start].kind !=
              LOOM_LOW_EFFECT_KIND_CONTROL) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "low descriptor %" PRIu32
            " uses low.op.cond_br without exactly one control effect",
            descriptor_index);
      }
      if (!iree_all_bits_set(descriptor->flags,
                             LOOM_LOW_DESCRIPTOR_FLAG_SIDE_EFFECTING |
                                 LOOM_LOW_DESCRIPTOR_FLAG_TERMINATOR)) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "low descriptor %" PRIu32
            " uses low.op.cond_br without side-effecting and terminator flags",
            descriptor_index);
      }
      return iree_ok_status();
    default:
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low descriptor %" PRIu32 " has invalid operation kind %u",
          descriptor_index, (unsigned)descriptor_layout->op_kind);
  }
}

static iree_status_t loom_low_verify_descriptor_state_operands(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor, uint32_t descriptor_index) {
  for (uint16_t i = 0; i < descriptor->operand_count; ++i) {
    const loom_low_operand_t* operand =
        loom_low_descriptor_operand(descriptor_set, descriptor, i);
    const uint16_t state_flags =
        operand->flags &
        (LOOM_LOW_OPERAND_FLAG_STATE_READ | LOOM_LOW_OPERAND_FLAG_STATE_WRITE);
    if (iree_any_bit_set(operand->flags,
                         LOOM_LOW_OPERAND_FLAG_SCHEDULE_ONLY_STATE)) {
      if (!iree_any_bit_set(operand->flags, LOOM_LOW_OPERAND_FLAG_IMPLICIT)) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "low descriptor %" PRIu32 " operand row %" PRIu16
            " has schedule-only state without the implicit flag",
            descriptor_index, i);
      }
      if (!iree_any_bit_set(state_flags, LOOM_LOW_OPERAND_FLAG_STATE_READ)) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "low descriptor %" PRIu32 " operand row %" PRIu16
            " has schedule-only state without a state read flag",
            descriptor_index, i);
      }
      if (iree_any_bit_set(state_flags, LOOM_LOW_OPERAND_FLAG_STATE_WRITE)) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "low descriptor %" PRIu32 " operand row %" PRIu16
            " has schedule-only state with a state write flag",
            descriptor_index, i);
      }
    }
    if (state_flags == 0) {
      continue;
    }
    if (operand->reg_class_alt_count != 1) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low descriptor %" PRIu32 " state operand row %" PRIu16
          " must name exactly one register-class alternative",
          descriptor_index, i);
    }
    const uint32_t alt_index = operand->reg_class_alt_start;
    if (alt_index >= descriptor_set->reg_class_alt_count) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "low descriptor %" PRIu32
                              " state operand row %" PRIu16
                              " has an out-of-range register-class "
                              "alternative",
                              descriptor_index, i);
    }
    const loom_low_reg_class_alt_t* alt =
        &descriptor_set->reg_class_alts[alt_index];
    if (iree_any_bit_set(alt->flags, LOOM_LOW_REG_CLASS_ALT_FLAG_IMMEDIATE) ||
        alt->reg_class_id == LOOM_LOW_REG_CLASS_NONE ||
        alt->reg_class_id >= descriptor_set->reg_class_count) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low descriptor %" PRIu32
                              " state operand row %" PRIu16
                              " must name one concrete register class",
                              descriptor_index, i);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_storage_lease_attachment_unit_count(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor, uint32_t descriptor_index,
    const loom_low_descriptor_storage_lease_t* lease,
    uint16_t* out_unit_count) {
  *out_unit_count = 0;
  if (lease->attachment == LOOM_LOW_STORAGE_LEASE_ATTACHMENT_RESULT) {
    if (lease->attachment_index >= descriptor->result_count) {
      return iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "low descriptor %" PRIu32 " storage lease references result %" PRIu16
          " but descriptor has only %" PRIu16 " results",
          descriptor_index, lease->attachment_index, descriptor->result_count);
    }
    const loom_low_operand_t* result = loom_low_descriptor_operand(
        descriptor_set, descriptor, lease->attachment_index);
    *out_unit_count = result->unit_count;
    return iree_ok_status();
  }

  uint16_t packet_operand_count = 0;
  for (uint16_t operand_index = descriptor->result_count;
       operand_index < descriptor->operand_count; ++operand_index) {
    const loom_low_operand_t* operand =
        loom_low_descriptor_operand(descriptor_set, descriptor, operand_index);
    if (!loom_low_operand_role_is_packet_operand(operand->role)) {
      continue;
    }
    ++packet_operand_count;
    if (operand->source_value_index == lease->attachment_index) {
      *out_unit_count = operand->unit_count;
      return iree_ok_status();
    }
  }
  return iree_make_status(
      IREE_STATUS_OUT_OF_RANGE,
      "low descriptor %" PRIu32
      " storage lease references packet operand %" PRIu16
      " but descriptor has only %" PRIu16 " packet operands",
      descriptor_index, lease->attachment_index, packet_operand_count);
}

static iree_status_t loom_low_verify_storage_lease(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor, uint32_t descriptor_index,
    uint16_t descriptor_lease_index) {
  const uint32_t lease_index =
      loom_low_descriptor_layout(descriptor_set, descriptor)
          ->storage_lease_start +
      descriptor_lease_index;
  const loom_low_descriptor_storage_lease_t* lease =
      &descriptor_set->storage_leases[lease_index];
  if (lease->kind == LOOM_LOW_STORAGE_LEASE_UNKNOWN) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low storage lease %" PRIu32 " has unknown kind",
                            lease_index);
  }
  if (!loom_low_storage_lease_kind_is_valid(lease->kind)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low storage lease %" PRIu32 " has invalid kind %u",
                            lease_index, (unsigned)lease->kind);
  }
  if (lease->attachment == LOOM_LOW_STORAGE_LEASE_ATTACHMENT_UNKNOWN) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low storage lease %" PRIu32 " has unknown attachment", lease_index);
  }
  if (!loom_low_storage_lease_attachment_is_valid(lease->attachment)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low storage lease %" PRIu32
                            " has invalid attachment %u",
                            lease_index, (unsigned)lease->attachment);
  }
  if (lease->release_scope == LOOM_LOW_STORAGE_LEASE_RELEASE_SCOPE_UNKNOWN) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low storage lease %" PRIu32 " has unknown release scope", lease_index);
  }
  if (!loom_low_storage_lease_release_scope_is_valid(lease->release_scope)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low storage lease %" PRIu32
                            " has invalid release scope %u",
                            lease_index, (unsigned)lease->release_scope);
  }
  IREE_RETURN_IF_ERROR(
      loom_low_verify_known_flags(lease->flags, LOOM_LOW_STORAGE_LEASE_FLAG_ALL,
                                  "storage lease", lease_index));
  if (iree_all_bits_set(
          lease->flags,
          LOOM_LOW_STORAGE_LEASE_FLAG_RELEASE_BEFORE_BOUNDARY |
              LOOM_LOW_STORAGE_LEASE_FLAG_MAY_CARRY_ACROSS_BOUNDARY)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low storage lease %" PRIu32
        " both releases before and carries across a block boundary",
        lease_index);
  }
  if (lease->unit_count == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low storage lease %" PRIu32 " has zero unit count",
                            lease_index);
  }
  if (lease->release_class_id == UINT16_MAX) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low storage lease %" PRIu32 " has no release class", lease_index);
  }
  if (lease->release_action_id == 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low storage lease %" PRIu32 " has no release action", lease_index);
  }
  if (lease->release_reason_id == UINT16_MAX) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low storage lease %" PRIu32 " has no release reason", lease_index);
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_non_empty_required_string(
      descriptor_set, lease->release_class_name_string_ref,
      "storage_lease.release_class", NULL));
  IREE_RETURN_IF_ERROR(loom_low_verify_non_empty_required_string(
      descriptor_set, lease->release_action_name_string_ref,
      "storage_lease.release_action", NULL));
  IREE_RETURN_IF_ERROR(loom_low_verify_non_empty_required_string(
      descriptor_set, lease->release_reason_name_string_ref,
      "storage_lease.release_reason", NULL));

  uint16_t attachment_unit_count = 0;
  IREE_RETURN_IF_ERROR(loom_low_verify_storage_lease_attachment_unit_count(
      descriptor_set, descriptor, descriptor_index, lease,
      &attachment_unit_count));
  if (lease->unit_offset > attachment_unit_count ||
      lease->unit_count > attachment_unit_count - lease->unit_offset) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "low descriptor %" PRIu32 " storage lease %" PRIu16
        " unit range [%" PRIu32 ", %" PRIu32
        ") exceeds attached value unit count %" PRIu16,
        descriptor_index, descriptor_lease_index, lease->unit_offset,
        lease->unit_offset + lease->unit_count, attachment_unit_count);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_descriptor(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_schedule_model_t* schedule_model,
    uint32_t descriptor_index) {
  const loom_low_descriptor_t* descriptor =
      &descriptor_set->descriptors[descriptor_index];
  const loom_low_descriptor_view_t* descriptor_view =
      &descriptor_set->descriptor_views[descriptor_index];
  IREE_RETURN_IF_ERROR(loom_low_verify_known_flags(
      descriptor->flags,
      LOOM_LOW_DESCRIPTOR_FLAG_SIDE_EFFECTING |
          LOOM_LOW_DESCRIPTOR_FLAG_TERMINATOR |
          LOOM_LOW_DESCRIPTOR_FLAG_DEAD_REMOVABLE |
          LOOM_LOW_DESCRIPTOR_FLAG_PSEUDO | LOOM_LOW_DESCRIPTOR_FLAG_BARRIER |
          LOOM_LOW_DESCRIPTOR_FLAG_EARLY_CLOBBER |
          LOOM_LOW_DESCRIPTOR_FLAG_VARIADIC_OPERANDS |
          LOOM_LOW_DESCRIPTOR_FLAG_ALLOCATION_MOVE |
          LOOM_LOW_DESCRIPTOR_FLAG_UNIQUE_IDENTITY |
          LOOM_LOW_DESCRIPTOR_FLAG_ENUM_IMMEDIATES |
          LOOM_LOW_DESCRIPTOR_FLAG_SAFE_TO_SPECULATE |
          LOOM_LOW_DESCRIPTOR_FLAG_STATE_ASSIGNMENT |
          LOOM_LOW_DESCRIPTOR_FLAG_LATE_READ |
          LOOM_LOW_DESCRIPTOR_FLAG_TIED_RESULTS |
          LOOM_LOW_DESCRIPTOR_FLAG_IDEMPOTENT_STATE_UPDATE |
          LOOM_LOW_DESCRIPTOR_FLAG_READ_ONLY_DATA_IMMEDIATES,
      "descriptor", descriptor_index));
  const uint16_t identity_ordinal = descriptor->identity_ordinal;
  if (identity_ordinal >= descriptor_set->descriptor_identity_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "low descriptor %" PRIu32
                            " identity ordinal %" PRIu16
                            " is outside the %" PRIu32 "-row identity catalog",
                            descriptor_index, identity_ordinal,
                            descriptor_set->descriptor_identity_count);
  }
  const loom_low_descriptor_identity_t* identity =
      &descriptor_set->descriptor_identities[identity_ordinal];
  iree_string_view_t descriptor_key = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_low_verify_non_empty_required_string(
      descriptor_set, identity->key_string_ref, "descriptor_identity.key",
      &descriptor_key));
  IREE_RETURN_IF_ERROR(loom_low_verify_optional_string(
      descriptor_set, identity->semantic_tag_string_ref,
      "descriptor_identity.semantic_tag"));
  const uint64_t expected_stable_id =
      loom_low_descriptor_stable_id_from_key(descriptor_key);
  const uint64_t stable_id =
      loom_low_descriptor_stable_id_at(descriptor_set, descriptor_index);
  if (stable_id == LOOM_LOW_STABLE_ID_NONE || stable_id != expected_stable_id) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low descriptor %" PRIu32
        " key '%.*s' has absent or mismatched stable ID 0x%016" PRIx64
        " (expected 0x%016" PRIx64 ")",
        descriptor_index, (int)descriptor_key.size, descriptor_key.data,
        stable_id, expected_stable_id);
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_optional_string(
      descriptor_set, descriptor->mnemonic_string_ref, "descriptor.mnemonic"));
  const loom_low_descriptor_layout_t* descriptor_layout =
      loom_low_descriptor_layout(descriptor_set, descriptor);
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      descriptor_layout->feature_mask_word_start,
      descriptor_layout->feature_mask_word_count,
      descriptor_set->feature_mask_word_count, "feature_mask_words"));
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      descriptor->operand_start, descriptor->operand_count,
      descriptor_set->operand_index_count, "operand_indices"));
  if (descriptor->result_count > descriptor->operand_count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low descriptor %" PRIu32 " has result count %" PRIu16
        " greater than operand count %" PRIu16,
        descriptor_index, descriptor->result_count, descriptor->operand_count);
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      descriptor_layout->immediate_start, descriptor_layout->immediate_count,
      descriptor_set->immediate_count, "immediates"));
  bool has_enum_immediates = false;
  bool has_read_only_data_immediates = false;
  for (uint16_t i = 0; i < descriptor_layout->immediate_count; ++i) {
    const loom_low_immediate_t* immediate =
        &descriptor_set
             ->immediates[descriptor_layout->immediate_start + (uint32_t)i];
    has_enum_immediates |= immediate->kind == LOOM_LOW_IMMEDIATE_KIND_ENUM;
    has_read_only_data_immediates |= iree_any_bit_set(
        immediate->flags, LOOM_LOW_IMMEDIATE_FLAG_READ_ONLY_DATA);
  }
  if (iree_any_bit_set(descriptor->flags,
                       LOOM_LOW_DESCRIPTOR_FLAG_ENUM_IMMEDIATES) !=
      has_enum_immediates) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low descriptor %" PRIu32
        " enum-immediates summary does not match its immediate rows",
        descriptor_index);
  }
  if (iree_any_bit_set(descriptor->flags,
                       LOOM_LOW_DESCRIPTOR_FLAG_READ_ONLY_DATA_IMMEDIATES) !=
      has_read_only_data_immediates) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low descriptor %" PRIu32
        " read-only-data-immediates summary does not match its immediate rows",
        descriptor_index);
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      descriptor_layout->effect_start, descriptor_layout->effect_count,
      descriptor_set->effect_count, "effects"));
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      descriptor_layout->constraint_start, descriptor_layout->constraint_count,
      descriptor_set->constraint_count, "constraints"));
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      descriptor_layout->storage_lease_start,
      descriptor_layout->storage_lease_count,
      descriptor_set->storage_lease_count, "storage_leases"));
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      descriptor_layout->operand_form_start,
      descriptor_layout->operand_form_count, descriptor_set->operand_form_count,
      "operand_forms"));
  if (descriptor_view->schedule_class_id != LOOM_LOW_SCHEDULE_CLASS_NONE &&
      descriptor_view->schedule_class_id >=
          descriptor_set->schedule_class_count) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "low descriptor %" PRIu32 " references schedule class %" PRIu16
        " but only %" PRIu16 " classes exist",
        descriptor_index, descriptor_view->schedule_class_id,
        descriptor_set->schedule_class_count);
  }
  if (descriptor_view->schedule_class_id != LOOM_LOW_SCHEDULE_CLASS_NONE &&
      loom_low_schedule_model_schedule_class_row_id(
          schedule_model, descriptor_view->schedule_class_id) >=
          schedule_model->schedule_class_row_count) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "low descriptor %" PRIu32 " maps schedule class %" PRIu16
        " outside %" PRIu16 " rows",
        descriptor_index, descriptor_view->schedule_class_id,
        schedule_model->schedule_class_row_count);
  }
  if (descriptor_view->schedule_class_id == LOOM_LOW_SCHEDULE_CLASS_NONE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor %" PRIu32
                            " has no schedule class; use an explicit fallback "
                            "schedule class for unknown scheduling",
                            descriptor_index);
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_descriptor_operand_roles(
      descriptor_set, descriptor, descriptor_index));
  IREE_RETURN_IF_ERROR(loom_low_verify_descriptor_op_kind(
      descriptor_set, descriptor, descriptor_index));
  IREE_RETURN_IF_ERROR(loom_low_verify_descriptor_state_operands(
      descriptor_set, descriptor, descriptor_index));
  IREE_RETURN_IF_ERROR(loom_low_verify_descriptor_encoding_contract(
      descriptor_set, descriptor, descriptor_index));
  IREE_RETURN_IF_ERROR(loom_low_verify_descriptor_effect_contract(
      descriptor_set, schedule_model, descriptor, descriptor_index));
  IREE_RETURN_IF_ERROR(
      loom_low_verify_descriptor_constraints(descriptor_set, descriptor));
  for (uint16_t i = 0; i < descriptor_layout->storage_lease_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_verify_storage_lease(
        descriptor_set, descriptor, descriptor_index, i));
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_descriptor_operand_forms(
      descriptor_set, descriptor, descriptor_index));
  IREE_RETURN_IF_ERROR(loom_low_verify_descriptor_operand_encoding_fields(
      descriptor_set, descriptor, descriptor_index));
  return loom_low_verify_descriptor_canonical_asm_form(descriptor_set,
                                                       descriptor_index);
}

static iree_status_t loom_low_verify_operand(
    const loom_low_descriptor_set_t* descriptor_set, uint32_t operand_index) {
  const loom_low_operand_t* operand = &descriptor_set->operands[operand_index];
  IREE_RETURN_IF_ERROR(loom_low_verify_known_flags(
      operand->flags,
      LOOM_LOW_OPERAND_FLAG_IMPLICIT | LOOM_LOW_OPERAND_FLAG_TIED |
          LOOM_LOW_OPERAND_FLAG_EARLY_CLOBBER | LOOM_LOW_OPERAND_FLAG_OPTIONAL |
          LOOM_LOW_OPERAND_FLAG_STATE_READ | LOOM_LOW_OPERAND_FLAG_STATE_WRITE |
          LOOM_LOW_OPERAND_FLAG_SCHEDULE_ONLY_STATE |
          LOOM_LOW_OPERAND_FLAG_REMATERIALIZABLE |
          LOOM_LOW_OPERAND_FLAG_STORAGE_CONTINUATION |
          LOOM_LOW_OPERAND_FLAG_VARIADIC,
      "operand", operand_index));
  IREE_RETURN_IF_ERROR(loom_low_verify_required_string(
      descriptor_set, operand->field_name_string_ref, "operand.field_name"));
  if (operand->role == LOOM_LOW_OPERAND_ROLE_UNKNOWN) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low operand %" PRIu32 " has unknown role",
                            operand_index);
  }
  if (!loom_low_operand_role_is_valid(operand->role)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low operand %" PRIu32 " has invalid role %u",
                            operand_index, (unsigned)operand->role);
  }
  if (!loom_low_operand_source_binding_is_valid(operand->source_binding)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low operand %" PRIu32
                            " has invalid source binding %u",
                            operand_index, (unsigned)operand->source_binding);
  }
  if (operand->source_binding != LOOM_LOW_OPERAND_SOURCE_BINDING_NONE &&
      !loom_low_operand_role_is_packet_operand(operand->role)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low operand %" PRIu32
        " has source binding %u but is not a packet operand",
        operand_index, (unsigned)operand->source_binding);
  }
  if (operand->rematerialization_source_operand_plus_one != 0 &&
      (operand->role != LOOM_LOW_OPERAND_ROLE_RESULT ||
       !iree_any_bit_set(operand->flags,
                         LOOM_LOW_OPERAND_FLAG_REMATERIALIZABLE))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low operand %" PRIu32
        " has a rematerialization source without a rematerializable result",
        operand_index);
  }
  if (!loom_low_operand_address_map_kind_is_valid(operand->address_map_kind)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low operand %" PRIu32
                            " has invalid address map %u",
                            operand_index, (unsigned)operand->address_map_kind);
  }
  if (operand->address_map_kind == LOOM_LOW_OPERAND_ADDRESS_MAP_DIRECT &&
      (operand->addressable_unit_count != 0 || operand->address_state_slot)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low operand %" PRIu32
        " has a direct address map with a window or state slot",
        operand_index);
  }
  if (operand->address_map_kind == LOOM_LOW_OPERAND_ADDRESS_MAP_TARGET_STATE &&
      !operand->address_state_slot) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low operand %" PRIu32
                            " has a target-state map without a state slot",
                            operand_index);
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      operand->reg_class_alt_start, operand->reg_class_alt_count,
      descriptor_set->reg_class_alt_count, "reg_class_alts"));
  for (uint16_t i = 0; i < operand->reg_class_alt_count; ++i) {
    const loom_low_reg_class_alt_t* lhs =
        &descriptor_set
             ->reg_class_alts[operand->reg_class_alt_start + (uint32_t)i];
    for (uint16_t j = i + 1; j < operand->reg_class_alt_count; ++j) {
      const loom_low_reg_class_alt_t* rhs =
          &descriptor_set
               ->reg_class_alts[operand->reg_class_alt_start + (uint32_t)j];
      if (lhs->reg_class_id == rhs->reg_class_id &&
          lhs->register_part_id != rhs->register_part_id) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "low operand %" PRIu32
            " has ambiguous register parts for register class %" PRIu16,
            operand_index, lhs->reg_class_id);
      }
    }
  }
  if (operand->address_map_kind != LOOM_LOW_OPERAND_ADDRESS_MAP_DIRECT) {
    if (operand->role != LOOM_LOW_OPERAND_ROLE_RESULT &&
        !loom_low_operand_role_is_packet_operand(operand->role)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low operand %" PRIu32
          " has a bounded address map without an SSA value operand",
          operand_index);
    }
    if (operand->addressable_unit_count == 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low operand %" PRIu32
          " has a bounded address map with no addressable units",
          operand_index);
    }
    if (operand->address_map_kind == LOOM_LOW_OPERAND_ADDRESS_MAP_LOW_SUBSET &&
        operand->addressable_unit_count < operand->unit_count) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low operand %" PRIu32
          " has a bounded address map that covers fewer units than the "
          "operand consumes",
          operand_index);
    }
    bool has_concrete_alt = false;
    for (uint16_t i = 0; i < operand->reg_class_alt_count; ++i) {
      const uint16_t alt_index = operand->reg_class_alt_start + i;
      const loom_low_reg_class_alt_t* alt =
          &descriptor_set->reg_class_alts[alt_index];
      if (!iree_any_bit_set(alt->flags,
                            LOOM_LOW_REG_CLASS_ALT_FLAG_IMMEDIATE) &&
          alt->reg_class_id != LOOM_LOW_REG_CLASS_NONE) {
        has_concrete_alt = true;
        break;
      }
    }
    if (!has_concrete_alt) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low operand %" PRIu32
          " has a bounded address map without a concrete register-class "
          "alternative",
          operand_index);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_immediate(
    const loom_low_descriptor_set_t* descriptor_set, uint32_t immediate_index) {
  const loom_low_immediate_t* immediate =
      &descriptor_set->immediates[immediate_index];
  IREE_RETURN_IF_ERROR(loom_low_verify_known_flags(
      immediate->flags,
      LOOM_LOW_IMMEDIATE_FLAG_SYMBOLIC | LOOM_LOW_IMMEDIATE_FLAG_RELATIVE |
          LOOM_LOW_IMMEDIATE_FLAG_DEFAULT_VALUE |
          LOOM_LOW_IMMEDIATE_FLAG_READ_ONLY_DATA |
          LOOM_LOW_IMMEDIATE_FLAG_DATA_SYMBOL,
      "immediate", immediate_index));
  IREE_RETURN_IF_ERROR(loom_low_verify_required_string(
      descriptor_set, immediate->field_name_string_ref,
      "immediate.field_name"));
  if (immediate->kind == LOOM_LOW_IMMEDIATE_KIND_UNKNOWN) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low immediate %" PRIu32 " has unknown kind",
                            immediate_index);
  }
  if (!loom_low_immediate_kind_is_valid(immediate->kind)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low immediate %" PRIu32 " has invalid kind %u",
                            immediate_index, (unsigned)immediate->kind);
  }
  if (iree_all_bits_set(immediate->flags,
                        LOOM_LOW_IMMEDIATE_FLAG_READ_ONLY_DATA |
                            LOOM_LOW_IMMEDIATE_FLAG_DATA_SYMBOL)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low data-symbol immediate %" PRIu32
        " marks both an embedded read-only payload and a linked data symbol",
        immediate_index);
  }
  if (immediate->kind == LOOM_LOW_IMMEDIATE_KIND_SYMBOL) {
    if (iree_any_bit_set(immediate->flags,
                         LOOM_LOW_IMMEDIATE_FLAG_SYMBOLIC |
                             LOOM_LOW_IMMEDIATE_FLAG_DEFAULT_VALUE)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low symbol immediate %" PRIu32
                              " cannot have a default or optional relocation",
                              immediate_index);
    }
  } else if (iree_any_bit_set(immediate->flags,
                              LOOM_LOW_IMMEDIATE_FLAG_READ_ONLY_DATA |
                                  LOOM_LOW_IMMEDIATE_FLAG_DATA_SYMBOL)) {
    if (immediate->kind != LOOM_LOW_IMMEDIATE_KIND_ORDINAL) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low data-symbol immediate %" PRIu32
                              " is not ordinal",
                              immediate_index);
    }
    if (!iree_any_bit_set(immediate->flags, LOOM_LOW_IMMEDIATE_FLAG_SYMBOLIC)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low data-symbol immediate %" PRIu32
                              " is not symbolic",
                              immediate_index);
    }
  }
  if (immediate->kind == LOOM_LOW_IMMEDIATE_KIND_ENUM) {
    if (immediate->enum_domain_id == LOOM_LOW_ENUM_DOMAIN_NONE) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low enum immediate %" PRIu32 " has no enum domain", immediate_index);
    }
    if (immediate->enum_domain_id >= descriptor_set->enum_domain_count) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "low enum immediate %" PRIu32
                              " references enum domain %" PRIu16
                              " but only %" PRIu32 " domains exist",
                              immediate_index, immediate->enum_domain_id,
                              descriptor_set->enum_domain_count);
    }
  } else if (immediate->enum_domain_id != LOOM_LOW_ENUM_DOMAIN_NONE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low non-enum immediate %" PRIu32
                            " references enum domain %" PRIu16,
                            immediate_index, immediate->enum_domain_id);
  }
  if (immediate->bit_width > 64) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low immediate %" PRIu32
                            " has unsupported bit width %" PRIu16,
                            immediate_index, immediate->bit_width);
  }
  if (immediate->value_step == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low immediate %" PRIu32 " has zero value step",
                            immediate_index);
  }
  if (immediate->kind == LOOM_LOW_IMMEDIATE_KIND_ENUM &&
      immediate->value_step != 1) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low enum immediate %" PRIu32
                            " has non-unit value step %" PRIu64,
                            immediate_index, immediate->value_step);
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      immediate->encoding_slice_start, immediate->encoding_slice_count,
      descriptor_set->immediate_encoding_slice_count,
      "immediate_encoding_slices"));
  if (immediate->encoding_field_id != 0 &&
      immediate->encoding_slice_count != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low immediate %" PRIu32
                            " uses both direct and sliced encoding fields",
                            immediate_index);
  }
  if (immediate->encoding_subfield_offset != 0) {
    const uint16_t encoding_bit_offset =
        (uint16_t)(immediate->encoding_subfield_offset - 1u);
    if (immediate->encoding_field_id == 0 ||
        immediate->encoding_slice_count != 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low immediate %" PRIu32
          " encoding subfield requires one direct encoding field",
          immediate_index);
    }
    if (immediate->bit_width == 0 ||
        encoding_bit_offset > 64u - immediate->bit_width) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "low immediate %" PRIu32
                              " encoding subfield range [%" PRIu16 ", %" PRIu16
                              ") does not fit 64 bits",
                              immediate_index, encoding_bit_offset,
                              encoding_bit_offset + immediate->bit_width);
    }
  }
  if (immediate->encoding_slice_count != 0) {
    uint64_t covered_bits = 0;
    for (uint16_t i = 0; i < immediate->encoding_slice_count; ++i) {
      const uint32_t slice_index = immediate->encoding_slice_start + i;
      const loom_low_immediate_encoding_slice_t* slice =
          &descriptor_set->immediate_encoding_slices[slice_index];
      if (slice->encoding_field_id == 0) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "low immediate encoding slice %" PRIu32
                                " has encoding field id zero",
                                slice_index);
      }
      if (slice->bit_count == 0 || slice->bit_count > 64 ||
          slice->source_bit_offset > immediate->bit_width ||
          slice->bit_count > immediate->bit_width - slice->source_bit_offset) {
        return iree_make_status(
            IREE_STATUS_OUT_OF_RANGE,
            "low immediate encoding slice %" PRIu32
            " source range [%u, %u) exceeds immediate %" PRIu32
            " bit width %" PRIu16,
            slice_index, slice->source_bit_offset,
            slice->source_bit_offset + slice->bit_count, immediate_index,
            immediate->bit_width);
      }
      const uint64_t slice_bits = loom_low_descriptor_bit_mask(slice->bit_count)
                                  << slice->source_bit_offset;
      if (iree_any_bit_set(covered_bits, slice_bits)) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "low immediate encoding slice %" PRIu32
            " overlaps another slice for immediate %" PRIu32,
            slice_index, immediate_index);
      }
      covered_bits |= slice_bits;
    }
    const uint64_t expected_bits =
        loom_low_descriptor_bit_mask(immediate->bit_width);
    if (covered_bits != expected_bits) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low immediate %" PRIu32
                              " encoding slices cover 0x%016" PRIx64
                              " instead of 0x%016" PRIx64,
                              immediate_index, covered_bits, expected_bits);
    }
  }
  if (!iree_any_bit_set(immediate->flags,
                        LOOM_LOW_IMMEDIATE_FLAG_DEFAULT_VALUE)) {
    if (immediate->default_value != 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low immediate %" PRIu32
                              " has a default value without the "
                              "default-value flag",
                              immediate_index);
    }
    return iree_ok_status();
  }
  switch (immediate->kind) {
    case LOOM_LOW_IMMEDIATE_KIND_SIGNED: {
      const int64_t maximum = immediate->unsigned_max > INT64_MAX
                                  ? INT64_MAX
                                  : (int64_t)immediate->unsigned_max;
      if (immediate->default_value < immediate->signed_min ||
          immediate->default_value > maximum) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "low signed immediate %" PRIu32
                                " default value %" PRId64 " is out of range",
                                immediate_index, immediate->default_value);
      }
      break;
    }
    case LOOM_LOW_IMMEDIATE_KIND_UNSIGNED:
      // I64 attributes carry the bits of full-width unsigned immediates.
      if ((uint64_t)immediate->default_value > immediate->unsigned_max) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "low unsigned immediate %" PRIu32
                                " default value %" PRId64 " is out of range",
                                immediate_index, immediate->default_value);
      }
      break;
    case LOOM_LOW_IMMEDIATE_KIND_ORDINAL:
      if (immediate->default_value < 0 ||
          (uint64_t)immediate->default_value > immediate->unsigned_max) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "low ordinal immediate %" PRIu32
                                " default value %" PRId64 " is out of range",
                                immediate_index, immediate->default_value);
      }
      break;
    case LOOM_LOW_IMMEDIATE_KIND_ENUM: {
      const loom_low_enum_domain_t* domain =
          &descriptor_set->enum_domains[immediate->enum_domain_id];
      IREE_RETURN_IF_ERROR(loom_low_verify_span(
          domain->value_start, domain->value_count,
          descriptor_set->enum_value_count, "enum_values"));
      bool found = false;
      for (uint16_t i = 0; i < domain->value_count; ++i) {
        const loom_low_enum_value_t* value =
            &descriptor_set->enum_values[domain->value_start + i];
        if (value->value == immediate->default_value) {
          found = true;
          break;
        }
      }
      if (!found) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "low enum immediate %" PRIu32
                                " default value %" PRId64
                                " is not in its enum domain",
                                immediate_index, immediate->default_value);
      }
      break;
    }
    default:
      break;
  }
  if (immediate->kind == LOOM_LOW_IMMEDIATE_KIND_SIGNED) {
    if (!loom_low_signed_value_is_multiple(immediate->default_value,
                                           immediate->value_step)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low signed immediate %" PRIu32 " default value %" PRId64
          " is not a multiple of %" PRIu64,
          immediate_index, immediate->default_value, immediate->value_step);
    }
  } else if (immediate->kind == LOOM_LOW_IMMEDIATE_KIND_UNSIGNED ||
             immediate->kind == LOOM_LOW_IMMEDIATE_KIND_ORDINAL) {
    if ((uint64_t)immediate->default_value % immediate->value_step != 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low immediate %" PRIu32 " default value %" PRId64
                              " is not a multiple of %" PRIu64,
                              immediate_index, immediate->default_value,
                              immediate->value_step);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_enum_domain(
    const loom_low_descriptor_set_t* descriptor_set,
    uint32_t enum_domain_index) {
  const loom_low_enum_domain_t* domain =
      &descriptor_set->enum_domains[enum_domain_index];
  IREE_RETURN_IF_ERROR(loom_low_verify_required_string(
      descriptor_set, domain->name_string_ref, "enum_domain.name"));
  IREE_RETURN_IF_ERROR(
      loom_low_verify_span(domain->value_start, domain->value_count,
                           descriptor_set->enum_value_count, "enum_values"));
  if (domain->value_count == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low enum domain %" PRIu32 " has no values",
                            enum_domain_index);
  }
  iree_string_view_t previous_token = iree_string_view_empty();
  for (uint16_t i = 0; i < domain->value_count; ++i) {
    const uint32_t value_index = domain->value_start + i;
    const loom_low_enum_value_t* value =
        &descriptor_set->enum_values[value_index];
    iree_string_view_t token = iree_string_view_empty();
    IREE_RETURN_IF_ERROR(loom_low_descriptor_set_string_impl(
        descriptor_set, value->token_string_ref, /*allow_none=*/false, &token));
    if (i != 0 && iree_string_view_compare(previous_token, token) >= 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "low enum domain %" PRIu32
                              " value tokens are not strictly sorted",
                              enum_domain_index);
    }
    previous_token = token;
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_enum_value(
    const loom_low_descriptor_set_t* descriptor_set,
    uint32_t enum_value_index) {
  const loom_low_enum_value_t* value =
      &descriptor_set->enum_values[enum_value_index];
  return loom_low_verify_required_string(
      descriptor_set, value->token_string_ref, "enum_value.token");
}

static iree_status_t loom_low_verify_reg_class(
    const loom_low_descriptor_set_t* descriptor_set, uint32_t reg_class_index) {
  const loom_low_reg_class_t* reg_class =
      &descriptor_set->reg_classes[reg_class_index];
  if (reg_class->name_string_ref == LOOM_STRING_REF_NONE) {
    if (reg_class->target_bank_id != 0 || reg_class->flags != 0 ||
        reg_class->alloc_unit_bits != 0 || reg_class->allocatable_count != 0 ||
        reg_class->storage.fixed_locations.fixed_location_base != 0 ||
        reg_class->storage.fixed_locations.fixed_location_count != 0 ||
        reg_class->alias_set_id != 0 || reg_class->spill_unit_bits != 0 ||
        reg_class->spill_alignment_log2 != 0 ||
        reg_class->full_register_part_mask != 0 ||
        reg_class->spill_slot_space != 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "absent register class slot %" PRIu32
                              " has non-empty storage properties",
                              reg_class_index);
    }
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_known_flags(
      reg_class->flags,
      LOOM_LOW_REG_CLASS_FLAG_VIRTUAL_ONLY | LOOM_LOW_REG_CLASS_FLAG_PHYSICAL |
          LOOM_LOW_REG_CLASS_FLAG_REFERENCE |
          LOOM_LOW_REG_CLASS_FLAG_UNSPILLABLE |
          LOOM_LOW_REG_CLASS_FLAG_EXPLICIT_PHYSICAL_REGISTERS |
          LOOM_LOW_REG_CLASS_FLAG_EVEN_ALIGNED_TUPLES |
          LOOM_LOW_REG_CLASS_FLAG_CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES |
          LOOM_LOW_REG_CLASS_FLAG_EXCHANGE |
          LOOM_LOW_REG_CLASS_FLAG_LANE_MASKED |
          LOOM_LOW_REG_CLASS_FLAG_EXECUTION_MASK |
          LOOM_LOW_REG_CLASS_FLAG_COMPOSED_EXCHANGE |
          LOOM_LOW_REG_CLASS_FLAG_DEFERRED_SPILL,
      "register class", reg_class_index));
  IREE_RETURN_IF_ERROR(loom_low_verify_required_string(
      descriptor_set, reg_class->name_string_ref, "reg_class.name"));
  if (reg_class->alloc_unit_bits == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low register class %" PRIu32
                            " has zero allocation-unit width",
                            reg_class_index);
  }
  if (reg_class->full_register_part_mask == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low register class %" PRIu32
                            " has an empty full register-part mask",
                            reg_class_index);
  }
  if (!loom_low_spill_slot_space_is_valid(
          (loom_low_spill_slot_space_t)reg_class->spill_slot_space)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low register class %" PRIu32 " has unknown spill slot space %u",
        reg_class_index, (unsigned)reg_class->spill_slot_space);
  }
  const bool is_virtual_only =
      iree_all_bits_set(reg_class->flags, LOOM_LOW_REG_CLASS_FLAG_VIRTUAL_ONLY);
  const bool is_physical =
      iree_all_bits_set(reg_class->flags, LOOM_LOW_REG_CLASS_FLAG_PHYSICAL);
  const bool uses_explicit_physical_registers = iree_all_bits_set(
      reg_class->flags, LOOM_LOW_REG_CLASS_FLAG_EXPLICIT_PHYSICAL_REGISTERS);
  const bool uses_contiguous_physical_register_candidates = iree_all_bits_set(
      reg_class->flags,
      LOOM_LOW_REG_CLASS_FLAG_CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES);
  const uint16_t fixed_location_base =
      uses_explicit_physical_registers
          ? 0
          : reg_class->storage.fixed_locations.fixed_location_base;
  const uint16_t fixed_location_count =
      uses_explicit_physical_registers
          ? 0
          : reg_class->storage.fixed_locations.fixed_location_count;
  if (is_virtual_only == is_physical) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low register class %" PRIu32
        " must name exactly one virtual or physical storage kind",
        reg_class_index);
  }
  if (is_virtual_only && reg_class->allocatable_count != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low virtual register class %" PRIu32
                            " has non-zero allocatable count %" PRIu16,
                            reg_class_index, reg_class->allocatable_count);
  }
  if (is_virtual_only &&
      (fixed_location_base != 0 || fixed_location_count != 0)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low virtual register class %" PRIu32
                            " has a non-empty fixed-location window",
                            reg_class_index);
  }
  if (is_physical && reg_class->allocatable_count == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low physical register class %" PRIu32
                            " has zero allocatable count",
                            reg_class_index);
  }
  if (uses_explicit_physical_registers && !is_physical) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low register class %" PRIu32
        " uses explicit physical registers without the physical flag",
        reg_class_index);
  }
  if (uses_contiguous_physical_register_candidates &&
      !uses_explicit_physical_registers) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low register class %" PRIu32
        " uses contiguous physical register candidates without explicit "
        "physical registers",
        reg_class_index);
  }
  if (uses_explicit_physical_registers && reg_class->alias_set_id != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low explicit physical register class %" PRIu32
                            " has a linear alias contract",
                            reg_class_index);
  }
  if (uses_explicit_physical_registers) {
    IREE_RETURN_IF_ERROR(
        loom_low_verify_span(reg_class->physical_register_candidate_start,
                             reg_class->allocatable_count,
                             descriptor_set->physical_register_candidate_count,
                             "physical_register_candidate_ids"));
    for (uint16_t i = 0; i < reg_class->allocatable_count; ++i) {
      const uint16_t physical_register_id =
          descriptor_set->physical_register_candidate_ids
              [reg_class->physical_register_candidate_start + i];
      if (physical_register_id >= descriptor_set->physical_register_count) {
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "low register class %" PRIu32
                                " candidate %" PRIu16
                                " references physical register %" PRIu16
                                " but only %" PRIu32 " registers exist",
                                reg_class_index, i, physical_register_id,
                                descriptor_set->physical_register_count);
      }
      if (reg_class->storage.explicit_registers.atomic_unit_count !=
          descriptor_set->physical_registers[physical_register_id]
              .atomic_unit_count) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "low register class %" PRIu32
                                " candidate %" PRIu16
                                " has inconsistent atomic unit count",
                                reg_class_index, i);
      }
    }
  } else if (reg_class->physical_register_candidate_start != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low linear register class %" PRIu32
                            " has a physical-register candidate start",
                            reg_class_index);
  }
  if (fixed_location_count == 0 && fixed_location_base != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low physical register class %" PRIu32
                            " has fixed-location base %" PRIu16
                            " without a count",
                            reg_class_index, fixed_location_base);
  }
  const uint32_t fixed_location_end =
      (uint32_t)fixed_location_base + fixed_location_count;
  if (fixed_location_end > UINT16_MAX + UINT32_C(1)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low physical register class %" PRIu32 " fixed-location range [%" PRIu16
        ", %" PRIu32 ") exceeds the u16 location namespace",
        reg_class_index, fixed_location_base, fixed_location_end);
  }
  if (fixed_location_count != 0 &&
      fixed_location_base < reg_class->allocatable_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low physical register class %" PRIu32
                            " fixed-location range begins at %" PRIu16
                            " inside its %" PRIu16 " allocatable locations",
                            reg_class_index, fixed_location_base,
                            reg_class->allocatable_count);
  }
  if (reg_class->spill_unit_bits == 0 ||
      (reg_class->spill_alignment_log2 & 15u) >
          (reg_class->spill_alignment_log2 >> 4)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low register class %" PRIu32
                            " has invalid spill width or alignment limits",
                            reg_class_index);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_physical_register(
    const loom_low_descriptor_set_t* descriptor_set,
    uint32_t physical_register_index) {
  const loom_low_physical_register_t* physical_register =
      &descriptor_set->physical_registers[physical_register_index];
  IREE_RETURN_IF_ERROR(loom_low_verify_required_string(
      descriptor_set, physical_register->name_string_ref,
      "physical_register.name"));
  if (physical_register->atomic_unit_count == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low physical register %" PRIu32
                            " has no atomic units",
                            physical_register_index);
  }
  return loom_low_verify_span(
      physical_register->atomic_unit_start,
      physical_register->atomic_unit_count,
      descriptor_set->physical_register_atomic_unit_count,
      "physical_register_atomic_units");
}

static iree_status_t loom_low_verify_physical_register_view(
    const loom_low_descriptor_set_t* descriptor_set,
    uint32_t physical_register_view_index) {
  const loom_low_physical_register_view_t* view =
      &descriptor_set->physical_register_views[physical_register_view_index];
  if (view->physical_register_id >= descriptor_set->physical_register_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "low physical register view %" PRIu32
                            " references physical register %" PRIu16
                            " but only %" PRIu32 " registers exist",
                            physical_register_view_index,
                            view->physical_register_id,
                            descriptor_set->physical_register_count);
  }
  if (view->reg_class_id >= descriptor_set->reg_class_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "low physical register view %" PRIu32
                            " references register class %" PRIu16
                            " but only %" PRIu32 " classes exist",
                            physical_register_view_index, view->reg_class_id,
                            descriptor_set->reg_class_count);
  }
  if (view->unit_count < 2) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low physical register view %" PRIu32
                            " has fewer than two units",
                            physical_register_view_index);
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      view->unit_candidate_ordinal_start, view->unit_count,
      descriptor_set->physical_register_view_unit_candidate_ordinal_count,
      "physical_register_view_unit_candidate_ordinals"));
  const loom_low_reg_class_t* reg_class =
      &descriptor_set->reg_classes[view->reg_class_id];
  if (loom_low_reg_class_uses_contiguous_physical_register_candidates(
          reg_class)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low physical register view %" PRIu32
                            " references a contiguous-candidate register class",
                            physical_register_view_index);
  }
  for (uint16_t i = 0; i < view->unit_count; ++i) {
    const uint16_t candidate_ordinal =
        descriptor_set->physical_register_view_unit_candidate_ordinals
            [view->unit_candidate_ordinal_start + i];
    if (candidate_ordinal >= reg_class->allocatable_count) {
      return iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "low physical register view %" PRIu32 " unit %" PRIu16
          " references candidate ordinal %" PRIu16 " but class %" PRIu16
          " has only %" PRIu16 " candidates",
          physical_register_view_index, i, candidate_ordinal,
          view->reg_class_id, reg_class->allocatable_count);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_register_part(
    const loom_low_descriptor_set_t* descriptor_set,
    uint32_t register_part_index) {
  const loom_low_register_part_t* register_part =
      &descriptor_set->register_parts[register_part_index];
  IREE_RETURN_IF_ERROR(loom_low_verify_required_string(
      descriptor_set, register_part->name_string_ref, "register_part.name"));
  if (register_part->reg_class_id >= descriptor_set->reg_class_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "low register part %" PRIu32
                            " references register class %" PRIu16
                            " but only %" PRIu32 " classes exist",
                            register_part_index, register_part->reg_class_id,
                            descriptor_set->reg_class_count);
  }
  if (register_part->mask == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low register part %" PRIu32 " has an empty mask",
                            register_part_index);
  }
  const loom_low_reg_class_t* reg_class =
      &descriptor_set->reg_classes[register_part->reg_class_id];
  // Shared part tables retain rows used only by other descriptor views.
  if (reg_class->name_string_ref == LOOM_STRING_REF_NONE) {
    return iree_ok_status();
  }
  if ((register_part->mask & ~reg_class->full_register_part_mask) != 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low register part %" PRIu32 " mask 0x%08" PRIx32
        " exceeds register class %" PRIu16 " full mask 0x%08" PRIx32,
        register_part_index, register_part->mask, register_part->reg_class_id,
        reg_class->full_register_part_mask);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_reg_class_alt(
    const loom_low_descriptor_set_t* descriptor_set, uint32_t alt_index) {
  const loom_low_reg_class_alt_t* alt =
      &descriptor_set->reg_class_alts[alt_index];
  IREE_RETURN_IF_ERROR(loom_low_verify_known_flags(
      alt->flags,
      LOOM_LOW_REG_CLASS_ALT_FLAG_PREFERRED |
          LOOM_LOW_REG_CLASS_ALT_FLAG_IMMEDIATE |
          LOOM_LOW_REG_CLASS_ALT_FLAG_PHYSICAL_ONLY |
          LOOM_LOW_REG_CLASS_ALT_FLAG_LATE_READ,
      "register-class alternative", alt_index));
  const bool is_immediate =
      (alt->flags & LOOM_LOW_REG_CLASS_ALT_FLAG_IMMEDIATE) != 0;
  const bool is_late_read =
      iree_any_bit_set(alt->flags, LOOM_LOW_REG_CLASS_ALT_FLAG_LATE_READ);
  if ((is_immediate && is_late_read) ||
      (!is_late_read && alt->late_read_subgroup_size != 0)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low register-class alternative %" PRIu32
                            " has inconsistent late-read timing",
                            alt_index);
  }
  if (is_immediate) {
    if (alt->reg_class_id != LOOM_LOW_REG_CLASS_NONE) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low register-class alternative %" PRIu32
          " marks an immediate but also references register class %" PRIu16,
          alt_index, alt->reg_class_id);
    }
    if (alt->register_part_id != LOOM_LOW_REGISTER_PART_NONE) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low register-class alternative %" PRIu32
          " marks an immediate but also references register part %" PRIu16,
          alt_index, alt->register_part_id);
    }
    return iree_ok_status();
  }
  if (alt->reg_class_id >= descriptor_set->reg_class_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "low register-class alternative %" PRIu32
                            " references register class %" PRIu16
                            " but only %" PRIu32 " classes exist",
                            alt_index, alt->reg_class_id,
                            descriptor_set->reg_class_count);
  }
  if (alt->register_part_id == LOOM_LOW_REGISTER_PART_NONE) {
    return iree_ok_status();
  }
  if (alt->register_part_id >= descriptor_set->register_part_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "low register-class alternative %" PRIu32
                            " references register part %" PRIu16
                            " but only %" PRIu32 " register parts exist",
                            alt_index, alt->register_part_id,
                            descriptor_set->register_part_count);
  }
  const loom_low_register_part_t* register_part =
      &descriptor_set->register_parts[alt->register_part_id];
  if (register_part->reg_class_id != alt->reg_class_id) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low register-class alternative %" PRIu32 " for register class %" PRIu16
        " uses register part %" PRIu16 " for register class %" PRIu16,
        alt_index, alt->reg_class_id, alt->register_part_id,
        register_part->reg_class_id);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_schedule_class(
    const loom_low_schedule_model_t* schedule_model,
    uint32_t schedule_class_index) {
  const loom_low_schedule_class_t* schedule_class =
      &schedule_model->schedule_classes[schedule_class_index];
  IREE_RETURN_IF_ERROR(loom_low_verify_known_flags(
      schedule_class->flags,
      LOOM_LOW_SCHEDULE_CLASS_FLAG_MAY_LOAD |
          LOOM_LOW_SCHEDULE_CLASS_FLAG_MAY_STORE |
          LOOM_LOW_SCHEDULE_CLASS_FLAG_MAY_CALL |
          LOOM_LOW_SCHEDULE_CLASS_FLAG_CONTROL |
          LOOM_LOW_SCHEDULE_CLASS_FLAG_DISJOINT_ISSUE_USES,
      "schedule class", schedule_class_index));
  if (schedule_class->latency_kind == LOOM_LOW_LATENCY_KIND_UNKNOWN) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low schedule class %" PRIu32
                            " has unknown latency kind",
                            schedule_class_index);
  }
  if (!loom_low_latency_kind_is_valid(schedule_class->latency_kind)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low schedule class %" PRIu32 " has invalid latency kind %u",
        schedule_class_index, (unsigned)schedule_class->latency_kind);
  }
  if (schedule_class->model_quality == LOOM_LOW_MODEL_QUALITY_UNKNOWN) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low schedule class %" PRIu32
                            " has unknown model quality",
                            schedule_class_index);
  }
  if (!loom_low_model_quality_is_valid(schedule_class->model_quality)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low schedule class %" PRIu32 " has invalid model quality %u",
        schedule_class_index, (unsigned)schedule_class->model_quality);
  }
  if (schedule_class->model_quality == LOOM_LOW_MODEL_QUALITY_EXACT &&
      schedule_class->latency_kind != LOOM_LOW_LATENCY_KIND_EXACT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low schedule class %" PRIu32
                            " has exact model quality without exact latency",
                            schedule_class_index);
  }
  if (schedule_class->model_quality == LOOM_LOW_MODEL_QUALITY_FALLBACK &&
      schedule_class->latency_kind != LOOM_LOW_LATENCY_KIND_VARIABLE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low schedule class %" PRIu32
                            " is a fallback model without variable latency",
                            schedule_class_index);
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      schedule_class->issue_use_start, schedule_class->issue_use_count,
      schedule_model->issue_use_count, "issue_uses"));
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      schedule_class->hazard_start, schedule_class->hazard_count,
      schedule_model->hazard_count, "hazards"));
  IREE_RETURN_IF_ERROR(loom_low_verify_span(
      schedule_class->pressure_delta_start,
      schedule_class->pressure_delta_count,
      schedule_model->pressure_delta_count, "pressure_deltas"));
  return iree_ok_status();
}

static iree_status_t loom_low_verify_issue_use(
    const loom_low_schedule_model_t* schedule_model, uint32_t issue_use_index) {
  const loom_low_issue_use_t* issue_use =
      &schedule_model->issue_uses[issue_use_index];
  if (issue_use->resource_id >= schedule_model->resource_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "low issue-use %" PRIu32
                            " references resource %" PRIu16 " but only %" PRIu32
                            " resources exist",
                            issue_use_index, issue_use->resource_id,
                            (uint32_t)schedule_model->resource_count);
  }
  if (issue_use->cycles == 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low issue-use %" PRIu32 " has zero occupied cycles", issue_use_index);
  }
  if (issue_use->units == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low issue-use %" PRIu32
                            " consumes zero resource units",
                            issue_use_index);
  }
  if (issue_use->kind != LOOM_LOW_ISSUE_USE_KIND_REQUIRED &&
      issue_use->kind != LOOM_LOW_ISSUE_USE_KIND_RESERVED) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low issue-use %" PRIu32 " has invalid kind %u",
                            issue_use_index, (unsigned)issue_use->kind);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_issue_use_capacity(
    const loom_low_schedule_model_t* schedule_model, uint32_t issue_use_index) {
  const loom_low_issue_use_t* issue_use =
      &schedule_model->issue_uses[issue_use_index];
  const loom_low_resource_t* resource =
      &schedule_model->resources[issue_use->resource_id];
  if (issue_use->units > resource->capacity_per_cycle) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low issue-use %" PRIu32 " consumes %" PRIu16
        " units of resource %" PRIu16 " with capacity %" PRIu16,
        issue_use_index, issue_use->units, issue_use->resource_id,
        resource->capacity_per_cycle);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_resource(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_schedule_model_t* schedule_model, uint32_t resource_index) {
  const loom_low_resource_t* resource =
      &schedule_model->resources[resource_index];
  IREE_RETURN_IF_ERROR(loom_low_verify_required_string(
      descriptor_set, resource->name_string_ref, "resource.name"));
  if (resource->kind == LOOM_LOW_RESOURCE_KIND_UNKNOWN) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low resource %" PRIu32 " has unknown kind",
                            resource_index);
  }
  if (!loom_low_resource_kind_is_valid(resource->kind)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low resource %" PRIu32 " has invalid kind %u",
                            resource_index, (unsigned)resource->kind);
  }
  if (resource->capacity_per_cycle == 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low resource %" PRIu32 " has zero capacity per cycle", resource_index);
  }
  return iree_ok_status();
}

static bool loom_low_resources_share_capacity(
    const loom_low_schedule_model_t* schedule_model, uint16_t lhs_resource_id,
    uint16_t rhs_resource_id) {
  const uint16_t lhs_group =
      schedule_model->resources[lhs_resource_id].contention_group_id;
  const uint16_t rhs_group =
      schedule_model->resources[rhs_resource_id].contention_group_id;
  return lhs_resource_id == rhs_resource_id ||
         (lhs_group != 0 && lhs_group == rhs_group);
}

static iree_status_t loom_low_verify_schedule_class_minimum_issue_cycles(
    const loom_low_schedule_model_t* schedule_model,
    uint32_t schedule_class_index) {
  const loom_low_schedule_class_t* schedule_class =
      &schedule_model->schedule_classes[schedule_class_index];
  uint64_t expected_minimum_issue_cycles = 0;
  for (uint16_t i = 0; i < schedule_class->issue_use_count; ++i) {
    const uint32_t issue_use_index = schedule_class->issue_use_start + i;
    const loom_low_issue_use_t* issue_use =
        &schedule_model->issue_uses[issue_use_index];
    if (issue_use->kind != LOOM_LOW_ISSUE_USE_KIND_REQUIRED) {
      continue;
    }
    bool is_first_required_use_of_resource = true;
    for (uint16_t j = 0; j < i; ++j) {
      const loom_low_issue_use_t* previous_issue_use =
          &schedule_model->issue_uses[schedule_class->issue_use_start + j];
      if (previous_issue_use->kind == LOOM_LOW_ISSUE_USE_KIND_REQUIRED &&
          loom_low_resources_share_capacity(schedule_model,
                                            previous_issue_use->resource_id,
                                            issue_use->resource_id)) {
        is_first_required_use_of_resource = false;
        break;
      }
    }
    if (!is_first_required_use_of_resource) {
      continue;
    }

    uint64_t resource_unit_cycles = 0;
    for (uint16_t j = i; j < schedule_class->issue_use_count; ++j) {
      const loom_low_issue_use_t* matching_issue_use =
          &schedule_model->issue_uses[schedule_class->issue_use_start + j];
      if (matching_issue_use->kind == LOOM_LOW_ISSUE_USE_KIND_REQUIRED &&
          loom_low_resources_share_capacity(schedule_model,
                                            matching_issue_use->resource_id,
                                            issue_use->resource_id)) {
        resource_unit_cycles +=
            (uint64_t)matching_issue_use->cycles * matching_issue_use->units;
      }
    }
    const uint16_t capacity =
        schedule_model->resources[issue_use->resource_id].capacity_per_cycle;
    const uint64_t resource_cycles = 1 + (resource_unit_cycles - 1) / capacity;
    if (resource_cycles > expected_minimum_issue_cycles) {
      expected_minimum_issue_cycles = resource_cycles;
    }
  }
  if (expected_minimum_issue_cycles > UINT16_MAX ||
      schedule_class->minimum_issue_cycles != expected_minimum_issue_cycles) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low schedule class %" PRIu32 " declares minimum issue cycles %" PRIu16
        " but its resource rows derive %" PRIu64,
        schedule_class_index, schedule_class->minimum_issue_cycles,
        expected_minimum_issue_cycles);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_descriptor_schedule_model(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_schedule_model_t* schedule_model,
    uint32_t descriptor_index) {
  const loom_low_descriptor_view_t* descriptor_view =
      &descriptor_set->descriptor_views[descriptor_index];
  const uint16_t schedule_class_id = descriptor_view->schedule_class_id;
  const uint16_t schedule_class_row_id =
      loom_low_schedule_model_schedule_class_row_id(schedule_model,
                                                    schedule_class_id);
  const loom_low_schedule_class_t* schedule_class =
      &schedule_model->schedule_classes[schedule_class_row_id];
  for (uint16_t i = 0; i < schedule_class->issue_use_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_verify_issue_use_capacity(
        schedule_model, schedule_class->issue_use_start + i));
  }
  return loom_low_verify_schedule_class_minimum_issue_cycles(
      schedule_model, schedule_class_row_id);
}

static iree_status_t loom_low_verify_effect(uint32_t effect_index,
                                            const loom_low_effect_t* effect) {
  IREE_RETURN_IF_ERROR(loom_low_verify_known_flags(
      effect->flags,
      LOOM_LOW_EFFECT_FLAG_ORDERED | LOOM_LOW_EFFECT_FLAG_DEPENDENCY |
          LOOM_LOW_EFFECT_FLAG_SUPPORTS_NON_TEMPORAL |
          LOOM_LOW_EFFECT_FLAG_PRESERVES_REGISTER_STATE,
      "effect", effect_index));
  if (iree_any_bit_set(effect->flags,
                       LOOM_LOW_EFFECT_FLAG_PRESERVES_REGISTER_STATE) &&
      effect->kind != LOOM_LOW_EFFECT_KIND_BARRIER) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low effect %" PRIu32
                            " preserves register state without a barrier",
                            effect_index);
  }
  if (iree_any_bit_set(effect->flags,
                       LOOM_LOW_EFFECT_FLAG_SUPPORTS_NON_TEMPORAL) &&
      !loom_low_effect_is_memory_access(effect)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "low effect %" PRIu32
        " supports non-temporal access without a memory read or write",
        effect_index);
  }
  if (effect->kind == LOOM_LOW_EFFECT_KIND_UNKNOWN) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low effect %" PRIu32 " has unknown kind",
                            effect_index);
  }
  if (!loom_low_effect_kind_is_valid(effect->kind)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low effect %" PRIu32 " has invalid kind %u",
                            effect_index, (unsigned)effect->kind);
  }
  if (!loom_low_memory_space_is_valid(effect->memory_space)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low effect %" PRIu32
                            " has invalid memory space %u",
                            effect_index, (unsigned)effect->memory_space);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_constraint(
    uint32_t constraint_index, const loom_low_constraint_t* constraint) {
  if (constraint->kind == LOOM_LOW_CONSTRAINT_KIND_UNKNOWN) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low constraint %" PRIu32 " has unknown kind",
                            constraint_index);
  }
  if (!loom_low_constraint_kind_is_valid(constraint->kind)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low constraint %" PRIu32 " has invalid kind %u",
                            constraint_index, (unsigned)constraint->kind);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_hazard(
    const loom_low_schedule_model_t* schedule_model, uint32_t hazard_index) {
  const loom_low_hazard_t* hazard = &schedule_model->hazards[hazard_index];
  if (hazard->kind == LOOM_LOW_HAZARD_KIND_UNKNOWN) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low hazard %" PRIu32 " has unknown kind",
                            hazard_index);
  }
  if (!loom_low_hazard_kind_is_valid(hazard->kind)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low hazard %" PRIu32 " has invalid kind %u",
                            hazard_index, (unsigned)hazard->kind);
  }
  if (hazard->reference_kind == LOOM_LOW_HAZARD_REFERENCE_KIND_UNKNOWN) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low hazard %" PRIu32 " has unknown reference kind",
                            hazard_index);
  }
  if (!loom_low_hazard_reference_kind_is_valid(hazard->reference_kind)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low hazard %" PRIu32
                            " has invalid reference kind %u",
                            hazard_index, (unsigned)hazard->reference_kind);
  }
  if (hazard->reference_kind == LOOM_LOW_HAZARD_REFERENCE_KIND_RESOURCE &&
      hazard->reference_id >= schedule_model->resource_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "low hazard %" PRIu32
                            " references resource %" PRIu16 " but only %" PRIu32
                            " resources exist",
                            hazard_index, hazard->reference_id,
                            (uint32_t)schedule_model->resource_count);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_pressure_delta(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_schedule_model_t* schedule_model,
    uint32_t pressure_delta_index) {
  const loom_low_pressure_delta_t* pressure_delta =
      &schedule_model->pressure_deltas[pressure_delta_index];
  if (pressure_delta->reg_class_id >= descriptor_set->reg_class_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "low pressure delta %" PRIu32
                            " references register class %" PRIu16
                            " but only %" PRIu32 " classes exist",
                            pressure_delta_index, pressure_delta->reg_class_id,
                            descriptor_set->reg_class_count);
  }
  return iree_ok_status();
}

static iree_status_t loom_low_verify_schedule_model(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_schedule_model_t* schedule_model) {
  IREE_RETURN_IF_ERROR(
      loom_low_verify_schedule_model_tables_present(schedule_model));
  for (uint16_t i = 0; i < descriptor_set->schedule_class_count; ++i) {
    const uint16_t schedule_class_row_id =
        loom_low_schedule_model_schedule_class_row_id(schedule_model, i);
    if (schedule_class_row_id >= schedule_model->schedule_class_row_count) {
      return iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "low schedule model maps canonical class %" PRIu16 " to row %" PRIu16
          " but only %" PRIu16 " rows exist",
          i, schedule_class_row_id, schedule_model->schedule_class_row_count);
    }
    IREE_RETURN_IF_ERROR(
        loom_low_verify_schedule_class(schedule_model, schedule_class_row_id));
  }
  for (uint32_t i = 0; i < schedule_model->issue_use_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_verify_issue_use(schedule_model, i));
  }
  for (uint32_t i = 0; i < schedule_model->resource_count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_low_verify_resource(descriptor_set, schedule_model, i));
  }
  for (uint32_t i = 0; i < descriptor_set->descriptor_ordinal_count; ++i) {
    if (!loom_low_descriptor_set_has_descriptor(descriptor_set, i)) {
      continue;
    }
    IREE_RETURN_IF_ERROR(
        loom_low_verify_descriptor(descriptor_set, schedule_model, i));
    IREE_RETURN_IF_ERROR(loom_low_verify_descriptor_schedule_model(
        descriptor_set, schedule_model, i));
  }
  for (uint32_t i = 0; i < schedule_model->hazard_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_verify_hazard(schedule_model, i));
  }
  for (uint32_t i = 0; i < schedule_model->pressure_delta_count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_low_verify_pressure_delta(descriptor_set, schedule_model, i));
  }
  return iree_ok_status();
}

iree_status_t loom_low_descriptor_set_verify(
    const loom_low_descriptor_set_t* descriptor_set) {
  if (descriptor_set == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor set is required");
  }
  if (descriptor_set->abi_version != LOOM_LOW_DESCRIPTOR_SET_ABI_VERSION) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor set ABI version %" PRIu32
                            " does not match supported version %u",
                            descriptor_set->abi_version,
                            LOOM_LOW_DESCRIPTOR_SET_ABI_VERSION);
  }
  if (descriptor_set->asm_form_count > UINT16_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "low descriptor set asm form count %" PRIu32
                            " exceeds the compact canonical ordinal limit %u",
                            descriptor_set->asm_form_count, UINT16_MAX);
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_tables_present(descriptor_set));
  iree_string_view_t set_key = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_low_verify_non_empty_required_string(
      descriptor_set, descriptor_set->key_string_ref, "set.key", &set_key));
  iree_string_view_t target_key = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_low_descriptor_set_string_impl(
      descriptor_set, descriptor_set->target_key_string_ref,
      /*allow_none=*/true, &target_key));
  IREE_RETURN_IF_ERROR(loom_low_verify_stable_id_field(
      descriptor_set->stable_id, set_key, "stable_id"));
  IREE_RETURN_IF_ERROR(loom_low_verify_stable_id_field(
      descriptor_set->target_stable_id, target_key, "target_stable_id"));
  IREE_RETURN_IF_ERROR(loom_low_verify_optional_string(
      descriptor_set, descriptor_set->feature_key_string_ref, "set.feature"));

  // Operand forms can reference a later descriptor before its full validation.
  // Establish every selected layout index before following those references.
  for (uint32_t i = 0; i < descriptor_set->descriptor_ordinal_count; ++i) {
    if (!loom_low_descriptor_set_has_descriptor(descriptor_set, i)) {
      continue;
    }
    const uint16_t layout_index = descriptor_set->descriptors[i].layout_index;
    if (layout_index >= descriptor_set->descriptor_layout_count) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "low descriptor %" PRIu32 " layout index %" PRIu16
                              " is out of range",
                              i, layout_index);
    }
  }

  for (uint32_t i = 0; i < descriptor_set->operand_index_count; ++i) {
    if (descriptor_set->operand_indices[i] >= descriptor_set->operand_count) {
      return iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "low operand index %" PRIu32 " references operand row %" PRIu16
          " but only %" PRIu32 " rows exist",
          i, descriptor_set->operand_indices[i], descriptor_set->operand_count);
    }
  }
  for (uint32_t i = 0; i < descriptor_set->operand_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_verify_operand(descriptor_set, i));
  }
  for (uint32_t i = 0; i < descriptor_set->immediate_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_verify_immediate(descriptor_set, i));
  }
  for (uint32_t i = 0; i < descriptor_set->enum_domain_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_verify_enum_domain(descriptor_set, i));
  }
  for (uint32_t i = 0; i < descriptor_set->enum_value_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_verify_enum_value(descriptor_set, i));
  }
  for (uint32_t i = 0; i < descriptor_set->effect_count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_low_verify_effect(i, &descriptor_set->effects[i]));
  }
  for (uint32_t i = 0; i < descriptor_set->constraint_count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_low_verify_constraint(i, &descriptor_set->constraints[i]));
  }
  for (uint32_t i = 0; i < descriptor_set->reg_class_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_verify_reg_class(descriptor_set, i));
  }
  for (uint32_t i = 0; i < descriptor_set->physical_register_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_verify_physical_register(descriptor_set, i));
  }
  for (uint32_t i = 0; i < descriptor_set->physical_register_view_count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_low_verify_physical_register_view(descriptor_set, i));
  }
  for (uint32_t i = 0; i < descriptor_set->register_part_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_verify_register_part(descriptor_set, i));
  }
  for (uint32_t i = 0; i < descriptor_set->reg_class_alt_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_verify_reg_class_alt(descriptor_set, i));
  }
  for (uint32_t i = 0; i < descriptor_set->schedule_class_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_verify_required_string(
        descriptor_set, descriptor_set->schedule_class_name_string_refs[i],
        "schedule_class.name"));
  }
  uint64_t previous_schedule_model_id = LOOM_LOW_STABLE_ID_NONE;
  for (uint16_t i = 0; i < descriptor_set->schedule_model_count; ++i) {
    const loom_low_schedule_model_entry_t* entry =
        &descriptor_set->schedule_models[i];
    if (entry->stable_id == LOOM_LOW_STABLE_ID_NONE ||
        entry->stable_id <= previous_schedule_model_id) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low schedule model entry %" PRIu16
          " has absent, duplicate, or unordered stable ID 0x%016" PRIx64,
          i, entry->stable_id);
    }
    if (entry->model == NULL) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "low schedule model entry %" PRIu16 " has no model", i);
    }
    previous_schedule_model_id = entry->stable_id;
    IREE_RETURN_IF_ERROR(
        loom_low_verify_schedule_model(descriptor_set, entry->model));
  }
  IREE_RETURN_IF_ERROR(loom_low_verify_asm_forms(descriptor_set));
  return loom_low_verify_descriptor_refs(descriptor_set);
}

static iree_status_t loom_low_descriptor_set_key(
    const loom_low_descriptor_set_t* descriptor_set,
    iree_string_view_t* out_key) {
  *out_key = iree_string_view_empty();
  if (descriptor_set == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor set is required");
  }
  IREE_RETURN_IF_ERROR(loom_low_descriptor_set_string_impl(
      descriptor_set, descriptor_set->key_string_ref, /*allow_none=*/false,
      out_key));
  if (iree_string_view_is_empty(*out_key)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor set key is empty");
  }
  return iree_ok_status();
}

iree_status_t loom_low_descriptor_registry_verify(
    const loom_low_descriptor_registry_t* registry) {
  if (registry == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor registry is required");
  }
  if (registry->descriptor_set_count != 0 &&
      registry->descriptor_sets == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor registry entries are required");
  }
  if (registry->descriptor_set_provider_count != 0 &&
      registry->descriptor_set_providers == NULL) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "low descriptor registry providers are required");
  }
  iree_host_size_t descriptor_set_count =
      loom_low_descriptor_registry_descriptor_set_count(registry);
  for (iree_host_size_t i = 0; i < descriptor_set_count; ++i) {
    const loom_low_descriptor_set_t* descriptor_set =
        loom_low_descriptor_registry_descriptor_set_at(registry, i);
    IREE_RETURN_IF_ERROR(loom_low_descriptor_set_verify(descriptor_set));
    iree_string_view_t key = iree_string_view_empty();
    IREE_RETURN_IF_ERROR(loom_low_descriptor_set_key(descriptor_set, &key));
    for (iree_host_size_t j = i + 1; j < descriptor_set_count; ++j) {
      const loom_low_descriptor_set_t* other_descriptor_set =
          loom_low_descriptor_registry_descriptor_set_at(registry, j);
      iree_string_view_t other_key = iree_string_view_empty();
      IREE_RETURN_IF_ERROR(
          loom_low_descriptor_set_key(other_descriptor_set, &other_key));
      if (iree_string_view_equal(key, other_key)) {
        return iree_make_status(
            IREE_STATUS_ALREADY_EXISTS,
            "low descriptor registry has duplicate descriptor set key '%.*s'",
            (int)key.size, key.data);
      }
      if (descriptor_set->stable_id == other_descriptor_set->stable_id) {
        return iree_make_status(
            IREE_STATUS_ALREADY_EXISTS,
            "low descriptor registry has duplicate descriptor set stable ID "
            "0x%016" PRIx64,
            descriptor_set->stable_id);
      }
    }
  }
  return iree_ok_status();
}
