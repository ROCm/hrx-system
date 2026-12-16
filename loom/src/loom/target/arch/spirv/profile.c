// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/spirv/profile.h"

#include <string.h>

#include "iree/base/internal/arena.h"
#include "loom/target/arch/spirv/records/target_records.h"

static iree_status_t loom_spirv_target_profile_allocate_copy(
    iree_arena_allocator_t* arena, const void* source,
    iree_host_size_t byte_length, void** out_copy) {
  *out_copy = NULL;
  if (byte_length == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate(arena, byte_length, out_copy));
  memcpy(*out_copy, source, byte_length);
  return iree_ok_status();
}

static bool loom_spirv_target_profile_accumulate_name_bytes(
    const iree_string_view_t name, iree_host_size_t* total_byte_length) {
  return iree_host_size_checked_add(*total_byte_length, name.size,
                                    total_byte_length);
}

static void loom_spirv_target_profile_copy_name(iree_string_view_t source,
                                                char** storage_cursor,
                                                iree_string_view_t* out_name) {
  if (iree_string_view_is_empty(source)) {
    *out_name = iree_string_view_empty();
    return;
  }
  memcpy(*storage_cursor, source.data, source.size);
  *out_name = iree_make_string_view(*storage_cursor, source.size);
  *storage_cursor += source.size;
}

static iree_status_t loom_spirv_target_profile_copy_cooperative_properties(
    const loom_spirv_cooperative_property_set_t* source,
    iree_arena_allocator_t* arena,
    loom_spirv_cooperative_property_set_t* out_properties) {
  *out_properties = (loom_spirv_cooperative_property_set_t){
      .feature_bits = source->feature_bits,
      .matrix_property_count = source->matrix_property_count,
      .matrix_shape_span_count = source->matrix_shape_span_count,
      .vector_property_count = source->vector_property_count,
      .vector_shape_span_count = source->vector_shape_span_count,
  };

  IREE_RETURN_IF_ERROR(loom_spirv_target_profile_allocate_copy(
      arena, source->matrix_properties,
      source->matrix_property_count * sizeof(*source->matrix_properties),
      (void**)&out_properties->matrix_properties));
  IREE_RETURN_IF_ERROR(loom_spirv_target_profile_allocate_copy(
      arena, source->matrix_shape_spans,
      source->matrix_shape_span_count * sizeof(*source->matrix_shape_spans),
      (void**)&out_properties->matrix_shape_spans));
  IREE_RETURN_IF_ERROR(loom_spirv_target_profile_allocate_copy(
      arena, source->vector_properties,
      source->vector_property_count * sizeof(*source->vector_properties),
      (void**)&out_properties->vector_properties));
  IREE_RETURN_IF_ERROR(loom_spirv_target_profile_allocate_copy(
      arena, source->vector_shape_spans,
      source->vector_shape_span_count * sizeof(*source->vector_shape_spans),
      (void**)&out_properties->vector_shape_spans));

  iree_host_size_t name_storage_byte_length = 0;
  for (uint16_t i = 0; i < source->matrix_property_count; ++i) {
    if (!loom_spirv_target_profile_accumulate_name_bytes(
            source->matrix_properties[i].name, &name_storage_byte_length)) {
      return iree_make_status(
          IREE_STATUS_RESOURCE_EXHAUSTED,
          "SPIR-V cooperative property names exceed addressable storage");
    }
  }
  for (uint16_t i = 0; i < source->vector_property_count; ++i) {
    if (!loom_spirv_target_profile_accumulate_name_bytes(
            source->vector_properties[i].name, &name_storage_byte_length)) {
      return iree_make_status(
          IREE_STATUS_RESOURCE_EXHAUSTED,
          "SPIR-V cooperative property names exceed addressable storage");
    }
  }
  char* name_storage = NULL;
  if (name_storage_byte_length != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate(arena, name_storage_byte_length,
                                             (void**)&name_storage));
  }
  char* name_storage_cursor = name_storage;
  loom_spirv_cooperative_matrix_property_t* matrix_properties =
      (loom_spirv_cooperative_matrix_property_t*)
          out_properties->matrix_properties;
  for (uint16_t i = 0; i < out_properties->matrix_property_count; ++i) {
    loom_spirv_target_profile_copy_name(matrix_properties[i].name,
                                        &name_storage_cursor,
                                        &matrix_properties[i].name);
  }
  loom_spirv_cooperative_vector_property_t* vector_properties =
      (loom_spirv_cooperative_vector_property_t*)
          out_properties->vector_properties;
  for (uint16_t i = 0; i < out_properties->vector_property_count; ++i) {
    loom_spirv_target_profile_copy_name(vector_properties[i].name,
                                        &name_storage_cursor,
                                        &vector_properties[i].name);
  }
  return iree_ok_status();
}

static iree_status_t loom_spirv_target_profile_project_facts(
    const loom_target_profile_t* base_profile, iree_arena_allocator_t* arena,
    loom_target_facts_t* base_facts) {
  const loom_spirv_target_profile_t* profile =
      loom_spirv_target_profile_cast(base_profile);
  IREE_ASSERT(profile != NULL);
  loom_spirv_target_facts_t* facts = (loom_spirv_target_facts_t*)base_facts;
  facts->base.selector = profile->requires_glsl450
                             ? LOOM_SPIRV_TARGET_KIND_VULKAN1_3_GLSL450
                             : LOOM_SPIRV_TARGET_KIND_VULKAN1_3;
  facts->subgroup = profile->subgroup;
  if (profile->cooperative_properties != NULL) {
    return loom_spirv_target_profile_copy_cooperative_properties(
        profile->cooperative_properties, arena, &facts->cooperative_properties);
  }

  loom_spirv_feature_set_t feature_set = {
      .atom_bits = facts->base.storage.config.contract_feature_bits,
  };
  loom_spirv_cooperative_property_set_prepare(&feature_set,
                                              &facts->cooperative_properties);
  return iree_ok_status();
}

static bool loom_spirv_profile_matrix_equal(
    const loom_spirv_cooperative_matrix_property_t* lhs,
    const loom_spirv_cooperative_matrix_property_t* rhs) {
  return iree_string_view_equal(lhs->name, rhs->name) &&
         lhs->required_feature_bits == rhs->required_feature_bits &&
         lhs->m_size == rhs->m_size && lhs->n_size == rhs->n_size &&
         lhs->k_size == rhs->k_size && lhs->lhs_type == rhs->lhs_type &&
         lhs->rhs_type == rhs->rhs_type &&
         lhs->accumulator_type == rhs->accumulator_type &&
         lhs->result_type == rhs->result_type && lhs->scope == rhs->scope &&
         lhs->layout_flags == rhs->layout_flags &&
         lhs->storage_class_flags == rhs->storage_class_flags &&
         lhs->operand_flags == rhs->operand_flags &&
         lhs->mul_add_descriptor_ref == rhs->mul_add_descriptor_ref;
}

static bool loom_spirv_profile_vector_equal(
    const loom_spirv_cooperative_vector_property_t* lhs,
    const loom_spirv_cooperative_vector_property_t* rhs) {
  return iree_string_view_equal(lhs->name, rhs->name) &&
         lhs->required_feature_bits == rhs->required_feature_bits &&
         lhs->m_size == rhs->m_size && lhs->k_size == rhs->k_size &&
         lhs->input_type == rhs->input_type &&
         lhs->input_interpretation == rhs->input_interpretation &&
         lhs->matrix_interpretation == rhs->matrix_interpretation &&
         lhs->bias_interpretation == rhs->bias_interpretation &&
         lhs->result_type == rhs->result_type &&
         lhs->matrix_layout_flags == rhs->matrix_layout_flags &&
         lhs->storage_class_flags == rhs->storage_class_flags &&
         lhs->flags == rhs->flags;
}

static bool loom_spirv_profile_spans_equal(
    uint16_t count, const loom_spirv_cooperative_property_span_t* lhs,
    const loom_spirv_cooperative_property_span_t* rhs) {
  for (uint16_t i = 0; i < count; ++i) {
    if (lhs[i].shape_key != rhs[i].shape_key || lhs[i].start != rhs[i].start ||
        lhs[i].count != rhs[i].count) {
      return false;
    }
  }
  return true;
}

static bool loom_spirv_profile_cooperative_equal(
    const loom_spirv_cooperative_property_set_t* lhs,
    const loom_spirv_cooperative_property_set_t* rhs) {
  if (lhs == rhs) {
    return true;
  }
  if (!lhs || !rhs || lhs->feature_bits != rhs->feature_bits ||
      lhs->matrix_property_count != rhs->matrix_property_count ||
      lhs->matrix_shape_span_count != rhs->matrix_shape_span_count ||
      lhs->vector_property_count != rhs->vector_property_count ||
      lhs->vector_shape_span_count != rhs->vector_shape_span_count) {
    return false;
  }
  for (uint16_t i = 0; i < lhs->matrix_property_count; ++i) {
    if (!loom_spirv_profile_matrix_equal(&lhs->matrix_properties[i],
                                         &rhs->matrix_properties[i])) {
      return false;
    }
  }
  for (uint16_t i = 0; i < lhs->vector_property_count; ++i) {
    if (!loom_spirv_profile_vector_equal(&lhs->vector_properties[i],
                                         &rhs->vector_properties[i])) {
      return false;
    }
  }
  return loom_spirv_profile_spans_equal(lhs->matrix_shape_span_count,
                                        lhs->matrix_shape_spans,
                                        rhs->matrix_shape_spans) &&
         loom_spirv_profile_spans_equal(lhs->vector_shape_span_count,
                                        lhs->vector_shape_spans,
                                        rhs->vector_shape_spans);
}

static bool loom_spirv_target_profile_equal(const loom_target_profile_t* lhs,
                                            const loom_target_profile_t* rhs) {
  const loom_spirv_target_profile_t* lhs_profile =
      (const loom_spirv_target_profile_t*)lhs;
  const loom_spirv_target_profile_t* rhs_profile =
      (const loom_spirv_target_profile_t*)rhs;
  return loom_target_profile_equal_common(lhs, rhs) &&
         lhs_profile->requires_glsl450 == rhs_profile->requires_glsl450 &&
         lhs_profile->subgroup.default_size ==
             rhs_profile->subgroup.default_size &&
         lhs_profile->subgroup.minimum_size ==
             rhs_profile->subgroup.minimum_size &&
         lhs_profile->subgroup.maximum_size ==
             rhs_profile->subgroup.maximum_size &&
         lhs_profile->subgroup.maximum_workgroup_subgroup_count ==
             rhs_profile->subgroup.maximum_workgroup_subgroup_count &&
         loom_spirv_profile_cooperative_equal(
             lhs_profile->cooperative_properties,
             rhs_profile->cooperative_properties);
}

const loom_target_profile_type_t loom_spirv_target_profile_type = {
    .name = IREE_SVL("spirv"),
    .storage_size = sizeof(loom_spirv_target_profile_t),
    .fact_type = &loom_spirv_target_fact_type,
    .project_facts = loom_spirv_target_profile_project_facts,
    .equal = loom_spirv_target_profile_equal,
};

// Each preset fixes only the facts it names. Kernel declarations can refine
// the other defaults, including the choice of shader or HAL entry ABI.
#define LOOM_SPIRV_PRESET(suffix_, bundle_, fields_)                    \
  {                                                                     \
      .selector = IREE_SVL("vulkan1.3+bda" suffix_),                    \
      .profile.base =                                                   \
          {                                                             \
              .type = &loom_spirv_target_profile_type,                  \
              .target_bundle = &loom_spirv_low_target_bundle_##bundle_, \
              .explicit_fields = (fields_),                             \
          },                                                            \
  }
#define LOOM_SPIRV_PRESET_FEATURES \
  (UINT64_C(1) << LOOM_TARGET_FACT_FIELD_CONTRACT_FEATURE_BITS)
#define LOOM_SPIRV_PRESET_ABI (UINT64_C(1) << LOOM_TARGET_FACT_FIELD_ABI)
#define LOOM_SPIRV_PRESET_SUBGROUP                      \
  (LOOM_SPIRV_PRESET_ABI | LOOM_SPIRV_PRESET_FEATURES | \
   (UINT64_C(1) << LOOM_TARGET_FACT_FIELD_SUBGROUP_SIZE))

static const struct {
  // Spelling accepted by the target selector.
  iree_string_view_t selector;
  // Immutable profile projected into compiler-owned facts.
  loom_spirv_target_profile_t profile;
} kSpirvPresets[] = {
    LOOM_SPIRV_PRESET("", vulkan1_3, 0),
    {
        .selector = IREE_SVL("vulkan1.3+bda+glsl450"),
        .profile.base =
            {
                .type = &loom_spirv_target_profile_type,
                .target_bundle = &loom_spirv_low_target_bundle_vulkan1_3,
            },
        .profile.requires_glsl450 = true,
    },
    LOOM_SPIRV_PRESET("+device-atomics", device_atomics,
                      LOOM_SPIRV_PRESET_FEATURES),
    LOOM_SPIRV_PRESET("+extended-types", extended_types,
                      LOOM_SPIRV_PRESET_FEATURES),
    LOOM_SPIRV_PRESET("+hal", hal_kernel, LOOM_SPIRV_PRESET_ABI),
    LOOM_SPIRV_PRESET("+subgroup32+ballot+hal", subgroup32_ballot_hal,
                      LOOM_SPIRV_PRESET_SUBGROUP),
    LOOM_SPIRV_PRESET("+subgroup32+ballot+vote+hal", subgroup32_predicate_hal,
                      LOOM_SPIRV_PRESET_SUBGROUP),
    LOOM_SPIRV_PRESET("+subgroup32+reductions+hal", subgroup32_reduction_hal,
                      LOOM_SPIRV_PRESET_SUBGROUP),
};

void loom_spirv_target_profile_initialize(
    const loom_target_bundle_t* target_bundle,
    loom_target_fact_field_set_t explicit_fields,
    loom_spirv_subgroup_properties_t subgroup,
    const loom_spirv_cooperative_property_set_t* cooperative_properties,
    loom_spirv_target_profile_t* out_profile) {
  IREE_ASSERT_ARGUMENT(out_profile);
  *out_profile = (loom_spirv_target_profile_t){
      .base =
          {
              .type = &loom_spirv_target_profile_type,
              .target_bundle = target_bundle,
              .explicit_fields = explicit_fields,
          },
      .subgroup = subgroup,
      .cooperative_properties = cooperative_properties,
  };
}

iree_status_t loom_spirv_target_profile_select(
    iree_string_view_t selector,
    const loom_spirv_target_profile_t** out_profile) {
  IREE_ASSERT_ARGUMENT(out_profile);
  *out_profile = NULL;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kSpirvPresets); ++i) {
    if (iree_string_view_equal(selector, kSpirvPresets[i].selector)) {
      *out_profile = &kSpirvPresets[i].profile;
      return iree_ok_status();
    }
  }
  return iree_make_status(
      IREE_STATUS_INVALID_ARGUMENT,
      "unknown SPIR-V target selector '%.*s', expected "
      "vulkan1.3+bda with an optional feature or ABI preset",
      (int)selector.size, selector.data);
}
