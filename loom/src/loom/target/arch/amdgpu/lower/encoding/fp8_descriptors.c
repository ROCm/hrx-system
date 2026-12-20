// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <stdbool.h>
#include <stddef.h>

#include "iree/base/internal/math.h"
#include "loom/target/arch/amdgpu/lower/descriptor_ref.h"
#include "loom/target/arch/amdgpu/lower/emit.h"
#include "loom/target/arch/amdgpu/lower/encoding/fp8.h"
#include "loom/target/arch/amdgpu/lower/encoding/fp8_tables.h"
#include "loom/target/arch/amdgpu/refs/target_refs.h"

static_assert(LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E5M2 ==
                  (LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E4M3 << 1),
              "FP8 numeric-format bits must be contiguous");
static_assert(LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E4M3FN ==
                  (LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E4M3 << 2),
              "FP8 numeric-format bits must be contiguous");
static_assert(LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E4M3FNUZ ==
                  (LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E4M3 << 3),
              "FP8 numeric-format bits must be contiguous");
static_assert(LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E5M2FNUZ ==
                  (LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E4M3 << 4),
              "FP8 numeric-format bits must be contiguous");

bool loom_amdgpu_fp8_format_index(
    loom_value_fact_numeric_format_flags_t numeric_format,
    uint32_t* out_format_index) {
  *out_format_index = 0;
  if (numeric_format == LOOM_VALUE_FACT_NUMERIC_FORMAT_NONE ||
      (numeric_format & (numeric_format - 1)) != 0) {
    return false;
  }
  const uint64_t normalized_format =
      numeric_format / LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E4M3;
  const uint32_t format_index =
      (uint32_t)iree_math_count_trailing_zeros_u64_width(normalized_format, 64);
  if (format_index >= IREE_ARRAYSIZE(kLoomAmdgpuFp8FormatRows) ||
      kLoomAmdgpuFp8FormatRows[format_index].source_format != numeric_format) {
    return false;
  }
  *out_format_index = format_index;
  return true;
}

bool loom_amdgpu_fp8_format(
    loom_value_fact_numeric_format_flags_t numeric_format,
    loom_scalar_type_t* out_element_type,
    loom_scalar_type_fp8_format_t* out_format) {
  *out_element_type = LOOM_SCALAR_TYPE_NONE;
  *out_format = (loom_scalar_type_fp8_format_t){0};
  uint32_t format_index = 0;
  if (!loom_amdgpu_fp8_format_index(numeric_format, &format_index)) {
    return false;
  }
  const loom_amdgpu_fp8_format_row_t* row =
      &kLoomAmdgpuFp8FormatRows[format_index];
  *out_element_type = row->element_type;
  *out_format = row->format;
  return true;
}

static bool loom_amdgpu_fp8_descriptor_row_index(
    const uint8_t (*row_index_by_format)[LOOM_SCALAR_TYPE_COUNT_],
    loom_value_fact_numeric_format_flags_t source_format,
    loom_scalar_type_t result_element_type, size_t* out_row_index) {
  *out_row_index = 0;
  uint32_t source_format_index = 0;
  if (!loom_amdgpu_fp8_format_index(source_format, &source_format_index) ||
      !loom_scalar_type_is_valid(result_element_type)) {
    return false;
  }
  const uint8_t encoded_row_index =
      row_index_by_format[source_format_index][result_element_type];
  if (encoded_row_index == 0) {
    return false;
  }
  *out_row_index = encoded_row_index - 1;
  return true;
}

static_assert(IREE_ARRAYSIZE(kLoomAmdgpuFp8NativeDescriptorRefRows) <= 64,
              "native descriptor cache stores row state in one u64 bitset");

const loom_amdgpu_fp8_native_descriptor_refs_t*
loom_amdgpu_fp8_native_descriptor_refs(
    loom_value_fact_numeric_format_flags_t descriptor_source_format,
    loom_scalar_type_t result_element_type) {
  size_t row_index;
  if (!loom_amdgpu_fp8_descriptor_row_index(
          kLoomAmdgpuFp8NativeDescriptorRefRowIndex, descriptor_source_format,
          result_element_type, &row_index)) {
    return NULL;
  }
  return &kLoomAmdgpuFp8NativeDescriptorRefRows[row_index].refs;
}

typedef struct loom_amdgpu_fp8_native_descriptor_cache_t {
  // Generated-row bits whose descriptor availability has been resolved.
  uint64_t initialized_row_bits;
  // Function-local resolved descriptors keyed by generated row index.
  loom_amdgpu_fp8_native_descriptors_t
      descriptors[IREE_ARRAYSIZE(kLoomAmdgpuFp8NativeDescriptorRefRows)];
} loom_amdgpu_fp8_native_descriptor_cache_t;

static int loom_amdgpu_fp8_native_descriptor_cache_state_key;

iree_status_t loom_amdgpu_get_fp8_native_descriptors(
    loom_low_lower_context_t* context,
    loom_value_fact_numeric_format_flags_t descriptor_source_format,
    loom_scalar_type_t result_element_type,
    const loom_amdgpu_fp8_native_descriptors_t** out_descriptors) {
  *out_descriptors = NULL;
  size_t row_index = 0;
  if (!loom_amdgpu_fp8_descriptor_row_index(
          kLoomAmdgpuFp8NativeDescriptorRefRowIndex, descriptor_source_format,
          result_element_type, &row_index)) {
    return iree_ok_status();
  }
  loom_amdgpu_fp8_native_descriptor_cache_t* cache = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_get_or_allocate_target_state(
      context, &loom_amdgpu_fp8_native_descriptor_cache_state_key,
      sizeof(*cache), (void**)&cache));
  const uint64_t row_bit = UINT64_C(1) << row_index;
  if ((cache->initialized_row_bits & row_bit) == 0) {
    loom_amdgpu_fp8_native_descriptors_t* descriptors =
        &cache->descriptors[row_index];
    const loom_amdgpu_fp8_native_descriptor_refs_t* refs =
        &kLoomAmdgpuFp8NativeDescriptorRefRows[row_index].refs;
    if (refs->lane != LOOM_AMDGPU_DESCRIPTOR_REF_NONE) {
      bool descriptor_is_present = false;
      IREE_RETURN_IF_ERROR(loom_amdgpu_resolve_descriptor_ref_if_present(
          context, refs->lane, &descriptors->lane_descriptor,
          &descriptor_is_present));
      if (descriptor_is_present) {
        descriptors->flags |= LOOM_AMDGPU_FP8_NATIVE_DESCRIPTOR_FLAG_HAS_LANE;
      }
    }
    if (refs->pair != LOOM_AMDGPU_DESCRIPTOR_REF_NONE) {
      bool descriptor_is_present = false;
      IREE_RETURN_IF_ERROR(loom_amdgpu_resolve_descriptor_ref_if_present(
          context, refs->pair, &descriptors->pair_descriptor,
          &descriptor_is_present));
      if (descriptor_is_present) {
        descriptors->flags |= LOOM_AMDGPU_FP8_NATIVE_DESCRIPTOR_FLAG_HAS_PAIR;
      }
    }
    cache->initialized_row_bits |= row_bit;
  }
  *out_descriptors = &cache->descriptors[row_index];
  return iree_ok_status();
}
