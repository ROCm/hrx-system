// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/vector_carrier.h"

#include "loom/ir/scalar_type.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"

uint16_t loom_aie2_scalar_type_physical_bit_count(
    loom_scalar_type_t element_type) {
  switch (element_type) {
    case LOOM_SCALAR_TYPE_INDEX:
      return LOOM_AIE2_INDEX_CARRIER_BIT_COUNT;
    case LOOM_SCALAR_TYPE_OFFSET:
      return LOOM_AIE2_OFFSET_CARRIER_BIT_COUNT;
    default: {
      const int32_t bit_count = loom_scalar_type_bitwidth(element_type);
      return bit_count > 0 ? (uint16_t)bit_count : 0;
    }
  }
}

// AIE2 native vector storage is hierarchical: Q registers carry 128 bits,
// W halves carry 256, X registers carry 512, and Y register pairs carry 1024.
// Select the smallest native bucket that contains the complete payload.
static uint16_t loom_aie2_ordinary_vector_class(uint64_t total_bits) {
  if (total_bits <= 128) {
    return AIE2_CORE_REG_CLASS_ID_VEC128;
  }
  if (total_bits <= 256) {
    return AIE2_CORE_REG_CLASS_ID_VEC256;
  }
  if (total_bits <= 512) {
    return AIE2_CORE_REG_CLASS_ID_VEC512;
  }
  if (total_bits <= 1024) {
    return AIE2_CORE_REG_CLASS_ID_VEC1024;
  }
  return LOOM_LOW_REG_CLASS_NONE;
}

loom_aie2_vector_carrier_t loom_aie2_vector_carrier_for_type(loom_type_t type) {
  uint64_t element_count = 0;
  if (!loom_type_is_vector(type) || !loom_type_is_all_static(type) ||
      !loom_type_static_element_count(type, &element_count) ||
      element_count == 0) {
    return (loom_aie2_vector_carrier_t){0};
  }

  const loom_scalar_type_t element_type = loom_type_element_type(type);
  if (element_type == LOOM_SCALAR_TYPE_F8E4M3 ||
      element_type == LOOM_SCALAR_TYPE_F8E5M2) {
    // FP8 is an AIE2P-only extension and has no AIE2 register carrier.
    return (loom_aie2_vector_carrier_t){0};
  }
  if (element_type == LOOM_SCALAR_TYPE_I1) {
    // AIE2 vector comparisons produce one 64-bit predicate mask in eL. Wider
    // predicate payloads have no native carrier on this generation.
    if (element_count <= 64) {
      return (loom_aie2_vector_carrier_t){
          .kind = LOOM_AIE2_VECTOR_CARRIER_PREDICATE,
          .reg_class_id = AIE2_CORE_REG_CLASS_ID_EL,
          .unit_count = 1,
      };
    }
    return (loom_aie2_vector_carrier_t){0};
  }

  const uint16_t element_bit_count =
      loom_aie2_scalar_type_physical_bit_count(element_type);
  if (element_bit_count == 0 ||
      element_count > UINT64_MAX / element_bit_count) {
    return (loom_aie2_vector_carrier_t){0};
  }
  const uint64_t total_bits = element_count * element_bit_count;
  const uint16_t reg_class_id = loom_aie2_ordinary_vector_class(total_bits);
  if (reg_class_id == LOOM_LOW_REG_CLASS_NONE) {
    return (loom_aie2_vector_carrier_t){0};
  }
  return (loom_aie2_vector_carrier_t){
      .kind = LOOM_AIE2_VECTOR_CARRIER_ORDINARY,
      .reg_class_id = reg_class_id,
      .unit_count = 1,
  };
}
