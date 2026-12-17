// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2p/call_abi.h"

#include "loom/ir/scalar_type.h"
#include "loom/target/arch/amd/xdna/aie2p/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2p/vector_carrier.h"
#include "loom/target/registers.h"

// Each bank is partitioned into four-unit groups. A tuple uses the
// descriptor's named physical view so entry moves and call clobbers refer
// to all of its atomic units, including aliases in narrower classes.
typedef struct loom_aie2p_call_register_group_t {
  // Individually addressable units in physical tuple order.
  uint16_t singles[4];
  // Aligned two-unit views of the same storage.
  uint16_t pairs[2];
  // Four-unit view covering the complete group.
  uint16_t quad;
} loom_aie2p_call_register_group_t;

#include "loom/target/arch/amd/xdna/aie2p/descriptors/call_registers.inl"

static uint32_t loom_aie2p_call_abi_reserve(uint32_t* count, uint32_t units) {
  const uint32_t first = (*count + units - 1) & ~(units - 1);
  *count = first + units;
  return first;
}

bool loom_aie2p_call_abi_add_source_type(
    loom_type_t source_type,
    loom_aie2p_call_abi_requirements_t* inout_requirements) {
  if (loom_type_is_buffer(source_type) || loom_type_is_view(source_type)) {
    ++inout_requirements->pointer_count;
    return true;
  }
  if (loom_type_is_vector(source_type)) {
    const loom_aie2p_vector_carrier_t carrier =
        loom_aie2p_vector_carrier_for_type(source_type);
    switch (carrier.kind) {
      case LOOM_AIE2P_VECTOR_CARRIER_ORDINARY:
        loom_aie2p_call_abi_reserve(&inout_requirements->vector_count,
                                    carrier.unit_count);
        return true;
      case LOOM_AIE2P_VECTOR_CARRIER_ACCUMULATOR:
        loom_aie2p_call_abi_reserve(&inout_requirements->accumulator_count,
                                    carrier.unit_count);
        return true;
      default:
        // Predicate registers alias the preserved scalar and link registers.
        return false;
    }
  }
  if (!loom_type_is_scalar(source_type)) {
    return false;
  }
  switch (loom_type_element_type(source_type)) {
    case LOOM_SCALAR_TYPE_INDEX:
    case LOOM_SCALAR_TYPE_OFFSET:
    case LOOM_SCALAR_TYPE_I1:
    case LOOM_SCALAR_TYPE_I8:
    case LOOM_SCALAR_TYPE_I16:
    case LOOM_SCALAR_TYPE_I32:
    case LOOM_SCALAR_TYPE_F8E4M3:
    case LOOM_SCALAR_TYPE_F8E5M2:
    case LOOM_SCALAR_TYPE_F16:
    case LOOM_SCALAR_TYPE_BF16:
    case LOOM_SCALAR_TYPE_F32:
      ++inout_requirements->scalar_count;
      return true;
    default:
      return false;
  }
}

bool loom_aie2p_call_abi_add_low_type(
    loom_type_t low_type,
    loom_aie2p_call_abi_requirements_t* inout_requirements) {
  if (!loom_low_type_is_register(low_type) ||
      loom_low_register_type_descriptor_set_stable_id(low_type) !=
          AIE2P_CORE_DESCRIPTOR_SET_ID) {
    return false;
  }
  const uint32_t units = loom_low_register_type_unit_count(low_type);
  const uint16_t bank = loom_low_register_type_class_id(low_type);
  if (bank == AIE2P_CORE_REG_CLASS_ID_AIE2P_VEC256 ||
      bank == AIE2P_CORE_REG_CLASS_ID_AIE2P_MBMS) {
    if (units != 1 && units != 2 && units != 4) {
      return false;
    }
    loom_aie2p_call_abi_reserve(bank == AIE2P_CORE_REG_CLASS_ID_AIE2P_VEC256
                                    ? &inout_requirements->vector_count
                                    : &inout_requirements->accumulator_count,
                                units);
    return true;
  }
  if (units == 1 && bank == AIE2P_CORE_REG_CLASS_ID_AIE2P_ER) {
    ++inout_requirements->scalar_count;
    return true;
  }
  if (units == 1 && bank == AIE2P_CORE_REG_CLASS_ID_AIE2P_EP) {
    ++inout_requirements->pointer_count;
    return true;
  }
  return false;
}

bool loom_aie2p_call_abi_requirements_fit(
    loom_aie2p_call_abi_requirements_t requirements) {
  const loom_low_descriptor_set_t* descriptor_set =
      loom_aie2p_core_descriptor_set();
  const uint32_t pointer_register_count =
      descriptor_set->reg_classes[AIE2P_CORE_REG_CLASS_ID_AIE2P_EP]
          .allocatable_count;
  IREE_ASSERT_GE(pointer_register_count,
                 LOOM_AIE2P_CALL_ABI_POINTER_REGISTER_OFFSET);
  return requirements.scalar_count <=
             LOOM_AIE2P_CALL_ABI_SCALAR_REGISTER_COUNT &&
         requirements.pointer_count <=
             pointer_register_count -
                 LOOM_AIE2P_CALL_ABI_POINTER_REGISTER_OFFSET &&
         requirements.vector_count <= 4 * IREE_ARRAYSIZE(kVectorGroups) &&
         requirements.accumulator_count <=
             4 * IREE_ARRAYSIZE(kAccumulatorGroups);
}

uint16_t loom_aie2p_call_abi_preserved_scalar_register(uint16_t ordinal) {
  static const uint16_t candidate_ordinals[] = {15, 18, 19, 20, 21, 22};
  IREE_ASSERT_LT(ordinal, IREE_ARRAYSIZE(candidate_ordinals));
  return loom_low_descriptor_set_physical_register_candidate(
      loom_aie2p_core_descriptor_set(), AIE2P_CORE_REG_CLASS_ID_AIE2P_ER,
      candidate_ordinals[ordinal]);
}

static uint16_t loom_aie2p_call_abi_register(
    uint16_t bank, uint32_t units, loom_aie2p_call_abi_requirements_t* cursor) {
  if (bank == AIE2P_CORE_REG_CLASS_ID_AIE2P_ER ||
      bank == AIE2P_CORE_REG_CLASS_ID_AIE2P_EP) {
    const uint32_t ordinal = bank == AIE2P_CORE_REG_CLASS_ID_AIE2P_ER
                                 ? cursor->scalar_count++
                                 : LOOM_AIE2P_CALL_ABI_POINTER_REGISTER_OFFSET +
                                       cursor->pointer_count++;
    return loom_low_descriptor_set_physical_register_candidate(
        loom_aie2p_core_descriptor_set(), bank, (uint16_t)ordinal);
  }
  const bool vector = bank == AIE2P_CORE_REG_CLASS_ID_AIE2P_VEC256;
  const uint32_t first = loom_aie2p_call_abi_reserve(
      vector ? &cursor->vector_count : &cursor->accumulator_count, units);
  const loom_aie2p_call_register_group_t* group =
      &(vector ? kVectorGroups : kAccumulatorGroups)[first / 4];
  if (units == 1) {
    return group->singles[first % 4];
  }
  if (units == 2) {
    return group->pairs[(first % 4) / 2];
  }
  return group->quad;
}

loom_low_allocation_abi_location_t loom_aie2p_call_abi_select_location(
    loom_type_t low_type, loom_aie2p_call_abi_requirements_t* cursor) {
  const uint16_t bank = loom_low_register_type_class_id(low_type);
  return (loom_low_allocation_abi_location_t){
      .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      .descriptor_reg_class_id = bank,
      .location_base = loom_aie2p_call_abi_register(
          bank, loom_low_register_type_unit_count(low_type), cursor),
  };
}
