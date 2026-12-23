// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/call_abi.h"

#include "loom/ir/scalar_type.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2/machine/machine.h"
#include "loom/target/arch/amd/xdna/aie2/vector_carrier.h"
#include "loom/target/registers.h"

static uint32_t loom_aie2_call_abi_reserve(uint32_t* cursor,
                                           uint32_t unit_count) {
  const uint32_t first = (*cursor + unit_count - 1) & ~(unit_count - 1);
  *cursor = first + unit_count;
  return first;
}

static bool loom_aie2_call_abi_scalar_type_supported(
    loom_scalar_type_t element_type) {
  switch (element_type) {
    case LOOM_SCALAR_TYPE_INDEX:
    case LOOM_SCALAR_TYPE_OFFSET:
    case LOOM_SCALAR_TYPE_I1:
    case LOOM_SCALAR_TYPE_I8:
    case LOOM_SCALAR_TYPE_I16:
    case LOOM_SCALAR_TYPE_I32:
    case LOOM_SCALAR_TYPE_I64:
    case LOOM_SCALAR_TYPE_F16:
    case LOOM_SCALAR_TYPE_BF16:
    case LOOM_SCALAR_TYPE_F32:
    case LOOM_SCALAR_TYPE_F64:
      return true;
    default:
      return false;
  }
}

static bool loom_aie2_call_abi_add_class(
    uint16_t reg_class_id, uint32_t unit_count,
    loom_aie2_call_abi_requirements_t* requirements) {
  switch (reg_class_id) {
    case AIE2_CORE_REG_CLASS_ID_ER:
      requirements->scalar_units += unit_count;
      return true;
    case AIE2_CORE_REG_CLASS_ID_EP:
      requirements->pointer_units += unit_count;
      return true;
    case AIE2_CORE_REG_CLASS_ID_EL:
      requirements->l_units += unit_count;
      return true;
    case AIE2_CORE_REG_CLASS_ID_VEC128:
      requirements->vec128_units += unit_count;
      return true;
    case AIE2_CORE_REG_CLASS_ID_VEC256:
      requirements->vec256_units += unit_count;
      return true;
    case AIE2_CORE_REG_CLASS_ID_VEC512:
      requirements->vec512_units += unit_count;
      return true;
    case AIE2_CORE_REG_CLASS_ID_VEC1024:
      requirements->vec1024_units += unit_count;
      return true;
    case AIE2_CORE_REG_CLASS_ID_ACC256:
      requirements->acc256_units += unit_count;
      return true;
    case AIE2_CORE_REG_CLASS_ID_ACC512:
      requirements->acc512_units += unit_count;
      return true;
    case AIE2_CORE_REG_CLASS_ID_ACC1024:
      requirements->acc1024_units += unit_count;
      return true;
    default:
      return false;
  }
}

bool loom_aie2_call_abi_add_source_type(
    loom_type_t source_type,
    loom_aie2_call_abi_requirements_t* inout_requirements) {
  if (loom_type_is_buffer(source_type) || loom_type_is_view(source_type)) {
    ++inout_requirements->pointer_units;
    return true;
  }
  if (loom_type_is_vector(source_type)) {
    const loom_aie2_vector_carrier_t carrier =
        loom_aie2_vector_carrier_for_type(source_type);
    if (carrier.kind == LOOM_AIE2_VECTOR_CARRIER_NONE) {
      return false;
    }
    return loom_aie2_call_abi_add_class(carrier.reg_class_id,
                                        carrier.unit_count, inout_requirements);
  }
  if (!loom_type_is_scalar(source_type) ||
      !loom_aie2_call_abi_scalar_type_supported(
          loom_type_element_type(source_type))) {
    return false;
  }
  const loom_scalar_type_t element_type = loom_type_element_type(source_type);
  inout_requirements->scalar_units +=
      element_type == LOOM_SCALAR_TYPE_I64 ||
              element_type == LOOM_SCALAR_TYPE_F64
          ? 2u
          : 1u;
  return true;
}

bool loom_aie2_call_abi_add_low_type(
    loom_type_t low_type,
    loom_aie2_call_abi_requirements_t* inout_requirements) {
  if (!loom_low_type_is_register(low_type) ||
      loom_low_register_type_descriptor_set_stable_id(low_type) !=
          AIE2_CORE_DESCRIPTOR_SET_ID) {
    return false;
  }
  return loom_aie2_call_abi_add_class(
      loom_low_register_type_class_id(low_type),
      loom_low_register_type_unit_count(low_type), inout_requirements);
}

static bool loom_aie2_call_abi_units_fit(uint32_t units,
                                         uint16_t reg_class_id) {
  const loom_low_descriptor_set_t* descriptor_set =
      loom_aie2_core_descriptor_set();
  return units <= descriptor_set->reg_classes[reg_class_id].allocatable_count;
}

static bool loom_aie2_call_abi_fit_common(
    loom_aie2_call_abi_requirements_t requirements, uint32_t scalar_limit,
    uint32_t pointer_limit) {
  return requirements.scalar_units <= scalar_limit &&
         requirements.pointer_units <= pointer_limit &&
         requirements.l_units <= LOOM_AIE2_CALL_ABI_L_REGISTER_COUNT &&
         loom_aie2_call_abi_units_fit(requirements.vec128_units,
                                      AIE2_CORE_REG_CLASS_ID_VEC128) &&
         loom_aie2_call_abi_units_fit(requirements.vec256_units,
                                      AIE2_CORE_REG_CLASS_ID_VEC256) &&
         loom_aie2_call_abi_units_fit(requirements.vec512_units,
                                      AIE2_CORE_REG_CLASS_ID_VEC512) &&
         loom_aie2_call_abi_units_fit(requirements.vec1024_units,
                                      AIE2_CORE_REG_CLASS_ID_VEC1024) &&
         loom_aie2_call_abi_units_fit(requirements.acc256_units,
                                      AIE2_CORE_REG_CLASS_ID_ACC256) &&
         loom_aie2_call_abi_units_fit(requirements.acc512_units,
                                      AIE2_CORE_REG_CLASS_ID_ACC512) &&
         loom_aie2_call_abi_units_fit(requirements.acc1024_units,
                                      AIE2_CORE_REG_CLASS_ID_ACC1024);
}

bool loom_aie2_call_abi_requirements_fit(
    loom_aie2_call_abi_requirements_t requirements) {
  return loom_aie2_call_abi_fit_common(
      requirements, LOOM_AIE2_CALL_ABI_SCALAR_ARGUMENT_REGISTER_COUNT,
      LOOM_AIE2_CALL_ABI_POINTER_ARGUMENT_REGISTER_COUNT);
}

bool loom_aie2_call_abi_results_fit(
    loom_aie2_call_abi_requirements_t requirements) {
  return loom_aie2_call_abi_fit_common(
      requirements, LOOM_AIE2_CALL_ABI_SCALAR_RETURN_REGISTER_COUNT,
      LOOM_AIE2_CALL_ABI_POINTER_RETURN_REGISTER_COUNT);
}

static uint32_t* loom_aie2_call_abi_class_cursor(
    loom_aie2_call_abi_requirements_t* cursor, uint16_t reg_class_id) {
  switch (reg_class_id) {
    case AIE2_CORE_REG_CLASS_ID_ER:
      return &cursor->scalar_units;
    case AIE2_CORE_REG_CLASS_ID_EP:
      return &cursor->pointer_units;
    case AIE2_CORE_REG_CLASS_ID_EL:
      return &cursor->l_units;
    case AIE2_CORE_REG_CLASS_ID_VEC128:
      return &cursor->vec128_units;
    case AIE2_CORE_REG_CLASS_ID_VEC256:
      return &cursor->vec256_units;
    case AIE2_CORE_REG_CLASS_ID_VEC512:
      return &cursor->vec512_units;
    case AIE2_CORE_REG_CLASS_ID_VEC1024:
      return &cursor->vec1024_units;
    case AIE2_CORE_REG_CLASS_ID_ACC256:
      return &cursor->acc256_units;
    case AIE2_CORE_REG_CLASS_ID_ACC512:
      return &cursor->acc512_units;
    case AIE2_CORE_REG_CLASS_ID_ACC1024:
      return &cursor->acc1024_units;
    default:
      return NULL;
  }
}

loom_low_allocation_abi_location_t loom_aie2_call_abi_select_location(
    loom_type_t low_type, loom_aie2_call_abi_requirements_t* cursor) {
  const uint16_t reg_class_id = loom_low_register_type_class_id(low_type);
  const uint32_t unit_count = loom_low_register_type_unit_count(low_type);
  uint32_t* class_cursor =
      loom_aie2_call_abi_class_cursor(cursor, reg_class_id);
  IREE_ASSERT(class_cursor != NULL);
  const uint32_t candidate_ordinal =
      loom_aie2_call_abi_reserve(class_cursor, unit_count);
  const uint16_t physical_register =
      loom_low_descriptor_set_physical_register_candidate(
          loom_aie2_core_descriptor_set(), reg_class_id,
          (uint16_t)candidate_ordinal);
  return (loom_low_allocation_abi_location_t){
      .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
      .descriptor_reg_class_id = reg_class_id,
      .location_base = physical_register,
  };
}

iree_host_size_t loom_aie2_call_abi_reserved_ranges(
    const loom_low_allocation_reserved_range_t** out_ranges) {
  enum { kReservedCount = 10 };
  static const iree_string_view_t kNames[kReservedCount] = {
      IREE_SVL("r16"), IREE_SVL("r17"), IREE_SVL("r18"), IREE_SVL("r19"),
      IREE_SVL("r20"), IREE_SVL("r21"), IREE_SVL("r22"), IREE_SVL("r23"),
      IREE_SVL("p6"),  IREE_SVL("p7"),
  };
  static loom_low_allocation_reserved_range_t sRanges[kReservedCount];
  if (sRanges[0].location_count == 0) {
    for (iree_host_size_t i = 0; i < kReservedCount; ++i) {
      const bool pointer = kNames[i].data[0] == 'p';
      const loom_aie2_physical_register_id_t physical_register =
          loom_aie2_machine_find_physical_register(kNames[i]);
      IREE_ASSERT(physical_register != LOOM_AIE2_PHYSICAL_REGISTER_ID_INVALID);
      sRanges[i] = (loom_low_allocation_reserved_range_t){
          .location_kind = LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
          .location_base = physical_register,
          .location_count = 1,
      };
      sRanges[i].register_class =
          pointer ? iree_make_cstring_view("amd.xdna.aie2.ep")
                  : iree_make_cstring_view("amd.xdna.aie2.er");
    }
  }
  *out_ranges = sRanges;
  return IREE_ARRAYSIZE(sRanges);
}
