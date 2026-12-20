// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amdgpu/lower/encoding/float16.h"

#include "iree/base/bitfield.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amdgpu/lower/bitpack.h"
#include "loom/target/arch/amdgpu/lower/constants.h"
#include "loom/target/arch/amdgpu/lower/emit.h"
#include "loom/target/arch/amdgpu/lower/types.h"
#include "loom/target/arch/amdgpu/refs/target_refs.h"

enum {
  LOOM_AMDGPU_BF16_BIT_COUNT = 16u,
  LOOM_AMDGPU_BF16_HIGH_BITS_MASK = UINT32_C(0xFFFF0000),
  // V_PERM_B32 indices 4..7 select SRC0 bytes and indices 0..3 select SRC1
  // bytes. Gather SRC0.high16 before SRC1.high16.
  LOOM_AMDGPU_BF16_EXACT_PAIR_SELECTOR = UINT32_C(0x03020706),
};

iree_status_t loom_amdgpu_emit_exact_f32_to_bf16_lane(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t source_lane, loom_type_t lane_type,
    loom_value_id_t* out_lane) {
  *out_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
      context, source_op, source_lane, &source_lane));
  return loom_amdgpu_emit_vgpr_shift(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_LSHRREV_B32_LIT,
      LOOM_AMDGPU_BF16_BIT_COUNT, source_lane, lane_type, out_lane);
}

iree_status_t loom_amdgpu_emit_exact_f32_pair_to_packed_bf16(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t low_source_lane, loom_value_id_t high_source_lane,
    loom_type_t lane_type, loom_value_id_t* out_packed) {
  *out_packed = LOOM_VALUE_ID_INVALID;
  loom_value_id_t low_bits = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_exact_f32_to_bf16_lane(
      context, source_op, low_source_lane, lane_type, &low_bits));
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
      context, source_op, high_source_lane, &high_source_lane));
  loom_value_id_t high_bits = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_vgpr_binary_immediate(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_AND_B32_LIT,
      high_source_lane, LOOM_AMDGPU_BF16_HIGH_BITS_MASK, lane_type,
      &high_bits));
  return loom_amdgpu_emit_binary(context, source_op,
                                 LOOM_AMDGPU_DESCRIPTOR_REF_V_OR_B32, low_bits,
                                 high_bits, lane_type, out_packed);
}

iree_status_t loom_amdgpu_emit_exact_f32_pair_to_packed_bf16_permute(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_float16_pack_descriptors_t* descriptors,
    loom_value_id_t low_source_lane, loom_value_id_t high_source_lane,
    loom_type_t lane_type, loom_value_id_t* out_packed) {
  *out_packed = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
      context, source_op, low_source_lane, &low_source_lane));
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
      context, source_op, high_source_lane, &high_source_lane));
  return loom_amdgpu_emit_resolved_vgpr_binary_immediate(
      context, source_op, &descriptors->permute_bytes, low_source_lane,
      high_source_lane, LOOM_AMDGPU_BF16_EXACT_PAIR_SELECTOR, lane_type,
      out_packed);
}

iree_status_t loom_amdgpu_emit_f32_to_bf16_lane(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_float16_pack_descriptors_t* descriptors,
    loom_value_id_t source_lane, loom_value_fact_flags_t source_flags,
    loom_type_t lane_type, loom_value_id_t* out_lane) {
  *out_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
      context, source_op, source_lane, &source_lane));

  loom_value_id_t upper = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_vgpr_shift(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_LSHRREV_B32_LIT, 16,
      source_lane, lane_type, &upper));
  loom_value_id_t lsb = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_vgpr_binary_immediate(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_AND_B32_LIT, upper, 1,
      lane_type, &lsb));
  loom_value_id_t rounded = LOOM_VALUE_ID_INVALID;
  if (descriptors->add3_literal.descriptor != NULL) {
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_resolved_vgpr_binary_immediate(
        context, source_op, &descriptors->add3_literal, source_lane, lsb,
        UINT32_C(0x7FFF), lane_type, &rounded));
  } else {
    loom_value_id_t bias = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_vgpr_binary_immediate(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_ADD_U32_LIT, lsb,
        UINT32_C(0x7FFF), lane_type, &bias));
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_binary(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_ADD_U32, source_lane,
        bias, lane_type, &rounded));
  }
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_vgpr_shift(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_LSHRREV_B32_LIT, 16,
      rounded, lane_type, out_lane));
  if (iree_any_bit_set(source_flags,
                       LOOM_VALUE_FACT_NOT_NAN | LOOM_VALUE_FACT_FINITE)) {
    return iree_ok_status();
  }

  // Rounding a NaN encoding can carry out of its payload into infinity or
  // even the sign. Retain the original upper payload and set its quiet bit.
  loom_type_t mask_type = loom_type_none();
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_make_sgpr_range_type(context, 2, &mask_type));
  loom_value_id_t is_nan = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_binary(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_CMP_UNO_F32, source_lane,
      source_lane, mask_type, &is_nan));
  loom_value_id_t quiet_nan = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_vgpr_binary_immediate(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_OR_B32_LIT, upper,
      UINT32_C(0x40), lane_type, &quiet_nan));
  return loom_amdgpu_emit_vgpr_select(context, source_op, *out_lane, quiet_nan,
                                      is_nan, lane_type, out_lane);
}

static int loom_amdgpu_float16_pack_descriptor_cache_state_key;

iree_status_t loom_amdgpu_get_float16_pack_descriptors(
    loom_low_lower_context_t* context,
    const loom_amdgpu_float16_pack_descriptors_t** out_descriptors) {
  loom_amdgpu_float16_pack_descriptors_t* descriptors = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_get_or_allocate_target_state(
      context, &loom_amdgpu_float16_pack_descriptor_cache_state_key,
      sizeof(*descriptors), (void**)&descriptors));
  // All AMDGPU profiles have the scalar F16 conversion. Its presence
  // distinguishes a populated cache from the initial zeroed target state.
  if (descriptors->round_f16_lane.descriptor == NULL) {
    const loom_low_descriptor_set_t* descriptor_set =
        loom_low_lower_context_descriptor_set(context);
    descriptors->round_f16_high.descriptor =
        loom_amdgpu_descriptor_ref_descriptor(
            descriptor_set,
            LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_F16_F32_OUTPUT_HIGH);
    descriptors->round_f16_lane.descriptor =
        loom_amdgpu_descriptor_ref_descriptor(
            descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_F16_F32);
    descriptors->round_f16_pair.descriptor =
        loom_amdgpu_descriptor_ref_descriptor(
            descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_PK_F16_F32);
    descriptors->round_bf16_pair.descriptor =
        loom_amdgpu_descriptor_ref_descriptor(
            descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_PK_BF16_F32);
    descriptors->truncate_f16_pair.descriptor =
        loom_amdgpu_descriptor_ref_descriptor(
            descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_PK_RTZ_F16_F32);
    descriptors->pack_f16.descriptor = loom_amdgpu_descriptor_ref_descriptor(
        descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_PACK_B32_F16);
    descriptors->pack_u16.descriptor = loom_amdgpu_descriptor_ref_descriptor(
        descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_PK_U16_U32);
    descriptors->permute_bytes.descriptor =
        loom_amdgpu_descriptor_ref_descriptor(
            descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_PERM_B32_SRC2_LIT);
    descriptors->add3_literal.descriptor =
        loom_amdgpu_descriptor_ref_descriptor(
            descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_ADD3_U32_SRC2_LIT);
  }
  *out_descriptors = descriptors;
  return iree_ok_status();
}

bool loom_amdgpu_bf16_descriptor_set_can_emit_f32_to_bf16_lane(
    const loom_low_descriptor_set_t* descriptor_set) {
  if (!loom_amdgpu_descriptor_set_can_emit_vgpr_binary_immediate(
          descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_LSHRREV_B32_LIT, 16) ||
      !loom_amdgpu_descriptor_set_can_emit_vgpr_binary_immediate(
          descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_AND_B32_LIT, 1) ||
      !loom_amdgpu_descriptor_set_can_emit_vgpr_binary_immediate(
          descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_OR_B32_LIT, 0x40) ||
      !loom_amdgpu_descriptor_set_has_ref(
          descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_CMP_UNO_F32) ||
      !loom_amdgpu_descriptor_set_has_ref(
          descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_CNDMASK_B32)) {
    return false;
  }
  if (loom_amdgpu_descriptor_set_has_ref(
          descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_ADD3_U32_SRC2_LIT)) {
    return true;
  }
  return loom_amdgpu_descriptor_set_can_emit_vgpr_binary_immediate(
             descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_ADD_U32_LIT,
             UINT32_C(0x7FFF)) &&
         loom_amdgpu_descriptor_set_has_ref(
             descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_ADD_U32);
}

static bool loom_amdgpu_descriptor_set_can_emit_packed_u16_lane_pair(
    const loom_low_descriptor_set_t* descriptor_set) {
  if (loom_amdgpu_descriptor_set_has_ref(
          descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_PK_U16_U32)) {
    return true;
  }
  return loom_amdgpu_descriptor_set_can_emit_vgpr_binary_immediate(
             descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_AND_B32_LIT,
             UINT16_MAX) &&
         loom_amdgpu_descriptor_set_can_emit_vgpr_binary_immediate(
             descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_LSHLREV_B32_LIT,
             16) &&
         loom_amdgpu_descriptor_set_has_ref(
             descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_OR_B32);
}

bool loom_amdgpu_bf16_descriptor_set_can_emit_f32_pair_to_packed_bf16(
    const loom_low_descriptor_set_t* descriptor_set) {
  if (loom_amdgpu_descriptor_set_has_ref(
          descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_PK_BF16_F32)) {
    return true;
  }
  return loom_amdgpu_bf16_descriptor_set_can_emit_f32_to_bf16_lane(
             descriptor_set) &&
         loom_amdgpu_descriptor_set_can_emit_packed_u16_lane_pair(
             descriptor_set);
}

bool loom_amdgpu_bf16_descriptor_set_can_emit_exact_f32_pack(
    const loom_low_descriptor_set_t* descriptor_set, uint32_t lane_count) {
  if (!loom_amdgpu_descriptor_set_can_emit_vgpr_binary_immediate(
          descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_LSHRREV_B32_LIT,
          LOOM_AMDGPU_BF16_BIT_COUNT)) {
    return false;
  }
  return lane_count < 2u ||
         (loom_amdgpu_descriptor_set_can_emit_vgpr_binary_immediate(
              descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_AND_B32_LIT,
              LOOM_AMDGPU_BF16_HIGH_BITS_MASK) &&
          loom_amdgpu_descriptor_set_has_ref(
              descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_OR_B32));
}

// Both nearest-even pair conversions are VOP3 packets. Uniform lanes
// can stay scalar up to the target's distinct scalar-source limit.
static iree_status_t loom_amdgpu_emit_native_float16_pair(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_resolved_descriptor_t* descriptor,
    loom_value_id_t low_source_lane, loom_value_id_t high_source_lane,
    loom_type_t lane_type, loom_value_id_t* out_packed) {
  loom_value_id_t sources[] = {low_source_lane, high_source_lane};
  IREE_RETURN_IF_ERROR(loom_amdgpu_legalize_vop3_scalar_sources(
      context, source_op, sources, IREE_ARRAYSIZE(sources)));
  return loom_amdgpu_emit_resolved_vgpr_binary(context, source_op, descriptor,
                                               sources[0], sources[1],
                                               lane_type, out_packed);
}

iree_status_t loom_amdgpu_emit_f32_to_f16_lane(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_float16_pack_descriptors_t* descriptors,
    loom_value_id_t source_lane, loom_type_t lane_type,
    loom_value_id_t* out_lane) {
  *out_lane = LOOM_VALUE_ID_INVALID;
  return loom_amdgpu_emit_resolved_vgpr_unary(context, source_op,
                                              &descriptors->round_f16_lane,
                                              source_lane, lane_type, out_lane);
}

iree_status_t loom_amdgpu_emit_f32_pair_to_packed_f16(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_float16_pack_descriptors_t* descriptors,
    loom_value_id_t low_source_lane, loom_value_id_t high_source_lane,
    loom_type_t lane_type, loom_value_id_t* out_packed) {
  *out_packed = LOOM_VALUE_ID_INVALID;
  if (descriptors->round_f16_pair.descriptor != NULL &&
      high_source_lane != LOOM_VALUE_ID_INVALID) {
    return loom_amdgpu_emit_native_float16_pair(
        context, source_op, &descriptors->round_f16_pair, low_source_lane,
        high_source_lane, lane_type, out_packed);
  }
  loom_value_id_t low_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_f32_to_f16_lane(
      context, source_op, descriptors, low_source_lane, lane_type, &low_lane));
  if (high_source_lane == LOOM_VALUE_ID_INVALID) {
    return loom_amdgpu_materialize_full_low_vgpr_b32(context, source_op,
                                                     low_lane, out_packed);
  }
  loom_value_id_t high_lane = low_lane;
  if (high_source_lane != low_source_lane) {
    // A partial destination continues the low conversion in the same VGPR.
    if (descriptors->round_f16_high.descriptor != NULL) {
      const loom_value_id_t operands[] = {low_lane, high_source_lane};
      const loom_tied_result_t tie = {.result_index = 0, .operand_index = 0};
      loom_op_t* rounded = NULL;
      IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
          context, &descriptors->round_f16_high, operands,
          IREE_ARRAYSIZE(operands), loom_named_attr_slice_empty(), &lane_type,
          1, &tie, 1, source_op->location, &rounded));
      *out_packed = loom_value_slice_get(loom_low_op_results(rounded), 0);
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_f32_to_f16_lane(
        context, source_op, descriptors, high_source_lane, lane_type,
        &high_lane));
  }
  // Both halfwords have already passed through a floating conversion.
  // Raw payloads that may still be signaling NaNs need an integer pack.
  return loom_amdgpu_emit_resolved_vgpr_binary(
      context, source_op, &descriptors->pack_f16, low_lane, high_lane,
      lane_type, out_packed);
}

iree_status_t loom_amdgpu_emit_exact_f32_pair_to_packed_f16(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_float16_pack_descriptors_t* descriptors,
    loom_value_id_t low_source_lane, loom_value_id_t high_source_lane,
    loom_type_t lane_type, loom_value_id_t* out_packed) {
  // The compact RTZ encoding requires SRC1 in a VGPR. Both compact and
  // extended encodings can read a uniform SRC0 from an SGPR.
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
      context, source_op, high_source_lane, &high_source_lane));
  return loom_amdgpu_emit_resolved_vgpr_binary(
      context, source_op, &descriptors->truncate_f16_pair, low_source_lane,
      high_source_lane, lane_type, out_packed);
}

iree_status_t loom_amdgpu_emit_f32_pair_to_packed_bf16(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_float16_pack_descriptors_t* descriptors,
    loom_value_id_t low_source_lane, loom_value_id_t high_source_lane,
    loom_value_fact_flags_t source_flags, loom_type_t lane_type,
    loom_value_id_t* out_packed) {
  *out_packed = LOOM_VALUE_ID_INVALID;
  if (descriptors->round_bf16_pair.descriptor != NULL) {
    return loom_amdgpu_emit_native_float16_pair(
        context, source_op, &descriptors->round_bf16_pair, low_source_lane,
        high_source_lane, lane_type, out_packed);
  }

  loom_value_id_t low_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_f32_to_bf16_lane(
      context, source_op, descriptors, low_source_lane, source_flags, lane_type,
      &low_lane));
  loom_value_id_t high_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_f32_to_bf16_lane(
      context, source_op, descriptors, high_source_lane, source_flags,
      lane_type, &high_lane));
  return loom_amdgpu_emit_packed_u16_lane_pair(
      context, source_op, &descriptors->pack_u16, low_lane, high_lane,
      lane_type, out_packed);
}

iree_status_t loom_amdgpu_emit_packed_u16_lane_pair(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_resolved_descriptor_t* pack_u16_descriptor,
    loom_value_id_t low_lane, loom_value_id_t high_lane, loom_type_t lane_type,
    loom_value_id_t* out_packed) {
  *out_packed = LOOM_VALUE_ID_INVALID;
  if (pack_u16_descriptor->descriptor != NULL) {
    return loom_amdgpu_emit_resolved_vgpr_binary(
        context, source_op, pack_u16_descriptor, low_lane, high_lane, lane_type,
        out_packed);
  }
  loom_value_id_t low_bits = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_vgpr_binary_immediate(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_AND_B32_LIT, low_lane,
      UINT16_MAX, lane_type, &low_bits));
  loom_value_id_t high_bits = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_vgpr_shift(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_LSHLREV_B32_LIT, 16,
      high_lane, lane_type, &high_bits));
  return loom_amdgpu_emit_binary(context, source_op,
                                 LOOM_AMDGPU_DESCRIPTOR_REF_V_OR_B32, low_bits,
                                 high_bits, lane_type, out_packed);
}

iree_status_t loom_amdgpu_extract_bf16_register_lane_as_f32_bits(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t source_register, uint32_t register_lane,
    loom_type_t result_lane_type, loom_value_id_t* out_lane) {
  *out_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
      context, source_op, source_register, &source_register));
  if (register_lane == 0) {
    // A lone BF16 load defines only the low half. The shift discards the
    // upper half even when two lanes share the source register.
    return loom_amdgpu_emit_vgpr_unary(
        context, source_op,
        LOOM_AMDGPU_DESCRIPTOR_REF_V_LSHLREV_B32_SRC0_16_LOW16, source_register,
        result_lane_type, out_lane);
  }
  return loom_amdgpu_emit_vgpr_binary_immediate(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_AND_B32_LIT,
      source_register, UINT32_C(0xFFFF0000), result_lane_type, out_lane);
}

iree_status_t loom_amdgpu_extract_bf16_range_lane_as_f32_bits(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t low_source, uint32_t source_register_count,
    uint32_t lane_index, loom_type_t source_lane_type,
    loom_type_t result_lane_type, loom_value_id_t* out_lane) {
  const uint32_t register_index = lane_index / 2u;
  loom_value_id_t source_register = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_extract_low_register_unit(
      context, source_op, low_source, source_register_count, register_index,
      source_lane_type, &source_register));
  return loom_amdgpu_extract_bf16_register_lane_as_f32_bits(
      context, source_op, source_register, lane_index % 2u, result_lane_type,
      out_lane);
}

iree_status_t loom_amdgpu_extract_f16_lane_as_low_bits(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t low_source, uint32_t source_register_count,
    uint32_t lane_index, loom_type_t source_lane_type,
    loom_value_id_t* out_lane) {
  *out_lane = LOOM_VALUE_ID_INVALID;
  const uint32_t register_index = lane_index / 2u;
  const uint32_t register_bit_offset = (lane_index % 2u) * 16u;
  loom_value_id_t source_register = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_extract_low_register_unit(
      context, source_op, low_source, source_register_count, register_index,
      source_lane_type, &source_register));
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
      context, source_op, source_register, &source_register));
  if (register_bit_offset == 0) {
    *out_lane = source_register;
    return iree_ok_status();
  }
  const loom_type_t lane_type = loom_module_value_type(
      loom_low_lower_context_module(context), source_register);
  return loom_amdgpu_emit_vgpr_shift(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_LSHRREV_B32_LIT,
      register_bit_offset, source_register, lane_type, out_lane);
}

iree_status_t loom_amdgpu_widen_f16_range_lane_to_f32(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_descriptor_ref_t high_descriptor_ref,
    loom_value_id_t low_source, uint32_t source_register_count,
    uint32_t lane_index, loom_type_t source_lane_type,
    loom_type_t result_lane_type, loom_value_id_t* out_lane) {
  if ((lane_index & 1u) != 0u &&
      high_descriptor_ref != LOOM_AMDGPU_DESCRIPTOR_REF_NONE) {
    loom_value_id_t source_register = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_extract_low_register_unit(
        context, source_op, low_source, source_register_count, lane_index / 2u,
        source_lane_type, &source_register));
    IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
        context, source_op, source_register, &source_register));
    return loom_amdgpu_emit_vgpr_unary(context, source_op, high_descriptor_ref,
                                       source_register, result_lane_type,
                                       out_lane);
  }

  loom_value_id_t f16_lane = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_extract_f16_lane_as_low_bits(
      context, source_op, low_source, source_register_count, lane_index,
      source_lane_type, &f16_lane));
  return loom_amdgpu_emit_vgpr_unary(context, source_op,
                                     LOOM_AMDGPU_DESCRIPTOR_REF_V_CVT_F32_F16,
                                     f16_lane, result_lane_type, out_lane);
}
