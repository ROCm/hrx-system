// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Shared AMDGPU subgroup cross-lane packet emission helpers.

#include "loom/target/arch/amdgpu/lower/constants.h"
#include "loom/target/arch/amdgpu/lower/emit.h"
#include "loom/target/arch/amdgpu/lower/subgroup.h"
#include "loom/target/arch/amdgpu/lower/types.h"
#include "loom/target/arch/amdgpu/refs/target_refs.h"

enum {
  LOOM_AMDGPU_DS_SWIZZLE_BITMASK_AND = 0x1Fu,
  LOOM_AMDGPU_DS_SWIZZLE_BITMASK_XOR_SHIFT = 10u,
};

// v_permlanex16_b32 lane selectors (four bits per lane, lanes 0-7 then 8-15)
// that make every lane read the same lane of the other row: lane XOR 16 in a
// wave32 group.
static const uint32_t kLoomAmdgpuPermlanex16IdentitySelectors[] = {
    0x76543210u,
    0xFEDCBA98u,
};

typedef struct loom_amdgpu_dpp_xor_control_t {
  // DPP control supported by legacy and DPP16 descriptors.
  uint16_t legacy_control;
  // DPP control supported only by DPP16 descriptors.
  uint16_t dpp16_control;
} loom_amdgpu_dpp_xor_control_t;

typedef struct loom_amdgpu_dpp_descriptor_family_t {
  // Descriptor moving one source register through a DPP control.
  loom_amdgpu_descriptor_ref_t move_ref;
  // Descriptor applying the same DPP control to a conditional false operand.
  loom_amdgpu_descriptor_ref_t conditional_ref;
  // Descriptor updating selected destination banks while preserving the rest.
  loom_amdgpu_descriptor_ref_t masked_move_ref;
} loom_amdgpu_dpp_descriptor_family_t;

static const loom_amdgpu_dpp_xor_control_t kLoomAmdgpuDppXorControls[] = {
    [1] = {.legacy_control = LOOM_AMDGPU_DPP_CTRL_QUAD_SWAP_1,
           .dpp16_control = LOOM_AMDGPU_DPP_CTRL_QUAD_SWAP_1},
    [2] = {.legacy_control = LOOM_AMDGPU_DPP_CTRL_QUAD_SWAP_2,
           .dpp16_control = LOOM_AMDGPU_DPP_CTRL_QUAD_SWAP_2},
    [4] = {.dpp16_control = LOOM_AMDGPU_DPP_CTRL_ROW_XMASK_BASE + 4},
    [8] = {.dpp16_control = LOOM_AMDGPU_DPP_CTRL_ROW_XMASK_BASE + 8},
};

static const loom_amdgpu_dpp_descriptor_family_t
    kLoomAmdgpuDppDescriptorFamilies[] = {
        {
            .move_ref = LOOM_AMDGPU_DESCRIPTOR_REF_V_MOV_B32_DPP16,
            .conditional_ref = LOOM_AMDGPU_DESCRIPTOR_REF_V_CNDMASK_B32_DPP16,
            .masked_move_ref =
                LOOM_AMDGPU_DESCRIPTOR_REF_V_MOV_B32_DPP16_MASKED,
        },
        {
            .move_ref = LOOM_AMDGPU_DESCRIPTOR_REF_V_MOV_B32_DPP,
            .conditional_ref = LOOM_AMDGPU_DESCRIPTOR_REF_V_CNDMASK_B32_DPP,
            .masked_move_ref = LOOM_AMDGPU_DESCRIPTOR_REF_V_MOV_B32_DPP_MASKED,
        },
};

static const loom_amdgpu_dpp_descriptor_family_t*
loom_amdgpu_select_dpp_descriptor_family(
    const loom_low_descriptor_set_t* descriptor_set) {
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(kLoomAmdgpuDppDescriptorFamilies); ++i) {
    const loom_amdgpu_dpp_descriptor_family_t* family =
        &kLoomAmdgpuDppDescriptorFamilies[i];
    if (loom_amdgpu_descriptor_set_has_ref(descriptor_set, family->move_ref)) {
      return family;
    }
  }
  return NULL;
}

loom_amdgpu_descriptor_ref_t loom_amdgpu_select_dpp_descriptor_ref(
    const loom_low_descriptor_set_t* descriptor_set) {
  const loom_amdgpu_dpp_descriptor_family_t* family =
      loom_amdgpu_select_dpp_descriptor_family(descriptor_set);
  return family == NULL ? LOOM_AMDGPU_DESCRIPTOR_REF_NONE : family->move_ref;
}

bool loom_amdgpu_select_direct_xor_lane_recipe(
    const loom_low_descriptor_set_t* descriptor_set, uint32_t width,
    uint32_t lane_xor, loom_amdgpu_direct_xor_lane_recipe_t* out_recipe) {
  *out_recipe = (loom_amdgpu_direct_xor_lane_recipe_t){
      .descriptor_ref = LOOM_AMDGPU_DESCRIPTOR_REF_NONE,
      .conditional_ref = LOOM_AMDGPU_DESCRIPTOR_REF_NONE,
      .masked_move_ref = LOOM_AMDGPU_DESCRIPTOR_REF_NONE,
  };
  if (!loom_amdgpu_u32_is_power_of_two(width) || lane_xor == 0 ||
      lane_xor >= width) {
    return false;
  }

  const loom_amdgpu_dpp_descriptor_family_t* dpp_family =
      loom_amdgpu_select_dpp_descriptor_family(descriptor_set);
  const loom_amdgpu_descriptor_ref_t dpp_descriptor_ref =
      dpp_family == NULL ? LOOM_AMDGPU_DESCRIPTOR_REF_NONE
                         : dpp_family->move_ref;
  uint32_t dpp_ctrl = 0;
  if (lane_xor < IREE_ARRAYSIZE(kLoomAmdgpuDppXorControls)) {
    const loom_amdgpu_dpp_xor_control_t* control =
        &kLoomAmdgpuDppXorControls[lane_xor];
    dpp_ctrl = dpp_descriptor_ref == LOOM_AMDGPU_DESCRIPTOR_REF_V_MOV_B32_DPP16
                   ? control->dpp16_control
                   : control->legacy_control;
  }
  if (dpp_ctrl != 0 && dpp_descriptor_ref != LOOM_AMDGPU_DESCRIPTOR_REF_NONE) {
    *out_recipe = (loom_amdgpu_direct_xor_lane_recipe_t){
        .descriptor_ref = dpp_descriptor_ref,
        .conditional_ref = loom_amdgpu_descriptor_set_has_ref(
                               descriptor_set, dpp_family->conditional_ref)
                               ? dpp_family->conditional_ref
                               : LOOM_AMDGPU_DESCRIPTOR_REF_NONE,
        .masked_move_ref = loom_amdgpu_descriptor_set_has_ref(
                               descriptor_set, dpp_family->masked_move_ref)
                               ? dpp_family->masked_move_ref
                               : LOOM_AMDGPU_DESCRIPTOR_REF_NONE,
        .immediate = dpp_ctrl,
        .crosslane_kind = LOOM_AMDGPU_CROSSLANE_DPP,
    };
    return true;
  }

  if (lane_xor < 32 &&
      loom_amdgpu_descriptor_set_has_ref(
          descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_DS_SWIZZLE_B32)) {
    *out_recipe = (loom_amdgpu_direct_xor_lane_recipe_t){
        .descriptor_ref = LOOM_AMDGPU_DESCRIPTOR_REF_DS_SWIZZLE_B32,
        .conditional_ref = LOOM_AMDGPU_DESCRIPTOR_REF_NONE,
        .masked_move_ref = LOOM_AMDGPU_DESCRIPTOR_REF_NONE,
        .immediate = LOOM_AMDGPU_DS_SWIZZLE_BITMASK_AND |
                     (lane_xor << LOOM_AMDGPU_DS_SWIZZLE_BITMASK_XOR_SHIFT),
        .crosslane_kind = LOOM_AMDGPU_CROSSLANE_SWIZZLE,
    };
    return true;
  }

  return false;
}

bool loom_amdgpu_select_subgroup_xor_lane_recipe(
    const loom_low_descriptor_set_t* descriptor_set, uint32_t wavefront_size,
    uint32_t width, uint32_t lane_xor,
    loom_amdgpu_direct_xor_lane_recipe_t* out_recipe) {
  // In a wave32 subgroup the two DPP rows of a 32-lane group are exchanged by
  // v_permlanex16_b32 with identity selectors, a VALU move that avoids the LDS
  // crossbar round trip and its wait. Wave64 keeps the DS swizzle.
  if (wavefront_size == 32 && width == 32 &&
      lane_xor == LOOM_AMDGPU_DPP_ROW_LANE_COUNT &&
      loom_amdgpu_descriptor_set_has_ref(
          descriptor_set, LOOM_AMDGPU_DESCRIPTOR_REF_V_PERMLANEX16_B32)) {
    *out_recipe = (loom_amdgpu_direct_xor_lane_recipe_t){
        .descriptor_ref = LOOM_AMDGPU_DESCRIPTOR_REF_V_PERMLANEX16_B32,
        .conditional_ref = LOOM_AMDGPU_DESCRIPTOR_REF_NONE,
        .masked_move_ref = LOOM_AMDGPU_DESCRIPTOR_REF_NONE,
        .immediate = 0,
        .crosslane_kind = LOOM_AMDGPU_CROSSLANE_PERMLANEX16,
    };
    return true;
  }
  return loom_amdgpu_select_direct_xor_lane_recipe(descriptor_set, width,
                                                   lane_xor, out_recipe);
}

iree_status_t loom_amdgpu_emit_permlanex16_selectors(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_permlanex16_selectors_t* out_selectors) {
  *out_selectors = (loom_amdgpu_permlanex16_selectors_t){
      .low = LOOM_VALUE_ID_INVALID,
      .high = LOOM_VALUE_ID_INVALID,
  };
  // Both selector words are SGPR operands: one VOP3 instruction cannot hold
  // two different literals.
  loom_type_t selector_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_amdgpu_make_sgpr_type(context, &selector_type));
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_const_u32(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_MOV_B32,
      kLoomAmdgpuPermlanex16IdentitySelectors[0], selector_type,
      &out_selectors->low));
  return loom_amdgpu_emit_const_u32(context, source_op,
                                    LOOM_AMDGPU_DESCRIPTOR_REF_S_MOV_B32,
                                    kLoomAmdgpuPermlanex16IdentitySelectors[1],
                                    selector_type, &out_selectors->high);
}

iree_status_t loom_amdgpu_emit_permlanex16_register(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_resolved_descriptor_t* descriptor,
    const loom_amdgpu_permlanex16_selectors_t* selectors,
    loom_value_id_t low_source_value, loom_type_t lane_type,
    loom_value_id_t* out_low_result) {
  *out_low_result = LOOM_VALUE_ID_INVALID;
  const loom_value_id_t operands[] = {
      low_source_value,
      selectors->low,
      selectors->high,
  };
  loom_op_t* low_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
      context, descriptor, operands, IREE_ARRAYSIZE(operands),
      loom_named_attr_slice_empty(), &lane_type, 1, /*tied_results=*/NULL,
      /*tied_result_count=*/0, source_op->location, &low_op));
  *out_low_result = loom_value_slice_get(loom_low_op_results(low_op), 0);
  return iree_ok_status();
}

iree_status_t loom_amdgpu_emit_subgroup_bpermute_register(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_resolved_descriptor_t* descriptor,
    loom_value_id_t low_source_byte_offset, uint32_t static_byte_offset,
    loom_value_id_t low_source_value, loom_type_t lane_type,
    loom_value_id_t* out_low_result) {
  *out_low_result = LOOM_VALUE_ID_INVALID;
  const loom_value_id_t operands[] = {
      low_source_byte_offset,
      low_source_value,
  };
  loom_named_attr_t attrs[1] = {0};
  iree_host_size_t attr_count = 0;
  if (static_byte_offset != 0) {
    IREE_RETURN_IF_ERROR(loom_amdgpu_append_i64_attr(
        context, IREE_SV("offset"), static_byte_offset, attrs,
        IREE_ARRAYSIZE(attrs), &attr_count));
  }
  loom_op_t* low_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
      context, descriptor, operands, IREE_ARRAYSIZE(operands),
      loom_make_named_attr_slice(attrs, attr_count), &lane_type, 1,
      /*tied_results=*/NULL, /*tied_result_count=*/0, source_op->location,
      &low_op));
  *out_low_result = loom_value_slice_get(loom_low_op_results(low_op), 0);
  return iree_ok_status();
}

iree_status_t loom_amdgpu_emit_subgroup_readlane_register(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_resolved_descriptor_t* descriptor,
    loom_value_id_t source_value, uint32_t lane, loom_type_t result_type,
    loom_value_id_t* out_low_result) {
  *out_low_result = LOOM_VALUE_ID_INVALID;
  loom_named_attr_t attrs[1];
  iree_host_size_t attr_count = 0;
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_append_i64_attr(context, IREE_SV("lane"), lane, attrs,
                                  IREE_ARRAYSIZE(attrs), &attr_count));
  loom_op_t* low_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
      context, descriptor, &source_value, 1,
      loom_make_named_attr_slice(attrs, attr_count), &result_type, 1,
      /*tied_results=*/NULL, /*tied_result_count=*/0, source_op->location,
      &low_op));
  *out_low_result = loom_value_slice_get(loom_low_op_results(low_op), 0);
  return iree_ok_status();
}

iree_status_t loom_amdgpu_emit_subgroup_readlane_sgpr_register(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_resolved_descriptor_t* descriptor,
    loom_value_id_t source_value, loom_value_id_t source_lane,
    loom_type_t result_type, loom_value_id_t* out_low_result) {
  *out_low_result = LOOM_VALUE_ID_INVALID;
  const loom_value_id_t operands[] = {
      source_value,
      source_lane,
  };
  loom_op_t* low_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
      context, descriptor, operands, IREE_ARRAYSIZE(operands),
      loom_make_named_attr_slice(NULL, 0), &result_type, 1,
      /*tied_results=*/NULL, /*tied_result_count=*/0, source_op->location,
      &low_op));
  *out_low_result = loom_value_slice_get(loom_low_op_results(low_op), 0);
  return iree_ok_status();
}

iree_status_t loom_amdgpu_emit_direct_crosslane_register(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_resolved_descriptor_t* descriptor,
    loom_amdgpu_crosslane_kind_t crosslane_kind,
    loom_value_id_t low_source_value, uint32_t immediate, loom_type_t lane_type,
    loom_value_id_t* out_low_result) {
  *out_low_result = LOOM_VALUE_ID_INVALID;
  IREE_ASSERT(crosslane_kind == LOOM_AMDGPU_CROSSLANE_DPP ||
              crosslane_kind == LOOM_AMDGPU_CROSSLANE_SWIZZLE);
  loom_named_attr_t attrs[1];
  iree_host_size_t attr_count = 0;
  const iree_string_view_t immediate_attr_name =
      crosslane_kind == LOOM_AMDGPU_CROSSLANE_DPP ? IREE_SV("dpp_ctrl")
                                                  : IREE_SV("offset");
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_append_i64_attr(context, immediate_attr_name, immediate,
                                  attrs, IREE_ARRAYSIZE(attrs), &attr_count));
  loom_op_t* low_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
      context, descriptor, &low_source_value, 1,
      loom_make_named_attr_slice(attrs, attr_count), &lane_type, 1,
      /*tied_results=*/NULL, /*tied_result_count=*/0, source_op->location,
      &low_op));
  *out_low_result = loom_value_slice_get(loom_low_op_results(low_op), 0);
  return iree_ok_status();
}

iree_status_t loom_amdgpu_emit_subgroup_lane_byte_offset(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t low_source_lane, loom_type_t lane_type,
    loom_value_id_t* out_low_source_byte_offset) {
  return loom_amdgpu_emit_vgpr_shift(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_V_LSHLREV_B32_LIT, 2,
      low_source_lane, lane_type, out_low_source_byte_offset);
}
