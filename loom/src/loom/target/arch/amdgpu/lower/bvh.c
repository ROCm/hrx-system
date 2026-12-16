// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amdgpu/lower/bvh.h"

#include <stdint.h>

#include "loom/ir/module.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amdgpu/lower/emit.h"
#include "loom/target/arch/amdgpu/lower/legality.h"
#include "loom/target/arch/amdgpu/lower/types.h"
#include "loom/target/arch/amdgpu/refs/target_refs.h"

// RDNA 3 / 3.5 / 4 128-bit BVH resource descriptor (FMT_IMG_BVH) bit masks.
// Word 0: base_address[39:8] (256-byte aligned base shifted right by 8)
// Word 1: base_address[55:40] | sort_triangles_first[20] |
//         box_sorting_heuristic[22:21] | box_sort_en[31]
// Word 2: (bvh_size - 1)[31:0]  (42-bit node-range cover: 0xFFFFFFFF)
// Word 3: (bvh_size - 1)[41:32] | compressed_format_en[19] |
//         wide_sort_en[21] | instance_en[22] | pointer_flags[23] |
//         triangle_return_mode[24] | type_bvh[31]
enum {
  LOOM_AMDGPU_BVH_WORD1_SORT_TRIANGLES_FIRST = UINT32_C(1) << 20,
  LOOM_AMDGPU_BVH_WORD1_BOX_SORT_LARGEST = UINT32_C(1) << 21,
  LOOM_AMDGPU_BVH_WORD1_BOX_SORT_MIDPOINT = UINT32_C(2) << 21,
  LOOM_AMDGPU_BVH_WORD1_BOX_SORT_EN = UINT32_C(1) << 31,

  LOOM_AMDGPU_BVH_WORD2_MAX_SIZE_LO = UINT32_C(0xFFFFFFFF),
  LOOM_AMDGPU_BVH_WORD3_MAX_SIZE_HI = UINT32_C(0x000003FF),
  LOOM_AMDGPU_BVH_WORD3_COMPRESSED_FORMAT_EN = UINT32_C(1) << 19,
  LOOM_AMDGPU_BVH_WORD3_WIDE_SORT_EN = UINT32_C(1) << 21,
  LOOM_AMDGPU_BVH_WORD3_POINTER_FLAGS = UINT32_C(1) << 23,
  LOOM_AMDGPU_BVH_WORD3_TRIANGLE_RETURN_MODE = UINT32_C(1) << 24,
  LOOM_AMDGPU_BVH_WORD3_TYPE_BVH = UINT32_C(1) << 31,
};

static uint32_t loom_amdgpu_bvh_box_sort_word1_flags(
    loom_kernel_box_sort_t box_sort) {
  switch (box_sort) {
    case LOOM_KERNEL_BOX_SORT_CLOSEST:
      return LOOM_AMDGPU_BVH_WORD1_BOX_SORT_EN;
    case LOOM_KERNEL_BOX_SORT_LARGEST:
      return LOOM_AMDGPU_BVH_WORD1_BOX_SORT_EN |
             LOOM_AMDGPU_BVH_WORD1_BOX_SORT_LARGEST;
    case LOOM_KERNEL_BOX_SORT_MIDPOINT:
      return LOOM_AMDGPU_BVH_WORD1_BOX_SORT_EN |
             LOOM_AMDGPU_BVH_WORD1_BOX_SORT_MIDPOINT;
    case LOOM_KERNEL_BOX_SORT_DISABLED:
    default:
      return 0u;
  }
}

// Emits a 4-SGPR hardware BVH resource descriptor anchored at |low_bvh_base|
// (a 2-SGPR 64-bit byte address) when |include_base_in_rsrc| is true, or with
// zero base address when |include_base_in_rsrc| is false (RDNA 4 BVH8/dual,
// which pass bvh_base explicitly in VADDR0).
static iree_status_t loom_amdgpu_emit_bvh_resource_descriptor(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t low_bvh_base, bool include_base_in_rsrc,
    uint32_t word1_flags, uint32_t word3_value, loom_value_id_t* out_rsrc) {
  *out_rsrc = LOOM_VALUE_ID_INVALID;
  loom_type_t sgpr_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_amdgpu_make_sgpr_type(context, &sgpr_type));
  loom_type_t sgpr4_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_amdgpu_make_sgpr_range_type(context, 4, &sgpr4_type));

  loom_value_id_t words[4] = {0};
  if (include_base_in_rsrc) {
    loom_value_id_t base_lo = LOOM_VALUE_ID_INVALID;
    loom_value_id_t base_hi = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_extract_low_register_unit(
        context, source_op, low_bvh_base, 2, 0, sgpr_type, &base_lo));
    IREE_RETURN_IF_ERROR(loom_amdgpu_extract_low_register_unit(
        context, source_op, low_bvh_base, 2, 1, sgpr_type, &base_hi));

    // word0 = (base_lo >> 8) | (base_hi << 24)
    loom_value_id_t lo_shr8 = LOOM_VALUE_ID_INVALID;
    loom_value_id_t hi_shl24 = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_sgpr_binary_immediate(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_LSHR_B32, base_lo, 8,
        sgpr_type, &lo_shr8));
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_sgpr_binary_immediate(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_LSHL_B32, base_hi, 24,
        sgpr_type, &hi_shl24));
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_binary(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_OR_B32, lo_shr8,
        hi_shl24, sgpr_type, &words[0]));

    // word1 = ((base_hi >> 8) & 0xFFFF) | word1_flags
    loom_value_id_t hi_shr8 = LOOM_VALUE_ID_INVALID;
    loom_value_id_t hi_masked = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_sgpr_binary_immediate(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_LSHR_B32, base_hi, 8,
        sgpr_type, &hi_shr8));
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_sgpr_binary_immediate(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_AND_B32, hi_shr8,
        0xFFFFu, sgpr_type, &hi_masked));
    if (word1_flags != 0) {
      IREE_RETURN_IF_ERROR(loom_amdgpu_emit_sgpr_binary_immediate(
          context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_OR_B32, hi_masked,
          word1_flags, sgpr_type, &words[1]));
    } else {
      words[1] = hi_masked;
    }
  } else {
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_const_u32(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_MOV_B32, 0u, sgpr_type,
        &words[0]));
    IREE_RETURN_IF_ERROR(loom_amdgpu_emit_const_u32(
        context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_MOV_B32, word1_flags,
        sgpr_type, &words[1]));
  }

  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_const_u32(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_MOV_B32,
      LOOM_AMDGPU_BVH_WORD2_MAX_SIZE_LO, sgpr_type, &words[2]));
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_const_u32(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_MOV_B32, word3_value,
      sgpr_type, &words[3]));
  return loom_amdgpu_build_low_register_range(context, source_op, words, 4,
                                              sgpr4_type, out_rsrc);
}

// Emits a 2-VGPR 64-bit node-shifted base address (bvh_ptr >> 3) for RDNA 4
// image_bvh8_intersect_ray / image_bvh_dual_intersect_ray VADDR0.
static iree_status_t loom_amdgpu_emit_bvh_base_shr3_vgpr2(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t low_bvh_base, loom_value_id_t* out_vgpr2) {
  *out_vgpr2 = LOOM_VALUE_ID_INVALID;
  loom_type_t sgpr_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_amdgpu_make_sgpr_type(context, &sgpr_type));
  loom_type_t sgpr2_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_amdgpu_make_sgpr_range_type(context, 2, &sgpr2_type));

  loom_value_id_t base_lo = LOOM_VALUE_ID_INVALID;
  loom_value_id_t base_hi = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_extract_low_register_unit(
      context, source_op, low_bvh_base, 2, 0, sgpr_type, &base_lo));
  IREE_RETURN_IF_ERROR(loom_amdgpu_extract_low_register_unit(
      context, source_op, low_bvh_base, 2, 1, sgpr_type, &base_hi));

  loom_value_id_t lo_shr3 = LOOM_VALUE_ID_INVALID;
  loom_value_id_t hi_shl29 = LOOM_VALUE_ID_INVALID;
  loom_value_id_t shr3_lo = LOOM_VALUE_ID_INVALID;
  loom_value_id_t shr3_hi = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_sgpr_binary_immediate(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_LSHR_B32, base_lo, 3,
      sgpr_type, &lo_shr3));
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_sgpr_binary_immediate(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_LSHL_B32, base_hi, 29,
      sgpr_type, &hi_shl29));
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_binary(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_OR_B32, lo_shr3,
      hi_shl29, sgpr_type, &shr3_lo));
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_sgpr_binary_immediate(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_S_LSHR_B32, base_hi, 3,
      sgpr_type, &shr3_hi));

  const loom_value_id_t sgpr_words[2] = {shr3_lo, shr3_hi};
  loom_value_id_t low_sgpr2 = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_build_low_register_range(
      context, source_op, sgpr_words, 2, sgpr2_type, &low_sgpr2));
  return loom_amdgpu_materialize_low_vgpr_b32_registers(context, source_op,
                                                        low_sgpr2, out_vgpr2);
}

iree_status_t loom_amdgpu_select_kernel_bvh_intersect_ray_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_bvh_intersect_plan_t* out_plan, bool* out_selected) {
  *out_plan = (loom_amdgpu_bvh_intersect_plan_t){0};
  *out_selected = false;

  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_type_t node_type = loom_module_value_type(
      module, loom_kernel_bvh_intersect_ray_node_ptr(source_op));
  const bool is_64bit =
      loom_type_element_type(node_type) == LOOM_SCALAR_TYPE_I64;
  const loom_amdgpu_descriptor_ref_t ref =
      is_64bit ? LOOM_AMDGPU_DESCRIPTOR_REF_IMAGE_BVH64_INTERSECT_RAY_NSA
               : LOOM_AMDGPU_DESCRIPTOR_REF_IMAGE_BVH_INTERSECT_RAY_NSA;
  bool present = false;
  IREE_RETURN_IF_ERROR(loom_amdgpu_resolve_descriptor_ref_if_present(
      context, ref, &out_plan->descriptor, &present));
  if (!present) {
    return iree_ok_status();
  }

  loom_type_t result_type = loom_type_none();
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_make_vgpr_range_type(context, 4, &result_type));
  IREE_RETURN_IF_ERROR(loom_low_lower_plan_value_type(
      context, loom_kernel_bvh_intersect_ray_result(source_op), result_type));
  out_plan->result_units = 4;
  *out_selected = true;
  return iree_ok_status();
}

iree_status_t loom_amdgpu_lower_kernel_bvh_intersect_ray(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_bvh_intersect_plan_t* plan) {
  const loom_value_id_t low_bvh = loom_low_lower_lookup_value(
      context, loom_kernel_bvh_intersect_ray_bvh(source_op));

  loom_value_id_t low_node_ptr = LOOM_VALUE_ID_INVALID;
  loom_value_id_t low_extent = LOOM_VALUE_ID_INVALID;
  loom_value_id_t low_origin = LOOM_VALUE_ID_INVALID;
  loom_value_id_t low_dir = LOOM_VALUE_ID_INVALID;
  loom_value_id_t low_inv_dir = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32_registers(
      context, source_op,
      loom_low_lower_lookup_value(
          context, loom_kernel_bvh_intersect_ray_node_ptr(source_op)),
      &low_node_ptr));
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
      context, source_op,
      loom_low_lower_lookup_value(
          context, loom_kernel_bvh_intersect_ray_ray_extent(source_op)),
      &low_extent));
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32_registers(
      context, source_op,
      loom_low_lower_lookup_value(
          context, loom_kernel_bvh_intersect_ray_ray_origin(source_op)),
      &low_origin));
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32_registers(
      context, source_op,
      loom_low_lower_lookup_value(
          context, loom_kernel_bvh_intersect_ray_ray_dir(source_op)),
      &low_dir));
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32_registers(
      context, source_op,
      loom_low_lower_lookup_value(
          context, loom_kernel_bvh_intersect_ray_ray_inv_dir(source_op)),
      &low_inv_dir));

  const loom_kernel_box_sort_t box_sort =
      loom_kernel_bvh_intersect_ray_has_box_sort(source_op)
          ? loom_kernel_bvh_intersect_ray_box_sort(source_op)
          : LOOM_KERNEL_BOX_SORT_CLOSEST;
  const bool pointer_flags =
      loom_kernel_bvh_intersect_ray_has_pointer_flags(source_op) &&
      loom_kernel_bvh_intersect_ray_pointer_flags(source_op);
  const bool tri_return_mode =
      !loom_kernel_bvh_intersect_ray_has_triangle_return_mode(source_op) ||
      loom_kernel_bvh_intersect_ray_triangle_return_mode(source_op);

  const uint32_t word1_flags = loom_amdgpu_bvh_box_sort_word1_flags(box_sort);
  const uint32_t word3_val =
      LOOM_AMDGPU_BVH_WORD3_MAX_SIZE_HI | LOOM_AMDGPU_BVH_WORD3_TYPE_BVH |
      (tri_return_mode ? LOOM_AMDGPU_BVH_WORD3_TRIANGLE_RETURN_MODE : 0u) |
      (pointer_flags ? LOOM_AMDGPU_BVH_WORD3_POINTER_FLAGS : 0u);

  loom_value_id_t low_rsrc = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_bvh_resource_descriptor(
      context, source_op, low_bvh, /*include_base_in_rsrc=*/true, word1_flags,
      word3_val, &low_rsrc));

  const loom_value_id_t operands[6] = {
      low_node_ptr, low_extent, low_origin, low_dir, low_inv_dir, low_rsrc,
  };
  const loom_type_t result_type = loom_low_lower_value_binding_type(
      context, loom_kernel_bvh_intersect_ray_result(source_op));
  loom_op_t* low_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
      context, &plan->descriptor, operands, IREE_ARRAYSIZE(operands),
      loom_named_attr_slice_empty(), &result_type, 1, /*tied_results=*/NULL,
      /*tied_result_count=*/0, source_op->location, &low_op));
  return loom_low_lower_bind_value(
      context, loom_kernel_bvh_intersect_ray_result(source_op),
      loom_value_slice_get(loom_low_op_results(low_op), 0));
}

static iree_status_t loom_amdgpu_select_kernel_bvh10_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_descriptor_ref_t ref, loom_value_id_t result_value,
    loom_amdgpu_bvh_intersect_plan_t* out_plan, bool* out_selected) {
  *out_plan = (loom_amdgpu_bvh_intersect_plan_t){0};
  *out_selected = false;

  bool present = false;
  IREE_RETURN_IF_ERROR(loom_amdgpu_resolve_descriptor_ref_if_present(
      context, ref, &out_plan->descriptor, &present));
  if (!present) {
    return iree_ok_status();
  }

  loom_type_t result_type = loom_type_none();
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_make_vgpr_range_type(context, 10, &result_type));
  IREE_RETURN_IF_ERROR(
      loom_low_lower_plan_value_type(context, result_value, result_type));
  out_plan->result_units = 10;
  *out_selected = true;
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_lower_kernel_bvh10_common(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_bvh_intersect_plan_t* plan, loom_value_id_t bvh_val,
    loom_value_id_t node_val, loom_value_id_t extent_val,
    loom_value_id_t mask_val, loom_value_id_t origin_val,
    loom_value_id_t dir_val, loom_value_id_t result_val,
    loom_kernel_box_sort_t box_sort, bool sort_triangles_first, bool wide_sort,
    bool compressed_format) {
  const loom_value_id_t low_bvh = loom_low_lower_lookup_value(context, bvh_val);
  loom_value_id_t low_bvh_base = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_bvh_base_shr3_vgpr2(
      context, source_op, low_bvh, &low_bvh_base));

  loom_value_id_t low_extent = LOOM_VALUE_ID_INVALID;
  loom_value_id_t low_mask = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
      context, source_op, loom_low_lower_lookup_value(context, extent_val),
      &low_extent));
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
      context, source_op, loom_low_lower_lookup_value(context, mask_val),
      &low_mask));
  loom_type_t vgpr2_type = loom_type_none();
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_make_vgpr_range_type(context, 2, &vgpr2_type));
  const loom_value_id_t extent_mask_words[2] = {low_extent, low_mask};
  loom_value_id_t low_extent_mask = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_build_low_register_range(
      context, source_op, extent_mask_words, 2, vgpr2_type, &low_extent_mask));

  loom_value_id_t low_origin = LOOM_VALUE_ID_INVALID;
  loom_value_id_t low_dir = LOOM_VALUE_ID_INVALID;
  loom_value_id_t low_node = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32_registers(
      context, source_op, loom_low_lower_lookup_value(context, origin_val),
      &low_origin));
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32_registers(
      context, source_op, loom_low_lower_lookup_value(context, dir_val),
      &low_dir));
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32_registers(
      context, source_op, loom_low_lower_lookup_value(context, node_val),
      &low_node));

  const uint32_t word1_flags =
      loom_amdgpu_bvh_box_sort_word1_flags(box_sort) |
      (sort_triangles_first ? LOOM_AMDGPU_BVH_WORD1_SORT_TRIANGLES_FIRST : 0u);
  const uint32_t word3_val =
      LOOM_AMDGPU_BVH_WORD3_MAX_SIZE_HI | LOOM_AMDGPU_BVH_WORD3_TYPE_BVH |
      LOOM_AMDGPU_BVH_WORD3_TRIANGLE_RETURN_MODE |
      (compressed_format ? LOOM_AMDGPU_BVH_WORD3_COMPRESSED_FORMAT_EN : 0u) |
      (wide_sort ? LOOM_AMDGPU_BVH_WORD3_WIDE_SORT_EN : 0u);

  loom_value_id_t low_rsrc = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_emit_bvh_resource_descriptor(
      context, source_op, low_bvh, /*include_base_in_rsrc=*/false, word1_flags,
      word3_val, &low_rsrc));

  const loom_value_id_t operands[6] = {
      low_bvh_base, low_extent_mask, low_origin, low_dir, low_node, low_rsrc,
  };
  const loom_type_t result_type =
      loom_low_lower_value_binding_type(context, result_val);
  loom_op_t* low_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
      context, &plan->descriptor, operands, IREE_ARRAYSIZE(operands),
      loom_named_attr_slice_empty(), &result_type, 1, /*tied_results=*/NULL,
      /*tied_result_count=*/0, source_op->location, &low_op));
  return loom_low_lower_bind_value(
      context, result_val,
      loom_value_slice_get(loom_low_op_results(low_op), 0));
}

iree_status_t loom_amdgpu_select_kernel_bvh8_intersect_ray_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_bvh_intersect_plan_t* out_plan, bool* out_selected) {
  return loom_amdgpu_select_kernel_bvh10_plan(
      context, source_op, LOOM_AMDGPU_DESCRIPTOR_REF_IMAGE_BVH8_INTERSECT_RAY,
      loom_kernel_bvh8_intersect_ray_result(source_op), out_plan, out_selected);
}

iree_status_t loom_amdgpu_lower_kernel_bvh8_intersect_ray(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_bvh_intersect_plan_t* plan) {
  const loom_kernel_box_sort_t box_sort =
      loom_kernel_bvh8_intersect_ray_has_box_sort(source_op)
          ? loom_kernel_bvh8_intersect_ray_box_sort(source_op)
          : LOOM_KERNEL_BOX_SORT_CLOSEST;
  const bool sort_tris =
      !loom_kernel_bvh8_intersect_ray_has_sort_triangles_first(source_op) ||
      loom_kernel_bvh8_intersect_ray_sort_triangles_first(source_op);
  const bool wide_sort =
      !loom_kernel_bvh8_intersect_ray_has_wide_sort(source_op) ||
      loom_kernel_bvh8_intersect_ray_wide_sort(source_op);
  const bool compressed =
      !loom_kernel_bvh8_intersect_ray_has_compressed_format(source_op) ||
      loom_kernel_bvh8_intersect_ray_compressed_format(source_op);
  return loom_amdgpu_lower_kernel_bvh10_common(
      context, source_op, plan, loom_kernel_bvh8_intersect_ray_bvh(source_op),
      loom_kernel_bvh8_intersect_ray_node_ptr(source_op),
      loom_kernel_bvh8_intersect_ray_ray_extent(source_op),
      loom_kernel_bvh8_intersect_ray_instance_mask(source_op),
      loom_kernel_bvh8_intersect_ray_ray_origin(source_op),
      loom_kernel_bvh8_intersect_ray_ray_dir(source_op),
      loom_kernel_bvh8_intersect_ray_result(source_op), box_sort, sort_tris,
      wide_sort, compressed);
}

iree_status_t loom_amdgpu_select_kernel_bvh_dual_intersect_ray_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_bvh_intersect_plan_t* out_plan, bool* out_selected) {
  return loom_amdgpu_select_kernel_bvh10_plan(
      context, source_op,
      LOOM_AMDGPU_DESCRIPTOR_REF_IMAGE_BVH_DUAL_INTERSECT_RAY,
      loom_kernel_bvh_dual_intersect_ray_result(source_op), out_plan,
      out_selected);
}

iree_status_t loom_amdgpu_lower_kernel_bvh_dual_intersect_ray(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_bvh_intersect_plan_t* plan) {
  const loom_kernel_box_sort_t box_sort =
      loom_kernel_bvh_dual_intersect_ray_has_box_sort(source_op)
          ? loom_kernel_bvh_dual_intersect_ray_box_sort(source_op)
          : LOOM_KERNEL_BOX_SORT_CLOSEST;
  const bool sort_tris =
      loom_kernel_bvh_dual_intersect_ray_has_sort_triangles_first(source_op) &&
      loom_kernel_bvh_dual_intersect_ray_sort_triangles_first(source_op);
  const bool wide_sort =
      loom_kernel_bvh_dual_intersect_ray_has_wide_sort(source_op) &&
      loom_kernel_bvh_dual_intersect_ray_wide_sort(source_op);
  const bool compressed =
      loom_kernel_bvh_dual_intersect_ray_has_compressed_format(source_op) &&
      loom_kernel_bvh_dual_intersect_ray_compressed_format(source_op);
  return loom_amdgpu_lower_kernel_bvh10_common(
      context, source_op, plan,
      loom_kernel_bvh_dual_intersect_ray_bvh(source_op),
      loom_kernel_bvh_dual_intersect_ray_node_ptrs(source_op),
      loom_kernel_bvh_dual_intersect_ray_ray_extent(source_op),
      loom_kernel_bvh_dual_intersect_ray_instance_mask(source_op),
      loom_kernel_bvh_dual_intersect_ray_ray_origin(source_op),
      loom_kernel_bvh_dual_intersect_ray_ray_dir(source_op),
      loom_kernel_bvh_dual_intersect_ray_result(source_op), box_sort, sort_tris,
      wide_sort, compressed);
}

iree_status_t loom_amdgpu_select_kernel_bvh_stack_push_pop_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_bvh_stack_plan_t* out_plan, bool* out_selected) {
  *out_plan = (loom_amdgpu_bvh_stack_plan_t){0};
  *out_selected = false;

  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_type_t children_type = loom_module_value_type(
      module, loom_kernel_bvh_stack_push_pop_children(source_op));
  const loom_type_t popped_type = loom_module_value_type(
      module, loom_kernel_bvh_stack_push_pop_popped(source_op));
  const int64_t push_count = loom_type_dim(children_type, 0);
  const uint32_t pop_units = loom_type_is_vector(popped_type) ? 2u : 1u;

  bool present = false;
  if (push_count == 4 && pop_units == 1) {
    // Prefer RDNA 4 push4_pop1; fall back to RDNA 3/3.5 ds_bvh_stack_rtn_b32.
    IREE_RETURN_IF_ERROR(loom_amdgpu_resolve_descriptor_ref_if_present(
        context, LOOM_AMDGPU_DESCRIPTOR_REF_DS_BVH_STACK_PUSH4_POP1_RTN_B32,
        &out_plan->descriptor, &present));
    if (!present) {
      IREE_RETURN_IF_ERROR(loom_amdgpu_resolve_descriptor_ref_if_present(
          context, LOOM_AMDGPU_DESCRIPTOR_REF_DS_BVH_STACK_RTN_B32,
          &out_plan->descriptor, &present));
    }
  } else if (push_count == 8 && pop_units == 1) {
    IREE_RETURN_IF_ERROR(loom_amdgpu_resolve_descriptor_ref_if_present(
        context, LOOM_AMDGPU_DESCRIPTOR_REF_DS_BVH_STACK_PUSH8_POP1_RTN_B32,
        &out_plan->descriptor, &present));
  } else if (push_count == 8 && pop_units == 2) {
    IREE_RETURN_IF_ERROR(loom_amdgpu_resolve_descriptor_ref_if_present(
        context, LOOM_AMDGPU_DESCRIPTOR_REF_DS_BVH_STACK_PUSH8_POP2_RTN_B64,
        &out_plan->descriptor, &present));
  }
  if (!present) {
    return iree_ok_status();
  }

  loom_type_t popped_low_type = loom_type_none();
  IREE_RETURN_IF_ERROR(
      loom_amdgpu_make_vgpr_range_type(context, pop_units, &popped_low_type));
  loom_type_t sp_low_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_amdgpu_make_vgpr_type(context, &sp_low_type));

  IREE_RETURN_IF_ERROR(loom_low_lower_plan_value_type(
      context, loom_kernel_bvh_stack_push_pop_popped(source_op),
      popped_low_type));
  IREE_RETURN_IF_ERROR(loom_low_lower_plan_value_type(
      context, loom_kernel_bvh_stack_push_pop_next_stack_ptr(source_op),
      sp_low_type));
  out_plan->pop_units = (uint8_t)pop_units;
  *out_selected = true;
  return iree_ok_status();
}

iree_status_t loom_amdgpu_lower_kernel_bvh_stack_push_pop(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_bvh_stack_plan_t* plan) {
  loom_value_id_t low_sp = LOOM_VALUE_ID_INVALID;
  loom_value_id_t low_node_off = LOOM_VALUE_ID_INVALID;
  loom_value_id_t low_children = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
      context, source_op,
      loom_low_lower_lookup_value(
          context, loom_kernel_bvh_stack_push_pop_stack_ptr(source_op)),
      &low_sp));
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32(
      context, source_op,
      loom_low_lower_lookup_value(
          context, loom_kernel_bvh_stack_push_pop_node_offset(source_op)),
      &low_node_off));
  IREE_RETURN_IF_ERROR(loom_amdgpu_materialize_low_vgpr_b32_registers(
      context, source_op,
      loom_low_lower_lookup_value(
          context, loom_kernel_bvh_stack_push_pop_children(source_op)),
      &low_children));

  loom_named_attr_t attrs[1] = {0};
  iree_host_size_t attr_count = 0;
  IREE_RETURN_IF_ERROR(loom_amdgpu_append_i64_attr(
      context, IREE_SV("offset"),
      loom_kernel_bvh_stack_push_pop_stack_limit(source_op), attrs,
      IREE_ARRAYSIZE(attrs), &attr_count));

  const loom_value_id_t operands[3] = {low_sp, low_node_off, low_children};
  const loom_type_t result_types[2] = {
      loom_low_lower_value_binding_type(
          context, loom_kernel_bvh_stack_push_pop_popped(source_op)),
      loom_low_lower_value_binding_type(
          context, loom_kernel_bvh_stack_push_pop_next_stack_ptr(source_op)),
  };
  // Leave tied_results empty here so low-borrow-lifetime / operand_ties
  // materializes a copy whenever stack_ptr remains live across the update;
  // copy coalescing removes the move when stack_ptr is dead after the op.
  loom_op_t* low_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
      context, &plan->descriptor, operands, IREE_ARRAYSIZE(operands),
      loom_make_named_attr_slice(attrs, attr_count), result_types,
      IREE_ARRAYSIZE(result_types), /*tied_results=*/NULL,
      /*tied_result_count=*/0, source_op->location, &low_op));
  IREE_RETURN_IF_ERROR(loom_low_lower_bind_value(
      context, loom_kernel_bvh_stack_push_pop_popped(source_op),
      loom_value_slice_get(loom_low_op_results(low_op), 0)));
  return loom_low_lower_bind_value(
      context, loom_kernel_bvh_stack_push_pop_next_stack_ptr(source_op),
      loom_value_slice_get(loom_low_op_results(low_op), 1));
}

iree_status_t loom_amdgpu_low_legality_verify_kernel_bvh(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled) {
  (void)provider;
  *out_handled = true;
  const loom_module_t* module = loom_target_low_legality_module(context);
  const loom_low_descriptor_set_t* descriptor_set =
      loom_target_low_legality_descriptor_set(context);

  switch (op->kind) {
    case LOOM_OP_KERNEL_BVH_INTERSECT_RAY: {
      const loom_type_t node_type = loom_module_value_type(
          module, loom_kernel_bvh_intersect_ray_node_ptr(op));
      const bool is_64bit =
          loom_type_element_type(node_type) == LOOM_SCALAR_TYPE_I64;
      const loom_amdgpu_descriptor_ref_t ref =
          is_64bit ? LOOM_AMDGPU_DESCRIPTOR_REF_IMAGE_BVH64_INTERSECT_RAY_NSA
                   : LOOM_AMDGPU_DESCRIPTOR_REF_IMAGE_BVH_INTERSECT_RAY_NSA;
      if (loom_amdgpu_descriptor_ref_descriptor(descriptor_set, ref) == NULL) {
        return loom_amdgpu_low_legality_reject(
            context, op, IREE_SV("bvh.descriptor_missing"));
      }
      return iree_ok_status();
    }
    case LOOM_OP_KERNEL_BVH8_INTERSECT_RAY:
      if (loom_amdgpu_descriptor_ref_descriptor(
              descriptor_set,
              LOOM_AMDGPU_DESCRIPTOR_REF_IMAGE_BVH8_INTERSECT_RAY) == NULL) {
        return loom_amdgpu_low_legality_reject(
            context, op, IREE_SV("bvh8.descriptor_missing"));
      }
      return iree_ok_status();
    case LOOM_OP_KERNEL_BVH_DUAL_INTERSECT_RAY:
      if (loom_amdgpu_descriptor_ref_descriptor(
              descriptor_set,
              LOOM_AMDGPU_DESCRIPTOR_REF_IMAGE_BVH_DUAL_INTERSECT_RAY) ==
          NULL) {
        return loom_amdgpu_low_legality_reject(
            context, op, IREE_SV("bvh_dual.descriptor_missing"));
      }
      return iree_ok_status();
    case LOOM_OP_KERNEL_BVH_STACK_PUSH_POP: {
      const loom_type_t children_type = loom_module_value_type(
          module, loom_kernel_bvh_stack_push_pop_children(op));
      const loom_type_t popped_type = loom_module_value_type(
          module, loom_kernel_bvh_stack_push_pop_popped(op));
      const int64_t push_count = loom_type_dim(children_type, 0);
      const uint32_t pop_units = loom_type_is_vector(popped_type) ? 2u : 1u;
      bool supported = false;
      if (push_count == 4 && pop_units == 1) {
        supported =
            loom_amdgpu_descriptor_ref_descriptor(
                descriptor_set,
                LOOM_AMDGPU_DESCRIPTOR_REF_DS_BVH_STACK_PUSH4_POP1_RTN_B32) !=
                NULL ||
            loom_amdgpu_descriptor_ref_descriptor(
                descriptor_set,
                LOOM_AMDGPU_DESCRIPTOR_REF_DS_BVH_STACK_RTN_B32) != NULL;
      } else if (push_count == 8 && pop_units == 1) {
        supported =
            loom_amdgpu_descriptor_ref_descriptor(
                descriptor_set,
                LOOM_AMDGPU_DESCRIPTOR_REF_DS_BVH_STACK_PUSH8_POP1_RTN_B32) !=
            NULL;
      } else if (push_count == 8 && pop_units == 2) {
        supported =
            loom_amdgpu_descriptor_ref_descriptor(
                descriptor_set,
                LOOM_AMDGPU_DESCRIPTOR_REF_DS_BVH_STACK_PUSH8_POP2_RTN_B64) !=
            NULL;
      }
      if (!supported) {
        return loom_amdgpu_low_legality_reject(
            context, op, IREE_SV("bvh_stack.descriptor_missing"));
      }
      return iree_ok_status();
    }
    default:
      *out_handled = false;
      return iree_ok_status();
  }
}
