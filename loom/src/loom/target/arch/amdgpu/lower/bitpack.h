// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AMDGPU lowering for packed bitfield and bitstream source operations.

#ifndef LOOM_TARGET_ARCH_AMDGPU_LOWER_BITPACK_H_
#define LOOM_TARGET_ARCH_AMDGPU_LOWER_BITPACK_H_

#include "loom/codegen/low/lower/lower.h"
#include "loom/target/arch/amdgpu/lower/byte_permute.h"
#include "loom/target/arch/amdgpu/lower/plan.h"

#ifdef __cplusplus
extern "C" {
#endif

// Selects an AMDGPU vector.bitpack plan for a dispatch-row-owned bitpack op.
iree_status_t loom_amdgpu_select_vector_bitpack_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_bitpack_plan_t* out_plan, bool* out_selected);

// Lowers a source vector.bitpack op to AMDGPU descriptor-backed low packets.
iree_status_t loom_amdgpu_lower_vector_bitpack(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_bitpack_plan_t* plan);

// Packs an already-masked low-bit payload into a 32-bit packed VGPR register.
iree_status_t loom_amdgpu_pack_bits_into_register(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t low_bits, uint32_t bit_offset, loom_type_t lane_type,
    loom_value_id_t* inout_packed);

// Masks and packs one 32-bit source lane into a 32-bit packed VGPR register.
iree_status_t loom_amdgpu_pack_lane_bits_into_register(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t source_lane, uint32_t width, uint32_t bit_offset,
    loom_type_t lane_type, loom_value_id_t* inout_packed);

// Packs 2..4 low bytes or two low halfwords in lane order. Unused bytes
// of a partial destination word are zero.
iree_status_t loom_amdgpu_pack_word_with_permute(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_byte_permute_emitter_t* emitter, const loom_value_id_t* lanes,
    uint32_t lane_bit_count, uint32_t lane_count, loom_type_t lane_type,
    loom_value_id_t* out_word);

// Packs 32-bit source lanes to groups of four i8 bytes using the selected byte
// permutation plan. A partial final register defines only its semantic bytes.
iree_status_t loom_amdgpu_pack_i8_lanes_with_permute(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_byte_permute_plan_t* plan,
    const loom_value_id_t* source_lanes, uint32_t source_lane_count,
    loom_type_t lane_type, loom_value_id_t* out_packed_registers);

typedef enum loom_amdgpu_bitfield_extract_mode_e {
  // Leaves high bits after the selected field unchanged by shifting only.
  LOOM_AMDGPU_BITFIELD_EXTRACT_MODE_RAW_SHIFTED = 0,
  // Clears high bits above the selected field.
  LOOM_AMDGPU_BITFIELD_EXTRACT_MODE_ZERO_EXTEND,
  // Sign-extends the selected field to a 32-bit value.
  LOOM_AMDGPU_BITFIELD_EXTRACT_MODE_SIGN_EXTEND,
} loom_amdgpu_bitfield_extract_mode_t;

// Extracts a bitfield from an SGPR or VGPR word into |lane_type|. SGPR results
// retain uniform values in SALU instructions. VGPR results use packet forms
// accepting scalar sources directly when available and otherwise materialize
// the source in a VGPR before extraction.
iree_status_t loom_amdgpu_extract_register_bitfield(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t low_source, uint32_t bit_offset, uint32_t bit_count,
    loom_amdgpu_bitfield_extract_mode_t mode, loom_type_t lane_type,
    loom_value_id_t* out_value);

// Selects an AMDGPU vector.bitunpack plan for a dispatch-row-owned bitunpack
// op.
iree_status_t loom_amdgpu_select_vector_bitunpack_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_bitunpack_plan_t* out_plan, bool* out_selected);

// Lowers a source vector.bitunpack op to AMDGPU descriptor-backed low packets.
iree_status_t loom_amdgpu_lower_vector_bitunpack(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_bitunpack_plan_t* plan);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMDGPU_LOWER_BITPACK_H_
