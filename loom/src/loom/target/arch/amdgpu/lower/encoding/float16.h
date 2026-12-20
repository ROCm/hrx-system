// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AMDGPU narrow floating-point payload lowering for F16 and BF16 storage.
//
// This shard owns packet materialization and packed-register extraction for
// 16-bit floating-point lanes. FP8/BF8 decode, matrix-fragment stores, vector
// construction, and vector conversion share these physical payload helpers.

#ifndef LOOM_TARGET_ARCH_AMDGPU_LOWER_ENCODING_FLOAT16_H_
#define LOOM_TARGET_ARCH_AMDGPU_LOWER_ENCODING_FLOAT16_H_

#include <stdint.h>

#include "loom/codegen/low/lower/lower.h"
#include "loom/target/arch/amdgpu/refs/target_refs.h"

#ifdef __cplusplus
extern "C" {
#endif

// Function-local conversion packets. An absent optional packet has a null
// descriptor and uses the corresponding composed conversion.
typedef struct loom_amdgpu_float16_pack_descriptors_t {
  // Optional rounded high-half write preserving the converted low half.
  loom_low_lower_resolved_descriptor_t round_f16_high;
  // Rounds one F32 lane to the low half of a VGPR.
  loom_low_lower_resolved_descriptor_t round_f16_lane;
  // Optional nearest-even conversion of two F32 lanes to packed F16.
  loom_low_lower_resolved_descriptor_t round_f16_pair;
  // Optional nearest-even conversion of two F32 lanes to packed BF16.
  loom_low_lower_resolved_descriptor_t round_bf16_pair;
  // Truncates two exactly representable F32 lanes to packed F16.
  loom_low_lower_resolved_descriptor_t truncate_f16_pair;
  // Packs two converted F16 low halfwords.
  loom_low_lower_resolved_descriptor_t pack_f16;
  // Optional integer pack preserving raw low halfwords.
  loom_low_lower_resolved_descriptor_t pack_u16;
  // Optional full-register byte permutation with a literal selector.
  loom_low_lower_resolved_descriptor_t permute_bytes;
  // Optional three-input integer add with a source-2 literal.
  loom_low_lower_resolved_descriptor_t add3_literal;
} loom_amdgpu_float16_pack_descriptors_t;

// Returns optional F16 and BF16 pack packet helpers for the active descriptor
// set. The returned descriptors are function-local target lowering state and
// remain valid until the current loom_low_lower_function call returns.
iree_status_t loom_amdgpu_get_float16_pack_descriptors(
    loom_low_lower_context_t* context,
    const loom_amdgpu_float16_pack_descriptors_t** out_descriptors);

// Returns true when |descriptor_set| can emit one f32-to-BF16 lane conversion.
bool loom_amdgpu_bf16_descriptor_set_can_emit_f32_to_bf16_lane(
    const loom_low_descriptor_set_t* descriptor_set);

// Returns true when |descriptor_set| can emit a packed BF16 pair from two f32
// lanes through either native conversion or integer rounding and packing.
bool loom_amdgpu_bf16_descriptor_set_can_emit_f32_pair_to_packed_bf16(
    const loom_low_descriptor_set_t* descriptor_set);

// Returns true when |descriptor_set| can pack |lane_count| exactly
// representable F32 lanes as BF16 using integer bit packets.
bool loom_amdgpu_bf16_descriptor_set_can_emit_exact_f32_pack(
    const loom_low_descriptor_set_t* descriptor_set, uint32_t lane_count);

// Packs the upper half of one exactly representable F32 lane as BF16. The
// result is held in the low 16 bits of a one-unit VGPR.
iree_status_t loom_amdgpu_emit_exact_f32_to_bf16_lane(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t source_lane, loom_type_t lane_type,
    loom_value_id_t* out_lane);

// Packs the upper halves of two exactly representable F32 lanes as BF16. The
// low source becomes the low 16 bits of the result.
iree_status_t loom_amdgpu_emit_exact_f32_pair_to_packed_bf16(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t low_source_lane, loom_value_id_t high_source_lane,
    loom_type_t lane_type, loom_value_id_t* out_packed);

// Packs the upper halves of two exactly representable F32 lanes as BF16 with
// one byte-permutation packet. The low source becomes the low 16 bits.
iree_status_t loom_amdgpu_emit_exact_f32_pair_to_packed_bf16_permute(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_float16_pack_descriptors_t* descriptors,
    loom_value_id_t low_source_lane, loom_value_id_t high_source_lane,
    loom_type_t lane_type, loom_value_id_t* out_packed);

// Rounds one F32 lane to nearest-even BF16 in the low half of a VGPR.
// |source_flags| carries proven facts about the F32 input, or zero if unknown.
// NaNs retain their upper payload with the quiet bit set.
iree_status_t loom_amdgpu_emit_f32_to_bf16_lane(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_float16_pack_descriptors_t* descriptors,
    loom_value_id_t source_lane, loom_value_fact_flags_t source_flags,
    loom_type_t lane_type, loom_value_id_t* out_lane);

// Rounds two F32 lanes to a packed BF16 register. The low source becomes
// the low 16 bits. |source_flags| contains facts proven for both inputs.
iree_status_t loom_amdgpu_emit_f32_pair_to_packed_bf16(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_float16_pack_descriptors_t* descriptors,
    loom_value_id_t low_source_lane, loom_value_id_t high_source_lane,
    loom_value_fact_flags_t source_flags, loom_type_t lane_type,
    loom_value_id_t* out_packed);

// Emits round-to-nearest-even conversion from one f32 lane to one F16 lane.
// The result is held in the low 16 bits of a one-unit VGPR.
iree_status_t loom_amdgpu_emit_f32_to_f16_lane(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_float16_pack_descriptors_t* descriptors,
    loom_value_id_t source_lane, loom_type_t lane_type,
    loom_value_id_t* out_lane);

// Converts two f32 lanes to F16 with round-to-nearest-even semantics and packs
// them into one register. An invalid high source leaves a zero high half.
// Identical sources splat one converted lane.
iree_status_t loom_amdgpu_emit_f32_pair_to_packed_f16(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_float16_pack_descriptors_t* descriptors,
    loom_value_id_t low_source_lane, loom_value_id_t high_source_lane,
    loom_type_t lane_type, loom_value_id_t* out_packed);

// Converts two F32 lanes with the packed RTZ instruction. The caller proves
// that both conversions agree with round-to-nearest-even.
iree_status_t loom_amdgpu_emit_exact_f32_pair_to_packed_f16(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_float16_pack_descriptors_t* descriptors,
    loom_value_id_t low_source_lane, loom_value_id_t high_source_lane,
    loom_type_t lane_type, loom_value_id_t* out_packed);

// Emits one packed VGPR containing two low-aligned 16-bit payloads. The low
// source becomes the low 16 bits of the result. An empty descriptor selects
// shift/or packing.
iree_status_t loom_amdgpu_emit_packed_u16_lane_pair(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_resolved_descriptor_t* pack_u16_descriptor,
    loom_value_id_t low_lane, loom_value_id_t high_lane, loom_type_t lane_type,
    loom_value_id_t* out_packed);

// Extracts one packed BF16 register lane and aligns its bits as an F32 payload.
iree_status_t loom_amdgpu_extract_bf16_register_lane_as_f32_bits(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t source_register, uint32_t register_lane,
    loom_type_t result_lane_type, loom_value_id_t* out_lane);

// Extracts one lane from a packed BF16 register range and aligns its bits as an
// F32 payload.
iree_status_t loom_amdgpu_extract_bf16_range_lane_as_f32_bits(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t low_source, uint32_t source_register_count,
    uint32_t lane_index, loom_type_t source_lane_type,
    loom_type_t result_lane_type, loom_value_id_t* out_lane);

// Extracts one lane from a packed F16 register range into the low 16 bits of a
// one-unit VGPR.
iree_status_t loom_amdgpu_extract_f16_lane_as_low_bits(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t low_source, uint32_t source_register_count,
    uint32_t lane_index, loom_type_t source_lane_type,
    loom_value_id_t* out_lane);

// Widens one lane from a packed F16 register range to F32. Odd lanes use
// |high_descriptor_ref| directly when available and otherwise align the lane
// with a shift before applying the ordinary low-half conversion.
iree_status_t loom_amdgpu_widen_f16_range_lane_to_f32(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_descriptor_ref_t high_descriptor_ref,
    loom_value_id_t low_source, uint32_t source_register_count,
    uint32_t lane_index, loom_type_t source_lane_type,
    loom_type_t result_lane_type, loom_value_id_t* out_lane);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMDGPU_LOWER_ENCODING_FLOAT16_H_
