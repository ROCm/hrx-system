// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AMDGPU lowering for subgroup collective source operations.

#ifndef LOOM_TARGET_ARCH_AMDGPU_LOWER_SUBGROUP_H_
#define LOOM_TARGET_ARCH_AMDGPU_LOWER_SUBGROUP_H_

#include "loom/codegen/low/lower/lower.h"
#include "loom/target/arch/amdgpu/lower/plan.h"
#include "loom/target/low_legality.h"

#ifdef __cplusplus
extern "C" {
#endif

// Selects the preferred DPP descriptor available on the active target.
loom_amdgpu_descriptor_ref_t loom_amdgpu_select_dpp_descriptor_ref(
    const loom_low_descriptor_set_t* descriptor_set);

// Selects the cheapest direct permutation for |lane_xor| within aligned
// |width|-lane groups.
bool loom_amdgpu_select_direct_xor_lane_recipe(
    const loom_low_descriptor_set_t* descriptor_set, uint32_t width,
    uint32_t lane_xor, loom_amdgpu_direct_xor_lane_recipe_t* out_recipe);

// Emits one ds_bpermute_b32 cross-lane read for a 32-bit payload register.
iree_status_t loom_amdgpu_emit_subgroup_bpermute_register(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_resolved_descriptor_t* descriptor,
    loom_value_id_t low_source_byte_offset, uint32_t static_byte_offset,
    loom_value_id_t low_source_value, loom_type_t lane_type,
    loom_value_id_t* out_low_result);

// Reads one statically named subgroup lane into an SGPR.
iree_status_t loom_amdgpu_emit_subgroup_readlane_register(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_resolved_descriptor_t* descriptor,
    loom_value_id_t source_value, uint32_t lane, loom_type_t result_type,
    loom_value_id_t* out_low_result);

// Reads one subgroup-uniform lane selected by an SGPR into an SGPR.
iree_status_t loom_amdgpu_emit_subgroup_readlane_sgpr_register(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_resolved_descriptor_t* descriptor,
    loom_value_id_t source_value, loom_value_id_t source_lane,
    loom_type_t result_type, loom_value_id_t* out_low_result);

// Reusable SGPR lane-selector state materialized once for multi-register
// direct cross-lane packets (v_permlanex16_b32).
typedef struct loom_amdgpu_direct_crosslane_state_t {
  loom_value_id_t selector_low;
  loom_value_id_t selector_high;
} loom_amdgpu_direct_crosslane_state_t;

// Requests loop-invariant SGPR selector realizations when a permlanex16
// cross-lane exchange lies inside a loop. Leaves fields NULL outside loops.
iree_status_t loom_amdgpu_request_direct_crosslane_realizations(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_crosslane_kind_t crosslane_kind, uint32_t immediate,
    loom_amdgpu_direct_crosslane_realizations_t* out_realizations);

// Materializes any selector operands shared across registers of a direct
// cross-lane exchange, reusing hoisted |realizations| when available.
iree_status_t loom_amdgpu_prepare_direct_crosslane_state(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_crosslane_kind_t crosslane_kind, uint32_t immediate,
    const loom_amdgpu_direct_crosslane_realizations_t* realizations,
    loom_amdgpu_direct_crosslane_state_t* out_state);

// Emits one direct DPP, DS swizzle, or permlanex16 cross-lane read for a
// 32-bit payload register using pre-materialized |state|.
iree_status_t loom_amdgpu_emit_direct_crosslane_register_with_state(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_resolved_descriptor_t* descriptor,
    loom_amdgpu_crosslane_kind_t crosslane_kind,
    const loom_amdgpu_direct_crosslane_state_t* state,
    loom_value_id_t low_source_value, uint32_t immediate, loom_type_t lane_type,
    loom_value_id_t* out_low_result);

// Emits one direct DPP, DS swizzle, or permlanex16 cross-lane read for a
// 32-bit payload register.
iree_status_t loom_amdgpu_emit_direct_crosslane_register(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_low_lower_resolved_descriptor_t* descriptor,
    loom_amdgpu_crosslane_kind_t crosslane_kind,
    loom_value_id_t low_source_value, uint32_t immediate, loom_type_t lane_type,
    loom_value_id_t* out_low_result);

// Emits the byte-addressed lane offset expected by ds_bpermute_b32 from a
// low VGPR lane index.
iree_status_t loom_amdgpu_emit_subgroup_lane_byte_offset(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t low_source_lane, loom_type_t lane_type,
    loom_value_id_t* out_low_source_byte_offset);

// Returns whether source shuffle addressing satisfies the native packet
// preconditions: an exact power-of-two width within the native partition and
// an offset proven to lie within that width. Payload support is independent.
bool loom_amdgpu_subgroup_shuffle_addressing_is_native(
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    const loom_op_t* op, uint32_t wavefront_size, uint32_t native_width);

// Selects a native AMDGPU cross-lane packet for a source subgroup shuffle.
iree_status_t loom_amdgpu_select_kernel_subgroup_shuffle_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_subgroup_shuffle_plan_t* out_plan, bool* out_selected);

// Requests loop-invariant selector realizations for a selected shuffle plan.
iree_status_t loom_amdgpu_finalize_kernel_subgroup_shuffle_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_subgroup_shuffle_plan_t* plan);

// Lowers a source subgroup shuffle using one DS bpermute per 32-bit payload
// register.
iree_status_t loom_amdgpu_lower_kernel_subgroup_shuffle(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_subgroup_shuffle_plan_t* plan);

// Marks the physical source values needed by a selected AMDGPU subgroup
// shuffle plan.
void loom_amdgpu_mark_subgroup_shuffle_plan_storage_demands(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_subgroup_shuffle_plan_t* plan);

// Verifies source subgroup shuffle legality for native AMDGPU lowering.
iree_status_t loom_amdgpu_low_legality_verify_kernel_subgroup_shuffle(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled);

// Selects native AMDGPU cross-lane packets for a source subgroup reduce.
iree_status_t loom_amdgpu_select_kernel_subgroup_reduce_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_subgroup_reduce_plan_t* out_plan, bool* out_selected);

// Returns whether the source subgroup-reduction shape can use the native
// AMDGPU tree. Payload, combining, participation, and descriptor support are
// independent selection dimensions.
bool loom_amdgpu_subgroup_reduce_shape_is_native(
    const loom_module_t* module, loom_func_like_t function,
    const loom_target_bundle_t* bundle, const loom_op_t* op);

// Lowers a source subgroup reduce using selected cross-lane tree steps and
// native VGPR combining packets.
iree_status_t loom_amdgpu_lower_kernel_subgroup_reduce(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_subgroup_reduce_plan_t* plan);

// Verifies source subgroup reduce legality for native AMDGPU lowering.
iree_status_t loom_amdgpu_low_legality_verify_kernel_subgroup_reduce(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled);

// Selects native AMDGPU cross-lane packets for a source subgroup scan.
iree_status_t loom_amdgpu_select_kernel_subgroup_scan_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_subgroup_scan_plan_t* out_plan, bool* out_selected);

// Returns whether the source subgroup-scan shape can use the native AMDGPU
// full-wave tree. Payload, combining, participation, and descriptor support
// are independent selection dimensions.
bool loom_amdgpu_subgroup_scan_shape_is_native(
    const loom_module_t* module, loom_func_like_t function,
    const loom_target_bundle_t* bundle, const loom_op_t* op);

// Lowers a source subgroup scan using DS bpermute prefix steps, native VGPR
// combining packets, and per-step lane-bound masks.
iree_status_t loom_amdgpu_lower_kernel_subgroup_scan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_subgroup_scan_plan_t* plan);

// Verifies source subgroup scan legality for native AMDGPU lowering.
iree_status_t loom_amdgpu_low_legality_verify_kernel_subgroup_scan(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled);

// Selects native AMDGPU EXEC-mask packets for source subgroup active.mask.
iree_status_t loom_amdgpu_select_kernel_subgroup_active_mask_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_subgroup_active_mask_plan_t* out_plan, bool* out_selected);

// Lowers a source subgroup active.mask by reading EXEC.
iree_status_t loom_amdgpu_lower_kernel_subgroup_active_mask(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_subgroup_active_mask_plan_t* plan);

// Verifies source subgroup active.mask legality for native AMDGPU lowering.
iree_status_t loom_amdgpu_low_legality_verify_kernel_subgroup_active_mask(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled);

// Selects native AMDGPU EXEC-mask packets for source subgroup vote.ballot.
iree_status_t loom_amdgpu_select_kernel_subgroup_ballot_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_subgroup_ballot_plan_t* out_plan, bool* out_selected);

// Lowers a source subgroup vote.ballot by exposing the native predicate mask.
iree_status_t loom_amdgpu_lower_kernel_subgroup_ballot(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_subgroup_ballot_plan_t* plan);

// Verifies source subgroup vote.ballot legality for native AMDGPU lowering.
iree_status_t loom_amdgpu_low_legality_verify_kernel_subgroup_ballot(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled);

// Selects native AMDGPU SALU packets for source subgroup vote.any.
iree_status_t loom_amdgpu_select_kernel_subgroup_vote_any_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_subgroup_vote_any_plan_t* out_plan, bool* out_selected);

// Lowers a source subgroup vote.any by comparing a predicate mask with zero.
iree_status_t loom_amdgpu_lower_kernel_subgroup_vote_any(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_subgroup_vote_any_plan_t* plan);

// Verifies source subgroup vote.any legality for native AMDGPU lowering.
iree_status_t loom_amdgpu_low_legality_verify_kernel_subgroup_vote_any(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled);

// Selects native AMDGPU SALU packets for source subgroup vote.all.
iree_status_t loom_amdgpu_select_kernel_subgroup_vote_all_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_subgroup_vote_all_plan_t* out_plan, bool* out_selected);

// Lowers a source subgroup vote.all by comparing predicate and EXEC masks.
iree_status_t loom_amdgpu_lower_kernel_subgroup_vote_all(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_subgroup_vote_all_plan_t* plan);

// Verifies source subgroup vote.all legality for native AMDGPU lowering.
iree_status_t loom_amdgpu_low_legality_verify_kernel_subgroup_vote_all(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled);

// Selects a native AMDGPU exchange strategy for a source subgroup broadcast.
iree_status_t loom_amdgpu_select_kernel_subgroup_broadcast_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_subgroup_broadcast_plan_t* out_plan, bool* out_selected);

// Lowers a source subgroup broadcast using the selected native exchange and
// publication strategy.
iree_status_t loom_amdgpu_lower_kernel_subgroup_broadcast(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_subgroup_broadcast_plan_t* plan);

// Marks the physical source values needed by a selected AMDGPU subgroup
// broadcast plan.
void loom_amdgpu_mark_subgroup_broadcast_plan_storage_demands(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_subgroup_broadcast_plan_t* plan);

// Verifies source subgroup broadcast legality for native AMDGPU lowering.
iree_status_t loom_amdgpu_low_legality_verify_kernel_subgroup_broadcast(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled);

// Selects a native AMDGPU first-active lane read for a source subgroup
// broadcast.first.
iree_status_t loom_amdgpu_select_kernel_subgroup_broadcast_first_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_subgroup_broadcast_first_plan_t* out_plan, bool* out_selected);

// Lowers a source subgroup broadcast.first using one V_READFIRSTLANE per
// 32-bit payload register.
iree_status_t loom_amdgpu_lower_kernel_subgroup_broadcast_first(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_subgroup_broadcast_first_plan_t* plan);

// Verifies source subgroup broadcast.first legality for native AMDGPU lowering.
iree_status_t loom_amdgpu_low_legality_verify_kernel_subgroup_broadcast_first(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled);

// Rejects source subgroup match ops that require explicit target legalization
// before AMDGPU source-to-low packet selection.
iree_status_t loom_amdgpu_low_legality_verify_kernel_subgroup_match(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMDGPU_LOWER_SUBGROUP_H_
