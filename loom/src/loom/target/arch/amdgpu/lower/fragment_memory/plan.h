// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AMDGPU planning and legality for vector fragment memory operations.

#ifndef LOOM_TARGET_ARCH_AMDGPU_LOWER_FRAGMENT_MEMORY_PLAN_H_
#define LOOM_TARGET_ARCH_AMDGPU_LOWER_FRAGMENT_MEMORY_PLAN_H_

#include "loom/codegen/low/descriptors.h"
#include "loom/codegen/low/representation_plan.h"
#include "loom/target/arch/amdgpu/lower/matrix_fragment_state.h"
#include "loom/target/low_legality.h"

#ifdef __cplusplus
extern "C" {
#endif

// Returns whether the active target can realize the complete clipped-fragment
// publication sequence. Source legalization and Low planning share this
// capability gate so an unavailable sequence takes the reference lowering.
bool loom_amdgpu_fragment_store_clip_descriptors_available(
    const loom_low_descriptor_set_t* descriptor_set);

// Publishes the actual canonical coordinates of an accumulator load or costed
// exact publication choices for a RESULT store. Packed numeric carriers retain
// their logical coordinates independently of native register storage.
iree_status_t loom_amdgpu_query_accumulator_fragment_memory_coordinates(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_representation_candidate_t* out_candidates,
    iree_host_size_t* out_candidate_count);

// Selects an AMDGPU matrix-fragment load plan.
iree_status_t loom_amdgpu_select_vector_fragment_load_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_fragment_memory_plan_t* out_plan, bool* out_selected);

// Selects an AMDGPU matrix-fragment store plan.
iree_status_t loom_amdgpu_select_vector_fragment_store_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_fragment_memory_plan_t* out_plan, bool* out_selected);

// Selects the same AMDGPU fragment-memory plan for a semantic sanitizer race
// observation as for its corresponding fragment load or store.
iree_status_t loom_amdgpu_select_sanitizer_race_fragment_memory_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_fragment_memory_plan_t* out_plan, bool* out_selected);

// Verifies fragment-memory legality for AMDGPU target-low selection.
iree_status_t loom_amdgpu_low_legality_verify_fragment_memory(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMDGPU_LOWER_FRAGMENT_MEMORY_PLAN_H_
