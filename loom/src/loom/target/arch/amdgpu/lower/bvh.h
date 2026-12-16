// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AMDGPU RDNA 3 / RDNA 3.5 / RDNA 4 hardware BVH ray-tracing lowering.

#ifndef LOOM_TARGET_ARCH_AMDGPU_LOWER_BVH_H_
#define LOOM_TARGET_ARCH_AMDGPU_LOWER_BVH_H_

#include <stdbool.h>

#include "loom/codegen/low/lower/lower.h"
#include "loom/target/arch/amdgpu/lower/plan.h"
#include "loom/target/low_legality.h"

#ifdef __cplusplus
extern "C" {
#endif

// Target-low legality verifier for kernel.bvh.* ops on AMDGPU.
iree_status_t loom_amdgpu_low_legality_verify_kernel_bvh(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled);

// Selects a target-low plan for kernel.bvh.intersect.ray on RDNA 3/3.5/4.
iree_status_t loom_amdgpu_select_kernel_bvh_intersect_ray_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_bvh_intersect_plan_t* out_plan, bool* out_selected);

// Lowers kernel.bvh.intersect.ray to image_bvh[64]_intersect_ray.
iree_status_t loom_amdgpu_lower_kernel_bvh_intersect_ray(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_bvh_intersect_plan_t* plan);

// Selects a target-low plan for kernel.bvh8.intersect.ray on RDNA 4.
iree_status_t loom_amdgpu_select_kernel_bvh8_intersect_ray_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_bvh_intersect_plan_t* out_plan, bool* out_selected);

// Lowers kernel.bvh8.intersect.ray to image_bvh8_intersect_ray.
iree_status_t loom_amdgpu_lower_kernel_bvh8_intersect_ray(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_bvh_intersect_plan_t* plan);

// Selects a target-low plan for kernel.bvh.dual.intersect.ray on RDNA 4.
iree_status_t loom_amdgpu_select_kernel_bvh_dual_intersect_ray_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_bvh_intersect_plan_t* out_plan, bool* out_selected);

// Lowers kernel.bvh.dual.intersect.ray to image_bvh_dual_intersect_ray.
iree_status_t loom_amdgpu_lower_kernel_bvh_dual_intersect_ray(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_bvh_intersect_plan_t* plan);

// Selects a target-low plan for kernel.bvh.stack.push.pop on RDNA 3/3.5/4.
iree_status_t loom_amdgpu_select_kernel_bvh_stack_push_pop_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_amdgpu_bvh_stack_plan_t* out_plan, bool* out_selected);

// Lowers kernel.bvh.stack.push.pop to ds_bvh_stack_*_rtn_b32/b64.
iree_status_t loom_amdgpu_lower_kernel_bvh_stack_push_pop(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_bvh_stack_plan_t* plan);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMDGPU_LOWER_BVH_H_
