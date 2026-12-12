// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Target-aware source-to-source math legalization.

#ifndef LOOM_TRANSFORMS_MATH_LEGALIZE_H_
#define LOOM_TRANSFORMS_MATH_LEGALIZE_H_

#include "loom/pass/types.h"
#include "loom/target/legalization.h"
#include "loom/target/math_policy.h"
#include "loom/target/math_source.h"

#ifdef __cplusplus
extern "C" {
#endif

// Returns the shared reference provider for exact exponent/sign operations and
// narrow arithmetic created during target legalization. It reuses the selected
// target's contracts and math policy without another function traversal.
const loom_target_legalizer_provider_t* loom_math_target_legalizer_provider(
    void);

// Returns the selected radian function, its cache identity and result, or
// NULL when the target realizes the source operation by another mechanism.
const loom_target_math_source_function_t* loom_math_source_function_query(
    const loom_module_t* module, const loom_op_t* op,
    const loom_target_bundle_t* bundle,
    const loom_target_math_policy_registry_t* policies,
    loom_target_math_source_id_t* out_definition, uint16_t* out_projection);

// Returns immutable metadata for the legalize-math pass.
const loom_pass_info_t* loom_math_legalize_pass_info(void);

// Creates legalize-math pass state from a textual option dictionary.
iree_status_t loom_math_legalize_create(loom_pass_t* pass,
                                        iree_string_view_t options);

// Rewrites semantic scalar/vector math ops to source IR supported by the
// current legalization policy. Unsupported ops are preserved unless a concrete
// recipe/policy declares that they must diagnose.
iree_status_t loom_math_legalize_run(loom_pass_t* pass, loom_module_t* module,
                                     loom_func_like_t function);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_MATH_LEGALIZE_H_
