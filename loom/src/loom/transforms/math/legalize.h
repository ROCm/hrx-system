// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Target-aware source-to-source math legalization.

#ifndef LOOM_TRANSFORMS_MATH_LEGALIZE_H_
#define LOOM_TRANSFORMS_MATH_LEGALIZE_H_

#include "loom/ops/combining.h"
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

// Returns the integer extremum that orders raw sign-magnitude lanes for a
// binary floating extremum, or LOOM_OP_KIND_UNKNOWN when neither operand
// fixes the ordering. The caller still handles any NaNs permitted by |op|.
loom_op_kind_t loom_math_extremum_bound_op(const loom_rewriter_t* rewriter,
                                           const loom_op_t* op,
                                           loom_type_t type,
                                           loom_combining_kind_t kind);

// Realizes exact numeric ordering with same-width integer lanes. Targets opt
// in for element types that lack an efficient floating comparison. A legal
// native extremum takes precedence over this composition.
iree_status_t loom_math_legalize_encoded_extremum(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

#define LOOM_MATH_ENCODED_EXTREMUM_RULE(op_, types_) \
  {.root_kind = LOOM_OP_##op_,                       \
   .first_operand_element_types = (types_),          \
   .legalize = loom_math_legalize_encoded_extremum}
#define LOOM_MATH_ENCODED_EXTREMA_RULES(shape_, types_)           \
  LOOM_MATH_ENCODED_EXTREMUM_RULE(shape_##_MINIMUMF, types_),     \
      LOOM_MATH_ENCODED_EXTREMUM_RULE(shape_##_MAXIMUMF, types_), \
      LOOM_MATH_ENCODED_EXTREMUM_RULE(shape_##_MINNUMF, types_),  \
      LOOM_MATH_ENCODED_EXTREMUM_RULE(shape_##_MAXNUMF, types_)

// Matches a multi-lane reduction that can rank each input once.
bool loom_math_match_extremum_reduction(
    const loom_target_legalizer_entry_t* entry,
    const loom_target_legalization_context_t* context, const loom_op_t* op);

#define LOOM_MATH_ENCODED_EXTREMA_REDUCTION_RULE(types_, match_) \
  {.root_kind = LOOM_OP_VECTOR_REDUCE,                           \
   .first_operand_element_types = (types_),                      \
   .match = (match_),                                            \
   .legalize = loom_math_legalize_encoded_extremum}

// Returns the selected source function, its cache identity and result, or
// NULL when the target realizes the source operation by another mechanism.
const loom_target_math_source_function_t* loom_math_source_function_query(
    const loom_module_t* module, const loom_op_t* op,
    const loom_target_bundle_t* bundle,
    const loom_target_math_policy_registry_t* policies,
    loom_target_math_source_binding_t* out_binding);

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

// Legalizes a definition whose execution scope is already resolved. Zero
// iterations selects the default fixed-point bound.
iree_status_t loom_math_legalize_function(
    loom_pass_t* pass, loom_module_t* module, loom_func_like_t function,
    const loom_target_facts_t* target_facts, uint32_t max_iterations,
    int64_t* out_rewritten);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_MATH_LEGALIZE_H_
