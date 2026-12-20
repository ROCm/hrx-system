// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_CONVERSION_TARGET_LEGALIZATION_H_
#define LOOM_TRANSFORMS_CONVERSION_TARGET_LEGALIZATION_H_

#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Narrow F16 or BF16 to FP8 when the target can better execute both
// conversions in F32 lanes. Extension is exact before the single rounding.
iree_status_t loom_conversion_narrow_vector_through_f32(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

// Returns reference decompositions shared by scalar and vector conversions.
// Compose after target providers so directly supported conversions retain their
// native lowering. Intermediate formats preserve the original rounding result.
// F16/FP8-to-I64 stages through exact F32 and I32/U32; BF16 retains a wide
// integer conversion because its defined results can exceed 32 bits.
const loom_target_legalizer_provider_t*
loom_conversion_target_legalizer_provider(void);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_CONVERSION_TARGET_LEGALIZATION_H_
