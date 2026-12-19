// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_VECTOR_GROUPED_PACKET_LEGALIZATION_H_
#define LOOM_TRANSFORMS_VECTOR_GROUPED_PACKET_LEGALIZATION_H_

#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Transposes power-of-two tiles across register boundaries on
// targets that implement zip, unzip, and fixed native-size shuffles.
iree_status_t loom_vector_legalize_packet_transpose(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

// Partitions dots, grouping bitcasts, floating casts, frexp, and interleave
// or deinterleave into packets admitted by the target contract. Each input and
// result retains its element type, grouping ratio, and lanes below the selected
// axis. Slices consume the original SSA values, including any captured memory
// reads. Dynamic shapes and operations without a complete bounded native
// partition remain with ordinary legalization.
//
// This provider performs native-target rewrites and precedes the reference
// provider so the caller's legalization policy governs any decomposition.
const loom_target_legalizer_provider_t*
loom_vector_grouped_packet_legalizer_provider(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_GROUPED_PACKET_LEGALIZATION_H_
