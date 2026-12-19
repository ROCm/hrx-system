// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_VECTOR_FLOAT8_LEGALIZATION_H_
#define LOOM_TRANSFORMS_VECTOR_FLOAT8_LEGALIZATION_H_

#include "loom/target/legalization.h"
#include "loom/util/numeric_format.h"

#ifdef __cplusplus
extern "C" {
#endif

// Widens one packet, interpreting the bytes according to the storage format.
// The format's direct scalar type names the carrier of the input bits.
iree_status_t loom_vector_decode_float8(
    loom_builder_t* builder, loom_location_id_t location,
    const loom_numeric_format_info_t* format, loom_value_id_t input,
    loom_type_t carrier, loom_type_t result, loom_value_id_t* out_value);

// Converts dense FP8 lanes using one numeric cast. Integer operations adjust
// the exponent and special codes when the schema differs from its carrier.
iree_status_t loom_vector_legalize_float8(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_FLOAT8_LEGALIZATION_H_
