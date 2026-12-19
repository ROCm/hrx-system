// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Generic vector reference legalizers.

#ifndef LOOM_TRANSFORMS_VECTOR_TARGET_LEGALIZATION_H_
#define LOOM_TRANSFORMS_VECTOR_TARGET_LEGALIZATION_H_

#include "loom/ops/vector/ops.h"
#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Scalarizes a vector lane program during final legalization. Static vectors
// up to |max_unrolled_lanes| expand inline. Wider vectors reuse one loop body.
iree_status_t loom_vector_legalize_bounded_lanes(
    uint32_t max_unrolled_lanes, loom_target_legalization_context_t* context,
    loom_op_t* op, loom_target_legalizer_result_t* out_result);

// Expands one vector.constanti or vector.constantf into its exact scalar lanes
// and vector.from_elements base without consuming any vector.insert users.
// Target providers use this when retaining the literal base separately from
// sparse patches enables a target-native construction strategy.
iree_status_t loom_vector_legalize_literal_base_elements(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

// Rewrites a static vector.from_elements as a rank-one splat/insert chain. The
// most frequent identical SSA lane seeds the splat, minimizing the number of
// inserts. Multidimensional results are restored with a shape-only
// vector.bitcast, so callers must know that the selected target accepts vector
// shape aliases.
iree_status_t loom_vector_from_elements_linearize_rewrite_op(
    loom_rewriter_t* rewriter, loom_op_t* op, bool* out_rewritten);

// Rewrites a verified static vector.concat with more than two inputs into a
// balanced tree of binary concats. Dynamic and all-empty input partitions are
// left unchanged for their owning target representation.
iree_status_t loom_vector_variadic_concat_to_binary_rewrite_op(
    loom_rewriter_t* rewriter, loom_op_t* op, bool* out_rewritten);

// Rewrites a static vector.transpose as a row-major rank-one vector.shuffle,
// surrounded by shape-only vector.bitcast operations when needed. Static
// transposes with an identity lane permutation become a shape-only bitcast.
iree_status_t loom_vector_transpose_to_shuffle_rewrite_op(
    loom_rewriter_t* rewriter, loom_op_t* op, bool* out_rewritten);

// Rewrites one vector floating extremum or clamp into exact comparisons,
// same-width integer bit operations, and selects. The replacement preserves
// source payloads and performs no floating-point narrowing. Returns false for
// operations outside the supported extremum family.
iree_status_t loom_vector_float_extrema_rewrite_op(loom_rewriter_t* rewriter,
                                                   loom_op_t* op,
                                                   bool* out_rewritten);

// Applies the exact shared floating vector extremum or clamp recipe when source
// vector carriers remain legal. Target providers use this callback to opt
// rejected native forms into portable decomposition.
iree_status_t loom_vector_legalize_float_extrema(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

// Eagerly expands the registered operation into its descriptor's scalar
// program, capturing operands at the operation. The legalization fixed point
// can eliminate the transient vector even if it has no native carrier.
iree_status_t loom_vector_legalize_unrolled_lanes(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

// A sole store can consume a single lane without repacking it. Leave lanes
// used to assemble a wider vector under the target's packet policy.
bool loom_vector_match_stored_lane(
    const loom_target_legalizer_entry_t* entry,
    const loom_target_legalization_context_t* context, const loom_op_t* op);

// Prefer eager scalar expansion over a native packet for matched operations.
#define LOOM_VECTOR_UNROLL_LANES_RULE(kind_, types_, match_)   \
  {                                                            \
      .flags = LOOM_TARGET_LEGALIZER_ENTRY_FLAG_REWRITE_LEGAL, \
      .root_kind = LOOM_OP_VECTOR_##kind_,                     \
      .first_operand_element_types = (types_),                 \
      .match = (match_),                                       \
      .legalize = loom_vector_legalize_unrolled_lanes,         \
  }

// Widens a sub-halfword shift or modular product to i16 in packets that
// fit both carriers. Targets with packed halfword multiplication can opt
// narrow products in alongside the generic shift rules.
iree_status_t loom_vector_legalize_widened_binary(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

// Returns the generic vector legalizer provider. Pipelines should compose this
// after target-specific providers so native target rewrites win before scalar
// reference decomposition.
const loom_target_legalizer_provider_t* loom_vector_target_legalizer_provider(
    void);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_TARGET_LEGALIZATION_H_
