// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_MATH_SOURCE_H_
#define LOOM_TARGET_MATH_SOURCE_H_

#include "loom/ir/ir.h"
#include "loom/pass/types.h"
#include "loom/target/math_policy.h"
#include "loom/util/ordinal_map.h"

#ifdef __cplusplus
extern "C" {
#endif

// Numerical definitions selected by target policy. Equal lane counts can
// share an adapter only when they call the same definition.
typedef enum loom_target_math_source_id_e {
  LOOM_TARGET_MATH_SOURCE_SINCOS_F32,
  LOOM_TARGET_MATH_SOURCE_SINCOS_F64,
  LOOM_TARGET_MATH_SOURCE_POWER_F32,
  LOOM_TARGET_MATH_SOURCE_SQRT_F32,
  LOOM_TARGET_MATH_SOURCE_DIV_F32,
  LOOM_TARGET_MATH_SOURCE_PACKET,
  LOOM_TARGET_MATH_SOURCE_POLICY_COUNT,
  // Private callees cached alongside public recipe definitions.
  LOOM_TARGET_MATH_SOURCE_ADD_F32 = LOOM_TARGET_MATH_SOURCE_POLICY_COUNT,
  LOOM_TARGET_MATH_SOURCE_MULTIPLY_F32,
  LOOM_TARGET_MATH_SOURCE_FMA_F32,
  LOOM_TARGET_MATH_SOURCE_EXPONENTIAL_PRODUCT_F32,
  LOOM_TARGET_MATH_SOURCE_FINITE_POWER_F32,
  LOOM_TARGET_MATH_SOURCE_COUNT,
} loom_target_math_source_id_t;

// Module-local scalar definitions and vector adapters, shared by call sites.
typedef struct loom_target_math_source_cache_t {
  // Published scalar symbol per numerical definition, or null until first use.
  loom_symbol_ref_t scalars[LOOM_TARGET_MATH_SOURCE_COUNT];
  // Scalar adapters by definition and lane count in domain zero. Other
  // domains index fixed packets by operation, precision, and multiplier.
  loom_ordinal_map_t vectors;
  // Monotonic suffix for fresh private symbols across authored collisions.
  uint32_t next_suffix;
} loom_target_math_source_cache_t;

// Everything selected once in the execution scope of the authored operation.
typedef struct loom_target_math_source_binding_t {
  // Semantic operation, source type, and permissions.
  loom_target_math_query_t query;
  // Selected numerical recipe and representation.
  loom_target_math_policy_decision_t decision;
  // Library entry owning the selected definition.
  loom_target_math_source_id_t definition;
  // Result to select when the function computes several outputs.
  uint16_t projection;
  // Nonempty logical extent bound by materialization, one for a scalar.
  uint16_t lane_count;
} loom_target_math_source_binding_t;

// A linked target supplies each private numerical definition it uses.
typedef struct loom_target_math_source_function_t {
  // Build-time verified private module, empty for a generated body.
  iree_const_byte_span_t bytecode;
  // Replaces a selected source operation by its projection of the function.
  iree_status_t (*materialize)(loom_pass_t* pass, loom_rewriter_t* rewriter,
                               loom_target_math_source_cache_t* cache,
                               loom_op_t* op,
                               const loom_target_math_source_binding_t* binding,
                               iree_const_byte_span_t bytecode);
} loom_target_math_source_function_t;

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TARGET_MATH_SOURCE_H_
