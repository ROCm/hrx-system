// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_MATH_SOURCE_H_
#define LOOM_TARGET_MATH_SOURCE_H_

#include "loom/ir/ir.h"
#include "loom/pass/types.h"
#include "loom/util/ordinal_map.h"

#ifdef __cplusplus
extern "C" {
#endif

// Numerical definitions selected by target policy. Equal lane counts can
// share an adapter only when they call the same definition.
typedef enum loom_target_math_source_id_e {
  LOOM_TARGET_MATH_SOURCE_SINCOS_F32,
  LOOM_TARGET_MATH_SOURCE_SINCOS_F64,
  LOOM_TARGET_MATH_SOURCE_COUNT,
} loom_target_math_source_id_t;

// Module-local scalar definitions and vector adapters, shared by call sites.
typedef struct loom_target_math_source_cache_t {
  // Published scalar symbol per numerical definition, or null until first use.
  loom_symbol_ref_t scalars[LOOM_TARGET_MATH_SOURCE_COUNT];
  // Maps (numerical definition, static lane count) to a flat adapter symbol.
  loom_ordinal_map_t vectors;
  // Monotonic suffix for fresh private symbols across authored collisions.
  uint32_t next_suffix;
} loom_target_math_source_cache_t;

// A linked target supplies both the private source module and its realization.
// A compiler that has no such target carries neither the bytecode nor builder.
typedef struct loom_target_math_source_function_t {
  // Build-time verified, immutable private module.
  iree_const_byte_span_t bytecode;
  // Replaces a selected source operation by its projection of the function.
  iree_status_t (*materialize)(loom_pass_t* pass, loom_rewriter_t* rewriter,
                               loom_target_math_source_cache_t* cache,
                               loom_op_t* op,
                               loom_target_math_source_id_t definition,
                               iree_const_byte_span_t bytecode,
                               uint16_t projection);
} loom_target_math_source_function_t;

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TARGET_MATH_SOURCE_H_
