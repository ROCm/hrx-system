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

// Module-local realizations of one source function, shared by all sites that
// select it. An unused function owns no symbols or arena storage.
typedef struct loom_target_math_source_cache_t {
  // Published scalar definition, or null until the first use.
  loom_symbol_ref_t scalar;
  // Maps the static lane count to its flat adapter's symbol ID.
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
                               loom_op_t* op, iree_const_byte_span_t bytecode,
                               uint16_t projection);
} loom_target_math_source_function_t;

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TARGET_MATH_SOURCE_H_
