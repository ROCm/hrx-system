// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_MATH_LIBRARY_ELEMENTWISE_H_
#define LOOM_TRANSFORMS_MATH_LIBRARY_ELEMENTWISE_H_

#include "loom/target/math_source.h"

#ifdef __cplusplus
extern "C" {
#endif

// Reserves a module-local private symbol with a name distinct from the
// author's symbols and all previously published math functions.
iree_status_t loom_math_source_new_symbol(
    loom_module_t* module, loom_target_math_source_cache_t* functions,
    loom_symbol_ref_t* out_symbol);

typedef iree_status_t (*loom_math_publish_source_fn_t)(
    loom_module_t* module, loom_target_math_source_cache_t* functions,
    iree_const_byte_span_t bytecode, loom_location_id_t location,
    iree_arena_allocator_t* arena, loom_symbol_ref_t* out_symbol);

// Publishes the single function in a build-time verified bytecode module.
iree_status_t loom_math_source_clone_scalar(
    loom_module_t* module, loom_target_math_source_cache_t* functions,
    iree_const_byte_span_t bytecode, loom_location_id_t location,
    iree_arena_allocator_t* arena, loom_symbol_ref_t* out_symbol);

// Binds a projection of a homogeneous scalar function of one or two inputs
// and results. Vectors share a flat adapter by definition and element count.
iree_status_t loom_math_materialize_elementwise(
    loom_pass_t* pass, loom_rewriter_t* rewriter,
    loom_target_math_source_cache_t* functions, loom_op_t* op,
    loom_target_math_source_id_t definition, iree_const_byte_span_t bytecode,
    uint16_t projection, loom_math_publish_source_fn_t publish);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_MATH_LIBRARY_ELEMENTWISE_H_
