// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_MATH_LIBRARY_ELEMENTWISE_H_
#define LOOM_TRANSFORMS_MATH_LIBRARY_ELEMENTWISE_H_

#include "loom/ops/builder.h"
#include "loom/target/math_source.h"

#ifdef __cplusplus
extern "C" {
#endif

// Reserves a module-local private symbol with a name distinct from the
// author's symbols and all previously published math functions.
iree_status_t loom_math_source_new_symbol(
    loom_module_t* module, loom_target_math_source_cache_t* functions,
    loom_symbol_ref_t* out_symbol);

// Begins a homogeneous private function whose body must remain out of line.
iree_status_t loom_math_begin_private_function(
    loom_module_t* module, loom_target_math_source_cache_t* functions,
    loom_type_t type, loom_callable_effect_contract_t effects,
    uint16_t argument_count, loom_location_id_t location,
    loom_builder_t* builder, loom_symbol_ref_t* out_symbol,
    loom_region_t** out_body);

typedef iree_status_t (*loom_math_publish_source_fn_t)(
    loom_module_t* module, loom_target_math_source_cache_t* functions,
    iree_const_byte_span_t bytecode, loom_location_id_t location,
    iree_arena_allocator_t* arena, loom_symbol_ref_t* out_symbol);

// Publishes the single function in a build-time verified bytecode module.
iree_status_t loom_math_source_clone_scalar(
    loom_module_t* module, loom_target_math_source_cache_t* functions,
    iree_const_byte_span_t bytecode, loom_location_id_t location,
    iree_arena_allocator_t* arena, loom_symbol_ref_t* out_symbol);

// How a caller uses the results of a homogeneous numerical function.
typedef enum loom_math_call_result_e {
  LOOM_MATH_CALL_FIRST,
  LOOM_MATH_CALL_SECOND,
  LOOM_MATH_CALL_QUOTIENT,
} loom_math_call_result_t;

// Calls a homogeneous function on scalar or static shaped operands, sharing
// each flat adapter by definition and lane count. Combine paired results
// before restoring the source shape.
iree_status_t loom_math_apply_elementwise(
    loom_module_t* module, loom_target_math_source_cache_t* functions,
    loom_builder_t* builder, loom_target_math_source_id_t definition,
    const loom_value_id_t* source_operands, uint16_t operand_count,
    loom_type_t type, uint16_t lane_count, loom_math_call_result_t result,
    loom_location_id_t location, iree_arena_allocator_t* arena,
    loom_value_id_t* out_value);

// Binds a use of a homogeneous scalar function of one or two inputs
// and results. Vectors share a flat adapter by definition and element count.
iree_status_t loom_math_materialize_elementwise(
    loom_pass_t* pass, loom_rewriter_t* rewriter,
    loom_target_math_source_cache_t* functions, loom_op_t* op,
    const loom_target_math_source_binding_t* binding,
    iree_const_byte_span_t bytecode, loom_math_publish_source_fn_t publish);

// Binds a private function whose entire body is supplied as module bytecode.
iree_status_t loom_math_materialize_embedded(
    loom_pass_t* pass, loom_rewriter_t* rewriter,
    loom_target_math_source_cache_t* functions, loom_op_t* op,
    const loom_target_math_source_binding_t* binding,
    iree_const_byte_span_t bytecode);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_MATH_LIBRARY_ELEMENTWISE_H_
