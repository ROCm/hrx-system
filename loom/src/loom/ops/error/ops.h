// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// GENERATED FILE: DO NOT EDIT.
// Generator: loom.gen.ops.c_tables.
// Regenerate: python3 loom/py/loom/gen/run.py c_tables --in-place
// clang-format off

#ifndef LOOM_OPS_ERROR_OPS_H_
#define LOOM_OPS_ERROR_OPS_H_

#include "loom/ops/op_defs.h"
#include "iree/base/status.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
  LOOM_OP_ERROR_NONE = LOOM_OP_KIND(LOOM_DIALECT_ERROR, 0),
  LOOM_OP_ERROR_CONSTANT = LOOM_OP_KIND(LOOM_DIALECT_ERROR, 1),
  LOOM_OP_ERROR_CODE = LOOM_OP_KIND(LOOM_DIALECT_ERROR, 2),
  LOOM_OP_ERROR_JOIN = LOOM_OP_KIND(LOOM_DIALECT_ERROR, 3),
  LOOM_OP_ERROR_POISON = LOOM_OP_KIND(LOOM_DIALECT_ERROR, 4),
  LOOM_OP_ERROR_REQUIRE = LOOM_OP_KIND(LOOM_DIALECT_ERROR, 5),
  LOOM_OP_ERROR_COMPARE_NONE = LOOM_OP_KIND(LOOM_DIALECT_ERROR, 6),
  LOOM_OP_ERROR_COUNT_ = 7,
};

// LOOM_OP_ERROR_NONE: Produce the empty error. It has code zero and carries no diagnostic.
// %none = error.none : error
LOOM_DEFINE_ISA(loom_error_none_isa, LOOM_OP_ERROR_NONE)
LOOM_DEFINE_RESULT(loom_error_none_result, 0)
iree_status_t loom_error_none_build(
    loom_builder_t* builder,
    loom_location_id_t location,
    loom_op_t** out_op);

// LOOM_OP_ERROR_CONSTANT: Construct a nonempty error with a named code and optional static message. The literal's original source location, when available, is part of the diagnostic.
// %cause = error.constant<invalid_argument> "invalid row count" : error
LOOM_DEFINE_ISA(loom_error_constant_isa, LOOM_OP_ERROR_CONSTANT)
LOOM_DEFINE_RESULT(loom_error_constant_result, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_error_constant_code, 0, iree_status_code_t)
LOOM_DEFINE_ATTR_STRING(loom_error_constant_message, 1)
enum loom_error_constant_build_flag_bits_e {
  LOOM_ERROR_CONSTANT_BUILD_FLAG_HAS_MESSAGE = 1u << 0,
};
typedef uint32_t loom_error_constant_build_flags_t;
iree_status_t loom_error_constant_build(
    loom_builder_t* builder,
    loom_error_constant_build_flags_t build_flags,
    iree_status_code_t code,
    loom_optional loom_string_id_t message,
    loom_location_id_t location,
    loom_op_t** out_op);

// LOOM_OP_ERROR_CODE: Read the portable code of the first diagnostic, or zero for an empty error. The input remains available.
// %code = error.code %cause : error -> i32
LOOM_DEFINE_ISA(loom_error_code_isa, LOOM_OP_ERROR_CODE)
LOOM_DEFINE_OPERAND(loom_error_code_cause, 0)
LOOM_DEFINE_RESULT(loom_error_code_result, 0)
iree_status_t loom_error_code_build(
    loom_builder_t* builder,
    loom_value_id_t cause,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_error_code_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_ERROR_JOIN: Combine diagnostics in operand order, preserving both inputs and their origins. The first nonempty operand supplies the code. An empty operand is the identity.
// %joined = error.join %work, %cleanup : error
LOOM_DEFINE_ISA(loom_error_join_isa, LOOM_OP_ERROR_JOIN)
LOOM_DEFINE_OPERAND(loom_error_join_first, 0)
LOOM_DEFINE_OPERAND(loom_error_join_second, 1)
LOOM_DEFINE_RESULT(loom_error_join_result, 0)
iree_status_t loom_error_join_build(
    loom_builder_t* builder,
    loom_value_id_t first,
    loom_value_id_t second,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_error_join_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);

// LOOM_OP_ERROR_POISON: Supply the inactive fields of a full return or branch tuple after a deliberate raise. The cause must be provably nonempty. Fields can refer to sibling results in their types. They travel with that cause and cannot be observed. They contribute no normal result facts.
// %n, %window = error.poison %cause : error -> (index, view<[%n]xi32>)
LOOM_DEFINE_ISA(loom_error_poison_isa, LOOM_OP_ERROR_POISON)
LOOM_DEFINE_OPERAND(loom_error_poison_cause, 0)
LOOM_DEFINE_VARIADIC_RESULTS(loom_error_poison_results, 0)
iree_status_t loom_error_poison_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t cause,
    const loom_type_t* result_types,
    iree_host_size_t result_count,
    const loom_tied_result_t* tied_results,
    iree_host_size_t tied_result_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_error_poison_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);

// LOOM_OP_ERROR_REQUIRE: Require a nonempty error and return the same diagnostic. An empty input terminates execution even if the result is unused.
// %checked = error.require %cause : error
LOOM_DEFINE_ISA(loom_error_require_isa, LOOM_OP_ERROR_REQUIRE)
LOOM_DEFINE_OPERAND(loom_error_require_cause, 0)
LOOM_DEFINE_RESULT(loom_error_require_result, 0)
iree_status_t loom_error_require_build(
    loom_builder_t* builder,
    loom_value_id_t cause,
    loom_location_id_t location,
    loom_op_t** out_op);

// LOOM_OP_ERROR_COMPARE_NONE: Return true if the error is empty. The test leaves the diagnostic available without reading its code.
// %ok = error.compare.none %cause : error
LOOM_DEFINE_ISA(loom_error_compare_none_isa, LOOM_OP_ERROR_COMPARE_NONE)
LOOM_DEFINE_OPERAND(loom_error_compare_none_cause, 0)
LOOM_DEFINE_RESULT(loom_error_compare_none_result, 0)
iree_status_t loom_error_compare_none_build(
    loom_builder_t* builder,
    loom_value_id_t cause,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_error_compare_none_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// Returns the vtable array for the error dialect.
const loom_op_vtable_t* const* loom_error_dialect_vtables(
    iree_host_size_t* out_count);

// Returns the dense semantic metadata array for the error dialect.
const loom_op_semantics_t* loom_error_dialect_op_semantics(
    iree_host_size_t* out_count);

// Returns semantic metadata for a error op kind, or empty metadata.
loom_op_semantics_t loom_error_op_semantics(
    loom_op_kind_t kind);

#ifdef __cplusplus
}
#endif

// Additional named attribute helpers are generated with this dialect.
#include "loom/ops/error/ops.inc"

#endif  // LOOM_OPS_ERROR_OPS_H_
