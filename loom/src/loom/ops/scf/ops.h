// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// GENERATED FILE: DO NOT EDIT.
// Generator: loom.gen.ops.c_tables.
// Regenerate: python3 loom/py/loom/gen/run.py c_tables --in-place
// clang-format off

#ifndef LOOM_OPS_SCF_OPS_H_
#define LOOM_OPS_SCF_OPS_H_

#include "loom/ops/op_defs.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
  LOOM_OP_SCF_FOR = LOOM_OP_KIND(LOOM_DIALECT_SCF, 0),
  LOOM_OP_SCF_IF = LOOM_OP_KIND(LOOM_DIALECT_SCF, 1),
  LOOM_OP_SCF_SWITCH = LOOM_OP_KIND(LOOM_DIALECT_SCF, 2),
  LOOM_OP_SCF_YIELD = LOOM_OP_KIND(LOOM_DIALECT_SCF, 3),
  LOOM_OP_SCF_SELECT = LOOM_OP_KIND(LOOM_DIALECT_SCF, 4),
  LOOM_OP_SCF_LOOKUP = LOOM_OP_KIND(LOOM_DIALECT_SCF, 5),
  LOOM_OP_SCF_CONDITION = LOOM_OP_KIND(LOOM_DIALECT_SCF, 6),
  LOOM_OP_SCF_WHILE = LOOM_OP_KIND(LOOM_DIALECT_SCF, 7),
  LOOM_OP_SCF_SCHEDULE_FENCE = LOOM_OP_KIND(LOOM_DIALECT_SCF, 8),
  LOOM_OP_SCF_TRY = LOOM_OP_KIND(LOOM_DIALECT_SCF, 9),
  LOOM_OP_SCF_THROW = LOOM_OP_KIND(LOOM_DIALECT_SCF, 10),
  LOOM_OP_SCF_COUNT_ = 11,
};

// Local scf.for unroll policy.
typedef enum loom_scf_for_unroll_policy_e {
  LOOM_SCF_FOR_UNROLL_POLICY_UNROLL = 1,
  LOOM_SCF_FOR_UNROLL_POLICY_COUNT_ = 2,
} loom_scf_for_unroll_policy_t;

// Local scf.for unroll body ordering.
typedef enum loom_scf_for_unroll_schedule_e {
  LOOM_SCF_FOR_UNROLL_SCHEDULE_LINEAR = 0,
  LOOM_SCF_FOR_UNROLL_SCHEDULE_INTERLEAVED = 1,
  LOOM_SCF_FOR_UNROLL_SCHEDULE_RECURRENCE = 2,
  LOOM_SCF_FOR_UNROLL_SCHEDULE_COUNT_ = 3,
} loom_scf_for_unroll_schedule_t;

// LOOM_OP_SCF_FOR: Bounded counted loop over an index or offset domain with optional loop-carried state.
//
// The positive step visits lower, lower + step, and subsequent values strictly below the exclusive upper bound. An empty domain returns the initial carried state; otherwise results are the last iteration's yielded state. The unused induction value after the final iteration need not fit the target's address carrier.
//
// The result list defines the recurring type scheme for loop-carried state. A dependent result type may refer to sibling loop results; the initial operands, body arguments, and yielded values instantiate that scheme with their corresponding SSA identities. This permits a loop to carry a view whose extent or layout changes each iteration while every use still names the extent and layout in its own scope.
//
// The optional `pipeline(%depth)` and `unroll(%factor)` policies accept independent SSA values, including template arguments and arithmetic on specialized target properties. Pipelining runs before unrolling the requested loop. Full linear unrolling of explicitly annotated mixed descendants can expose their global loads before the enclosing cut. Compile reports retain applied schedules and final resource costs; `loom-compile-report suggest` proposes evidence-backed comparisons. The [per-instance schedule search](../../../../workflows/search-loop-schedules.md) shows checked candidates, resource cliffs, and controlled measurements.
// scf.for %iv = [%c0 to %n step %c1] {
//   scf.yield
// }
LOOM_DEFINE_ISA(loom_scf_for_isa, LOOM_OP_SCF_FOR)
LOOM_DEFINE_SEGMENTED_OPERAND(loom_scf_for_lower_bound, 0)
LOOM_DEFINE_SEGMENTED_OPERAND(loom_scf_for_upper_bound, 1)
LOOM_DEFINE_SEGMENTED_OPERAND(loom_scf_for_step, 2)
LOOM_DEFINE_SEGMENTED_OPERANDS(loom_scf_for_iter_args, 3)
LOOM_DEFINE_SEGMENTED_OPTIONAL_OPERAND(loom_scf_for_pipeline_depth, 4)
LOOM_DEFINE_SEGMENTED_OPTIONAL_OPERAND(loom_scf_for_unroll_factor, 5)
LOOM_DEFINE_VARIADIC_RESULTS(loom_scf_for_results, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_scf_for_unroll_policy, 0, loom_scf_for_unroll_policy_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_scf_for_unroll_schedule, 1, loom_scf_for_unroll_schedule_t)
LOOM_DEFINE_REGION(loom_scf_for_body, 0)
enum loom_scf_for_build_flag_bits_e {
  LOOM_SCF_FOR_BUILD_FLAG_HAS_PIPELINE_DEPTH = 1u << 0,
  LOOM_SCF_FOR_BUILD_FLAG_HAS_UNROLL_FACTOR = 1u << 1,
  LOOM_SCF_FOR_BUILD_FLAG_HAS_UNROLL_POLICY = 1u << 2,
  LOOM_SCF_FOR_BUILD_FLAG_HAS_UNROLL_SCHEDULE = 1u << 3,
};
typedef uint32_t loom_scf_for_build_flags_t;
// result_types has iter_args_count entries, or is NULL to preserve
// the initial operand types. Explicit types define the recurring tuple;
// reserve result IDs first when types refer to sibling results. Region
// entry types instantiate that tuple with their own argument identities.
iree_status_t loom_scf_for_build(
    loom_builder_t* builder,
    loom_scf_for_build_flags_t build_flags,
    loom_may_consume loom_value_id_t lower_bound,
    loom_may_consume loom_value_id_t upper_bound,
    loom_may_consume loom_value_id_t step,
    loom_may_consume const loom_value_id_t* iter_args,
    iree_host_size_t iter_args_count,
    const loom_type_t* result_types,
    const loom_tied_result_t* tied_results,
    iree_host_size_t tied_result_count,
    loom_optional loom_may_consume loom_value_id_t pipeline_depth,
    loom_optional loom_may_consume loom_value_id_t unroll_factor,
    loom_optional uint8_t unroll_policy,
    loom_optional uint8_t unroll_schedule,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_scf_for_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);
iree_status_t loom_scf_for_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_SCF_IF: Conditional execution with optional else region for resultless conditionals.
// scf.if %cond {
//   scf.yield
// }
LOOM_DEFINE_ISA(loom_scf_if_isa, LOOM_OP_SCF_IF)
LOOM_DEFINE_OPERAND(loom_scf_if_condition, 0)
LOOM_DEFINE_VARIADIC_RESULTS(loom_scf_if_results, 0)
LOOM_DEFINE_REGION(loom_scf_if_then_region, 0)
LOOM_DEFINE_OPTIONAL_REGION(loom_scf_if_else_region, 1)
enum loom_scf_if_build_flag_bits_e {
  LOOM_SCF_IF_BUILD_FLAG_HAS_ELSE_REGION = 1u << 0,
};
typedef uint32_t loom_scf_if_build_flags_t;
iree_status_t loom_scf_if_build(
    loom_builder_t* builder,
    loom_scf_if_build_flags_t build_flags,
    loom_may_consume loom_value_id_t condition,
    const loom_type_t* result_types,
    iree_host_size_t result_count,
    const loom_tied_result_t* tied_results,
    iree_host_size_t tied_result_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_scf_if_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);
iree_status_t loom_scf_if_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_SCF_SWITCH: Multi-way branch over an index selector. Case keys are sorted unique i64 literals. The default region is mandatory and is selected when the selector does not equal any explicit case key. Every region must terminate with scf.yield matching the switch result tuple.
// scf.switch %selector {
//   case 0 {
//     scf.yield
//   }
//   default {
//     scf.yield
//   }
// }
LOOM_DEFINE_ISA(loom_scf_switch_isa, LOOM_OP_SCF_SWITCH)
LOOM_DEFINE_OPERAND(loom_scf_switch_selector, 0)
LOOM_DEFINE_VARIADIC_RESULTS(loom_scf_switch_results, 0)
LOOM_DEFINE_ATTR_I64_ARRAY(loom_scf_switch_case_keys, 0)
LOOM_DEFINE_REGION(loom_scf_switch_default_region, 0)
LOOM_DEFINE_VARIADIC_REGIONS(loom_scf_switch_case_regions, 1)
iree_status_t loom_scf_switch_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t selector,
    const loom_type_t* result_types,
    iree_host_size_t result_count,
    const loom_tied_result_t* tied_results,
    iree_host_size_t tied_result_count,
    const int64_t* case_keys,
    iree_host_size_t case_keys_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_scf_switch_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);
iree_status_t loom_scf_switch_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_SCF_YIELD: Region terminator forwarding values to the parent scf op.
// scf.yield
LOOM_DEFINE_ISA(loom_scf_yield_isa, LOOM_OP_SCF_YIELD)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_scf_yield_values, 0)
iree_status_t loom_scf_yield_build(
    loom_builder_t* builder,
    const loom_value_id_t* values,
    iree_host_size_t values_count,
    loom_location_id_t location,
    loom_op_t** out_op);

// LOOM_OP_SCF_SELECT: Select between two same-typed SSA values using a scalar i1 condition. This is whole-value selection: if the selected values are vectors or tiles, the entire aggregate is chosen as one value. Lanewise vector masking remains vector.select.
// %r = scf.select %cond, %a, %b : f32
LOOM_DEFINE_ISA(loom_scf_select_isa, LOOM_OP_SCF_SELECT)
LOOM_DEFINE_OPERAND(loom_scf_select_condition, 0)
LOOM_DEFINE_OPERAND(loom_scf_select_true_value, 1)
LOOM_DEFINE_OPERAND(loom_scf_select_false_value, 2)
LOOM_DEFINE_RESULT(loom_scf_select_result, 0)
iree_status_t loom_scf_select_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t condition,
    loom_may_consume loom_value_id_t true_value,
    loom_may_consume loom_value_id_t false_value,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_scf_select_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);
loom_trait_flags_t loom_scf_select_effective_traits(
    const loom_module_t* module, const loom_op_t* op);
iree_status_t loom_scf_select_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_SCF_LOOKUP: Total table lookup over already-computed SSA values. The selector is an index value. The table gives sorted unique explicit case rows. default(...) gives the total fallback row. The result count is the row width, and every payload value in a column must match that column's result type.
// %ordinal, %wgx = scf.lookup %variant {
//   0 = (%gemm0, %x0),
//   1 = (%gemm1, %x1)
// } default(%fallback, %xf) : index, index
LOOM_DEFINE_ISA(loom_scf_lookup_isa, LOOM_OP_SCF_LOOKUP)
LOOM_DEFINE_OPERAND(loom_scf_lookup_selector, 0)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_scf_lookup_values, 1)
LOOM_DEFINE_VARIADIC_RESULTS(loom_scf_lookup_results, 0)
LOOM_DEFINE_ATTR_I64_ARRAY(loom_scf_lookup_case_keys, 0)
iree_status_t loom_scf_lookup_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t selector,
    const int64_t* case_keys,
    iree_host_size_t case_keys_count,
    loom_may_consume const loom_value_id_t* values,
    iree_host_size_t values_count,
    const loom_type_t* result_types,
    iree_host_size_t result_count,
    const loom_tied_result_t* tied_results,
    iree_host_size_t tied_result_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_scf_lookup_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);
iree_status_t loom_scf_lookup_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_scf_lookup_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_SCF_CONDITION: Terminates the before region of scf.while with a scalar i1 continuation condition and the values forwarded to the after region.
// scf.condition %keep_going : i1
LOOM_DEFINE_ISA(loom_scf_condition_isa, LOOM_OP_SCF_CONDITION)
LOOM_DEFINE_OPERAND(loom_scf_condition_condition, 0)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_scf_condition_forwarded, 1)
iree_status_t loom_scf_condition_build(
    loom_builder_t* builder,
    loom_value_id_t condition,
    const loom_value_id_t* forwarded,
    iree_host_size_t forwarded_count,
    loom_location_id_t location,
    loom_op_t** out_op);

// LOOM_OP_SCF_WHILE: Condition-controlled loop with explicit before and after regions. The before region terminates with scf.condition, and the after region terminates with scf.yield. The before region runs once before the first body iteration and again after each iteration, including the final false condition. Values forwarded by that false condition become the loop results.
//
// The header and condition payloads are independent tuples. Initial operands enter the before-region block arguments, and scf.yield supplies their next values. scf.condition may forward a different number or type of values: those values enter the after-region block arguments on the true edge and define the loop results on the false edge. This lets the condition expose a loaded payload, decoded tag, or other per-iteration value without carrying it around the backedge. Either tuple may be empty.
//
// When the initial value, invariant bound, and positive increment are known exactly, Loom can infer separate counter ranges for the condition region, body, and exit. The proof requires that the terminal increment cannot wrap the target's index or offset carrier. This allows bounded view accesses without repeating the counter range in an assumption. Compile reports use the same proof: a loop with N body iterations has N + 1 condition-region executions, even when N is zero. Unsupported recurrences keep unknown bounds and counts.
// scf.while {
//   scf.condition %cond : i1
// } do {
//   scf.yield
// }
LOOM_DEFINE_ISA(loom_scf_while_isa, LOOM_OP_SCF_WHILE)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_scf_while_iter_args, 0)
LOOM_DEFINE_VARIADIC_RESULTS(loom_scf_while_results, 0)
LOOM_DEFINE_REGION(loom_scf_while_before, 0)
LOOM_DEFINE_REGION(loom_scf_while_after, 1)
iree_status_t loom_scf_while_build(
    loom_builder_t* builder,
    loom_may_consume const loom_value_id_t* iter_args,
    iree_host_size_t iter_args_count,
    const loom_type_t* iter_args_types,
    const loom_type_t* result_types,
    iree_host_size_t result_count,
    const loom_tied_result_t* tied_results,
    iree_host_size_t tied_result_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_scf_while_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);

// LOOM_OP_SCF_SCHEDULE_FENCE: Compiler hint separating independently reorderable source ranges. The fence has no runtime effect and emits no target instruction.
// scf.schedule.fence
LOOM_DEFINE_ISA(loom_scf_schedule_fence_isa, LOOM_OP_SCF_SCHEDULE_FENCE)
iree_status_t loom_scf_schedule_fence_build(
    loom_builder_t* builder,
    loom_location_id_t location,
    loom_op_t** out_op);

// LOOM_OP_SCF_TRY: Run the body with a catch, a finally, or both. A deliberate raise from the body enters the catch with one nonempty error. Normal completion of either arm yields the result tuple. Finally runs once before those results, an early return, or an escaping raise take effect. A raise in finally joins a pending raise in that order. A terminal failure bypasses all guest handlers and cleanup.
// %problem = scf.try -> (error) {
//   func.call @prepare(%request) : (i64)
//   %ok = error.none : error
//   scf.yield %ok : error
// } catch(%cause: error) {
//   scf.yield %cause : error
// } finally {
//   func.call @end_prepare(%request) : (i64)
// }
LOOM_DEFINE_ISA(loom_scf_try_isa, LOOM_OP_SCF_TRY)
LOOM_DEFINE_VARIADIC_RESULTS(loom_scf_try_results, 0)
LOOM_DEFINE_REGION(loom_scf_try_body, 0)
LOOM_DEFINE_OPTIONAL_REGION(loom_scf_try_handler, 1)
LOOM_DEFINE_OPTIONAL_REGION(loom_scf_try_cleanup, 2)
enum loom_scf_try_build_flag_bits_e {
  LOOM_SCF_TRY_BUILD_FLAG_HAS_HANDLER = 1u << 0,
  LOOM_SCF_TRY_BUILD_FLAG_HAS_CLEANUP = 1u << 1,
};
typedef uint32_t loom_scf_try_build_flags_t;
iree_status_t loom_scf_try_build(
    loom_builder_t* builder,
    loom_scf_try_build_flags_t build_flags,
    const loom_type_t* result_types,
    iree_host_size_t result_count,
    const loom_tied_result_t* tied_results,
    iree_host_size_t tied_result_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_scf_try_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_SCF_THROW: Raise the supplied nonempty error. Rethrow by naming the caught value. This exit yields no normal values.
// scf.throw %cause : error
LOOM_DEFINE_ISA(loom_scf_throw_isa, LOOM_OP_SCF_THROW)
LOOM_DEFINE_OPERAND(loom_scf_throw_cause, 0)
iree_status_t loom_scf_throw_build(
    loom_builder_t* builder,
    loom_value_id_t cause,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_scf_throw_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// Returns the vtable array for the scf dialect.
const loom_op_vtable_t* const* loom_scf_dialect_vtables(
    iree_host_size_t* out_count);

// Returns the dense semantic metadata array for the scf dialect.
const loom_op_semantics_t* loom_scf_dialect_op_semantics(
    iree_host_size_t* out_count);

// Returns semantic metadata for a scf op kind, or empty metadata.
loom_op_semantics_t loom_scf_op_semantics(
    loom_op_kind_t kind);

#ifdef __cplusplus
}
#endif

// Additional named attribute helpers are generated with this dialect.
#include "loom/ops/scf/ops.inc"

#endif  // LOOM_OPS_SCF_OPS_H_
