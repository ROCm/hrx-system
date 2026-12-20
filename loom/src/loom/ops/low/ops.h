// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// GENERATED FILE: DO NOT EDIT.
// Generator: loom.gen.ops.c_tables.
// Regenerate: python3 loom/py/loom/gen/run.py c_tables --in-place
// clang-format off

#ifndef LOOM_OPS_LOW_OPS_H_
#define LOOM_OPS_LOW_OPS_H_

#include "loom/ops/op_defs.h"
#include "loom/ir/ir.h"
#include "loom/ops/signature_flags.h"
#include "loom/target/types.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
  LOOM_OP_LOW_FUNC_DEF = LOOM_OP_KIND(LOOM_DIALECT_LOW, 0),
  LOOM_OP_LOW_KERNEL_DEF = LOOM_OP_KIND(LOOM_DIALECT_LOW, 1),
  LOOM_OP_LOW_FUNC_DECL = LOOM_OP_KIND(LOOM_DIALECT_LOW, 2),
  LOOM_OP_LOW_RETURN = LOOM_OP_KIND(LOOM_DIALECT_LOW, 3),
  LOOM_OP_LOW_FUNC_CALL = LOOM_OP_KIND(LOOM_DIALECT_LOW, 4),
  LOOM_OP_LOW_OP = LOOM_OP_KIND(LOOM_DIALECT_LOW, 5),
  LOOM_OP_LOW_CONST = LOOM_OP_KIND(LOOM_DIALECT_LOW, 6),
  LOOM_OP_LOW_COPY = LOOM_OP_KIND(LOOM_DIALECT_LOW, 7),
  LOOM_OP_LOW_MOVE = LOOM_OP_KIND(LOOM_DIALECT_LOW, 8),
  LOOM_OP_LOW_SLICE = LOOM_OP_KIND(LOOM_DIALECT_LOW, 9),
  LOOM_OP_LOW_CONCAT = LOOM_OP_KIND(LOOM_DIALECT_LOW, 10),
  LOOM_OP_LOW_INVOKE = LOOM_OP_KIND(LOOM_DIALECT_LOW, 11),
  LOOM_OP_LOW_STORAGE_RESERVE = LOOM_OP_KIND(LOOM_DIALECT_LOW, 12),
  LOOM_OP_LOW_STORAGE_VIEW = LOOM_OP_KIND(LOOM_DIALECT_LOW, 13),
  LOOM_OP_LOW_SPILL = LOOM_OP_KIND(LOOM_DIALECT_LOW, 14),
  LOOM_OP_LOW_RELOAD = LOOM_OP_KIND(LOOM_DIALECT_LOW, 15),
  LOOM_OP_LOW_STORAGE_ADDRESS = LOOM_OP_KIND(LOOM_DIALECT_LOW, 16),
  LOOM_OP_LOW_BR = LOOM_OP_KIND(LOOM_DIALECT_LOW, 17),
  LOOM_OP_LOW_COND_BR = LOOM_OP_KIND(LOOM_DIALECT_LOW, 18),
  LOOM_OP_LOW_RESOURCE = LOOM_OP_KIND(LOOM_DIALECT_LOW, 19),
  LOOM_OP_LOW_LIVE_IN = LOOM_OP_KIND(LOOM_DIALECT_LOW, 20),
  LOOM_OP_LOW_SCF_YIELD = LOOM_OP_KIND(LOOM_DIALECT_LOW, 21),
  LOOM_OP_LOW_SCF_CONDITION = LOOM_OP_KIND(LOOM_DIALECT_LOW, 22),
  LOOM_OP_LOW_SCF_IF = LOOM_OP_KIND(LOOM_DIALECT_LOW, 23),
  LOOM_OP_LOW_SCF_FOR = LOOM_OP_KIND(LOOM_DIALECT_LOW, 24),
  LOOM_OP_LOW_SCF_WHILE = LOOM_OP_KIND(LOOM_DIALECT_LOW, 25),
  LOOM_OP_LOW_SCHEDULE_FENCE = LOOM_OP_KIND(LOOM_DIALECT_LOW, 26),
  LOOM_OP_LOW_ASSUME = LOOM_OP_KIND(LOOM_DIALECT_LOW, 27),
  LOOM_OP_LOW_SCHEDULE_BEGIN = LOOM_OP_KIND(LOOM_DIALECT_LOW, 28),
  LOOM_OP_LOW_SCHEDULE_PHASE = LOOM_OP_KIND(LOOM_DIALECT_LOW, 29),
  LOOM_OP_LOW_SCHEDULE_END = LOOM_OP_KIND(LOOM_DIALECT_LOW, 30),
  LOOM_OP_LOW_OP_COND_BR = LOOM_OP_KIND(LOOM_DIALECT_LOW, 31),
  LOOM_OP_LOW_FUNC_EXIT = LOOM_OP_KIND(LOOM_DIALECT_LOW, 32),
  LOOM_OP_LOW_UNREACHABLE = LOOM_OP_KIND(LOOM_DIALECT_LOW, 33),
  LOOM_OP_LOW_BR_IDENTITY = LOOM_OP_KIND(LOOM_DIALECT_LOW, 34),
  LOOM_OP_LOW_SPILL_MOVE = LOOM_OP_KIND(LOOM_DIALECT_LOW, 35),
  LOOM_OP_LOW_RELOAD_MOVE = LOOM_OP_KIND(LOOM_DIALECT_LOW, 36),
  LOOM_OP_LOW_RELEASE = LOOM_OP_KIND(LOOM_DIALECT_LOW, 37),
  LOOM_OP_LOW_BORROW = LOOM_OP_KIND(LOOM_DIALECT_LOW, 38),
  LOOM_OP_LOW_COUNT_ = 39,
};

// Symbol visibility. Absent (0) means private (module-internal).
typedef enum loom_low_visibility_e {
  LOOM_LOW_VISIBILITY_PUBLIC = 1,
  LOOM_LOW_VISIBILITY_COUNT_ = 2,
} loom_low_visibility_t;

// Function calling convention. Absent (0) means host.
typedef enum loom_low_cc_e {
  LOOM_LOW_CC_HOST = 1,
  LOOM_LOW_CC_DEVICE = 2,
  LOOM_LOW_CC_INITIALIZER = 3,
  LOOM_LOW_CC_DEINITIALIZER = 4,
  LOOM_LOW_CC_COUNT_ = 5,
} loom_low_cc_t;

// Execution temperature hint. Absent (0) means unspecified.
typedef enum loom_low_temperature_e {
  LOOM_LOW_TEMPERATURE_HOT = 1,
  LOOM_LOW_TEMPERATURE_COLD = 2,
  LOOM_LOW_TEMPERATURE_COUNT_ = 3,
} loom_low_temperature_t;

// Register allocation exactness mode for a low function. Absent means virtual.
typedef enum loom_low_allocation_e {
  LOOM_LOW_ALLOCATION_VIRTUAL = 1,
  LOOM_LOW_ALLOCATION_ASSIGNED = 2,
  LOOM_LOW_ALLOCATION_FIXED = 3,
  LOOM_LOW_ALLOCATION_COUNT_ = 4,
} loom_low_allocation_t;

// Instruction scheduling exactness mode for a low function. Absent means free.
typedef enum loom_low_schedule_e {
  LOOM_LOW_SCHEDULE_FREE = 1,
  LOOM_LOW_SCHEDULE_CONSTRAINED = 2,
  LOOM_LOW_SCHEDULE_LOCKED = 3,
  LOOM_LOW_SCHEDULE_PHASED = 4,
  LOOM_LOW_SCHEDULE_COUNT_ = 5,
} loom_low_schedule_t;

// Private symbol retention policy. Absent (0) permits ordinary DCE.
typedef enum loom_low_retain_e {
  LOOM_LOW_RETAIN_RETAIN = 1,
  LOOM_LOW_RETAIN_COUNT_ = 2,
} loom_low_retain_t;

// External code source kind for an imported low function declaration.
typedef enum loom_low_func_decl_import_kind_e {
  LOOM_LOW_FUNC_DECL_IMPORT_KIND_NATIVE = 2,
  LOOM_LOW_FUNC_DECL_IMPORT_KIND_ROCASM = 3,
  LOOM_LOW_FUNC_DECL_IMPORT_KIND_OBJECT = 4,
  LOOM_LOW_FUNC_DECL_IMPORT_KIND_COUNT_ = 5,
} loom_low_func_decl_import_kind_t;

// Target-provided ABI resource imported into a low function body.
typedef enum loom_low_resource_import_kind_e {
  LOOM_LOW_RESOURCE_IMPORT_KIND_NATIVE_POINTER = 1,
  LOOM_LOW_RESOURCE_IMPORT_KIND_HAL_BINDING = 4,
  LOOM_LOW_RESOURCE_IMPORT_KIND_COMMAND_INPUT = 5,
  LOOM_LOW_RESOURCE_IMPORT_KIND_COUNT_ = 6,
} loom_low_resource_import_kind_t;

// Integer interpretation of low.scf.for bounds, step, and induction values, independent of the register class.
typedef enum loom_low_scf_for_signedness_e {
  LOOM_LOW_SCF_FOR_SIGNEDNESS_SIGNED = 1,
  LOOM_LOW_SCF_FOR_SIGNEDNESS_UNSIGNED = 2,
  LOOM_LOW_SCF_FOR_SIGNEDNESS_COUNT_ = 3,
} loom_low_scf_for_signedness_t;

// Local low.scf.for unroll policy.
typedef enum loom_low_scf_for_unroll_policy_e {
  LOOM_LOW_SCF_FOR_UNROLL_POLICY_UNROLL = 1,
  LOOM_LOW_SCF_FOR_UNROLL_POLICY_COUNT_ = 2,
} loom_low_scf_for_unroll_policy_t;

// LOOM_OP_LOW_FUNC_DEF: Target-bound low function definition with register-typed signature values. Without exactness modifiers, registers are virtual and the instruction schedule is free. allocation(...) and schedule(...) are independent contracts: fixed preserves physical register assignment, while locked preserves authored instruction order. schedule(phased) gives each invocation an independent scope whose first phase starts at entry. low.schedule.phase orders successive phases without introducing a new SSA scope or runtime synchronization.
// low.func.def target<amdgpu.gfx11.generic.core>(@gfx11_generic) @add(%lhs: reg<amdgpu.vgpr x1>, %rhs: reg<amdgpu.vgpr x1>) -> (reg<amdgpu.vgpr x1>) {
//   %sum = low.op<amdgpu.v_add_u32>(%lhs, %rhs) : (reg<amdgpu.vgpr x1>, reg<amdgpu.vgpr x1>) -> reg<amdgpu.vgpr x1>
//   low.return %sum : reg<amdgpu.vgpr x1>
// }
LOOM_DEFINE_ISA(loom_low_func_def_isa, LOOM_OP_LOW_FUNC_DEF)
LOOM_DEFINE_VARIADIC_RESULTS(loom_low_func_def_results, 0)
LOOM_DEFINE_ATTR_SYMBOL(loom_low_func_def_callee, 0)
LOOM_DEFINE_ATTR_SYMBOL(loom_low_func_def_target, 1)
LOOM_DEFINE_ATTR_STRING(loom_low_func_def_descriptor_set, 2)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_def_abi, 3, loom_target_abi_kind_t)
LOOM_DEFINE_ATTR_DICT(loom_low_func_def_abi_attrs, 4)
LOOM_DEFINE_ATTR_DICT(loom_low_func_def_abi_layout, 5)
LOOM_DEFINE_ATTR_STRING(loom_low_func_def_export_symbol, 6)
LOOM_DEFINE_ATTR_DICT(loom_low_func_def_export_attrs, 7)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_def_visibility, 8, loom_low_visibility_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_def_cc, 9, loom_low_cc_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_def_effect_contract, 10, loom_callable_effect_contract_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_def_temperature, 11, loom_low_temperature_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_def_inline_policy, 12, loom_inline_policy_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_def_allocation, 13, loom_low_allocation_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_def_schedule, 14, loom_low_schedule_t)
LOOM_DEFINE_ATTR_PREDICATE_LIST(loom_low_func_def_predicates, 15)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_def_retain, 16, loom_low_retain_t)
LOOM_DEFINE_ATTR_PARAMETERIZED_ARRAY(loom_low_func_def_requires, 17)
LOOM_DEFINE_ATTR_BYTES(loom_low_func_def_signature_flags, 18)
LOOM_DEFINE_REGION(loom_low_func_def_body, 0)
enum loom_low_func_def_build_flag_bits_e {
  LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_VISIBILITY = 1u << 0,
  LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_RETAIN = 1u << 1,
  LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_CC = 1u << 2,
  LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_EFFECT_CONTRACT = 1u << 3,
  LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_TEMPERATURE = 1u << 4,
  LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_INLINE_POLICY = 1u << 5,
  LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_ALLOCATION = 1u << 6,
  LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_SCHEDULE = 1u << 7,
  LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_TARGET = 1u << 8,
  LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_ABI = 1u << 9,
  LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_EXPORT_SYMBOL = 1u << 10,
  LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_ABI_ATTRS = 1u << 11,
  LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_ABI_LAYOUT = 1u << 12,
  LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_EXPORT_ATTRS = 1u << 13,
  LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_SIGNATURE_FLAGS = 1u << 14,
  LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_REQUIRES = 1u << 15,
  LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_PREDICATES = 1u << 16,
};
typedef uint32_t loom_low_func_def_build_flags_t;
iree_status_t loom_low_func_def_build(
    loom_builder_t* builder,
    loom_low_func_def_build_flags_t build_flags,
    loom_optional uint8_t visibility,
    loom_optional uint8_t retain,
    loom_optional uint8_t cc,
    loom_optional uint8_t effect_contract,
    loom_optional uint8_t temperature,
    loom_optional uint8_t inline_policy,
    loom_optional uint8_t allocation,
    loom_optional uint8_t schedule,
    loom_string_id_t descriptor_set,
    loom_optional loom_symbol_ref_t target,
    loom_optional uint8_t abi,
    loom_optional loom_named_attr_slice_t abi_attrs,
    loom_optional loom_named_attr_slice_t abi_layout,
    loom_optional loom_string_id_t export_symbol,
    loom_optional loom_named_attr_slice_t export_attrs,
    loom_symbol_ref_t callee,
    const loom_type_t* arg_types,
    iree_host_size_t arg_types_count,
    loom_optional iree_const_byte_span_t signature_flags,
    const loom_type_t* result_types,
    iree_host_size_t result_count,
    const loom_tied_result_t* tied_results,
    iree_host_size_t tied_result_count,
    loom_optional loom_parameterized_attr_array_t requires_,
    loom_optional const loom_predicate_t* predicates,
    iree_host_size_t predicates_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_func_def_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_KERNEL_DEF: Target-bound low kernel entry with register-typed launch ABI values. Helper calls stay in low.func.def; kernel launch/export contracts live on this entry op.
// low.kernel.def target<amdgpu.gfx11.generic.core>(@gfx11_generic) export("matmul") workgroup_size(16, 4, 1) @matmul(%lhs: reg<amdgpu.sgpr x4>, %rhs: reg<amdgpu.sgpr x4>, %out: reg<amdgpu.sgpr x4>) {
//   low.return
// }
LOOM_DEFINE_ISA(loom_low_kernel_def_isa, LOOM_OP_LOW_KERNEL_DEF)
LOOM_DEFINE_ATTR_SYMBOL(loom_low_kernel_def_callee, 0)
LOOM_DEFINE_ATTR_SYMBOL(loom_low_kernel_def_target, 1)
LOOM_DEFINE_ATTR_STRING(loom_low_kernel_def_descriptor_set, 2)
LOOM_DEFINE_ATTR_DICT(loom_low_kernel_def_abi_layout, 3)
LOOM_DEFINE_ATTR_STRING(loom_low_kernel_def_export_symbol, 4)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_kernel_def_export_linkage, 5, loom_target_linkage_t)
LOOM_DEFINE_ATTR_I64(loom_low_kernel_def_workgroup_size_x, 6)
LOOM_DEFINE_ATTR_I64(loom_low_kernel_def_workgroup_size_y, 7)
LOOM_DEFINE_ATTR_I64(loom_low_kernel_def_workgroup_size_z, 8)
LOOM_DEFINE_ATTR_I64(loom_low_kernel_def_workgroup_count_x, 9)
LOOM_DEFINE_ATTR_I64(loom_low_kernel_def_workgroup_count_y, 10)
LOOM_DEFINE_ATTR_I64(loom_low_kernel_def_workgroup_count_z, 11)
LOOM_DEFINE_ATTR_I64(loom_low_kernel_def_workgroup_cluster_size_x, 12)
LOOM_DEFINE_ATTR_I64(loom_low_kernel_def_workgroup_cluster_size_y, 13)
LOOM_DEFINE_ATTR_I64(loom_low_kernel_def_workgroup_cluster_size_z, 14)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_kernel_def_allocation, 15, loom_low_allocation_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_kernel_def_schedule, 16, loom_low_schedule_t)
LOOM_DEFINE_ATTR_PREDICATE_LIST(loom_low_kernel_def_predicates, 17)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_kernel_def_retain, 18, loom_low_retain_t)
LOOM_DEFINE_ATTR_PARAMETERIZED_ARRAY(loom_low_kernel_def_requires, 19)
LOOM_DEFINE_REGION(loom_low_kernel_def_body, 0)
enum loom_low_kernel_def_build_flag_bits_e {
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_RETAIN = 1u << 0,
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_ALLOCATION = 1u << 1,
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_SCHEDULE = 1u << 2,
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_TARGET = 1u << 3,
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_EXPORT_SYMBOL = 1u << 4,
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_EXPORT_LINKAGE = 1u << 5,
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_SIZE_X = 1u << 6,
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_SIZE_Y = 1u << 7,
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_SIZE_Z = 1u << 8,
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_COUNT_X = 1u << 9,
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_COUNT_Y = 1u << 10,
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_COUNT_Z = 1u << 11,
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_CLUSTER_SIZE_X = 1u << 12,
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_CLUSTER_SIZE_Y = 1u << 13,
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_WORKGROUP_CLUSTER_SIZE_Z = 1u << 14,
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_ABI_LAYOUT = 1u << 15,
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_REQUIRES = 1u << 16,
  LOOM_LOW_KERNEL_DEF_BUILD_FLAG_HAS_PREDICATES = 1u << 17,
};
typedef uint32_t loom_low_kernel_def_build_flags_t;
iree_status_t loom_low_kernel_def_build(
    loom_builder_t* builder,
    loom_low_kernel_def_build_flags_t build_flags,
    loom_optional uint8_t retain,
    loom_optional uint8_t allocation,
    loom_optional uint8_t schedule,
    loom_string_id_t descriptor_set,
    loom_optional loom_symbol_ref_t target,
    loom_optional loom_named_attr_slice_t abi_layout,
    loom_optional loom_string_id_t export_symbol,
    loom_optional uint8_t export_linkage,
    loom_optional int64_t workgroup_size_x,
    loom_optional int64_t workgroup_size_y,
    loom_optional int64_t workgroup_size_z,
    loom_optional int64_t workgroup_count_x,
    loom_optional int64_t workgroup_count_y,
    loom_optional int64_t workgroup_count_z,
    loom_optional int64_t workgroup_cluster_size_x,
    loom_optional int64_t workgroup_cluster_size_y,
    loom_optional int64_t workgroup_cluster_size_z,
    loom_symbol_ref_t callee,
    const loom_type_t* arg_types,
    iree_host_size_t arg_types_count,
    loom_optional loom_parameterized_attr_array_t requires_,
    loom_optional const loom_predicate_t* predicates,
    iree_host_size_t predicates_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_kernel_def_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_FUNC_DECL: Target-bound low function declaration with register-typed signature values. Allocation and scheduling exactness independently describe the imported implementation contract.
// low.func.decl target<amdgpu.gfx11.generic.core>(@gfx11_generic) @extern_add(%lhs: reg<amdgpu.vgpr x1>, %rhs: reg<amdgpu.vgpr x1>) -> (reg<amdgpu.vgpr x1>)
LOOM_DEFINE_ISA(loom_low_func_decl_isa, LOOM_OP_LOW_FUNC_DECL)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_low_func_decl_args, 0)
LOOM_DEFINE_VARIADIC_RESULTS(loom_low_func_decl_results, 0)
LOOM_DEFINE_ATTR_SYMBOL(loom_low_func_decl_callee, 0)
LOOM_DEFINE_ATTR_SYMBOL(loom_low_func_decl_target, 1)
LOOM_DEFINE_ATTR_STRING(loom_low_func_decl_descriptor_set, 2)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_decl_abi, 3, loom_target_abi_kind_t)
LOOM_DEFINE_ATTR_DICT(loom_low_func_decl_abi_attrs, 4)
LOOM_DEFINE_ATTR_DICT(loom_low_func_decl_abi_layout, 5)
LOOM_DEFINE_ATTR_STRING(loom_low_func_decl_export_symbol, 6)
LOOM_DEFINE_ATTR_DICT(loom_low_func_decl_export_attrs, 7)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_decl_visibility, 8, loom_low_visibility_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_decl_cc, 9, loom_low_cc_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_decl_effect_contract, 10, loom_callable_effect_contract_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_decl_temperature, 11, loom_low_temperature_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_decl_inline_policy, 12, loom_inline_policy_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_decl_allocation, 13, loom_low_allocation_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_decl_schedule, 14, loom_low_schedule_t)
LOOM_DEFINE_ATTR_PREDICATE_LIST(loom_low_func_decl_predicates, 15)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_decl_retain, 16, loom_low_retain_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_decl_import_kind, 17, loom_low_func_decl_import_kind_t)
LOOM_DEFINE_ATTR_STRING(loom_low_func_decl_code_symbol, 18)
LOOM_DEFINE_ATTR_STRING(loom_low_func_decl_import_module, 19)
LOOM_DEFINE_ATTR_PARAMETERIZED_ARRAY(loom_low_func_decl_requires, 20)
LOOM_DEFINE_ATTR_BYTES(loom_low_func_decl_signature_flags, 21)
enum loom_low_func_decl_build_flag_bits_e {
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_VISIBILITY = 1u << 0,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_RETAIN = 1u << 1,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_CC = 1u << 2,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_EFFECT_CONTRACT = 1u << 3,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_TEMPERATURE = 1u << 4,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_INLINE_POLICY = 1u << 5,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_ALLOCATION = 1u << 6,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_SCHEDULE = 1u << 7,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_IMPORT_KIND = 1u << 8,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_CODE_SYMBOL = 1u << 9,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_IMPORT_MODULE = 1u << 10,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_TARGET = 1u << 11,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_ABI = 1u << 12,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_EXPORT_SYMBOL = 1u << 13,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_ABI_ATTRS = 1u << 14,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_ABI_LAYOUT = 1u << 15,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_EXPORT_ATTRS = 1u << 16,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_SIGNATURE_FLAGS = 1u << 17,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_REQUIRES = 1u << 18,
  LOOM_LOW_FUNC_DECL_BUILD_FLAG_HAS_PREDICATES = 1u << 19,
};
typedef uint32_t loom_low_func_decl_build_flags_t;
iree_status_t loom_low_func_decl_build(
    loom_builder_t* builder,
    loom_low_func_decl_build_flags_t build_flags,
    loom_optional uint8_t visibility,
    loom_optional uint8_t retain,
    loom_optional uint8_t cc,
    loom_optional uint8_t effect_contract,
    loom_optional uint8_t temperature,
    loom_optional uint8_t inline_policy,
    loom_optional uint8_t allocation,
    loom_optional uint8_t schedule,
    loom_optional uint8_t import_kind,
    loom_optional loom_string_id_t code_symbol,
    loom_optional loom_string_id_t import_module,
    loom_string_id_t descriptor_set,
    loom_optional loom_symbol_ref_t target,
    loom_optional uint8_t abi,
    loom_optional loom_named_attr_slice_t abi_attrs,
    loom_optional loom_named_attr_slice_t abi_layout,
    loom_optional loom_string_id_t export_symbol,
    loom_optional loom_named_attr_slice_t export_attrs,
    loom_symbol_ref_t callee,
    const loom_type_t* arg_types,
    iree_host_size_t arg_types_count,
    loom_optional iree_const_byte_span_t signature_flags,
    const loom_type_t* result_types,
    iree_host_size_t result_count,
    const loom_tied_result_t* tied_results,
    iree_host_size_t tied_result_count,
    loom_optional loom_parameterized_attr_array_t requires_,
    loom_optional const loom_predicate_t* predicates,
    iree_host_size_t predicates_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_func_decl_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_RETURN: Return register values from a low function.
// low.return
LOOM_DEFINE_ISA(loom_low_return_isa, LOOM_OP_LOW_RETURN)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_low_return_values, 0)
iree_status_t loom_low_return_build(
    loom_builder_t* builder,
    const loom_value_id_t* values,
    iree_host_size_t values_count,
    loom_location_id_t location,
    loom_op_t** out_op);

// LOOM_OP_LOW_FUNC_CALL: Direct call from one low function body to another same-target low function.
// %result = low.func.call @extern_add(%lhs, %rhs) : (reg<amdgpu.vgpr x1>, reg<amdgpu.vgpr x1>) -> (reg<amdgpu.vgpr x1>)
LOOM_DEFINE_ISA(loom_low_func_call_isa, LOOM_OP_LOW_FUNC_CALL)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_low_func_call_operands, 0)
LOOM_DEFINE_VARIADIC_RESULTS(loom_low_func_call_results, 0)
LOOM_DEFINE_ATTR_SYMBOL(loom_low_func_call_callee, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_call_effect_contract, 1, loom_callable_effect_contract_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_call_temperature, 2, loom_low_temperature_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_func_call_inline_policy, 3, loom_inline_policy_t)
LOOM_DEFINE_ATTR_BYTES(loom_low_func_call_result_flags, 4)
enum loom_low_func_call_build_flag_bits_e {
  LOOM_LOW_FUNC_CALL_BUILD_FLAG_HAS_EFFECT_CONTRACT = 1u << 0,
  LOOM_LOW_FUNC_CALL_BUILD_FLAG_HAS_TEMPERATURE = 1u << 1,
  LOOM_LOW_FUNC_CALL_BUILD_FLAG_HAS_INLINE_POLICY = 1u << 2,
};
typedef uint32_t loom_low_func_call_build_flags_t;
iree_status_t loom_low_func_call_build(
    loom_builder_t* builder,
    loom_low_func_call_build_flags_t build_flags,
    loom_optional uint8_t effect_contract,
    loom_optional uint8_t temperature,
    loom_optional uint8_t inline_policy,
    loom_symbol_ref_t callee,
    loom_may_consume const loom_value_id_t* operands,
    iree_host_size_t operands_count,
    const loom_type_t* result_types,
    iree_host_size_t result_count,
    const loom_tied_result_t* tied_results,
    iree_host_size_t tied_result_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_func_call_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);
loom_trait_flags_t loom_low_func_call_effective_traits(
    const loom_module_t* module, const loom_op_t* op);
iree_status_t loom_low_func_call_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_OP: Descriptor-backed target instruction over virtual registers. Memory access flags describe individual instructions. Non-temporal requests low retention on packets that support it. Volatile preserves dynamic memory observations and their order; it supplies no atomicity, synchronization, or cache-coherence guarantee. Atomic preserves each indivisible observation and same-location issue order without ordering completion across independent addresses. The instruction, alignment, fences, and cache controls supply the physical atomic memory contract.
// %sum = low.op<amdgpu.v_add_u32>(%lhs, %rhs) : (reg<amdgpu.vgpr x1>, reg<amdgpu.vgpr x1>) -> reg<amdgpu.vgpr x1>
LOOM_DEFINE_ISA(loom_low_op_isa, LOOM_OP_LOW_OP)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_low_op_operands, 0)
LOOM_DEFINE_VARIADIC_RESULTS(loom_low_op_results, 0)
LOOM_DEFINE_ATTR_SCOPED_ENUM(loom_low_op_descriptor, 0)
LOOM_DEFINE_INSTANCE_FLAGS(loom_low_op_memory_flags)
LOOM_DEFINE_ATTR_DICT(loom_low_op_attrs, 1)
loom_trait_flags_t loom_low_op_effective_traits(
    const loom_module_t* module, const loom_op_t* op);

// LOOM_OP_LOW_CONST: Descriptor-backed constant or immediate materialization into a register.
// %c0 = low.const<amdgpu.s_mov_b32> {imm = 0} : reg<amdgpu.sgpr x1>
LOOM_DEFINE_ISA(loom_low_const_isa, LOOM_OP_LOW_CONST)
LOOM_DEFINE_RESULT(loom_low_const_result, 0)
LOOM_DEFINE_ATTR_SCOPED_ENUM(loom_low_const_descriptor, 0)
LOOM_DEFINE_ATTR_DICT(loom_low_const_attrs, 1)
iree_status_t loom_low_const_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_LOW_COPY: Explicit virtual-register copy used by lowering and allocation. Each copy produces a fresh virtual-register identity and may constrain the result to a different target register class with the same unit count and semantic value type. The result copies the source ownership mode without consuming it: an owner creates an independent owner, while a borrow remains borrowed. Managed copies cannot share their physical carrier while both lifetimes remain live.
// %copy = low.copy %value : reg<amdgpu.vgpr x1> -> reg<amdgpu.vgpr x1>
LOOM_DEFINE_ISA(loom_low_copy_isa, LOOM_OP_LOW_COPY)
LOOM_DEFINE_OPERAND(loom_low_copy_source, 0)
LOOM_DEFINE_RESULT(loom_low_copy_result, 0)
LOOM_DEFINE_ATTR_BOOL(loom_low_copy_detached, 0)
iree_status_t loom_low_copy_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t source,
    bool detached,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
loom_trait_flags_t loom_low_transfer_effective_traits(
    const loom_module_t* module, const loom_op_t* op);
iree_status_t loom_low_copy_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_low_copy_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_MOVE: Transfer a virtual-register value and its exact ownership state to a fresh virtual-register identity. The source is invalid after the move.
// %moved = low.move %value : reg<cmd.binding> -> reg<cmd.binding>
LOOM_DEFINE_ISA(loom_low_move_isa, LOOM_OP_LOW_MOVE)
LOOM_DEFINE_OPERAND(loom_low_move_source, 0)
LOOM_DEFINE_RESULT(loom_low_move_result, 0)
LOOM_DEFINE_ATTR_BOOL(loom_low_move_detached, 0)
iree_status_t loom_low_move_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t source,
    bool detached,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
loom_trait_flags_t loom_low_transfer_effective_traits(
    const loom_module_t* module, const loom_op_t* op);
iree_status_t loom_low_move_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_low_move_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_SLICE: Project a contiguous subrange from a register-range value.
// %lane = low.slice %quad[2] : reg<amdgpu.vgpr x4> -> reg<amdgpu.vgpr>
LOOM_DEFINE_ISA(loom_low_slice_isa, LOOM_OP_LOW_SLICE)
LOOM_DEFINE_OPERAND(loom_low_slice_source, 0)
LOOM_DEFINE_RESULT(loom_low_slice_result, 0)
LOOM_DEFINE_ATTR_I64(loom_low_slice_offset, 0)
iree_status_t loom_low_slice_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t source,
    int64_t offset,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_slice_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);
iree_status_t loom_low_slice_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_low_slice_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_CONCAT: Compose one fresh register-range identity from ordered register subranges.
// %pair = low.concat(%lo, %hi) : (reg<amdgpu.sgpr>, reg<amdgpu.sgpr>) -> reg<amdgpu.sgpr x2>
LOOM_DEFINE_ISA(loom_low_concat_isa, LOOM_OP_LOW_CONCAT)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_low_concat_sources, 0)
LOOM_DEFINE_RESULT(loom_low_concat_result, 0)
iree_status_t loom_low_concat_build(
    loom_builder_t* builder,
    loom_may_consume const loom_value_id_t* sources,
    iree_host_size_t sources_count,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_concat_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_low_concat_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_INVOKE: Source-typed call edge to an explicitly selected target-Low function. Source-to-Low lowering maps the source operands and results to the helper register signature, proves the helper argument predicates, and normalizes the edge to low.func.call. Argument carriers may be converted when source facts prove a target-supported lossless conversion. The native call returns the helper's declared carriers; lowering converts them to source result storage when needed to preserve each lane's observation across divergent control. This does not change source-type matching for ordinary calls. Each source value maps to one register-typed value. Views require storage and layout information beyond that carrier and are not accepted as operands or results; use a source helper taking views or pass buffers and offsets explicitly. Authored temperature and inline policy have the same meaning as on low.func.call; targets without a Low call ABI may require the normalized edge to inline before emission.
// %result = low.invoke @extern_add(%lhs, %rhs) : (i32, i32) -> (i32)
LOOM_DEFINE_ISA(loom_low_invoke_isa, LOOM_OP_LOW_INVOKE)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_low_invoke_operands, 0)
LOOM_DEFINE_VARIADIC_RESULTS(loom_low_invoke_results, 0)
LOOM_DEFINE_ATTR_SYMBOL(loom_low_invoke_callee, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_invoke_effect_contract, 1, loom_callable_effect_contract_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_invoke_temperature, 2, loom_low_temperature_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_invoke_inline_policy, 3, loom_inline_policy_t)
enum loom_low_invoke_build_flag_bits_e {
  LOOM_LOW_INVOKE_BUILD_FLAG_HAS_EFFECT_CONTRACT = 1u << 0,
  LOOM_LOW_INVOKE_BUILD_FLAG_HAS_TEMPERATURE = 1u << 1,
  LOOM_LOW_INVOKE_BUILD_FLAG_HAS_INLINE_POLICY = 1u << 2,
};
typedef uint32_t loom_low_invoke_build_flags_t;
iree_status_t loom_low_invoke_build(
    loom_builder_t* builder,
    loom_low_invoke_build_flags_t build_flags,
    loom_optional uint8_t effect_contract,
    loom_optional uint8_t temperature,
    loom_optional uint8_t inline_policy,
    loom_symbol_ref_t callee,
    loom_may_consume const loom_value_id_t* operands,
    iree_host_size_t operands_count,
    const loom_type_t* result_types,
    iree_host_size_t result_count,
    const loom_tied_result_t* tied_results,
    iree_host_size_t tied_result_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_invoke_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);
loom_trait_flags_t loom_low_invoke_effective_traits(
    const loom_module_t* module, const loom_op_t* op);
iree_status_t loom_low_invoke_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_STORAGE_RESERVE: Reserve target-low function-local storage and preserve its segment footprint. The result borrows storage owned by the execution frame and requires no explicit release.
// %slot = low.storage.reserve {byte_alignment = 4, byte_length = 16} : low.storage<private>
LOOM_DEFINE_ISA(loom_low_storage_reserve_isa, LOOM_OP_LOW_STORAGE_RESERVE)
LOOM_DEFINE_RESULT(loom_low_storage_reserve_storage, 0)
LOOM_DEFINE_ATTR_I64(loom_low_storage_reserve_byte_length, 0)
LOOM_DEFINE_ATTR_I64(loom_low_storage_reserve_byte_alignment, 1)
iree_status_t loom_low_storage_reserve_build(
    loom_builder_t* builder,
    int64_t byte_length,
    int64_t byte_alignment,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_storage_reserve_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_low_storage_reserve_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_STORAGE_VIEW: Project a byte subspan from function-local storage.
// %tile = low.storage.view %scratch {offset = 128, byte_length = 64} : low.storage<workgroup> -> low.storage<workgroup>
LOOM_DEFINE_ISA(loom_low_storage_view_isa, LOOM_OP_LOW_STORAGE_VIEW)
LOOM_DEFINE_OPERAND(loom_low_storage_view_source, 0)
LOOM_DEFINE_RESULT(loom_low_storage_view_result, 0)
LOOM_DEFINE_ATTR_I64(loom_low_storage_view_offset, 0)
LOOM_DEFINE_ATTR_I64(loom_low_storage_view_byte_length, 1)
iree_status_t loom_low_storage_view_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t source,
    int64_t offset,
    int64_t byte_length,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_storage_view_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_low_storage_view_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_SPILL: Explicit spill store from a register value into low storage.
// low.spill %value, %slot : reg<amdgpu.vgpr x4>, low.storage<private>
LOOM_DEFINE_ISA(loom_low_spill_isa, LOOM_OP_LOW_SPILL)
LOOM_DEFINE_OPERAND(loom_low_spill_value, 0)
LOOM_DEFINE_OPERAND(loom_low_spill_storage, 1)
LOOM_DEFINE_ATTR_I64(loom_low_spill_offset, 0)
iree_status_t loom_low_spill_build(
    loom_builder_t* builder,
    loom_value_id_t value,
    loom_value_id_t storage,
    int64_t offset,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_spill_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_RELOAD: Explicit reload from low storage into a register value.
// %reload = low.reload %slot : low.storage<private> -> reg<amdgpu.vgpr x4>
LOOM_DEFINE_ISA(loom_low_reload_isa, LOOM_OP_LOW_RELOAD)
LOOM_DEFINE_OPERAND(loom_low_reload_storage, 0)
LOOM_DEFINE_RESULT(loom_low_reload_result, 0)
LOOM_DEFINE_ATTR_I64(loom_low_reload_offset, 0)
iree_status_t loom_low_reload_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t storage,
    int64_t offset,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_reload_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_STORAGE_ADDRESS: Materialize a target address for function-local storage.
// %addr = low.storage.address %slot : low.storage<workgroup> -> reg<amdgpu.vgpr>
LOOM_DEFINE_ISA(loom_low_storage_address_isa, LOOM_OP_LOW_STORAGE_ADDRESS)
LOOM_DEFINE_OPERAND(loom_low_storage_address_storage, 0)
LOOM_DEFINE_RESULT(loom_low_storage_address_result, 0)
LOOM_DEFINE_ATTR_I64(loom_low_storage_address_offset, 0)
iree_status_t loom_low_storage_address_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t storage,
    int64_t offset,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_storage_address_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_BR: Unconditional branch to a low successor block, forwarding register values.
// low.br ^done
LOOM_DEFINE_ISA(loom_low_br_isa, LOOM_OP_LOW_BR)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_low_br_args, 0)
LOOM_DEFINE_SUCCESSOR(loom_low_br_dest, 0)
iree_status_t loom_low_br_build(
    loom_builder_t* builder,
    loom_block_t* dest,
    const loom_value_id_t* args,
    iree_host_size_t args_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_br_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_COND_BR: Conditional branch to one of two low successor blocks based on a register predicate.
// low.cond_br %condition, ^then, ^else : reg<test.i32>
LOOM_DEFINE_ISA(loom_low_cond_br_isa, LOOM_OP_LOW_COND_BR)
LOOM_DEFINE_OPERAND(loom_low_cond_br_condition, 0)
LOOM_DEFINE_SUCCESSOR(loom_low_cond_br_true_dest, 0)
LOOM_DEFINE_SUCCESSOR(loom_low_cond_br_false_dest, 1)
iree_status_t loom_low_cond_br_build(
    loom_builder_t* builder,
    loom_value_id_t condition,
    loom_block_t* true_dest,
    loom_block_t* false_dest,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_cond_br_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_RESOURCE: Import a function-local target resource into a low register value.
// %binding = low.resource<hal_binding> {index = 0, source_type = hal.buffer} : reg<test.ptr>
LOOM_DEFINE_ISA(loom_low_resource_isa, LOOM_OP_LOW_RESOURCE)
LOOM_DEFINE_OPTIONAL_OPERAND(loom_low_resource_extent_value, 0)
LOOM_DEFINE_RESULT(loom_low_resource_result, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_resource_import_kind, 0, loom_low_resource_import_kind_t)
LOOM_DEFINE_ATTR_I64(loom_low_resource_index, 1)
LOOM_DEFINE_ATTR_TYPE(loom_low_resource_source_type, 2)
LOOM_DEFINE_ATTR_I64(loom_low_resource_extent, 3)
LOOM_DEFINE_ATTR_I64(loom_low_resource_cache_swizzle_stride, 4)
enum loom_low_resource_build_flag_bits_e {
  LOOM_LOW_RESOURCE_BUILD_FLAG_HAS_EXTENT_VALUE = 1u << 0,
  LOOM_LOW_RESOURCE_BUILD_FLAG_HAS_EXTENT = 1u << 1,
  LOOM_LOW_RESOURCE_BUILD_FLAG_HAS_CACHE_SWIZZLE_STRIDE = 1u << 2,
};
typedef uint32_t loom_low_resource_build_flags_t;
iree_status_t loom_low_resource_build(
    loom_builder_t* builder,
    loom_low_resource_build_flags_t build_flags,
    loom_low_resource_import_kind_t import_kind,
    loom_optional loom_may_consume loom_value_id_t extent_value,
    int64_t index,
    uint32_t source_type,
    loom_optional int64_t extent,
    loom_optional int64_t cache_swizzle_stride,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_resource_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_LIVE_IN: Import a target-provided ABI live-in register value at low-function entry.
// %kernarg = low.live_in<amdgpu.kernarg_segment_ptr> : reg<amdgpu.sgpr x2>
LOOM_DEFINE_ISA(loom_low_live_in_isa, LOOM_OP_LOW_LIVE_IN)
LOOM_DEFINE_RESULT(loom_low_live_in_result, 0)
LOOM_DEFINE_ATTR_STRING(loom_low_live_in_source, 0)
LOOM_DEFINE_ATTR_I64(loom_low_live_in_source_id, 1)
LOOM_DEFINE_ATTR_DICT(loom_low_live_in_attrs, 2)
enum loom_low_live_in_build_flag_bits_e {
  LOOM_LOW_LIVE_IN_BUILD_FLAG_HAS_ATTRS = 1u << 0,
};
typedef uint32_t loom_low_live_in_build_flags_t;
iree_status_t loom_low_live_in_build(
    loom_builder_t* builder,
    loom_low_live_in_build_flags_t build_flags,
    loom_string_id_t source,
    loom_optional loom_named_attr_slice_t attrs,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_live_in_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_SCF_YIELD: Forward register values from a low structured-control region.
// low.scf.yield
LOOM_DEFINE_ISA(loom_low_scf_yield_isa, LOOM_OP_LOW_SCF_YIELD)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_low_scf_yield_values, 0)
iree_status_t loom_low_scf_yield_build(
    loom_builder_t* builder,
    const loom_value_id_t* values,
    iree_host_size_t values_count,
    loom_location_id_t location,
    loom_op_t** out_op);

// LOOM_OP_LOW_SCF_CONDITION: Terminate a low.scf.while condition region with a register predicate and loop-carried register values. Forwarded values enter the body when the predicate is true and become the loop results when it is false.
// low.scf.condition %keep_going : reg<spirv.id : i1>
LOOM_DEFINE_ISA(loom_low_scf_condition_isa, LOOM_OP_LOW_SCF_CONDITION)
LOOM_DEFINE_OPERAND(loom_low_scf_condition_condition, 0)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_low_scf_condition_forwarded, 1)
iree_status_t loom_low_scf_condition_build(
    loom_builder_t* builder,
    loom_value_id_t condition,
    const loom_value_id_t* forwarded,
    iree_host_size_t forwarded_count,
    loom_location_id_t location,
    loom_op_t** out_op);

// LOOM_OP_LOW_SCF_IF: Conditional execution over target-low register values.
// low.scf.if %cond {
//   low.scf.yield
// }
LOOM_DEFINE_ISA(loom_low_scf_if_isa, LOOM_OP_LOW_SCF_IF)
LOOM_DEFINE_OPERAND(loom_low_scf_if_condition, 0)
LOOM_DEFINE_VARIADIC_RESULTS(loom_low_scf_if_results, 0)
LOOM_DEFINE_REGION(loom_low_scf_if_then_region, 0)
LOOM_DEFINE_OPTIONAL_REGION(loom_low_scf_if_else_region, 1)
enum loom_low_scf_if_build_flag_bits_e {
  LOOM_LOW_SCF_IF_BUILD_FLAG_HAS_ELSE_REGION = 1u << 0,
};
typedef uint32_t loom_low_scf_if_build_flags_t;
iree_status_t loom_low_scf_if_build(
    loom_builder_t* builder,
    loom_low_scf_if_build_flags_t build_flags,
    loom_may_consume loom_value_id_t condition,
    const loom_type_t* result_types,
    iree_host_size_t result_count,
    const loom_tied_result_t* tied_results,
    iree_host_size_t tied_result_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_scf_if_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_SCF_FOR: Bounded counted target-low loop with optional loop-carried register state. The signedness explicitly determines the integer interpretation of counter registers. For a positive step, the body visits lower_bound + n * step while that mathematical value is below upper_bound. An unrepresentable unused terminal increment does not wrap into another body iteration. Empty or reversed ranges return the initial iter_args; nonempty ranges return the final yielded values.
// low.scf.for signed [%lo to %hi step %step] do(%iv: reg<amdgpu.sgpr x1>) {
//   low.scf.yield
// }
LOOM_DEFINE_ISA(loom_low_scf_for_isa, LOOM_OP_LOW_SCF_FOR)
LOOM_DEFINE_SEGMENTED_OPERAND(loom_low_scf_for_lower_bound, 0)
LOOM_DEFINE_SEGMENTED_OPERAND(loom_low_scf_for_upper_bound, 1)
LOOM_DEFINE_SEGMENTED_OPERAND(loom_low_scf_for_step, 2)
LOOM_DEFINE_SEGMENTED_OPERANDS(loom_low_scf_for_iter_args, 3)
LOOM_DEFINE_SEGMENTED_OPTIONAL_OPERAND(loom_low_scf_for_unroll_factor, 4)
LOOM_DEFINE_VARIADIC_RESULTS(loom_low_scf_for_results, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_scf_for_signedness, 0, loom_low_scf_for_signedness_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_low_scf_for_unroll_policy, 1, loom_low_scf_for_unroll_policy_t)
LOOM_DEFINE_REGION(loom_low_scf_for_body, 0)
enum loom_low_scf_for_build_flag_bits_e {
  LOOM_LOW_SCF_FOR_BUILD_FLAG_HAS_UNROLL_FACTOR = 1u << 0,
  LOOM_LOW_SCF_FOR_BUILD_FLAG_HAS_UNROLL_POLICY = 1u << 1,
};
typedef uint32_t loom_low_scf_for_build_flags_t;
// result_types has iter_args_count entries, or is NULL to preserve
// the initial operand types. Explicit types define the recurring tuple;
// reserve result IDs first when types refer to sibling results. Region
// entry types instantiate that tuple with their own argument identities.
iree_status_t loom_low_scf_for_build(
    loom_builder_t* builder,
    loom_low_scf_for_build_flags_t build_flags,
    loom_low_scf_for_signedness_t signedness,
    loom_may_consume loom_value_id_t lower_bound,
    loom_may_consume loom_value_id_t upper_bound,
    loom_may_consume loom_value_id_t step,
    loom_may_consume const loom_value_id_t* iter_args,
    iree_host_size_t iter_args_count,
    const loom_type_t* result_types,
    const loom_tied_result_t* tied_results,
    iree_host_size_t tied_result_count,
    loom_optional loom_may_consume loom_value_id_t unroll_factor,
    loom_optional uint8_t unroll_policy,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_scf_for_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_SCF_WHILE: Condition-controlled target-low loop with explicit condition and body regions. Initial registers and low.scf.yield define the condition-region header tuple. low.scf.condition defines an independent body/result tuple: its forwarded registers enter the body on the true edge and become loop results on the false edge. The tuples may differ in count and register type, and either tuple may be empty.
// low.scf.while {
//   low.scf.condition %condition : reg<spirv.id : i1>
// } do {
//   low.scf.yield
// }
LOOM_DEFINE_ISA(loom_low_scf_while_isa, LOOM_OP_LOW_SCF_WHILE)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_low_scf_while_iter_args, 0)
LOOM_DEFINE_VARIADIC_RESULTS(loom_low_scf_while_results, 0)
LOOM_DEFINE_REGION(loom_low_scf_while_before, 0)
LOOM_DEFINE_REGION(loom_low_scf_while_after, 1)
iree_status_t loom_low_scf_while_build(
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
iree_status_t loom_low_scf_while_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_SCHEDULE_FENCE: Compiler hint separating independently reorderable low source ranges. The fence has no runtime effect and emits no target instruction.
// low.schedule.fence
LOOM_DEFINE_ISA(loom_low_schedule_fence_isa, LOOM_OP_LOW_SCHEDULE_FENCE)
iree_status_t loom_low_schedule_fence_build(
    loom_builder_t* builder,
    loom_location_id_t location,
    loom_op_t** out_op);

// LOOM_OP_LOW_ASSUME: Identity with predicate constraints on target-low register results. Each result aliases the corresponding operand's exact physical storage and emits no target instruction.
// %step2 = low.assume %step [eq(%step, 3)] : reg<amdgpu.sgpr>
LOOM_DEFINE_ISA(loom_low_assume_isa, LOOM_OP_LOW_ASSUME)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_low_assume_values, 0)
LOOM_DEFINE_VARIADIC_RESULTS(loom_low_assume_results, 0)
LOOM_DEFINE_ATTR_PREDICATE_LIST(loom_low_assume_predicates, 0)
iree_status_t loom_low_assume_build(
    loom_builder_t* builder,
    const loom_value_id_t* values,
    iree_host_size_t values_count,
    const loom_predicate_t* predicates,
    iree_host_size_t predicates_count,
    const loom_type_t* result_types,
    iree_host_size_t result_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_assume_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_LOW_SCHEDULE_BEGIN: Begins an independently interleavable native scheduling scope. low.schedule.phase orders all surviving instructions in the current phase before the next phase of this scope, without waiting for their completion. Nested scopes belong to their parent's current phase. Each cloned begin creates a distinct scope. Scope nesting must agree at control-flow joins and balance at function exits. Controls appear directly in Low executable body blocks; scopes may span CFG edges. Inlining expands schedule(phased) helpers into explicit begin/end controls so each invocation retains its own phases. An optional interval sets the preferred issue spacing, in target cycles, between partial register writes in this scope. It prioritizes ready producers without introducing delays or dependencies.
// low.schedule.begin
LOOM_DEFINE_ISA(loom_low_schedule_begin_isa, LOOM_OP_LOW_SCHEDULE_BEGIN)
LOOM_DEFINE_ATTR_I64(loom_low_schedule_begin_interval, 0)
enum loom_low_schedule_begin_build_flag_bits_e {
  LOOM_LOW_SCHEDULE_BEGIN_BUILD_FLAG_HAS_INTERVAL = 1u << 0,
};
typedef uint32_t loom_low_schedule_begin_build_flags_t;
iree_status_t loom_low_schedule_begin_build(
    loom_builder_t* builder,
    loom_low_schedule_begin_build_flags_t build_flags,
    loom_optional int64_t interval,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_schedule_control_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_SCHEDULE_PHASE: Begins the next phase of the innermost native scheduling scope. schedule(phased) functions and kernels provide an implicit scope whose first phase starts at entry. Independent scopes may interleave. Empty phases are valid. Values retain their ordinary SSA scope. This orders emitted instructions and has no runtime completion, memory visibility, or synchronization effect.
// low.schedule.phase
LOOM_DEFINE_ISA(loom_low_schedule_phase_isa, LOOM_OP_LOW_SCHEDULE_PHASE)
iree_status_t loom_low_schedule_phase_build(
    loom_builder_t* builder,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_schedule_control_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_SCHEDULE_END: Ends the innermost native scheduling scope and resumes its parent phase. Scope controls emit no instructions. Targets that delegate native instruction ordering to another compiler reject this contract.
// low.schedule.end
LOOM_DEFINE_ISA(loom_low_schedule_end_isa, LOOM_OP_LOW_SCHEDULE_END)
iree_status_t loom_low_schedule_end_build(
    loom_builder_t* builder,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_schedule_control_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_OP_COND_BR: Descriptor-backed target conditional branch over virtual-register operands and two semantic CFG successors.
// low.op.cond_br<test.native.cond_br.i32>(%lhs, %rhs) {predicate = slt}, ^equal, ^unequal : (reg<test.i32>, reg<test.i32>)
LOOM_DEFINE_ISA(loom_low_op_cond_br_isa, LOOM_OP_LOW_OP_COND_BR)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_low_op_cond_br_operands, 0)
LOOM_DEFINE_SUCCESSOR(loom_low_op_cond_br_true_dest, 0)
LOOM_DEFINE_SUCCESSOR(loom_low_op_cond_br_false_dest, 1)
LOOM_DEFINE_ATTR_SCOPED_ENUM(loom_low_op_cond_br_descriptor, 0)
LOOM_DEFINE_ATTR_DICT(loom_low_op_cond_br_attrs, 1)
iree_status_t loom_low_op_cond_br_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_FUNC_EXIT: Conditionally return from the nearest enclosing low function or kernel. The exit region evaluates only when the register predicate is true and terminates with the enclosing callable's low.return result contract.
// low.func.exit %done : reg<wasm.i32> {
//   low.return
// }
LOOM_DEFINE_ISA(loom_low_func_exit_isa, LOOM_OP_LOW_FUNC_EXIT)
LOOM_DEFINE_OPERAND(loom_low_func_exit_condition, 0)
LOOM_DEFINE_REGION(loom_low_func_exit_body, 0)
iree_status_t loom_low_func_exit_build(
    loom_builder_t* builder,
    loom_value_id_t condition,
    loom_location_id_t location,
    loom_op_t** out_op);

// LOOM_OP_LOW_UNREACHABLE: Terminate a direct low function-body path that cannot reach the ordinary result-bearing return. Reaching this operation is undefined; it is not a runtime trap or assertion.
// low.unreachable
LOOM_DEFINE_ISA(loom_low_unreachable_isa, LOOM_OP_LOW_UNREACHABLE)
iree_status_t loom_low_unreachable_build(
    loom_builder_t* builder,
    loom_location_id_t location,
    loom_op_t** out_op);

// LOOM_OP_LOW_BR_IDENTITY: Unconditional branch whose contiguous identity payload range shares exact physical storage with the corresponding destination block arguments. Other payload values use ordinary edge transfers. This preserves register contents when destination participation includes lanes that did not execute the branch.
// low.br.identity(2, 1) ^capture(%result: reg<test.i32>, %mask: reg<test.i32>, %retained: reg<test.i32>)
LOOM_DEFINE_ISA(loom_low_br_identity_isa, LOOM_OP_LOW_BR_IDENTITY)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_low_br_identity_args, 0)
LOOM_DEFINE_SUCCESSOR(loom_low_br_identity_dest, 0)
LOOM_DEFINE_ATTR_I64(loom_low_br_identity_start, 0)
LOOM_DEFINE_ATTR_I64(loom_low_br_identity_count, 1)
iree_status_t loom_low_br_identity_build(
    loom_builder_t* builder,
    int64_t start,
    int64_t count,
    loom_block_t* dest,
    const loom_value_id_t* args,
    iree_host_size_t args_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_br_identity_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_SPILL_MOVE: Transfer a register value into low storage, invalidating the source register value. Managed carriers move without retaining and clear their source; scalar carriers need no physical clearing.
// low.spill.move %value, %slot : reg<amdgpu.vgpr x4>, low.storage<private>
LOOM_DEFINE_ISA(loom_low_spill_move_isa, LOOM_OP_LOW_SPILL_MOVE)
LOOM_DEFINE_OPERAND(loom_low_spill_move_value, 0)
LOOM_DEFINE_OPERAND(loom_low_spill_move_storage, 1)
LOOM_DEFINE_ATTR_I64(loom_low_spill_move_offset, 0)
iree_status_t loom_low_spill_move_build(
    loom_builder_t* builder,
    loom_value_id_t value,
    loom_value_id_t storage,
    int64_t offset,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_spill_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_RELOAD_MOVE: Transfer a stored value into a register, ending the stored value's lifetime. Managed storage becomes canonical null; scalar storage is unspecified until rewritten.
// %value = low.reload.move %slot : low.storage<private> -> reg<amdgpu.vgpr x4>
LOOM_DEFINE_ISA(loom_low_reload_move_isa, LOOM_OP_LOW_RELOAD_MOVE)
LOOM_DEFINE_OPERAND(loom_low_reload_move_storage, 0)
LOOM_DEFINE_RESULT(loom_low_reload_move_result, 0)
LOOM_DEFINE_ATTR_I64(loom_low_reload_move_offset, 0)
iree_status_t loom_low_reload_move_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t storage,
    int64_t offset,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_reload_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_RELEASE: End the lifetime of a complete typed managed-reference carrier. The source identity is invalid afterward. An owned carrier releases its reference; a borrowed or null carrier is only cleared. A ptr carrier may hold compiler-acquired protection, which is released here without changing its borrowed source type. Native finalization occurs at this operation when the carrier holds the last owner.
// low.release %owner : reg<vm.ref : ref<@Object>>
LOOM_DEFINE_ISA(loom_low_release_isa, LOOM_OP_LOW_RELEASE)
LOOM_DEFINE_OPERAND(loom_low_release_value, 0)
iree_status_t loom_low_release_build(
    loom_builder_t* builder,
    loom_value_id_t value,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_release_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_LOW_BORROW: Project an owning managed reference into an independent pointer carrier of the same nominal payload. The owner remains valid and keeps its explicit lifetime. The pointer remains live through its final use: emission acquires protection unless a covering owner is proven. This safe operation does not expose an unchecked machine borrow.
// %pointer = low.borrow %owner : reg<vm.ref : ref<@Frame>> -> reg<vm.ref : ptr<@Frame>>
LOOM_DEFINE_ISA(loom_low_borrow_isa, LOOM_OP_LOW_BORROW)
LOOM_DEFINE_OPERAND(loom_low_borrow_owner, 0)
LOOM_DEFINE_RESULT(loom_low_borrow_pointer, 0)
iree_status_t loom_low_borrow_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t owner,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_low_borrow_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// Declarative short spellings used inside target assembly regions.
extern const loom_op_assembly_format_table_t loom_low_assembly_formats;

// Returns the vtable array for the low dialect.
const loom_op_vtable_t* const* loom_low_dialect_vtables(
    iree_host_size_t* out_count);

// Returns the dense semantic metadata array for the low dialect.
const loom_op_semantics_t* loom_low_dialect_op_semantics(
    iree_host_size_t* out_count);

// Returns semantic metadata for a low op kind, or empty metadata.
loom_op_semantics_t loom_low_op_semantics(
    loom_op_kind_t kind);

#ifdef __cplusplus
}
#endif

// Additional named attribute helpers are generated with this dialect.
#include "loom/ops/low/ops.inc"

#endif  // LOOM_OPS_LOW_OPS_H_
