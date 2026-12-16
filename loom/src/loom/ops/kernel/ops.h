// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// GENERATED FILE: DO NOT EDIT.
// Generator: loom.gen.ops.c_tables.
// Regenerate: python3 loom/py/loom/gen/run.py c_tables --in-place
// clang-format off

#ifndef LOOM_OPS_KERNEL_OPS_H_
#define LOOM_OPS_KERNEL_OPS_H_

#include "loom/ops/op_defs.h"
#include "loom/ir/ir.h"
#include "loom/ir/types.h"
#include "loom/ops/atomic.h"
#include "loom/ops/cache.h"
#include "loom/ops/combining_kind.h"
#include "loom/target/types.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
  LOOM_OP_KERNEL_DEF = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 0),
  LOOM_OP_KERNEL_LAUNCH_CONFIG = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 1),
  LOOM_OP_KERNEL_RETURN = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 2),
  LOOM_OP_KERNEL_EXIT = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 3),
  LOOM_OP_KERNEL_BARRIER = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 4),
  LOOM_OP_KERNEL_ASYNC_COPY = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 5),
  LOOM_OP_KERNEL_ASYNC_COPY_MASK = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 6),
  LOOM_OP_KERNEL_ASYNC_GATHER = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 7),
  LOOM_OP_KERNEL_ASYNC_GATHER_MASK = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 8),
  LOOM_OP_KERNEL_ASYNC_GROUP = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 9),
  LOOM_OP_KERNEL_ASYNC_WAIT = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 10),
  LOOM_OP_KERNEL_TENSOR_LDS_DESCRIPTOR = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 11),
  LOOM_OP_KERNEL_ASYNC_TENSOR_LOAD_TO_LDS = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 12),
  LOOM_OP_KERNEL_ASYNC_TENSOR_STORE_FROM_LDS = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 13),
  LOOM_OP_KERNEL_ASYNC_CLUSTER_GATHER = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 14),
  LOOM_OP_KERNEL_ASYNC_CLUSTER_GATHER_MASK = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 15),
  LOOM_OP_KERNEL_WORKITEM_ID = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 16),
  LOOM_OP_KERNEL_WORKGROUP_ID = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 17),
  LOOM_OP_KERNEL_WORKGROUP_SIZE = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 18),
  LOOM_OP_KERNEL_WORKGROUP_COUNT = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 19),
  LOOM_OP_KERNEL_WORKITEM_DISPATCH_ID = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 20),
  LOOM_OP_KERNEL_SUBGROUP_ID = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 21),
  LOOM_OP_KERNEL_SUBGROUP_COUNT = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 22),
  LOOM_OP_KERNEL_SUBGROUP_SIZE = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 23),
  LOOM_OP_KERNEL_SUBGROUP_LANE_ID = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 24),
  LOOM_OP_KERNEL_SUBGROUP_SHUFFLE = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 25),
  LOOM_OP_KERNEL_SUBGROUP_BROADCAST = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 26),
  LOOM_OP_KERNEL_SUBGROUP_BROADCAST_FIRST = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 27),
  LOOM_OP_KERNEL_SUBGROUP_REDUCE = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 28),
  LOOM_OP_KERNEL_SUBGROUP_SCAN = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 29),
  LOOM_OP_KERNEL_SUBGROUP_VOTE_ANY = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 30),
  LOOM_OP_KERNEL_SUBGROUP_VOTE_ALL = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 31),
  LOOM_OP_KERNEL_SUBGROUP_VOTE_BALLOT = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 32),
  LOOM_OP_KERNEL_SUBGROUP_ACTIVE_MASK = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 33),
  LOOM_OP_KERNEL_SUBGROUP_MATCH_ANY = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 34),
  LOOM_OP_KERNEL_SUBGROUP_MATCH_ALL = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 35),
  LOOM_OP_KERNEL_WORKGROUP_REDUCE = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 36),
  LOOM_OP_KERNEL_WORKGROUP_SCAN = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 37),
  LOOM_OP_KERNEL_WORKGROUP_VOTE_ANY = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 38),
  LOOM_OP_KERNEL_WORKGROUP_VOTE_ALL = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 39),
  LOOM_OP_KERNEL_WORKGROUP_VOTE_COUNT = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 40),
  LOOM_OP_KERNEL_ASSERT = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 41),
  LOOM_OP_KERNEL_CLUSTER_ID = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 42),
  LOOM_OP_KERNEL_CLUSTER_WORKGROUP_ID = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 43),
  LOOM_OP_KERNEL_CLUSTER_WORKGROUP_FLAT_ID = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 44),
  LOOM_OP_KERNEL_CLUSTER_SIZE = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 45),
  LOOM_OP_KERNEL_CLUSTER_COUNT = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 46),
  LOOM_OP_KERNEL_DECL = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 47),
  LOOM_OP_KERNEL_ENTRY_DECL = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 48),
  LOOM_OP_KERNEL_LAUNCH = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 49),
  LOOM_OP_KERNEL_DISPATCH = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 50),
  LOOM_OP_KERNEL_LAUNCH_YIELD = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 51),
  LOOM_OP_KERNEL_LAUNCH_SERIAL = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 52),
  LOOM_OP_KERNEL_LAUNCH_CONCURRENT = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 53),
  LOOM_OP_KERNEL_BARRIER_ARRIVE = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 54),
  LOOM_OP_KERNEL_BARRIER_WAIT = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 55),
  LOOM_OP_KERNEL_BVH_INTERSECT_RAY = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 56),
  LOOM_OP_KERNEL_BVH8_INTERSECT_RAY = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 57),
  LOOM_OP_KERNEL_BVH_DUAL_INTERSECT_RAY = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 58),
  LOOM_OP_KERNEL_BVH_STACK_PUSH_POP = LOOM_OP_KIND(LOOM_DIALECT_KERNEL, 59),
  LOOM_OP_KERNEL_COUNT_ = 60,
};

// Floating-point collective requirements. Without preserve, sums and products use the target's native collective arithmetic, including its intermediate precision and exceptional-value behavior. Extrema always retain the selected combining kind's NaN and signed-zero semantics. Unsupported requirements fail compilation rather than weakening semantics.
#define LOOM_KERNEL_COLLECTIVEMATHFLAGS_PRESERVE ((uint8_t)1)

// Private symbol retention policy. Absent (0) permits ordinary DCE.
typedef enum loom_kernel_retain_e {
  LOOM_KERNEL_RETAIN_RETAIN = 1,
  LOOM_KERNEL_RETAIN_COUNT_ = 2,
} loom_kernel_retain_t;

// Required async copy direction.
typedef enum loom_kernel_direction_e {
  LOOM_KERNEL_DIRECTION_GLOBAL_TO_WORKGROUP = 0,
  LOOM_KERNEL_DIRECTION_WORKGROUP_TO_GLOBAL = 1,
  LOOM_KERNEL_DIRECTION_COUNT_ = 2,
} loom_kernel_direction_t;

// Three-dimensional kernel coordinate axis.
typedef enum loom_kernel_dimension_e {
  LOOM_KERNEL_DIMENSION_X = 0,
  LOOM_KERNEL_DIMENSION_Y = 1,
  LOOM_KERNEL_DIMENSION_Z = 2,
  LOOM_KERNEL_DIMENSION_COUNT_ = 3,
} loom_kernel_dimension_t;

// Hardware BVH box-intersection sorting heuristic.
typedef enum loom_kernel_box_sort_e {
  LOOM_KERNEL_BOX_SORT_CLOSEST = 0,
  LOOM_KERNEL_BOX_SORT_LARGEST = 1,
  LOOM_KERNEL_BOX_SORT_MIDPOINT = 2,
  LOOM_KERNEL_BOX_SORT_DISABLED = 3,
  LOOM_KERNEL_BOX_SORT_COUNT_ = 4,
} loom_kernel_box_sort_t;

// Subgroup lane shuffle addressing mode.
typedef enum loom_kernel_subgroup_shuffle_mode_e {
  LOOM_KERNEL_SUBGROUP_SHUFFLE_MODE_XOR = 0,
  LOOM_KERNEL_SUBGROUP_SHUFFLE_MODE_UP = 1,
  LOOM_KERNEL_SUBGROUP_SHUFFLE_MODE_DOWN = 2,
  LOOM_KERNEL_SUBGROUP_SHUFFLE_MODE_INDEX = 3,
  LOOM_KERNEL_SUBGROUP_SHUFFLE_MODE_COUNT_ = 4,
} loom_kernel_subgroup_shuffle_mode_t;

// Subgroup scan inclusivity.
typedef enum loom_kernel_subgroup_scan_mode_e {
  LOOM_KERNEL_SUBGROUP_SCAN_MODE_INCLUSIVE = 0,
  LOOM_KERNEL_SUBGROUP_SCAN_MODE_EXCLUSIVE = 1,
  LOOM_KERNEL_SUBGROUP_SCAN_MODE_COUNT_ = 2,
} loom_kernel_subgroup_scan_mode_t;

// Subgroup scan lane order.
typedef enum loom_kernel_subgroup_scan_direction_e {
  LOOM_KERNEL_SUBGROUP_SCAN_DIRECTION_FORWARD = 0,
  LOOM_KERNEL_SUBGROUP_SCAN_DIRECTION_REVERSE = 1,
  LOOM_KERNEL_SUBGROUP_SCAN_DIRECTION_COUNT_ = 2,
} loom_kernel_subgroup_scan_direction_t;

// Workgroup scan inclusivity.
typedef enum loom_kernel_workgroup_scan_mode_e {
  LOOM_KERNEL_WORKGROUP_SCAN_MODE_INCLUSIVE = 0,
  LOOM_KERNEL_WORKGROUP_SCAN_MODE_EXCLUSIVE = 1,
  LOOM_KERNEL_WORKGROUP_SCAN_MODE_COUNT_ = 2,
} loom_kernel_workgroup_scan_mode_t;

// Workgroup scan workitem order.
typedef enum loom_kernel_workgroup_scan_direction_e {
  LOOM_KERNEL_WORKGROUP_SCAN_DIRECTION_FORWARD = 0,
  LOOM_KERNEL_WORKGROUP_SCAN_DIRECTION_REVERSE = 1,
  LOOM_KERNEL_WORKGROUP_SCAN_DIRECTION_COUNT_ = 2,
} loom_kernel_workgroup_scan_direction_t;

// LOOM_OP_KERNEL_DEF: Dispatchable source-level kernel entry. Kernel entries own launch and export contracts; ordinary func.def bodies remain helper/callable code.
// kernel.def @entry() {
//   %one = index.constant 1 : index
//   kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
// } launch(%buffer: buffer) {
//   kernel.return
// }
LOOM_DEFINE_ISA(loom_kernel_def_isa, LOOM_OP_KERNEL_DEF)
LOOM_DEFINE_ATTR_SYMBOL(loom_kernel_def_callee, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_def_linkage, 1, loom_symbol_linkage_t)
LOOM_DEFINE_ATTR_SYMBOL(loom_kernel_def_target, 2)
LOOM_DEFINE_ATTR_STRING(loom_kernel_def_export_symbol, 3)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_def_export_linkage, 4, loom_target_linkage_t)
LOOM_DEFINE_ATTR_PREDICATE_LIST(loom_kernel_def_predicates, 5)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_def_retain, 6, loom_kernel_retain_t)
LOOM_DEFINE_ATTR_PARAMETERIZED_ARRAY(loom_kernel_def_requires, 7)
LOOM_DEFINE_REGION(loom_kernel_def_config, 0)
LOOM_DEFINE_REGION(loom_kernel_def_body, 1)
enum loom_kernel_def_build_flag_bits_e {
  LOOM_KERNEL_DEF_BUILD_FLAG_HAS_LINKAGE = 1u << 0,
  LOOM_KERNEL_DEF_BUILD_FLAG_HAS_RETAIN = 1u << 1,
  LOOM_KERNEL_DEF_BUILD_FLAG_HAS_TARGET = 1u << 2,
  LOOM_KERNEL_DEF_BUILD_FLAG_HAS_EXPORT_SYMBOL = 1u << 3,
  LOOM_KERNEL_DEF_BUILD_FLAG_HAS_EXPORT_LINKAGE = 1u << 4,
  LOOM_KERNEL_DEF_BUILD_FLAG_HAS_REQUIRES = 1u << 5,
  LOOM_KERNEL_DEF_BUILD_FLAG_HAS_PREDICATES = 1u << 6,
};
typedef uint32_t loom_kernel_def_build_flags_t;
iree_status_t loom_kernel_def_build(
    loom_builder_t* builder,
    loom_kernel_def_build_flags_t build_flags,
    loom_optional uint8_t linkage,
    loom_optional uint8_t retain,
    loom_optional loom_symbol_ref_t target,
    loom_optional loom_string_id_t export_symbol,
    loom_optional uint8_t export_linkage,
    loom_symbol_ref_t callee,
    const loom_type_t* config_arg_types,
    iree_host_size_t config_arg_types_count,
    loom_optional loom_parameterized_attr_array_t requires_,
    const loom_type_t* arg_types,
    iree_host_size_t arg_types_count,
    loom_optional const loom_predicate_t* predicates,
    iree_host_size_t predicates_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_def_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_LAUNCH_CONFIG: Terminate a kernel launch configuration region with the computed workgroup grid, required workgroup size, and optional static workgroup-cluster size.
// kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%sx, %sy, %sz) : index
LOOM_DEFINE_ISA(loom_kernel_launch_config_isa, LOOM_OP_KERNEL_LAUNCH_CONFIG)
LOOM_DEFINE_OPERAND(loom_kernel_launch_config_workgroup_count_x, 0)
LOOM_DEFINE_OPERAND(loom_kernel_launch_config_workgroup_count_y, 1)
LOOM_DEFINE_OPERAND(loom_kernel_launch_config_workgroup_count_z, 2)
LOOM_DEFINE_OPERAND(loom_kernel_launch_config_workgroup_size_x, 3)
LOOM_DEFINE_OPERAND(loom_kernel_launch_config_workgroup_size_y, 4)
LOOM_DEFINE_OPERAND(loom_kernel_launch_config_workgroup_size_z, 5)
LOOM_DEFINE_OPTIONAL_OPERAND(loom_kernel_launch_config_workgroup_cluster_size_x, 6)
LOOM_DEFINE_OPTIONAL_OPERAND(loom_kernel_launch_config_workgroup_cluster_size_y, 7)
LOOM_DEFINE_OPTIONAL_OPERAND(loom_kernel_launch_config_workgroup_cluster_size_z, 8)
enum loom_kernel_launch_config_build_flag_bits_e {
  LOOM_KERNEL_LAUNCH_CONFIG_BUILD_FLAG_HAS_WORKGROUP_CLUSTER_SIZE_X = 1u << 0,
  LOOM_KERNEL_LAUNCH_CONFIG_BUILD_FLAG_HAS_WORKGROUP_CLUSTER_SIZE_Y = 1u << 1,
  LOOM_KERNEL_LAUNCH_CONFIG_BUILD_FLAG_HAS_WORKGROUP_CLUSTER_SIZE_Z = 1u << 2,
};
typedef uint32_t loom_kernel_launch_config_build_flags_t;
iree_status_t loom_kernel_launch_config_build(
    loom_builder_t* builder,
    loom_kernel_launch_config_build_flags_t build_flags,
    loom_value_id_t workgroup_count_x,
    loom_value_id_t workgroup_count_y,
    loom_value_id_t workgroup_count_z,
    loom_value_id_t workgroup_size_x,
    loom_value_id_t workgroup_size_y,
    loom_value_id_t workgroup_size_z,
    loom_optional loom_value_id_t workgroup_cluster_size_x,
    loom_optional loom_value_id_t workgroup_cluster_size_y,
    loom_optional loom_value_id_t workgroup_cluster_size_z,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_launch_config_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_RETURN: Return from a dispatchable kernel entry.
// kernel.return
LOOM_DEFINE_ISA(loom_kernel_return_isa, LOOM_OP_KERNEL_RETURN)
iree_status_t loom_kernel_return_build(
    loom_builder_t* builder,
    loom_location_id_t location,
    loom_op_t** out_op);

// LOOM_OP_KERNEL_EXIT: Conditionally leaves the current kernel before executing the following top-level kernel-body operations.
// kernel.exit %done : i1
LOOM_DEFINE_ISA(loom_kernel_exit_isa, LOOM_OP_KERNEL_EXIT)
LOOM_DEFINE_OPERAND(loom_kernel_exit_condition, 0)
LOOM_DEFINE_OPTIONAL_REGION(loom_kernel_exit_body, 0)
enum loom_kernel_exit_build_flag_bits_e {
  LOOM_KERNEL_EXIT_BUILD_FLAG_HAS_BODY = 1u << 0,
};
typedef uint32_t loom_kernel_exit_build_flags_t;
iree_status_t loom_kernel_exit_build(
    loom_builder_t* builder,
    loom_kernel_exit_build_flags_t build_flags,
    loom_value_id_t condition,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_exit_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);

// LOOM_OP_KERNEL_BARRIER: Synchronize invocations in the current subgroup or workgroup and fence only the named memory space. Workgroup memory requires acquire-release ordering. Global memory supports acquire, release, or acquire-release ordering. To exchange data through both spaces, use an acquire-release barrier for each space at the same execution scope. Use kernel.async.wait for async-copy completion and add a barrier when invocations must also rendezvous.
// kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)
LOOM_DEFINE_ISA(loom_kernel_barrier_isa, LOOM_OP_KERNEL_BARRIER)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_barrier_memory_space, 0, loom_value_fact_memory_space_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_barrier_ordering, 1, loom_atomic_ordering_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_barrier_scope, 2, loom_atomic_scope_t)
iree_status_t loom_kernel_barrier_build(
    loom_builder_t* builder,
    loom_value_fact_memory_space_t memory_space,
    loom_atomic_scope_t scope,
    loom_atomic_ordering_t ordering,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_barrier_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_ASYNC_COPY: Initiate an asynchronous byte-for-byte transfer between two already originated views. The source and destination view types may use different logical element types or shapes, but they must describe the same logical payload byte count. Each view's layout determines the addresses visited in logical element order; padding is not copied. Dimensions may remain symbolic in source; specialization and value facts must establish equal concrete payload sizes before target transfer selection. The direction attribute makes the required memory-space flow explicit. The returned token must be committed to exactly one kernel.async.group before the copied bytes are waited or consumed.
// %copy = kernel.async.copy %src to %dst {cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup} : view<16xi8> to view<16xi8> -> kernel.async.token
LOOM_DEFINE_ISA(loom_kernel_async_copy_isa, LOOM_OP_KERNEL_ASYNC_COPY)
LOOM_DEFINE_OPERAND(loom_kernel_async_copy_source, 0)
LOOM_DEFINE_OPERAND(loom_kernel_async_copy_dest, 1)
LOOM_DEFINE_RESULT(loom_kernel_async_copy_token, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_copy_cache_scope, 0, loom_cache_scope_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_copy_cache_temporal, 1, loom_cache_temporal_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_copy_direction, 2, loom_kernel_direction_t)
iree_status_t loom_kernel_async_copy_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t source,
    loom_may_consume loom_value_id_t dest,
    loom_cache_scope_t cache_scope,
    loom_cache_temporal_t cache_temporal,
    loom_kernel_direction_t direction,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_async_copy_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_ASYNC_COPY_MASK: Predicated form of kernel.async.copy. When predicate is true, the op initiates the same transfer as kernel.async.copy. When predicate is false, the op performs no memory access and produces an already complete token so grouping and waiting remain structurally uniform.
// %copy = kernel.async.copy.mask %src to %dst, %in_bounds {cache_scope = workgroup, cache_temporal = non_temporal, direction = global_to_workgroup} : view<16xi8> to view<16xi8>, i1 -> kernel.async.token
LOOM_DEFINE_ISA(loom_kernel_async_copy_mask_isa, LOOM_OP_KERNEL_ASYNC_COPY_MASK)
LOOM_DEFINE_OPERAND(loom_kernel_async_copy_mask_source, 0)
LOOM_DEFINE_OPERAND(loom_kernel_async_copy_mask_dest, 1)
LOOM_DEFINE_OPERAND(loom_kernel_async_copy_mask_predicate, 2)
LOOM_DEFINE_RESULT(loom_kernel_async_copy_mask_token, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_copy_mask_cache_scope, 0, loom_cache_scope_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_copy_mask_cache_temporal, 1, loom_cache_temporal_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_copy_mask_direction, 2, loom_kernel_direction_t)
iree_status_t loom_kernel_async_copy_mask_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t source,
    loom_may_consume loom_value_id_t dest,
    loom_may_consume loom_value_id_t predicate,
    loom_cache_scope_t cache_scope,
    loom_cache_temporal_t cache_temporal,
    loom_kernel_direction_t direction,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_async_copy_mask_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_ASYNC_GATHER: Initiate a subgroup-collective asynchronous gather from each invocation's source view into a lane-contiguous workgroup destination view. The destination view has one leading subgroup-lane axis and a trailing lane slot with enough static bytes to hold one source payload. If the lane slot is larger than the source footprint, the extra destination bytes are padding bytes with unspecified contents. The destination denotes the subgroup-uniform base tile; the current subgroup lane is applied by the op semantics and must not be pre-applied by forming a lane subview. This directly represents AMDGPU global_load_lds-style staging, including padded narrow loads, without requiring a later pass to rediscover that a set of per-lane copies was really one subgroup LDS DMA operation.
// %copy = kernel.async.gather %src_lane to %lds_tile {cache_scope = workgroup, cache_temporal = regular} : view<4xi8> to view<[%wave]x4xi8> -> kernel.async.token
LOOM_DEFINE_ISA(loom_kernel_async_gather_isa, LOOM_OP_KERNEL_ASYNC_GATHER)
LOOM_DEFINE_OPERAND(loom_kernel_async_gather_source, 0)
LOOM_DEFINE_OPERAND(loom_kernel_async_gather_dest, 1)
LOOM_DEFINE_RESULT(loom_kernel_async_gather_token, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_gather_cache_scope, 0, loom_cache_scope_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_gather_cache_temporal, 1, loom_cache_temporal_t)
iree_status_t loom_kernel_async_gather_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t source,
    loom_may_consume loom_value_id_t dest,
    loom_cache_scope_t cache_scope,
    loom_cache_temporal_t cache_temporal,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_async_gather_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_ASYNC_GATHER_MASK: Predicated form of kernel.async.gather. False predicates perform no source or destination access for the current invocation but still produce a completed token, preserving a uniform async group shape for tails and guarded tiles.
// %copy = kernel.async.gather.mask %src_lane to %lds_tile, %in_bounds {cache_scope = workgroup, cache_temporal = regular} : view<4xi8> to view<[%wave]x4xi8>, i1 -> kernel.async.token
LOOM_DEFINE_ISA(loom_kernel_async_gather_mask_isa, LOOM_OP_KERNEL_ASYNC_GATHER_MASK)
LOOM_DEFINE_OPERAND(loom_kernel_async_gather_mask_source, 0)
LOOM_DEFINE_OPERAND(loom_kernel_async_gather_mask_dest, 1)
LOOM_DEFINE_OPERAND(loom_kernel_async_gather_mask_predicate, 2)
LOOM_DEFINE_RESULT(loom_kernel_async_gather_mask_token, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_gather_mask_cache_scope, 0, loom_cache_scope_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_gather_mask_cache_temporal, 1, loom_cache_temporal_t)
iree_status_t loom_kernel_async_gather_mask_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t source,
    loom_may_consume loom_value_id_t dest,
    loom_may_consume loom_value_id_t predicate,
    loom_cache_scope_t cache_scope,
    loom_cache_temporal_t cache_temporal,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_async_gather_mask_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_ASYNC_GROUP: Commit zero or more async copy/gather/cluster/tensor tokens into the ordered async stream. Empty groups are valid pipeline markers. The resulting group completes after all committed transfers complete. Groups are ordered by program order; waiting a group also completes older groups in the same stream.
// %empty = kernel.async.group -> kernel.async.group
LOOM_DEFINE_ISA(loom_kernel_async_group_isa, LOOM_OP_KERNEL_ASYNC_GROUP)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_kernel_async_group_tokens, 0)
LOOM_DEFINE_RESULT(loom_kernel_async_group_group, 0)
iree_status_t loom_kernel_async_group_build(
    loom_builder_t* builder,
    loom_may_consume const loom_value_id_t* tokens,
    iree_host_size_t tokens_count,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_async_group_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_ASYNC_WAIT: Wait until a committed async-copy group has completed. This completes the named group and all older groups in the same ordered async stream. The required newer_groups value states how many younger groups are allowed to remain outstanding after the wait, matching AMDGPU wait.asyncmark and NVVM wait_group count semantics without making lowering rediscover the software-pipeline distance from scratch. It is not a workgroup barrier; use kernel.barrier separately when other invocations must observe the copied destination data.
// kernel.async.wait %group {newer_groups = 0} : kernel.async.group
LOOM_DEFINE_ISA(loom_kernel_async_wait_isa, LOOM_OP_KERNEL_ASYNC_WAIT)
LOOM_DEFINE_OPERAND(loom_kernel_async_wait_group, 0)
LOOM_DEFINE_ATTR_I64(loom_kernel_async_wait_newer_groups, 0)
iree_status_t loom_kernel_async_wait_build(
    loom_builder_t* builder,
    loom_value_id_t group,
    int64_t newer_groups,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_async_wait_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_TENSOR_LDS_DESCRIPTOR: Bundle AMDGPU tensor-memory descriptor groups into one typed SSA value. The dgroups are the exact operands lowered to llvm.amdgcn.tensor.load.to.lds or llvm.amdgcn.tensor.store.from.lds: D0 is vector<4xi32>, D1 is vector<8xi32>, and optional D2/D3 are vector<4xi32>. Gfx1250 uses two-group and four-group descriptor forms; the LLVM intrinsic's fifth D4 operand is lowered as zero because gfx1250 ignores it. The op is pure and contains no memory endpoints; endpoint views are operands of the async tensor ops so fact propagation and alias analysis do not need to decode hardware bitfields.
// %desc = kernel.tensor.lds.descriptor dgroups(%d0, %d1) : vector<4xi32>, vector<8xi32> -> kernel.tensor.lds.descriptor
LOOM_DEFINE_ISA(loom_kernel_tensor_lds_descriptor_isa, LOOM_OP_KERNEL_TENSOR_LDS_DESCRIPTOR)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_kernel_tensor_lds_descriptor_dgroups, 0)
LOOM_DEFINE_RESULT(loom_kernel_tensor_lds_descriptor_descriptor, 0)
iree_status_t loom_kernel_tensor_lds_descriptor_build(
    loom_builder_t* builder,
    loom_may_consume const loom_value_id_t* dgroups,
    iree_host_size_t dgroups_count,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_tensor_lds_descriptor_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_ASYNC_TENSOR_LOAD_TO_LDS: Initiate an AMDGPU gfx1250+ tensor-memory load from a global-like source view into a workgroup/LDS destination view using an explicit kernel.tensor.lds.descriptor. The descriptor supplies the exact hardware dgroups, while the source and destination views keep the logical rank, element type, layout, and memory-space facts visible. The endpoints must have the same rank in [1, 5], the same 1/2/4/8 byte element type, and memory spaces global/constant/descriptor to workgroup. The returned token must be committed to exactly one kernel.async.group.
// %copy = kernel.async.tensor.load.to.lds %global_tile to %lds_tile using %desc {cache_scope = workgroup, cache_temporal = regular} : view<64x64xf32> to view<64x64xf32>, kernel.tensor.lds.descriptor -> kernel.async.token
LOOM_DEFINE_ISA(loom_kernel_async_tensor_load_to_lds_isa, LOOM_OP_KERNEL_ASYNC_TENSOR_LOAD_TO_LDS)
LOOM_DEFINE_OPERAND(loom_kernel_async_tensor_load_to_lds_source, 0)
LOOM_DEFINE_OPERAND(loom_kernel_async_tensor_load_to_lds_dest, 1)
LOOM_DEFINE_OPERAND(loom_kernel_async_tensor_load_to_lds_descriptor, 2)
LOOM_DEFINE_RESULT(loom_kernel_async_tensor_load_to_lds_token, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_tensor_load_to_lds_cache_scope, 0, loom_cache_scope_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_tensor_load_to_lds_cache_temporal, 1, loom_cache_temporal_t)
iree_status_t loom_kernel_async_tensor_load_to_lds_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t source,
    loom_may_consume loom_value_id_t dest,
    loom_may_consume loom_value_id_t descriptor,
    loom_cache_scope_t cache_scope,
    loom_cache_temporal_t cache_temporal,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_async_tensor_load_to_lds_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_ASYNC_TENSOR_STORE_FROM_LDS: Initiate an AMDGPU gfx1250+ tensor-memory store from a workgroup/LDS source view into a global-like destination view using an explicit kernel.tensor.lds.descriptor. The descriptor supplies the exact hardware dgroups, while the source and destination views keep the logical rank, element type, layout, and memory-space facts visible. The endpoints must have the same rank in [1, 5], the same 1/2/4/8 byte element type, and memory spaces workgroup to global/descriptor. The returned token must be committed to exactly one kernel.async.group.
// %copy = kernel.async.tensor.store.from.lds %lds_tile to %global_tile using %desc {cache_scope = device, cache_temporal = non_temporal_writeback} : view<64x64xf32> to view<64x64xf32>, kernel.tensor.lds.descriptor -> kernel.async.token
LOOM_DEFINE_ISA(loom_kernel_async_tensor_store_from_lds_isa, LOOM_OP_KERNEL_ASYNC_TENSOR_STORE_FROM_LDS)
LOOM_DEFINE_OPERAND(loom_kernel_async_tensor_store_from_lds_source, 0)
LOOM_DEFINE_OPERAND(loom_kernel_async_tensor_store_from_lds_dest, 1)
LOOM_DEFINE_OPERAND(loom_kernel_async_tensor_store_from_lds_descriptor, 2)
LOOM_DEFINE_RESULT(loom_kernel_async_tensor_store_from_lds_token, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_tensor_store_from_lds_cache_scope, 0, loom_cache_scope_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_tensor_store_from_lds_cache_temporal, 1, loom_cache_temporal_t)
iree_status_t loom_kernel_async_tensor_store_from_lds_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t source,
    loom_may_consume loom_value_id_t dest,
    loom_may_consume loom_value_id_t descriptor,
    loom_cache_scope_t cache_scope,
    loom_cache_temporal_t cache_temporal,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_async_tensor_store_from_lds_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_ASYNC_CLUSTER_GATHER: Initiate a workgroup-cluster asynchronous load from a global-like source view into a workgroup/shared-memory destination view. The required i32 cluster_mask is a semantic participant set: bit N names flat cluster rank N, with x as the minor dimension. Source and destination must have the same static byte footprint, and that footprint must be exactly 1, 4, 8, or 16 bytes. Every named participant must execute the operation in the same dynamic order with corresponding lane-local source and destination addresses. Target lowering maps the participant set, addresses, and cache policy to the selected machine protocol. The returned token must be committed to exactly one kernel.async.group.
// %copy = kernel.async.cluster.gather %src to %lds using %mask {cache_scope = cluster, cache_temporal = high_temporal} : view<16xi8> to view<16xi8>, i32 -> kernel.async.token
LOOM_DEFINE_ISA(loom_kernel_async_cluster_gather_isa, LOOM_OP_KERNEL_ASYNC_CLUSTER_GATHER)
LOOM_DEFINE_OPERAND(loom_kernel_async_cluster_gather_source, 0)
LOOM_DEFINE_OPERAND(loom_kernel_async_cluster_gather_dest, 1)
LOOM_DEFINE_OPERAND(loom_kernel_async_cluster_gather_cluster_mask, 2)
LOOM_DEFINE_RESULT(loom_kernel_async_cluster_gather_token, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_cluster_gather_cache_scope, 0, loom_cache_scope_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_cluster_gather_cache_temporal, 1, loom_cache_temporal_t)
iree_status_t loom_kernel_async_cluster_gather_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t source,
    loom_may_consume loom_value_id_t dest,
    loom_may_consume loom_value_id_t cluster_mask,
    loom_cache_scope_t cache_scope,
    loom_cache_temporal_t cache_temporal,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_async_cluster_gather_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_ASYNC_CLUSTER_GATHER_MASK: Predicated form of kernel.async.cluster.gather. False predicates perform no source or destination access for the current invocation but still produce a completed token, preserving a uniform async group shape for tails and guarded tiles. The cluster_mask remains the semantic participant set and is distinct from the scalar i1 predicate.
// %copy = kernel.async.cluster.gather.mask %src to %lds using %mask, %in_bounds {cache_scope = workgroup, cache_temporal = regular} : view<4xi8> to view<4xi8>, i32, i1 -> kernel.async.token
LOOM_DEFINE_ISA(loom_kernel_async_cluster_gather_mask_isa, LOOM_OP_KERNEL_ASYNC_CLUSTER_GATHER_MASK)
LOOM_DEFINE_OPERAND(loom_kernel_async_cluster_gather_mask_source, 0)
LOOM_DEFINE_OPERAND(loom_kernel_async_cluster_gather_mask_dest, 1)
LOOM_DEFINE_OPERAND(loom_kernel_async_cluster_gather_mask_cluster_mask, 2)
LOOM_DEFINE_OPERAND(loom_kernel_async_cluster_gather_mask_predicate, 3)
LOOM_DEFINE_RESULT(loom_kernel_async_cluster_gather_mask_token, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_cluster_gather_mask_cache_scope, 0, loom_cache_scope_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_async_cluster_gather_mask_cache_temporal, 1, loom_cache_temporal_t)
iree_status_t loom_kernel_async_cluster_gather_mask_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t source,
    loom_may_consume loom_value_id_t dest,
    loom_may_consume loom_value_id_t cluster_mask,
    loom_may_consume loom_value_id_t predicate,
    loom_cache_scope_t cache_scope,
    loom_cache_temporal_t cache_temporal,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_async_cluster_gather_mask_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_WORKITEM_ID: Read one coordinate of the current invocation within its workgroup. The result is a logical index value, not a byte offset; target lowering decides whether the coordinate is carried in scalar, vector, or dedicated target registers.
// %tid = kernel.workitem.id<x> : index
LOOM_DEFINE_ISA(loom_kernel_workitem_id_isa, LOOM_OP_KERNEL_WORKITEM_ID)
LOOM_DEFINE_RESULT(loom_kernel_workitem_id_result, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_workitem_id_dimension, 0, loom_kernel_dimension_t)
iree_status_t loom_kernel_workitem_id_build(
    loom_builder_t* builder,
    loom_kernel_dimension_t dimension,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_workitem_id_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_WORKGROUP_ID: Read one coordinate of the current workgroup within the dispatch grid. The result is a logical index value; target lowering decides whether the coordinate is carried in scalar registers, ABI state, or target-specific builtin values.
// %bid = kernel.workgroup.id<x> : index
LOOM_DEFINE_ISA(loom_kernel_workgroup_id_isa, LOOM_OP_KERNEL_WORKGROUP_ID)
LOOM_DEFINE_RESULT(loom_kernel_workgroup_id_result, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_workgroup_id_dimension, 0, loom_kernel_dimension_t)
iree_status_t loom_kernel_workgroup_id_build(
    loom_builder_t* builder,
    loom_kernel_dimension_t dimension,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_workgroup_id_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_WORKGROUP_SIZE: Read the selected workgroup size dimension. A launch configuration contract can make this an exact fact; otherwise target facts bound the dynamic launch value.
// %size = kernel.workgroup.size<x> : index
LOOM_DEFINE_ISA(loom_kernel_workgroup_size_isa, LOOM_OP_KERNEL_WORKGROUP_SIZE)
LOOM_DEFINE_RESULT(loom_kernel_workgroup_size_result, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_workgroup_size_dimension, 0, loom_kernel_dimension_t)
iree_status_t loom_kernel_workgroup_size_build(
    loom_builder_t* builder,
    loom_kernel_dimension_t dimension,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_workgroup_size_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_WORKGROUP_COUNT: Read the dispatched workgroup count in one grid dimension.
// %count = kernel.workgroup.count<x> : index
LOOM_DEFINE_ISA(loom_kernel_workgroup_count_isa, LOOM_OP_KERNEL_WORKGROUP_COUNT)
LOOM_DEFINE_RESULT(loom_kernel_workgroup_count_result, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_workgroup_count_dimension, 0, loom_kernel_dimension_t)
iree_status_t loom_kernel_workgroup_count_build(
    loom_builder_t* builder,
    loom_kernel_dimension_t dimension,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_workgroup_count_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_WORKITEM_DISPATCH_ID: Read one coordinate of the current invocation in the whole dispatch. This is the logical coordinate formed from workgroup id, workgroup size, and workitem id; target lowering may materialize it directly or derive it from lower-level launch registers.
// %gid = kernel.workitem.dispatch.id<x> : index
LOOM_DEFINE_ISA(loom_kernel_workitem_dispatch_id_isa, LOOM_OP_KERNEL_WORKITEM_DISPATCH_ID)
LOOM_DEFINE_RESULT(loom_kernel_workitem_dispatch_id_result, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_workitem_dispatch_id_dimension, 0, loom_kernel_dimension_t)
iree_status_t loom_kernel_workitem_dispatch_id_build(
    loom_builder_t* builder,
    loom_kernel_dimension_t dimension,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_workitem_dispatch_id_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);
iree_status_t loom_kernel_workitem_dispatch_id_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_SUBGROUP_ID: Read the current subgroup coordinate within the workgroup.
// %sg = kernel.subgroup.id : index
LOOM_DEFINE_ISA(loom_kernel_subgroup_id_isa, LOOM_OP_KERNEL_SUBGROUP_ID)
LOOM_DEFINE_RESULT(loom_kernel_subgroup_id_result, 0)
iree_status_t loom_kernel_subgroup_id_build(
    loom_builder_t* builder,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_subgroup_id_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_SUBGROUP_COUNT: Read the number of subgroups in the current workgroup.
// %count = kernel.subgroup.count : index
LOOM_DEFINE_ISA(loom_kernel_subgroup_count_isa, LOOM_OP_KERNEL_SUBGROUP_COUNT)
LOOM_DEFINE_RESULT(loom_kernel_subgroup_count_result, 0)
iree_status_t loom_kernel_subgroup_count_build(
    loom_builder_t* builder,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_subgroup_count_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_SUBGROUP_SIZE: Read the execution width of the current subgroup. The width includes inactive lanes and may exceed the workgroup's invocation count.
// %size = kernel.subgroup.size : index
LOOM_DEFINE_ISA(loom_kernel_subgroup_size_isa, LOOM_OP_KERNEL_SUBGROUP_SIZE)
LOOM_DEFINE_RESULT(loom_kernel_subgroup_size_result, 0)
iree_status_t loom_kernel_subgroup_size_build(
    loom_builder_t* builder,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_subgroup_size_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_SUBGROUP_LANE_ID: Read the current invocation coordinate within its subgroup.
// %lane = kernel.subgroup.lane.id : index
LOOM_DEFINE_ISA(loom_kernel_subgroup_lane_id_isa, LOOM_OP_KERNEL_SUBGROUP_LANE_ID)
LOOM_DEFINE_RESULT(loom_kernel_subgroup_lane_id_result, 0)
iree_status_t loom_kernel_subgroup_lane_id_build(
    loom_builder_t* builder,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_subgroup_lane_id_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_SUBGROUP_SHUFFLE: Move a scalar or rank-1 vector value across lanes of the current subgroup. The result value has the same type as the input value, and the valid result reports whether the named source lane participated.
// %r, %valid = kernel.subgroup.shuffle<xor> %v, %offset, %width : f32, i32, i32
LOOM_DEFINE_ISA(loom_kernel_subgroup_shuffle_isa, LOOM_OP_KERNEL_SUBGROUP_SHUFFLE)
LOOM_DEFINE_OPERAND(loom_kernel_subgroup_shuffle_value, 0)
LOOM_DEFINE_OPERAND(loom_kernel_subgroup_shuffle_offset, 1)
LOOM_DEFINE_OPERAND(loom_kernel_subgroup_shuffle_width, 2)
LOOM_DEFINE_RESULT(loom_kernel_subgroup_shuffle_result, 0)
LOOM_DEFINE_RESULT(loom_kernel_subgroup_shuffle_valid, 1)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_subgroup_shuffle_mode, 0, loom_kernel_subgroup_shuffle_mode_t)
iree_status_t loom_kernel_subgroup_shuffle_build(
    loom_builder_t* builder,
    loom_kernel_subgroup_shuffle_mode_t mode,
    loom_value_id_t value,
    loom_value_id_t offset,
    loom_value_id_t width,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_subgroup_shuffle_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_SUBGROUP_BROADCAST: Broadcast a scalar or rank-1 vector value from one named subgroup lane.
// %r = kernel.subgroup.broadcast %v from %lane : f32, i32
LOOM_DEFINE_ISA(loom_kernel_subgroup_broadcast_isa, LOOM_OP_KERNEL_SUBGROUP_BROADCAST)
LOOM_DEFINE_OPERAND(loom_kernel_subgroup_broadcast_value, 0)
LOOM_DEFINE_OPERAND(loom_kernel_subgroup_broadcast_lane, 1)
LOOM_DEFINE_RESULT(loom_kernel_subgroup_broadcast_result, 0)
iree_status_t loom_kernel_subgroup_broadcast_build(
    loom_builder_t* builder,
    loom_value_id_t value,
    loom_value_id_t lane,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_subgroup_broadcast_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_kernel_subgroup_broadcast_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_SUBGROUP_BROADCAST_FIRST: Broadcast a scalar or rank-1 vector value from the first active subgroup lane.
// %r = kernel.subgroup.broadcast.first %v : f32
LOOM_DEFINE_ISA(loom_kernel_subgroup_broadcast_first_isa, LOOM_OP_KERNEL_SUBGROUP_BROADCAST_FIRST)
LOOM_DEFINE_OPERAND(loom_kernel_subgroup_broadcast_first_value, 0)
LOOM_DEFINE_RESULT(loom_kernel_subgroup_broadcast_first_result, 0)
iree_status_t loom_kernel_subgroup_broadcast_first_build(
    loom_builder_t* builder,
    loom_value_id_t value,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_subgroup_broadcast_first_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_kernel_subgroup_value_result_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_SUBGROUP_REDUCE: Reduce a scalar or rank-1 vector value across the current subgroup. Each active contribution participates once per component; association is unspecified. Floating sums and products default to native target arithmetic, which may change signed zeros, flush subnormals, or relax nonfinite handling. The optional preserve requirement instead evaluates each combine with the source format's arithmetic semantics. Neither mode promises serial-reference bits, reproducibility, or a correctly rounded real-number sum. Integer arithmetic and the selected floating-extremum kind keep their exact semantics.
// %sum = kernel.subgroup.reduce<addf> %v : f32
LOOM_DEFINE_ISA(loom_kernel_subgroup_reduce_isa, LOOM_OP_KERNEL_SUBGROUP_REDUCE)
LOOM_DEFINE_OPERAND(loom_kernel_subgroup_reduce_value, 0)
LOOM_DEFINE_RESULT(loom_kernel_subgroup_reduce_result, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_subgroup_reduce_kind, 0, loom_combining_kind_t)
LOOM_DEFINE_INSTANCE_FLAGS(loom_kernel_subgroup_reduce_math)
LOOM_DEFINE_ATTR_I64(loom_kernel_subgroup_reduce_cluster_size, 1)
LOOM_DEFINE_ATTR_I64(loom_kernel_subgroup_reduce_cluster_stride, 2)
enum loom_kernel_subgroup_reduce_build_flag_bits_e {
  LOOM_KERNEL_SUBGROUP_REDUCE_BUILD_FLAG_HAS_CLUSTER_SIZE = 1u << 0,
  LOOM_KERNEL_SUBGROUP_REDUCE_BUILD_FLAG_HAS_CLUSTER_STRIDE = 1u << 1,
};
typedef uint32_t loom_kernel_subgroup_reduce_build_flags_t;
iree_status_t loom_kernel_subgroup_reduce_build(
    loom_builder_t* builder,
    loom_kernel_subgroup_reduce_build_flags_t build_flags,
    loom_combining_kind_t kind,
    uint8_t instance_flags,
    loom_value_id_t value,
    loom_optional int64_t cluster_size,
    loom_optional int64_t cluster_stride,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_subgroup_reduce_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_kernel_subgroup_reduce_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_SUBGROUP_SCAN: Prefix-scan a scalar or rank-1 vector value across the current subgroup. Each active contribution participates once per component; association is unspecified. Floating sums and products default to native target arithmetic, which may change signed zeros, flush subnormals, or relax nonfinite handling. The optional preserve requirement instead evaluates each combine with the source format's arithmetic semantics. Neither mode promises serial-reference bits, reproducibility, or a correctly rounded real-number sum. Integer arithmetic and the selected floating-extremum kind keep their exact semantics.
// %prefix = kernel.subgroup.scan<addf> %v {mode = inclusive, direction = forward} : f32
LOOM_DEFINE_ISA(loom_kernel_subgroup_scan_isa, LOOM_OP_KERNEL_SUBGROUP_SCAN)
LOOM_DEFINE_OPERAND(loom_kernel_subgroup_scan_value, 0)
LOOM_DEFINE_RESULT(loom_kernel_subgroup_scan_result, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_subgroup_scan_kind, 0, loom_combining_kind_t)
LOOM_DEFINE_INSTANCE_FLAGS(loom_kernel_subgroup_scan_math)
LOOM_DEFINE_ATTR_I64(loom_kernel_subgroup_scan_cluster_size, 1)
LOOM_DEFINE_ATTR_I64(loom_kernel_subgroup_scan_cluster_stride, 2)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_subgroup_scan_mode, 3, loom_kernel_subgroup_scan_mode_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_subgroup_scan_direction, 4, loom_kernel_subgroup_scan_direction_t)
enum loom_kernel_subgroup_scan_build_flag_bits_e {
  LOOM_KERNEL_SUBGROUP_SCAN_BUILD_FLAG_HAS_CLUSTER_SIZE = 1u << 0,
  LOOM_KERNEL_SUBGROUP_SCAN_BUILD_FLAG_HAS_CLUSTER_STRIDE = 1u << 1,
};
typedef uint32_t loom_kernel_subgroup_scan_build_flags_t;
iree_status_t loom_kernel_subgroup_scan_build(
    loom_builder_t* builder,
    loom_kernel_subgroup_scan_build_flags_t build_flags,
    loom_combining_kind_t kind,
    uint8_t instance_flags,
    loom_value_id_t value,
    loom_optional int64_t cluster_size,
    loom_optional int64_t cluster_stride,
    loom_kernel_subgroup_scan_mode_t mode,
    loom_kernel_subgroup_scan_direction_t direction,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_scan_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_kernel_subgroup_scan_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_SUBGROUP_VOTE_ANY: Return true when any active subgroup lane has a true predicate.
// %any = kernel.subgroup.vote.any %p : i1
LOOM_DEFINE_ISA(loom_kernel_subgroup_vote_any_isa, LOOM_OP_KERNEL_SUBGROUP_VOTE_ANY)
LOOM_DEFINE_OPERAND(loom_kernel_subgroup_vote_any_predicate, 0)
LOOM_DEFINE_RESULT(loom_kernel_subgroup_vote_any_result, 0)
iree_status_t loom_kernel_subgroup_vote_any_build(
    loom_builder_t* builder,
    loom_value_id_t predicate,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_subgroup_vote_any_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_SUBGROUP_VOTE_ALL: Return true when all active subgroup lanes have a true predicate.
// %all = kernel.subgroup.vote.all %p : i1
LOOM_DEFINE_ISA(loom_kernel_subgroup_vote_all_isa, LOOM_OP_KERNEL_SUBGROUP_VOTE_ALL)
LOOM_DEFINE_OPERAND(loom_kernel_subgroup_vote_all_predicate, 0)
LOOM_DEFINE_RESULT(loom_kernel_subgroup_vote_all_result, 0)
iree_status_t loom_kernel_subgroup_vote_all_build(
    loom_builder_t* builder,
    loom_value_id_t predicate,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_subgroup_vote_all_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_SUBGROUP_VOTE_BALLOT: Return an integer mask of active subgroup lanes whose predicate is true.
// %mask = kernel.subgroup.vote.ballot %p : i1 -> i64
LOOM_DEFINE_ISA(loom_kernel_subgroup_vote_ballot_isa, LOOM_OP_KERNEL_SUBGROUP_VOTE_BALLOT)
LOOM_DEFINE_OPERAND(loom_kernel_subgroup_vote_ballot_predicate, 0)
LOOM_DEFINE_RESULT(loom_kernel_subgroup_vote_ballot_mask, 0)
iree_status_t loom_kernel_subgroup_vote_ballot_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t predicate,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_subgroup_vote_ballot_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_kernel_subgroup_mask_result_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_SUBGROUP_ACTIVE_MASK: Return an integer mask of the currently active subgroup lanes.
// %mask = kernel.subgroup.active.mask : i64
LOOM_DEFINE_ISA(loom_kernel_subgroup_active_mask_isa, LOOM_OP_KERNEL_SUBGROUP_ACTIVE_MASK)
LOOM_DEFINE_RESULT(loom_kernel_subgroup_active_mask_mask, 0)
iree_status_t loom_kernel_subgroup_active_mask_build(
    loom_builder_t* builder,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_subgroup_active_mask_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_kernel_subgroup_mask_result_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_SUBGROUP_MATCH_ANY: Return a lane mask of active subgroup invocations with the same scalar value.
// %mask = kernel.subgroup.match.any %v : i32 -> i64
LOOM_DEFINE_ISA(loom_kernel_subgroup_match_any_isa, LOOM_OP_KERNEL_SUBGROUP_MATCH_ANY)
LOOM_DEFINE_OPERAND(loom_kernel_subgroup_match_any_value, 0)
LOOM_DEFINE_RESULT(loom_kernel_subgroup_match_any_mask, 0)
iree_status_t loom_kernel_subgroup_match_any_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t value,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_subgroup_match_any_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_kernel_subgroup_mask_result_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_SUBGROUP_MATCH_ALL: Return a lane mask and predicate describing whether all active subgroup lanes hold the same scalar value.
// %mask, %all = kernel.subgroup.match.all %v : i32 -> i64, i1
LOOM_DEFINE_ISA(loom_kernel_subgroup_match_all_isa, LOOM_OP_KERNEL_SUBGROUP_MATCH_ALL)
LOOM_DEFINE_OPERAND(loom_kernel_subgroup_match_all_value, 0)
LOOM_DEFINE_RESULT(loom_kernel_subgroup_match_all_mask, 0)
LOOM_DEFINE_RESULT(loom_kernel_subgroup_match_all_all_equal, 1)
iree_status_t loom_kernel_subgroup_match_all_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t value,
    loom_type_t result_type,
    const loom_tied_result_t* tied_results,
    iree_host_size_t tied_result_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_subgroup_match_all_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_kernel_subgroup_match_all_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_WORKGROUP_REDUCE: Reduce one or more independent scalar or rank-1 vector payloads at one workgroup convergence point. Each result has the type of the operand in the same position. All payloads share the combining kind and math requirement; no combination occurs between payloads. Each active contribution participates once per component; association is unspecified. Floating sums and products default to native target arithmetic, which may change signed zeros, flush subnormals, or relax nonfinite handling. The optional preserve requirement instead evaluates each combine with the source format's arithmetic semantics. Neither mode promises serial-reference bits, reproducibility, or a correctly rounded real-number sum. Integer arithmetic and the selected floating-extremum kind keep their exact semantics.
// %sum = kernel.workgroup.reduce<addf> %v : f32
LOOM_DEFINE_ISA(loom_kernel_workgroup_reduce_isa, LOOM_OP_KERNEL_WORKGROUP_REDUCE)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_kernel_workgroup_reduce_values, 0)
LOOM_DEFINE_VARIADIC_RESULTS(loom_kernel_workgroup_reduce_results, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_workgroup_reduce_kind, 0, loom_combining_kind_t)
LOOM_DEFINE_INSTANCE_FLAGS(loom_kernel_workgroup_reduce_math)
iree_status_t loom_kernel_workgroup_reduce_build(
    loom_builder_t* builder,
    loom_combining_kind_t kind,
    uint8_t instance_flags,
    const loom_value_id_t* values,
    iree_host_size_t values_count,
    const loom_type_t* result_types,
    iree_host_size_t result_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_workgroup_reduce_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_kernel_workgroup_reduce_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_WORKGROUP_SCAN: Prefix-scan a scalar or rank-1 vector value across the current workgroup. Workitems are ordered by x + size_x * (y + size_y * z), independently of their physical subgroup or lane assignment. Forward scans use increasing order; reverse scans use decreasing order. Vector components scan independently. An exclusive scan's empty prefix has the combining kind's empty value, such as zero for addition or one for multiplication; that value is not an additional contribution to nonempty prefixes. Each active contribution participates once per component; association is unspecified. Floating sums and products default to native target arithmetic, which may change signed zeros, flush subnormals, or relax nonfinite handling. The optional preserve requirement instead evaluates each combine with the source format's arithmetic semantics. Neither mode promises serial-reference bits, reproducibility, or a correctly rounded real-number sum. Integer arithmetic and the selected floating-extremum kind keep their exact semantics.
// %prefix = kernel.workgroup.scan<addf> %v {direction = forward, mode = inclusive} : f32
LOOM_DEFINE_ISA(loom_kernel_workgroup_scan_isa, LOOM_OP_KERNEL_WORKGROUP_SCAN)
LOOM_DEFINE_OPERAND(loom_kernel_workgroup_scan_value, 0)
LOOM_DEFINE_RESULT(loom_kernel_workgroup_scan_result, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_workgroup_scan_kind, 0, loom_combining_kind_t)
LOOM_DEFINE_INSTANCE_FLAGS(loom_kernel_workgroup_scan_math)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_workgroup_scan_mode, 1, loom_kernel_workgroup_scan_mode_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_workgroup_scan_direction, 2, loom_kernel_workgroup_scan_direction_t)
iree_status_t loom_kernel_workgroup_scan_build(
    loom_builder_t* builder,
    loom_combining_kind_t kind,
    uint8_t instance_flags,
    loom_value_id_t value,
    loom_kernel_workgroup_scan_mode_t mode,
    loom_kernel_workgroup_scan_direction_t direction,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_scan_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_kernel_workgroup_scan_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_WORKGROUP_VOTE_ANY: Return true when any workgroup invocation has a true predicate.
// %any = kernel.workgroup.vote.any %p : i1
LOOM_DEFINE_ISA(loom_kernel_workgroup_vote_any_isa, LOOM_OP_KERNEL_WORKGROUP_VOTE_ANY)
LOOM_DEFINE_OPERAND(loom_kernel_workgroup_vote_any_predicate, 0)
LOOM_DEFINE_RESULT(loom_kernel_workgroup_vote_any_result, 0)
iree_status_t loom_kernel_workgroup_vote_any_build(
    loom_builder_t* builder,
    loom_value_id_t predicate,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_workgroup_vote_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_WORKGROUP_VOTE_ALL: Return true when all workgroup invocations have a true predicate.
// %all = kernel.workgroup.vote.all %p : i1
LOOM_DEFINE_ISA(loom_kernel_workgroup_vote_all_isa, LOOM_OP_KERNEL_WORKGROUP_VOTE_ALL)
LOOM_DEFINE_OPERAND(loom_kernel_workgroup_vote_all_predicate, 0)
LOOM_DEFINE_RESULT(loom_kernel_workgroup_vote_all_result, 0)
iree_status_t loom_kernel_workgroup_vote_all_build(
    loom_builder_t* builder,
    loom_value_id_t predicate,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_workgroup_vote_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_WORKGROUP_VOTE_COUNT: Count workgroup invocations with a true predicate.
// %count = kernel.workgroup.vote.count %p : i1 -> i32
LOOM_DEFINE_ISA(loom_kernel_workgroup_vote_count_isa, LOOM_OP_KERNEL_WORKGROUP_VOTE_COUNT)
LOOM_DEFINE_OPERAND(loom_kernel_workgroup_vote_count_predicate, 0)
LOOM_DEFINE_RESULT(loom_kernel_workgroup_vote_count_result, 0)
iree_status_t loom_kernel_workgroup_vote_count_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t predicate,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_workgroup_vote_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);
iree_status_t loom_kernel_workgroup_vote_count_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_ASSERT: Runtime assertion inside a dispatchable kernel. The condition is expected to be true; if it is false, target lowering must preserve runtime failure semantics through a trap/assert path or reject the kernel when assertions cannot be represented. This is not an optimization assume.
// kernel.assert %ok : i1
LOOM_DEFINE_ISA(loom_kernel_assert_isa, LOOM_OP_KERNEL_ASSERT)
LOOM_DEFINE_OPERAND(loom_kernel_assert_condition, 0)
LOOM_DEFINE_ATTR_STRING(loom_kernel_assert_message, 0)
enum loom_kernel_assert_build_flag_bits_e {
  LOOM_KERNEL_ASSERT_BUILD_FLAG_HAS_MESSAGE = 1u << 0,
};
typedef uint32_t loom_kernel_assert_build_flags_t;
iree_status_t loom_kernel_assert_build(
    loom_builder_t* builder,
    loom_kernel_assert_build_flags_t build_flags,
    loom_value_id_t condition,
    loom_optional loom_string_id_t message,
    loom_location_id_t location,
    loom_op_t** out_op);

// LOOM_OP_KERNEL_CLUSTER_ID: Read one coordinate of the current workgroup cluster within the dispatch cluster grid. The global workgroup coordinate in a dimension is cluster.id * cluster.size + cluster.workgroup.id.
// %cluster = kernel.cluster.id<x> : index
LOOM_DEFINE_ISA(loom_kernel_cluster_id_isa, LOOM_OP_KERNEL_CLUSTER_ID)
LOOM_DEFINE_RESULT(loom_kernel_cluster_id_result, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_cluster_id_dimension, 0, loom_kernel_dimension_t)
iree_status_t loom_kernel_cluster_id_build(
    loom_builder_t* builder,
    loom_kernel_dimension_t dimension,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_cluster_id_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);
iree_status_t loom_kernel_cluster_id_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_CLUSTER_WORKGROUP_ID: Read one coordinate of the current workgroup within its workgroup cluster. The coordinate is zero for an ordinary non-clustered launch.
// %local_cluster_id = kernel.cluster.workgroup.id<y> : index
LOOM_DEFINE_ISA(loom_kernel_cluster_workgroup_id_isa, LOOM_OP_KERNEL_CLUSTER_WORKGROUP_ID)
LOOM_DEFINE_RESULT(loom_kernel_cluster_workgroup_id_result, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_cluster_workgroup_id_dimension, 0, loom_kernel_dimension_t)
iree_status_t loom_kernel_cluster_workgroup_id_build(
    loom_builder_t* builder,
    loom_kernel_dimension_t dimension,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_cluster_workgroup_id_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);
iree_status_t loom_kernel_cluster_workgroup_id_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_CLUSTER_WORKGROUP_FLAT_ID: Read the row-major flat coordinate of the current workgroup within its workgroup cluster, with x as the minor dimension.
// %local_cluster_rank = kernel.cluster.workgroup.flat_id : index
LOOM_DEFINE_ISA(loom_kernel_cluster_workgroup_flat_id_isa, LOOM_OP_KERNEL_CLUSTER_WORKGROUP_FLAT_ID)
LOOM_DEFINE_RESULT(loom_kernel_cluster_workgroup_flat_id_result, 0)
iree_status_t loom_kernel_cluster_workgroup_flat_id_build(
    loom_builder_t* builder,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_cluster_workgroup_flat_id_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);
iree_status_t loom_kernel_cluster_workgroup_flat_id_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_CLUSTER_SIZE: Read the selected workgroup-cluster extent. An ordinary non-clustered launch has extent one in every dimension.
// %cluster_size = kernel.cluster.size<y> : index
LOOM_DEFINE_ISA(loom_kernel_cluster_size_isa, LOOM_OP_KERNEL_CLUSTER_SIZE)
LOOM_DEFINE_RESULT(loom_kernel_cluster_size_result, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_cluster_size_dimension, 0, loom_kernel_dimension_t)
iree_status_t loom_kernel_cluster_size_build(
    loom_builder_t* builder,
    loom_kernel_dimension_t dimension,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_cluster_size_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);
iree_status_t loom_kernel_cluster_size_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_CLUSTER_COUNT: Read the number of workgroup clusters in one dispatch dimension. This is the exact quotient of workgroup.count by cluster.size.
// %cluster_count = kernel.cluster.count<y> : index
LOOM_DEFINE_ISA(loom_kernel_cluster_count_isa, LOOM_OP_KERNEL_CLUSTER_COUNT)
LOOM_DEFINE_RESULT(loom_kernel_cluster_count_result, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_cluster_count_dimension, 0, loom_kernel_dimension_t)
iree_status_t loom_kernel_cluster_count_build(
    loom_builder_t* builder,
    loom_kernel_dimension_t dimension,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_cluster_count_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);
iree_status_t loom_kernel_cluster_count_facts(
    loom_fact_context_t* context,
    const loom_module_t* module, const loom_op_t* op,
    const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// LOOM_OP_KERNEL_DECL: Bodyless declaration of a dispatchable kernel. The first signature declares workload values consumed by launch configuration and the launch signature declares the device ABI.
// kernel.decl @scale_i32_buffer(%element_count: index) launch(%element_count: index, %input: buffer, %output: buffer)
LOOM_DEFINE_ISA(loom_kernel_decl_isa, LOOM_OP_KERNEL_DECL)
LOOM_DEFINE_SEGMENTED_OPERANDS(loom_kernel_decl_workloads, 0)
LOOM_DEFINE_SEGMENTED_OPERANDS(loom_kernel_decl_args, 1)
LOOM_DEFINE_ATTR_SYMBOL(loom_kernel_decl_callee, 0)
LOOM_DEFINE_ATTR_SYMBOL(loom_kernel_decl_target, 1)
LOOM_DEFINE_ATTR_STRING(loom_kernel_decl_export_symbol, 2)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_decl_export_linkage, 3, loom_target_linkage_t)
LOOM_DEFINE_ATTR_PREDICATE_LIST(loom_kernel_decl_predicates, 4)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_decl_retain, 5, loom_kernel_retain_t)
LOOM_DEFINE_ATTR_PARAMETERIZED_ARRAY(loom_kernel_decl_requires, 6)
enum loom_kernel_decl_build_flag_bits_e {
  LOOM_KERNEL_DECL_BUILD_FLAG_HAS_RETAIN = 1u << 0,
  LOOM_KERNEL_DECL_BUILD_FLAG_HAS_TARGET = 1u << 1,
  LOOM_KERNEL_DECL_BUILD_FLAG_HAS_EXPORT_SYMBOL = 1u << 2,
  LOOM_KERNEL_DECL_BUILD_FLAG_HAS_EXPORT_LINKAGE = 1u << 3,
  LOOM_KERNEL_DECL_BUILD_FLAG_HAS_REQUIRES = 1u << 4,
  LOOM_KERNEL_DECL_BUILD_FLAG_HAS_PREDICATES = 1u << 5,
};
typedef uint32_t loom_kernel_decl_build_flags_t;
iree_status_t loom_kernel_decl_build(
    loom_builder_t* builder,
    loom_kernel_decl_build_flags_t build_flags,
    loom_optional uint8_t retain,
    loom_optional loom_symbol_ref_t target,
    loom_optional loom_string_id_t export_symbol,
    loom_optional uint8_t export_linkage,
    loom_symbol_ref_t callee,
    const loom_type_t* workloads_types,
    iree_host_size_t workloads_types_count,
    loom_optional loom_parameterized_attr_array_t requires_,
    const loom_type_t* args_types,
    iree_host_size_t args_types_count,
    loom_optional const loom_predicate_t* predicates,
    iree_host_size_t predicates_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_decl_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_ENTRY_DECL: Bodyless declaration of an executable kernel entry. The declaration owns the device ABI but has no workload-to-workgroup configuration contract, execution geometry, or implementation body.
// kernel.entry.decl @fill(%count: index, %output: buffer)
LOOM_DEFINE_ISA(loom_kernel_entry_decl_isa, LOOM_OP_KERNEL_ENTRY_DECL)
LOOM_DEFINE_VARIADIC_OPERANDS(loom_kernel_entry_decl_args, 0)
LOOM_DEFINE_ATTR_SYMBOL(loom_kernel_entry_decl_callee, 0)
LOOM_DEFINE_ATTR_SYMBOL(loom_kernel_entry_decl_target, 1)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_entry_decl_retain, 2, loom_kernel_retain_t)
LOOM_DEFINE_ATTR_PARAMETERIZED_ARRAY(loom_kernel_entry_decl_requires, 3)
enum loom_kernel_entry_decl_build_flag_bits_e {
  LOOM_KERNEL_ENTRY_DECL_BUILD_FLAG_HAS_RETAIN = 1u << 0,
  LOOM_KERNEL_ENTRY_DECL_BUILD_FLAG_HAS_TARGET = 1u << 1,
  LOOM_KERNEL_ENTRY_DECL_BUILD_FLAG_HAS_REQUIRES = 1u << 2,
};
typedef uint32_t loom_kernel_entry_decl_build_flags_t;
iree_status_t loom_kernel_entry_decl_build(
    loom_builder_t* builder,
    loom_kernel_entry_decl_build_flags_t build_flags,
    loom_optional uint8_t retain,
    loom_optional loom_symbol_ref_t target,
    loom_symbol_ref_t callee,
    const loom_type_t* arg_types,
    iree_host_size_t arg_types_count,
    loom_optional loom_parameterized_attr_array_t requires_,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_entry_decl_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_LAUNCH: Launch a kernel or issue a kernel-scoped pipeline with explicit configuration and device-ABI operands. Workloads configure a kernel launch; for a pipeline they supply the leading specialization arguments.
// kernel.launch @fill[%count](%count, %output) : [index](index, buffer)
LOOM_DEFINE_ISA(loom_kernel_launch_isa, LOOM_OP_KERNEL_LAUNCH)
LOOM_DEFINE_SEGMENTED_OPERANDS(loom_kernel_launch_workloads, 0)
LOOM_DEFINE_SEGMENTED_OPERANDS(loom_kernel_launch_arguments, 1)
LOOM_DEFINE_ATTR_SYMBOL(loom_kernel_launch_callee, 0)
iree_status_t loom_kernel_launch_build(
    loom_builder_t* builder,
    loom_symbol_ref_t callee,
    const loom_value_id_t* workloads,
    iree_host_size_t workloads_count,
    const loom_value_id_t* arguments,
    iree_host_size_t arguments_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_launch_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_DISPATCH: Dispatch a resolved kernel.entry.decl with exact workgroup counts and device-ABI operands. Configured kernel.def and kernel.decl symbols are invoked with kernel.launch instead. Counts are one to three index values or one dense view<3xi32> for indirect dispatch. An optional XYZ workgroup size overrides the executable entry default for targets supporting dispatch-time workgroup sizes.
// kernel.dispatch @fill[%count](%count, %output) : [index](index, buffer)
LOOM_DEFINE_ISA(loom_kernel_dispatch_isa, LOOM_OP_KERNEL_DISPATCH)
LOOM_DEFINE_SEGMENTED_OPERANDS(loom_kernel_dispatch_workgroup_counts, 0)
LOOM_DEFINE_SEGMENTED_OPERANDS(loom_kernel_dispatch_arguments, 1)
LOOM_DEFINE_SEGMENTED_OPERANDS(loom_kernel_dispatch_workgroup_size, 2)
LOOM_DEFINE_ATTR_SYMBOL(loom_kernel_dispatch_callee, 0)
iree_status_t loom_kernel_dispatch_build(
    loom_builder_t* builder,
    loom_symbol_ref_t callee,
    const loom_value_id_t* workgroup_counts,
    iree_host_size_t workgroup_counts_count,
    const loom_value_id_t* arguments,
    iree_host_size_t arguments_count,
    const loom_value_id_t* workgroup_size,
    iree_host_size_t workgroup_size_count,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_dispatch_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_LAUNCH_YIELD: Terminate a structured kernel launch schedule region.
// kernel.launch.yield
LOOM_DEFINE_ISA(loom_kernel_launch_yield_isa, LOOM_OP_KERNEL_LAUNCH_YIELD)
iree_status_t loom_kernel_launch_yield_build(
    loom_builder_t* builder,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_launch_yield_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_LAUNCH_SERIAL: Order each child launch schedule after the preceding child completes.
// kernel.launch.serial {
//   kernel.launch.yield
// }
LOOM_DEFINE_ISA(loom_kernel_launch_serial_isa, LOOM_OP_KERNEL_LAUNCH_SERIAL)
LOOM_DEFINE_REGION(loom_kernel_launch_serial_body, 0)
iree_status_t loom_kernel_launch_serial_build(
    loom_builder_t* builder,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_command_schedule_canonicalize(loom_op_t* op, loom_rewriter_t* rewriter);
iree_status_t loom_kernel_launch_schedule_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_LAUNCH_CONCURRENT: Run child launch schedules without dependency edges between siblings and join them on exit.
// kernel.launch.concurrent {
//   kernel.launch.yield
// }
LOOM_DEFINE_ISA(loom_kernel_launch_concurrent_isa, LOOM_OP_KERNEL_LAUNCH_CONCURRENT)
LOOM_DEFINE_REGION(loom_kernel_launch_concurrent_body, 0)
iree_status_t loom_kernel_launch_concurrent_build(
    loom_builder_t* builder,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_launch_schedule_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_BARRIER_ARRIVE: Arrive at a split execution barrier and begin its memory-ordering lifetime. Release ordering is applied at arrival; acquire ordering is completed by the unique kernel.barrier.wait consuming the returned phase. Every participant in the execution scope must execute matching dynamic arrive and wait instances. The interval may contain ordinary per-invocation work and pure calls. Other convergent operations, barriers, and impure calls must remain outside the interval.
// %phase = kernel.barrier.arrive<workgroup> scope(workgroup) ordering(acq_rel) -> kernel.barrier.phase
LOOM_DEFINE_ISA(loom_kernel_barrier_arrive_isa, LOOM_OP_KERNEL_BARRIER_ARRIVE)
LOOM_DEFINE_RESULT(loom_kernel_barrier_arrive_phase, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_barrier_arrive_memory_space, 0, loom_value_fact_memory_space_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_barrier_arrive_ordering, 1, loom_atomic_ordering_t)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_barrier_arrive_scope, 2, loom_atomic_scope_t)
iree_status_t loom_kernel_barrier_arrive_build(
    loom_builder_t* builder,
    loom_value_fact_memory_space_t memory_space,
    loom_atomic_scope_t scope,
    loom_atomic_ordering_t ordering,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_barrier_arrive_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_BARRIER_WAIT: Wait for every participant in a split-barrier phase to arrive and complete the acquire portion of that phase's memory ordering. The operand must be the unique use of a kernel.barrier.arrive result.
// kernel.barrier.wait %phase : kernel.barrier.phase
LOOM_DEFINE_ISA(loom_kernel_barrier_wait_isa, LOOM_OP_KERNEL_BARRIER_WAIT)
LOOM_DEFINE_OPERAND(loom_kernel_barrier_wait_phase, 0)
iree_status_t loom_kernel_barrier_wait_build(
    loom_builder_t* builder,
    loom_value_id_t phase,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_barrier_wait_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_BVH_INTERSECT_RAY: Intersect a ray with a single BVH4 box or triangle node in global memory using hardware ray-tracing acceleration (e.g., AMDGPU RDNA 3, RDNA 3.5, and RDNA 4 image_bvh[64]_intersect_ray). Both 32-bit (i32) and 64-bit (i64) node_ptr values are buffer-relative encoded node pointers ((byte_offset >> 3) | node_type) anchored to the 256-byte-aligned bvh buffer base; i64 selects 64-bit node addressing (supporting >32 GiB BVHs and optional high-bit pointer flags). Returns four i32 lanes containing sorted child pointers for box nodes or intersection parameters for triangle nodes.
// %hit = kernel.bvh.intersect.ray %bvh, %node, %tmax, %orig, %dir, %inv_dir : buffer, i64, f32, vector<3xf32>, vector<3xf32>, vector<3xf32> -> vector<4xi32>
LOOM_DEFINE_ISA(loom_kernel_bvh_intersect_ray_isa, LOOM_OP_KERNEL_BVH_INTERSECT_RAY)
LOOM_DEFINE_OPERAND(loom_kernel_bvh_intersect_ray_bvh, 0)
LOOM_DEFINE_OPERAND(loom_kernel_bvh_intersect_ray_node_ptr, 1)
LOOM_DEFINE_OPERAND(loom_kernel_bvh_intersect_ray_ray_extent, 2)
LOOM_DEFINE_OPERAND(loom_kernel_bvh_intersect_ray_ray_origin, 3)
LOOM_DEFINE_OPERAND(loom_kernel_bvh_intersect_ray_ray_dir, 4)
LOOM_DEFINE_OPERAND(loom_kernel_bvh_intersect_ray_ray_inv_dir, 5)
LOOM_DEFINE_RESULT(loom_kernel_bvh_intersect_ray_result, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_bvh_intersect_ray_box_sort, 0, loom_kernel_box_sort_t)
LOOM_DEFINE_ATTR_BOOL(loom_kernel_bvh_intersect_ray_pointer_flags, 1)
LOOM_DEFINE_ATTR_BOOL(loom_kernel_bvh_intersect_ray_triangle_return_mode, 2)
enum loom_kernel_bvh_intersect_ray_build_flag_bits_e {
  LOOM_KERNEL_BVH_INTERSECT_RAY_BUILD_FLAG_HAS_BOX_SORT = 1u << 0,
  LOOM_KERNEL_BVH_INTERSECT_RAY_BUILD_FLAG_HAS_POINTER_FLAGS = 1u << 1,
  LOOM_KERNEL_BVH_INTERSECT_RAY_BUILD_FLAG_HAS_TRIANGLE_RETURN_MODE = 1u << 2,
};
typedef uint32_t loom_kernel_bvh_intersect_ray_build_flags_t;
iree_status_t loom_kernel_bvh_intersect_ray_build(
    loom_builder_t* builder,
    loom_kernel_bvh_intersect_ray_build_flags_t build_flags,
    loom_may_consume loom_value_id_t bvh,
    loom_may_consume loom_value_id_t node_ptr,
    loom_may_consume loom_value_id_t ray_extent,
    loom_may_consume loom_value_id_t ray_origin,
    loom_may_consume loom_value_id_t ray_dir,
    loom_may_consume loom_value_id_t ray_inv_dir,
    loom_optional uint8_t box_sort,
    loom_optional bool pointer_flags,
    loom_optional bool triangle_return_mode,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_bvh_intersect_ray_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_BVH8_INTERSECT_RAY: Intersect a ray with a single 8-wide BVH8 node in global memory using RDNA 4 dual-engine hardware ray-tracing acceleration (image_bvh8_intersect_ray). Returns ten i32 lanes of hardware intersection output.
// %hit = kernel.bvh8.intersect.ray %bvh, %node, %tmax, %mask, %orig, %dir : buffer, i32, f32, i32, vector<3xf32>, vector<3xf32> -> vector<10xi32>
LOOM_DEFINE_ISA(loom_kernel_bvh8_intersect_ray_isa, LOOM_OP_KERNEL_BVH8_INTERSECT_RAY)
LOOM_DEFINE_OPERAND(loom_kernel_bvh8_intersect_ray_bvh, 0)
LOOM_DEFINE_OPERAND(loom_kernel_bvh8_intersect_ray_node_ptr, 1)
LOOM_DEFINE_OPERAND(loom_kernel_bvh8_intersect_ray_ray_extent, 2)
LOOM_DEFINE_OPERAND(loom_kernel_bvh8_intersect_ray_instance_mask, 3)
LOOM_DEFINE_OPERAND(loom_kernel_bvh8_intersect_ray_ray_origin, 4)
LOOM_DEFINE_OPERAND(loom_kernel_bvh8_intersect_ray_ray_dir, 5)
LOOM_DEFINE_RESULT(loom_kernel_bvh8_intersect_ray_result, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_bvh8_intersect_ray_box_sort, 0, loom_kernel_box_sort_t)
LOOM_DEFINE_ATTR_BOOL(loom_kernel_bvh8_intersect_ray_sort_triangles_first, 1)
LOOM_DEFINE_ATTR_BOOL(loom_kernel_bvh8_intersect_ray_wide_sort, 2)
LOOM_DEFINE_ATTR_BOOL(loom_kernel_bvh8_intersect_ray_compressed_format, 3)
enum loom_kernel_bvh8_intersect_ray_build_flag_bits_e {
  LOOM_KERNEL_BVH8_INTERSECT_RAY_BUILD_FLAG_HAS_BOX_SORT = 1u << 0,
  LOOM_KERNEL_BVH8_INTERSECT_RAY_BUILD_FLAG_HAS_SORT_TRIANGLES_FIRST = 1u << 1,
  LOOM_KERNEL_BVH8_INTERSECT_RAY_BUILD_FLAG_HAS_WIDE_SORT = 1u << 2,
  LOOM_KERNEL_BVH8_INTERSECT_RAY_BUILD_FLAG_HAS_COMPRESSED_FORMAT = 1u << 3,
};
typedef uint32_t loom_kernel_bvh8_intersect_ray_build_flags_t;
iree_status_t loom_kernel_bvh8_intersect_ray_build(
    loom_builder_t* builder,
    loom_kernel_bvh8_intersect_ray_build_flags_t build_flags,
    loom_may_consume loom_value_id_t bvh,
    loom_may_consume loom_value_id_t node_ptr,
    loom_may_consume loom_value_id_t ray_extent,
    loom_may_consume loom_value_id_t instance_mask,
    loom_may_consume loom_value_id_t ray_origin,
    loom_may_consume loom_value_id_t ray_dir,
    loom_optional uint8_t box_sort,
    loom_optional bool sort_triangles_first,
    loom_optional bool wide_sort,
    loom_optional bool compressed_format,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_bvh8_intersect_ray_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_BVH_DUAL_INTERSECT_RAY: Intersect a ray simultaneously with two QBVH (BVH4) nodes in global memory using RDNA 4 dual-engine hardware ray-tracing acceleration (image_bvh_dual_intersect_ray). Returns ten i32 lanes of hardware intersection output.
// %hit = kernel.bvh.dual.intersect.ray %bvh, %nodes, %tmax, %mask, %orig, %dir : buffer, vector<2xi32>, f32, i32, vector<3xf32>, vector<3xf32> -> vector<10xi32>
LOOM_DEFINE_ISA(loom_kernel_bvh_dual_intersect_ray_isa, LOOM_OP_KERNEL_BVH_DUAL_INTERSECT_RAY)
LOOM_DEFINE_OPERAND(loom_kernel_bvh_dual_intersect_ray_bvh, 0)
LOOM_DEFINE_OPERAND(loom_kernel_bvh_dual_intersect_ray_node_ptrs, 1)
LOOM_DEFINE_OPERAND(loom_kernel_bvh_dual_intersect_ray_ray_extent, 2)
LOOM_DEFINE_OPERAND(loom_kernel_bvh_dual_intersect_ray_instance_mask, 3)
LOOM_DEFINE_OPERAND(loom_kernel_bvh_dual_intersect_ray_ray_origin, 4)
LOOM_DEFINE_OPERAND(loom_kernel_bvh_dual_intersect_ray_ray_dir, 5)
LOOM_DEFINE_RESULT(loom_kernel_bvh_dual_intersect_ray_result, 0)
LOOM_DEFINE_ATTR_ENUM_TYPED(loom_kernel_bvh_dual_intersect_ray_box_sort, 0, loom_kernel_box_sort_t)
LOOM_DEFINE_ATTR_BOOL(loom_kernel_bvh_dual_intersect_ray_sort_triangles_first, 1)
LOOM_DEFINE_ATTR_BOOL(loom_kernel_bvh_dual_intersect_ray_wide_sort, 2)
LOOM_DEFINE_ATTR_BOOL(loom_kernel_bvh_dual_intersect_ray_compressed_format, 3)
enum loom_kernel_bvh_dual_intersect_ray_build_flag_bits_e {
  LOOM_KERNEL_BVH_DUAL_INTERSECT_RAY_BUILD_FLAG_HAS_BOX_SORT = 1u << 0,
  LOOM_KERNEL_BVH_DUAL_INTERSECT_RAY_BUILD_FLAG_HAS_SORT_TRIANGLES_FIRST = 1u << 1,
  LOOM_KERNEL_BVH_DUAL_INTERSECT_RAY_BUILD_FLAG_HAS_WIDE_SORT = 1u << 2,
  LOOM_KERNEL_BVH_DUAL_INTERSECT_RAY_BUILD_FLAG_HAS_COMPRESSED_FORMAT = 1u << 3,
};
typedef uint32_t loom_kernel_bvh_dual_intersect_ray_build_flags_t;
iree_status_t loom_kernel_bvh_dual_intersect_ray_build(
    loom_builder_t* builder,
    loom_kernel_bvh_dual_intersect_ray_build_flags_t build_flags,
    loom_may_consume loom_value_id_t bvh,
    loom_may_consume loom_value_id_t node_ptrs,
    loom_may_consume loom_value_id_t ray_extent,
    loom_may_consume loom_value_id_t instance_mask,
    loom_may_consume loom_value_id_t ray_origin,
    loom_may_consume loom_value_id_t ray_dir,
    loom_optional uint8_t box_sort,
    loom_optional bool sort_triangles_first,
    loom_optional bool wide_sort,
    loom_optional bool compressed_format,
    loom_type_t result_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_bvh_dual_intersect_ray_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// LOOM_OP_KERNEL_BVH_STACK_PUSH_POP: Push up to 4 or 8 BVH child nodes onto a per-lane LDS traversal stack and pop the next 1 or 2 nodes to visit in a single hardware DS instruction (RDNA 3/3.5 ds_bvh_stack_rtn_b32; RDNA 4 ds_bvh_stack_push4_pop1_rtn_b32, ds_bvh_stack_push8_pop1_rtn_b32, ds_bvh_stack_push8_pop2_rtn_b64). Returns (popped, next_stack_ptr).
// %node, %sp1 = kernel.bvh.stack.push.pop %stack, %sp0, %off, %children {stack_limit = 64} : buffer, i32, i32, vector<4xi32> -> i32, i32
LOOM_DEFINE_ISA(loom_kernel_bvh_stack_push_pop_isa, LOOM_OP_KERNEL_BVH_STACK_PUSH_POP)
LOOM_DEFINE_OPERAND(loom_kernel_bvh_stack_push_pop_stack, 0)
LOOM_DEFINE_OPERAND(loom_kernel_bvh_stack_push_pop_stack_ptr, 1)
LOOM_DEFINE_OPERAND(loom_kernel_bvh_stack_push_pop_node_offset, 2)
LOOM_DEFINE_OPERAND(loom_kernel_bvh_stack_push_pop_children, 3)
LOOM_DEFINE_RESULT(loom_kernel_bvh_stack_push_pop_popped, 0)
LOOM_DEFINE_RESULT(loom_kernel_bvh_stack_push_pop_next_stack_ptr, 1)
LOOM_DEFINE_ATTR_I64(loom_kernel_bvh_stack_push_pop_stack_limit, 0)
iree_status_t loom_kernel_bvh_stack_push_pop_build(
    loom_builder_t* builder,
    loom_may_consume loom_value_id_t stack,
    loom_may_consume loom_value_id_t stack_ptr,
    loom_may_consume loom_value_id_t node_offset,
    loom_may_consume loom_value_id_t children,
    int64_t stack_limit,
    loom_type_t popped_type,
    loom_type_t next_stack_ptr_type,
    loom_location_id_t location,
    loom_op_t** out_op);
iree_status_t loom_kernel_bvh_stack_push_pop_verify(
    const loom_module_t* module, const loom_op_t* op,
    iree_diagnostic_emitter_t emitter);

// Returns the vtable array for the kernel dialect.
const loom_op_vtable_t* const* loom_kernel_dialect_vtables(
    iree_host_size_t* out_count);

// Returns the dense semantic metadata array for the kernel dialect.
const loom_op_semantics_t* loom_kernel_dialect_op_semantics(
    iree_host_size_t* out_count);

// Returns semantic metadata for a kernel op kind, or empty metadata.
loom_op_semantics_t loom_kernel_op_semantics(
    loom_op_kind_t kind);

#ifdef __cplusplus
}
#endif

// Additional named attribute helpers are generated with this dialect.
#include "loom/ops/kernel/ops.inc"

#endif  // LOOM_OPS_KERNEL_OPS_H_
