// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <stddef.h>
#include <stdint.h>

#include "loom/codegen/low/source_memory_plan.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/global/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/sanitizer/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/target/arch/amdgpu/contracts/arithmetic.h"
#include "loom/target/arch/amdgpu/contracts/arithmetic_lower_rules.h"
#include "loom/target/arch/amdgpu/contracts/async.h"
#include "loom/target/arch/amdgpu/contracts/async_lower_rules.h"
#include "loom/target/arch/amdgpu/contracts/buffer.h"
#include "loom/target/arch/amdgpu/contracts/buffer_lower_rules.h"
#include "loom/target/arch/amdgpu/contracts/compare.h"
#include "loom/target/arch/amdgpu/contracts/compare_lower_rules.h"
#include "loom/target/arch/amdgpu/contracts/config.h"
#include "loom/target/arch/amdgpu/contracts/config_lower_rules.h"
#include "loom/target/arch/amdgpu/contracts/dot.h"
#include "loom/target/arch/amdgpu/contracts/dot_lower_rules.h"
#include "loom/target/arch/amdgpu/contracts/integer.h"
#include "loom/target/arch/amdgpu/contracts/integer_lower_rules.h"
#include "loom/target/arch/amdgpu/contracts/matrix.h"
#include "loom/target/arch/amdgpu/contracts/reduce.h"
#include "loom/target/arch/amdgpu/contracts/reduce_lower_rules.h"
#include "loom/target/arch/amdgpu/contracts/sanitizer.h"
#include "loom/target/arch/amdgpu/contracts/sanitizer_lower_rules.h"
#include "loom/target/arch/amdgpu/contracts/view.h"
#include "loom/target/arch/amdgpu/contracts/view_lower_rules.h"
#include "loom/target/arch/amdgpu/descriptors/lower_capabilities.h"
#include "loom/target/arch/amdgpu/error_catalog.h"
#include "loom/target/arch/amdgpu/lower/abi.h"
#include "loom/target/arch/amdgpu/lower/address_realization.h"
#include "loom/target/arch/amdgpu/lower/arithmetic.h"
#include "loom/target/arch/amdgpu/lower/async.h"
#include "loom/target/arch/amdgpu/lower/bitpack.h"
#include "loom/target/arch/amdgpu/lower/buffer.h"
#include "loom/target/arch/amdgpu/lower/buffer_descriptor.h"
#include "loom/target/arch/amdgpu/lower/bvh.h"
#include "loom/target/arch/amdgpu/lower/collective_payload.h"
#include "loom/target/arch/amdgpu/lower/compare.h"
#include "loom/target/arch/amdgpu/lower/constants.h"
#include "loom/target/arch/amdgpu/lower/control.h"
#include "loom/target/arch/amdgpu/lower/control_operands.h"
#include "loom/target/arch/amdgpu/lower/dot.h"
#include "loom/target/arch/amdgpu/lower/emit.h"
#include "loom/target/arch/amdgpu/lower/encoding/vector_conversion.h"
#include "loom/target/arch/amdgpu/lower/fragment_memory/emit.h"
#include "loom/target/arch/amdgpu/lower/fragment_memory/packet.h"
#include "loom/target/arch/amdgpu/lower/fragment_memory/plan.h"
#include "loom/target/arch/amdgpu/lower/kinds.h"
#include "loom/target/arch/amdgpu/lower/legality.h"
#include "loom/target/arch/amdgpu/lower/mask.h"
#include "loom/target/arch/amdgpu/lower/matrix.h"
#include "loom/target/arch/amdgpu/lower/matrix_fragment_repack.h"
#include "loom/target/arch/amdgpu/lower/memory.h"
#include "loom/target/arch/amdgpu/lower/memory_ordering.h"
#include "loom/target/arch/amdgpu/lower/memory_report.h"
#include "loom/target/arch/amdgpu/lower/preamble.h"
#include "loom/target/arch/amdgpu/lower/sanitizer.h"
#include "loom/target/arch/amdgpu/lower/sanitizer_race.h"
#include "loom/target/arch/amdgpu/lower/source_representation.h"
#include "loom/target/arch/amdgpu/lower/structural.h"
#include "loom/target/arch/amdgpu/lower/subgroup.h"
#include "loom/target/arch/amdgpu/lower/sync.h"
#include "loom/target/arch/amdgpu/lower/table.h"
#include "loom/target/arch/amdgpu/lower/types.h"
#include "loom/target/arch/amdgpu/lower/value/bit_count.h"
#include "loom/target/arch/amdgpu/lower/value/integer64.h"
#include "loom/target/arch/amdgpu/lower/value/integer_division_dispatch.h"
#include "loom/target/arch/amdgpu/lower/value/scalar_conversion.h"
#include "loom/target/arch/amdgpu/lower/value/storage.h"
#include "loom/target/arch/amdgpu/lower/value/vector_construct.h"
#include "loom/target/arch/amdgpu/lower/value/vector_conversion.h"
#include "loom/target/arch/amdgpu/lower/value/vector_transform.h"
#include "loom/target/arch/amdgpu/lower/workgroup.h"
#include "loom/target/arch/amdgpu/target_info_defs.h"
#include "loom/target/contract.h"

typedef struct loom_amdgpu_lower_dispatch_row_t
    loom_amdgpu_lower_dispatch_row_t;

typedef iree_status_t (*loom_amdgpu_lower_select_fn_t)(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_lower_dispatch_row_t* row,
    loom_low_lower_plan_t* out_plan);

typedef iree_status_t (*loom_amdgpu_lower_emit_fn_t)(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_lower_dispatch_row_t* row, loom_low_lower_plan_t plan);

typedef iree_status_t (*loom_amdgpu_lower_verify_fn_t)(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled);

typedef uint8_t loom_amdgpu_storage_policy_t;
typedef uint8_t loom_amdgpu_preselect_policy_t;
typedef uint8_t loom_amdgpu_report_kind_t;
typedef uint8_t loom_amdgpu_lower_policy_bits_t;

enum loom_amdgpu_storage_policy_e {
  // Keep every source operand available, including variable-length payloads.
  LOOM_AMDGPU_STORAGE_SOURCE_OPERANDS = 0,
  // Selected value-lowering plans own their source operand demand policy.
  LOOM_AMDGPU_STORAGE_VALUE_PLAN = 1,
  // Vector register-map plans own their mapped source-value demand policy.
  LOOM_AMDGPU_STORAGE_VECTOR_REGISTER_MAP_PLAN = 2,
  // Target plan data starts with row-declared source values.
  LOOM_AMDGPU_STORAGE_PLAN_LEADING_SOURCES = 3,
  // Memory access plans own their source operand demand policy.
  LOOM_AMDGPU_STORAGE_MEMORY_PLAN = 4,
  // Atomic plans own their source operand demand policy.
  LOOM_AMDGPU_STORAGE_ATOMIC = 5,
  // Prefetch plans own their source operand demand policy.
  LOOM_AMDGPU_STORAGE_PREFETCH = 6,
  // Fragment memory plans own their source operand demand policy.
  LOOM_AMDGPU_STORAGE_FRAGMENT_MEMORY = 7,
  // Subgroup broadcast plans own their source operand demand policy.
  LOOM_AMDGPU_STORAGE_SUBGROUP_BROADCAST = 8,
  // Selected plans require no source operand storage.
  LOOM_AMDGPU_STORAGE_NONE = 9,
  // Async gather plans own their source operand demand policy.
  LOOM_AMDGPU_STORAGE_ASYNC_GATHER = 10,
  // Sanitizer access plans own their source operand demand policy.
  LOOM_AMDGPU_STORAGE_SANITIZER_ACCESS = 11,
  // Vector-construction plans own their exact source-value demand policy.
  LOOM_AMDGPU_STORAGE_VECTOR_CONSTRUCT_PLAN = 12,
  // Tensor-memory plans own their explicit D-group source values.
  LOOM_AMDGPU_STORAGE_ASYNC_TENSOR = 13,
  // Cluster gather plans own both independently materialized addresses.
  LOOM_AMDGPU_STORAGE_ASYNC_CLUSTER = 14,
  // Subgroup shuffle plans own their payload and dynamic lane demands.
  LOOM_AMDGPU_STORAGE_SUBGROUP_SHUFFLE = 15,
  // Table lookups omit index storage when every selected lane is static.
  LOOM_AMDGPU_STORAGE_TABLE_LOOKUP = 16,
  // Integer-division plans retain exactly the runtime values they consume.
  LOOM_AMDGPU_STORAGE_INTEGER_DIVISION = 17,
  // Maximum storage-policy value accepted by dispatch row policy bits.
  LOOM_AMDGPU_STORAGE_MAX = LOOM_AMDGPU_STORAGE_INTEGER_DIVISION,
};

enum loom_amdgpu_preselect_policy_e {
  // The row does not need target-owned preselection before generated rules.
  LOOM_AMDGPU_PRESELECT_NONE = 0,
  // Invoke vector-construction preselection for FMA-mix combines.
  LOOM_AMDGPU_PRESELECT_VECTOR_CONSTRUCT_PLAN = 1,
  // Invoke the target-owned plan selector before generated rules.
  LOOM_AMDGPU_PRESELECT_TARGET_PLAN = 2,
  // Invoke the target-owned plan selector and emit FMA literal diagnostics when
  // no target plan is selected.
  LOOM_AMDGPU_PRESELECT_TARGET_PLAN_FMA_DIAGNOSTIC = 3,
  // Maximum preselect-policy value accepted by dispatch row policy bits.
  LOOM_AMDGPU_PRESELECT_MAX = 3,
};

enum loom_amdgpu_report_kind_e {
  // The row has no target-owned compile-report details.
  LOOM_AMDGPU_REPORT_NONE = 0,
  // Report the workgroup-reduce publication strategy selected by the plan.
  LOOM_AMDGPU_REPORT_WORKGROUP_REDUCE_PUBLICATION = 1,
  // Report the bounded table-lookup strategy selected by the plan.
  LOOM_AMDGPU_REPORT_TABLE_LOOKUP_STRATEGY = 2,
  // Report the subgroup-reduce exchange and publication strategy.
  LOOM_AMDGPU_REPORT_SUBGROUP_REDUCE_STRATEGY = 3,
  // Report the fragment-repack strategy selected by the plan.
  LOOM_AMDGPU_REPORT_FRAGMENT_REPACK_STRATEGY = 4,
  // Report the selected fragment-memory strategy and issued accesses.
  LOOM_AMDGPU_REPORT_FRAGMENT_MEMORY_STRATEGY = 5,
  // Report the 16-bit/narrow-float vector conversion strategy.
  LOOM_AMDGPU_REPORT_VECTOR_16BIT_FLOAT_CONVERSION_STRATEGY = 6,
  // Report the concrete gfx125x tensor-memory packet form.
  LOOM_AMDGPU_REPORT_TENSOR_MEMORY_PACKET = 7,
  // Report the subgroup-broadcast exchange and publication strategy.
  LOOM_AMDGPU_REPORT_SUBGROUP_BROADCAST_STRATEGY = 8,
  // Report the invocation-local vector-transform strategy.
  LOOM_AMDGPU_REPORT_VECTOR_TRANSFORM_STRATEGY = 9,
  // Report the synchronization strategy selected for a kernel barrier.
  LOOM_AMDGPU_REPORT_KERNEL_BARRIER_STRATEGY = 10,
  // Report the exact direct-memory instructions selected by the plan.
  LOOM_AMDGPU_REPORT_MEMORY_PACKETS = 11,
  // Report advisory hints on read-modify-write, gather, and cluster packets.
  LOOM_AMDGPU_REPORT_ATOMIC_MEMORY = 12,
  LOOM_AMDGPU_REPORT_ASYNC_GATHER = 13,
  LOOM_AMDGPU_REPORT_CLUSTER_GATHER = 14,
  // Maximum report kind accepted by dispatch rows.
  LOOM_AMDGPU_REPORT_MAX = LOOM_AMDGPU_REPORT_CLUSTER_GATHER,
};

// Packing constants bridge the storage and preselection enum domains into the
// byte representation; they are not themselves a semantic enum domain.
#define LOOM_AMDGPU_LOWER_POLICY_STORAGE_MASK UINT8_C(0x1F)
#define LOOM_AMDGPU_LOWER_POLICY_PRESELECT_SHIFT UINT8_C(5)
#define LOOM_AMDGPU_LOWER_POLICY_PRESELECT_MASK UINT8_C(0x60)

static_assert((LOOM_AMDGPU_STORAGE_MAX &
               ~LOOM_AMDGPU_LOWER_POLICY_STORAGE_MASK) == 0,
              "AMDGPU storage policy values must fit dispatch row bits");
static_assert(((LOOM_AMDGPU_PRESELECT_MAX
                << LOOM_AMDGPU_LOWER_POLICY_PRESELECT_SHIFT) &
               ~LOOM_AMDGPU_LOWER_POLICY_PRESELECT_MASK) == 0,
              "AMDGPU preselect policy values must fit dispatch row bits");

typedef struct loom_amdgpu_lower_dispatch_row_t {
  // Source op kind covered by this AMDGPU lowering row.
  loom_op_kind_t source_op_kind;
  // Packed storage and preselection policy bits.
  loom_amdgpu_lower_policy_bits_t policy_bits;
  // Number of leading loom_value_id_t fields used by leading-source storage.
  uint8_t leading_source_count;
  // Compile-report projection family, or NONE when no details are reported.
  loom_amdgpu_report_kind_t report_kind;
  // Optional source-to-low plan selection entrypoint.
  loom_amdgpu_lower_select_fn_t select;
  // Optional source-to-low plan emission entrypoint.
  loom_amdgpu_lower_emit_fn_t emit;
  // Optional target-low legality callback; dispatch guarantees an AMDGPU
  // target.
  loom_amdgpu_lower_verify_fn_t verify;
} loom_amdgpu_lower_dispatch_row_t;
static_assert(sizeof(loom_amdgpu_lower_dispatch_row_t) == 32,
              "AMDGPU lower dispatch rows must stay cache dense");

typedef struct loom_amdgpu_lower_dispatch_table_t {
  // Dialect-local dispatch rows indexed by the low byte of a source op kind.
  const loom_amdgpu_lower_dispatch_row_t* rows;
  // Number of entries in |rows|, or 0 when the dialect is unsupported.
  uint8_t row_count;
} loom_amdgpu_lower_dispatch_table_t;
static_assert(sizeof(loom_amdgpu_lower_dispatch_table_t) == 16,
              "AMDGPU dispatch table references must stay cache dense");

#define LOOM_AMDGPU_DEFINE_DATA_SELECT(name, plan_type, select_fn)       \
  static iree_status_t name(loom_low_lower_context_t* context,           \
                            const loom_op_t* source_op,                  \
                            const loom_amdgpu_lower_dispatch_row_t* row, \
                            loom_low_lower_plan_t* out_plan) {           \
    (void)row;                                                           \
    static_assert(sizeof(plan_type) <= UINT16_MAX,                       \
                  #plan_type " must fit low plan data allocation size"); \
    plan_type local_plan = {0};                                          \
    bool selected = false;                                               \
    IREE_RETURN_IF_ERROR(                                                \
        select_fn(context, source_op, &local_plan, &selected));          \
    if (selected) {                                                      \
      plan_type* plan_data = NULL;                                       \
      IREE_RETURN_IF_ERROR(loom_low_lower_allocate_plan_data(            \
          context, sizeof(*plan_data), (void**)&plan_data));             \
      *plan_data = local_plan;                                           \
      *out_plan = loom_low_lower_plan_make(source_op->kind, plan_data);  \
    }                                                                    \
    return iree_ok_status();                                             \
  }

#define LOOM_AMDGPU_DEFINE_DATA_EMIT(name, plan_type, emit_fn)              \
  static iree_status_t name(loom_low_lower_context_t* context,              \
                            const loom_op_t* source_op,                     \
                            const loom_amdgpu_lower_dispatch_row_t* row,    \
                            loom_low_lower_plan_t plan) {                   \
    (void)row;                                                              \
    return emit_fn(context, source_op, (const plan_type*)plan.target_data); \
  }

static iree_status_t loom_amdgpu_select_vector_construct_dispatch(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_lower_dispatch_row_t* row,
    loom_low_lower_plan_t* out_plan) {
  (void)row;
  return loom_amdgpu_select_vector_construct_plan(context, source_op, out_plan);
}

static iree_status_t loom_amdgpu_emit_vector_construct_dispatch(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_lower_dispatch_row_t* row, loom_low_lower_plan_t plan) {
  (void)row;
  return loom_amdgpu_lower_vector_construct_op(context, source_op, plan);
}

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_constant_dispatch,
                               loom_amdgpu_constant_plan_t,
                               loom_amdgpu_select_constant_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_constant_dispatch,
                             loom_amdgpu_constant_plan_t,
                             loom_amdgpu_lower_constant_plan)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_index_cast_dispatch,
                               loom_amdgpu_index_cast_plan_t,
                               loom_amdgpu_select_index_cast_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_index_cast_dispatch,
                             loom_amdgpu_index_cast_plan_t,
                             loom_amdgpu_lower_index_cast)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_address_i64_alu_dispatch,
                               loom_amdgpu_address_i64_alu_plan_t,
                               loom_amdgpu_select_address_i64_alu_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_address_i64_alu_dispatch,
                             loom_amdgpu_address_i64_alu_plan_t,
                             loom_amdgpu_lower_address_i64_alu)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_index_cmp_i64_dispatch,
                               loom_amdgpu_i64_compare_plan_t,
                               loom_amdgpu_select_index_cmp_i64_plan)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_scalar_cmpi_i64_dispatch,
                               loom_amdgpu_i64_compare_plan_t,
                               loom_amdgpu_select_scalar_cmpi_i64_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_i64_compare_dispatch,
                             loom_amdgpu_i64_compare_plan_t,
                             loom_amdgpu_lower_i64_compare)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_scalar_i64_alu_dispatch,
                               loom_amdgpu_scalar_i64_alu_plan_t,
                               loom_amdgpu_select_scalar_i64_alu_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_scalar_i64_alu_dispatch,
                             loom_amdgpu_scalar_i64_alu_plan_t,
                             loom_amdgpu_lower_scalar_i64_alu)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_integer_division_dispatch,
                               loom_amdgpu_integer_division_plan_t,
                               loom_amdgpu_select_integer_division_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_integer_division_dispatch,
                             loom_amdgpu_integer_division_plan_t,
                             loom_amdgpu_lower_integer_division)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_scalar_i64_ctpop_dispatch,
                               loom_amdgpu_scalar_i64_ctpop_plan_t,
                               loom_amdgpu_select_scalar_i64_ctpop_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_scalar_i64_ctpop_dispatch,
                             loom_amdgpu_scalar_i64_ctpop_plan_t,
                             loom_amdgpu_lower_scalar_i64_ctpop)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_scalar_bit_scan_dispatch,
                               loom_amdgpu_scalar_bit_scan_plan_t,
                               loom_amdgpu_select_scalar_bit_scan_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_scalar_bit_scan_dispatch,
                             loom_amdgpu_scalar_bit_scan_plan_t,
                             loom_amdgpu_lower_scalar_bit_scan)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_scalar_conversion_dispatch,
                               loom_amdgpu_scalar_conversion_plan_t,
                               loom_amdgpu_select_scalar_conversion_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_scalar_conversion_dispatch,
                             loom_amdgpu_scalar_conversion_plan_t,
                             loom_amdgpu_lower_scalar_conversion)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_conversion_dispatch,
                               loom_amdgpu_vector_conversion_plan_t,
                               loom_amdgpu_select_vector_conversion_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_conversion_dispatch,
                             loom_amdgpu_vector_conversion_plan_t,
                             loom_amdgpu_lower_vector_conversion)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_extract_dispatch,
                               loom_amdgpu_vector_extract_plan_t,
                               loom_amdgpu_select_vector_extract_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_extract_dispatch,
                             loom_amdgpu_vector_extract_plan_t,
                             loom_amdgpu_lower_vector_extract)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_transform_dispatch,
                               loom_amdgpu_vector_transform_plan_t,
                               loom_amdgpu_select_vector_transform_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_transform_dispatch,
                             loom_amdgpu_vector_transform_plan_t,
                             loom_amdgpu_lower_vector_transform)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_vector_16bit_float_conversion_dispatch,
    loom_amdgpu_vector_16bit_float_conversion_plan_t,
    loom_amdgpu_select_vector_16bit_float_conversion_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(
    loom_amdgpu_emit_vector_16bit_float_conversion_dispatch,
    loom_amdgpu_vector_16bit_float_conversion_plan_t,
    loom_amdgpu_lower_vector_16bit_float_conversion)

static iree_status_t loom_amdgpu_select_buffer_dispatch(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_lower_dispatch_row_t* row,
    loom_low_lower_plan_t* out_plan) {
  (void)row;
  return loom_amdgpu_select_buffer_plan(context, source_op, out_plan);
}

static iree_status_t loom_amdgpu_emit_buffer_dispatch(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_lower_dispatch_row_t* row, loom_low_lower_plan_t plan) {
  (void)row;
  return loom_amdgpu_lower_buffer_op(context, source_op, plan);
}

static iree_status_t loom_amdgpu_select_preamble_dispatch(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_lower_dispatch_row_t* row,
    loom_low_lower_plan_t* out_plan) {
  (void)row;
  return loom_amdgpu_select_preamble_plan(context, source_op, out_plan);
}

static iree_status_t loom_amdgpu_emit_preamble_dispatch(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_lower_dispatch_row_t* row, loom_low_lower_plan_t plan) {
  (void)row;
  return loom_amdgpu_lower_preamble_op(context, source_op, plan);
}

static iree_status_t loom_amdgpu_select_kernel_barrier_dispatch(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_lower_dispatch_row_t* row,
    loom_low_lower_plan_t* out_plan) {
  (void)row;
  return loom_amdgpu_select_kernel_barrier_plan(context, source_op, out_plan);
}

static iree_status_t loom_amdgpu_select_kernel_split_barrier_dispatch(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_lower_dispatch_row_t* row,
    loom_low_lower_plan_t* out_plan) {
  (void)row;
  return loom_amdgpu_select_kernel_split_barrier_plan(context, source_op,
                                                      out_plan);
}

static iree_status_t loom_amdgpu_select_memory_fence_dispatch(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_lower_dispatch_row_t* row,
    loom_low_lower_plan_t* out_plan) {
  (void)row;
  return loom_amdgpu_select_memory_fence_plan(context, source_op, out_plan);
}

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_memory_fence_dispatch,
                             loom_amdgpu_memory_fence_plan_t,
                             loom_amdgpu_lower_memory_fence)

static iree_status_t loom_amdgpu_emit_kernel_barrier_dispatch(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_lower_dispatch_row_t* row, loom_low_lower_plan_t plan) {
  (void)row;
  return loom_amdgpu_lower_kernel_barrier(
      context, source_op,
      (const loom_amdgpu_kernel_barrier_plan_t*)plan.target_data);
}

static iree_status_t loom_amdgpu_emit_kernel_split_barrier_dispatch(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_lower_dispatch_row_t* row, loom_low_lower_plan_t plan) {
  (void)row;
  return loom_amdgpu_lower_kernel_split_barrier(
      context, source_op,
      (const loom_amdgpu_kernel_barrier_plan_t*)plan.target_data);
}

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_kernel_subgroup_broadcast_dispatch,
    loom_amdgpu_subgroup_broadcast_plan_t,
    loom_amdgpu_select_kernel_subgroup_broadcast_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(
    loom_amdgpu_emit_kernel_subgroup_broadcast_dispatch,
    loom_amdgpu_subgroup_broadcast_plan_t,
    loom_amdgpu_lower_kernel_subgroup_broadcast)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_kernel_subgroup_broadcast_first_dispatch,
    loom_amdgpu_subgroup_broadcast_first_plan_t,
    loom_amdgpu_select_kernel_subgroup_broadcast_first_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(
    loom_amdgpu_emit_kernel_subgroup_broadcast_first_dispatch,
    loom_amdgpu_subgroup_broadcast_first_plan_t,
    loom_amdgpu_lower_kernel_subgroup_broadcast_first)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_kernel_subgroup_shuffle_dispatch,
    loom_amdgpu_subgroup_shuffle_plan_t,
    loom_amdgpu_select_kernel_subgroup_shuffle_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_kernel_subgroup_shuffle_dispatch,
                             loom_amdgpu_subgroup_shuffle_plan_t,
                             loom_amdgpu_lower_kernel_subgroup_shuffle)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_kernel_subgroup_reduce_dispatch,
    loom_amdgpu_subgroup_reduce_plan_t,
    loom_amdgpu_select_kernel_subgroup_reduce_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_kernel_subgroup_reduce_dispatch,
                             loom_amdgpu_subgroup_reduce_plan_t,
                             loom_amdgpu_lower_kernel_subgroup_reduce)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_kernel_workgroup_reduce_dispatch,
    loom_amdgpu_workgroup_reduce_plan_t,
    loom_amdgpu_select_kernel_workgroup_reduce_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_kernel_workgroup_reduce_dispatch,
                             loom_amdgpu_workgroup_reduce_plan_t,
                             loom_amdgpu_lower_kernel_workgroup_reduce)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_kernel_subgroup_scan_dispatch,
                               loom_amdgpu_subgroup_scan_plan_t,
                               loom_amdgpu_select_kernel_subgroup_scan_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_kernel_subgroup_scan_dispatch,
                             loom_amdgpu_subgroup_scan_plan_t,
                             loom_amdgpu_lower_kernel_subgroup_scan)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_kernel_workgroup_scan_dispatch,
    loom_amdgpu_workgroup_scan_plan_t,
    loom_amdgpu_select_kernel_workgroup_scan_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_kernel_workgroup_scan_dispatch,
                             loom_amdgpu_workgroup_scan_plan_t,
                             loom_amdgpu_lower_kernel_workgroup_scan)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_kernel_subgroup_active_mask_dispatch,
    loom_amdgpu_subgroup_active_mask_plan_t,
    loom_amdgpu_select_kernel_subgroup_active_mask_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(
    loom_amdgpu_emit_kernel_subgroup_active_mask_dispatch,
    loom_amdgpu_subgroup_active_mask_plan_t,
    loom_amdgpu_lower_kernel_subgroup_active_mask)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_kernel_subgroup_ballot_dispatch,
    loom_amdgpu_subgroup_ballot_plan_t,
    loom_amdgpu_select_kernel_subgroup_ballot_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_kernel_subgroup_ballot_dispatch,
                             loom_amdgpu_subgroup_ballot_plan_t,
                             loom_amdgpu_lower_kernel_subgroup_ballot)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_kernel_subgroup_vote_any_dispatch,
    loom_amdgpu_subgroup_vote_any_plan_t,
    loom_amdgpu_select_kernel_subgroup_vote_any_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_kernel_subgroup_vote_any_dispatch,
                             loom_amdgpu_subgroup_vote_any_plan_t,
                             loom_amdgpu_lower_kernel_subgroup_vote_any)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_kernel_subgroup_vote_all_dispatch,
    loom_amdgpu_subgroup_vote_all_plan_t,
    loom_amdgpu_select_kernel_subgroup_vote_all_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_kernel_subgroup_vote_all_dispatch,
                             loom_amdgpu_subgroup_vote_all_plan_t,
                             loom_amdgpu_lower_kernel_subgroup_vote_all)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_kernel_async_gather_dispatch,
                               loom_amdgpu_async_gather_plan_t,
                               loom_amdgpu_select_kernel_async_gather_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_kernel_async_gather_dispatch,
                             loom_amdgpu_async_gather_plan_t,
                             loom_amdgpu_lower_kernel_async_gather)

#if LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_CLUSTER_GATHER
LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_kernel_async_cluster_gather_dispatch,
    loom_amdgpu_cluster_gather_plan_t,
    loom_amdgpu_select_kernel_async_cluster_gather_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(
    loom_amdgpu_emit_kernel_async_cluster_gather_dispatch,
    loom_amdgpu_cluster_gather_plan_t,
    loom_amdgpu_lower_kernel_async_cluster_gather)
#endif  // LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_CLUSTER_GATHER

#if LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_TENSOR_LOAD_TO_LDS
LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_kernel_async_tensor_load_dispatch,
    loom_amdgpu_tensor_load_plan_t,
    loom_amdgpu_select_kernel_async_tensor_load_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_kernel_async_tensor_load_dispatch,
                             loom_amdgpu_tensor_load_plan_t,
                             loom_amdgpu_lower_kernel_async_tensor_load)
#endif  // LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_TENSOR_LOAD_TO_LDS

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_kernel_async_wait_dispatch,
                               loom_amdgpu_async_wait_plan_t,
                               loom_amdgpu_select_kernel_async_wait_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_kernel_async_wait_dispatch,
                             loom_amdgpu_async_wait_plan_t,
                             loom_amdgpu_lower_kernel_async_wait)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_kernel_bvh_intersect_ray_dispatch,
    loom_amdgpu_bvh_intersect_plan_t,
    loom_amdgpu_select_kernel_bvh_intersect_ray_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(
    loom_amdgpu_emit_kernel_bvh_intersect_ray_dispatch,
    loom_amdgpu_bvh_intersect_plan_t,
    loom_amdgpu_lower_kernel_bvh_intersect_ray)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_kernel_bvh8_intersect_ray_dispatch,
    loom_amdgpu_bvh_intersect_plan_t,
    loom_amdgpu_select_kernel_bvh8_intersect_ray_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(
    loom_amdgpu_emit_kernel_bvh8_intersect_ray_dispatch,
    loom_amdgpu_bvh_intersect_plan_t,
    loom_amdgpu_lower_kernel_bvh8_intersect_ray)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_kernel_bvh_dual_intersect_ray_dispatch,
    loom_amdgpu_bvh_intersect_plan_t,
    loom_amdgpu_select_kernel_bvh_dual_intersect_ray_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(
    loom_amdgpu_emit_kernel_bvh_dual_intersect_ray_dispatch,
    loom_amdgpu_bvh_intersect_plan_t,
    loom_amdgpu_lower_kernel_bvh_dual_intersect_ray)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_kernel_bvh_stack_push_pop_dispatch,
    loom_amdgpu_bvh_stack_plan_t,
    loom_amdgpu_select_kernel_bvh_stack_push_pop_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(
    loom_amdgpu_emit_kernel_bvh_stack_push_pop_dispatch,
    loom_amdgpu_bvh_stack_plan_t,
    loom_amdgpu_lower_kernel_bvh_stack_push_pop)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_cmpi_dispatch,
                               loom_amdgpu_vector_compare_plan_t,
                               loom_amdgpu_select_vector_cmpi_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_cmpi_dispatch,
                             loom_amdgpu_vector_compare_plan_t,
                             loom_amdgpu_lower_vector_cmpi)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_cmpf_dispatch,
                               loom_amdgpu_vector_compare_plan_t,
                               loom_amdgpu_select_vector_cmpf_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_cmpf_dispatch,
                             loom_amdgpu_vector_compare_plan_t,
                             loom_amdgpu_lower_vector_cmpf)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_vector_float_classification_dispatch,
    loom_amdgpu_vector_float_classification_plan_t,
    loom_amdgpu_select_vector_float_classification_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(
    loom_amdgpu_emit_vector_float_classification_dispatch,
    loom_amdgpu_vector_float_classification_plan_t,
    loom_amdgpu_lower_vector_float_classification)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_dotf_dispatch,
                               loom_amdgpu_dotf_plan_t,
                               loom_amdgpu_select_vector_dotf_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_dotf_dispatch,
                             loom_amdgpu_dotf_plan_t,
                             loom_amdgpu_lower_vector_dotf)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_scalar_clampf_dispatch,
                               loom_amdgpu_clampf_plan_t,
                               loom_amdgpu_select_scalar_clampf_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_scalar_clampf_dispatch,
                             loom_amdgpu_clampf_plan_t,
                             loom_amdgpu_lower_clampf)

static iree_status_t loom_amdgpu_select_vector_fragment_load_dispatch(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_lower_dispatch_row_t* row,
    loom_low_lower_plan_t* out_plan) {
  (void)row;
  loom_amdgpu_fragment_memory_plan_t candidate = {0};
  bool selected = false;
  IREE_RETURN_IF_ERROR(loom_amdgpu_select_vector_fragment_load_plan(
      context, source_op, &candidate, &selected));
  if (!selected) {
    return iree_ok_status();
  }
  loom_amdgpu_fragment_memory_plan_t* plan = NULL;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_allocate_plan_data(context, sizeof(*plan), (void**)&plan));
  *plan = candidate;
  IREE_RETURN_IF_ERROR(loom_amdgpu_prepare_fragment_address_realization(
      context, source_op, plan));
  *out_plan = loom_low_lower_plan_make(source_op->kind, plan);
  return iree_ok_status();
}

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_fragment_load_dispatch,
                             loom_amdgpu_fragment_memory_plan_t,
                             loom_amdgpu_lower_vector_fragment_load)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_vector_fragment_store_dispatch,
    loom_amdgpu_fragment_memory_plan_t,
    loom_amdgpu_select_vector_fragment_store_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_fragment_store_dispatch,
                             loom_amdgpu_fragment_memory_plan_t,
                             loom_amdgpu_lower_vector_fragment_store)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_vector_fragment_repack_dispatch,
    loom_amdgpu_fragment_repack_plan_t,
    loom_amdgpu_select_vector_fragment_repack_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_fragment_repack_dispatch,
                             loom_amdgpu_fragment_repack_plan_t,
                             loom_amdgpu_lower_vector_fragment_repack)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_select_dispatch,
                               loom_amdgpu_vector_select_plan_t,
                               loom_amdgpu_select_vector_select_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_select_dispatch,
                             loom_amdgpu_vector_select_plan_t,
                             loom_amdgpu_lower_select)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_scf_select_dispatch,
                               loom_amdgpu_vector_select_plan_t,
                               loom_amdgpu_select_scf_select_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_scf_select_dispatch,
                             loom_amdgpu_vector_select_plan_t,
                             loom_amdgpu_lower_select)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_clampf_dispatch,
                               loom_amdgpu_clampf_plan_t,
                               loom_amdgpu_select_vector_clampf_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_clampf_dispatch,
                             loom_amdgpu_clampf_plan_t,
                             loom_amdgpu_lower_clampf)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_table_lookup_dispatch,
                               loom_amdgpu_table_lookup_plan_t,
                               loom_amdgpu_select_vector_table_lookup_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_table_lookup_dispatch,
                             loom_amdgpu_table_lookup_plan_t,
                             loom_amdgpu_lower_vector_table_lookup)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_scalar_fmaf_mix_dispatch,
                               loom_amdgpu_fma_mix_plan_t,
                               loom_amdgpu_select_scalar_fmaf_mix_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_scalar_fmaf_mix_dispatch,
                             loom_amdgpu_fma_mix_plan_t,
                             loom_amdgpu_lower_scalar_fmaf_mix)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_packed_fmaf_dispatch,
                               loom_amdgpu_packed_ternary_plan_t,
                               loom_amdgpu_select_vector_packed_fmaf_plan)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_packed_fmai_dispatch,
                               loom_amdgpu_packed_ternary_plan_t,
                               loom_amdgpu_select_vector_packed_fmai_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_packed_ternary_dispatch,
                             loom_amdgpu_packed_ternary_plan_t,
                             loom_amdgpu_lower_vector_packed_ternary)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_scalar_mulf_mix_dispatch,
                               loom_amdgpu_mulf_mix_plan_t,
                               loom_amdgpu_select_scalar_mulf_mix_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_scalar_mulf_mix_dispatch,
                             loom_amdgpu_mulf_mix_plan_t,
                             loom_amdgpu_lower_mulf_mix)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_mulf_mix_dispatch,
                               loom_amdgpu_mulf_mix_plan_t,
                               loom_amdgpu_select_vector_mulf_mix_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_mulf_mix_dispatch,
                             loom_amdgpu_mulf_mix_plan_t,
                             loom_amdgpu_lower_mulf_mix)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_bitpack_dispatch,
                               loom_amdgpu_bitpack_plan_t,
                               loom_amdgpu_select_vector_bitpack_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_bitpack_dispatch,
                             loom_amdgpu_bitpack_plan_t,
                             loom_amdgpu_lower_vector_bitpack)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_bitunpack_dispatch,
                               loom_amdgpu_bitunpack_plan_t,
                               loom_amdgpu_select_vector_bitunpack_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_bitunpack_dispatch,
                             loom_amdgpu_bitunpack_plan_t,
                             loom_amdgpu_lower_vector_bitunpack)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_bitcast_dispatch,
                               loom_amdgpu_vector_bitcast_plan_t,
                               loom_amdgpu_select_vector_bitcast_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_bitcast_dispatch,
                             loom_amdgpu_vector_bitcast_plan_t,
                             loom_amdgpu_lower_vector_bitcast)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_concat_dispatch,
                               loom_amdgpu_vector_concat_plan_t,
                               loom_amdgpu_select_vector_concat_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_concat_dispatch,
                             loom_amdgpu_vector_concat_plan_t,
                             loom_amdgpu_lower_vector_concat)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_register_map_dispatch,
                             loom_amdgpu_vector_register_map_plan_t,
                             loom_amdgpu_lower_vector_register_map)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_deinterleave_dispatch,
                               loom_amdgpu_vector_deinterleave_plan_t,
                               loom_amdgpu_select_vector_deinterleave_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_deinterleave_dispatch,
                             loom_amdgpu_vector_deinterleave_plan_t,
                             loom_amdgpu_lower_vector_deinterleave)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_interleave_dispatch,
                               loom_amdgpu_vector_interleave_plan_t,
                               loom_amdgpu_select_vector_interleave_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_interleave_dispatch,
                             loom_amdgpu_vector_interleave_plan_t,
                             loom_amdgpu_lower_vector_interleave)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_shuffle_dispatch,
                               loom_amdgpu_vector_shuffle_plan_t,
                               loom_amdgpu_select_vector_shuffle_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_shuffle_dispatch,
                             loom_amdgpu_vector_shuffle_plan_t,
                             loom_amdgpu_lower_vector_shuffle)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_transpose_dispatch,
                               loom_amdgpu_vector_register_map_plan_t,
                               loom_amdgpu_select_vector_transpose_plan)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_vector_slice_dispatch,
                               loom_amdgpu_vector_slice_plan_t,
                               loom_amdgpu_select_vector_slice_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_vector_slice_dispatch,
                             loom_amdgpu_vector_slice_plan_t,
                             loom_amdgpu_lower_vector_slice)

static iree_status_t loom_amdgpu_select_memory_load_dispatch(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_lower_dispatch_row_t* row,
    loom_low_lower_plan_t* out_plan) {
  (void)row;
  return loom_amdgpu_select_memory_load_plan(context, source_op, out_plan);
}

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_memory_load_dispatch,
                             loom_amdgpu_memory_access_plan_t,
                             loom_amdgpu_lower_memory_load)

static iree_status_t loom_amdgpu_select_memory_store_dispatch(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_lower_dispatch_row_t* row,
    loom_low_lower_plan_t* out_plan) {
  (void)row;
  return loom_amdgpu_select_memory_store_plan(context, source_op, out_plan);
}

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_memory_store_dispatch,
                             loom_amdgpu_memory_access_plan_t,
                             loom_amdgpu_lower_memory_store)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_atomic_dispatch,
                               loom_amdgpu_atomic_plan_t,
                               loom_amdgpu_select_atomic_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_atomic_dispatch,
                             loom_amdgpu_atomic_plan_t,
                             loom_amdgpu_lower_atomic)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_view_prefetch_dispatch,
                               loom_amdgpu_prefetch_plan_t,
                               loom_amdgpu_select_view_prefetch_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_view_prefetch_dispatch,
                             loom_amdgpu_prefetch_plan_t,
                             loom_amdgpu_lower_view_prefetch)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_kernel_assert_dispatch,
                               loom_amdgpu_kernel_assert_plan_t,
                               loom_amdgpu_select_kernel_assert_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_kernel_assert_dispatch,
                             loom_amdgpu_kernel_assert_plan_t,
                             loom_amdgpu_lower_kernel_assert)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_sanitizer_assert_access_dispatch,
    loom_amdgpu_sanitizer_access_plan_t,
    loom_amdgpu_select_sanitizer_assert_access_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_sanitizer_assert_access_dispatch,
                             loom_amdgpu_sanitizer_access_plan_t,
                             loom_amdgpu_lower_sanitizer_assert_access)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_sanitizer_race_access_dispatch,
    loom_amdgpu_sanitizer_race_access_plan_t,
    loom_amdgpu_select_sanitizer_race_access_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_sanitizer_race_access_dispatch,
                             loom_amdgpu_sanitizer_race_access_plan_t,
                             loom_amdgpu_lower_sanitizer_race_access)

LOOM_AMDGPU_DEFINE_DATA_SELECT(
    loom_amdgpu_select_sanitizer_race_fragment_access_dispatch,
    loom_amdgpu_sanitizer_race_fragment_access_plan_t,
    loom_amdgpu_select_sanitizer_race_fragment_access_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(
    loom_amdgpu_emit_sanitizer_race_fragment_access_dispatch,
    loom_amdgpu_sanitizer_race_fragment_access_plan_t,
    loom_amdgpu_lower_sanitizer_race_fragment_access)

LOOM_AMDGPU_DEFINE_DATA_SELECT(loom_amdgpu_select_sanitizer_race_sync_dispatch,
                               loom_amdgpu_sanitizer_race_sync_plan_t,
                               loom_amdgpu_select_sanitizer_race_sync_plan)

LOOM_AMDGPU_DEFINE_DATA_EMIT(loom_amdgpu_emit_sanitizer_race_sync_dispatch,
                             loom_amdgpu_sanitizer_race_sync_plan_t,
                             loom_amdgpu_lower_sanitizer_race_sync)

#undef LOOM_AMDGPU_DEFINE_DATA_SELECT
#undef LOOM_AMDGPU_DEFINE_DATA_EMIT

#define LOOM_AMDGPU_OP_INDEX(op_kind) ((uint8_t)((op_kind) & 0xFFu))

#define LOOM_AMDGPU_ENUM_MAX_CHECK(value, max_value) \
  (0u * sizeof(char[((value) <= (max_value)) ? 1 : -1]))

#define LOOM_AMDGPU_SOURCE_COUNT(value) \
  ((uint8_t)((value) + 0u * sizeof(char[((value) <= 3) ? 1 : -1])))

#define LOOM_AMDGPU_LEADING_SOURCE_COUNT(value) \
  ((value) + 0u * sizeof(char[((value) > 0 && (value) <= 3) ? 1 : -1]))

#define LOOM_AMDGPU_POLICY_BITS(storage_policy_value, preselect_policy_value)          \
  ((loom_amdgpu_lower_policy_bits_t)(((storage_policy_value) |                         \
                                      ((preselect_policy_value)                        \
                                       << LOOM_AMDGPU_LOWER_POLICY_PRESELECT_SHIFT)) + \
                                     LOOM_AMDGPU_ENUM_MAX_CHECK(                       \
                                         storage_policy_value,                         \
                                         LOOM_AMDGPU_STORAGE_MAX) +                    \
                                     LOOM_AMDGPU_ENUM_MAX_CHECK(                       \
                                         preselect_policy_value,                       \
                                         LOOM_AMDGPU_PRESELECT_MAX)))

#define LOOM_AMDGPU_INTERNAL_ROW(                                              \
    op_kind, storage_policy_value, preselect_policy_value, source_count_value, \
    report_kind_value, select_fn, emit_fn, verify_fn)                          \
  {                                                                            \
      .source_op_kind = (op_kind),                                             \
      .policy_bits = LOOM_AMDGPU_POLICY_BITS(storage_policy_value,             \
                                             preselect_policy_value),          \
      .leading_source_count = LOOM_AMDGPU_SOURCE_COUNT(source_count_value),    \
      .report_kind = (loom_amdgpu_report_kind_t)((report_kind_value) +         \
                                                 LOOM_AMDGPU_ENUM_MAX_CHECK(   \
                                                     report_kind_value,        \
                                                     LOOM_AMDGPU_REPORT_MAX)), \
      .select = (select_fn),                                                   \
      .emit = (emit_fn),                                                       \
      .verify = (verify_fn),                                                   \
  }

#define LOOM_AMDGPU_INTERNAL_DIRECT_POLICY_ROW(                                \
    op_kind, select_fn, emit_fn, verify_fn, storage_policy_value,              \
    preselect_policy_value)                                                    \
  LOOM_AMDGPU_INTERNAL_ROW(op_kind, storage_policy_value,                      \
                           preselect_policy_value, 0, LOOM_AMDGPU_REPORT_NONE, \
                           select_fn, emit_fn, verify_fn)

#define LOOM_AMDGPU_INTERNAL_DIRECT_ROW(op_kind, select_fn, emit_fn, \
                                        verify_fn)                   \
  LOOM_AMDGPU_INTERNAL_DIRECT_POLICY_ROW(                            \
      op_kind, select_fn, emit_fn, verify_fn,                        \
      LOOM_AMDGPU_STORAGE_SOURCE_OPERANDS, LOOM_AMDGPU_PRESELECT_NONE)

#define LOOM_AMDGPU_INTERNAL_DIRECT_STORAGE_ROW(                          \
    op_kind, select_fn, emit_fn, verify_fn, storage_policy_value)         \
  LOOM_AMDGPU_INTERNAL_DIRECT_POLICY_ROW(op_kind, select_fn, emit_fn,     \
                                         verify_fn, storage_policy_value, \
                                         LOOM_AMDGPU_PRESELECT_NONE)

#define LOOM_AMDGPU_INTERNAL_DATA_POLICY_ROW(                                  \
    op_kind, plan_type, select_fn, emit_fn, verify_fn, storage_policy_value,   \
    preselect_policy_value)                                                    \
  LOOM_AMDGPU_INTERNAL_ROW(op_kind, storage_policy_value,                      \
                           preselect_policy_value, 0, LOOM_AMDGPU_REPORT_NONE, \
                           select_fn, emit_fn, verify_fn)

#define LOOM_AMDGPU_INTERNAL_DATA_STORAGE_REPORT_ROW(                        \
    op_kind, plan_type, select_fn, emit_fn, verify_fn, storage_policy_value, \
    report_kind_value)                                                       \
  LOOM_AMDGPU_INTERNAL_ROW(op_kind, storage_policy_value,                    \
                           LOOM_AMDGPU_PRESELECT_NONE, 0, report_kind_value, \
                           select_fn, emit_fn, verify_fn)

#define LOOM_AMDGPU_INTERNAL_DATA_SOURCE_POLICY_ROW(                       \
    op_kind, plan_type, select_fn, emit_fn, verify_fn, source_count_value, \
    preselect_policy_value)                                                \
  LOOM_AMDGPU_INTERNAL_ROW(                                                \
      op_kind, LOOM_AMDGPU_STORAGE_PLAN_LEADING_SOURCES,                   \
      preselect_policy_value,                                              \
      LOOM_AMDGPU_LEADING_SOURCE_COUNT(source_count_value),                \
      LOOM_AMDGPU_REPORT_NONE, select_fn, emit_fn, verify_fn)

#define LOOM_AMDGPU_INTERNAL_DATA_SOURCE_REPORT_ROW(                           \
    op_kind, plan_type, select_fn, emit_fn, verify_fn, source_count_value,     \
    report_kind_value)                                                         \
  LOOM_AMDGPU_INTERNAL_ROW(                                                    \
      op_kind, LOOM_AMDGPU_STORAGE_PLAN_LEADING_SOURCES,                       \
      LOOM_AMDGPU_PRESELECT_NONE,                                              \
      LOOM_AMDGPU_LEADING_SOURCE_COUNT(source_count_value), report_kind_value, \
      select_fn, emit_fn, verify_fn)

#define LOOM_AMDGPU_INTERNAL_DATA_SOURCE_ROW(                                \
    op_kind, plan_type, select_fn, emit_fn, verify_fn, source_count_value)   \
  LOOM_AMDGPU_INTERNAL_DATA_SOURCE_POLICY_ROW(                               \
      op_kind, plan_type, select_fn, emit_fn, verify_fn, source_count_value, \
      LOOM_AMDGPU_PRESELECT_NONE)

#define LOOM_AMDGPU_INTERNAL_DATA_ROW(op_kind, plan_type, select_fn, emit_fn, \
                                      verify_fn)                              \
  LOOM_AMDGPU_INTERNAL_DATA_POLICY_ROW(                                       \
      op_kind, plan_type, select_fn, emit_fn, verify_fn,                      \
      LOOM_AMDGPU_STORAGE_SOURCE_OPERANDS, LOOM_AMDGPU_PRESELECT_NONE)

#define LOOM_AMDGPU_INTERNAL_DATA_STORAGE_ROW(                                 \
    op_kind, plan_type, select_fn, emit_fn, verify_fn, storage_policy_value)   \
  LOOM_AMDGPU_INTERNAL_DATA_POLICY_ROW(op_kind, plan_type, select_fn, emit_fn, \
                                       verify_fn, storage_policy_value,        \
                                       LOOM_AMDGPU_PRESELECT_NONE)

#define LOOM_AMDGPU_STRUCTURAL_DIRECT_STORAGE_ROW \
  LOOM_AMDGPU_INTERNAL_DIRECT_STORAGE_ROW
#define LOOM_AMDGPU_STRUCTURAL_DATA_STORAGE_ROW \
  LOOM_AMDGPU_INTERNAL_DATA_STORAGE_ROW
#define LOOM_AMDGPU_STRUCTURAL_DATA_STORAGE_REPORT_ROW \
  LOOM_AMDGPU_INTERNAL_DATA_STORAGE_REPORT_ROW
#define LOOM_AMDGPU_VALUE_STRUCTURAL_DIRECT_STORAGE_ROW \
  LOOM_AMDGPU_INTERNAL_DIRECT_STORAGE_ROW
#define LOOM_AMDGPU_VALUE_STRUCTURAL_DIRECT_POLICY_ROW \
  LOOM_AMDGPU_INTERNAL_DIRECT_POLICY_ROW
#define LOOM_AMDGPU_VALUE_STRUCTURAL_DATA_STORAGE_ROW \
  LOOM_AMDGPU_INTERNAL_DATA_STORAGE_ROW
#define LOOM_AMDGPU_VALUE_DATA_STORAGE_ROW LOOM_AMDGPU_INTERNAL_DATA_STORAGE_ROW
#define LOOM_AMDGPU_VALUE_DATA_STORAGE_REPORT_ROW \
  LOOM_AMDGPU_INTERNAL_DATA_STORAGE_REPORT_ROW
#define LOOM_AMDGPU_VALUE_DATA_SOURCE_ROW LOOM_AMDGPU_INTERNAL_DATA_SOURCE_ROW
#define LOOM_AMDGPU_VALUE_DATA_SOURCE_POLICY_ROW \
  LOOM_AMDGPU_INTERNAL_DATA_SOURCE_POLICY_ROW
#define LOOM_AMDGPU_MEMORY_DATA_STORAGE_ROW \
  LOOM_AMDGPU_INTERNAL_DATA_STORAGE_ROW
#define LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW \
  LOOM_AMDGPU_INTERNAL_DATA_STORAGE_REPORT_ROW

#define LOOM_AMDGPU_CAPABILITY_SELECT_0(if_enabled, if_disabled) if_disabled
#define LOOM_AMDGPU_CAPABILITY_SELECT_1(if_enabled, if_disabled) if_enabled
#define LOOM_AMDGPU_CAPABILITY_CONCAT_IMPL(lhs, rhs) lhs##rhs
#define LOOM_AMDGPU_CAPABILITY_CONCAT(lhs, rhs) \
  LOOM_AMDGPU_CAPABILITY_CONCAT_IMPL(lhs, rhs)
#define LOOM_AMDGPU_CAPABILITY_SELECT(capability_value, if_enabled, \
                                      if_disabled)                  \
  LOOM_AMDGPU_CAPABILITY_CONCAT(LOOM_AMDGPU_CAPABILITY_SELECT_,     \
                                capability_value)                   \
  (if_enabled, if_disabled)

#define LOOM_AMDGPU_RECIPE_DIRECT_STORAGE_ROW \
  LOOM_AMDGPU_INTERNAL_DIRECT_STORAGE_ROW
#define LOOM_AMDGPU_RECIPE_DATA_ROW LOOM_AMDGPU_INTERNAL_DATA_ROW
#define LOOM_AMDGPU_RECIPE_DATA_STORAGE_ROW \
  LOOM_AMDGPU_INTERNAL_DATA_STORAGE_ROW
#define LOOM_AMDGPU_RECIPE_DATA_STORAGE_REPORT_ROW \
  LOOM_AMDGPU_INTERNAL_DATA_STORAGE_REPORT_ROW
#define LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW LOOM_AMDGPU_INTERNAL_DATA_SOURCE_ROW
#define LOOM_AMDGPU_RECIPE_DATA_SOURCE_REPORT_ROW \
  LOOM_AMDGPU_INTERNAL_DATA_SOURCE_REPORT_ROW
#define LOOM_AMDGPU_RECIPE_CAPABILITY_DATA_STORAGE_ROW(                      \
    op_kind, plan_type, select_fn, emit_fn, verify_fn, storage_policy_value, \
    capability_value)                                                        \
  LOOM_AMDGPU_INTERNAL_DATA_STORAGE_ROW(                                     \
      op_kind, plan_type,                                                    \
      LOOM_AMDGPU_CAPABILITY_SELECT(capability_value, select_fn, NULL),      \
      LOOM_AMDGPU_CAPABILITY_SELECT(capability_value, emit_fn, NULL),        \
      verify_fn,                                                             \
      LOOM_AMDGPU_CAPABILITY_SELECT(capability_value, storage_policy_value,  \
                                    LOOM_AMDGPU_STORAGE_SOURCE_OPERANDS))
#define LOOM_AMDGPU_RECIPE_CAPABILITY_DATA_STORAGE_REPORT_ROW(               \
    op_kind, plan_type, select_fn, emit_fn, verify_fn, storage_policy_value, \
    report_kind_value, capability_value)                                     \
  LOOM_AMDGPU_INTERNAL_DATA_STORAGE_REPORT_ROW(                              \
      op_kind, plan_type,                                                    \
      LOOM_AMDGPU_CAPABILITY_SELECT(capability_value, select_fn, NULL),      \
      LOOM_AMDGPU_CAPABILITY_SELECT(capability_value, emit_fn, NULL),        \
      verify_fn,                                                             \
      LOOM_AMDGPU_CAPABILITY_SELECT(capability_value, storage_policy_value,  \
                                    LOOM_AMDGPU_STORAGE_SOURCE_OPERANDS),    \
      LOOM_AMDGPU_CAPABILITY_SELECT(capability_value, report_kind_value,     \
                                    LOOM_AMDGPU_REPORT_NONE))

#define LOOM_AMDGPU_GENERATED_PRESELECT_DIRECT_POLICY_ROW \
  LOOM_AMDGPU_INTERNAL_DIRECT_POLICY_ROW
#define LOOM_AMDGPU_GENERATED_PRESELECT_DATA_POLICY_ROW \
  LOOM_AMDGPU_INTERNAL_DATA_POLICY_ROW
#define LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW \
  LOOM_AMDGPU_INTERNAL_DATA_SOURCE_POLICY_ROW

#define LOOM_AMDGPU_LEGALITY_ROW(op_kind, verify_fn)                     \
  LOOM_AMDGPU_INTERNAL_ROW(op_kind, LOOM_AMDGPU_STORAGE_SOURCE_OPERANDS, \
                           LOOM_AMDGPU_PRESELECT_NONE, 0,                \
                           LOOM_AMDGPU_REPORT_NONE, NULL, NULL, verify_fn)

#include "loom/target/arch/amdgpu/lower/registry_tables.inl"  // IWYU pragma: keep

#define LOOM_AMDGPU_DISPATCH_TABLE(rows_value)                                 \
  {                                                                            \
      .rows = (rows_value),                                                    \
      .row_count =                                                             \
          (uint8_t)(IREE_ARRAYSIZE(rows_value) +                               \
                    0u * sizeof(char[(IREE_ARRAYSIZE(rows_value) <= UINT8_MAX) \
                                         ? 1                                   \
                                         : -1])),                              \
  }

static const loom_amdgpu_lower_dispatch_table_t
    kAmdgpuDispatchTables[LOOM_DIALECT_BUILTIN_COUNT_] = {
        [LOOM_DIALECT_INDEX] =
            LOOM_AMDGPU_DISPATCH_TABLE(kAmdgpuIndexDispatchRows),
        [LOOM_DIALECT_SCALAR] =
            LOOM_AMDGPU_DISPATCH_TABLE(kAmdgpuScalarDispatchRows),
        [LOOM_DIALECT_SCF] = LOOM_AMDGPU_DISPATCH_TABLE(kAmdgpuScfDispatchRows),
        [LOOM_DIALECT_SANITIZER] =
            LOOM_AMDGPU_DISPATCH_TABLE(kAmdgpuSanitizerDispatchRows),
        [LOOM_DIALECT_BUFFER] =
            LOOM_AMDGPU_DISPATCH_TABLE(kAmdgpuBufferDispatchRows),
        [LOOM_DIALECT_GLOBAL] =
            LOOM_AMDGPU_DISPATCH_TABLE(kAmdgpuGlobalDispatchRows),
        [LOOM_DIALECT_VIEW] =
            LOOM_AMDGPU_DISPATCH_TABLE(kAmdgpuViewDispatchRows),
        [LOOM_DIALECT_VECTOR] =
            LOOM_AMDGPU_DISPATCH_TABLE(kAmdgpuVectorDispatchRows),
        [LOOM_DIALECT_KERNEL] =
            LOOM_AMDGPU_DISPATCH_TABLE(kAmdgpuKernelDispatchRows),
};

#undef LOOM_AMDGPU_DISPATCH_TABLE

#undef LOOM_AMDGPU_GENERATED_PRESELECT_DATA_POLICY_ROW
#undef LOOM_AMDGPU_GENERATED_PRESELECT_DATA_SOURCE_POLICY_ROW
#undef LOOM_AMDGPU_GENERATED_PRESELECT_DIRECT_POLICY_ROW
#undef LOOM_AMDGPU_LEGALITY_ROW
#undef LOOM_AMDGPU_RECIPE_DATA_SOURCE_REPORT_ROW
#undef LOOM_AMDGPU_RECIPE_DATA_SOURCE_ROW
#undef LOOM_AMDGPU_RECIPE_CAPABILITY_DATA_STORAGE_REPORT_ROW
#undef LOOM_AMDGPU_RECIPE_CAPABILITY_DATA_STORAGE_ROW
#undef LOOM_AMDGPU_RECIPE_DATA_STORAGE_REPORT_ROW
#undef LOOM_AMDGPU_RECIPE_DATA_STORAGE_ROW
#undef LOOM_AMDGPU_RECIPE_DATA_ROW
#undef LOOM_AMDGPU_RECIPE_DIRECT_STORAGE_ROW
#undef LOOM_AMDGPU_MEMORY_DATA_STORAGE_REPORT_ROW
#undef LOOM_AMDGPU_MEMORY_DATA_STORAGE_ROW
#undef LOOM_AMDGPU_CAPABILITY_SELECT
#undef LOOM_AMDGPU_CAPABILITY_CONCAT
#undef LOOM_AMDGPU_CAPABILITY_CONCAT_IMPL
#undef LOOM_AMDGPU_CAPABILITY_SELECT_1
#undef LOOM_AMDGPU_CAPABILITY_SELECT_0
#undef LOOM_AMDGPU_VALUE_DATA_STORAGE_REPORT_ROW
#undef LOOM_AMDGPU_VALUE_DATA_SOURCE_POLICY_ROW
#undef LOOM_AMDGPU_VALUE_DATA_SOURCE_ROW
#undef LOOM_AMDGPU_VALUE_DATA_STORAGE_ROW
#undef LOOM_AMDGPU_VALUE_STRUCTURAL_DATA_STORAGE_ROW
#undef LOOM_AMDGPU_VALUE_STRUCTURAL_DIRECT_POLICY_ROW
#undef LOOM_AMDGPU_VALUE_STRUCTURAL_DIRECT_STORAGE_ROW
#undef LOOM_AMDGPU_STRUCTURAL_DIRECT_STORAGE_ROW
#undef LOOM_AMDGPU_STRUCTURAL_DATA_STORAGE_REPORT_ROW
#undef LOOM_AMDGPU_INTERNAL_DATA_STORAGE_ROW
#undef LOOM_AMDGPU_INTERNAL_DATA_ROW
#undef LOOM_AMDGPU_INTERNAL_DATA_SOURCE_ROW
#undef LOOM_AMDGPU_INTERNAL_DATA_SOURCE_REPORT_ROW
#undef LOOM_AMDGPU_INTERNAL_DATA_SOURCE_POLICY_ROW
#undef LOOM_AMDGPU_INTERNAL_DATA_STORAGE_REPORT_ROW
#undef LOOM_AMDGPU_INTERNAL_DATA_POLICY_ROW
#undef LOOM_AMDGPU_INTERNAL_DIRECT_STORAGE_ROW
#undef LOOM_AMDGPU_INTERNAL_DIRECT_ROW
#undef LOOM_AMDGPU_INTERNAL_DIRECT_POLICY_ROW
#undef LOOM_AMDGPU_INTERNAL_ROW
#undef LOOM_AMDGPU_POLICY_BITS
#undef LOOM_AMDGPU_LEADING_SOURCE_COUNT
#undef LOOM_AMDGPU_SOURCE_COUNT
#undef LOOM_AMDGPU_ENUM_MAX_CHECK
#undef LOOM_AMDGPU_OP_INDEX

static const loom_amdgpu_lower_dispatch_row_t*
loom_amdgpu_lower_dispatch_row_from_table(
    loom_op_kind_t op_kind, const loom_amdgpu_lower_dispatch_row_t* rows,
    uint8_t row_count) {
  const uint8_t op_index = loom_op_dialect_index(op_kind);
  if (op_index >= row_count) {
    return NULL;
  }
  const loom_amdgpu_lower_dispatch_row_t* row = &rows[op_index];
  return row->source_op_kind == op_kind ? row : NULL;
}

static const loom_amdgpu_lower_dispatch_row_t*
loom_amdgpu_find_lower_dispatch_row(loom_low_lower_plan_id_t plan_id) {
  if (plan_id > UINT16_MAX) {
    return NULL;
  }
  const loom_op_kind_t op_kind = (loom_op_kind_t)plan_id;
  const uint8_t dialect_id = loom_op_dialect_id(op_kind);
  if (dialect_id >= IREE_ARRAYSIZE(kAmdgpuDispatchTables)) {
    return NULL;
  }
  const loom_amdgpu_lower_dispatch_table_t* table =
      &kAmdgpuDispatchTables[dialect_id];
  if (table->rows == NULL) {
    return NULL;
  }
  return loom_amdgpu_lower_dispatch_row_from_table(op_kind, table->rows,
                                                   table->row_count);
}

static loom_amdgpu_storage_policy_t loom_amdgpu_dispatch_row_storage_policy(
    const loom_amdgpu_lower_dispatch_row_t* row) {
  if (row == NULL) {
    return LOOM_AMDGPU_STORAGE_SOURCE_OPERANDS;
  }
  return row->policy_bits & LOOM_AMDGPU_LOWER_POLICY_STORAGE_MASK;
}

static loom_amdgpu_preselect_policy_t loom_amdgpu_dispatch_row_preselect_policy(
    const loom_amdgpu_lower_dispatch_row_t* row) {
  if (row == NULL) {
    return LOOM_AMDGPU_PRESELECT_NONE;
  }
  return (row->policy_bits & LOOM_AMDGPU_LOWER_POLICY_PRESELECT_MASK) >>
         LOOM_AMDGPU_LOWER_POLICY_PRESELECT_SHIFT;
}

static loom_amdgpu_report_kind_t loom_amdgpu_dispatch_row_report_kind(
    const loom_amdgpu_lower_dispatch_row_t* row) {
  if (row == NULL) {
    return LOOM_AMDGPU_REPORT_NONE;
  }
  return row->report_kind;
}

static uint8_t loom_amdgpu_dispatch_row_leading_source_count(
    const loom_amdgpu_lower_dispatch_row_t* row) {
  if (row == NULL) {
    return 0;
  }
  return row->leading_source_count;
}

static_assert(offsetof(loom_amdgpu_fma_mix_plan_t, sources) == 0,
              "fma mix plan storage policy reads the leading sources array");
static_assert(
    offsetof(loom_amdgpu_packed_ternary_plan_t, sources) == 0,
    "packed ternary plan storage policy reads the leading sources array");
static_assert(offsetof(loom_amdgpu_mulf_mix_plan_t, sources) == 0,
              "mulf mix plan storage policy reads the leading sources array");

#define LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(plan_type, field, index) \
  static_assert(                                                         \
      offsetof(plan_type, field) == sizeof(loom_value_id_t) * (index),   \
      #plan_type "." #field " must match dispatch row storage policy")

LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_address_i64_alu_plan_t, lhs,
                                        0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_address_i64_alu_plan_t, rhs,
                                        1);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_address_i64_alu_plan_t,
                                        addend, 2);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_i64_compare_plan_t, lhs, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_i64_compare_plan_t, rhs, 1);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_scalar_i64_alu_plan_t, lhs,
                                        0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_scalar_i64_alu_plan_t, rhs,
                                        1);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_scalar_i64_ctpop_plan_t,
                                        source, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_scalar_bit_scan_plan_t,
                                        source, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_scalar_conversion_plan_t,
                                        source, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_vector_conversion_plan_t,
                                        source, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(
    loom_amdgpu_vector_16bit_float_conversion_plan_t, source, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_bitpack_plan_t, source, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_bitunpack_plan_t, source,
                                        0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_dotf_plan_t, lhs, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_dotf_plan_t, rhs, 1);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_dotf_plan_t, init, 2);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_vector_compare_plan_t, lhs,
                                        0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_vector_compare_plan_t, rhs,
                                        1);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(
    loom_amdgpu_vector_float_classification_plan_t, input, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_vector_select_plan_t,
                                        condition, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_vector_select_plan_t,
                                        true_value, 1);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_vector_select_plan_t,
                                        false_value, 2);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_clampf_plan_t, value, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_clampf_plan_t, lower, 1);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_clampf_plan_t, upper, 2);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_vector_bitcast_plan_t,
                                        source, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_vector_shuffle_plan_t,
                                        source, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_fragment_repack_plan_t,
                                        source, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_vector_deinterleave_plan_t,
                                        source, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_vector_slice_plan_t, source,
                                        0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_subgroup_shuffle_plan_t,
                                        value, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(
    loom_amdgpu_subgroup_broadcast_first_plan_t, value, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_subgroup_reduce_plan_t,
                                        value, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_subgroup_scan_plan_t, value,
                                        0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_workgroup_scan_plan_t,
                                        value, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_subgroup_ballot_plan_t,
                                        predicate, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_subgroup_vote_any_plan_t,
                                        predicate, 0);
LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD(loom_amdgpu_subgroup_vote_all_plan_t,
                                        predicate, 0);

#undef LOOM_AMDGPU_ASSERT_LEADING_SOURCE_FIELD

static void loom_amdgpu_mark_plan_sources_storage(
    loom_low_lower_context_t* context, const void* plan_data,
    uint8_t source_count) {
  const loom_value_id_t* sources = (const loom_value_id_t*)plan_data;
  for (uint8_t i = 0; i < source_count; ++i) {
    loom_low_lower_require_source_value_storage(context, sources[i]);
  }
}

static void loom_amdgpu_mark_vector_register_map_plan_storage_demands(
    loom_low_lower_context_t* context,
    const loom_amdgpu_vector_register_map_plan_t* plan) {
  IREE_ASSERT_LE(plan->source_count, LOOM_AMDGPU_MAX_SCALARIZED_32BIT_LANES);
  for (uint32_t i = 0; i < plan->source_count; ++i) {
    loom_low_lower_require_source_value_storage(context, plan->sources[i]);
  }
}

static void loom_amdgpu_mark_sanitizer_access_plan_storage_demands(
    loom_low_lower_context_t* context,
    const loom_amdgpu_sanitizer_access_plan_t* plan) {
  loom_amdgpu_mark_source_memory_plan_storage_demands(context,
                                                      plan->address.source);
}

static iree_status_t loom_amdgpu_select_dispatch_row(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_amdgpu_lower_dispatch_row_t* row,
    loom_low_lower_plan_t* out_plan) {
  *out_plan = loom_low_lower_plan_empty();
  if (row == NULL || row->select == NULL) {
    return iree_ok_status();
  }
  return row->select(context, source_op, row, out_plan);
}

static iree_status_t loom_amdgpu_select_target_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t* out_plan) {
  const loom_amdgpu_lower_dispatch_row_t* row =
      loom_amdgpu_find_lower_dispatch_row(source_op->kind);
  return loom_amdgpu_select_dispatch_row(context, source_op, row, out_plan);
}

static iree_status_t loom_amdgpu_select_op(void* user_data,
                                           loom_low_lower_context_t* context,
                                           const loom_op_t* source_op,
                                           loom_low_lower_plan_t* out_plan) {
  (void)user_data;
  return loom_amdgpu_select_target_plan(context, source_op, out_plan);
}

static iree_status_t loom_amdgpu_preselect_op(void* user_data,
                                              loom_low_lower_context_t* context,
                                              const loom_op_t* source_op,
                                              loom_low_lower_plan_t* out_plan) {
  (void)user_data;
  *out_plan = loom_low_lower_plan_empty();
  const loom_amdgpu_lower_dispatch_row_t* row =
      loom_amdgpu_find_lower_dispatch_row(source_op->kind);
  const loom_amdgpu_preselect_policy_t preselect_policy =
      loom_amdgpu_dispatch_row_preselect_policy(row);
  switch (preselect_policy) {
    case LOOM_AMDGPU_PRESELECT_VECTOR_CONSTRUCT_PLAN:
      return loom_amdgpu_preselect_vector_construct_plan(context, source_op,
                                                         out_plan);
    case LOOM_AMDGPU_PRESELECT_TARGET_PLAN:
    case LOOM_AMDGPU_PRESELECT_TARGET_PLAN_FMA_DIAGNOSTIC: {
      IREE_RETURN_IF_ERROR(
          loom_amdgpu_select_dispatch_row(context, source_op, row, out_plan));
      if (preselect_policy ==
              LOOM_AMDGPU_PRESELECT_TARGET_PLAN_FMA_DIAGNOSTIC &&
          loom_low_lower_plan_is_empty(*out_plan)) {
        IREE_RETURN_IF_ERROR(
            loom_amdgpu_emit_fmaf_literal_operand_form_diagnostic(context,
                                                                  source_op));
      }
      return iree_ok_status();
    }
    default:
      return iree_ok_status();
  }
}

static iree_status_t loom_amdgpu_prepare_source_memory(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t* out_plan) {
  (void)user_data;
  const loom_amdgpu_lower_dispatch_row_t* row =
      loom_amdgpu_find_lower_dispatch_row(source_op->kind);
  const loom_amdgpu_storage_policy_t storage =
      loom_amdgpu_dispatch_row_storage_policy(row);
  if (storage == LOOM_AMDGPU_STORAGE_MEMORY_PLAN ||
      storage == LOOM_AMDGPU_STORAGE_FRAGMENT_MEMORY) {
    return loom_amdgpu_select_dispatch_row(context, source_op, row, out_plan);
  }
  return iree_ok_status();
}

static void loom_amdgpu_mark_plan_storage_demands(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t plan) {
  (void)user_data;
  const loom_amdgpu_lower_dispatch_row_t* row =
      loom_amdgpu_find_lower_dispatch_row(plan.id);
  const loom_amdgpu_storage_policy_t storage_policy =
      loom_amdgpu_dispatch_row_storage_policy(row);
  switch (storage_policy) {
    case LOOM_AMDGPU_STORAGE_PLAN_LEADING_SOURCES:
      loom_amdgpu_mark_plan_sources_storage(
          context, plan.target_data,
          loom_amdgpu_dispatch_row_leading_source_count(row));
      return;
    case LOOM_AMDGPU_STORAGE_VECTOR_REGISTER_MAP_PLAN:
      loom_amdgpu_mark_vector_register_map_plan_storage_demands(
          context,
          (const loom_amdgpu_vector_register_map_plan_t*)plan.target_data);
      return;
    case LOOM_AMDGPU_STORAGE_ATOMIC:
      loom_amdgpu_mark_atomic_plan_storage_demands(
          context, source_op,
          (const loom_amdgpu_atomic_plan_t*)plan.target_data);
      return;
    case LOOM_AMDGPU_STORAGE_PREFETCH:
      loom_amdgpu_mark_prefetch_plan_storage_demands(
          context, source_op,
          (const loom_amdgpu_prefetch_plan_t*)plan.target_data);
      return;
    case LOOM_AMDGPU_STORAGE_FRAGMENT_MEMORY:
      if (plan.id == LOOM_OP_SANITIZER_RACE_FRAGMENT_ACCESS) {
        const loom_amdgpu_sanitizer_race_fragment_access_plan_t*
            fragment_access_plan =
                (const loom_amdgpu_sanitizer_race_fragment_access_plan_t*)
                    plan.target_data;
        loom_amdgpu_mark_fragment_memory_address_storage_demands(
            context, &fragment_access_plan->fragment_memory);
      } else {
        loom_amdgpu_mark_fragment_memory_plan_storage_demands(
            context, source_op,
            (const loom_amdgpu_fragment_memory_plan_t*)plan.target_data);
      }
      return;
    case LOOM_AMDGPU_STORAGE_SUBGROUP_BROADCAST:
      loom_amdgpu_mark_subgroup_broadcast_plan_storage_demands(
          context, source_op,
          (const loom_amdgpu_subgroup_broadcast_plan_t*)plan.target_data);
      return;
    case LOOM_AMDGPU_STORAGE_SUBGROUP_SHUFFLE:
      loom_amdgpu_mark_subgroup_shuffle_plan_storage_demands(
          context, source_op,
          (const loom_amdgpu_subgroup_shuffle_plan_t*)plan.target_data);
      return;
    case LOOM_AMDGPU_STORAGE_TABLE_LOOKUP: {
      const loom_amdgpu_table_lookup_plan_t* lookup =
          (const loom_amdgpu_table_lookup_plan_t*)plan.target_data;
      loom_low_lower_require_source_value_storage(context, lookup->table);
      if (lookup->indices != LOOM_VALUE_ID_INVALID) {
        loom_low_lower_require_source_value_storage(context, lookup->indices);
      }
      return;
    }
    case LOOM_AMDGPU_STORAGE_INTEGER_DIVISION:
      loom_amdgpu_mark_integer_division_plan_storage_demands(
          context,
          (const loom_amdgpu_integer_division_plan_t*)plan.target_data);
      return;
    case LOOM_AMDGPU_STORAGE_NONE:
      return;
    case LOOM_AMDGPU_STORAGE_ASYNC_GATHER:
      loom_amdgpu_mark_async_gather_plan_storage_demands(
          context, source_op,
          (const loom_amdgpu_async_gather_plan_t*)plan.target_data);
      return;
#if LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_CLUSTER_GATHER
    case LOOM_AMDGPU_STORAGE_ASYNC_CLUSTER:
      loom_amdgpu_mark_cluster_gather_plan_storage_demands(
          context, source_op,
          (const loom_amdgpu_cluster_gather_plan_t*)plan.target_data);
      return;
#endif  // LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_CLUSTER_GATHER
#if LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_TENSOR_LOAD_TO_LDS
    case LOOM_AMDGPU_STORAGE_ASYNC_TENSOR:
      loom_amdgpu_mark_tensor_load_plan_storage_demands(
          context, source_op,
          (const loom_amdgpu_tensor_load_plan_t*)plan.target_data);
      return;
#endif  // LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_TENSOR_LOAD_TO_LDS
    case LOOM_AMDGPU_STORAGE_MEMORY_PLAN:
      loom_amdgpu_mark_memory_access_plan_storage_demands(
          context, source_op,
          (const loom_amdgpu_memory_access_plan_t*)plan.target_data);
      return;
    case LOOM_AMDGPU_STORAGE_SANITIZER_ACCESS:
      loom_amdgpu_mark_sanitizer_access_plan_storage_demands(
          context,
          (const loom_amdgpu_sanitizer_access_plan_t*)plan.target_data);
      return;
    case LOOM_AMDGPU_STORAGE_VALUE_PLAN:
      loom_amdgpu_mark_value_plan_storage_demands(context, source_op, plan);
      return;
    case LOOM_AMDGPU_STORAGE_VECTOR_CONSTRUCT_PLAN:
      loom_amdgpu_mark_vector_construct_plan_storage_demands(context, source_op,
                                                             plan);
      return;
    default:
      loom_low_lower_require_source_operands_storage(context, source_op);
      return;
  }
}

static iree_string_view_t loom_amdgpu_workgroup_reduce_plan_key(
    const loom_amdgpu_workgroup_reduce_plan_t* plan) {
  return loom_amdgpu_workgroup_reduce_publication_report_key(
      plan->publication_kind);
}

static iree_string_view_t loom_amdgpu_kernel_barrier_plan_key(
    const loom_op_t* source_op, const loom_amdgpu_kernel_barrier_plan_t* plan) {
  switch (plan->kind) {
    case LOOM_AMDGPU_KERNEL_BARRIER_LOWERING_KIND_CONVERGED_SUBGROUP:
      return IREE_SV("amdgpu.kernel_barrier.strategy.converged_subgroup");
    case LOOM_AMDGPU_KERNEL_BARRIER_LOWERING_KIND_S_BARRIER:
      return IREE_SV(
          "amdgpu.kernel_barrier.strategy.s_barrier.workgroup_rendezvous");
    case LOOM_AMDGPU_KERNEL_BARRIER_LOWERING_KIND_LDS_WAIT:
      return loom_kernel_barrier_scope(source_op) == LOOM_ATOMIC_SCOPE_SUBGROUP
                 ? IREE_SV(
                       "amdgpu.kernel_barrier.strategy.lds_wait."
                       "subgroup_scope")
                 : IREE_SV(
                       "amdgpu.kernel_barrier.strategy.lds_wait."
                       "single_subgroup_workgroup");
    case LOOM_AMDGPU_KERNEL_BARRIER_LOWERING_KIND_SPLIT_BARRIER:
      return IREE_SV(
          "amdgpu.kernel_barrier.strategy.split_barrier.workgroup_rendezvous");
    case LOOM_AMDGPU_KERNEL_BARRIER_LOWERING_KIND_SPLIT_ARRIVE:
      return IREE_SV("amdgpu.kernel_barrier.strategy.split_barrier.arrive");
    case LOOM_AMDGPU_KERNEL_BARRIER_LOWERING_KIND_SPLIT_WAIT:
      return IREE_SV("amdgpu.kernel_barrier.strategy.split_barrier.wait");
    case LOOM_AMDGPU_KERNEL_BARRIER_LOWERING_KIND_NONE:
      return iree_string_view_empty();
  }
  return iree_string_view_empty();
}

static iree_string_view_t loom_amdgpu_subgroup_broadcast_plan_key(
    const loom_amdgpu_subgroup_broadcast_plan_t* plan) {
  switch (plan->strategy) {
    case LOOM_AMDGPU_SUBGROUP_BROADCAST_STRATEGY_BPERMUTE:
      return IREE_SV(
          "amdgpu.subgroup_broadcast.strategy.ds_bpermute.full_crossbar");
    case LOOM_AMDGPU_SUBGROUP_BROADCAST_STRATEGY_SCALAR_READLANE:
      return IREE_SV(
          "amdgpu.subgroup_broadcast.strategy.scalar_readlane.named_lane");
    default:
      return iree_string_view_empty();
  }
}

typedef struct loom_amdgpu_subgroup_reduce_strategy_report_row_t {
  // Cross-lane exchange strategy selected for the subgroup tree.
  loom_amdgpu_subgroup_reduce_crosslane_kind_t crosslane_kind;
  // Publication strategy selected for the reduced value.
  loom_amdgpu_subgroup_reduce_publication_kind_t publication_kind;
  // Stable compile-report key for this strategy.
  iree_string_view_t report_key;
} loom_amdgpu_subgroup_reduce_strategy_report_row_t;

static const loom_amdgpu_subgroup_reduce_strategy_report_row_t
    kLoomAmdgpuSubgroupReduceStrategyReportRows[] = {
        {
            .crosslane_kind = LOOM_AMDGPU_SUBGROUP_REDUCE_CROSSLANE_BPERMUTE,
            .publication_kind =
                LOOM_AMDGPU_SUBGROUP_REDUCE_PUBLICATION_ALL_LANES,
            .report_key =
                IREE_SVL("amdgpu.subgroup_reduce.strategy.ds_bpermute."
                         "all_lanes.full_crossbar"),
        },
        {
            .crosslane_kind =
                LOOM_AMDGPU_SUBGROUP_REDUCE_CROSSLANE_DPP_ROW_BPERMUTE,
            .publication_kind =
                LOOM_AMDGPU_SUBGROUP_REDUCE_PUBLICATION_ALL_LANES,
            .report_key =
                IREE_SVL("amdgpu.subgroup_reduce.strategy.dpp_row_bpermute."
                         "all_lanes.row_local_crossbar"),
        },
        {
            .crosslane_kind =
                LOOM_AMDGPU_SUBGROUP_REDUCE_CROSSLANE_DPP_ROW_PERMLANEX16,
            .publication_kind =
                LOOM_AMDGPU_SUBGROUP_REDUCE_PUBLICATION_ALL_LANES,
            .report_key =
                IREE_SVL("amdgpu.subgroup_reduce.strategy.dpp_row_permlanex16."
                         "all_lanes.row_pair"),
        },
        {
            .crosslane_kind =
                LOOM_AMDGPU_SUBGROUP_REDUCE_CROSSLANE_DPP_ROW_PERMLANEX16,
            .publication_kind =
                LOOM_AMDGPU_SUBGROUP_REDUCE_PUBLICATION_SCALAR_BROADCAST,
            .report_key =
                IREE_SVL("amdgpu.subgroup_reduce.strategy.dpp_row_permlanex16."
                         "scalar_broadcast.row_pair"),
        },
};

static iree_string_view_t loom_amdgpu_subgroup_reduce_plan_key(
    const loom_amdgpu_subgroup_reduce_plan_t* plan) {
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(kLoomAmdgpuSubgroupReduceStrategyReportRows); ++i) {
    const loom_amdgpu_subgroup_reduce_strategy_report_row_t* row =
        &kLoomAmdgpuSubgroupReduceStrategyReportRows[i];
    if (row->crosslane_kind == plan->crosslane_kind &&
        row->publication_kind == plan->publication_kind) {
      return row->report_key;
    }
  }
  return iree_string_view_empty();
}

static iree_string_view_t loom_amdgpu_table_lookup_plan_key(
    const loom_amdgpu_table_lookup_plan_t* plan) {
  switch (plan->strategy) {
    case LOOM_AMDGPU_TABLE_LOOKUP_STRATEGY_F32_LADDER:
      return plan->indices == LOOM_VALUE_ID_INVALID
                 ? IREE_SV("amdgpu.table_lookup.strategy.f32_static")
                 : IREE_SV("amdgpu.table_lookup.strategy.f32_ladder");
    case LOOM_AMDGPU_TABLE_LOOKUP_STRATEGY_PACKED_BYTE_PERMUTE_TREE:
      return IREE_SV("amdgpu.table_lookup.strategy.packed_byte_permute_tree");
    default:
      return iree_string_view_empty();
  }
}

#if LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_TENSOR_LOAD_TO_LDS
static iree_string_view_t loom_amdgpu_tensor_memory_plan_key(
    loom_low_lower_context_t* context,
    const loom_amdgpu_tensor_load_plan_t* plan) {
  if (plan->descriptor.descriptor == NULL) {
    return iree_string_view_empty();
  }
  const loom_low_descriptor_set_t* descriptor_set =
      loom_low_lower_context_descriptor_set(context);
  return loom_low_descriptor_set_string(
      descriptor_set, loom_low_descriptor_key_string_ref(
                          descriptor_set, plan->descriptor.descriptor));
}
#endif  // LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_TENSOR_LOAD_TO_LDS

static iree_string_view_t loom_amdgpu_plan_key(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t plan) {
  (void)user_data;
  (void)context;
  const loom_amdgpu_lower_dispatch_row_t* row =
      loom_amdgpu_find_lower_dispatch_row(plan.id);
  switch (loom_amdgpu_dispatch_row_report_kind(row)) {
    case LOOM_AMDGPU_REPORT_KERNEL_BARRIER_STRATEGY:
      if (plan.target_data == NULL) {
        return iree_string_view_empty();
      }
      return loom_amdgpu_kernel_barrier_plan_key(
          source_op,
          (const loom_amdgpu_kernel_barrier_plan_t*)plan.target_data);
    case LOOM_AMDGPU_REPORT_WORKGROUP_REDUCE_PUBLICATION:
      if (plan.target_data == NULL) {
        return iree_string_view_empty();
      }
      return loom_amdgpu_workgroup_reduce_plan_key(
          (const loom_amdgpu_workgroup_reduce_plan_t*)plan.target_data);
    case LOOM_AMDGPU_REPORT_SUBGROUP_REDUCE_STRATEGY:
      if (plan.target_data == NULL) {
        return iree_string_view_empty();
      }
      return loom_amdgpu_subgroup_reduce_plan_key(
          (const loom_amdgpu_subgroup_reduce_plan_t*)plan.target_data);
    case LOOM_AMDGPU_REPORT_SUBGROUP_BROADCAST_STRATEGY:
      if (plan.target_data == NULL) {
        return iree_string_view_empty();
      }
      return loom_amdgpu_subgroup_broadcast_plan_key(
          (const loom_amdgpu_subgroup_broadcast_plan_t*)plan.target_data);
    case LOOM_AMDGPU_REPORT_TABLE_LOOKUP_STRATEGY:
      if (plan.target_data == NULL) {
        return iree_string_view_empty();
      }
      return loom_amdgpu_table_lookup_plan_key(
          (const loom_amdgpu_table_lookup_plan_t*)plan.target_data);
    case LOOM_AMDGPU_REPORT_FRAGMENT_REPACK_STRATEGY:
      if (plan.target_data == NULL) {
        return iree_string_view_empty();
      }
      return loom_amdgpu_fragment_repack_plan_key(
          (const loom_amdgpu_fragment_repack_plan_t*)plan.target_data);
    case LOOM_AMDGPU_REPORT_FRAGMENT_MEMORY_STRATEGY:
      if (plan.target_data == NULL) {
        return iree_string_view_empty();
      }
      return loom_amdgpu_fragment_memory_plan_key(
          (const loom_amdgpu_fragment_memory_plan_t*)plan.target_data);
    case LOOM_AMDGPU_REPORT_VECTOR_16BIT_FLOAT_CONVERSION_STRATEGY:
      if (plan.target_data == NULL) {
        return iree_string_view_empty();
      }
      return loom_amdgpu_vector_16bit_float_conversion_plan_key(
          (const loom_amdgpu_vector_16bit_float_conversion_plan_t*)
              plan.target_data);
#if LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_TENSOR_LOAD_TO_LDS
    case LOOM_AMDGPU_REPORT_TENSOR_MEMORY_PACKET:
      if (plan.target_data == NULL) {
        return iree_string_view_empty();
      }
      return loom_amdgpu_tensor_memory_plan_key(
          context, (const loom_amdgpu_tensor_load_plan_t*)plan.target_data);
#endif  // LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_TENSOR_LOAD_TO_LDS
    case LOOM_AMDGPU_REPORT_VECTOR_TRANSFORM_STRATEGY:
      if (plan.target_data == NULL) {
        return iree_string_view_empty();
      }
      return loom_amdgpu_vector_transform_plan_key(
          (const loom_amdgpu_vector_transform_plan_t*)plan.target_data);
    default:
      return iree_string_view_empty();
  }
}

static iree_status_t loom_amdgpu_describe_plan(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t plan, bool is_elided,
    uint64_t execution_count_plus_one,
    loom_low_lower_plan_report_t* out_report) {
  *out_report = (loom_low_lower_plan_report_t){
      .plan_key = loom_amdgpu_plan_key(user_data, context, source_op, plan),
  };
  const loom_amdgpu_lower_dispatch_row_t* row =
      loom_amdgpu_find_lower_dispatch_row(plan.id);
  switch (loom_amdgpu_dispatch_row_report_kind(row)) {
    case LOOM_AMDGPU_REPORT_MEMORY_PACKETS: {
      if (is_elided) {
        return iree_ok_status();
      }
      const loom_amdgpu_memory_access_plan_t* memory = plan.target_data;
      out_report->cache_policy = loom_amdgpu_memory_cache_policy_report(
          memory->source.cache_policy, memory->packets[0].access.cache);
      return loom_amdgpu_report_memory_plan(context, source_op, memory,
                                            execution_count_plus_one);
    }
    case LOOM_AMDGPU_REPORT_FRAGMENT_MEMORY_STRATEGY: {
      if (is_elided) {
        return iree_ok_status();
      }
      const loom_amdgpu_fragment_memory_plan_t* fragment = plan.target_data;
      out_report->cache_policy = loom_amdgpu_memory_cache_policy_report(
          fragment->source.cache_policy, fragment->cache);
      return loom_amdgpu_report_fragment_memory_plan(
          context, source_op, fragment, execution_count_plus_one);
    }
    case LOOM_AMDGPU_REPORT_ATOMIC_MEMORY: {
      const loom_amdgpu_atomic_plan_t* atomic = plan.target_data;
      out_report->cache_policy = loom_amdgpu_memory_cache_policy_report(
          atomic->source.cache_policy, atomic->cache);
      break;
    }
    case LOOM_AMDGPU_REPORT_ASYNC_GATHER: {
      const loom_amdgpu_async_gather_plan_t* gather = plan.target_data;
      out_report->cache_policy = loom_amdgpu_memory_cache_policy_report(
          gather->source.cache_policy, gather->cache);
      break;
    }
#if LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_CLUSTER_GATHER
    case LOOM_AMDGPU_REPORT_CLUSTER_GATHER: {
      const loom_amdgpu_cluster_gather_plan_t* cluster = plan.target_data;
      out_report->cache_policy = loom_amdgpu_memory_cache_policy_report(
          cluster->source_address.source->cache_policy,
          cluster->source_address.cache);
      break;
    }
#endif  // LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_CLUSTER_GATHER
#if LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_TENSOR_LOAD_TO_LDS
    case LOOM_AMDGPU_REPORT_TENSOR_MEMORY_PACKET: {
      const loom_amdgpu_tensor_load_plan_t* tensor = plan.target_data;
      out_report->cache_policy = tensor->cache_policy;
      break;
    }
#endif  // LOOM_AMDGPU_LOWER_CAPABILITY_ASYNC_TENSOR_LOAD_TO_LDS
    case LOOM_AMDGPU_REPORT_FRAGMENT_REPACK_STRATEGY: {
      const loom_amdgpu_fragment_repack_plan_t* repack_plan = plan.target_data;
      out_report->native_contraction_facts =
          repack_plan->native_contraction_facts;
      out_report->native_transition_facts =
          repack_plan->native_transition_facts;
      if (repack_plan->native_transition_facts != NULL) {
        out_report->native_transition_source_type =
            loom_type_element_type(repack_plan->source_type);
        out_report->native_transition_destination_type =
            loom_type_element_type(repack_plan->result_type);
      }
      break;
    }
    default:
      break;
  }
  return iree_ok_status();
}

static iree_status_t loom_amdgpu_finalize_plan(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_low_lower_plan_t plan) {
  (void)user_data;
  switch (plan.id) {
    case LOOM_OP_KERNEL_WORKGROUP_COUNT:
    case LOOM_OP_KERNEL_CLUSTER_COUNT:
    case LOOM_OP_SANITIZER_RACE_ACCESS:
    case LOOM_OP_SANITIZER_RACE_FRAGMENT_ACCESS:
    case LOOM_OP_SANITIZER_RACE_SYNC:
      return loom_amdgpu_finalize_launch_count_plan(context, source_op, plan);
    case LOOM_OP_BUFFER_LOAD_I8_U:
    case LOOM_OP_BUFFER_STORE_I8:
    case LOOM_OP_VIEW_ATOMIC_LOAD:
    case LOOM_OP_VIEW_ATOMIC_STORE:
    case LOOM_OP_VIEW_LOAD:
    case LOOM_OP_VIEW_STORE:
    case LOOM_OP_VECTOR_LOAD:
    case LOOM_OP_VECTOR_LOAD_MASK:
    case LOOM_OP_VECTOR_STORE:
      loom_amdgpu_finalize_memory_plan(
          context, (loom_amdgpu_memory_access_plan_t*)plan.target_data);
      return iree_ok_status();
    case LOOM_OP_VIEW_ATOMIC_REDUCE:
    case LOOM_OP_VIEW_ATOMIC_RMW:
    case LOOM_OP_VIEW_ATOMIC_CMPXCHG:
    case LOOM_OP_VECTOR_ATOMIC_REDUCE:
    case LOOM_OP_VECTOR_ATOMIC_RMW: {
      loom_amdgpu_atomic_plan_t* atomic =
          (loom_amdgpu_atomic_plan_t*)plan.target_data;
      if (atomic->source.memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL &&
          atomic->address_form == LOOM_AMDGPU_MEMORY_ADDRESS_FORM_DEFAULT) {
        loom_amdgpu_finalize_buffer_extent(context, &atomic->source,
                                           &atomic->buffer_extent);
      }
      return iree_ok_status();
    }
    case LOOM_OP_VECTOR_FRAGMENT_LOAD:
    case LOOM_OP_VECTOR_FRAGMENT_STORE: {
      loom_amdgpu_fragment_memory_plan_t* fragment =
          (loom_amdgpu_fragment_memory_plan_t*)plan.target_data;
      if (fragment->source.memory_space ==
          LOOM_VALUE_FACT_MEMORY_SPACE_DESCRIPTOR) {
        loom_amdgpu_finalize_buffer_extent(context, &fragment->source,
                                           &fragment->buffer_extent);
      }
      return iree_ok_status();
    }
    case LOOM_OP_INDEX_CAST:
      return loom_amdgpu_finalize_index_cast_plan(
          context, (loom_amdgpu_index_cast_plan_t*)plan.target_data);
    case LOOM_OP_SCALAR_DIVSI:
    case LOOM_OP_SCALAR_DIVUI:
    case LOOM_OP_SCALAR_DIVREMSI:
    case LOOM_OP_SCALAR_DIVREMUI:
    case LOOM_OP_SCALAR_REMSI:
    case LOOM_OP_SCALAR_REMUI:
    case LOOM_OP_INDEX_DIV:
    case LOOM_OP_INDEX_DIVREM:
    case LOOM_OP_INDEX_REM:
      return loom_amdgpu_finalize_integer_division_plan(
          context, source_op,
          (loom_amdgpu_integer_division_plan_t*)plan.target_data);
    case LOOM_OP_SCALAR_TRUNCI:
    case LOOM_OP_SCALAR_EXTF:
    case LOOM_OP_SCALAR_FPTRUNC:
    case LOOM_OP_SCALAR_EXTSI:
    case LOOM_OP_SCALAR_EXTUI:
    case LOOM_OP_SCALAR_SITOFP:
    case LOOM_OP_SCALAR_UITOFP:
    case LOOM_OP_SCALAR_FPTOSI:
    case LOOM_OP_SCALAR_FPTOUI:
    case LOOM_OP_SCALAR_BITCAST:
      return loom_amdgpu_finalize_scalar_conversion_plan(
          context, (loom_amdgpu_scalar_conversion_plan_t*)plan.target_data);
    case LOOM_OP_VECTOR_EXTRACT:
      return loom_amdgpu_finalize_vector_extract_plan(
          context, (const loom_amdgpu_vector_extract_plan_t*)plan.target_data);
    case LOOM_OP_KERNEL_SUBGROUP_REDUCE:
    case LOOM_OP_KERNEL_WORKGROUP_REDUCE:
    case LOOM_OP_KERNEL_SUBGROUP_SCAN:
    case LOOM_OP_KERNEL_WORKGROUP_SCAN:
      return loom_amdgpu_finalize_collective_payload(context, plan);
    case LOOM_OP_VECTOR_IOTA:
    case LOOM_OP_VECTOR_FROM_ELEMENTS:
    case LOOM_OP_VECTOR_SPLAT:
    case LOOM_OP_VECTOR_INSERT:
      return loom_amdgpu_finalize_vector_construct_plan(context, plan);
    case LOOM_OP_VECTOR_EXTF:
    case LOOM_OP_VECTOR_FPTRUNC:
    case LOOM_OP_VECTOR_DECODE:
    case LOOM_OP_VECTOR_ENCODE:
      return loom_amdgpu_finalize_vector_16bit_float_conversion_plan(
          context, (const loom_amdgpu_vector_16bit_float_conversion_plan_t*)
                       plan.target_data);
    case LOOM_OP_VECTOR_CONCAT:
    case LOOM_OP_VECTOR_TRANSPOSE:
    case LOOM_OP_VECTOR_SLICE:
    case LOOM_OP_VECTOR_DEINTERLEAVE:
    case LOOM_OP_VECTOR_INTERLEAVE:
    case LOOM_OP_VECTOR_SHUFFLE:
      return loom_amdgpu_finalize_vector_structural_plan(context, source_op,
                                                         plan);
    case LOOM_OP_VECTOR_TRANSFORM:
      return loom_amdgpu_finalize_vector_transform_plan(
          context,
          (const loom_amdgpu_vector_transform_plan_t*)plan.target_data);
    case LOOM_OP_VECTOR_TABLE_LOOKUP:
      return loom_amdgpu_finalize_vector_table_lookup_plan(
          context, (const loom_amdgpu_table_lookup_plan_t*)plan.target_data);
    case LOOM_OP_VECTOR_FRAGMENT_REPACK:
      return loom_amdgpu_finalize_vector_fragment_repack_plan(
          context, source_op,
          (const loom_amdgpu_fragment_repack_plan_t*)plan.target_data);
    default:
      return iree_ok_status();
  }
}

static iree_status_t loom_amdgpu_emit_op(void* user_data,
                                         loom_low_lower_context_t* context,
                                         const loom_op_t* source_op,
                                         loom_low_lower_plan_t plan) {
  (void)user_data;
  const loom_amdgpu_lower_dispatch_row_t* row =
      loom_amdgpu_find_lower_dispatch_row(plan.id);
  return row->emit(context, source_op, row, plan);
}

static iree_status_t loom_amdgpu_finalize_module(
    void* user_data, loom_module_t* module,
    loom_low_lower_module_state_t* module_state,
    iree_arena_allocator_t* scratch_arena) {
  (void)user_data;
  return loom_amdgpu_finalize_sanitizer_module(module, module_state,
                                               scratch_arena);
}

static iree_status_t loom_amdgpu_low_legality_try_verify_op(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled) {
  *out_handled = false;
  const loom_amdgpu_lower_dispatch_row_t* row =
      loom_amdgpu_find_lower_dispatch_row(op->kind);
  if (row == NULL || row->verify == NULL) {
    return iree_ok_status();
  }
  return row->verify(provider, context, op, out_handled);
}

#include "loom/target/arch/amdgpu/contracts/tables.inl"

static const uint16_t kAmdgpuVectorPacketBitCounts[] = {
    LOOM_AMDGPU_MAX_MEMORY_32BIT_LANES * 32u,
};
static const uint16_t kAmdgpuVectorPacketLaneCounts[] = {64u, 32u, 16u,
                                                         8u,  4u,  2u};
static const loom_target_vector_packet_lane_limit_t
    kAmdgpuVectorPacketStructuralLaneLimits[] = {
        {LOOM_SCALAR_TYPE_I1, LOOM_AMDGPU_MAX_SCALARIZED_32BIT_LANES},
};
static_assert(IREE_ARRAYSIZE(kAmdgpuVectorPacketLaneCounts) <=
                  LOOM_TARGET_VECTOR_PACKET_LANE_COUNT_LIMIT,
              "packet lane candidates exceed the shared planner capacity");

static bool loom_amdgpu_source_vector_carrier_supported(
    void* user_data, const loom_target_facts_t* target_facts,
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    loom_value_id_t value_id, loom_type_t source_type) {
  (void)user_data;
  (void)target_facts;
  (void)module;
  (void)fact_table;
  (void)value_id;
  loom_amdgpu_vector_storage_t storage;
  return loom_amdgpu_type_vector_storage(source_type, &storage);
}

static const loom_target_vector_packet_policy_t kAmdgpuVectorPacketPolicy = {
    .native_bit_counts = kAmdgpuVectorPacketBitCounts,
    .native_lane_counts = kAmdgpuVectorPacketLaneCounts,
    .flags = LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_STATIC_BITCAST_STORES |
             LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_DYNAMIC_WINDOW_REPLAY |
             LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_MEMORY_ROOT_COMPONENTS |
             LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_BOUNDARY_PROJECTION,
    .structural_lane_limits = kAmdgpuVectorPacketStructuralLaneLimits,
    .maximum_unpacketized_bit_count =
        LOOM_AMDGPU_MAX_SCALARIZED_32BIT_LANES * 32u,
    .native_bit_count_count = IREE_ARRAYSIZE(kAmdgpuVectorPacketBitCounts),
    .native_lane_count_count = IREE_ARRAYSIZE(kAmdgpuVectorPacketLaneCounts),
    .structural_lane_limit_count =
        IREE_ARRAYSIZE(kAmdgpuVectorPacketStructuralLaneLimits),
};

static const loom_target_bitstream_policy_t kAmdgpuBitstreamPolicy = {
    .word_bit_count = 32u,
    .packet_carrier_supported =
        {
            .fn = loom_amdgpu_source_vector_carrier_supported,
            .user_data = NULL,
        },
};

static const loom_low_lower_policy_t kAmdgpuLowLowerPolicy = {
    // One physical payload register per transfer keeps implicit bulk lowering
    // from expanding the register footprint of each memory operation.
    .bulk_memory_policy = {.memory_spaces =
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN) |
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL) |
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) |
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE) |
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT) |
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_DESCRIPTOR) |
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_GENERIC),
                           .scalar_byte_widths = 1 | 2 | 4,
                           .scalar_alignment = 4},
    .name = IREE_SVL("amdgpu-register-lower"),
    .error_catalog = &loom_amdgpu_error_catalog,
    .vector_packet_policy = &kAmdgpuVectorPacketPolicy,
    .wide_division_strategy = LOOM_TARGET_WIDE_DIVISION_CONSTANT_PLAN,
    .bitstream_policy = &kAmdgpuBitstreamPolicy,
    .source_vector_carrier_supported =
        {
            .fn = loom_amdgpu_source_vector_carrier_supported,
            .user_data = NULL,
        },
    .map_type = {.fn = loom_amdgpu_map_type, .user_data = NULL},
    .source_type_supported = {.fn = loom_amdgpu_source_type_supported,
                              .user_data = NULL},
    .map_value = {.fn = loom_amdgpu_map_value, .user_data = NULL},
    .map_contract_value = {.fn = loom_amdgpu_map_contract_value,
                           .user_data = NULL},
    .map_argument = {.fn = loom_amdgpu_map_argument, .user_data = NULL},
    .join_result_type = loom_amdgpu_join_result_type,
    .native_result_distribution = loom_amdgpu_native_result_distribution,
    .map_abi_layout = {.fn = loom_amdgpu_map_abi_layout, .user_data = NULL},
    .emit_preamble = {.fn = loom_amdgpu_emit_preamble, .user_data = NULL},
    .entry_setup = {.plan = loom_amdgpu_plan_entry_setup,
                    .emit = loom_amdgpu_emit_entry_setup,
                    .user_data = NULL},
    .prepare_branch = {.fn = loom_amdgpu_prepare_branch, .user_data = NULL},
    .control_operand = {.accepts = loom_amdgpu_control_operand_accepts,
                        .prepare = loom_amdgpu_prepare_control_operand,
                        .emit = loom_amdgpu_emit_control_operand,
                        .user_data = NULL},
    .materialize_structural_operand =
        {.fn = loom_amdgpu_materialize_structural_operand, .user_data = NULL},
    .materialize_descriptor_operands = loom_amdgpu_legalize_vop3_scalar_sources,
    .emit_cond_branch = {.fn = loom_amdgpu_emit_cond_branch, .user_data = NULL},
    .contract = LOOM_AMDGPU_CONTRACT,
    .query_op_contract =
        {
            .fn = loom_amdgpu_query_scalar_conversion_contract,
            .user_data = NULL,
            .first_op_kind = LOOM_OP_SCALAR_SITOFP,
            .op_kind_count = LOOM_OP_SCALAR_BITCAST - LOOM_OP_SCALAR_SITOFP + 1,
        },
    .descriptor_matrix =
        {
            .options = loom_amdgpu_descriptor_matrix_options,
            .query = loom_amdgpu_descriptor_matrix_query,
            .attrs = loom_amdgpu_descriptor_matrix_attrs,
            .materialize_operand =
                loom_amdgpu_descriptor_matrix_materialize_operand,
            .user_data = NULL,
        },
    .source_plan_observer = &loom_amdgpu_source_representation_observer,
    .prepare_source_memory = {.fn = loom_amdgpu_prepare_source_memory},
    .retain_source_memory_term_recurrences = true,
    .visibility_model = loom_amdgpu_memory_visibility_model,
    .preselect_op = {.fn = loom_amdgpu_preselect_op, .user_data = NULL},
    .select_op = {.fn = loom_amdgpu_select_op, .user_data = NULL},
    .mark_plan_storage_demands = {.fn = loom_amdgpu_mark_plan_storage_demands,
                                  .user_data = NULL},
    .finalize_plan = {.fn = loom_amdgpu_finalize_plan},
    .describe_plan = {.fn = loom_amdgpu_describe_plan, .user_data = NULL},
    .emit_op = {.fn = loom_amdgpu_emit_op, .user_data = NULL},
    .finalize_module = {.fn = loom_amdgpu_finalize_module, .user_data = NULL},
};

const loom_target_low_legality_provider_t
    loom_amdgpu_low_legality_provider_storage = {
        .name = IREE_SVL("amdgpu"),
        .scope = {.target_stable_id = LOOM_AMDGPU_TARGET_STABLE_ID},
        .builtin_dialect_bits =
            (1u << LOOM_DIALECT_INDEX) | (1u << LOOM_DIALECT_BUFFER) |
            (1u << LOOM_DIALECT_SCALAR) | (1u << LOOM_DIALECT_SANITIZER) |
            (1u << LOOM_DIALECT_VIEW) | (1u << LOOM_DIALECT_VECTOR) |
            (1u << LOOM_DIALECT_KERNEL),
        .try_verify_op = loom_amdgpu_low_legality_try_verify_op,
};

const loom_low_lower_policy_t* loom_amdgpu_low_lower_policy(void) {
  return &kAmdgpuLowLowerPolicy;
}

const loom_target_low_legality_provider_t* loom_amdgpu_low_legality_provider(
    void) {
  return &loom_amdgpu_low_legality_provider_storage;
}

void loom_amdgpu_low_lower_policy_registry_initialize(
    loom_low_lower_policy_registry_t* out_registry) {
  static const loom_low_lower_policy_registry_entry_t kEntries[] = {
#define LOOM_AMDGPU_TARGET_DESCRIPTOR_SET(                              \
    symbol_suffix, bundle_name, snapshot_name, key, stable_id,          \
    descriptor_set_flags, wavefront_size, workgroup_storage_byte_limit) \
  {                                                                     \
      .contract_set_stable_id = stable_id,                              \
      .policy = &kAmdgpuLowLowerPolicy,                                 \
  },
#include "loom/target/arch/amdgpu/target_records_tables.inl"
#undef LOOM_AMDGPU_TARGET_DESCRIPTOR_SET
  };
  loom_low_lower_policy_registry_initialize_from_entries(
      kEntries, IREE_ARRAYSIZE(kEntries), out_registry);
}
