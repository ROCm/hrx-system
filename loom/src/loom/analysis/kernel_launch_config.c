// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/kernel_launch_config.h"

#include <inttypes.h>

#include "loom/analysis/host_scalar_function.h"
#include "loom/ops/func/ops.h"

loom_kernel_launch_config_function_t loom_kernel_launch_config_function_bind(
    const loom_module_t* module, loom_func_like_t function) {
  const loom_symbol_ref_t symbol_ref = loom_func_like_callee(function);
  const loom_symbol_t* symbol = &module->symbols.entries[symbol_ref.symbol_id];
  const loom_block_t* block =
      loom_region_const_entry_block(loom_func_like_body(function));
  const loom_value_slice_t results = loom_func_return_operands(block->last_op);
  uint16_t argument_count = 0;
  const loom_value_id_t* argument_ids =
      loom_func_like_arg_ids(function, &argument_count);
  return (loom_kernel_launch_config_function_t){
      .function = function,
      .name = loom_string_table_get(&module->strings, symbol->name_id),
      .argument_ids = argument_ids,
      .result_ids = results.values,
      .argument_count = argument_count,
  };
}

static iree_status_t loom_kernel_launch_config_check_u32(
    iree_string_view_t function_name, const char* field_name, int64_t value,
    bool require_nonzero, uint32_t* out_value) {
  if (value < (require_nonzero ? 1 : 0) || value > UINT32_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "launch config function '@%.*s' %s value %" PRId64
                            " is outside its u32 domain",
                            (int)function_name.size, function_name.data,
                            field_name, value);
  }
  *out_value = (uint32_t)value;
  return iree_ok_status();
}

iree_status_t loom_kernel_launch_config_function_evaluate(
    const loom_module_t* module,
    const loom_kernel_launch_config_function_t* function,
    const uint64_t* workload_argument_bits,
    iree_host_size_t workload_argument_count,
    loom_pass_value_fact_owner_t* fact_owner,
    loom_kernel_launch_config_t* out_config) {
  const loom_host_scalar_function_t host_function = {
      .function = function->function,
      .name = function->name,
      .argument_ids = function->argument_ids,
      .result_ids = function->result_ids,
      .argument_count = function->argument_count,
      .result_count = LOOM_KERNEL_LAUNCH_CONFIG_RESULT_COUNT,
  };
  int64_t results[LOOM_KERNEL_LAUNCH_CONFIG_RESULT_COUNT] = {0};
  iree_status_t status = loom_host_scalar_function_evaluate(
      module, &host_function, workload_argument_bits, workload_argument_count,
      fact_owner, results);

  loom_kernel_launch_config_t config = {
      .fields = LOOM_KERNEL_LAUNCH_CONFIG_FIELD_FLAG_WORKGROUP_COUNT |
                LOOM_KERNEL_LAUNCH_CONFIG_FIELD_FLAG_WORKGROUP_SIZE |
                LOOM_KERNEL_LAUNCH_CONFIG_FIELD_FLAG_WORKGROUP_CLUSTER_SIZE |
                LOOM_KERNEL_LAUNCH_CONFIG_FIELD_FLAG_SUBGROUP_SIZE |
                LOOM_KERNEL_LAUNCH_CONFIG_FIELD_FLAG_WORKGROUP_STORAGE_BYTES,
  };
#define LOOM_EXTRACT_U32(field, result, nonzero)                          \
  if (iree_status_is_ok(status)) {                                        \
    status = loom_kernel_launch_config_check_u32(                         \
        function->name, #field, results[result], nonzero, &config.field); \
  }
  LOOM_EXTRACT_U32(workgroup_count.x,
                   LOOM_KERNEL_LAUNCH_CONFIG_RESULT_WORKGROUP_COUNT_X, false);
  LOOM_EXTRACT_U32(workgroup_count.y,
                   LOOM_KERNEL_LAUNCH_CONFIG_RESULT_WORKGROUP_COUNT_Y, false);
  LOOM_EXTRACT_U32(workgroup_count.z,
                   LOOM_KERNEL_LAUNCH_CONFIG_RESULT_WORKGROUP_COUNT_Z, false);
  LOOM_EXTRACT_U32(workgroup_size.x,
                   LOOM_KERNEL_LAUNCH_CONFIG_RESULT_WORKGROUP_SIZE_X, true);
  LOOM_EXTRACT_U32(workgroup_size.y,
                   LOOM_KERNEL_LAUNCH_CONFIG_RESULT_WORKGROUP_SIZE_Y, true);
  LOOM_EXTRACT_U32(workgroup_size.z,
                   LOOM_KERNEL_LAUNCH_CONFIG_RESULT_WORKGROUP_SIZE_Z, true);
  LOOM_EXTRACT_U32(workgroup_cluster_size.x,
                   LOOM_KERNEL_LAUNCH_CONFIG_RESULT_WORKGROUP_CLUSTER_SIZE_X,
                   true);
  LOOM_EXTRACT_U32(workgroup_cluster_size.y,
                   LOOM_KERNEL_LAUNCH_CONFIG_RESULT_WORKGROUP_CLUSTER_SIZE_Y,
                   true);
  LOOM_EXTRACT_U32(workgroup_cluster_size.z,
                   LOOM_KERNEL_LAUNCH_CONFIG_RESULT_WORKGROUP_CLUSTER_SIZE_Z,
                   true);
  LOOM_EXTRACT_U32(subgroup_size,
                   LOOM_KERNEL_LAUNCH_CONFIG_RESULT_SUBGROUP_SIZE, false);
#undef LOOM_EXTRACT_U32
  if (iree_status_is_ok(status)) {
    const int64_t storage_bytes =
        results[LOOM_KERNEL_LAUNCH_CONFIG_RESULT_WORKGROUP_STORAGE_BYTES];
    if (storage_bytes < 0) {
      status = iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "launch config function '@%.*s' workgroup_storage_bytes value "
          "%" PRId64 " is outside its u64 domain",
          (int)function->name.size, function->name.data, storage_bytes);
    } else {
      config.workgroup_storage_bytes = (uint64_t)storage_bytes;
    }
  }

  if (iree_status_is_ok(status)) {
    *out_config = config;
  }
  return status;
}
