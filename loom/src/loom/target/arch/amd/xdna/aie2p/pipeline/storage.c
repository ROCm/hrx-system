// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2p/pipeline/storage.h"

iree_status_t loom_aie2p_native_select_storage_accesses(
    loom_aie2p_native_context_t* context,
    const loom_pipeline_invocation_t* invocation,
    const loom_pipeline_worker_t* source, loom_aie2p_native_worker_t* worker,
    bool* out_valid) {
  return loom_xdna_worker_select_storage(context->pass, context->code.module,
                                         context->family, &context->inventory,
                                         worker->tile->coordinate, invocation,
                                         source, &worker->storage, out_valid);
}

static iree_status_t loom_aie2p_native_address(
    loom_aie2p_worker_builder_t* context, loom_builder_t* builder,
    uint32_t address, loom_value_id_t* out_value) {
  const loom_named_attr_t attribute = {.name_id = context->integer_name,
                                       .value = loom_attr_i64(address)};
  return loom_aie2p_worker_op(
      context, builder, AIE2P_CORE_DESCRIPTOR_REF_MATERIALIZE_LOCAL_ADDRESS_I32,
      NULL, 0, loom_make_named_attr_slice(&attribute, 1),
      &context->address_type, out_value);
}

iree_status_t loom_aie2p_native_address_helper(
    loom_aie2p_native_context_t* context, uint32_t address,
    loom_symbol_ref_t* out_symbol) {
  loom_builder_t builder;
  loom_op_t* function;
  IREE_RETURN_IF_ERROR(loom_aie2p_worker_helper(
      &context->code, NULL, 0, &context->code.address_type, 1, &builder,
      out_symbol, &function));
  loom_value_id_t result;
  IREE_RETURN_IF_ERROR(
      loom_aie2p_native_address(&context->code, &builder, address, &result));
  return loom_aie2p_worker_return(&builder, &result, 1);
}

iree_status_t loom_aie2p_native_materialize_storage_accesses(
    loom_aie2p_native_context_t* context, loom_rewriter_t* rewriter,
    const loom_aie2p_native_worker_t* worker,
    const loom_pipeline_worker_materialization_t* instance) {
  for (iree_host_size_t i = 0; i < worker->storage.count;) {
    const loom_xdna_worker_capture_t* access = &worker->storage.accesses[i];
    loom_symbol_ref_t helper;
    IREE_RETURN_IF_ERROR(
        loom_aie2p_native_address_helper(context, access->address, &helper));
    IREE_RETURN_IF_ERROR(loom_xdna_worker_bind_allocation(
        rewriter, instance, &worker->storage, helper, &i));
  }
  return iree_ok_status();
}
