// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/ops/registry.h"

#include "loom/target/arch/amd/xdna/aie2/ops/ops.h"

iree_status_t loom_aie2_register_context(loom_context_t* context) {
  iree_host_size_t count = 0;
  const loom_op_vtable_t* const* vtables = loom_aie2_dialect_vtables(&count);
  IREE_RETURN_IF_ERROR(loom_context_register_dialect(context, LOOM_DIALECT_AIE2,
                                                     vtables, (uint16_t)count));
  const loom_op_semantics_t* semantics = loom_aie2_dialect_op_semantics(&count);
  return loom_context_register_dialect_semantics(context, LOOM_DIALECT_AIE2,
                                                 semantics, (uint16_t)count);
}
