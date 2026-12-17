// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie/program_capacity.h"

#include "loom/codegen/low/diagnostics.h"
#include "loom/error/diagnostic.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"

iree_status_t loom_aie_report_program_overflow(
    const loom_module_t* module, const loom_op_t* function_op,
    uint64_t required_byte_length, uint32_t capacity,
    iree_diagnostic_emitter_t emitter) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_function_name(module, function_op)),
      loom_param_u64(required_byte_length),
      loom_param_u64(capacity),
  };
  const loom_diagnostic_emission_t emission = {
      .module = module,
      .op = function_op,
      .error = LOOM_ERR_XDNA_058,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params),
  };
  return iree_diagnostic_emit(emitter, &emission);
}
