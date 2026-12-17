// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE_PROGRAM_CAPACITY_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE_PROGRAM_CAPACITY_H_

#include "iree/base/api.h"
#include "loom/error/emitter.h"

#ifdef __cplusplus
extern "C" {
#endif

// Reports an oversized tile program. Layout can stop at the first excess
// packet, so |required_byte_length| is a lower bound on the linked size.
iree_status_t loom_aie_report_program_overflow(
    const loom_module_t* module, const loom_op_t* function_op,
    uint64_t required_byte_length, uint32_t capacity,
    iree_diagnostic_emitter_t emitter);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE_PROGRAM_CAPACITY_H_
