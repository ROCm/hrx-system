// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE_REGISTER_OP_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE_REGISTER_OP_H_

#include "loom/codegen/low/lower/lower.h"

#ifdef __cplusplus
extern "C" {
#endif

// Materializes a control register with a single immediate field.
iree_status_t loom_aie_emit_control(loom_low_lower_context_t* context,
                                    loom_location_id_t location,
                                    uint32_t descriptor, uint16_t reg_class,
                                    uint16_t value,
                                    loom_value_id_t* out_control);

// Emits a single-result register instruction without immediate or tied fields.
iree_status_t loom_aie_emit_register_op(loom_low_lower_context_t* context,
                                        loom_location_id_t location,
                                        uint32_t ordinal,
                                        const loom_value_id_t* operands,
                                        iree_host_size_t operand_count,
                                        loom_type_t result_type,
                                        loom_value_id_t* out_value);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE_REGISTER_OP_H_
