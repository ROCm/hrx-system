// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE_RODATA_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE_RODATA_H_

#include "loom/codegen/low/lower/lower.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_aie_rodata_rule_t {
  // MOVXM descriptor with a symbolic read-only data immediate.
  uint32_t move;
  // Pointer class used for tile-local addresses.
  uint16_t pointer_class;
} loom_aie_rodata_rule_t;

// Retains the symbol in Low until the worker's tile storage is placed.
iree_status_t loom_aie_emit_rodata_address(const loom_aie_rodata_rule_t* rule,
                                           loom_low_lower_context_t* context,
                                           loom_symbol_ref_t symbol,
                                           loom_location_id_t location,
                                           loom_value_id_t* out_address);

// Selects an embedded definition referenced by a global.load.
iree_status_t loom_aie_select_rodata_plan(const loom_aie_rodata_rule_t* rule,
                                          loom_low_lower_plan_id_t id,
                                          loom_low_lower_context_t* context,
                                          const loom_op_t* source_op,
                                          loom_low_lower_plan_t* out_plan);

// Emits a selected read-only data plan into target Low.
iree_status_t loom_aie_emit_rodata_plan(loom_low_lower_context_t* context,
                                        const loom_op_t* source_op,
                                        loom_low_lower_plan_t plan);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE_RODATA_H_
