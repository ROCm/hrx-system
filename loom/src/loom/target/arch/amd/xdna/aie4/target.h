// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_TARGET_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_TARGET_H_

#include "loom/ir/context.h"
#include "loom/target/low_descriptor_registry.h"
#include "loom/target/resolved_target.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_builder_t loom_builder_t;

// Registers the AIE4 target record.
iree_status_t loom_aie4_register_context(loom_context_t* context);

// Binds the core and array instruction sets used by the IR tools and compiler.
void loom_aie4_initialize_descriptors(
    loom_target_low_descriptor_registry_t* out_registry);

// Records the selected contract and partition in the output module.
iree_status_t loom_aie4_materialize_definition(
    loom_builder_t* builder, const loom_resolved_target_t* resolved_target,
    loom_symbol_ref_t symbol, loom_location_id_t location);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_TARGET_H_
