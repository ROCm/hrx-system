// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_ARRAY_BODY_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_ARRAY_BODY_H_

#include "loom/target/arch/amd/xdna/aie4/stream_group.h"

#ifdef __cplusplus
extern "C" {
#endif

// Transcribes finite groups, their FIFO circuits and joins in schedule order.
// Worker ordinals and task formats select already realized program symbols.
iree_status_t loom_aie4_emit_array_body(
    loom_builder_t* builder, const loom_pipeline_realization_t* source,
    const loom_aie4_progress_t* workers, const loom_symbol_ref_t* programs,
    bool independent_columns, iree_host_size_t action_count,
    const loom_aie4_action_t* actions);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_ARRAY_BODY_H_
