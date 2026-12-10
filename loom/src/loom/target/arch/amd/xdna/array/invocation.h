// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_INVOCATION_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_INVOCATION_H_

#include "loom/target/arch/amd/xdna/array/facts.h"
#include "loom/transforms/pipeline/realization.h"

#ifdef __cplusplus
extern "C" {
#endif

// One HAL workgroup launches an entire array. Placement and SRAM allocation
// are part of the executable, independent of launch-time workgroup storage.
iree_status_t loom_xdna_array_capture_launch(loom_pass_t* pass,
                                             const loom_module_t* module,
                                             loom_symbol_ref_t symbol);

// Constructs a pool for each data-bearing tile in column then row order.
// The inventory borrows the coordinate and packing storage from |arena|.
iree_status_t loom_xdna_array_inventory(
    const loom_xdna_array_family_t* family, iree_arena_allocator_t* arena,
    loom_pipeline_realization_inventory_t* inventory);

typedef struct loom_xdna_channel_storage_t {
  // Index in the inventory of SRAM pools.
  uint32_t pool;
  // Byte address of slot zero relative to the start of SRAM.
  uint32_t offset;
  // Distance between consecutive slots in bytes.
  uint32_t stride;
  // Span of one complete record in bytes.
  uint32_t length;
} loom_xdna_channel_storage_t;

// Tests whether the invocation owns specialized, byte-addressable SRAM for
// this protocol. The complete set of slots must fit the bound allocation.
bool loom_xdna_channel_storage(
    const loom_pipeline_invocation_channel_t* channel,
    loom_xdna_channel_storage_t* storage);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_INVOCATION_H_
