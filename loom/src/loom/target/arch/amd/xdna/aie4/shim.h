// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_SHIM_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_SHIM_H_

#include "loom/ir/module.h"
#include "loom/target/arch/amd/xdna/aie4/layout.h"

#ifdef __cplusplus
extern "C" {
#endif

// Resident data read by the controller when installing a shim task.
typedef struct loom_aie4_shim_index_t {
  // Array address of a displacement word, zero for a fixed binding origin.
  uint32_t offset_address;
  // Distance between successive displacement words.
  uint32_t offset_stride;
  // Array address of the first segment length, zero for full segments.
  uint32_t words_address;
  // Distance between successive length words.
  uint32_t words_stride;
  // Descriptors in a shim chain. Zero for ordinary traversals.
  uint8_t segments;
} loom_aie4_shim_index_t;

// Binding traversal delegated to the column's memory DMA.
typedef struct loom_aie4_replay_t {
  // Number of distinct windows in one traversal.
  uint64_t windows;
  // Reads of each packed panel before advancing.
  uint64_t visits;
} loom_aie4_replay_t;

// Converts an explicit Low traversal into native address dimensions. Returns
// the unmet target requirement or an empty view on success.
iree_string_view_t loom_aie4_plan_shim(
    const loom_module_t* module, const loom_op_t* op,
    const loom_xdna_dma_facts_t* shim, uint64_t external, uint32_t length,
    uint32_t period, uint32_t stride, uint64_t records,
    loom_aie4_shim_task_t* task, loom_aie4_replay_t* out_replay);

typedef enum loom_aie4_index_kind_e {
  // A single displaced traversal, possibly strided.
  LOOM_AIE4_INDEX_ORIGIN,
  // A list of segments, one descriptor per distinct selector.
  LOOM_AIE4_INDEX_SEGMENTS,
  // A packed segment staged through column SRAM.
  LOOM_AIE4_INDEX_COLUMN,
} loom_aie4_index_kind_t;

// The binding span covers the displacement and reach of each segment.
iree_string_view_t loom_aie4_plan_index(
    const loom_module_t* module, const loom_xdna_array_family_t* family,
    const loom_op_t* op, const loom_xdna_dma_facts_t* shim, uint64_t external,
    uint32_t length, uint32_t period, uint32_t stride, uint64_t records,
    loom_aie4_index_kind_t kind, loom_aie4_shim_task_t* task,
    loom_aie4_shim_index_t* index);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_SHIM_H_
