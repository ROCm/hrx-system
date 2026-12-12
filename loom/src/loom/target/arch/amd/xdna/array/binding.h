// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// XDNA DMA transfer planning from endpoint storage geometry.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_BINDING_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_BINDING_H_

#include "iree/base/api.h"
#include "loom/analysis/storage_geometry.h"
#include "loom/target/arch/amd/xdna/array/facts.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { LOOM_XDNA_DMA_DIMENSION_CAPACITY = 4 };

// One innermost-first DMA address dimension.
typedef struct loom_xdna_dma_dimension_t {
  // Actual address-generation step in family-native address units.
  uint32_t step_size;
  // Actual number of addresses visited before the next dimension advances, or
  // zero for the outermost dimension.
  uint32_t wrap;
} loom_xdna_dma_dimension_t;

// One finite descriptor and the external range it can address.
typedef struct loom_xdna_array_binding_transfer_t {
  // Byte offset added to the runtime binding base address.
  uint64_t byte_offset;
  // Physical byte span reachable from byte_offset. Transfer planning
  // proves that the offset plus this span fits the DMA address space.
  uint64_t span_byte_length;
  // Number of bytes transferred by each DMA task execution.
  uint32_t byte_length;
  // Actual number of executions requested by the queued DMA task.
  uint16_t task_repeat_count;
  // Number of populated multidimensional address-generator rows.
  uint8_t dimension_count;
  // Innermost-first multidimensional address-generator rows.
  loom_xdna_dma_dimension_t dimensions[LOOM_XDNA_DMA_DIMENSION_CAPACITY];
} loom_xdna_array_binding_transfer_t;

// Admits a DMA transfer for retained endpoint storage geometry and tile facts.
// Logical topology validation has proved the trailing record rank and sequence
// count. This consumes exact coordinates; it does not resolve source IR or
// facts. A scalar wider than one DMA word transfers every word in order.
// Singleton axes consume no address dimension. Adjacent axes with a common
// address progression share an iterator when its wrap fits. Returns false
// with a static reason when native DMA cannot express the layout.
bool loom_xdna_array_resolve_binding_transfer(
    const loom_storage_geometry_t* geometry, uint8_t record_rank,
    const loom_xdna_array_family_t* family, uint64_t binding_view_byte_offset,
    bool partitioned, uint32_t partition_lane,
    uint32_t logical_record_byte_length, uint32_t logical_record_count,
    const loom_xdna_dma_facts_t* dma_facts,
    loom_xdna_array_binding_transfer_t* out_transfer,
    iree_string_view_t* out_reason);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_BINDING_H_
