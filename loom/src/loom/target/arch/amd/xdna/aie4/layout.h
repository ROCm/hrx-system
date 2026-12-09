// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_LAYOUT_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_LAYOUT_H_

#include "loom/target/arch/amd/xdna/array/facts.h"

#ifdef __cplusplus
extern "C" {
#endif

// The partition's data circuits, DMA limits, and SRAM apertures. A shim and a
// memory tile each span two banks. Engine numbers are local to their direction.
loom_xdna_array_family_t loom_aie4_data_array(uint16_t columns);

typedef struct loom_aie4_switch_port_t {
  // Configuration register relative to this tile's first address row.
  uint32_t offset;
  // The physical slave ID written to a master selector. Zero on masters.
  uint8_t selector;
} loom_aie4_switch_port_t;

// Maps an admitted circuit lane to its native register and selector.
loom_aie4_switch_port_t loom_aie4_switch_port(
    const loom_xdna_stream_port_range_t* range, uint8_t channel);

typedef struct loom_aie4_dma_engine_t {
  // First descriptor register in this engine's accessible pool.
  uint32_t pool_base;
  // Control register followed immediately by the task queue register.
  uint32_t control;
  // Status register for this direction and channel.
  uint32_t status;
} loom_aie4_dma_engine_t;

// Pool identity is (tile, pool_base). All pools have 16 selectors.
loom_aie4_dma_engine_t loom_aie4_dma_engine(loom_xdna_tile_kind_t kind,
                                            loom_xdna_dma_direction_t direction,
                                            uint8_t channel);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_LAYOUT_H_
