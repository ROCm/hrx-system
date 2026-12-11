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

// Controller-v1 partitions indexed by width minus one. The profile keys and
// immutable data-circuit, DMA, and aperture descriptions cover the same set.
#define LOOM_AIE4_PARTITIONS(X) X(1), X(2), X(3)
extern const loom_xdna_array_family_t loom_aie4_partitions[];

// Group membership uses the dense physical tile ordinal. All admitted
// controller partitions fit in one word.
enum { LOOM_AIE4_TILE_LIMIT = 64 };

static inline uint64_t loom_aie4_tile_bit(
    const loom_xdna_array_family_t* family,
    loom_xdna_tile_coordinate_t coordinate) {
  const iree_host_size_t index =
      loom_xdna_array_physical_tile_index(family, coordinate);
  IREE_ASSERT_LT(index, LOOM_AIE4_TILE_LIMIT);
  return UINT64_C(1) << index;
}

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

// One task selects an ordinal in the pool addressed by (tile, pool_base).
enum { LOOM_AIE4_DMA_SLOT_COUNT = 16 };

loom_aie4_dma_engine_t loom_aie4_dma_engine(loom_xdna_tile_kind_t kind,
                                            loom_xdna_dma_direction_t direction,
                                            uint8_t channel);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_LAYOUT_H_
