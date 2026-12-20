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
#define LOOM_AIE4_WIDE_PARTITIONS(X) X(2), X(3)
#define LOOM_AIE4_PARTITIONS(X) X(1), LOOM_AIE4_WIDE_PARTITIONS(X)
extern const loom_xdna_array_family_t loom_aie4_partitions[];

// Addressable banks of a compute tile's local data memory.
enum { LOOM_AIE4_CORE_BANK_COUNT = 4, LOOM_AIE4_CORE_BANK_BYTES = 32 * 1024 };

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

// Data destinations indexed by dense switch ordinal. The mask excludes
// management ports and the addresses skip holes between register banks.
const loom_aie4_switch_port_t* loom_aie4_switch_masters(
    loom_xdna_tile_kind_t kind, uint32_t* out_mask);

typedef struct loom_aie4_dma_engine_t {
  // First descriptor register in this engine's accessible pool.
  uint32_t pool_base;
  // Control register followed immediately by the task queue register.
  uint32_t control;
  // Status register for this direction and channel.
  uint32_t status;
} loom_aie4_dma_engine_t;

// A concurrent external transfer occupies one shim engine. Worker-local
// FIFO state is instead bounded by the engines on a single compute tile.
enum {
  LOOM_AIE4_COLUMN_LIMIT = 3,
  LOOM_AIE4_COMPUTE_ROWS = 4,
  // All three DMA modules use a 12-bit repeat field and 16 queue entries.
  LOOM_AIE4_TASK_REPEAT_LIMIT = 1 << 12,
  LOOM_AIE4_TASK_QUEUE_DEPTH = 16,
  // The shim has a unit inner step and three programmable outer steps.
  LOOM_AIE4_SHIM_OUTER_AXES = 3,
  // D1.wrap and D2.wrap share the low 24 bits of the shim burst word.
  LOOM_AIE4_SHIM_WRAP_BITS = 12,
  AIE4_SHIM_BURST = 3u << 24,
  AIE4_COLUMN_BD_BYTES = 48,
  // Optional count, period repetitions and byte stride of the outer window.
  LOOM_AIE4_WINDOW_FIELDS = 3,
  LOOM_AIE4_SHIM_SENDERS = 4,
  LOOM_AIE4_SHIM_RECEIVERS = 2,
  LOOM_AIE4_SHIM_POOLS = 2,
  LOOM_AIE4_SHIM_POOL_SLOTS = 16,
  LOOM_AIE4_CORE_SENDERS = 1,
  LOOM_AIE4_CORE_RECEIVERS = 2,
  LOOM_AIE4_TRANSFER_LIMIT =
      LOOM_AIE4_COLUMN_LIMIT *
      (LOOM_AIE4_SHIM_SENDERS + LOOM_AIE4_SHIM_RECEIVERS),
  LOOM_AIE4_CORE_STREAM_LIMIT =
      LOOM_AIE4_CORE_SENDERS + LOOM_AIE4_CORE_RECEIVERS,
  LOOM_AIE4_CORE_LIMIT = LOOM_AIE4_COLUMN_LIMIT * LOOM_AIE4_COMPUTE_ROWS,
  // Every core engine can be live when column SRAM serves some streams.
  LOOM_AIE4_FIFO_LIMIT = LOOM_AIE4_CORE_LIMIT * LOOM_AIE4_CORE_STREAM_LIMIT,
};

typedef struct loom_aie4_core_ring_t {
  // Compute iteration wrap and stride for the local slots.
  uint32_t iteration;
  // Local index of the free credit lock. The next lock counts ready records.
  uint8_t free_lock;
  // Initial free credits. Zero at an endpoint outside a compute tile.
  uint8_t capacity;
} loom_aie4_core_ring_t;

typedef struct loom_aie4_core_usage_t {
  // Placement of this member of the program group.
  loom_xdna_tile_coordinate_t tile;
  // Available SRAM below this worker's private footprint.
  uint32_t resident_capacity;
  // Used free and ready locks.
  uint16_t locks;
  // Occupied send and receive engines, respectively.
  uint8_t channels[2];
} loom_aie4_core_usage_t;

// Selects a DMA iterator and reserves the direction and credit locks in the
// worker's local SRAM. Returns an unmet requirement or an empty view.
iree_string_view_t loom_aie4_plan_core_ring(const loom_xdna_tile_facts_t* tile,
                                            loom_aie4_core_usage_t* usage,
                                            uint32_t direction, uint32_t offset,
                                            uint32_t length, uint32_t capacity,
                                            uint32_t stride, uint32_t lock,
                                            loom_aie4_core_ring_t* out_ring);

typedef struct loom_aie4_shim_task_t {
  // Reach of the complete address traversal in bytes, including gaps.
  uint64_t span;
  // Number of records moved per shim descriptor execution.
  uint32_t records_per_issue;
  // Outermost iterator wrap and step between executions.
  uint32_t iteration;
  // D0 through D2 wrap counts. Zero disables the rest of the dimensions.
  uint32_t wraps[LOOM_AIE4_SHIM_OUTER_AXES];
  // D1 through D3 steps in words. D0 is implicitly consecutive.
  uint32_t steps[LOOM_AIE4_SHIM_OUTER_AXES];
} loom_aie4_shim_task_t;

// Advances an external address once per descriptor execution. The other
// dimensions can still traverse the words of a single record.
static inline bool loom_aie4_shim_iterator(const loom_xdna_dma_facts_t* shim,
                                           uint64_t period,
                                           uint64_t word_stride,
                                           loom_aie4_shim_task_t* task) {
  if (period > (UINT64_C(1) << shim->iteration_bits) ||
      word_stride >= (UINT64_C(1) << shim->step_size_bits)) {
    return false;
  }
  task->iteration = ((uint32_t)(period - 1) << 22) | (uint32_t)word_stride;
  return true;
}

// D0 consumes consecutive words, D1 completes one selected prefix and
// D2 advances by pitch bytes. A task writer selects whole groups of
// records per row. With group zero the total word count encodes D1.
iree_string_view_t loom_aie4_plan_selected_rows(
    const loom_xdna_dma_facts_t* shim, uint32_t length, uint32_t period,
    uint64_t rows, uint64_t pitch, uint32_t group, loom_aie4_shim_task_t* task);

// Extends the record's address axes with its period, visits per window,
// and distinct windows. All steps and the record length are in words.
// The existing word dimensions and span in task are preserved. When
// each execution gets a new origin, every axis must fit in that issue.
bool loom_aie4_shim_traversal(const loom_xdna_dma_facts_t* shim, uint32_t words,
                              uint32_t axes, uint32_t extent, uint32_t step,
                              uint32_t period, uint32_t record_step,
                              uint64_t visits, uint64_t windows,
                              uint64_t window_step, bool allow_iteration,
                              loom_aie4_shim_task_t* task);

// Address walk of a memory tile sender reusing a packed input panel.
typedef struct loom_aie4_panel_t {
  // Words sent in each descriptor execution, including repeated visits.
  uint32_t read_words;
  // Contiguous words before wrapping, or zero for a linear read.
  uint16_t columns;
  // Contiguous rows before returning to the origin, or zero for one row.
  uint16_t rows;
  // Words advanced per execution, or zero for a panel refilled in place.
  uint32_t step;
  // Last packed window before returning to the first one.
  uint8_t last_window;
} loom_aie4_panel_t;

// Returns the number of executions per panel or zero if unrepresentable.
// A live relay has one panel in SRAM and returns one credit per execution.
// Preloaded panels must advance exactly once after all visits to each.
uint8_t loom_aie4_plan_panel(const loom_xdna_tile_facts_t* memory,
                             uint32_t words, uint64_t visits, uint64_t windows,
                             loom_aie4_panel_t* out_panel);

loom_aie4_dma_engine_t loom_aie4_dma_engine(loom_xdna_tile_kind_t kind,
                                            loom_xdna_dma_direction_t direction,
                                            uint8_t channel);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_LAYOUT_H_
