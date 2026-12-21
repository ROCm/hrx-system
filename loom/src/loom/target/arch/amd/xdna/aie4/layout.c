// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/layout.h"

#include "iree/base/internal/math.h"

// Single-application data circuits. Each row in kConnections is a mask of
// dense master ordinals, indexed by slave. Physical selector IDs include holes
// for the control and trace ports. See docs/reference/amd/xdna/dma.md.

static const loom_xdna_stream_port_range_t kPorts[] = {
    {LOOM_XDNA_TILE_KIND_SHIM_NOC, LOOM_XDNA_STREAM_DIRECTION_MASTER,
     LOOM_XDNA_STREAM_PORT_DMA, 0, 2, 0},
    {LOOM_XDNA_TILE_KIND_SHIM_NOC, LOOM_XDNA_STREAM_DIRECTION_MASTER,
     LOOM_XDNA_STREAM_PORT_WEST, 2, 2, 0},
    {LOOM_XDNA_TILE_KIND_SHIM_NOC, LOOM_XDNA_STREAM_DIRECTION_MASTER,
     LOOM_XDNA_STREAM_PORT_NORTH, 4, 4, 0},
    {LOOM_XDNA_TILE_KIND_SHIM_NOC, LOOM_XDNA_STREAM_DIRECTION_MASTER,
     LOOM_XDNA_STREAM_PORT_EAST, 8, 2, 0},
    {LOOM_XDNA_TILE_KIND_SHIM_NOC, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
     LOOM_XDNA_STREAM_PORT_DMA, 0, 4, 0},
    {LOOM_XDNA_TILE_KIND_SHIM_NOC, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
     LOOM_XDNA_STREAM_PORT_WEST, 4, 2, 4},
    {LOOM_XDNA_TILE_KIND_SHIM_NOC, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
     LOOM_XDNA_STREAM_PORT_NORTH, 6, 4, 6},
    {LOOM_XDNA_TILE_KIND_SHIM_NOC, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
     LOOM_XDNA_STREAM_PORT_EAST, 10, 2, 10},
    {LOOM_XDNA_TILE_KIND_MEMORY, LOOM_XDNA_STREAM_DIRECTION_MASTER,
     LOOM_XDNA_STREAM_PORT_DMA, 0, 8, 0},
    {LOOM_XDNA_TILE_KIND_MEMORY, LOOM_XDNA_STREAM_DIRECTION_MASTER,
     LOOM_XDNA_STREAM_PORT_SOUTH, 8, 4, 0},
    {LOOM_XDNA_TILE_KIND_MEMORY, LOOM_XDNA_STREAM_DIRECTION_MASTER,
     LOOM_XDNA_STREAM_PORT_NORTH, 12, 8, 0},
    {LOOM_XDNA_TILE_KIND_MEMORY, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
     LOOM_XDNA_STREAM_PORT_DMA, 0, 10, 12},
    {LOOM_XDNA_TILE_KIND_MEMORY, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
     LOOM_XDNA_STREAM_PORT_SOUTH, 10, 4, 22},
    {LOOM_XDNA_TILE_KIND_MEMORY, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
     LOOM_XDNA_STREAM_PORT_NORTH, 14, 4, 26},
    {LOOM_XDNA_TILE_KIND_COMPUTE, LOOM_XDNA_STREAM_DIRECTION_MASTER,
     LOOM_XDNA_STREAM_PORT_DMA, 0, 2, 0},
    {LOOM_XDNA_TILE_KIND_COMPUTE, LOOM_XDNA_STREAM_DIRECTION_MASTER,
     LOOM_XDNA_STREAM_PORT_SOUTH, 2, 4, 0},
    {LOOM_XDNA_TILE_KIND_COMPUTE, LOOM_XDNA_STREAM_DIRECTION_MASTER,
     LOOM_XDNA_STREAM_PORT_WEST, 6, 2, 0},
    {LOOM_XDNA_TILE_KIND_COMPUTE, LOOM_XDNA_STREAM_DIRECTION_MASTER,
     LOOM_XDNA_STREAM_PORT_NORTH, 8, 8, 0},
    {LOOM_XDNA_TILE_KIND_COMPUTE, LOOM_XDNA_STREAM_DIRECTION_MASTER,
     LOOM_XDNA_STREAM_PORT_EAST, 16, 2, 0},
    {LOOM_XDNA_TILE_KIND_COMPUTE, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
     LOOM_XDNA_STREAM_PORT_DMA, 0, 1, 30},
    {LOOM_XDNA_TILE_KIND_COMPUTE, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
     LOOM_XDNA_STREAM_PORT_SOUTH, 1, 8, 31},
    {LOOM_XDNA_TILE_KIND_COMPUTE, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
     LOOM_XDNA_STREAM_PORT_WEST, 9, 2, 39},
    {LOOM_XDNA_TILE_KIND_COMPUTE, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
     LOOM_XDNA_STREAM_PORT_NORTH, 11, 4, 41},
    {LOOM_XDNA_TILE_KIND_COMPUTE, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
     LOOM_XDNA_STREAM_PORT_EAST, 15, 2, 45},
    {LOOM_XDNA_TILE_KIND_COMPUTE, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
     LOOM_XDNA_STREAM_PORT_CORE, 17, 1, 47},
};

static const uint32_t kConnections[] = {
    0x3fd,   0x3fc,   0x3fe,   0x3fc,   0x3f7,   0x3fb,   0x31f,   0x32f,
    0x34f,   0x38f,   0x1ff,   0x2ff,   0xff101, 0xff202, 0xff104, 0xff208,
    0x1f00,  0xff410, 0xff820, 0xff440, 0xff880, 0x10f00, 0xff10d, 0xff20e,
    0xff4d0, 0xff8e0, 0x1f07,  0x2f0b,  0x10f73, 0x20fb3, 0x3fffd, 0x3ffc7,
    0x3ffcb, 0x3ffc3, 0x3ffc3, 0x3ffd3, 0x3ffe3, 0x3ffc3, 0x3ffc3, 0x3ff7f,
    0x3ffbf, 0x301ff, 0x302ff, 0x310ff, 0x320ff, 0x1ffff, 0x2ffff, 0x3fffc};
static const loom_aie4_switch_port_t kRegisters[] = {
    // Shim master ports.
    {0x8000, 0},
    {0x48000, 0},
    {0x8018, 0},
    {0x801c, 0},
    {0x8020, 0},
    {0x8024, 0},
    {0x48020, 0},
    {0x48024, 0},
    {0x802c, 0},
    {0x8030, 0},
    // Shim slave ports.
    {0x8040, 0},
    {0x8044, 1},
    {0x48040, 2},
    {0x48044, 3},
    {0x805c, 14},
    {0x8060, 15},
    {0x8064, 18},
    {0x8068, 19},
    {0x48064, 20},
    {0x48068, 21},
    {0x806c, 22},
    {0x8070, 23},
    // Memory master ports.
    {0x20000, 0},
    {0x20004, 0},
    {0x20008, 0},
    {0x2000c, 0},
    {0x60000, 0},
    {0x60004, 0},
    {0x60008, 0},
    {0x6000c, 0},
    {0x20014, 0},
    {0x20018, 0},
    {0x60014, 0},
    {0x60018, 0},
    {0x20020, 0},
    {0x20024, 0},
    {0x20028, 0},
    {0x2002c, 0},
    {0x60020, 0},
    {0x60024, 0},
    {0x60028, 0},
    {0x6002c, 0},
    // Memory slave ports.
    {0x20040, 0},
    {0x20044, 1},
    {0x20048, 2},
    {0x2004c, 3},
    {0x20050, 4},
    {0x60040, 6},
    {0x60044, 7},
    {0x60048, 8},
    {0x6004c, 9},
    {0x60050, 10},
    {0x2005c, 14},
    {0x20060, 15},
    {0x6005c, 18},
    {0x60060, 19},
    {0x2006c, 22},
    {0x20070, 23},
    {0x6006c, 25},
    {0x60070, 26},
    // Compute master ports.
    {0xb4008, 0},
    {0xb400c, 0},
    {0xb4018, 0},
    {0xb401c, 0},
    {0xb4024, 0},
    {0xb4028, 0},
    {0xb4030, 0},
    {0xb4034, 0},
    {0xb4040, 0},
    {0xb4044, 0},
    {0xb4048, 0},
    {0xb404c, 0},
    {0xb4050, 0},
    {0xb4054, 0},
    {0xb4058, 0},
    {0xb405c, 0},
    {0xb4060, 0},
    {0xb4064, 0},
    // Compute slave ports.
    {0xb4104, 1},
    {0xb4114, 5},
    {0xb4118, 6},
    {0xb411c, 7},
    {0xb4120, 8},
    {0xb4124, 9},
    {0xb4128, 10},
    {0xb412c, 11},
    {0xb4130, 12},
    {0xb4134, 13},
    {0xb4138, 14},
    {0xb4144, 17},
    {0xb4148, 18},
    {0xb4150, 20},
    {0xb4154, 21},
    {0xb415c, 23},
    {0xb4160, 24},
    {0xb4100, 0},
};
static const uint8_t kPortStarts[][2] = {{0, 10}, {22, 42}, {60, 78}};
static const loom_xdna_tile_row_t kRows[] = {
    {0, 0, {0, 0}},   {1, 1, {4, 2}},   {2, 6, {14, 10}},
    {2, 7, {15, 12}}, {2, 8, {16, 14}}, {2, 9, {17, 16}},
};

static const uint8_t kLastRows[] = {0, 5, 5, 5, 5, 5, 6, 7, 8, 9};
// Each channel has its own task queue. The compute queues share one descriptor
// pool, each shim bank shares one pool, and memory queues have private pools.
static const loom_aie4_dma_engine_t kEngines[] = {
    {0x18000, 0x18550, 0x18580}, {0x18000, 0x18558, 0x18584},
    {0x58000, 0x58550, 0x58580}, {0x58000, 0x58558, 0x58584},
    {0x18000, 0x18540, 0x18570}, {0x58000, 0x58540, 0x58570},
    {0x8c00, 0x9e60, 0x9f00},    {0x8f00, 0x9e68, 0x9f04},
    {0x9200, 0x9e70, 0x9f08},    {0x9500, 0x9e78, 0x9f0c},
    {0x9800, 0x9e80, 0x9f10},    {0x48c00, 0x49e60, 0x49f00},
    {0x48f00, 0x49e68, 0x49f04}, {0x49200, 0x49e70, 0x49f08},
    {0x49500, 0x49e78, 0x49f0c}, {0x49800, 0x49e80, 0x49f10},
    {0x8000, 0x9e00, 0x9ed0},    {0x8300, 0x9e08, 0x9ed4},
    {0x8600, 0x9e10, 0x9ed8},    {0x8900, 0x9e18, 0x9edc},
    {0x48000, 0x49e00, 0x49ed0}, {0x48300, 0x49e08, 0x49ed4},
    {0x48600, 0x49e10, 0x49ed8}, {0x48900, 0x49e18, 0x49edc},
    {0xac000, 0xace10, 0xacf10}, {0xac000, 0xace00, 0xacf00},
    {0xac000, 0xace08, 0xacf04},
};

static const loom_xdna_dma_channel_t kChannels[] = {
    {0x1, 0},  {0x0, 1},  {0x2, 2},   {0x0, 3}, {0x1, 0},  {0x4, 1},  {0x1, 0},
    {0x2, 1},  {0x4, 2},  {0x8, 3},   {0x0, 4}, {0x10, 5}, {0x20, 6}, {0x40, 7},
    {0x80, 8}, {0x0, 9},  {0x1, 0},   {0x2, 1}, {0x4, 2},  {0x8, 3},  {0x20, 4},
    {0x40, 5}, {0x80, 6}, {0x100, 7}, {0x1, 0}, {0x1, 0},  {0x0, 1}};
enum {
  AIE4_LOCAL_ADDRESS = 0xe0000,
  AIE4_LOCAL_CAPACITY = LOOM_AIE4_CORE_BANK_BYTES * LOOM_AIE4_CORE_BANK_COUNT,
  // A core executing near the top of PM can fault on instruction fetch.
  AIE4_PROGRAM_CAPACITY = 32 * 1024 - 256,
};

static const loom_xdna_address_window_t kWindows[] = {
    {.name = "local",
     .base = AIE4_LOCAL_ADDRESS,
     .capacity = AIE4_LOCAL_CAPACITY,
     .lock_selector_base = 48,
     .owner_kind = LOOM_XDNA_TILE_KIND_COMPUTE},
};

static const loom_xdna_tile_facts_t kTiles[] = {
    {.kind = LOOM_XDNA_TILE_KIND_SHIM_NOC,
     .first_row = 0,
     .row_count = 1,
     .dma = {.stream_port = LOOM_XDNA_STREAM_PORT_DMA,
             .channel_counts = {LOOM_AIE4_SHIM_SENDERS,
                                LOOM_AIE4_SHIM_RECEIVERS},
             .channels = {kChannels + 0, kChannels + 4},
             .address_maximum = UINT64_C(1) << 57,
             .address_dimension_count = 1 + LOOM_AIE4_SHIM_OUTER_AXES,
             .address_alignment = 4,
             .address_encoding_shift = 0,
             .maximum_encoded_transfer_length = UINT32_MAX,
             .maximum_task_repeat_count = LOOM_AIE4_TASK_REPEAT_LIMIT,
             .task_queue_depth = LOOM_AIE4_TASK_QUEUE_DEPTH,
             .step_size_bits = 22,
             .wrap_bits = 12,
             .iteration_bits = 6,
             .transfer_length_granularity = 4,
             .buffer_descriptor_count =
                 LOOM_AIE4_SHIM_POOLS * LOOM_AIE4_SHIM_POOL_SLOTS,
             .feature_bits = LOOM_XDNA_DMA_FEATURE_UNIT_INNER_STEP |
                             LOOM_XDNA_DMA_FEATURE_LITERAL_STEP}},
    {.kind = LOOM_XDNA_TILE_KIND_MEMORY,
     .first_row = 1,
     .row_count = 1,
     .lock_count = 32,
     .lock_value_minimum = -64,
     .lock_value_maximum = 63,
     .memory = {.data_configuration_offset = 0x100000,
                .local_capacity = 3 * 1024 * 1024,
                .local_load_base = 32 * 1024 * 1024},
     .dma = {.stream_port = LOOM_XDNA_STREAM_PORT_DMA,
             .channel_counts = {10, 8},
             .channels = {kChannels + 6, kChannels + 16},
             .address_maximum = UINT64_C(1) << 26,
             .address_alignment = 4,
             .address_encoding_shift = 2,
             .maximum_encoded_transfer_length = 0x7fffff,
             .maximum_task_repeat_count = LOOM_AIE4_TASK_REPEAT_LIMIT,
             .task_queue_depth = LOOM_AIE4_TASK_QUEUE_DEPTH,
             .transfer_length_granularity = 4,
             .step_size_bits = 23,
             .wrap_bits = 12,
             .iteration_bits = 8,
             .buffer_descriptor_count = 288}},
    {.kind = LOOM_XDNA_TILE_KIND_COMPUTE,
     .first_row = 2,
     .row_count = LOOM_AIE4_COMPUTE_ROWS,
     .lock_count = 16,
     .lock_value_minimum = -64,
     .lock_value_maximum = 63,
     .memory = {.local_capacity = AIE4_LOCAL_CAPACITY,
                .local_load_base = AIE4_LOCAL_ADDRESS,
                .window_count = IREE_ARRAYSIZE(kWindows),
                .bank_count = LOOM_AIE4_CORE_BANK_COUNT,
                .vector_alignment = 64,
                .accumulator_alignment = 128,
                .program_capacity = AIE4_PROGRAM_CAPACITY,
                .program_configuration_offset = 0x80000},
     .dma = {.stream_port = LOOM_XDNA_STREAM_PORT_DMA,
             .channel_counts = {LOOM_AIE4_CORE_SENDERS,
                                LOOM_AIE4_CORE_RECEIVERS},
             .channels = {kChannels + 24, kChannels + 25},
             .address_maximum = AIE4_LOCAL_CAPACITY,
             .address_alignment = 4,
             .address_encoding_shift = 2,
             .maximum_encoded_transfer_length = 0x7fff,
             .maximum_task_repeat_count = LOOM_AIE4_TASK_REPEAT_LIMIT,
             .task_queue_depth = LOOM_AIE4_TASK_QUEUE_DEPTH,
             .step_size_bits = 15,
             .wrap_bits = 9,
             .iteration_bits = 6,
             .transfer_length_granularity = 4,
             .buffer_descriptor_count = 16}},
};

#define LOOM_AIE4_LAYOUT(columns)                    \
  {.key = "amd.xdna.aie4",                           \
   .revision = 1,                                    \
   .architecture = LOOM_XDNA_ARCHITECTURE_AIE4,      \
   .column_count = columns,                          \
   .row_count = IREE_ARRAYSIZE(kRows),               \
   .address_row_count = IREE_ARRAYSIZE(kLastRows),   \
   .column_shift = 25,                               \
   .row_shift = 20,                                  \
   .address_generation_granularity_bits = 32,        \
   .dma_channels_per_column = {18, 18},              \
   .rows = kRows,                                    \
   .last_address_rows = kLastRows,                   \
   .tiles = kTiles,                                  \
   .address_windows = kWindows,                      \
   .address_window_count = IREE_ARRAYSIZE(kWindows), \
   .tile_count = IREE_ARRAYSIZE(kTiles),             \
   .stream_ports = kPorts,                           \
   .stream_port_count = IREE_ARRAYSIZE(kPorts),      \
   .stream_connections = kConnections}
const loom_xdna_array_family_t loom_aie4_partitions[] = {
    LOOM_AIE4_PARTITIONS(LOOM_AIE4_LAYOUT)};
#undef LOOM_AIE4_LAYOUT

static_assert(IREE_ARRAYSIZE(loom_aie4_partitions) == LOOM_AIE4_COLUMN_LIMIT,
              "DMA windows must cover the widest partition");

loom_aie4_switch_port_t loom_aie4_switch_port(
    const loom_xdna_stream_port_range_t* range, uint8_t channel) {
  const uint8_t base = kPortStarts[range->tile_kind - 1][range->direction - 1];
  return kRegisters[base + range->ordinal + channel];
}

const loom_aie4_switch_port_t* loom_aie4_switch_masters(
    loom_xdna_tile_kind_t kind, uint32_t* out_mask) {
  const uint8_t* starts = kPortStarts[kind - 1];
  const uint32_t count = starts[1] - starts[0];
  *out_mask = UINT32_MAX >> (32u - count);
  return kRegisters + starts[0];
}

loom_aie4_dma_engine_t loom_aie4_dma_engine(loom_xdna_tile_kind_t kind,
                                            loom_xdna_dma_direction_t direction,
                                            uint8_t channel) {
  const loom_xdna_dma_channel_t* first =
      kTiles[kind - 1].dma.channels[direction - 1];
  return kEngines[first - kChannels + channel];
}

// A local ring fits in SRAM, so a nontrivial stride fits the tile iterator.
// The native fields encode the step itself and the wrap minus one.
iree_string_view_t loom_aie4_plan_core_ring(const loom_xdna_tile_facts_t* tile,
                                            loom_aie4_core_usage_t* usage,
                                            uint32_t direction, uint32_t offset,
                                            uint32_t length, uint32_t capacity,
                                            uint32_t stride, uint32_t lock,
                                            loom_aie4_core_ring_t* out_ring) {
  if (usage->channels[direction] == tile->dma.channel_counts[direction]) {
    return IREE_SV(
        "an available core DMA engine for each simultaneous FIFO "
        "direction");
  }
  if (!capacity || capacity > (uint32_t)tile->lock_value_maximum ||
      lock >= (uint32_t)tile->lock_count - 1 || (usage->locks & (3u << lock))) {
    return IREE_SV(
        "a representable FIFO capacity and two available local "
        "credit locks");
  }
  const uint64_t end = offset + (uint64_t)(capacity - 1) * stride + length;
  if (!length || ((offset | length | stride) & 3u) ||
      length / 4 > tile->dma.maximum_encoded_transfer_length ||
      (capacity > 1 && stride < length) || end > usage->resident_capacity) {
    return IREE_SV("word-aligned FIFO records in the worker's available SRAM");
  }
  *out_ring = (loom_aie4_core_ring_t){
      .iteration = capacity > 1 ? ((capacity - 1) << 17) | (stride / 4) : 0,
      .free_lock = (uint8_t)lock,
      .capacity = (uint8_t)capacity};
  ++usage->channels[direction];
  usage->locks |= (uint16_t)(3u << lock);
  return iree_string_view_empty();
}

// Split a linear walk into the requested number of nested shim dimensions.
// For an inner run of N elements the next run begins N * step words later.
// Try longer inner runs first. Only the last D0-D2 wraps of an otherwise
// unencodable walk reach this search.
static bool loom_aie4_split_wrap(const loom_xdna_dma_facts_t* shim,
                                 uint32_t extent, uint32_t step, uint32_t axes,
                                 uint32_t* wraps, uint32_t* steps) {
  const uint32_t maximum = (1u << shim->wrap_bits) - 1u;
  if (axes == 1) {
    if (extent > maximum) {
      return false;
    }
    wraps[0] = extent;
    return true;
  }

  // With two or three axes the inner walk has one or two wraps left.
  uint32_t limit = axes == 2 ? maximum : maximum * maximum;
  if (step) {
    limit = iree_min(limit, ((1u << shim->step_size_bits) - 1u) / step);
  }
  const uint32_t first = iree_max(2u, 1u + (extent - 1u) / limit);
  for (uint32_t outer = first; outer <= maximum; ++outer) {
    if (extent % outer) {
      continue;
    }
    const uint32_t inner = extent / outer;
    if (loom_aie4_split_wrap(shim, inner, step, axes - 1, wraps, steps)) {
      wraps[axes - 1] = outer;
      steps[axes - 2] = inner * step;
      return true;
    }
  }
  return false;
}

iree_string_view_t loom_aie4_plan_selected_rows(
    const loom_xdna_dma_facts_t* shim, uint32_t length, uint32_t period,
    uint64_t rows, uint64_t pitch, uint32_t group,
    loom_aie4_shim_task_t* task) {
  const uint32_t unit = 1u << LOOM_AIE4_SHIM_WRAP_BITS;
  const uint64_t words = (uint64_t)(length / 4) * period;
  if (rows < 2 || period % rows || !pitch || (pitch & 3u) ||
      pitch / 4 >= (UINT64_C(1) << shim->step_size_bits)) {
    return IREE_SV("equal pitched rows fitting the selected shim wraps");
  }
  uint32_t chunk;
  if (!group) {
    // A controller can load W unchanged into both length and wrap.
    // D0 walks 4096/R words and D1 repeats W/4096 times per row.
    if (unit % rows || words >= (uint64_t)unit * unit) {
      return IREE_SV("equal pitched rows fitting the selected shim wraps");
    }
    chunk = (uint32_t)(unit / rows);
    group = chunk / (uint32_t)iree_math_gcd_u64(chunk, length / 4);
  } else {
    // A task writer computes the wrap separately. Take the longest
    // D0 run that divides every legal prefix, keeping D1 in range.
    const uint64_t quantum = (uint64_t)(length / 4) * group;
    if (quantum >= (uint64_t)unit * unit) {
      return IREE_SV("selected row groups fitting two shim dimensions");
    }
    chunk = (uint32_t)quantum;
    if (chunk >= unit) {
      uint32_t wraps[2], steps[2];
      if (!loom_aie4_split_wrap(shim, chunk, 1, 2, wraps, steps)) {
        return IREE_SV("selected row groups fitting two shim dimensions");
      }
      chunk = wraps[0];
    }
    if (period / rows / group * (quantum / chunk) >= unit) {
      return IREE_SV("a selected prefix fitting the second shim wrap");
    }
  }
  const uint64_t minimum = (uint64_t)group * length;
  if (minimum > words * 4 / rows || (rows - 1) * pitch + minimum > task->span) {
    return IREE_SV("a binding extent admitting one complete pitched selection");
  }
  task->wraps[0] = chunk;
  task->steps[0] = chunk;
  task->steps[1] = (uint32_t)(pitch / 4);
  return iree_string_view_empty();
}

bool loom_aie4_shim_traversal(const loom_xdna_dma_facts_t* shim, uint32_t words,
                              uint32_t axes, uint32_t extent, uint32_t step,
                              uint32_t period, uint32_t record_step,
                              uint64_t visits, uint64_t windows,
                              uint64_t window_step, bool allow_iteration,
                              loom_aie4_shim_task_t* task) {
  task->records_per_issue = 1;
  const uint64_t counts[] = {period, visits, windows};
  const uint64_t steps[] = {record_step, 0, window_step};
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(counts); ++i) {
    const uint64_t count = counts[i];
    if (count == 1) {
      continue;
    }
    const uint64_t stride = steps[i];
    const bool fits = count <= shim->maximum_encoded_transfer_length / words;
    if (fits && (uint64_t)extent * step == stride) {
      // The last axis has no wrap yet. Continue it at no dimension cost.
      extent *= (uint32_t)count;
    } else if (stride >= (UINT64_C(1) << shim->step_size_bits)) {
      return false;
    } else if (fits && axes < LOOM_AIE4_SHIM_OUTER_AXES &&
               extent < (1u << shim->wrap_bits)) {
      task->wraps[axes] = extent;
      task->steps[axes++] = (uint32_t)stride;
      extent = (uint32_t)count;
      step = (uint32_t)stride;
    } else if (allow_iteration &&
               count <= (UINT64_C(1) << shim->iteration_bits) &&
               (i == 2 || windows == 1)) {
      // The independent iterator advances once after a complete BD.
      task->iteration = ((uint32_t)(count - 1) << 22) | (uint32_t)stride;
      return true;
    } else if (fits) {
      uint32_t split = 2;
      while (split <= LOOM_AIE4_SHIM_OUTER_AXES - axes &&
             !loom_aie4_split_wrap(shim, extent, step, split,
                                   task->wraps + axes, task->steps + axes)) {
        ++split;
      }
      if (split > LOOM_AIE4_SHIM_OUTER_AXES - axes) {
        return false;
      }
      axes += split;
      task->steps[axes - 1] = (uint32_t)stride;
      extent = (uint32_t)count;
      step = (uint32_t)stride;
    } else {
      return false;
    }
    words *= (uint32_t)count;
    task->records_per_issue *= (uint32_t)count;
  }
  return true;
}

uint8_t loom_aie4_plan_panel(const loom_xdna_tile_facts_t* memory,
                             uint32_t words, uint64_t visits, uint64_t windows,
                             loom_aie4_panel_t* out_panel) {
  // An advancing iterator sends every visit in a single execution.
  // A relay can split visits across credits before releasing the panel.
  if (windows > (UINT64_C(1) << memory->dma.iteration_bits)) {
    return 0;
  }
  *out_panel = (loom_aie4_panel_t){.step = windows > 1 ? words : 0,
                                   .last_window = (uint8_t)(windows - 1)};
  const uint32_t limit =
      windows > 1 ? 1u : (uint32_t)memory->lock_value_maximum;
  const uint32_t maximum = memory->dma.maximum_encoded_transfer_length / words;
  uint64_t credits = (visits - 1) / maximum + 1;
  while (credits <= limit && visits % credits) {
    ++credits;
  }
  if (credits > limit) {
    return 0;
  }

  // With a zero outer step the word stream wraps to the packed origin.
  // A wide panel can be described as contiguous rows. The search is
  // bounded by the square root of SRAM capacity in words, never visits.
  const uint32_t wrap = (1u << memory->dma.wrap_bits) - 1;
  if (credits < visits && words <= wrap) {
    out_panel->columns = (uint16_t)words;
  } else if (credits < visits) {
    uint32_t rows = (words + wrap - 1) / wrap;
    while (rows * rows <= words && words % rows) {
      ++rows;
    }
    if (rows * rows <= words) {
      out_panel->columns = (uint16_t)(words / rows);
      out_panel->rows = (uint16_t)rows;
    } else if (visits <= limit) {
      // An indivisible panel needs one linear read per credit.
      credits = visits;
    } else {
      return 0;
    }
  }
  out_panel->read_words = words * (uint32_t)(visits / credits);
  return (uint8_t)credits;
}
