// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/array/facts.h"

#include "iree/testing/gtest.h"

namespace {

TEST(XdnaArrayFactsTest, ResolvesWholeTileAcrossAddressRows) {
  // The middle tile has a register row followed by four SRAM address rows.
  const loom_xdna_tile_row_t rows[] = {{0, 0}, {1, 1}, {2, 6}};
  const uint8_t last_rows[] = {0, 5, 5, 5, 5, 5, 6};
  const loom_xdna_array_family_t family = {
      .column_count = 3,
      .row_count = IREE_ARRAYSIZE(rows),
      .address_row_count = IREE_ARRAYSIZE(last_rows),
      .column_shift = 25,
      .row_shift = 20,
      .rows = rows,
      .last_address_rows = last_rows,
  };
  // The SRAM offset and tile origin both set bit 20. They must add.
  EXPECT_EQ(loom_xdna_array_tile_address(&family, {1, 1}, 0x100000),
            0x02200000u);
  EXPECT_EQ(loom_xdna_array_tile_address(&family, {1, 2}, 0x80000),
            0x02680000u);
  for (uint32_t row = 1; row <= 5; ++row) {
    const uint32_t last_word = 0x02000000 + ((row + 1) << 20) - 4;
    EXPECT_EQ(loom_xdna_array_tile_address_extent(&family, 2, last_word),
              0x02600000 - last_word);
  }
  EXPECT_EQ(loom_xdna_array_tile_address_extent(&family, 2, 0x020ffffc), 4u);
  EXPECT_EQ(loom_xdna_array_tile_address_extent(&family, 2, 0x026ffffc), 4u);
  EXPECT_EQ(loom_xdna_array_tile_address_extent(&family, 2, 0x02700000), 0u);
  EXPECT_EQ(loom_xdna_array_tile_address_extent(&family, 2, 0x04000000), 0u);
}

TEST(XdnaArrayFactsTest, FlattensFullWidthPhysicalGeometry) {
  loom_xdna_array_family_t family = {
      .column_count = UINT16_MAX,
      .row_count = UINT16_MAX,
  };

  EXPECT_EQ(loom_xdna_array_physical_tile_count(&family),
            (iree_host_size_t)UINT32_C(0xFFFE0001));
  EXPECT_EQ(loom_xdna_array_physical_tile_index(
                &family, {UINT16_MAX - 1, UINT16_MAX - 1}),
            (iree_host_size_t)UINT32_C(0xFFFE0000));
}

TEST(XdnaArrayFactsTest, IndexesAllDmaQueuesDenselyInEachDirection) {
  const auto* family = loom_xdna_npu2_array_family();
  for (auto direction : {LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM,
                         LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY}) {
    iree_host_size_t next = 0;
    for (uint16_t column = 0; column < family->column_count; ++column) {
      for (uint16_t row = 0; row < family->row_count; ++row) {
        const loom_xdna_tile_coordinate_t tile = {column, row};
        const auto* facts = loom_xdna_array_tile_facts(family, tile);
        for (uint8_t engine = 0;
             engine < facts->dma.channel_counts[direction - 1]; ++engine) {
          EXPECT_EQ(loom_xdna_array_dma_channel_index(family, tile, direction,
                                                      engine),
                    next++);
        }
      }
    }
    EXPECT_EQ(next, family->column_count *
                        family->dma_channels_per_column[direction - 1]);
  }
}

TEST(XdnaArrayFactsTest,
     ArchitectureIdentityIsStableAndMultiFamilyLookupWorks) {
  // Existing native values remain stable; each architecture resolves to its
  // independently materialized family. AIE4 facts remain a separate family.
  EXPECT_EQ(LOOM_XDNA_ARCHITECTURE_AIE2, 2);
  EXPECT_EQ(LOOM_XDNA_ARCHITECTURE_AIE2P, 3);
  EXPECT_EQ(LOOM_XDNA_ARCHITECTURE_AIE4, 4);
  EXPECT_EQ(
      loom_xdna_array_family_for_architecture(LOOM_XDNA_ARCHITECTURE_AIE2P),
      loom_xdna_npu2_array_family());
  EXPECT_EQ(
      loom_xdna_array_family_for_architecture(LOOM_XDNA_ARCHITECTURE_AIE2),
      loom_xdna_npu1_array_family());
  EXPECT_EQ(
      loom_xdna_array_family_for_architecture(LOOM_XDNA_ARCHITECTURE_AIE4),
      nullptr);
}

TEST(XdnaArrayFactsTest, ExposesCompleteNpu2Topology) {
  const loom_xdna_array_family_t* family = loom_xdna_npu2_array_family();
  EXPECT_STREQ(family->key, "amd.xdna.npu2");
  EXPECT_EQ(family->architecture, LOOM_XDNA_ARCHITECTURE_AIE2P);
  EXPECT_EQ(family->column_count, 8u);
  EXPECT_EQ(family->row_count, 6u);
  EXPECT_EQ(family->column_shift, 25u);
  EXPECT_EQ(family->row_shift, 20u);

  const loom_xdna_tile_facts_t* tile =
      loom_xdna_array_tile_facts(family, {0, 0});
  EXPECT_EQ(tile->kind, LOOM_XDNA_TILE_KIND_SHIM_NOC);
  EXPECT_EQ(tile->dma.buffer_descriptor_count, 16u);
  EXPECT_EQ(tile->dma.maximum_task_repeat_count, 256u);
  EXPECT_EQ(tile->dma.address_encoding_shift, 0u);
  EXPECT_EQ(tile->dma.maximum_encoded_transfer_length, UINT32_MAX);
  EXPECT_EQ(tile->dma.transfer_length_granularity, 4u);
  EXPECT_EQ(tile->dma.transfer_length_offset, 0u);
  EXPECT_EQ(tile->dma.channels[0][0].stream_channel, 3u);
  EXPECT_EQ(tile->dma.channels[0][1].stream_channel, 7u);
  EXPECT_EQ(tile->dma.channels[1][0].stream_channel, 2u);
  EXPECT_EQ(tile->dma.channels[1][1].stream_channel, 3u);
  tile = loom_xdna_array_tile_facts(family, {7, 1});
  EXPECT_EQ(tile->kind, LOOM_XDNA_TILE_KIND_MEMORY);
  EXPECT_EQ(tile->memory.local_capacity, 512u * 1024u);
  EXPECT_EQ(tile->memory.local_load_base, 0x80000u);
  EXPECT_EQ(tile->dma.buffer_descriptor_count, 48u);
  EXPECT_EQ(tile->dma.maximum_encoded_transfer_length, 0x1FFFFu);
  tile = loom_xdna_array_tile_facts(family, {3, 5});
  EXPECT_EQ(tile->kind, LOOM_XDNA_TILE_KIND_COMPUTE);
  EXPECT_EQ(tile->memory.local_capacity, 64u * 1024u);
  EXPECT_EQ(tile->memory.local_load_base, 0x70000u);
  EXPECT_EQ(tile->memory.program_capacity, 16u * 1024u);
  EXPECT_EQ(tile->dma.address_encoding_shift, 2u);
  EXPECT_EQ(tile->dma.maximum_encoded_transfer_length, 0x3FFFu);
  EXPECT_EQ(tile->dma.channels[0][0].stream_channel, 0u);
  EXPECT_EQ(tile->dma.channels[0][1].stream_channel, 1u);
  EXPECT_EQ(tile->dma.channels[1][0].stream_channel, 0u);
  EXPECT_EQ(tile->dma.channels[1][1].stream_channel, 1u);

  tile = loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_SHIM_NOC);
  EXPECT_EQ(tile->kind, LOOM_XDNA_TILE_KIND_SHIM_NOC);
  EXPECT_EQ(tile->first_row, 0u);
  tile = loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_MEMORY);
  EXPECT_EQ(tile->kind, LOOM_XDNA_TILE_KIND_MEMORY);
  EXPECT_EQ(tile->first_row, 1u);
  tile = loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_COMPUTE);
  EXPECT_EQ(tile->kind, LOOM_XDNA_TILE_KIND_COMPUTE);
  EXPECT_EQ(tile->first_row, 2u);
}

TEST(XdnaArrayFactsTest, ExposesCompleteNpu1Topology) {
  const loom_xdna_array_family_t* family = loom_xdna_npu1_array_family();
  EXPECT_STREQ(family->key, "amd.xdna.npu1");
  EXPECT_EQ(family->architecture, LOOM_XDNA_ARCHITECTURE_AIE2);
  EXPECT_EQ(family->column_count, 4u);
  EXPECT_EQ(family->row_count, 6u);
  EXPECT_EQ(family->physical_column_origin, 1u);
  EXPECT_EQ(family->column_shift, 25u);
  EXPECT_EQ(family->row_shift, 20u);
  EXPECT_NE(family->shim_dma_mux_fields, nullptr);
  EXPECT_EQ(family->shim_dma_mux_channel_count, 8u);

  const loom_xdna_tile_facts_t* tile =
      loom_xdna_array_tile_facts(family, {0, 0});
  EXPECT_EQ(tile->kind, LOOM_XDNA_TILE_KIND_SHIM_NOC);
  EXPECT_EQ(tile->dma.buffer_descriptor_count, 16u);
  EXPECT_EQ(tile->dma.maximum_task_repeat_count, 256u);
  EXPECT_EQ(tile->dma.address_encoding_shift, 0u);
  EXPECT_EQ(tile->dma.maximum_encoded_transfer_length, UINT32_MAX);
  EXPECT_EQ(tile->dma.feature_bits,
            LOOM_XDNA_DMA_FEATURE_OUT_OF_ORDER | LOOM_XDNA_DMA_FEATURE_TOKENS |
                LOOM_XDNA_DMA_FEATURE_TLAST_SUPPRESSION);
  tile = loom_xdna_array_tile_facts(family, {3, 1});
  EXPECT_EQ(tile->kind, LOOM_XDNA_TILE_KIND_MEMORY);
  EXPECT_EQ(tile->memory.local_capacity, 512u * 1024u);
  EXPECT_EQ(tile->memory.local_load_base, 0x80000u);
  EXPECT_EQ(tile->dma.buffer_descriptor_count, 48u);
  EXPECT_EQ(tile->dma.maximum_encoded_transfer_length, 0x1FFFFu);
  // AIE2 has no memtile constant-pad-value extension.
  EXPECT_EQ(tile->dma.feature_bits & LOOM_XDNA_DMA_FEATURE_PADDING, 0u);
  tile = loom_xdna_array_tile_facts(family, {3, 5});
  EXPECT_EQ(tile->kind, LOOM_XDNA_TILE_KIND_COMPUTE);
  EXPECT_EQ(tile->memory.local_capacity, 64u * 1024u);
  EXPECT_EQ(tile->memory.local_load_base, 0x70000u);
  EXPECT_EQ(tile->memory.program_capacity, 16u * 1024u);
  EXPECT_EQ(tile->memory.vector_alignment, 32u);
  EXPECT_EQ(tile->memory.accumulator_alignment, 32u);
  EXPECT_EQ(tile->dma.address_encoding_shift, 2u);
  EXPECT_EQ(tile->dma.maximum_encoded_transfer_length, 0x3FFFu);

  const auto* partition = &loom_xdna_npu1_partitions[3];
  const auto compute =
      loom_xdna_array_resource_totals(partition, LOOM_XDNA_TILE_KIND_COMPUTE);
  EXPECT_EQ(compute.physical_tile_count, 16u);
  EXPECT_EQ(compute.lock_count, 256u);
  EXPECT_EQ(compute.dma_buffer_descriptor_count, 256u);
}

TEST(XdnaArrayFactsTest, AddressesNpu1TilesAtPhysicalColumnsAndLoadWindows) {
  const loom_xdna_array_family_t* family = loom_xdna_npu1_array_family();
  EXPECT_TRUE(loom_xdna_array_coordinate_admitted(family, {0, 0}));
  EXPECT_TRUE(loom_xdna_array_coordinate_admitted(family, {3, 5}));
  EXPECT_FALSE(loom_xdna_array_coordinate_admitted(family, {4, 0}));
  EXPECT_FALSE(loom_xdna_array_coordinate_admitted(family, {0, 6}));
  EXPECT_FALSE(loom_xdna_array_coordinate_admitted(NULL, {0, 0}));

  // Family-relative column zero maps to physical column one (ShimNOC row).
  EXPECT_EQ(loom_xdna_array_tile_address(family, {0, 0}, 0),
            UINT64_C(0x02000000));
  EXPECT_EQ(loom_xdna_array_tile_address(family, {0, 2}, 0x20000),
            UINT64_C(0x02220000));
  EXPECT_EQ(loom_xdna_array_tile_address(family, {3, 5}, 0),
            UINT64_C(0x08500000));
  EXPECT_EQ(
      loom_xdna_array_tile_address_extent(family, 4, UINT32_C(0x020FFFFC)), 4u);
  EXPECT_EQ(
      loom_xdna_array_tile_address_extent(family, 4, UINT32_C(0x085FFFFC)), 4u);
  // Physical column zero (raw ShimPL) and the first out-of-partition column
  // are never admitted by register or transaction addressing.
  EXPECT_EQ(loom_xdna_array_tile_address_extent(family, 4, 0), 0u);
  EXPECT_EQ(
      loom_xdna_array_tile_address_extent(family, 4, UINT32_C(0x0A000000)), 0u);
  const auto* two_columns = &loom_xdna_npu1_partitions[1];
  EXPECT_EQ(
      loom_xdna_array_tile_address_extent(two_columns, 2, UINT32_C(0x040FFFFC)),
      4u);
  EXPECT_EQ(
      loom_xdna_array_tile_address_extent(two_columns, 2, UINT32_C(0x06000000)),
      0u);

  const struct {
    loom_xdna_tile_coordinate_t accessor;
    loom_xdna_tile_coordinate_t owner;
    uint32_t base;
    uint32_t capacity;
    uint16_t lock_selector_base;
  } windows[] = {
      {{0, 3}, {0, 2}, 0x40000, 64 * 1024, 0},
      {{0, 3}, {0, 3}, 0x70000, 64 * 1024, 48},
      {{0, 3}, {0, 4}, 0x60000, 64 * 1024, 32},
      {{1, 3}, {0, 3}, 0x50000, 64 * 1024, 16},
      {{0, 1}, {0, 1}, 0x80000, 512 * 1024, 64},
      {{0, 1}, {1, 1}, 0x100000, 512 * 1024, 128},
  };
  for (const auto& test_case : windows) {
    SCOPED_TRACE(test_case.base);
    const loom_xdna_address_window_t* window = loom_xdna_array_load_window(
        family, test_case.accessor, test_case.owner);
    ASSERT_NE(window, nullptr);
    EXPECT_EQ(window->base, test_case.base);
    EXPECT_EQ(window->capacity, test_case.capacity);
    EXPECT_EQ(window->lock_selector_base, test_case.lock_selector_base);
  }
  EXPECT_EQ(loom_xdna_array_load_window(family, {0, 3}, {2, 3}), nullptr);
  EXPECT_EQ(loom_xdna_array_load_window(family, {0, 1}, {2, 1}), nullptr);
  EXPECT_EQ(loom_xdna_array_load_window(family, {0, 0}, {0, 0}), nullptr);

  EXPECT_NE(loom_xdna_array_stream_port_range_lookup(
                family, LOOM_XDNA_TILE_KIND_SHIM_NOC,
                LOOM_XDNA_STREAM_DIRECTION_MASTER, LOOM_XDNA_STREAM_PORT_SOUTH),
            nullptr);
  EXPECT_EQ(loom_xdna_array_stream_port_range_lookup(
                family, LOOM_XDNA_TILE_KIND_SHIM_NOC,
                LOOM_XDNA_STREAM_DIRECTION_MASTER, LOOM_XDNA_STREAM_PORT_CORE),
            nullptr);
  EXPECT_EQ(loom_xdna_array_stream_port_range_lookup(
                family, LOOM_XDNA_TILE_KIND_MEMORY,
                LOOM_XDNA_STREAM_DIRECTION_MASTER, LOOM_XDNA_STREAM_PORT_WEST),
            nullptr);
  EXPECT_EQ(loom_xdna_array_stream_port_range_lookup(
                NULL, LOOM_XDNA_TILE_KIND_COMPUTE,
                LOOM_XDNA_STREAM_DIRECTION_SLAVE, LOOM_XDNA_STREAM_PORT_CORE),
            nullptr);
}

TEST(XdnaArrayFactsTest, CountsOnlyResourcesInThePartition) {
  const auto* partition = &loom_xdna_npu2_partitions[1];
  const auto shims =
      loom_xdna_array_resource_totals(partition, LOOM_XDNA_TILE_KIND_SHIM_NOC);
  EXPECT_EQ(shims.physical_tile_count, 2u);
  EXPECT_EQ(shims.dma_channel_counts[0], 4u);
  EXPECT_EQ(shims.dma_channel_counts[1], 4u);
  const auto compute =
      loom_xdna_array_resource_totals(partition, LOOM_XDNA_TILE_KIND_COMPUTE);
  EXPECT_EQ(compute.physical_tile_count, 8u);
  EXPECT_EQ(compute.lock_count, 128u);
  EXPECT_EQ(compute.dma_buffer_descriptor_count, 128u);
}

TEST(XdnaArrayFactsTest, ExposesTraceInputsForEachTileKind) {
  const loom_xdna_array_family_t* family = loom_xdna_npu2_array_family();
  const loom_xdna_stream_port_range_t* range =
      loom_xdna_array_stream_port_range(family, LOOM_XDNA_TILE_KIND_COMPUTE,
                                        LOOM_XDNA_STREAM_DIRECTION_SLAVE,
                                        LOOM_XDNA_STREAM_PORT_TRACE);
  ASSERT_NE(range, nullptr);
  EXPECT_EQ(range->ordinal, 23u);
  EXPECT_EQ(range->count, 2u);
  range = loom_xdna_array_stream_port_range(family, LOOM_XDNA_TILE_KIND_MEMORY,
                                            LOOM_XDNA_STREAM_DIRECTION_SLAVE,
                                            LOOM_XDNA_STREAM_PORT_TRACE);
  ASSERT_NE(range, nullptr);
  EXPECT_EQ(range->ordinal, 17u);
  EXPECT_EQ(range->count, 1u);
  range = loom_xdna_array_stream_port_range(
      family, LOOM_XDNA_TILE_KIND_SHIM_NOC, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
      LOOM_XDNA_STREAM_PORT_TRACE);
  ASSERT_NE(range, nullptr);
  EXPECT_EQ(range->ordinal, 22u);
  EXPECT_EQ(range->count, 1u);
}

TEST(XdnaArrayFactsTest, ResolvesPhysicalStreamConnections) {
  const loom_xdna_array_family_t* family = loom_xdna_npu2_array_family();
  struct TestCase {
    // Switch whose physical connectivity is queried.
    loom_xdna_tile_kind_t kind;
    // Incoming slave port class.
    loom_xdna_stream_port_t source;
    // Channel within the incoming port class.
    uint8_t channel;
    // Outgoing master port class.
    loom_xdna_stream_port_t destination;
    // Legal channels within the outgoing port class.
    uint32_t channels;
  };
  const TestCase cases[] = {
      {LOOM_XDNA_TILE_KIND_COMPUTE, LOOM_XDNA_STREAM_PORT_CORE, 0,
       LOOM_XDNA_STREAM_PORT_CORE, 0},
      {LOOM_XDNA_TILE_KIND_COMPUTE, LOOM_XDNA_STREAM_PORT_DMA, 1,
       LOOM_XDNA_STREAM_PORT_DMA, 2},
      {LOOM_XDNA_TILE_KIND_COMPUTE, LOOM_XDNA_STREAM_PORT_TRACE, 1,
       LOOM_XDNA_STREAM_PORT_DMA, 1},
      {LOOM_XDNA_TILE_KIND_MEMORY, LOOM_XDNA_STREAM_PORT_NORTH, 3,
       LOOM_XDNA_STREAM_PORT_SOUTH, 8},
      {LOOM_XDNA_TILE_KIND_MEMORY, LOOM_XDNA_STREAM_PORT_SOUTH, 4,
       LOOM_XDNA_STREAM_PORT_NORTH, 16},
      {LOOM_XDNA_TILE_KIND_MEMORY, LOOM_XDNA_STREAM_PORT_SOUTH, 4,
       LOOM_XDNA_STREAM_PORT_SOUTH, 0},
      {LOOM_XDNA_TILE_KIND_MEMORY, LOOM_XDNA_STREAM_PORT_TRACE, 0,
       LOOM_XDNA_STREAM_PORT_DMA, 32},
      {LOOM_XDNA_TILE_KIND_SHIM_NOC, LOOM_XDNA_STREAM_PORT_SOUTH, 7,
       LOOM_XDNA_STREAM_PORT_SOUTH, 63},
      {LOOM_XDNA_TILE_KIND_SHIM_NOC, LOOM_XDNA_STREAM_PORT_EAST, 2,
       LOOM_XDNA_STREAM_PORT_EAST, 4},
      {LOOM_XDNA_TILE_KIND_SHIM_NOC, LOOM_XDNA_STREAM_PORT_TRACE, 0,
       LOOM_XDNA_STREAM_PORT_EAST, 1},
  };
  for (const TestCase& test_case : cases) {
    SCOPED_TRACE(test_case.kind);
    SCOPED_TRACE(test_case.source);
    SCOPED_TRACE(test_case.channel);
    const loom_xdna_stream_port_range_t* source =
        loom_xdna_array_stream_port_range(family, test_case.kind,
                                          LOOM_XDNA_STREAM_DIRECTION_SLAVE,
                                          test_case.source);
    const loom_xdna_stream_port_range_t* destination =
        loom_xdna_array_stream_port_range(family, test_case.kind,
                                          LOOM_XDNA_STREAM_DIRECTION_MASTER,
                                          test_case.destination);
    EXPECT_EQ(loom_xdna_array_stream_destination_channels(
                  family, source, test_case.channel, destination),
              test_case.channels);
  }
}

TEST(XdnaArrayFactsTest, SelectsLoadWindowsWithMemoryAndLockBases) {
  const loom_xdna_array_family_t* family = loom_xdna_npu2_array_family();
  struct TestCase {
    // Tile whose instruction or DMA accesses the owner.
    loom_xdna_tile_coordinate_t accessor;
    // Physical tile whose memory and locks are mapped.
    loom_xdna_tile_coordinate_t owner;
    // Accessor-relative data-memory base.
    uint32_t base;
    // Number of bytes mapped from the owner.
    uint32_t capacity;
    // Accessor-relative first lock selector.
    uint16_t lock_selector_base;
  };
  const TestCase cases[] = {
      {{1, 3}, {1, 2}, 0x40000, 64 * 1024, 0},
      {{1, 3}, {0, 3}, 0x50000, 64 * 1024, 16},
      {{1, 3}, {1, 4}, 0x60000, 64 * 1024, 32},
      {{1, 3}, {1, 3}, 0x70000, 64 * 1024, 48},
      {{1, 1}, {0, 1}, 0x00000, 512 * 1024, 0},
      {{1, 1}, {1, 1}, 0x80000, 512 * 1024, 64},
      {{1, 1}, {2, 1}, 0x100000, 512 * 1024, 128},
  };
  for (const TestCase& test_case : cases) {
    SCOPED_TRACE(test_case.base);
    const loom_xdna_address_window_t* window = loom_xdna_array_load_window(
        family, test_case.accessor, test_case.owner);
    ASSERT_NE(window, nullptr);
    EXPECT_EQ(window->base, test_case.base);
    EXPECT_EQ(window->capacity, test_case.capacity);
    EXPECT_EQ(window->lock_selector_base, test_case.lock_selector_base);
    EXPECT_EQ(window->owner_kind,
              loom_xdna_array_tile_facts(family, test_case.owner)->kind);
  }
}

TEST(XdnaArrayFactsTest, OmitsUnavailableLoadWindows) {
  const loom_xdna_array_family_t* family = loom_xdna_npu2_array_family();
  EXPECT_EQ(loom_xdna_array_load_window(family, {0, 3}, {1, 3}), nullptr);
  EXPECT_EQ(loom_xdna_array_load_window(family, {2, 3}, {0, 3}), nullptr);
  EXPECT_EQ(loom_xdna_array_load_window(family, {0, 2}, {0, 1}), nullptr);
  EXPECT_EQ(loom_xdna_array_load_window(family, {0, 1}, {0, 2}), nullptr);
  EXPECT_EQ(loom_xdna_array_load_window(family, {0, 1}, {2, 1}), nullptr);
  EXPECT_EQ(loom_xdna_array_load_window(family, {0, 0}, {0, 0}), nullptr);
}

TEST(XdnaArrayFactsTest, ExposesNpu1StreamEventsAndConnectivity) {
  const loom_xdna_array_family_t* family = loom_xdna_npu1_array_family();
  ASSERT_EQ(family->event_count, 4u);
  const struct {
    loom_xdna_register_module_t module;
    uint16_t event_count;
    uint16_t named_event_count;
  } events[] = {
      {LOOM_XDNA_REGISTER_MODULE_CORE, 128, 127},
      {LOOM_XDNA_REGISTER_MODULE_COMPUTE_MEMORY, 128, 122},
      {LOOM_XDNA_REGISTER_MODULE_MEMORY_TILE, 161, 161},
      {LOOM_XDNA_REGISTER_MODULE_SHIM_PL, 128, 128},
  };
  for (uint8_t i = 0; i < family->event_count; ++i) {
    EXPECT_EQ(family->events[i].module, events[i].module);
    EXPECT_EQ(family->events[i].event_count, events[i].event_count);
    EXPECT_EQ(family->events[i].named_event_count, events[i].named_event_count);
  }
  EXPECT_EQ(family->event_id_count, 538u);
  ASSERT_NE(family->event_ids, nullptr);
  const auto* core_dec = loom_xdna_array_named_event_by_name(
      family, LOOM_XDNA_REGISTER_MODULE_CORE,
      iree_make_cstring_view("DECOMPRESSION_UNDERFLOW"));
  ASSERT_NE(core_dec, nullptr);
  EXPECT_EQ(core_dec->event_id, 70u);
  EXPECT_STREQ(core_dec->name, "DECOMPRESSION_UNDERFLOW");
  const auto* shim_user = loom_xdna_array_named_event_by_id(
      family, LOOM_XDNA_REGISTER_MODULE_SHIM_PL, 126);
  ASSERT_NE(shim_user, nullptr);
  EXPECT_STREQ(shim_user->name, "USER_EVENT_0");
  EXPECT_EQ(loom_xdna_array_named_event_by_id(
                family, LOOM_XDNA_REGISTER_MODULE_CORE, 54),
            nullptr);
  EXPECT_EQ(loom_xdna_array_named_event_by_name(
                family, LOOM_XDNA_REGISTER_MODULE_CORE,
                iree_make_cstring_view("SPARSITY_OVERFLOW")),
            nullptr);
  const auto* npu2 = loom_xdna_npu2_array_family();
  EXPECT_EQ(npu2->event_id_count, 0u);
  EXPECT_EQ(npu2->event_ids, nullptr);

  const auto* compute_trace = loom_xdna_array_stream_port_range(
      family, LOOM_XDNA_TILE_KIND_COMPUTE, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
      LOOM_XDNA_STREAM_PORT_TRACE);
  ASSERT_NE(compute_trace, nullptr);
  EXPECT_EQ(compute_trace->ordinal, 23u);
  EXPECT_EQ(compute_trace->count, 2u);
  const auto* memory_trace = loom_xdna_array_stream_port_range(
      family, LOOM_XDNA_TILE_KIND_MEMORY, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
      LOOM_XDNA_STREAM_PORT_TRACE);
  ASSERT_NE(memory_trace, nullptr);
  EXPECT_EQ(memory_trace->ordinal, 17u);
  EXPECT_EQ(memory_trace->count, 1u);
  const auto* shim_trace = loom_xdna_array_stream_port_range(
      family, LOOM_XDNA_TILE_KIND_SHIM_NOC, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
      LOOM_XDNA_STREAM_PORT_TRACE);
  ASSERT_NE(shim_trace, nullptr);
  EXPECT_EQ(shim_trace->ordinal, 22u);
  EXPECT_EQ(shim_trace->count, 1u);

  struct ConnectionCase {
    loom_xdna_tile_kind_t kind;
    loom_xdna_stream_port_t source;
    uint8_t channel;
    loom_xdna_stream_port_t destination;
    uint32_t channels;
  };
  const ConnectionCase cases[] = {
      {LOOM_XDNA_TILE_KIND_COMPUTE, LOOM_XDNA_STREAM_PORT_DMA, 1,
       LOOM_XDNA_STREAM_PORT_DMA, 2},
      {LOOM_XDNA_TILE_KIND_COMPUTE, LOOM_XDNA_STREAM_PORT_CORE, 0,
       LOOM_XDNA_STREAM_PORT_CORE, 0},
      {LOOM_XDNA_TILE_KIND_MEMORY, LOOM_XDNA_STREAM_PORT_NORTH, 3,
       LOOM_XDNA_STREAM_PORT_SOUTH, 8},
      {LOOM_XDNA_TILE_KIND_MEMORY, LOOM_XDNA_STREAM_PORT_TRACE, 0,
       LOOM_XDNA_STREAM_PORT_DMA, 32},
      {LOOM_XDNA_TILE_KIND_SHIM_NOC, LOOM_XDNA_STREAM_PORT_SOUTH, 7,
       LOOM_XDNA_STREAM_PORT_SOUTH, 63},
      {LOOM_XDNA_TILE_KIND_SHIM_NOC, LOOM_XDNA_STREAM_PORT_TRACE, 0,
       LOOM_XDNA_STREAM_PORT_EAST, 1},
  };
  for (const ConnectionCase& test_case : cases) {
    SCOPED_TRACE(test_case.kind);
    SCOPED_TRACE(test_case.source);
    SCOPED_TRACE(test_case.destination);
    const auto* source = loom_xdna_array_stream_port_range(
        family, test_case.kind, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
        test_case.source);
    const auto* destination = loom_xdna_array_stream_port_range(
        family, test_case.kind, LOOM_XDNA_STREAM_DIRECTION_MASTER,
        test_case.destination);
    ASSERT_NE(source, nullptr);
    ASSERT_NE(destination, nullptr);
    EXPECT_EQ(loom_xdna_array_stream_destination_channels(
                  family, source, test_case.channel, destination),
              test_case.channels);
  }

  // NPU1 exposes only ShimNOC row 0 (no ShimPL tile kind) and four columns.
  EXPECT_EQ(loom_xdna_array_tile_facts(family, {3, 0})->kind,
            LOOM_XDNA_TILE_KIND_SHIM_NOC);
  EXPECT_EQ(loom_xdna_array_tile_facts(family, {3, 1})->kind,
            LOOM_XDNA_TILE_KIND_MEMORY);
  EXPECT_EQ(loom_xdna_array_tile_facts(family, {3, 5})->kind,
            LOOM_XDNA_TILE_KIND_COMPUTE);
  for (uint16_t row = 0; row < family->row_count; ++row) {
    EXPECT_EQ(loom_xdna_array_tile_facts(family, {3, row})->kind,
              row == 0   ? LOOM_XDNA_TILE_KIND_SHIM_NOC
              : row == 1 ? LOOM_XDNA_TILE_KIND_MEMORY
                         : LOOM_XDNA_TILE_KIND_COMPUTE);
  }
}

}  // namespace
