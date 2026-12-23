// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/array/route.h"

#include <tuple>
#include <vector>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/target/arch/amd/xdna/array/facts.h"

namespace {

class Aie2pRouteTest : public ::testing::TestWithParam<std::tuple<int, bool>> {
};

TEST(Aie2pRouteTest, PayloadAndCompletionSourcesOwnIndependentPrefixes) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  loom_xdna_array_route_builder_t routing;
  IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
      loom_xdna_npu2_array_family(), 32, &arena, &routing));
  loom_xdna_array_route_tree_t payload = {};
  loom_xdna_array_route_tree_t completion = {};
  ASSERT_TRUE(loom_xdna_array_route_stream(
      &routing, 1000, &payload, {0, 0}, LOOM_XDNA_STREAM_PORT_DMA, 0, {0, 3},
      LOOM_XDNA_STREAM_PORT_DMA, 0, false));
  const size_t first = routing.route_count;
  // Labels can coincide without merging independent physical sources.
  ASSERT_TRUE(loom_xdna_array_route_stream(
      &routing, 1000, &completion, {0, 0}, LOOM_XDNA_STREAM_PORT_TILE_CONTROL,
      0, {0, 3}, LOOM_XDNA_STREAM_PORT_CORE, 0, true));
  ASSERT_NE(payload.root_index, completion.root_index);
  const auto& origin = routing.routes[first];
  EXPECT_EQ(origin.coordinate.column, 0);
  EXPECT_EQ(origin.coordinate.row, 0);
  EXPECT_EQ(origin.source_port, LOOM_XDNA_STREAM_PORT_TILE_CONTROL);
  EXPECT_EQ(origin.source_channel, 0);
  EXPECT_EQ(routing.route_count - first, 4u);
  const auto& terminal = routing.routes[routing.route_count - 1];
  EXPECT_EQ(terminal.coordinate.row, 3);
  EXPECT_EQ(terminal.destination_port, LOOM_XDNA_STREAM_PORT_CORE);
  EXPECT_NE(terminal.source_channel, routing.routes[first - 1].source_channel);
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST_P(Aie2pRouteTest, SharedSourceUsesOneLaneAndRetainsPacketPrefixes) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  const auto* family = loom_xdna_npu2_array_family();
  loom_xdna_array_route_builder_t routing;
  loom_xdna_array_route_tree_t trees[8] = {};
  IREE_ASSERT_OK(
      loom_xdna_array_route_builder_initialize(family, 32, &arena, &routing));
  const auto [source_row, packet] = GetParam();
  const loom_xdna_tile_coordinate_t source = {
      0, static_cast<uint16_t>(source_row)};
  const uint16_t rows[] = {3, 5, 4};
  uint16_t frontier = source.row;
  for (uint32_t branch = 0; branch < 3; ++branch) {
    const size_t begin = routing.route_count;
    ASSERT_TRUE(loom_xdna_array_route_dma(&routing, branch, &trees[0], source,
                                          0, {0, rows[branch]}, 0, packet));
    // Packets need a filter at every hop for each class. Circuits only need
    // the newly allocated suffix and the new endpoint connection.
    const uint16_t first_row = packet ? source.row : frontier;
    const size_t hops = rows[branch] > first_row ? rows[branch] - first_row : 0;
    ASSERT_EQ(routing.route_count - begin, hops + 1);
    for (size_t hop = 0; hop < hops; ++hop) {
      const auto& edge = routing.routes[begin + hop];
      EXPECT_EQ(edge.channel_index, branch);
      EXPECT_EQ(edge.coordinate.column, 0);
      EXPECT_EQ(edge.coordinate.row, first_row + hop);
      EXPECT_EQ(edge.destination_port, LOOM_XDNA_STREAM_PORT_NORTH);
      EXPECT_EQ(edge.destination_channel, 0);
      EXPECT_FALSE(edge.dma_destination);
    }
    const auto& endpoint = routing.routes[routing.route_count - 1];
    EXPECT_EQ(endpoint.coordinate.row, rows[branch]);
    EXPECT_EQ(endpoint.source_port, LOOM_XDNA_STREAM_PORT_SOUTH);
    EXPECT_EQ(endpoint.source_channel, 0);
    EXPECT_EQ(endpoint.destination_port, LOOM_XDNA_STREAM_PORT_DMA);
    EXPECT_EQ(endpoint.destination_channel, 0);
    EXPECT_TRUE(endpoint.dma_destination);
    frontier = rows[branch] > frontier ? rows[branch] : frontier;
  }
  for (uint16_t row = source.row; row < 5; ++row) {
    EXPECT_EQ(routing.link_channels.northbound[row * family->column_count], 1u);
  }
  std::vector<size_t> counts(family->column_count * family->row_count);
  for (size_t i = 0; i < routing.route_count; ++i) {
    const auto coordinate = routing.routes[i].coordinate;
    ++counts[coordinate.column * family->row_count + coordinate.row];
  }
  for (size_t i = 0; i < counts.size(); ++i) {
    EXPECT_EQ(routing.tile_route_counts[i], counts[i]);
  }
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST_P(Aie2pRouteTest, CrossColumnEgressPrefersTheShimRow) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  loom_xdna_array_route_builder_t routing;
  loom_xdna_array_route_tree_t trees[8] = {};
  IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
      loom_xdna_npu2_array_family(), 16, &arena, &routing));
  const auto [source_row, packet] = GetParam();
  ASSERT_TRUE(loom_xdna_array_route_stream(
      &routing, 0, &trees[0], {0, static_cast<uint16_t>(source_row)},
      LOOM_XDNA_STREAM_PORT_DMA, 0, {1, 0}, LOOM_XDNA_STREAM_PORT_DMA, 0,
      packet));
  ASSERT_EQ(routing.route_count, source_row + 3);
  for (size_t i = 0; i < routing.route_count; ++i) {
    const auto& edge = routing.routes[i];
    if (edge.destination_port == LOOM_XDNA_STREAM_PORT_EAST) {
      EXPECT_EQ(edge.coordinate.row, 0);
    }
  }
  EXPECT_EQ(routing.routes[source_row].destination_port,
            LOOM_XDNA_STREAM_PORT_EAST);
  EXPECT_TRUE(routing.routes[routing.route_count - 2].dma_destination);
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

INSTANTIATE_TEST_SUITE_P(SourceAndMode, Aie2pRouteTest,
                         ::testing::Combine(::testing::Values(1, 2),
                                            ::testing::Bool()));

TEST(Aie2pRouteTest, RelocatedEgressAvoidsSaturatedSourceColumn) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  const auto* family = loom_xdna_npu2_array_family();
  for (uint16_t column = 0; column < family->column_count; ++column) {
    SCOPED_TRACE(column);
    iree_arena_reset(&arena);
    loom_xdna_array_route_builder_t routing;
    loom_xdna_array_route_tree_t controls[4] = {};
    loom_xdna_array_route_tree_t payloads[4] = {};
    IREE_ASSERT_OK(
        loom_xdna_array_route_builder_initialize(family, 64, &arena, &routing));
    for (uint16_t worker = 0; worker < 4; ++worker) {
      const loom_xdna_tile_coordinate_t core = {
          column, static_cast<uint16_t>(worker + 2)};
      const loom_xdna_tile_coordinate_t shim = {
          worker < 2 ? column : static_cast<uint16_t>(column ? column - 1 : 1),
          0};
      ASSERT_TRUE(loom_xdna_array_route_stream(
          &routing, worker * 2, &controls[worker], core,
          LOOM_XDNA_STREAM_PORT_CORE, 0, shim,
          LOOM_XDNA_STREAM_PORT_TILE_CONTROL, 0, true));
      ASSERT_TRUE(loom_xdna_array_route_stream(
          &routing, worker * 2 + 1, &payloads[worker], core,
          LOOM_XDNA_STREAM_PORT_DMA, 0, shim, LOOM_XDNA_STREAM_PORT_DMA,
          worker % 2, false));
    }
    // The first pair already consumes all four southbound links: one control
    // and one payload per core. The other pair must descend in its DMA column.
    EXPECT_EQ(routing.link_channels.southbound[column], 15u);
  }
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST(Aie2pRouteTest, CompletionRepliesShareTheirSourceColumnPrefix) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  const auto* family = loom_xdna_npu2_array_family();
  loom_xdna_array_route_builder_t routing;
  loom_xdna_array_route_tree_t payloads[6] = {};
  loom_xdna_array_route_tree_t replies = {};
  IREE_ASSERT_OK(
      loom_xdna_array_route_builder_initialize(family, 64, &arena, &routing));
  for (uint16_t i = 0; i < IREE_ARRAYSIZE(payloads); ++i) {
    ASSERT_TRUE(loom_xdna_array_route_dma(&routing, i, &payloads[i], {1, 1}, i,
                                          {1, static_cast<uint16_t>(2 + i / 2)},
                                          i % 2, false));
  }
  // The receiving column's SRAM-to-core links are full of payloads. Replies
  // can still reach its cores by sharing an upward prefix in the shim column.
  EXPECT_EQ(routing.link_channels.northbound[family->column_count + 1], 63u);
  const uint16_t destinations[] = {3, 5, 4};
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(destinations); ++i) {
    const size_t begin = routing.route_count;
    ASSERT_TRUE(loom_xdna_array_route_stream(
        &routing, 6 + i, &replies, {0, 0}, LOOM_XDNA_STREAM_PORT_TILE_CONTROL,
        0, {1, destinations[i]}, LOOM_XDNA_STREAM_PORT_CORE, 0, true));
    ASSERT_EQ(routing.route_count - begin, destinations[i] + 2);
    for (size_t row = 0; row < destinations[i]; ++row) {
      const auto& edge = routing.routes[begin + row];
      EXPECT_EQ(edge.coordinate.column, 0);
      EXPECT_EQ(edge.coordinate.row, row);
      EXPECT_EQ(edge.destination_port, LOOM_XDNA_STREAM_PORT_NORTH);
      EXPECT_EQ(edge.destination_channel, 0);
    }
    const auto& turn = routing.routes[begin + destinations[i]];
    EXPECT_EQ(turn.coordinate.row, destinations[i]);
    EXPECT_EQ(turn.destination_port, LOOM_XDNA_STREAM_PORT_EAST);
    const auto& end = routing.routes[routing.route_count - 1];
    EXPECT_EQ(end.coordinate.column, 1);
    EXPECT_EQ(end.coordinate.row, destinations[i]);
    EXPECT_EQ(end.destination_port, LOOM_XDNA_STREAM_PORT_CORE);
  }
  for (size_t row = 0; row < 5; ++row) {
    EXPECT_EQ(routing.link_channels.northbound[row * family->column_count], 1u);
  }
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

class Aie2pComputeRouteTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
    iree_arena_initialize(&blocks, &arena);
  }
  void TearDown() override {
    iree_arena_deinitialize(&arena);
    iree_arena_block_pool_deinitialize(&blocks);
  }

  // Backing storage retired even when a route assertion fails.
  iree_arena_block_pool_t blocks;
  // Route plans and temporary inventories for the current case.
  iree_arena_allocator_t arena;
};

TEST_F(Aie2pComputeRouteTest, CommandSenderExtendsItsBorrowedDeliveryPrefix) {
  const auto* family = loom_xdna_npu2_array_family();
  loom_xdna_array_route_builder_t routing;
  IREE_ASSERT_OK(
      loom_xdna_array_route_builder_initialize(family, 32, &arena, &routing));
  const loom_xdna_tile_coordinate_t memory = {1, 1};
  loom_xdna_array_route_tree_t payload = {};
  ASSERT_TRUE(loom_xdna_array_route_dma(&routing, 0, &payload, memory, 0,
                                        {1, 5}, 0, false));
  loom_xdna_array_route_sharing_t delivery;
  IREE_ASSERT_OK(loom_xdna_array_route_sharing_initialize(
      &routing, 0, 0, memory, LOOM_XDNA_ARRAY_ROUTE_CARRIER_HARDWARE_COMMAND,
      &delivery));
  loom_xdna_array_route_tree_t first = {}, second = {};
  ASSERT_TRUE(loom_xdna_array_route_control(&routing, 1, &first, memory,
                                            LOOM_XDNA_STREAM_PORT_DMA, 2,
                                            {1, 4}, &delivery));
  ASSERT_TRUE(loom_xdna_array_route_control(&routing, 2, &second, memory,
                                            LOOM_XDNA_STREAM_PORT_DMA, 3,
                                            {1, 3}, &delivery));
  // The second sender reuses its prefix through row 3, follows the first
  // sender through row 4, then extends the shared carrier to a new core.
  const size_t begin = routing.route_count;
  ASSERT_TRUE(loom_xdna_array_route_control(&routing, 3, &second, memory,
                                            LOOM_XDNA_STREAM_PORT_DMA, 3,
                                            {1, 5}, &delivery));
  ASSERT_EQ(routing.route_count - begin, 5u);
  for (size_t i = 0; i < 4; ++i) {
    const auto& edge = routing.routes[begin + i];
    EXPECT_EQ(edge.coordinate.row, i + 1);
    EXPECT_EQ(edge.destination_port, LOOM_XDNA_STREAM_PORT_NORTH);
    EXPECT_EQ(edge.destination_channel, 1u);
  }
  const auto& terminal = routing.routes[begin + 4];
  EXPECT_EQ(terminal.coordinate.row, 5u);
  EXPECT_EQ(terminal.destination_port, LOOM_XDNA_STREAM_PORT_TILE_CONTROL);
}

TEST_F(Aie2pComputeRouteTest, CompleteCommandsShareAcrossSenderPorts) {
  const auto* family = loom_xdna_npu2_array_family();
  for (uint16_t row : {0, 1, 2}) {
    for (bool dma : {false, true}) {
      if (!dma && row != 2) {
        continue;
      }
      for (uint16_t destination_column : {0, 1}) {
        SCOPED_TRACE(::testing::Message()
                     << "source row " << row << ", DMA " << dma
                     << ", destination column " << destination_column);
        iree_arena_reset(&arena);
        loom_xdna_array_route_builder_t routing;
        IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
            family, 128, &arena, &routing));
        const auto* facts = loom_xdna_array_tile_facts(family, {0, row});
        const size_t source_count = dma ? facts->dma.channel_counts[0] : 2;
        std::vector<loom_xdna_array_route_tree_t> trees(source_count);
        loom_xdna_array_route_sharing_t sharing;
        IREE_ASSERT_OK(loom_xdna_array_route_sharing_initialize(
            &routing, 0, 0, {0, row},
            LOOM_XDNA_ARRAY_ROUTE_CARRIER_HARDWARE_COMMAND, &sharing));
        for (size_t i = 0; i < source_count; ++i) {
          const loom_xdna_tile_coordinate_t source = {
              0, dma ? row : static_cast<uint16_t>(row + i)};
          ASSERT_TRUE(loom_xdna_array_route_control(
              &routing, static_cast<uint32_t>(i), &trees[i], source,
              dma ? LOOM_XDNA_STREAM_PORT_DMA : LOOM_XDNA_STREAM_PORT_CORE,
              dma ? static_cast<uint8_t>(i) : 0, {destination_column, 5},
              &sharing));
          const auto& terminal = routing.routes[routing.route_count - 1];
          EXPECT_EQ(terminal.coordinate.column, destination_column);
          EXPECT_EQ(terminal.coordinate.row, 5u);
          EXPECT_EQ(terminal.destination_port,
                    LOOM_XDNA_STREAM_PORT_TILE_CONTROL);
        }
        // The complete command streams converge despite distinct physical
        // sources. SRAM senders turn only on compute rows; shim sources retain
        // their mux wiring before entering the shared switch carrier.
        const uint16_t carrier_column =
            facts->kind == LOOM_XDNA_TILE_KIND_MEMORY ? 0 : destination_column;
        const size_t link = 3 * family->column_count + carrier_column;
        EXPECT_EQ(routing.link_channels.northbound[link], 1u);
        for (size_t i = 0; i < routing.route_count; ++i) {
          const auto& edge = routing.routes[i];
          if (edge.switch_kind == LOOM_XDNA_ARRAY_SWITCH_KIND_SHIM_MUX) {
            continue;
          }
          const auto* tile =
              loom_xdna_array_tile_facts(family, edge.coordinate);
          const auto* input = loom_xdna_array_stream_port_range(
              family, tile->kind, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
              edge.source_port);
          const auto* output = loom_xdna_array_stream_port_range(
              family, tile->kind, LOOM_XDNA_STREAM_DIRECTION_MASTER,
              edge.destination_port);
          EXPECT_NE(loom_xdna_array_stream_destination_channels(
                        family, input, edge.source_channel, output) &
                        (UINT32_C(1) << edge.destination_channel),
                    0u);
        }
      }
    }
  }
}

TEST_F(Aie2pComputeRouteTest,
       CorePacketFanoutPreservesDestinationPayloadLanes) {
  const auto* family = loom_xdna_npu2_array_family();
  for (bool west : {false, true}) {
    for (bool north : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "west=" << west << " north=" << north);
      iree_arena_reset(&arena);
      loom_xdna_array_route_builder_t routing;
      IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
          family, 512, &arena, &routing));
      const uint16_t source_column = west ? 7 : 0;
      const loom_xdna_tile_coordinate_t source = {
          source_column, static_cast<uint16_t>(north ? 2 : 5)};
      loom_xdna_array_route_tree_t broadcast = {};
      for (uint16_t column = 0; column < family->column_count; ++column) {
        if (column == source_column) {
          continue;
        }
        for (uint16_t row = 2; row < 6; ++row) {
          ASSERT_TRUE(loom_xdna_array_route_stream(
              &routing, 0, &broadcast, source, LOOM_XDNA_STREAM_PORT_CORE, 0,
              {column, row}, LOOM_XDNA_STREAM_PORT_CORE, 0, true));
        }
      }
      // A request reaches every other core without consuming a vertical lane
      // in each receiving column. Those columns can still use every lane for
      // their independent tensor streams after the broadcast is admitted.
      loom_xdna_array_route_tree_t payloads[8][6] = {};
      for (uint16_t column = 0; column < family->column_count; ++column) {
        if (column == source_column) {
          continue;
        }
        for (uint16_t i = 0; i < (north ? 6 : 4); ++i) {
          const loom_xdna_tile_coordinate_t memory = {column, 1};
          const loom_xdna_tile_coordinate_t core = {
              column, static_cast<uint16_t>(3 + i / 2)};
          ASSERT_TRUE(loom_xdna_array_route_dma(
              &routing, 1 + column * 6 + i, &payloads[column][i],
              north ? memory : core, north ? i : i % 2, north ? core : memory,
              north ? i % 2 : i, false));
        }
      }
    }
  }
}

TEST_F(Aie2pComputeRouteTest, CorePacketsAvoidSaturatedSourceColumns) {
  const auto* family = loom_xdna_npu2_array_family();
  for (bool west : {false, true}) {
    for (bool north : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "west=" << west << " north=" << north);
      iree_arena_reset(&arena);
      loom_xdna_array_route_builder_t routing;
      IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
          family, 128, &arena, &routing));
      const uint16_t source_column = west ? 7 : 0;
      const uint16_t destination_column = west ? 5 : 2;
      const uint16_t source_row = north ? 2 : 5;
      const uint16_t destination_row = north ? 3 : 2;
      loom_xdna_array_route_tree_t payloads[6] = {};
      for (uint16_t i = 0; i < (north ? 6 : 4); ++i) {
        const loom_xdna_tile_coordinate_t memory = {source_column, 1};
        const loom_xdna_tile_coordinate_t core = {
            source_column, static_cast<uint16_t>(3 + i / 2)};
        ASSERT_TRUE(loom_xdna_array_route_dma(
            &routing, i, &payloads[i], north ? memory : core, north ? i : i % 2,
            north ? core : memory, north ? i % 2 : i, false));
      }
      const size_t begin = routing.route_count;
      loom_xdna_array_route_tree_t control = {};
      ASSERT_TRUE(loom_xdna_array_route_stream(
          &routing, 6, &control, {source_column, source_row},
          LOOM_XDNA_STREAM_PORT_CORE, 0, {destination_column, destination_row},
          LOOM_XDNA_STREAM_PORT_CORE, 0, true));
      // When the sender's preferred vertical prefix is full, the equally
      // short route turns in the receiving column instead.
      ASSERT_EQ(routing.route_count - begin, north ? 4u : 6u);
      for (size_t i = begin; i + 1 < routing.route_count; ++i) {
        const auto& edge = routing.routes[i];
        if (edge.destination_port == LOOM_XDNA_STREAM_PORT_EAST ||
            edge.destination_port == LOOM_XDNA_STREAM_PORT_WEST) {
          EXPECT_EQ(edge.coordinate.row, source_row);
        } else {
          EXPECT_EQ(edge.coordinate.column, destination_column);
        }
      }
      const auto& terminal = routing.routes[routing.route_count - 1];
      EXPECT_EQ(terminal.coordinate.column, destination_column);
      EXPECT_EQ(terminal.coordinate.row, destination_row);
      EXPECT_EQ(terminal.destination_port, LOOM_XDNA_STREAM_PORT_CORE);
    }
  }
}

TEST_F(Aie2pComputeRouteTest, BranchesAvoidSaturatedDestinationColumns) {
  const auto* family = loom_xdna_npu2_array_family();
  for (bool west : {false, true}) {
    for (bool north : {false, true}) {
      for (bool packet : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "west=" << west << " north="
                                          << north << " packet=" << packet);
        iree_arena_reset(&arena);
        loom_xdna_array_route_builder_t routing;
        loom_xdna_array_route_tree_t payloads[6] = {};
        loom_xdna_array_route_tree_t control = {};
        IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
            family, 128, &arena, &routing));
        const uint16_t source_column = west ? 7 : 0;
        const uint16_t destination_column = west ? 5 : 2;
        const uint16_t source_row = north ? 2 : 5;
        const uint16_t destination_row = north ? 3 : 2;
        const loom_xdna_tile_coordinate_t source = {source_column, source_row};
        // Independent physical senders exhaust the destination column's
        // vertical links without occupying either scalar-stream endpoint.
        for (uint16_t i = 0; i < (north ? 6 : 4); ++i) {
          const loom_xdna_tile_coordinate_t memory = {destination_column, 1};
          const loom_xdna_tile_coordinate_t core = {
              destination_column, static_cast<uint16_t>(3 + i / 2)};
          ASSERT_TRUE(loom_xdna_array_route_dma(
              &routing, i, &payloads[i], north ? memory : core,
              north ? i : i % 2, north ? core : memory, north ? i % 2 : i,
              false));
        }
        const size_t link = 2 * family->column_count + destination_column;
        EXPECT_EQ(north ? routing.link_channels.northbound[link]
                        : routing.link_channels.southbound[link],
                  north ? 63u : 15u);
        // Both turn orders have an existing sender-owned prefix. Circuits
        // retry their failed horizontal-first route; packets use the shared
        // vertical prefix directly.
        ASSERT_TRUE(loom_xdna_array_route_stream(
            &routing, 6, &control, source, LOOM_XDNA_STREAM_PORT_CORE, 0,
            {destination_column, source_row}, LOOM_XDNA_STREAM_PORT_CORE, 0,
            packet));
        ASSERT_TRUE(loom_xdna_array_route_stream(
            &routing, 7, &control, source, LOOM_XDNA_STREAM_PORT_CORE, 0,
            {source_column, destination_row}, LOOM_XDNA_STREAM_PORT_CORE, 0,
            packet));
        const size_t begin = routing.route_count;
        ASSERT_TRUE(loom_xdna_array_route_stream(
            &routing, 8, &control, source, LOOM_XDNA_STREAM_PORT_CORE, 0,
            {destination_column, destination_row}, LOOM_XDNA_STREAM_PORT_CORE,
            0, packet));
        const size_t vertical_hops = north ? 1 : 3;
        ASSERT_EQ(routing.route_count - begin,
                  3 + (packet ? vertical_hops : 0));
        for (size_t i = begin; i < routing.route_count; ++i) {
          const auto& edge = routing.routes[i];
          EXPECT_EQ(edge.channel_index, 8u);
          if (packet && i - begin < vertical_hops) {
            EXPECT_EQ(edge.coordinate.column, source_column);
            EXPECT_EQ(edge.destination_port, north
                                                 ? LOOM_XDNA_STREAM_PORT_NORTH
                                                 : LOOM_XDNA_STREAM_PORT_SOUTH);
          } else {
            EXPECT_EQ(edge.coordinate.row, destination_row);
            EXPECT_EQ(edge.destination_port,
                      i + 1 == routing.route_count ? LOOM_XDNA_STREAM_PORT_CORE
                      : west ? LOOM_XDNA_STREAM_PORT_WEST
                             : LOOM_XDNA_STREAM_PORT_EAST);
          }
        }
        std::vector<size_t> counts(family->column_count * family->row_count);
        for (size_t i = 0; i < routing.route_count; ++i) {
          const auto coordinate = routing.routes[i].coordinate;
          ++counts[coordinate.column * family->row_count + coordinate.row];
        }
        for (size_t i = 0; i < counts.size(); ++i) {
          EXPECT_EQ(routing.tile_route_counts[i], counts[i]);
        }
      }
    }
  }
}

TEST_F(Aie2pComputeRouteTest, PayloadsAvoidSaturatedSourceRows) {
  const auto* family = loom_xdna_npu2_array_family();
  for (bool west : {false, true}) {
    for (bool north : {false, true}) {
      for (bool packet : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "west=" << west << " north="
                                          << north << " packet=" << packet);
        iree_arena_reset(&arena);
        loom_xdna_array_route_builder_t routing;
        loom_xdna_array_route_tree_t payloads[5] = {};
        IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
            family, 64, &arena, &routing));
        const uint16_t column = west ? 7 : 0;
        const uint16_t source_row = north ? 2 : 5;
        const uint16_t destination_row = north ? 3 : 2;
        for (uint16_t i = 0; i < 4; ++i) {
          ASSERT_TRUE(loom_xdna_array_route_dma(
              &routing, i, &payloads[i], {column, 1}, i,
              {static_cast<uint16_t>(west ? column - i - 1 : column + i + 1),
               source_row},
              0, false));
        }
        const size_t begin = routing.route_count;
        ASSERT_TRUE(loom_xdna_array_route_dma(
            &routing, 4, &payloads[4], {column, source_row}, 0,
            {static_cast<uint16_t>(west ? column - 2 : column + 2),
             destination_row},
            0, packet));
        ASSERT_EQ(routing.route_count - begin, north ? 4u : 6u);
        for (size_t i = begin; i + 1 < routing.route_count; ++i) {
          const auto& edge = routing.routes[i];
          if (edge.destination_port == LOOM_XDNA_STREAM_PORT_EAST ||
              edge.destination_port == LOOM_XDNA_STREAM_PORT_WEST) {
            EXPECT_EQ(edge.coordinate.row, destination_row);
          } else {
            EXPECT_EQ(edge.coordinate.column, column);
          }
        }
        EXPECT_EQ(routing.routes[routing.route_count - 1].destination_port,
                  LOOM_XDNA_STREAM_PORT_DMA);
      }
    }
  }
}

TEST_F(Aie2pComputeRouteTest, BothBlockedTurnOrdersLeaveNoReservations) {
  const auto* family = loom_xdna_npu2_array_family();
  loom_xdna_array_route_builder_t routing;
  loom_xdna_array_route_tree_t payloads[12] = {};
  loom_xdna_array_route_tree_t control = {};
  IREE_ASSERT_OK(
      loom_xdna_array_route_builder_initialize(family, 128, &arena, &routing));
  for (uint16_t column : {0, 2}) {
    for (uint16_t i = 0; i < 6; ++i) {
      ASSERT_TRUE(loom_xdna_array_route_dma(
          &routing, column * 3 + i, &payloads[column * 3 + i], {column, 1}, i,
          {column, static_cast<uint16_t>(3 + i / 2)}, i % 2, false));
    }
  }
  ASSERT_TRUE(loom_xdna_array_route_stream(
      &routing, 12, &control, {0, 2}, LOOM_XDNA_STREAM_PORT_CORE, 0, {1, 2},
      LOOM_XDNA_STREAM_PORT_CORE, 0, true));
  const size_t route_count = routing.route_count;
  const size_t node_count = routing.prefixes.node_count;
  const size_t tile_count = family->column_count * family->row_count;
  const std::vector<size_t> counts(routing.tile_route_counts,
                                   routing.tile_route_counts + tile_count);
  const uint32_t* masks[] = {
      routing.link_channels.northbound, routing.link_channels.southbound,
      routing.link_channels.westbound, routing.link_channels.eastbound};
  std::vector<uint32_t> lanes;
  for (const auto* mask : masks) {
    lanes.insert(lanes.end(), mask, mask + tile_count);
  }
  EXPECT_FALSE(loom_xdna_array_route_stream(
      &routing, 13, &control, {0, 2}, LOOM_XDNA_STREAM_PORT_CORE, 0, {2, 3},
      LOOM_XDNA_STREAM_PORT_CORE, 0, true));
  EXPECT_EQ(routing.route_count, route_count);
  EXPECT_EQ(routing.prefixes.node_count, node_count);
  for (size_t i = 0; i < tile_count; ++i) {
    EXPECT_EQ(routing.tile_route_counts[i], counts[i]);
    for (size_t direction = 0; direction < IREE_ARRAYSIZE(masks); ++direction) {
      EXPECT_EQ(masks[direction][i], lanes[direction * tile_count + i]);
    }
  }
}

TEST(Aie2pRouteTest, FailedSuffixDiscardsTentativePacketPrefix) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  const auto* family = loom_xdna_npu2_array_family();
  loom_xdna_array_route_builder_t routing;
  loom_xdna_array_route_tree_t trees[5] = {};
  IREE_ASSERT_OK(
      loom_xdna_array_route_builder_initialize(family, 64, &arena, &routing));
  for (uint16_t worker = 0; worker < 4; ++worker) {
    ASSERT_TRUE(loom_xdna_array_route_dma(
        &routing, worker, &trees[worker],
        {0, static_cast<uint16_t>(worker + 2)}, 0, {0, 1}, worker, false));
  }
  // Reusing this horizontal prefix is legal, but extending it to SRAM would
  // need a fifth southbound lane. Rejection must not leave its new filter.
  ASSERT_TRUE(loom_xdna_array_route_dma(&routing, 4, &trees[4], {1, 3}, 0,
                                        {0, 3}, 0, true));
  const size_t first = routing.route_count;
  const size_t source_tile = family->row_count + 3;
  const auto prefix_count = routing.tile_route_counts[source_tile];
  const auto node_count = routing.prefixes.node_count;
  EXPECT_FALSE(loom_xdna_array_route_dma(&routing, 5, &trees[4], {1, 3}, 0,
                                         {0, 1}, 4, true));
  EXPECT_EQ(routing.route_count, first);
  EXPECT_EQ(routing.tile_route_counts[source_tile], prefix_count);
  EXPECT_EQ(routing.prefixes.node_count, node_count);
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST(Aie2pRouteTest, ExhaustedLinkAllowsAnotherShimSender) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  for (bool packet : {false, true}) {
    iree_arena_reset(&arena);
    loom_xdna_array_route_builder_t routing;
    IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
        loom_xdna_npu2_array_family(), 64, &arena, &routing));
    // All four shim-row lanes from column 2 to column 3 are in use.
    for (uint16_t i = 0; i < 4; ++i) {
      loom_xdna_array_route_tree_t tree = {};
      ASSERT_TRUE(loom_xdna_array_route_dma(
          &routing, i, &tree, {static_cast<uint16_t>(1 + i / 2), 0}, i % 2,
          {static_cast<uint16_t>(3 + i), 2}, 0, packet));
    }
    const auto first = routing.route_count;
    const auto roots = routing.prefixes.node_count;
    loom_xdna_array_route_tree_t tree = {};
    EXPECT_FALSE(loom_xdna_array_route_dma(&routing, 4, &tree, {0, 0}, 0,
                                           {3, 3}, 0, packet));
    EXPECT_EQ(routing.route_count, first);
    EXPECT_EQ(routing.prefixes.node_count, roots);
    ASSERT_EQ(tree.root_index, 0u);
    ASSERT_TRUE(loom_xdna_array_route_dma(&routing, 4, &tree, {3, 0}, 1, {3, 3},
                                          0, packet));
    EXPECT_EQ(routing.routes[first].switch_kind,
              LOOM_XDNA_ARRAY_SWITCH_KIND_SHIM_MUX);
    EXPECT_EQ(routing.routes[first].coordinate.column, 3u);
  }
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST(Aie2pRouteTest, EveryMemoryAndCorePairUsesLegalConnectedSwitches) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  const auto* family = loom_xdna_npu2_array_family();
  const uint16_t worker_rows = family->row_count - 1;
  const uint16_t worker_count = family->column_count * worker_rows;
  for (bool packet : {false, true}) {
    for (uint16_t source_index = 0; source_index < worker_count;
         ++source_index) {
      const loom_xdna_tile_coordinate_t source = {
          static_cast<uint16_t>(source_index / worker_rows),
          static_cast<uint16_t>(1 + source_index % worker_rows)};
      for (uint16_t destination_index = 0; destination_index < worker_count;
           ++destination_index) {
        const loom_xdna_tile_coordinate_t destination = {
            static_cast<uint16_t>(destination_index / worker_rows),
            static_cast<uint16_t>(1 + destination_index % worker_rows)};
        SCOPED_TRACE(::testing::Message()
                     << source.column << "," << source.row << " -> "
                     << destination.column << "," << destination.row
                     << " packet=" << packet);
        iree_arena_reset(&arena);
        loom_xdna_array_route_builder_t routing;
        loom_xdna_array_route_tree_t trees[8] = {};
        IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
            family, family->column_count + family->row_count, &arena,
            &routing));
        ASSERT_TRUE(loom_xdna_array_route_dma(&routing, 0, &trees[0], source, 0,
                                              destination, 0, packet));
        // The SRAM detour remains within the existing array-wide bound; no
        // extra scratch, route capacity, or arbitrary graph search is needed.
        ASSERT_LE(routing.route_count,
                  family->column_count + family->row_count - 1);
        auto coordinate = source;
        auto arrival = LOOM_XDNA_STREAM_PORT_DMA;
        uint8_t arrival_channel = 0;
        for (size_t i = 0; i < routing.route_count; ++i) {
          const auto& edge = routing.routes[i];
          EXPECT_EQ(edge.coordinate.column, coordinate.column);
          EXPECT_EQ(edge.coordinate.row, coordinate.row);
          EXPECT_EQ(edge.source_port, arrival);
          EXPECT_EQ(edge.source_channel, arrival_channel);
          const auto* tile = loom_xdna_array_tile_facts(family, coordinate);
          const auto* input = loom_xdna_array_stream_port_range(
              family, tile->kind, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
              edge.source_port);
          const auto* output = loom_xdna_array_stream_port_range(
              family, tile->kind, LOOM_XDNA_STREAM_DIRECTION_MASTER,
              edge.destination_port);
          EXPECT_NE(loom_xdna_array_stream_destination_channels(
                        family, input, edge.source_channel, output) &
                        (UINT32_C(1) << edge.destination_channel),
                    0u);
          arrival_channel = edge.destination_channel;
          switch (edge.destination_port) {
            case LOOM_XDNA_STREAM_PORT_NORTH:
              ++coordinate.row;
              arrival = LOOM_XDNA_STREAM_PORT_SOUTH;
              break;
            case LOOM_XDNA_STREAM_PORT_SOUTH:
              --coordinate.row;
              arrival = LOOM_XDNA_STREAM_PORT_NORTH;
              break;
            case LOOM_XDNA_STREAM_PORT_EAST:
              ++coordinate.column;
              arrival = LOOM_XDNA_STREAM_PORT_WEST;
              break;
            case LOOM_XDNA_STREAM_PORT_WEST:
              --coordinate.column;
              arrival = LOOM_XDNA_STREAM_PORT_EAST;
              break;
            default:
              EXPECT_EQ(edge.destination_port, LOOM_XDNA_STREAM_PORT_DMA);
              EXPECT_EQ(edge.destination_channel, 0);
              EXPECT_EQ(i + 1, routing.route_count);
              EXPECT_EQ(coordinate.column, destination.column);
              EXPECT_EQ(coordinate.row, destination.row);
              break;
          }
          EXPECT_LT(coordinate.column, family->column_count);
          EXPECT_LT(coordinate.row, family->row_count);
        }
      }
    }
  }
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST(Aie2pRouteTest, SramMulticastSharesNorthAndHorizontalPrefixes) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  const auto* family = loom_xdna_npu2_array_family();
  for (bool packet : {false, true}) {
    iree_arena_reset(&arena);
    loom_xdna_array_route_builder_t routing;
    loom_xdna_array_route_tree_t trees[8] = {};
    IREE_ASSERT_OK(
        loom_xdna_array_route_builder_initialize(family, 32, &arena, &routing));
    const uint16_t columns[] = {7, 2, 5};
    for (uint32_t branch = 0; branch < 3; ++branch) {
      const size_t begin = routing.route_count;
      ASSERT_TRUE(loom_xdna_array_route_dma(&routing, branch, &trees[0], {0, 1},
                                            0, {columns[branch], 3}, 0,
                                            packet));
      EXPECT_EQ(routing.route_count - begin,
                packet || branch == 0 ? columns[branch] + 3u : 1u);
      const auto& endpoint = routing.routes[routing.route_count - 1];
      EXPECT_EQ(endpoint.coordinate.column, columns[branch]);
      EXPECT_EQ(endpoint.coordinate.row, 3);
      EXPECT_EQ(endpoint.source_port, LOOM_XDNA_STREAM_PORT_WEST);
      EXPECT_EQ(endpoint.source_channel, 0);
      EXPECT_EQ(endpoint.destination_port, LOOM_XDNA_STREAM_PORT_DMA);
      EXPECT_EQ(endpoint.destination_channel, 0);
    }
    EXPECT_EQ(routing.link_channels.northbound[family->column_count], 1u);
    EXPECT_EQ(routing.link_channels.northbound[2 * family->column_count], 1u);
    for (uint16_t column = 0; column < 7; ++column) {
      EXPECT_EQ(
          routing.link_channels.eastbound[3 * family->column_count + column],
          1u);
    }
  }
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST(Aie2pRouteTest, SramRoutesRejectExhaustedHorizontalLinks) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  for (bool packet : {false, true}) {
    iree_arena_reset(&arena);
    loom_xdna_array_route_builder_t routing;
    loom_xdna_array_route_tree_t trees[8] = {};
    IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
        loom_xdna_npu2_array_family(), 64, &arena, &routing));
    for (uint8_t stream = 0; stream < 4; ++stream) {
      ASSERT_TRUE(loom_xdna_array_route_dma(
          &routing, stream, &trees[stream], {0, 1}, stream,
          {static_cast<uint16_t>(stream + 1), 2}, 0, packet));
    }
    EXPECT_FALSE(loom_xdna_array_route_dma(&routing, 4, &trees[4], {0, 1}, 4,
                                           {5, 2}, 0, packet));
  }
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST(Aie2pRouteTest, MemoryMulticastBranchesInTheReceivingComputeRow) {
  const auto* family = loom_xdna_npu2_array_family();
  const auto* memory =
      loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_MEMORY);
  const auto* compute =
      loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_COMPUTE);
  for (uint16_t column = 0; column < family->column_count; ++column) {
    for (uint16_t row = compute->first_row;
         row < compute->first_row + compute->row_count; ++row) {
      for (uint8_t source_dma = 0; source_dma < memory->dma.channel_counts[0];
           ++source_dma) {
        for (uint8_t destination_dma = 0;
             destination_dma < compute->dma.channel_counts[1];
             ++destination_dma) {
          for (bool packet : {false, true}) {
            SCOPED_TRACE(::testing::Message()
                         << "source=" << column << "," << +memory->first_row
                         << " dma=" << +source_dma << " row=" << row << " dma="
                         << +destination_dma << " packet=" << packet);
            iree_arena_block_pool_t blocks;
            iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                             &blocks);
            iree_arena_allocator_t arena;
            iree_arena_initialize(&blocks, &arena);
            loom_xdna_array_route_builder_t routing;
            loom_xdna_array_route_tree_t trees[8] = {};
            IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
                family, 128, &arena, &routing));
            for (uint32_t destination = 0; destination < family->column_count;
                 ++destination) {
              const size_t begin = routing.route_count;
              ASSERT_TRUE(loom_xdna_array_route_dma(
                  &routing, destination, &trees[0], {column, memory->first_row},
                  source_dma, {static_cast<uint16_t>(destination), row},
                  destination_dma, packet));
              for (size_t i = begin; i < routing.route_count; ++i) {
                const auto& edge = routing.routes[i];
                EXPECT_EQ(edge.channel_index, destination);
                if (edge.destination_port == LOOM_XDNA_STREAM_PORT_NORTH) {
                  EXPECT_EQ(edge.coordinate.column, column);
                  EXPECT_LT(edge.coordinate.row, row);
                } else if (edge.destination_port ==
                               LOOM_XDNA_STREAM_PORT_EAST ||
                           edge.destination_port ==
                               LOOM_XDNA_STREAM_PORT_WEST) {
                  EXPECT_EQ(edge.coordinate.row, row);
                } else {
                  EXPECT_EQ(edge.destination_port, LOOM_XDNA_STREAM_PORT_DMA);
                  EXPECT_EQ(edge.coordinate.column, destination);
                  EXPECT_EQ(edge.coordinate.row, row);
                  EXPECT_EQ(edge.destination_channel, destination_dma);
                }
              }
              const auto& endpoint = routing.routes[routing.route_count - 1];
              EXPECT_EQ(endpoint.destination_port, LOOM_XDNA_STREAM_PORT_DMA);
            }
            // Circuit branches reuse one vertical trunk and one horizontal
            // row spanning every destination; only endpoint taps are added.
            if (!packet) {
              EXPECT_EQ(routing.route_count, row - memory->first_row +
                                                 family->column_count - 1 +
                                                 family->column_count);
            }
            iree_arena_deinitialize(&arena);
            iree_arena_block_pool_deinitialize(&blocks);
          }
        }
      }
    }
  }
}

TEST(Aie2pRouteTest, ShimDmaSharesPayloadAndQueryRoutesWithCoreCreditReturn) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  const auto* family = loom_xdna_npu2_array_family();
  const auto* shim_facts =
      loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_SHIM_NOC);
  const auto* core_facts =
      loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_COMPUTE);
  for (uint16_t column = 0; column < family->column_count; ++column) {
    const loom_xdna_tile_coordinate_t shim = {column, 0};
    for (uint16_t destination = 0; destination < family->column_count;
         ++destination) {
      for (uint16_t row = 1; row < family->row_count; ++row) {
        const loom_xdna_tile_coordinate_t payload = {destination, row};
        const loom_xdna_tile_coordinate_t core = {
            destination, static_cast<uint16_t>(row < core_facts->first_row
                                                   ? core_facts->first_row
                                                   : row)};
        for (uint8_t engine = 0; engine < shim_facts->dma.channel_counts[0];
             ++engine) {
          SCOPED_TRACE(::testing::Message()
                       << column << ":" << unsigned(engine) << " -> "
                       << destination << "," << row);
          iree_arena_reset(&arena);
          loom_xdna_array_route_builder_t routing;
          loom_xdna_array_route_tree_t trees[8] = {};
          IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
              family, 3 * (family->column_count + family->row_count + 2),
              &arena, &routing));
          ASSERT_TRUE(loom_xdna_array_route_stream(
              &routing, 0, &trees[0], shim, LOOM_XDNA_STREAM_PORT_DMA, engine,
              payload, LOOM_XDNA_STREAM_PORT_DMA, 0, true));
          const auto& source_mux = routing.routes[0];
          EXPECT_EQ(source_mux.switch_kind,
                    LOOM_XDNA_ARRAY_SWITCH_KIND_SHIM_MUX);
          EXPECT_EQ(source_mux.source_port, LOOM_XDNA_STREAM_PORT_DMA);
          EXPECT_EQ(source_mux.source_channel, engine);
          EXPECT_EQ(source_mux.destination_port, LOOM_XDNA_STREAM_PORT_NORTH);
          EXPECT_EQ(source_mux.destination_channel,
                    shim_facts->dma.channels[0][engine].stream_channel);
          const size_t query_begin = routing.route_count;
          ASSERT_TRUE(loom_xdna_array_route_stream(
              &routing, 1, &trees[0], shim, LOOM_XDNA_STREAM_PORT_DMA, engine,
              core, LOOM_XDNA_STREAM_PORT_CORE, 0, true));
          // A second packet class retains the full switch path but reuses the
          // physical mux and the same source lane.
          EXPECT_EQ(routing.routes[query_begin].source_port,
                    LOOM_XDNA_STREAM_PORT_SOUTH);
          EXPECT_EQ(routing.routes[query_begin].source_channel,
                    source_mux.destination_channel);
          EXPECT_EQ(routing.routes[routing.route_count - 1].destination_port,
                    LOOM_XDNA_STREAM_PORT_CORE);
          ASSERT_TRUE(loom_xdna_array_route_stream(
              &routing, 2, &trees[2], core, LOOM_XDNA_STREAM_PORT_CORE, 0, shim,
              LOOM_XDNA_STREAM_PORT_DMA, engine, true));
          const auto& credit_mux = routing.routes[routing.route_count - 1];
          const auto& credit_switch = routing.routes[routing.route_count - 2];
          EXPECT_EQ(credit_mux.switch_kind,
                    LOOM_XDNA_ARRAY_SWITCH_KIND_SHIM_MUX);
          EXPECT_EQ(credit_mux.source_port, LOOM_XDNA_STREAM_PORT_NORTH);
          EXPECT_EQ(credit_mux.destination_port, LOOM_XDNA_STREAM_PORT_DMA);
          EXPECT_EQ(credit_mux.destination_channel, engine);
          EXPECT_EQ(credit_switch.destination_port,
                    LOOM_XDNA_STREAM_PORT_SOUTH);
          EXPECT_EQ(credit_switch.destination_channel,
                    credit_mux.source_channel);
          EXPECT_EQ(credit_mux.source_channel,
                    shim_facts->dma.channels[1][engine].stream_channel);
          for (size_t i = 0; i < routing.route_count; ++i) {
            const auto& edge = routing.routes[i];
            if (edge.switch_kind == LOOM_XDNA_ARRAY_SWITCH_KIND_SHIM_MUX) {
              continue;
            }
            const auto* tile =
                loom_xdna_array_tile_facts(family, edge.coordinate);
            const auto* input = loom_xdna_array_stream_port_range(
                family, tile->kind, LOOM_XDNA_STREAM_DIRECTION_SLAVE,
                edge.source_port);
            const auto* output = loom_xdna_array_stream_port_range(
                family, tile->kind, LOOM_XDNA_STREAM_DIRECTION_MASTER,
                edge.destination_port);
            EXPECT_NE(loom_xdna_array_stream_destination_channels(
                          family, input, edge.source_channel, output) &
                          (UINT32_C(1) << edge.destination_channel),
                      0u);
          }
        }
      }
    }
  }
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST(Aie2pRouteTest, ReceiverGrantSharesOnlyItsPayloadSuffix) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  const auto* family = loom_xdna_npu2_array_family();
  loom_xdna_array_route_builder_t routing;
  loom_xdna_array_route_tree_t trees[8] = {};
  IREE_ASSERT_OK(
      loom_xdna_array_route_builder_initialize(family, 64, &arena, &routing));
  // Four real compute DMA senders occupy every lane of the final two links.
  const loom_xdna_tile_coordinate_t sources[] = {
      {0, 3}, {0, 3}, {0, 4}, {0, 5}};
  const uint8_t engines[] = {0, 1, 0, 0};
  size_t carrier_count = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    ASSERT_TRUE(loom_xdna_array_route_dma(&routing, i, &trees[i], sources[i],
                                          engines[i], {0, 1}, i, false));
    if (!i) {
      carrier_count = routing.route_count;
    }
  }
  loom_xdna_array_route_sharing_t sharing;
  IREE_ASSERT_OK(loom_xdna_array_route_sharing_initialize(
      &routing, 0, carrier_count, {0, 1},
      LOOM_XDNA_ARRAY_ROUTE_CARRIER_GRANTED_PAYLOAD, &sharing));
  const loom_xdna_tile_coordinate_t control_sources[] = {{0, 4}, {1, 5}};
  for (uint32_t i = 0; i < IREE_ARRAYSIZE(control_sources); ++i) {
    const uint32_t source = 4 + i;
    const size_t first = routing.route_count;
    ASSERT_TRUE(loom_xdna_array_route_control(
        &routing, source, &trees[source], control_sources[i],
        LOOM_XDNA_STREAM_PORT_CORE, 0, {0, 1}, &sharing));
    EXPECT_TRUE(sharing.used);
    // Cross-column control enters the carrier column on its compute row,
    // preserving the path before it joins the granted payload suffix.
    if (control_sources[i].column != sharing.destination.column) {
      EXPECT_EQ(routing.routes[first].coordinate.row, control_sources[i].row);
      EXPECT_EQ(routing.routes[first].destination_port,
                LOOM_XDNA_STREAM_PORT_WEST);
    }
    // Both controls converge on the carrier and retain exactly its suffix,
    // so one physical input/packet cannot fork and duplicate the control write.
    for (size_t i = first; i < routing.route_count; ++i) {
      const auto& edge = routing.routes[i];
      if (edge.coordinate.row == 3 || edge.coordinate.row == 2) {
        EXPECT_EQ(edge.destination_port, LOOM_XDNA_STREAM_PORT_SOUTH);
        EXPECT_EQ(edge.destination_channel, 0);
      }
      if (edge.coordinate.row == 2 || edge.coordinate.row == 1) {
        EXPECT_EQ(edge.source_port, LOOM_XDNA_STREAM_PORT_NORTH);
        EXPECT_EQ(edge.source_channel, 0);
      }
    }
    EXPECT_EQ(routing.routes[routing.route_count - 1].destination_port,
              LOOM_XDNA_STREAM_PORT_TILE_CONTROL);
  }
  // An existing source prefix cannot extend the shared stream to another
  // destination outside the granted packet domain.
  EXPECT_FALSE(loom_xdna_array_route_stream(
      &routing, 6, &trees[4], {0, 4}, LOOM_XDNA_STREAM_PORT_CORE, 0, {0, 2},
      LOOM_XDNA_STREAM_PORT_TILE_CONTROL, 0, true));
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST(Aie2pRouteTest, AvailableControlLaneKeepsPayloadUnshared) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  loom_xdna_array_route_builder_t routing;
  loom_xdna_array_route_tree_t trees[8] = {};
  IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
      loom_xdna_npu2_array_family(), 16, &arena, &routing));
  ASSERT_TRUE(loom_xdna_array_route_dma(&routing, 0, &trees[0], {0, 2}, 0,
                                        {0, 1}, 0, false));
  loom_xdna_array_route_sharing_t sharing;
  IREE_ASSERT_OK(loom_xdna_array_route_sharing_initialize(
      &routing, 0, routing.route_count, {0, 1},
      LOOM_XDNA_ARRAY_ROUTE_CARRIER_GRANTED_PAYLOAD, &sharing));
  const size_t first = routing.route_count;
  ASSERT_TRUE(loom_xdna_array_route_control(&routing, 1, &trees[1], {0, 2},
                                            LOOM_XDNA_STREAM_PORT_CORE, 0,
                                            {0, 1}, &sharing));
  EXPECT_FALSE(sharing.used);
  EXPECT_EQ(routing.routes[first].destination_channel, 1);
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST(Aie2pRouteTest, GrantedControlContinuesBeyondPayloadReceiver) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  const auto* family = loom_xdna_npu2_array_family();
  for (bool shim_first : {false, true}) {
    iree_arena_reset(&arena);
    loom_xdna_array_route_builder_t routing;
    loom_xdna_array_route_tree_t trees[8] = {};
    IREE_ASSERT_OK(
        loom_xdna_array_route_builder_initialize(family, 64, &arena, &routing));
    size_t carrier_count = 0;
    for (uint32_t i = 0; i < 4; ++i) {
      ASSERT_TRUE(loom_xdna_array_route_dma(&routing, i, &trees[i],
                                            {0, static_cast<uint16_t>(i + 2)},
                                            0, {0, 1}, i, false));
      if (!i) {
        carrier_count = routing.route_count;
      }
    }
    loom_xdna_array_route_sharing_t sharing;
    IREE_ASSERT_OK(loom_xdna_array_route_sharing_initialize(
        &routing, 0, carrier_count, {0, 1},
        LOOM_XDNA_ARRAY_ROUTE_CARRIER_GRANTED_PAYLOAD, &sharing));
    for (uint32_t i = 0; i < 2; ++i) {
      const uint16_t row = (i == 0) == shim_first ? 0 : 1;
      const size_t first = routing.route_count;
      ASSERT_TRUE(loom_xdna_array_route_control(
          &routing, 4 + i, &trees[4], {0, 2}, LOOM_XDNA_STREAM_PORT_CORE, 0,
          {0, row}, &sharing));
      ASSERT_EQ(routing.route_count - first, 3u - row);
      const auto& shared = routing.routes[first];
      EXPECT_EQ(shared.coordinate.row, 2);
      EXPECT_EQ(shared.source_port, LOOM_XDNA_STREAM_PORT_CORE);
      EXPECT_EQ(shared.destination_port, LOOM_XDNA_STREAM_PORT_SOUTH);
      EXPECT_EQ(shared.destination_channel, 0);
      const auto& receiver = routing.routes[first + 1];
      EXPECT_EQ(receiver.coordinate.row, 1);
      EXPECT_EQ(receiver.source_port, LOOM_XDNA_STREAM_PORT_NORTH);
      EXPECT_EQ(receiver.source_channel, 0);
      EXPECT_EQ(receiver.destination_port,
                row ? LOOM_XDNA_STREAM_PORT_TILE_CONTROL
                    : LOOM_XDNA_STREAM_PORT_SOUTH);
      EXPECT_EQ(receiver.destination_channel, 0);
      const auto& terminal = routing.routes[routing.route_count - 1];
      EXPECT_EQ(terminal.coordinate.row, row);
      EXPECT_EQ(terminal.destination_port, LOOM_XDNA_STREAM_PORT_TILE_CONTROL);
    }
    const size_t other_first = routing.route_count;
    // A second arithmetic core shares the same packet namespace and must
    // retain the already reserved continuation after the payload receiver.
    ASSERT_TRUE(loom_xdna_array_route_control(&routing, 7, &trees[7], {0, 3},
                                              LOOM_XDNA_STREAM_PORT_CORE, 0,
                                              {0, 0}, &sharing));
    ASSERT_EQ(routing.route_count - other_first, 4u);
    for (size_t i = other_first + 1; i < other_first + 3; ++i) {
      EXPECT_EQ(routing.routes[i].destination_port,
                LOOM_XDNA_STREAM_PORT_SOUTH);
      EXPECT_EQ(routing.routes[i].destination_channel, 0);
    }
    const auto& other_terminal = routing.routes[routing.route_count - 1];
    EXPECT_EQ(other_terminal.coordinate.row, 0);
    EXPECT_EQ(other_terminal.source_channel, 0);
    EXPECT_EQ(other_terminal.destination_port,
              LOOM_XDNA_STREAM_PORT_TILE_CONTROL);
    EXPECT_TRUE(sharing.used);
    EXPECT_EQ(routing.link_channels.southbound[family->column_count], 15u);
    EXPECT_EQ(routing.link_channels.southbound[0], 1u);
  }
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST(Aie2pRouteTest, GrantedControlRequiresFreeContinuationBeyondReceiver) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  loom_xdna_array_route_builder_t routing;
  loom_xdna_array_route_tree_t trees[8] = {};
  IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
      loom_xdna_npu2_array_family(), 64, &arena, &routing));
  size_t carrier_count = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    ASSERT_TRUE(loom_xdna_array_route_dma(&routing, i, &trees[i],
                                          {0, static_cast<uint16_t>(i + 2)}, 0,
                                          {0, 1}, i, false));
    if (!i) {
      carrier_count = routing.route_count;
    }
  }
  loom_xdna_array_route_sharing_t sharing;
  IREE_ASSERT_OK(loom_xdna_array_route_sharing_initialize(
      &routing, 0, carrier_count, {0, 1},
      LOOM_XDNA_ARRAY_ROUTE_CARRIER_GRANTED_PAYLOAD, &sharing));
  ASSERT_TRUE(loom_xdna_array_route_stream(
      &routing, 4, &trees[4], {0, 1}, LOOM_XDNA_STREAM_PORT_TILE_CONTROL, 0,
      {0, 0}, LOOM_XDNA_STREAM_PORT_TILE_CONTROL, 0, true));
  const size_t first = routing.route_count;
  // SRAM north/south passthrough preserves the lane. The carrier's lane zero
  // cannot reach the shim now; another free SRAM-to-shim lane is insufficient.
  EXPECT_FALSE(loom_xdna_array_route_control(&routing, 5, &trees[5], {0, 2},
                                             LOOM_XDNA_STREAM_PORT_CORE, 0,
                                             {0, 0}, &sharing));
  EXPECT_EQ(routing.route_count, first);
  EXPECT_FALSE(sharing.used);
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST(Aie2pRouteTest, CommandCarrierRetainsEachUpstreamExtension) {
  for (const auto& order :
       {std::vector<uint16_t>{3, 4, 5}, std::vector<uint16_t>{4, 5, 3},
        std::vector<uint16_t>{5, 4, 3}}) {
    iree_arena_block_pool_t blocks;
    iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
    iree_arena_allocator_t arena;
    iree_arena_initialize(&blocks, &arena);
    loom_xdna_array_route_builder_t routing;
    loom_xdna_array_route_tree_t payloads[3] = {};
    loom_xdna_array_route_tree_t commands[4] = {};
    IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
        loom_xdna_npu2_array_family(), 128, &arena, &routing));
    for (uint8_t i = 0; i < 3; ++i) {
      ASSERT_TRUE(loom_xdna_array_route_dma(
          &routing, i, &payloads[i], {0, static_cast<uint16_t>(i < 2 ? 5 : 4)},
          i % 2, {0, 1}, i, false));
    }
    const size_t first = routing.route_count;
    ASSERT_TRUE(loom_xdna_array_route_stream(
        &routing, 3, &commands[0], {0, 2}, LOOM_XDNA_STREAM_PORT_CORE, 0,
        {0, 1}, LOOM_XDNA_STREAM_PORT_TILE_CONTROL, 0, true));
    loom_xdna_array_route_sharing_t sharing;
    IREE_ASSERT_OK(loom_xdna_array_route_sharing_initialize(
        &routing, first, routing.route_count - first, {0, 1},
        LOOM_XDNA_ARRAY_ROUTE_CARRIER_HARDWARE_COMMAND, &sharing));
    for (uint16_t row : order) {
      SCOPED_TRACE(row);
      const size_t begin = routing.route_count;
      ASSERT_TRUE(loom_xdna_array_route_control(
          &routing, row + 2, &commands[row - 2], {0, row},
          LOOM_XDNA_STREAM_PORT_CORE, 0, {0, 1}, &sharing));
      ASSERT_EQ(routing.route_count - begin, row);
      // Every sender converges onto the sole command lane before the three
      // independent payload streams consume the remaining southbound lanes.
      for (size_t i = begin; i < routing.route_count; ++i) {
        const auto& edge = routing.routes[i];
        if (edge.coordinate.row >= 2 && edge.coordinate.row <= 4) {
          EXPECT_EQ(edge.destination_port, LOOM_XDNA_STREAM_PORT_SOUTH);
          EXPECT_EQ(edge.destination_channel, 3u);
        }
      }
    }
    EXPECT_TRUE(sharing.used);
    iree_arena_deinitialize(&arena);
    iree_arena_block_pool_deinitialize(&blocks);
  }
}

TEST(Aie2pRouteTest, SharingIdentitySurvivesOwnerRetirement) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  loom_xdna_array_route_builder_t routing;
  loom_xdna_array_route_tree_t trees[5] = {};
  IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
      loom_xdna_npu2_array_family(), 64, &arena, &routing));
  size_t carrier_count = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    ASSERT_TRUE(loom_xdna_array_route_dma(&routing, i, &trees[i],
                                          {0, static_cast<uint16_t>(i + 2)}, 0,
                                          {0, 1}, i, false));
    if (!i) {
      carrier_count = routing.route_count;
    }
  }
  loom_xdna_array_route_sharing_t sharing;
  IREE_ASSERT_OK(loom_xdna_array_route_sharing_initialize(
      &routing, 0, carrier_count, {0, 1},
      LOOM_XDNA_ARRAY_ROUTE_CARRIER_GRANTED_PAYLOAD, &sharing));
  ASSERT_TRUE(loom_xdna_array_route_control(&routing, 4, &trees[4], {0, 2},
                                            LOOM_XDNA_STREAM_PORT_CORE, 0,
                                            {0, 1}, &sharing));
  ASSERT_TRUE(sharing.used);
  auto retained = sharing;
  // Reusing the old record for a new domain cannot acquire the old prefix.
  // Domain identity belongs to the routing owner, not this record's address.
  IREE_ASSERT_OK(loom_xdna_array_route_sharing_initialize(
      &routing, 0, carrier_count, {0, 1},
      LOOM_XDNA_ARRAY_ROUTE_CARRIER_GRANTED_PAYLOAD, &sharing));
  EXPECT_NE(sharing.domain, retained.domain);
  iree_arena_allocator_t retained_arena;
  iree_arena_initialize(&blocks, &retained_arena);
  loom_xdna_array_route_builder_t cloned;
  IREE_ASSERT_OK(loom_xdna_array_route_builder_clone(&routing, 64,
                                                     &retained_arena, &cloned));
  EXPECT_NE(cloned.routes, routing.routes);
  EXPECT_NE(cloned.prefixes.nodes, routing.prefixes.nodes);
  EXPECT_NE(cloned.domains, routing.domains);
  routing = cloned;
  iree_arena_deinitialize(&arena);
  const size_t first = routing.route_count;
  EXPECT_FALSE(loom_xdna_array_route_control(&routing, 5, &trees[4], {0, 2},
                                             LOOM_XDNA_STREAM_PORT_CORE, 0,
                                             {0, 0}, &sharing));
  EXPECT_EQ(routing.route_count, first);
  ASSERT_TRUE(loom_xdna_array_route_control(&routing, 5, &trees[4], {0, 2},
                                            LOOM_XDNA_STREAM_PORT_CORE, 0,
                                            {0, 0}, &retained));
  ASSERT_EQ(routing.route_count - first, 3u);
  const auto& shared = routing.routes[first];
  EXPECT_EQ(shared.destination_port, LOOM_XDNA_STREAM_PORT_SOUTH);
  EXPECT_EQ(shared.destination_channel, 0);
  const auto& terminal = routing.routes[routing.route_count - 1];
  EXPECT_EQ(terminal.coordinate.row, 0);
  EXPECT_EQ(terminal.source_channel, 0);
  EXPECT_EQ(terminal.destination_port, LOOM_XDNA_STREAM_PORT_TILE_CONTROL);
  iree_arena_deinitialize(&retained_arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST(Aie2pRouteTest, MulticastIdentitySurvivesOwnerRetirement) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  loom_xdna_array_route_builder_t routing;
  loom_xdna_array_route_tree_t source = {};
  IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
      loom_xdna_npu2_array_family(), 64, &arena, &routing));
  loom_xdna_array_route_multicast_t multicast;
  IREE_ASSERT_OK(
      loom_xdna_array_route_multicast_initialize(&routing, &multicast));
  ASSERT_TRUE(loom_xdna_array_route_multicast(&routing, 0, &source, {0, 1}, 0,
                                              {1, 2}, 0, &multicast));
  auto retained = multicast;
  iree_arena_allocator_t retained_arena;
  iree_arena_initialize(&blocks, &retained_arena);
  loom_xdna_array_route_builder_t cloned;
  IREE_ASSERT_OK(loom_xdna_array_route_builder_clone(&routing, 64,
                                                     &retained_arena, &cloned));
  routing = cloned;
  iree_arena_deinitialize(&arena);
  IREE_ASSERT_OK(
      loom_xdna_array_route_multicast_initialize(&routing, &multicast));
  EXPECT_NE(multicast.domain, retained.domain);
  const size_t first = routing.route_count;
  EXPECT_FALSE(loom_xdna_array_route_multicast(&routing, 1, &source, {0, 1}, 0,
                                               {1, 3}, 0, &multicast));
  EXPECT_EQ(routing.route_count, first);
  ASSERT_TRUE(loom_xdna_array_route_multicast(&routing, 1, &source, {0, 1}, 0,
                                              {1, 3}, 0, &retained));
  EXPECT_EQ(routing.routes[routing.route_count - 1].coordinate.row, 3);
  EXPECT_EQ(routing.routes[routing.route_count - 1].destination_port,
            LOOM_XDNA_STREAM_PORT_DMA);
  iree_arena_deinitialize(&retained_arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST(Aie2pRouteTest, EmptyOwnerCanBeClonedAndExtended) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  loom_xdna_array_route_builder_t source;
  IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
      loom_xdna_npu2_array_family(), 0, &arena, &source));
  loom_xdna_array_route_builder_t empty;
  IREE_ASSERT_OK(
      loom_xdna_array_route_builder_clone(&source, 0, &arena, &empty));
  EXPECT_EQ(empty.route_count, 0u);
  EXPECT_EQ(empty.routes, nullptr);
  loom_xdna_array_route_builder_t extended;
  IREE_ASSERT_OK(
      loom_xdna_array_route_builder_clone(&empty, 8, &arena, &extended));
  loom_xdna_array_route_tree_t tree = {};
  ASSERT_TRUE(loom_xdna_array_route_stream(
      &extended, 0, &tree, {0, 2}, LOOM_XDNA_STREAM_PORT_CORE, 0, {0, 2},
      LOOM_XDNA_STREAM_PORT_TILE_CONTROL, 0, true));
  EXPECT_EQ(extended.route_count, 1u);
  EXPECT_EQ(extended.routes[0].source_port, LOOM_XDNA_STREAM_PORT_CORE);
  EXPECT_EQ(extended.routes[0].destination_port,
            LOOM_XDNA_STREAM_PORT_TILE_CONTROL);
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

namespace {

void ExpectNpu1RoutesUseLegalSwitches(
    const loom_xdna_array_family_t* family,
    const loom_xdna_array_route_builder_t& routing) {
  for (size_t i = 0; i < routing.route_count; ++i) {
    const auto& edge = routing.routes[i];
    SCOPED_TRACE(i);
    EXPECT_LT(edge.coordinate.column, family->column_count);
    EXPECT_LT(edge.coordinate.row, family->row_count);
    if (edge.switch_kind != LOOM_XDNA_ARRAY_SWITCH_KIND_STREAM_SWITCH) {
      continue;
    }
    const auto* tile = loom_xdna_array_tile_facts(family, edge.coordinate);
    const auto* input = loom_xdna_array_stream_port_range(
        family, tile->kind, LOOM_XDNA_STREAM_DIRECTION_SLAVE, edge.source_port);
    const auto* output = loom_xdna_array_stream_port_range(
        family, tile->kind, LOOM_XDNA_STREAM_DIRECTION_MASTER,
        edge.destination_port);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);
    EXPECT_NE(loom_xdna_array_stream_destination_channels(
                  family, input, edge.source_channel, output) &
                  (UINT32_C(1) << edge.destination_channel),
              0u);
  }
}

}  // namespace

TEST(Npu1RouteTest, EveryMemoryAndCorePairUsesLegalNpu1Switches) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  const auto* family = loom_xdna_npu1_array_family();
  const uint16_t worker_rows = family->row_count - 1;
  const uint16_t worker_count = family->column_count * worker_rows;
  for (bool packet : {false, true}) {
    for (uint16_t source_index = 0; source_index < worker_count;
         ++source_index) {
      const loom_xdna_tile_coordinate_t source = {
          static_cast<uint16_t>(source_index / worker_rows),
          static_cast<uint16_t>(1 + source_index % worker_rows)};
      for (uint16_t destination_index = 0; destination_index < worker_count;
           ++destination_index) {
        const loom_xdna_tile_coordinate_t destination = {
            static_cast<uint16_t>(destination_index / worker_rows),
            static_cast<uint16_t>(1 + destination_index % worker_rows)};
        SCOPED_TRACE(::testing::Message()
                     << source.column << "," << source.row << " -> "
                     << destination.column << "," << destination.row
                     << " packet=" << packet);
        iree_arena_reset(&arena);
        loom_xdna_array_route_builder_t routing;
        loom_xdna_array_route_tree_t tree = {};
        IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
            family, family->column_count + family->row_count, &arena,
            &routing));
        ASSERT_TRUE(loom_xdna_array_route_dma(&routing, 0, &tree, source, 0,
                                              destination, 0, packet));
        ASSERT_GT(routing.route_count, 0u);
        ASSERT_LE(routing.route_count,
                  family->column_count + family->row_count - 1);
        ExpectNpu1RoutesUseLegalSwitches(family, routing);
        const auto& terminal = routing.routes[routing.route_count - 1];
        EXPECT_EQ(terminal.coordinate.column, destination.column);
        EXPECT_EQ(terminal.coordinate.row, destination.row);
        EXPECT_EQ(terminal.destination_port, LOOM_XDNA_STREAM_PORT_DMA);
        EXPECT_EQ(terminal.destination_channel, 0);
      }
    }
  }
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST(Npu1RouteTest, ShimControlReachesEveryCoreAcrossFourColumns) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  const auto* family = loom_xdna_npu1_array_family();
  for (uint16_t source_column = 0; source_column < family->column_count;
       ++source_column) {
    for (uint16_t destination_column = 0;
         destination_column < family->column_count; ++destination_column) {
      for (uint16_t destination_row = 2; destination_row < family->row_count;
           ++destination_row) {
        SCOPED_TRACE(::testing::Message()
                     << source_column << ",0 -> " << destination_column << ","
                     << destination_row);
        iree_arena_reset(&arena);
        loom_xdna_array_route_builder_t routing;
        loom_xdna_array_route_tree_t tree = {};
        IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
            family, family->column_count + family->row_count + 2, &arena,
            &routing));
        ASSERT_TRUE(loom_xdna_array_route_control(
            &routing, 0, &tree, {source_column, 0},
            LOOM_XDNA_STREAM_PORT_TILE_CONTROL, 0,
            {destination_column, destination_row}, nullptr));
        ExpectNpu1RoutesUseLegalSwitches(family, routing);
        const auto& terminal = routing.routes[routing.route_count - 1];
        EXPECT_EQ(terminal.coordinate.column, destination_column);
        EXPECT_EQ(terminal.coordinate.row, destination_row);
        EXPECT_EQ(terminal.destination_port,
                  LOOM_XDNA_STREAM_PORT_TILE_CONTROL);
      }
    }
  }
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST(Npu1RouteTest, ShimDmaSharesPayloadAndQueryRoutesWithCoreCreditReturn) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  const auto* family = loom_xdna_npu1_array_family();
  const auto* shim_facts =
      loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_SHIM_NOC);
  const auto* core_facts =
      loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_COMPUTE);
  for (uint16_t column = 0; column < family->column_count; ++column) {
    const loom_xdna_tile_coordinate_t shim = {column, 0};
    for (uint16_t destination = 0; destination < family->column_count;
         ++destination) {
      for (uint16_t row = 1; row < family->row_count; ++row) {
        const loom_xdna_tile_coordinate_t payload = {destination, row};
        const loom_xdna_tile_coordinate_t core = {
            destination, static_cast<uint16_t>(row < core_facts->first_row
                                                   ? core_facts->first_row
                                                   : row)};
        for (uint8_t engine = 0; engine < shim_facts->dma.channel_counts[0];
             ++engine) {
          SCOPED_TRACE(::testing::Message()
                       << column << ":" << unsigned(engine) << " -> "
                       << destination << "," << row);
          iree_arena_reset(&arena);
          loom_xdna_array_route_builder_t routing;
          loom_xdna_array_route_tree_t trees[8] = {};
          IREE_ASSERT_OK(loom_xdna_array_route_builder_initialize(
              family, 3 * (family->column_count + family->row_count + 2),
              &arena, &routing));
          ASSERT_TRUE(loom_xdna_array_route_stream(
              &routing, 0, &trees[0], shim, LOOM_XDNA_STREAM_PORT_DMA, engine,
              payload, LOOM_XDNA_STREAM_PORT_DMA, 0, true));
          const auto& source_mux = routing.routes[0];
          EXPECT_EQ(source_mux.switch_kind,
                    LOOM_XDNA_ARRAY_SWITCH_KIND_SHIM_MUX);
          EXPECT_EQ(source_mux.coordinate.column, column);
          EXPECT_EQ(source_mux.coordinate.row, 0);
          EXPECT_EQ(source_mux.source_channel, engine);
          EXPECT_EQ(source_mux.destination_channel,
                    shim_facts->dma.channels[0][engine].stream_channel);
          const size_t query_begin = routing.route_count;
          ASSERT_TRUE(loom_xdna_array_route_stream(
              &routing, 1, &trees[0], shim, LOOM_XDNA_STREAM_PORT_DMA, engine,
              core, LOOM_XDNA_STREAM_PORT_CORE, 0, true));
          EXPECT_EQ(routing.routes[query_begin].source_port,
                    LOOM_XDNA_STREAM_PORT_SOUTH);
          EXPECT_EQ(routing.routes[query_begin].source_channel,
                    source_mux.destination_channel);
          EXPECT_EQ(routing.routes[routing.route_count - 1].destination_port,
                    LOOM_XDNA_STREAM_PORT_CORE);
          ASSERT_TRUE(loom_xdna_array_route_stream(
              &routing, 2, &trees[2], core, LOOM_XDNA_STREAM_PORT_CORE, 0, shim,
              LOOM_XDNA_STREAM_PORT_DMA, engine, true));
          const auto& credit_mux = routing.routes[routing.route_count - 1];
          const auto& credit_switch = routing.routes[routing.route_count - 2];
          EXPECT_EQ(credit_mux.switch_kind,
                    LOOM_XDNA_ARRAY_SWITCH_KIND_SHIM_MUX);
          EXPECT_EQ(credit_mux.destination_channel, engine);
          EXPECT_EQ(credit_switch.destination_port,
                    LOOM_XDNA_STREAM_PORT_SOUTH);
          EXPECT_EQ(credit_mux.source_channel,
                    shim_facts->dma.channels[1][engine].stream_channel);
          ExpectNpu1RoutesUseLegalSwitches(family, routing);
        }
      }
    }
  }
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

TEST(Npu1RouteTest, RejectsInvalidCoordinatesPortsAndDmaChannels) {
  iree_arena_block_pool_t blocks;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &blocks);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&blocks, &arena);
  const auto* family = loom_xdna_npu1_array_family();
  loom_xdna_array_route_builder_t routing;
  IREE_ASSERT_OK(
      loom_xdna_array_route_builder_initialize(family, 32, &arena, &routing));
  loom_xdna_array_route_tree_t tree = {};
  EXPECT_FALSE(loom_xdna_array_route_dma(&routing, 0, &tree, {4, 2}, 0, {0, 2},
                                         0, false));
  EXPECT_FALSE(loom_xdna_array_route_dma(&routing, 0, &tree, {0, 6}, 0, {0, 2},
                                         0, false));
  EXPECT_FALSE(loom_xdna_array_route_dma(&routing, 0, &tree, {0, 2}, 0, {0, 6},
                                         0, false));
  // NPU1 compute/shims have two engines per direction; memory has six.
  EXPECT_FALSE(loom_xdna_array_route_dma(&routing, 0, &tree, {0, 2}, 2, {0, 3},
                                         0, false));
  EXPECT_FALSE(loom_xdna_array_route_dma(&routing, 0, &tree, {0, 1}, 6, {0, 3},
                                         0, false));
  EXPECT_FALSE(loom_xdna_array_route_dma(&routing, 0, &tree, {0, 0}, 2, {0, 3},
                                         0, false));
  EXPECT_FALSE(loom_xdna_array_route_dma(&routing, 0, &tree, {0, 2}, 0, {0, 3},
                                         2, false));
  EXPECT_FALSE(loom_xdna_array_route_dma(&routing, 0, &tree, {0, 2}, 0, {0, 0},
                                         2, false));
  // ShimNOC has no CORE switch port; memory tiles have no WEST/East ports.
  EXPECT_FALSE(loom_xdna_array_route_stream(
      &routing, 0, &tree, {0, 0}, LOOM_XDNA_STREAM_PORT_CORE, 0, {0, 2},
      LOOM_XDNA_STREAM_PORT_CORE, 0, true));
  EXPECT_FALSE(loom_xdna_array_route_stream(
      &routing, 0, &tree, {0, 2}, LOOM_XDNA_STREAM_PORT_CORE, 1, {0, 3},
      LOOM_XDNA_STREAM_PORT_CORE, 0, true));
  EXPECT_FALSE(loom_xdna_array_route_stream(
      &routing, 0, &tree, {0, 2}, LOOM_XDNA_STREAM_PORT_CORE, 0, {0, 1},
      LOOM_XDNA_STREAM_PORT_CORE, 0, true));
  EXPECT_FALSE(loom_xdna_array_route_control(&routing, 0, &tree, {4, 0},
                                             LOOM_XDNA_STREAM_PORT_TILE_CONTROL,
                                             0, {0, 2}, nullptr));
  EXPECT_FALSE(loom_xdna_array_route_control(&routing, 0, &tree, {0, 0},
                                             LOOM_XDNA_STREAM_PORT_DMA, 2,
                                             {0, 2}, nullptr));
  loom_xdna_array_route_multicast_t multicast;
  IREE_ASSERT_OK(
      loom_xdna_array_route_multicast_initialize(&routing, &multicast));
  EXPECT_FALSE(loom_xdna_array_route_multicast(&routing, 0, &tree, {0, 1}, 0,
                                               {0, 2}, 2, &multicast));
  EXPECT_EQ(routing.route_count, 0u);
  EXPECT_EQ(routing.prefixes.node_count, 0u);
  for (uint16_t i = 0; i < family->column_count * family->row_count; ++i) {
    EXPECT_EQ(routing.tile_route_counts[i], 0u);
  }
  loom_xdna_array_route_sharing_t sharing;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      loom_xdna_array_route_sharing_initialize(
          &routing, 1, 0, {0, 2}, LOOM_XDNA_ARRAY_ROUTE_CARRIER_GRANTED_PAYLOAD,
          &sharing));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_xdna_array_route_sharing_initialize(
          &routing, 0, 0, {4, 2}, LOOM_XDNA_ARRAY_ROUTE_CARRIER_GRANTED_PAYLOAD,
          &sharing));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_xdna_array_route_sharing_initialize(
          &routing, 0, 0, {0, 2},
          static_cast<loom_xdna_array_route_carrier_t>(7), &sharing));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_xdna_array_route_builder_initialize(NULL, 0, &arena, &routing));
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&blocks);
}

}  // namespace
