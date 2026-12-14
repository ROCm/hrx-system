// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/graph.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>

#include "common/context.h"
#include "common/device.h"
#include "common/hrx_bridge.h"
#include "common/module.h"
#include "common/stream.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "libhrx/src/libhrx/device.h"

namespace {

using ::iree::Status;
using ::iree::StatusCode;
using ::iree::testing::status::StatusIs;

// Owns a dependency-free graph node using the same variable-sized allocation
// shape as production graph construction.
class GraphNodeStorage {
 public:
  GraphNodeStorage() {
    const size_t node_size =
        sizeof(*node_) + sizeof(iree_hal_streaming_graph_kernel_node_attrs_t);
    IREE_CHECK_OK(iree_allocator_malloc(iree_allocator_system(), node_size,
                                        (void**)&node_));
    memset(node_, 0, node_size);
    node_->type = IREE_HAL_STREAMING_GRAPH_NODE_TYPE_KERNEL;
    node_->dependency_offset = node_size;
  }

  ~GraphNodeStorage() {
    iree_hal_streaming_graph_release_kernel_params(
        node_->graph, iree_hal_streaming_graph_node_kernel(node_));
    iree_allocator_free(iree_allocator_system(), node_);
  }

  GraphNodeStorage(const GraphNodeStorage&) = delete;
  GraphNodeStorage& operator=(const GraphNodeStorage&) = delete;

  iree_hal_streaming_graph_node_t* get() const { return node_; }

 private:
  // Allocated graph node header with no trailing dependency pointers.
  iree_hal_streaming_graph_node_t* node_ = nullptr;
};

template <size_t NodeCount>
class GraphNodeBlockStorage {
 public:
  explicit GraphNodeBlockStorage(
      const std::array<GraphNodeStorage, NodeCount>& nodes) {
    const size_t allocation_size =
        sizeof(*block_) + NodeCount * sizeof(block_->nodes[0]);
    IREE_CHECK_OK(iree_allocator_malloc(iree_allocator_system(),
                                        allocation_size, (void**)&block_));
    memset(block_, 0, allocation_size);
    block_->capacity = NodeCount;
    block_->count = NodeCount;
    for (size_t i = 0; i < NodeCount; ++i) {
      block_->nodes[i] = nodes[i].get();
    }
  }

  ~GraphNodeBlockStorage() {
    iree_allocator_free(iree_allocator_system(), block_);
  }

  GraphNodeBlockStorage(const GraphNodeBlockStorage&) = delete;
  GraphNodeBlockStorage& operator=(const GraphNodeBlockStorage&) = delete;

  iree_hal_streaming_node_block_t* get() const { return block_; }

 private:
  // Variable-sized node block populated with the owned test nodes.
  iree_hal_streaming_node_block_t* block_ = nullptr;
};

TEST(GraphTest, AddedDependenciesConstrainDetectedWorkstreams) {
  constexpr size_t kNodeCount = 64;
  std::array<GraphNodeStorage, kNodeCount> node_storage;
  GraphNodeBlockStorage<kNodeCount> node_block(node_storage);
  for (uint32_t i = 0; i < kNodeCount; ++i) {
    iree_hal_streaming_graph_node_t* node = node_storage[i].get();
    node->node_index = i;
    node->type = IREE_HAL_STREAMING_GRAPH_NODE_TYPE_KERNEL;
  }

  std::array<iree_hal_streaming_graph_dependency_t, kNodeCount - 1> edges = {};
  for (size_t i = 0; i < edges.size(); ++i) {
    edges[i].from = node_storage[i].get();
    node_storage[i + 1].get()->additional_dependencies = &edges[i];
  }

  iree_arena_block_pool_t block_pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &block_pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool, &arena);
  hrx_graph_schedule_t schedule = {};
  IREE_ASSERT_OK(iree_hal_streaming_graph_schedule_nodes(
      node_block.get(), kNodeCount, /*disabled_nodes=*/nullptr,
      /*disabled_node_count=*/0, nullptr, &arena, &schedule));

  ASSERT_EQ(schedule.partition_count, 1u);
  ASSERT_EQ(schedule.block_count, 1u);
  EXPECT_EQ(
      schedule.flags[schedule.order[0]] & HRX_GRAPH_ANALYSIS_NODE_KIND_MASK,
      HRX_GRAPH_ANALYSIS_NODE_RECORDABLE);
  EXPECT_EQ(schedule.partitions[0].stream_count, 1u);
  for (uint32_t i = 0; i < kNodeCount; ++i) {
    EXPECT_EQ(schedule.order[i], i);
    EXPECT_EQ(schedule.flags[schedule.order[i]] >>
                  HRX_GRAPH_ANALYSIS_NODE_STREAM_SHIFT,
              0u);
  }

  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&block_pool);
}

TEST(GraphTest, ReorderedAddedDependencyUsesFinalWorkstreamIndex) {
  constexpr size_t kNodeCount = 64;
  std::array<GraphNodeStorage, kNodeCount> node_storage;
  GraphNodeBlockStorage<kNodeCount> node_block(node_storage);
  for (uint32_t i = 0; i < kNodeCount; ++i) {
    iree_hal_streaming_graph_node_t* node = node_storage[i].get();
    node->node_index = i;
    node->type = IREE_HAL_STREAMING_GRAPH_NODE_TYPE_KERNEL;
  }

  iree_hal_streaming_graph_edge_t edge = {
      .next = nullptr,
      .from = node_storage[17].get(),
      .to = node_storage[0].get(),
  };

  iree_arena_block_pool_t block_pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &block_pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool, &arena);
  hrx_graph_schedule_t schedule = {};
  IREE_ASSERT_OK(iree_hal_streaming_graph_schedule_nodes(
      node_block.get(), kNodeCount, /*disabled_nodes=*/nullptr,
      /*disabled_node_count=*/0, &edge, &arena, &schedule));

  std::array<uint32_t, kNodeCount> ranks;
  for (uint32_t i = 0; i < kNodeCount; ++i) {
    ranks[schedule.order[i]] = i;
  }
  ASSERT_LT(ranks[17], ranks[0]);
  EXPECT_EQ(schedule.sources[17], node_storage[17].get()->data);
  EXPECT_EQ(schedule.sources[0], node_storage[0].get()->data);
  EXPECT_EQ(schedule.flags[17] >> HRX_GRAPH_ANALYSIS_NODE_STREAM_SHIFT,
            schedule.flags[0] >> HRX_GRAPH_ANALYSIS_NODE_STREAM_SHIFT);

  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&block_pool);
}

TEST(GraphTest, KernelParameterUpdateIsFailureAtomic) {
  constexpr size_t kArgumentCount = 3;
  std::array<hrx_executable_parameter_t, kArgumentCount> parameters = {};
  for (uint16_t i = 0; i < kArgumentCount; ++i) {
    parameters[i] = {
        .size = sizeof(uint32_t),
        .dense_offset = static_cast<uint16_t>(i * sizeof(uint32_t)),
        .native_offset = static_cast<uint16_t>(i * sizeof(uint32_t)),
        .type = HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT,
        .flags = HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET,
    };
  }
  const hrx_executable_export_info_t export_info = {
      .parameters = parameters.data(),
      .parameter_layout_flags =
          HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE,
      .constant_byte_length = kArgumentCount * sizeof(uint32_t),
      .parameter_count = kArgumentCount,
  };

  iree_hal_streaming_symbol_t symbol = {
      .type = IREE_HAL_STREAMING_SYMBOL_TYPE_FUNCTION,
      .export_info = &export_info,
      .native_argument_byte_length = kArgumentCount * sizeof(uint32_t),
  };

  for (size_t missing_ordinal = 0; missing_ordinal < kArgumentCount;
       ++missing_ordinal) {
    iree_hal_streaming_graph_t graph = {
        .host_allocator = iree_allocator_system(),
    };

    std::array<uint8_t, kArgumentCount * sizeof(uint32_t)> constants = {};
    memset(constants.data(), 0xA5, constants.size());
    const std::array<uint8_t, kArgumentCount * sizeof(uint32_t)>
        original_constants = constants;
    constexpr uint32_t previous_ordinal = 17;
    GraphNodeStorage node_storage;
    iree_hal_streaming_graph_node_t& node = *node_storage.get();
    node.graph = &graph;
    node.type = IREE_HAL_STREAMING_GRAPH_NODE_TYPE_KERNEL;
    iree_hal_streaming_graph_node_kernel(&node)
        ->command.dispatch.export_ordinal = previous_ordinal;
    iree_hal_streaming_graph_node_kernel(&node)
        ->command.dispatch.workgroup_count[0] = 7;
    iree_hal_streaming_graph_node_kernel(&node)
        ->command.dispatch.workgroup_count[1] = 5;
    iree_hal_streaming_graph_node_kernel(&node)
        ->command.dispatch.workgroup_count[2] = 3;
    iree_hal_streaming_graph_node_kernel(&node)
        ->command.dispatch.workgroup_size[0] = 11;
    iree_hal_streaming_graph_node_kernel(&node)
        ->command.dispatch.workgroup_size[1] = 13;
    iree_hal_streaming_graph_node_kernel(&node)
        ->command.dispatch.workgroup_size[2] = 17;
    iree_hal_streaming_graph_node_kernel(&node)
        ->command.dynamic_workgroup_local_memory = 19;
    iree_hal_streaming_graph_node_kernel(&node)->command.dispatch.constants =
        iree_make_const_byte_span(constants.data(), constants.size());
    std::array<iree_hal_buffer_ref_t, 1> binding_storage = {
        iree_hal_make_indirect_buffer_ref(/*buffer_slot=*/23, /*offset=*/29,
                                          /*length=*/31),
    };
    iree_hal_streaming_graph_node_kernel(&node)->command.dispatch.bindings = {
        .count = binding_storage.size(),
        .values = binding_storage.data(),
    };

    std::array<uint32_t, kArgumentCount> values = {1, 2, 3};
    std::array<void*, kArgumentCount> arguments = {
        &values[0],
        &values[1],
        &values[2],
    };
    arguments[missing_ordinal] = nullptr;
    const iree_hal_streaming_dispatch_params_t params = {
        .grid_dim = {23, 29, 31},
        .block_dim = {37, 41, 43},
        .shared_memory_bytes = 47,
        .buffer = arguments.data(),
        .buffer_size = 0,
        .flags = IREE_HAL_STREAMING_DISPATCH_FLAG_ARGS_ARRAY,
    };

    EXPECT_THAT(Status(iree_hal_streaming_graph_set_kernel_node_params(
                    &node, &symbol, &params, nullptr)),
                StatusIs(StatusCode::kInvalidArgument));
    EXPECT_EQ(original_constants, constants);
    EXPECT_EQ(previous_ordinal, iree_hal_streaming_graph_node_kernel(&node)
                                    ->command.dispatch.export_ordinal);
    EXPECT_EQ(7u, iree_hal_streaming_graph_node_kernel(&node)
                      ->command.dispatch.workgroup_count[0]);
    EXPECT_EQ(5u, iree_hal_streaming_graph_node_kernel(&node)
                      ->command.dispatch.workgroup_count[1]);
    EXPECT_EQ(3u, iree_hal_streaming_graph_node_kernel(&node)
                      ->command.dispatch.workgroup_count[2]);
    EXPECT_EQ(11u, iree_hal_streaming_graph_node_kernel(&node)
                       ->command.dispatch.workgroup_size[0]);
    EXPECT_EQ(13u, iree_hal_streaming_graph_node_kernel(&node)
                       ->command.dispatch.workgroup_size[1]);
    EXPECT_EQ(17u, iree_hal_streaming_graph_node_kernel(&node)
                       ->command.dispatch.workgroup_size[2]);
    EXPECT_EQ(19u, iree_hal_streaming_graph_node_kernel(&node)
                       ->command.dynamic_workgroup_local_memory);
    EXPECT_EQ(constants.size(), iree_hal_streaming_graph_node_kernel(&node)
                                    ->command.dispatch.constants.data_length);
    EXPECT_EQ(binding_storage.size(),
              iree_hal_streaming_graph_node_kernel(&node)
                  ->command.dispatch.bindings.count);
    EXPECT_EQ(binding_storage.data(),
              iree_hal_streaming_graph_node_kernel(&node)
                  ->command.dispatch.bindings.values);
    EXPECT_EQ(23u, binding_storage[0].buffer_slot);
    EXPECT_EQ(29u, binding_storage[0].offset);
    EXPECT_EQ(31u, binding_storage[0].length);
  }
}

TEST(GraphTest, KernelParameterUpdateRejectsShortPrepackedSpan) {
  iree_hal_streaming_graph_t graph = {
      .host_allocator = iree_allocator_system(),
  };

  std::array<uint8_t, 16> constants = {};
  constants.fill(0x5A);
  const std::array<uint8_t, 16> original_constants = constants;
  GraphNodeStorage node_storage;
  iree_hal_streaming_graph_node_t& node = *node_storage.get();
  node.graph = &graph;
  node.type = IREE_HAL_STREAMING_GRAPH_NODE_TYPE_KERNEL;
  constexpr uint32_t previous_ordinal = 17;
  iree_hal_streaming_graph_node_kernel(&node)->command.dispatch.export_ordinal =
      previous_ordinal;
  iree_hal_streaming_graph_node_kernel(&node)
      ->command.dispatch.workgroup_count[0] = 7;
  iree_hal_streaming_graph_node_kernel(&node)
      ->command.dispatch.workgroup_size[0] = 11;
  iree_hal_streaming_graph_node_kernel(&node)
      ->command.dynamic_workgroup_local_memory = 19;
  iree_hal_streaming_graph_node_kernel(&node)->command.dispatch.constants =
      iree_make_const_byte_span(constants.data(), constants.size());
  std::array<iree_hal_buffer_ref_t, 1> binding_storage = {};
  iree_hal_streaming_graph_node_kernel(&node)->command.dispatch.bindings = {
      .count = binding_storage.size(),
      .values = binding_storage.data(),
  };

  const hrx_executable_parameter_t parameter = {
      .size = sizeof(uint32_t),
      .native_offset = 12,
      .type = HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT,
      .flags = HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET,
  };
  const hrx_executable_export_info_t export_info = {
      .parameters = &parameter,
      .parameter_layout_flags =
          HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE,
      .constant_byte_length = sizeof(uint32_t),
      .parameter_count = 1,
  };
  iree_hal_streaming_symbol_t symbol = {
      .type = IREE_HAL_STREAMING_SYMBOL_TYPE_FUNCTION,
      .export_info = &export_info,
      .native_argument_byte_length = constants.size(),
  };

  const iree_hal_streaming_dispatch_params_t params = {
      .grid_dim = {},
      .block_dim = {},
      .shared_memory_bytes = 0,
      .buffer = reinterpret_cast<void*>(uintptr_t{1}),
      .buffer_size = 0,
      .flags = IREE_HAL_STREAMING_DISPATCH_FLAG_PRE_PACKED,
  };
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_streaming_graph_set_kernel_node_params(
                            &node, &symbol, &params, nullptr));
  EXPECT_EQ(original_constants, constants);
  EXPECT_EQ(previous_ordinal, iree_hal_streaming_graph_node_kernel(&node)
                                  ->command.dispatch.export_ordinal);
  EXPECT_EQ(7u, iree_hal_streaming_graph_node_kernel(&node)
                    ->command.dispatch.workgroup_count[0]);
  EXPECT_EQ(11u, iree_hal_streaming_graph_node_kernel(&node)
                     ->command.dispatch.workgroup_size[0]);
  EXPECT_EQ(19u, iree_hal_streaming_graph_node_kernel(&node)
                     ->command.dynamic_workgroup_local_memory);
  EXPECT_EQ(constants.size(), iree_hal_streaming_graph_node_kernel(&node)
                                  ->command.dispatch.constants.data_length);
  EXPECT_EQ(binding_storage.size(), iree_hal_streaming_graph_node_kernel(&node)
                                        ->command.dispatch.bindings.count);
  EXPECT_EQ(binding_storage.data(), iree_hal_streaming_graph_node_kernel(&node)
                                        ->command.dispatch.bindings.values);
}

TEST(GraphTest, KernelParameterUpdateCapturesPrepackedArgumentSpans) {
  iree_hal_streaming_graph_t graph = {
      .host_allocator = iree_allocator_system(),
  };

  GraphNodeStorage node_storage;
  iree_hal_streaming_graph_node_t& node = *node_storage.get();
  node.graph = &graph;
  const auto& capture =
      iree_hal_streaming_graph_node_kernel(&node)->command.dispatch;

  const hrx_executable_parameter_t parameter = {
      .size = sizeof(uint32_t),
      .native_offset = 12,
      .type = HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT,
      .flags = HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET,
  };
  const hrx_executable_export_info_t export_info = {
      .parameters = &parameter,
      .parameter_layout_flags =
          HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE,
      .constant_byte_length = sizeof(uint32_t),
      .parameter_count = 1,
  };
  iree_hal_streaming_symbol_t symbol = {
      .type = IREE_HAL_STREAMING_SYMBOL_TYPE_FUNCTION,
      .export_info = &export_info,
      .native_argument_byte_length = 16,
  };

  std::array<uint8_t, 16> exact_arguments = {};
  for (uint8_t i = 0; i < exact_arguments.size(); ++i) {
    exact_arguments[i] = i;
  }
  const iree_hal_streaming_dispatch_params_t exact_params = {
      .grid_dim = {},
      .block_dim = {},
      .shared_memory_bytes = 0,
      .buffer = exact_arguments.data(),
      .buffer_size = exact_arguments.size(),
      .flags = IREE_HAL_STREAMING_DISPATCH_FLAG_PRE_PACKED,
      .workitem_count = {},
      .binding_function = reinterpret_cast<void*>(uintptr_t{0x1234}),
  };
  IREE_ASSERT_OK(iree_hal_streaming_graph_set_kernel_node_params(
      &node, &symbol, &exact_params, nullptr));
  ASSERT_EQ(exact_arguments.size(), capture.constants.data_length);
  EXPECT_EQ(exact_params.binding_function,
            iree_hal_streaming_graph_node_kernel(&node)->hip_function);
  EXPECT_EQ(0, memcmp(exact_arguments.data(), capture.constants.data,
                      exact_arguments.size()));
  exact_arguments.fill(0xFF);
  EXPECT_NE(0, memcmp(exact_arguments.data(), capture.constants.data,
                      exact_arguments.size()));

  std::array<uint8_t, 24> padded_arguments = {};
  for (uint8_t i = 0; i < padded_arguments.size(); ++i) {
    padded_arguments[i] = static_cast<uint8_t>(0x80u + i);
  }
  const iree_hal_streaming_dispatch_params_t padded_params = {
      .grid_dim = {},
      .block_dim = {},
      .shared_memory_bytes = 0,
      .buffer = padded_arguments.data(),
      .buffer_size = padded_arguments.size(),
      .flags = IREE_HAL_STREAMING_DISPATCH_FLAG_PRE_PACKED,
  };
  IREE_ASSERT_OK(iree_hal_streaming_graph_set_kernel_node_params(
      &node, &symbol, &padded_params, nullptr));
  ASSERT_EQ(padded_arguments.size(), capture.constants.data_length);
  EXPECT_EQ(0, memcmp(padded_arguments.data(), capture.constants.data,
                      padded_arguments.size()));
  padded_arguments.fill(0xFF);
  EXPECT_NE(0, memcmp(padded_arguments.data(), capture.constants.data,
                      padded_arguments.size()));

  const hrx_executable_export_info_t empty_export_info = {
      .parameter_layout_flags =
          HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE,
  };
  iree_hal_streaming_symbol_t empty_symbol = {
      .type = IREE_HAL_STREAMING_SYMBOL_TYPE_FUNCTION,
      .export_info = &empty_export_info,
  };
  const iree_hal_streaming_dispatch_params_t empty_params = {
      .grid_dim = {},
      .block_dim = {},
      .shared_memory_bytes = 0,
      .buffer = nullptr,
      .buffer_size = 0,
      .flags = IREE_HAL_STREAMING_DISPATCH_FLAG_PRE_PACKED,
  };
  IREE_ASSERT_OK(iree_hal_streaming_graph_set_kernel_node_params(
      &node, &empty_symbol, &empty_params, nullptr));
  ASSERT_EQ(0u, capture.constants.data_length);
}

TEST(GraphTest, ArgsArrayPackingProducesCompleteNativeAbiImage) {
  iree_hal_streaming_graph_t graph = {
      .host_allocator = iree_allocator_system(),
  };

  constexpr iree_host_size_t kNativeArgumentSize = 48;
  GraphNodeStorage node_storage;
  iree_hal_streaming_graph_node_t& node = *node_storage.get();
  node.graph = &graph;
  const auto& capture =
      iree_hal_streaming_graph_node_kernel(&node)->command.dispatch;

  const std::array<hrx_executable_parameter_t, 4> parameters = {{
      {
          .size = sizeof(uint32_t),
          .dense_offset = 0,
          .native_offset = 4,
          .type = HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT,
          .flags = HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET,
      },
      {
          .size = sizeof(iree_hal_streaming_deviceptr_t),
          .dense_offset = 1,
          .native_offset = 16,
          .type = HRX_EXECUTABLE_PARAMETER_TYPE_BINDING,
          .flags = HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET,
      },
      {
          .size = sizeof(uint16_t),
          .dense_offset = 4,
          .native_offset = 28,
          .type = HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT,
          .flags = HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET,
      },
      {
          .size = sizeof(iree_hal_streaming_deviceptr_t),
          .dense_offset = 0,
          .native_offset = 40,
          .type = HRX_EXECUTABLE_PARAMETER_TYPE_BINDING,
          .flags = HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET,
      },
  }};
  const hrx_executable_export_info_t export_info = {
      .parameters = parameters.data(),
      .parameter_layout_flags =
          HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE,
      .constant_byte_length = 6,
      .binding_count = 2,
      .parameter_count = parameters.size(),
  };
  iree_hal_streaming_symbol_t symbol = {
      .type = IREE_HAL_STREAMING_SYMBOL_TYPE_FUNCTION,
      .export_info = &export_info,
      .native_argument_byte_length = kNativeArgumentSize,
  };

  uint32_t scalar0 = 0x11223344u;
  void* pointer1 = reinterpret_cast<void*>(uintptr_t{0x0102030405060708ull});
  uint16_t scalar2 = 0x5566u;
  void* pointer3 = reinterpret_cast<void*>(uintptr_t{0x1112131415161718ull});
  std::array<void*, 4> arguments = {
      &scalar0,
      &pointer1,
      &scalar2,
      &pointer3,
  };
  const iree_hal_streaming_dispatch_params_t params = {
      .grid_dim = {1, 1, 1},
      .block_dim = {1, 1, 1},
      .shared_memory_bytes = 0,
      .buffer = arguments.data(),
      .buffer_size = 0,
      .flags = IREE_HAL_STREAMING_DISPATCH_FLAG_ARGS_ARRAY,
  };

  IREE_ASSERT_OK(iree_hal_streaming_graph_set_kernel_node_params(
      &node, &symbol, &params, nullptr));
  std::array<uint8_t, kNativeArgumentSize> expected = {};
  memcpy(expected.data() + 4, &scalar0, sizeof(scalar0));
  const iree_hal_streaming_deviceptr_t device_pointer1 =
      static_cast<iree_hal_streaming_deviceptr_t>(
          reinterpret_cast<uintptr_t>(pointer1));
  memcpy(expected.data() + 16, &device_pointer1, sizeof(device_pointer1));
  memcpy(expected.data() + 28, &scalar2, sizeof(scalar2));
  const iree_hal_streaming_deviceptr_t device_pointer3 =
      static_cast<iree_hal_streaming_deviceptr_t>(
          reinterpret_cast<uintptr_t>(pointer3));
  memcpy(expected.data() + 40, &device_pointer3, sizeof(device_pointer3));

  ASSERT_EQ(expected.size(), capture.constants.data_length);
  EXPECT_EQ(0,
            memcmp(expected.data(), capture.constants.data, expected.size()));
  EXPECT_EQ(0u, capture.bindings.count);

  // Switching to a supplied image must also keep all pointer slots intact.
  std::array<uint8_t, kNativeArgumentSize> replacement;
  replacement.fill(0x5A);
  const iree_hal_streaming_dispatch_params_t replacement_params = {
      .grid_dim = {1, 1, 1},
      .block_dim = {1, 1, 1},
      .shared_memory_bytes = 0,
      .buffer = replacement.data(),
      .buffer_size = replacement.size(),
      .flags = IREE_HAL_STREAMING_DISPATCH_FLAG_PRE_PACKED,
  };
  IREE_ASSERT_OK(iree_hal_streaming_graph_set_kernel_node_params(
      &node, &symbol, &replacement_params, nullptr));
  ASSERT_EQ(replacement.size(), capture.constants.data_length);
  EXPECT_EQ(0, memcmp(replacement.data(), capture.constants.data,
                      replacement.size()));
  EXPECT_EQ(0u, capture.bindings.count);
}

TEST(GraphTest, ArgsArrayPackingRejectsMissingSourceWithoutMutation) {
  iree_hal_streaming_graph_t graph = {
      .host_allocator = iree_allocator_system(),
  };

  std::array<uint8_t, 16> constants;
  constants.fill(0xA5);
  const std::array<uint8_t, 16> original_constants = constants;
  std::array<iree_hal_buffer_ref_t, 1> binding_storage = {
      iree_hal_make_indirect_buffer_ref(/*buffer_slot=*/23, /*offset=*/29,
                                        /*length=*/31),
  };
  GraphNodeStorage node_storage;
  iree_hal_streaming_graph_node_t& node = *node_storage.get();
  node.graph = &graph;
  node.type = IREE_HAL_STREAMING_GRAPH_NODE_TYPE_KERNEL;
  constexpr uint32_t previous_ordinal = 17;
  iree_hal_streaming_graph_node_kernel(&node)->command.dispatch.export_ordinal =
      previous_ordinal;
  iree_hal_streaming_graph_node_kernel(&node)->command.dispatch.constants =
      iree_make_const_byte_span(constants.data(), constants.size());
  iree_hal_streaming_graph_node_kernel(&node)->command.dispatch.bindings = {
      .count = binding_storage.size(),
      .values = binding_storage.data(),
  };

  const std::array<hrx_executable_parameter_t, 2> parameters = {{
      {
          .size = sizeof(uint32_t),
          .dense_offset = 0,
          .native_offset = 0,
          .type = HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT,
          .flags = HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET,
      },
      {
          .size = sizeof(iree_hal_streaming_deviceptr_t),
          .dense_offset = 0,
          .native_offset = 8,
          .type = HRX_EXECUTABLE_PARAMETER_TYPE_BINDING,
          .flags = HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET,
      },
  }};
  const hrx_executable_export_info_t export_info = {
      .parameters = parameters.data(),
      .parameter_layout_flags =
          HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE,
      .constant_byte_length = 4,
      .binding_count = 1,
      .parameter_count = parameters.size(),
  };
  iree_hal_streaming_symbol_t symbol = {
      .type = IREE_HAL_STREAMING_SYMBOL_TYPE_FUNCTION,
      .export_info = &export_info,
      .native_argument_byte_length = constants.size(),
  };

  uint32_t value = 7;
  std::array<void*, 2> arguments = {&value, nullptr};
  const iree_hal_streaming_dispatch_params_t params = {
      .grid_dim = {},
      .block_dim = {},
      .shared_memory_bytes = 0,
      .buffer = arguments.data(),
      .buffer_size = 0,
      .flags = IREE_HAL_STREAMING_DISPATCH_FLAG_ARGS_ARRAY,
  };

  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_streaming_graph_set_kernel_node_params(
                            &node, &symbol, &params, nullptr));
  EXPECT_EQ(original_constants, constants);
  EXPECT_EQ(previous_ordinal, iree_hal_streaming_graph_node_kernel(&node)
                                  ->command.dispatch.export_ordinal);
  EXPECT_EQ(1u, iree_hal_streaming_graph_node_kernel(&node)
                    ->command.dispatch.bindings.count);
  EXPECT_EQ(23u, binding_storage[0].buffer_slot);
  EXPECT_EQ(29u, binding_storage[0].offset);
  EXPECT_EQ(31u, binding_storage[0].length);
}

struct ProbedHostAllocator {
  iree_allocator_t delegate = iree_allocator_system();
  bool fail_allocations = false;
  int allocation_attempt_count = 0;
  int successful_allocation_count = 0;
  int free_count = 0;

  static iree_status_t Control(void* self, iree_allocator_command_t command,
                               const void* params, void** inout_ptr) {
    auto* allocator = static_cast<ProbedHostAllocator*>(self);
    if (command == IREE_ALLOCATOR_COMMAND_MALLOC ||
        command == IREE_ALLOCATOR_COMMAND_CALLOC ||
        command == IREE_ALLOCATOR_COMMAND_REALLOC) {
      ++allocator->allocation_attempt_count;
      if (allocator->fail_allocations) {
        return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "injected allocation failure");
      }
      ++allocator->successful_allocation_count;
    } else if (command == IREE_ALLOCATOR_COMMAND_FREE) {
      ++allocator->free_count;
    }
    return allocator->delegate.ctl(allocator->delegate.self, command, params,
                                   inout_ptr);
  }

  iree_allocator_t AsAllocator() {
    return iree_allocator_t{this, &ProbedHostAllocator::Control};
  }

  void ResetCounts() {
    allocation_attempt_count = 0;
    successful_allocation_count = 0;
    free_count = 0;
  }
};

struct FailOnAttemptAllocator {
  ~FailOnAttemptAllocator() {
    for (size_t i = 0; i < allocation_count; ++i) {
      iree_allocator_free(delegate, allocations[i]);
    }
  }

  static iree_status_t Control(void* self, iree_allocator_command_t command,
                               const void* params, void** inout_ptr) {
    auto* allocator = static_cast<FailOnAttemptAllocator*>(self);
    if (command != IREE_ALLOCATOR_COMMAND_MALLOC &&
        command != IREE_ALLOCATOR_COMMAND_CALLOC) {
      return allocator->delegate.ctl(allocator->delegate.self, command, params,
                                     inout_ptr);
    }

    ++allocator->allocation_attempt_count;
    if (allocator->allocation_attempt_count ==
        allocator->fail_on_allocation_attempt) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "injected allocation failure");
    }
    IREE_RETURN_IF_ERROR(allocator->delegate.ctl(allocator->delegate.self,
                                                 command, params, inout_ptr));
    if (allocator->allocation_count >= allocator->allocations.size()) {
      iree_allocator_free(allocator->delegate, *inout_ptr);
      *inout_ptr = nullptr;
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "test allocation tracking capacity exceeded");
    }
    allocator->allocations[allocator->allocation_count++] = *inout_ptr;
    return iree_ok_status();
  }

  iree_allocator_t AsAllocator() {
    return iree_allocator_t{this, &FailOnAttemptAllocator::Control};
  }

  iree_allocator_t delegate = iree_allocator_system();
  int fail_on_allocation_attempt = 0;
  int allocation_attempt_count = 0;
  std::array<void*, 8> allocations = {};
  size_t allocation_count = 0;
};

TEST(GraphTest, NodePublicationIsFailureAtomic) {
  // Reject each allocation in turn until construction succeeds. Every rejected
  // publication leaves both the topology and logical identities unchanged.
  for (int fail_on_attempt = 1;; ++fail_on_attempt) {
    SCOPED_TRACE(fail_on_attempt);
    FailOnAttemptAllocator allocator;
    allocator.fail_on_allocation_attempt = fail_on_attempt;
    iree_hal_streaming_graph_t graph = {
        .arena_allocator = allocator.AsAllocator(),
    };
    iree_hal_streaming_graph_node_t* node = nullptr;
    iree_status_t status =
        iree_hal_streaming_graph_add_empty_node(&graph, nullptr, 0, &node);
    if (iree_status_is_ok(status)) {
      EXPECT_GT(fail_on_attempt, 1);
      break;
    }
    IREE_ASSERT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
    EXPECT_EQ(nullptr, node);
    EXPECT_EQ(0u, graph.node_count);
    EXPECT_EQ(0u, graph.next_clone_source_node_index);
    EXPECT_EQ(nullptr, graph.node_blocks);
    EXPECT_EQ(nullptr, graph.current_node_block);

    allocator.fail_on_allocation_attempt = 0;
    IREE_ASSERT_OK(
        iree_hal_streaming_graph_add_empty_node(&graph, nullptr, 0, &node));
    ASSERT_NE(nullptr, node);
    EXPECT_EQ(&graph, node->graph);
    EXPECT_EQ(0u, node->node_index);
    EXPECT_EQ(0u, node->clone_source_node_index);
    EXPECT_EQ(1u, graph.node_count);
  }
}

TEST(GraphTest, DependencyBatchPublicationIsFailureAtomic) {
  ProbedHostAllocator allocator;
  iree_arena_block_pool_t block_pool;
  iree_arena_block_pool_initialize(4096, allocator.AsAllocator(), &block_pool);
  std::array<GraphNodeStorage, 4> nodes;
  GraphNodeBlockStorage<4> block(nodes);
  iree_hal_streaming_graph_t graph = {
      .node_blocks = block.get(),
      .node_count = nodes.size(),
  };
  iree_arena_initialize(&block_pool, &graph.arena);
  graph.arena_allocator = iree_arena_allocator(&graph.arena);
  for (uint32_t i = 0; i < nodes.size(); ++i) {
    nodes[i].get()->graph = &graph;
    nodes[i].get()->node_index = i;
  }
  iree_hal_streaming_graph_node_t* from[] = {nodes[0].get(), nodes[2].get()};
  iree_hal_streaming_graph_node_t* to[] = {nodes[1].get(), nodes[3].get()};
  allocator.fail_allocations = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_hal_streaming_graph_add_dependencies(
                            &graph, from, to, std::size(from)));
  for (auto* node : to) {
    EXPECT_EQ(nullptr, node->additional_dependencies);
  }
  EXPECT_EQ(0u, graph.additional_edge_count);
  EXPECT_EQ(0u, graph.arena.used_allocation_size);
  allocator.fail_allocations = false;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_dependencies(&graph, from, to,
                                                           std::size(from)));
  ASSERT_EQ(2u, graph.additional_edge_count);
  for (size_t i = 0; i < std::size(from); ++i) {
    ASSERT_NE(nullptr, to[i]->additional_dependencies);
    EXPECT_EQ(from[i], to[i]->additional_dependencies->from);
    EXPECT_EQ(nullptr, to[i]->additional_dependencies->next);
  }
  iree_arena_deinitialize(&graph.arena);
  iree_arena_block_pool_deinitialize(&block_pool);
  EXPECT_EQ(allocator.successful_allocation_count, allocator.free_count);
}

struct BlockingHostAllocator {
  iree_allocator_t delegate = iree_allocator_system();
  std::atomic<bool> block_next_allocation = false;
  std::atomic<bool> allocation_entered = false;
  std::atomic<bool> release_allocation = false;

  static iree_status_t Control(void* self, iree_allocator_command_t command,
                               const void* params, void** inout_ptr) {
    auto* allocator = static_cast<BlockingHostAllocator*>(self);
    const bool is_allocation = command == IREE_ALLOCATOR_COMMAND_MALLOC ||
                               command == IREE_ALLOCATOR_COMMAND_CALLOC ||
                               command == IREE_ALLOCATOR_COMMAND_REALLOC;
    if (is_allocation && allocator->block_next_allocation.exchange(
                             false, std::memory_order_acq_rel)) {
      allocator->allocation_entered.store(true, std::memory_order_release);
      while (!allocator->release_allocation.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
    }
    return allocator->delegate.ctl(allocator->delegate.self, command, params,
                                   inout_ptr);
  }

  iree_allocator_t AsAllocator() {
    return iree_allocator_t{this, &BlockingHostAllocator::Control};
  }
};

struct CaptureRecordGate {
  // Set once the recorder is executing under the graph/session transaction.
  std::atomic<bool> entered = false;
  // Set by the test after a concurrent operation has attempted the transaction.
  std::atomic<bool> release = false;
};

iree_status_t RecordGatedCaptureNode(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, void* user_data,
    iree_hal_streaming_graph_node_t** out_terminal_node) {
  auto* gate = static_cast<CaptureRecordGate*>(user_data);
  gate->entered.store(true, std::memory_order_release);
  while (!gate->release.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  return iree_hal_streaming_graph_add_empty_node(
      graph, dependencies, dependency_count, out_terminal_node);
}

iree_status_t FailCaptureNodeRecording(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, void* user_data,
    iree_hal_streaming_graph_node_t** out_terminal_node) {
  (void)graph;
  (void)dependencies;
  (void)dependency_count;
  (void)user_data;
  (void)out_terminal_node;
  return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                          "injected capture construction failure");
}

iree_status_t RecordLinkedNodeThenFail(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, void* user_data,
    iree_hal_streaming_graph_node_t** out_terminal_node) {
  (void)user_data;
  iree_hal_streaming_graph_node_t* linked_node = nullptr;
  IREE_RETURN_IF_ERROR(iree_hal_streaming_graph_add_empty_node(
      graph, dependencies, dependency_count, &linked_node));
  *out_terminal_node = linked_node;
  return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                          "injected failure after graph mutation");
}

// Owns real task-device context, stream, and graph objects while exposing
// capture state transitions that production normally establishes through the
// public begin-capture entry point.
class CaptureTransactionTestState {
 public:
  explicit CaptureTransactionTestState(
      iree_allocator_t graph_allocator = iree_allocator_system()) {
    hrx_runtime_t runtime = nullptr;
    IREE_CHECK_OK(HRX_CALL(
        hrx_runtime_create(nullptr, hrx_host_allocator_system(), &runtime)));
    const hrx_device_create_params_t params = {.uri = "task://"};
    hrx_status_t group_status =
        hrx_device_group_create(runtime, 1, &params, &group_);
    hrx_runtime_release(runtime);
    IREE_CHECK_OK(HRX_CALL(group_status));
    hrx_device_t device = hrx_device_group_get_device(group_, 0);
    device_entry_.hrx_device = device;
    device_entry_.hal_device = hrx_device_hal(device);
    IREE_CHECK_OK(iree_hal_streaming_device_initialize_queue_pool(
        &device_entry_, iree_allocator_system()));
    iree_slim_mutex_initialize(&device_entry_.primary_context_mutex);
    iree_slim_mutex_initialize(&device_entry_.graph_memory_mutex);
    iree_arena_block_pool_initialize(/*block_size=*/64 * 1024,
                                     iree_allocator_system(),
                                     &device_entry_.block_pool);

    IREE_CHECK_OK(iree_hal_streaming_context_create(
        &device_entry_,
        {.scheduling_mode = IREE_HAL_STREAMING_SCHEDULING_MODE_AUTO},
        iree_allocator_system(), &context_));
    context_->next_capture_id = 2;
    IREE_CHECK_OK(iree_hal_streaming_stream_create(
        context_, /*queue_params=*/nullptr, IREE_HAL_STREAMING_STREAM_FLAG_NONE,
        /*priority=*/0, iree_allocator_system(), &origin_));
    IREE_CHECK_OK(iree_hal_streaming_stream_create(
        context_, /*queue_params=*/nullptr, IREE_HAL_STREAMING_STREAM_FLAG_NONE,
        /*priority=*/0, iree_allocator_system(), &participant_));
    IREE_CHECK_OK(iree_hal_streaming_stream_create(
        context_, /*queue_params=*/nullptr, IREE_HAL_STREAMING_STREAM_FLAG_NONE,
        /*priority=*/0, iree_allocator_system(), &waiter_));

    IREE_CHECK_OK(iree_hal_streaming_graph_create(
        context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, graph_allocator,
        &graph_));
    IREE_CHECK_OK(
        iree_hal_streaming_graph_add_empty_node(graph_, nullptr, 0, &node_));
    IREE_CHECK_OK(iree_hal_streaming_graph_create(
        context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, graph_allocator,
        &second_graph_));

    iree_slim_mutex_lock(&graph_->capture_mutex);
    graph_->capture_id = 1;
    graph_->capture_mode = IREE_HAL_STREAMING_CAPTURE_MODE_RELAXED;
    iree_atomic_store(&graph_->capture_state,
                      IREE_HAL_STREAMING_GRAPH_CAPTURE_STATE_ACTIVE,
                      iree_memory_order_release);
    iree_slim_mutex_lock(&origin_->mutex);
    origin_->capture_mode = IREE_HAL_STREAMING_CAPTURE_MODE_RELAXED;
    origin_->capture_graph = graph_;
    origin_->capture_graph_owned = false;
    origin_->capture_origin = true;
    origin_->capture_id = 1;
    iree_hal_streaming_stream_set_capture_status(
        origin_, IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE);
    iree_slim_mutex_unlock(&origin_->mutex);
    iree_slim_mutex_unlock(&graph_->capture_mutex);
  }

  ~CaptureTransactionTestState() {
    iree_hal_streaming_context_unregister_stream(context_, waiter_);
    iree_hal_streaming_context_unregister_stream(context_, participant_);
    iree_hal_streaming_context_unregister_stream(context_, origin_);
    iree_hal_streaming_stream_release(waiter_);
    iree_hal_streaming_stream_release(participant_);
    iree_hal_streaming_stream_release(origin_);
    iree_hal_streaming_graph_release(second_graph_);
    iree_hal_streaming_graph_release(graph_);
    iree_hal_streaming_context_release(context_);
    iree_hal_streaming_queue_pool_release(device_entry_.queue_pool);
    iree_arena_block_pool_deinitialize(&device_entry_.block_pool);
    iree_slim_mutex_deinitialize(&device_entry_.graph_memory_mutex);
    iree_slim_mutex_deinitialize(&device_entry_.primary_context_mutex);
    hrx_device_group_release(group_);
  }

  iree_status_t SetOriginFrontierToPrimaryNode() {
    iree_hal_streaming_graph_node_t* dependencies[] = {node_};
    return iree_hal_streaming_update_capture_dependencies(
        origin_, dependencies, std::size(dependencies),
        IREE_HAL_STREAMING_CAPTURE_DEPENDENCIES_SET);
  }

  iree_status_t JoinParticipantAtPrimaryNode() {
    iree_hal_streaming_graph_node_t* dependencies[] = {node_};
    return iree_hal_streaming_capture_join_graph(participant_, graph_,
                                                 /*capture_id=*/1, dependencies,
                                                 std::size(dependencies));
  }

  iree_status_t BeginSecondGraphCapture() {
    return iree_hal_streaming_begin_capture_to_graph(
        waiter_, second_graph_, nullptr, 0,
        IREE_HAL_STREAMING_CAPTURE_MODE_RELAXED);
  }

  iree_hal_streaming_context_t* context() { return context_; }
  iree_hal_streaming_stream_t* origin() { return origin_; }
  iree_hal_streaming_stream_t* participant() { return participant_; }
  iree_hal_streaming_stream_t* waiter() { return waiter_; }
  iree_hal_streaming_graph_t* graph() { return graph_; }
  iree_hal_streaming_graph_t* second_graph() { return second_graph_; }
  iree_hal_streaming_graph_node_t* node() { return node_; }

 private:
  hrx_device_group_t group_ = nullptr;
  iree_hal_streaming_device_t device_entry_ = {};
  iree_hal_streaming_context_t* context_ = nullptr;
  iree_hal_streaming_stream_t* origin_ = nullptr;
  iree_hal_streaming_stream_t* participant_ = nullptr;
  iree_hal_streaming_stream_t* waiter_ = nullptr;
  iree_hal_streaming_graph_t* graph_ = nullptr;
  iree_hal_streaming_graph_t* second_graph_ = nullptr;
  iree_hal_streaming_graph_node_t* node_ = nullptr;
};

TEST(GraphTest, KernelEditsOwnOnlyTheCurrentImage) {
  ProbedHostAllocator allocator;
  CaptureTransactionTestState state(allocator.AsAllocator());
  const hrx_executable_export_info_t empty_info = {};
  iree_hal_streaming_symbol_t empty = {
      .type = IREE_HAL_STREAMING_SYMBOL_TYPE_FUNCTION,
      .export_info = &empty_info,
  };
  const iree_hal_streaming_dispatch_params_t no_arguments = {};
  iree_hal_streaming_graph_node_t* node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_kernel_node(
      state.second_graph(), nullptr, 0, &empty, &no_arguments, &node));

  const hrx_executable_parameter_t parameters[] = {
      {
          .size = sizeof(uint32_t),
          .type = HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT,
      },
      {
          .size = sizeof(iree_hal_streaming_deviceptr_t),
          .type = HRX_EXECUTABLE_PARAMETER_TYPE_BINDING,
      },
  };
  const hrx_executable_export_info_t dense_info = {
      .parameters = parameters,
      .constant_byte_length = sizeof(uint32_t),
      .binding_count = 1,
      .parameter_count = 2,
  };
  iree_hal_streaming_symbol_t dense = {
      .type = IREE_HAL_STREAMING_SYMBOL_TYPE_FUNCTION,
      .export_info = &dense_info,
  };
  // One constant followed by a null pointer, with no source padding.
  uint32_t data[] = {31, 0, 0};
  const iree_hal_streaming_dispatch_params_t arguments = {
      .buffer = data,
      .buffer_size = sizeof(data),
  };
  allocator.ResetCounts();
  auto set = [&]() {
    return iree_hal_streaming_graph_set_kernel_node_params(node, &dense,
                                                           &arguments, nullptr);
  };
  for (int i = 0; i < 3; ++i) {
    IREE_ASSERT_OK(set());
    EXPECT_EQ(1, allocator.successful_allocation_count - allocator.free_count);
  }
  iree_hal_streaming_graph_node_t* child = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_child_graph_node(
      state.graph(), nullptr, 0, state.second_graph(), &child));
  auto* clone = iree_hal_streaming_graph_node_child_graph(child)->graph;
  auto check = [&](iree_hal_streaming_graph_node_t* kernel) {
    const auto& dispatch =
        iree_hal_streaming_graph_node_kernel(kernel)->command.dispatch;
    ASSERT_EQ(sizeof(uint32_t), dispatch.constants.data_length);
    EXPECT_EQ(31u, *reinterpret_cast<const uint32_t*>(dispatch.constants.data));
    ASSERT_EQ(1u, dispatch.bindings.count);
    EXPECT_EQ(nullptr, dispatch.bindings.values[0].buffer);
  };
  data[0] = 53;
  allocator.ResetCounts();
  allocator.fail_allocations = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, set());
  ASSERT_NO_FATAL_FAILURE(check(node));
  // Empty edits release storage and work even with an exhausted allocator.
  IREE_ASSERT_OK(iree_hal_streaming_graph_set_kernel_node_params(
      node, &empty, &no_arguments, nullptr));
  EXPECT_EQ(1, allocator.allocation_attempt_count);
  EXPECT_EQ(1, allocator.free_count);
  ASSERT_NO_FATAL_FAILURE(check(clone->node_blocks->nodes[0]));
}

TEST(GraphTest, NodeCreationRejectsDuplicateDependenciesWithoutMutation) {
  CaptureTransactionTestState state;
  iree_hal_streaming_graph_node_t* dependencies[] = {state.node(),
                                                     state.node()};
  const auto count = state.graph()->node_count;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_streaming_graph_add_empty_node(
          state.graph(), dependencies, std::size(dependencies), nullptr));
  EXPECT_EQ(count, state.graph()->node_count);
}

TEST(GraphTest, DependencyValidationRestoresPredecessorsBeforeRetry) {
  CaptureTransactionTestState state;
  std::array<iree_hal_streaming_graph_node_t*, 65> predecessors;
  for (auto& predecessor : predecessors) {
    IREE_ASSERT_OK(iree_hal_streaming_graph_add_empty_node(
        state.graph(), nullptr, 0, &predecessor));
    predecessor->flags = IREE_HAL_STREAMING_GRAPH_NODE_FLAG_DISABLED;
  }
  iree_hal_streaming_graph_node_t* foreign_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_empty_node(
      state.second_graph(), nullptr, 0, &foreign_node));
  iree_hal_streaming_graph_node_t* removed_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_empty_node(state.graph(), nullptr,
                                                         0, &removed_node));
  IREE_ASSERT_OK(iree_hal_streaming_graph_destroy_node(removed_node));

  auto dependencies = predecessors;
  const auto node_count = state.graph()->node_count;
  const auto used_size = state.graph()->arena.used_allocation_size;
  for (auto* invalid :
       {predecessors.front(), predecessors[32], predecessors[63], foreign_node,
        removed_node, static_cast<iree_hal_streaming_graph_node_t*>(nullptr)}) {
    dependencies.back() = invalid;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        iree_hal_streaming_graph_add_empty_node(
            state.graph(), dependencies.data(), dependencies.size(), nullptr));
    EXPECT_EQ(node_count, state.graph()->node_count);
    EXPECT_EQ(used_size, state.graph()->arena.used_allocation_size);
    for (auto* predecessor : predecessors) {
      EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_NODE_FLAG_DISABLED,
                predecessor->flags);
    }
    EXPECT_EQ(0, foreign_node->flags);
    EXPECT_EQ(nullptr, removed_node->graph);
  }

  // Reuse all the predecessors after every failed validation. Both successful
  // construction and repeated construction must leave their flags unchanged.
  for (size_t attempt = 0; attempt < 2; ++attempt) {
    iree_hal_streaming_graph_node_t* join = nullptr;
    IREE_ASSERT_OK(iree_hal_streaming_graph_add_empty_node(
        state.graph(), predecessors.data(), predecessors.size(), &join));
    ASSERT_EQ(predecessors.size(), join->dependency_count);
    for (size_t i = 0; i < predecessors.size(); ++i) {
      EXPECT_EQ(predecessors[i],
                iree_hal_streaming_graph_node_dependencies(join)[i]);
      EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_NODE_FLAG_DISABLED,
                predecessors[i]->flags);
    }
  }
}

TEST(GraphTest, DependencyBatchOrderPreservesDuplicateValidation) {
  // Each shape exercises both endpoint identities: a chain, fan-in, and
  // fan-out.
  const uint32_t sources[][3] = {{0, 1, 2}, {0, 1, 2}, {0, 0, 0}};
  const uint32_t targets[][3] = {{1, 2, 3}, {3, 3, 3}, {1, 2, 3}};
  for (size_t shape = 0; shape < std::size(sources); ++shape) {
    SCOPED_TRACE(shape);
    std::array<size_t, 3> order = {0, 1, 2};
    do {
      SCOPED_TRACE(::testing::PrintToString(order));
      CaptureTransactionTestState state;
      iree_hal_streaming_graph_node_t* nodes[4] = {state.node()};
      for (size_t i = 1; i < std::size(nodes); ++i) {
        IREE_ASSERT_OK(iree_hal_streaming_graph_add_empty_node(
            state.graph(), nullptr, 0, &nodes[i]));
      }
      iree_hal_streaming_graph_node_t* from[4];
      iree_hal_streaming_graph_node_t* to[4];
      // Insert a duplicate at every position after its first occurrence. A
      // rejected batch must not publish any of the otherwise valid edges.
      for (size_t first = 0; first < order.size(); ++first) {
        for (size_t repeat = first + 1; repeat <= order.size(); ++repeat) {
          SCOPED_TRACE(first);
          SCOPED_TRACE(repeat);
          for (size_t i = 0; i < std::size(from); ++i) {
            const size_t edge = order[i == repeat ? first : i - (i > repeat)];
            from[i] = nodes[sources[shape][edge]];
            to[i] = nodes[targets[shape][edge]];
          }
          const auto used_size = state.graph()->arena.used_allocation_size;
          const auto total_size = state.graph()->arena.total_allocation_size;
          IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                                iree_hal_streaming_graph_add_dependencies(
                                    state.graph(), from, to, std::size(from)));
          EXPECT_EQ(0u, state.graph()->additional_edge_count);
          for (auto* node : nodes) {
            EXPECT_EQ(nullptr, node->additional_dependencies);
          }
          EXPECT_EQ(used_size, state.graph()->arena.used_allocation_size);
          EXPECT_EQ(total_size, state.graph()->arena.total_allocation_size);
        }
      }
      for (size_t i = 0; i < order.size(); ++i) {
        from[i] = nodes[sources[shape][order[i]]];
        to[i] = nodes[targets[shape][order[i]]];
      }
      IREE_ASSERT_OK(iree_hal_streaming_graph_add_dependencies(
          state.graph(), from, to, order.size()));
      EXPECT_EQ(order.size(), state.graph()->additional_edge_count);
      IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                            iree_hal_streaming_graph_add_dependencies(
                                state.graph(), from, to, order.size()));
      EXPECT_EQ(order.size(), state.graph()->additional_edge_count);
    } while (std::next_permutation(order.begin(), order.end()));
  }
}

TEST(GraphTest, RejectedDependencyBatchesReleaseBackingBeforeRetry) {
  CaptureTransactionTestState state;
  auto* graph = state.graph();
  std::array<iree_hal_streaming_graph_node_t*, 1025> nodes;
  for (auto& node : nodes) {
    IREE_ASSERT_OK(
        iree_hal_streaming_graph_add_empty_node(graph, nullptr, 0, &node));
  }
  std::array<iree_hal_streaming_graph_node_t*, 1024> from;
  std::array<iree_hal_streaming_graph_node_t*, 1024> to;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_dependencies(
      graph, &nodes.front(), &nodes.back(), 1));
  auto* original_edge = nodes.back()->additional_dependencies;
  const auto used_size = graph->arena.used_allocation_size;
  const auto total_size = graph->arena.total_allocation_size;
  // Repeated rejection spans allocations fitting in the current block, new
  // pooled blocks, and oversized backing. Every retry must reclaim its scratch.
  for (size_t count : {2, 3, 5, 8, 17, 63, 128, 257, 511, 1024}) {
    SCOPED_TRACE(count);
    for (size_t i = 0; i < count; ++i) {
      from[i] = nodes[i];
      to[i] = nodes[i + 1];
    }
    for (size_t repeated : {size_t{0}, (count - 1) / 2, count - 2}) {
      from[count - 1] = from[repeated];
      to[count - 1] = to[repeated];
      IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                            iree_hal_streaming_graph_add_dependencies(
                                graph, from.data(), to.data(), count));
      EXPECT_EQ(1u, graph->additional_edge_count);
      EXPECT_EQ(original_edge, nodes.back()->additional_dependencies);
      EXPECT_EQ(used_size, graph->arena.used_allocation_size);
      EXPECT_EQ(total_size, graph->arena.total_allocation_size);
    }
  }
  // Reuse the same template after every failed request and verify every edge,
  // not just the count: final links must overwrite all validation scratch.
  for (size_t i = 0; i < from.size(); ++i) {
    from[i] = nodes[i];
    to[i] = nodes[i + 1];
  }
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_dependencies(
      graph, from.data(), to.data(), from.size()));
  EXPECT_EQ(from.size() + 1, graph->additional_edge_count);
  for (size_t i = 0; i < from.size(); ++i) {
    auto* edge = to[i]->additional_dependencies;
    ASSERT_NE(nullptr, edge);
    EXPECT_EQ(from[i], edge->from);
    EXPECT_EQ(i + 1 == from.size() ? original_edge : nullptr, edge->next);
  }
  EXPECT_EQ(nodes.front(), original_edge->from);
  EXPECT_EQ(nullptr, original_edge->next);
}

TEST(GraphTest, RemovedNodesCannotRejoinThroughReusedIndices) {
  CaptureTransactionTestState state;
  std::array<iree_hal_streaming_graph_node_t*, 80> nodes;
  for (auto& node : nodes) {
    IREE_ASSERT_OK(iree_hal_streaming_graph_add_empty_node(state.graph(),
                                                           nullptr, 0, &node));
  }
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_dependencies(
      state.graph(), &nodes[0], &nodes[64], 1));
  IREE_ASSERT_OK(iree_hal_streaming_graph_destroy_node(nodes[0]));
  EXPECT_EQ(nullptr, nodes[0]->graph);
  EXPECT_EQ(nodes[0]->node_index, nodes[1]->node_index);
  EXPECT_EQ(0u, state.graph()->additional_edge_count);
  const auto count = state.graph()->node_count;

  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_streaming_graph_add_empty_node(
                            state.graph(), &nodes[0], 1, nullptr));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_streaming_graph_add_empty_node(
                            state.second_graph(), &nodes[1], 1, nullptr));
  EXPECT_EQ(0u, state.second_graph()->node_count);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_streaming_graph_add_dependencies(
                            state.graph(), &nodes[0], &nodes[64], 1));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_streaming_graph_add_dependencies(
                            state.graph(), &nodes[64], &nodes[0], 1));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_streaming_graph_destroy_node(nodes[0]));
  EXPECT_EQ(count, state.graph()->node_count);
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_dependencies(
      state.graph(), &nodes[1], &nodes[64], 1));
  EXPECT_EQ(1u, state.graph()->additional_edge_count);
}

TEST(GraphTest, CloneFailureAndBackingReusePreserveResourceOwnership) {
  int destroyed = 0;
  struct Payload {
    // Owned by the source host node and every completed or partial snapshot.
    iree_hal_resource_t resource;
    // Counts final destruction independently of the resource's reference count.
    int* destroyed;
  } payload = {{}, &destroyed};
  static const iree_hal_resource_vtable_t vtable = {
      .destroy =
          +[](iree_hal_resource_t* resource) {
            ++*reinterpret_cast<Payload*>(resource)->destroyed;
          },
  };
  {
    CaptureTransactionTestState state;
    auto* graph = state.graph();
    std::array<iree_hal_streaming_graph_node_t*, 4096> nodes;
    nodes[0] = state.node();
    IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
        graph, nullptr, 0, +[](void*) {}, nullptr, &nodes[1]));
    iree_hal_resource_initialize(&vtable, &payload.resource);
    iree_hal_streaming_graph_node_host(nodes[1])->resource = &payload.resource;
    for (size_t i = 2; i < nodes.size(); ++i) {
      IREE_ASSERT_OK(iree_hal_streaming_graph_add_empty_node(graph, nullptr, 0,
                                                             &nodes[i]));
    }
    IREE_ASSERT_OK(iree_hal_streaming_graph_add_dependencies(
        graph, nodes.data(), nodes.data() + 1, nodes.size() - 1));

    struct AllocationFailure {
      // Actual host allocator for graph headers, node maps, and arena backing.
      iree_allocator_t delegate;
      // Allocation ordinal rejected during the current snapshot attempt.
      size_t fail_on_attempt;
      // Number of allocation attempts observed during this snapshot.
      size_t attempts = 0;

      static iree_status_t Control(void* self, iree_allocator_command_t command,
                                   const void* params, void** pointer) {
        auto* failure = static_cast<AllocationFailure*>(self);
        if ((command == IREE_ALLOCATOR_COMMAND_MALLOC ||
             command == IREE_ALLOCATOR_COMMAND_CALLOC) &&
            ++failure->attempts == failure->fail_on_attempt) {
          return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
        }
        return failure->delegate.ctl(failure->delegate.self, command, params,
                                     pointer);
      }
    };
    auto* pool = &state.context()->device_entry->block_pool;
    const auto graph_allocator = graph->host_allocator;
    const auto block_allocator = pool->block_allocator;
    for (size_t fail_on_attempt = 1;; ++fail_on_attempt) {
      SCOPED_TRACE(fail_on_attempt);
      // Each attempt starts with identical backing requirements. Source blocks
      // remain acquired; trimming only releases previously rejected snapshots.
      iree_arena_block_pool_trim(pool);
      AllocationFailure failure = {iree_allocator_system(), fail_on_attempt};
      const iree_allocator_t allocator = {&failure, AllocationFailure::Control};
      graph->host_allocator = allocator;
      pool->block_allocator = allocator;
      iree_hal_streaming_graph_t* clone = nullptr;
      iree_status_t status = iree_hal_streaming_graph_clone(
          graph, IREE_HAL_STREAMING_GRAPH_CLONE_MODE_TEMPLATE, &clone);
      graph->host_allocator = graph_allocator;
      pool->block_allocator = block_allocator;
      if (iree_status_is_ok(status)) {
        EXPECT_GT(fail_on_attempt, 1u);
        EXPECT_EQ(nodes.size(), clone->node_count);
        EXPECT_EQ(nodes.size() - 1, clone->additional_edge_count);
        iree_hal_streaming_graph_release(clone);
        break;
      }
      IREE_ASSERT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
      EXPECT_EQ(nullptr, clone);
      EXPECT_EQ(0, destroyed);
      EXPECT_EQ(nodes.size(), graph->node_count);
      EXPECT_EQ(nodes.size() - 1, graph->additional_edge_count);
    }

    // The completed clone returned all backing to the shared pool. Repeating
    // the same snapshot requires no fresh backing, even for a large edge set.
    ProbedHostAllocator backing_allocator;
    backing_allocator.fail_allocations = true;
    pool->block_allocator = backing_allocator.AsAllocator();
    iree_hal_streaming_graph_t* clone = nullptr;
    iree_status_t status = iree_hal_streaming_graph_clone(
        graph, IREE_HAL_STREAMING_GRAPH_CLONE_MODE_TEMPLATE, &clone);
    pool->block_allocator = block_allocator;
    IREE_ASSERT_OK(status);
    EXPECT_EQ(0, backing_allocator.allocation_attempt_count);
    iree_hal_streaming_graph_release(clone);
  }
  EXPECT_EQ(1, destroyed);
}

TEST(GraphTest, CaptureDependencyUpdatesPreserveUniqueOrderedFrontiers) {
  CaptureTransactionTestState state;
  iree_hal_streaming_graph_node_t* second = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_empty_node(state.graph(), nullptr,
                                                         0, &second));
  iree_hal_streaming_graph_node_t* dependencies[] = {second, state.node(),
                                                     second};
  IREE_ASSERT_OK(iree_hal_streaming_update_capture_dependencies(
      state.origin(), dependencies, std::size(dependencies),
      IREE_HAL_STREAMING_CAPTURE_DEPENDENCIES_SET));
  ASSERT_EQ(2u, state.origin()->capture_dependency_count);
  EXPECT_EQ(second, state.origin()->capture_dependencies[0]);
  EXPECT_EQ(state.node(), state.origin()->capture_dependencies[1]);
  IREE_ASSERT_OK(iree_hal_streaming_update_capture_dependencies(
      state.origin(), dependencies, std::size(dependencies),
      IREE_HAL_STREAMING_CAPTURE_DEPENDENCIES_ADD));
  EXPECT_EQ(2u, state.origin()->capture_dependency_count);
  // The public capture query exposes this same array. Feeding it back into an
  // update must not invalidate input by unnecessarily growing the frontier.
  IREE_ASSERT_OK(iree_hal_streaming_update_capture_dependencies(
      state.origin(), state.origin()->capture_dependencies,
      state.origin()->capture_dependency_count,
      IREE_HAL_STREAMING_CAPTURE_DEPENDENCIES_ADD));
  ASSERT_EQ(2u, state.origin()->capture_dependency_count);
  EXPECT_EQ(second, state.origin()->capture_dependencies[0]);
  EXPECT_EQ(state.node(), state.origin()->capture_dependencies[1]);
}

TEST(GraphTest, CaptureJoinTraversesAddedAndEmbeddedDependencies) {
  for (bool join : {false, true}) {
    SCOPED_TRACE(join);
    CaptureTransactionTestState state;
    IREE_ASSERT_OK(state.JoinParticipantAtPrimaryNode());
    iree_hal_streaming_graph_node_t* middle = nullptr;
    IREE_ASSERT_OK(iree_hal_streaming_graph_add_empty_node(
        state.graph(), nullptr, 0, &middle));
    iree_hal_streaming_graph_node_t* terminal = nullptr;
    IREE_ASSERT_OK(iree_hal_streaming_graph_add_empty_node(
        state.graph(), &middle, 1, &terminal));
    if (join) {
      auto* predecessor = state.node();
      IREE_ASSERT_OK(iree_hal_streaming_graph_add_dependencies(
          state.graph(), &predecessor, &middle, 1));
    }
    IREE_ASSERT_OK(iree_hal_streaming_update_capture_dependencies(
        state.origin(), &terminal, 1,
        IREE_HAL_STREAMING_CAPTURE_DEPENDENCIES_SET));
    // Capture-to-graph returns the caller-owned template without a retain.
    iree_hal_streaming_graph_t* captured = nullptr;
    iree_status_t status =
        iree_hal_streaming_end_capture(state.origin(), &captured);
    if (join) {
      IREE_EXPECT_OK(status);
      EXPECT_EQ(state.graph(), captured);
    } else {
      IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED, status);
      EXPECT_EQ(nullptr, captured);
    }
  }
}

TEST(GraphTest, BeginCaptureToGraphNormalizesItsInitialFrontier) {
  CaptureTransactionTestState state;
  iree_hal_streaming_graph_node_t* node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_empty_node(state.second_graph(),
                                                         nullptr, 0, &node));
  iree_hal_streaming_graph_node_t* dependencies[] = {node, node};
  IREE_ASSERT_OK(iree_hal_streaming_begin_capture_to_graph(
      state.waiter(), state.second_graph(), dependencies,
      std::size(dependencies), IREE_HAL_STREAMING_CAPTURE_MODE_RELAXED));
  ASSERT_EQ(1u, state.waiter()->capture_dependency_count);
  EXPECT_EQ(node, state.waiter()->capture_dependencies[0]);
}

TEST(GraphTest, RepeatedCapturedEventWaitPreservesUniqueFrontier) {
  CaptureTransactionTestState state;
  IREE_ASSERT_OK(state.SetOriginFrontierToPrimaryNode());
  iree_hal_streaming_event_t* event = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_event_create(
      state.context(), IREE_HAL_STREAMING_EVENT_FLAG_DISABLE_TIMING,
      iree_allocator_system(), &event));
  IREE_ASSERT_OK(iree_hal_streaming_event_record(event, state.origin(), false));
  IREE_EXPECT_OK(
      iree_hal_streaming_stream_wait_event(state.origin(), event, false));
  IREE_EXPECT_OK(
      iree_hal_streaming_stream_wait_event(state.origin(), event, false));
  EXPECT_EQ(1u, state.origin()->capture_dependency_count);
  EXPECT_EQ(state.node(), state.origin()->capture_dependencies[0]);
  iree_hal_streaming_event_release(event);
}

TEST(GraphTest, ParticipantMutationSerializesOriginTermination) {
  CaptureTransactionTestState state;
  IREE_ASSERT_OK(state.SetOriginFrontierToPrimaryNode());
  IREE_ASSERT_OK(state.JoinParticipantAtPrimaryNode());
  const iree_host_size_t initial_node_count = state.graph()->node_count;

  CaptureRecordGate gate;
  bool was_capturing = false;
  std::atomic<iree_status_code_t> record_status_code = IREE_STATUS_UNKNOWN;
  std::thread record_thread([&] {
    iree_status_t record_status = iree_hal_streaming_capture_try_record_node(
        state.participant(), RecordGatedCaptureNode, &gate, &was_capturing);
    record_status_code.store(iree_status_code(record_status),
                             std::memory_order_release);
    iree_status_ignore(record_status);
  });
  while (!gate.entered.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }

  const int32_t graph_refs_before_end =
      iree_atomic_ref_count_load(&state.graph()->ref_count);
  std::atomic<bool> end_completed = false;
  iree_hal_streaming_graph_t* captured_graph = nullptr;
  std::atomic<iree_status_code_t> end_status_code = IREE_STATUS_UNKNOWN;
  std::thread end_thread([&] {
    iree_status_t end_status =
        iree_hal_streaming_end_capture(state.origin(), &captured_graph);
    end_status_code.store(iree_status_code(end_status),
                          std::memory_order_release);
    iree_status_ignore(end_status);
    end_completed.store(true, std::memory_order_release);
  });
  bool observed_end_snapshot = false;
  for (int i = 0; i < 1000000; ++i) {
    if (iree_atomic_ref_count_load(&state.graph()->ref_count) >
        graph_refs_before_end) {
      observed_end_snapshot = true;
      break;
    }
    if (end_completed.load(std::memory_order_acquire)) {
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_TRUE(observed_end_snapshot);
  // Keep the recorder gated long enough for an incorrectly unlocked end to
  // finish; the graph-wide transaction must keep termination blocked.
  if (observed_end_snapshot) {
    for (int i = 0;
         i < 100000 && !end_completed.load(std::memory_order_acquire); ++i) {
      std::this_thread::yield();
    }
  }
  EXPECT_FALSE(end_completed.load(std::memory_order_acquire));

  gate.release.store(true, std::memory_order_release);
  record_thread.join();
  end_thread.join();

  EXPECT_EQ(IREE_STATUS_OK, record_status_code.load(std::memory_order_acquire));
  EXPECT_EQ(IREE_STATUS_ABORTED,
            end_status_code.load(std::memory_order_acquire));
  EXPECT_TRUE(was_capturing);
  EXPECT_EQ(initial_node_count + 1, state.graph()->node_count);
  EXPECT_EQ(nullptr, captured_graph);
}
TEST(GraphTest, ParticipantPartialPrefixInvalidatesSharedCapture) {
  CaptureTransactionTestState state;
  IREE_ASSERT_OK(state.JoinParticipantAtPrimaryNode());
  const iree_host_size_t initial_node_count = state.graph()->node_count;

  bool was_capturing = false;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_hal_streaming_capture_try_record_node(
                            state.participant(), RecordLinkedNodeThenFail,
                            nullptr, &was_capturing));
  EXPECT_TRUE(was_capturing);
  EXPECT_EQ(initial_node_count + 1, state.graph()->node_count);

  iree_hal_streaming_capture_status_t origin_status =
      IREE_HAL_STREAMING_CAPTURE_STATUS_NONE;
  IREE_EXPECT_OK(iree_hal_streaming_capture_status(state.origin(),
                                                   &origin_status, nullptr));
  EXPECT_EQ(IREE_HAL_STREAMING_CAPTURE_STATUS_INVALIDATED, origin_status);
  iree_hal_streaming_graph_t* captured_graph = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      iree_hal_streaming_end_capture(state.origin(), &captured_graph));
  EXPECT_EQ(nullptr, captured_graph);
}

TEST(GraphTest, ParticipantUnregisterSerializesAndRejectsReadoption) {
  CaptureTransactionTestState state;
  IREE_ASSERT_OK(state.SetOriginFrontierToPrimaryNode());
  IREE_ASSERT_OK(state.JoinParticipantAtPrimaryNode());

  iree_slim_mutex_lock(&state.graph()->capture_mutex);
  const int32_t graph_refs_before_unregister =
      iree_atomic_ref_count_load(&state.graph()->ref_count);
  std::atomic<bool> unregister_completed = false;
  std::thread unregister_thread([&] {
    iree_hal_streaming_context_unregister_stream(state.context(),
                                                 state.participant());
    unregister_completed.store(true, std::memory_order_release);
  });
  bool observed_unregister_snapshot = false;
  for (int i = 0; i < 1000000; ++i) {
    if (iree_atomic_ref_count_load(&state.graph()->ref_count) >
        graph_refs_before_unregister) {
      observed_unregister_snapshot = true;
      break;
    }
    if (unregister_completed.load(std::memory_order_acquire)) {
      break;
    }
    std::this_thread::yield();
  }
  // Keep the graph lock held long enough for an incorrectly unlocked
  // unregister to finish; the real lifecycle transaction must remain blocked.
  if (observed_unregister_snapshot) {
    for (int i = 0;
         i < 100000 && !unregister_completed.load(std::memory_order_acquire);
         ++i) {
      std::this_thread::yield();
    }
  }
  EXPECT_TRUE(observed_unregister_snapshot);
  EXPECT_FALSE(unregister_completed.load(std::memory_order_acquire));

  iree_slim_mutex_unlock(&state.graph()->capture_mutex);
  unregister_thread.join();
  EXPECT_TRUE(unregister_completed.load(std::memory_order_acquire));
  // The real context retains its default stream beside origin and waiter.
  EXPECT_EQ(3u, state.context()->stream_count);
  EXPECT_EQ(IREE_HAL_STREAMING_STREAM_REGISTRATION_STATE_UNREGISTERED,
            state.participant()->registration_state);
  EXPECT_EQ(IREE_HAL_STREAMING_CAPTURE_STATUS_NONE,
            state.participant()->capture_status);
  EXPECT_EQ(nullptr, state.participant()->capture_graph);

  iree_hal_streaming_graph_t* captured_graph = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      iree_hal_streaming_end_capture(state.origin(), &captured_graph));
  EXPECT_EQ(nullptr, captured_graph);

  IREE_ASSERT_OK(state.BeginSecondGraphCapture());
  unsigned long long second_capture_id = 0;
  iree_hal_streaming_capture_status_t second_capture_status =
      IREE_HAL_STREAMING_CAPTURE_STATUS_NONE;
  IREE_ASSERT_OK(iree_hal_streaming_capture_status(
      state.waiter(), &second_capture_status, &second_capture_id));
  ASSERT_EQ(IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE, second_capture_status);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        iree_hal_streaming_capture_join_graph(
                            state.participant(), state.second_graph(),
                            second_capture_id, nullptr, 0));
  EXPECT_EQ(IREE_HAL_STREAMING_CAPTURE_STATUS_NONE,
            state.participant()->capture_status);

  IREE_EXPECT_OK(
      iree_hal_streaming_end_capture(state.waiter(), &captured_graph));
  EXPECT_EQ(state.second_graph(), captured_graph);
}

TEST(GraphTest, OriginUnregisterDetachesJoinedSessionAndParticipantCanReuse) {
  CaptureTransactionTestState state;
  IREE_ASSERT_OK(state.SetOriginFrontierToPrimaryNode());
  IREE_ASSERT_OK(state.JoinParticipantAtPrimaryNode());

  // Force unregister to take its retained snapshot and then stop at the graph
  // transaction. This proves origin destruction uses the same lifecycle lock
  // as adoption, recording, and end-capture.
  iree_slim_mutex_lock(&state.graph()->capture_mutex);
  const int32_t graph_refs_before_unregister =
      iree_atomic_ref_count_load(&state.graph()->ref_count);
  std::atomic<bool> unregister_completed = false;
  std::thread unregister_thread([&] {
    iree_hal_streaming_context_unregister_stream(state.context(),
                                                 state.origin());
    unregister_completed.store(true, std::memory_order_release);
  });
  bool observed_unregister_snapshot = false;
  for (int i = 0; i < 1000000; ++i) {
    if (iree_atomic_ref_count_load(&state.graph()->ref_count) >
        graph_refs_before_unregister) {
      observed_unregister_snapshot = true;
      break;
    }
    if (unregister_completed.load(std::memory_order_acquire)) {
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_TRUE(observed_unregister_snapshot);
  EXPECT_FALSE(unregister_completed.load(std::memory_order_acquire));

  iree_slim_mutex_unlock(&state.graph()->capture_mutex);
  unregister_thread.join();
  EXPECT_TRUE(unregister_completed.load(std::memory_order_acquire));
  EXPECT_EQ(IREE_HAL_STREAMING_STREAM_REGISTRATION_STATE_UNREGISTERED,
            state.origin()->registration_state);
  EXPECT_EQ(IREE_HAL_STREAMING_CAPTURE_STATUS_NONE,
            state.participant()->capture_status);
  EXPECT_EQ(nullptr, state.participant()->capture_graph);
  EXPECT_EQ(0u, state.participant()->capture_id);
  EXPECT_EQ(0u, state.graph()->capture_id);
  EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_CAPTURE_STATE_INACTIVE,
            iree_atomic_load(&state.graph()->capture_state,
                             iree_memory_order_acquire));

  // The surviving participant must not remain a non-origin member of the dead
  // session. Reusing both it and the same graph is the observable guarantee.
  IREE_ASSERT_OK(iree_hal_streaming_begin_capture_to_graph(
      state.participant(), state.graph(), nullptr, 0,
      IREE_HAL_STREAMING_CAPTURE_MODE_RELAXED));
  iree_hal_streaming_capture_status_t capture_status =
      IREE_HAL_STREAMING_CAPTURE_STATUS_NONE;
  unsigned long long capture_id = 0;
  IREE_ASSERT_OK(iree_hal_streaming_capture_status(
      state.participant(), &capture_status, &capture_id));
  EXPECT_EQ(IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE, capture_status);
  EXPECT_NE(0u, capture_id);
  EXPECT_NE(1u, capture_id);

  iree_hal_streaming_graph_t* captured_graph = nullptr;
  IREE_EXPECT_OK(
      iree_hal_streaming_end_capture(state.participant(), &captured_graph));
  EXPECT_EQ(state.graph(), captured_graph);
}

TEST(GraphTest, CapturedEventWaitUsesAtomicSessionFrontierSnapshot) {
  CaptureTransactionTestState state;
  IREE_ASSERT_OK(state.SetOriginFrontierToPrimaryNode());
  IREE_ASSERT_OK(state.BeginSecondGraphCapture());

  BlockingHostAllocator allocator;
  iree_hal_streaming_event_t* event = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_event_create(
      state.context(), IREE_HAL_STREAMING_EVENT_FLAG_DISABLE_TIMING,
      allocator.AsAllocator(), &event));
  IREE_ASSERT_OK(iree_hal_streaming_event_record(
      event, state.origin(), /*capture_external_record=*/false));
  allocator.block_next_allocation.store(true, std::memory_order_release);

  std::atomic<bool> wait_completed = false;
  std::atomic<iree_status_code_t> wait_status_code = IREE_STATUS_UNKNOWN;
  std::thread wait_thread([&] {
    iree_status_t status = iree_hal_streaming_stream_wait_event(
        state.participant(), event, /*capture_external_wait=*/false);
    wait_status_code.store(iree_status_code(status), std::memory_order_release);
    iree_status_ignore(status);
    wait_completed.store(true, std::memory_order_release);
  });
  bool observed_blocked_snapshot = false;
  for (int i = 0; i < 1000000; ++i) {
    if (allocator.allocation_entered.load(std::memory_order_acquire)) {
      observed_blocked_snapshot = true;
      break;
    }
    if (wait_completed.load(std::memory_order_acquire)) {
      break;
    }
    std::this_thread::yield();
  }
  if (!observed_blocked_snapshot) {
    allocator.release_allocation.store(true, std::memory_order_release);
    wait_thread.join();
    iree_hal_streaming_event_release(event);
    FAIL() << "captured-event snapshot allocation was not reached";
    return;
  }
  EXPECT_FALSE(wait_completed.load(std::memory_order_acquire));

  const int32_t second_graph_refs_before_record =
      iree_atomic_ref_count_load(&state.second_graph()->ref_count);
  std::atomic<bool> record_completed = false;
  std::atomic<iree_status_code_t> record_status_code = IREE_STATUS_UNKNOWN;
  std::thread record_thread([&] {
    iree_status_t status = iree_hal_streaming_event_record(
        event, state.waiter(), /*capture_external_record=*/false);
    record_status_code.store(iree_status_code(status),
                             std::memory_order_release);
    iree_status_ignore(status);
    record_completed.store(true, std::memory_order_release);
  });
  bool observed_blocked_record = false;
  for (int i = 0; i < 1000000; ++i) {
    if (iree_atomic_ref_count_load(&state.second_graph()->ref_count) >
        second_graph_refs_before_record) {
      observed_blocked_record = true;
      break;
    }
    if (record_completed.load(std::memory_order_acquire)) {
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_TRUE(observed_blocked_record);
  EXPECT_FALSE(record_completed.load(std::memory_order_acquire));

  allocator.release_allocation.store(true, std::memory_order_release);
  wait_thread.join();
  record_thread.join();
  EXPECT_EQ(IREE_STATUS_OK, wait_status_code.load(std::memory_order_acquire));
  EXPECT_EQ(IREE_STATUS_OK, record_status_code.load(std::memory_order_acquire));
  EXPECT_EQ(state.graph(), state.participant()->capture_graph);
  EXPECT_EQ(1u, state.participant()->capture_id);

  unsigned long long second_capture_id = 0;
  iree_hal_streaming_graph_t* event_graph =
      iree_hal_streaming_event_acquire_capture_graph(event, &second_capture_id);
  EXPECT_EQ(state.second_graph(), event_graph);
  EXPECT_NE(0u, second_capture_id);
  iree_hal_streaming_graph_release(event_graph);
  iree_hal_streaming_event_release(event);
}

TEST(GraphTest, StaleCapturedEventCannotAffectReusedGraphSession) {
  CaptureTransactionTestState state;
  iree_hal_streaming_event_t* event = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_event_create(
      state.context(), IREE_HAL_STREAMING_EVENT_FLAG_DISABLE_TIMING,
      iree_allocator_system(), &event));
  IREE_ASSERT_OK(iree_hal_streaming_event_record(
      event, state.origin(), /*capture_external_record=*/false));
  unsigned long long stale_capture_id = 0;
  iree_hal_streaming_graph_t* event_graph =
      iree_hal_streaming_event_acquire_capture_graph(event, &stale_capture_id);
  ASSERT_EQ(state.graph(), event_graph);
  iree_hal_streaming_graph_release(event_graph);

  iree_hal_streaming_graph_t* first_capture_graph = nullptr;
  IREE_ASSERT_OK(
      iree_hal_streaming_end_capture(state.origin(), &first_capture_graph));
  ASSERT_EQ(state.graph(), first_capture_graph);
  IREE_ASSERT_OK(iree_hal_streaming_begin_capture_to_graph(
      state.origin(), state.graph(), nullptr, 0,
      IREE_HAL_STREAMING_CAPTURE_MODE_RELAXED));

  unsigned long long current_capture_id = 0;
  iree_hal_streaming_capture_status_t current_status =
      IREE_HAL_STREAMING_CAPTURE_STATUS_NONE;
  IREE_ASSERT_OK(iree_hal_streaming_capture_status(
      state.origin(), &current_status, &current_capture_id));
  ASSERT_EQ(IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE, current_status);
  ASSERT_NE(stale_capture_id, current_capture_id);

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      iree_hal_streaming_stream_wait_event(state.participant(), event,
                                           /*capture_external_wait=*/false));
  EXPECT_FALSE(iree_hal_streaming_capture_graph_invalidate(state.graph(),
                                                           stale_capture_id));
  EXPECT_FALSE(iree_hal_streaming_capture_graph_invalidate(state.graph(), 0));
  IREE_EXPECT_OK(iree_hal_streaming_capture_status(state.origin(),
                                                   &current_status, nullptr));
  EXPECT_EQ(IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE, current_status);

  iree_hal_streaming_graph_t* second_capture_graph = nullptr;
  IREE_EXPECT_OK(
      iree_hal_streaming_end_capture(state.origin(), &second_capture_graph));
  EXPECT_EQ(state.graph(), second_capture_graph);
  iree_hal_streaming_event_release(event);
}

TEST(GraphTest, CaptureRecordingFailureInvalidatesCapture) {
  CaptureTransactionTestState state;
  bool was_capturing = false;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_hal_streaming_capture_try_record_node(
          state.origin(), FailCaptureNodeRecording, nullptr, &was_capturing));
  EXPECT_TRUE(was_capturing);
  EXPECT_EQ(IREE_HAL_STREAMING_CAPTURE_STATUS_INVALIDATED,
            state.origin()->capture_status);
  EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_CAPTURE_STATE_INVALIDATED,
            iree_atomic_load(&state.graph()->capture_state,
                             iree_memory_order_acquire));
}

TEST(GraphTest, CaptureInvalidationUpdatesGraphTransaction) {
  CaptureTransactionTestState state;

  EXPECT_EQ(IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE,
            iree_hal_streaming_capture_invalidate(state.origin()));
  EXPECT_EQ(IREE_HAL_STREAMING_CAPTURE_STATUS_INVALIDATED,
            state.origin()->capture_status);
  EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_CAPTURE_STATE_INVALIDATED,
            iree_atomic_load(&state.graph()->capture_state,
                             iree_memory_order_acquire));
  EXPECT_EQ(IREE_HAL_STREAMING_CAPTURE_STATUS_INVALIDATED,
            iree_hal_streaming_capture_invalidate(state.origin()));
}

TEST(GraphTest, CaptureNoOpPreservesFrontier) {
  CaptureTransactionTestState state;
  bool was_capturing = false;
  IREE_EXPECT_OK(iree_hal_streaming_capture_try_record_noop(state.origin(),
                                                            &was_capturing));
  EXPECT_TRUE(was_capturing);
  EXPECT_EQ(IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE,
            state.origin()->capture_status);
  EXPECT_EQ(0u, state.origin()->capture_dependency_count);
  EXPECT_EQ(0u, state.origin()->capture_dependency_capacity);
  EXPECT_EQ(1u, state.graph()->node_count);
}

void InitializeSingleParameterSymbol(uint16_t native_argument_size,
                                     hrx_executable_parameter_t* parameter,
                                     hrx_executable_export_info_t* export_info,
                                     iree_hal_streaming_symbol_t* out_symbol) {
  *parameter = {
      .size = sizeof(uint32_t),
      .dense_offset = 0,
      .native_offset =
          static_cast<uint16_t>(native_argument_size - sizeof(uint32_t)),
      .type = HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT,
      .flags = HRX_EXECUTABLE_PARAMETER_FLAG_NATIVE_OFFSET,
  };
  *export_info = {
      .parameters = parameter,
      .parameter_layout_flags =
          HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE,
      .constant_byte_length = sizeof(uint32_t),
      .parameter_count = 1,
  };
  out_symbol->type = IREE_HAL_STREAMING_SYMBOL_TYPE_FUNCTION;
  out_symbol->export_info = export_info;
  out_symbol->native_argument_byte_length = native_argument_size;
}

class LaunchArgumentStorageTest : public ::testing::Test {
 protected:
  void SetUp() override {
    hrx_runtime_t runtime = nullptr;
    IREE_ASSERT_OK(HRX_CALL(
        hrx_runtime_create(nullptr, hrx_host_allocator_system(), &runtime)));
    const hrx_device_create_params_t params = {.uri = "task://"};
    hrx_status_t status = hrx_device_group_create(runtime, 1, &params, &group_);
    hrx_runtime_release(runtime);
    IREE_ASSERT_OK(HRX_CALL(status));

    device_.hrx_device = hrx_device_group_get_device(group_, 0);
    device_.hal_device = hrx_device_hal(device_.hrx_device);
    IREE_ASSERT_OK(iree_hal_streaming_device_initialize_queue_pool(
        &device_, iree_allocator_system()));
    iree_slim_mutex_initialize(&device_.primary_context_mutex);
    iree_slim_mutex_initialize(&device_.graph_memory_mutex);
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &device_.block_pool);
    IREE_ASSERT_OK(iree_hal_streaming_context_create(
        &device_, {.scheduling_mode = IREE_HAL_STREAMING_SCHEDULING_MODE_AUTO},
        iree_allocator_system(), &context_));
    IREE_ASSERT_OK(iree_hal_streaming_stream_create(
        context_, /*queue_params=*/nullptr, IREE_HAL_STREAMING_STREAM_FLAG_NONE,
        /*priority=*/0, allocator_.AsAllocator(), &stream_));
    allocator_.ResetCounts();
  }

  void TearDown() override {
    allocator_.fail_allocations = false;
    iree_hal_streaming_stream_release(stream_);
    iree_hal_streaming_context_release(context_);
    iree_hal_streaming_queue_pool_release(device_.queue_pool);
    iree_arena_block_pool_deinitialize(&device_.block_pool);
    iree_slim_mutex_deinitialize(&device_.graph_memory_mutex);
    iree_slim_mutex_deinitialize(&device_.primary_context_mutex);
    hrx_device_group_release(group_);
  }

  ProbedHostAllocator allocator_;
  hrx_device_group_t group_ = nullptr;
  iree_hal_streaming_device_t device_ = {};
  iree_hal_streaming_context_t* context_ = nullptr;
  iree_hal_streaming_stream_t* stream_ = nullptr;
};

TEST_F(LaunchArgumentStorageTest,
       LaunchUsesInlineArgumentStorageForSmallMetadata) {
  hrx_executable_parameter_t parameter = {};
  hrx_executable_export_info_t export_info = {};
  iree_hal_streaming_symbol_t symbol = {};
  InitializeSingleParameterSymbol(/*native_argument_size=*/128, &parameter,
                                  &export_info, &symbol);
  std::array<void*, 1> arguments = {nullptr};
  const iree_hal_streaming_dispatch_params_t params = {
      .grid_dim = {},
      .block_dim = {},
      .shared_memory_bytes = 0,
      .buffer = arguments.data(),
      .buffer_size = 0,
      .flags = IREE_HAL_STREAMING_DISPATCH_FLAG_ARGS_ARRAY,
  };

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_streaming_launch_kernel(&symbol, &params, stream_));
  EXPECT_EQ(0, allocator_.allocation_attempt_count);
  EXPECT_EQ(0, allocator_.free_count);
}

TEST_F(LaunchArgumentStorageTest,
       LaunchFreesHeapArgumentStorageAfterPackingFailure) {
  hrx_executable_parameter_t parameter = {};
  hrx_executable_export_info_t export_info = {};
  iree_hal_streaming_symbol_t symbol = {};
  InitializeSingleParameterSymbol(/*native_argument_size=*/512, &parameter,
                                  &export_info, &symbol);
  std::array<void*, 1> arguments = {nullptr};
  const iree_hal_streaming_dispatch_params_t params = {
      .grid_dim = {},
      .block_dim = {},
      .shared_memory_bytes = 0,
      .buffer = arguments.data(),
      .buffer_size = 0,
      .flags = IREE_HAL_STREAMING_DISPATCH_FLAG_ARGS_ARRAY,
  };

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_streaming_launch_kernel(&symbol, &params, stream_));
  EXPECT_EQ(1, allocator_.allocation_attempt_count);
  EXPECT_EQ(1, allocator_.successful_allocation_count);
  EXPECT_EQ(1, allocator_.free_count);
}

TEST_F(LaunchArgumentStorageTest,
       LaunchReportsHeapArgumentStorageAllocationFailure) {
  allocator_.fail_allocations = true;
  hrx_executable_parameter_t parameter = {};
  hrx_executable_export_info_t export_info = {};
  iree_hal_streaming_symbol_t symbol = {};
  InitializeSingleParameterSymbol(/*native_argument_size=*/512, &parameter,
                                  &export_info, &symbol);
  uint32_t value = 7;
  std::array<void*, 1> arguments = {&value};
  const iree_hal_streaming_dispatch_params_t params = {
      .grid_dim = {},
      .block_dim = {},
      .shared_memory_bytes = 0,
      .buffer = arguments.data(),
      .buffer_size = 0,
      .flags = IREE_HAL_STREAMING_DISPATCH_FLAG_ARGS_ARRAY,
  };

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_hal_streaming_launch_kernel(&symbol, &params, stream_));
  EXPECT_EQ(1, allocator_.allocation_attempt_count);
  EXPECT_EQ(0, allocator_.successful_allocation_count);
  EXPECT_EQ(0, allocator_.free_count);
}

}  // namespace
