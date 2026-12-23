// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <cstring>
#include <vector>

#include "iree/hal/driver/amd/xdna/image/testing/aie2_transaction_fixture.h"
#include "iree/hal/driver/amd/xdna/testing/queue_test_util.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

using iree::hal::amd::xdna::testing::BuildAie2ChainTransactionProduct;
using iree::hal::amd::xdna::testing::BuildAie2DmaLoopbackTransactionProduct;
using iree::hal::amd::xdna::testing::QueueHarness;

TEST(XdnaAie2TransactionTest, DispatchesChainAsOneNativeSubmission) {
  QueueHarness harness;
  harness.native.next_address = UINT64_C(0x80000000);
  harness.native.pending_capacity = 64;
  harness.native.maximum_command_count = 32;
  harness.native.HoldRetirement();
  ASSERT_NO_FATAL_FAILURE(
      harness.Initialize(iree_allocator_system(), 0, /*aie2_columns=*/4));
  iree_hal_executable_t* executable = nullptr;
  iree_hal_executable_function_t function;
  const std::vector<uint8_t> bytes = BuildAie2ChainTransactionProduct(3, 4);
  ASSERT_NO_FATAL_FAILURE(
      harness.LoadExecutableBytes(bytes, &executable, &function));
  uint64_t completion_value = 1;
  IREE_ASSERT_OK(iree_hal_queue_dispatch(
      harness.queue, {}, {1, &harness.done, &completion_value}, executable,
      function, iree_hal_make_static_dispatch_config(1, 1, 1), {}, {},
      /*barriers=*/nullptr, IREE_HAL_DISPATCH_FLAG_NONE));
  iree_hal_executable_release(executable);
  ASSERT_NO_FATAL_FAILURE(harness.PollUntilSubmitted(1));
  EXPECT_EQ(harness.native.submission_count.load(), 1u);
  EXPECT_EQ(harness.native.last_command_count.load(), 3u);
  {
    std::lock_guard<std::mutex> lock(harness.native.mutex);
    ASSERT_EQ(harness.native.pending_commands.size(), 3u);
    const std::array<uint8_t, 4> noop = {5, 0, 0, 0};
    for (const auto& command : harness.native.pending_commands) {
      ASSERT_EQ(command.bytes.size(), 20u);
      EXPECT_EQ(iree_unaligned_load_le_u32(command.bytes.data() + 12), 20u);
      EXPECT_EQ(iree_unaligned_load_le_u32(command.bytes.data() + 8), 1u);
      EXPECT_EQ(
          std::memcmp(command.bytes.data() + 16, noop.data(), noop.size()), 0);
    }
  }
  harness.native.retirement_limit = UINT64_MAX;
  harness.native.Wake();
  ASSERT_NO_FATAL_FAILURE(harness.PollUntilValue(harness.done, 1));
}

TEST(XdnaAie2TransactionTest, DispatchesMaximumChainCommands) {
  QueueHarness harness;
  harness.native.next_address = UINT64_C(0x80000000);
  harness.native.pending_capacity = 64;
  harness.native.maximum_command_count = 32;
  harness.native.HoldRetirement();
  ASSERT_NO_FATAL_FAILURE(
      harness.Initialize(iree_allocator_system(), 0, /*aie2_columns=*/4));
  iree_hal_executable_t* executable = nullptr;
  iree_hal_executable_function_t function;
  const std::vector<uint8_t> bytes = BuildAie2ChainTransactionProduct(32, 4);
  ASSERT_NO_FATAL_FAILURE(
      harness.LoadExecutableBytes(bytes, &executable, &function));
  uint64_t completion_value = 1;
  IREE_ASSERT_OK(iree_hal_queue_dispatch(
      harness.queue, {}, {1, &harness.done, &completion_value}, executable,
      function, iree_hal_make_static_dispatch_config(1, 1, 1), {}, {},
      /*barriers=*/nullptr, IREE_HAL_DISPATCH_FLAG_NONE));
  iree_hal_executable_release(executable);
  ASSERT_NO_FATAL_FAILURE(harness.PollUntilSubmitted(1));
  EXPECT_EQ(harness.native.last_command_count.load(), 32u);
  {
    std::lock_guard<std::mutex> lock(harness.native.mutex);
    EXPECT_EQ(harness.native.pending_commands.size(), 32u);
  }
  harness.native.retirement_limit = UINT64_MAX;
  harness.native.Wake();
  ASSERT_NO_FATAL_FAILURE(harness.PollUntilValue(harness.done, 1));
}

TEST(XdnaAie2TransactionTest, PatchesDynamicBindingsIntoTransactionBytes) {
  QueueHarness harness;
  harness.native.next_address = UINT64_C(0x80000000);
  harness.native.pending_capacity = 64;
  harness.native.maximum_command_count = 32;
  harness.native.HoldRetirement();
  ASSERT_NO_FATAL_FAILURE(
      harness.Initialize(iree_allocator_system(), 0, /*aie2_columns=*/4));
  iree_hal_executable_t* executable = nullptr;
  iree_hal_executable_function_t function;
  const std::vector<uint8_t> bytes =
      BuildAie2DmaLoopbackTransactionProduct(4, 5);
  ASSERT_NO_FATAL_FAILURE(
      harness.LoadExecutableBytes(bytes, &executable, &function));

  iree_hal_buffer_t* destination = nullptr;
  iree_hal_buffer_t* source = nullptr;
  ASSERT_NO_FATAL_FAILURE(harness.MakeBuffer(IREE_HAL_MEMORY_ACCESS_ALL,
                                             IREE_HAL_BUFFER_USAGE_DEFAULT, 512,
                                             &destination));
  ASSERT_NO_FATAL_FAILURE(harness.MakeBuffer(
      IREE_HAL_MEMORY_ACCESS_ALL, IREE_HAL_BUFFER_USAGE_DEFAULT, 512, &source));
  iree_hal_buffer_native_binding_slot_t destination_slot;
  iree_hal_buffer_native_binding_slot_t source_slot;
  IREE_ASSERT_OK(iree_hal_amd_xdna_buffer_resolve_binding_slot(
      iree_hal_queue_family(harness.queue), destination, &destination_slot));
  IREE_ASSERT_OK(iree_hal_amd_xdna_buffer_resolve_binding_slot(
      iree_hal_queue_family(harness.queue), source, &source_slot));
  const uint64_t destination_address =
      iree_hal_buffer_native_binding(destination, destination_slot)
          .device_address;
  const uint64_t source_address =
      iree_hal_buffer_native_binding(source, source_slot).device_address;
  EXPECT_GE(destination_address, UINT64_C(0x80000000));
  EXPECT_GE(source_address, UINT64_C(0x80000000));

  const iree_hal_buffer_ref_t bindings[] = {
      iree_hal_make_buffer_ref(destination, 0, 512),
      iree_hal_make_buffer_ref(source, 0, 512),
  };
  uint64_t completion_value = 1;
  IREE_ASSERT_OK(iree_hal_queue_dispatch(
      harness.queue, {}, {1, &harness.done, &completion_value}, executable,
      function, iree_hal_make_static_dispatch_config(1, 1, 1), {},
      {IREE_ARRAYSIZE(bindings), bindings}, /*barriers=*/nullptr,
      IREE_HAL_DISPATCH_FLAG_NONE));
  iree_hal_executable_release(executable);
  iree_hal_buffer_release(destination);
  iree_hal_buffer_release(source);
  ASSERT_NO_FATAL_FAILURE(harness.PollUntilSubmitted(1));
  EXPECT_EQ(harness.native.last_command_count.load(), 1u);
  {
    std::lock_guard<std::mutex> lock(harness.native.mutex);
    ASSERT_EQ(harness.native.pending_commands.size(), 1u);
    const auto& command = harness.native.pending_commands[0].bytes;
    ASSERT_EQ(command.size(), 336u);
    const uint64_t destination_dma = destination_address + 128;
    const uint64_t source_dma = source_address + 128;
    EXPECT_EQ(iree_unaligned_load_le_u32(command.data() + 148),
              (uint32_t)destination_dma);
    EXPECT_EQ(iree_unaligned_load_le_u32(command.data() + 152),
              (uint32_t)((destination_dma >> 32) & 0xFFFFu));
    EXPECT_EQ(iree_unaligned_load_le_u32(command.data() + 196),
              (uint32_t)source_dma);
    EXPECT_EQ(iree_unaligned_load_le_u32(command.data() + 200),
              (uint32_t)((source_dma >> 32) & 0xFFFFu));
  }
  harness.native.retirement_limit = UINT64_MAX;
  harness.native.Wake();
  ASSERT_NO_FATAL_FAILURE(harness.PollUntilValue(harness.done, 1));
}

}  // namespace
