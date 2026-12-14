// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <climits>
#include <vector>

#include "hip_graph_memory_test.h"

namespace hrx::hip::testing {

void HipGraphMemoryApiTest::CheckUpdate(hipGraphExec_t executable,
                                        hipGraph_t replacement,
                                        hipGraphExecUpdateResult expected,
                                        hipGraphNode_t expected_node) {
  hipGraphNode_t error_node = nullptr;
  hipGraphExecUpdateResult result = hipGraphExecUpdateError;
  const hipError_t status =
      api_.update_executable(executable, replacement, &error_node, &result);
  ASSERT_EQ(expected == hipGraphExecUpdateSuccess
                ? hipSuccess
                : hipErrorGraphExecUpdateFailure,
            status);
  EXPECT_EQ(expected, result);
  EXPECT_EQ(expected_node, error_node);
}

TEST_F(HipGraphMemoryApiTest, PendingRecaptureResizesDeviceOperations) {
  constexpr size_t capacity = 1024 * 1024 + 16;
  ASSERT_EQ(hipSuccess, api_.allocate(&device_, 2 * capacity));
  auto* source = static_cast<uint8_t*>(device_);
  auto* target = source + capacity;
  auto capture = [&](size_t length, hipGraph_t* graph) {
    ASSERT_EQ(hipSuccess,
              api_.begin_capture(stream_, hipStreamCaptureModeGlobal));
    ASSERT_EQ(hipSuccess, api_.fill_async(source, 0x7B, length, stream_));
    ASSERT_EQ(hipSuccess, api_.copy_async(target, source, length,
                                          hipMemcpyDeviceToDevice, stream_));
    ASSERT_EQ(hipSuccess, api_.end_capture(stream_, graph));
  };
  std::vector<uint8_t> output(2 * capacity);
  auto check = [&](size_t length) {
    ASSERT_EQ(hipSuccess, api_.copy(output.data(), source, output.size(),
                                    hipMemcpyDeviceToHost));
    for (const uint8_t* bytes : {output.data(), output.data() + capacity}) {
      EXPECT_TRUE(std::all_of(bytes, bytes + length,
                              [](uint8_t value) { return value == 0x7B; }));
      EXPECT_TRUE(std::all_of(bytes + length, bytes + capacity,
                              [](uint8_t value) { return value == 0; }));
    }
  };
  size_t previous = 8;
  ASSERT_EQ(hipSuccess, api_.graph_destroy(graph_));
  graph_ = nullptr;
  ASSERT_NO_FATAL_FAILURE(capture(previous, &graph_));
  ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));
  // Cross the short transfer, pattern fill, and DMA size boundaries in
  // both directions. Only the old recording may write until the next launch.
  for (size_t length : {9u, 256u, 260u, 1048576u, 1048577u, 8u}) {
    SCOPED_TRACE(length);
    ASSERT_NO_FATAL_FAILURE(capture(length, &clone_));
    ASSERT_EQ(hipSuccess, api_.fill_async(source, 0, output.size(), stream_));
    ASSERT_NO_FATAL_FAILURE(HoldStreamAtGate());
    ASSERT_EQ(hipSuccess, api_.launch(executable_, stream_));
    ASSERT_NO_FATAL_FAILURE(CheckUpdate(executable_, clone_));
    EXPECT_EQ(hipErrorNotReady, api_.stream_query(stream_));
    ReleaseStreamGate();
    ASSERT_EQ(hipSuccess, api_.stream_synchronize(stream_));
    ASSERT_NO_FATAL_FAILURE(check(previous));
    ASSERT_EQ(hipSuccess, api_.fill_async(source, 0, output.size(), stream_));
    ASSERT_NO_FATAL_FAILURE(Replay());
    ASSERT_NO_FATAL_FAILURE(check(length));
    ASSERT_EQ(hipSuccess, api_.graph_destroy(clone_));
    clone_ = nullptr;
    previous = length;
  }
}

TEST_F(HipGraphMemoryApiTest, LinearFillEditsPreserveHandlesAndEnableState) {
  ASSERT_EQ(hipSuccess, api_.allocate(&device_, source_.size()));
  hipMemsetParams params = {
      .dst = static_cast<uint8_t*>(device_) + 4,
      .elementSize = 1,
      .height = 1,
      .value = 0x76543210,
      .width = 8,
  };
  hipGraphNode_t node = nullptr;
  ASSERT_EQ(hipSuccess, api_.add_fill(&node, graph_, nullptr, 0, &params));
  ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));
  ASSERT_EQ(hipSuccess, api_.instantiate(&sibling_, graph_, 0));
  ASSERT_EQ(hipSuccess, api_.graph_clone(&clone_, graph_));
  hipGraphNode_t edit = nullptr;
  ASSERT_EQ(hipSuccess, api_.find_clone_node(&edit, node, clone_));
  auto check = [&](hipGraphExec_t exec, size_t element_size) {
    ASSERT_EQ(hipSuccess,
              api_.fill_async(device_, 0xAC, source_.size(), stream_));
    ASSERT_NO_FATAL_FAILURE(Replay(exec));
    ASSERT_EQ(hipSuccess,
              api_.copy(destination_.data(), device_, destination_.size(),
                        hipMemcpyDeviceToHost));
    for (size_t i = 0; i < destination_.size(); ++i) {
      const auto expected =
          i >= 4 && i < 4 + 8 * element_size
              ? static_cast<uint8_t>(params.value >>
                                     (8 * ((i - 4) % element_size)))
              : 0xAC;
      EXPECT_EQ(expected, destination_[i]) << i;
    }
  };
  ASSERT_EQ(hipSuccess, api_.set_enabled(executable_, node, 0));
  // All six directed changes of element size at a constant element count.
  for (unsigned size : {2u, 4u, 1u, 4u, 2u, 1u}) {
    SCOPED_TRACE(size);
    params.elementSize = size;
    params.pitch = 48;
    ASSERT_EQ(hipSuccess, api_.set_fill(edit, &params));
    ASSERT_NO_FATAL_FAILURE(CheckUpdate(executable_, clone_));
    ASSERT_NO_FATAL_FAILURE(check(executable_, 0));
    ASSERT_EQ(hipSuccess, api_.set_enabled(executable_, node, 1));
    ASSERT_NO_FATAL_FAILURE(check(executable_, size));
    ASSERT_EQ(hipSuccess, api_.set_executable_fill(executable_, node, &params));
    ASSERT_EQ(hipSuccess, api_.set_enabled(executable_, node, 0));
  }
  ASSERT_NO_FATAL_FAILURE(check(sibling_, 1));
  params.height = 2;
  ASSERT_EQ(hipSuccess, api_.set_fill(edit, &params));
  EXPECT_EQ(hipErrorInvalidValue,
            api_.set_executable_fill(executable_, node, &params));
  CheckUpdate(executable_, clone_, hipGraphExecUpdateErrorParametersChanged,
              edit);
  ASSERT_EQ(hipSuccess, api_.set_enabled(executable_, node, 1));
  ASSERT_NO_FATAL_FAILURE(check(executable_, 1));
  ASSERT_EQ(hipSuccess, api_.get_fill(node, &params));
  EXPECT_EQ(0u, params.pitch);
  EXPECT_EQ(1u, params.elementSize);
}

TEST_F(HipGraphMemoryApiTest, NestedCopyAndHostFunctionAreDistinctOperations) {
  ASSERT_EQ(hipSuccess, api_.allocate(&device_, source_.size()));
  hipMemsetParams fill = {
      .dst = device_,
      .elementSize = 1,
      .height = 1,
      .value = 21,
      .width = 1,
  };
  hipGraphNode_t prefix = nullptr;
  ASSERT_EQ(hipSuccess, api_.add_fill(&prefix, graph_, nullptr, 0, &fill));
  ASSERT_EQ(hipSuccess, api_.graph_create(&clone_, 0));
  hipGraphNode_t child = nullptr;
  ASSERT_EQ(hipSuccess, api_.add_child(&child, graph_, &prefix, 1, clone_));
  ASSERT_EQ(hipSuccess, api_.graph_destroy(clone_));
  clone_ = nullptr;
  ASSERT_EQ(hipSuccess, api_.graph_clone(&clone_, graph_));
  hipGraphNode_t new_prefix = nullptr;
  hipGraphNode_t new_child = nullptr;
  ASSERT_EQ(hipSuccess, api_.find_clone_node(&new_prefix, prefix, clone_));
  ASSERT_EQ(hipSuccess, api_.find_clone_node(&new_child, child, clone_));
  fill.width = 8;
  fill.value = 43;
  ASSERT_EQ(hipSuccess, api_.set_fill(new_prefix, &fill));

  hipGraph_t original = nullptr;
  hipGraph_t replacement = nullptr;
  ASSERT_EQ(hipSuccess, api_.get_child(child, &original));
  ASSERT_EQ(hipSuccess, api_.get_child(new_child, &replacement));
  source_.fill(77);
  hipGraphNode_t copy = nullptr;
  ASSERT_EQ(hipSuccess,
            api_.add_copy_1d(&copy, original, nullptr, 0, destination_.data(),
                             source_.data(), 1, hipMemcpyHostToHost));
  const hipHostNodeParams host = {.fn = Increment, .userData = &callbacks_[0]};
  hipGraphNode_t callback = nullptr;
  ASSERT_EQ(hipSuccess,
            api_.add_host(&callback, replacement, nullptr, 0, &host));
  ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));
  ASSERT_EQ(hipSuccess, api_.instantiate(&sibling_, clone_, 0));
  CheckUpdate(executable_, clone_, hipGraphExecUpdateErrorNodeTypeChanged,
              new_child);
  CheckUpdate(sibling_, graph_, hipGraphExecUpdateErrorNodeTypeChanged, child);
  hipGraphNodeParams params = {.type = hipGraphNodeTypeGraph};
  params.graph.graph = replacement;
  EXPECT_EQ(hipErrorInvalidValue,
            api_.set_executable_node(executable_, child, &params));

  // The valid new prefix did not leak into the failed edit.
  auto check = [&](size_t length, uint8_t expected_prefix) {
    destination_.fill(0);
    ASSERT_NO_FATAL_FAILURE(Replay());
    ASSERT_EQ(hipSuccess,
              api_.copy(observed_.data(), device_, 1, hipMemcpyDeviceToHost));
    EXPECT_EQ(expected_prefix, observed_[0]);
    for (size_t i = 0; i < destination_.size(); ++i) {
      EXPECT_EQ(i < length ? 77 : 0, destination_[i]);
    }
    EXPECT_EQ(0, callbacks_[0]);
  };
  ASSERT_NO_FATAL_FAILURE(check(1, 21));

  // Replacing the leaf by a compatible copy permits both edits. The sibling
  // still owns the original callback and the first child handle still works.
  ASSERT_EQ(hipSuccess, api_.destroy_node(callback));
  ASSERT_EQ(hipSuccess, api_.add_copy_1d(&copy, replacement, nullptr, 0,
                                         destination_.data(), source_.data(),
                                         24, hipMemcpyHostToHost));
  ASSERT_NO_FATAL_FAILURE(CheckUpdate(executable_, clone_));
  ASSERT_NO_FATAL_FAILURE(check(24, 43));
  params.graph.graph = original;
  ASSERT_EQ(hipSuccess, api_.set_executable_node(executable_, child, &params));
  ASSERT_NO_FATAL_FAILURE(check(1, 43));
  ASSERT_NO_FATAL_FAILURE(Replay(sibling_));
  EXPECT_EQ(1, callbacks_[0]);
}

TEST_F(HipGraphMemoryApiTest, ActiveStridesAndResolvedDirectionsMustMatch) {
  ASSERT_EQ(hipSuccess, api_.allocate(&device_, 2 * source_.size()));
  const hipMemcpy3DParms original = {
      .srcPtr = {source_.data(), 8, 8, 3},
      .dstPtr = {device_, 8, 8, 3},
      .extent = {4, 2, 2},
      .kind = hipMemcpyDefault,
  };
  hipGraphNode_t node = nullptr;
  ASSERT_EQ(hipSuccess, api_.add_copy(&node, graph_, nullptr, 0, &original));
  ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));
  auto reject = [&](const hipMemcpy3DParms& params) {
    ASSERT_EQ(hipSuccess, api_.graph_create(&clone_, 0));
    hipGraphNode_t edit = nullptr;
    ASSERT_EQ(hipSuccess, api_.add_copy(&edit, clone_, nullptr, 0, &params));
    CheckUpdate(executable_, clone_, hipGraphExecUpdateErrorParametersChanged,
                edit);
    ASSERT_EQ(hipSuccess, api_.graph_destroy(clone_));
    clone_ = nullptr;
  };
  // Only the pageable side changes. Its compact device command is identical.
  auto params = original;
  params.srcPtr.pitch = 9;
  ASSERT_NO_FATAL_FAILURE(reject(params));
  params = original;
  params.srcPtr.ysize = 4;
  ASSERT_NO_FATAL_FAILURE(reject(params));
  for (hipExtent extent :
       {hipExtent{3, 2, 2}, hipExtent{4, 1, 2}, hipExtent{4, 2, 1}}) {
    params = original;
    params.extent = {extent.width, extent.height, extent.depth};
    ASSERT_NO_FATAL_FAILURE(reject(params));
  }
  params = original;
  params.kind = hipMemcpyHostToDevice;
  ASSERT_NO_FATAL_FAILURE(reject(params));
  EXPECT_EQ(hipErrorInvalidValue,
            api_.set_executable_copy_3d(executable_, node, &params));
  params = original;
  params.srcPtr.ptr = static_cast<uint8_t*>(device_) + source_.size();
  ASSERT_NO_FATAL_FAILURE(reject(params));
  EXPECT_EQ(hipErrorInvalidValue,
            api_.set_executable_copy_3d(executable_, node, &params));

  source_.fill(61);
  ASSERT_EQ(hipSuccess, api_.fill_async(device_, 0, source_.size(), stream_));
  ASSERT_NO_FATAL_FAILURE(Replay());
  ASSERT_EQ(hipSuccess, api_.copy(destination_.data(), device_,
                                  destination_.size(), hipMemcpyDeviceToHost));
  for (size_t i = 0; i < destination_.size(); ++i) {
    const bool copied = i < 48 && i % 24 < 16 && i % 8 < 4;
    EXPECT_EQ(copied ? 61 : 0, destination_[i]) << i;
  }
}

TEST_F(HipGraphMemoryApiTest, DriverDescriptionsSurviveCloneAndResize) {
  source_.fill(82);
  HIP_MEMCPY3D params = {
      .srcXInBytes = 1,
      .srcMemoryType = hipMemoryTypeHost,
      .srcHost = source_.data(),
      .srcPitch = 64,
      .dstXInBytes = 3,
      .dstMemoryType = hipMemoryTypeHost,
      .dstHost = destination_.data(),
      .dstPitch = 63,
      .dstHeight = 2,
      .WidthInBytes = 8,
      .Height = 1,
      .Depth = 1,
  };
  hipGraphNode_t node = nullptr;
  ASSERT_EQ(hipSuccess, api_.add_driver_copy(&node, graph_, nullptr, 0, &params,
                                             primary_context_));
  ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));
  ASSERT_EQ(hipSuccess, api_.graph_clone(&clone_, graph_));
  hipGraphNode_t edit = nullptr;
  ASSERT_EQ(hipSuccess, api_.find_clone_node(&edit, node, clone_));
  ASSERT_EQ(hipSuccess, api_.get_driver_copy(edit, &params));
  EXPECT_EQ(0u, params.srcHeight);
  EXPECT_EQ(2u, params.dstHeight);
  EXPECT_EQ(1u, params.srcXInBytes);
  EXPECT_EQ(3u, params.dstXInBytes);
  EXPECT_EQ(63u, params.dstPitch);
  auto check = [&](size_t width) {
    destination_.fill(0);
    ASSERT_NO_FATAL_FAILURE(Replay());
    for (size_t i = 0; i < destination_.size(); ++i) {
      EXPECT_EQ(i >= 3 && i < 3 + width ? 82 : 0, destination_[i]);
    }
  };
  params.WidthInBytes = 33;
  ASSERT_EQ(hipSuccess, api_.set_driver_copy(edit, &params));
  ASSERT_NO_FATAL_FAILURE(CheckUpdate(executable_, clone_));
  ASSERT_NO_FATAL_FAILURE(check(33));
  params.WidthInBytes = 7;
  ASSERT_EQ(hipSuccess, api_.edit_driver_copy(executable_, node, &params,
                                              primary_context_));
  ASSERT_NO_FATAL_FAILURE(check(7));
  // A runtime edit replaces the old driver fields as well.
  ASSERT_EQ(hipSuccess, api_.set_copy(edit, destination_.data(), source_.data(),
                                      5, hipMemcpyHostToHost));
  ASSERT_EQ(hipSuccess, api_.get_driver_copy(edit, &params));
  EXPECT_EQ(5u, params.WidthInBytes);
  EXPECT_EQ(0u, params.srcXInBytes);
  EXPECT_EQ(1u, params.dstHeight);
}

TEST_F(HipGraphMemoryApiTest, ArrayCopiesResizeInElementsAndKeepTheirForm) {
  hipChannelFormatDesc format = {.x = 32, .f = hipChannelFormatKindUnsigned};
  ASSERT_EQ(hipSuccess, api_.allocate_array(&array_, &format, 16, 1, 0));
  for (size_t i = 0; i < source_.size(); ++i) {
    source_[i] = i + 1;
  }
  ASSERT_EQ(hipSuccess,
            api_.upload_array(array_, 0, 0, source_.data(), source_.size(),
                              hipMemcpyHostToDevice));
  hipMemcpy3DParms params = {
      .srcArray = array_,
      .srcPos = {1, 0, 0},
      .dstPtr = {destination_.data(), 64, 64, 1},
      .extent = {2, 1, 1},
      .kind = hipMemcpyDeviceToHost,
  };
  hipGraphNode_t node = nullptr;
  ASSERT_EQ(hipSuccess, api_.add_copy(&node, graph_, nullptr, 0, &params));
  ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));
  ASSERT_EQ(hipSuccess, api_.graph_create(&clone_, 0));
  hipGraphNode_t edit = nullptr;
  params.extent.width = 15;
  ASSERT_EQ(hipSuccess, api_.add_copy(&edit, clone_, nullptr, 0, &params));
  HIP_MEMCPY3D driver = {};
  ASSERT_EQ(hipSuccess, api_.get_driver_copy(edit, &driver));
  EXPECT_EQ(hipMemoryTypeArray, driver.srcMemoryType);
  EXPECT_EQ(array_, driver.srcArray);
  EXPECT_EQ(4u, driver.srcXInBytes);
  EXPECT_EQ(60u, driver.WidthInBytes);
  ASSERT_NO_FATAL_FAILURE(CheckUpdate(executable_, clone_));
  ASSERT_EQ(hipSuccess, api_.allocate(&device_, 64));
  ASSERT_EQ(hipSuccess, api_.set_copy(edit, destination_.data(), device_, 60,
                                      hipMemcpyDeviceToHost));
  CheckUpdate(executable_, clone_, hipGraphExecUpdateErrorParametersChanged,
              edit);
  ASSERT_NO_FATAL_FAILURE(Replay());
  for (size_t i = 0; i < destination_.size(); ++i) {
    EXPECT_EQ(i < 60 ? i + 5 : 0, destination_[i]);
  }
  // The individual setter supports a new operand form on the same device.
  ASSERT_EQ(hipSuccess,
            api_.copy(device_, source_.data(), 64, hipMemcpyHostToDevice));
  ASSERT_EQ(hipSuccess,
            api_.set_executable_copy(executable_, node, destination_.data(),
                                     device_, 64, hipMemcpyDeviceToHost));
  ASSERT_NO_FATAL_FAILURE(Replay());
  EXPECT_EQ(source_, destination_);
}

TEST_F(HipGraphMemoryApiTest, ADeviceOperandKeepsItsContextAcrossEdits) {
  int ordinal = -1;
  ASSERT_EQ(hipSuccess, api_.get_device(&ordinal));
  ASSERT_EQ(hipSuccess, api_.allocate(&device_, 64));
  ASSERT_EQ(hipSuccess, api_.create_context(&remote_context_, 0, ordinal));
  ASSERT_EQ(hipSuccess, api_.allocate(&remote_buffers_[0], 64));
  ASSERT_EQ(hipSuccess, api_.set_context(primary_context_));
  auto* target = static_cast<uint8_t*>(device_) + 32;
  ASSERT_EQ(hipSuccess, api_.graph_create(&clone_, 0));
  hipGraphNode_t local = nullptr;
  hipGraphNode_t remote = nullptr;
  ASSERT_EQ(hipSuccess, api_.add_copy_1d(&local, graph_, nullptr, 0, target,
                                         device_, 8, hipMemcpyDefault));
  ASSERT_EQ(hipSuccess,
            api_.add_copy_1d(&remote, clone_, nullptr, 0, target,
                             remote_buffers_[0], 8, hipMemcpyDefault));
  ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));
  ASSERT_EQ(hipSuccess, api_.instantiate(&sibling_, clone_, 0));
  CheckUpdate(executable_, clone_, hipGraphExecUpdateErrorParametersChanged,
              remote);
  CheckUpdate(sibling_, graph_, hipGraphExecUpdateErrorParametersChanged,
              local);
  EXPECT_EQ(hipErrorInvalidValue,
            api_.set_executable_copy(executable_, local, target,
                                     remote_buffers_[0], 8, hipMemcpyDefault));
  EXPECT_EQ(hipErrorInvalidValue,
            api_.set_executable_copy(sibling_, remote, target, device_, 8,
                                     hipMemcpyDefault));
  ASSERT_EQ(hipSuccess, api_.set_copy(remote, target, remote_buffers_[0], 24,
                                      hipMemcpyDefault));
  CheckUpdate(sibling_, clone_);
}

TEST_F(HipGraphMemoryApiTest, MappedPeerDevicePointersSurviveCopyEdits) {
  int ordinal = -1;
  ASSERT_EQ(hipSuccess, api_.get_device(&ordinal));
  ASSERT_EQ(hipSuccess, api_.create_context(&remote_context_, 0, ordinal));
  hipDeviceptr_t aliases[2] = {};
  for (size_t i = 0; i < host_buffers_.size(); ++i) {
    ASSERT_EQ(hipSuccess, api_.allocate_host(&host_buffers_[i], source_.size(),
                                             hipHostAllocMapped));
    ASSERT_EQ(hipSuccess,
              api_.host_device_pointer(&aliases[i], host_buffers_[i], 0));
  }
  ASSERT_EQ(hipSuccess, api_.set_context(primary_context_));
  std::copy(source_.begin(), source_.end(),
            static_cast<uint8_t*>(host_buffers_[0]));
  auto* target = static_cast<uint8_t*>(host_buffers_[1]);
  auto check = [&](size_t length) {
    std::fill_n(target, source_.size(), 0);
    ASSERT_NO_FATAL_FAILURE(Replay());
    for (size_t i = 0; i < source_.size(); ++i) {
      EXPECT_EQ(i < length ? source_[i] : 0, target[i]) << i;
    }
  };

  // Neither endpoint belongs to the recording context. The host operation
  // must honor explicitly mapped device operands just like a local copy.
  const hipMemcpyKind kind = hipMemcpyDeviceToDevice;
  hipGraphNode_t node = nullptr;
  ASSERT_EQ(hipSuccess, api_.add_copy_1d(&node, graph_, nullptr, 0, aliases[1],
                                         aliases[0], 8, kind));
  ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));
  ASSERT_NO_FATAL_FAILURE(check(8));
  ASSERT_EQ(hipSuccess, api_.set_copy(node, aliases[1], aliases[0], 32, kind));
  ASSERT_NO_FATAL_FAILURE(CheckUpdate(executable_, graph_));
  ASSERT_NO_FATAL_FAILURE(check(32));
  ASSERT_EQ(hipSuccess, api_.set_executable_copy(executable_, node, aliases[1],
                                                 aliases[0], 16, kind));
  EXPECT_EQ(hipErrorInvalidValue,
            api_.set_executable_copy(executable_, node, aliases[1], aliases[0],
                                     source_.size() + 1, kind));
  ASSERT_NO_FATAL_FAILURE(check(16));
}

TEST_F(HipGraphMemoryApiTest, ExplicitEmptyAndNonemptyCopiesStayDistinct) {
  ASSERT_EQ(hipSuccess, api_.graph_create(&clone_, 0));
  hipGraphNode_t empty = nullptr;
  hipGraphNode_t nonempty = nullptr;
  ASSERT_EQ(hipSuccess,
            api_.add_copy_1d(&empty, graph_, nullptr, 0, destination_.data(),
                             source_.data(), 0, hipMemcpyHostToHost));
  ASSERT_EQ(hipSuccess,
            api_.add_copy_1d(&nonempty, clone_, nullptr, 0, destination_.data(),
                             source_.data(), 1, hipMemcpyHostToHost));
  ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));
  ASSERT_EQ(hipSuccess, api_.instantiate(&sibling_, clone_, 0));
  CheckUpdate(executable_, graph_);
  CheckUpdate(executable_, clone_, hipGraphExecUpdateErrorParametersChanged,
              nonempty);
  CheckUpdate(sibling_, graph_, hipGraphExecUpdateErrorParametersChanged,
              empty);
}

void HipGraphMemoryApiTest::CheckThreeByteAllocation(void* address) {
  auto* bytes = static_cast<uint8_t*>(address);
  hipDeviceptr_t base = nullptr;
  size_t size = 0;
  ASSERT_EQ(hipSuccess, api_.address_range(&base, &size, bytes + 2));
  EXPECT_EQ(address, base);
  ASSERT_EQ(3u, size);
  hipGraphNode_t fill = nullptr;
  hipMemsetParams params = {
      .dst = bytes,
      .elementSize = 1,
      .height = 1,
      .value = 0xAB,
      .width = 3,
  };
  ASSERT_EQ(hipSuccess, api_.add_fill(&fill, graph_, nullptr, 0, &params));
  hipGraphNode_t copy = nullptr;
  ASSERT_EQ(hipSuccess,
            api_.add_copy_1d(&copy, graph_, &fill, 1, destination_.data(),
                             bytes + 1, 2, hipMemcpyDefault));
  ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));

  hipGraphNode_t invalid = nullptr;
  params.dst = bytes + 1;
  EXPECT_EQ(hipErrorInvalidValue,
            api_.add_fill(&invalid, graph_, nullptr, 0, &params));
  EXPECT_EQ(hipErrorInvalidValue, api_.set_fill(fill, &params));
  ASSERT_EQ(hipSuccess, api_.set_enabled(executable_, fill, 0));
  EXPECT_EQ(hipErrorInvalidValue,
            api_.set_executable_fill(executable_, fill, &params));
  ASSERT_EQ(hipSuccess, api_.set_enabled(executable_, fill, 1));
  // A pointer in the padding must still classify as an allocation. Falling
  // through to the pageable host path would accept this one-byte copy.
  EXPECT_EQ(hipErrorInvalidValue,
            api_.add_copy_1d(&invalid, graph_, nullptr, 0, destination_.data(),
                             bytes + 3, 1, hipMemcpyDefault));
  EXPECT_EQ(
      hipErrorInvalidValue,
      api_.set_copy(copy, destination_.data(), bytes + 1, 3, hipMemcpyDefault));
  EXPECT_EQ(hipErrorInvalidValue,
            api_.set_executable_copy(executable_, copy, destination_.data(),
                                     bytes, 4, hipMemcpyDefault));

  ASSERT_EQ(hipSuccess,
            api_.begin_capture(stream_, hipStreamCaptureModeGlobal));
  EXPECT_EQ(hipErrorInvalidValue, api_.fill_async(bytes + 1, 0, 3, stream_));
  EXPECT_EQ(hipErrorInvalidValue, api_.fill_word_async(bytes, 0, 1, stream_));
  EXPECT_EQ(hipErrorInvalidValue,
            api_.fill_2d_async(bytes, 3, 0, 1, 2, stream_));
  EXPECT_EQ(hipErrorInvalidValue, api_.copy_async(bytes + 1, source_.data(), 3,
                                                  hipMemcpyDefault, stream_));
  const hipMemcpy3DParms outside = {
      .srcPos = {0, 1, 0},
      .srcPtr = {bytes, 64, 64, 2},
      .dstPtr = {destination_.data(), 3, 3, 1},
      .extent = {3, 1, 1},
      .kind = hipMemcpyDefault,
  };
  EXPECT_EQ(hipErrorInvalidValue, api_.copy_3d_async(&outside, stream_));
  EXPECT_EQ(hipSuccess, api_.fill_async(bytes, 0x55, 3, stream_));
  ASSERT_EQ(hipSuccess, api_.end_capture(stream_, &clone_));
  size_t node_count = 0;
  ASSERT_EQ(hipSuccess, api_.get_nodes(clone_, nullptr, &node_count));
  EXPECT_EQ(1u, node_count);
  ASSERT_EQ(hipSuccess, api_.instantiate(&sibling_, clone_, 0));
  Replay(sibling_);
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_EQ(hipSuccess,
            api_.copy(destination_.data(), bytes, size, hipMemcpyDefault));
  EXPECT_EQ(0x55, destination_[2]);
  Replay();
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_EQ(0xAB, destination_[0]);
  EXPECT_EQ(0xAB, destination_[1]);
  EXPECT_EQ(0x55, destination_[2]);
}

TEST_F(HipGraphMemoryApiTest, CopyAdmissionChecksUsefulRowsBeforeMutation) {
  ASSERT_EQ(hipSuccess, api_.allocate(&device_, source_.size()));
  auto* bytes = static_cast<uint8_t*>(device_);
  hipMemcpy3DParms columns = {
      .srcPtr = {bytes, 16, 16, 4},
      .dstPos = {4, 0, 0},
      .dstPtr = {bytes, 16, 16, 4},
      .extent = {4, 4, 1},
      .kind = hipMemcpyDefault,
  };
  hipGraphNode_t node = nullptr;
  ASSERT_EQ(hipSuccess, api_.add_copy(&node, graph_, nullptr, 0, &columns));
  ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));
  ASSERT_EQ(hipSuccess,
            api_.set_executable_copy_3d(executable_, node, &columns));
  ASSERT_EQ(hipSuccess, api_.set_enabled(executable_, node, 0));
  hipGraphNode_t invalid = nullptr;
  EXPECT_EQ(hipErrorInvalidValue,
            api_.add_copy_1d(&invalid, graph_, nullptr, 0, bytes + 16, bytes,
                             17, hipMemcpyDefault));
  EXPECT_EQ(hipErrorInvalidValue,
            api_.set_copy(node, bytes + 16, bytes, 17, hipMemcpyDefault));
  EXPECT_EQ(hipErrorInvalidValue,
            api_.set_executable_copy(executable_, node, bytes + 16, bytes, 17,
                                     hipMemcpyDefault));
  hipMemcpy3DParms overlap = columns;
  overlap.dstPos.x = 3;
  EXPECT_EQ(hipErrorInvalidValue,
            api_.add_copy(&invalid, graph_, nullptr, 0, &overlap));
  EXPECT_EQ(hipErrorInvalidValue,
            api_.set_executable_copy_3d(executable_, node, &overlap));
  ASSERT_EQ(hipSuccess, api_.set_enabled(executable_, node, 1));

  ASSERT_EQ(hipSuccess,
            api_.begin_capture(stream_, hipStreamCaptureModeGlobal));
  EXPECT_EQ(hipErrorInvalidValue,
            api_.copy_async(bytes + 16, bytes, 17, hipMemcpyDefault, stream_));
  EXPECT_EQ(hipErrorInvalidValue, api_.copy_3d_async(&overlap, stream_));
  ASSERT_EQ(hipSuccess, api_.copy_3d_async(&columns, stream_));
  ASSERT_EQ(hipSuccess, api_.end_capture(stream_, &clone_));
  ASSERT_EQ(hipSuccess, api_.instantiate(&sibling_, clone_, 0));
  for (size_t i = 0; i < source_.size(); ++i) {
    source_[i] = static_cast<uint8_t>(i);
  }
  auto expected = source_;
  for (size_t row = 0; row < 4; ++row) {
    std::copy_n(&source_[row * 16], 4, &expected[row * 16 + 4]);
  }
  for (hipGraphExec_t exec : {executable_, sibling_}) {
    ASSERT_EQ(hipSuccess, api_.copy(bytes, source_.data(), source_.size(),
                                    hipMemcpyDefault));
    Replay(exec);
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_EQ(hipSuccess, api_.copy(destination_.data(), bytes,
                                    destination_.size(), hipMemcpyDefault));
    EXPECT_EQ(expected, destination_);
  }
}

TEST_F(HipGraphMemoryApiTest, UnusedPitchDoesNotLimitAContiguousCopy) {
  hipMemcpy3DParms params = {
      .srcPtr = {source_.data(), INT_MAX, 4, 1},
      .dstPtr = {destination_.data(), INT_MAX, 4, 1},
      .extent = {4, 1, 1},
      .kind = hipMemcpyHostToHost,
  };
  hipGraphNode_t node = nullptr;
  ASSERT_EQ(hipSuccess, api_.add_copy(&node, graph_, nullptr, 0, &params));
  ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));
  ASSERT_EQ(hipSuccess, api_.get_copy(node, &params));
  EXPECT_EQ(params.srcPtr.pitch, static_cast<size_t>(INT_MAX));
  ASSERT_EQ(hipSuccess,
            api_.set_executable_copy_3d(executable_, node, &params));
  source_.fill(31);
  Replay();
  EXPECT_EQ(destination_[3], 31);
  EXPECT_EQ(destination_[4], 0);
}

TEST_F(HipGraphMemoryApiTest, DeviceOperationsRespectRequestedSize) {
  ASSERT_EQ(hipSuccess, api_.allocate(&device_, 3));
  CheckThreeByteAllocation(device_);
}

TEST_F(HipGraphMemoryApiTest, ReusedPoolAllocationPublishesNewSize) {
  ASSERT_EQ(hipSuccess, api_.allocate_async(&device_, 7, stream_));
  HoldStreamAtGate();
  ASSERT_FALSE(HasFatalFailure());
  const auto previous = device_;
  ASSERT_EQ(hipSuccess, api_.free_async(device_, stream_));
  device_ = nullptr;
  ASSERT_EQ(hipSuccess, api_.allocate_async(&device_, 3, stream_));
  EXPECT_EQ(previous, device_);
  ReleaseStreamGate();
  ASSERT_EQ(hipSuccess, api_.stream_synchronize(stream_));
  CheckThreeByteAllocation(device_);
}

TEST_F(HipGraphMemoryApiTest, ManagedOperationsRespectRequestedSize) {
  ASSERT_EQ(hipSuccess, api_.allocate_managed(&device_, 3, hipMemAttachGlobal));
  CheckThreeByteAllocation(device_);
}

TEST_F(HipGraphMemoryApiTest, PinnedOperationsRespectRequestedSize) {
  ASSERT_EQ(hipSuccess,
            api_.allocate_host(&host_buffers_[0], 3, hipHostAllocDefault));
  hipGraphNode_t invalid = nullptr;
  EXPECT_EQ(hipErrorInvalidValue,
            api_.add_copy_1d(&invalid, graph_, nullptr, 0, host_buffers_[0],
                             source_.data(), 4, hipMemcpyHostToHost));
  CheckThreeByteAllocation(host_buffers_[0]);
}

void HipGraphMemoryApiTest::CheckPendingUserObject(Replacement replacement) {
  hipGraphNode_t child = nullptr;
  hipGraph_t leaf = graph_;
  if (replacement != Replacement::kRoot) {
    ASSERT_EQ(hipSuccess, api_.graph_create(&clone_, 0));
    ASSERT_EQ(hipSuccess, api_.add_child(&child, graph_, nullptr, 0, clone_));
    ASSERT_EQ(hipSuccess, api_.get_child(child, &leaf));
    ASSERT_EQ(hipSuccess, api_.graph_destroy(clone_));
    clone_ = nullptr;
  }
  hipGraphNode_t use = nullptr;
  hipHostNodeParams host = {.fn = Increment, .userData = &callbacks_[0]};
  ASSERT_EQ(hipSuccess, api_.add_host(&use, leaf, nullptr, 0, &host));
  ASSERT_EQ(hipSuccess, api_.graph_clone(&clone_, graph_));

  // Only the original template and its executable own the object. The
  // destructor records the number of uses without freeing their storage.
  hipUserObject_t object = nullptr;
  ASSERT_EQ(hipSuccess, api_.create_object(
                            &object, this,
                            +[](void* data) {
                              auto* test =
                                  static_cast<HipGraphMemoryApiTest*>(data);
                              test->callbacks_[1] = test->callbacks_[0];
                              ++test->callbacks_[2];
                              test->object_destroyed_.release();
                            },
                            2, hipUserObjectNoDestructorSync));
  ASSERT_EQ(hipSuccess,
            api_.retain_object(leaf, object, 2, hipGraphUserObjectMove));
  ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));
  ASSERT_EQ(hipSuccess,
            api_.stream_create(&other_stream_, hipStreamNonBlocking));
  HoldStreamAtGate();
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_EQ(hipSuccess, api_.launch(executable_, stream_));
  ASSERT_EQ(hipSuccess, api_.launch(executable_, other_stream_));

  hipGraphNode_t error_node = nullptr;
  hipGraphExecUpdateResult result;
  hipGraphNode_t extra = nullptr;
  ASSERT_EQ(hipSuccess, api_.add_empty(&extra, clone_, nullptr, 0));
  EXPECT_EQ(hipErrorGraphExecUpdateFailure,
            api_.update_executable(executable_, clone_, &error_node, &result));
  EXPECT_EQ(hipGraphExecUpdateErrorTopologyChanged, result);
  ASSERT_EQ(hipSuccess, api_.destroy_node(extra));
  if (replacement == Replacement::kChildSetter) {
    hipGraphNode_t new_child = nullptr;
    ASSERT_EQ(hipSuccess, api_.find_clone_node(&new_child, child, clone_));
    hipGraphNodeParams params = {.type = hipGraphNodeTypeGraph};
    ASSERT_EQ(hipSuccess, api_.get_child(new_child, &params.graph.graph));
    ASSERT_EQ(hipSuccess,
              api_.set_executable_node(executable_, child, &params));
  } else {
    ASSERT_EQ(hipSuccess, api_.update_executable(executable_, clone_,
                                                 &error_node, &result));
    EXPECT_EQ(hipGraphExecUpdateSuccess, result);
  }
  ASSERT_EQ(hipSuccess, api_.graph_destroy(graph_));
  graph_ = nullptr;
  if (child) {
    hipGraph_t expired = nullptr;
    EXPECT_EQ(hipErrorInvalidValue, api_.get_child(child, &expired));
    EXPECT_EQ(hipErrorInvalidValue, api_.graph_clone(&expired, leaf));
  }
  EXPECT_EQ(hipErrorNotReady, api_.stream_query(other_stream_));
  ReleaseStreamGate();

  // No more submissions, public handle destruction, or synchronization
  // should be needed to retire either launch's ownership.
  object_destroyed_.acquire();
  EXPECT_EQ(2, callbacks_[1]);
  EXPECT_EQ(1, callbacks_[2]);
}

TEST_F(HipGraphMemoryApiTest, PendingRootRetainsUserObjects) {
  CheckPendingUserObject(Replacement::kRoot);
}

TEST_F(HipGraphMemoryApiTest, PendingNestedGraphRetainsUserObjects) {
  CheckPendingUserObject(Replacement::kNested);
}

TEST_F(HipGraphMemoryApiTest, PendingChildReplacementRetainsUserObjects) {
  CheckPendingUserObject(Replacement::kChildSetter);
}

TEST_F(HipGraphMemoryApiTest, UnlaunchedReplacementReleasesUserObjects) {
  hipGraphNode_t node = nullptr;
  hipHostNodeParams host = {.fn = Increment, .userData = &callbacks_[0]};
  ASSERT_EQ(hipSuccess, api_.add_host(&node, graph_, nullptr, 0, &host));
  ASSERT_EQ(hipSuccess, api_.graph_clone(&clone_, graph_));
  hipUserObject_t object = nullptr;
  ASSERT_EQ(hipSuccess, api_.create_object(&object, &callbacks_[1], Increment,
                                           1, hipUserObjectNoDestructorSync));
  ASSERT_EQ(hipSuccess,
            api_.retain_object(clone_, object, 1, hipGraphUserObjectMove));
  ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));
  HoldStreamAtGate();
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_EQ(hipSuccess, api_.launch(executable_, stream_));

  hipGraphNode_t error_node = nullptr;
  hipGraphExecUpdateResult result;
  ASSERT_EQ(hipSuccess,
            api_.update_executable(executable_, clone_, &error_node, &result));
  ASSERT_EQ(hipSuccess, api_.graph_destroy(clone_));
  clone_ = nullptr;
  EXPECT_EQ(0, callbacks_[1]);
  ASSERT_EQ(hipSuccess,
            api_.update_executable(executable_, graph_, &error_node, &result));
  EXPECT_EQ(1, callbacks_[1]);
  EXPECT_EQ(hipErrorNotReady, api_.stream_query(stream_));
  ReleaseStreamGate();
}

}  // namespace hrx::hip::testing
