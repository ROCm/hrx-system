// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <cstdint>
#include <cstring>

#include "hip_graph_memory_test.h"
#include "iree/testing/gtest.h"

namespace {

using hrx::hip::testing::HipGraphMemoryApiTest;

TEST_F(HipGraphMemoryApiTest, AttributedVolumesPreserveElementsAndPadding) {
  const auto allocate =
      dso_.Resolve<decltype(&hipMalloc3DArray)>("hipMalloc3DArray");
  const auto copy = dso_.Resolve<decltype(&hipMemcpy3DWithAttributesAsync)>(
      "hipMemcpy3DWithAttributesAsync");
  const auto batch =
      dso_.Resolve<decltype(&hipMemcpy3DBatchAsync)>("hipMemcpy3DBatchAsync");
  ASSERT_TRUE(allocate && copy && batch);
  const hipChannelFormatDesc format = {
      .x = 16,
      .f = hipChannelFormatKindUnsigned,
  };
  ASSERT_EQ(hipSuccess, allocate(&array_, &format, {4, 4, 2}, hipArrayDefault));
  ASSERT_EQ(hipSuccess, api_.allocate_host(&host_buffers_[0], source_.size(),
                                           hipHostMallocDefault));
  const auto pitched = [](void* data, size_t width, size_t height) {
    hipMemcpy3DOperand pointer = {.type = hipMemcpyOperandTypePointer};
    pointer.op.ptr = {.ptr = data, .rowLength = width, .layerHeight = height};
    return pointer;
  };
  hipMemcpy3DBatchOp upload = {
      .src = pitched(host_buffers_[0], 4, 3),
      .dst =
          {
              .type = hipMemcpyOperandTypeArray,
              .op = {.array = {.array = array_, .offset = {1, 1, 0}}},
          },
      .extent = {2, 2, 2},
      .srcAccessOrder = hipMemcpySrcAccessOrderStream,
      .flags = hipMemcpyFlagExtPreferCE,
  };
  hipMemcpy3DBatchOp download = {
      .src = upload.dst,
      .dst = pitched(destination_.data(), 3, 4),
      .extent = upload.extent,
      .srcAccessOrder = hipMemcpySrcAccessOrderStream,
      .flags = hipMemcpyFlagPreferOverlapWithCompute,
  };
  hipMemcpy3DBatchOp downloads[] = {download, download};
  downloads[1].dst.op.ptr.ptr = observed_.data();
  for (bool capture : {false, true}) {
    SCOPED_TRACE(capture);
    std::memcpy(host_buffers_[0], source_.data(), source_.size());
    destination_.fill(0xcd);
    observed_ = destination_;
    auto expected = destination_;
    if (capture) {
      ASSERT_EQ(hipSuccess,
                api_.begin_capture_to_graph(stream_, graph_, nullptr, nullptr,
                                            0, hipStreamCaptureModeGlobal));
    }
    EXPECT_EQ(hipSuccess, copy(&upload, 0, stream_));
    size_t failure = 0;
    downloads[1].dst.op.ptr.rowLength = SIZE_MAX;
    EXPECT_EQ(hipErrorInvalidValue, batch(2, downloads, &failure, 0, stream_));
    EXPECT_EQ(1u, failure);
    EXPECT_EQ(expected, destination_);
    downloads[1].dst.op.ptr.rowLength = 3;
    EXPECT_EQ(hipSuccess, batch(2, downloads, &failure, 0, stream_));
    EXPECT_EQ(SIZE_MAX, failure);
    if (capture) {
      hipGraph_t captured = nullptr;
      ASSERT_EQ(hipSuccess, api_.end_capture(stream_, &captured));
      ASSERT_EQ(graph_, captured);
      size_t count = 0;
      ASSERT_EQ(hipSuccess, api_.get_nodes(graph_, nullptr, &count));
      ASSERT_EQ(3u, count);
      std::array<hipGraphNode_t, 3> nodes;
      ASSERT_EQ(hipSuccess, api_.get_nodes(graph_, nodes.data(), &count));
      for (auto node : nodes) {
        hipMemcpy3DParms params;
        ASSERT_EQ(hipSuccess, api_.get_copy(node, &params));
        EXPECT_EQ(2u, params.extent.width);
        EXPECT_EQ(array_, params.srcArray ? params.srcArray : params.dstArray);
        EXPECT_EQ(1u, params.srcArray ? params.srcPos.x : params.dstPos.x);
        EXPECT_EQ(params.srcArray ? 6u : 8u,
                  params.srcArray ? params.dstPtr.pitch : params.srcPtr.pitch);
      }
      ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));
      std::memcpy(host_buffers_[0], replacement_.data(), replacement_.size());
      ASSERT_EQ(hipSuccess, api_.launch(executable_, stream_));
    }
    ASSERT_EQ(hipSuccess, api_.stream_synchronize(stream_));
    const auto& input = capture ? replacement_ : source_;
    for (size_t layer = 0; layer < 2; ++layer) {
      for (size_t row = 0; row < 2; ++row) {
        std::memcpy(&expected[layer * 24 + row * 6],
                    &input[layer * 24 + row * 8], 4);
      }
    }
    EXPECT_EQ(expected, destination_);
    EXPECT_EQ(expected, observed_);
  }
}

TEST_F(HipGraphMemoryApiTest,
       AttributedCaptureRejectsTransientAndExtendedCopies) {
  const auto copy = dso_.Resolve<decltype(&hipMemcpyWithAttributesAsync)>(
      "hipMemcpyWithAttributesAsync");
  const auto extended =
      dso_.Resolve<decltype(&hipExtMemcpyBatchAsync)>("hipExtMemcpyBatchAsync");
  ASSERT_TRUE(copy && extended);
  ASSERT_EQ(hipSuccess, api_.allocate(&device_, source_.size()));
  void* source = source_.data();
  size_t length = source_.size();
  hipMemcpyAttributes attr = {
      .srcAccessOrder = hipMemcpySrcAccessOrderDuringApiCall,
  };
  for (bool transient : {false, true}) {
    SCOPED_TRACE(transient);
    ASSERT_EQ(hipSuccess,
              api_.begin_capture(stream_, hipStreamCaptureModeGlobal));
    EXPECT_EQ(hipErrorStreamCaptureUnsupported,
              transient ? copy(device_, source, length, &attr, stream_)
                        : extended(&device_, &source, &length, nullptr, nullptr,
                                   nullptr, 1, nullptr, nullptr, 0, stream_));
    EXPECT_EQ(hipErrorStreamCaptureInvalidated,
              copy(device_, source, length, &attr, stream_));
    hipGraph_t captured = nullptr;
    EXPECT_EQ(hipErrorStreamCaptureInvalidated,
              api_.end_capture(stream_, &captured));
    EXPECT_EQ(nullptr, captured);
  }
}

TEST_F(HipGraphMemoryApiTest, PendingCopiesCanSwitchPinnedAndPageableBuffers) {
  ASSERT_EQ(hipSuccess, api_.allocate(&device_, source_.size()));
  for (auto& buffer : host_buffers_) {
    ASSERT_EQ(hipSuccess, api_.allocate_host(&buffer, source_.size(),
                                             hipHostMallocDefault));
  }
  std::memcpy(host_buffers_[0], source_.data(), source_.size());
  hipMemcpy3DParms upload = {
      .srcPtr = {host_buffers_[0], 8, 8, 4},
      .dstPtr = {device_, 8, 8, 4},
      .extent = {4, 2, 2},
      .kind = hipMemcpyHostToDevice,
  };
  hipMemcpy3DParms download = {
      .srcPtr = upload.dstPtr,
      .dstPtr = {host_buffers_[1], 8, 8, 4},
      .extent = upload.extent,
      .kind = hipMemcpyDeviceToHost,
  };
  hipGraphNode_t upload_node = nullptr;
  hipGraphNode_t download_node = nullptr;
  ASSERT_EQ(hipSuccess,
            api_.add_copy(&upload_node, graph_, nullptr, 0, &upload));
  ASSERT_EQ(hipSuccess,
            api_.add_copy(&download_node, graph_, &upload_node, 1, &download));
  ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));

  // Switch both sides while the previous recording is still in use. Switching
  // back a second time also exercises reactivation of the staging helpers.
  for (int edit = 0; edit < 6; ++edit) {
    SCOPED_TRACE(edit);
    const bool registered = edit % 2 == 0;
    const auto& input = registered ? source_ : replacement_;
    auto* output = static_cast<uint8_t*>(download.dstPtr.ptr);
    std::memset(output, 0xCD, source_.size());
    HoldStreamAtGate();
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_EQ(hipSuccess, api_.launch(executable_, stream_));

    upload.srcPtr.ptr = registered ? replacement_.data() : host_buffers_[0];
    download.dstPtr.ptr = registered ? destination_.data() : host_buffers_[1];
    if (edit < 4) {
      ASSERT_EQ(hipSuccess,
                api_.set_executable_copy_3d(executable_, upload_node, &upload));
      ASSERT_EQ(hipSuccess, api_.set_executable_copy_3d(
                                executable_, download_node, &download));
    } else {
      // The compact staging pitch changes on both sides. The public
      // transfer, including both original slice pitches, stays the same.
      ASSERT_EQ(hipSuccess, api_.graph_create(&clone_, 0));
      hipGraphNode_t new_upload = nullptr;
      hipGraphNode_t new_download = nullptr;
      ASSERT_EQ(hipSuccess,
                api_.add_copy(&new_upload, clone_, nullptr, 0, &upload));
      ASSERT_EQ(hipSuccess, api_.add_copy(&new_download, clone_, &new_upload, 1,
                                          &download));
      ASSERT_NO_FATAL_FAILURE(CheckUpdate(executable_, clone_));
      ASSERT_EQ(hipSuccess, api_.graph_destroy(clone_));
      clone_ = nullptr;
    }
    hipMemcpy3DParms invalid = upload;
    invalid.dstPtr.pitch = 1;
    EXPECT_EQ(hipErrorInvalidValue,
              api_.set_executable_copy_3d(executable_, upload_node, &invalid));

    ReleaseStreamGate();
    ASSERT_EQ(hipSuccess, api_.stream_synchronize(stream_));
    for (size_t i = 0; i < source_.size(); ++i) {
      const bool copied = (i % 32) < 16 && (i % 8) < 4;
      EXPECT_EQ(copied ? input[i] : 0xCD, output[i]) << i;
    }
  }
  hipMemcpy3DParms queried = {};
  ASSERT_EQ(hipSuccess, api_.get_copy(upload_node, &queried));
  EXPECT_EQ(host_buffers_[0], queried.srcPtr.ptr);
  ASSERT_EQ(hipSuccess, api_.get_copy(download_node, &queried));
  EXPECT_EQ(host_buffers_[1], queried.dstPtr.ptr);
}

TEST_F(HipGraphMemoryApiTest, FillGeometrySurvivesCloneAndParameterUpdates) {
  ASSERT_EQ(hipSuccess, api_.allocate(&device_, source_.size()));
  hipMemsetParams params = {
      .dst = static_cast<uint8_t*>(device_) + 4,
      .elementSize = 1,
      .height = 3,
      .pitch = 16,
      .value = 0x7953A216u,
      .width = 2,
  };
  hipGraphNode_t node = nullptr;
  ASSERT_EQ(hipSuccess, api_.add_fill(&node, graph_, nullptr, 0, &params));
  const auto check = [&]() {
    source_.fill(0xCD);
    ASSERT_EQ(hipSuccess, api_.copy(device_, source_.data(), source_.size(),
                                    hipMemcpyHostToDevice));
    Replay();
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_EQ(hipSuccess,
              api_.copy(destination_.data(), device_, destination_.size(),
                        hipMemcpyDeviceToHost));
    auto expected = source_;
    const size_t width = params.width * params.elementSize;
    const size_t pitch = params.pitch ? params.pitch : width;
    const auto* pattern = reinterpret_cast<const uint8_t*>(&params.value);
    for (size_t y = 0; y < params.height; ++y) {
      for (size_t x = 0; x < width; ++x) {
        expected[4 + y * pitch + x] = pattern[x % params.elementSize];
      }
    }
    EXPECT_EQ(destination_, expected);
  };
  for (unsigned int pattern_size : {1u, 2u, 4u}) {
    for (size_t pitch : {size_t{0}, size_t{16}}) {
      SCOPED_TRACE(pattern_size);
      SCOPED_TRACE(pitch);
      params.elementSize = pattern_size;
      params.pitch = pitch;
      params.value = 0x7953A216u;
      ASSERT_EQ(hipSuccess, api_.set_fill(node, &params));
      ASSERT_EQ(hipSuccess, api_.graph_clone(&clone_, graph_));
      hipGraphNode_t clone_node = nullptr;
      ASSERT_EQ(hipSuccess, api_.find_clone_node(&clone_node, node, clone_));
      hipMemsetParams observed = {};
      ASSERT_EQ(hipSuccess, api_.get_fill(clone_node, &observed));
      EXPECT_EQ(observed.dst, params.dst);
      EXPECT_EQ(observed.elementSize, params.elementSize);
      EXPECT_EQ(observed.height, params.height);
      EXPECT_EQ(observed.pitch, params.pitch);
      EXPECT_EQ(observed.width, params.width);
      EXPECT_EQ(observed.value, params.value);
      ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, clone_, 0));
      check();
      ASSERT_FALSE(HasFatalFailure());
      params.value = 0x12CA9386u;
      ASSERT_EQ(hipSuccess,
                api_.set_executable_fill(executable_, clone_node, &params));
      check();
      ASSERT_FALSE(HasFatalFailure());
      params.value = 0x8537AB24u;
      ASSERT_EQ(hipSuccess, api_.set_fill(clone_node, &params));
      hipGraphNode_t error_node = nullptr;
      hipGraphExecUpdateResult result = hipGraphExecUpdateError;
      ASSERT_EQ(hipSuccess, api_.update_executable(executable_, clone_,
                                                   &error_node, &result));
      EXPECT_EQ(result, hipGraphExecUpdateSuccess);
      EXPECT_EQ(error_node, nullptr);
      check();
      ASSERT_FALSE(HasFatalFailure());
      ASSERT_EQ(hipSuccess, api_.executable_destroy(executable_));
      executable_ = nullptr;
      ASSERT_EQ(hipSuccess, api_.graph_destroy(clone_));
      clone_ = nullptr;
    }
  }
}

TEST_F(HipGraphMemoryApiTest,
       FillRejectsMisalignedRowsAndRetainsValidParameters) {
  ASSERT_EQ(hipSuccess, api_.allocate(&device_, source_.size()));
  hipMemsetParams params = {
      .dst = device_,
      .elementSize = 4,
      .height = 3,
      .pitch = 16,
      .value = 0x3514AB29u,
      .width = 2,
  };
  hipGraphNode_t node = nullptr;
  ASSERT_EQ(hipSuccess, api_.add_fill(&node, graph_, nullptr, 0, &params));
  for (bool misalign_origin : {false, true}) {
    auto invalid = params;
    if (misalign_origin) {
      invalid.dst = static_cast<uint8_t*>(device_) + 1;
    } else {
      // The whole span is pattern-aligned, but its middle row is not.
      invalid.pitch = 10;
    }
    hipGraphNode_t rejected = nullptr;
    EXPECT_EQ(hipErrorInvalidValue,
              api_.add_fill(&rejected, graph_, nullptr, 0, &invalid));
    EXPECT_EQ(hipErrorInvalidValue, api_.set_fill(node, &invalid));
  }
  hipMemsetParams observed = {};
  ASSERT_EQ(hipSuccess, api_.get_fill(node, &observed));
  EXPECT_EQ(observed.dst, params.dst);
  EXPECT_EQ(observed.pitch, params.pitch);
  size_t count = 0;
  ASSERT_EQ(hipSuccess, api_.get_nodes(graph_, nullptr, &count));
  EXPECT_EQ(count, 1u);
}

TEST_F(HipGraphMemoryApiTest, CapturedPitchedFillLeavesPaddingUntouched) {
  const auto fill16 =
      dso_.Resolve<decltype(&hipMemsetD2D16Async)>("hipMemsetD2D16Async");
  ASSERT_NE(nullptr, fill16);
  ASSERT_EQ(hipSuccess, api_.allocate(&device_, source_.size()));
  ASSERT_EQ(hipSuccess,
            api_.begin_capture_to_graph(stream_, graph_, nullptr, nullptr, 0,
                                        hipStreamCaptureModeGlobal));
  EXPECT_EQ(hipSuccess, api_.fill_2d_async(static_cast<uint8_t*>(device_) + 3,
                                           13, 0xA5, 7, 3, stream_));
  // A typed rectangle also records a single node containing every row.
  const uint16_t pattern = 0x4578;
  EXPECT_EQ(hipSuccess, fill16(static_cast<uint8_t*>(device_) + 40, 8, pattern,
                               4, 3, stream_));
  hipGraph_t captured = nullptr;
  ASSERT_EQ(hipSuccess, api_.end_capture(stream_, &captured));
  ASSERT_EQ(captured, graph_);
  size_t count = 0;
  ASSERT_EQ(hipSuccess, api_.get_nodes(graph_, nullptr, &count));
  ASSERT_EQ(count, 2u);
  ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));
  for (int iteration = 0; iteration < 2; ++iteration) {
    source_.fill(0x35);
    ASSERT_EQ(hipSuccess, api_.copy(device_, source_.data(), source_.size(),
                                    hipMemcpyHostToDevice));
    Replay();
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_EQ(hipSuccess,
              api_.copy(destination_.data(), device_, destination_.size(),
                        hipMemcpyDeviceToHost));
    auto expected = source_;
    for (size_t y = 0; y < 3; ++y) {
      for (size_t x = 0; x < 7; ++x) {
        expected[3 + y * 13 + x] = 0xA5;
      }
      for (size_t x = 0; x < 4; x += sizeof(pattern)) {
        std::memcpy(&expected[40 + y * 8 + x], &pattern, sizeof(pattern));
      }
    }
    EXPECT_EQ(destination_, expected);
  }
}

TEST_F(HipGraphMemoryApiTest, ImmediateFillsPreserveRowAndSlicePadding) {
  ASSERT_EQ(hipSuccess, api_.allocate(&device_, source_.size()));
  for (bool volume : {false, true}) {
    SCOPED_TRACE(volume);
    source_.fill(0xCD);
    EXPECT_EQ(hipSuccess,
              api_.copy_async(device_, source_.data(), source_.size(),
                              hipMemcpyHostToDevice, stream_));
    if (volume) {
      const hipPitchedPtr target = {static_cast<uint8_t*>(device_) + 3, 7, 7,
                                    3};
      EXPECT_EQ(hipSuccess,
                api_.fill_3d_async(target, 0xA5, {3, 2, 2}, stream_));
    } else {
      EXPECT_EQ(hipSuccess,
                api_.fill_2d_async(static_cast<uint8_t*>(device_) + 3, 13, 0xA5,
                                   7, 3, stream_));
    }
    EXPECT_EQ(hipSuccess,
              api_.copy_async(destination_.data(), device_, destination_.size(),
                              hipMemcpyDeviceToHost, stream_));
    ASSERT_EQ(hipSuccess, api_.stream_synchronize(stream_));
    auto expected = source_;
    for (size_t slice = 0; slice < (volume ? 2u : 1u); ++slice) {
      for (size_t row = 0; row < (volume ? 2u : 3u); ++row) {
        for (size_t column = 0; column < (volume ? 3u : 7u); ++column) {
          expected[3 + slice * 21 + row * (volume ? 7 : 13) + column] = 0xA5;
        }
      }
    }
    EXPECT_EQ(destination_, expected);
  }
}

TEST_F(HipGraphMemoryApiTest, CapturedVolumeFillPreservesPublicSliceNodes) {
  ASSERT_EQ(hipSuccess, api_.allocate(&device_, source_.size()));
  ASSERT_EQ(hipSuccess,
            api_.begin_capture_to_graph(stream_, graph_, nullptr, nullptr, 0,
                                        hipStreamCaptureModeGlobal));
  const hipPitchedPtr target = {static_cast<uint8_t*>(device_) + 3, 7, 7, 3};
  EXPECT_EQ(hipSuccess, api_.fill_3d_async(target, 0xA5, {3, 2, 2}, stream_));
  hipGraph_t captured = nullptr;
  ASSERT_EQ(hipSuccess, api_.end_capture(stream_, &captured));
  ASSERT_EQ(captured, graph_);
  std::array<hipGraphNode_t, 2> nodes = {};
  size_t count = nodes.size();
  ASSERT_EQ(hipSuccess, api_.get_nodes(graph_, nodes.data(), &count));
  ASSERT_EQ(count, nodes.size());
  for (auto node : nodes) {
    hipMemsetParams params = {};
    ASSERT_EQ(hipSuccess, api_.get_fill(node, &params));
    EXPECT_EQ(params.width, 3u);
    EXPECT_EQ(params.height, 2u);
    EXPECT_EQ(params.pitch, 7u);
    EXPECT_TRUE(params.dst == target.ptr ||
                params.dst == static_cast<uint8_t*>(target.ptr) + 21);
  }
  ASSERT_EQ(hipSuccess, api_.instantiate(&executable_, graph_, 0));
  for (int iteration = 0; iteration < 2; ++iteration) {
    source_.fill(0x35);
    ASSERT_EQ(hipSuccess, api_.copy(device_, source_.data(), source_.size(),
                                    hipMemcpyHostToDevice));
    Replay();
    ASSERT_FALSE(HasFatalFailure());
    ASSERT_EQ(hipSuccess,
              api_.copy(destination_.data(), device_, destination_.size(),
                        hipMemcpyDeviceToHost));
    auto expected = source_;
    for (size_t slice = 0; slice < 2; ++slice) {
      for (size_t row = 0; row < 2; ++row) {
        for (size_t column = 0; column < 3; ++column) {
          expected[3 + slice * 21 + row * 7 + column] = 0xA5;
        }
      }
    }
    EXPECT_EQ(destination_, expected);
  }
}

}  // namespace
