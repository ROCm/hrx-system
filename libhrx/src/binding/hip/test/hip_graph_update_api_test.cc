// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <climits>

#include "hip_graph_memory_test.h"

namespace hrx::hip::testing {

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
