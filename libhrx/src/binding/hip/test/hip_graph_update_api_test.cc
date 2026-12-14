// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hip_graph_memory_test.h"

namespace hrx::hip::testing {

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
