// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/parameter/weights_test_base.h"

namespace loom_runtime::testing {

class WeightLayoutTest : public WeightsTest {};

TEST_P(WeightLayoutTest, DeviceEvictionRetainsSharedHostParameters) {
  IREE_ASSERT_OK(Compile(0, "layout_parts"));
  IREE_ASSERT_OK(Compile(1, "layout_whole"));
  const loom_runtime_weight_root_t shared[] = {Root(0, 0), Root(1, 0)};
  auto** host_plan = &plans_[plan_count_++];
  auto* workspace = loom_runtime_pool_workspace(storage_owner_);
  IREE_ASSERT_OK(LoadStorage(workspace, [&](loom_runtime_storage_load_t* load) {
    IREE_RETURN_IF_ERROR(loom_runtime_parameter_allocate_roots(
        device_owner_, storage_owner_, /*host_local=*/true, nullptr,
        &load->bindings, 0, 2, shared, host_allocator_, host_plan));
    EXPECT_EQ(buffers_[0][0], nullptr);
    EXPECT_EQ(buffers_[1][0], nullptr);
    IREE_RETURN_IF_ERROR(Prepare(*host_plan, {path_.path()}));
    const auto device_root = Root(0, 1);
    IREE_RETURN_IF_ERROR(BindRoots(load, 0, 1, &device_root));
    IREE_RETURN_IF_ERROR(Prepare(plans_[1], {path_.path()}));
    return AcquireFixed(load);
  }));
  IREE_ASSERT_OK(Register(0, 0, 2));
  EXPECT_TRUE(iree_all_bits_set(iree_hal_buffer_memory_type(buffers_[0][0]),
                                IREE_HAL_MEMORY_TYPE_HOST_LOCAL));
  EXPECT_EQ(iree_hal_buffer_allocated_buffer(buffers_[0][0]),
            iree_hal_buffer_allocated_buffer(buffers_[1][0]));
  EXPECT_EQ(loom_runtime_residency_snapshot(residencies_[0]).host_bytes,
            kSlabBytes);
  ASSERT_NO_FATAL_FAILURE(RunPinned(0, 93));
  if (pool_) {
    // Device completion can precede retirement of the loader's captures.
    IREE_ASSERT_OK(loom_runtime_residency_await(residencies_[0]));
    bool complete = false;
    IREE_ASSERT_OK(
        loom_runtime_residency_deactivate(residencies_[0], &complete));
    IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool_));
    IREE_ASSERT_OK(
        loom_runtime_residency_deactivate(residencies_[0], &complete));
    ASSERT_TRUE(complete);
    auto state = loom_runtime_residency_snapshot(residencies_[0]);
    EXPECT_FALSE(state.active);
    EXPECT_EQ(state.host_bytes, kSlabBytes);
    EXPECT_EQ(state.memory.committed_bytes, 0u);
  }
  ASSERT_NO_FATAL_FAILURE(RunPinned(0, 93));
  EXPECT_EQ(loom_runtime_weights_activity(*host_plan).activations, 1u);
  EXPECT_EQ(loom_runtime_weights_activity(plans_[1]).activations,
            pool_ ? 2u : 1u);
}

TEST_P(WeightLayoutTest, ContainedRootBeforeWholeRootSharesPreparedStorage) {
  IREE_ASSERT_OK(Compile(0, "layout_parts"));
  IREE_ASSERT_OK(Compile(1, "layout_whole"));
  // The first stage consumes a small view of the later stage's root and an
  // independent tensor. Both parameter sets must remain distinct and complete.
  IREE_ASSERT_OK(Load(0, 2));
  EXPECT_EQ(loom_runtime_weights_parameter_count(plans_[0]), 4u);
  EXPECT_EQ(loom_runtime_weights_activity(plans_[0]).read_bytes, 4 * 32u);
  EXPECT_EQ(compilation_.commands, 4u);
  Run(0, 93);
  Run(1, 70);
}

TEST_P(WeightLayoutTest, SharedContainedRootsRetainOneOffsetView) {
  IREE_ASSERT_OK(Compile(0, "layout_tail"));
  IREE_ASSERT_OK(Compile(1, "layout_tail"));
  IREE_ASSERT_OK(Compile(2, "layout_whole"));
  // The initial identical group is a tail view of the later complete root.
  // Equal padded root extents must not hide the containment relationship.
  IREE_ASSERT_OK(Load(2, 3));
  EXPECT_EQ(buffers_[0][0], buffers_[1][0]);
  EXPECT_EQ(loom_runtime_weights_parameter_count(plans_[0]), 3u);
  EXPECT_EQ(loom_runtime_weights_activity(plans_[0]).read_bytes, 3 * 32u);
  Run(0, 90);
  Run(1, 90);
  Run(2, 70);
}

TEST_P(WeightLayoutTest, ExactFitCountsSharedKeysOncePerCheckpoint) {
  WriteCheckpoint(adapter_path_.path(), 100);
  IREE_ASSERT_OK(Compile(0, "layout_tail"));
  IREE_ASSERT_OK(Compile(1, "layout_tail"));
  IREE_ASSERT_OK(Compile(2, "layout_tail"));
  const loom_runtime_weight_root_t roots[] = {Root(0, 0), Root(1, 0),
                                              Root(2, 0)};
  const auto* fixed = loom_runtime_pool_fixed_source(storage_owner_);
  uint64_t cost = 0;
  iree_hal_memory_credit_t held = {};
  if (fixed) {
    const auto request = iree_hal_make_pool_reservation_request(
        roots[0].root.required_byte_length, roots[0].root.minimum_alignment);
    IREE_ASSERT_OK(iree_hal_slab_pool_query_allocation_cost(fixed->pool, 1,
                                                            &request, &cost));
    ASSERT_TRUE(iree_hal_memory_budget_try_reserve(
        fixed->budget, iree_hal_memory_budget_limit(fixed->budget) - 2 * cost,
        &held));
  }
  iree_status_t status = LoadStorage(
      loom_runtime_pool_workspace(storage_owner_),
      [&](loom_runtime_storage_load_t* load) {
        IREE_RETURN_IF_ERROR(BindRoots(load, 2, 2, roots));
        IREE_RETURN_IF_ERROR(BindRoots(load, 0, 1, &roots[2]));
        IREE_RETURN_IF_ERROR(Prepare(plans_[0], {path_.path()}));
        IREE_RETURN_IF_ERROR(Prepare(plans_[1], {adapter_path_.path()}));
        return AcquireFixed(load);
      });
  iree_hal_memory_credit_return(&held);
  IREE_ASSERT_OK(status);
  if (fixed) {
    EXPECT_EQ(iree_hal_memory_budget_charged(fixed->budget), 2 * cost);
  }
  EXPECT_EQ(buffers_[0][0], buffers_[1][0]);
  EXPECT_NE(buffers_[0][0], buffers_[2][0]);
  IREE_ASSERT_OK(Register(0, 0, 2));
  IREE_ASSERT_OK(loom_runtime_residency_acquire_wait(residencies_[0]));
  Run(0, 90);
  Run(1, 90);
  Run(2, 390);
  loom_runtime_residency_release(residencies_[0]);
}

TEST_P(WeightLayoutTest, PartialOverlapRejectsBeforeStorageOrFileWork) {
  IREE_ASSERT_OK(Compile(0, "layout_whole"));
  IREE_ASSERT_OK(Compile(1, "layout_overlap"));
  iree::Status status(Load(0, 2));
  EXPECT_THAT(status, iree::testing::status::StatusIs(
                          iree::StatusCode::kInvalidArgument));
  EXPECT_THAT(status.ToString(), ::testing::HasSubstr("parameter 'd'"));
  EXPECT_EQ(buffers_[0][0], nullptr);
  EXPECT_EQ(buffers_[1][0], nullptr);
  EXPECT_EQ(loom_runtime_weights_activity(plans_[0]).read_bytes, 0u);
  EXPECT_EQ(loom_runtime_weights_statistics(plans_[0]).committed_bytes, 0u);
}

TEST_P(WeightLayoutTest, ContainedRootMustPreserveRequiredAlignment) {
  IREE_ASSERT_OK(Compile(0, "layout_whole"));
  IREE_ASSERT_OK(Compile(1, "layout_tail"));
  loom_runtime_weight_root_t roots[] = {Root(0, 0), Root(1, 0)};
  // The tail starts at byte 512; strengthening its alignment cannot be met
  // by changing the base allocation's alignment alone.
  roots[1].root.minimum_alignment = 1024;
  iree::Status status(
      LoadRoots(0, IREE_ARRAYSIZE(roots), roots, {path_.path()}));
  EXPECT_THAT(status, iree::testing::status::StatusIs(
                          iree::StatusCode::kInvalidArgument));
  EXPECT_THAT(status.ToString(),
              ::testing::HasSubstr("cannot satisfy alignment 1024"));
  EXPECT_EQ(buffers_[0][0], nullptr);
  EXPECT_EQ(buffers_[1][0], nullptr);
  EXPECT_EQ(loom_runtime_weights_activity(plans_[0]).read_bytes, 0u);
}

INSTANTIATE_TEST_SUITE_P(Backing, WeightLayoutTest,
                         ::testing::Values(false, true));

}  // namespace loom_runtime::testing
