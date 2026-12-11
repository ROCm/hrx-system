// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstdlib>
#include <filesystem>
#include <vector>

#include "loom/runtime/execution/workspace.h"
#include "loom/serve/service/text/model_instance.h"
#include "loom/serve/service/text/service_test_fixture.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::SourceTextServiceTest;

class SourceStorageTest : public SourceTextServiceTest,
                          public ::testing::WithParamInterface<bool> {
 protected:
  bool NeedsStandaloneModel() const override { return false; }

  void Prepare(bool reject_after_copy) {
    const char* source_path = std::getenv("LOOM_SERVE_TEST_STORAGE_SOURCE");
    ASSERT_NE(source_path, nullptr);
    const auto source = std::filesystem::absolute(source_path).string();
    const auto feedback_source =
        std::filesystem::path(source).parent_path() / "feedback.loom";
    const auto prepare =
        iree::testing::MakeTempFilePath("text_storage_owner", ".loom");
    const auto fixture_prepare =
        iree::testing::MakeTempFilePath("text_storage_prepare", ".loom");
    const auto control =
        iree::testing::MakeTempFilePath("text_storage_control", ".loom");
    const auto feedback =
        iree::testing::MakeTempFilePath("text_storage_feedback", ".loom");
    // The checked-in providers compose the ordinary fixture's preparation and
    // replace its feedback dependency. Only symbol wiring and a configuration
    // value change here; the programs themselves remain authored source.
    ASSERT_NO_FATAL_FAILURE(
        EditNativeProvider(source, prepare, "import(\"prepare\", \"storage\")",
                           GetParam() ? "import(\"prepare\", \"host_storage\")"
                                      : "import(\"prepare\", \"storage\")"));
    ASSERT_NO_FATAL_FAILURE(EditNativeProvider(directory_ + "/prepare.loom",
                                               fixture_prepare, "@prepare(",
                                               "@fixture_prepare("));
    ASSERT_NO_FATAL_FAILURE(EditNativeProvider(
        directory_ + "/control.loom", control,
        "func.decl import(\"runner\") @feedback", "func.decl @feedback"));
    ASSERT_NO_FATAL_FAILURE(EditNativeProvider(
        feedback_source.string(), feedback, "@source_storage.reject = false",
        reject_after_copy ? "@source_storage.reject = true"
                          : "@source_storage.reject = false"));
    auto options = ModelOptions();
    std::vector<iree_string_view_t> providers(
        options.sources.values, options.sources.values + options.sources.count);
    providers.push_back(iree_make_cstring_view(fixture_prepare.c_str()));
    providers.push_back(iree_make_cstring_view(feedback.c_str()));
    options.sources.prepare = iree_make_cstring_view(prepare.c_str());
    options.sources.control = iree_make_cstring_view(control.c_str());
    options.sources.count = providers.size();
    options.sources.values = providers.data();
    IREE_ASSERT_OK(loom_serve_text_model_allocate(
        device_, storage_owner_, &options, host_allocator_, &model_));
  }
};

TEST_P(SourceStorageTest, OutputUsesStableRootsAcrossRequestsAndRowGrowth) {
  ASSERT_NO_FATAL_FAILURE(Prepare(false));
  ASSERT_EQ(model_->state.declared_storage.count, 2u);
  auto* root = model_->state.declared_storage.buffers[0];
  ASSERT_NE(root, nullptr);
  ASSERT_NE(model_->control.storage_module, nullptr);
  EXPECT_EQ(iree_hal_buffer_byte_length(root), 64u);
  EXPECT_EQ(
      iree_hal_buffer_byte_length(model_->state.declared_storage.buffers[1]),
      128u);
  EXPECT_EQ(model_->state.declared_storage.host_pool != nullptr, GetParam());
  if (GetParam()) {
    EXPECT_TRUE(iree_all_bits_set(iree_hal_buffer_memory_type(root),
                                  IREE_HAL_MEMORY_TYPE_HOST_LOCAL |
                                      IREE_HAL_MEMORY_TYPE_HOST_VISIBLE |
                                      IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE));
    EXPECT_TRUE(iree_all_bits_set(iree_hal_pool_query_host_access(
                                      model_->state.declared_storage.host_pool)
                                      .properties,
                                  IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED));
  }
  auto* row = loom_serve_text_model_row(model_, 0);
  const int32_t token = Oracle::Id('a');
  IREE_ASSERT_OK(loom_serve_text_row_prefill(row, 1, &token));
  Oracle first;
  first.Consume("a");
  EXPECT_EQ(loom_serve_text_row_token(row), first.Predict());
  if (GetParam()) {
    iree_hal_pool_stats_t statistics;
    iree_hal_pool_query_stats(model_->state.declared_storage.host_pool,
                              &statistics);
    EXPECT_GE(statistics.bytes_committed, 64u);
  }

  loom_serve_text_resize_t* resize = nullptr;
  IREE_ASSERT_OK(loom_serve_text_model_prepare_resize(model_, 8, &resize));
  ASSERT_NE(resize, nullptr);
  loom_runtime_execution_frontier_t frontier;
  auto status = loom_serve_text_model_submit_resize(model_, resize, &frontier);
  loom_serve_text_resize_free(resize);
  IREE_ASSERT_OK(status);
  for (size_t i = 0; i < IREE_ARRAYSIZE(frontier.semaphores); ++i) {
    IREE_ASSERT_OK(loom_runtime_workspace_wait(
        loom_runtime_pool_workspace(storage_owner_), frontier.semaphores[i],
        frontier.values[i]));
  }
  loom_serve_text_model_complete_resize(model_);
  EXPECT_EQ(model_->state.declared_storage.buffers[0], root);
  EXPECT_EQ(loom_serve_text_model_row(model_, 0), row);

  auto* next = loom_serve_text_model_row(model_, 7);
  const int32_t prompt[] = {Oracle::Id('b'), Oracle::Id('x')};
  IREE_ASSERT_OK(loom_serve_text_row_prefill(next, 2, prompt));
  Oracle second;
  second.Consume("bx");
  EXPECT_EQ(loom_serve_text_row_token(next), second.Predict());
  IREE_ASSERT_OK(loom_serve_text_row_decode(row));
  first.Consume(first.Predict());
  EXPECT_EQ(loom_serve_text_row_token(row), first.Predict());
}

TEST_P(SourceStorageTest, SourceFailurePreservesEscapedRootsUntilRetirement) {
  ASSERT_NO_FATAL_FAILURE(Prepare(true));
  ASSERT_EQ(model_->state.declared_storage.count, 2u);
  auto* root = model_->state.declared_storage.buffers[0];
  // An ordinary native borrower can outlive the failed source invocation.
  // Keeping it explicit makes the retirement assertion independent of timing.
  iree_hal_buffer_retain(root);
  const int32_t token = Oracle::Id('a');
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_text_row_prefill(
                            loom_serve_text_model_row(model_, 0), 1, &token));
  loom_serve_text_model_retire(model_, nullptr, nullptr);
  EXPECT_FALSE(loom_serve_text_model_is_retired(model_));
  iree_hal_buffer_release(root);
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
}

INSTANTIATE_TEST_SUITE_P(Backing, SourceStorageTest, ::testing::Bool());

// A ring's reduce latches its faults in the flag reservation the ring lends
// each shard; the shard declares no root for it, so the read has to follow the
// lent buffer or a latched ring serves NaN-poisoned steps without stopping.
TEST_F(SourceTextServiceTest, ShardFaultsAreReadFromTheLentFlagReservation) {
  auto options = ModelOptions();
  options.shards = 2;
  options.shard = 1;
  loom_serve_text_model_t* model = nullptr;
  IREE_ASSERT_OK(loom_serve_text_model_allocate(device_, storage_owner_,
                                                &options, host_allocator_,
                                                &model));
  iree_hal_buffer_t* flags = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      loom_runtime_pool_storage(storage_owner_),
      iree_hal_make_pool_reservation_request(2 * LOOM_RUNTIME_POOL_FLAG_STRIDE,
                                             LOOM_RUNTIME_POOL_FLAG_STRIDE),
      iree_infinite_timeout(), &flags));
  const uint32_t zero = 0;
  const uint32_t digest_mismatch = 2;
  const uint32_t poisoned = 1;
  const iree_hal_fill_region_t whole = {
      .row_length = 2 * LOOM_RUNTIME_POOL_FLAG_STRIDE,
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_fill_region_t word = {
      .row_length = sizeof(uint32_t), .row_count = 1, .slice_count = 1};
  const iree_hal_transfer_operation_t fills[] = {
      {.type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
       .fill = {.target_buffer = flags,
                .target_offset = 0,
                .region = &whole,
                .pattern = &zero,
                .pattern_length = sizeof(zero)}},
      {.type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
       .fill = {.target_buffer = flags,
                .target_offset = LOOM_RUNTIME_POOL_FLAG_STRIDE + 18 * 4,
                .region = &word,
                .pattern = &digest_mismatch,
                .pattern_length = sizeof(digest_mismatch)}},
      {.type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
       .fill = {.target_buffer = flags,
                .target_offset = LOOM_RUNTIME_POOL_FLAG_STRIDE + 22 * 4,
                .region = &word,
                .pattern = &poisoned,
                .pattern_length = sizeof(poisoned)}},
  };
  uint64_t work = 0;
  IREE_ASSERT_OK(loom_runtime_execution_transfer(
      model->execution, IREE_ARRAYSIZE(fills), fills, &work));
  model->flag_root = flags;
  loom_serve_text_shard_faults_t faults;
  iree_status_t status =
      loom_serve_text_model_read_shard_faults(model, &faults);
  model->flag_root = nullptr;
  IREE_EXPECT_OK(status);
  EXPECT_EQ(faults.shards, 2u);
  EXPECT_EQ(faults.shard, 1u);
  ASSERT_EQ(faults.count, 2u);
  EXPECT_EQ(faults.sticky[0], 0u);
  EXPECT_EQ(faults.step[0], 0u);
  EXPECT_EQ(faults.sticky[1], digest_mismatch);
  EXPECT_EQ(faults.step[1], poisoned);
  IREE_EXPECT_OK(loom_serve_text_model_free(model));
  iree_hal_buffer_release(flags);
}

}  // namespace
