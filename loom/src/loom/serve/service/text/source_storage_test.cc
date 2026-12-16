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

  void Prepare(bool reject_after_copy, uint64_t device_bytes = 128,
               iree_status_code_t expected = IREE_STATUS_OK) {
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
    // replace its feedback dependency. Tests vary the storage declarations
    // and feedback policy in those providers.
    ASSERT_NO_FATAL_FAILURE(
        EditNativeProvider(source, prepare, "import(\"prepare\", \"storage\")",
                           GetParam() ? "import(\"prepare\", \"host_storage\")"
                                      : "import(\"prepare\", \"storage\")"));
    if (device_bytes != 128) {
      ASSERT_NO_FATAL_FAILURE(EditNativeProvider(
          prepare, prepare, "%device_bytes = scalar.constant 128",
          "%device_bytes = scalar.constant " + std::to_string(device_bytes)));
    }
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
    IREE_ASSERT_STATUS_IS(expected, loom_serve_text_model_allocate(
                                        device_, storage_owner_, &options,
                                        host_allocator_, &model_));
  }
};

TEST_P(SourceStorageTest, DeclaredAndProtocolRootsShareOneAdmission) {
  constexpr uint64_t kPage = 2 * 1024 * 1024;
  const loom_runtime_pool_options_t options = {
      .elastic = true,
      .weight_slab_size = kPage,
      .state_slab_size = kPage,
      .memory_limit = 4 * kPage,
  };
  const std::string name =
      "storage" + std::to_string(loom_runtime_device_group_pool_count(group_));
  IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
      group_, {iree_make_cstring_view(name.c_str()), 1}, &options,
      &storage_owner_));

  // This declaration alone consumes the whole limit. Neither it nor the
  // smaller adapter roots should acquire any backing before refusal.
  ASSERT_NO_FATAL_FAILURE(
      Prepare(false, options.memory_limit, IREE_STATUS_RESOURCE_EXHAUSTED));
  EXPECT_EQ(model_, nullptr);
  EXPECT_EQ(loom_runtime_pool_statistics(storage_owner_).retained.peak_bytes,
            0u);
  EXPECT_FALSE(loom_runtime_pool_is_in_use(storage_owner_));
  ASSERT_NO_FATAL_FAILURE(Prepare(false));
  const int32_t token = Oracle::Id('a');
  auto* row = loom_serve_text_model_row(model_, 0);
  IREE_ASSERT_OK(loom_serve_text_row_prefill(row, 1, &token));
  Oracle oracle;
  oracle.Consume("a");
  EXPECT_EQ(loom_serve_text_row_token(row), oracle.Predict());
}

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

}  // namespace
