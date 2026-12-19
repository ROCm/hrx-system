// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstdlib>
#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

#include "loom/serve/service/text/model_instance.h"
#include "loom/serve/service/text/service_test_fixture.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::SourceTextServiceTest;

class SourceStorageTest : public SourceTextServiceTest,
                          public ::testing::WithParamInterface<bool> {
 protected:
  static constexpr uint64_t kSlabBytes = 2 * 1024 * 1024;

  bool NeedsStandaloneModel() const override { return false; }

  void Prepare(bool reject_after_copy, uint64_t device_bytes = 128,
               iree_status_code_t expected = IREE_STATUS_OK,
               bool host_storage = GetParam(), bool host_parameter = false) {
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
    ASSERT_NO_FATAL_FAILURE(EditNativeProvider(
        source, prepare, "import(\"prepare\", \"storage\")",
        host_storage ? "import(\"prepare\", \"host_storage\")"
                     : "import(\"prepare\", \"storage\")"));
    if (device_bytes != 128) {
      ASSERT_NO_FATAL_FAILURE(EditNativeProvider(
          prepare, prepare, "%device_bytes = scalar.constant 128",
          "%device_bytes = scalar.constant " + std::to_string(device_bytes)));
    }
    ASSERT_NO_FATAL_FAILURE(EditNativeProvider(directory_ + "/prepare.loom",
                                               fixture_prepare, "@prepare(",
                                               "@fixture_prepare("));
    if (host_parameter) {
      ASSERT_NO_FATAL_FAILURE(EditNativeProvider(
          fixture_prepare, fixture_prepare, "import(\"prepare\") @parameter",
          "import(\"prepare\", \"host_parameter\") @parameter"));
    }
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
    IREE_ASSERT_STATUS_IS(expected,
                          LoadWithDemand(device_, storage_owner_, options,
                                         host_allocator_, &model_));
    ASSERT_NE(model_, nullptr);
  }

  void ReleaseRefusedModel(uint64_t reserved_bytes) {
    EXPECT_EQ(loom_serve_text_model_parameter_activity(model_).activations, 0u);
    EXPECT_TRUE(loom_serve_text_model_is_retired(model_));
    IREE_ASSERT_OK(loom_serve_text_model_free_retired(model_));
    model_ = nullptr;
    const auto retained = loom_runtime_pool_statistics(storage_owner_).retained;
    EXPECT_EQ(retained.peak_bytes, 0u);
    EXPECT_EQ(retained.pending_bytes, 0u);
    EXPECT_EQ(retained.reserved_bytes, reserved_bytes);
    EXPECT_FALSE(loom_runtime_pool_is_in_use(storage_owner_));
  }

  void CreatePool(uint64_t limit_bytes) {
    const loom_runtime_pool_options_t options = {
        .elastic = true,
        .weight_slab_size = kSlabBytes,
        .state_slab_size = kSlabBytes,
        .memory_limit = limit_bytes,
    };
    const std::string name =
        "storage" +
        std::to_string(loom_runtime_device_group_pool_count(group_));
    IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
        group_, {iree_make_cstring_view(name.c_str()), 1}, &options,
        &storage_owner_));
  }
};

TEST_P(SourceStorageTest, DeclaredAndProtocolRootsShareOneAdmission) {
  constexpr uint64_t kLimit = 3 * kSlabBytes + kSlabBytes / 2;
  ASSERT_NO_FATAL_FAILURE(CreatePool(kLimit));
  const auto reserved =
      loom_runtime_pool_statistics(storage_owner_).retained.reserved_bytes;

  // The declaration fills the pool by itself. Accounting for the protocol
  // roots must rule it out before even opening the checkpoint.
  ASSERT_NO_FATAL_FAILURE(
      Prepare(false, kLimit, IREE_STATUS_RESOURCE_EXHAUSTED));
  EXPECT_EQ(model_->source.parameter_sources, nullptr);
  EXPECT_EQ(loom_serve_text_model_weight_statistics(model_).reserved_bytes, 0u);
  // The fixture's row arena is sparse. The smaller declared output belongs
  // to this budget only in the device variant.
  uint64_t other_bytes = GetParam() ? 0 : 64;
  for (const auto& root : model_->state.storage.allocations) {
    if (!root.cache) {
      other_bytes += root.length;
    }
  }
  EXPECT_EQ(model_->source.initial_device_bytes, kLimit + other_bytes);
  ASSERT_NO_FATAL_FAILURE(ReleaseRefusedModel(reserved));

  // Storage now fits exactly. Even the tiny bias cannot activate alongside
  // it, so the joint check must reject before backing either one.
  ASSERT_NO_FATAL_FAILURE(
      Prepare(false, kLimit - other_bytes, IREE_STATUS_RESOURCE_EXHAUSTED));
  EXPECT_EQ(model_->source.initial_device_bytes, kLimit);
  EXPECT_GT(loom_serve_text_model_weight_statistics(model_).reserved_bytes, 0u);
  ASSERT_NO_FATAL_FAILURE(ReleaseRefusedModel(reserved));

  // Both logical footprints fit. Three whole slabs for the declaration
  // leave insufficient physical capacity for a fourth to back the small
  // roots. Demand must not pin weights while this placement is pending.
  ASSERT_NO_FATAL_FAILURE(
      Prepare(false, 3 * kSlabBytes, IREE_STATUS_RESOURCE_EXHAUSTED));
  ASSERT_NE(model_->residency, nullptr);
  EXPECT_LT(model_->source.initial_device_bytes +
                loom_runtime_residency_activation_footprint(model_->residency),
            kLimit);
  ASSERT_NO_FATAL_FAILURE(ReleaseRefusedModel(reserved));

  ASSERT_NO_FATAL_FAILURE(Prepare(false));
  const int32_t token = Oracle::Id('a');
  auto* row = loom_serve_text_model_row(model_, 0);
  IREE_ASSERT_OK(loom_serve_text_row_prefill(row, 1, &token));
  Oracle oracle;
  oracle.Consume("a");
  EXPECT_EQ(loom_serve_text_row_token(row), oracle.Predict());
}

TEST_P(SourceStorageTest, HostRefusalPrecedesDevicePurchaseAndPreservesPeer) {
  ASSERT_NO_FATAL_FAILURE(CreatePool(4 * kSlabBytes));
  auto* incoming = storage_owner_;
  const auto reserved =
      loom_runtime_pool_statistics(incoming).retained.reserved_bytes;
  ASSERT_NO_FATAL_FAILURE(CreatePool(4 * kSlabBytes));
  ASSERT_NO_FATAL_FAILURE(Prepare(false));
  const auto release = [](loom_serve_text_model_t* model) {
    IREE_EXPECT_OK(loom_serve_text_model_free(model));
  };
  std::unique_ptr<loom_serve_text_model_t, decltype(release)> peer(
      std::exchange(model_, nullptr), release);
  auto* row = loom_serve_text_model_row(peer.get(), 0);
  const int32_t token = Oracle::Id('a');
  IREE_ASSERT_OK(loom_serve_text_row_prefill(row, 1, &token));
  Oracle oracle;
  oracle.Consume("a");
  EXPECT_EQ(loom_serve_text_row_token(row), oracle.Predict());

  // The incoming model always declares a host output. When the peer also
  // has one, leave room for an identical output but no host parameters.
  // Hold credit without allocating the corresponding payload.
  storage_owner_ = incoming;
  const loom_runtime_allocation_source_t* host = nullptr;
  IREE_ASSERT_OK(loom_runtime_device_host_storage(device_, &host));
  const uint64_t previous = iree_hal_memory_budget_charged(host->budget);
  const bool host_parameter = GetParam();
  const uint64_t available = host_parameter ? previous : 0;
  ASSERT_EQ(previous != 0, host_parameter);
  iree_hal_pool_stats_t before;
  iree_hal_pool_query_stats(host->pool, &before);
  iree_hal_memory_credit_t held;
  ASSERT_TRUE(iree_hal_memory_budget_try_reserve(
      host->budget,
      iree_hal_memory_budget_limit(host->budget) - previous - available,
      &held));
  Prepare(false, 128, IREE_STATUS_RESOURCE_EXHAUSTED, true, host_parameter);
  iree_hal_memory_credit_return(&held);
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_NO_FATAL_FAILURE(ReleaseRefusedModel(reserved));
  iree_hal_pool_stats_t after;
  iree_hal_pool_query_stats(host->pool, &after);
  EXPECT_EQ(after.reserve_count, before.reserve_count);
  EXPECT_EQ(iree_hal_memory_budget_charged(host->budget), previous);
  IREE_ASSERT_OK(loom_serve_text_row_decode(row));
  oracle.Consume(oracle.Predict());
  EXPECT_EQ(loom_serve_text_row_token(row), oracle.Predict());

  ASSERT_NO_FATAL_FAILURE(
      Prepare(false, 128, IREE_STATUS_OK, true, host_parameter));
  EXPECT_EQ(loom_runtime_residency_snapshot(model_->residency).host_bytes,
            host_parameter ? sizeof(int32_t) : 0u);
  auto* next = loom_serve_text_model_row(model_, 0);
  IREE_ASSERT_OK(loom_serve_text_row_prefill(next, 1, &token));
  Oracle second;
  second.Consume("a");
  EXPECT_EQ(loom_serve_text_row_token(next), second.Predict());
  IREE_ASSERT_OK(loom_serve_text_row_decode(row));
  oracle.Consume(oracle.Predict());
  EXPECT_EQ(loom_serve_text_row_token(row), oracle.Predict());
}

TEST_P(SourceStorageTest, FixedRefusalDoesNotBuyWeightsOrProtocolRoots) {
  const loom_runtime_pool_options_t options = {};
  const std::string name =
      "fixed" + std::to_string(loom_runtime_device_group_pool_count(group_));
  IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
      group_, {iree_make_cstring_view(name.c_str()), 1}, &options,
      &storage_owner_));
  const auto* fixed = loom_runtime_pool_fixed_source(storage_owner_);
  ASSERT_NE(fixed, nullptr);
  const auto* blocked = fixed;
  if (GetParam()) {
    IREE_ASSERT_OK(loom_runtime_device_host_storage(device_, &blocked));
  }
  const auto before = loom_runtime_pool_statistics(storage_owner_).storage;
  const uint64_t previous = iree_hal_memory_budget_charged(blocked->budget);
  iree_hal_memory_credit_t held;
  ASSERT_TRUE(iree_hal_memory_budget_try_reserve(
      blocked->budget, iree_hal_memory_budget_limit(blocked->budget) - previous,
      &held));
  Prepare(false, 128, IREE_STATUS_RESOURCE_EXHAUSTED);
  iree_hal_memory_credit_return(&held);
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_NO_FATAL_FAILURE(ReleaseRefusedModel(0));
  EXPECT_EQ(loom_runtime_pool_statistics(storage_owner_).storage.reserve_count,
            before.reserve_count);
  EXPECT_EQ(iree_hal_memory_budget_charged(fixed->budget), 0u);

  ASSERT_NO_FATAL_FAILURE(Prepare(false));
  EXPECT_GT(iree_hal_memory_budget_charged(fixed->budget), 0u);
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
  const loom_runtime_allocation_source_t* host = nullptr;
  if (GetParam()) {
    IREE_ASSERT_OK(loom_runtime_device_host_storage(device_, &host));
    EXPECT_TRUE(iree_all_bits_set(iree_hal_buffer_memory_type(root),
                                  IREE_HAL_MEMORY_TYPE_HOST_LOCAL |
                                      IREE_HAL_MEMORY_TYPE_HOST_VISIBLE |
                                      IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE));
    EXPECT_TRUE(iree_all_bits_set(
        iree_hal_pool_query_host_access(host->pool).properties,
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
    iree_hal_pool_query_stats(host->pool, &statistics);
    EXPECT_GE(statistics.bytes_committed, 64u);
    EXPECT_EQ(iree_hal_memory_budget_charged(host->budget),
              statistics.bytes_committed);
  }

  loom_serve_text_resize_t* resize = nullptr;
  IREE_ASSERT_OK(loom_serve_text_model_prepare_resize(model_, 8, &resize));
  ASSERT_NE(resize, nullptr);
  ASSERT_NO_FATAL_FAILURE(CompleteResize(resize));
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
