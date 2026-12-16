// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/media_projector.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/vm/test_allocator.h"
#include "loom/runtime/parameter/residency.h"
#include "loom/runtime/testing/application.h"
#include "loom/serve/testing/model.h"

namespace {

TEST(MediaRequestTest, SiblingFailureKeepsBothCausesInEitherOrder) {
  for (bool declined_first : {false, true}) {
    loom_serve_text_preparation_t preparation = {};
    for (bool declined : {declined_first, !declined_first}) {
      if (declined) {
        EXPECT_EQ(loom_serve_text_preparation_join(
                      &preparation, LOOM_SERVICE_WORK_DECLINED,
                      IREE_SV("invalid image"),
                      iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                       "invalid image")),
                  declined_first);
      } else {
        EXPECT_TRUE(loom_serve_text_preparation_join(
            &preparation, LOOM_SERVICE_WORK_FAILED, {},
            iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                             "pixel allocation failed")));
      }
    }
    EXPECT_TRUE(iree_string_view_is_empty(preparation.explanation));
    const auto result = preparation.result;
    EXPECT_EQ(result.work, LOOM_SERVICE_WORK_FAILED);
    EXPECT_EQ(iree_status_code(result.status), IREE_STATUS_RESOURCE_EXHAUSTED);
#if IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS
    const auto message = iree::Status::ToString(result.status);
    EXPECT_NE(message.find("pixel allocation failed"), std::string::npos);
    EXPECT_NE(message.find("invalid image"), std::string::npos);
#endif
    iree_status_free(result.status);
  }
}

TEST(MediaRequestTest, JoinedRefusalCannotSupplyMissingExplanation) {
  loom_serve_text_preparation_t preparation = {};
  loom_serve_text_preparation_decline(
      &preparation, iree_status_from_code(IREE_STATUS_INVALID_ARGUMENT));
  EXPECT_FALSE(loom_serve_text_preparation_join(
      &preparation, LOOM_SERVICE_WORK_DECLINED,
      IREE_SV("model specialization failed"),
      iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                       "private compiler input")));
  EXPECT_TRUE(iree_string_view_is_empty(preparation.explanation));
#if IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS
  EXPECT_NE(iree::Status::ToString(preparation.result.status)
                .find("private compiler input"),
            std::string::npos);
#endif
  iree_status_free(preparation.result.status);
}

TEST(MediaRequestTest, BindsOptionalMetadataAtItsProjectionOffset) {
  const auto host_allocator = iree_allocator_system();
  for (const auto prefix : {IREE_SV(""), IREE_SV("earlier-image")}) {
    for (const auto metadata : {IREE_SV(""), IREE_SV("image-metadata")}) {
      loom_serve_text_chat_t chat = {};
      loom_serve_text_media_projection_t projection = {};
      iree_string_builder_initialize(host_allocator,
                                     &chat.projections.metadata);
      if (prefix.size) {
        IREE_ASSERT_OK(iree_string_builder_append_string(
            &chat.projections.metadata, prefix));
      }
      if (metadata.size) {
        IREE_ASSERT_OK(iree_string_builder_append_string(
            &chat.projections.metadata, metadata));
      }
      projection.metadata_offset = prefix.size;
      projection.metadata_length = metadata.size;
      chat.projections.count = 1;
      projection.image_count = 1;
      chat.projections.values = &projection;
      loom_serve_text_media_span_t span = {.input_count = 1};
      const loom_serve_text_input_t input = {
          .media_spans = &span,
          .media_span_count = 1,
      };
      loom_serve_text_media_request_t* request = nullptr;
      IREE_ASSERT_OK(loom_serve_text_media_request_allocate(
          &chat, host_allocator, &request));
      EXPECT_FALSE(loom_serve_text_media_request_bind(request, &input, 0));
      const auto* bound = loom_serve_text_media_request_input(request);
      ASSERT_EQ(bound->span_count, 1u);
      const auto bytes = bound->spans[0].metadata;
      EXPECT_EQ(bytes.data_length, metadata.size);
      if (metadata.size) {
        EXPECT_EQ(std::memcmp(bytes.data, metadata.data, metadata.size), 0);
      } else {
        EXPECT_EQ(bytes.data, nullptr);
      }
      loom_serve_text_media_request_free(request);
      iree_string_builder_deinitialize(&chat.projections.metadata);
    }
  }
}

class MediaProjectorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_notification_initialize(&notification_);
    auto options = loom_runtime_test_application_options_default();
    options.backing = LOOM_RUNTIME_POOL_BACKING_ELASTIC;
    options.slab_size = 4096;
    options.memory_limit = 16 * 1024;
    loom_runtime_test_application_t* application = nullptr;
    IREE_ASSERT_OK(loom_runtime_test_application_acquire(
        &options, host_allocator_, &application));
    auto* host = loom_runtime_test_application_host(application);
    device_ = loom_runtime_test_application_device_at(application, 0);
    storage_owner_ = loom_runtime_device_group_pool_at(
        loom_runtime_test_application_device_group(application), 0);
    const char* source = std::getenv("LOOM_SERVE_TEST_PROJECTOR_SOURCE");
    ASSERT_NE(source, nullptr);
    IREE_ASSERT_OK(document_.Load(source));
    const loom_service_finite_model_options_t model_options = {
        .sources = document_.value().sources,
        .asset_directory = IREE_SV("."),
        .options = IREE_SV("{}"),
    };
    IREE_ASSERT_OK(loom_service_finite_model_allocate(
        device_, storage_owner_, &model_options, host_allocator_, &model_));
    iree_async_proactor_t* proactor = nullptr;
    IREE_ASSERT_OK(iree_async_proactor_pool_get(
        loom_runtime_host_proactor_pool(host), 0, &proactor));
    const loom_runtime_wake_callback_t observer = {
        [](void* data) {
          iree_notification_post(static_cast<iree_notification_t*>(data),
                                 IREE_ALL_WAITERS);
        },
        &notification_,
    };
    loom_runtime_workspace_set_observer(
        loom_runtime_pool_workspace(storage_owner_), observer);
    IREE_ASSERT_OK(loom_serve_text_media_projector_allocate(
        model_, requests_.size() * 3, loom_runtime_host_executor(host),
        proactor, observer, host_allocator_, &projector_));
    SetProjections({1});
  }

  void TearDown() override {
    if (projector_) {
      AdvanceUntil([&] {
        return !loom_serve_text_media_projector_is_pending(projector_);
      });
      for (auto* request : requests_) {
        EXPECT_TRUE(
            loom_serve_text_media_projector_cancel(projector_, request));
        iree_status_ignore(
            loom_serve_text_media_request_take_preparation(request)
                .result.status);
        loom_serve_text_media_request_free(request);
      }
      loom_serve_text_media_projector_free(projector_);
    }
    IREE_EXPECT_OK(loom_service_finite_model_free(model_));
    loom_runtime_workspace_set_observer(
        loom_runtime_pool_workspace(storage_owner_), {});
    iree_notification_deinitialize(&notification_);
    for (auto& chat : chats_) {
      loom_serve_text_chat_release_images(&chat);
    }
  }

  template <typename Predicate>
  void AdvanceUntil(Predicate ready) {
    while (!ready()) {
      const auto ticket = iree_notification_prepare_wait(&notification_);
      bool progress = false;
      auto status = loom_runtime_workspace_advance(
          loom_runtime_pool_workspace(storage_owner_));
      status = iree_status_join(status, loom_serve_text_media_projector_advance(
                                            projector_, 0, &progress));
      if (ready() || progress || !iree_status_is_ok(status)) {
        iree_notification_cancel_wait(&notification_);
        IREE_ASSERT_OK(status);
      } else {
        iree_notification_commit_wait(&notification_, ticket,
                                      IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      }
    }
  }

  void SetProjections(std::initializer_list<uint32_t> rows) {
    uint32_t i = 0;
    uint32_t offset = 0;
    for (uint32_t count : rows) {
      projections_[i] = {
          .image_begin = i,
          .image_count = 1,
          .feature_count = count,
      };
      spans_[i] = {
          .projection_index = i,
          .input_offset = offset,
          .input_count = count,
      };
      offset += count;
      ++i;
    }
    input_.count = offset;
    input_.media_spans = spans_.data();
    input_.media_span_count = rows.size();
  }

  void Offer(size_t index, uint64_t consumer_bytes, size_t consumed = 0,
             iree_allocator_t request_allocator = iree_allocator_system()) {
    const auto source = loom_service_media_image_source_from_data_url(IREE_SV(
        "data:image/x-portable-arbitrarymap;base64,"
        "UDcKV0lEVEggMgpIRUlHSFQgMgpERVBUSCAzCk1BWFZBTCAyNTUKVFVQTFRZUEUg"
        "UkdCCkVOREhEUgr/AAAA/wAAAP////8="));
    const loom_service_media_image_limits_t limits = {
        .compressed_bytes = 1024,
        .width = 2,
        .height = 2,
        .pixels = 4,
    };
    auto& chat = chats_[index];
    chat.host_allocator = host_allocator_;
    chat.projections.count = input_.media_span_count;
    chat.projections.values = projections_.data();
    IREE_ASSERT_OK(iree_allocator_malloc_array(
        host_allocator_, chat.projections.count, sizeof(*chat.images.values),
        reinterpret_cast<void**>(&chat.images.values)));
    chat.images.count = chat.images.capacity = chat.projections.count;
    for (size_t i = 0; i < chat.images.count; ++i) {
      IREE_ASSERT_OK(loom_service_media_image_input_initialize(
          source, &limits, host_allocator_, &chat.images.values[i].input));
    }
    IREE_ASSERT_OK(loom_serve_text_media_request_allocate(
        &chat, request_allocator, &requests_[index]));
    EXPECT_FALSE(loom_serve_text_media_request_bind(requests_[index], &input_,
                                                    consumed));
    EXPECT_TRUE(loom_serve_text_media_projector_offer(
        projector_, requests_[index], consumer_bytes));
  }

  // The media request owns the first allocation. Its forecast needs the next.
  iree::vm::testing::CountingAllocator forecast_allocator_{2};
  // Allocator for per-case model and request ownership.
  const iree_allocator_t host_allocator_ = iree_allocator_system();
  // Source ownership encloses every asynchronous compile and invocation.
  loom_serve::testing::ModelDocument document_;
  // Borrowed device whose workspace is driven by this serialized owner.
  loom_runtime_device_t* device_ = nullptr;
  // Explicit storage owner selected independently from execution placement.
  loom_runtime_pool_t* storage_owner_ = nullptr;
  // Actual source-defined pixel producer, not a mocked projection service.
  loom_service_finite_model_t* model_ = nullptr;
  // Serialized preparation/cohort/publication owner under test.
  loom_serve_text_media_projector_t* projector_ = nullptr;
  // Ordinary owner wake, joined before its storage is destroyed.
  iree_notification_t notification_ = {};
  // Each request exclusively owns the files required to produce its features.
  std::array<loom_serve_text_chat_t, 3> chats_ = {};
  // The source projections are immutable and identical for every request.
  std::array<loom_serve_text_media_projection_t, 3> projections_ = {};
  // Logical feature spans produced before projection admission.
  std::array<loom_serve_text_media_span_t, 3> spans_ = {};
  // Borrowed token-coordinate plan used by the same bind path as text serving.
  loom_serve_text_input_t input_ = {};
  // Independent output/cancellation owners sharing a single native cohort.
  std::array<loom_serve_text_media_request_t*, 3> requests_ = {};
};

TEST_F(MediaProjectorTest, PublishesAccordingToPhaseFootprintAndKeepsOrdinals) {
  ASSERT_NO_FATAL_FAILURE(Offer(0, 0));
  ASSERT_NO_FATAL_FAILURE(Offer(1, 12 * 1024));
  ASSERT_NO_FATAL_FAILURE(Offer(2, 12 * 1024));
  ASSERT_TRUE(loom_serve_text_media_projector_start(projector_));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
    const char* phase = loom_serve_text_media_projector_phase(projector_);
    return phase && std::strcmp(phase, "image_execute") == 0;
  }));
  // This owner has submitted but has not consumed completion. Native device
  // speed cannot change this boundary; no sleeps or repeated races are needed.
  EXPECT_TRUE(loom_serve_text_media_request_bind(requests_[0], &input_, 0));
  EXPECT_FALSE(loom_serve_text_media_request_bind(requests_[1], &input_, 0));
  EXPECT_FALSE(loom_serve_text_media_request_bind(requests_[2], &input_, 0));
  EXPECT_EQ(loom_service_finite_model_parameters(model_).pin_count, 1u);
  for (auto& chat : chats_) {
    EXPECT_EQ(chat.images.values[0].input.compressed_data, nullptr);
  }
  ASSERT_TRUE(loom_serve_text_media_projector_cancel(projector_, requests_[1]));
  loom_serve_text_media_request_free(requests_[1]);
  requests_[1] = nullptr;
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
    return loom_serve_text_media_projector_is_collecting(projector_);
  }));
  EXPECT_EQ(loom_service_finite_model_parameters(model_).pin_count, 0u);
  ASSERT_TRUE(loom_serve_text_media_request_bind(requests_[2], &input_, 0));
  const auto* early = loom_serve_text_media_request_input(requests_[0]);
  const auto* deferred = loom_serve_text_media_request_input(requests_[2]);
  EXPECT_EQ(early->spans[0].result, deferred->spans[0].result);
  EXPECT_EQ(early->spans[0].request_index, 0u);
  EXPECT_EQ(deferred->spans[0].request_index, 2u);

  loom_service_finite_snapshot_t* snapshot = nullptr;
  loom_runtime_execution_frontier_t ready;
  IREE_ASSERT_OK(loom_service_finite_result_download(deferred->spans[0].result,
                                                     &snapshot, &ready));
  for (size_t i = 0; i < IREE_ARRAYSIZE(ready.semaphores); ++i) {
    IREE_EXPECT_OK(
        loom_runtime_workspace_wait(loom_runtime_pool_workspace(storage_owner_),
                                    ready.semaphores[i], ready.values[i]));
  }
  const std::array<float, 4> expected = {513, 0, 0, 3};
  for (size_t index : {0u, 2u}) {
    const auto row = loom_service_finite_snapshot_row(snapshot, index, 0);
    EXPECT_EQ(row.data_length, sizeof(expected));
    if (row.data_length == sizeof(expected)) {
      EXPECT_EQ(std::memcmp(row.data, expected.data(), sizeof(expected)), 0);
    }
    loom_serve_text_media_request_begin(requests_[index]);
    loom_serve_text_media_request_consume(requests_[index], 1);
  }
  loom_service_finite_snapshot_release(snapshot);
}

TEST_F(MediaProjectorTest, SharedResultWaitsOnlyAfterLastPendingOwnerBegins) {
  ASSERT_NO_FATAL_FAILURE(Offer(0, 0));
  ASSERT_NO_FATAL_FAILURE(Offer(1, 0));
  ASSERT_TRUE(loom_serve_text_media_projector_start(projector_));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
    return loom_serve_text_media_projector_is_collecting(projector_);
  }));
  ASSERT_TRUE(loom_serve_text_media_request_bind(requests_[0], &input_, 0));
  ASSERT_TRUE(loom_serve_text_media_request_bind(requests_[1], &input_, 0));
  ASSERT_EQ(loom_serve_text_media_request_input(requests_[0])->spans[0].result,
            loom_serve_text_media_request_input(requests_[1])->spans[0].result);

  // A full-pool invocation needs the shared output to retire. Neither row
  // can release it while the other still needs it for admission.
  auto* residency = loom_service_finite_model_residency(model_);
  IREE_ASSERT_OK(loom_runtime_residency_prepare_invocation(
      residency, {.scratch = {16 * 1024, 1}}));
  loom_runtime_residency_admission_t admission;
  for (size_t index : {0u, 1u}) {
    IREE_ASSERT_OK(loom_runtime_residency_try_acquire(residency, &admission));
    EXPECT_EQ(admission, LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY);
    loom_serve_text_media_request_begin(requests_[index]);
  }
  IREE_ASSERT_OK(loom_runtime_residency_try_acquire(residency, &admission));
  EXPECT_EQ(admission, LOOM_RUNTIME_RESIDENCY_ADMISSION_DEFERRED);
  for (size_t index : {0u, 1u}) {
    loom_serve_text_media_request_consume(requests_[index], 1);
  }
}

TEST_F(MediaProjectorTest, RetainedOutputSplitsTheLastWorkspaceSlab) {
  ASSERT_NO_FATAL_FAILURE(Offer(0, 0));
  ASSERT_TRUE(loom_serve_text_media_projector_start(projector_));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
    return loom_serve_text_media_projector_is_collecting(projector_);
  }));
  ASSERT_TRUE(loom_serve_text_media_request_bind(requests_[0], &input_, 0));

  // Projection allocated input then output and retired only the input. Its
  // 256-byte output splits the regular slab. The free bytes add up to 3840
  // but neither side can hold a single reservation of that size.
  auto* residency = loom_service_finite_model_residency(model_);
  auto check = [&](std::initializer_list<iree_hal_pool_reservation_request_t>
                       requests,
                   loom_runtime_residency_admission_t expected) {
    const loom_runtime_workspace_plan_t plan = {
        .count = requests.size(),
        .requests = requests.begin(),
    };
    IREE_ASSERT_OK(loom_runtime_residency_prepare_invocation(residency, plan));
    loom_runtime_residency_admission_t admission;
    IREE_ASSERT_OK(loom_runtime_residency_try_acquire(residency, &admission));
    EXPECT_EQ(admission, expected);
    if (admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
      loom_runtime_residency_release(residency);
    }
    // Installing a larger command plan under an accepted pin must
    // respect the same holes as the initial acquisition.
    IREE_ASSERT_OK(loom_runtime_residency_prepare_invocation(residency, {}));
    IREE_ASSERT_OK(loom_runtime_residency_acquire(residency));
    IREE_EXPECT_STATUS_IS(
        expected == LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED
            ? IREE_STATUS_OK
            : IREE_STATUS_RESOURCE_EXHAUSTED,
        loom_runtime_residency_prepare_invocation(residency, plan));
    loom_runtime_residency_release(residency);
  };
  check({{12288, 256}, {3840, 256}}, LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY);
  check({{12288, 256}, {256, 256}}, LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED);

  // A 1536-byte request spends the larger hole first. The 2560-byte
  // request needs a fresh slab. Its remainder can fit 1024 but not 2048.
  check({{8192, 256}, {1536, 256}, {2560, 256}, {2048, 256}},
        LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY);
  check({{8192, 256}, {1536, 256}, {2560, 256}, {1024, 256}},
        LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED);
}

TEST_F(MediaProjectorTest, CapacityAndForecastAllocationHaveDistinctOutcomes) {
  ASSERT_NO_FATAL_FAILURE(Offer(0, 16 * 1024));
  ASSERT_NO_FATAL_FAILURE(Offer(1, 0, 0, forecast_allocator_.allocator()));
  ASSERT_TRUE(loom_serve_text_media_projector_start(projector_));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
    return loom_serve_text_media_projector_is_collecting(projector_);
  }));
  auto refusal = loom_serve_text_media_request_take_preparation(requests_[0]);
  EXPECT_TRUE(iree_string_view_equal(
      refusal.explanation,
      IREE_SV("image composition exceeds the serving memory limit")));
  EXPECT_EQ(refusal.result.work, LOOM_SERVICE_WORK_DECLINED);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, refusal.result.status);
  auto failure = loom_serve_text_media_request_take_preparation(requests_[1]);
  EXPECT_EQ(forecast_allocator_.allocation_count(), 2u);
  EXPECT_TRUE(iree_string_view_equal(failure.explanation,
                                     IREE_SV("image preparation failed")));
  EXPECT_EQ(failure.result.work, LOOM_SERVICE_WORK_FAILED);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, failure.result.status);
  EXPECT_FALSE(loom_serve_text_media_request_bind(requests_[0], &input_, 0));
  EXPECT_EQ(loom_service_finite_model_parameters(model_).pin_count, 0u);
}

TEST_F(MediaProjectorTest, PrefixReplayConsumesOnlyPreviouslySkippedImages) {
  SetProjections({1, 2});
  // The prefix ends inside the second image, which needs a full projection.
  // This continuation fits alongside one producer, but two retained outputs
  // require sequential publication.
  constexpr uint64_t kConsumerBytes = 9 * 1024;
  const auto submitted = [&] {
    const char* phase = loom_serve_text_media_projector_phase(projector_);
    return phase && std::strcmp(phase, "image_execute") == 0;
  };
  ASSERT_NO_FATAL_FAILURE(Offer(0, kConsumerBytes, 2));
  ASSERT_TRUE(loom_serve_text_media_projector_start(projector_));
  auto* request = requests_[0];
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(submitted));
  EXPECT_TRUE(loom_serve_text_media_request_bind(request, &input_, 2));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
    return loom_serve_text_media_projector_is_collecting(projector_);
  }));
  auto* images = chats_[0].images.values;
  IREE_ASSERT_OK(
      loom_serve_text_media_request_take_preparation(request).result.status);
  ASSERT_TRUE(loom_serve_text_media_request_bind(request, &input_, 2));
  auto* second = loom_serve_text_media_request_input(request)->spans[0].result;
  ASSERT_NE(images[0].input.compressed_data, nullptr);
  ASSERT_EQ(images[1].input.compressed_data, nullptr);

  // Admission declined the shared reservation. Forecast the entire input
  // again and reuse the second result without needing its file.
  ASSERT_FALSE(loom_serve_text_media_request_bind(request, &input_, 0));
  ASSERT_TRUE(loom_serve_text_media_projector_offer(projector_, request,
                                                    kConsumerBytes));
  ASSERT_TRUE(loom_serve_text_media_projector_start(projector_));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(submitted));
  EXPECT_FALSE(loom_serve_text_media_request_bind(request, &input_, 0));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
    return loom_serve_text_media_projector_is_collecting(projector_);
  }));
  IREE_ASSERT_OK(
      loom_serve_text_media_request_take_preparation(request).result.status);
  ASSERT_TRUE(loom_serve_text_media_request_bind(request, &input_, 0));
  EXPECT_EQ(images[0].input.compressed_data, nullptr);
  EXPECT_EQ(loom_serve_text_media_request_input(request)->spans[1].result,
            second);
  loom_serve_text_media_request_begin(request);
  loom_serve_text_chat_release_images(&chats_[0]);
  loom_serve_text_media_request_consume(request, input_.count);
}

TEST_F(MediaProjectorTest, SharesOneCohortAndBatchesRemainingOwnerProjections) {
  // The first owner's 1+32 rows leave room for each peer's first row. The
  // remaining 32-row projections still fit together, but must not make another
  // owner's entire result live for this request a second time.
  SetProjections({1, 32, 32});
  for (size_t i = 0; i < requests_.size(); ++i) {
    ASSERT_NO_FATAL_FAILURE(Offer(i, 0));
  }
  ASSERT_TRUE(loom_serve_text_media_projector_start(projector_));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
    return loom_serve_text_media_projector_is_collecting(projector_);
  }));
  std::array<const loom_serve_text_media_input_t*, 3> inputs = {};
  for (size_t i = 0; i < requests_.size(); ++i) {
    IREE_ASSERT_OK(loom_serve_text_media_request_take_preparation(requests_[i])
                       .result.status);
    ASSERT_TRUE(loom_serve_text_media_request_bind(requests_[i], &input_, 0));
    inputs[i] = loom_serve_text_media_request_input(requests_[i]);
  }
  const auto* shared = inputs[0]->spans[0].result;
  EXPECT_EQ(inputs[0]->spans[1].result, shared);
  EXPECT_EQ(inputs[1]->spans[0].result, shared);
  EXPECT_EQ(inputs[2]->spans[0].result, shared);
  EXPECT_EQ(loom_service_finite_result_output_length(shared), 35 * 16u);
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto* private_result = inputs[i]->spans[2].result;
    EXPECT_NE(private_result, shared);
    EXPECT_EQ(loom_service_finite_result_output_length(private_result),
              (i ? 64 : 32) * 16u);
    if (i) {
      EXPECT_EQ(inputs[i]->spans[1].result, private_result);
      EXPECT_NE(private_result, inputs[i - 1]->spans[2].result);
    }
  }
  for (auto* request : requests_) {
    loom_serve_text_media_request_begin(request);
    loom_serve_text_media_request_consume(request, input_.count);
  }
}

}  // namespace
