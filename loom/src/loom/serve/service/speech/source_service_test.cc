// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "iree/base/status_cc.h"
#include "iree/base/threading/notification.h"
#include "iree/base/tooling/flags.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/testing/temp_file.h"
#include "loom/runtime/storage/memory.h"
#include "loom/runtime/testing/application.h"
#include "loom/runtime/testing/device.h"
#include "loom/runtime/testing/mapping_queue.h"
#include "loom/runtime/testing/worker_gate.h"
#include "loom/serve/server/configuration.h"
#include "loom/serve/server/model_registration.h"
#include "loom/serve/server/router.h"
#include "loom/serve/service/speech/checkpoint.h"
#include "loom/serve/service/speech/model.h"
#include "loom/serve/service/speech/service.h"
#include "loom/serve/service/speech/service_test.h"
#include "loom/serve/service/speech/stream.h"
#include "loom/serve/service/speech/voice.h"
#include "loom/serve/service/speech/voice_load.h"
#include "loom/serve/testing/http_harness.h"
#include "loom/serve/testing/model.h"
#include "loom/serve/testing/package.h"
#include "loom/serve/testing/speech_response.h"
#include "loom/serve/testing/stalled_http_client.h"
#include "loom/service/telemetry/latency.h"
#include "loom/service/telemetry/lifecycle.h"
#include "loom/service/telemetry/record.h"
#include "loom/service/telemetry/testing.h"

IREE_FLAG(string, model_source, "", "Speech fixture bootstrap source.");

namespace {

using loom_runtime::testing::MappingQueue;
using loom_serve::testing::AcquireApplication;
using loom_serve::testing::kSpeechSlabSize;
using loom_serve::testing::ObservationCount;
using loom_serve::testing::OpenSpeech;
using loom_serve::testing::ParseSpeechHttpResponse;
using loom_serve::testing::SpeechElasticBacking;
using loom_serve::testing::SpeechHttpResponse;
using loom_serve::testing::SpeechStream;
using loom_serve::testing::SpeechWorkerCount;

class SourceSpeechServiceTest : public ::testing::TestWithParam<bool> {
 protected:
  static void WriteCheckpoint(const std::string& path,
                              const std::string& header,
                              const std::vector<float>& values) {
    std::ofstream file(path, std::ios::binary);
    uint8_t length[8];
    iree_unaligned_store_le_u64(length, header.size());
    file.write(reinterpret_cast<const char*>(length), sizeof(length));
    file.write(header.data(), header.size());
    for (float value : values) {
      uint8_t bytes[4];
      iree_unaligned_store_le_f32(bytes, value);
      file.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
    }
    file.close();
    ASSERT_TRUE(file.good());
  }

  void SetUp() override {
    IREE_ASSERT_OK(AcquireApplication(allocator_, &host_, &group_));
    directory_ =
        std::filesystem::path(FLAG_model_source).parent_path().string();
    if (GetParam()) {
      assets_ = iree::testing::MakeTempFilePath("speech_assets");
      ASSERT_TRUE(std::filesystem::create_directory(assets_));
      ASSERT_TRUE(
          std::filesystem::copy_file(directory_ + "/variants/tokenizer.json",
                                     assets_ + "/tokenizer.json"));
      // Phase tensors span a second file in the same source-declared domain.
      // The voice archive repeats a key but retains independent ownership.
      const std::string factor =
          R"({"factor":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
      ASSERT_NO_FATAL_FAILURE(
          WriteCheckpoint(assets_ + "/weights.safetensors", factor, {0.5f}));
      ASSERT_NO_FATAL_FAILURE(
          WriteCheckpoint(assets_ + "/voices.safetensors", factor, {0.25f}));
      ASSERT_NO_FATAL_FAILURE(WriteCheckpoint(
          assets_ + "/phases.safetensors",
          R"({"encoder":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)"
          R"("decoder":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})",
          {0.125f, 4.0f}));
    }
  }

  loom_runtime_pool_t* model_pool() const {
    return private_pool_ ? private_pool_
                         : loom_runtime_device_group_pool_at(group_, 0);
  }

  iree_status_t AllocateModel(bool weighted,
                              loom_serve_speech_model_t** out_model) {
    const iree_string_view_t providers[] = {IREE_SVL("generate.loom"),
                                            IREE_SVL("variants/weights.loom")};
    const loom_serve_speech_model_options_t options = {
        .sources =
            {
                .base_directory = iree_make_cstring_view(directory_.c_str()),
                .prepare = weighted ? IREE_SV("variants/prepare.loom")
                                    : IREE_SV("prepare.loom"),
                .control = IREE_SV("control.loom"),
                .count = weighted ? 2u : 1u,
                .values = providers,
            },
        .asset_directory = weighted ? iree_make_cstring_view(assets_.c_str())
                                    : iree_string_view_empty(),
    };
    return loom_serve_speech_model_allocate(
        loom_runtime_device_group_at(group_, 0), model_pool(), &options,
        allocator_, out_model);
  }

  void LoadModel() {
    IREE_ASSERT_OK(AllocateModel(GetParam(), &model_));
    generator_ = loom_serve_speech_model_generator(model_);
    EXPECT_EQ(generator_.tokenizer != nullptr, GetParam());
    EXPECT_EQ(generator_.format.sample_rate, 24000u);
    EXPECT_EQ(generator_.format.channels, 1u);
    EXPECT_EQ(generator_.block_capacity, 5u);
    EXPECT_EQ(generator_.request_capacity, 4u);
    EXPECT_EQ(generator_.batch_units, 4u);
  }

  void TearDown() override {
    if (http_.joinable()) {
      loom_serve_http_server_request_stop(server_);
      IREE_EXPECT_OK(http_.Join());
    }
    if (service_) {
      AdvanceUntil(
          [&] {
            return !interface_.runtime.vtable->is_pending(
                interface_.runtime.self);
          },
          LOOM_RUNTIME_SERVICE_FLAG_STOPPING);
      interface_.runtime.vtable->set_observer(interface_.runtime.self, {});
      loom_serve_speech_service_free(service_);
    }
    IREE_EXPECT_OK(loom_serve_http_listener_free(listener_));
    loom_serve_http_server_free(server_);
    IREE_EXPECT_OK(loom_serve_speech_model_free(model_));
    if (private_pool_) {
      IREE_EXPECT_OK(loom_runtime_test_workspace_await_idle(
          loom_runtime_pool_workspace(private_pool_)));
      IREE_EXPECT_OK(loom_runtime_pool_free(private_pool_));
    }
  }

  void CreateServer() {
    const auto options = loom_serve_http_server_options_default();
    IREE_ASSERT_OK(
        loom_serve_http_server_allocate(loom_runtime_host_proactor_pool(host_),
                                        &options, allocator_, &server_));
    auto listener_options = loom_serve_http_listener_options_default();
    listener_options.address = IREE_SV("127.0.0.1:0");
    IREE_ASSERT_OK(loom_serve_http_listener_allocate(server_, &listener_options,
                                                     allocator_, &listener_));
    IREE_ASSERT_OK(http_.Initialize(server_, listener_));
  }

  void StartManaged() {
    ASSERT_EQ(model_, nullptr);
    ASSERT_NO_FATAL_FAILURE(CreateServer());
    http_.Start([this]() -> iree_status_t {
      const loom_serve_model_registration_options_t options = {
          .device_group = group_,
          .heartbeat_interval = 0,
      };
      loom_serve_registry_t* registry = nullptr;
      IREE_RETURN_IF_ERROR(loom_serve_registry_allocate(
          0, nullptr, 2, loom_serve_model_registration_factory(&options),
          allocator_, &registry));
      iree_status_t status = loom_serve_router_run(
          loom_runtime_host_executor(host_), server_, registry,
          {
              .request_quota = 8,
              .holding_capacity = 8,
              .resources = {.device_group = group_},
          },
          allocator_);
      return iree_status_join(status, loom_serve_registry_free(registry));
    });
  }

  void StartManual(
      loom_service_history_mode_t history_mode = LOOM_SERVICE_HISTORY_DEFAULT) {
    if (!model_) {
      ASSERT_NO_FATAL_FAILURE(LoadModel());
    }
    ASSERT_NO_FATAL_FAILURE(CreateServer());
    const loom_serve_speech_service_options_t options = {
        .name = IREE_SV("speech"),
        .pending_capacity = 4,
        .heartbeat_interval = 0,
        .history_mode = history_mode,
        .diagnostic_sink =
            loom_service::testing::CollectDiagnostics(&diagnostics_),
    };
    IREE_ASSERT_OK(loom_serve_speech_service_allocate(
        host_, generator_, &options, nullptr, allocator_, &service_));
    interface_ = loom_serve_speech_service_interface(service_);
    interface_.runtime.vtable->set_observer(
        interface_.runtime.self,
        {[](void* self) {
           iree_notification_post(static_cast<iree_notification_t*>(self),
                                  IREE_ALL_WAITERS);
         },
         loom_serve_http_server_notification(server_)});
  }

  template <typename Predicate>
  void AdvanceUntil(Predicate ready, loom_runtime_service_flags_t flags = 0) {
    auto* notification = loom_serve_http_server_notification(server_);
    while (!ready()) {
      const auto ticket = iree_notification_prepare_wait(notification);
      bool progress = false;
      auto status = interface_.runtime.vtable->advance(interface_.runtime.self,
                                                       flags, &progress);
      if (ready() || progress || !iree_status_is_ok(status)) {
        iree_notification_cancel_wait(notification);
      } else {
        iree_notification_commit_wait(notification, ticket, IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      }
      IREE_ASSERT_OK(status);
      loom_runtime_telemetry_record_t record;
      while (interface_.telemetry.stream &&
             loom_runtime_telemetry_stream_read(interface_.telemetry.stream,
                                                &telemetry_cursor_, &record) ==
                 LOOM_RUNTIME_TELEMETRY_READ_RECORD) {
        if (record.event == &LOOM_SERVICE_TELEMETRY_BATCH_SUBMIT) {
          loom_service_telemetry_batch_record_t batch;
          std::memcpy(&batch, record.data.words, sizeof(batch));
          largest_batch_ = std::max(largest_batch_, batch.requests);
        }
      }
    }
  }

  void Accept(int client, loom_serve_http_claim_t** connection) {
    const loom_serve_http_request_t* request = nullptr;
    IREE_ASSERT_OK(http_.TakeRequest(client, connection, &request));
    interface_.http.accept(interface_.http.self, *connection, 0);
  }

  int Send(const std::string& method, const std::string& target,
           const std::string& body = "") {
    const std::string request = method + " " + target +
                                " HTTP/1.1\r\nHost: local\r\nContent-Type: "
                                "application/json\r\nContent-Length: " +
                                std::to_string(body.size()) + "\r\n\r\n" + body;
    int client = -1;
    [&] { IREE_ASSERT_OK(http_.Send(request, &client)); }();
    return client;
  }

  std::string Read(int client) {
    std::string response;
    [&] { IREE_ASSERT_OK(http_.Read(client, false, &response)); }();
    return response;
  }

  static std::string Request(const char* voice = "positive",
                             const std::string& input = "hi",
                             uint64_t seed = 3) {
    return std::string(R"({"model":"speech","input":")") + input +
           R"(","voice":")" + voice + R"(","seed":")" + std::to_string(seed) +
           R"(","response_format":"pcm"})";
  }

  static void CheckAudio(const std::string& response, size_t frames,
                         int sign = 1, uint64_t seed = 3,
                         bool complete = true) {
    ASSERT_EQ(response.find("HTTP/1.1 200 OK\r\n"), 0u) << response;
    SpeechHttpResponse parsed;
    IREE_ASSERT_OK(ParseSpeechHttpResponse(response, !complete, &parsed));
    EXPECT_NE(parsed.headers.find(
                  "\r\nContent-Type: audio/pcm;rate=24000;channels=1"),
              std::string::npos);
    EXPECT_NE(parsed.headers.find("\r\nTransfer-Encoding: chunked"),
              std::string::npos);
    EXPECT_NE(parsed.headers.find("\r\nTrailer: Loom-Request-Metrics"),
              std::string::npos);
    EXPECT_EQ(parsed.complete, complete);
    ASSERT_EQ(parsed.audio.size(), frames * 2);
    for (size_t i = 0; i < frames; ++i) {
      const int16_t expected =
          sign * static_cast<int16_t>((i + seed) % 8) * 4096;
      EXPECT_EQ(iree_unaligned_load_le_u16(parsed.audio.data() + i * 2),
                static_cast<uint16_t>(expected));
    }
    if (complete) {
      EXPECT_NE(parsed.metrics.find("{\"sample_rate\":24000,\"channels\":1"),
                std::string::npos);
      EXPECT_NE(
          parsed.metrics.find("\"output_frames\":" + std::to_string(frames)),
          std::string::npos);
      EXPECT_NE(parsed.metrics.find("\"service_ms\":"), std::string::npos);
      EXPECT_EQ(parsed.metrics.find("\"first_audio_ms\":") != std::string::npos,
                frames != 0);
    } else {
      EXPECT_TRUE(parsed.metrics.empty());
    }
  }

  iree_status_t Prepare(const loom_serve_speech_generator_t& generator,
                        const char* voice, uint64_t seed, void** invocation,
                        size_t row = 0, const char* text = "hi") {
    loom_serve_speech_request_t request;
    const std::string json = std::string(R"({"model":"speech","input":")") +
                             text + R"(","voice":")" + voice +
                             R"(","response_format":"pcm","seed":")" +
                             std::to_string(seed) + "\"}";
    IREE_RETURN_IF_ERROR(loom_serve_speech_request_initialize(
                             iree_make_string_view(json.data(), json.size()),
                             IREE_SV("speech"), allocator_, &request)
                             .status);
    loom_service_input_rejection_t rejection = {};
    iree_status_t status = generator.prepare(generator.self, row, &request,
                                             nullptr, invocation, &rejection);
    loom_serve_speech_request_deinitialize(&request);
    if (!iree_status_is_ok(status)) {
      iree_status_free(rejection.status);
      return status;
    }
    return rejection.status;
  }

  iree_status_t Admit(void* invocation) {
    loom_runtime_residency_admission_t admission;
    loom_runtime_execution_frontier_t frontier;
    IREE_RETURN_IF_ERROR(generator_.try_admit(generator_.self, invocation,
                                              &admission, &frontier));
    EXPECT_EQ(admission, LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED);
    IREE_RETURN_IF_ERROR(Wait(frontier));
    generator_.complete_admit(generator_.self, invocation);
    return iree_ok_status();
  }

  iree_status_t Wait(const loom_runtime_execution_frontier_t& frontier) {
    iree_status_t status = iree_ok_status();
    for (size_t i = 0; i < 2 && iree_status_is_ok(status); ++i) {
      status = loom_runtime_workspace_wait(
          loom_runtime_pool_workspace(model_pool()), frontier.semaphores[i],
          frontier.values[i]);
    }
    return status;
  }

  iree_status_t Retire(void* invocation) {
    bool complete = false;
    while (!complete) {
      loom_runtime_execution_frontier_t frontier;
      IREE_RETURN_IF_ERROR(generator_.release(generator_.self, invocation,
                                              &complete, &frontier));
      if (!complete) {
        IREE_RETURN_IF_ERROR(Wait(frontier));
      }
    }
    return iree_ok_status();
  }

  iree_status_t Submit(const loom_serve_speech_generator_t& generator,
                       const std::vector<void*>& invocations,
                       loom_runtime_execution_frontier_t* frontier) {
    uint64_t units = 0;
    uint64_t tag = 0;
    for (size_t i = 0; i < invocations.size(); ++i) {
      loom_serve_speech_work_t work;
      IREE_RETURN_IF_ERROR(
          generator.prepare_work(generator.self, invocations[i], &work));
      if (i) {
        EXPECT_EQ(work.tag, tag);
      }
      tag = work.tag;
      units += work.units;
    }
    EXPECT_LE(units, generator.batch_units);
    IREE_RETURN_IF_ERROR(generator.prepare_batch(
        generator.self, invocations.size(), invocations.data()));
    return generator.submit(generator.self, frontier);
  }

  iree_status_t Generate(const loom_serve_speech_generator_t& generator,
                         void* invocation, size_t stop_frames,
                         std::vector<float>* samples,
                         std::vector<size_t>* blocks = nullptr) {
    bool complete = false;
    while (!complete && samples->size() < stop_frames) {
      loom_runtime_execution_frontier_t frontier;
      IREE_RETURN_IF_ERROR(Submit(generator, {invocation}, &frontier));
      IREE_RETURN_IF_ERROR(Wait(frontier));
      loom_serve_speech_block_t block;
      IREE_RETURN_IF_ERROR(generator.collect(generator.self, 0, &block));
      EXPECT_EQ(block.position, samples->size());
      if (blocks) {
        blocks->push_back(block.frame_count);
      }
      for (size_t i = 0; i < block.frame_count; ++i) {
        samples->push_back(
            iree_unaligned_load_le_f32(block.samples.data + i * sizeof(float)));
      }
      complete = block.complete;
      generator.release_batch(generator.self);
    }
    return iree_ok_status();
  }

  // Process application owns the host/device through global test teardown.
  iree_allocator_t allocator_ = iree_allocator_system();
  // Shared worker owner, retained by the device group.
  loom_runtime_host_t* host_ = nullptr;
  // Exact device/queue group for the current provider registration.
  loom_runtime_device_group_t* group_ = nullptr;
  // Forwards the private pool's mapping submissions through pool teardown.
  MappingQueue mapping_queue_;
  // Optional shared storage for the standalone cold and warm generators.
  loom_runtime_pool_t* private_pool_ = nullptr;
  // Prepared source model, owning failed or unfinished invocations as well.
  loom_serve_speech_model_t* model_ = nullptr;
  // Borrowed callbacks into model_.
  loom_serve_speech_generator_t generator_ = {};
  // Source asset base retained through asynchronous registration.
  std::string directory_;
  // Checkpoint files remain alive through model and registration retirement.
  std::string assets_ = ".";
  // Loopback HTTP owner, created only by endpoint tests.
  loom_serve_http_server_t* server_ = nullptr;
  // Listener outlives every connected client and service turn.
  loom_serve_http_listener_t* listener_ = nullptr;
  // Readiness-driven client and optional outer router thread.
  loom_serve::testing::HttpHarness http_;
  // Optional manually driven production service, joined before model teardown.
  loom_serve_speech_service_t* service_ = nullptr;
  // Borrowed service operations, used only by the serialized test owner.
  loom_serve_service_t interface_ = {};
  // Trusted reports from the manually driven service.
  std::vector<loom_service::testing::RequestDiagnostic> diagnostics_;
  // Absolute cursor observing every numerical cohort at bounded owner turns.
  uint64_t telemetry_cursor_ = 0;
  // Largest actual source invocation observed through production telemetry.
  uint64_t largest_batch_ = 0;
};

// Managed registration owns model loading and runs under its own suite filter.
using RegisteredSourceSpeechServiceTest = SourceSpeechServiceTest;

TEST_P(SourceSpeechServiceTest, SourceStagesPublishVariableAndEmptyBlocks) {
  ASSERT_NO_FATAL_FAILURE(LoadModel());
  for (int sign : {1, -1}) {
    void* invocation = nullptr;
    IREE_ASSERT_OK(Prepare(generator_, sign == 1 ? "positive" : "negative", 3,
                           &invocation));
    IREE_ASSERT_OK(Admit(invocation));
    std::vector<float> samples;
    std::vector<size_t> blocks;
    IREE_ASSERT_OK(
        Generate(generator_, invocation, SIZE_MAX, &samples, &blocks));
    EXPECT_EQ(blocks, (std::vector<size_t>{0, 3, 0, 3, 5, 3, 3}));
    ASSERT_EQ(samples.size(), 17u);
    for (size_t i = 0; i < samples.size(); ++i) {
      EXPECT_EQ(samples[i], sign * static_cast<float>((i + 3) % 8) * 0.125f);
    }
    IREE_ASSERT_OK(Retire(invocation));
  }
}

TEST_P(SourceSpeechServiceTest, RowCapacityDenialLeavesParametersCold) {
  ASSERT_NO_FATAL_FAILURE(LoadModel());
  auto* storage_owner = model_pool();
  auto* pool = loom_runtime_pool_memory(storage_owner);
  auto* residency = loom_serve_speech_model_residency(model_);
  loom_runtime_storage_statistics_t peer_statistics = {};
  const auto release_peer = [](loom_runtime_virtual_buffer_t* buffer) {
    IREE_EXPECT_OK(loom_runtime_virtual_buffer_free(buffer));
  };
  std::unique_ptr<loom_runtime_virtual_buffer_t, decltype(release_peer)> peer(
      nullptr, release_peer);
  if (pool) {
    // Leave room for parameters and two state pages, but the real source row
    // requires input, conditioning, and stream pages as one admission.
    const uint64_t peer_bytes =
        loom_runtime_memory_pool_limit(pool) -
        loom_runtime_residency_statistics(residency).reserved_bytes -
        2 * kSpeechSlabSize;
    loom_runtime_virtual_buffer_t* buffer = nullptr;
    IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
        pool, loom_runtime_pool_state_geometry(storage_owner), peer_bytes, 16,
        &peer_statistics, &buffer));
    peer.reset(buffer);
    IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(buffer, 0, peer_bytes));
  } else {
    // Fixed models own every row and checkpoint address from registration.
    // Leave a second copy one byte short of the first model's native cost.
    IREE_ASSERT_OK(loom_runtime_test_pool_trim_and_drain(storage_owner, 0));
    const auto before = loom_runtime_pool_statistics(storage_owner).storage;
    auto* budget = loom_runtime_pool_fixed_source(storage_owner)->budget;
    const uint64_t cost = iree_hal_memory_budget_charged(budget);
    ASSERT_GT(cost, 0u);
    EXPECT_EQ(cost, before.bytes_committed);
    iree_hal_memory_credit_t held;
    ASSERT_TRUE(iree_hal_memory_budget_try_reserve(
        budget, iree_hal_memory_budget_limit(budget) - 2 * cost + 1, &held));
    loom_serve_speech_model_t* second = nullptr;
    iree_status_t status = AllocateModel(GetParam(), &second);
    iree_hal_memory_credit_return(&held);
    IREE_ASSERT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
    EXPECT_EQ(second, nullptr);
    EXPECT_EQ(loom_runtime_pool_statistics(storage_owner).storage.reserve_count,
              before.reserve_count);
    EXPECT_EQ(iree_hal_memory_budget_charged(budget), cost);
    EXPECT_EQ(loom_runtime_residency_activity(residency).activations, 0u);

    IREE_ASSERT_OK(AllocateModel(GetParam(), &second));
    EXPECT_EQ(iree_hal_memory_budget_charged(budget), 2 * cost);
    IREE_ASSERT_OK(loom_serve_speech_model_free(second));
  }
  void* invocation = nullptr;
  IREE_ASSERT_OK(Prepare(generator_, "positive", 3, &invocation));
  if (pool) {
    const uint64_t live = loom_runtime_memory_pool_live_bytes(pool);
    loom_runtime_residency_admission_t admission;
    loom_runtime_execution_frontier_t frontier;
    IREE_ASSERT_OK(generator_.try_admit(generator_.self, invocation, &admission,
                                        &frontier));
    ASSERT_EQ(admission, LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY);
    EXPECT_EQ(loom_runtime_memory_pool_live_bytes(pool), live);
    EXPECT_EQ(loom_runtime_residency_activity(residency).activations, 0u);
    peer.reset();
    IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
  }
  IREE_ASSERT_OK(Admit(invocation));
  std::vector<float> samples;
  IREE_ASSERT_OK(Generate(generator_, invocation, SIZE_MAX, &samples));
  std::vector<float> expected(17);
  for (size_t i = 0; i < expected.size(); ++i) {
    expected[i] = static_cast<float>((i + 3) % 8) * 0.125f;
  }
  EXPECT_EQ(samples, expected);
  IREE_ASSERT_OK(Retire(invocation));
}

TEST_P(SourceSpeechServiceTest,
       ColdStateTransitionsPreserveWarmWaveformProgress) {
  if (SpeechElasticBacking()) {
    // Isolate the mappings from earlier tests. Both generators still share
    // the same budget, workspace, and native allocation queue.
    auto* device = loom_runtime_device_group_at(group_, 0);
    mapping_queue_.Initialize(loom_runtime_device_transfer_queue(device));
    const auto limit =
        loom_runtime_memory_pool_limit(loom_runtime_pool_memory(model_pool()));
    IREE_ASSERT_OK(loom_runtime_test_pool_allocate_elastic(
        device, &mapping_queue_, kSpeechSlabSize, limit, &private_pool_));
  }
  ASSERT_NO_FATAL_FAILURE(LoadModel());
  auto* memory = loom_runtime_pool_memory(model_pool());
  // Repeat elastic admission with the pages returned by the first cold row.
  for (int pass = 0; pass < (memory ? 2 : 1); ++pass) {
    SCOPED_TRACE(pass);
    void* warm = nullptr;
    IREE_ASSERT_OK(Prepare(generator_, "positive", 3, &warm));
    IREE_ASSERT_OK(Admit(warm));
    std::vector<float> warm_samples;
    IREE_ASSERT_OK(Generate(generator_, warm, 3, &warm_samples));
    ASSERT_EQ(warm_samples.size(), 3u);

    loom_serve_speech_model_t* model = nullptr;
    IREE_ASSERT_OK(AllocateModel(/*weighted=*/false, &model));
    const auto release_model = [](loom_serve_speech_model_t* value) {
      IREE_EXPECT_OK(loom_serve_speech_model_free(value));
    };
    const std::unique_ptr<loom_serve_speech_model_t, decltype(release_model)>
        owner(model, release_model);
    const auto cold = loom_serve_speech_model_generator(model);
    void* invocation = nullptr;
    IREE_ASSERT_OK(Prepare(cold, "negative", 5, &invocation));

    if (memory) {
      if (pass == 0) {
        // Force warm generation to acquire workspace during the cold bind.
        IREE_ASSERT_OK(loom_runtime_test_pool_trim_and_drain(model_pool(), 0));
      } else {
        IREE_ASSERT_OK(loom_runtime_memory_pool_await(memory));
      }
    }

    loom_runtime_execution_frontier_t frontier;
    std::set<iree_hal_buffer_t*> bound;
    const auto advance_warm =
        [&](const MappingQueue::Gate& gate,
            iree_hal_memory_mapping_operation_t operation) {
          const bool binding =
              operation == IREE_HAL_MEMORY_MAPPING_OPERATION_BIND;
          iree_hal_semaphore_t* mapped = nullptr;
          if (memory) {
            // Only the cold row may submit a mapping before capture. Its
            // operation owns the completion semaphore until the next cold
            // generator turn.
            ASSERT_NO_FATAL_FAILURE(gate.WaitForCapture(frontier.semaphores[0],
                                                        frontier.values[0]));
            const auto batch = mapping_queue_.WaitForMappings(1);
            mapping_queue_.ClearMappings();
            ASSERT_EQ(batch.size(), 1u);
            ASSERT_EQ(batch[0].updates.size(), binding ? 3u : 2u);
            for (const auto& update : batch[0].updates) {
              ASSERT_EQ(update.operation, operation);
              EXPECT_EQ(update.target_range.byte_offset, 0u);
              EXPECT_EQ(update.target_range.byte_length, kSpeechSlabSize);
              if (binding) {
                EXPECT_TRUE(bound.insert(update.target).second);
              } else {
                EXPECT_EQ(bound.erase(update.target), 1u);
              }
            }
            mapped = batch[0].signal;
          }
          IREE_ASSERT_OK(Generate(generator_, warm, binding ? 6 : SIZE_MAX,
                                  &warm_samples));
          ASSERT_EQ(warm_samples.size(), binding ? 6u : 17u);
          if (memory) {
            uint64_t value = 0;
            IREE_ASSERT_OK(iree_hal_semaphore_query(mapped, &value));
            EXPECT_EQ(value, 0u);
            IREE_ASSERT_OK(
                iree_hal_semaphore_query(frontier.semaphores[0], &value));
            EXPECT_LT(value, frontier.values[0]);
          }
        };

    {
      MappingQueue::Gate gate;
      const uint64_t live =
          memory ? loom_runtime_memory_pool_live_bytes(memory) : 0;
      const uint64_t last_slab =
          memory ? loom_runtime_memory_pool_query_slabs(memory, 0, nullptr) : 0;
      if (memory) {
        IREE_ASSERT_OK(gate.Arm(mapping_queue_));
      }
      loom_runtime_residency_admission_t admission;
      IREE_ASSERT_OK(
          cold.try_admit(cold.self, invocation, &admission, &frontier));
      ASSERT_EQ(admission, LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED);
      if (memory) {
        EXPECT_EQ(loom_runtime_memory_pool_live_bytes(memory),
                  live + 3 * kSpeechSlabSize);
        EXPECT_EQ(loom_runtime_memory_pool_snapshot(memory).pending_bytes,
                  3 * kSpeechSlabSize);
        // Admission issues a new slab serial only when physical backing grows.
        const uint64_t admitted_slab =
            loom_runtime_memory_pool_query_slabs(memory, 0, nullptr);
        if (pass == 0) {
          EXPECT_GT(admitted_slab, last_slab);
        } else {
          EXPECT_EQ(admitted_slab, last_slab);
        }
      }
      ASSERT_NO_FATAL_FAILURE(
          advance_warm(gate, IREE_HAL_MEMORY_MAPPING_OPERATION_BIND));
    }
    IREE_ASSERT_OK(Wait(frontier));
    cold.complete_admit(cold.self, invocation);
    std::vector<float> cold_samples;
    IREE_ASSERT_OK(Generate(cold, invocation, SIZE_MAX, &cold_samples));
    ASSERT_EQ(cold_samples.size(), 17u);
    for (size_t i = 0; i < cold_samples.size(); ++i) {
      EXPECT_EQ(cold_samples[i], -static_cast<float>((i + 5) % 8) * 0.125f);
    }

    bool complete = false;
    {
      MappingQueue::Gate gate;
      const uint64_t live =
          memory ? loom_runtime_memory_pool_live_bytes(memory) : 0;
      if (memory) {
        IREE_ASSERT_OK(gate.Arm(mapping_queue_));
      }
      IREE_ASSERT_OK(cold.release(cold.self, invocation, &complete, &frontier));
      ASSERT_EQ(complete, !memory);
      if (memory) {
        // The row returns input and stream storage while keeping conditioning.
        EXPECT_EQ(loom_runtime_memory_pool_live_bytes(memory), live);
        EXPECT_EQ(loom_runtime_memory_pool_snapshot(memory).releasing_bytes,
                  2 * kSpeechSlabSize);
      }
      ASSERT_NO_FATAL_FAILURE(
          advance_warm(gate, IREE_HAL_MEMORY_MAPPING_OPERATION_UNBIND));
    }
    if (!complete) {
      IREE_ASSERT_OK(Wait(frontier));
      IREE_ASSERT_OK(cold.release(cold.self, invocation, &complete, &frontier));
      ASSERT_TRUE(complete);
    }
    for (size_t i = 0; i < warm_samples.size(); ++i) {
      EXPECT_EQ(warm_samples[i], static_cast<float>((i + 3) % 8) * 0.125f);
    }
    IREE_ASSERT_OK(Retire(warm));
  }
}

TEST_P(SourceSpeechServiceTest, RejectionAndCancellationPreserveReusableModel) {
  ASSERT_NO_FATAL_FAILURE(LoadModel());
  void* invocation = nullptr;
  iree_status_t rejected = Prepare(generator_, "unknown!", 1, &invocation);
  EXPECT_EQ(iree_status_code(rejected), IREE_STATUS_INVALID_ARGUMENT);
  iree_status_free(rejected);
  EXPECT_EQ(invocation, nullptr);
  IREE_ASSERT_OK(Prepare(generator_, "positive", 1, &invocation));
  IREE_ASSERT_OK(Admit(invocation));
  std::vector<float> samples;
  IREE_ASSERT_OK(Generate(generator_, invocation, 3, &samples));
  ASSERT_EQ(samples.size(), 3u);
  IREE_ASSERT_OK(Retire(invocation));
  IREE_ASSERT_OK(Prepare(generator_, "positive", 1, &invocation));
  IREE_ASSERT_OK(Admit(invocation));
  samples.clear();
  IREE_ASSERT_OK(Generate(generator_, invocation, SIZE_MAX, &samples));
  ASSERT_EQ(samples.size(), 17u);
  for (size_t i = 0; i < samples.size(); ++i) {
    EXPECT_EQ(samples[i], static_cast<float>((i + 1) % 8) * 0.125f);
  }
  IREE_ASSERT_OK(Retire(invocation));
}

TEST_P(SourceSpeechServiceTest, CohortsPreserveIndependentResidentProgress) {
  ASSERT_NO_FATAL_FAILURE(LoadModel());
  struct loom_serve_test_speech_request_t {
    // Source handle owns one stable row until completion or cancellation.
    void* invocation = nullptr;
    // Copied waveform survives cohort feedback reuse.
    std::vector<float> samples;
    // Request-specific voice and random sequence identity.
    int sign = 1;
    // Per-request seed, independent of neighbors and packed ordinal.
    uint64_t seed = 0;
    // Expected complete waveform length from immutable input.
    size_t frames = 0;
  } requests[5];
  const char* texts[] = {"a", "abc", "abcdef", "abcdefgh", "new"};
  auto start = [&](size_t index, size_t row) {
    auto& request = requests[index];
    request.sign = index % 2 ? -1 : 1;
    request.seed = 17 + index * 13;
    request.frames = std::string(texts[index]).size() * 8 + 1;
    IREE_ASSERT_OK(
        Prepare(generator_, request.sign > 0 ? "positive" : "negative",
                request.seed, &request.invocation, row, texts[index]));
    IREE_ASSERT_OK(Admit(request.invocation));
    // Initialization is a distinct compatible phase, collected after
    // retirement.
    loom_runtime_execution_frontier_t frontier;
    IREE_ASSERT_OK(Submit(generator_, {request.invocation}, &frontier));
    IREE_ASSERT_OK(Wait(frontier));
    loom_serve_speech_block_t block;
    IREE_ASSERT_OK(generator_.collect(generator_.self, 0, &block));
    EXPECT_EQ(block.frame_count, 0u);
    EXPECT_FALSE(block.complete);
    generator_.release_batch(generator_.self);
  };
  auto run = [&](const std::vector<size_t>& selected, size_t cancelled) {
    std::vector<void*> invocations;
    for (size_t index : selected) {
      invocations.push_back(requests[index].invocation);
    }
    loom_runtime_execution_frontier_t frontier;
    IREE_ASSERT_OK(Submit(generator_, invocations, &frontier));
    // Cancellation after acceptance cannot remove an original batch ordinal.
    // Its storage remains live until the complete cohort has retired.
    IREE_ASSERT_OK(Wait(frontier));
    std::vector<size_t> finished;
    for (size_t ordinal = 0; ordinal < selected.size(); ++ordinal) {
      const size_t index = selected[ordinal];
      auto& request = requests[index];
      loom_serve_speech_block_t block;
      IREE_ASSERT_OK(generator_.collect(generator_.self, ordinal, &block));
      EXPECT_EQ(block.position, request.samples.size());
      for (size_t i = 0; i < block.frame_count; ++i) {
        request.samples.push_back(
            iree_unaligned_load_le_f32(block.samples.data + i * 4));
      }
      if (block.complete || index == cancelled) {
        finished.push_back(index);
      }
    }
    generator_.release_batch(generator_.self);
    for (size_t index : finished) {
      IREE_ASSERT_OK(Retire(requests[index].invocation));
      requests[index].invocation = nullptr;
    }
  };
  size_t tick = 0;
  size_t largest_cohort = 0;
  size_t paused_samples = 0;
  uint64_t full_live_bytes = 0;
  auto* storage_owner = model_pool();
  const auto initial = loom_runtime_pool_statistics(storage_owner).retained;
  const auto workspace = loom_runtime_workspace_memory_usage(
      loom_runtime_pool_workspace(storage_owner));
  EXPECT_EQ(initial.committed_bytes,
            initial.cached_bytes + workspace.committed_bytes);
  bool live = true;
  while (live) {
    if (tick < 4) {
      ASSERT_NO_FATAL_FAILURE(start(tick, tick));
    } else if (tick == 4) {
      ASSERT_EQ(requests[0].invocation, nullptr);
      ASSERT_NO_FATAL_FAILURE(start(4, 0));
      paused_samples = requests[2].samples.size();
    }
    std::vector<size_t> selected;
    for (size_t i = 0; i < 5; ++i) {
      const size_t index = tick % 2 ? 4 - i : i;
      // A stalled consumer only makes its own request ineligible.
      if (index == 2 && tick >= 4 && tick < 9) {
        continue;
      }
      if (requests[index].invocation) {
        selected.push_back(index);
      }
    }
    if (selected.size() > largest_cohort) {
      largest_cohort = selected.size();
    }
    if (!selected.empty()) {
      ASSERT_NO_FATAL_FAILURE(run(selected, tick == 4 ? 1 : SIZE_MAX));
    }
    if (tick == 3) {
      const auto memory = loom_runtime_pool_statistics(storage_owner).retained;
      full_live_bytes = memory.committed_bytes - memory.cached_bytes;
    }
    if (tick >= 4 && tick < 9) {
      EXPECT_EQ(requests[2].samples.size(), paused_samples);
    }
    live = tick < 4;
    for (const auto& request : requests) {
      live |= request.invocation != nullptr;
    }
    ++tick;
  }
  EXPECT_EQ(largest_cohort, 4u);
  if (SpeechElasticBacking()) {
    IREE_ASSERT_OK(loom_runtime_memory_pool_await(
        loom_runtime_pool_memory(storage_owner)));
    const auto idle = loom_runtime_pool_statistics(storage_owner).retained;
    // Releasing an individual row cannot trim slabs shared by live neighbors.
    // The last release reclaims input/history; reusable conditioning survives.
    EXPECT_EQ(idle.reserved_bytes, initial.reserved_bytes);
    EXPECT_EQ(full_live_bytes - (idle.committed_bytes - idle.cached_bytes),
              2 * kSpeechSlabSize);
  }
  for (size_t index = 0; index < 5; ++index) {
    const auto& request = requests[index];
    if (index == 1) {
      EXPECT_LT(request.samples.size(), request.frames);
    } else {
      EXPECT_EQ(request.samples.size(), request.frames);
    }
    for (size_t i = 0; i < request.samples.size(); ++i) {
      EXPECT_EQ(
          request.samples[i],
          request.sign * static_cast<float>((i + request.seed) % 8) * 0.125f)
          << "request " << index << " sample " << i;
    }
  }
}

TEST_P(RegisteredSourceSpeechServiceTest,
       DynamicRegistrationStandardEndpointAndRemoval) {
  ASSERT_NO_FATAL_FAILURE(StartManaged());
  const std::string definition =
      GetParam()
          ? R"({"kind":"speech","prepare":"variants/prepare.loom",)"
            R"("control":"control.loom","sources":["generate.loom",)"
            R"("variants/weights.loom"],"pending_requests":4,"assets":")" +
                assets_ + "\"}"
          : loom_serve::testing::ReadDefinition(directory_);
  const std::string declaration =
      R"({"name":"speech","base_directory":")" +
      std::filesystem::absolute(directory_).string() + R"(","definition":)" +
      definition + "}";
  const auto registered =
      Read(Send("POST", "/v1/models/register", declaration));
  ASSERT_EQ(registered.find("HTTP/1.1 202"), 0u) << registered;
  CheckAudio(Read(Send("POST", "/v1/audio/speech", Request())), 17);
  const auto events =
      Read(Send("POST", "/v1/audio/speech",
                R"({"model":"speech","input":"hi","voice":"positive","seed":3,)"
                R"("response_format":"pcm_native","stream_format":"sse"})"));
  ASSERT_EQ(events.find("HTTP/1.1 200"), 0u) << events;
  EXPECT_NE(events.find("text/event-stream"), std::string::npos);
  EXPECT_NE(events.find("event: speech.audio.delta\ndata: {\"position\":0,"),
            std::string::npos);
  EXPECT_NE(events.find("event: speech.audio.done\ndata: {\"frames\":17}\n\n"),
            std::string::npos);
  if (GetParam()) {
    const auto tokens = Read(
        Send("POST", "/tokenize", R"({"model":"speech","content":"aba"})"));
    EXPECT_EQ(tokens.find("HTTP/1.1 200"), 0u) << tokens;
    EXPECT_NE(tokens.find(R"({"tokens":[0,1,0]})"), std::string::npos)
        << tokens;
  }
  const auto rejected =
      Read(Send("POST", "/v1/audio/speech", Request("unknown!")));
  EXPECT_EQ(rejected.find("HTTP/1.1 400"), 0u) << rejected;
  EXPECT_NE(rejected.find("positive or negative voice"), std::string::npos);
  CheckAudio(Read(Send("POST", "/v1/audio/speech", Request("negative"))), 17,
             -1);
  const auto models = Read(Send("GET", "/v1/models"));
  EXPECT_NE(models.find(R"("output_modalities":["audio"])"), std::string::npos);
  EXPECT_EQ(Read(Send("GET", "/healthz")).find("HTTP/1.1 200"), 0u);
  const auto removing = Read(Send("POST", "/v1/models/unregister",
                                  R"({"model":"speech","mode":"drain"})"));
  ASSERT_EQ(removing.find("HTTP/1.1 202"), 0u) << removing;
  // Discovery hides removing models while their names remain reserved.
  // Status retains each incarnation until all of its resources retire.
  for (;;) {
    const auto status = Read(Send("GET", "/v1/status"));
    ASSERT_EQ(status.find("HTTP/1.1 200"), 0u) << status;
    if (status.find(R"("data":[])") != std::string::npos) {
      break;
    }
  }
  const auto retired = Read(Send("GET", "/metrics"));
  EXPECT_NE(retired.find("loom_serve_server_request_duration_seconds_count{"
                         "outcome=\"completed\"} 3\n"),
            std::string::npos);
  EXPECT_NE(retired.find("loom_serve_server_request_duration_seconds_count{"
                         "outcome=\"rejected\"} 1\n"),
            std::string::npos);
  EXPECT_NE(retired.find("loom_serve_server_first_output_seconds_count{} 3\n"),
            std::string::npos);
  const auto replacement =
      Read(Send("POST", "/v1/models/register", declaration));
  ASSERT_EQ(replacement.find("HTTP/1.1 202"), 0u) << replacement;
  CheckAudio(Read(Send("POST", "/v1/audio/speech", Request())), 17);
}

TEST_P(RegisteredSourceSpeechServiceTest,
       UploadedRegistrationOwnsDeferredSpeechSources) {
  ASSERT_NO_FATAL_FAILURE(StartManaged());
  {
    loom_serve::testing::SourcePackage package;
    for (const char* file : {"prepare.loom", "control.loom", "generate.loom"}) {
      IREE_ASSERT_OK(package.AddFile(std::string("model/") + file,
                                     directory_ + "/" + file));
    }
    const std::string declaration =
        R"({"name":"speech","admission":"drained","definition":)" +
        loom_serve::testing::ReadDefinition(directory_) + "}";
    int client = -1;
    IREE_ASSERT_OK(http_.Send(
        package.Request("/v1/models/register", declaration), &client));
    const auto registered = Read(client);
    ASSERT_EQ(registered.find("HTTP/1.1 202"), 0u) << registered;
    EXPECT_NE(registered.find(R"("registration":"registered")"),
              std::string::npos);
  }
  ASSERT_EQ(Read(Send("POST", "/v1/models/undrain", R"({"model":"speech"})"))
                .find("HTTP/1.1 200"),
            0u);
  CheckAudio(Read(Send("POST", "/v1/audio/speech", Request())), 17);
  CheckAudio(Read(Send("POST", "/v1/audio/speech", Request("negative"))), 17,
             -1);
}

TEST_P(SourceSpeechServiceTest,
       FirstAudioPrecedesEofAndResetRetiresBeforeReuse) {
  ASSERT_NO_FATAL_FAILURE(StartManual());
  const auto& interface = interface_;
  auto* notification = loom_serve_http_server_notification(server_);
  int client = Send("POST", "/v1/audio/speech", Request());
  loom_serve_http_claim_t* connection = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client, &connection));
  ASSERT_NE(interface.telemetry.latency, nullptr);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
    return interface.telemetry.counters->batches == 1 &&
           std::string(interface.snapshot(interface.runtime.self).phase) ==
               "ready";
  }));
  // The first source block is empty and publishes neither headers nor audio.
  EXPECT_EQ(ObservationCount(interface.telemetry.latency->first_output), 0u);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
    return interface.telemetry.counters->batches == 2 &&
           std::string(interface.snapshot(interface.runtime.self).phase) ==
               "ready";
  }));
  // The real service has published one three-frame block; no later generation
  // has been submitted. Observe actual socket bytes before advancing it again.
  std::string prefix;
  while (true) {
    IREE_ASSERT_OK(http_.AwaitResponse(client));
    char bytes[256];
    const auto received = recv(client, bytes, sizeof(bytes), 0);
    ASSERT_GT(received, 0);
    prefix.append(bytes, received);
    SpeechHttpResponse parsed;
    iree_status_t status = ParseSpeechHttpResponse(prefix, true, &parsed);
    const bool ready = iree_status_is_ok(status) && parsed.audio.size() >= 6;
    iree_status_free(status);
    if (ready) {
      break;
    }
  }
  CheckAudio(prefix, 3, 1, 3, false);
  EXPECT_EQ(interface.telemetry.counters->completed, 0u);
  EXPECT_EQ(ObservationCount(interface.telemetry.latency->first_output), 1u);
  EXPECT_EQ(ObservationCount(interface.telemetry.latency
                                 ->outcomes[LOOM_SERVICE_TELEMETRY_COMPLETED]),
            0u);
  const linger reset = {1, 0};
  ASSERT_EQ(setsockopt(client, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
            0);
  ASSERT_EQ(close(client), 0);
  iree_notification_await(
      notification,
      [](void* self) {
        return !loom_serve_http_claim_is_open(
            static_cast<loom_serve_http_claim_t*>(self));
      },
      connection, iree_infinite_timeout());
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] { return interface.telemetry.counters->cancelled == 1; }));
  EXPECT_EQ(interface.telemetry.counters->batches, 2u);
  EXPECT_FALSE(interface.runtime.vtable->is_pending(interface.runtime.self));
  EXPECT_EQ(ObservationCount(interface.telemetry.latency
                                 ->outcomes[LOOM_SERVICE_TELEMETRY_CANCELLED]),
            1u);
  EXPECT_EQ(ObservationCount(interface.telemetry.latency->first_output), 1u);
  client = Send("POST", "/v1/audio/speech", Request());
  ASSERT_NO_FATAL_FAILURE(Accept(client, &connection));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] { return interface.telemetry.counters->completed == 1; }));
  CheckAudio(Read(client), 17);
  EXPECT_EQ(ObservationCount(interface.telemetry.latency
                                 ->outcomes[LOOM_SERVICE_TELEMETRY_COMPLETED]),
            1u);
  EXPECT_EQ(ObservationCount(interface.telemetry.latency->first_output), 2u);
}

TEST_P(SourceSpeechServiceTest,
       StaggeredHttpCohortsPreserveVoicesAndIndependentCompletion) {
  ASSERT_NO_FATAL_FAILURE(StartManual());
  const std::array<size_t, 5> lengths = {6, 12, 16, 20, 3};
  const std::array<uint64_t, 5> seeds = {1, 2, 5, 6, UINT64_MAX};
  std::array<loom_serve::testing::HttpClient, 5> clients;
  std::array<loom_serve_http_claim_t*, 5> connections = {};
  auto send = [&](size_t i) {
    *clients[i].put() = Send("POST", "/v1/audio/speech",
                             Request(i % 2 ? "negative" : "positive",
                                     std::string(lengths[i], 'a'), seeds[i]));
    ASSERT_NO_FATAL_FAILURE(Accept(clients[i].get(), &connections[i]));
  };
  // Each later arrival follows real progress by the previous request. Their
  // different positions cannot be represented by one shared source cursor.
  for (size_t i = 0; i < 4; ++i) {
    ASSERT_NO_FATAL_FAILURE(send(i));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
      if (std::string(interface_.snapshot(interface_.runtime.self).phase) !=
          "ready") {
        return false;
      }
      loom_service_request_snapshot_t request;
      for (size_t index = 0; interface_.inspection.request_at(
               interface_.runtime.self, index, &request);
           ++index) {
        if (request.id == i + 1) {
          return request.counters.batches >= 2;
        }
      }
      return false;
    }));
  }
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] { return interface_.telemetry.counters->completed == 1; }));
  CheckAudio(Read(clients[0].release()), lengths[0] * 8 + 1, 1, seeds[0]);
  EXPECT_EQ(largest_batch_, 4u);
  EXPECT_EQ(interface_.snapshot(interface_.runtime.self).active_requests, 3u);

  const linger reset = {1, 0};
  ASSERT_EQ(setsockopt(clients[1].get(), SOL_SOCKET, SO_LINGER, &reset,
                       sizeof(reset)),
            0);
  ASSERT_EQ(close(clients[1].release()), 0);
  iree_notification_await(
      loom_serve_http_server_notification(server_),
      [](void* self) {
        return !loom_serve_http_claim_is_open(
            static_cast<loom_serve_http_claim_t*>(self));
      },
      connections[1], iree_infinite_timeout());
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] { return interface_.telemetry.counters->cancelled == 1; }));
  ASSERT_NO_FATAL_FAILURE(send(4));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] { return interface_.telemetry.counters->completed == 4; }));
  for (size_t i = 2; i < clients.size(); ++i) {
    CheckAudio(Read(clients[i].release()), lengths[i] * 8 + 1, i % 2 ? -1 : 1,
               seeds[i]);
  }
  EXPECT_EQ(interface_.telemetry.counters->requests, 5u);
  EXPECT_EQ(interface_.telemetry.counters->failed, 0u);
  EXPECT_FALSE(interface_.runtime.vtable->is_pending(interface_.runtime.self));
}

TEST_P(SourceSpeechServiceTest,
       CancellationDuringPackingDiscardsUnsubmittedCohort) {
  ASSERT_NO_FATAL_FAILURE(StartManual());
  std::array<loom_serve::testing::HttpClient, 2> clients;
  std::array<loom_serve_http_claim_t*, 2> connections = {};
  for (size_t i = 0; i < clients.size(); ++i) {
    *clients[i].put() = Send("POST", "/v1/audio/speech",
                             Request(i ? "negative" : "positive", "abcdefgh"));
    ASSERT_NO_FATAL_FAILURE(Accept(clients[i].get(), &connections[i]));
  }
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
    return largest_batch_ == 2 &&
           std::string(interface_.snapshot(interface_.runtime.self).phase) ==
               "ready";
  }));
  const auto submitted = interface_.telemetry.counters->batches;
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
    return std::string(interface_.snapshot(interface_.runtime.self).phase) ==
           "preparing_batch";
  }));
  // Packing can finish on its CPU worker, but no owner has submitted the plan.
  // Observe the reset before resuming owner turns, preserving that boundary.
  const linger reset = {1, 0};
  ASSERT_EQ(setsockopt(clients[0].get(), SOL_SOCKET, SO_LINGER, &reset,
                       sizeof(reset)),
            0);
  ASSERT_EQ(close(clients[0].release()), 0);
  iree_notification_await(
      loom_serve_http_server_notification(server_),
      [](void* self) {
        return !loom_serve_http_claim_is_open(
            static_cast<loom_serve_http_claim_t*>(self));
      },
      connections[0], iree_infinite_timeout());
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] { return interface_.telemetry.counters->cancelled == 1; }));
  EXPECT_EQ(interface_.telemetry.counters->batches, submitted);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] { return interface_.telemetry.counters->completed == 1; }));
  CheckAudio(Read(clients[1].release()), 65, -1);
}

TEST_P(SourceSpeechServiceTest,
       NativeCreditAndFinalOutputHaveIndependentOwners) {
  ASSERT_NO_FATAL_FAILURE(StartManual());
  SpeechStream stream(nullptr, loom_serve_speech_stream_close);
  IREE_ASSERT_OK(
      OpenSpeech(service_, IREE_SV("abcdef"), IREE_SV("negative"), 7, &stream));
  ASSERT_NE(stream, nullptr);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] { return loom_serve_speech_stream_peek(stream.get()) != nullptr; }));
  const auto* first = loom_serve_speech_stream_peek(stream.get());
  const std::vector<uint8_t> first_samples(
      first->samples.data, first->samples.data + first->samples.data_length);
  std::array<loom_serve::testing::HttpClient, 2> clients;
  for (size_t i = 0; i < clients.size(); ++i) {
    *clients[i].put() = Send(
        "POST", "/v1/audio/speech",
        Request(i ? "negative" : "positive", std::string(i + 1, 'a'), 11 + i));
    loom_serve_http_claim_t* connection = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(clients[i].get(), &connection));
  }
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] { return interface_.telemetry.counters->completed == 2; }));
  for (size_t i = 0; i < clients.size(); ++i) {
    CheckAudio(Read(clients[i].release()), (i + 1) * 8 + 1, i ? -1 : 1, 11 + i);
  }
  EXPECT_EQ(loom_serve_speech_stream_peek(stream.get()), first);
  EXPECT_EQ(first->position, 0u);
  EXPECT_EQ(
      std::vector<uint8_t>(first->samples.data,
                           first->samples.data + first->samples.data_length),
      first_samples);
  size_t frames = 0;
  while (true) {
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
      return loom_serve_speech_stream_peek(stream.get()) != nullptr;
    }));
    const auto* block = loom_serve_speech_stream_peek(stream.get());
    ASSERT_EQ(block->position, frames);
    ASSERT_EQ(block->samples.data_length, block->frame_count * sizeof(float));
    for (size_t i = 0; i < block->frame_count; ++i) {
      EXPECT_EQ(iree_unaligned_load_le_f32(block->samples.data + i * 4),
                -static_cast<float>((frames + i + 7) % 8) * 0.125f);
    }
    frames += block->frame_count;
    if (block->complete) {
      break;
    }
    loom_serve_speech_stream_consume(stream.get());
  }
  EXPECT_EQ(frames, 49u);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] { return interface_.telemetry.counters->completed == 3; }));
  EXPECT_FALSE(interface_.runtime.vtable->is_pending(interface_.runtime.self));
  const auto* final = loom_serve_speech_stream_peek(stream.get());
  const std::vector<uint8_t> final_samples(
      final->samples.data, final->samples.data + final->samples.data_length);
  const auto* statistics = loom_serve_speech_stream_statistics(stream.get());
  ASSERT_NE(statistics, nullptr);
  EXPECT_EQ(statistics->sample_rate, 24000u);
  EXPECT_EQ(statistics->channels, 1u);
  EXPECT_EQ(statistics->output_frames, 49u);
  EXPECT_GT(statistics->output_block_count, 0u);
  EXPECT_TRUE(statistics->has_first_audio);
  EXPECT_LE(statistics->first_audio_ns, statistics->audio_complete_ns);
  EXPECT_LE(statistics->audio_complete_ns, statistics->service_ns);
  interface_.runtime.vtable->set_observer(interface_.runtime.self, {});
  loom_serve_speech_service_free(service_);
  service_ = nullptr;
  IREE_ASSERT_OK(loom_serve_speech_model_free(model_));
  model_ = nullptr;
  EXPECT_EQ(loom_serve_speech_stream_format(stream.get()).sample_rate, 24000u);
  EXPECT_EQ(loom_serve_speech_stream_format(stream.get()).channels, 1u);
  EXPECT_EQ(loom_serve_speech_stream_peek(stream.get()), final);
  EXPECT_EQ(
      std::vector<uint8_t>(final->samples.data,
                           final->samples.data + final->samples.data_length),
      final_samples);
  EXPECT_FALSE(loom_serve_speech_stream_is_complete(stream.get()));
  loom_serve_speech_stream_consume(stream.get());
  EXPECT_TRUE(loom_serve_speech_stream_is_complete(stream.get()));
  IREE_EXPECT_OK(loom_serve_speech_stream_status(stream.get()));
}

TEST_P(SourceSpeechServiceTest,
       NativeStatisticsPreserveCompletedCohortAndWaveformShape) {
  ASSERT_NO_FATAL_FAILURE(StartManual());
  SpeechStream stream(nullptr, loom_serve_speech_stream_close);
  IREE_ASSERT_OK(
      OpenSpeech(service_, IREE_SV("hi"), IREE_SV("positive"), 3, &stream));
  uint64_t output_frames = 0;
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
    if (const auto* block = loom_serve_speech_stream_peek(stream.get())) {
      output_frames += block->frame_count;
      loom_serve_speech_stream_consume(stream.get());
    }
    return loom_serve_speech_stream_is_complete(stream.get());
  }));
  EXPECT_EQ(output_frames, 17u);
  IREE_ASSERT_OK(loom_serve_speech_stream_status(stream.get()));
  const auto* statistics = loom_serve_speech_stream_statistics(stream.get());
  ASSERT_NE(statistics, nullptr);
  EXPECT_EQ(statistics->batch_count, 7u);
  EXPECT_EQ(statistics->batch_size_sum, 7u);
  EXPECT_EQ(statistics->batch_size_min, 1u);
  EXPECT_EQ(statistics->batch_size_max, 1u);
  EXPECT_EQ(statistics->output_block_count, 5u);
  EXPECT_EQ(statistics->output_frames, 17u);
}

TEST_P(SourceSpeechServiceTest, NativeSourceRejectionPreservesService) {
  ASSERT_NO_FATAL_FAILURE(StartManual());
  SpeechStream stream(nullptr, loom_serve_speech_stream_close);
  IREE_ASSERT_OK(OpenSpeech(service_, IREE_SV("hello"),
                            IREE_SV("unknown-voice"), 0, &stream));
  ASSERT_NE(stream, nullptr);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] { return loom_serve_speech_stream_is_complete(stream.get()); }));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_speech_stream_status(stream.get()));
  EXPECT_EQ(loom_serve_speech_stream_statistics(stream.get()), nullptr);
  EXPECT_EQ(interface_.telemetry.counters->rejected, 1u);
  const int client = Send("POST", "/v1/audio/speech", Request());
  loom_serve_http_claim_t* connection = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client, &connection));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] { return interface_.telemetry.counters->completed == 1; }));
  CheckAudio(Read(client), 17);
}

using VoiceUpload =
    std::unique_ptr<loom_serve_speech_voice_upload_t,
                    decltype(&loom_serve_speech_voice_upload_close)>;

class SourceVoiceServiceTest : public SourceSpeechServiceTest {
 protected:
  void StartVoices(const char* card,
                   iree_string_view_t preset = iree_string_view_empty()) {
    loom_serve::testing::ModelDocument document;
    IREE_ASSERT_OK(document.Load(directory_ + "/" + card, preset));
    const auto& configuration = document.value();
    const loom_serve_speech_model_options_t options = {
        .sources = configuration.sources,
        .asset_directory = configuration.assets,
        .options = configuration.options,
        .context_capacity = configuration.speech_context_capacity,
    };
    auto status = loom_serve_speech_model_allocate(
        loom_runtime_device_group_at(group_, 0), model_pool(), &options,
        allocator_, &model_);
    IREE_ASSERT_OK(status);
    generator_ = loom_serve_speech_model_generator(model_);
    ASSERT_NO_FATAL_FAILURE(StartManual(LOOM_SERVICE_HISTORY_DISABLED));
    ASSERT_EQ(interface_.telemetry.stream, nullptr);
  }

  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(SourceSpeechServiceTest::SetUp());
    ASSERT_NO_FATAL_FAILURE(StartVoices("voice_card.json"));
    EXPECT_EQ(generator_.voice_capacity, 2u);
    EXPECT_EQ(generator_.prepare_selection, nullptr);
  }

  iree_status_t Upload(const char* id, float value, VoiceUpload* upload,
                       bool floating = true, uint32_t channels = 2,
                       iree_string_view_t transcript = iree_string_view_empty(),
                       bool return_take = false) {
    const size_t sample_bytes = floating ? 4 : 2;
    std::vector<uint8_t> samples(7 * channels * sample_bytes);
    for (size_t i = 0; i < 7 * channels; ++i) {
      if (floating) {
        iree_unaligned_store_le_f32(samples.data() + i * 4, value);
      } else {
        iree_unaligned_store_le_u16(samples.data() + i * 2,
                                    static_cast<int16_t>(value * 32768));
      }
    }
    const std::string type =
        "audio/pcm;rate=44100;channels=" + std::to_string(channels) +
        (floating ? ";format=f32le" : ";format=s16le");
    return UploadRecording(id, transcript, type.c_str(), samples, return_take,
                           upload);
  }

  iree_status_t UploadRecording(const char* id, iree_string_view_t transcript,
                                const char* type,
                                const std::vector<uint8_t>& samples,
                                bool return_take, VoiceUpload* upload) {
    loom_serve_speech_voice_request_t request;
    IREE_RETURN_IF_ERROR(
        loom_serve_speech_voice_request_initialize_with_transcript(
            iree_make_cstring_view(id), transcript,
            iree_make_cstring_view(type),
            iree_make_const_byte_span(samples.data(), samples.size()),
            allocator_, &request));
    request.return_take = return_take;
    loom_serve_speech_voice_upload_t* raw = nullptr;
    auto status =
        loom_serve_speech_service_try_upload_voice(service_, &request, &raw);
    upload->reset(raw);
    loom_serve_speech_voice_request_deinitialize(&request);
    return status;
  }

  int SendUpload(const char* id, const std::string& type,
                 const std::vector<uint8_t>& samples) {
    const std::string body =
        "--voice-boundary\r\nContent-Disposition: form-data; "
        "name=\"model\"\r\n\r\nspeech\r\n"
        "--voice-boundary\r\nContent-Disposition: form-data; "
        "name=\"id\"\r\n\r\n" +
        std::string(id) +
        "\r\n--voice-boundary\r\nContent-Disposition: form-data; "
        "name=\"file\"; filename=\"sample.bin\"\r\nContent-Type: " +
        type + "\r\n\r\n" +
        std::string(reinterpret_cast<const char*>(samples.data()),
                    samples.size()) +
        "\r\n--voice-boundary--\r\n";
    const std::string request =
        "POST /v1/audio/voices HTTP/1.1\r\nHost: local\r\n"
        "Content-Type: multipart/form-data; "
        "boundary=voice-boundary\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body;
    int client = -1;
    [&] { IREE_ASSERT_OK(http_.Send(request, &client)); }();
    return client;
  }

  void FinishUpload(const VoiceUpload& upload,
                    iree_status_code_t expected = IREE_STATUS_OK) {
    ASSERT_NE(upload, nullptr);
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
      return loom_serve_speech_voice_upload_is_complete(upload.get());
    }));
    IREE_ASSERT_STATUS_IS(expected,
                          loom_serve_speech_voice_upload_status(upload.get()));
  }

  void CheckNative(SpeechStream& stream, float gain) {
    std::vector<float> samples;
    ASSERT_NE(stream, nullptr);
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
      if (const auto* block = loom_serve_speech_stream_peek(stream.get())) {
        for (size_t i = 0; i < block->frame_count; ++i) {
          samples.push_back(
              iree_unaligned_load_le_f32(block->samples.data + i * 4));
        }
        loom_serve_speech_stream_consume(stream.get());
      }
      return loom_serve_speech_stream_is_complete(stream.get());
    }));
    IREE_ASSERT_OK(loom_serve_speech_stream_status(stream.get()));
    const auto* statistics = loom_serve_speech_stream_statistics(stream.get());
    ASSERT_NE(statistics, nullptr);
    EXPECT_EQ(statistics->sample_rate, 24000u);
    EXPECT_EQ(statistics->channels, 1u);
    EXPECT_EQ(statistics->output_frames, 17u);
    EXPECT_EQ(statistics->output_block_count, 5u);
    EXPECT_GT(statistics->batch_count, 0u);
    EXPECT_GE(statistics->batch_size_sum, statistics->batch_count);
    EXPECT_GE(statistics->batch_size_max, statistics->batch_size_min);
    EXPECT_TRUE(statistics->has_first_audio);
    EXPECT_LE(statistics->first_audio_ns, statistics->audio_complete_ns);
    EXPECT_LE(statistics->audio_complete_ns, statistics->service_ns);
    ASSERT_EQ(samples.size(), 17u);
    for (size_t i = 0; i < samples.size(); ++i) {
      EXPECT_EQ(samples[i], static_cast<float>((i + 3) % 8) * gain);
    }
  }
};

TEST_P(SourceVoiceServiceTest, EarlierVoiceAbiRejectsTranscript) {
  VoiceUpload upload(nullptr, loom_serve_speech_voice_upload_close);
  IREE_ASSERT_OK(
      Upload("reader", 0.125f, &upload, true, 1, IREE_SV("spoken line")));
  ASSERT_NO_FATAL_FAILURE(FinishUpload(upload, IREE_STATUS_INVALID_ARGUMENT));
}

TEST_P(SourceVoiceServiceTest,
       UploadRetiresBeforePublicationAndReusesConditioning) {
  for (bool floating : {false, true}) {
    for (uint32_t channels : {1u, 2u, 6u}) {
      VoiceUpload upload(nullptr, loom_serve_speech_voice_upload_close);
      IREE_ASSERT_OK(Upload("my voice", 0.125f, &upload, floating, channels));
      SpeechStream early(nullptr, loom_serve_speech_stream_close);
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_NOT_FOUND,
          OpenSpeech(service_, IREE_SV("hi"), IREE_SV("my voice"), 3, &early));
      VoiceUpload duplicate(nullptr, loom_serve_speech_voice_upload_close);
      IREE_EXPECT_STATUS_IS(IREE_STATUS_ALREADY_EXISTS,
                            Upload("my voice", 0.25f, &duplicate));
      ASSERT_NO_FATAL_FAILURE(FinishUpload(upload));
      for (int repeat = 0; repeat < 2; ++repeat) {
        SpeechStream stream(nullptr, loom_serve_speech_stream_close);
        IREE_ASSERT_OK(OpenSpeech(service_, IREE_SV("hi"), IREE_SV("my voice"),
                                  3, &stream));
        ASSERT_NO_FATAL_FAILURE(CheckNative(stream, 0.125f));
      }
      IREE_ASSERT_OK(loom_serve_speech_service_remove_voice(
          service_, IREE_SV("my voice")));
    }
  }
}

TEST_P(SourceVoiceServiceTest,
       RemovalPreservesQueuedCapturesAndAllowsNewIncarnation) {
  VoiceUpload upload(nullptr, loom_serve_speech_voice_upload_close);
  IREE_ASSERT_OK(Upload("voice", 0.125f, &upload));
  ASSERT_NO_FATAL_FAILURE(FinishUpload(upload));
  std::vector<SpeechStream> old;
  for (int i = 0; i < 6; ++i) {
    old.emplace_back(nullptr, loom_serve_speech_stream_close);
    IREE_ASSERT_OK(
        OpenSpeech(service_, IREE_SV("hi"), IREE_SV("voice"), 3, &old.back()));
    ASSERT_NE(old.back(), nullptr);
  }
  IREE_ASSERT_OK(
      loom_serve_speech_service_remove_voice(service_, IREE_SV("voice")));
  SpeechStream absent(nullptr, loom_serve_speech_stream_close);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      OpenSpeech(service_, IREE_SV("hi"), IREE_SV("voice"), 3, &absent));
  VoiceUpload replacement(nullptr, loom_serve_speech_voice_upload_close);
  IREE_ASSERT_OK(Upload("voice", -0.125f, &replacement));
  ASSERT_NE(replacement, nullptr);
  for (auto& stream : old) {
    ASSERT_NO_FATAL_FAILURE(CheckNative(stream, 0.125f));
  }
  ASSERT_NO_FATAL_FAILURE(FinishUpload(replacement));
  SpeechStream fresh(nullptr, loom_serve_speech_stream_close);
  IREE_ASSERT_OK(
      OpenSpeech(service_, IREE_SV("hi"), IREE_SV("voice"), 3, &fresh));
  ASSERT_NO_FATAL_FAILURE(CheckNative(fresh, -0.125f));
}

static std::vector<uint8_t> StereoWave(size_t frames, uint32_t rate) {
  std::vector<uint8_t> samples(44 + frames * 2 * sizeof(float));
  memcpy(samples.data(), "RIFF", 4);
  iree_unaligned_store_le_u32(samples.data() + 4, samples.size() - 8);
  memcpy(samples.data() + 8, "WAVEfmt ", 8);
  iree_unaligned_store_le_u32(samples.data() + 16, 16);
  iree_unaligned_store_le_u16(samples.data() + 20, 3);
  iree_unaligned_store_le_u16(samples.data() + 22, 2);
  iree_unaligned_store_le_u32(samples.data() + 24, rate);
  iree_unaligned_store_le_u32(samples.data() + 28, rate * 8);
  iree_unaligned_store_le_u16(samples.data() + 32, 8);
  iree_unaligned_store_le_u16(samples.data() + 34, 32);
  memcpy(samples.data() + 36, "data", 4);
  iree_unaligned_store_le_u32(samples.data() + 40, samples.size() - 44);
  for (size_t i = 0; i < frames * 2; ++i) {
    // CPU source processing must combine both channels of the original PCM.
    iree_unaligned_store_le_f32(samples.data() + 44 + i * 4,
                                i % 2 ? 0.25f : 0.0f);
  }
  return samples;
}

TEST_P(SourceVoiceServiceTest, HttpUploadProducesReusableNativeAndHttpVoice) {
  const auto samples = StereoWave(4, 44100);
  for (bool encoded : {true, false}) {
    const auto recording =
        encoded ? samples
                : std::vector<uint8_t>(samples.begin() + 44, samples.end());
    const int client = SendUpload(
        "voice",
        encoded ? "audio/wav" : "audio/pcm;format=f32le;rate=44100;channels=2",
        recording);
    loom_serve_http_claim_t* connection = nullptr;
    const auto before = interface_.telemetry.counters->completed;
    const auto rejected_before = interface_.telemetry.counters->rejected;
    ASSERT_NO_FATAL_FAILURE(Accept(client, &connection));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
      return interface_.telemetry.counters->completed > before ||
             interface_.telemetry.counters->rejected > rejected_before;
    }));
    const std::string response = Read(client);
#if !LOOM_TEST_AUDIO_WAV
    if (encoded) {
      ASSERT_EQ(response.find("HTTP/1.1 400 Bad Request"), 0u) << response;
      EXPECT_NE(response.find("encoded audio input is disabled"),
                std::string::npos);
      continue;
    }
#endif
    ASSERT_EQ(response.find("HTTP/1.1 200 OK"), 0u) << response;
    EXPECT_NE(response.find("{\"id\":\"voice\"}"), std::string::npos);
    SpeechStream stream(nullptr, loom_serve_speech_stream_close);
    IREE_ASSERT_OK(
        OpenSpeech(service_, IREE_SV("hi"), IREE_SV("voice"), 3, &stream));
    ASSERT_NO_FATAL_FAILURE(CheckNative(stream, 0.125f));
    const int speech = Send("POST", "/v1/audio/speech", Request("voice"));
    const auto completed = interface_.telemetry.counters->completed;
    ASSERT_NO_FATAL_FAILURE(Accept(speech, &connection));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
        [&] { return interface_.telemetry.counters->completed > completed; }));
    CheckAudio(Read(speech), 17);
    const int remove = Send("POST", "/v1/audio/voices/remove",
                            R"({"model":"speech","id":"voice"})");
    ASSERT_NO_FATAL_FAILURE(Accept(remove, &connection));
    const std::string removed = Read(remove);
    EXPECT_EQ(removed.find("HTTP/1.1 200 OK"), 0u);
    const size_t header_end = removed.find("\r\n\r\n");
    ASSERT_NE(header_end, std::string::npos);
    EXPECT_EQ(removed.substr(header_end + 4), R"({"id":"voice"})");
    SpeechStream absent(nullptr, loom_serve_speech_stream_close);
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_NOT_FOUND,
        OpenSpeech(service_, IREE_SV("hi"), IREE_SV("voice"), 3, &absent));
  }
}

TEST_P(SourceVoiceServiceTest,
       CancellationRetainsAcceptedCpuAndDevicePreparation) {
  for (bool submitted : {false, true}) {
    VoiceUpload upload(nullptr, loom_serve_speech_voice_upload_close);
    IREE_ASSERT_OK(Upload("voice", 0.125f, &upload));
    if (submitted) {
      ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
        return std::string(
                   interface_.snapshot(interface_.runtime.self).phase) ==
               "generating";
      }));
    }
    std::vector<std::unique_ptr<loom_runtime::testing::WorkerGate>> gates;
    for (int i = 0; i < SpeechWorkerCount(); ++i) {
      gates.push_back(std::make_unique<loom_runtime::testing::WorkerGate>(
          loom_runtime_host_executor(host_)));
    }
    bool progress = false;
    IREE_ASSERT_OK(interface_.runtime.vtable->advance(interface_.runtime.self,
                                                      0, &progress));
    EXPECT_TRUE(interface_.runtime.vtable->is_pending(interface_.runtime.self));
    const auto cancelled = interface_.telemetry.counters->cancelled;
    upload.reset();
    IREE_ASSERT_OK(interface_.runtime.vtable->advance(interface_.runtime.self,
                                                      0, &progress));
    VoiceUpload duplicate(nullptr, loom_serve_speech_voice_upload_close);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_ALREADY_EXISTS,
                          Upload("voice", 0.25f, &duplicate));
    EXPECT_EQ(interface_.telemetry.counters->cancelled, cancelled);
    gates.clear();
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
        [&] { return interface_.telemetry.counters->cancelled > cancelled; }));
    VoiceUpload replacement(nullptr, loom_serve_speech_voice_upload_close);
    IREE_ASSERT_OK(Upload("voice", -0.125f, &replacement));
    ASSERT_NO_FATAL_FAILURE(FinishUpload(replacement));
    SpeechStream stream(nullptr, loom_serve_speech_stream_close);
    IREE_ASSERT_OK(
        OpenSpeech(service_, IREE_SV("hi"), IREE_SV("voice"), 3, &stream));
    ASSERT_NO_FATAL_FAILURE(CheckNative(stream, -0.125f));
    IREE_ASSERT_OK(
        loom_serve_speech_service_remove_voice(service_, IREE_SV("voice")));
  }
}

TEST_P(SourceVoiceServiceTest,
       ShutdownJoinsPreparationAndDetachesUploadResult) {
  VoiceUpload upload(nullptr, loom_serve_speech_voice_upload_close);
  IREE_ASSERT_OK(Upload("voice", 0.125f, &upload));
  std::vector<std::unique_ptr<loom_runtime::testing::WorkerGate>> gates;
  for (int i = 0; i < SpeechWorkerCount(); ++i) {
    gates.push_back(std::make_unique<loom_runtime::testing::WorkerGate>(
        loom_runtime_host_executor(host_)));
  }
  bool progress = false;
  IREE_ASSERT_OK(interface_.runtime.vtable->advance(interface_.runtime.self, 0,
                                                    &progress));
  IREE_ASSERT_OK(interface_.runtime.vtable->advance(
      interface_.runtime.self, LOOM_RUNTIME_SERVICE_FLAG_STOPPING, &progress));
  EXPECT_FALSE(loom_serve_speech_voice_upload_is_complete(upload.get()));
  EXPECT_TRUE(interface_.runtime.vtable->is_pending(interface_.runtime.self));
  gates.clear();
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] { return loom_serve_speech_voice_upload_is_complete(upload.get()); },
      LOOM_RUNTIME_SERVICE_FLAG_STOPPING));
  interface_.runtime.vtable->set_observer(interface_.runtime.self, {});
  loom_serve_speech_service_free(service_);
  service_ = nullptr;
  IREE_ASSERT_OK(loom_serve_speech_model_free(model_));
  model_ = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_CANCELLED,
                        loom_serve_speech_voice_upload_status(upload.get()));
}

TEST_P(SourceVoiceServiceTest, CancelledAndMalformedUploadsNeverPublish) {
  VoiceUpload cancelled(nullptr, loom_serve_speech_voice_upload_close);
  IREE_ASSERT_OK(Upload("cancelled", 0.125f, &cancelled));
  cancelled.reset();
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] { return interface_.telemetry.counters->cancelled == 1; }));
  SpeechStream absent(nullptr, loom_serve_speech_stream_close);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      OpenSpeech(service_, IREE_SV("hi"), IREE_SV("cancelled"), 3, &absent));
  VoiceUpload invalid(nullptr, loom_serve_speech_voice_upload_close);
  IREE_ASSERT_OK(
      Upload("voice", std::numeric_limits<float>::infinity(), &invalid));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
    return loom_serve_speech_voice_upload_is_complete(invalid.get());
  }));
  const iree::Status status =
      loom_serve_speech_voice_upload_status(invalid.get());
  EXPECT_EQ(status.code(), iree::StatusCode::kInvalidArgument);
  ASSERT_EQ(diagnostics_.size(), 1u);
  EXPECT_EQ(diagnostics_[0].stream_ordinal, 0u);
  EXPECT_EQ(diagnostics_[0].work, LOOM_SERVICE_WORK_DECLINED);
  EXPECT_EQ(diagnostics_[0].delivery, LOOM_SERVICE_DELIVERY_ACCEPTED);
  EXPECT_EQ(diagnostics_[0].work_status, status.ToString());
  VoiceUpload valid(nullptr, loom_serve_speech_voice_upload_close);
  IREE_ASSERT_OK(Upload("voice", 0.125f, &valid));
  ASSERT_NO_FATAL_FAILURE(FinishUpload(valid));
  SpeechStream speech(nullptr, loom_serve_speech_stream_close);
  IREE_ASSERT_OK(
      OpenSpeech(service_, IREE_SV("hi"), IREE_SV("voice"), 3, &speech));
  ASSERT_NO_FATAL_FAILURE(CheckNative(speech, 0.125f));
}

TEST_P(SourceVoiceServiceTest, LegacyModelRejectsDialogueAndTakeRequests) {
  VoiceUpload upload(nullptr, loom_serve_speech_voice_upload_close);
  IREE_ASSERT_OK(Upload("reader", 0.125f, &upload));
  ASSERT_NO_FATAL_FAILURE(FinishUpload(upload));
  const iree_string_view_t names[] = {IREE_SVL("reader"), IREE_SVL("reader")};
  for (bool capture : {false, true}) {
    loom_serve_speech_request_t request;
    IREE_ASSERT_OK(loom_serve_speech_request_initialize_text_voices(
        IREE_SV("hi"), {capture ? 1u : 2u, names}, {}, 3, 1.0f, allocator_,
        &request));
    request.return_take = capture;
    loom_serve_speech_stream_t* stream = nullptr;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_speech_service_try_open(service_, &request, &stream));
    EXPECT_EQ(stream, nullptr);
    loom_serve_speech_request_deinitialize(&request);
  }
  SpeechStream stream(nullptr, loom_serve_speech_stream_close);
  IREE_ASSERT_OK(
      OpenSpeech(service_, IREE_SV("hi"), IREE_SV("reader"), 3, &stream));
  ASSERT_NO_FATAL_FAILURE(CheckNative(stream, 0.125f));
}

class SourceOrderedVoiceServiceTest : public SourceVoiceServiceTest {
 protected:
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(SourceSpeechServiceTest::SetUp());
  }

  iree_status_t OpenDialogue(SpeechStream* result) {
    const iree_string_view_t names[] = {IREE_SVL("first"), IREE_SVL("second")};
    loom_serve_speech_request_t request;
    IREE_RETURN_IF_ERROR(loom_serve_speech_request_initialize_text_voices(
        IREE_SV("hi"), {IREE_ARRAYSIZE(names), names}, {}, 3, 1.0f, allocator_,
        &request));
    loom_serve_speech_stream_t* stream = nullptr;
    iree_status_t status =
        loom_serve_speech_service_try_open(service_, &request, &stream);
    result->reset(stream);
    loom_serve_speech_request_deinitialize(&request);
    return status;
  }
};

TEST_P(SourceOrderedVoiceServiceTest, WindowRequiresPositionReporting) {
  loom_serve::testing::ModelDocument document;
  IREE_ASSERT_OK(
      document.Load(directory_ + "/take_card.json", IREE_SV("check")));
  const auto& configuration = document.value();
  const loom_serve_speech_model_options_t options = {
      .sources = configuration.sources,
      .asset_directory = configuration.assets,
      .options = configuration.options,
      .context_capacity = 4,
  };
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_speech_model_allocate(
                            loom_runtime_device_group_at(group_, 0),
                            model_pool(), &options, allocator_, &model_));
  EXPECT_EQ(model_, nullptr);
}

TEST_P(SourceOrderedVoiceServiceTest,
       QueuedDialogueRetainsReplacedSecondVoice) {
  ASSERT_NO_FATAL_FAILURE(StartVoices("take_card.json", IREE_SV("waveform")));
  ASSERT_NE(generator_.prepare_selection, nullptr);
  ASSERT_FALSE(generator_.portable_takes);
  VoiceUpload upload(nullptr, loom_serve_speech_voice_upload_close);
  for (const auto* name : {"first", "second"}) {
    IREE_ASSERT_OK(Upload(name, 0.125f, &upload, true, 1, IREE_SV("positive")));
    ASSERT_NO_FATAL_FAILURE(FinishUpload(upload));
  }

  // Four execution rows and two queued dialogues all capture the same pair.
  std::vector<SpeechStream> old;
  for (int i = 0; i < 6; ++i) {
    old.emplace_back(nullptr, loom_serve_speech_stream_close);
    IREE_ASSERT_OK(OpenDialogue(&old.back()));
    ASSERT_NE(old.back(), nullptr);
  }
  IREE_ASSERT_OK(
      loom_serve_speech_service_remove_voice(service_, IREE_SV("second")));
  SpeechStream new_line(nullptr, loom_serve_speech_stream_close);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND, OpenDialogue(&new_line));
  IREE_ASSERT_OK(
      Upload("second", 0.125f, &upload, true, 1, IREE_SV("negative")));
  old.front().reset();
  old.back().reset();
  for (auto& stream : old) {
    if (stream) {
      ASSERT_NO_FATAL_FAILURE(CheckNative(stream, 0.125f));
    }
  }
  ASSERT_NO_FATAL_FAILURE(FinishUpload(upload));
  IREE_ASSERT_OK(OpenDialogue(&new_line));
  ASSERT_NO_FATAL_FAILURE(CheckNative(new_line, -0.125f));
}

TEST_P(SourceOrderedVoiceServiceTest, EnrollmentTakeOutlivesItsRegistration) {
  ASSERT_NO_FATAL_FAILURE(StartVoices("take_card.json", IREE_SV("check")));
  ASSERT_TRUE(generator_.portable_takes);
  VoiceUpload upload(nullptr, loom_serve_speech_voice_upload_close);
  IREE_ASSERT_OK(
      Upload("reader", 0.125f, &upload, true, 1, IREE_SV("negative"), true));
  ASSERT_NE(upload, nullptr);
  EXPECT_EQ(loom_serve_speech_voice_upload_take(upload.get()).data_length, 0u);
  ASSERT_NO_FATAL_FAILURE(FinishUpload(upload));
  IREE_ASSERT_OK(
      loom_serve_speech_service_remove_voice(service_, IREE_SV("reader")));
  const auto take = loom_serve_speech_voice_upload_take(upload.get());
  ASSERT_EQ(take.data_length, 4u);
  EXPECT_EQ(iree_unaligned_load_le_u32(take.data), 8u);
}

TEST_P(SourceOrderedVoiceServiceTest, BoundBytesBeforeChannelMixing) {
  ASSERT_NO_FATAL_FAILURE(StartVoices("take_card.json", IREE_SV("check")));
  VoiceUpload upload(nullptr, loom_serve_speech_voice_upload_close);
  // Both seven-frame S16 recordings fit the duration and wire byte budgets.
  // Before mixing, three F32 channels need 84 bytes and two need exactly 56.
  IREE_ASSERT_OK(Upload("reader", 0.125f, &upload, false, 3));
  ASSERT_NO_FATAL_FAILURE(FinishUpload(upload, IREE_STATUS_INVALID_ARGUMENT));
  IREE_ASSERT_OK(Upload("reader", 0.125f, &upload, false, 2));
  ASSERT_NO_FATAL_FAILURE(FinishUpload(upload));
}

TEST_P(SourceOrderedVoiceServiceTest, NativeSpeakerDurationBoundsContainers) {
  if (!LOOM_TEST_AUDIO_WAV) {
    GTEST_SKIP() << "WAV decoding disabled";
  }
  ASSERT_NO_FATAL_FAILURE(StartVoices("context_card.json"));
  VoiceUpload upload(nullptr, loom_serve_speech_voice_upload_close);
  // The last partial model frame counts. Sixteen stereo frames at 96 kHz
  // exactly fit the four native 24 kHz frames, despite the larger PCM size.
  IREE_ASSERT_OK(UploadRecording("voice", {}, "audio/wav",
                                 StereoWave(17, 96000), false, &upload));
  ASSERT_NO_FATAL_FAILURE(FinishUpload(upload, IREE_STATUS_INVALID_ARGUMENT));
  EXPECT_EQ(interface_.telemetry.counters->rejected, 1u);
  IREE_ASSERT_OK(UploadRecording("voice", {}, "audio/wav",
                                 StereoWave(16, 96000), false, &upload));
  ASSERT_NO_FATAL_FAILURE(FinishUpload(upload));
}

TEST_P(SourceOrderedVoiceServiceTest,
       GrowingPlanesAndSpeakerSurviveLengthStops) {
  ASSERT_NO_FATAL_FAILURE(StartVoices("context_card.json"));
  ASSERT_EQ(generator_.context_capacity, 4u);
  VoiceUpload upload(nullptr, loom_serve_speech_voice_upload_close);
  // Enrollment claiming a length stop fails even with exact usage.
  IREE_ASSERT_OK(
      Upload("voice", 0.25f, &upload, false, 6, IREE_SV("full"), true));
  ASSERT_NO_FATAL_FAILURE(FinishUpload(upload, IREE_STATUS_INVALID_ARGUMENT));
  EXPECT_EQ(loom_serve_speech_voice_upload_take(upload.get()).data_length, 0u);
  IREE_ASSERT_OK(
      Upload("voice", 0.125f, &upload, false, 6, IREE_SV("ok"), true));
  ASSERT_NO_FATAL_FAILURE(FinishUpload(upload));
  EXPECT_EQ(loom_serve_speech_voice_upload_take(upload.get()).data_length, 4u);

  // First fail a premature stop. Then reconstruct, and restore the completed
  // speaker checkpoint on an elastic pool. Both planes cross a page boundary.
  for (auto prompt : {IREE_SV("h"), IREE_SV("hi"), IREE_SV("hi")}) {
    loom_serve_speech_request_t request;
    IREE_ASSERT_OK(loom_serve_speech_request_initialize_text(
        prompt, IREE_SV("voice"), {}, 3, 1.0f, allocator_, &request));
    request.return_take = true;
    loom_serve_speech_stream_t* raw = nullptr;
    auto opened = loom_serve_speech_service_try_open(service_, &request, &raw);
    loom_serve_speech_request_deinitialize(&request);
    IREE_ASSERT_OK(opened);
    SpeechStream stream(raw, loom_serve_speech_stream_close);
    ASSERT_NE(stream, nullptr);
    std::vector<float> samples;
    bool exhausted = false;
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
      if (const auto* block = loom_serve_speech_stream_peek(stream.get())) {
        EXPECT_EQ(block->take.data_length, 0u);
        if (block->complete) {
          exhausted = block->context_exhausted;
          EXPECT_EQ(block->prompt_positions, 2u);
          EXPECT_EQ(block->generated_positions, 2u);
          EXPECT_EQ(block->context_capacity, 4u);
        }
        for (size_t i = 0; i < block->frame_count; ++i) {
          samples.push_back(
              iree_unaligned_load_le_f32(block->samples.data + i * 4));
        }
        loom_serve_speech_stream_consume(stream.get());
      }
      return loom_serve_speech_stream_is_complete(stream.get());
    }));
    if (prompt.size == 1) {
      IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                            loom_serve_speech_stream_status(stream.get()));
      EXPECT_EQ(loom_serve_speech_stream_statistics(stream.get()), nullptr);
      EXPECT_EQ(samples, std::vector<float>({0.125f}));
      EXPECT_FALSE(exhausted);
    } else {
      IREE_ASSERT_OK(loom_serve_speech_stream_status(stream.get()));
      EXPECT_EQ(samples, std::vector<float>({0.125f, -0.125f}));
      EXPECT_TRUE(exhausted);
      if (generator_.checkpoints) {
        EXPECT_NE(generator_.checkpoints->newest, nullptr);
      }
    }
  }
  EXPECT_EQ(interface_.telemetry.counters->failed, 2u);
}

class SourceStockVoiceServiceTest : public SourceVoiceServiceTest {
 protected:
  void TearDown() override {
    if (load_) {
      if (!complete_) {
        IREE_EXPECT_STATUS_IS(IREE_STATUS_CANCELLED,
                              PumpUntil([&] { return complete_; }, true));
      }
      loom_serve_speech_voice_load_free(load_);
    }
    SourceVoiceServiceTest::TearDown();
  }

  void Allocate(bool missing = false) {
    loom_serve::testing::ModelDocument document;
    IREE_ASSERT_OK(document.Load(directory_ + "/stock_voice_card.json"));
    auto sources = document.value().sources;
    const std::string absent = directory_ + "/absent-originals";
    if (missing) {
      sources.base_directory = iree_make_cstring_view(absent.c_str());
    }
    IREE_ASSERT_OK(loom_serve_speech_voice_load_allocate(
        host_, &sources, service_,
        {[](void* self) {
           iree_notification_post(static_cast<iree_notification_t*>(self),
                                  IREE_ALL_WAITERS);
         },
         loom_serve_http_server_notification(server_)},
        allocator_, &load_));
    ASSERT_NE(load_, nullptr);
    // Namespace and card ownership must survive this document's destruction.
  }

  template <typename Predicate>
  iree_status_t PumpUntil(Predicate ready, bool cancel = false) {
    auto* notification = loom_serve_http_server_notification(server_);
    iree_status_t status = iree_ok_status();
    while (iree_status_is_ok(status) && !complete_ && !ready()) {
      const auto ticket = iree_notification_prepare_wait(notification);
      status = loom_serve_speech_voice_load_advance(load_, cancel, &complete_);
      if (complete_ || ready() || !iree_status_is_ok(status)) {
        iree_notification_cancel_wait(notification);
      } else {
        iree_notification_commit_wait(notification, ticket, IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      }
    }
    return status;
  }

  // Owned until every accepted read and service operation retires.
  loom_serve_speech_voice_load_t* load_ = nullptr;
  // Terminal ownership boundary reported by native advancement.
  bool complete_ = false;
};

TEST_P(SourceStockVoiceServiceTest, OriginalRecordingsBecomeReusableVoices) {
  ASSERT_NO_FATAL_FAILURE(Allocate());
  IREE_ASSERT_OK(PumpUntil([&] { return complete_; }));
  ASSERT_TRUE(complete_);
  for (int repeat = 0; repeat < 2; ++repeat) {
    for (bool positive : {true, false}) {
      SpeechStream stream(nullptr, loom_serve_speech_stream_close);
      IREE_ASSERT_OK(OpenSpeech(
          service_, IREE_SV("hi"),
          positive ? IREE_SV("positive") : IREE_SV("negative"), 3, &stream));
      ASSERT_NO_FATAL_FAILURE(CheckNative(stream, positive ? 0.125f : -0.125f));
    }
  }
}

TEST_P(SourceStockVoiceServiceTest, CancellationJoinsQueuedRecordingRead) {
  ASSERT_NO_FATAL_FAILURE(Allocate());
  std::vector<std::unique_ptr<loom_runtime::testing::WorkerGate>> gates;
  for (int i = 0; i < SpeechWorkerCount(); ++i) {
    gates.push_back(std::make_unique<loom_runtime::testing::WorkerGate>(
        loom_runtime_host_executor(host_)));
  }
  IREE_ASSERT_OK(
      loom_serve_speech_voice_load_advance(load_, false, &complete_));
  EXPECT_FALSE(complete_);
  IREE_ASSERT_OK(loom_serve_speech_voice_load_advance(load_, true, &complete_));
  EXPECT_FALSE(complete_);
  gates.clear();
  IREE_ASSERT_STATUS_IS(IREE_STATUS_CANCELLED,
                        PumpUntil([&] { return complete_; }));
  EXPECT_TRUE(complete_);
  EXPECT_FALSE(interface_.runtime.vtable->is_pending(interface_.runtime.self));
  EXPECT_EQ(interface_.telemetry.counters->completed, 0u);
}

TEST_P(SourceStockVoiceServiceTest, CancellationJoinsAcceptedVoiceEncoding) {
  ASSERT_NO_FATAL_FAILURE(Allocate());
  IREE_ASSERT_OK(PumpUntil([&] {
    return std::string(interface_.snapshot(interface_.runtime.self).phase) ==
           "generating";
  }));
  ASSERT_FALSE(complete_);
  std::vector<std::unique_ptr<loom_runtime::testing::WorkerGate>> gates;
  for (int i = 0; i < SpeechWorkerCount(); ++i) {
    gates.push_back(std::make_unique<loom_runtime::testing::WorkerGate>(
        loom_runtime_host_executor(host_)));
  }
  IREE_ASSERT_OK(loom_serve_speech_voice_load_advance(load_, true, &complete_));
  EXPECT_FALSE(complete_);
  gates.clear();
  IREE_ASSERT_STATUS_IS(IREE_STATUS_CANCELLED,
                        PumpUntil([&] { return complete_; }));
  EXPECT_TRUE(complete_);
  EXPECT_FALSE(interface_.runtime.vtable->is_pending(interface_.runtime.self));
  EXPECT_EQ(interface_.telemetry.counters->cancelled, 1u);
}

TEST_P(SourceStockVoiceServiceTest, MissingOriginalFailsBeforePublication) {
  ASSERT_NO_FATAL_FAILURE(Allocate(true));
  IREE_ASSERT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        PumpUntil([&] { return complete_; }));
  EXPECT_TRUE(complete_);
  EXPECT_FALSE(interface_.runtime.vtable->is_pending(interface_.runtime.self));
  EXPECT_EQ(interface_.telemetry.counters->completed, 0u);
}

INSTANTIATE_TEST_SUITE_P(Registered, SourceOrderedVoiceServiceTest,
                         ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(Originals, SourceStockVoiceServiceTest,
                         ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(Uploaded, SourceVoiceServiceTest,
                         ::testing::Values(false));

INSTANTIATE_TEST_SUITE_P(Parameters, SourceSpeechServiceTest,
                         ::testing::Bool());
INSTANTIATE_TEST_SUITE_P(Parameters, RegisteredSourceSpeechServiceTest,
                         ::testing::Bool());

}  // namespace
