// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "iree/base/internal/json.h"
#include "iree/base/threading/notification.h"
#include "iree/base/tooling/flags.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/telemetry/stream.h"
#include "loom/runtime/testing/application.h"
#include "loom/runtime/testing/worker_gate.h"
#include "loom/serve/service/recognition/http.h"
#include "loom/serve/service/recognition/model.h"
#include "loom/serve/service/recognition/service.h"
#include "loom/serve/testing/failing_allocator.h"
#include "loom/serve/testing/http_harness.h"
#include "loom/service/outcome.h"
#include "loom/service/telemetry/testing.h"

IREE_FLAG(string, model_source, "", "Recognition fixture bootstrap source.");
IREE_FLAG(bool, test_elastic, false, "Use elastic backing for recognition.");
IREE_FLAG(int32_t, test_workers, 1, "Shared application worker count.");

namespace {

using loom_service::testing::History;

// Zero rate selects encoded WAV; other inputs declare their raw PCM encoding.
std::string Request(uint32_t sample_rate, size_t frame_count = 0,
                    int16_t sample = 8192, bool floating = false,
                    bool nonfinite = false, bool text_response = false) {
  const bool encoded = sample_rate == 0;
  if (encoded) {
    sample_rate = 16000;
  }
  if (!frame_count) {
    frame_count =
        sample_rate == 16000 ? 19 : (18ull * sample_rate + 15999) / 16000;
  }
  const size_t sample_bytes = floating ? sizeof(float) : sizeof(int16_t);
  std::string pcm(frame_count * sample_bytes, '\0');
  for (size_t i = 0; i < frame_count; ++i) {
    if (floating) {
      iree_unaligned_store_le_f32(pcm.data() + i * sample_bytes,
                                  nonfinite
                                      ? std::numeric_limits<float>::quiet_NaN()
                                      : static_cast<float>(sample) / 32768.0f);
    } else {
      iree_unaligned_store_le_u16(pcm.data() + i * sample_bytes,
                                  static_cast<uint16_t>(sample));
    }
  }
  std::string content_type =
      "audio/pcm;rate=" + std::to_string(sample_rate) + ";channels=1";
  if (floating) {
    content_type += ";format=f32le";
  }
  if (encoded) {
    std::string header(44, '\0');
    memcpy(header.data(), "RIFF", 4);
    iree_unaligned_store_le_u32(header.data() + 4, 36 + pcm.size());
    memcpy(header.data() + 8, "WAVEfmt ", 8);
    iree_unaligned_store_le_u32(header.data() + 16, 16);
    iree_unaligned_store_le_u16(header.data() + 20, floating ? 3 : 1);
    iree_unaligned_store_le_u16(header.data() + 22, 1);
    iree_unaligned_store_le_u32(header.data() + 24, 16000);
    iree_unaligned_store_le_u32(header.data() + 28, 16000 * sample_bytes);
    iree_unaligned_store_le_u16(header.data() + 32, sample_bytes);
    iree_unaligned_store_le_u16(header.data() + 34, sample_bytes * 8);
    memcpy(header.data() + 36, "data", 4);
    iree_unaligned_store_le_u32(header.data() + 40, pcm.size());
    pcm = header + pcm;
    content_type = "audio/wav";
  }
  std::string body =
      "--voice\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
      "recognition\r\n--voice\r\nContent-Disposition: form-data; "
      "name=\"file\"; filename=\"voice.bin\"\r\n"
      "Content-Type: " +
      content_type + "\r\n\r\n" + pcm + "\r\n";
  if (text_response) {
    body +=
        "--voice\r\nContent-Disposition: form-data; "
        "name=\"response_format\"\r\n\r\ntext\r\n";
  }
  body += "--voice--\r\n";
  return "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: local\r\n"
         "Content-Type: multipart/form-data; boundary=voice\r\n"
         "Content-Length: " +
         std::to_string(body.size()) + "\r\n\r\n" + body;
}

std::string ResponseBody(const std::string& response) {
  const size_t separator = response.find("\r\n\r\n");
  EXPECT_NE(separator, std::string::npos) << response;
  return separator == std::string::npos ? std::string()
                                        : response.substr(separator + 4);
}

std::string MetricsHeader(const std::string& response) {
  static const std::string prefix = "\r\nLoom-Request-Metrics: ";
  const size_t begin = response.find(prefix);
  EXPECT_NE(begin, std::string::npos) << response;
  if (begin == std::string::npos) {
    return {};
  }
  const size_t value = begin + prefix.size();
  const size_t end = response.find("\r\n", value);
  EXPECT_NE(end, std::string::npos) << response;
  return end == std::string::npos ? std::string()
                                  : response.substr(value, end - value);
}

std::string JsonMetrics(const std::string& response) {
  const std::string body = ResponseBody(response);
  static const std::string prefix = ",\"timings\":";
  const size_t begin = body.rfind(prefix);
  EXPECT_NE(begin, std::string::npos) << body;
  if (begin == std::string::npos || body.empty()) {
    return {};
  }
  const size_t value = begin + prefix.size();
  return body.substr(value, body.size() - value - 1);
}

uint64_t MetricInteger(const std::string& metrics, const char* field) {
  uint64_t result = 0;
  [&] {
    iree_string_view_t value;
    IREE_ASSERT_OK(iree_json_lookup_object_value(
        iree_make_string_view(metrics.data(), metrics.size()),
        iree_make_cstring_view(field), &value));
    IREE_ASSERT_OK(iree_json_parse_uint64(value, &result));
  }();
  return result;
}

double MetricDecimal(const std::string& metrics, const char* field) {
  double result = 0;
  [&] {
    iree_string_view_t value;
    IREE_ASSERT_OK(iree_json_lookup_object_value(
        iree_make_string_view(metrics.data(), metrics.size()),
        iree_make_cstring_view(field), &value));
    IREE_ASSERT_OK(iree_json_parse_double(value, &result));
  }();
  return result;
}

void CheckJsonText(const std::string& response, const char* text) {
  EXPECT_EQ(response.find("HTTP/1.1 200 OK\r\n"), 0u) << response;
  const std::string body = ResponseBody(response);
  EXPECT_EQ(body.find("{\"text\":\"" + std::string(text) + "\",\"timings\":"),
            0u)
      << body;
  EXPECT_EQ(JsonMetrics(response), MetricsHeader(response));
}

class SourceRecognitionHttpTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto options = loom_runtime_test_application_options_default();
    options.backing = FLAG_test_elastic ? LOOM_RUNTIME_POOL_BACKING_ELASTIC
                                        : LOOM_RUNTIME_POOL_BACKING_FIXED;
    options.slab_size = FLAG_test_elastic ? 2 * 1024 * 1024 : 0;
    options.worker_count = FLAG_test_workers;
    loom_runtime_test_application_t* application = nullptr;
    IREE_ASSERT_OK(loom_runtime_test_application_acquire(
        &options, iree_allocator_system(), &application));
    host_ = loom_runtime_test_application_host(application);
    group_ = loom_runtime_test_application_device_group(application);
    const auto directory =
        std::filesystem::path(FLAG_model_source).parent_path().string();
    const iree_string_view_t sources[] = {IREE_SVL("generate.loom")};
    const loom_serve_recognition_model_options_t model_options = {
        .sources =
            {
                .base_directory = iree_make_cstring_view(directory.c_str()),
                .prepare = IREE_SV("prepare.loom"),
                .control = IREE_SV("control.loom"),
                .count = 1,
                .values = sources,
            },
    };
    IREE_ASSERT_OK(loom_serve_recognition_model_allocate(
        loom_runtime_test_application_device_at(application, 0),
        loom_runtime_device_group_pool_at(
            loom_runtime_test_application_device_group(application), 0),
        &model_options, iree_allocator_system(), &model_));
    auto server_options = loom_serve_http_server_options_default();
    // Two slots make early receipt retirement observable while preserving the
    // fixture's existing two-peer source-failure coverage.
    server_options.connection_capacity = 2;
    IREE_ASSERT_OK(loom_serve_http_server_allocate(
        loom_runtime_host_proactor_pool(host_), &server_options,
        iree_allocator_system(), &server_));
    auto listener_options = loom_serve_http_listener_options_default();
    listener_options.address = IREE_SV("127.0.0.1:0");
    listener_options.send.generated_prefix_capacity = 0;
    IREE_ASSERT_OK(loom_serve_http_listener_allocate(
        server_, &listener_options, send_allocator_.allocator(), &listener_));
    IREE_ASSERT_OK(http_.Initialize(server_, listener_));
    const loom_serve_recognition_service_options_t service_options = {
        .name = IREE_SV("recognition"),
        .kind = LOOM_SERVICE_KIND_RECOGNITION,
        .pending_capacity = 2,
        .request_limit = 1024,
        .document_limit = 4096,
        .decode_frames = 5,
        .conversion_limit = 8 * 1024 * 1024,
        .diagnostic_sink =
            loom_service::testing::CollectDiagnostics(&diagnostics_),
    };
    IREE_ASSERT_OK(loom_serve_recognition_service_allocate(
        host_, loom_serve_recognition_model_generator(model_), &service_options,
        history_, owner_allocator_.allocator(), &service_));
    interface_ = loom_serve_recognition_http_interface(service_);
    const loom_runtime_wake_callback_t observer = {
        [](void* self) {
          iree_notification_post(static_cast<iree_notification_t*>(self),
                                 IREE_ALL_WAITERS);
        },
        loom_serve_http_server_notification(server_)};
    interface_.runtime.vtable->set_observer(interface_.runtime.self, observer);
    loom_runtime_device_group_set_observer(group_, observer);
  }
  void TearDown() override {
    if (service_) {
      Advance(true);
      AdvanceUntil(
          [&] {
            return !interface_.runtime.vtable->is_pending(
                       interface_.runtime.self) &&
                   !loom_runtime_device_group_is_pending(group_);
          },
          true);
      interface_.runtime.vtable->set_observer(interface_.runtime.self, {});
      loom_serve_recognition_service_free(service_);
    }
    loom_runtime_telemetry_stream_free(history_);
    loom_runtime_device_group_set_observer(group_, {});
    IREE_EXPECT_OK(loom_serve_http_listener_free(listener_));
    loom_serve_http_server_free(server_);
    IREE_EXPECT_OK(loom_serve_recognition_model_free(model_));
  }
  iree_status_t AdvanceService(bool stopping, bool* progress) {
    auto status = loom_runtime_device_group_advance(group_);
    return iree_status_join(
        status,
        interface_.runtime.vtable->advance(
            interface_.runtime.self,
            stopping ? LOOM_RUNTIME_SERVICE_FLAG_STOPPING : 0, progress));
  }
  void Advance(bool stopping) {
    bool progress = false;
    IREE_ASSERT_OK(AdvanceService(stopping, &progress));
  }
  template <typename Predicate>
  void AdvanceUntil(Predicate ready, bool stopping = false) {
    auto* notification = loom_serve_http_server_notification(server_);
    while (!ready()) {
      const auto ticket = iree_notification_prepare_wait(notification);
      bool progress = false;
      auto status = AdvanceService(stopping, &progress);
      if (ready() || progress || !iree_status_is_ok(status)) {
        iree_notification_cancel_wait(notification);
      } else {
        iree_notification_commit_wait(notification, ticket, IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      }
      IREE_ASSERT_OK(status);
    }
  }
  void Accept(int client, loom_serve_http_claim_t** claim,
              const loom_serve_http_request_t** request) {
    IREE_ASSERT_OK(http_.TakeRequest(client, claim, request));
    interface_.http.accept(interface_.http.self, *claim, 0);
  }

  // Shared application host; worker gates establish the pre-execution cut.
  loom_runtime_host_t* host_ = nullptr;
  // Borrowed application group owning shared pool progress and retirement.
  loom_runtime_device_group_t* group_ = nullptr;
  // Real source-owned request state and numerical execution.
  loom_serve_recognition_model_t* model_ = nullptr;
  // Independent HTTP connection owner.
  loom_serve_http_server_t* server_ = nullptr;
  // Optional registration history borrowed by the semantic owner.
  loom_runtime_telemetry_stream_t* history_ = nullptr;
  // Private request reports collected on the serialized service owner.
  std::vector<loom_service::testing::RequestDiagnostic> diagnostics_;
  // Isolates upload storage from transport reply storage.
  loom_serve::testing::FailingAllocator owner_allocator_;
  // Fails only the listener's next owner-thread allocation when armed.
  loom_serve::testing::FailingAllocator send_allocator_;
  // Real loopback socket listener.
  loom_serve_http_listener_t* listener_ = nullptr;
  // Semantic owner whose accepted conversion task borrows owned input.
  loom_serve_recognition_service_t* service_ = nullptr;
  // Manually driven HTTP projection over the production owner.
  loom_serve_service_t interface_ = {};
  // Readiness-aware socket client; no router thread is running.
  loom_serve::testing::HttpHarness http_;
};

class SourceRecognitionHttpRetirementTest
    : public SourceRecognitionHttpTest,
      public ::testing::WithParamInterface<std::tuple<bool, bool, uint32_t>> {};

TEST_F(SourceRecognitionHttpTest, DeploymentRoleRequiresItsDeclaredOutput) {
  interface_.runtime.vtable->set_observer(interface_.runtime.self, {});
  loom_serve_recognition_service_free(service_);
  service_ = nullptr;
  interface_ = {};
  const struct {
    // Deployment contract checked before the service is published.
    loom_service_kind_t kind;
    // Capability mask supplied by the generator dependency.
    loom_serve_recognition_output_flags_t outputs;
    // Whether that source satisfies the deployment contract.
    bool valid;
    // Actual output modalities published on successful preparation.
    size_t modality_count;
  } cases[] = {
      {LOOM_SERVICE_KIND_RECOGNITION, LOOM_SERVE_RECOGNITION_OUTPUT_TRANSCRIPT,
       true, 1},
      {LOOM_SERVICE_KIND_ACTIVITY, LOOM_SERVE_RECOGNITION_OUTPUT_ACTIVITY, true,
       1},
      {LOOM_SERVICE_KIND_RECOGNITION, LOOM_SERVE_RECOGNITION_OUTPUT_ALL, true,
       2},
      {LOOM_SERVICE_KIND_ACTIVITY, LOOM_SERVE_RECOGNITION_OUTPUT_ALL, true, 2},
      {LOOM_SERVICE_KIND_RECOGNITION, LOOM_SERVE_RECOGNITION_OUTPUT_ACTIVITY,
       false, 0},
      {LOOM_SERVICE_KIND_ACTIVITY, LOOM_SERVE_RECOGNITION_OUTPUT_TRANSCRIPT,
       false, 0},
      {LOOM_SERVICE_KIND_TEXT, LOOM_SERVE_RECOGNITION_OUTPUT_ALL, false, 0},
  };
  for (const auto& row : cases) {
    SCOPED_TRACE(row.kind);
    SCOPED_TRACE(row.outputs);
    auto generator = loom_serve_recognition_model_generator(model_);
    generator.outputs = row.outputs;
    const loom_serve_recognition_service_options_t options = {
        .name = IREE_SV("audio"),
        .kind = row.kind,
        .pending_capacity = 1,
        .request_limit = 1024,
        .document_limit = 4096,
        .decode_frames = 5,
        .conversion_limit = 8 * 1024 * 1024,
    };
    auto status = loom_serve_recognition_service_allocate(
        host_, generator, &options, nullptr, iree_allocator_system(),
        &service_);
    if (row.valid) {
      IREE_ASSERT_OK(status);
      const auto native = loom_serve_recognition_service_interface(service_);
      EXPECT_EQ(native.kind, row.kind);
      EXPECT_EQ(native.capabilities.output_modalities.count,
                row.modality_count);
      EXPECT_EQ(native.http.accept, nullptr);
      EXPECT_EQ(native.http.endpoint, nullptr);
      EXPECT_NE(native.try_open_recognition, nullptr);
      const auto http = loom_serve_recognition_http_interface(service_);
      EXPECT_EQ(http.runtime.self, native.runtime.self);
      EXPECT_EQ(http.http.accept != nullptr,
                row.kind == LOOM_SERVICE_KIND_RECOGNITION);
      EXPECT_EQ(http.http.endpoint != nullptr,
                row.kind == LOOM_SERVICE_KIND_RECOGNITION);
      loom_serve_recognition_service_free(service_);
      service_ = nullptr;
      interface_ = {};
    } else {
      IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
      EXPECT_EQ(service_, nullptr);
    }
  }
}

TEST_F(SourceRecognitionHttpTest, PressureRejectsWithoutTakingOwnedInput) {
  static const loom_serve_transcription_consumer_vtable_t vtable = {
      .is_open = [](void*) { return true; },
      .discard = [](void* self) { ++*static_cast<size_t*>(self); },
      .end =
          [](void*, const loom_serve_recognition_document_t*,
             loom_service_work_result_t,
             const loom_serve_recognition_stream_statistics_t*,
             const loom_serve_transcription_statistics_t*, iree_time_t,
             const iree_status_t, iree_string_view_t,
             loom_serve_transcription_consumer_scratch_t*,
             bool* out_delivered) {
            *out_delivered = false;
            ADD_FAILURE()
                << "queued transcription unexpectedly reached delivery";
            return iree_ok_status();
          },
  };
  std::array<size_t, 64> discards = {};
  size_t accepted_count = 0;
  for (; accepted_count < discards.size(); ++accepted_count) {
    iree_byte_span_t storage = iree_byte_span_empty();
    IREE_ASSERT_OK(
        iree_allocator_malloc(iree_allocator_system(), sizeof(int16_t),
                              reinterpret_cast<void**>(&storage.data)));
    storage.data_length = sizeof(int16_t);
    iree_unaligned_store_le_u16(storage.data, 0);
    loom_serve_transcription_t transcription = {
        .host_allocator = iree_allocator_system(),
        .audio_storage = storage,
        .request = {.outputs = LOOM_SERVE_RECOGNITION_OUTPUT_TRANSCRIPT},
        .audio =
            {
                .data =
                    {
                        .data = storage.data,
                        .data_length = storage.data_length,
                    },
                .encoding = IREE_CODEC_AUDIO_ENCODING_S16LE,
                .sample_rate = 16000,
                .channels = 1,
                .frame_count = 1,
            },
        .normalized_frame_count = 1,
    };
    loom_serve_transcription_consumer_t consumer = {
        .self = &discards[accepted_count],
        .vtable = &vtable,
    };
    bool accepted = false;
    IREE_ASSERT_OK(loom_serve_recognition_service_try_accept_transcription(
        service_, &transcription, iree_time_now(), &consumer, &accepted));
    if (!accepted) {
      EXPECT_NE(transcription.audio_storage.data, nullptr);
      EXPECT_EQ(consumer.vtable, &vtable);
      loom_serve_transcription_deinitialize(&transcription);
      break;
    }
    EXPECT_EQ(transcription.audio_storage.data, nullptr);
    EXPECT_EQ(consumer.vtable, nullptr);
  }
  ASSERT_GT(accepted_count, 0u);
  ASSERT_LT(accepted_count, discards.size());

  loom_serve::testing::HttpClient rejected;
  IREE_ASSERT_OK(http_.Send(Request(16000), rejected.put()));
  loom_serve_http_claim_t* claim = nullptr;
  const loom_serve_http_request_t* request = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(rejected.get(), &claim, &request));
  std::string response;
  IREE_ASSERT_OK(http_.Read(rejected.release(), false, &response));
  EXPECT_EQ(response,
            "HTTP/1.1 503 Service Unavailable\r\n"
            "Content-Type: application/json\r\nContent-Length: 98\r\n"
            "Connection: close\r\n\r\n"
            "{\"error\":{\"message\":\"transcription admission queue is "
            "full\",\"type\":\"transcription_request_error\"}}");
  EXPECT_EQ(interface_.telemetry.counters->rejected, 1u);

  ASSERT_NO_FATAL_FAILURE(Advance(true));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] {
        return !interface_.runtime.vtable->is_pending(interface_.runtime.self);
      },
      true));
  EXPECT_EQ(interface_.telemetry.counters->cancelled, accepted_count);
  EXPECT_TRUE(diagnostics_.empty());
  for (size_t i = 0; i < accepted_count; ++i) {
    EXPECT_EQ(discards[i], 1u);
  }
}

TEST_P(SourceRecognitionHttpRetirementTest,
       DeliveryRetiresBeforeAcceptedDecodeBorrow) {
  const auto [stopping, floating, sample_rate] = GetParam();
  loom_serve::testing::HttpClient client;
  IREE_ASSERT_OK(
      http_.Send(Request(sample_rate, 0, 8192, floating), client.put()));
  loom_serve_http_claim_t* claim = nullptr;
  const loom_serve_http_request_t* request = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client.get(), &claim, &request));
  // A queued upload retains its claim but cannot release device capacity.
  EXPECT_FALSE(interface_.runtime.vtable->is_active(interface_.runtime.self));
  EXPECT_TRUE(interface_.runtime.vtable->is_pending(interface_.runtime.self));
  EXPECT_EQ(interface_.snapshot(interface_.runtime.self).queued_requests, 1u);
  std::vector<std::unique_ptr<loom_runtime::testing::WorkerGate>> gates;
  for (int32_t i = 0; i < FLAG_test_workers; ++i) {
    gates.push_back(std::make_unique<loom_runtime::testing::WorkerGate>(
        loom_runtime_host_executor(host_)));
  }
  ASSERT_NO_FATAL_FAILURE(Advance(false));
  EXPECT_TRUE(interface_.runtime.vtable->is_active(interface_.runtime.self));
  ASSERT_TRUE(interface_.runtime.vtable->is_pending(interface_.runtime.self));
  if (!stopping) {
    const linger reset = {1, 0};
    ASSERT_EQ(
        setsockopt(client.get(), SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
        0);
    ASSERT_EQ(close(client.release()), 0);
    iree_notification_await(
        loom_serve_http_server_notification(server_),
        [](void* self) {
          return !loom_serve_http_claim_is_open(
              static_cast<loom_serve_http_claim_t*>(self));
        },
        claim, iree_infinite_timeout());
  }
  ASSERT_NO_FATAL_FAILURE(Advance(stopping));
  EXPECT_EQ(interface_.telemetry.counters->cancelled, 0u);
  EXPECT_EQ(interface_.snapshot(interface_.runtime.self).active_requests, 1u);
  EXPECT_TRUE(interface_.runtime.vtable->is_pending(interface_.runtime.self));
  loom_serve::testing::HttpClient first_successor;
  loom_serve::testing::HttpClient second_successor;
  IREE_ASSERT_OK(http_.Send(Request(sample_rate, 0, 8192, floating),
                            first_successor.put()));
  loom_serve_http_claim_t* first_successor_claim = nullptr;
  const loom_serve_http_request_t* first_successor_request = nullptr;
  if (stopping) {
    IREE_ASSERT_OK(http_.TakeRequest(first_successor.get(),
                                     &first_successor_claim,
                                     &first_successor_request));
  } else {
    ASSERT_NO_FATAL_FAILURE(Accept(first_successor.get(),
                                   &first_successor_claim,
                                   &first_successor_request));
  }
  IREE_ASSERT_OK(http_.Send(Request(sample_rate, 0, 8192, floating),
                            second_successor.put()));
  loom_serve_http_claim_t* second_successor_claim = nullptr;
  const loom_serve_http_request_t* second_successor_request = nullptr;
  if (stopping) {
    IREE_ASSERT_OK(http_.TakeRequest(second_successor.get(),
                                     &second_successor_claim,
                                     &second_successor_request));
    loom_serve_http_claim_abort(first_successor_claim);
    loom_serve_http_claim_abort(second_successor_claim);
  } else {
    ASSERT_NO_FATAL_FAILURE(Accept(second_successor.get(),
                                   &second_successor_claim,
                                   &second_successor_request));
    EXPECT_EQ(interface_.snapshot(interface_.runtime.self).queued_requests, 2u);
  }
  gates.clear();
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] {
        return interface_.telemetry.counters->cancelled == 1 &&
               interface_.telemetry.counters->completed ==
                   (stopping ? 0u : 2u) &&
               !interface_.runtime.vtable->is_pending(interface_.runtime.self);
      },
      stopping));
  EXPECT_EQ(interface_.snapshot(interface_.runtime.self).active_requests, 0u);
  EXPECT_FALSE(interface_.runtime.vtable->is_active(interface_.runtime.self));
  if (!stopping) {
    std::string response;
    IREE_ASSERT_OK(http_.Read(first_successor.release(), false, &response));
    CheckJsonText(response, "E");
    IREE_ASSERT_OK(http_.Read(second_successor.release(), false, &response));
    CheckJsonText(response, "E");
  }
}

std::vector<uint32_t> InputRates() {
  std::vector<uint32_t> rates = {8000, 16000, 22050, 24000, 48000};
  if (LOOM_TEST_AUDIO_WAV) {
    rates.push_back(0);
  }
  return rates;
}

INSTANTIATE_TEST_SUITE_P(DisconnectAndShutdown,
                         SourceRecognitionHttpRetirementTest,
                         ::testing::Combine(::testing::Bool(),
                                            ::testing::Bool(),
                                            ::testing::ValuesIn(InputRates())));

TEST_F(SourceRecognitionHttpTest,
       SuccessfulJsonAndTextResponsesExposeRequestMetrics) {
  for (bool text_response : {false, true}) {
    loom_serve::testing::HttpClient client;
    IREE_ASSERT_OK(http_.Send(
        Request(16000, 0, 8192, false, false, text_response), client.put()));
    loom_serve_http_claim_t* claim = nullptr;
    const loom_serve_http_request_t* request = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(client.get(), &claim, &request));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
      return !interface_.runtime.vtable->is_pending(interface_.runtime.self);
    }));
    std::string response;
    IREE_ASSERT_OK(http_.Read(client.release(), false, &response));
    const std::string metrics = MetricsHeader(response);
    if (text_response) {
      EXPECT_EQ(ResponseBody(response), "E");
    } else {
      CheckJsonText(response, "E");
      EXPECT_EQ(JsonMetrics(response), metrics);
    }
    EXPECT_EQ(MetricInteger(metrics, "sample_rate"), 16000u);
    EXPECT_EQ(MetricInteger(metrics, "channels"), 1u);
    EXPECT_EQ(MetricInteger(metrics, "uploaded_bytes"), 38u);
    EXPECT_EQ(MetricInteger(metrics, "input_frames"), 19u);
    EXPECT_DOUBLE_EQ(MetricDecimal(metrics, "input_audio_ms"), 1.1875);
    EXPECT_GE(MetricInteger(metrics, "event_n"),
              MetricInteger(metrics, "transcript_event_n"));
    EXPECT_GT(MetricInteger(metrics, "transcript_event_n"), 0u);
    EXPECT_EQ(MetricInteger(metrics, "transcript_segment_n"), 1u);
    EXPECT_EQ(MetricInteger(metrics, "transcript_bytes"), 1u);
    EXPECT_GT(MetricInteger(metrics, "batch_n"), 0u);
    EXPECT_GE(MetricInteger(metrics, "batch_size_sum"),
              MetricInteger(metrics, "batch_n"));
    EXPECT_GE(MetricInteger(metrics, "batch_size_min"), 1u);
    EXPECT_GE(MetricInteger(metrics, "batch_size_max"),
              MetricInteger(metrics, "batch_size_min"));
    for (const char* field : {
             "request_queue_ms",
             "decode_ms",
             "input_backpressure_ms",
             "queue_ms",
             "prepare_ms",
             "admission_ms",
             "input_wait_ms",
             "batch_prepare_ms",
             "submission_ms",
             "completion_wait_ms",
             "collection_ms",
             "output_wait_ms",
             "release_ms",
             "stream_service_ms",
             "response_encode_ms",
             "service_ms",
         }) {
      EXPECT_GE(MetricDecimal(metrics, field), 0.0) << field;
    }
    const double first_transcript_ms =
        MetricDecimal(metrics, "first_transcript_ms");
    const double recognition_complete_ms =
        MetricDecimal(metrics, "recognition_complete_ms");
    const double service_ms = MetricDecimal(metrics, "service_ms");
    EXPECT_LE(first_transcript_ms, recognition_complete_ms);
    EXPECT_LE(recognition_complete_ms, service_ms);
    EXPECT_GE(MetricDecimal(metrics, "service_realtime_factor"), 0.0);
  }
}

TEST_F(SourceRecognitionHttpTest, DecodeFailureSurvivesRetiredDelivery) {
  loom_serve::testing::HttpClient failed;
  IREE_ASSERT_OK(http_.Send(Request(16000, 0, 8192, true, true), failed.put()));
  loom_serve_http_claim_t* claim = nullptr;
  const loom_serve_http_request_t* request = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(failed.get(), &claim, &request));
  std::vector<std::unique_ptr<loom_runtime::testing::WorkerGate>> gates;
  for (int32_t i = 0; i < FLAG_test_workers; ++i) {
    gates.push_back(std::make_unique<loom_runtime::testing::WorkerGate>(
        loom_runtime_host_executor(host_)));
  }
  ASSERT_NO_FATAL_FAILURE(Advance(false));
  ASSERT_TRUE(interface_.runtime.vtable->is_active(interface_.runtime.self));

  const linger reset = {1, 0};
  ASSERT_EQ(
      setsockopt(failed.get(), SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
      0);
  ASSERT_EQ(close(failed.release()), 0);
  iree_notification_await(
      loom_serve_http_server_notification(server_),
      [](void* self) {
        return !loom_serve_http_claim_is_open(
            static_cast<loom_serve_http_claim_t*>(self));
      },
      claim, iree_infinite_timeout());
  ASSERT_NO_FATAL_FAILURE(Advance(false));
  EXPECT_EQ(interface_.telemetry.counters->failed, 0u);
  EXPECT_EQ(interface_.telemetry.counters->cancelled, 0u);
  EXPECT_EQ(interface_.snapshot(interface_.runtime.self).active_requests, 1u);

  gates.clear();
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
    return !interface_.runtime.vtable->is_pending(interface_.runtime.self);
  }));
  EXPECT_EQ(interface_.telemetry.counters->failed, 1u);
  EXPECT_EQ(interface_.telemetry.counters->cancelled, 0u);
  ASSERT_EQ(diagnostics_.size(), 1u);
  EXPECT_EQ(diagnostics_[0].work, LOOM_SERVICE_WORK_FAILED);
  EXPECT_EQ(diagnostics_[0].delivery, LOOM_SERVICE_DELIVERY_WITHDRAWN);
  EXPECT_NE(
      diagnostics_[0].work_status.find("F32 audio must contain finite samples"),
      std::string::npos);

  loom_serve::testing::HttpClient successor;
  IREE_ASSERT_OK(http_.Send(Request(16000), successor.put()));
  ASSERT_NO_FATAL_FAILURE(Accept(successor.get(), &claim, &request));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] { return interface_.telemetry.counters->completed == 1; }));
  std::string response;
  IREE_ASSERT_OK(http_.Read(successor.release(), false, &response));
  CheckJsonText(response, "E");
}

TEST_F(SourceRecognitionHttpTest, FloatingPcmUsesTheSameStreamingConversion) {
  uint64_t completed = 0;
  for (uint32_t rate : {8000, 16000, 22050, 24000, 44100, 48000}) {
    for (bool invalid : {true, false}) {
      loom_serve::testing::HttpClient client;
      IREE_ASSERT_OK(
          http_.Send(Request(rate, 0, 8192, true, invalid), client.put()));
      loom_serve_http_claim_t* claim = nullptr;
      const loom_serve_http_request_t* request = nullptr;
      ASSERT_NO_FATAL_FAILURE(Accept(client.get(), &claim, &request));
      ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
        return !interface_.runtime.vtable->is_pending(interface_.runtime.self);
      }));
      std::string response;
      IREE_ASSERT_OK(http_.Read(client.release(), false, &response));
      if (invalid) {
        EXPECT_NE(response.find("HTTP/1.1 400 Bad Request\r\n"),
                  std::string::npos);
      } else {
        EXPECT_NE(response.find("HTTP/1.1 200 OK\r\n"), std::string::npos);
        CheckJsonText(response, "E");
        ++completed;
      }
      EXPECT_EQ(interface_.telemetry.counters->completed, completed);
    }
  }
}

class SourceRecognitionHistoryTest
    : public SourceRecognitionHttpTest,
      public ::testing::WithParamInterface<History> {
 protected:
  void SetUp() override {
    if (GetParam() != History::kDisabled) {
      IREE_ASSERT_OK(loom_runtime_telemetry_stream_allocate(
          GetParam() == History::kBorrowed ? 32 : 1, iree_allocator_system(),
          &history_));
    }
    SourceRecognitionHttpTest::SetUp();
  }
};

TEST_P(SourceRecognitionHistoryTest, ReplyFailureRetainsTheOriginalDecision) {
  // A preflight refusal and a successful transcription both lose their
  // replies. Neither failure can consume the next admission.
  for (uint32_t rate : {1u, 16000u}) {
    loom_serve::testing::HttpClient client;
    IREE_ASSERT_OK(http_.Send(Request(rate, 1), client.put()));
    loom_serve_http_claim_t* claim = nullptr;
    const loom_serve_http_request_t* request = nullptr;
    IREE_ASSERT_OK(http_.TakeRequest(client.get(), &claim, &request));
    send_allocator_.FailNextOwnerAllocation();
    interface_.http.accept(interface_.http.self, claim, 0);
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
      return !interface_.runtime.vtable->is_pending(interface_.runtime.self);
    }));
    ASSERT_FALSE(send_allocator_.armed());
    std::string response;
    IREE_ASSERT_OK(
        http_.Read(client.release(), /*allow_empty=*/true, &response));
    EXPECT_TRUE(response.empty());
  }
  for (bool fail_upload : {true, false}) {
    loom_serve::testing::HttpClient client;
    IREE_ASSERT_OK(http_.Send(Request(16000), client.put()));
    loom_serve_http_claim_t* claim = nullptr;
    const loom_serve_http_request_t* request = nullptr;
    if (fail_upload) {
      owner_allocator_.FailNextOwnerAllocation();
    }
    ASSERT_NO_FATAL_FAILURE(Accept(client.get(), &claim, &request));
    EXPECT_FALSE(owner_allocator_.armed());
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
      return !interface_.runtime.vtable->is_pending(interface_.runtime.self);
    }));
    std::string response;
    IREE_ASSERT_OK(http_.Read(client.release(), false, &response));
    EXPECT_EQ(response.find(fail_upload ? "HTTP/1.1 503" : "HTTP/1.1 200"), 0u);
    if (!fail_upload) {
      CheckJsonText(response, "E");
    }
  }
  loom_service::testing::CheckHistory(GetParam(), history_,
                                      interface_.telemetry.stream);
  EXPECT_EQ(loom_service::testing::SampleCount(
                interface_.telemetry.latency
                    ->outcomes[LOOM_SERVICE_TELEMETRY_FAILED]),
            3u);
  if (GetParam() == History::kBorrowed) {
    loom_service::testing::ExpectRequestHistory(
        history_, 1, LOOM_SERVICE_TELEMETRY_FAILED,
        IREE_STATUS_RESOURCE_EXHAUSTED,
        {IREE_STATUS_OUT_OF_RANGE, IREE_STATUS_RESOURCE_EXHAUSTED});
    loom_service::testing::ExpectRequestHistory(
        history_, 2, LOOM_SERVICE_TELEMETRY_FAILED,
        IREE_STATUS_RESOURCE_EXHAUSTED, {IREE_STATUS_RESOURCE_EXHAUSTED});
    loom_service::testing::ExpectRequestHistory(
        history_, 3, LOOM_SERVICE_TELEMETRY_FAILED,
        IREE_STATUS_RESOURCE_EXHAUSTED, {IREE_STATUS_RESOURCE_EXHAUSTED});
    loom_service::testing::ExpectRequestHistory(
        history_, 4, LOOM_SERVICE_TELEMETRY_COMPLETED, IREE_STATUS_OK, {});
  }
  EXPECT_EQ(interface_.telemetry.counters->failed, 3u);
  EXPECT_EQ(interface_.telemetry.counters->completed, 1u);
  EXPECT_EQ(interface_.telemetry.counters->rejected, 0u);
  ASSERT_EQ(diagnostics_.size(), 3u);
  const auto& refusal = diagnostics_[0];
  EXPECT_EQ(refusal.model, "recognition");
  EXPECT_EQ(
      refusal.stream_ordinal,
      history_ ? loom_runtime_telemetry_stream_identity(history_).ordinal : 0u);
  EXPECT_EQ(refusal.request, 1u);
  EXPECT_EQ(refusal.work, LOOM_SERVICE_WORK_DECLINED);
  EXPECT_TRUE(refusal.delivery_is_primary());
  EXPECT_NE(refusal.work_status.find(
                "PCM upload exceeds the model input frame limit"),
            std::string::npos);
  EXPECT_NE(refusal.delivery_status.find("response allocation witness"),
            std::string::npos);
  EXPECT_EQ(diagnostics_[1].work, LOOM_SERVICE_WORK_COMPLETED);
  EXPECT_TRUE(diagnostics_[1].delivery_is_primary());
  EXPECT_EQ(diagnostics_[1].work_status, "OK");
  EXPECT_EQ(diagnostics_[2].work, LOOM_SERVICE_WORK_FAILED);
  EXPECT_EQ(diagnostics_[2].delivery, LOOM_SERVICE_DELIVERY_ACCEPTED);
  EXPECT_NE(diagnostics_[2].work_status.find("response allocation witness"),
            std::string::npos);
}

// Recognition borrows registration history. A standalone service retains
// counters and latency without allocating a private stream.
INSTANTIATE_TEST_SUITE_P(Recording, SourceRecognitionHistoryTest,
                         ::testing::Values(History::kBorrowed,
                                           History::kOverwritten,
                                           History::kDisabled));

TEST_F(SourceRecognitionHttpTest, RawPcmLimitsRejectOnlyTheAffectedRequest) {
  // The first upload exceeds normalized duration before admission. The second
  // fits that duration but exceeds filter storage on its accepted CPU task.
  for (uint32_t rate : {1u, UINT32_MAX}) {
    loom_serve::testing::HttpClient client;
    IREE_ASSERT_OK(http_.Send(Request(rate, 1), client.put()));
    loom_serve_http_claim_t* claim = nullptr;
    const loom_serve_http_request_t* request = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(client.get(), &claim, &request));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
      return !interface_.runtime.vtable->is_pending(interface_.runtime.self);
    }));
    std::string response;
    IREE_ASSERT_OK(http_.Read(client.release(), false, &response));
    EXPECT_NE(response.find("HTTP/1.1 400 Bad Request\r\n"), std::string::npos);
  }
  loom_serve::testing::HttpClient client;
  IREE_ASSERT_OK(http_.Send(Request(24000), client.put()));
  loom_serve_http_claim_t* claim = nullptr;
  const loom_serve_http_request_t* request = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client.get(), &claim, &request));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      [&] { return interface_.telemetry.counters->completed == 1; }));
  std::string response;
  IREE_ASSERT_OK(http_.Read(client.release(), false, &response));
  EXPECT_NE(response.find("HTTP/1.1 200 OK\r\n"), std::string::npos);
  CheckJsonText(response, "E");
}

class SourceRecognitionHttpFailureTest
    : public SourceRecognitionHttpTest,
      public ::testing::WithParamInterface<std::tuple<size_t, bool>> {};

TEST_P(SourceRecognitionHttpFailureTest, SourceCompletionPreservesServing) {
  loom_serve::testing::HttpClient rejected;
  loom_serve::testing::HttpClient peer;
  const auto [frame_count, concurrent_peer] = GetParam();
  IREE_ASSERT_OK(
      http_.Send(Request(16000, frame_count, -8192), rejected.put()));
  loom_serve_http_claim_t* claim = nullptr;
  const loom_serve_http_request_t* request = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(rejected.get(), &claim, &request));
  if (concurrent_peer) {
    IREE_ASSERT_OK(http_.Send(Request(16000), peer.put()));
    ASSERT_NO_FATAL_FAILURE(Accept(peer.get(), &claim, &request));
  }
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
    return !interface_.runtime.vtable->is_pending(interface_.runtime.self);
  }));
  std::string response;
  IREE_ASSERT_OK(http_.Read(rejected.release(), false, &response));
  EXPECT_EQ(response.find("HTTP/1.1 400 Bad Request\r\n"), 0u);
  EXPECT_NE(response.find(R"("message":"INVALID_ARGUMENT")"), std::string::npos)
      << response;
  EXPECT_EQ(response.find("recognition fixture accumulator"),
            std::string::npos);
  if (concurrent_peer) {
    IREE_ASSERT_OK(http_.Read(peer.release(), false, &response));
    EXPECT_EQ(response.find("HTTP/1.1 200 OK\r\n"), 0u);
    CheckJsonText(response, "E");
  }
  loom_serve::testing::HttpClient replacement;
  IREE_ASSERT_OK(http_.Send(Request(16000), replacement.put()));
  ASSERT_NO_FATAL_FAILURE(Accept(replacement.get(), &claim, &request));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil([&] {
    return !interface_.runtime.vtable->is_pending(interface_.runtime.self);
  }));
  IREE_ASSERT_OK(http_.Read(replacement.release(), false, &response));
  EXPECT_EQ(response.find("HTTP/1.1 200 OK\r\n"), 0u);
  CheckJsonText(response, "E");
}

// The five-frame upload is fully staged before the source rejects it. The
// longer upload still has input queued when that same source failure arrives.
// A lone row releases the model's backing; a concurrent peer keeps it resident.
INSTANTIATE_TEST_SUITE_P(QueuedInput, SourceRecognitionHttpFailureTest,
                         ::testing::Combine(::testing::Values(5u, 19u),
                                            ::testing::Bool()));

}  // namespace
