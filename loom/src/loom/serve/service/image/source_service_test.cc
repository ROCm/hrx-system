// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "iree/async/proactor.h"
#include "iree/base/internal/base64.h"
#include "iree/base/internal/json.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/testing/temp_file.h"
#include "iree/vm/buffer.h"
#include "loom/runtime/program/package.h"
#include "loom/runtime/program/variant_pool.h"
#include "loom/runtime/telemetry/field.h"
#include "loom/runtime/telemetry/stream.h"
#include "loom/runtime/testing/application.h"
#include "loom/runtime/testing/stalled_stderr.h"
#include "loom/runtime/testing/worker_gate.h"
#include "loom/serve/media/image.h"
#include "loom/serve/media/image_codec.h"
#include "loom/serve/server/model_registration.h"
#include "loom/serve/server/router.h"
#include "loom/serve/service/image/http.h"
#include "loom/serve/service/image/model.h"
#include "loom/serve/service/image/output.h"
#include "loom/serve/service/image/service.h"
#include "loom/serve/telemetry/record.h"
#include "loom/serve/testing/http_harness.h"
#include "loom/serve/testing/model.h"
#include "loom/serve/testing/model_wait.h"
#include "loom/serve/testing/package.h"
#include "loom/serve/transport/http/listener.h"

namespace {

struct ImageRequest {
  ~ImageRequest() { loom_serve_image_request_deinitialize(&value); }

  iree_status_t Initialize(iree_string_view_t body, uint32_t width,
                           uint32_t height) {
    const loom_serve_image_request_options_t options = {
        .model = IREE_SV("fixture-image"),
        .width = width,
        .height = height,
        .host_allocator = iree_allocator_system(),
    };
    return loom_serve_image_http_parse(body, &options, &value);
  }

  // Decoded input remains live until source cohort capture has finished.
  loom_serve_image_request_t value = {};
};

class SourceImageServiceTest : public ::testing::TestWithParam<uint32_t> {
 protected:
  static constexpr uint32_t kWidth = 7;
  static constexpr uint32_t kHeight = 5;
  static constexpr size_t kPixels = kWidth * kHeight;

  void SetUp() override {
    const char* source_path = std::getenv("LOOM_SERVE_TEST_MODEL_SOURCE");
    ASSERT_NE(source_path, nullptr);
    auto application_options = loom_runtime_test_application_options_default();
    if (application_options.backing == LOOM_RUNTIME_POOL_BACKING_ELASTIC) {
      // Small fixture images fit, but a 64x64 RGBA8 image does not.
      application_options.slab_size = 4096;
      application_options.memory_limit = 16 * 1024;
    }
    loom_runtime_test_application_t* application = nullptr;
    IREE_ASSERT_OK(loom_runtime_test_application_acquire(
        &application_options, host_allocator_, &application));
    host_ = loom_runtime_test_application_host(application);
    group_ = loom_runtime_test_application_device_group(application);
    device_ = loom_runtime_test_application_device_at(application, 0);
    storage_owner_ = loom_runtime_device_group_pool_at(
        loom_runtime_test_application_device_group(application), 0);
    const std::string source = source_path;
    directory_ = source.substr(0, source.find_last_of('/'));
    auto options = loom_serve_http_server_options_default();
    // Six-way geometry coverage requires six slots. The seventh makes delivery
    // retirement observable while four accepted image claims remain live.
    options.connection_capacity = 7;
    IREE_ASSERT_OK(
        loom_serve_http_server_allocate(loom_runtime_host_proactor_pool(host_),
                                        &options, host_allocator_, &server_));
    auto listener_options = loom_serve_http_listener_options_default();
    listener_options.address = IREE_SV("127.0.0.1:0");
    IREE_ASSERT_OK(loom_serve_http_listener_allocate(
        server_, &listener_options, host_allocator_, &listener_));
    IREE_ASSERT_OK(http_.Initialize(server_, listener_));
  }

  void TearDown() override {
    if (http_.joinable()) {
      loom_serve_http_server_request_stop(server_);
      IREE_EXPECT_OK(http_.Join());
    }
    loom_runtime_device_group_set_observer(group_, {});
    IREE_EXPECT_OK(loom_serve_http_listener_free(listener_));
    loom_serve_http_server_free(server_);
    IREE_EXPECT_OK(loom_serve_image_model_free(model_));
  }

  void Observe(const loom_serve_service_t& interface) {
    const loom_runtime_wake_callback_t observer = {
        [](void* self) {
          iree_notification_post(static_cast<iree_notification_t*>(self),
                                 IREE_ALL_WAITERS);
        },
        loom_serve_http_server_notification(server_),
    };
    loom_runtime_device_group_set_observer(group_, observer);
    interface.runtime.vtable->set_observer(interface.runtime.self, observer);
  }

  template <typename Predicate>
  void AdvanceUntil(const loom_serve_service_t& interface, Predicate ready,
                    loom_runtime_service_flags_t flags = 0) {
    auto* notification = loom_serve_http_server_notification(server_);
    while (!ready()) {
      const auto ticket = iree_notification_prepare_wait(notification);
      iree_status_t status = loom_runtime_device_group_advance(group_);
      bool progress = false;
      if (iree_status_is_ok(status)) {
        status = interface.runtime.vtable->advance(interface.runtime.self,
                                                   flags, &progress);
      }
      if (!iree_status_is_ok(status) || ready() || progress) {
        iree_notification_cancel_wait(notification);
      } else {
        iree_notification_commit_wait(notification, ticket, IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      }
      IREE_ASSERT_OK(status);
    }
  }

  void Start() {
    http_.Start([this] {
      const loom_serve_image_generator_t generator =
          loom_serve_image_model_generator(model_);
      const loom_serve_image_service_options_t options = {
          .name = loom_serve_image_model_name(model_),
          .width = kWidth,
          .height = kHeight,
          .pending_capacity = 8,
          .variant_capacity = 16,
          .heartbeat_interval = 0,
      };
      loom_serve_image_service_t* service = nullptr;
      iree_status_t status = loom_serve_image_service_allocate(
          host_, generator, &options, nullptr, host_allocator_, &service);
      if (iree_status_is_ok(status)) {
        const auto interface = loom_serve_image_http_interface(service);
        loom_serve_registry_t* registry = nullptr;
        status = loom_serve_registry_allocate(1, &interface, 0, {},
                                              host_allocator_, &registry);
        if (iree_status_is_ok(status)) {
          status = loom_serve_router_run(
              loom_runtime_host_executor(host_), server_, registry,
              {
                  .request_quota = options.pending_capacity,
                  .holding_capacity =
                      loom_serve_http_server_connection_capacity(server_) / 2,
                  .resources = {.device_group = group_},
              },
              host_allocator_);
        }
        status = iree_status_join(status, loom_serve_registry_free(registry));
      }
      loom_serve_image_service_free(service);
      return status;
    });
  }

  void CreateStandaloneModel(
      loom_runtime_variant_cache_options_t cache = {2, 16 * 1024 * 1024},
      iree_allocator_t allocator = iree_allocator_system()) {
    loom_serve::testing::ModelDocument document;
    IREE_ASSERT_OK(document.Load(directory_ + "/model.json"));
    const loom_serve_image_model_options_t options = {
        .sources = document.value().sources,
        .checkpoint_directory = IREE_SV("."),
        .height = kHeight,
        .width = kWidth,
        .text_tokens = 32,
        .command_quantum = GetParam(),
        .specialization_cache = cache,
    };
    IREE_ASSERT_OK(loom_serve_image_model_allocate(
        device_, storage_owner_, &options, allocator, &model_));
  }

  void Wait(loom_runtime_execution_frontier_t frontier) {
    for (size_t i = 0; i < IREE_ARRAYSIZE(frontier.semaphores); ++i) {
      IREE_ASSERT_OK(loom_runtime_workspace_wait(
          loom_runtime_pool_workspace(storage_owner_), frontier.semaphores[i],
          frontier.values[i]));
    }
  }

  void StartManaged() {
    http_.Start([this]() -> iree_status_t {
      const loom_serve_model_registration_options_t options = {
          .device_group = group_,
          .heartbeat_interval = 0,
      };
      loom_serve_registry_t* registry = nullptr;
      IREE_RETURN_IF_ERROR(loom_serve_registry_allocate(
          0, nullptr, 2, loom_serve_model_registration_factory(&options),
          host_allocator_, &registry));
      iree_status_t status = loom_serve_router_run(
          loom_runtime_host_executor(host_), server_, registry,
          {
              .request_quota = 16,
              .holding_capacity =
                  loom_serve_http_server_connection_capacity(server_) - 1,
              .resources = {.device_group = group_},
          },
          host_allocator_);
      return iree_status_join(status, loom_serve_registry_free(registry));
    });
  }

  iree_status_t PrepareSingle(iree_string_view_t body, uint32_t width,
                              uint32_t height,
                              loom_service_image_prepared_t* out_prepared) {
    ImageRequest input;
    IREE_RETURN_IF_ERROR(input.Initialize(body, width, height));
    loom_service_prepared_request_t request = {};
    uint32_t resolved_width = 0;
    uint32_t resolved_height = 0;
    iree_status_t rejection = iree_ok_status();
    IREE_RETURN_IF_ERROR(loom_serve_image_model_prepare_request(
        model_, &input.value, &request, &resolved_width, &resolved_height,
        &rejection));
    if (!iree_status_is_ok(rejection)) {
      return rejection;
    }
    const iree_host_size_t output_length =
        (iree_host_size_t)resolved_width * resolved_height * 4;
    const iree_status_t status = loom_serve_image_model_prepare_batch(
        model_, 1, &request, /*inputs=*/nullptr, &output_length, out_prepared,
        /*out_media_decode_ns=*/nullptr, /*out_item_rejections=*/nullptr,
        &rejection);
    iree_vm_buffer_release(request.bytes);
    if (!iree_status_is_ok(status)) {
      iree_status_free(rejection);
      return status;
    }
    return rejection;
  }

  std::string Declaration(const std::string& name, const std::string& source,
                          const char* admission = "open") {
    return "{\"name\":\"" + name + "\",\"base_directory\":\"" +
           std::filesystem::absolute(source).string() + "\",\"admission\":\"" +
           admission +
           "\",\"definition\":{\"kind\":\"image\",\"prepare\":\"prepare.loom\","
           "\"control\":\"control.loom\",\"sources\":[\"config.loom\","
           "\"generate.loom\"],"
           "\"checkpoint\":\"" +
           std::filesystem::absolute(directory_).string() +
           "\",\"width\":7,\"height\":5,\"text_tokens\":32,\"command_"
           "quantum\":" +
           std::to_string(GetParam()) + "}}";
  }

  std::string ModelStatus(const std::string& name) {
    const auto listing = Read(Send("GET", "/v1/status"));
    const size_t begin = listing.find("\"id\":\"" + name + "\"");
    if (begin == std::string::npos) {
      return {};
    }
    const size_t end = listing.find("{\"object\":\"model\"", begin);
    return listing.substr(begin, end == std::string::npos ? end : end - begin);
  }

  std::string WaitModelState(const std::string& name,
                             const std::string& marker) {
    return loom_serve::testing::WaitModelState(
        http_, name, marker, [this, &name] { return ModelStatus(name); });
  }

  void WaitModelAbsent(const std::string& name) {
    loom_serve::testing::WaitModelAbsent(
        http_, [this, &name] { return ModelStatus(name); });
  }

  int Send(const std::string& method, const std::string& target,
           const std::string& body = "", const std::string& headers = "") {
    if (http_.failed() || HasFatalFailure()) {
      return -1;
    }
    const std::string request =
        method + " " + target +
        " HTTP/1.1\r\nHost: local\r\n"
        "Content-Type: application/json\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n" + headers + "\r\n" + body;
    int client = -1;
    [&] { IREE_ASSERT_OK(http_.Send(request, &client)); }();
    return client;
  }

  std::string Read(int client, bool allow_empty = false) {
    std::string response;
    if (http_.failed() || HasFatalFailure()) {
      if (client >= 0) {
        EXPECT_EQ(close(client), 0);
      }
      return response;
    }
    [&] { IREE_ASSERT_OK(http_.Read(client, allow_empty, &response)); }();
    return response;
  }

  static std::vector<uint8_t> Pixels(size_t tokens, uint64_t seed,
                                     size_t count = kPixels,
                                     float red_strength = 1.0f,
                                     float green_strength = 1.0f) {
    std::vector<uint8_t> pixels(count * 4);
    const auto quantize = [](float value) {
      return uint8_t(std::nearbyint((value / 2.0f + 0.5f) * 255.0f));
    };
    for (size_t i = 0; i < count; ++i) {
      pixels[4 * i] = quantize((seed & 1 ? 1.0f : -1.0f) * red_strength);
      pixels[4 * i + 1] =
          quantize((tokens & 1 ? 1.0f : -1.0f) * green_strength);
      pixels[4 * i + 2] = i & 1 ? 255 : 0;
      pixels[4 * i + 3] = 255;
    }
    return pixels;
  }

  std::string EncodedPixels(size_t tokens, uint64_t seed,
                            uint32_t width = kWidth, uint32_t height = kHeight,
                            float red_strength = 1.0f,
                            float green_strength = 1.0f) {
    const auto pixels = Pixels(tokens, seed, (size_t)width * height,
                               red_strength, green_strength);
    iree_byte_span_t png;
    IREE_EXPECT_OK(loom_serve_image_encode_rgba8_png(
        width, height, iree_make_const_byte_span(pixels.data(), pixels.size()),
        host_allocator_, &png));
    std::string encoded(iree_base64_encoded_size(png.data_length), '\0');
    size_t length = 0;
    IREE_EXPECT_OK(iree_base64_encode(
        iree_make_const_byte_span(png.data, png.data_length),
        iree_make_mutable_string_view(encoded.data(), encoded.size()),
        &length));
    encoded.resize(length);
    iree_allocator_free(host_allocator_, png.data);
    return encoded;
  }

  static uint64_t Number(const std::string& response, const char* field,
                         const char* object = nullptr) {
    uint64_t result = 0;
    [&] {
      const auto start = response.find("\r\n\r\n");
      ASSERT_NE(start, std::string::npos) << response;
      auto value = iree_make_string_view(response.data() + start + 4,
                                         response.size() - start - 4);
      if (object) {
        IREE_ASSERT_OK(iree_json_lookup_object_value(
            value, iree_make_cstring_view(object), &value));
      }
      IREE_ASSERT_OK(iree_json_lookup_object_value(
          value, iree_make_cstring_view(field), &value));
      IREE_ASSERT_OK(iree_json_parse_uint64(value, &result));
    }();
    return result;
  }

  static double Decimal(const std::string& response, const char* field,
                        const char* object = nullptr) {
    double result = 0;
    [&] {
      const auto start = response.find("\r\n\r\n");
      ASSERT_NE(start, std::string::npos) << response;
      auto value = iree_make_string_view(response.data() + start + 4,
                                         response.size() - start - 4);
      if (object) {
        IREE_ASSERT_OK(iree_json_lookup_object_value(
            value, iree_make_cstring_view(object), &value));
      }
      IREE_ASSERT_OK(iree_json_lookup_object_value(
          value, iree_make_cstring_view(field), &value));
      IREE_ASSERT_OK(iree_json_parse_double(value, &result));
    }();
    return result;
  }

  std::string SelectVariant(uint64_t variant, uint64_t expected,
                            const char* name = "fixture-image") {
    return Read(Send("POST", "/v1/models/variants/select",
                     "{\"model\":\"" + std::string(name) +
                         "\",\"variant\":" + std::to_string(variant) +
                         ",\"expected\":" + std::to_string(expected) + "}"));
  }

  void CheckAbandonedImage(loom_runtime_service_flags_t flags) {
    ASSERT_NO_FATAL_FAILURE(CreateStandaloneModel());
    const loom_serve_image_service_options_t options = {
        .name = loom_serve_image_model_name(model_),
        .width = kWidth,
        .height = kHeight,
        .pending_capacity = 8,
        .heartbeat_interval = 0,
    };
    std::unique_ptr<loom_serve_image_service_t,
                    decltype(&loom_serve_image_service_free)>
        service(nullptr, loom_serve_image_service_free);
    loom_serve_service_t interface = {};
    auto* notification = loom_serve_http_server_notification(server_);
    auto create_service = [&] {
      loom_serve_image_service_t* value = nullptr;
      IREE_ASSERT_OK(loom_serve_image_service_allocate(
          host_, loom_serve_image_model_generator(model_), &options, nullptr,
          host_allocator_, &value));
      service.reset(value);
      interface = loom_serve_image_http_interface(value);
      Observe(interface);
    };
    ASSERT_NO_FATAL_FAILURE(create_service());
    auto accept = [&](int client, loom_serve_http_claim_t** connection) {
      const loom_serve_http_request_t* request = nullptr;
      IREE_ASSERT_OK(http_.TakeRequest(client, connection, &request));
      interface.http.accept(interface.http.self, *connection, 0);
    };

    std::array<int, 2> clients;
    std::array<loom_serve_http_claim_t*, 2> connections = {};
    for (size_t i = 0; i < clients.size(); ++i) {
      clients[i] = Send("POST", "/v1/images/generations",
                        R"({"model":"fixture-image","prompt":"ab"})");
      ASSERT_NO_FATAL_FAILURE(accept(clients[i], &connections[i]));
    }
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
      return std::string(interface.snapshot(interface.runtime.self).phase) ==
             "generating";
    }));
    EXPECT_EQ(interface.snapshot(interface.runtime.self).active_requests, 2u);
    if (!iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
      for (size_t i = 0; i < clients.size(); ++i) {
        const linger reset = {1, 0};
        ASSERT_EQ(setsockopt(clients[i], SOL_SOCKET, SO_LINGER, &reset,
                             sizeof(reset)),
                  0);
        ASSERT_EQ(close(clients[i]), 0);
        iree_notification_await(
            notification,
            [](void* self) {
              return !loom_serve_http_claim_is_open(
                  static_cast<loom_serve_http_claim_t*>(self));
            },
            connections[i], iree_infinite_timeout());
      }
    }
    // Retire the accepted first part and its workspace before releasing the
    // pin. Split execution must skip the second kernel and output feedback;
    // neither path needs a PNG/base64 borrower for an absent consumer.
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
        interface, [&] { return interface.telemetry.counters->cancelled == 2; },
        flags));
    EXPECT_EQ(interface.telemetry.counters->batches, 1u);
    EXPECT_STREQ(interface.snapshot(interface.runtime.self).phase, "idle");
    EXPECT_FALSE(interface.runtime.vtable->is_pending(interface.runtime.self));
    EXPECT_EQ(interface.telemetry.counters->cancelled, 2u);
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
      return !interface.runtime.vtable->is_pending(interface.runtime.self);
    }));
    if (iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING)) {
      for (int client : clients) {
        EXPECT_TRUE(Read(client, /*allow_empty=*/true).empty());
      }
      interface.runtime.vtable->set_observer(interface.runtime.self, {});
      service.reset();
      ASSERT_NO_FATAL_FAILURE(create_service());
    }

    // Reuse the actual generator after retirement, including its prepared
    // input and output storage, and compare the complete encoded response.
    const int next =
        Send("POST", "/v1/images/generations",
             R"({"model":"fixture-image","prompt":"aba","seed":1})");
    ASSERT_NO_FATAL_FAILURE(accept(next, &connections[0]));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
      return interface.telemetry.counters->completed == 1;
    }));
    EXPECT_NE(Read(next).find("\"b64_json\":\"" + EncodedPixels(3, 1) + "\""),
              std::string::npos);
    EXPECT_EQ(interface.telemetry.counters->failed, 0u);
    interface.runtime.vtable->set_observer(interface.runtime.self, {});
  }

  void CheckHttpCohort(const char* reset_phase) {
    ASSERT_NO_FATAL_FAILURE(CreateStandaloneModel());
    const loom_serve_image_service_options_t options = {
        .name = loom_serve_image_model_name(model_),
        .width = kWidth,
        .height = kHeight,
        .pending_capacity = 3,
    };
    loom_serve_image_service_t* value = nullptr;
    IREE_ASSERT_OK(loom_serve_image_service_allocate(
        host_, loom_serve_image_model_generator(model_), &options, nullptr,
        host_allocator_, &value));
    const auto interface = loom_serve_image_http_interface(value);
    auto* notification = loom_serve_http_server_notification(server_);
    Observe(interface);

    auto destroy = [&](loom_serve_image_service_t* service) {
      bool progress = false;
      IREE_EXPECT_OK(interface.runtime.vtable->advance(
          interface.runtime.self, LOOM_RUNTIME_SERVICE_FLAG_STOPPING,
          &progress));
      AdvanceUntil(
          interface,
          [&] {
            return !interface.runtime.vtable->is_pending(
                interface.runtime.self);
          },
          LOOM_RUNTIME_SERVICE_FLAG_STOPPING);
      interface.runtime.vtable->set_observer(interface.runtime.self, {});
      loom_serve_image_service_free(service);
    };
    std::unique_ptr<loom_serve_image_service_t, decltype(destroy)> service(
        value, destroy);
    auto accept = [&](int client, loom_serve_http_claim_t** connection) {
      const loom_serve_http_request_t* request = nullptr;
      IREE_ASSERT_OK(http_.TakeRequest(client, connection, &request));
      interface.http.accept(interface.http.self, *connection, 0);
    };
    const std::array<std::string, 4> inputs = {
        R"({"model":"fixture-image","prompt":"ab","seed":0,"loras":[{"id":"red","scale":-0.75},{"id":"green","scale":-0.5}]})",
        R"({"model":"fixture-image","prompt":"ab","seed":2,"size":"6x6"})",
        R"({"model":"fixture-image","prompt":"aba","seed":1,"loras":[{"id":"green","scale":-0.25},{"id":"red","scale":-1.5}],"size":"5x7"})",
        R"({"model":"fixture-image","prompt":"ab","loras":[{"id":"red"},{"id":"\u0072ed","scale":0}]})",
    };
    std::array<loom_serve::testing::HttpClient, 4> clients;
    std::array<loom_serve_http_claim_t*, 4> connections = {};
    for (size_t i = 0; i < inputs.size(); ++i) {
      *clients[i].put() = Send("POST", "/v1/images/generations", inputs[i]);
      ASSERT_NO_FATAL_FAILURE(accept(clients[i].get(), &connections[i]));
    }
    // Cohorts share the same total host credit as queued work. Overflow is
    // rejected before any source task; it cannot grow the pending snapshot.
    loom_serve::testing::HttpClient overflow(
        Send("POST", "/v1/images/generations", inputs[0]));
    loom_serve_http_claim_t* overflow_connection = nullptr;
    ASSERT_NO_FATAL_FAILURE(accept(overflow.get(), &overflow_connection));
    EXPECT_EQ(Read(overflow.release()).find("HTTP/1.1 503"), 0u);
    std::unique_ptr<loom_runtime::testing::WorkerGate> preparation_gate;
    if (reset_phase && std::strcmp(reset_phase, "preparing") == 0) {
      preparation_gate = std::make_unique<loom_runtime::testing::WorkerGate>(
          loom_runtime_host_executor(host_));
      ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
        return std::string(interface.snapshot(interface.runtime.self).phase) ==
               "preparing";
      }));
      const linger reset = {1, 0};
      ASSERT_EQ(setsockopt(clients[0].get(), SOL_SOCKET, SO_LINGER, &reset,
                           sizeof(reset)),
                0);
      ASSERT_EQ(close(clients[0].release()), 0);
      iree_notification_await(
          notification,
          [](void* self) {
            return !loom_serve_http_claim_is_open(
                static_cast<loom_serve_http_claim_t*>(self));
          },
          connections[0], iree_infinite_timeout());
      bool progress = false;
      IREE_ASSERT_OK(interface.runtime.vtable->advance(interface.runtime.self,
                                                       0, &progress));
      EXPECT_TRUE(progress);
      EXPECT_EQ(interface.snapshot(interface.runtime.self).active_requests, 4u);
      EXPECT_EQ(interface.telemetry.counters->cancelled, 0u);

      // Three surviving original claims plus four new claimed requests exactly
      // fill the transport. The fourth successor cannot publish unless the
      // dead delivery receipt retired while the preparation process is still
      // queued behind the worker gate.
      std::array<loom_serve::testing::HttpClient, 4> successors;
      std::array<loom_serve_http_claim_t*, 4> successor_connections = {};
      for (size_t i = 0; i < successors.size(); ++i) {
        *successors[i].put() = Send("GET", "/healthz");
        const loom_serve_http_request_t* successor_request = nullptr;
        IREE_ASSERT_OK(http_.TakeRequest(successors[i].get(),
                                         &successor_connections[i],
                                         &successor_request));
      }
      for (auto* successor : successor_connections) {
        loom_serve_http_claim_abort(successor);
      }
      preparation_gate.reset();
    }
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
      return std::string(interface.snapshot(interface.runtime.self).phase) ==
             "generating";
    }));
    const auto snapshot = interface.snapshot(interface.runtime.self);
    EXPECT_EQ(
        snapshot.active_requests,
        reset_phase && std::strcmp(reset_phase, "preparing") == 0 ? 1u : 2u);
    EXPECT_EQ(snapshot.queued_requests, 1u);
    EXPECT_EQ(interface.telemetry.counters->rejected, 2u);
    EXPECT_EQ(Read(clients[3].release()).find("HTTP/1.1 400"), 0u);
    // The later compatible item overtakes the incompatible geometry without
    // changing either item's private palette or terminal image dimensions.
    loom_service_request_snapshot_t request;
    ASSERT_TRUE(
        interface.inspection.request_at(interface.runtime.self, 0, &request));
    EXPECT_EQ(
        request.id,
        reset_phase && std::strcmp(reset_phase, "preparing") == 0 ? 3u : 2u);
    ASSERT_TRUE(
        interface.inspection.request_at(interface.runtime.self, 1, &request));
    EXPECT_EQ(
        request.id,
        reset_phase && std::strcmp(reset_phase, "preparing") == 0 ? 2u : 1u);
    if (!reset_phase || std::strcmp(reset_phase, "preparing") != 0) {
      ASSERT_TRUE(
          interface.inspection.request_at(interface.runtime.self, 2, &request));
      EXPECT_EQ(request.id, 3u);
    }
    if (reset_phase && std::strcmp(reset_phase, "preparing") != 0) {
      ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
        return std::string(interface.snapshot(interface.runtime.self).phase) ==
               reset_phase;
      }));
      const linger reset = {1, 0};
      ASSERT_EQ(setsockopt(clients[0].get(), SOL_SOCKET, SO_LINGER, &reset,
                           sizeof(reset)),
                0);
      ASSERT_EQ(close(clients[0].release()), 0);
      iree_notification_await(
          notification,
          [](void* self) {
            return !loom_serve_http_claim_is_open(
                static_cast<loom_serve_http_claim_t*>(self));
          },
          connections[0], iree_infinite_timeout());
    }
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
      return interface.telemetry.counters->completed +
                 interface.telemetry.counters->cancelled ==
             3;
    }));
    if (!reset_phase) {
      const std::string response = Read(clients[0].release());
      EXPECT_NE(response.find("\"b64_json\":\"" +
                              EncodedPixels(2, 0, 7, 5, 0.25f, 0.5f) + "\""),
                std::string::npos);
      EXPECT_EQ(Number(response, "batch_size", "timings"), 2u);
    }
    const std::string compatible_response = Read(clients[2].release());
    EXPECT_NE(
        compatible_response.find(
            "\"b64_json\":\"" + EncodedPixels(3, 1, 5, 7, -0.5f, 0.75f) + "\""),
        std::string::npos);
    EXPECT_EQ(
        Number(compatible_response, "batch_size", "timings"),
        reset_phase && std::strcmp(reset_phase, "preparing") == 0 ? 1u : 2u);
    const std::string independent_response = Read(clients[1].release());
    EXPECT_NE(independent_response.find("\"b64_json\":\"" +
                                        EncodedPixels(2, 2, 6, 6) + "\""),
              std::string::npos);
    EXPECT_EQ(Number(independent_response, "batch_size", "timings"), 1u);
    EXPECT_EQ(interface.telemetry.counters->completed, reset_phase ? 2u : 3u);
    EXPECT_EQ(interface.telemetry.counters->cancelled, reset_phase ? 1u : 0u);
    EXPECT_EQ(interface.telemetry.counters->failed, 0u);
    // Two cohorts, not three serial images, each using the same source command.
    EXPECT_EQ(interface.telemetry.counters->batches, GetParam() ? 4u : 2u);
    EXPECT_STREQ(interface.snapshot(interface.runtime.self).phase, "idle");
    std::vector<loom_runtime_telemetry_record_t> prepared_records;
    uint64_t cursor = 0;
    const auto head =
        loom_runtime_telemetry_stream_head(interface.telemetry.stream);
    while (cursor < head) {
      loom_runtime_telemetry_record_t record;
      ASSERT_EQ(loom_runtime_telemetry_stream_read(interface.telemetry.stream,
                                                   &cursor, &record),
                LOOM_RUNTIME_TELEMETRY_READ_RECORD);
      if (std::strcmp(record.event->name, "image_prepared") == 0) {
        prepared_records.push_back(record);
      }
    }
    service.reset();
    IREE_ASSERT_OK(loom_serve_image_model_free(model_));
    model_ = nullptr;
    // The disconnected slot retires after the gated CPU loan, before source
    // batch capture. Only the two surviving jobs publish prepared events.
    ASSERT_EQ(
        prepared_records.size(),
        reset_phase && std::strcmp(reset_phase, "preparing") == 0 ? 2u : 3u);
    for (const auto& record : prepared_records) {
      loom_service_image_prepared_t expected;
      std::memcpy(&expected, record.data.words, sizeof(expected));
      IREE_ASSERT_OK(record.event->read_fields(
          &record,
          {&expected, [](void* self, iree_host_size_t count,
                         const loom_runtime_telemetry_field_t* fields) {
             const auto& expected =
                 *static_cast<loom_service_image_prepared_t*>(self);
             EXPECT_EQ(count, 5u);
             if (count == 5) {
               EXPECT_EQ(fields[0].value.uint64_value, expected.stage);
               EXPECT_EQ(fields[1].kind, LOOM_RUNTIME_TELEMETRY_FIELD_INT64);
               EXPECT_EQ(fields[1].value.int64_value, expected.tag);
               EXPECT_EQ(fields[2].value.uint64_value, expected.input_bytes);
               EXPECT_EQ(fields[3].value.uint64_value, expected.media_bytes);
               EXPECT_EQ(fields[4].value.uint64_value, expected.input_images);
             }
             return iree_ok_status();
           }}));
      iree_string_builder_t output;
      iree_string_builder_initialize(host_allocator_, &output);
      IREE_ASSERT_OK(loom_serve_telemetry_record_format(0, &record, &output));
      iree_string_view_t tag;
      IREE_ASSERT_OK(iree_json_lookup_object_value(
          iree_string_builder_view(&output), IREE_SV("tag"), &tag));
      int64_t value = 0;
      IREE_ASSERT_OK(iree_json_parse_int64(tag, &value));
      EXPECT_EQ(value, expected.tag);
      iree_string_builder_deinitialize(&output);
    }
  }

  // Allocator for model, transport and expected encoded output.
  const iree_allocator_t host_allocator_ = iree_allocator_system();
  // Shared CPU/JIT resources outlive every model and service task.
  loom_runtime_host_t* host_ = nullptr;
  // Application group enclosing all model and device resources.
  loom_runtime_device_group_t* group_ = nullptr;
  // Borrowed device record within the application group.
  loom_runtime_device_t* device_ = nullptr;
  // Explicit storage owner selected independently from execution placement.
  loom_runtime_pool_t* storage_owner_ = nullptr;
  // Source and tokenizer package borrowed by cold and HTTP registration.
  std::string directory_;
  // Real source-JIT model with two kernels and reflected private workspace.
  loom_serve_image_model_t* model_ = nullptr;
  // Production loopback carrier and request claim owner.
  loom_serve_http_server_t* server_ = nullptr;
  // Independent binding borrowing the HTTP owner and shared host pool.
  loom_serve_http_listener_t* listener_ = nullptr;
  // HTTP readiness and optional outer owner, joined before model destruction.
  loom_serve::testing::HttpHarness http_;
};

TEST_P(SourceImageServiceTest,
       UploadedExecutionChangesPartsAndPixelsWithoutRelinking) {
  ASSERT_NO_FATAL_FAILURE(CreateStandaloneModel());
  IREE_ASSERT_OK(loom_serve_image_model_activate(model_));
  const auto weights = loom_serve_image_model_parameter_activity(model_);
  Start();
  const auto inventory = Read(Send("GET", "/v1/models/variants", {},
                                   "X-Loom-Model: fixture-image\r\n"));
  ASSERT_EQ(inventory.find("HTTP/1.1 200"), 0u) << inventory;
  const uint64_t original = Number(inventory, "selected");
  const std::string request =
      R"({"model":"fixture-image","prompt":"aba","seed":1})";
  auto generate = [&](uint64_t seed) {
    const auto response = Read(Send("POST", "/v1/images/generations", request));
    EXPECT_EQ(response.find("HTTP/1.1 200"), 0u) << response;
    EXPECT_NE(response.find("\"b64_json\":\"" + EncodedPixels(3, seed) + "\""),
              std::string::npos)
        << response;
  };
  generate(1);
  std::ifstream input(directory_ + "/generate.loom");
  ASSERT_TRUE(input.good());
  std::string source((std::istreambuf_iterator<char>(input)), {});
  const std::string red = "scf.select %odd_seed, %high, %low";
  const auto red_position = source.find(red);
  ASSERT_NE(red_position, std::string::npos);
  source.replace(red_position, red.size(), "scf.select %odd_seed, %low, %high");
  const std::string launch = "  kernel.launch @pixels(%colors, %rgba)";
  const auto launch_position = source.find(launch);
  ASSERT_NE(launch_position, std::string::npos);
  // A second producer is a third barrier wave under command_quantum=1. The
  // replacement table must grow, while the retained source VM sees new counts.
  source.insert(
      launch_position,
      "  kernel.launch @colors(%request, %colors) : (buffer, buffer)\n");
  const std::string allocation = "index.constant 8 : offset";
  const auto allocation_position = source.find(allocation);
  ASSERT_NE(allocation_position, std::string::npos);
  source.replace(allocation_position, allocation.size(),
                 "index.constant 4160 : offset");
  loom_serve::testing::SourcePackage package;
  package.Add("model/generate.loom", source);
  IREE_ASSERT_OK(
      package.AddFile("model/config.loom", directory_ + "/config.loom"));
  int client = -1;
  IREE_ASSERT_OK(http_.Send(
      package.Request(
          "/v1/models/variants",
          "{\"model\":\"fixture-image\",\"base\":" + std::to_string(original) +
              ",\"sources\":[\"config.loom\",\"generate.loom\"],\"wait\":"
              "true}"),
      &client));
  const auto staged = Read(client);
  ASSERT_EQ(staged.find("HTTP/1.1 200"), 0u) << staged;
  const uint64_t candidate = Number(staged, "id", "variant");
  EXPECT_EQ(Number(staged, "selected"), original);
  generate(1);
  const auto selected = SelectVariant(candidate, original);
  ASSERT_EQ(selected.find("HTTP/1.1 200"), 0u) << selected;
  generate(0);
  EXPECT_EQ(SelectVariant(original, original).find("HTTP/1.1 409"), 0u);
  ASSERT_EQ(SelectVariant(original, candidate).find("HTTP/1.1 200"), 0u);
  generate(1);
  const auto metrics = Read(Send("GET", "/metrics"));
  const std::string batches = "\nloom_serve_server_batches_total ";
  const auto position = metrics.find(batches);
  ASSERT_NE(position, std::string::npos) << metrics;
  EXPECT_EQ(std::stoull(metrics.substr(position + batches.size())),
            GetParam() ? 9u : 4u);
  loom_serve::testing::SourcePackage broken;
  broken.Add("model/generate.loom", "not a Loom program");
  IREE_ASSERT_OK(http_.Send(
      broken.Request(
          "/v1/models/variants",
          "{\"model\":\"fixture-image\",\"base\":" + std::to_string(original) +
              ",\"sources\":[\"generate.loom\"],\"wait\":true}"),
      &client));
  const auto failed = Read(client);
  EXPECT_EQ(failed.find("HTTP/1.1 422"), 0u) << failed;
  EXPECT_EQ(Number(failed, "selected"), original);
  generate(1);
  // The original preparation owns the budget even when a candidate's command
  // program grows. Reject before selection without disturbing the live model.
  const std::string grown_allocation = "index.constant 4160 : offset";
  source.replace(source.find(grown_allocation), grown_allocation.size(),
                 "index.constant 16384 : offset");
  loom_serve::testing::SourcePackage over_budget;
  over_budget.Add("model/generate.loom", source);
  IREE_ASSERT_OK(
      over_budget.AddFile("model/config.loom", directory_ + "/config.loom"));
  IREE_ASSERT_OK(http_.Send(
      over_budget.Request(
          "/v1/models/variants",
          "{\"model\":\"fixture-image\",\"base\":" + std::to_string(original) +
              ",\"sources\":[\"config.loom\",\"generate.loom\"]}"),
      &client));
  const auto rejected = Read(client);
  EXPECT_EQ(rejected.find("HTTP/1.1 422"), 0u) << rejected;
  EXPECT_NE(rejected.find("workspace"), std::string::npos) << rejected;
  EXPECT_EQ(Number(rejected, "selected"), original);
  generate(1);
  loom_serve_http_server_request_stop(server_);
  IREE_ASSERT_OK(http_.Join());
  const auto retained = loom_serve_image_model_parameter_activity(model_);
  EXPECT_EQ(retained.read_bytes, weights.read_bytes);
  EXPECT_EQ(retained.prepared_bytes, weights.prepared_bytes);
  EXPECT_EQ(retained.activations, weights.activations);
}

TEST_P(SourceImageServiceTest, PreparedShapePinsCodeAcrossSelectionAndRemoval) {
  ASSERT_NO_FATAL_FAILURE(CreateStandaloneModel());
  const auto generator = loom_serve_image_model_generator(model_);
  const auto update = generator.execution_update;
  const std::string paths[] = {directory_ + "/config.loom",
                               directory_ + "/generate.loom"};
  std::string contents[2];
  for (size_t i = 0; i < 2; ++i) {
    std::ifstream input(paths[i]);
    ASSERT_TRUE(input.good());
    contents[i].assign(std::istreambuf_iterator<char>(input), {});
  }
  const std::string red = "scf.select %odd_seed, %high, %low";
  const auto red_position = contents[1].find(red);
  ASSERT_NE(red_position, std::string::npos);
  contents[1].replace(red_position, red.size(),
                      "scf.select %odd_seed, %low, %high");
  const std::string launch = "  kernel.launch @pixels(%colors, %rgba)";
  const auto launch_position = contents[1].find(launch);
  ASSERT_NE(launch_position, std::string::npos);
  contents[1].insert(
      launch_position,
      "  kernel.launch @colors(%request, %colors) : (buffer, buffer)\n");
  const loom_runtime_package_file_t files[] = {
      {IREE_SV("model/config.loom"),
       iree_make_const_byte_span(contents[0].data(), contents[0].size())},
      {IREE_SV("model/generate.loom"),
       iree_make_const_byte_span(contents[1].data(), contents[1].size())}};
  loom_runtime_package_t* package = nullptr;
  IREE_ASSERT_OK(loom_runtime_package_create(IREE_SV("model/model.json"),
                                             IREE_ARRAYSIZE(files), files,
                                             host_allocator_, &package));
  std::unique_ptr<loom_runtime_package_t,
                  decltype(&loom_runtime_package_release)>
      retained_package(package, loom_runtime_package_release);
  const iree_string_view_t providers[] = {IREE_SV("config.loom"),
                                          IREE_SV("generate.loom")};
  const loom_runtime_sources_t sources = {
      .count = IREE_ARRAYSIZE(providers),
      .values = providers,
      .package = package,
  };
  struct Compilation {
    // Joins the accepted compiler's publication with this outer test thread.
    std::mutex mutex;
    // Notifies completion without blocking a compiler or serving worker.
    std::condition_variable condition;
    // Compiler result, transferred after the callback's final access.
    void* candidate = nullptr;
    // Owned compilation outcome, consumed after publication.
    iree_status_t status = iree_ok_status();
    // Terminal callback has transferred ownership.
    bool complete = false;
    // Request compilation publications observed by the serialized test owner.
    uint64_t wakes = 0;
  } compilation;
  IREE_ASSERT_OK(update.compile(
      update.self, &sources,
      [](void* self, iree_status_t status, void* value,
         const loom_runtime_compilation_report_t*) {
        auto* compilation = static_cast<Compilation*>(self);
        std::lock_guard<std::mutex> lock(compilation->mutex);
        compilation->candidate = value;
        compilation->status = status;
        compilation->complete = true;
        compilation->condition.notify_one();
      },
      &compilation));
  {
    std::unique_lock<std::mutex> lock(compilation.mutex);
    compilation.condition.wait(lock, [&] { return compilation.complete; });
  }
  std::unique_ptr<void, loom_runtime_variant_dispose_fn_t> candidate(
      compilation.candidate, update.dispose);
  IREE_ASSERT_OK(std::exchange(compilation.status, iree_ok_status()));
  retained_package.reset();
  generator.set_observer(
      generator.self, {[](void* self) {
                         auto* publication = static_cast<Compilation*>(self);
                         std::lock_guard<std::mutex> lock(publication->mutex);
                         ++publication->wakes;
                         publication->condition.notify_all();
                       },
                       &compilation});

  auto complete = [&](uint64_t expected_seed, uint32_t expected_parts) {
    loom_service_specialization_result_t result = {
        .rejection = iree_ok_status(),
    };
    while (!result.complete) {
      uint64_t before;
      {
        std::lock_guard<std::mutex> lock(compilation.mutex);
        before = compilation.wakes;
      }
      IREE_ASSERT_OK(generator.advance_batch(
          generator.self, LOOM_SERVICE_SPECIALIZATION_FLAG_NONE, &result));
      IREE_ASSERT_OK(result.rejection);
      if (!result.complete) {
        std::unique_lock<std::mutex> lock(compilation.mutex);
        compilation.condition.wait(lock,
                                   [&] { return compilation.wakes != before; });
      }
    }
    IREE_ASSERT_OK(loom_runtime_residency_acquire_wait(
        loom_serve_image_model_residency(model_)));
    bool finished = false;
    uint32_t parts = 0;
    while (!finished) {
      loom_runtime_execution_frontier_t frontier;
      IREE_ASSERT_OK(generator.submit(generator.self, 0, &frontier, &finished));
      ASSERT_NO_FATAL_FAILURE(Wait(frontier));
      ++parts;
    }
    EXPECT_EQ(parts, expected_parts);
    const auto rgba = generator.complete(generator.self);
    const auto expected = Pixels(3, expected_seed, 15 * 9);
    ASSERT_EQ(rgba.data_length, expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_EQ(rgba.data[i], expected[i]);
    }
  };
  loom_service_image_prepared_t prepared;
  IREE_ASSERT_OK(
      PrepareSingle(IREE_SV(R"({"prompt":"aba","seed":1})"), 15, 9, &prepared));
  IREE_ASSERT_OK(update.select(update.self, candidate.get()));
  ASSERT_NO_FATAL_FAILURE(complete(1, GetParam() ? 2 : 1));

  IREE_ASSERT_OK(
      PrepareSingle(IREE_SV(R"({"prompt":"aba","seed":1})"), 15, 9, &prepared));
  IREE_ASSERT_OK(update.select(update.self, nullptr));
  candidate.reset();
  ASSERT_NO_FATAL_FAILURE(complete(0, GetParam() ? 3 : 1));

  IREE_ASSERT_OK(
      PrepareSingle(IREE_SV(R"({"prompt":"aba","seed":1})"), 15, 9, &prepared));
  ASSERT_NO_FATAL_FAILURE(complete(1, GetParam() ? 2 : 1));
  generator.set_observer(generator.self, {});
}

TEST_P(SourceImageServiceTest, SelectionWaitsForWholeImageAndEncoderRelease) {
  ASSERT_NO_FATAL_FAILURE(CreateStandaloneModel());
  const loom_serve_image_service_options_t options = {
      .name = loom_serve_image_model_name(model_),
      .width = kWidth,
      .height = kHeight,
      .pending_capacity = 8,
      .variant_capacity = 4,
  };
  loom_serve_image_service_t* value = nullptr;
  IREE_ASSERT_OK(loom_serve_image_service_allocate(
      host_, loom_serve_image_model_generator(model_), &options, nullptr,
      host_allocator_, &value));
  std::unique_ptr<loom_serve_image_service_t,
                  decltype(&loom_serve_image_service_free)>
      service(value, loom_serve_image_service_free);
  const auto interface = loom_serve_image_http_interface(value);
  Observe(interface);

  loom_serve::testing::ModelDocument document;
  IREE_ASSERT_OK(document.Load(directory_ + "/model.json"));
  auto sources = document.value().sources;
  sources.prepare = {};
  sources.control = {};
  const auto& configuration = interface.reconfiguration;
  const auto original = configuration.selected(configuration.self);
  loom_runtime_variant_id_t candidate = 0;
  IREE_ASSERT_OK(configuration.stage_native(configuration.self, original,
                                            &sources, &candidate));
  loom_runtime_variant_snapshot_t snapshot;
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return loom_runtime_variant_pool_snapshot(configuration.pool, candidate,
                                              &snapshot) &&
           snapshot.phase != LOOM_RUNTIME_VARIANT_COMPILING;
  }));
  ASSERT_EQ(snapshot.phase, LOOM_RUNTIME_VARIANT_READY)
      << std::string(snapshot.message.data ? snapshot.message.data : "",
                     snapshot.message.size);
  const int client =
      Send("POST", "/v1/images/generations",
           R"({"model":"fixture-image","prompt":"aba","seed":1})");
  loom_serve_http_claim_t* connection = nullptr;
  const loom_serve_http_request_t* request = nullptr;
  IREE_ASSERT_OK(http_.TakeRequest(client, &connection, &request));
  interface.http.accept(interface.http.self, connection, 0);
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return std::string(interface.snapshot(interface.runtime.self).phase) ==
           "generating";
  }));
  struct loom_serve_test_image_selection_t {
    // Borrowed live service, accessed only on this serialized owner.
    const loom_serve_service_t* interface;
    // Terminal selection publication after the entire invocation retires.
    bool complete;
  } selection{&interface, false};
  IREE_ASSERT_OK(configuration.select(
      configuration.self, candidate, original,
      [](void* user_data, iree_status_t status,
         loom_runtime_variant_id_t selected) {
        auto* selection =
            static_cast<loom_serve_test_image_selection_t*>(user_data);
        IREE_EXPECT_OK(status);
        const auto* interface = selection->interface;
        EXPECT_STREQ(interface->snapshot(interface->runtime.self).phase,
                     "idle");
        EXPECT_EQ(interface->telemetry.counters->completed, 1u);
        selection->complete = true;
      },
      &selection));
  EXPECT_FALSE(selection.complete);
  ASSERT_NO_FATAL_FAILURE(
      AdvanceUntil(interface, [&] { return selection.complete; }));
  EXPECT_EQ(configuration.selected(configuration.self), candidate);
  EXPECT_NE(Read(client).find("\"b64_json\":\"" + EncodedPixels(3, 1) + "\""),
            std::string::npos);
  EXPECT_EQ(interface.telemetry.counters->batches, GetParam() ? 2u : 1u);
  interface.runtime.vtable->set_observer(interface.runtime.self, {});
}

TEST_P(SourceImageServiceTest, SourcePixelsAndHttpPngPreserveRequestIdentity) {
  ASSERT_NO_FATAL_FAILURE(CreateStandaloneModel());
  // A parameter-free model needs no device allocation until an invocation is
  // admitted. Compilation and tokenizer preparation leave its timeline idle.
  const auto loaded =
      loom_runtime_residency_frontier(loom_serve_image_model_residency(model_));
  EXPECT_EQ(loaded.values[0], 0u);
  EXPECT_EQ(loaded.values[1], 0u);
  loom_service_image_prepared_t prepared;
  IREE_ASSERT_OK(
      PrepareSingle(IREE_SV(R"({"prompt":"x"})"), kWidth, kHeight, &prepared));
  EXPECT_EQ(prepared.stage, 0u);
  EXPECT_EQ(prepared.tag, 32);
  EXPECT_EQ(prepared.input_bytes, 16u + 32u);
  loom_serve_image_model_discard_batch(model_);
  // Verify source arithmetic independently of the image encoder.
  for (uint64_t seed : {0u, 1u}) {
    const std::string body =
        R"({"prompt":"aba","seed":)" + std::to_string(seed) + "}";
    ImageRequest input;
    IREE_ASSERT_OK(input.Initialize(
        iree_make_string_view(body.data(), body.size()), kWidth, kHeight));
    iree_const_byte_span_t rgba;
    IREE_ASSERT_OK(loom_serve_image_model_generate(model_, &input.value,
                                                   &prepared, &rgba));
    EXPECT_EQ(prepared.stage, 0u);
    EXPECT_EQ(prepared.tag, 32);
    EXPECT_EQ(prepared.input_bytes, 16u + 32u);
    const auto expected = Pixels(3, seed);
    ASSERT_EQ(rgba.data_length, expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_EQ(rgba.data[i], expected[i]);
    }
  }
  Start();
  EXPECT_NE(
      Read(Send("GET", "/v1/models"))
          .find(
              R"("input_modalities":["text"],"output_modalities":["image"],"loom":{"kind":"image","endpoint":"/v1/images/generations","tokenize":true,"variants":)"),
      std::string::npos);
  EXPECT_NE(
      Read(Send("GET", "/v1/status"))
          .find(
              R"("status":{"phase":"idle","queued_requests":0,"active_requests":0,"oldest_queued_age_seconds":0.000000000,"oldest_active_age_seconds":0.000000000,"admission":"open","held_requests":0,"tokenizer_requests":0})"),
      std::string::npos);
  EXPECT_NE(Read(Send("GET", "/readyz")).find(R"({"status":"ready"})"),
            std::string::npos);
  EXPECT_NE(Read(Send("POST", "/tokenize",
                      R"({"model":"fixture-image","content":"aba"})"))
                .find(R"({"tokens":[0,1,0]})"),
            std::string::npos);
  EXPECT_NE(Read(Send("POST", "/detokenize",
                      R"({"model":"fixture-image","tokens":[1,0,1]})"))
                .find(R"({"content":"bab"})"),
            std::string::npos);
  // A rejected request must leave the same listener/model usable.
  EXPECT_EQ(Read(Send("POST", "/v1/images/generations",
                      R"({"model":"fixture-image","prompt":"ab","n":2})"))
                .find("HTTP/1.1 400"),
            0u);
  // This rejection comes from the source VM after ordinary HTTP parsing.
  const std::string too_long =
      Read(Send("POST", "/v1/images/generations",
                "{\"model\":\"fixture-image\",\"prompt\":\"" +
                    std::string(33, 'a') + "\"}"));
  ASSERT_EQ(too_long.find("HTTP/1.1 400"), 0u);
  EXPECT_NE(too_long.find("prompt exceeds fixture text capacity"),
            std::string::npos);
  const auto unknown_lora = Read(Send(
      "POST", "/v1/images/generations",
      R"({"model":"fixture-image","prompt":"ab","loras":[{"id":"missing"}]})"));
  EXPECT_EQ(unknown_lora.find("HTTP/1.1 400"), 0u) << unknown_lora;
  EXPECT_NE(unknown_lora.find("unknown or duplicate fixture LoRA ID"),
            std::string::npos);
  const char* prompts[] = {"ab", "aba", "b", "abba"};
  std::vector<int> clients;
  for (size_t i = 0; i < IREE_ARRAYSIZE(prompts); ++i) {
    clients.push_back(
        Send("POST", "/v1/images/generations",
             std::string("{\"model\":\"fixture-image\",\"prompt\":\"") +
                 prompts[i] + "\",\"seed\":" + std::to_string(i) + "}"));
  }
  for (size_t i = 0; i < clients.size(); ++i) {
    SCOPED_TRACE(i);
    const std::string encoded =
        EncodedPixels(std::string(prompts[i]).size(), i);
    const std::string response = Read(clients[i]);
    EXPECT_EQ(response.find("HTTP/1.1 200"), 0u);
    EXPECT_NE(response.find("\"b64_json\":\"" + encoded + "\""),
              std::string::npos);
  }
  EXPECT_NE(Read(Send("GET", "/healthz")).find("\"status\":\"ready\""),
            std::string::npos);
}

TEST_P(SourceImageServiceTest, ImpossibleWorkingSetLeavesModelUsable) {
  ASSERT_NO_FATAL_FAILURE(CreateStandaloneModel());
  Start();
  const auto large = Read(Send(
      "POST", "/v1/images/generations",
      R"({"model":"fixture-image","prompt":"aba","seed":1,"size":"64x64"})"));
  if (loom_runtime_pool_memory(storage_owner_)) {
    ASSERT_EQ(large.find("HTTP/1.1 503"), 0u) << large;
    EXPECT_NE(large.find("invocation working set"), std::string::npos);
  } else {
    ASSERT_EQ(large.find("HTTP/1.1 200"), 0u) << large;
    EXPECT_NE(large.find(EncodedPixels(3, 1, 64, 64)), std::string::npos);
  }
  const auto small =
      Read(Send("POST", "/v1/images/generations",
                R"({"model":"fixture-image","prompt":"aba","seed":1})"));
  ASSERT_EQ(small.find("HTTP/1.1 200"), 0u) << small;
  EXPECT_NE(small.find(EncodedPixels(3, 1)), std::string::npos);
}

TEST_P(SourceImageServiceTest, RequestGeometryOwnsPixelsAndPreservesDefault) {
  ASSERT_NO_FATAL_FAILURE(CreateStandaloneModel());
  Start();
  const std::array<uint32_t, 2> dimensions[] = {
      {15, 9}, {9, 15}, {16, 11}, {1, 1}, {15, 9}, {kWidth, kHeight}};
  std::vector<int> clients;
  for (size_t i = 0; i < IREE_ARRAYSIZE(dimensions); ++i) {
    const auto [width, height] = dimensions[i];
    const std::string size = i + 1 == IREE_ARRAYSIZE(dimensions)
                                 ? ""
                                 : ",\"size\":\"" + std::to_string(width) +
                                       "x" + std::to_string(height) + "\"";
    clients.push_back(
        Send("POST", "/v1/images/generations",
             "{\"model\":\"fixture-image\",\"prompt\":\"aba\",\"seed\":" +
                 std::to_string(i) + size + "}"));
  }
  uint64_t generated_pixels = 0;
  for (size_t i = 0; i < clients.size(); ++i) {
    const auto [width, height] = dimensions[i];
    const auto response = Read(clients[i]);
    ASSERT_EQ(response.find("HTTP/1.1 200 OK\r\n"), 0u) << response;
    EXPECT_NE(response.find("\"b64_json\":\"" +
                            EncodedPixels(3, i, width, height) + "\""),
              std::string::npos);
    generated_pixels += (uint64_t)width * height;
  }
  const auto rejected =
      Read(Send("POST", "/v1/images/generations",
                R"({"model":"fixture-image","prompt":"aba","size":"65x9"})"));
  EXPECT_EQ(rejected.find("HTTP/1.1 400 Bad Request\r\n"), 0u) << rejected;
  EXPECT_NE(rejected.find("1-64 pixel extents"), std::string::npos);
  const auto restored =
      Read(Send("POST", "/v1/images/generations",
                R"({"model":"fixture-image","prompt":"aba","seed":1})"));
  EXPECT_EQ(restored.find("HTTP/1.1 200 OK\r\n"), 0u) << restored;
  EXPECT_NE(restored.find("\"b64_json\":\"" + EncodedPixels(3, 1) + "\""),
            std::string::npos);
  generated_pixels += kPixels;
  // The model log has a bounded page size. Follow its cursor to the final
  // cumulative snapshot instead of treating the first page as the whole log.
  std::string cursor;
  std::string events;
  std::string latest;
  for (;;) {
    latest =
        Read(Send("GET", "/logz", {},
                  "X-Loom-Model: fixture-image\r\n" +
                      (cursor.empty() ? std::string()
                                      : "X-Loom-Cursor: " + cursor + "\r\n")));
    ASSERT_EQ(latest.find("HTTP/1.1 200 OK\r\n"), 0u) << latest;
    ASSERT_EQ(latest.find(R"("event":"gap")"), std::string::npos) << latest;
    events += latest;
    const std::string marker = R"({"event":"cursor","value":")";
    const size_t position = latest.find(marker);
    ASSERT_NE(position, std::string::npos) << latest;
    const size_t first = position + marker.size();
    const std::string next =
        latest.substr(first, latest.find('"', first) - first);
    if (cursor == next) {
      break;
    }
    cursor = next;
  }
  EXPECT_NE(latest.find(R"("requests":8,"completed":7,"rejected":1)"),
            std::string::npos)
      << latest;
  EXPECT_NE(events.find("\"partial\":false"), std::string::npos) << events;
  const std::string pixel_count = "\"generated_pixels\":";
  const size_t position = events.rfind(pixel_count);
  ASSERT_NE(position, std::string::npos) << events;
  const uint64_t recorded_pixels =
      std::stoull(events.substr(position + pixel_count.size()));
  EXPECT_EQ(recorded_pixels, generated_pixels);
}

TEST_P(SourceImageServiceTest, ResponseReportsCompletedHostWork) {
  ASSERT_NO_FATAL_FAILURE(CreateStandaloneModel());
  Start();
  const std::string encoded = EncodedPixels(3, 1);
  const std::string response =
      Read(Send("POST", "/v1/images/generations",
                R"({"model":"fixture-image","prompt":"aba","seed":1})"));
  ASSERT_EQ(response.find("HTTP/1.1 200 OK\r\n"), 0u) << response;
  EXPECT_NE(response.find("\"b64_json\":\"" + encoded + "\""),
            std::string::npos);

  iree_host_size_t png_bytes = 0;
  IREE_ASSERT_OK(loom_serve_image_rgba8_png_size(kWidth, kHeight, &png_bytes));
  EXPECT_EQ(Number(response, "batch_size", "timings"), 1u);
  EXPECT_GT(Number(response, "submission_n", "timings"), 0u);
  EXPECT_EQ(Number(response, "pixels", "timings"), kPixels);
  EXPECT_EQ(Number(response, "png_bytes", "timings"), png_bytes);
  EXPECT_EQ(Number(response, "base64_bytes", "timings"), encoded.size());

  const char* const phases[] = {
      "queue_ms",      "prepare_ms",       "specialization_ms",
      "admission_ms",  "submission_ms",    "completion_wait_ms",
      "png_encode_ms", "base64_encode_ms", "image_ready_ms",
      "service_ms",
  };
  for (const char* phase : phases) {
    EXPECT_GE(Decimal(response, phase, "timings"), 0.0) << phase;
  }
  const double image_ready_ms = Decimal(response, "image_ready_ms", "timings");
  const double service_ms = Decimal(response, "service_ms", "timings");
  EXPECT_GE(service_ms + 0.001, image_ready_ms);
  EXPECT_GE(service_ms + 0.001,
            Decimal(response, "base64_encode_ms", "timings"));
  EXPECT_EQ(response.find("\"execution_ms\""), std::string::npos);
  EXPECT_EQ(response.find("\"json_ms\""), std::string::npos);
}

TEST_P(SourceImageServiceTest, ClosedTransportTerminatesModelPolling) {
  StartManaged();
  loom_serve_http_server_request_stop(server_);
  IREE_ASSERT_OK(http_.Join());
  ::testing::TestPartResultArray failures;
  {
    ::testing::ScopedFakeTestPartResultReporter reporter(
        ::testing::ScopedFakeTestPartResultReporter::
            INTERCEPT_ONLY_CURRENT_THREAD,
        &failures);
    EXPECT_TRUE(WaitModelState("absent", "ready").empty());
  }
  ASSERT_EQ(failures.size(), 1);
  EXPECT_TRUE(failures.GetTestPartResult(0).fatally_failed());
  EXPECT_TRUE(http_.failed());
}

TEST_P(SourceImageServiceTest, ShapeCompilationFailureLeavesModelReusable) {
  ASSERT_NO_FATAL_FAILURE(CreateStandaloneModel());
  Start();
  const auto inventory = Read(Send("GET", "/v1/models/variants", {},
                                   "X-Loom-Model: fixture-image\r\n"));
  const uint64_t original = Number(inventory, "selected");
  std::ifstream input(directory_ + "/generate.loom");
  ASSERT_TRUE(input.good());
  std::string source((std::istreambuf_iterator<char>(input)), {});
  const std::string range = "range(%value, 1, 4096)";
  const auto offset = source.find(range);
  ASSERT_NE(offset, std::string::npos);
  source.replace(offset, range.size(), "range(%value, 1, 100)");
  loom_serve::testing::SourcePackage package;
  package.Add("model/generate.loom", source);
  IREE_ASSERT_OK(
      package.AddFile("model/config.loom", directory_ + "/config.loom"));
  int client = -1;
  IREE_ASSERT_OK(http_.Send(
      package.Request(
          "/v1/models/variants",
          "{\"model\":\"fixture-image\",\"base\":" + std::to_string(original) +
              ",\"sources\":[\"config.loom\",\"generate.loom\"],\"wait\":"
              "true}"),
      &client));
  const auto staged = Read(client);
  ASSERT_EQ(staged.find("HTTP/1.1 200"), 0u) << staged;
  ASSERT_EQ(SelectVariant(Number(staged, "id", "variant"), original)
                .find("HTTP/1.1 200"),
            0u);
  const auto rejected =
      Read(Send("POST", "/v1/images/generations",
                R"({"model":"fixture-image","prompt":"aba","size":"15x9"})"));
  EXPECT_EQ(rejected.find("HTTP/1.1 422"), 0u) << rejected;
  const auto valid = Read(Send(
      "POST", "/v1/images/generations",
      R"({"model":"fixture-image","prompt":"aba","seed":1,"size":"9x9"})"));
  EXPECT_EQ(valid.find("HTTP/1.1 200"), 0u) << valid;
  EXPECT_NE(valid.find("\"b64_json\":\"" + EncodedPixels(3, 1, 9, 9) + "\""),
            std::string::npos);
}

TEST_P(SourceImageServiceTest, IndependentLogReadersCannotBlockColdImageWork) {
  ASSERT_NO_FATAL_FAILURE(CreateStandaloneModel());
  loom_runtime::testing::StalledStderr stalled;
  ASSERT_NO_FATAL_FAILURE(stalled.Begin());
  Start();
  auto poll = [&](const std::string& cursor) {
    return Read(
        Send("GET", "/logz", "",
             "X-Loom-Model: fixture-image\r\n" +
                 (cursor.empty() ? std::string()
                                 : "X-Loom-Cursor: " + cursor + "\r\n")));
  };
  auto cursor_of = [](const std::string& response) {
    const std::string marker = R"({"event":"cursor","value":")";
    const size_t start = response.find(marker);
    EXPECT_NE(start, std::string::npos) << response;
    if (start == std::string::npos) {
      return std::string();
    }
    const size_t first = start + marker.size();
    return response.substr(first, response.find('"', first) - first);
  };
  const std::string initial = poll("");
  ASSERT_NE(initial.find(R"("event":"stream_begin","sequence":0)"),
            std::string::npos);
  const std::string slow = cursor_of(initial);
  std::string fast = slow;
  std::string latest;
  std::string events;
  auto drain = [&] {
    for (;;) {
      latest = poll(fast);
      ASSERT_FALSE(HasFatalFailure());
      EXPECT_EQ(latest.find(R"("event":"gap")"), std::string::npos);
      events += latest;
      const std::string next = cursor_of(latest);
      if (next == fast) {
        break;
      }
      fast = next;
    }
  };
  for (size_t wave = 0; wave < 10; ++wave) {
    std::vector<int> clients;
    for (size_t i = 0; i < 4; ++i) {
      const std::string prompt = i & 1 ? "aba" : "ab";
      clients.push_back(Send("POST", "/v1/images/generations",
                             "{\"model\":\"fixture-image\",\"prompt\":\"" +
                                 prompt + "\",\"seed\":" + std::to_string(i) +
                                 "}"));
    }
    for (size_t i = 0; i < clients.size(); ++i) {
      const std::string response = Read(clients[i]);
      EXPECT_EQ(response.find("HTTP/1.1 200"), 0u);
      EXPECT_NE(response.find("\"b64_json\":\"" +
                              EncodedPixels(i & 1 ? 3 : 2, i) + "\""),
                std::string::npos);
    }
    drain();
  }
  EXPECT_EQ(Read(Send("POST", "/v1/images/generations",
                      R"({"model":"fixture-image","prompt":"aba","n":2})"))
                .find("HTTP/1.1 400"),
            0u);
  EXPECT_EQ(Read(Send("POST", "/v1/images/generations",
                      "{\"model\":\"fixture-image\",\"prompt\":\"" +
                          std::string(33, 'a') + "\"}"))
                .find("HTTP/1.1 400"),
            0u);
  drain();
  // Arrival timing controls cohort size; image and request totals do not depend
  // on it. Deterministic owner-driven tests check exact command-part counts.
  const std::string totals =
      R"("requests":42,"completed":40,"rejected":2,"cancelled":0,"failed":0,"input_tokens":0,"output_tokens":0)";
  EXPECT_NE(latest.find(totals), std::string::npos);
  EXPECT_NE(events.find(R"("generated_images":40,"generated_pixels":1400)"),
            std::string::npos);
  EXPECT_NE(events.find(R"("event":"image_request_stats")"), std::string::npos);
  EXPECT_NE(events.find(R"("event":"image_prepared")"), std::string::npos);
  EXPECT_NE(events.find(R"("tag":32,"input_bytes":)"), std::string::npos);
  EXPECT_NE(events.find(R"("event":"image_generated")"), std::string::npos);
  EXPECT_NE(events.find(R"("event":"parameter_activity")"), std::string::npos);
  EXPECT_NE(
      events.find(
          R"("activations":0,"deactivations":0,"read_bytes":0,"prepared_bytes":0,"groups":0)"),
      std::string::npos);
  for (const std::string event : {"image_prepared", "image_generated"}) {
    const std::string key = "\"event\":\"" + event + "\"";
    size_t count = 0;
    for (size_t offset = events.find(key); offset != std::string::npos;
         offset = events.find(key, offset + key.size())) {
      ++count;
    }
    EXPECT_EQ(count, 40u) << event;
  }
  EXPECT_EQ(events.find("aba"), std::string::npos);
  const std::string resumed = poll(slow);
  EXPECT_NE(resumed.find(R"({"event":"gap","from":1,)"), std::string::npos);
  EXPECT_NE(resumed.find(totals), std::string::npos);
  EXPECT_NE(poll("").find(R"("partial":true)"), std::string::npos);
  EXPECT_EQ(cursor_of(poll(fast)), fast);
  loom_serve_http_server_request_stop(server_);
  IREE_EXPECT_OK(http_.Join());
}

TEST_P(SourceImageServiceTest, DynamicImageAdmissionRetirementAndReuse) {
  StartManaged();
  EXPECT_NE(Read(Send("GET", "/v1/models")).find(R"("data":[])"),
            std::string::npos);
  loom_runtime::testing::StalledStderr stalled;
  ASSERT_NO_FATAL_FAILURE(stalled.Begin());
  EXPECT_EQ(Read(Send("POST", "/v1/models/register",
                      Declaration("pixels", directory_, "drained")))
                .find("HTTP/1.1 202"),
            0u);
  const auto initial = ModelStatus("pixels");
  EXPECT_NE(initial.find(R"("registration":"registered")"), std::string::npos);
  EXPECT_NE(initial.find(R"("admission":"drained")"), std::string::npos);
  const auto initial_log =
      Read(Send("GET", "/logz", "", "X-Loom-Model: pixels\r\n"));
  EXPECT_NE(initial_log.find(R"("event":"stream_begin","sequence":0)"),
            std::string::npos);
  const int held = Send("POST", "/v1/images/generations",
                        R"({"model":"pixels","prompt":"aba","seed":1})");
  const int tokens =
      Send("POST", "/tokenize", R"({"model":"pixels","content":"aba"})");
  WaitModelState("pixels", R"("held_requests":2)");
  EXPECT_EQ(Read(Send("POST", "/v1/models/undrain", R"({"model":"pixels"})"))
                .find("HTTP/1.1 200"),
            0u);
  const auto response = Read(held);
  const auto tokenizer_response = Read(tokens);
  ASSERT_EQ(response.find("HTTP/1.1 200"), 0u) << response;
  EXPECT_NE(response.find("\"b64_json\":\"" + EncodedPixels(3, 1) + "\""),
            std::string::npos);
  EXPECT_NE(tokenizer_response.find(R"({"tokens":[0,1,0]})"),
            std::string::npos);
  const auto ready = ModelStatus("pixels");
  EXPECT_NE(ready.find(R"("registration":"ready")"), std::string::npos);
  // The process-owned device cache may already contain this exact source
  // generation. Both native entries must be accounted as one complete cold
  // compilation or one complete-stage reuse, never a partial mixture.
  const bool compiled =
      ready.find(
          R"("commands":1,"kernels":2,"reused_kernels":0,"entries":2)") !=
      std::string::npos;
  const bool reused =
      ready.find(
          R"("commands":1,"kernels":0,"reused_kernels":2,"entries":2)") !=
      std::string::npos;
  EXPECT_NE(compiled, reused) << ready;
  const auto log = Read(Send("GET", "/logz", "", "X-Loom-Model: pixels\r\n"));
  EXPECT_NE(log.find(R"("event":"stream_begin","sequence":0)"),
            std::string::npos);
  EXPECT_NE(log.find(R"("event":"image_generated")"), std::string::npos);

  // The accepted registration belongs to the registry, not its admin peer.
  const int detached =
      Send("POST", "/v1/models/register", Declaration("peer", directory_));
  iree_status_t detached_status = http_.AwaitResponse(detached);
  EXPECT_EQ(close(detached), 0);
  IREE_ASSERT_OK(detached_status);
  const int peer = Send("POST", "/v1/images/generations",
                        R"({"model":"peer","prompt":"ab","seed":0})");
  EXPECT_EQ(Read(Send("POST", "/v1/models/drain", R"({"model":"pixels"})"))
                .find("HTTP/1.1 200"),
            0u);
  const int removed = Send("POST", "/v1/images/generations",
                           R"({"model":"pixels","prompt":"a"})");
  WaitModelState("pixels", R"("held_requests":1)");
  EXPECT_EQ(Read(Send("POST", "/v1/models/unregister",
                      R"({"model":"pixels","mode":"drain"})"))
                .find("HTTP/1.1 202"),
            0u);
  EXPECT_EQ(Read(removed).find("HTTP/1.1 410"), 0u);
  WaitModelAbsent("pixels");
  EXPECT_NE(Read(peer).find("\"b64_json\":\"" + EncodedPixels(2, 0) + "\""),
            std::string::npos);

  // Reusing the route neither reuses its counters nor invalidates its peer.
  EXPECT_EQ(Read(Send("POST", "/v1/models/register",
                      Declaration("pixels", directory_)))
                .find("HTTP/1.1 202"),
            0u);
  EXPECT_NE(Read(Send("POST", "/v1/images/generations",
                      R"({"model":"pixels","prompt":"ab","seed":1})"))
                .find("\"b64_json\":\"" + EncodedPixels(2, 1) + "\""),
            std::string::npos);
  const auto metrics = Read(Send("GET", "/metrics"));
  EXPECT_NE(metrics.find("loom_serve_server_completed_total 3\n"),
            std::string::npos);
  EXPECT_NE(metrics.find("loom_serve_model_completed_total{model=\"pixels\","
                         "kind=\"image\",incarnation=\"3\"} 1\n"),
            std::string::npos);
  EXPECT_EQ(Read(Send("POST", "/v1/models/unregister",
                      R"({"model":"pixels","mode":"abort"})"))
                .find("HTTP/1.1 202"),
            0u);
  WaitModelAbsent("pixels");
}

TEST_P(SourceImageServiceTest, UploadedImageRegistrationProducesExactPixels) {
  StartManaged();
  {
    loom_serve::testing::SourcePackage package;
    for (const auto* file : {"prepare.loom", "control.loom", "config.loom",
                             "generate.loom", "tokenizer.json"}) {
      IREE_ASSERT_OK(package.AddFile(std::string("model/") + file,
                                     directory_ + "/" + file));
    }
    const std::string declaration =
        R"({"name":"pixels","admission":"drained","definition":{)"
        R"("kind":"image","prepare":"prepare.loom","control":"control.loom",)"
        R"("sources":["config.loom","generate.loom"],"checkpoint":".",)"
        R"("width":7,"height":5,"text_tokens":32,"command_quantum":)" +
        std::to_string(GetParam()) + "}}";
    int client = -1;
    IREE_ASSERT_OK(http_.Send(
        package.Request("/v1/models/register", declaration), &client));
    const auto registered = Read(client);
    ASSERT_EQ(registered.find("HTTP/1.1 202"), 0u) << registered;
    EXPECT_NE(registered.find(R"("registration":"registered")"),
              std::string::npos);
  }
  ASSERT_EQ(Read(Send("POST", "/v1/models/undrain", R"({"model":"pixels"})"))
                .find("HTTP/1.1 200"),
            0u);
  const auto response =
      Read(Send("POST", "/v1/images/generations",
                R"({"model":"pixels","prompt":"aba","seed":1})"));
  EXPECT_NE(response.find("\"b64_json\":\"" + EncodedPixels(3, 1) + "\""),
            std::string::npos)
      << response;
  // Registration retirement also joins accepted, detached compilation, not
  // just the last image's device timeline. Uploaded providers outlive this
  // request and are released before the model's parameter roots.
  const uint64_t base = Number(
      Read(Send("GET", "/v1/models/variants", {}, "X-Loom-Model: pixels\r\n")),
      "selected");
  {
    loom_serve::testing::SourcePackage package;
    for (const char* file : {"config.loom", "generate.loom"}) {
      IREE_ASSERT_OK(package.AddFile(std::string("model/") + file,
                                     directory_ + "/" + file));
    }
    int client = -1;
    IREE_ASSERT_OK(http_.Send(
        package.Request(
            "/v1/models/variants",
            "{\"model\":\"pixels\",\"base\":" + std::to_string(base) +
                ",\"sources\":[\"config.loom\",\"generate.loom\"],\"wait\":"
                "false}"),
        &client));
    const auto accepted = Read(client);
    ASSERT_EQ(accepted.find("HTTP/1.1 202"), 0u) << accepted;
  }
  ASSERT_EQ(Read(Send("POST", "/v1/models/unregister", R"({"model":"pixels"})"))
                .find("HTTP/1.1 202"),
            0u);
  WaitModelAbsent("pixels");
}

TEST_P(SourceImageServiceTest, TokenizerFailureRetiresCompiledModel) {
  const auto assets =
      iree::testing::MakeTempFilePath("missing_image_tokenizer");
  ASSERT_TRUE(std::filesystem::create_directory(assets));
  loom_serve::testing::ModelDocument document;
  IREE_ASSERT_OK(document.Load(directory_ + "/model.json"));
  const loom_serve_image_model_options_t options = {
      .sources = document.value().sources,
      .checkpoint_directory = iree_make_cstring_view(assets.c_str()),
      .height = kHeight,
      .width = kWidth,
      .text_tokens = 32,
      .command_quantum = GetParam(),
  };
  const auto before = loom_runtime_pool_statistics(storage_owner_);
  loom_serve_image_model_t* failed = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      loom_serve_image_model_allocate(device_, storage_owner_, &options,
                                      host_allocator_, &failed));
  EXPECT_EQ(failed, nullptr);
  const auto after = loom_runtime_pool_statistics(storage_owner_);
  EXPECT_EQ(after.retained.reserved_bytes, before.retained.reserved_bytes);
  EXPECT_EQ(after.retained.committed_bytes, before.retained.committed_bytes);

  ASSERT_NO_FATAL_FAILURE(CreateStandaloneModel());
  Start();
  const auto response =
      Read(Send("POST", "/v1/images/generations",
                R"({"model":"fixture-image","prompt":"aba","seed":1})"));
  EXPECT_NE(response.find("\"b64_json\":\"" + EncodedPixels(3, 1) + "\""),
            std::string::npos)
      << response;
}

TEST_P(SourceImageServiceTest, FailedImageSourceLeavesPeerUsable) {
  const auto package = iree::testing::MakeTempFilePath("failed_image_source");
  ASSERT_TRUE(std::filesystem::create_directory(package));
  for (const char* file :
       {"config.loom", "control.loom", "prepare.loom", "model.json"}) {
    ASSERT_TRUE(std::filesystem::copy_file(directory_ + "/" + file,
                                           package + "/" + file));
  }
  {
    std::ofstream source(package + "/generate.loom");
    source << "this is not a source program\n";
    ASSERT_TRUE(source.good());
  }
  StartManaged();
  loom_runtime::testing::StalledStderr stalled;
  ASSERT_NO_FATAL_FAILURE(stalled.Begin());
  EXPECT_EQ(
      Read(Send("POST", "/v1/models/register", Declaration("peer", directory_)))
          .find("HTTP/1.1 202"),
      0u);
  EXPECT_EQ(Read(Send("POST", "/v1/models/register",
                      Declaration("broken", package, "drained")))
                .find("HTTP/1.1 202"),
            0u);
  const int held = Send("POST", "/v1/images/generations",
                        R"({"model":"broken","prompt":"a"})");
  WaitModelState("broken", R"("held_requests":1)");
  EXPECT_EQ(Read(Send("POST", "/v1/models/undrain", R"({"model":"broken"})"))
                .find("HTTP/1.1 200"),
            0u);
  EXPECT_EQ(Read(held).find("HTTP/1.1 503"), 0u);
  const auto failed = WaitModelState("broken", R"("registration":"failed")");
  EXPECT_NE(failed.find("generate.loom"), std::string::npos);
  EXPECT_NE(failed.find(R"("diagnostics":[{)"), std::string::npos);
  EXPECT_NE(Read(Send("POST", "/v1/images/generations",
                      R"({"model":"peer","prompt":"aba","seed":1})"))
                .find("\"b64_json\":\"" + EncodedPixels(3, 1) + "\""),
            std::string::npos);
  EXPECT_EQ(Read(Send("POST", "/v1/models/unregister", R"({"model":"broken"})"))
                .find("HTTP/1.1 202"),
            0u);
  WaitModelAbsent("broken");
}

TEST_P(SourceImageServiceTest, CancelledDeviceImageSkipsEncoding) {
  CheckAbandonedImage(0);
}

TEST_P(SourceImageServiceTest, CompatibleCohortPreservesHttpOutputs) {
  CheckHttpCohort(nullptr);
}

TEST_P(SourceImageServiceTest, CohortPeerResetPreservesSurvivingHttpOutput) {
  CheckHttpCohort("generating");
}

TEST_P(SourceImageServiceTest,
       CohortPeerResetDuringPreparationPreservesNextOutput) {
  CheckHttpCohort("preparing");
}

TEST_P(SourceImageServiceTest,
       CohortPeerResetDuringEncodingPreservesNextOutput) {
  CheckHttpCohort("encoding");
}

TEST_P(SourceImageServiceTest, StoppingDeviceImageSkipsEncoding) {
  CheckAbandonedImage(LOOM_RUNTIME_SERVICE_FLAG_STOPPING);
}

TEST_P(SourceImageServiceTest, FailedPartReadinessPreservesActualRetirement) {
  ASSERT_NO_FATAL_FAILURE(CreateStandaloneModel());
  loom_service_image_prepared_t prepared;
  IREE_ASSERT_OK(PrepareSingle(IREE_SV(R"({"prompt":"aba","seed":1})"), kWidth,
                               kHeight, &prepared));
  const auto generator = loom_serve_image_model_generator(model_);
  loom_service_specialization_result_t result;
  IREE_ASSERT_OK(generator.advance_batch(
      generator.self, LOOM_SERVICE_SPECIALIZATION_FLAG_NONE, &result));
  IREE_ASSERT_OK(result.rejection);
  ASSERT_TRUE(result.complete);
  loom_runtime_residency_admission_t admission;
  IREE_ASSERT_OK(generator.try_admit(generator.self, &admission));
  ASSERT_EQ(admission, LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED);
  loom_runtime_execution_frontier_t frontier;
  bool complete = false;
  IREE_ASSERT_OK(generator.submit(generator.self, 0, &frontier, &complete));
  EXPECT_EQ(complete, GetParam() == 0);
  // Failure readiness does not authorize releasing the workspace or upload
  // payload while the native queue still owns its accepted first part.
  iree_hal_semaphore_fail(
      frontier.semaphores[0],
      iree_make_status(IREE_STATUS_ABORTED, "failed image part"));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED,
                        loom_serve_image_model_free(model_));
  model_ = nullptr;
}

INSTANTIATE_TEST_SUITE_P(CommandQuanta, SourceImageServiceTest,
                         ::testing::Values(0u, 1u));

class ImageSpecializationTest : public SourceImageServiceTest {
 protected:
  void TearDown() override {
    ReleaseCompiler();
    if (prepared_) {
      IREE_EXPECT_OK(Resolve(LOOM_SERVICE_SPECIALIZATION_FLAG_CANCEL));
      loom_serve_image_model_discard_batch(model_);
    }
    SourceImageServiceTest::TearDown();
  }

  static iree_status_t Allocate(void* self, iree_allocator_command_t command,
                                const void* parameters, void** pointer) {
    auto* test = static_cast<ImageSpecializationTest*>(self);
    if (command != IREE_ALLOCATOR_COMMAND_FREE &&
        std::this_thread::get_id() != test->owner_) {
      ++test->compiler_allocations_;
      std::unique_lock<std::mutex> lock(test->mutex_);
      if (test->holding_) {
        test->entered_ = true;
        test->condition_.notify_all();
        test->condition_.wait(lock, [&] { return !test->holding_; });
      }
    }
    const auto allocator = iree_allocator_system();
    return allocator.ctl(allocator.self, command, parameters, pointer);
  }

  static void Wake(void* self) {
    auto* test = static_cast<ImageSpecializationTest*>(self);
    std::lock_guard<std::mutex> lock(test->mutex_);
    ++test->wakes_;
    test->condition_.notify_all();
  }

  iree_status_t Resolve(loom_service_specialization_flags_t flags) {
    loom_service_specialization_result_t result = {
        .rejection = iree_ok_status(),
    };
    while (!result.complete && iree_status_is_ok(result.rejection)) {
      const auto before = wakes_.load();
      IREE_RETURN_IF_ERROR(
          loom_serve_image_model_advance_batch(model_, flags, &result));
      if (!result.complete && iree_status_is_ok(result.rejection)) {
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait(lock, [&] { return wakes_.load() != before; });
      }
    }
    return result.rejection;
  }

  void Run(uint32_t width, uint32_t height, bool reuse) {
    const auto before = compiler_allocations_.load();
    loom_service_image_prepared_t prepared;
    iree_const_byte_span_t rgba;
    ImageRequest input;
    IREE_ASSERT_OK(input.Initialize(IREE_SV(R"({"prompt":"aba","seed":1})"),
                                    width, height));
    IREE_ASSERT_OK(loom_serve_image_model_generate(model_, &input.value,
                                                   &prepared, &rgba));
    EXPECT_EQ(compiler_allocations_.load() == before, reuse);
    const auto expected = Pixels(3, 1, (size_t)width * height);
    ASSERT_EQ(rgba.data_length, expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_EQ(rgba.data[i], expected[i]);
    }
  }

  void RunCohort(float first_strength, bool cancel, bool reuse) {
    const auto before = compiler_allocations_.load();
    const std::string first_body =
        R"({"prompt":"ab","loras":[{"id":"red","scale":)" +
        std::to_string(first_strength - 1.0f) +
        R"(},{"id":"green","scale":-0.5}]})";
    std::array<ImageRequest, 2> inputs;
    IREE_ASSERT_OK(inputs[0].Initialize(
        iree_make_string_view(first_body.data(), first_body.size()), kWidth,
        kHeight));
    IREE_ASSERT_OK(inputs[1].Initialize(
        IREE_SV(
            R"({"prompt":"aba","seed":1,"loras":[{"id":"green","scale":-0.25},{"id":"red","scale":-1.5}]})"),
        kWidth, kHeight));
    struct Prepared {
      ~Prepared() {
        for (const auto& request : requests) {
          iree_vm_buffer_release(request.bytes);
        }
      }
      // Independent CPU payloads retained until the batch captures its copy.
      std::array<loom_service_prepared_request_t, 2> requests = {};
    } prepared;
    uint32_t out_width = 0;
    uint32_t out_height = 0;
    iree_status_t rejection = iree_ok_status();
    IREE_ASSERT_OK(loom_serve_image_model_prepare_request(
        model_, &inputs[0].value, &prepared.requests[0], &out_width,
        &out_height, &rejection));
    IREE_ASSERT_OK(rejection);
    // Rejection of another request cannot release or replace a prepared peer.
    for (
        const char* body : {
            R"({"prompt":"ab","size":"65x5"})",
            R"({"prompt":"ab","loras":[{"id":"missing"}]})",
            R"({"prompt":"ab","loras":[{"id":"red","scale":0},{"id":"\u0072ed"}]})",
        }) {
      SCOPED_TRACE(body);
      ImageRequest input;
      IREE_ASSERT_OK(
          input.Initialize(iree_make_cstring_view(body), kWidth, kHeight));
      loom_service_prepared_request_t rejected = {};
      IREE_ASSERT_OK(loom_serve_image_model_prepare_request(
          model_, &input.value, &rejected, &out_width, &out_height,
          &rejection));
      IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, rejection);
      EXPECT_EQ(rejected.bytes, nullptr);
      iree_vm_buffer_release(rejected.bytes);
    }
    IREE_ASSERT_OK(loom_serve_image_model_prepare_request(
        model_, &inputs[1].value, &prepared.requests[1], &out_width,
        &out_height, &rejection));
    IREE_ASSERT_OK(rejection);
    EXPECT_EQ(prepared.requests[0].units, 1u);
    EXPECT_EQ(prepared.requests[0].tag, prepared.requests[1].tag);
    const iree_host_size_t lengths[] = {kPixels * 4, kPixels * 4};
    loom_service_image_prepared_t batch;
    IREE_ASSERT_OK(loom_serve_image_model_prepare_batch(
        model_, prepared.requests.size(), prepared.requests.data(),
        /*inputs=*/nullptr, lengths, &batch, /*out_media_decode_ns=*/nullptr,
        /*out_item_rejections=*/nullptr, &rejection));
    IREE_ASSERT_OK(rejection);
    prepared_ = true;
    EXPECT_EQ(batch.input_bytes, 2u * (16u + 32u));
    loom_serve_image_model_set_observer(model_, {Wake, this});
    IREE_ASSERT_OK(Resolve(LOOM_SERVICE_SPECIALIZATION_FLAG_NONE));
    EXPECT_EQ(compiler_allocations_.load() == before, reuse);
    const auto generator = loom_serve_image_model_generator(model_);
    IREE_ASSERT_OK(loom_runtime_residency_acquire_wait(
        loom_serve_image_model_residency(model_)));
    // From admission onward, teardown joins the model's accepted ownership.
    prepared_ = false;
    uint32_t parts = 0;
    bool complete = false;
    while (!complete) {
      loom_runtime_execution_frontier_t frontier;
      IREE_ASSERT_OK(generator.submit(
          generator.self,
          cancel && parts ? LOOM_SERVE_IMAGE_SUBMIT_FLAG_CANCEL : 0, &frontier,
          &complete));
      ASSERT_NO_FATAL_FAILURE(Wait(frontier));
      ++parts;
    }
    EXPECT_EQ(parts, GetParam() ? 2u : 1u);
    const auto rgba = generator.complete(generator.self);
    prepared_ = false;
    loom_serve_image_model_set_observer(model_, {});
    if (cancel && GetParam()) {
      return;
    }
    ASSERT_EQ(rgba.data_length, 2 * kPixels * 4);
    for (size_t item = 0; item < 2; ++item) {
      const auto expected =
          Pixels(item ? 3 : 2, item, kPixels, item ? -0.5f : first_strength,
                 item ? 0.75f : 0.5f);
      for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(rgba.data[item * lengths[item] + i], expected[i]);
      }
    }
  }

  void ReleaseCompiler() {
    std::lock_guard<std::mutex> lock(mutex_);
    holding_ = false;
    condition_.notify_all();
  }

  // This outer thread performs preparation and drives the real native model.
  const std::thread::id owner_ = std::this_thread::get_id();
  // Model allocations on actual compiler workers distinguish misses from hits.
  std::atomic<size_t> compiler_allocations_ = 0;
  // Published compiler completions observed by the outer test owner.
  std::atomic<uint64_t> wakes_ = 0;
  // Protects the explicit dependency used to test accepted-compile retirement.
  std::mutex mutex_;
  // Signals worker entry, dependency release, and terminal publication.
  std::condition_variable condition_;
  // An accepted worker is held only for the cancellation experiment.
  bool holding_ = false;
  // A real compiler allocation has reached the held boundary.
  bool entered_ = false;
  // Teardown must collect and release an outstanding prepared request.
  bool prepared_ = false;
};

TEST_P(ImageSpecializationTest, ExactReuseAndLruEvictionPreserveOutput) {
  ASSERT_NO_FATAL_FAILURE(
      CreateStandaloneModel({2, 16 * 1024 * 1024}, {this, Allocate}));
  ASSERT_NO_FATAL_FAILURE(Run(15, 9, false));
  // This source specializes pixel count, so rotation reuses the same code.
  ASSERT_NO_FATAL_FAILURE(Run(9, 15, true));
  ASSERT_NO_FATAL_FAILURE(Run(16, 11, false));
  ASSERT_NO_FATAL_FAILURE(Run(15, 9, true));
  ASSERT_NO_FATAL_FAILURE(Run(1, 1, false));
  ASSERT_NO_FATAL_FAILURE(Run(16, 11, false));
  ASSERT_NO_FATAL_FAILURE(Run(kWidth, kHeight, true));
}

TEST_P(ImageSpecializationTest, CohortPrivateValuesSurvivePartsAndReuse) {
  ASSERT_NO_FATAL_FAILURE(
      CreateStandaloneModel({2, 16 * 1024 * 1024}, {this, Allocate}));
  ASSERT_NO_FATAL_FAILURE(RunCohort(0.25f, false, false));
  ASSERT_NO_FATAL_FAILURE(RunCohort(0.75f, false, true));
  ASSERT_NO_FATAL_FAILURE(RunCohort(0.0f, true, true));
  ASSERT_NO_FATAL_FAILURE(RunCohort(-0.25f, false, true));
}

TEST_P(ImageSpecializationTest, PeerAdmissionRetainsWholeInvocationWorkingSet) {
  constexpr uint32_t kExtent = 48;
  const auto prepare = [this] {
    loom_service_image_prepared_t prepared;
    IREE_ASSERT_OK(PrepareSingle(IREE_SV(R"({"prompt":"aba","seed":1})"),
                                 kExtent, kExtent, &prepared));
    prepared_ = true;
    loom_serve_image_model_set_observer(model_, {Wake, this});
    IREE_ASSERT_OK(Resolve(LOOM_SERVICE_SPECIALIZATION_FLAG_NONE));
    loom_serve_image_model_set_observer(model_, {});
  };
  ASSERT_NO_FATAL_FAILURE(CreateStandaloneModel());
  ASSERT_NO_FATAL_FAILURE(prepare());
  IREE_ASSERT_OK(loom_runtime_residency_acquire_wait(
      loom_serve_image_model_residency(model_)));
  prepared_ = false;
  const auto destroy = [](loom_serve_image_model_t* model) {
    IREE_EXPECT_OK(loom_serve_image_model_free(model));
  };
  std::unique_ptr<loom_serve_image_model_t, decltype(destroy)> first(
      std::exchange(model_, nullptr), destroy);
  ASSERT_NO_FATAL_FAILURE(CreateStandaloneModel());
  ASSERT_NO_FATAL_FAILURE(prepare());
  const auto peer = loom_serve_image_model_generator(model_);
  const auto expect_peer_capacity = [&] {
    loom_runtime_residency_admission_t admission;
    IREE_ASSERT_OK(peer.try_admit(peer.self, &admission));
    // Each 9,216-byte output fits individually. Two outputs exceed the
    // bounded domain's 16 KiB even before payload and workspace.
    EXPECT_EQ(admission, loom_runtime_pool_memory(storage_owner_)
                             ? LOOM_RUNTIME_RESIDENCY_ADMISSION_DEFERRED
                             : LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED);
    if (admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
      loom_runtime_residency_release(loom_serve_image_model_residency(model_));
    }
  };
  ASSERT_NO_FATAL_FAILURE(expect_peer_capacity());
  const auto finish = [&](loom_serve_image_model_t* model, bool check_peer) {
    const auto generator = loom_serve_image_model_generator(model);
    bool complete = false;
    while (!complete) {
      loom_runtime_execution_frontier_t frontier;
      IREE_ASSERT_OK(generator.submit(generator.self, 0, &frontier, &complete));
      ASSERT_NO_FATAL_FAILURE(Wait(frontier));
      if (check_peer) {
        // Intermediate command parts and final device readiness both retain
        // the accepted invocation until its owner collects the output.
        ASSERT_NO_FATAL_FAILURE(expect_peer_capacity());
      }
    }
    const auto output = generator.complete(generator.self);
    const auto expected = Pixels(3, 1, kExtent * kExtent);
    ASSERT_EQ(output.data_length, expected.size());
    EXPECT_EQ(
        std::vector<uint8_t>(output.data, output.data + output.data_length),
        expected);
  };
  ASSERT_NO_FATAL_FAILURE(finish(first.get(), true));

  // The identical prepared peer now fits, without another JIT or preparation.
  loom_runtime_residency_admission_t admission;
  IREE_ASSERT_OK(peer.try_admit(peer.self, &admission));
  ASSERT_EQ(admission, LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED);
  prepared_ = false;
  ASSERT_NO_FATAL_FAILURE(finish(model_, false));
}

TEST_P(ImageSpecializationTest, DisabledReuseStillAllowsLargerRequests) {
  ASSERT_NO_FATAL_FAILURE(CreateStandaloneModel({0, 0}, {this, Allocate}));
  ASSERT_NO_FATAL_FAILURE(Run(15, 9, false));
  ASSERT_NO_FATAL_FAILURE(Run(15, 9, false));
  ASSERT_NO_FATAL_FAILURE(Run(kWidth, kHeight, true));
}

TEST_P(ImageSpecializationTest, CancellationJoinsAcceptedCompilerBeforeReuse) {
  ASSERT_NO_FATAL_FAILURE(
      CreateStandaloneModel({2, 16 * 1024 * 1024}, {this, Allocate}));
  loom_serve_image_model_set_observer(model_, {Wake, this});
  loom_service_image_prepared_t prepared;
  IREE_ASSERT_OK(
      PrepareSingle(IREE_SV(R"({"prompt":"aba","seed":1})"), 15, 9, &prepared));
  prepared_ = true;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    holding_ = true;
  }
  loom_service_specialization_result_t result;
  IREE_ASSERT_OK(loom_serve_image_model_advance_batch(
      model_, LOOM_SERVICE_SPECIALIZATION_FLAG_NONE, &result));
  IREE_ASSERT_OK(result.rejection);
  EXPECT_FALSE(result.complete);
  {
    std::unique_lock<std::mutex> lock(mutex_);
    condition_.wait(lock, [&] { return entered_; });
  }
  IREE_ASSERT_OK(loom_serve_image_model_advance_batch(
      model_, LOOM_SERVICE_SPECIALIZATION_FLAG_CANCEL, &result));
  IREE_ASSERT_OK(result.rejection);
  EXPECT_FALSE(result.complete);
  ReleaseCompiler();
  IREE_ASSERT_OK(Resolve(LOOM_SERVICE_SPECIALIZATION_FLAG_CANCEL));
  loom_serve_image_model_discard_batch(model_);
  prepared_ = false;
  loom_serve_image_model_set_observer(model_, {});
  ASSERT_NO_FATAL_FAILURE(Run(15, 9, true));
  ASSERT_NO_FATAL_FAILURE(Run(kWidth, kHeight, true));
}

INSTANTIATE_TEST_SUITE_P(CommandQuanta, ImageSpecializationTest,
                         ::testing::Values(0u, 1u));

class SourceImageEditServiceTest : public SourceImageServiceTest {
 protected:
  static constexpr char kOrientedJpegBase64[] =
      "/9j/4AAQSkZJRgABAQAAAQABAAD/4QAiRXhpZgAATU0AKgAAAAgAAQESAAMAAAABAAYA"
      "AAAAAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJ"
      "BwYGCAsICQoKCgoKBggLDAsKDAkKCgr/2wBDAQICAgICAgUDAwUKBwYHCgoKCgoKCgoK"
      "CgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgr/wAARCAADAA"
      "IDAREAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAg"
      "EDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2Jy"
      "ggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd"
      "4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1"
      "NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAEC"
      "AwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEI"
      "FEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVld"
      "YWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tb"
      "a3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIR"
      "AxEAPwD9Cf8AgnB4S8CeJf8Agnj8BfEXiL4aeFNQ1DUPgv4Wub+/vfCljLNczPpNqzy"
      "SO0JZ3ZiWLEkkkk1/kf4o+MXHGE8TM8oUHhoQhjMTGMVgMAlFKtNJJLDWSS0SWiR34j"
      "ww8Os/rzzPM8qw9fE126lWrUpRnUqVJvmnUqTknKc5yblOcm5Sk2222f/Z";

  struct MultipartField {
    // Form part field name.
    std::string name;
    // Raw binary or text field contents.
    std::string value;
    // Optional Content-Disposition filename attribute.
    std::string filename;
    // Optional Content-Type part header value.
    std::string content_type;
  };

  iree_status_t TryCreateV2Model(const char* options_json,
                                 loom_serve_image_model_t** out_model) {
    *out_model = nullptr;
    loom_serve::testing::ModelDocument document;
    IREE_RETURN_IF_ERROR(document.Load(directory_ + "/card_v2.json"));
    const loom_serve_image_model_options_t options = {
        .sources = document.value().sources,
        .checkpoint_directory = IREE_SV("."),
        .options = iree_make_cstring_view(options_json),
        .height = kHeight,
        .width = kWidth,
        .text_tokens = 32,
        .command_quantum = GetParam(),
        .specialization_cache = {2, 16 * 1024 * 1024},
    };
    return loom_serve_image_model_allocate(device_, storage_owner_, &options,
                                           host_allocator_, out_model);
  }

  void CreateV2Model(const char* options_json = "{}") {
    IREE_ASSERT_OK(TryCreateV2Model(options_json, &model_));
  }

  std::string V2Declaration(const std::string& name) {
    return "{\"name\":\"" + name +
           "\",\"admission\":\"open\",\"model\":{\"path\":\"" +
           std::filesystem::absolute(directory_ + "/card_v2.json").string() +
           "\",\"preset\":\"check\"},\"definition\":{\"kind\":\"image\","
           "\"command_quantum\":" +
           std::to_string(GetParam()) + "}}";
  }

  void RegisterAndWait(const std::string& name,
                       const std::string& declaration) {
    const std::string reg =
        Read(Send("POST", "/v1/models/register", declaration));
    ASSERT_EQ(reg.find("HTTP/1.1 202"), 0u) << reg;
    const auto ready = WaitModelState(name, R"("registration":"ready")");
    ASSERT_NE(ready.find(R"("registration":"ready")"), std::string::npos)
        << ready;
  }

  static std::string BytesToString(const std::vector<uint8_t>& bytes) {
    return std::string(reinterpret_cast<const char*>(bytes.data()),
                       bytes.size());
  }

  std::vector<uint8_t> EncodePng(uint32_t width, uint32_t height,
                                 const std::vector<uint8_t>& rgba) {
    iree_byte_span_t png = iree_byte_span_empty();
    IREE_CHECK_OK(loom_serve_image_encode_rgba8_png(
        width, height, iree_make_const_byte_span(rgba.data(), rgba.size()),
        host_allocator_, &png));
    std::vector<uint8_t> out(png.data, png.data + png.data_length);
    iree_allocator_free(host_allocator_, png.data);
    return out;
  }

  static std::string Base64Encode(const std::vector<uint8_t>& bytes) {
    std::string encoded(iree_base64_encoded_size(bytes.size()), '\0');
    size_t written = 0;
    IREE_CHECK_OK(iree_base64_encode(
        iree_make_const_byte_span(bytes.data(), bytes.size()),
        iree_make_mutable_string_view(encoded.data(), encoded.size()),
        &written));
    encoded.resize(written);
    return encoded;
  }

  static std::vector<uint8_t> Base64Decode(iree_string_view_t text) {
    std::vector<uint8_t> out(iree_base64_decoded_size(text));
    size_t written = 0;
    IREE_CHECK_OK(iree_base64_decode(
        text, iree_make_byte_span(out.data(), out.size()), &written));
    out.resize(written);
    return out;
  }

  int SendMultipart(const std::string& target,
                    const std::vector<MultipartField>& fields) {
    if (http_.failed() || HasFatalFailure()) {
      return -1;
    }
    const std::string boundary = "----LoomImageEditTestBoundary";
    std::string body;
    for (const auto& field : fields) {
      body += "--" + boundary + "\r\n";
      body += "Content-Disposition: form-data; name=\"" + field.name + "\"";
      if (!field.filename.empty()) {
        body += "; filename=\"" + field.filename + "\"";
      }
      body += "\r\n";
      if (!field.content_type.empty()) {
        body += "Content-Type: " + field.content_type + "\r\n";
      }
      body += "\r\n";
      body += field.value;
      body += "\r\n";
    }
    body += "--" + boundary + "--\r\n";
    const std::string request =
        "POST " + target +
        " HTTP/1.1\r\nHost: local\r\nContent-Type: multipart/form-data; "
        "boundary=" +
        boundary + "\r\nContent-Length: " + std::to_string(body.size()) +
        "\r\n\r\n" + body;
    int client = -1;
    [&] { IREE_ASSERT_OK(http_.Send(request, &client)); }();
    return client;
  }

  static std::string ExtractB64Json(const std::string& response) {
    const size_t split = response.find("\r\n\r\n");
    if (split == std::string::npos) {
      return {};
    }
    const auto root = iree_make_string_view(response.data() + split + 4,
                                            response.size() - split - 4);
    iree_string_view_t data_array = iree_string_view_empty();
    if (!iree_status_is_ok(iree_json_lookup_object_value(root, IREE_SV("data"),
                                                         &data_array))) {
      return {};
    }
    struct FirstElement {
      iree_string_view_t item = iree_string_view_empty();
    } state;
    IREE_CHECK_OK(iree_json_enumerate_array(
        data_array,
        [](void* user_data, iree_host_size_t index, iree_string_view_t value) {
          auto* s = static_cast<FirstElement*>(user_data);
          if (index == 0) {
            s->item = value;
          }
          return iree_ok_status();
        },
        &state));
    iree_string_view_t b64 = iree_string_view_empty();
    if (!iree_status_is_ok(iree_json_lookup_object_value(
            state.item, IREE_SV("b64_json"), &b64))) {
      return {};
    }
    return std::string(b64.data, b64.size);
  }

  void DecodeResponsePng(const std::string& response, uint32_t* out_width,
                         uint32_t* out_height, std::vector<uint8_t>* out_rgba) {
    ASSERT_EQ(response.find("HTTP/1.1 200 OK\r\n"), 0u) << response;
    const std::string b64 = ExtractB64Json(response);
    ASSERT_FALSE(b64.empty()) << response;
    const auto png_bytes =
        Base64Decode(iree_make_string_view(b64.data(), b64.size()));
    const loom_serve_media_image_limits_t limits = {
        .compressed_bytes = 1024 * 1024,
        .width = 256,
        .height = 256,
        .pixels = 65536,
    };
    loom_serve_media_image_input_t input = {};
    IREE_ASSERT_OK(loom_serve_media_image_input_initialize_bytes(
        iree_make_const_byte_span(png_bytes.data(), png_bytes.size()),
        IREE_SV("image/png"), &limits, host_allocator_, &input));
    *out_width = input.info.width;
    *out_height = input.info.height;
    out_rgba->assign(input.info.pixel_length, 0);
    const loom_serve_media_image_input_t* inputs[] = {&input};
    iree_byte_span_t dst =
        iree_make_byte_span(out_rgba->data(), out_rgba->size());
    iree_status_t decode_status = iree_ok_status();
    IREE_ASSERT_OK(loom_serve_media_image_decode_batch(
        1, inputs, &dst, host_allocator_, &decode_status));
    IREE_ASSERT_OK(decode_status);
    loom_serve_media_image_input_release_data(&input);
  }

  static std::vector<uint8_t> CorruptPngIdat(std::vector<uint8_t> png) {
    // Flip a byte near the end of the IDAT chunk while preserving PNG header
    // and IHDR so ingress inspection succeeds and decode fails at batching.
    if (png.size() > 16) {
      png[png.size() - 16] ^= 0xff;
    }
    return png;
  }

  static std::vector<uint8_t> MakeEditSourceRgba(uint32_t width,
                                                 uint32_t height) {
    const size_t pixels = (size_t)width * height;
    std::vector<uint8_t> rgba(pixels * 4);
    for (size_t i = 0; i < pixels; ++i) {
      // Odd red channels make 0.5-blends with 255 exact integers.
      rgba[4 * i + 0] = static_cast<uint8_t>((21u + i * 11u) | 1u);
      rgba[4 * i + 1] = static_cast<uint8_t>(40u + i * 7u);
      rgba[4 * i + 2] = static_cast<uint8_t>(60u + i * 5u);
      rgba[4 * i + 3] = 255u;
    }
    return rgba;
  }

  static std::vector<uint8_t> MakeLeftEditableMaskRgba(uint32_t width,
                                                       uint32_t height) {
    std::vector<uint8_t> rgba((size_t)width * height * 4, 255u);
    for (uint32_t y = 0; y < height; ++y) {
      for (uint32_t x = 0; x < width / 2; ++x) {
        const size_t off = ((size_t)y * width + x) * 4;
        rgba[off + 0] = 0;
        rgba[off + 1] = 0;
        rgba[off + 2] = 0;
        rgba[off + 3] = 0;
      }
    }
    return rgba;
  }

  static uint8_t PaletteRedByte(uint64_t seed, float red_scale = 0.0f) {
    const float base = (seed & 1) ? 1.0f : -1.0f;
    const float scaled = std::clamp(base + base * red_scale, -1.0f, 1.0f);
    return static_cast<uint8_t>(
        std::nearbyint((scaled * 0.5f + 0.5f) * 255.0f));
  }

  static std::vector<uint8_t> ExpectedEditedRgba(
      uint32_t width, uint32_t height, const std::vector<uint8_t>& src_rgba,
      const std::vector<uint8_t>* mask_rgba, float strength, uint64_t seed,
      float red_scale = 0.0f) {
    const uint8_t pal_r = PaletteRedByte(seed, red_scale);
    const size_t pixels = (size_t)width * height;
    std::vector<uint8_t> expected(pixels * 4);
    for (size_t i = 0; i < pixels; ++i) {
      const bool editable = !mask_rgba || (*mask_rgba)[4 * i + 3] == 0;
      expected[4 * i + 0] =
          editable
              ? static_cast<uint8_t>(std::nearbyint(
                    src_rgba[4 * i + 0] * (1.0f - strength) + pal_r * strength))
              : src_rgba[4 * i + 0];
      expected[4 * i + 1] = src_rgba[4 * i + 1];
      expected[4 * i + 2] = src_rgba[4 * i + 2];
      expected[4 * i + 3] = 255u;
    }
    return expected;
  }
};

TEST_P(SourceImageEditServiceTest, DiscoveryAndGenerationsOnV2) {
  StartManaged();
  ASSERT_NO_FATAL_FAILURE(
      RegisterAndWait("v1-model", Declaration("v1-model", directory_)));
  ASSERT_NO_FATAL_FAILURE(
      RegisterAndWait("v2-model", V2Declaration("v2-model")));

  const std::string models_response = Read(Send("GET", "/v1/models"));
  ASSERT_EQ(models_response.find("HTTP/1.1 200 OK\r\n"), 0u) << models_response;
  const size_t split = models_response.find("\r\n\r\n");
  ASSERT_NE(split, std::string::npos);
  const auto body = iree_make_string_view(models_response.data() + split + 4,
                                          models_response.size() - split - 4);
  iree_string_view_t data_array = iree_string_view_empty();
  IREE_ASSERT_OK(
      iree_json_lookup_object_value(body, IREE_SV("data"), &data_array));
  struct DiscoveryState {
    std::string v1_entry;
    std::string v2_entry;
  } state;
  IREE_ASSERT_OK(iree_json_enumerate_array(
      data_array,
      [](void* user_data, iree_host_size_t, iree_string_view_t value) {
        auto* s = static_cast<DiscoveryState*>(user_data);
        iree_string_view_t id = iree_string_view_empty();
        IREE_RETURN_IF_ERROR(
            iree_json_lookup_object_value(value, IREE_SV("id"), &id));
        if (iree_string_view_equal(id, IREE_SV("v1-model"))) {
          s->v1_entry.assign(value.data, value.size);
        } else if (iree_string_view_equal(id, IREE_SV("v2-model"))) {
          s->v2_entry.assign(value.data, value.size);
        }
        return iree_ok_status();
      },
      &state));
  ASSERT_FALSE(state.v1_entry.empty());
  ASSERT_FALSE(state.v2_entry.empty());
  EXPECT_NE(state.v1_entry.find(R"("input_modalities":["text"])"),
            std::string::npos)
      << state.v1_entry;
  EXPECT_EQ(state.v1_entry.find("image_edit"), std::string::npos)
      << state.v1_entry;
  const loom_serve_media_image_codec_t* const* codecs = nullptr;
  const bool has_codecs = loom_serve_media_image_codecs(&codecs) > 0;
  if (has_codecs) {
    EXPECT_NE(state.v2_entry.find(R"("input_modalities":["text","image"])"),
              std::string::npos)
        << state.v2_entry;
    EXPECT_NE(
        state.v2_entry.find(
            R"("image_edit":{"endpoint":"/v1/images/edits","max_images":4,"mask":true,"auto_size":true,"max_width":64,"max_height":64,"max_pixels":4096,"max_compressed_bytes":1048576,"max_media_bytes":65536})"),
        std::string::npos)
        << state.v2_entry;
  } else {
    EXPECT_NE(state.v2_entry.find(R"("input_modalities":["text"])"),
              std::string::npos)
        << state.v2_entry;
    EXPECT_EQ(state.v2_entry.find("image_edit"), std::string::npos)
        << state.v2_entry;
  }

  const std::string gen_v2 =
      Read(Send("POST", "/v1/images/generations",
                R"({"model":"v2-model","prompt":"aba","seed":1})"));
  ASSERT_EQ(gen_v2.find("HTTP/1.1 200 OK\r\n"), 0u) << gen_v2;
  EXPECT_NE(gen_v2.find("\"b64_json\":\"" + EncodedPixels(3, 1) + "\""),
            std::string::npos);
  EXPECT_EQ(Decimal(gen_v2, "media_decode_ms", "timings"), 0.0);

  // Mutation: v1 models must reject /v1/images/edits (JSON and multipart).
  const std::string v1_json_edit = Read(Send(
      "POST", "/v1/images/edits",
      R"({"model":"v1-model","prompt":"aba","images":["data:image/png;base64,iVBORw0KGgo="]})"));
  EXPECT_EQ(v1_json_edit.find("HTTP/1.1 400"), 0u) << v1_json_edit;
  const std::string v1_mp_edit = Read(SendMultipart(
      "/v1/images/edits", {
                              {"model", "v1-model", "", ""},
                              {"prompt", "aba", "", ""},
                              {"image", "fake", "a.png", "image/png"},
                          }));
  EXPECT_EQ(v1_mp_edit.find("HTTP/1.1 400"), 0u) << v1_mp_edit;
}

TEST_P(SourceImageEditServiceTest,
       MultipartAndJsonEditsProduceIdenticalPixelsWithMaskAndLoras) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PNG)) {
    GTEST_SKIP() << "PNG codec disabled";
  }
  StartManaged();
  ASSERT_NO_FATAL_FAILURE(
      RegisterAndWait("v2-model", V2Declaration("v2-model")));

  const auto src_rgba = MakeEditSourceRgba(4, 4);
  const auto mask_rgba = MakeLeftEditableMaskRgba(4, 4);
  const auto src_png = EncodePng(4, 4, src_rgba);
  const auto mask_png = EncodePng(4, 4, mask_rgba);
  const auto expected = ExpectedEditedRgba(4, 4, src_rgba, &mask_rgba,
                                           /*strength=*/0.5f, /*seed=*/1u,
                                           /*red_scale=*/0.0f);

  const std::string mp_resp = Read(SendMultipart(
      "/v1/images/edits",
      {
          {"model", "v2-model", "", ""},
          {"prompt", "aba", "", ""},
          {"size", "4x4", "", ""},
          {"seed", "1", "", ""},
          {"strength", "0.5", "", ""},
          {"loras", R"([{"id":"red","scale":0.0}])", "", ""},
          {"image", BytesToString(src_png), "src.png", "image/png"},
          {"mask", BytesToString(mask_png), "mask.png", "image/png"},
      }));
  uint32_t out_w = 0;
  uint32_t out_h = 0;
  std::vector<uint8_t> mp_pixels;
  ASSERT_NO_FATAL_FAILURE(
      DecodeResponsePng(mp_resp, &out_w, &out_h, &mp_pixels));
  EXPECT_EQ(out_w, 4u);
  EXPECT_EQ(out_h, 4u);
  EXPECT_EQ(mp_pixels, expected);
  EXPECT_GT(Decimal(mp_resp, "media_decode_ms", "timings"), 0.0);

  const std::string json_body =
      std::string(R"({"model":"v2-model","prompt":"aba","size":"4x4",)") +
      R"("seed":1,"strength":0.5,"loras":[{"id":"red","scale":0.0}],)" +
      R"("images":["data:image/png;base64,)" + Base64Encode(src_png) +
      R"("],"mask":"data:image/png;base64,)" + Base64Encode(mask_png) + R"("})";
  const std::string json_resp =
      Read(Send("POST", "/v1/images/edits", json_body));
  std::vector<uint8_t> json_pixels;
  ASSERT_NO_FATAL_FAILURE(
      DecodeResponsePng(json_resp, &out_w, &out_h, &json_pixels));
  EXPECT_EQ(json_pixels, expected);
  EXPECT_EQ(ExtractB64Json(json_resp), ExtractB64Json(mp_resp));

  const std::string openai_body =
      std::string(R"({"model":"v2-model","prompt":"aba","size":"4x4",)") +
      R"("seed":1,"strength":0.5,"loras":[{"id":"red","scale":0.0}],)" +
      R"("images":[{"image_url":"data:image/png;base64,)" +
      Base64Encode(src_png) +
      R"("}],"mask":{"image_url":"data:image/png;base64,)" +
      Base64Encode(mask_png) + R"("}})";
  const std::string openai_resp =
      Read(Send("POST", "/v1/images/edits", openai_body));
  EXPECT_EQ(ExtractB64Json(openai_resp), ExtractB64Json(mp_resp));
}

TEST_P(SourceImageEditServiceTest, AutoSizeRespectsExifOrientation) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_JPEG) ||
      !loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PNG)) {
    GTEST_SKIP() << "JPEG or PNG codec disabled";
  }
  StartManaged();
  ASSERT_NO_FATAL_FAILURE(
      RegisterAndWait("v2-model", V2Declaration("v2-model")));

  const auto oriented_jpeg = Base64Decode(iree_make_string_view(
      kOrientedJpegBase64, sizeof(kOrientedJpegBase64) - 1));
  const std::string resp = Read(SendMultipart(
      "/v1/images/edits",
      {
          {"model", "v2-model", "", ""},
          {"prompt", "aba", "", ""},
          {"size", "auto", "", ""},
          {"seed", "1", "", ""},
          {"image", BytesToString(oriented_jpeg), "exif6.jpg", "image/jpeg"},
      }));
  uint32_t out_w = 0;
  uint32_t out_h = 0;
  std::vector<uint8_t> out_pixels;
  ASSERT_NO_FATAL_FAILURE(DecodeResponsePng(resp, &out_w, &out_h, &out_pixels));
  // kOrientedJpeg is encoded 2x3 with EXIF orientation 6 -> display 3x2.
  EXPECT_EQ(out_w, 3u);
  EXPECT_EQ(out_h, 2u);

  const loom_serve_media_image_limits_t jpeg_limits = {
      .compressed_bytes = 4096,
      .width = 64,
      .height = 64,
      .pixels = 4096,
  };
  loom_serve_media_image_input_t jpeg_in = {};
  IREE_ASSERT_OK(loom_serve_media_image_input_initialize_bytes(
      iree_make_const_byte_span(oriented_jpeg.data(), oriented_jpeg.size()),
      IREE_SV("image/jpeg"), &jpeg_limits, host_allocator_, &jpeg_in));
  std::vector<uint8_t> decoded_rgb(jpeg_in.info.pixel_length);
  const loom_serve_media_image_input_t* inputs[] = {&jpeg_in};
  iree_byte_span_t dst =
      iree_make_byte_span(decoded_rgb.data(), decoded_rgb.size());
  iree_status_t decode_status = iree_ok_status();
  IREE_ASSERT_OK(loom_serve_media_image_decode_batch(
      1, inputs, &dst, host_allocator_, &decode_status));
  IREE_ASSERT_OK(decode_status);
  loom_serve_media_image_input_release_data(&jpeg_in);
  ASSERT_EQ(out_pixels.size(), 24u);
  for (size_t i = 0; i < 6; ++i) {
    EXPECT_EQ(out_pixels[4 * i + 0], 255u);
    EXPECT_EQ(out_pixels[4 * i + 1], decoded_rgb[3 * i + 1]);
    EXPECT_EQ(out_pixels[4 * i + 2], decoded_rgb[3 * i + 2]);
    EXPECT_EQ(out_pixels[4 * i + 3], 255u);
  }
}

TEST_P(SourceImageEditServiceTest, BatchEditAndCorruptPeerIsolation) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PNG)) {
    GTEST_SKIP() << "PNG codec disabled";
  }
  ASSERT_NO_FATAL_FAILURE(CreateV2Model());
  const loom_serve_image_service_options_t options = {
      .name = loom_serve_image_model_name(model_),
      .width = kWidth,
      .height = kHeight,
      .pending_capacity = 8,
      .heartbeat_interval = 0,
  };
  loom_serve_image_service_t* raw_service = nullptr;
  IREE_ASSERT_OK(loom_serve_image_service_allocate(
      host_, loom_serve_image_model_generator(model_), &options, nullptr,
      host_allocator_, &raw_service));
  std::unique_ptr<loom_serve_image_service_t,
                  decltype(&loom_serve_image_service_free)>
      service(raw_service, loom_serve_image_service_free);
  loom_serve_service_t interface = loom_serve_image_http_interface(raw_service);
  Observe(interface);
  auto accept = [&](int client, loom_serve_http_claim_t** connection) {
    const loom_serve_http_request_t* request = nullptr;
    IREE_ASSERT_OK(http_.TakeRequest(client, connection, &request));
    interface.http.accept(interface.http.self, *connection, 0);
  };

  const auto src_a = MakeEditSourceRgba(4, 4);
  auto src_b = src_a;
  src_b[0] = 55;
  const auto png_a = EncodePng(4, 4, src_a);
  const auto png_b = EncodePng(4, 4, src_b);

  // Part A: enqueue 2 compatible edit requests -> batched execution in 1
  // cohort.
  const int c0 =
      SendMultipart("/v1/images/edits",
                    {
                        {"model", "fixture-image-v2", "", ""},
                        {"prompt", "aba", "", ""},
                        {"size", "4x4", "", ""},
                        {"seed", "1", "", ""},
                        {"strength", "0.5", "", ""},
                        {"image", BytesToString(png_a), "a.png", "image/png"},
                    });
  const int c1 =
      SendMultipart("/v1/images/edits",
                    {
                        {"model", "fixture-image-v2", "", ""},
                        {"prompt", "ab", "", ""},
                        {"size", "4x4", "", ""},
                        {"seed", "0", "", ""},
                        {"strength", "0.25", "", ""},
                        {"image", BytesToString(png_b), "b.png", "image/png"},
                    });
  loom_serve_http_claim_t* conn0 = nullptr;
  loom_serve_http_claim_t* conn1 = nullptr;
  ASSERT_NO_FATAL_FAILURE(accept(c0, &conn0));
  ASSERT_NO_FATAL_FAILURE(accept(c1, &conn1));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return interface.telemetry.counters->completed == 2u;
  }));
  const std::string resp0 = Read(c0);
  const std::string resp1 = Read(c1);
  EXPECT_EQ(Number(resp0, "batch_size", "timings"), 2u);
  EXPECT_EQ(Number(resp1, "batch_size", "timings"), 2u);
  uint32_t w = 0, h = 0;
  std::vector<uint8_t> pix0, pix1;
  ASSERT_NO_FATAL_FAILURE(DecodeResponsePng(resp0, &w, &h, &pix0));
  ASSERT_NO_FATAL_FAILURE(DecodeResponsePng(resp1, &w, &h, &pix1));
  EXPECT_EQ(pix0, ExpectedEditedRgba(4, 4, src_a, nullptr, 0.5f, 1u));
  EXPECT_EQ(pix1, ExpectedEditedRgba(4, 4, src_b, nullptr, 0.25f, 0u));

  // Part B: 1 valid PNG + 1 header-valid/corrupt-IDAT PNG in the same cohort
  // isolates decode failure to the corrupt peer while surviving peer succeeds.
  const uint64_t part_b_cursor =
      loom_runtime_telemetry_stream_head(interface.telemetry.stream);
  const auto corrupt_png = CorruptPngIdat(png_a);
  const int valid_client = SendMultipart(
      "/v1/images/edits",
      {
          {"model", "fixture-image-v2", "", ""},
          {"prompt", "aba", "", ""},
          {"size", "4x4", "", ""},
          {"seed", "1", "", ""},
          {"strength", "0.5", "", ""},
          {"image", BytesToString(png_a), "valid.png", "image/png"},
      });
  const int bad_client = SendMultipart(
      "/v1/images/edits",
      {
          {"model", "fixture-image-v2", "", ""},
          {"prompt", "aba", "", ""},
          {"size", "4x4", "", ""},
          {"seed", "1", "", ""},
          {"strength", "0.5", "", ""},
          {"image", BytesToString(corrupt_png), "corrupt.png", "image/png"},
      });
  loom_serve_http_claim_t* valid_conn = nullptr;
  loom_serve_http_claim_t* bad_conn = nullptr;
  ASSERT_NO_FATAL_FAILURE(accept(valid_client, &valid_conn));
  ASSERT_NO_FATAL_FAILURE(accept(bad_client, &bad_conn));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return interface.telemetry.counters->completed == 3u &&
           interface.telemetry.counters->rejected == 1u;
  }));
  const std::string bad_resp = Read(bad_client);
  EXPECT_EQ(bad_resp.find("HTTP/1.1 400"), 0u) << bad_resp;
  const std::string valid_resp = Read(valid_client);
  std::vector<uint8_t> surviving_pixels;
  ASSERT_NO_FATAL_FAILURE(
      DecodeResponsePng(valid_resp, &w, &h, &surviving_pixels));
  EXPECT_EQ(Number(valid_resp, "batch_size", "timings"), 1u);
  EXPECT_GT(Decimal(valid_resp, "media_decode_ms", "timings"), 0.0);
  EXPECT_EQ(surviving_pixels,
            ExpectedEditedRgba(4, 4, src_a, nullptr, 0.5f, 1u));

  // Verify surviving cohort peer did not double-emit image_started and
  // telemetry records nonzero media bytes/images on preparation.
  {
    std::map<uint64_t, size_t> started_counts;
    size_t prepared_count = 0;
    uint64_t cursor = part_b_cursor;
    const uint64_t head =
        loom_runtime_telemetry_stream_head(interface.telemetry.stream);
    while (cursor < head) {
      loom_runtime_telemetry_record_t record;
      ASSERT_EQ(loom_runtime_telemetry_stream_read(interface.telemetry.stream,
                                                   &cursor, &record),
                LOOM_RUNTIME_TELEMETRY_READ_RECORD);
      if (std::strcmp(record.event->name, "image_started") == 0) {
        ++started_counts[record.request];
      } else if (std::strcmp(record.event->name, "image_prepared") == 0) {
        loom_service_image_prepared_t prepared_payload;
        std::memcpy(&prepared_payload, record.data.words,
                    sizeof(prepared_payload));
        EXPECT_GT(prepared_payload.media_bytes, 0u);
        EXPECT_EQ(prepared_payload.input_images, 1u);
        ++prepared_count;
      }
    }
    EXPECT_EQ(started_counts.size(), 2u);
    for (const auto& [request_id, count] : started_counts) {
      EXPECT_EQ(count, 1u) << "duplicate image_started for request "
                           << request_id;
    }
    EXPECT_EQ(prepared_count, 1u);
  }

  // Part C: mixed text-only generation and image edit sharing the same cohort.
  const int mix_gen = Send(
      "POST", "/v1/images/generations",
      R"({"model":"fixture-image-v2","prompt":"aba","size":"4x4","seed":1})");
  const int mix_edit =
      SendMultipart("/v1/images/edits",
                    {
                        {"model", "fixture-image-v2", "", ""},
                        {"prompt", "aba", "", ""},
                        {"size", "4x4", "", ""},
                        {"seed", "0", "", ""},
                        {"strength", "0.5", "", ""},
                        {"image", BytesToString(png_a), "mix.png", "image/png"},
                    });
  loom_serve_http_claim_t* mix_gen_conn = nullptr;
  loom_serve_http_claim_t* mix_edit_conn = nullptr;
  ASSERT_NO_FATAL_FAILURE(accept(mix_gen, &mix_gen_conn));
  ASSERT_NO_FATAL_FAILURE(accept(mix_edit, &mix_edit_conn));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return interface.telemetry.counters->completed == 5u;
  }));
  const std::string mix_gen_resp = Read(mix_gen);
  const std::string mix_edit_resp = Read(mix_edit);
  EXPECT_EQ(Number(mix_gen_resp, "batch_size", "timings"), 2u);
  EXPECT_EQ(Number(mix_edit_resp, "batch_size", "timings"), 2u);
  EXPECT_EQ(Decimal(mix_gen_resp, "media_decode_ms", "timings"), 0.0);
  EXPECT_GT(Decimal(mix_edit_resp, "media_decode_ms", "timings"), 0.0);
  EXPECT_NE(
      mix_gen_resp.find("\"b64_json\":\"" + EncodedPixels(3, 1, 4, 4) + "\""),
      std::string::npos);
  std::vector<uint8_t> mix_edit_pixels;
  ASSERT_NO_FATAL_FAILURE(
      DecodeResponsePng(mix_edit_resp, &w, &h, &mix_edit_pixels));
  EXPECT_EQ(mix_edit_pixels,
            ExpectedEditedRgba(4, 4, src_a, nullptr, 0.5f, 0u));

  interface.runtime.vtable->set_observer(interface.runtime.self, {});
}

TEST_P(SourceImageEditServiceTest,
       MutationBadTransferPlanRejectedBeforeTransfer) {
  ASSERT_NO_FATAL_FAILURE(CreateV2Model(R"({"bad_transfer_plan":true})"));
  ImageRequest input;
  IREE_ASSERT_OK(input.Initialize(
      iree_make_cstring_view(R"({"prompt":"aba","seed":1})"), kWidth, kHeight));
  loom_service_image_prepared_t prepared = {};
  iree_const_byte_span_t rgba = iree_const_byte_span_empty();
  iree_status_t status =
      loom_serve_image_model_generate(model_, &input.value, &prepared, &rgba);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
  EXPECT_EQ(rgba.data_length, 0u);

  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PNG)) {
    return;
  }
  IREE_ASSERT_OK(loom_serve_image_model_free(std::exchange(model_, nullptr)));
  ASSERT_NO_FATAL_FAILURE(
      CreateV2Model(R"({"bad_transfer_plan_overlap":true})"));
  const auto png = EncodePng(4, 4, MakeEditSourceRgba(4, 4));
  const std::string edit_json =
      R"({"prompt":"aba","size":"4x4","seed":1,"images":["data:image/png;base64,)" +
      Base64Encode(png) + R"("]})";
  const loom_serve_image_request_options_t edit_opts = {
      .width = 4,
      .height = 4,
      .media =
          {
              .max_images = 4,
              .flags = LOOM_SERVE_IMAGE_MEDIA_FLAG_ACCEPTS_MASK |
                       LOOM_SERVE_IMAGE_MEDIA_FLAG_SUPPORTS_AUTO_SIZE,
              .limits =
                  {
                      .compressed_bytes = 1024 * 1024,
                      .width = 64,
                      .height = 64,
                      .pixels = 4096,
                  },
              .max_media_bytes = 65536,
          },
      .supports_v2_options = true,
      .host_allocator = host_allocator_,
  };
  ImageRequest overlap_input;
  IREE_ASSERT_OK(loom_serve_image_http_parse_edit_json(
      iree_make_string_view(edit_json.data(), edit_json.size()), &edit_opts,
      &overlap_input.value));
  loom_service_image_prepared_t overlap_prepared = {};
  iree_const_byte_span_t overlap_rgba = iree_const_byte_span_empty();
  iree_status_t overlap_status = loom_serve_image_model_generate(
      model_, &overlap_input.value, &overlap_prepared, &overlap_rgba);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, overlap_status);
  EXPECT_EQ(overlap_rgba.data_length, 0u);
}

TEST_P(SourceImageEditServiceTest, CancelEditMidPartReleasesMediaCleanly) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PNG)) {
    GTEST_SKIP() << "PNG codec disabled";
  }
  ASSERT_NO_FATAL_FAILURE(CreateV2Model());
  const loom_serve_image_service_options_t options = {
      .name = loom_serve_image_model_name(model_),
      .width = kWidth,
      .height = kHeight,
      .pending_capacity = 4,
      .heartbeat_interval = 0,
  };
  loom_serve_image_service_t* raw_service = nullptr;
  IREE_ASSERT_OK(loom_serve_image_service_allocate(
      host_, loom_serve_image_model_generator(model_), &options, nullptr,
      host_allocator_, &raw_service));
  std::unique_ptr<loom_serve_image_service_t,
                  decltype(&loom_serve_image_service_free)>
      service(raw_service, loom_serve_image_service_free);
  loom_serve_service_t interface = loom_serve_image_http_interface(raw_service);
  Observe(interface);
  auto* notification = loom_serve_http_server_notification(server_);
  auto accept = [&](int client, loom_serve_http_claim_t** connection) {
    const loom_serve_http_request_t* request = nullptr;
    IREE_ASSERT_OK(http_.TakeRequest(client, connection, &request));
    interface.http.accept(interface.http.self, *connection, 0);
  };

  const auto src_rgba = MakeEditSourceRgba(4, 4);
  const auto mask_rgba = MakeLeftEditableMaskRgba(4, 4);
  const auto src_png = EncodePng(4, 4, src_rgba);
  const auto mask_png = EncodePng(4, 4, mask_rgba);
  const int cancelled_client = SendMultipart(
      "/v1/images/edits",
      {
          {"model", "fixture-image-v2", "", ""},
          {"prompt", "aba", "", ""},
          {"size", "4x4", "", ""},
          {"seed", "1", "", ""},
          {"strength", "0.5", "", ""},
          {"image", BytesToString(src_png), "src.png", "image/png"},
          {"mask", BytesToString(mask_png), "mask.png", "image/png"},
      });
  loom_serve_http_claim_t* cancelled_conn = nullptr;
  ASSERT_NO_FATAL_FAILURE(accept(cancelled_client, &cancelled_conn));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return std::string(interface.snapshot(interface.runtime.self).phase) ==
           "generating";
  }));
  const linger reset = {1, 0};
  ASSERT_EQ(setsockopt(cancelled_client, SOL_SOCKET, SO_LINGER, &reset,
                       sizeof(reset)),
            0);
  ASSERT_EQ(close(cancelled_client), 0);
  iree_notification_await(
      notification,
      [](void* self) {
        return !loom_serve_http_claim_is_open(
            static_cast<loom_serve_http_claim_t*>(self));
      },
      cancelled_conn, iree_infinite_timeout());
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return interface.telemetry.counters->cancelled == 1u;
  }));
  EXPECT_STREQ(interface.snapshot(interface.runtime.self).phase, "idle");
  EXPECT_FALSE(interface.runtime.vtable->is_pending(interface.runtime.self));

  // Subsequent edit reuses the model cleanly after mid-part cancellation.
  const int next_client = SendMultipart(
      "/v1/images/edits",
      {
          {"model", "fixture-image-v2", "", ""},
          {"prompt", "aba", "", ""},
          {"size", "4x4", "", ""},
          {"seed", "1", "", ""},
          {"strength", "0.5", "", ""},
          {"image", BytesToString(src_png), "src.png", "image/png"},
          {"mask", BytesToString(mask_png), "mask.png", "image/png"},
      });
  loom_serve_http_claim_t* next_conn = nullptr;
  ASSERT_NO_FATAL_FAILURE(accept(next_client, &next_conn));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return interface.telemetry.counters->completed == 1u;
  }));
  const std::string next_resp = Read(next_client);
  uint32_t out_w = 0, out_h = 0;
  std::vector<uint8_t> next_pixels;
  ASSERT_NO_FATAL_FAILURE(
      DecodeResponsePng(next_resp, &out_w, &out_h, &next_pixels));
  EXPECT_EQ(next_pixels,
            ExpectedEditedRgba(4, 4, src_rgba, &mask_rgba, 0.5f, 1u));
  interface.runtime.vtable->set_observer(interface.runtime.self, {});
}

TEST_P(SourceImageEditServiceTest, RejectsExcessImagesAndOversizedGeometry) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PNG)) {
    GTEST_SKIP() << "PNG codec disabled";
  }
  StartManaged();
  ASSERT_NO_FATAL_FAILURE(
      RegisterAndWait("v2-model", V2Declaration("v2-model")));

  const auto png = EncodePng(4, 4, MakeEditSourceRgba(4, 4));
  const std::string five_images = Read(
      SendMultipart("/v1/images/edits",
                    {
                        {"model", "v2-model", "", ""},
                        {"prompt", "aba", "", ""},
                        {"image[]", BytesToString(png), "1.png", "image/png"},
                        {"image[]", BytesToString(png), "2.png", "image/png"},
                        {"image[]", BytesToString(png), "3.png", "image/png"},
                        {"image[]", BytesToString(png), "4.png", "image/png"},
                        {"image[]", BytesToString(png), "5.png", "image/png"},
                    }));
  EXPECT_EQ(five_images.find("HTTP/1.1 400"), 0u) << five_images;

  const std::string oversized = Read(
      SendMultipart("/v1/images/edits",
                    {
                        {"model", "v2-model", "", ""},
                        {"prompt", "aba", "", ""},
                        {"size", "65x5", "", ""},
                        {"image", BytesToString(png), "1.png", "image/png"},
                    }));
  EXPECT_EQ(oversized.find("HTTP/1.1 400"), 0u) << oversized;

  // Missing multipart model field must be rejected with HTTP 400 even when a
  // single model is registered.
  const std::string no_model = Read(
      SendMultipart("/v1/images/edits",
                    {
                        {"prompt", "aba", "", ""},
                        {"image", BytesToString(png), "1.png", "image/png"},
                    }));
  EXPECT_EQ(no_model.find("HTTP/1.1 400"), 0u) << no_model;
}

TEST_P(SourceImageEditServiceTest,
       CohortMediaBudgetSplitsPeersAndRejectsOversizedSingleRequest) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PNG)) {
    GTEST_SKIP() << "PNG codec disabled";
  }
  ASSERT_NO_FATAL_FAILURE(CreateV2Model(R"({"tight_media_cap":true})"));
  const loom_serve_image_service_options_t options = {
      .name = loom_serve_image_model_name(model_),
      .width = kWidth,
      .height = kHeight,
      .pending_capacity = 8,
      .heartbeat_interval = 0,
  };
  loom_serve_image_service_t* raw_service = nullptr;
  IREE_ASSERT_OK(loom_serve_image_service_allocate(
      host_, loom_serve_image_model_generator(model_), &options, nullptr,
      host_allocator_, &raw_service));
  std::unique_ptr<loom_serve_image_service_t,
                  decltype(&loom_serve_image_service_free)>
      service(raw_service, loom_serve_image_service_free);
  loom_serve_service_t interface = loom_serve_image_http_interface(raw_service);
  Observe(interface);
  auto accept = [&](int client, loom_serve_http_claim_t** connection) {
    const loom_serve_http_request_t* request = nullptr;
    IREE_ASSERT_OK(http_.TakeRequest(client, connection, &request));
    interface.http.accept(interface.http.self, *connection, 0);
  };

  // 8x8 RGB packet = 32 + 48 + 16 + 256 = 352 B > 256 B cap -> rejected at
  // admission before decoding.
  const auto png_8x8 = EncodePng(8, 8, MakeEditSourceRgba(8, 8));
  const int big_client = SendMultipart(
      "/v1/images/edits",
      {
          {"model", "fixture-image-v2", "", ""},
          {"prompt", "aba", "", ""},
          {"size", "8x8", "", ""},
          {"seed", "1", "", ""},
          {"image", BytesToString(png_8x8), "big.png", "image/png"},
      });
  loom_serve_http_claim_t* big_conn = nullptr;
  ASSERT_NO_FATAL_FAILURE(accept(big_client, &big_conn));
  const std::string big_resp = Read(big_client);
  EXPECT_EQ(big_resp.find("HTTP/1.1 400"), 0u) << big_resp;
  EXPECT_EQ(interface.telemetry.counters->rejected, 1u);
  EXPECT_EQ(interface.telemetry.counters->completed, 0u);

  // Two 4x4 edits (160 B each, sum 320 B > 256 B cap) fit individually and
  // are split across two cohorts so both succeed cleanly.
  const auto src_a = MakeEditSourceRgba(4, 4);
  auto src_b = src_a;
  src_b[1] = 99;
  const auto png_a = EncodePng(4, 4, src_a);
  const auto png_b = EncodePng(4, 4, src_b);
  const int c0 =
      SendMultipart("/v1/images/edits",
                    {
                        {"model", "fixture-image-v2", "", ""},
                        {"prompt", "aba", "", ""},
                        {"size", "4x4", "", ""},
                        {"seed", "1", "", ""},
                        {"strength", "0.5", "", ""},
                        {"image", BytesToString(png_a), "a.png", "image/png"},
                    });
  const int c1 =
      SendMultipart("/v1/images/edits",
                    {
                        {"model", "fixture-image-v2", "", ""},
                        {"prompt", "aba", "", ""},
                        {"size", "4x4", "", ""},
                        {"seed", "0", "", ""},
                        {"strength", "0.5", "", ""},
                        {"image", BytesToString(png_b), "b.png", "image/png"},
                    });
  loom_serve_http_claim_t* conn0 = nullptr;
  loom_serve_http_claim_t* conn1 = nullptr;
  ASSERT_NO_FATAL_FAILURE(accept(c0, &conn0));
  ASSERT_NO_FATAL_FAILURE(accept(c1, &conn1));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return interface.telemetry.counters->completed == 2u;
  }));
  const std::string r0 = Read(c0);
  const std::string r1 = Read(c1);
  EXPECT_EQ(Number(r0, "batch_size", "timings"), 1u);
  EXPECT_EQ(Number(r1, "batch_size", "timings"), 1u);
  uint32_t w = 0, h = 0;
  std::vector<uint8_t> p0, p1;
  ASSERT_NO_FATAL_FAILURE(DecodeResponsePng(r0, &w, &h, &p0));
  ASSERT_NO_FATAL_FAILURE(DecodeResponsePng(r1, &w, &h, &p1));
  EXPECT_EQ(p0, ExpectedEditedRgba(4, 4, src_a, nullptr, 0.5f, 1u));
  EXPECT_EQ(p1, ExpectedEditedRgba(4, 4, src_b, nullptr, 0.5f, 0u));
  interface.runtime.vtable->set_observer(interface.runtime.self, {});
}

TEST_P(SourceImageEditServiceTest,
       RequeueWithNonEmptyPendingAndAllRejectedCohort) {
  if (!loom_serve_media_image_codec(LOOM_SERVE_MEDIA_IMAGE_FORMAT_PNG)) {
    GTEST_SKIP() << "PNG codec disabled";
  }
  ASSERT_NO_FATAL_FAILURE(CreateV2Model());
  const loom_serve_image_service_options_t options = {
      .name = loom_serve_image_model_name(model_),
      .width = kWidth,
      .height = kHeight,
      .pending_capacity = 8,
      .heartbeat_interval = 0,
  };
  loom_serve_image_service_t* raw_service = nullptr;
  IREE_ASSERT_OK(loom_serve_image_service_allocate(
      host_, loom_serve_image_model_generator(model_), &options, nullptr,
      host_allocator_, &raw_service));
  std::unique_ptr<loom_serve_image_service_t,
                  decltype(&loom_serve_image_service_free)>
      service(raw_service, loom_serve_image_service_free);
  loom_serve_service_t interface = loom_serve_image_http_interface(raw_service);
  Observe(interface);
  auto accept = [&](int client, loom_serve_http_claim_t** connection) {
    const loom_serve_http_request_t* request = nullptr;
    IREE_ASSERT_OK(http_.TakeRequest(client, connection, &request));
    interface.http.accept(interface.http.self, *connection, 0);
  };

  const auto src_rgba = MakeEditSourceRgba(4, 4);
  const auto valid_png = EncodePng(4, 4, src_rgba);
  const auto corrupt_png = CorruptPngIdat(valid_png);

  // Cohort 0 selects both 4x4 edits (tag=16) while the 5x7 T2I request (tag=35)
  // stays queued in pending during BATCHING requeue.
  const int bad_c = SendMultipart(
      "/v1/images/edits",
      {
          {"model", "fixture-image-v2", "", ""},
          {"prompt", "aba", "", ""},
          {"size", "4x4", "", ""},
          {"seed", "1", "", ""},
          {"strength", "0.5", "", ""},
          {"image", BytesToString(corrupt_png), "bad.png", "image/png"},
      });
  const int good_c = SendMultipart(
      "/v1/images/edits",
      {
          {"model", "fixture-image-v2", "", ""},
          {"prompt", "aba", "", ""},
          {"size", "4x4", "", ""},
          {"seed", "1", "", ""},
          {"strength", "0.5", "", ""},
          {"image", BytesToString(valid_png), "good.png", "image/png"},
      });
  const int pending_t2i = Send(
      "POST", "/v1/images/generations",
      R"({"model":"fixture-image-v2","prompt":"aba","size":"7x5","seed":1})");
  loom_serve_http_claim_t* conn_bad = nullptr;
  loom_serve_http_claim_t* conn_good = nullptr;
  loom_serve_http_claim_t* conn_t2i = nullptr;
  ASSERT_NO_FATAL_FAILURE(accept(bad_c, &conn_bad));
  ASSERT_NO_FATAL_FAILURE(accept(good_c, &conn_good));
  ASSERT_NO_FATAL_FAILURE(accept(pending_t2i, &conn_t2i));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return interface.telemetry.counters->rejected == 1u &&
           interface.telemetry.counters->completed == 2u;
  }));
  EXPECT_EQ(Read(bad_c).find("HTTP/1.1 400"), 0u);
  const std::string good_resp = Read(good_c);
  uint32_t w = 0, h = 0;
  std::vector<uint8_t> pix;
  ASSERT_NO_FATAL_FAILURE(DecodeResponsePng(good_resp, &w, &h, &pix));
  EXPECT_EQ(pix, ExpectedEditedRgba(4, 4, src_rgba, nullptr, 0.5f, 1u));
  const std::string t2i_resp = Read(pending_t2i);
  EXPECT_NE(t2i_resp.find("\"b64_json\":\"" + EncodedPixels(3, 1, 7, 5) + "\""),
            std::string::npos);

  // Verify every request emitted image_started at most once across requeue.
  std::map<uint64_t, size_t> started_counts;
  uint64_t cursor = 0;
  const uint64_t head =
      loom_runtime_telemetry_stream_head(interface.telemetry.stream);
  while (cursor < head) {
    loom_runtime_telemetry_record_t record;
    ASSERT_EQ(loom_runtime_telemetry_stream_read(interface.telemetry.stream,
                                                 &cursor, &record),
              LOOM_RUNTIME_TELEMETRY_READ_RECORD);
    if (std::strcmp(record.event->name, "image_started") == 0) {
      ++started_counts[record.request];
    }
  }
  EXPECT_EQ(started_counts.size(), 3u);
  for (const auto& [request_id, count] : started_counts) {
    EXPECT_EQ(count, 1u) << "duplicate image_started for " << request_id;
  }

  // All-items-rejected cohort: both peers fail cleanly and service returns
  // to idle for subsequent work.
  const int bad0 = SendMultipart(
      "/v1/images/edits",
      {
          {"model", "fixture-image-v2", "", ""},
          {"prompt", "aba", "", ""},
          {"size", "4x4", "", ""},
          {"seed", "1", "", ""},
          {"image", BytesToString(corrupt_png), "bad0.png", "image/png"},
      });
  const int bad1 = SendMultipart(
      "/v1/images/edits",
      {
          {"model", "fixture-image-v2", "", ""},
          {"prompt", "aba", "", ""},
          {"size", "4x4", "", ""},
          {"seed", "0", "", ""},
          {"image", BytesToString(corrupt_png), "bad1.png", "image/png"},
      });
  loom_serve_http_claim_t* cb0 = nullptr;
  loom_serve_http_claim_t* cb1 = nullptr;
  ASSERT_NO_FATAL_FAILURE(accept(bad0, &cb0));
  ASSERT_NO_FATAL_FAILURE(accept(bad1, &cb1));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      interface, [&] { return interface.telemetry.counters->rejected == 3u; }));
  EXPECT_EQ(Read(bad0).find("HTTP/1.1 400"), 0u);
  EXPECT_EQ(Read(bad1).find("HTTP/1.1 400"), 0u);
  EXPECT_STREQ(interface.snapshot(interface.runtime.self).phase, "idle");

  const int after_c = SendMultipart(
      "/v1/images/edits",
      {
          {"model", "fixture-image-v2", "", ""},
          {"prompt", "aba", "", ""},
          {"size", "4x4", "", ""},
          {"seed", "1", "", ""},
          {"strength", "0.5", "", ""},
          {"image", BytesToString(valid_png), "after.png", "image/png"},
      });
  loom_serve_http_claim_t* ca = nullptr;
  ASSERT_NO_FATAL_FAILURE(accept(after_c, &ca));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    return interface.telemetry.counters->completed == 3u;
  }));
  EXPECT_EQ(Read(after_c).find("HTTP/1.1 200 OK\r\n"), 0u);
  interface.runtime.vtable->set_observer(interface.runtime.self, {});
}

TEST_P(SourceImageEditServiceTest, RejectsInvalidV2MediaCapabilitiesAtLoad) {
  for (const char* bad_option : {
           R"({"bad_caps_short":true})",
           R"({"bad_caps_version":true})",
           R"({"bad_caps_flags":true})",
           R"({"bad_caps_reserved":true})",
           R"({"bad_caps_zero_limit":true})",
       }) {
    SCOPED_TRACE(bad_option);
    loom_serve_image_model_t* bad_model = nullptr;
    iree_status_t status = TryCreateV2Model(bad_option, &bad_model);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, status);
    EXPECT_EQ(bad_model, nullptr);
  }
}

TEST_P(SourceImageEditServiceTest, PrepareBatchV2RejectsNullInputsOnEditModel) {
  ASSERT_NO_FATAL_FAILURE(CreateV2Model());
  ImageRequest input;
  IREE_ASSERT_OK(input.Initialize(
      iree_make_cstring_view(R"({"prompt":"aba","seed":1})"), kWidth, kHeight));
  loom_service_prepared_request_t prepared = {};
  uint32_t resolved_width = 0;
  uint32_t resolved_height = 0;
  iree_status_t rejection = iree_ok_status();
  IREE_ASSERT_OK(loom_serve_image_model_prepare_request(
      model_, &input.value, &prepared, &resolved_width, &resolved_height,
      &rejection));
  IREE_ASSERT_OK(rejection);
  const iree_host_size_t output_length =
      static_cast<iree_host_size_t>(resolved_width) * resolved_height * 4;
  loom_service_image_prepared_t batch = {};

  iree_status_t null_array_rejection = iree_ok_status();
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_image_model_prepare_batch(
          model_, 1, &prepared, /*inputs=*/nullptr, &output_length, &batch,
          /*out_media_decode_ns=*/nullptr, /*out_item_rejections=*/nullptr,
          &null_array_rejection));
  IREE_ASSERT_OK(null_array_rejection);

  const loom_serve_image_request_t* null_entry[] = {nullptr};
  iree_status_t null_entry_rejection = iree_ok_status();
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_image_model_prepare_batch(
          model_, 1, &prepared, null_entry, &output_length, &batch,
          /*out_media_decode_ns=*/nullptr, /*out_item_rejections=*/nullptr,
          &null_entry_rejection));
  IREE_ASSERT_OK(null_entry_rejection);

  iree_vm_buffer_release(prepared.bytes);
}

TEST_P(SourceImageEditServiceTest,
       PrepareBatchRejectsOverwriteWhileInvocationActive) {
  ASSERT_NO_FATAL_FAILURE(CreateV2Model());
  ImageRequest input;
  IREE_ASSERT_OK(input.Initialize(
      iree_make_cstring_view(R"({"prompt":"aba","seed":1})"), kWidth, kHeight));
  loom_service_prepared_request_t prepared = {};
  uint32_t resolved_width = 0;
  uint32_t resolved_height = 0;
  iree_status_t rejection = iree_ok_status();
  IREE_ASSERT_OK(loom_serve_image_model_prepare_request(
      model_, &input.value, &prepared, &resolved_width, &resolved_height,
      &rejection));
  IREE_ASSERT_OK(rejection);
  const loom_serve_image_request_t* inputs[] = {&input.value};
  const iree_host_size_t output_length =
      static_cast<iree_host_size_t>(resolved_width) * resolved_height * 4;
  loom_service_image_prepared_t first = {};
  IREE_ASSERT_OK(loom_serve_image_model_prepare_batch(
      model_, 1, &prepared, inputs, &output_length, &first,
      /*out_media_decode_ns=*/nullptr, /*out_item_rejections=*/nullptr,
      &rejection));
  IREE_ASSERT_OK(rejection);

  loom_service_image_prepared_t second = {};
  iree_status_t dup_rejection = iree_ok_status();
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_FAILED_PRECONDITION,
      loom_serve_image_model_prepare_batch(
          model_, 1, &prepared, inputs, &output_length, &second,
          /*out_media_decode_ns=*/nullptr, /*out_item_rejections=*/nullptr,
          &dup_rejection));
  IREE_ASSERT_OK(dup_rejection);

  loom_serve_image_model_discard_batch(model_);
  loom_service_image_prepared_t reused = {};
  iree_status_t reused_rejection = iree_ok_status();
  IREE_ASSERT_OK(loom_serve_image_model_prepare_batch(
      model_, 1, &prepared, inputs, &output_length, &reused,
      /*out_media_decode_ns=*/nullptr, /*out_item_rejections=*/nullptr,
      &reused_rejection));
  IREE_ASSERT_OK(reused_rejection);
  loom_serve_image_model_discard_batch(model_);
  iree_vm_buffer_release(prepared.bytes);
}

INSTANTIATE_TEST_SUITE_P(CommandQuanta, SourceImageEditServiceTest,
                         ::testing::Values(0u, 1u));

}  // namespace
