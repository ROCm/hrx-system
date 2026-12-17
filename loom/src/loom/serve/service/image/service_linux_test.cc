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
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "iree/async/proactor.h"
#include "iree/base/status_cc.h"
#include "iree/base/string_view.h"
#include "iree/base/threading/notification.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/vm/buffer.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/testing/device.h"
#include "loom/serve/server/router.h"
#include "loom/serve/service/image/http.h"
#include "loom/serve/service/image/service.h"
#include "loom/serve/telemetry/record.h"
#include "loom/serve/testing/http_harness.h"
#include "loom/serve/transport/http/listener.h"
#include "loom/service/telemetry/lifecycle.h"
#include "loom/service/telemetry/testing.h"

namespace {

using loom_service::testing::History;

using loom_serve::testing::HttpClient;
using loom_serve::testing::HttpHarness;

// Only model math is replaced. Actual HAL queue dependencies, task ownership,
// proactor multi-waits, encoding, TCP and shutdown use the production stack.
struct loom_serve_test_image_gate_t {
  enum { kSubmitted = 1, kDenied = 2, kDiscarded = 4 };

  void Publish(uint32_t event) {
    events.fetch_or(event, std::memory_order_release);
    http->Notify();
  }

  iree_status_t Await(int client, uint32_t event) {
    return http->Await(client, [&] {
      return (events.load(std::memory_order_acquire) & event) != 0;
    });
  }

  // Dependency outcomes observed by the outer test thread without sleeps.
  std::atomic<uint32_t> events{0};
  // Borrowed outer test owner observing dependency and transport readiness.
  HttpHarness* http = nullptr;
  // Optional shared admission slot, mutated only by serialized owner turns.
  bool* occupied = nullptr;
  // Borrowed model execution domain held by an explicit queue dependency.
  loom_runtime_execution_t* execution = nullptr;
  // Borrowed valid RGBA8 result, outliving the joined service.
  uint8_t pixel[4] = {128, 128, 128, 255};
  // Successful completions consumed by the scheduler, read after service join.
  uint32_t completed = 0;
  // Request-selected dependency outcome, published by CPU preparation.
  bool admission_available = true;
  // Unsubmitted payloads discarded on denied admission, read after join.
  uint32_t discarded = 0;
  // One-shot terminal status injected from the serialized owner.
  bool fail_query = false;

  static iree_status_t Admit(
      void* self, loom_runtime_residency_admission_t* out_admission) {
    auto* gate = static_cast<loom_serve_test_image_gate_t*>(self);
    const bool admitted =
        gate->admission_available && (!gate->occupied || !*gate->occupied);
    if (!gate->admission_available) {
      *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY;
    } else if (admitted) {
      *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED;
    } else {
      *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_DEFERRED;
    }
    if (admitted) {
      if (gate->occupied) {
        *gate->occupied = true;
      }
    } else {
      gate->Publish(kDenied);
    }
    return iree_ok_status();
  }
  static iree_status_t Prepare(void* self,
                               const loom_serve_image_request_t* request,
                               loom_service_prepared_request_t* out_prepared,
                               loom_service_input_rejection_t* out_rejection) {
    *out_rejection = {};
    if (request->seed == 2) {
      out_rejection->status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "private image input");
      return iree_ok_status();
    } else if (request->seed == 3) {
      return iree_make_status(IREE_STATUS_ABORTED, "shared preparation failed");
    }
    *out_prepared = {.units = 1, .tag = 17};
    IREE_RETURN_IF_ERROR(iree_vm_buffer_create(16, 8, iree_allocator_system(),
                                               &out_prepared->bytes));
    static_cast<uint8_t*>(iree_vm_buffer_data(out_prepared->bytes))[0] =
        request->seed == 0;
    return iree_ok_status();
  }
  static iree_status_t PrepareBatch(
      void* self, iree_host_size_t count,
      const loom_service_prepared_request_t* requests, const iree_host_size_t*,
      loom_service_image_prepared_t* out_prepared,
      iree_status_t* out_rejection) {
    *out_rejection = iree_ok_status();
    EXPECT_EQ(count, 1u);
    static_cast<loom_serve_test_image_gate_t*>(self)->admission_available =
        static_cast<const uint8_t*>(
            iree_vm_buffer_data(requests[0].bytes))[0] != 0;
    *out_prepared = {.stage = 0, .tag = 17, .input_bytes = 16};
    return iree_ok_status();
  }
  static void DiscardPreparedRequest(void* self) {
    auto* gate = static_cast<loom_serve_test_image_gate_t*>(self);
    ++gate->discarded;
    gate->Publish(kDiscarded);
  }
  static iree_status_t Submit(void* self, loom_serve_image_submit_flags_t flags,
                              loom_runtime_execution_frontier_t* out_frontier,
                              bool* out_complete) {
    auto* gate = static_cast<loom_serve_test_image_gate_t*>(self);
    *out_frontier = loom_runtime_execution_frontier(gate->execution);
    *out_complete = true;
    gate->Publish(kSubmitted);
    return iree_ok_status();
  }
  static iree_const_byte_span_t Complete(void* self) {
    auto* gate = static_cast<loom_serve_test_image_gate_t*>(self);
    ++gate->completed;
    if (gate->occupied) {
      *gate->occupied = false;
    }
    return iree_make_const_byte_span(gate->pixel, sizeof(gate->pixel));
  }
  static iree_status_t QueryStatus(void* self) {
    auto* gate = static_cast<loom_serve_test_image_gate_t*>(self);
    if (!std::exchange(gate->fail_query, false)) {
      return iree_ok_status();
    }
    return iree_make_status(IREE_STATUS_ABORTED, "image query witness");
  }
};

// Native delivery receipt used to prove move-on-accept and independent
// delivery/semantic retirement without involving HTTP carrier storage.
struct ImageConsumerProbe {
  static bool IsOpen(void* self) {
    return static_cast<ImageConsumerProbe*>(self)->open;
  }
  static iree_status_t Encode(const loom_serve_image_request_t*,
                              iree_const_byte_span_t, iree_host_size_t,
                              uint64_t, iree_time_t, loom_service_image_work_t*,
                              iree_string_builder_t* output) {
    return iree_string_builder_append_cstring(output, "probe");
  }
  static iree_status_t End(void* self, loom_serve_image_result_t result,
                           const iree_status_t status, iree_string_view_t,
                           iree_string_builder_t*, bool* out_delivered) {
    auto* probe = static_cast<ImageConsumerProbe*>(self);
    ++probe->ends;
    probe->result = result;
    probe->status = iree::Status(iree_status_clone(status));
    if (probe->fail_delivery) {
      *out_delivered = false;
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "failed receipt");
    }
    *out_delivered = result != LOOM_SERVE_IMAGE_RESULT_CANCELLED;
    return iree_ok_status();
  }
  static void Discard(void* self) {
    ++static_cast<ImageConsumerProbe*>(self)->discards;
  }

  loom_serve_image_consumer_t consumer() {
    static const loom_serve_image_consumer_vtable_t vtable = {
        .is_open = IsOpen,
        .encode = Encode,
        .end = End,
        .discard = Discard,
    };
    return {.self = this, .vtable = &vtable};
  }

  // Owner-visible interest state.
  bool open = true;
  // Inject a failure while accepting the final reply.
  bool fail_delivery = false;
  // Exact discard calls observed by this receipt.
  uint32_t discards = 0;
  // Exact terminal delivery calls observed by this receipt.
  uint32_t ends = 0;
  // Last terminal semantic result.
  loom_serve_image_result_t result = LOOM_SERVE_IMAGE_RESULT_COMPLETED;
  // Caller-owned work result retained past consumer retirement.
  iree::Status status;
};

// Owns every dependency of the router. Fatal assertions leave the outer
// fixture in charge of stop, queue release, join and destruction, in that
// order.
class ImageServiceFixture : public ::testing::Test {
 protected:
  static iree_status_t AllocateGroup(uint32_t worker_count,
                                     iree_host_size_t device_count,
                                     loom_runtime_device_group_t** out_group) {
    *out_group = nullptr;
    loom_runtime_host_t* host = nullptr;
    iree_status_t status = loom_runtime_host_create(
        worker_count, nullptr, nullptr, iree_allocator_system(), &host);
    iree_hal_driver_t* driver = nullptr;
    if (iree_status_is_ok(status)) {
      status = loom_runtime_test_driver_acquire(host, &driver);
    }
    const auto uri = loom_runtime_test_device()->device_uri;
    const loom_runtime_device_options_t options[] = {
        {.driver = driver, .uri = uri, .name = IREE_SV("first")},
        {.driver = driver, .uri = uri, .name = IREE_SV("second")}};
    if (iree_status_is_ok(status)) {
      status = loom_runtime_device_group_allocate(
          host, device_count, options, iree_allocator_system(), out_group);
    }
    const loom_runtime_pool_options_t pool_options = {};
    for (iree_host_size_t i = 0; i < device_count && iree_status_is_ok(status);
         ++i) {
      loom_runtime_pool_t* pool = nullptr;
      status = loom_runtime_device_group_create_pool(
          *out_group, {options[i].name, UINT64_C(1) << i}, &pool_options,
          &pool);
    }
    iree_hal_driver_release(driver);
    loom_runtime_host_release(host);
    return status;
  }

  void Initialize(loom_runtime_device_group_t* group) {
    group_ = group;
    host_ = loom_runtime_device_host(loom_runtime_device_group_at(group_, 0));
    service_allocator_ = {this, ServiceAllocatorControl};
    for (iree_host_size_t i = 0; i < loom_runtime_device_group_count(group_);
         ++i) {
      IREE_ASSERT_OK(loom_runtime_device_create_execution(
          loom_runtime_device_group_at(group_, i),
          loom_runtime_device_group_pool_at(group_, i), &executions_[i]));
    }
    auto* device = loom_runtime_device_group_at(group_, 0);
    IREE_ASSERT_OK(iree_hal_semaphore_create(
        loom_runtime_device_handle(device), IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
        0, IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &predecessor_));
    uint64_t held = 1;
    IREE_ASSERT_OK(loom_runtime_execution_barrier(executions_[0],
                                                  {1, &predecessor_, &held}));
    const auto transport_options = loom_serve_http_server_options_default();
    IREE_ASSERT_OK(loom_serve_http_server_allocate(
        loom_runtime_host_proactor_pool(host_), &transport_options,
        host_allocator_, &server_));
    auto listener_options = loom_serve_http_listener_options_default();
    listener_options.address = IREE_SV("127.0.0.1:0");
    IREE_ASSERT_OK(loom_serve_http_listener_allocate(
        server_, &listener_options, {this, ListenerAllocatorControl},
        &listener_));
    IREE_ASSERT_OK(http_.Initialize(server_, listener_));
  }

  void TearDown() override {
    if (server_) {
      loom_serve_http_server_request_stop(server_);
    }
    ReleaseDependency();
    if (http_.joinable()) {
      ExpectCompletion(http_.Join());
    }
    RetireImages();
    IREE_EXPECT_OK(loom_serve_http_listener_free(listener_));
    loom_serve_http_server_free(server_);
    for (auto* execution : executions_) {
      if (execution) {
        ExpectCompletion(loom_runtime_execution_drain(execution));
        loom_runtime_execution_release(execution);
      }
    }
    iree_hal_semaphore_release(predecessor_);
    for (iree_host_size_t i = 0;
         i < loom_runtime_device_group_pool_count(group_); ++i) {
      IREE_EXPECT_OK(loom_runtime_pool_trim(
          loom_runtime_device_group_pool_at(group_, i), 0));
    }
  }

  void ReleaseDependency(bool fail = false) {
    if (!predecessor_ || dependency_released_) {
      return;
    }
    dependency_released_ = true;
    device_failed_ = fail;
    if (fail) {
      iree_hal_semaphore_fail(
          predecessor_,
          iree_make_status(IREE_STATUS_ABORTED, "device witness"));
    } else {
      IREE_EXPECT_OK(iree_hal_semaphore_signal(predecessor_, 1, nullptr));
    }
  }

  void ExpectCompletion(iree_status_t status) {
    if (device_failed_) {
      IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED, status);
    } else {
      IREE_EXPECT_OK(status);
    }
  }

  void AddImage(
      size_t index, iree_string_view_t name, iree_duration_t heartbeat_interval,
      loom_service_history_mode_t history_mode = LOOM_SERVICE_HISTORY_DEFAULT,
      loom_runtime_telemetry_stream_t* stream = nullptr) {
    gates_[index].http = &http_;
    const loom_serve_image_generator_t generator = {
        .self = &gates_[index],
        .batch_limit = 1,
        .prepare = loom_serve_test_image_gate_t::Prepare,
        .prepare_batch = loom_serve_test_image_gate_t::PrepareBatch,
        .set_observer = [](void*, loom_runtime_wake_callback_t) {},
        .advance_batch =
            [](void*, loom_service_specialization_flags_t,
               loom_service_specialization_result_t* out_result) {
              *out_result = {
                  .complete = true,
                  .rejection = iree_ok_status(),
              };
              return iree_ok_status();
            },
        .discard_batch = loom_serve_test_image_gate_t::DiscardPreparedRequest,
        .try_admit = loom_serve_test_image_gate_t::Admit,
        .submit = loom_serve_test_image_gate_t::Submit,
        .complete = loom_serve_test_image_gate_t::Complete,
        .query_status = loom_serve_test_image_gate_t::QueryStatus,
    };
    const loom_serve_image_service_options_t options = {
        .name = name,
        .width = 1,
        .height = 1,
        .pending_capacity = 1,
        .heartbeat_interval = heartbeat_interval,
        .history_mode = history_mode,
        .diagnostic_sink =
            loom_service::testing::CollectDiagnostics(&diagnostics_),
    };
    IREE_ASSERT_OK(loom_serve_image_service_allocate(host_, generator, &options,
                                                     stream, service_allocator_,
                                                     &images_[index]));
    services_[index] = loom_serve_image_http_interface(images_[index]);
  }

  void Start(size_t count, iree_host_size_t request_quota) {
    http_.Start([this, count, request_quota]() -> iree_status_t {
      loom_serve_registry_t* registry = nullptr;
      IREE_RETURN_IF_ERROR(loom_serve_registry_allocate(
          count, services_, 0, {}, host_allocator_, &registry));
      iree_status_t status = loom_serve_router_run(
          loom_runtime_host_executor(host_), server_, registry,
          {.request_quota = request_quota, .holding_capacity = 8},
          host_allocator_);
      return iree_status_join(status, loom_serve_registry_free(registry));
    });
  }

  void RetireImages() {
    for (auto*& image : images_) {
      loom_serve_image_service_free(std::exchange(image, nullptr));
    }
  }

  iree_status_t SendImage(const std::string& model, uint64_t seed,
                          HttpClient* out_client) {
    const std::string body =
        "{\"model\":\"" + model +
        "\",\"prompt\":\"heartbeat witness\",\"seed\":" + std::to_string(seed) +
        "}";
    return http_.Send(
        "POST /v1/images/generations HTTP/1.1\r\nHost: local\r\n"
        "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body,
        out_client->put());
  }

  iree_status_t Get(const std::string& target, std::string* out_response) {
    HttpClient client;
    IREE_RETURN_IF_ERROR(http_.Send(
        "GET " + target +
            " HTTP/1.1\r\nHost: local\r\nX-Loom-Model: image-witness\r\n\r\n",
        client.put()));
    return http_.Read(client.release(), false, out_response);
  }

  iree_status_t WaitGeneratingHeartbeat(int client, std::string* out_record) {
    for (;;) {
      loom_runtime_telemetry_record_t value;
      if (loom_runtime_telemetry_stream_read(services_[0].telemetry.stream,
                                             &cursor_, &value) ==
          LOOM_RUNTIME_TELEMETRY_READ_RECORD) {
        iree_string_builder_t output;
        iree_string_builder_initialize(host_allocator_, &output);
        iree_status_t status =
            loom_serve_telemetry_record_format(cursor_ - 1, &value, &output);
        const auto view = iree_string_builder_view(&output);
        const std::string record(view.data, view.size);
        iree_string_builder_deinitialize(&output);
        IREE_RETURN_IF_ERROR(status);
        if (record.find("\"event\":\"snapshot\"") != std::string::npos &&
            record.find("\"phase\":\"generating\"") != std::string::npos) {
          *out_record = record;
          return iree_ok_status();
        }
      }
      IREE_RETURN_IF_ERROR(http_.CheckPending(client));
      // Heartbeats recur while the device dependency is held, so a ring gap
      // cannot lose the only notification. One-time events cannot serve as
      // readiness gates on this overwriting stream. Observe socket and owner
      // failure on every poll.
      std::this_thread::yield();
    }
  }

  size_t GeneratedEvents(size_t index) {
    // Periodic records are disabled for the admission cases, so their whole
    // request history fits. Read through the actual live cursor protocol.
    const auto* stream = services_[index].telemetry.stream;
    const uint64_t head = loom_runtime_telemetry_stream_head(stream);
    uint64_t cursor = 0;
    size_t count = 0;
    while (cursor < head) {
      loom_runtime_telemetry_record_t record;
      const auto result =
          loom_runtime_telemetry_stream_read(stream, &cursor, &record);
      EXPECT_EQ(result, LOOM_RUNTIME_TELEMETRY_READ_RECORD);
      if (result != LOOM_RUNTIME_TELEMETRY_READ_RECORD) {
        break;
      }
      count += std::string(record.event->name) == "image_generated";
    }
    return count;
  }

  static iree_status_t ListenerAllocatorControl(
      void* self, iree_allocator_command_t command, const void* parameters,
      void** inout_pointer) {
    auto* fixture = static_cast<ImageServiceFixture*>(self);
    if (command != IREE_ALLOCATOR_COMMAND_FREE &&
        fixture->fail_listener_allocations_.load()) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "image receive allocation witness");
    }
    return fixture->host_allocator_.ctl(fixture->host_allocator_.self, command,
                                        parameters, inout_pointer);
  }

  static iree_status_t ServiceAllocatorControl(void* self,
                                               iree_allocator_command_t command,
                                               const void* parameters,
                                               void** inout_pointer) {
    auto* fixture = static_cast<ImageServiceFixture*>(self);
    if (command != IREE_ALLOCATOR_COMMAND_FREE &&
        fixture->fail_next_service_allocation_.exchange(false)) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "image response allocation witness");
    }
    return fixture->host_allocator_.ctl(fixture->host_allocator_.self, command,
                                        parameters, inout_pointer);
  }

  // Allocator shared by every fixture-owned production object.
  const iree_allocator_t host_allocator_ = iree_allocator_system();
  // Service allocator with one explicitly armed response-allocation failure.
  iree_allocator_t service_allocator_ = {};
  // Borrowed suite CPU executor and asynchronous I/O infrastructure.
  loom_runtime_host_t* host_ = nullptr;
  // Borrowed suite group, optionally with a second independent placement.
  loom_runtime_device_group_t* group_ = nullptr;
  // Independently drained execution timelines; the second may be absent.
  loom_runtime_execution_t* executions_[2] = {};
  // Explicitly held device predecessor, released before teardown joins work.
  iree_hal_semaphore_t* predecessor_ = nullptr;
  // The predecessor was signaled or failed exactly once.
  bool dependency_released_ = false;
  // A deliberate device failure is expected from router and execution drain.
  bool device_failed_ = false;
  // Production HTTP owner, alive through service and listener retirement.
  loom_serve_http_server_t* server_ = nullptr;
  // Production loopback listener with a fault-injectable receive allocator.
  loom_serve_http_listener_t* listener_ = nullptr;
  // Dependency, socket and owner observation, joined before freeing services.
  HttpHarness http_;
  // Rejects new receives after listener startup; freeing remains available.
  std::atomic<bool> fail_listener_allocations_{false};
  // The next non-free image service allocation fails exactly once.
  std::atomic<bool> fail_next_service_allocation_{false};
  // Admission capacity mutated only by the serialized router owner.
  bool occupied_ = false;
  // Model dependencies, alive until the services and executor retire.
  loom_serve_test_image_gate_t gates_[2];
  // Production services kept alive until all telemetry readers finish.
  loom_serve_image_service_t* images_[2] = {};
  // Borrowed registry interfaces, valid until RetireImages.
  loom_serve_service_t services_[2] = {};
  // Written by the serialized owner and read after retirement.
  std::vector<loom_service::testing::RequestDiagnostic> diagnostics_;
  // Independent reader position for heartbeat and shutdown evidence.
  uint64_t cursor_ = 0;
};

template <uint32_t WorkerCount, iree_host_size_t DeviceCount>
class SharedImageServiceFixture : public ImageServiceFixture {
 protected:
  static void SetUpTestSuite() {
    IREE_ASSERT_OK(AllocateGroup(WorkerCount, DeviceCount, &shared_group_));
  }

  static void TearDownTestSuite() {
    IREE_EXPECT_OK(loom_runtime_device_group_free(shared_group_));
    shared_group_ = nullptr;
  }

  void InitializeSharedGroup() {
    ASSERT_NO_FATAL_FAILURE(Initialize(shared_group_));
  }

 private:
  // One physical device topology shared by every case in the concrete suite.
  inline static loom_runtime_device_group_t* shared_group_ = nullptr;
};

enum class CompletionMode { kResponse, kShutdown, kDeviceFailure };

template <uint32_t WorkerCount>
class ImageServiceTestBase : public SharedImageServiceFixture<WorkerCount, 1> {
 protected:
  using ImageServiceFixture::device_failed_;
  using ImageServiceFixture::ExpectCompletion;
  using ImageServiceFixture::fail_listener_allocations_;
  using ImageServiceFixture::gates_;
  using ImageServiceFixture::Get;
  using ImageServiceFixture::http_;
  using ImageServiceFixture::ReleaseDependency;
  using ImageServiceFixture::SendImage;
  using ImageServiceFixture::server_;
  using ImageServiceFixture::services_;
  using ImageServiceFixture::WaitGeneratingHeartbeat;

  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(this->InitializeSharedGroup());
    this->gates_[0].execution = this->executions_[0];
    ASSERT_NO_FATAL_FAILURE(
        this->AddImage(0, IREE_SV("image-witness"), 1000000));
    this->Start(1, 1);
  }

  static void ExpectPositiveAge(const std::string& response, const char* key,
                                const char* delimiters) {
    const auto offset = response.find(key);
    ASSERT_NE(offset, std::string::npos);
    const auto start = offset + strlen(key);
    const auto end = response.find_first_of(delimiters, start);
    ASSERT_NE(end, std::string::npos);
    double seconds = 0.0;
    ASSERT_TRUE(iree_string_view_atod_in_range(
        iree_make_string_view(response.data() + start, end - start), &seconds));
    EXPECT_TRUE(std::isfinite(seconds));
    EXPECT_GT(seconds, 0.0);
  }

  void ExerciseCompletion(CompletionMode mode) {
    std::string response;
    // Denial follows preparation but precedes the held device frontier.
    HttpClient denied;
    IREE_ASSERT_OK(SendImage("image-witness", 1, &denied));
    IREE_ASSERT_OK(http_.Read(denied.release(), false, &response));
    ASSERT_EQ(response.find("HTTP/1.1 503"), 0u);

    HttpClient client;
    IREE_ASSERT_OK(SendImage("image-witness", 0, &client));
    IREE_ASSERT_OK(WaitGeneratingHeartbeat(client.get(), &response));
    EXPECT_NE(response.find("\"request\":2"), std::string::npos);
    EXPECT_NE(response.find("\"completed\":0"), std::string::npos);

    for (const std::string target :
         {"/healthz", "/readyz", "/v1/status", "/metrics", "/v1/requests",
          "/v1/sessions"}) {
      IREE_ASSERT_OK(Get(target, &response));
      if (target == "/v1/status") {
        EXPECT_NE(
            response.find(
                R"("input_modalities":["text"],"output_modalities":["image"],"loom":{"kind":"image","endpoint":"/v1/images/generations","tokenize":false)"),
            std::string::npos)
            << response;
        EXPECT_NE(
            response.find(
                R"("status":{"phase":"generating","queued_requests":0,"active_requests":1,"oldest_queued_age_seconds":0.000000000,"oldest_active_age_seconds":)"),
            std::string::npos)
            << response;
        ExpectPositiveAge(response, "\"oldest_active_age_seconds\":", ",}");
      } else if (target == "/v1/requests") {
        EXPECT_EQ(response.find("HTTP/1.1 200"), 0u);
        EXPECT_NE(
            response.find(
                R"("data":[{"id":2,"phase":"generating","session":null,)"),
            std::string::npos)
            << response;
        EXPECT_NE(response.find(R"("next_offset":null)"), std::string::npos);
        EXPECT_EQ(response.find("heartbeat witness"), std::string::npos);
      } else if (target == "/v1/sessions") {
        EXPECT_EQ(response.find("HTTP/1.1 501"), 0u);
      } else if (target == "/metrics") {
        EXPECT_NE(response.find("loom_serve_model_active_requests{"
                                "model=\"image-witness\",kind=\"image\"} 1\n"),
                  std::string::npos);
        EXPECT_NE(
            response.find("loom_serve_model_phase{model=\"image-witness\","
                          "kind=\"image\",phase=\"generating\"} 1\n"),
            std::string::npos);
        ExpectPositiveAge(response,
                          "loom_serve_model_oldest_active_age_seconds{model="
                          "\"image-witness\","
                          "kind=\"image\"} ",
                          "\n");
      } else {
        EXPECT_NE(response.find("\"status\":\"ready\""), std::string::npos);
      }
    }

    if (mode == CompletionMode::kShutdown) {
      loom_serve_http_server_request_stop(server_);
      // Shutdown detaches the HTTP owner before draining device borrowers.
      // Socket closure remains observable even if telemetry records wrap.
      IREE_ASSERT_OK(http_.Read(client.release(), true, &response));
      EXPECT_TRUE(response.empty());
    }
    ReleaseDependency(mode == CompletionMode::kDeviceFailure);
    if (mode == CompletionMode::kResponse) {
      IREE_ASSERT_OK(http_.Read(client.release(), false, &response));
      EXPECT_NE(response.find("200 OK"), std::string::npos);
      EXPECT_NE(response.find("\"b64_json\":\"iVBOR"), std::string::npos);
      loom_serve_http_server_request_stop(server_);
    }
    ExpectCompletion(http_.Join());
    if (mode == CompletionMode::kDeviceFailure) {
      // Finish relinquishes the service claim before accepted sends drain.
      // Join the expected owner failure before waiting for transport readiness.
      IREE_ASSERT_OK(http_.Read(client.release(), false, &response));
      EXPECT_EQ(response.find("HTTP/1.1 500"), 0u) << response;
      EXPECT_NE(response.find(R"("type":"loom_execution_error")"),
                std::string::npos);
    }
    const auto counters = *services_[0].telemetry.counters;
    EXPECT_EQ(counters.requests, 2u);
    EXPECT_EQ(counters.rejected, 1u);
    EXPECT_EQ(counters.completed, mode == CompletionMode::kResponse ? 1u : 0u);
    EXPECT_EQ(counters.cancelled, mode == CompletionMode::kShutdown ? 1u : 0u);
    EXPECT_EQ(counters.failed, device_failed_ ? 1u : 0u);
    EXPECT_EQ(counters.batches, device_failed_ ? 0u : 1u);
    EXPECT_EQ(counters.input_tokens + counters.output_tokens, 0u);
    EXPECT_EQ(gates_[0].completed, device_failed_ ? 0u : 1u);
    EXPECT_EQ(gates_[0].discarded, 1u);
  }
};

class ImageServiceTest : public ImageServiceTestBase<1> {};

class ImageParallelServiceTest : public ImageServiceTestBase<4> {};

TEST_F(ImageServiceTest, ResponseAndHeartbeatStayLiveDuringDeviceWait) {
  ExerciseCompletion(CompletionMode::kResponse);
}

TEST_F(ImageServiceTest, ShutdownAndHeartbeatStayLiveDuringDeviceWait) {
  ExerciseCompletion(CompletionMode::kShutdown);
}

TEST_F(ImageServiceTest, DeviceFailureAndHeartbeatStayLiveDuringDeviceWait) {
  ExerciseCompletion(CompletionMode::kDeviceFailure);
}

TEST_F(ImageServiceTest,
       ResponseAllocationFailureDoesNotStopQueuedOrSubsequentRequests) {
  HttpClient failed;
  IREE_ASSERT_OK(SendImage("image-witness", 0, &failed));
  IREE_ASSERT_OK(
      gates_[0].Await(failed.get(), loom_serve_test_image_gate_t::kSubmitted));

  HttpClient queued;
  IREE_ASSERT_OK(SendImage("image-witness", 0, &queued));
  std::string response;
  do {
    IREE_ASSERT_OK(Get("/v1/status", &response));
    ASSERT_EQ(response.find("HTTP/1.1 200"), 0u) << response;
  } while (response.find("\"queued_requests\":1") == std::string::npos);

  HttpClient full;
  IREE_ASSERT_OK(SendImage("image-witness", 0, &full));
  IREE_ASSERT_OK(http_.Read(full.release(), false, &response));
  EXPECT_EQ(response.find("HTTP/1.1 503"), 0u);
  EXPECT_NE(response.find("image admission queue is full"), std::string::npos);

  fail_next_service_allocation_.store(true);
  ReleaseDependency();
  IREE_ASSERT_OK(http_.Read(failed.release(), false, &response));
  EXPECT_EQ(response.find("HTTP/1.1 503"), 0u) << response;
  EXPECT_NE(response.find("image encoding failed"), std::string::npos)
      << response;
  EXPECT_EQ(response.find("image response allocation witness"),
            std::string::npos);
  IREE_ASSERT_OK(http_.Read(queued.release(), false, &response));
  EXPECT_NE(response.find("\"b64_json\":\"iVBOR"), std::string::npos)
      << response;

  HttpClient subsequent;
  IREE_ASSERT_OK(SendImage("image-witness", 0, &subsequent));
  IREE_ASSERT_OK(http_.Read(subsequent.release(), false, &response));
  EXPECT_NE(response.find("\"b64_json\":\"iVBOR"), std::string::npos)
      << response;

  loom_serve_http_server_request_stop(server_);
  IREE_ASSERT_OK(http_.Join());
  const auto counters = *services_[0].telemetry.counters;
  EXPECT_EQ(counters.requests, 4u);
  EXPECT_EQ(counters.rejected, 1u);
  ASSERT_EQ(diagnostics_.size(), 1u);
  EXPECT_EQ(diagnostics_[0].request, 1u);
  EXPECT_NE(
      diagnostics_[0].work_status.find("image response allocation witness"),
      std::string::npos);
  EXPECT_EQ(diagnostics_[0].delivery, LOOM_SERVICE_DELIVERY_ACCEPTED);
  EXPECT_EQ(counters.completed, 2u);
  EXPECT_EQ(counters.failed, 1u);
  EXPECT_EQ(counters.batches, 3u);
  EXPECT_EQ(gates_[0].completed, 3u);
}

TEST_F(ImageServiceTest, TransportFailureReleasesHeldDeviceDependency) {
  fail_listener_allocations_.store(true);
  ::testing::TestPartResultArray failures;
  {
    ::testing::ScopedFakeTestPartResultReporter reporter(
        ::testing::ScopedFakeTestPartResultReporter::
            INTERCEPT_ONLY_CURRENT_THREAD,
        &failures);
    ExerciseCompletion(CompletionMode::kResponse);
  }
  ASSERT_EQ(failures.size(), 1);
  EXPECT_TRUE(failures.GetTestPartResult(0).fatally_failed());
  EXPECT_NE(std::string(failures.GetTestPartResult(0).message())
                .find("HTTP transport: RESOURCE_EXHAUSTED"),
            std::string::npos);
  EXPECT_TRUE(http_.failed());
  EXPECT_EQ(gates_[0].events.load() & loom_serve_test_image_gate_t::kSubmitted,
            0u);
}

TEST_F(ImageServiceTest, TransportFailureTerminatesHeartbeatWait) {
  fail_listener_allocations_.store(true);
  ::testing::TestPartResultArray failures;
  {
    ::testing::ScopedFakeTestPartResultReporter reporter(
        ::testing::ScopedFakeTestPartResultReporter::
            INTERCEPT_ONLY_CURRENT_THREAD,
        &failures);
    [&] {
      HttpClient client;
      IREE_ASSERT_OK(SendImage("image-witness", 0, &client));
      std::string record;
      IREE_ASSERT_OK(WaitGeneratingHeartbeat(client.get(), &record));
    }();
  }
  ASSERT_EQ(failures.size(), 1);
  EXPECT_TRUE(failures.GetTestPartResult(0).fatally_failed());
  EXPECT_NE(std::string(failures.GetTestPartResult(0).message())
                .find("HTTP transport: RESOURCE_EXHAUSTED"),
            std::string::npos);
  EXPECT_TRUE(http_.failed());
  EXPECT_EQ(gates_[0].events.load() & loom_serve_test_image_gate_t::kSubmitted,
            0u);
}

TEST_F(ImageParallelServiceTest, ResponseCompletesWithFourWorkers) {
  ExerciseCompletion(CompletionMode::kResponse);
}

class ImageNativeOwnershipTest : public SharedImageServiceFixture<1, 1>,
                                 public ::testing::WithParamInterface<History> {
 protected:
  void SetUp() override {
    iree_notification_initialize(&notification_);
    ASSERT_NO_FATAL_FAILURE(InitializeSharedGroup());
    gates_[0].execution = executions_[0];
    loom_service_history_mode_t mode;
    IREE_ASSERT_OK(loom_service::testing::ConfigureHistory(
        GetParam(), iree_allocator_system(), &mode, &history_));
    ASSERT_NO_FATAL_FAILURE(
        AddImage(0, IREE_SV("image-native"), 0, mode, history_));
    const loom_runtime_wake_callback_t observer = {
        [](void* self) {
          iree_notification_post(static_cast<iree_notification_t*>(self),
                                 IREE_ALL_WAITERS);
        },
        &notification_};
    loom_runtime_device_group_set_observer(group_, observer);
    services_[0].runtime.vtable->set_observer(services_[0].runtime.self,
                                              observer);
  }

  void TearDown() override {
    ReleaseDependency();
    while (
        services_[0].runtime.vtable->has_requests(services_[0].runtime.self) ||
        services_[0].runtime.vtable->is_pending(services_[0].runtime.self)) {
      const auto ticket = iree_notification_prepare_wait(&notification_);
      bool progress = false;
      iree_status_t status =
          Advance(LOOM_RUNTIME_SERVICE_FLAG_STOPPING, &progress);
      const bool pending =
          services_[0].runtime.vtable->has_requests(
              services_[0].runtime.self) ||
          services_[0].runtime.vtable->is_pending(services_[0].runtime.self);
      if (!iree_status_is_ok(status) || !pending || progress) {
        iree_notification_cancel_wait(&notification_);
      } else {
        iree_notification_commit_wait(&notification_, ticket,
                                      IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      }
      if (!iree_status_is_ok(status)) {
        IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED, status);
      }
    }
    services_[0].runtime.vtable->set_observer(services_[0].runtime.self, {});
    loom_runtime_device_group_set_observer(group_, {});
    loom_service::testing::CheckHistory(GetParam(), history_,
                                        services_[0].telemetry.stream);
    ImageServiceFixture::TearDown();
    loom_runtime_telemetry_stream_free(history_);
    iree_notification_deinitialize(&notification_);
  }

  iree_status_t Advance(loom_runtime_service_flags_t flags = 0,
                        bool* out_progress = nullptr) {
    IREE_RETURN_IF_ERROR(loom_runtime_device_group_advance(group_));
    bool progress = false;
    return services_[0].runtime.vtable->advance(
        services_[0].runtime.self, flags,
        out_progress ? out_progress : &progress);
  }

  template <typename Predicate>
  iree_status_t AdvanceUntil(Predicate ready) {
    iree_status_t status = iree_ok_status();
    while (iree_status_is_ok(status) && !ready()) {
      const auto ticket = iree_notification_prepare_wait(&notification_);
      bool progress = false;
      status = Advance(0, &progress);
      if (!iree_status_is_ok(status) || progress || ready()) {
        iree_notification_cancel_wait(&notification_);
      } else {
        iree_notification_commit_wait(&notification_, ticket,
                                      IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      }
    }
    return status;
  }

  void ParseRequest(loom_serve_image_request_t* out_request) {
    const auto options = loom_serve_image_service_request_options(images_[0]);
    IREE_ASSERT_OK(
        loom_serve_image_http_parse(
            IREE_SV(R"({"model":"image-native","prompt":"ownership"})"),
            &options, out_request)
            .status);
  }

  void Submit(ImageConsumerProbe* probe) {
    loom_serve_image_request_t request = {};
    ASSERT_NO_FATAL_FAILURE(ParseRequest(&request));
    auto consumer = probe->consumer();
    bool accepted = false;
    IREE_ASSERT_OK(loom_serve_image_service_try_accept(
        images_[0], &request, iree_time_now(), &consumer, &accepted));
    ASSERT_TRUE(accepted);
    IREE_ASSERT_OK(AdvanceUntil([&] {
      return (gates_[0].events.load(std::memory_order_acquire) &
              loom_serve_test_image_gate_t::kSubmitted) != 0;
    }));
    EXPECT_STREQ(services_[0].snapshot(services_[0].runtime.self).phase,
                 "generating");
  }

  void CheckFailedStop(bool fail_work, bool fail_delivery) {
    ImageConsumerProbe probe = {.fail_delivery = fail_delivery};
    ASSERT_NO_FATAL_FAILURE(Submit(&probe));
    if (fail_work) {
      gates_[0].fail_query = true;
      IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED, Advance());
    } else {
      IREE_ASSERT_OK(Advance(LOOM_RUNTIME_SERVICE_FLAG_STOPPING));
    }
    const auto& service = services_[0];
    EXPECT_EQ(probe.ends, 1u);
    EXPECT_EQ(probe.result, fail_work
                                ? LOOM_SERVE_IMAGE_RESULT_GENERATION_FAILED
                                : LOOM_SERVE_IMAGE_RESULT_CANCELLED);
    EXPECT_EQ(service.snapshot(service.runtime.self).active_requests, 1u);
    EXPECT_EQ(service.telemetry.counters->failed, 0u);
    EXPECT_TRUE(diagnostics_.empty());
    ReleaseDependency();
    IREE_ASSERT_OK(AdvanceUntil([&] {
      return !service.runtime.vtable->is_pending(service.runtime.self) &&
             !service.runtime.vtable->has_requests(service.runtime.self);
    }));
    EXPECT_EQ(gates_[0].completed, 1u);
    EXPECT_EQ(probe.ends, 1u);
    EXPECT_EQ(probe.discards, 0u);
    EXPECT_EQ(service.telemetry.counters->failed, 1u);
    EXPECT_EQ(service.telemetry.counters->cancelled, 0u);
    ASSERT_EQ(diagnostics_.size(), 1u);
    const auto& diagnostic = diagnostics_[0];
    EXPECT_EQ(diagnostic.model, "image-native");
    EXPECT_EQ(diagnostic.work_status, probe.status.ToString());
    EXPECT_EQ(diagnostic.work, fail_work ? LOOM_SERVICE_WORK_FAILED
                                         : LOOM_SERVICE_WORK_CANCELLED);
    EXPECT_EQ(diagnostic.delivery, fail_delivery
                                       ? LOOM_SERVICE_DELIVERY_FAILED
                                       : LOOM_SERVICE_DELIVERY_ACCEPTED);
    EXPECT_EQ(diagnostic.delivery_is_primary(), !fail_work);
    if (fail_delivery) {
      EXPECT_NE(diagnostic.delivery_status.find("failed receipt"),
                std::string::npos);
    }
    EXPECT_EQ(
        loom_service::testing::SampleCount(
            service.telemetry.latency->outcomes[LOOM_SERVICE_TELEMETRY_FAILED]),
        1u);
    if (GetParam() == History::kPrivate || GetParam() == History::kBorrowed) {
      std::vector<uint64_t> causes;
      if (fail_work) {
        causes.push_back(IREE_STATUS_ABORTED);
      }
      if (fail_delivery) {
        causes.push_back(IREE_STATUS_RESOURCE_EXHAUSTED);
      }
      loom_service::testing::ExpectRequestHistory(
          service.telemetry.stream, 1, LOOM_SERVICE_TELEMETRY_FAILED,
          fail_work ? IREE_STATUS_ABORTED : IREE_STATUS_RESOURCE_EXHAUSTED,
          causes);
    }
  }

  // Registration-owned events retained until after service teardown.
  loom_runtime_telemetry_stream_t* history_ = nullptr;
  // Native owner wake joined before fixture resources retire.
  iree_notification_t notification_;
};

TEST_P(ImageNativeOwnershipTest,
       NativeProjectionAndPressurePreserveCallerOwnership) {
  const auto native = loom_serve_image_service_interface(images_[0]);
  EXPECT_EQ(native.http.accept, nullptr);
  EXPECT_EQ(native.http.endpoint, nullptr);
  EXPECT_EQ(native.runtime.self, services_[0].runtime.self);
  EXPECT_NE(services_[0].http.accept, nullptr);
  EXPECT_NE(services_[0].http.endpoint, nullptr);

  std::array<loom_serve_image_request_t, 2> accepted_requests = {};
  std::array<ImageConsumerProbe, 2> accepted_probes;
  for (size_t i = 0; i < accepted_requests.size(); ++i) {
    ASSERT_NO_FATAL_FAILURE(ParseRequest(&accepted_requests[i]));
    auto consumer = accepted_probes[i].consumer();
    bool accepted = false;
    IREE_ASSERT_OK(loom_serve_image_service_try_accept(
        images_[0], &accepted_requests[i], iree_time_now(), &consumer,
        &accepted));
    EXPECT_TRUE(accepted);
    EXPECT_EQ(accepted_requests[i].prompt.buffer, nullptr);
    EXPECT_EQ(consumer.vtable, nullptr);
  }

  loom_serve_image_request_t pressure_request = {};
  ASSERT_NO_FATAL_FAILURE(ParseRequest(&pressure_request));
  const auto prompt = iree_string_builder_view(&pressure_request.prompt);
  const std::string expected_prompt(prompt.data, prompt.size);
  ImageConsumerProbe pressure_probe;
  auto pressure_consumer = pressure_probe.consumer();
  bool accepted = true;
  IREE_ASSERT_OK(loom_serve_image_service_try_accept(
      images_[0], &pressure_request, iree_time_now(), &pressure_consumer,
      &accepted));
  EXPECT_FALSE(accepted);
  EXPECT_EQ(
      std::string(iree_string_builder_view(&pressure_request.prompt).data,
                  iree_string_builder_view(&pressure_request.prompt).size),
      expected_prompt);
  EXPECT_NE(pressure_consumer.vtable, nullptr);
  pressure_consumer.vtable->discard(pressure_consumer.self);
  pressure_consumer = {};
  loom_serve_image_request_deinitialize(&pressure_request);
  EXPECT_EQ(pressure_probe.discards, 1u);

  IREE_ASSERT_OK(Advance(LOOM_RUNTIME_SERVICE_FLAG_STOPPING));
  EXPECT_FALSE(native.runtime.vtable->has_requests(native.runtime.self));
  EXPECT_FALSE(native.runtime.vtable->is_pending(native.runtime.self));
  EXPECT_EQ(native.telemetry.counters->requests, 2u);
  EXPECT_EQ(native.telemetry.counters->cancelled, 2u);
  for (const auto& probe : accepted_probes) {
    EXPECT_EQ(probe.ends, 1u);
    EXPECT_EQ(probe.result, LOOM_SERVE_IMAGE_RESULT_CANCELLED);
    EXPECT_TRUE(probe.status.ok());
  }
  EXPECT_TRUE(diagnostics_.empty());
}

TEST_P(ImageNativeOwnershipTest, FailedStopReplySurvivesDeviceRetirement) {
  CheckFailedStop(/*fail_work=*/false, /*fail_delivery=*/true);
}

TEST_P(ImageNativeOwnershipTest, WorkFailureRemainsPrimaryAfterFailedReply) {
  CheckFailedStop(/*fail_work=*/true, /*fail_delivery=*/true);
}

TEST_P(ImageNativeOwnershipTest, AcceptedFailureSurvivesDeviceRetirement) {
  CheckFailedStop(/*fail_work=*/true, /*fail_delivery=*/false);
}

TEST_P(ImageNativeOwnershipTest, DeviceErrorDuringDrainKeepsTheSentCause) {
  ImageConsumerProbe probe;
  ASSERT_NO_FATAL_FAILURE(Submit(&probe));
  gates_[0].fail_query = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED, Advance());
  ASSERT_EQ(probe.ends, 1u);
  EXPECT_TRUE(diagnostics_.empty());
  ReleaseDependency(/*fail=*/true);
  const iree::Status drain = AdvanceUntil([&] {
    return !services_[0].runtime.vtable->has_requests(
        services_[0].runtime.self);
  });
  ASSERT_FALSE(drain.ok());
  ASSERT_EQ(diagnostics_.size(), 1u);
  EXPECT_EQ(diagnostics_[0].delivery, LOOM_SERVICE_DELIVERY_ACCEPTED);
  EXPECT_NE(diagnostics_[0].work_status.find("image query witness"),
            std::string::npos);
  EXPECT_NE(diagnostics_[0].work_status.find(drain.ToString()),
            std::string::npos);
}

TEST_P(ImageNativeOwnershipTest, WorkFailureSurvivesEarlierDeliveryRetirement) {
  ImageConsumerProbe probe;
  ASSERT_NO_FATAL_FAILURE(Submit(&probe));
  probe.open = false;
  IREE_ASSERT_OK(AdvanceUntil([&] { return probe.discards == 1; }));
  EXPECT_EQ(probe.ends, 0u);
  EXPECT_EQ(services_[0].snapshot(services_[0].runtime.self).active_requests,
            1u);

  gates_[0].fail_query = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED, Advance());
  ReleaseDependency();
  IREE_ASSERT_OK(AdvanceUntil([&] {
    return !services_[0].runtime.vtable->has_requests(
               services_[0].runtime.self) &&
           !services_[0].runtime.vtable->is_pending(services_[0].runtime.self);
  }));
  EXPECT_EQ(services_[0].telemetry.counters->failed, 1u);
  EXPECT_EQ(services_[0].telemetry.counters->cancelled, 0u);
  EXPECT_EQ(probe.discards, 1u);
  EXPECT_EQ(probe.ends, 0u);
  EXPECT_EQ(gates_[0].completed, 1u);
  ASSERT_EQ(diagnostics_.size(), 1u);
  EXPECT_EQ(diagnostics_[0].delivery, LOOM_SERVICE_DELIVERY_WITHDRAWN);
  EXPECT_NE(diagnostics_[0].work_status.find("image query witness"),
            std::string::npos);
}

TEST_P(ImageNativeOwnershipTest, SiblingFailureKeepsEarlierRefusalPrivate) {
  std::array<ImageConsumerProbe, 2> probes;
  for (size_t i = 0; i < probes.size(); ++i) {
    loom_serve_image_request_t request = {};
    ASSERT_NO_FATAL_FAILURE(ParseRequest(&request));
    request.seed = 2 + i;
    auto consumer = probes[i].consumer();
    bool accepted = false;
    IREE_ASSERT_OK(loom_serve_image_service_try_accept(
        images_[0], &request, iree_time_now(), &consumer, &accepted));
    ASSERT_TRUE(accepted);
  }
  const iree::Status status = AdvanceUntil([&] {
    return !services_[0].runtime.vtable->has_requests(
        services_[0].runtime.self);
  });
  EXPECT_NE(status.ToString().find("shared preparation failed"),
            std::string::npos);
  EXPECT_EQ(status.ToString().find("private image input"), std::string::npos);
  EXPECT_EQ(probes[1].status.ToString(), status.ToString());
  EXPECT_NE(probes[0].status.ToString().find("shared preparation failed"),
            std::string::npos);
  EXPECT_NE(probes[0].status.ToString().find("private image input"),
            std::string::npos);
  ASSERT_EQ(diagnostics_.size(), 2u);
  for (const auto& diagnostic : diagnostics_) {
    EXPECT_EQ(diagnostic.work, LOOM_SERVICE_WORK_FAILED);
    EXPECT_EQ(diagnostic.work_status,
              probes.at(diagnostic.request - 1).status.ToString());
  }
}

INSTANTIATE_TEST_SUITE_P(Recording, ImageNativeOwnershipTest,
                         loom_service::testing::kHistories);

enum class AdmissionMode { kResponse, kCancel, kShutdown, kIndependent };

template <uint32_t WorkerCount, iree_host_size_t DeviceCount>
class ImageAdmissionTestBase
    : public SharedImageServiceFixture<WorkerCount, DeviceCount> {
 protected:
  using ImageServiceFixture::fail_listener_allocations_;
  using ImageServiceFixture::gates_;
  using ImageServiceFixture::GeneratedEvents;
  using ImageServiceFixture::Get;
  using ImageServiceFixture::http_;
  using ImageServiceFixture::occupied_;
  using ImageServiceFixture::ReleaseDependency;
  using ImageServiceFixture::RetireImages;
  using ImageServiceFixture::SendImage;
  using ImageServiceFixture::server_;

  void SetUp() override {
    constexpr bool independent = DeviceCount == 2;
    ASSERT_NO_FATAL_FAILURE(this->InitializeSharedGroup());
    if (independent) {
      auto* first = loom_runtime_device_group_at(this->group_, 0);
      auto* second = loom_runtime_device_group_at(this->group_, 1);
      EXPECT_EQ(loom_runtime_device_group_count(this->group_), 2u);
      EXPECT_EQ(loom_runtime_device_group(first),
                loom_runtime_device_group(second));
      EXPECT_NE(loom_runtime_pool_residency_cache(
                    loom_runtime_device_group_pool_at(this->group_, 0)),
                loom_runtime_pool_residency_cache(
                    loom_runtime_device_group_pool_at(this->group_, 1)));
    }
    for (size_t i = 0; i < 2; ++i) {
      const bool separate = i == 1 && independent;
      this->gates_[i].execution =
          separate ? this->executions_[1] : this->executions_[0];
      this->gates_[i].occupied = separate ? nullptr : &this->occupied_;
      ASSERT_NO_FATAL_FAILURE(
          this->AddImage(i, i == 0 ? IREE_SV("first") : IREE_SV("second"), 0));
    }
    this->Start(2, 8);
  }

  void ExerciseAdmission(AdmissionMode mode) {
    HttpClient first;
    IREE_ASSERT_OK(SendImage("first", 0, &first));
    IREE_ASSERT_OK(
        gates_[0].Await(first.get(), loom_serve_test_image_gate_t::kSubmitted));
    HttpClient second;
    IREE_ASSERT_OK(SendImage(
        "second", mode == AdmissionMode::kIndependent ? 1 : 0, &second));
    IREE_ASSERT_OK(
        gates_[1].Await(second.get(), loom_serve_test_image_gate_t::kDenied));
    std::string response;
    IREE_ASSERT_OK(Get("/healthz", &response));
    EXPECT_NE(response.find("\"status\":\"ready\""), std::string::npos);
    EXPECT_EQ(
        gates_[1].events.load() & loom_serve_test_image_gate_t::kSubmitted, 0u);
    if (mode == AdmissionMode::kIndependent) {
      // Denial cannot be repaired by the unrelated held domain. Both this
      // response and the next PNG must precede that domain's completion.
      IREE_ASSERT_OK(http_.Read(second.release(), false, &response));
      EXPECT_EQ(response.find("HTTP/1.1 503"), 0u);
      IREE_ASSERT_OK(SendImage("second", 0, &second));
      IREE_ASSERT_OK(http_.Read(second.release(), false, &response));
      EXPECT_NE(response.find("\"b64_json\":\"iVBOR"), std::string::npos);
    } else if (mode == AdmissionMode::kCancel) {
      const linger reset = {1, 0};
      ASSERT_EQ(setsockopt(second.get(), SOL_SOCKET, SO_LINGER, &reset,
                           sizeof(reset)),
                0);
      ASSERT_EQ(close(second.release()), 0);
      IREE_ASSERT_OK(
          gates_[1].Await(-1, loom_serve_test_image_gate_t::kDiscarded));
    } else if (mode == AdmissionMode::kShutdown) {
      loom_serve_http_server_request_stop(server_);
      IREE_ASSERT_OK(http_.Read(first.release(), true, &response));
      EXPECT_TRUE(response.empty());
    }
    EXPECT_EQ(GeneratedEvents(0), 0u);
    ReleaseDependency();
    if (mode != AdmissionMode::kShutdown) {
      IREE_ASSERT_OK(http_.Read(first.release(), false, &response));
      EXPECT_NE(response.find("\"b64_json\":\"iVBOR"), std::string::npos);
      if (mode == AdmissionMode::kCancel) {
        IREE_ASSERT_OK(SendImage("second", 0, &second));
      }
      if (mode != AdmissionMode::kIndependent) {
        IREE_ASSERT_OK(http_.Read(second.release(), false, &response));
        EXPECT_NE(response.find("\"b64_json\":\"iVBOR"), std::string::npos);
      }
      loom_serve_http_server_request_stop(server_);
    }
    IREE_ASSERT_OK(http_.Join());
    EXPECT_FALSE(occupied_);
    EXPECT_EQ(gates_[0].completed, 1u);
    EXPECT_EQ(gates_[1].completed, mode == AdmissionMode::kShutdown ? 0u : 1u);
    EXPECT_EQ(gates_[1].discarded, mode == AdmissionMode::kResponse ? 0u : 1u);
    EXPECT_EQ(GeneratedEvents(0), 1u);
    EXPECT_EQ(GeneratedEvents(1), mode == AdmissionMode::kShutdown ? 0u : 1u);
    // Pending claims belong to the service until its outer owner retires it.
    // Join and retirement precede waiting for the queued peer's empty close.
    RetireImages();
    if (mode == AdmissionMode::kShutdown) {
      IREE_ASSERT_OK(http_.Read(second.release(), true, &response));
      EXPECT_TRUE(response.empty());
    }
  }
};

class ImageAdmissionTest : public ImageAdmissionTestBase<1, 1> {};

class ImageIndependentAdmissionTest : public ImageAdmissionTestBase<1, 2> {};

class ImageParallelAdmissionTest : public ImageAdmissionTestBase<4, 1> {};

TEST_F(ImageAdmissionTest, ResponseWaitsWithoutPinningSharedCapacity) {
  ExerciseAdmission(AdmissionMode::kResponse);
}

TEST_F(ImageAdmissionTest, CancellationWaitsWithoutPinningSharedCapacity) {
  ExerciseAdmission(AdmissionMode::kCancel);
}

TEST_F(ImageAdmissionTest, ShutdownWaitsWithoutPinningSharedCapacity) {
  ExerciseAdmission(AdmissionMode::kShutdown);
}

TEST_F(ImageIndependentAdmissionTest,
       IndependentDeviceWaitsWithoutPinningSharedCapacity) {
  ExerciseAdmission(AdmissionMode::kIndependent);
}

TEST_F(ImageAdmissionTest, TransportFailureTerminatesDependencyWait) {
  fail_listener_allocations_.store(true);
  ::testing::TestPartResultArray failures;
  {
    ::testing::ScopedFakeTestPartResultReporter reporter(
        ::testing::ScopedFakeTestPartResultReporter::
            INTERCEPT_ONLY_CURRENT_THREAD,
        &failures);
    ExerciseAdmission(AdmissionMode::kResponse);
  }
  ASSERT_EQ(failures.size(), 1);
  EXPECT_TRUE(failures.GetTestPartResult(0).fatally_failed());
  EXPECT_NE(std::string(failures.GetTestPartResult(0).message())
                .find("HTTP transport: RESOURCE_EXHAUSTED"),
            std::string::npos);
  EXPECT_TRUE(http_.failed());
  EXPECT_EQ(gates_[0].events.load() & loom_serve_test_image_gate_t::kSubmitted,
            0u);
}

TEST_F(ImageParallelAdmissionTest, ResponseCompletesWithFourWorkers) {
  ExerciseAdmission(AdmissionMode::kResponse);
}

}  // namespace
