// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include "runtime.h"

#include <atomic>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>

#include "hrx_runtime_cxx.h"
#include "iree/async/operations/scheduling.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/status_cc.h"
#include "iree/base/threading/notification.h"
#include "iree/base/threading/numa.h"
#include "iree/base/threading/thread.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

testing::AssertionResult Check(hrx_status_t status) {
  auto result = hrx_status_is_ok(status) ? testing::AssertionSuccess()
                                         : testing::AssertionFailure();
  if (!hrx_status_is_ok(status)) {
    result << hrx::runtime::format_status(status);
  }
  hrx_status_ignore(status);
  return result;
}

bool AppendMessage(void* user_data, hrx_string_view_t chunk) {
  static_cast<std::string*>(user_data)->append(chunk.data, chunk.size);
  return true;
}

TEST(RuntimeTest, DriverFailureRetainsNativeResultAndBorrowedMessage) {
  // A device fault summary can accompany a full queue observation and its
  // independent binary payload in the same event.
  static const std::string kMessage =
      "device reported a GPU page fault, GPU address available; " +
      std::string(4095, 'p');
  static constexpr uint8_t kQueuePayload[] = {1, 0, 3, 5};
  bool received = false;
  const auto on_event = [](void* user_data, const hrx_device_event_t* event) {
    ASSERT_EQ(event->type, HRX_DEVICE_EVENT_TYPE_DRIVER_FAILURE);
    hrx_device_driver_failure_event_t failure;
    ASSERT_EQ(event->payload.data_length, sizeof(failure));
    std::memcpy(&failure, event->payload.data, sizeof(failure));
    EXPECT_EQ(failure.record_length, sizeof(failure));
    EXPECT_EQ(failure.abi_version,
              HRX_DEVICE_DRIVER_FAILURE_EVENT_ABI_VERSION_0);
    EXPECT_EQ(failure.status_code, HRX_STATUS_DATA_LOSS);
    EXPECT_EQ(failure.flags, HRX_DEVICE_DRIVER_FAILURE_FLAG_NONE);
    EXPECT_EQ(failure.backend_result_code, UINT64_C(0x600000003));
    EXPECT_EQ(std::string_view(failure.message.data, failure.message.size),
              kMessage);
    std::string message;
    EXPECT_TRUE(
        hrx_device_event_format_driver_failure(event, AppendMessage, &message));
    EXPECT_EQ(message, kMessage);
    ASSERT_EQ(event->implementation_payload.data_length, sizeof(kQueuePayload));
    EXPECT_EQ(std::memcmp(event->implementation_payload.data, kQueuePayload,
                          sizeof(kQueuePayload)),
              0);
    *static_cast<bool*>(user_data) = true;
  };
  const hrx_runtime_options_t options = {
      .event_sink = {.fn = on_event, .user_data = &received},
  };
  hrx::runtime::runtime_ptr runtime;
  ASSERT_TRUE(Check(hrx_runtime_create(&options, hrx_host_allocator_system(),
                                       runtime.for_output())));
  const iree_hal_device_driver_failure_event_t failure = {
      .record_length = sizeof(failure),
      .abi_version = IREE_HAL_DEVICE_DRIVER_FAILURE_EVENT_ABI_VERSION_0,
      .status_code = IREE_STATUS_DATA_LOSS,
      .backend_result_code = UINT64_C(0x600000003),
      .message = iree_make_string_view(kMessage.data(), kMessage.size()),
  };
  auto event = iree_hal_device_event_default();
  event.type = IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE;
  event.severity = IREE_HAL_DEVICE_EVENT_SEVERITY_ERROR;
  event.payload = iree_make_const_byte_span(&failure, sizeof(failure));
  event.implementation_payload =
      iree_make_const_byte_span(kQueuePayload, sizeof(kQueuePayload));
  iree_hal_device_event_sink_publish(hrx_runtime_hal_event_sink(runtime.get()),
                                     &event);
  EXPECT_TRUE(received);
}

TEST(RuntimeTest, TeardownFailureStreamsItsCompleteStatusOnDemand) {
  std::string message;
  const auto on_event = [](void* user_data, const hrx_device_event_t* event) {
    hrx_device_driver_failure_event_t prefix;
    ASSERT_GT(event->payload.data_length, sizeof(prefix));
    std::memcpy(&prefix, event->payload.data, sizeof(prefix));
    EXPECT_EQ(prefix.flags, HRX_DEVICE_DRIVER_FAILURE_FLAG_HAS_STATUS);
    EXPECT_EQ(prefix.status_code, HRX_STATUS_DATA_LOSS);
    hrx_device_event_t truncated = *event;
    truncated.payload.data_length = sizeof(prefix);
    EXPECT_FALSE(hrx_device_event_format_driver_failure(
        &truncated, AppendMessage, user_data));
    int calls = 0;
    EXPECT_FALSE(hrx_device_event_format_driver_failure(
        event,
        [](void* self, hrx_string_view_t) {
          ++*static_cast<int*>(self);
          return false;
        },
        &calls));
    EXPECT_EQ(calls, 1);
    EXPECT_TRUE(hrx_device_event_format_driver_failure(event, AppendMessage,
                                                       user_data));
  };
  const hrx_runtime_options_t options = {
      .event_sink = {.fn = on_event, .user_data = &message},
  };
  hrx::runtime::runtime_ptr runtime;
  ASSERT_TRUE(Check(hrx_runtime_create(&options, hrx_host_allocator_system(),
                                       runtime.for_output())));
  iree_status_t status = iree_status_join(
      iree_make_status(IREE_STATUS_DATA_LOSS, "release %s",
                       std::string(2048, 'x').c_str()),
      iree_make_status(IREE_STATUS_INTERNAL, "cleanup failed"));
  const std::string expected = iree::Status::ToString(status);
  hrx_runtime_report_failure(runtime.get(), nullptr, status);
  EXPECT_EQ(message, expected);
}

TEST(RuntimeTest, DiscoveryOwnsMetadataWithoutActivatingExecutionServices) {
  hrx::runtime::runtime_ptr runtime;
  ASSERT_TRUE(Check(hrx_runtime_create(nullptr, hrx_host_allocator_system(),
                                       runtime.for_output())));
  const auto free_infos = [](hrx_device_info_t* infos) {
    hrx_host_allocator_free(hrx_host_allocator_system(), infos);
  };
  size_t count = 0;
  hrx_device_info_t* raw_infos = nullptr;
  ASSERT_TRUE(Check(hrx_runtime_query_available_devices(
      runtime, "task", hrx_host_allocator_system(), &count, &raw_infos)));
  std::unique_ptr<hrx_device_info_t, decltype(free_infos)> infos(raw_infos,
                                                                 free_infos);
  ASSERT_EQ(count, 1u);
  ASSERT_NE(infos, nullptr);
  EXPECT_EQ(runtime.get()->task_driver, nullptr);
  runtime.reset();
  EXPECT_STREQ(infos->uri, "task://");
  EXPECT_STREQ(infos->name, "default");

  // The returned URI survives the discovery owner and constructs a real
  // device in a new runtime. The group does not borrow the inventory strings.
  ASSERT_TRUE(Check(hrx_runtime_create(nullptr, hrx_host_allocator_system(),
                                       runtime.for_output())));
  const hrx_device_create_params_t params = {.uri = infos->uri};
  hrx::runtime::device_group_ptr group;
  ASSERT_TRUE(
      Check(hrx_device_group_create(runtime, 1, &params, group.for_output())));
  infos.reset();
  runtime.reset();
  hrx_device_t device = hrx_device_group_get_device(group, 0);
  ASSERT_NE(device, nullptr);
  hrx::runtime::semaphore_ptr completed;
  ASSERT_TRUE(Check(hrx_semaphore_create(device, 0, completed.for_output())));
  hrx_semaphore_t signal = completed;
  uint64_t value = 1;
  const hrx_semaphore_list_t signals = {&signal, &value, 1};
  ASSERT_TRUE(Check(hrx_queue_barrier(hrx_device_get_queue(device, 0, 0),
                                      nullptr, &signals, nullptr)));
  ASSERT_TRUE(Check(
      hrx_semaphore_wait(completed, value, UINT64_MAX, HRX_WAIT_FLAG_NONE)));
}

TEST(RuntimeTest, DiscoveryRejectsInvalidInputsWithoutReturningMetadata) {
  hrx::runtime::runtime_ptr runtime;
  ASSERT_TRUE(Check(hrx_runtime_create(nullptr, hrx_host_allocator_system(),
                                       runtime.for_output())));
  const char* names[] = {nullptr, ""};
  for (const char* name : names) {
    hrx_device_info_t placeholder = {};
    hrx_device_info_t* infos = &placeholder;
    size_t count = 1;
    const hrx_status_t status = hrx_runtime_query_available_devices(
        runtime, name, hrx_host_allocator_system(), &count, &infos);
    EXPECT_EQ(hrx_status_code(status), HRX_STATUS_INVALID_ARGUMENT);
    hrx_status_ignore(status);
    EXPECT_EQ(count, 0u);
    EXPECT_EQ(infos, nullptr);
  }
  size_t count = 0;
  hrx_device_info_t* infos = nullptr;
  hrx_status_t status = hrx_runtime_query_available_devices(
      nullptr, "task", hrx_host_allocator_system(), &count, &infos);
  EXPECT_EQ(hrx_status_code(status), HRX_STATUS_INVALID_ARGUMENT);
  hrx_status_ignore(status);
  status =
      hrx_runtime_query_available_devices(runtime, "task", {}, &count, &infos);
  EXPECT_EQ(hrx_status_code(status), HRX_STATUS_INVALID_ARGUMENT);
  hrx_status_ignore(status);
  EXPECT_EQ(count, 0u);
  EXPECT_EQ(infos, nullptr);
}

#if defined(IREE_PLATFORM_LINUX)
struct RuntimeBudgetObservation {
  RuntimeBudgetObservation() { iree_notification_initialize(&notification); }
  ~RuntimeBudgetObservation() {
    hrx_status_ignore(runtime_status);
    iree_status_free(status);
    iree_status_free(worker_status);
    iree_notification_deinitialize(&notification);
  }

  void Complete() {
    completed.store(true, std::memory_order_release);
    iree_notification_post(&notification, IREE_ALL_WAITERS);
  }

  void Await() {
    iree_notification_await(
        &notification,
        [](void* data) {
          return static_cast<RuntimeBudgetObservation*>(data)->completed.load(
              std::memory_order_acquire);
        },
        this, iree_infinite_timeout());
  }

  // Public runtime construction status owned by this observation.
  hrx_status_t runtime_status = hrx_ok_status();
  // Pool acquisition and submission status owned by this observation.
  iree_status_t status = iree_ok_status();
  // Affinity query status from the actual I/O polling thread.
  iree_status_t worker_status = iree_ok_status();
  // Effective affinity observed by the actual I/O polling thread.
  iree_thread_affinity_set_t worker_processors = {};
  // NUMA node observed by the pinned runtime constructor.
  uint32_t constructor_node = UINT32_MAX;
  // Number of service slots published by the constructed runtime.
  iree_host_size_t pool_count = 0;
  // Native node identity of the runtime's first service slot.
  uint32_t pool_node = UINT32_MAX;
  // Readiness publication; entry teardown joins the worker before destruction.
  std::atomic<bool> completed{false};
  // Wakes the constructing thread without a wall-clock assumption.
  iree_notification_t notification;
};

TEST(RuntimeTest, CapturedCpuBudgetBoundsLazyIoService) {
  iree_thread_affinity_set_t available_processors;
  IREE_ASSERT_OK(iree_thread_affinity_query_current(&available_processors));
  const iree_host_size_t expected_processor =
      iree_thread_affinity_set_find_first_set(&available_processors, 0);
  ASSERT_LT(expected_processor, IREE_THREAD_AFFINITY_MAX_PROCESSOR_COUNT);

  RuntimeBudgetObservation observation;
  const iree_thread_create_params_t params = {
      .name = IREE_SV("hrx-budget-test"),
      .initial_affinity =
          {
              .id_assigned = 1,
              .id = static_cast<uint32_t>(expected_processor),
          },
      .initial_processor_set = &available_processors,
  };
  iree_thread_t* constructor = nullptr;
  IREE_ASSERT_OK(iree_thread_create(
      +[](void* user_data) -> int {
        auto* observation = static_cast<RuntimeBudgetObservation*>(user_data);
        observation->constructor_node = iree_numa_node_for_current_thread();
        hrx_runtime_t runtime = nullptr;
        observation->runtime_status =
            hrx_runtime_create(nullptr, hrx_host_allocator_system(), &runtime);
        if (!hrx_status_is_ok(observation->runtime_status)) {
          return 0;
        }

        auto* pool = runtime->proactor_pool;
        observation->pool_count = iree_async_proactor_pool_count(pool);
        if (observation->pool_count) {
          observation->pool_node = iree_async_proactor_pool_node_id(pool, 0);
        }
        iree_async_proactor_pool_entry_t* entry = nullptr;
        observation->status = iree_async_proactor_pool_acquire_for_node(
            pool, observation->constructor_node, &entry);
        // The entry retains the copied CPU budget after aggregate teardown.
        hrx_runtime_release(runtime);

        iree_async_nop_operation_t nop = {};
        iree_async_operation_initialize(
            &nop.base, IREE_ASYNC_OPERATION_TYPE_NOP,
            IREE_ASYNC_OPERATION_FLAG_NONE,
            [](void* user_data, iree_async_operation_t*, iree_status_t status,
               iree_async_completion_flags_t) {
              auto* observation =
                  static_cast<RuntimeBudgetObservation*>(user_data);
              if (iree_status_is_ok(status)) {
                observation->worker_status = iree_thread_affinity_query_current(
                    &observation->worker_processors);
              } else {
                observation->worker_status = status;
              }
              observation->Complete();
            },
            observation);
        if (iree_status_is_ok(observation->status)) {
          observation->status = iree_async_proactor_submit_one(
              iree_async_proactor_pool_entry_proactor(entry), &nop.base);
          if (iree_status_is_ok(observation->status)) {
            observation->Await();
          }
        }
        iree_async_proactor_pool_entry_release(entry);
        return 0;
      },
      &observation, params, iree_allocator_system(), &constructor));
  iree_thread_release(constructor);

  EXPECT_TRUE(hrx_status_is_ok(observation.runtime_status))
      << hrx::runtime::format_status(observation.runtime_status);
  IREE_EXPECT_OK(iree_status_clone(observation.status));
  IREE_EXPECT_OK(iree_status_clone(observation.worker_status));
  EXPECT_EQ(observation.pool_count, 1u);
  EXPECT_EQ(observation.pool_node, observation.constructor_node);
  const iree_bitmap_t worker_processors =
      iree_thread_affinity_set_bitmap(&observation.worker_processors);
  EXPECT_EQ(iree_bitmap_count(worker_processors), 1u);
  EXPECT_TRUE(iree_bitmap_test(worker_processors, expected_processor));
}
#endif  // IREE_PLATFORM_LINUX

}  // namespace
