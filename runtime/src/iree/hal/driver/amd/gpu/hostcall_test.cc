// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/hostcall.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

#include "iree/hal/driver/amd/gpu/completion.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree::hal::amd::gpu {
namespace {

// The production service provisions, notifies, and services a provider. Only
// the native memory dependency and the provider protocol are substituted.
class HostcallTest : public ::testing::Test {
 protected:
  // Native backing owned from creation until destruction.
  struct Native {
    // Storage with slack so the exposed view meets any requested alignment.
    std::vector<uint8_t> bytes;
    // Aligned start within bytes.
    uint8_t* contents = nullptr;
    // Total native allocation attempts.
    std::atomic<uint32_t> allocation_count = 0;
    // Total native releases.
    std::atomic<uint32_t> release_count = 0;
    // Native 64-bit atomic operations reported for the backing.
    uint64_t atomic_operations = AMDF_ATOMIC_OPERATION_ADD |
                                 AMDF_ATOMIC_OPERATION_EXCHANGE |
                                 AMDF_ATOMIC_OPERATION_COMPARE_EXCHANGE;
    // Whether the host view is write-back coherent.
    bool write_back = true;
  };

  // Opaque provider recording every callback it receives.
  struct Provider {
    // Requirements returned to the HAL.
    iree_hal_hostcall_provider_requirements_t requirements = {
        .allocation_size = 4096,
        .allocation_alignment = 64,
        .notification_type = IREE_HAL_HOSTCALL_NOTIFICATION_TYPE_HSA_SIGNAL,
    };
    // Result of initialize. A failing initialize still publishes its context.
    iree_status_code_t initialize_code = IREE_STATUS_OK;
    std::atomic<uint32_t> query_count = 0;
    std::atomic<uint32_t> initialize_count = 0;
    std::atomic<uint32_t> service_count = 0;
    std::atomic<uint32_t> deinitialize_count = 0;
    // Holds the provider callback inside service while true.
    std::atomic<bool> block = false;
    // Set if service runs after deinitialize.
    std::atomic<bool> service_after_deinitialize = false;
    // Facts observed by initialize.
    iree_hal_hostcall_provider_device_info_t device_info = {};
    iree_byte_span_t shared_memory = {};
    uint64_t device_address = 0;
    iree_hal_hostcall_notification_t notification = {};
    iree_hal_hostcall_error_callback_t error_callback = {};
  };

  void SetUp() override {
    api_.memory_create = [](amdf_memory_scope_t* scope,
                            const amdf_memory_create_info_t* info,
                            amdf_memory_t** out, amdf_memory_release_info_t*) {
      auto* native = reinterpret_cast<Native*>(scope);
      ++native->allocation_count;
      native->bytes.assign(info->byte_length + 4096, 0xcc);
      native->contents = reinterpret_cast<uint8_t*>(
          (reinterpret_cast<uintptr_t>(native->bytes.data()) + 4095) &
          ~uintptr_t{4095});
      *out = reinterpret_cast<amdf_memory_t*>(scope);
      return AMDF_STATUS_OK;
    };
    api_.memory_query_info = [](amdf_memory_t* memory,
                                amdf_memory_info_t* out) {
      auto* native = reinterpret_cast<Native*>(memory);
      out->byte_length = native->bytes.size() - 4096;
      out->alignment = 64;
      return AMDF_STATUS_OK;
    };
    api_.memory_query_access_info = [](amdf_memory_t* memory, uint32_t,
                                       amdf_memory_access_info_t* out) {
      // The command-processor mask of control backing is add-only; the shader
      // transactions are reported through the program atomics extension.
      out->atomic_operations_64 = AMDF_ATOMIC_OPERATION_WAIT |
                                  AMDF_ATOMIC_OPERATION_STORE |
                                  AMDF_ATOMIC_OPERATION_ADD;
      if (out->next) {
        static_cast<amdf_memory_program_atomics_t*>(out->next)
            ->operations.system_scope_64 =
            reinterpret_cast<Native*>(memory)->atomic_operations;
      }
      return AMDF_STATUS_OK;
    };
    api_.memory_map = [](amdf_memory_t* memory, const amdf_memory_map_info_t*,
                         amdf_host_mapping_t** out) {
      *out = reinterpret_cast<amdf_host_mapping_t*>(memory);
      return AMDF_STATUS_OK;
    };
    api_.host_mapping_query_info = [](amdf_host_mapping_t* mapping,
                                      amdf_host_mapping_info_t* out) {
      auto* native = reinterpret_cast<Native*>(mapping);
      out->pointer = native->contents;
      out->byte_length = native->bytes.size() - 4096;
      out->properties = native->write_back
                            ? (AMDF_HOST_MEMORY_PROPERTY_READ_CACHED |
                               AMDF_HOST_MEMORY_PROPERTY_WRITE_BACK)
                            : 0;
      return AMDF_STATUS_OK;
    };
    api_.memory_query_address = [](amdf_memory_t* memory, uint32_t,
                                   amdf_memory_address_kind_t, uint64_t* out) {
      // Unified addressing: the device address is the host pointer.
      *out = reinterpret_cast<uintptr_t>(
          reinterpret_cast<Native*>(memory)->contents);
      return AMDF_STATUS_OK;
    };
    api_.host_mapping_destroy = [](amdf_host_mapping_t*) {
      return AMDF_STATUS_OK;
    };
    api_.memory_destroy = [](amdf_memory_t* memory,
                             amdf_memory_release_info_t*) {
      auto* native = reinterpret_cast<Native*>(memory);
      ++native->release_count;
      native->bytes.clear();
      native->contents = nullptr;
      return AMDF_STATUS_OK;
    };
    options_.scope = reinterpret_cast<amdf_memory_scope_t*>(&native_);
    options_.profile.allocation.byte_length_granularity = 64;
    options_.profile.allocation.minimum_alignment = 64;
    options_.profile.allocation.maximum_byte_length = UINT64_MAX;
    options_.host_access =
        AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE;

    context_.api = &api_;
    context_.host_allocator = iree_allocator_system();
    context_.event_sink = {Publish, this};
    context_.event = reinterpret_cast<amdf_gpu_event_t*>(uintptr_t{1});
    context_.event_info.format = AMDF_GPU_EVENT_FORMAT_KFD_SIGNAL;
    context_.event_info.format_version = 1;
    context_.event_info.trigger_data = 0x2a;
    context_.event_info.interrupt_context = 0x2a;
    context_.event_info.mailbox_address = UINT64_C(0x7e0000001000);
    context_.target_info.compute.compute_unit_count = 8;
    context_.target_info.compute.maximum_wave_count_per_compute_unit = 16;

    provider_.user_data = &fake_;
    provider_.query_requirements =
        [](void* user_data,
           const iree_hal_hostcall_provider_device_info_t* device_info,
           iree_hal_hostcall_provider_requirements_t* out) {
          auto* fake = static_cast<Provider*>(user_data);
          ++fake->query_count;
          fake->device_info = *device_info;
          *out = fake->requirements;
          return iree_ok_status();
        };
    provider_.initialize =
        [](void* user_data,
           const iree_hal_hostcall_provider_device_info_t* device_info,
           iree_byte_span_t shared_memory, uint64_t device_address,
           iree_hal_hostcall_notification_t notification,
           iree_hal_hostcall_error_callback_t error_callback,
           void** out_context) {
          auto* fake = static_cast<Provider*>(user_data);
          ++fake->initialize_count;
          fake->shared_memory = shared_memory;
          fake->device_address = device_address;
          fake->notification = notification;
          fake->error_callback = error_callback;
          *out_context = fake;
          return fake->initialize_code == IREE_STATUS_OK
                     ? iree_ok_status()
                     : iree_make_status(fake->initialize_code, "injected");
        };
    provider_.service = [](void* context) {
      auto* fake = static_cast<Provider*>(context);
      if (fake->deinitialize_count > 0) {
        fake->service_after_deinitialize = true;
      }
      ++fake->service_count;
      while (fake->block.load()) {
        std::this_thread::yield();
      }
    };
    provider_.deinitialize = [](void* context) {
      ++static_cast<Provider*>(context)->deinitialize_count;
    };
    iree_hal_amd_gpu_hostcall_initialize(&context_, nullptr, &provider_,
                                         &options_, &hostcall_);
  }

  void TearDown() override {
    iree_hal_amd_gpu_hostcall_deinitialize(&hostcall_);
    EXPECT_EQ(native_.allocation_count, native_.release_count);
  }

  static void Publish(void* user_data, const iree_hal_device_event_t* event) {
    auto& self = *static_cast<HostcallTest*>(user_data);
    EXPECT_EQ(event->type, IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE);
    ++self.diagnostic_count_;
  }

  // Services as the device's completion worker does.
  bool Poll() {
    iree_hal_amd_gpu_completion_source_t source = {
        .fn = iree_hal_amd_gpu_hostcall_poll,
        .user_data = &hostcall_,
    };
    iree_hal_amd_gpu_completion_t completion = {
        .context = &context_,
        .source_count = 1,
        .sources = &source,
    };
    iree_slim_mutex_initialize(&completion.drain_mutex);
    const bool ready = iree_hal_amd_gpu_completion_try_drain(&completion);
    iree_slim_mutex_deinitialize(&completion.drain_mutex);
    return ready;
  }

  // Waits until the service thread has entered the provider |count| times.
  void WaitForServices(uint32_t count) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (fake_.service_count < count &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    ASSERT_GE(fake_.service_count, count);
  }

  // The shader's notification: an add to the native signal's value.
  void Notify() {
    iree_atomic_fetch_add(hostcall_.notification_value, 1,
                          iree_memory_order_release);
  }

  // Native memory API substituted at the production dependency boundary.
  amdf_api_t api_ = {};
  Native native_;
  iree_hal_amd_fabric_memory_options_t options_ = {};
  iree_hal_amd_gpu_context_t context_ = {};
  Provider fake_;
  iree_hal_hostcall_provider_t provider_ = {};
  iree_hal_amd_gpu_hostcall_t hostcall_ = {};
  std::atomic<uint32_t> diagnostic_count_ = 0;
};

TEST_F(HostcallTest, InitializationAllocatesNothing) {
  EXPECT_EQ(native_.allocation_count, 0u);
  EXPECT_EQ(fake_.query_count, 0u);
  EXPECT_EQ(fake_.initialize_count, 0u);
  // The dormant source neither services nor waits.
  EXPECT_FALSE(Poll());
  EXPECT_EQ(fake_.service_count, 0u);
}

TEST_F(HostcallTest, KernelsWithoutTheServiceAllocateNothing) {
  iree_hal_amd_gpu_kernarg_layout_t layout = {};
  uint64_t address = 123;
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_hostcall_resolve(&hostcall_, &layout, &address));
  EXPECT_EQ(address, 0u);
  // Absence of a hostcall queue is also fine for them.
  address = 123;
  IREE_ASSERT_OK(iree_hal_amd_gpu_hostcall_resolve(nullptr, &layout, &address));
  EXPECT_EQ(address, 0u);
  layout.requirements = IREE_HAL_AMD_GPU_KERNARG_REQUIREMENT_GRID_SYNC;
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_hostcall_resolve(&hostcall_, &layout, &address));
  EXPECT_EQ(native_.allocation_count, 0u);
  EXPECT_EQ(fake_.query_count, 0u);
}

TEST_F(HostcallTest, FirstRequiringKernelProvisionsTheService) {
  iree_hal_amd_gpu_kernarg_layout_t layout = {
      .requirements = IREE_HAL_AMD_GPU_KERNARG_REQUIREMENT_HOSTCALL};
  uint64_t address = 0;
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_hostcall_resolve(&hostcall_, &layout, &address));
  EXPECT_EQ(native_.allocation_count, 1u);
  EXPECT_EQ(fake_.query_count, 1u);
  EXPECT_EQ(fake_.initialize_count, 1u);
  // The provider sees the device's execution geometry and its own bytes.
  EXPECT_EQ(fake_.device_info.execution_unit_count, 8u);
  EXPECT_EQ(fake_.device_info.maximum_resident_subgroup_count, 16u);
  EXPECT_EQ(fake_.shared_memory.data_length, 4096u);
  EXPECT_EQ(fake_.device_address, address);
  EXPECT_EQ(address % 64, 0u);
  // The 64-byte signal precedes the provider's bytes in the same allocation
  // and is the doorbell token the provider hands to shaders.
  const uint8_t* base = fake_.shared_memory.data - 64;
  EXPECT_EQ(fake_.notification.type,
            IREE_HAL_HOSTCALL_NOTIFICATION_TYPE_HSA_SIGNAL);
  EXPECT_EQ(fake_.notification.token, address - 64);
  EXPECT_EQ(iree_unaligned_load_le_u64(base), 1u);
  EXPECT_EQ(iree_unaligned_load_le_u64(base + 8), 0u);
  EXPECT_EQ(iree_unaligned_load_le_u64(base + 16),
            context_.event_info.mailbox_address);
  EXPECT_EQ(iree_unaligned_load_le_u32(base + 24), 0x2au);
  // Later kernels reuse it.
  uint64_t second = 0;
  IREE_ASSERT_OK(iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &second));
  EXPECT_EQ(second, address);
  EXPECT_EQ(native_.allocation_count, 1u);
  EXPECT_EQ(fake_.initialize_count, 1u);
}

TEST_F(HostcallTest, AlignmentFollowsTheProvider) {
  fake_.requirements.allocation_alignment = 4096;
  uint64_t address = 0;
  IREE_ASSERT_OK(iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
  EXPECT_EQ(address % 4096, 0u);
}

TEST_F(HostcallTest, WithoutAProviderTheKernelIsRejected) {
  iree_hal_amd_gpu_hostcall_t none = {};
  iree_hal_amd_gpu_hostcall_initialize(&context_, nullptr, nullptr, &options_,
                                       &none);
  uint64_t address = 1;
  iree::Status status(iree_hal_amd_gpu_hostcall_acquire(&none, &address));
  EXPECT_EQ(status.code(), iree::StatusCode::kUnimplemented);
  EXPECT_THAT(status.ToString(),
              ::testing::HasSubstr("no hostcall provider was supplied"));
  EXPECT_EQ(address, 0u);
  iree_status_free(iree_hal_amd_gpu_hostcall_acquire(nullptr, &address));
  iree_hal_amd_gpu_hostcall_deinitialize(&none);
  EXPECT_EQ(native_.allocation_count, 0u);
}

TEST_F(HostcallTest, UnqualifiedNativeNotificationIsRejectedWithoutAllocating) {
  context_.event = nullptr;
  uint64_t address = 0;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
  context_.event = reinterpret_cast<amdf_gpu_event_t*>(uintptr_t{1});
  context_.event_info.trigger_data = 1;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
  EXPECT_EQ(native_.allocation_count, 0u);
  EXPECT_EQ(fake_.query_count, 0u);
}

TEST_F(HostcallTest, ProviderRequirementsAreBounded) {
  uint64_t address = 0;
  fake_.requirements.allocation_size = 0;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
  fake_.requirements.allocation_size =
      IREE_HAL_AMD_GPU_HOSTCALL_MAXIMUM_BYTE_LENGTH + 1;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
  fake_.requirements.allocation_size = 4096;
  fake_.requirements.allocation_alignment = 48;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
  fake_.requirements.allocation_alignment = 64;
  fake_.requirements.notification_type = 0;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
  EXPECT_EQ(native_.allocation_count, 0u);
  EXPECT_EQ(fake_.initialize_count, 0u);
}

TEST_F(HostcallTest, NativeMemoryWithoutShaderAtomicsIsRejectedAndReleased) {
  native_.atomic_operations = AMDF_ATOMIC_OPERATION_ADD;
  uint64_t address = 0;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNAVAILABLE,
      iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
  EXPECT_EQ(native_.allocation_count, 1u);
  EXPECT_EQ(native_.release_count, 1u);
  EXPECT_EQ(fake_.initialize_count, 0u);
  native_.atomic_operations = AMDF_ATOMIC_OPERATION_ADD |
                              AMDF_ATOMIC_OPERATION_EXCHANGE |
                              AMDF_ATOMIC_OPERATION_COMPARE_EXCHANGE;
  native_.write_back = false;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNAVAILABLE,
      iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
  EXPECT_EQ(native_.release_count, 2u);
  // A transient failure leaves nothing behind and a later call can succeed.
  native_.write_back = true;
  IREE_ASSERT_OK(iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
  EXPECT_NE(address, 0u);
}

TEST_F(HostcallTest, FailedProviderInitializationDeinitializesItsContext) {
  fake_.initialize_code = IREE_STATUS_INTERNAL;
  uint64_t address = 0;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INTERNAL, iree_hal_amd_gpu_hostcall_acquire(
                                                  &hostcall_, &address));
  EXPECT_EQ(fake_.initialize_count, 1u);
  EXPECT_EQ(fake_.deinitialize_count, 1u);
  EXPECT_EQ(native_.release_count, 1u);
  EXPECT_EQ(address, 0u);
  // Not serviced, and a retry is possible.
  EXPECT_FALSE(Poll());
  EXPECT_EQ(fake_.service_count, 0u);
  fake_.initialize_code = IREE_STATUS_OK;
  IREE_ASSERT_OK(iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
  EXPECT_NE(address, 0u);
}

TEST_F(HostcallTest, ConcurrentFirstKernelsProvisionOnce) {
  constexpr int kThreadCount = 8;
  std::atomic<bool> go = false;
  std::atomic<int> ready = 0;
  std::vector<uint64_t> addresses(kThreadCount);
  std::vector<std::thread> threads;
  for (int i = 0; i < kThreadCount; ++i) {
    threads.emplace_back([&, i]() {
      ++ready;
      while (!go.load()) {
        std::this_thread::yield();
      }
      IREE_EXPECT_OK(
          iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &addresses[i]));
    });
  }
  while (ready.load() != kThreadCount) {
    std::this_thread::yield();
  }
  go.store(true);
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(native_.allocation_count, 1u);
  EXPECT_EQ(fake_.query_count, 1u);
  EXPECT_EQ(fake_.initialize_count, 1u);
  for (uint64_t address : addresses) {
    EXPECT_EQ(address, addresses[0]);
  }
  EXPECT_NE(addresses[0], 0u);
}

TEST_F(HostcallTest, ProviderIsServicedOnlyWhenTheDoorbellAdvances) {
  uint64_t address = 0;
  IREE_ASSERT_OK(iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
  // The drain is the only pass requested here; the poll added none.
  EXPECT_FALSE(Poll());
  iree_hal_amd_gpu_hostcall_drain(&hostcall_);
  EXPECT_EQ(fake_.service_count, 1u);
  Notify();
  EXPECT_FALSE(Poll());
  WaitForServices(2);
  // An unchanged doorbell requests nothing: only the drain's pass follows.
  EXPECT_FALSE(Poll());
  iree_hal_amd_gpu_hostcall_drain(&hostcall_);
  EXPECT_EQ(fake_.service_count, 3u);
  Notify();
  Notify();
  EXPECT_FALSE(Poll());
  WaitForServices(4);
  // The final pass answers a request that raced the last poll.
  iree_hal_amd_gpu_hostcall_drain(&hostcall_);
  EXPECT_EQ(fake_.service_count, 5u);
}

TEST_F(HostcallTest, ASlowProviderDoesNotBlockTheCompletionWorker) {
  uint64_t address = 0;
  IREE_ASSERT_OK(iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
  fake_.block.store(true);
  Notify();
  // The poll returns while the provider callback is still running.
  EXPECT_FALSE(Poll());
  WaitForServices(1);
  Notify();
  EXPECT_FALSE(Poll());
  EXPECT_FALSE(Poll());
  EXPECT_EQ(fake_.service_count, 1u);
  // The blocked pass finishes, then the coalesced later request is served.
  fake_.block.store(false);
  iree_hal_amd_gpu_hostcall_drain(&hostcall_);
  EXPECT_GE(fake_.service_count, 2u);
}

TEST_F(HostcallTest, TeardownWaitsForARunningProviderPass) {
  uint64_t address = 0;
  IREE_ASSERT_OK(iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
  fake_.block.store(true);
  Notify();
  EXPECT_FALSE(Poll());
  WaitForServices(1);
  std::thread releaser([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    fake_.block.store(false);
  });
  iree_hal_amd_gpu_hostcall_deinitialize(&hostcall_);
  releaser.join();
  // Deinitialize joined the service thread before the provider was released.
  EXPECT_EQ(fake_.deinitialize_count, 1u);
  EXPECT_FALSE(fake_.service_after_deinitialize.load());
}

TEST_F(HostcallTest, DrainBeforeProvisioningDoesNothing) {
  iree_hal_amd_gpu_hostcall_drain(&hostcall_);
  EXPECT_EQ(fake_.service_count, 0u);
}

TEST_F(HostcallTest, TerminalProviderErrorStopsServiceAndNewKernels) {
  uint64_t address = 0;
  IREE_ASSERT_OK(iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
  fake_.error_callback.fn(fake_.error_callback.user_data,
                          iree_make_status(IREE_STATUS_DATA_LOSS, "corrupt"));
  EXPECT_EQ(diagnostic_count_, 1u);
  Notify();
  EXPECT_FALSE(Poll());
  iree_hal_amd_gpu_hostcall_drain(&hostcall_);
  EXPECT_EQ(fake_.service_count, 0u);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
  // Only the first failure is latched; later ones still report.
  fake_.error_callback.fn(fake_.error_callback.user_data,
                          iree_make_status(IREE_STATUS_INTERNAL, "again"));
  EXPECT_EQ(diagnostic_count_, 2u);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_DATA_LOSS,
      iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
}

TEST_F(HostcallTest, TeardownDeinitializesTheProviderBeforeFreeingMemory) {
  uint64_t address = 0;
  IREE_ASSERT_OK(iree_hal_amd_gpu_hostcall_acquire(&hostcall_, &address));
  EXPECT_EQ(fake_.deinitialize_count, 0u);
  EXPECT_EQ(native_.release_count, 0u);
  iree_hal_amd_gpu_hostcall_deinitialize(&hostcall_);
  EXPECT_EQ(fake_.deinitialize_count, 1u);
  EXPECT_EQ(native_.release_count, 1u);
  // Idempotent.
  iree_hal_amd_gpu_hostcall_deinitialize(&hostcall_);
  EXPECT_EQ(fake_.deinitialize_count, 1u);
  EXPECT_EQ(native_.release_count, 1u);
}

TEST_F(HostcallTest, TeardownWithoutProvisioningTouchesNothing) {
  iree_hal_amd_gpu_hostcall_deinitialize(&hostcall_);
  EXPECT_EQ(fake_.deinitialize_count, 0u);
  EXPECT_EQ(native_.release_count, 0u);
}

TEST(HostcallProviderLookupTest, WalksTheExtensionChain) {
  iree_hal_hostcall_provider_extension_t provider = {};
  provider.base.type =
      IREE_HAL_DEVICE_CREATE_PARAMS_EXTENSION_TYPE_HOSTCALL_PROVIDER;
  iree_hal_device_create_params_extension_t unknown = {};
  unknown.type = 0x7fff;
  unknown.next = &provider;
  iree_hal_device_create_params_t params =
      iree_hal_device_create_params_default();
  EXPECT_EQ(iree_hal_amd_gpu_hostcall_find_provider(&params), nullptr);
  params.next = &unknown;
  EXPECT_EQ(iree_hal_amd_gpu_hostcall_find_provider(&params),
            &provider.provider);
  params.next = &provider;
  EXPECT_EQ(iree_hal_amd_gpu_hostcall_find_provider(&params),
            &provider.provider);
}

}  // namespace
}  // namespace iree::hal::amd::gpu
