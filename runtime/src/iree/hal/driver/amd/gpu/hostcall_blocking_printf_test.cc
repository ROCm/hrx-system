// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <atomic>
#include <cstring>
#include <vector>

#include "binding/hip/blocking_printf_provider.h"
#include "iree/hal/driver/amd/gpu/hostcall.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree::hal::amd::gpu {
namespace {

// The HIP blocking printf provider, supplied as a device creation extension,
// is found and provisioned by the native service. Only the native memory API is
// substituted.
class HostcallBlockingPrintfTest : public ::testing::Test {
 protected:
  void SetUp() override {
    api_.memory_create = [](amdf_memory_scope_t* scope,
                            const amdf_memory_create_info_t* info,
                            amdf_memory_t** out, amdf_memory_release_info_t*) {
      auto* self = reinterpret_cast<HostcallBlockingPrintfTest*>(scope);
      self->bytes_.assign(info->byte_length + 4096, 0xcc);
      self->contents_ = reinterpret_cast<uint8_t*>(
          (reinterpret_cast<uintptr_t>(self->bytes_.data()) + 4095) &
          ~uintptr_t{4095});
      *out = reinterpret_cast<amdf_memory_t*>(scope);
      return AMDF_STATUS_OK;
    };
    api_.memory_query_info = [](amdf_memory_t* memory,
                                amdf_memory_info_t* out) {
      out->byte_length =
          reinterpret_cast<HostcallBlockingPrintfTest*>(memory)->bytes_.size() -
          4096;
      out->alignment = 64;
      return AMDF_STATUS_OK;
    };
    api_.memory_query_access_info = [](amdf_memory_t*, uint32_t,
                                       amdf_memory_access_info_t* out) {
      out->atomic_operations_64 = AMDF_ATOMIC_OPERATION_WAIT |
                                  AMDF_ATOMIC_OPERATION_STORE |
                                  AMDF_ATOMIC_OPERATION_ADD;
      if (out->next) {
        static_cast<amdf_memory_program_atomics_t*>(out->next)
            ->operations.system_scope_64 =
            AMDF_ATOMIC_OPERATION_ADD | AMDF_ATOMIC_OPERATION_EXCHANGE |
            AMDF_ATOMIC_OPERATION_COMPARE_EXCHANGE;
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
      auto* self = reinterpret_cast<HostcallBlockingPrintfTest*>(mapping);
      out->pointer = self->contents_;
      out->byte_length = self->bytes_.size() - 4096;
      out->properties = AMDF_HOST_MEMORY_PROPERTY_READ_CACHED |
                        AMDF_HOST_MEMORY_PROPERTY_WRITE_BACK;
      return AMDF_STATUS_OK;
    };
    api_.memory_query_address = [](amdf_memory_t* memory, uint32_t,
                                   amdf_memory_address_kind_t, uint64_t* out) {
      *out = reinterpret_cast<uintptr_t>(
          reinterpret_cast<HostcallBlockingPrintfTest*>(memory)->contents_);
      return AMDF_STATUS_OK;
    };
    api_.host_mapping_destroy = [](amdf_host_mapping_t*) {
      return AMDF_STATUS_OK;
    };
    api_.memory_destroy = [](amdf_memory_t* memory,
                             amdf_memory_release_info_t*) {
      reinterpret_cast<HostcallBlockingPrintfTest*>(memory)->bytes_.clear();
      return AMDF_STATUS_OK;
    };
    options_.scope = reinterpret_cast<amdf_memory_scope_t*>(this);
    options_.profile.allocation.byte_length_granularity = 64;
    options_.profile.allocation.minimum_alignment = 64;
    options_.profile.allocation.maximum_byte_length = UINT64_MAX;
    options_.host_access =
        AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE;
    context_.api = &api_;
    context_.host_allocator = iree_allocator_system();
    context_.event = reinterpret_cast<amdf_gpu_event_t*>(uintptr_t{1});
    context_.event_info.format = AMDF_GPU_EVENT_FORMAT_KFD_SIGNAL;
    context_.event_info.format_version = 1;
    context_.event_info.trigger_data = 0x2a;
    context_.event_info.interrupt_context = 0x2a;
    context_.target_info.compute.compute_unit_count = 8;
    context_.target_info.compute.maximum_wave_count_per_compute_unit = 16;
    iree_hip_blocking_printf_provider_initialize({}, iree_allocator_system(),
                                                 &printf_provider_);
  }

  amdf_api_t api_ = {};
  std::vector<uint8_t> bytes_;
  uint8_t* contents_ = nullptr;
  iree_hal_amd_fabric_memory_options_t options_ = {};
  iree_hal_amd_gpu_context_t context_ = {};
  iree_hip_blocking_printf_provider_t printf_provider_ = {};
};

TEST_F(HostcallBlockingPrintfTest, ExtensionProviderIsFoundAndProvisioned) {
  iree_hal_device_create_params_t params =
      iree_hal_device_create_params_default();
  params.next =
      iree_hip_blocking_printf_provider_device_extension(&printf_provider_);
  const iree_hal_hostcall_provider_t* provider =
      iree_hal_amd_gpu_hostcall_find_provider(&params);
  ASSERT_NE(provider, nullptr);

  iree_hal_amd_gpu_hostcall_t hostcall = {};
  iree_hal_amd_gpu_hostcall_initialize(&context_, nullptr, provider, &options_,
                                       &hostcall);
  EXPECT_TRUE(bytes_.empty());
  uint64_t address = 0;
  IREE_ASSERT_OK(iree_hal_amd_gpu_hostcall_acquire(&hostcall, &address));
  EXPECT_NE(address, 0u);
  // 8 CUs x 16 waves of 4 KiB packets, plus headers.
  EXPECT_GE(bytes_.size() - 4096, 8u * 16u * 4096u);
  // The buffer header (headers, payloads, doorbell, ...) starts the provider's
  // bytes; its doorbell is the notification signal at the allocation start.
  EXPECT_EQ(address, reinterpret_cast<uintptr_t>(contents_) + 64);
  uint64_t doorbell = 0;
  std::memcpy(&doorbell, contents_ + 64 + 16, sizeof(doorbell));
  EXPECT_EQ(doorbell, reinterpret_cast<uintptr_t>(contents_));
  // Servicing an empty packet pool is a no-op and leaves no failure.
  iree_atomic_fetch_add(hostcall.notification_value, 1,
                        iree_memory_order_release);
  iree_hal_amd_gpu_hostcall_drain(&hostcall);
  iree_hal_amd_gpu_hostcall_deinitialize(&hostcall);
  EXPECT_TRUE(bytes_.empty());
}

TEST_F(HostcallBlockingPrintfTest, WithoutTheExtensionTheKernelIsRejected) {
  iree_hal_device_create_params_t params =
      iree_hal_device_create_params_default();
  EXPECT_EQ(iree_hal_amd_gpu_hostcall_find_provider(&params), nullptr);
  iree_hal_amd_gpu_hostcall_t hostcall = {};
  iree_hal_amd_gpu_hostcall_initialize(&context_, nullptr, nullptr, &options_,
                                       &hostcall);
  uint64_t address = 0;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                        iree_hal_amd_gpu_hostcall_acquire(&hostcall, &address));
  EXPECT_TRUE(bytes_.empty());
  iree_hal_amd_gpu_hostcall_deinitialize(&hostcall);
}

}  // namespace
}  // namespace iree::hal::amd::gpu
