// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "iree/async/util/proactor_pool.h"
#include "iree/hal/api.h"
#include "iree/hal/cts/util/test_base.h"
#include "iree/hal/driver/amd/gpu/cts/test_device.h"
#include "iree/hal/driver/amd/registration/driver_module.h"
#include "iree/hal/driver/amd/status.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "libamdf/cts/util/native_identity.h"

namespace {

using iree::hal::amd::gpu::cts::DeviceAllocator;
using iree::hal::cts::Ref;

class DriverTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(
        iree_hal_driver_registry_allocate(iree_allocator_system(), &registry_));
    IREE_ASSERT_OK(iree_hal_amd_driver_module_register(registry_));
    IREE_ASSERT_OK(iree_hal_driver_registry_acquire_driver(
        registry_, IREE_SV("rdna"), &driver_));
    ASSERT_NO_FATAL_FAILURE(ResolveSelectedGpu());
    for (auto scheme : {IREE_SV("rdna"), IREE_SV("cdna")}) {
      IREE_ASSERT_OK(iree_hal_driver_query_available_devices(
          driver_, scheme, iree_allocator_system(), &count_, &infos_));
      for (iree_host_size_t i = 0; i < count_; ++i) {
        if (!selected_path_[0] ||
            iree_string_view_equal(infos_[i].path,
                                   iree_make_cstring_view(selected_path_)) ||
            (selected_gpu_path_[0] &&
             iree_string_view_equal(
                 infos_[i].path, iree_make_cstring_view(selected_gpu_path_)))) {
          scheme_ = scheme;
          ordinal_ = i;
          break;
        }
      }
      if (!iree_string_view_is_empty(scheme_)) {
        break;
      }
      iree_allocator_free(iree_allocator_system(), infos_);
      infos_ = nullptr;
    }
    if (iree_string_view_is_empty(scheme_)) {
      if (selected_path_[0] &&
          (selected_architecture_ == AMDF_GPU_ARCHITECTURE_RDNA ||
           selected_architecture_ == AMDF_GPU_ARCHITECTURE_CDNA)) {
        FAIL() << "Runner-selected GPU is unavailable through its scheme";
      }
      GTEST_SKIP() << "No selected RDNA or CDNA endpoint";
    }
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        1, nullptr, iree_async_proactor_pool_options_default(),
        iree_allocator_system(), &proactors_));
  }

  void TearDown() override {
    for (size_t i = 0; i < devices_.size(); ++i) {
      iree_hal_semaphore_release(semaphores_[i]);
      iree_hal_device_release(devices_[i]);
      EXPECT_EQ(allocators_[i].live_count.load(), 0u);
    }
    iree_async_proactor_pool_release(proactors_);
    iree_allocator_free(iree_allocator_system(), infos_);
    iree_hal_driver_release(driver_);
    iree_hal_driver_registry_free(registry_);
    iree_hal_amd_fabric_release(discovery_);
  }

  void ResolveSelectedGpu() {
    const char* selected_text = std::getenv("AMDF_CTS_GPU_NATIVE_IDENTITY");
    if (!selected_text) {
      return;
    }
    amdf_endpoint_native_identity_t selected = {};
    ASSERT_TRUE(amdf::cts::ParseNativeIdentity(selected_text, &selected))
        << "invalid AMDF_CTS_GPU_NATIVE_IDENTITY: " << selected_text;

    const amdf_api_t* api = nullptr;
    IREE_ASSERT_OK(IREE_HAL_AMD_STATUS_FROM_AMDF(
        amdf_query_api(AMDF_ABI_VERSION_LATEST, AMDF_ABI_VERSION_LATEST, &api),
        "amdf_query_api"));
    IREE_ASSERT_OK(
        iree_hal_amd_fabric_create(api, AMDF_NATIVE_LIFETIME_INSTANCE,
                                   iree_allocator_system(), &discovery_));
    const void* extension = nullptr;
    IREE_ASSERT_OK(IREE_HAL_AMD_STATUS_FROM_AMDF(
        api->query_extension(AMDF_EXTENSION_GPU, AMDF_GPU_EXTENSION_VERSION_1,
                             AMDF_GPU_EXTENSION_VERSION_LATEST, &extension),
        "query_extension(GPU)"));
    const auto* gpu = static_cast<const amdf_gpu_api_t*>(extension);
    for (uint32_t i = 0; i < discovery_->endpoint_count; ++i) {
      const amdf_endpoint_summary_t* summary = &discovery_->endpoints[i];
      if (summary->engine_kind != AMDF_ENGINE_KIND_GPU) {
        continue;
      }
      amdf_endpoint_t* endpoint = nullptr;
      IREE_ASSERT_OK(IREE_HAL_AMD_STATUS_FROM_AMDF(
          api->endpoint_open(discovery_->instance, &summary->id, &endpoint),
          "endpoint_open"));
      amdf_endpoint_info_t info = {
          .type = AMDF_STRUCTURE_TYPE_ENDPOINT_INFO,
          .structure_size = sizeof(info),
      };
      iree_status_t status = IREE_HAL_AMD_STATUS_FROM_AMDF(
          api->endpoint_query_info(endpoint, &info), "endpoint_query_info");
      const bool matches =
          iree_status_is_ok(status) &&
          amdf::cts::NativeIdentityIsEqual(info.native_identity, selected);
      amdf_gpu_endpoint_info_t gpu_info = {
          .type = AMDF_STRUCTURE_TYPE_GPU_ENDPOINT_INFO,
          .structure_size = sizeof(gpu_info),
      };
      if (matches) {
        status = iree_status_join(
            status, IREE_HAL_AMD_STATUS_FROM_AMDF(
                        gpu->endpoint_query_info(endpoint, &gpu_info),
                        "gpu.endpoint_query_info"));
      }
      const amdf_status_t close_status = api->endpoint_close(endpoint);
      if (!amdf_status_is_ok(close_status)) {
        iree_hal_amd_fabric_retain(discovery_);
      }
      IREE_ASSERT_OK(iree_status_join(
          status,
          IREE_HAL_AMD_STATUS_FROM_AMDF(close_status, "endpoint_close")));
      if (!matches) {
        continue;
      }
      selected_architecture_ = amdf_gpu_endpoint_architecture(&gpu_info);
      if (gpu_info.unique_id) {
        std::snprintf(selected_gpu_path_, sizeof(selected_gpu_path_),
                      "GPU-%016" PRIx64, gpu_info.unique_id);
      }
      std::snprintf(selected_path_, sizeof(selected_path_),
                    "id/%016" PRIx64 "%016" PRIx64, summary->id.words[0],
                    summary->id.words[1]);
      return;
    }
    FAIL() << "AMDF_CTS_GPU_NATIVE_IDENTITY does not identify an enumerated "
              "GPU: "
           << selected_text;
  }

  void Create(
      size_t index, iree_string_view_t path,
      iree_string_view_t scheme = iree_string_view_empty(),
      iree_string_view_t maximum_queue_count = iree_string_view_empty()) {
    if (iree_string_view_is_empty(scheme)) {
      scheme = scheme_;
    }
    auto params = iree_hal_device_create_params_default();
    params.proactor_pool = proactors_;
    const iree_string_pair_t options[] = {
        {.key = IREE_SV("maximum_queue_count"), .value = maximum_queue_count}};
    iree::Status status = iree_hal_driver_create_device_by_path(
        driver_, scheme, path,
        iree_string_view_is_empty(maximum_queue_count) ? 0 : 1, options,
        &params, allocators_[index].allocator(), &devices_[index]);
    IREE_ASSERT_OK(status);
    EXPECT_TRUE(
        iree_string_view_equal(iree_hal_device_id(devices_[index]), scheme_));
  }

  void Run(size_t index, uint32_t maximum_queue_count) {
    iree_hal_device_t* device = devices_[index];
    const iree_hal_queue_family_t* family =
        iree_hal_device_queue_family(device, 0);
    const iree_hal_queue_family_spec_t* family_spec =
        iree_hal_queue_family_spec(family);
    ASSERT_EQ(family_spec->provisioned_queue_count, 1u);
    ASSERT_EQ(family_spec->maximum_queue_count, maximum_queue_count);
    EXPECT_EQ(
        iree_any_bit_set(family_spec->flags,
                         IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_DYNAMIC_ACQUISITION),
        maximum_queue_count > 1);
    std::vector<iree_hal_queue_t*> queues(maximum_queue_count);
    queues[0] = iree_hal_device_queue(device, 0, 0);
    ASSERT_NE(queues[0], nullptr);
    iree_hal_queue_params_t queue_params;
    iree_hal_queue_params_initialize(&queue_params);
    std::vector<Ref<iree_hal_queue_t>> acquired(maximum_queue_count - 1);
    for (uint32_t i = 1; i < maximum_queue_count; ++i) {
      IREE_ASSERT_OK(
          iree_hal_queue_acquire(family, &queue_params, acquired[i - 1].out()));
      queues[i] = acquired[i - 1];
    }
    if (maximum_queue_count > 1) {
      Ref<iree_hal_queue_t> excess;
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_RESOURCE_EXHAUSTED,
          iree_hal_queue_acquire(family, &queue_params, excess.out()));
      EXPECT_EQ(excess.get(), nullptr);
    }
    iree_hal_semaphore_t** semaphore = &semaphores_[index];
    IREE_ASSERT_OK(
        iree_hal_semaphore_create(device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
                                  IREE_HAL_SEMAPHORE_FLAG_NONE, semaphore));
    // Submit consumers first so completion requires every queue to progress
    // independently of the others' unresolved dependencies.
    for (uint32_t i = maximum_queue_count; i > 0; --i) {
      iree_hal_queue_t* queue = queues[i - 1];
      uint64_t before = i - 1, after = i;
      IREE_ASSERT_OK(iree_hal_queue_barrier(
          queue, {i > 1 ? 1u : 0u, semaphore, &before}, {1, semaphore, &after},
          nullptr, IREE_HAL_QUEUE_BARRIER_FLAG_NONE));
    }
    IREE_ASSERT_OK(iree_hal_semaphore_wait(*semaphore, maximum_queue_count,
                                           iree_infinite_timeout(),
                                           IREE_ASYNC_WAIT_FLAG_NONE));
  }

  // Public registry retaining the canonical AMD driver until explicitly freed.
  iree_hal_driver_registry_t* registry_ = nullptr;
  // Independent reference acquired through the RDNA scheme.
  iree_hal_driver_t* driver_ = nullptr;
  // Query-only owner used to resolve the runner's selected physical GPU.
  iree_hal_amd_fabric_t* discovery_ = nullptr;
  // Exact endpoint path selected by AMDF_CTS_GPU_NATIVE_IDENTITY, when set.
  char selected_path_[36] = {};
  // Persistent identity alias for the same runner-selected GPU, when present.
  char selected_gpu_path_[21] = {};
  // Architecture of the selected endpoint, established by passive discovery.
  amdf_gpu_architecture_t selected_architecture_ =
      AMDF_GPU_ARCHITECTURE_UNKNOWN;
  // Architecture-local namespace containing the selected physical endpoint.
  iree_string_view_t scheme_ = {};
  // Dense position of the selected endpoint in its scheme-local view.
  iree_host_size_t ordinal_ = 0;
  // Public discovery rows, independent of native execution resources.
  iree_hal_device_info_t* infos_ = nullptr;
  // Number of discovery rows in the selected scheme.
  iree_host_size_t count_ = 0;
  // Process progress service supplied to public device construction.
  iree_async_proactor_pool_t* proactors_ = nullptr;
  // Tracks allocations through synchronous final device destruction.
  std::array<DeviceAllocator, 2> allocators_;
  // Independently provisioned devices sharing one native fabric.
  std::array<iree_hal_device_t*, 2> devices_ = {};
  // Cross-queue dependencies and final completions observed by this test.
  std::array<iree_hal_semaphore_t*, 2> semaphores_ = {};
};

TEST_F(DriverTest, DefaultAndNativeIdentityRetainOneOwner) {
  for (auto scheme : {IREE_SV("rdna"), IREE_SV("cdna"), IREE_SV("amdgpu")}) {
    iree_hal_driver_t* alias = nullptr;
    IREE_ASSERT_OK(
        iree_hal_driver_registry_acquire_driver(registry_, scheme, &alias));
    EXPECT_EQ(driver_, alias);
    iree_hal_driver_release(alias);
  }

  iree_host_size_t gpu_count = 0;
  iree_hal_device_info_t* gpu_infos = nullptr;
  IREE_ASSERT_OK(iree_hal_driver_query_available_devices(
      driver_, IREE_SV("amdgpu"), iree_allocator_system(), &gpu_count,
      &gpu_infos));
  iree_string_view_t gpu_path = iree_string_view_empty();
  for (iree_host_size_t i = 0; i < gpu_count; ++i) {
    if (gpu_infos[i].device_id == infos_[ordinal_].device_id) {
      gpu_path = gpu_infos[i].path;
      break;
    }
  }
  std::string gpu_path_storage;
  if (!iree_string_view_is_empty(gpu_path)) {
    gpu_path_storage.assign(gpu_path.data, gpu_path.size);
  }
  iree_allocator_free(iree_allocator_system(), gpu_infos);
  ASSERT_FALSE(gpu_path_storage.empty())
      << "Selected GPU is unavailable through amdgpu";

  auto params = iree_hal_device_create_params_default();
  params.proactor_pool = proactors_;
  const iree_string_pair_t invalid[] = {
      {.key = IREE_SV("columns"), .value = IREE_SV("1")}};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_driver_create_device_by_id(
          driver_, infos_[ordinal_].device_id, IREE_ARRAYSIZE(invalid), invalid,
          &params, allocators_[0].allocator(), &devices_[0]));
  ASSERT_EQ(devices_[0], nullptr);

  // The registry selects PROCESS native lifetime for host registration. Both
  // devices must share that owner: KFD cannot reacquire a destroyed primary VM.
  char ordinal[32];
  std::snprintf(ordinal, sizeof(ordinal), "%" PRIhsz, ordinal_);
  Create(0, ordinal_ ? iree_make_cstring_view(ordinal) : IREE_SV(""));
  if (HasFatalFailure()) {
    return;
  }
  Create(1, iree_make_cstring_view(gpu_path_storage.c_str()), IREE_SV("amdgpu"),
         IREE_SV("1"));
  if (HasFatalFailure()) {
    return;
  }
  iree_hal_driver_release(driver_);
  driver_ = nullptr;
  iree_hal_driver_registry_free(registry_);
  registry_ = nullptr;
  Run(0, 4);
  Run(1, 1);
}

}  // namespace
