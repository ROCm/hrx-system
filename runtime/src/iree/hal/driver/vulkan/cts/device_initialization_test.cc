// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <vulkan/vulkan.h>

#include <cstdlib>
#include <cstring>

#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/base/internal/dynamic_library.h"
#include "iree/base/target_platform.h"
#include "iree/hal/api.h"
#include "iree/hal/driver/vulkan/api.h"
#include "iree/testing/gtest.h"

namespace {

struct LoaderFilterState {
  // System loader entry point wrapped by the filtered loader.
  PFN_vkGetInstanceProcAddr get_instance_proc_addr;
  // Device resolver captured while the instance table is loaded.
  PFN_vkGetDeviceProcAddr get_device_proc_addr;
  // Required symbol withheld by the filtered loader, or an empty string.
  const char* omitted_symbol;
};

LoaderFilterState loader_filter;

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
FilteredGetDeviceProcAddr(VkDevice device, const char* symbol) {
  if (std::strcmp(symbol, loader_filter.omitted_symbol) == 0) {
    return nullptr;
  }
  return loader_filter.get_device_proc_addr(device, symbol);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
FilteredGetInstanceProcAddr(VkInstance instance, const char* symbol) {
  if (std::strcmp(symbol, loader_filter.omitted_symbol) == 0) {
    return nullptr;
  }
  PFN_vkVoidFunction function =
      loader_filter.get_instance_proc_addr(instance, symbol);
  if (function && std::strcmp(symbol, "vkGetDeviceProcAddr") == 0) {
    loader_filter.get_device_proc_addr =
        reinterpret_cast<PFN_vkGetDeviceProcAddr>(function);
    return reinterpret_cast<PFN_vkVoidFunction>(&FilteredGetDeviceProcAddr);
  }
  return function;
}

iree_status_t IREE_API_PTR FailProactorCreate(
    iree_async_proactor_options_t options, iree_allocator_t allocator,
    iree_async_proactor_t** out_proactor) {
  (void)options;
  (void)allocator;
  *out_proactor = nullptr;
  return iree_make_status(IREE_STATUS_ABORTED,
                          "injected proactor construction failure");
}

int RunDeviceConstruction(
    const char* omitted_symbol,
    iree_async_proactor_pool_proactor_create_fn_t proactor_create,
    iree_status_code_t expected_status_code) {
  iree_allocator_t host_allocator = iree_allocator_system();

  iree_async_proactor_pool_options_t pool_options =
      iree_async_proactor_pool_options_default();
  if (proactor_create) {
    pool_options.proactor_create = proactor_create;
  }
  iree_async_proactor_pool_t* proactor_pool = nullptr;
  iree_status_t status = iree_async_proactor_pool_create(
      1, /*node_ids=*/nullptr, pool_options, host_allocator, &proactor_pool);

  iree_dynamic_library_t* loader_library = nullptr;
  iree_hal_vulkan_syms_t* driver_syms = nullptr;
  if (iree_status_is_ok(status)) {
    if (omitted_symbol) {
#if defined(IREE_PLATFORM_WINDOWS)
      const char* loader_names[] = {"vulkan-1.dll"};
#elif defined(IREE_PLATFORM_ANDROID)
      const char* loader_names[] = {"libvulkan.so"};
#elif defined(IREE_PLATFORM_APPLE)
      const char* loader_names[] = {
          "libvulkan.1.dylib",
          "libvulkan.dylib",
          "libMoltenVK.dylib",
      };
#else
      const char* loader_names[] = {"libvulkan.so.1", "libvulkan.so"};
#endif  // IREE_PLATFORM_WINDOWS
      status = iree_dynamic_library_load_from_files(
          IREE_ARRAYSIZE(loader_names), loader_names,
          IREE_DYNAMIC_LIBRARY_FLAG_NODELETE, host_allocator, &loader_library);
      void* get_instance_proc_addr = nullptr;
      if (iree_status_is_ok(status)) {
        status = iree_dynamic_library_lookup_symbol(
            loader_library, "vkGetInstanceProcAddr", &get_instance_proc_addr);
      }
      loader_filter = {
          .get_instance_proc_addr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
              get_instance_proc_addr),
          .get_device_proc_addr = nullptr,
          .omitted_symbol = omitted_symbol,
      };
      if (iree_status_is_ok(status)) {
        status = iree_hal_vulkan_syms_create(
            reinterpret_cast<void*>(&FilteredGetInstanceProcAddr),
            host_allocator, &driver_syms);
      }
    } else {
      status = iree_hal_vulkan_syms_create_from_system_loader(host_allocator,
                                                              &driver_syms);
    }
  }

  iree_hal_driver_t* driver = nullptr;
  if (iree_status_is_ok(status)) {
    iree_hal_vulkan_driver_options_t driver_options;
    iree_hal_vulkan_driver_options_initialize(&driver_options);
    status =
        iree_hal_vulkan_driver_create(IREE_SV("vulkan"), &driver_options,
                                      driver_syms, host_allocator, &driver);
  }

  iree_hal_device_t* device = nullptr;
  if (iree_status_is_ok(status)) {
    iree_hal_device_create_params_t create_params =
        iree_hal_device_create_params_default();
    create_params.proactor_pool = proactor_pool;
    status = iree_hal_driver_create_default_device(driver, &create_params,
                                                   host_allocator, &device);
  }

  const iree_status_code_t actual_status_code = iree_status_code(status);
  const bool has_expected_device = expected_status_code == IREE_STATUS_OK
                                       ? device != nullptr
                                       : device == nullptr;
  const bool matches =
      actual_status_code == expected_status_code && has_expected_device;
  if (!matches) {
    iree_status_fprint(stderr, status);
  }
  iree_status_free(status);
  iree_hal_device_release(device);
  iree_hal_driver_release(driver);
  iree_async_proactor_pool_release(proactor_pool);
  iree_hal_vulkan_syms_release(driver_syms);
  iree_dynamic_library_release(loader_library);
  return matches ? 0 : 1;
}

TEST(VulkanDeviceInitializationDeathTest, ProactorFailurePreservesStatus) {
  ASSERT_EXIT(
      {
        std::_Exit(RunDeviceConstruction(/*omitted_symbol=*/nullptr,
                                         &FailProactorCreate,
                                         IREE_STATUS_ABORTED));
      },
      ::testing::ExitedWithCode(0), "");
}

#if !IREE_HAL_VULKAN_LIBVULKAN_STATIC

TEST(VulkanDeviceInitializationDeathTest,
     MissingInstanceDestroyPreservesStatus) {
  ASSERT_EXIT(
      {
        std::_Exit(RunDeviceConstruction("vkDestroyInstance",
                                         /*proactor_create=*/nullptr,
                                         IREE_STATUS_NOT_FOUND));
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(VulkanDeviceInitializationDeathTest, MissingDeviceDestroyPreservesStatus) {
  ASSERT_EXIT(
      {
        std::_Exit(RunDeviceConstruction("vkDestroyDevice",
                                         /*proactor_create=*/nullptr,
                                         IREE_STATUS_NOT_FOUND));
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(VulkanDeviceInitializationDeathTest,
     FilteredLoaderPreservesNormalConstruction) {
  ASSERT_EXIT(
      {
        std::_Exit(RunDeviceConstruction(/*omitted_symbol=*/"",
                                         /*proactor_create=*/nullptr,
                                         IREE_STATUS_OK));
      },
      ::testing::ExitedWithCode(0), "");
}

#endif  // !IREE_HAL_VULKAN_LIBVULKAN_STATIC

}  // namespace
