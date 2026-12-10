// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

#include "hrx_runtime.h"
#include "iree/base/internal/dynamic_library.h"
#include "iree/base/threading/affinity.h"
#include "iree/base/threading/numa.h"
#include "iree/base/threading/thread.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

template <typename T>
T Resolve(iree_dynamic_library_t* library, const char* name) {
  void* symbol = nullptr;
  IREE_EXPECT_OK(iree_dynamic_library_lookup_symbol(library, name, &symbol));
  return reinterpret_cast<T>(symbol);
}

struct RuntimeApi {
  // Constructs one independent public runtime owner.
  decltype(&hrx_runtime_create) runtime_create = nullptr;
  // Releases one public runtime reference.
  decltype(&hrx_runtime_release) runtime_release = nullptr;
  // Returns the shared library's system allocator value.
  decltype(&hrx_host_allocator_system) allocator = nullptr;
  // Constructs a public device group from URI requests.
  decltype(&hrx_device_group_create) group_create = nullptr;
  // Releases one public device-group reference.
  decltype(&hrx_device_group_release) group_release = nullptr;
  // Queries the immutable public device count.
  decltype(&hrx_device_group_device_count) device_count = nullptr;
  // Reads a public status code without consuming the status.
  decltype(&hrx_status_code) status_code = nullptr;
  // Formats a public status into library-owned message storage.
  decltype(&hrx_status_to_string) status_to_string = nullptr;
  // Releases status message storage through the loaded library.
  decltype(&hrx_status_free_message) status_free_message = nullptr;
  // Consumes a public status through the loaded library.
  decltype(&hrx_status_ignore) status_ignore = nullptr;
};

RuntimeApi ResolveRuntimeApi(iree_dynamic_library_t* library) {
  return {
      .runtime_create =
          Resolve<decltype(&hrx_runtime_create)>(library, "hrx_runtime_create"),
      .runtime_release = Resolve<decltype(&hrx_runtime_release)>(
          library, "hrx_runtime_release"),
      .allocator = Resolve<decltype(&hrx_host_allocator_system)>(
          library, "hrx_host_allocator_system"),
      .group_create = Resolve<decltype(&hrx_device_group_create)>(
          library, "hrx_device_group_create"),
      .group_release = Resolve<decltype(&hrx_device_group_release)>(
          library, "hrx_device_group_release"),
      .device_count = Resolve<decltype(&hrx_device_group_device_count)>(
          library, "hrx_device_group_device_count"),
      .status_code =
          Resolve<decltype(&hrx_status_code)>(library, "hrx_status_code"),
      .status_to_string = Resolve<decltype(&hrx_status_to_string)>(
          library, "hrx_status_to_string"),
      .status_free_message = Resolve<decltype(&hrx_status_free_message)>(
          library, "hrx_status_free_message"),
      .status_ignore =
          Resolve<decltype(&hrx_status_ignore)>(library, "hrx_status_ignore"),
  };
}

std::string FormatStatus(const RuntimeApi& api, hrx_status_t status) {
  if (hrx_status_is_ok(status)) {
    return "OK";
  }
  char* message = nullptr;
  size_t length = 0;
  hrx_status_t format_status = api.status_to_string(status, &message, &length);
  std::string result = message ? std::string(message, length)
                               : "<<could not format hrx_status_t>>";
  api.status_free_message(message);
  api.status_ignore(format_status);
  return result;
}

TEST(HrxRuntimeLifecycleTest, ReopensSharedRuntimeAfterGroupRelease) {
  const char* path = std::getenv("HRX_TEST_RUNTIME_LIBRARY");
  ASSERT_NE(path, nullptr);
  for (int generation = 0; generation < 3; ++generation) {
    SCOPED_TRACE(generation);
    const auto begin = [generation](const char* operation) {
      std::fprintf(stderr, "HRX runtime generation %d entering %s\n",
                   generation, operation);
      std::fflush(stderr);
    };
    begin("library load");
    iree_dynamic_library_t* raw_library = nullptr;
    IREE_ASSERT_OK(iree_dynamic_library_load_from_file(
        path, IREE_DYNAMIC_LIBRARY_FLAG_NONE, iree_allocator_system(),
        &raw_library));
    std::unique_ptr<iree_dynamic_library_t,
                    decltype(&iree_dynamic_library_release)>
        library(raw_library, iree_dynamic_library_release);
    begin("symbol resolution");
    const RuntimeApi api = ResolveRuntimeApi(library.get());
    ASSERT_NE(api.runtime_create, nullptr);
    ASSERT_NE(api.runtime_release, nullptr);
    ASSERT_NE(api.allocator, nullptr);
    ASSERT_NE(api.group_create, nullptr);
    ASSERT_NE(api.group_release, nullptr);
    ASSERT_NE(api.device_count, nullptr);
    ASSERT_NE(api.status_code, nullptr);
    ASSERT_NE(api.status_to_string, nullptr);
    ASSERT_NE(api.status_free_message, nullptr);
    ASSERT_NE(api.status_ignore, nullptr);
    const auto consume_status = [&](hrx_status_t status) {
      const hrx_status_code_t code = api.status_code(status);
      api.status_ignore(status);
      return code;
    };
    hrx_runtime_t runtime = nullptr;
    begin("runtime create");
    ASSERT_EQ(HRX_STATUS_OK, consume_status(api.runtime_create(
                                 nullptr, api.allocator(), &runtime)));
    hrx_device_group_t group = nullptr;
    const hrx_device_create_params_t params = {.uri = "amdgpu://0"};
    begin("device group create");
    const hrx_status_t status = api.group_create(runtime, 1, &params, &group);
    begin("runtime release");
    api.runtime_release(runtime);
    ASSERT_EQ(HRX_STATUS_OK, consume_status(status));
    EXPECT_EQ(api.device_count(group), 1u);
    begin("device group release");
    api.group_release(group);
    // Drop the application's loader reference before reopening. HRX owns the
    // module reference required by its retained native connection.
    begin("library release");
    library.reset();
  }
}

#if defined(IREE_PLATFORM_LINUX)
TEST(HrxRuntimeLifecycleTest, RestrictedCpuBudgetCreatesAutomaticGpuPlacement) {
  const char* path = std::getenv("HRX_TEST_RUNTIME_LIBRARY");
  ASSERT_NE(path, nullptr);
  iree_dynamic_library_t* raw_library = nullptr;
  IREE_ASSERT_OK(iree_dynamic_library_load_from_file(
      path, IREE_DYNAMIC_LIBRARY_FLAG_NONE, iree_allocator_system(),
      &raw_library));
  std::unique_ptr<iree_dynamic_library_t,
                  decltype(&iree_dynamic_library_release)>
      library(raw_library, iree_dynamic_library_release);
  const RuntimeApi api = ResolveRuntimeApi(library.get());
  ASSERT_NE(api.runtime_create, nullptr);
  ASSERT_NE(api.runtime_release, nullptr);
  ASSERT_NE(api.allocator, nullptr);
  ASSERT_NE(api.group_create, nullptr);
  ASSERT_NE(api.group_release, nullptr);
  ASSERT_NE(api.status_code, nullptr);
  ASSERT_NE(api.status_to_string, nullptr);
  ASSERT_NE(api.status_free_message, nullptr);
  ASSERT_NE(api.status_ignore, nullptr);

  iree_thread_affinity_set_t available_processors;
  IREE_ASSERT_OK(iree_thread_affinity_query_current(&available_processors));
  uint32_t selected_node = UINT32_MAX;
  iree_host_size_t selected_processor =
      IREE_THREAD_AFFINITY_MAX_PROCESSOR_COUNT;
  const iree_bitmap_t online_nodes = iree_numa_online_nodes();
  for (uint32_t node_id = 0; node_id < online_nodes.bit_count; ++node_id) {
    if (!iree_bitmap_test(online_nodes, node_id)) {
      continue;
    }
    iree_thread_affinity_set_t node_processors;
    IREE_ASSERT_OK(iree_thread_affinity_query_node(
        node_id, &available_processors, &node_processors));
    const iree_host_size_t processor =
        iree_thread_affinity_set_find_first_set(&node_processors, 0);
    if (processor < IREE_THREAD_AFFINITY_MAX_PROCESSOR_COUNT) {
      // Prefer the highest eligible node so multi-node runners exercise a
      // placement distinct from the usual first endpoint attachment.
      selected_node = node_id;
      selected_processor = processor;
    }
  }
  ASSERT_NE(selected_node, UINT32_MAX);
  ASSERT_LT(selected_processor, IREE_THREAD_AFFINITY_MAX_PROCESSOR_COUNT);
  SCOPED_TRACE(testing::Message() << "selected NUMA node " << selected_node
                                  << " CPU " << selected_processor);

  struct State {
    // Dynamically loaded public HRX entry points, live through thread join.
    RuntimeApi api;
    // Public device construction result, consumed by the joining test.
    hrx_status_t status = hrx_ok_status();
    // Effective affinity observed immediately before public construction.
    iree_thread_affinity_set_t observed_processors = {};
    // Native affinity query result owned by the joining test.
    iree_status_t observed_status = iree_ok_status();
  } state = {.api = api};
  const iree_thread_create_params_t thread_params = {
      .name = IREE_SV("hrx-gpu-budget"),
      .initial_affinity =
          {
              .id_assigned = 1,
              .id = static_cast<uint32_t>(selected_processor),
          },
      .initial_processor_set = &available_processors,
  };
  iree_thread_t* constructor = nullptr;
  IREE_ASSERT_OK(iree_thread_create(
      +[](void* user_data) -> int {
        auto* state = static_cast<State*>(user_data);
        state->observed_status =
            iree_thread_affinity_query_current(&state->observed_processors);
        if (!iree_status_is_ok(state->observed_status)) {
          return 0;
        }
        hrx_runtime_t runtime = nullptr;
        state->status = state->api.runtime_create(
            nullptr, state->api.allocator(), &runtime);
        if (!hrx_status_is_ok(state->status)) {
          return 0;
        }
        hrx_device_group_t group = nullptr;
        const hrx_device_create_params_t params = {.uri = "amdgpu://0"};
        state->status = state->api.group_create(runtime, 1, &params, &group);
        state->api.runtime_release(runtime);
        if (hrx_status_is_ok(state->status)) {
          state->api.group_release(group);
        }
        return 0;
      },
      &state, thread_params, iree_allocator_system(), &constructor));
  iree_thread_release(constructor);

  IREE_EXPECT_OK(iree_status_clone(state.observed_status));
  const iree_bitmap_t observed_processors =
      iree_thread_affinity_set_bitmap(&state.observed_processors);
  EXPECT_EQ(iree_bitmap_count(observed_processors), 1u);
  EXPECT_TRUE(iree_bitmap_test(observed_processors, selected_processor));
  const std::string status_message = FormatStatus(api, state.status);
  const hrx_status_code_t status_code = api.status_code(state.status);
  api.status_ignore(state.status);
  state.status = hrx_ok_status();
  iree_status_free(state.observed_status);
  state.observed_status = iree_ok_status();
  EXPECT_EQ(status_code, HRX_STATUS_OK) << status_message;
}
#endif  // IREE_PLATFORM_LINUX

}  // namespace
