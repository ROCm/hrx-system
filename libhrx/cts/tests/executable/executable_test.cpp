// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <string>

#include "hrx_test_fixture.hpp"
#include "libhrx/cts/core/amdgpu_executable_test_data.hpp"

namespace {

// Kernels defined by libhrx/cts/tests/executable/executable_kernels.c, the
// source compiled into the HSACO this test loads. Nothing else in that source
// becomes an export, so these names are the loaded executable's whole export
// table.
constexpr const char* kFixtureKernelNames[] = {
    "hrx_noop",
    "hrx_read_repeated",
    "hrx_store_output",
    "hrx_transform_padded_parameters",
    "hrx_store_exact_workitem_indices",
    "hrx_report_dispatch_size",
    "hrx_gated_store_output",
    "hrx_transform_nested_pointers",
};

std::string gpu_architecture(hrx_device_t device) {
  std::array<char, 64> arch = {};
  REQUIRE_OK(hrx().device_get_property(device, HRX_DEVICE_PROPERTY_ARCHITECTURE,
                                       arch.data(), arch.size()));
  return std::string(arch.data());
}

class GraphVisibilityTest : public HrxTestFixture {
 protected:
  void Initialize() {
    if (!is_gpu()) {
      SKIP("Native executable dispatch is GPU-only");
    }
    const auto hsaco =
        hrx_cts::FindAmdgpuExecutableTestImage(gpu_architecture(device_));
    if (!hsaco.file) {
      SKIP("No build-time HSACO test asset for this GPU");
    }
    hrx_queue_t queue = FindProvisionedQueue(
        device_, HRX_QUEUE_ROLE_DISPATCH | HRX_QUEUE_ROLE_TRANSFER);
    hrx_executable_target_info_t target_info = {};
    REQUIRE_OK(hrx().queue_select_executable_target(
        queue, {.data = "amdgpu", .size = sizeof("amdgpu") - 1},
        HRX_EXECUTABLE_TARGET_KIND_FLAG_EXACT, &target_info));
    const hrx_executable_load_options_t load_options = {
        .flags = HRX_EXECUTABLE_LOAD_FLAG_ALLOW_OPTIMIZATION,
    };
    REQUIRE_OK(hrx().executable_load_data(
        queue, target_info.target,
        {.data = hsaco.file->data, .data_length = hsaco.file->size},
        &load_options, &executable_));
    REQUIRE_OK(hrx().executable_lookup_export_by_name(
        executable_, "hrx_transform_padded_parameters", &ordinal_));
    REQUIRE_OK(hrx().executable_export_info(executable_, ordinal_, &info_));
    REQUIRE_OK(hrx().stream_create(queue, 0, &stream_));
    const hrx_buffer_params_t params = {
        .type = HRX_MEMORY_TYPE_HOST_LOCAL | HRX_MEMORY_TYPE_HOST_COHERENT |
                HRX_MEMORY_TYPE_DEVICE_VISIBLE,
        .access = HRX_MEMORY_ACCESS_ALL,
        .usage = HRX_BUFFER_USAGE_DEFAULT | HRX_BUFFER_USAGE_MAPPING_PERSISTENT,
    };
    REQUIRE_OK(hrx().allocator_allocate_buffer(
        hrx().device_allocator(device_), params, kWordCount * sizeof(uint32_t),
        &buffer_));
    void* mapped = nullptr;
    REQUIRE_OK(hrx().buffer_map(buffer_, HRX_MAP_READ | HRX_MAP_WRITE, 0,
                                kWordCount * sizeof(uint32_t), &mapped));
    words_ = static_cast<uint32_t*>(mapped);
    callback_.words = words_;
    REQUIRE_OK(hrx().graph_create(device_, 0, &graph_));
  }

  ~GraphVisibilityTest() {
    if (gate_) {
      ReportHrxTestFailure("Release pending graph work",
                           hrx().semaphore_signal(gate_, 1));
    }
    if (other_stream_) {
      ReportHrxTestFailure(
          "Other stream graph completion",
          hrx().stream_synchronize(other_stream_, HRX_WAIT_FLAG_NONE));
    }
    if (stream_) {
      ReportHrxTestFailure(
          "Graph completion",
          hrx().stream_synchronize(stream_, HRX_WAIT_FLAG_NONE));
    }
    hrx().graph_exec_release(exec_);
    hrx().graph_release(graph_);
    if (words_) {
      ReportHrxTestFailure("Buffer unmap", hrx().buffer_unmap(buffer_));
    }
    hrx().buffer_release(buffer_);
    hrx().stream_release(stream_);
    hrx().stream_release(other_stream_);
    hrx().executable_release(executable_);
    hrx().semaphore_release(gate_);
  }

  void CreateOtherStream() {
    const uint32_t family_ordinal =
        hrx().queue_get_family_ordinal(hrx().stream_get_queue(stream_));
    hrx_queue_family_info_t family;
    REQUIRE_OK(
        hrx().device_query_queue_family(device_, family_ordinal, &family));
    if (!family.supports_acquisition) {
      SKIP("compute queue family does not support acquiring another queue");
    }
    hrx_queue_t queue = nullptr;
    REQUIRE_OK(hrx().queue_acquire(device_, family_ordinal, nullptr, &queue));
    hrx_status_t status = hrx().stream_create(queue, 0, &other_stream_);
    hrx().queue_release(queue);
    REQUIRE_OK(status);
  }

  hrx_graph_node_t AddTransform(size_t input_word, size_t output_word,
                                hrx_graph_node_t dependency = nullptr) {
    // HAL constants are densely packed independently of native ABI padding.
    const uint16_t bias = 7;
    const uint32_t scale = 3;
    std::array<uint8_t, sizeof(bias) + sizeof(scale)> constants;
    std::memcpy(constants.data(), &bias, sizeof(bias));
    std::memcpy(constants.data() + sizeof(bias), &scale, sizeof(scale));
    const hrx_buffer_ref_t bindings[] = {
        {buffer_, input_word * sizeof(uint32_t), sizeof(uint32_t)},
        {buffer_, output_word * sizeof(uint32_t), sizeof(uint32_t)},
    };
    const hrx_graph_kernel_node_attrs_t attrs = {
        executable_,
        ordinal_,
        {
            .workgroup_count = {1, 1, 1},
            .workgroup_size =
                {
                    info_->workgroup_size[0],
                    info_->workgroup_size[1],
                    info_->workgroup_size[2],
                },
        },
        constants.data(),
        constants.size(),
        bindings,
        std::size(bindings),
        HRX_DISPATCH_FLAG_NONE,
    };
    hrx_graph_node_t node = nullptr;
    REQUIRE_OK(hrx().graph_add_kernel_node(graph_,
                                           dependency ? &dependency : nullptr,
                                           dependency ? 1 : 0, &attrs, &node));
    return node;
  }

  static constexpr size_t kWordCount = 256;
  // Code object shared by every node in this fixture's graph.
  hrx_executable_t executable_ = nullptr;
  // Export computing output = input * 3 + 7.
  uint32_t ordinal_ = 0;
  // Reflected workgroup dimensions for the loaded export.
  const hrx_executable_export_info_t* info_ = nullptr;
  // Timeline joined before inspecting or releasing mapped storage.
  hrx_stream_t stream_ = nullptr;
  // Optional independent stream exercising executable reuse across timelines.
  hrx_stream_t other_stream_ = nullptr;
  // Optional host-controlled dependency, released before teardown joins work.
  hrx_semaphore_t gate_ = nullptr;
  // Coherent host allocation retained through all replays.
  hrx_buffer_t buffer_ = nullptr;
  // Persistent mapping, kept live until after the last host observation.
  uint32_t* words_ = nullptr;
  // Recorded graph owning its captured arguments.
  hrx_graph_t graph_ = nullptr;
  // Reusable executable released before the graph and its buffers.
  hrx_graph_exec_t exec_ = nullptr;
  // Callback state outliving submitted work even when an assertion fails.
  struct {
    // Persistent input/output mapping, owned by the test fixture.
    uint32_t* words = nullptr;
    // Value read before any subsequent GPU work can publish it.
    uint32_t observed = 0;
    // Number of callback invocations, checked after stream completion.
    uint32_t calls = 0;
  } callback_;
};

}  // namespace

TEST_CASE_METHOD(HrxTestFixture, "executable_load_lookup_dispatch") {
  if (!is_gpu()) {
    SUCCEED("Native executable dispatch is GPU-only");
    return;
  }

  std::string arch = gpu_architecture(device_);
  if (arch.empty() || arch == "unknown") {
    SUCCEED("Skipping native executable CTS: unknown GPU architecture");
    return;
  }

  hrx_cts::AmdgpuExecutableTestImage hsaco =
      hrx_cts::FindAmdgpuExecutableTestImage(arch);
  if (!hsaco.file) {
    SUCCEED("Skipping native executable CTS: no build-time HSACO test asset");
    return;
  }

  hrx_executable_t executable = nullptr;
  hrx_queue_t queue = FindProvisionedQueue(
      device_, HRX_QUEUE_ROLE_DISPATCH | HRX_QUEUE_ROLE_TRANSFER);
  hrx_executable_target_info_t target_info = {};
  REQUIRE_OK(hrx().queue_select_executable_target(
      queue, {.data = "amdgpu", .size = sizeof("amdgpu") - 1},
      HRX_EXECUTABLE_TARGET_KIND_FLAG_EXACT, &target_info));
  const hrx_executable_load_options_t load_options = {
      .flags = HRX_EXECUTABLE_LOAD_FLAG_ALLOW_OPTIMIZATION,
  };
  REQUIRE_OK(hrx().executable_load_data(
      queue, target_info.target,
      {.data = hsaco.file->data, .data_length = hsaco.file->size},
      &load_options, &executable));
  REQUIRE(executable != nullptr);

  hrx().executable_retain(executable);
  hrx().executable_release(executable);

  size_t export_count = 0;
  REQUIRE_OK(hrx().executable_export_count(executable, &export_count));
  REQUIRE(export_count == std::size(kFixtureKernelNames));

  // A count says nothing about which kernels it counted. Resolving every
  // fixture name to an ordinal of its own pairs with it to say the export table
  // is exactly this set.
  std::array<bool, std::size(kFixtureKernelNames)> ordinal_seen = {};
  for (const char* kernel_name : kFixtureKernelNames) {
    INFO("kernel " << kernel_name);
    uint32_t ordinal = UINT32_MAX;
    REQUIRE_OK(hrx().executable_lookup_export_by_name(executable, kernel_name,
                                                      &ordinal));
    REQUIRE(ordinal < export_count);
    REQUIRE(!ordinal_seen[ordinal]);
    ordinal_seen[ordinal] = true;
  }

  uint32_t noop_ordinal = UINT32_MAX;
  REQUIRE_OK(hrx().executable_lookup_export_by_name(executable, "hrx_noop",
                                                    &noop_ordinal));
  REQUIRE(noop_ordinal < export_count);

  uint32_t store_ordinal = UINT32_MAX;
  REQUIRE_OK(hrx().executable_lookup_export_by_name(
      executable, "hrx_store_output", &store_ordinal));
  REQUIRE(store_ordinal < export_count);
  REQUIRE(store_ordinal != noop_ordinal);

  const hrx_executable_export_info_t* noop_info = nullptr;
  REQUIRE_OK(
      hrx().executable_export_info(executable, noop_ordinal, &noop_info));
  REQUIRE(noop_info != nullptr);
  REQUIRE(std::string(noop_info->name.data, noop_info->name.size) ==
          "hrx_noop");
  REQUIRE(noop_info->constant_byte_length == 0);
  REQUIRE(noop_info->binding_count == 0);
  REQUIRE(noop_info->parameter_count == 0);
  REQUIRE(noop_info->parameters == nullptr);
  REQUIRE((noop_info->parameter_layout_flags &
           HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE) != 0);
  REQUIRE(noop_info->workgroup_size[0] >= 1);
  REQUIRE(noop_info->workgroup_size[1] >= 1);
  REQUIRE(noop_info->workgroup_size[2] >= 1);

  const hrx_executable_export_info_t* store_info = nullptr;
  REQUIRE_OK(
      hrx().executable_export_info(executable, store_ordinal, &store_info));
  REQUIRE(store_info != nullptr);
  REQUIRE(std::string(store_info->name.data, store_info->name.size) ==
          "hrx_store_output");
  REQUIRE(store_info->constant_byte_length == sizeof(uint32_t));
  REQUIRE(store_info->binding_count == 1);
  REQUIRE(store_info->parameter_count == 2);
  REQUIRE(store_info->parameters != nullptr);
  REQUIRE((store_info->parameter_layout_flags &
           HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE) != 0);
  REQUIRE(store_info->parameters[0].type ==
          HRX_EXECUTABLE_PARAMETER_TYPE_BINDING);
  REQUIRE(store_info->parameters[0].size == 8);
  REQUIRE(store_info->parameters[0].dense_offset == 0);
  REQUIRE(store_info->parameters[0].native_offset == 0);
  REQUIRE(store_info->parameters[1].type ==
          HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT);
  REQUIRE(store_info->parameters[1].size == 4);
  REQUIRE(store_info->parameters[1].dense_offset == 0);
  REQUIRE(store_info->parameters[1].native_offset == 8);
  REQUIRE(store_info->workgroup_size[0] >= 1);
  REQUIRE(store_info->workgroup_size[1] >= 1);
  REQUIRE(store_info->workgroup_size[2] >= 1);

  uint32_t offset_eight_ordinal = UINT32_MAX;
  REQUIRE_OK(hrx().executable_lookup_export_by_name(
      executable, "hrx_store_exact_workitem_indices", &offset_eight_ordinal));
  const hrx_executable_export_info_t* offset_eight_info = nullptr;
  REQUIRE_OK(hrx().executable_export_info(executable, offset_eight_ordinal,
                                          &offset_eight_info));
  REQUIRE(offset_eight_info != nullptr);
  REQUIRE(offset_eight_info->parameter_count == 2);
  REQUIRE(offset_eight_info->parameters != nullptr);
  REQUIRE(offset_eight_info->parameters[0].type ==
          HRX_EXECUTABLE_PARAMETER_TYPE_CONSTANT);
  REQUIRE(offset_eight_info->parameters[0].size == 4);
  REQUIRE(offset_eight_info->parameters[0].native_offset == 0);
  REQUIRE(offset_eight_info->parameters[1].type ==
          HRX_EXECUTABLE_PARAMETER_TYPE_BINDING);
  REQUIRE(offset_eight_info->parameters[1].size == 8);
  REQUIRE(offset_eight_info->parameters[1].native_offset == 8);

  const hrx_executable_export_info_t* rejected_info = nullptr;
  hrx_status_t ordinal_status = hrx().executable_export_info(
      executable, static_cast<uint32_t>(export_count), &rejected_info);
  REQUIRE(hrx().status_code(ordinal_status) == HRX_STATUS_OUT_OF_RANGE);
  hrx().status_ignore(ordinal_status);

  hrx_stream_t stream = nullptr;
  REQUIRE_OK(hrx().stream_create(queue, 0, &stream));
  REQUIRE(stream != nullptr);

  const hrx_dispatch_config_t noop_config = {
      .workgroup_count = {1, 1, 1},
      .workgroup_size = {noop_info->workgroup_size[0],
                         noop_info->workgroup_size[1],
                         noop_info->workgroup_size[2]},
  };
  REQUIRE_OK(hrx().stream_dispatch(stream, executable, noop_ordinal,
                                   &noop_config,
                                   /*constants=*/nullptr, /*constants_size=*/0,
                                   /*bindings=*/nullptr, /*binding_count=*/0,
                                   HRX_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS));

  constexpr size_t kDispatchWordCount = 128;
  hrx_buffer_t output = nullptr;
  REQUIRE_OK(hrx().buffer_allocate(
      stream, kDispatchWordCount * sizeof(uint32_t),
      HRX_MEMORY_TYPE_DEVICE_LOCAL, HRX_BUFFER_USAGE_DEFAULT, &output));
  REQUIRE(output != nullptr);

  const uint32_t expected = 0xFEED1234u;
  const hrx_buffer_ref_t bindings[] = {{
      /* .buffer = */ output,
      /* .offset = */ 0,
      /* .length = */ sizeof(uint32_t),
  }};
  const hrx_dispatch_config_t store_config = {
      .workgroup_count = {1, 1, 1},
      .workgroup_size = {store_info->workgroup_size[0],
                         store_info->workgroup_size[1],
                         store_info->workgroup_size[2]},
  };
  REQUIRE_OK(hrx().stream_dispatch(
      stream, executable, store_ordinal, &store_config, &expected,
      sizeof(expected), bindings, std::size(bindings), HRX_DISPATCH_FLAG_NONE));
  REQUIRE_OK(hrx().stream_synchronize(stream, HRX_WAIT_FLAG_NONE));

  uint32_t actual = 0;
  REQUIRE_OK(hrx().synchronous_d2h_linear(transfer_queue_, output, 0, &actual,
                                          sizeof(actual)));
  REQUIRE(actual == expected);

  // The direct API targets an exact queue without joining the stream timeline.
  // The completed stream work above supplies the initial dependency boundary.
  hrx_queue_t direct_queue =
      FindProvisionedQueue(device_, HRX_QUEUE_ROLE_DISPATCH);
  hrx_semaphore_t completion = nullptr;
  REQUIRE_OK(hrx().semaphore_create(device_, 0, &completion));
  uint64_t completion_value = 1;
  const hrx_semaphore_list_t signals = {&completion, &completion_value, 1};
  const uint32_t direct_expected = 0xABCD4321u;
  const hrx_barrier_list_t no_payload_acquire = {};
  const hrx_memory_barrier_t store_access = {
      .source_scope = HRX_ACCESS_SCOPE_DISPATCH_WRITE,
      .target_scope = HRX_ACCESS_SCOPE_MEMORY_READ,
  };
  const hrx_barrier_t release = {
      .source_stage_mask = HRX_EXECUTION_STAGE_DISPATCH,
      .flags = HRX_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
      .memory_barrier_count = 1,
      .memory_barriers = &store_access,
  };
  const hrx_barrier_list_t after = {1, &release};
  const hrx_queue_barriers_t barriers = {&no_payload_acquire, &after};
  REQUIRE_OK(hrx().queue_dispatch(
      direct_queue, nullptr, &signals, executable, store_ordinal, &store_config,
      &direct_expected, sizeof(direct_expected), bindings, std::size(bindings),
      &barriers, HRX_DISPATCH_FLAG_NONE));
  REQUIRE_OK(hrx().semaphore_wait(completion, completion_value, UINT64_MAX,
                                  HRX_WAIT_FLAG_NONE));
  REQUIRE_OK(hrx().synchronous_d2h_linear(transfer_queue_, output, 0, &actual,
                                          sizeof(actual)));
  REQUIRE(actual == direct_expected);

  // Exact extents are derived from workitem_count instead of rounding the
  // final workgroup up. Exercise both a complete and a partial final group
  // through immediate recording, direct submission, and reusable graphs.
  constexpr uint32_t kExactWorkgroupSize = 64;
  const hrx_buffer_ref_t exact_binding = {
      output, 0, kDispatchWordCount * sizeof(uint32_t)};
  std::array<uint32_t, kDispatchWordCount> exact_words;
  const auto reset_exact_output = [&] {
    exact_words.fill(UINT32_MAX);
    REQUIRE_OK(hrx().synchronous_h2d_linear(
        transfer_queue_, exact_words.data(), output, 0,
        exact_words.size() * sizeof(uint32_t)));
  };
  const auto check_exact_output = [&](uint32_t workitem_count) {
    exact_words.fill(0);
    REQUIRE_OK(hrx().synchronous_d2h_linear(
        transfer_queue_, output, 0, exact_words.data(),
        exact_words.size() * sizeof(uint32_t)));
    for (uint32_t i = 0; i < exact_words.size(); ++i) {
      CAPTURE(workitem_count, i);
      REQUIRE(exact_words[i] == (i < workitem_count ? i + 1 : UINT32_MAX));
    }
  };
  for (uint32_t workitem_count : {uint32_t{128}, uint32_t{100}}) {
    CAPTURE(workitem_count);
    const hrx_dispatch_config_t exact_config = {
        .workgroup_count = {(workitem_count + kExactWorkgroupSize - 1) /
                                kExactWorkgroupSize,
                            1, 1},
        .workgroup_size = {kExactWorkgroupSize, 1, 1},
        .workitem_count = {workitem_count, 1, 1},
    };

    reset_exact_output();
    REQUIRE_OK(hrx().stream_dispatch(
        stream, executable, offset_eight_ordinal, &exact_config,
        &kExactWorkgroupSize, sizeof(kExactWorkgroupSize), &exact_binding, 1,
        HRX_DISPATCH_FLAG_NONE));
    REQUIRE_OK(hrx().stream_synchronize(stream, HRX_WAIT_FLAG_NONE));
    check_exact_output(workitem_count);

    reset_exact_output();
    ++completion_value;
    REQUIRE_OK(hrx().queue_dispatch(
        direct_queue, nullptr, &signals, executable, offset_eight_ordinal,
        &exact_config, &kExactWorkgroupSize, sizeof(kExactWorkgroupSize),
        &exact_binding, 1, &barriers, HRX_DISPATCH_FLAG_NONE));
    REQUIRE_OK(hrx().semaphore_wait(completion, completion_value, UINT64_MAX,
                                    HRX_WAIT_FLAG_NONE));
    check_exact_output(workitem_count);

    reset_exact_output();
    hrx_graph_t exact_graph = nullptr;
    REQUIRE_OK(hrx().graph_create(device_, 0, &exact_graph));
    const hrx_graph_kernel_node_attrs_t exact_attrs = {
        .executable = executable,
        .export_ordinal = offset_eight_ordinal,
        .config = exact_config,
        .constants = &kExactWorkgroupSize,
        .constants_size = sizeof(kExactWorkgroupSize),
        .bindings = &exact_binding,
        .binding_count = 1,
        .flags = HRX_DISPATCH_FLAG_NONE,
    };
    REQUIRE_OK(hrx().graph_add_kernel_node(exact_graph, nullptr, 0,
                                           &exact_attrs, nullptr));
    hrx_graph_exec_t exact_exec = nullptr;
    REQUIRE_OK(hrx().graph_instantiate(
        exact_graph, hrx().stream_get_queue(stream), 0, &exact_exec));
    REQUIRE_OK(hrx().graph_exec_launch(exact_exec, stream));
    REQUIRE_OK(hrx().stream_synchronize(stream, HRX_WAIT_FLAG_NONE));
    check_exact_output(workitem_count);
    hrx().graph_exec_release(exact_exec);
    hrx().graph_release(exact_graph);
  }

  // A valid nonzero request must be admitted, while an impossible request
  // proves each public path actually forwards the byte count to the backend.
  hrx_dispatch_config_t dynamic_config = noop_config;
  dynamic_config.dynamic_workgroup_local_memory_bytes = 256;
  REQUIRE_OK(hrx().stream_dispatch(stream, executable, noop_ordinal,
                                   &dynamic_config, nullptr, 0, nullptr, 0,
                                   HRX_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS));
  REQUIRE_OK(hrx().stream_synchronize(stream, HRX_WAIT_FLAG_NONE));
  ++completion_value;
  REQUIRE_OK(hrx().queue_dispatch(direct_queue, nullptr, &signals, executable,
                                  noop_ordinal, &dynamic_config, nullptr, 0,
                                  nullptr, 0, nullptr,
                                  HRX_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS));
  REQUIRE_OK(hrx().semaphore_wait(completion, completion_value, UINT64_MAX,
                                  HRX_WAIT_FLAG_NONE));
  hrx_graph_t dynamic_graph = nullptr;
  REQUIRE_OK(hrx().graph_create(device_, 0, &dynamic_graph));
  hrx_graph_kernel_node_attrs_t dynamic_attrs = {
      .executable = executable,
      .export_ordinal = noop_ordinal,
      .config = dynamic_config,
      .flags = HRX_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS,
  };
  REQUIRE_OK(hrx().graph_add_kernel_node(dynamic_graph, nullptr, 0,
                                         &dynamic_attrs, nullptr));
  hrx_graph_exec_t dynamic_exec = nullptr;
  REQUIRE_OK(hrx().graph_instantiate(
      dynamic_graph, hrx().stream_get_queue(stream), 0, &dynamic_exec));
  REQUIRE_OK(hrx().graph_exec_launch(dynamic_exec, stream));
  REQUIRE_OK(hrx().stream_synchronize(stream, HRX_WAIT_FLAG_NONE));
  hrx().graph_exec_release(dynamic_exec);
  hrx().graph_release(dynamic_graph);

  dynamic_config.dynamic_workgroup_local_memory_bytes = UINT32_MAX;
  hrx_status_t oversized_status = hrx().stream_dispatch(
      stream, executable, noop_ordinal, &dynamic_config, nullptr, 0, nullptr, 0,
      HRX_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS);
  hrx_status_code_t oversized_code = hrx().status_code(oversized_status);
  hrx().status_ignore(oversized_status);
  REQUIRE(oversized_code == HRX_STATUS_OUT_OF_MEMORY);
  ++completion_value;
  oversized_status = hrx().queue_dispatch(
      direct_queue, nullptr, &signals, executable, noop_ordinal,
      &dynamic_config, nullptr, 0, nullptr, 0, nullptr,
      HRX_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS);
  oversized_code = hrx().status_code(oversized_status);
  hrx().status_ignore(oversized_status);
  REQUIRE(oversized_code == HRX_STATUS_OUT_OF_MEMORY);
  --completion_value;
  dynamic_graph = nullptr;
  REQUIRE_OK(hrx().graph_create(device_, 0, &dynamic_graph));
  dynamic_attrs.config = dynamic_config;
  REQUIRE_OK(hrx().graph_add_kernel_node(dynamic_graph, nullptr, 0,
                                         &dynamic_attrs, nullptr));
  dynamic_exec = nullptr;
  oversized_status = hrx().graph_instantiate(
      dynamic_graph, hrx().stream_get_queue(stream), 0, &dynamic_exec);
  oversized_code = hrx().status_code(oversized_status);
  hrx().status_ignore(oversized_status);
  REQUIRE(oversized_code == HRX_STATUS_OUT_OF_MEMORY);
  REQUIRE(dynamic_exec == nullptr);
  hrx().graph_release(dynamic_graph);

  // A feature-specific queue must carry cooperative execution through all
  // public dispatch forms. The store kernel makes each accepted launch
  // observable without depending on grid-synchronization implementation data.
  const uint32_t dispatch_family = hrx().queue_get_family_ordinal(queue);
  hrx_queue_family_info_t dispatch_family_info = {};
  REQUIRE_OK(hrx().device_query_queue_family(device_, dispatch_family,
                                             &dispatch_family_info));
  if (dispatch_family_info.features & HRX_QUEUE_FEATURE_COOPERATIVE_DISPATCH) {
    const hrx_queue_params_t cooperative_params = {
        .features = HRX_QUEUE_FEATURE_COOPERATIVE_DISPATCH,
    };
    hrx_queue_t cooperative_queue = nullptr;
    REQUIRE_OK(hrx().queue_acquire(device_, dispatch_family,
                                   &cooperative_params, &cooperative_queue));
    hrx_queue_params_t acquired_params = {};
    REQUIRE_OK(hrx().queue_query_params(cooperative_queue, &acquired_params));
    REQUIRE(acquired_params.features == HRX_QUEUE_FEATURE_COOPERATIVE_DISPATCH);
    hrx_stream_t cooperative_stream = nullptr;
    REQUIRE_OK(hrx().stream_create(cooperative_queue, 0, &cooperative_stream));

    const uint32_t cooperative_stream_value = 0xC0011234u;
    REQUIRE_OK(hrx().stream_dispatch(
        cooperative_stream, executable, store_ordinal, &store_config,
        &cooperative_stream_value, sizeof(cooperative_stream_value), bindings,
        std::size(bindings), HRX_DISPATCH_FLAG_COOPERATIVE));
    REQUIRE_OK(
        hrx().stream_synchronize(cooperative_stream, HRX_WAIT_FLAG_NONE));
    REQUIRE_OK(hrx().synchronous_d2h_linear(transfer_queue_, output, 0, &actual,
                                            sizeof(actual)));
    REQUIRE(actual == cooperative_stream_value);

    const uint32_t cooperative_queue_value = 0xC0021234u;
    ++completion_value;
    REQUIRE_OK(hrx().queue_dispatch(
        cooperative_queue, nullptr, &signals, executable, store_ordinal,
        &store_config, &cooperative_queue_value,
        sizeof(cooperative_queue_value), bindings, std::size(bindings),
        &barriers, HRX_DISPATCH_FLAG_COOPERATIVE));
    REQUIRE_OK(hrx().semaphore_wait(completion, completion_value, UINT64_MAX,
                                    HRX_WAIT_FLAG_NONE));
    REQUIRE_OK(hrx().synchronous_d2h_linear(transfer_queue_, output, 0, &actual,
                                            sizeof(actual)));
    REQUIRE(actual == cooperative_queue_value);

    const uint32_t cooperative_graph_value = 0xC0031234u;
    const hrx_graph_kernel_node_attrs_t cooperative_attrs = {
        .executable = executable,
        .export_ordinal = store_ordinal,
        .config = store_config,
        .constants = &cooperative_graph_value,
        .constants_size = sizeof(cooperative_graph_value),
        .bindings = bindings,
        .binding_count = std::size(bindings),
        .flags = HRX_DISPATCH_FLAG_COOPERATIVE,
    };
    hrx_graph_t cooperative_graph = nullptr;
    REQUIRE_OK(hrx().graph_create(device_, 0, &cooperative_graph));
    REQUIRE_OK(hrx().graph_add_kernel_node(cooperative_graph, nullptr, 0,
                                           &cooperative_attrs, nullptr));
    hrx_graph_exec_t cooperative_exec = nullptr;
    REQUIRE_OK(hrx().graph_instantiate(cooperative_graph, cooperative_queue, 0,
                                       &cooperative_exec));
    REQUIRE_OK(hrx().graph_exec_launch(cooperative_exec, cooperative_stream));
    REQUIRE_OK(
        hrx().stream_synchronize(cooperative_stream, HRX_WAIT_FLAG_NONE));
    REQUIRE_OK(hrx().synchronous_d2h_linear(transfer_queue_, output, 0, &actual,
                                            sizeof(actual)));
    REQUIRE(actual == cooperative_graph_value);

    hrx().graph_exec_release(cooperative_exec);
    hrx().graph_release(cooperative_graph);
    hrx().stream_release(cooperative_stream);
    hrx().queue_release(cooperative_queue);
  }

  // Invalid public bindings must unwind both inline and overflow translation
  // storage before native acceptance, without advancing the caller's timeline.
  const uint64_t completed_before_rejections = completion_value;
  ++completion_value;
  for (size_t binding_count : {size_t{1}, size_t{16}, size_t{17}}) {
    CAPTURE(binding_count);
    std::array<hrx_buffer_ref_t, 17> invalid_bindings;
    invalid_bindings.fill(bindings[0]);
    invalid_bindings[binding_count - 1].buffer = nullptr;
    hrx_status_t status = hrx().queue_dispatch(
        queue, nullptr, &signals, executable, store_ordinal, &store_config,
        &direct_expected, sizeof(direct_expected), invalid_bindings.data(),
        binding_count, nullptr, HRX_DISPATCH_FLAG_NONE);
    const hrx_status_code_t code = hrx().status_code(status);
    hrx().status_ignore(status);
    if (code == HRX_STATUS_OK) {
      // Retire unexpectedly accepted work before reporting the failure.
      REQUIRE_OK(hrx().semaphore_wait(completion, completion_value, UINT64_MAX,
                                      HRX_WAIT_FLAG_NONE));
    }
    CHECK(code == HRX_STATUS_INVALID_ARGUMENT);
    uint64_t current_value = 0;
    REQUIRE_OK(hrx().semaphore_query(completion, &current_value));
    CHECK(current_value == completed_before_rejections);
  }
  hrx().semaphore_release(completion);

  hrx().buffer_release(output);
  hrx().stream_release(stream);
  hrx().executable_release(executable);
}

TEST_CASE_METHOD(GraphVisibilityTest,
                 "graph_kernel_acquires_coherent_host_input") {
  Initialize();
  const size_t input_word = GENERATE(size_t{0}, size_t{64});
  const size_t output_word = input_word + 128;
  AddTransform(input_word, output_word);
  REQUIRE_OK(hrx().graph_instantiate(graph_, hrx().stream_get_queue(stream_), 0,
                                     &exec_));
  for (uint32_t replay = 0; replay < 16; ++replay) {
    CAPTURE(input_word, replay);
    const uint32_t sentinel = 0x12345678u + replay;
    const uint32_t input = 0x100u + replay;
    std::fill_n(words_, kWordCount, sentinel);
    words_[input_word] = input;
    REQUIRE_OK(hrx().graph_exec_launch(exec_, stream_));
    REQUIRE_OK(hrx().stream_synchronize(stream_, HRX_WAIT_FLAG_NONE));
    for (size_t i = 0; i < kWordCount; ++i) {
      CAPTURE(i);
      const uint32_t expected = i == input_word    ? input
                                : i == output_word ? input * 3 + 7
                                                   : sentinel;
      REQUIRE(words_[i] == expected);
    }
  }
}

TEST_CASE_METHOD(GraphVisibilityTest,
                 "graph_replays_chain_coherent_data_without_host_waits") {
  Initialize();
  AddTransform(0, 0);
  REQUIRE_OK(hrx().graph_instantiate(graph_, hrx().stream_get_queue(stream_), 0,
                                     &exec_));
  for (uint32_t batch = 0; batch < 8; ++batch) {
    CAPTURE(batch);
    const uint32_t sentinel = 0x12345678u + batch;
    std::fill_n(words_, kWordCount, sentinel);
    uint32_t expected = 0x100u + batch;
    words_[0] = expected;
    for (uint32_t replay = 0; replay < 16; ++replay) {
      REQUIRE_OK(hrx().graph_exec_launch(exec_, stream_));
      expected = expected * 3 + 7;
    }
    REQUIRE_OK(hrx().stream_synchronize(stream_, HRX_WAIT_FLAG_NONE));
    REQUIRE(words_[0] == expected);
    for (size_t i = 1; i < kWordCount; ++i) {
      CAPTURE(i);
      REQUIRE(words_[i] == sentinel);
    }
  }
}

TEST_CASE_METHOD(GraphVisibilityTest,
                 "graph_orders_dependent_transfers_and_dispatches") {
  Initialize();
  constexpr uint32_t kInput = 0x102u;
  const hrx_graph_fill_buffer_node_attrs_t fill_attrs = {
      .dst = {buffer_, 0, sizeof(uint32_t)},
      .pattern = kInput,
      .pattern_size = sizeof(uint32_t),
      .region =
          {
              .row_length = sizeof(uint32_t),
              .row_count = 1,
              .slice_count = 1,
          },
  };
  hrx_graph_node_t fill = nullptr;
  REQUIRE_OK(
      hrx().graph_add_fill_buffer_node(graph_, nullptr, 0, &fill_attrs, &fill));
  const hrx_graph_copy_buffer_node_attrs_t input_copy_attrs = {
      .src = {buffer_, 0, sizeof(uint32_t)},
      .dst = {buffer_, 64 * sizeof(uint32_t), sizeof(uint32_t)},
      .region =
          {
              .row_length = sizeof(uint32_t),
              .row_count = 1,
              .slice_count = 1,
          },
  };
  hrx_graph_node_t input_copy = nullptr;
  REQUIRE_OK(hrx().graph_add_copy_buffer_node(graph_, &fill, 1,
                                              &input_copy_attrs, &input_copy));
  const auto first_dispatch = AddTransform(64, 128, input_copy);
  const auto second_dispatch = AddTransform(128, 192, first_dispatch);
  const hrx_graph_copy_buffer_node_attrs_t output_copy_attrs = {
      .src = {buffer_, 192 * sizeof(uint32_t), sizeof(uint32_t)},
      .dst = {buffer_, 224 * sizeof(uint32_t), sizeof(uint32_t)},
      .region =
          {
              .row_length = sizeof(uint32_t),
              .row_count = 1,
              .slice_count = 1,
          },
  };
  REQUIRE_OK(hrx().graph_add_copy_buffer_node(graph_, &second_dispatch, 1,
                                              &output_copy_attrs, nullptr));
  REQUIRE_OK(hrx().graph_instantiate(graph_, hrx().stream_get_queue(stream_), 0,
                                     &exec_));
  for (uint32_t replay = 0; replay < 16; ++replay) {
    const uint32_t sentinel = 0x12345678u + replay;
    std::fill_n(words_, kWordCount, sentinel);
    REQUIRE_OK(hrx().graph_exec_launch(exec_, stream_));
    REQUIRE_OK(hrx().stream_synchronize(stream_, HRX_WAIT_FLAG_NONE));
    for (size_t i = 0; i < kWordCount; ++i) {
      CAPTURE(replay, i);
      const uint32_t expected = i == 0 || i == 64 ? kInput
                                : i == 128        ? kInput * 3 + 7
                                : i == 192 || i == 224
                                    ? (kInput * 3 + 7) * 3 + 7
                                    : sentinel;
      REQUIRE(words_[i] == expected);
    }
  }
}

TEST_CASE_METHOD(GraphVisibilityTest,
                 "graph_parallel_replays_order_every_workstream") {
  Initialize();
  const size_t width = GENERATE(size_t{17}, size_t{64});
  const bool cross_stream = GENERATE(false, true);
  if (cross_stream) {
    CreateOtherStream();
  }
  std::array<uint32_t, kWordCount> expected;
  for (size_t i = 0; i < kWordCount; ++i) {
    words_[i] = expected[i] = static_cast<uint32_t>(i + 1);
  }
  for (size_t i = 0; i < width; ++i) {
    AddTransform(i, i);
  }
  REQUIRE_OK(hrx().graph_instantiate(graph_, hrx().stream_get_queue(stream_), 0,
                                     &exec_));
  for (size_t replay = 0; replay < 8; ++replay) {
    auto stream = cross_stream && (replay & 1) ? other_stream_ : stream_;
    REQUIRE_OK(hrx().graph_exec_launch(exec_, stream));
    for (size_t i = 0; i < width; ++i) {
      expected[i] = expected[i] * 3 + 7;
    }
  }
  // The last launch includes every branch of every earlier replay, even when
  // those replays came from another stream. No intermediate host wait is used.
  REQUIRE_OK(hrx().stream_synchronize(cross_stream ? other_stream_ : stream_,
                                      HRX_WAIT_FLAG_NONE));
  for (size_t i = 0; i < kWordCount; ++i) {
    CAPTURE(width, cross_stream, i);
    REQUIRE(words_[i] == expected[i]);
  }
}

TEST_CASE_METHOD(GraphVisibilityTest,
                 "graph_update_preserves_pending_dispatches") {
  Initialize();
  const bool cross_stream = GENERATE(false, true);
  if (cross_stream) {
    CreateOtherStream();
  }
  std::fill_n(words_, kWordCount, 0u);
  words_[0] = 13;
  AddTransform(0, 64);
  REQUIRE_OK(hrx().graph_instantiate(graph_, hrx().stream_get_queue(stream_), 0,
                                     &exec_));
  REQUIRE_OK(hrx().semaphore_create(device_, 0, &gate_));
  REQUIRE_OK(hrx().stream_wait_on(stream_, {gate_, 1}));
  REQUIRE_OK(hrx().graph_exec_launch(exec_, stream_));

  hrx().graph_release(graph_);
  graph_ = nullptr;
  REQUIRE_OK(hrx().graph_create(device_, 0, &graph_));
  AddTransform(64, 128);
  REQUIRE_OK(hrx().graph_exec_update(exec_, graph_));
  auto consumer = cross_stream ? other_stream_ : stream_;
  REQUIRE_OK(hrx().graph_exec_launch(exec_, consumer));

  // Only accepted native command buffers retain code and recorded arguments
  // before releasing the producer. The output allocation remains caller-owned.
  hrx().graph_exec_release(exec_);
  exec_ = nullptr;
  hrx().graph_release(graph_);
  graph_ = nullptr;
  hrx().executable_release(executable_);
  executable_ = nullptr;
  REQUIRE_OK(hrx().semaphore_signal(gate_, 1));
  hrx().semaphore_release(gate_);
  gate_ = nullptr;
  REQUIRE_OK(hrx().stream_synchronize(consumer, HRX_WAIT_FLAG_NONE));
  CHECK(words_[64] == 13 * 3 + 7);
  CHECK(words_[128] == (13 * 3 + 7) * 3 + 7);
}

TEST_CASE_METHOD(GraphVisibilityTest,
                 "graph_host_callback_exchanges_coherent_data") {
  Initialize();
  // Reuse the same input address before and after the callback so the consumer
  // must discard the first dispatch's cached copy of the host-written input.
  const hrx_graph_node_t producer = AddTransform(0, 64);
  const hrx_graph_host_call_node_attrs_t host_attrs = {
      [](void* user_data) -> hrx_status_t {
        auto& state = *static_cast<decltype(callback_)*>(user_data);
        state.observed = state.words[64];
        state.words[0] = state.observed + 11;
        ++state.calls;
        return hrx_ok_status();
      },
      &callback_,
  };
  hrx_graph_node_t host_node = nullptr;
  REQUIRE_OK(hrx().graph_add_host_call_node(graph_, &producer, 1, &host_attrs,
                                            &host_node));
  AddTransform(0, 128, host_node);
  REQUIRE_OK(hrx().graph_instantiate(graph_, hrx().stream_get_queue(stream_), 0,
                                     &exec_));
  for (uint32_t replay = 0; replay < 16; ++replay) {
    CAPTURE(replay);
    const uint32_t sentinel = 0x12345678u + replay;
    const uint32_t input = 0x100u + replay;
    std::fill_n(words_, kWordCount, sentinel);
    words_[0] = input;
    REQUIRE_OK(hrx().graph_exec_launch(exec_, stream_));
    REQUIRE_OK(hrx().stream_synchronize(stream_, HRX_WAIT_FLAG_NONE));
    const uint32_t produced = input * 3 + 7;
    const uint32_t consumed = produced + 11;
    REQUIRE(callback_.observed == produced);
    REQUIRE(callback_.calls == replay + 1);
    for (size_t i = 0; i < kWordCount; ++i) {
      CAPTURE(i);
      const uint32_t expected = i == 0     ? consumed
                                : i == 64  ? produced
                                : i == 128 ? consumed * 3 + 7
                                           : sentinel;
      REQUIRE(words_[i] == expected);
    }
  }
}

TEST_CASE_METHOD(HrxTestFixture,
                 "graph_kernel_publishes_coherent_host_output") {
  if (!is_gpu()) {
    SKIP("Native executable dispatch is GPU-only");
  }
  const auto hsaco =
      hrx_cts::FindAmdgpuExecutableTestImage(gpu_architecture(device_));
  if (!hsaco.file) {
    SKIP("No build-time HSACO test asset for this GPU");
  }

  hrx_executable_t executable = nullptr;
  hrx_queue_t queue = FindProvisionedQueue(
      device_, HRX_QUEUE_ROLE_DISPATCH | HRX_QUEUE_ROLE_TRANSFER);
  hrx_executable_target_info_t target_info = {};
  REQUIRE_OK(hrx().queue_select_executable_target(
      queue, {.data = "amdgpu", .size = sizeof("amdgpu") - 1},
      HRX_EXECUTABLE_TARGET_KIND_FLAG_EXACT, &target_info));
  const hrx_executable_load_options_t load_options = {
      .flags = HRX_EXECUTABLE_LOAD_FLAG_ALLOW_OPTIMIZATION,
  };
  REQUIRE_OK(hrx().executable_load_data(
      queue, target_info.target,
      {.data = hsaco.file->data, .data_length = hsaco.file->size},
      &load_options, &executable));
  uint32_t ordinal = 0;
  REQUIRE_OK(hrx().executable_lookup_export_by_name(
      executable, "hrx_store_output", &ordinal));
  const hrx_executable_export_info_t* info = nullptr;
  REQUIRE_OK(hrx().executable_export_info(executable, ordinal, &info));
  hrx_stream_t stream = nullptr;
  REQUIRE_OK(hrx().stream_create(queue, 0, &stream));

  constexpr size_t kWordCount = 256;
  const hrx_buffer_params_t params = {
      .type = HRX_MEMORY_TYPE_HOST_LOCAL | HRX_MEMORY_TYPE_HOST_COHERENT |
              HRX_MEMORY_TYPE_DEVICE_VISIBLE,
      .access = HRX_MEMORY_ACCESS_ALL,
      .usage = HRX_BUFFER_USAGE_DEFAULT | HRX_BUFFER_USAGE_MAPPING_SCOPED |
               HRX_BUFFER_USAGE_MAPPING_PERSISTENT,
  };
  hrx_buffer_t output = nullptr;
  REQUIRE_OK(
      hrx().allocator_allocate_buffer(hrx().device_allocator(device_), params,
                                      kWordCount * sizeof(uint32_t), &output));
  void* mapped = nullptr;
  REQUIRE_OK(hrx().buffer_map(output, HRX_MAP_READ | HRX_MAP_WRITE, 0,
                              kWordCount * sizeof(uint32_t), &mapped));
  auto* words = static_cast<uint32_t*>(mapped);

  for (size_t word_offset : {size_t{0}, size_t{64}}) {
    CAPTURE(word_offset);
    const uint32_t expected = 0xFEED1234u;
    const hrx_buffer_ref_t binding = {output, word_offset * sizeof(uint32_t),
                                      sizeof(uint32_t)};
    const hrx_graph_kernel_node_attrs_t attrs = {
        executable,
        ordinal,
        {
            .workgroup_count = {1, 1, 1},
            .workgroup_size =
                {
                    info->workgroup_size[0],
                    info->workgroup_size[1],
                    info->workgroup_size[2],
                },
        },
        &expected,
        sizeof(expected),
        &binding,
        1,
        HRX_DISPATCH_FLAG_NONE,
    };
    hrx_graph_t graph = nullptr;
    REQUIRE_OK(hrx().graph_create(device_, 0, &graph));
    hrx_graph_node_t node = nullptr;
    REQUIRE_OK(hrx().graph_add_kernel_node(graph, nullptr, 0, &attrs, &node));
    hrx_graph_exec_t exec = nullptr;
    REQUIRE_OK(hrx().graph_instantiate(graph, hrx().stream_get_queue(stream), 0,
                                       &exec));

    for (uint32_t replay = 0; replay < 16; ++replay) {
      CAPTURE(replay);
      const uint32_t sentinel = 0x12345678u + replay;
      std::fill_n(words, kWordCount, sentinel);
      REQUIRE_OK(hrx().graph_exec_launch(exec, stream));
      REQUIRE_OK(hrx().stream_synchronize(stream, HRX_WAIT_FLAG_NONE));
      // Read before any transfer or graph teardown can publish cached writes.
      for (size_t i = 0; i < kWordCount; ++i) {
        CAPTURE(i);
        REQUIRE(words[i] == (i == word_offset ? expected : sentinel));
      }
    }
    hrx().graph_exec_release(exec);
    hrx().graph_release(graph);
  }

  REQUIRE_OK(hrx().buffer_unmap(output));
  hrx().buffer_release(output);
  hrx().stream_release(stream);
  hrx().executable_release(executable);
}
