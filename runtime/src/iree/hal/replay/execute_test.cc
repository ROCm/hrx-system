// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/replay/execute.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "iree/async/frontier_tracker.h"
#include "iree/async/notification.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/hal/driver/task/registration/driver_module.h"
#include "iree/hal/memory/tlsf_pool.h"
#include "iree/hal/replay/file_reader.h"
#include "iree/hal/replay/recorder.h"
#include "iree/hal/slab_pool.h"
#include "iree/hal/testing/mock_device.h"
#include "iree/io/file_contents.h"
#include "iree/io/file_handle.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/testing/temp_file.h"

namespace {

static iree_hal_device_t* CreateTaskDevice() {
  iree_async_proactor_pool_t* proactor_pool = nullptr;
  IREE_CHECK_OK(iree_async_proactor_pool_create(
      1, /*node_ids=*/nullptr, iree_async_proactor_pool_options_default(),
      iree_allocator_system(), &proactor_pool));

  iree_hal_driver_registry_t* registry = nullptr;
  IREE_CHECK_OK(
      iree_hal_driver_registry_allocate(iree_allocator_system(), &registry));
  IREE_CHECK_OK(iree_hal_task_driver_module_register(registry));

  iree_hal_device_create_params_t create_params =
      iree_hal_device_create_params_default();
  create_params.proactor_pool = proactor_pool;

  iree_hal_device_t* device = nullptr;
  iree_status_t status =
      iree_hal_create_device(registry, IREE_SV("task"), &create_params,
                             iree_allocator_system(), &device);
  iree_hal_driver_registry_free(registry);
  iree_async_proactor_pool_release(proactor_pool);
  IREE_CHECK_OK(status);
  return device;
}

static iree_hal_device_group_t* CreateDeviceGroup(
    iree_hal_device_t* const* devices, iree_host_size_t device_count) {
  iree_async_frontier_tracker_t* frontier_tracker = nullptr;
  IREE_CHECK_OK(iree_async_frontier_tracker_create(
      iree_async_frontier_tracker_options_default(), iree_allocator_system(),
      &frontier_tracker));

  iree_hal_device_group_builder_t builder;
  iree_hal_device_group_builder_initialize(&builder, frontier_tracker);
  iree_async_frontier_tracker_release(frontier_tracker);
  for (iree_host_size_t i = 0; i < device_count; ++i) {
    IREE_CHECK_OK(
        iree_hal_device_group_builder_add_device(&builder, devices[i]));
  }

  iree_hal_device_group_t* group = nullptr;
  IREE_CHECK_OK(iree_hal_device_group_builder_finalize(
      &builder, iree_allocator_system(), &group));
  return group;
}

static iree_hal_device_group_t* CreateTaskDeviceGroup() {
  iree_hal_device_t* device = CreateTaskDevice();
  iree_hal_device_t* devices[] = {device};
  iree_hal_device_group_t* group =
      CreateDeviceGroup(devices, IREE_ARRAYSIZE(devices));
  iree_hal_device_release(device);
  return group;
}

static iree_status_t CreateTestPool(iree_hal_device_group_t* group,
                                    iree_hal_buffer_usage_t family_usage,
                                    iree_hal_mapping_mode_t host_mapping_modes,
                                    iree_string_view_t trace_name,
                                    iree_hal_pool_t** out_pool) {
  *out_pool = nullptr;
  iree_hal_device_t* device = iree_hal_device_group_device_at(group, 0);
  const iree_hal_pool_family_access_t family_access = {
      .family = iree_hal_device_queue_family(device, 0),
      .usage = family_usage,
  };
  const iree_hal_memory_access_t host_access =
      host_mapping_modes
          ? static_cast<iree_hal_memory_access_t>(IREE_HAL_MEMORY_ACCESS_ALL)
          : IREE_HAL_MEMORY_ACCESS_NONE;
  const iree_hal_pool_scope_t scope = {
      .family_count = family_usage ? 1u : 0u,
      .families = family_usage ? &family_access : nullptr,
      .host =
          {
              .access = host_access,
              .modes = host_mapping_modes,
              .properties = IREE_HAL_HOST_MEMORY_PROPERTY_NONE,
          },
  };
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  options.trace_name = trace_name;
  return iree_hal_slab_pool_create(group, scope, &options,
                                   iree_allocator_system(), out_pool);
}

static iree_hal_device_group_t* CreateMockExecutableDeviceGroup() {
  iree_hal_mock_device_options_t options;
  iree_hal_mock_device_options_initialize(&options);
  options.identifier = iree_make_cstring_view("mock-executable-device");
  options.executable_loading_enabled = true;

  iree_hal_device_t* device = nullptr;
  IREE_CHECK_OK(
      iree_hal_mock_device_create(&options, iree_allocator_system(), &device));
  iree_hal_device_t* devices[] = {device};
  iree_hal_device_group_t* group =
      CreateDeviceGroup(devices, IREE_ARRAYSIZE(devices));
  iree_hal_device_release(device);
  return group;
}

static iree_hal_replay_recorder_t* CreateHostAllocationRecorder(
    std::vector<uint8_t>* storage,
    const iree_hal_replay_recorder_options_t* options = nullptr) {
  iree_io_file_handle_t* file_handle = nullptr;
  IREE_CHECK_OK(iree_io_file_handle_wrap_host_allocation(
      IREE_IO_FILE_ACCESS_READ | IREE_IO_FILE_ACCESS_WRITE,
      iree_make_byte_span(storage->data(), storage->size()),
      iree_io_file_handle_release_callback_null(), iree_allocator_system(),
      &file_handle));

  iree_hal_replay_recorder_t* recorder = nullptr;
  IREE_CHECK_OK(iree_hal_replay_recorder_create(
      file_handle, options, iree_allocator_system(), &recorder));
  iree_io_file_handle_release(file_handle);
  return recorder;
}

static iree_const_byte_span_t GetCapturedFileContents(
    const std::vector<uint8_t>& storage) {
  iree_hal_replay_file_header_t file_header;
  iree_host_size_t offset = 0;
  IREE_CHECK_OK(iree_hal_replay_file_parse_header(
      iree_make_const_byte_span(storage.data(), storage.size()), &file_header,
      &offset));
  EXPECT_LE(file_header.file_length, storage.size());
  return iree_make_const_byte_span(storage.data(),
                                   (iree_host_size_t)file_header.file_length);
}

static iree_hal_replay_object_id_t FindFileStoragePoolId(
    iree_const_byte_span_t file_contents) {
  iree_hal_replay_file_header_t file_header;
  iree_host_size_t offset = 0;
  IREE_CHECK_OK(
      iree_hal_replay_file_parse_header(file_contents, &file_header, &offset));
  while (offset < file_header.file_length) {
    iree_hal_replay_file_record_t record;
    IREE_CHECK_OK(iree_hal_replay_file_parse_record(file_contents, offset,
                                                    &record, &offset));
    if (record.header.record_type == IREE_HAL_REPLAY_FILE_RECORD_TYPE_OBJECT &&
        record.header.object_type == IREE_HAL_REPLAY_OBJECT_TYPE_FILE &&
        record.header.payload_type ==
            IREE_HAL_REPLAY_PAYLOAD_TYPE_FILE_OBJECT) {
      if (record.payload.data_length <
          sizeof(iree_hal_replay_file_object_payload_t)) {
        ADD_FAILURE() << "captured file object payload is truncated";
        return IREE_HAL_REPLAY_OBJECT_ID_NONE;
      }
      iree_hal_replay_file_object_payload_t payload;
      memcpy(&payload, record.payload.data, sizeof(payload));
      return payload.storage_pool_id;
    }
  }
  return IREE_HAL_REPLAY_OBJECT_ID_NONE;
}

static void ReleaseAlignedHostAllocation(
    void* user_data, iree_io_file_handle_primitive_t primitive) {
  (void)primitive;
  iree_allocator_free_aligned(iree_allocator_system(), user_data);
}

static iree_status_t NoopHostCall(void* user_data, const uint64_t args[4],
                                  iree_hal_host_call_context_t* context) {
  (void)user_data;
  (void)args;
  (void)context;
  return iree_ok_status();
}

typedef struct ReplayScopeCallbackState {
  // Ordered scope event descriptions observed during replay.
  std::vector<std::string>* events;
} ReplayScopeCallbackState;

static iree_status_t RecordReplayScopeEvent(
    void* user_data, const iree_hal_replay_scope_event_t* event) {
  ReplayScopeCallbackState* state = (ReplayScopeCallbackState*)user_data;
  const char* prefix = nullptr;
  switch (event->type) {
    case IREE_HAL_REPLAY_SCOPE_EVENT_TYPE_BEGIN:
      prefix = "begin:";
      break;
    case IREE_HAL_REPLAY_SCOPE_EVENT_TYPE_END:
      prefix = "end:";
      break;
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unknown replay scope event type");
  }
  std::string text(prefix);
  text.append(event->name.data, event->name.size);
  state->events->push_back(text);
  return iree_ok_status();
}

typedef struct MockExecutableFunctionRecord {
  // Number of 32-bit constant words reflected for the function.
  uint8_t constant_count;
  // Number of buffer bindings reflected for the function.
  uint8_t binding_count;
  // Executable function flags byte.
  uint8_t flags;
  // Static workgroup size reflected for the function.
  uint8_t workgroup_size[3];
  // Byte length of the function name in the trailing name storage.
  uint8_t name_length;
  // Native ABI byte offset for one optional reflected buffer binding.
  uint8_t native_abi_offset;
  // Native ABI byte size for the optional reflected buffer binding.
  uint16_t parameter_size;
} MockExecutableFunctionRecord;

static_assert(sizeof(MockExecutableFunctionRecord) == 10);

static std::vector<uint8_t> MakeMockExecutableData(
    uint8_t constant_count, uint8_t binding_count, uint8_t workgroup_size_x,
    uint8_t native_abi_offset = 0, uint16_t parameter_size = 0) {
  const char name[] = "main";
  if (native_abi_offset != 0 && parameter_size == 0) {
    parameter_size = sizeof(void*);
  }
  std::vector<uint8_t> data(
      4 + sizeof(MockExecutableFunctionRecord) + sizeof(name) - 1, 0);
  const uint32_t function_count = 1;
  std::memcpy(data.data(), &function_count, sizeof(function_count));
  const MockExecutableFunctionRecord record = {
      .constant_count = constant_count,
      .binding_count = binding_count,
      .flags = 0,
      .workgroup_size = {workgroup_size_x, 1, 1},
      .name_length = sizeof(name) - 1,
      .native_abi_offset = native_abi_offset,
      .parameter_size = parameter_size,
  };
  std::memcpy(data.data() + 4, &record, sizeof(record));
  std::memcpy(data.data() + 4 + sizeof(record), name, sizeof(name) - 1);
  return data;
}

typedef struct MockExecutableFunction {
  // Function name stored in the executable's trailing name storage.
  const char* name;
  // Number of 32-bit constant words reflected for the function.
  uint8_t constant_count;
  // Number of buffer bindings reflected for the function.
  uint8_t binding_count;
  // Static X dimension reflected for the function's workgroup size.
  uint8_t workgroup_size_x;
} MockExecutableFunction;

static std::vector<uint8_t> MakeNamedMockExecutableData(
    std::initializer_list<MockExecutableFunction> functions) {
  const uint32_t function_count = (uint32_t)functions.size();
  std::vector<uint8_t> data(
      4 + functions.size() * sizeof(MockExecutableFunctionRecord), 0);
  std::memcpy(data.data(), &function_count, sizeof(function_count));

  size_t function_ordinal = 0;
  size_t name_offset = data.size();
  for (const MockExecutableFunction& function_record : functions) {
    const size_t name_length = strlen(function_record.name);
    if (name_length > UINT8_MAX) {
      ADD_FAILURE() << "mock function name too long";
      return {};
    }
    data.resize(data.size() + name_length);

    const MockExecutableFunctionRecord record = {
        .constant_count = function_record.constant_count,
        .binding_count = function_record.binding_count,
        .flags = 0,
        .workgroup_size = {function_record.workgroup_size_x, 1, 1},
        .name_length = (uint8_t)name_length,
        .native_abi_offset = 0,
        .parameter_size = 0,
    };
    std::memcpy(data.data() + 4 + function_ordinal * sizeof(record), &record,
                sizeof(record));
    if (name_length != 0) {
      std::memcpy(data.data() + name_offset, function_record.name, name_length);
      name_offset += name_length;
    }
    ++function_ordinal;
  }
  return data;
}

static void CaptureMockExecutableLoad(iree_const_byte_span_t executable_data,
                                      std::vector<uint8_t>* storage) {
  iree_hal_replay_recorder_t* recorder =
      CreateHostAllocationRecorder(storage, nullptr);

  iree_hal_device_group_t* source_group = CreateMockExecutableDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);
  const iree_hal_executable_target_selection_t target_selection = {
      .family = IREE_SV(IREE_HAL_MOCK_EXECUTABLE_TARGET_FAMILY),
      .target_key = IREE_SV(IREE_HAL_MOCK_EXECUTABLE_TARGET_KEY),
      .kind_flags = IREE_HAL_EXECUTABLE_TARGET_KIND_FLAG_VIRTUAL,
      .physical_device_affinity = 1,
  };
  const iree_hal_executable_target_selection_result_t target_result =
      iree_hal_device_spec_select_executable_target(
          iree_hal_device_spec(wrapped_device), &target_selection);
  ASSERT_EQ(target_result.outcome,
            IREE_HAL_EXECUTABLE_TARGET_SELECTION_OUTCOME_SELECTED);

  iree_hal_executable_load_params_t load_params;
  iree_hal_executable_load_params_initialize(&load_params);
  load_params.executable_data = executable_data;

  iree_hal_executable_t* executable = nullptr;
  IREE_ASSERT_OK(iree_hal_executable_load(
      iree_hal_device_queue_family(wrapped_device, 0), target_result.target,
      &load_params, &executable));

  iree_hal_executable_release(executable);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);
  iree_hal_replay_recorder_release(recorder);
}

static void CorruptFirstCapturedExecutableData(std::vector<uint8_t>* storage) {
  iree_const_byte_span_t file_contents =
      iree_make_const_byte_span(storage->data(), storage->size());
  iree_hal_replay_file_header_t file_header;
  iree_host_size_t record_offset = 0;
  IREE_ASSERT_OK(iree_hal_replay_file_parse_header(file_contents, &file_header,
                                                   &record_offset));
  file_contents = iree_make_const_byte_span(
      storage->data(), static_cast<iree_host_size_t>(file_header.file_length));

  while (record_offset < file_contents.data_length) {
    iree_hal_replay_file_record_t record;
    iree_host_size_t next_record_offset = record_offset;
    IREE_ASSERT_OK(iree_hal_replay_file_parse_record(
        file_contents, record_offset, &record, &next_record_offset));
    if (record.header.payload_type !=
        IREE_HAL_REPLAY_PAYLOAD_TYPE_EXECUTABLE_LOAD) {
      record_offset = next_record_offset;
      continue;
    }

    iree_hal_replay_executable_load_payload_t payload;
    ASSERT_GE(record.payload.data_length, sizeof(payload));
    std::memcpy(&payload, record.payload.data, sizeof(payload));
    const iree_host_size_t data_offset = sizeof(payload) +
                                         payload.target_family_length +
                                         payload.target_key_length;
    ASSERT_GE(payload.executable_data_length, sizeof(uint32_t));
    ASSERT_LE(data_offset + sizeof(uint32_t), record.payload.data_length);
    auto* mutable_payload =
        storage->data() + (record.payload.data - file_contents.data);
    const uint32_t impossible_function_count = 0xFFFFFFFFu;
    std::memcpy(mutable_payload + data_offset, &impossible_function_count,
                sizeof(impossible_function_count));
    return;
  }

  FAIL() << "expected an executable load record";
}

typedef struct TestExecutableSubstitutionState {
  iree_string_view_t source;
  iree_const_byte_span_t executable_data;
  iree_host_size_t invocation_count;
  iree_hal_replay_object_id_t executable_id;
} TestExecutableSubstitutionState;

static iree_status_t TestExecutableSubstitutionCallback(
    void* user_data,
    const iree_hal_replay_executable_substitution_request_t* request,
    iree_hal_replay_executable_substitution_t* out_substitution) {
  TestExecutableSubstitutionState* state =
      (TestExecutableSubstitutionState*)user_data;
  ++state->invocation_count;
  state->executable_id = request->executable_id;
  EXPECT_EQ(request->device_id, 1u);
  EXPECT_EQ(request->executable_id, 2u);
  EXPECT_EQ(std::string_view(request->captured_target->family.data,
                             request->captured_target->family.size),
            std::string_view(IREE_HAL_MOCK_EXECUTABLE_TARGET_FAMILY));
  EXPECT_EQ(std::string_view(request->captured_target->target_key.data,
                             request->captured_target->target_key.size),
            std::string_view(IREE_HAL_MOCK_EXECUTABLE_TARGET_KEY));
  EXPECT_EQ(request->captured_target->kind_flags,
            IREE_HAL_EXECUTABLE_TARGET_KIND_FLAG_VIRTUAL);
  memset(out_substitution, 0, sizeof(*out_substitution));
  out_substitution->substitute = true;
  out_substitution->source = state->source;
  out_substitution->executable_data = state->executable_data;
  return iree_ok_status();
}

TEST(ReplayExecuteTest, ObservesScopeEvents) {
  std::vector<uint8_t> storage(32768, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  IREE_ASSERT_OK(iree_hal_replay_recorder_scope_begin(
      recorder, iree_make_cstring_view("execute")));
  IREE_ASSERT_OK(iree_hal_replay_recorder_scope_end(
      recorder, iree_make_cstring_view("execute")));
  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  std::vector<std::string> events;
  ReplayScopeCallbackState callback_state = {
      .events = &events,
  };
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  options.scope_event_callback.fn = RecordReplayScopeEvent;
  options.scope_event_callback.user_data = &callback_state;

  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, &options,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);

  ASSERT_EQ(events.size(), 2u);
  EXPECT_EQ(events[0], "begin:execute");
  EXPECT_EQ(events[1], "end:execute");
}

TEST(ReplayExecuteTest, ReplaysDynamicQueueAcquisition) {
  std::vector<uint8_t> storage(32768, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));
  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);
  const iree_hal_queue_family_t* queue_family =
      iree_hal_device_queue_family(wrapped_device, /*family_ordinal=*/0);
  ASSERT_NE(nullptr, queue_family);
  EXPECT_EQ(wrapped_device, iree_hal_queue_family_device(queue_family));
  iree_hal_device_t* source_device =
      iree_hal_device_group_device_at(source_group, 0);
  const iree_hal_queue_family_t* source_family =
      iree_hal_device_queue_family(source_device, 0);
  EXPECT_EQ(source_device, iree_hal_queue_family_device(source_family));
  EXPECT_NE(source_family, queue_family);
  EXPECT_EQ(iree_hal_queue_family_spec(source_family),
            iree_hal_queue_family_spec(queue_family));

  iree_hal_queue_params_t queue_params;
  iree_hal_queue_params_initialize(&queue_params);
  queue_params.placement = IREE_HAL_QUEUE_PLACEMENT_DEVICE_LOCAL;
  iree_hal_queue_t* queue = nullptr;
  IREE_ASSERT_OK(iree_hal_queue_acquire(queue_family, &queue_params, &queue));

  EXPECT_EQ(IREE_HAL_QUEUE_PLACEMENT_DEVICE_LOCAL,
            iree_hal_queue_placement(queue));

  iree_hal_semaphore_t* semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device, iree_hal_make_queue_family_affinity(0),
      /*initial_value=*/0, IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &semaphore));
  iree_hal_semaphore_t* signal_semaphores[] = {semaphore};
  uint64_t signal_values[] = {1};
  const iree_hal_semaphore_list_t signal_list = {
      .count = IREE_ARRAYSIZE(signal_semaphores),
      .semaphores = signal_semaphores,
      .payload_values = signal_values,
  };
  IREE_ASSERT_OK(iree_hal_queue_barrier(queue, iree_hal_semaphore_list_empty(),
                                        signal_list, /*barriers=*/NULL,
                                        IREE_HAL_QUEUE_BARRIER_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_wait(semaphore, /*value=*/1,
                                         iree_infinite_timeout(),
                                         IREE_ASYNC_WAIT_FLAG_NONE));

  iree_hal_semaphore_release(semaphore);
  iree_hal_queue_release(queue);
  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  // Observe the replayed request through the same production recorder wrapper.
  // A dropped placement would be recorded as DEFAULT here even on a CPU whose
  // physical storage can satisfy both explicit localities.
  std::vector<uint8_t> replay_storage(32768, 0);
  iree_hal_replay_recorder_t* replay_recorder =
      CreateHostAllocationRecorder(&replay_storage);
  iree_hal_device_group_t* replay_source = CreateTaskDeviceGroup();
  iree_hal_device_group_t* replay_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      replay_recorder, replay_source, iree_allocator_system(), &replay_group));
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, /*options=*/nullptr,
                                              iree_allocator_system()));
  IREE_ASSERT_OK(iree_hal_replay_recorder_close(replay_recorder));
  iree_hal_replay_recorder_release(replay_recorder);
  iree_hal_device_group_release(replay_group);
  iree_hal_device_group_release(replay_source);
  const auto contents = GetCapturedFileContents(replay_storage);
  iree_hal_replay_file_header_t header;
  iree_host_size_t offset = 0;
  IREE_ASSERT_OK(iree_hal_replay_file_parse_header(contents, &header, &offset));
  uint32_t queue_count = 0;
  while (offset < header.file_length) {
    iree_hal_replay_file_record_t record;
    IREE_ASSERT_OK(
        iree_hal_replay_file_parse_record(contents, offset, &record, &offset));
    if (record.header.record_type == IREE_HAL_REPLAY_FILE_RECORD_TYPE_OBJECT &&
        record.header.payload_type ==
            IREE_HAL_REPLAY_PAYLOAD_TYPE_DYNAMIC_QUEUE_OBJECT) {
      iree_hal_replay_dynamic_queue_object_payload_t payload;
      ASSERT_GE(record.payload.data_length, sizeof(payload));
      memcpy(&payload, record.payload.data, sizeof(payload));
      EXPECT_EQ((uint32_t)IREE_HAL_QUEUE_PLACEMENT_DEVICE_LOCAL,
                payload.placement);
      ++queue_count;
    }
  }
  EXPECT_EQ(queue_count, 1u);
}

TEST(ReplayExecuteTest, ExecutesPreparedPlanRepeatedly) {
  std::vector<uint8_t> storage(32768, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  IREE_ASSERT_OK(iree_hal_replay_recorder_scope_begin(
      recorder, iree_make_cstring_view("execute")));
  IREE_ASSERT_OK(iree_hal_replay_recorder_scope_end(
      recorder, iree_make_cstring_view("execute")));
  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  iree_hal_replay_plan_t* plan = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_plan_allocate(GetCapturedFileContents(storage),
                                               iree_allocator_system(), &plan));

  std::vector<std::string> events;
  ReplayScopeCallbackState callback_state = {
      .events = &events,
  };
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  options.scope_event_callback.fn = RecordReplayScopeEvent;
  options.scope_event_callback.user_data = &callback_state;

  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  IREE_EXPECT_OK(iree_hal_replay_plan_execute(plan, replay_group, &options,
                                              iree_allocator_system()));
  IREE_EXPECT_OK(iree_hal_replay_plan_execute(plan, replay_group, &options,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
  iree_hal_replay_plan_free(plan);

  ASSERT_EQ(events.size(), 4u);
  EXPECT_EQ(events[0], "begin:execute");
  EXPECT_EQ(events[1], "end:execute");
  EXPECT_EQ(events[2], "begin:execute");
  EXPECT_EQ(events[3], "end:execute");
}

TEST(ReplayExecuteTest, SubstitutesRecordedExecutablePayload) {
  std::vector<uint8_t> captured_data =
      MakeMockExecutableData(/*constant_count=*/2, /*binding_count=*/3,
                             /*workgroup_size_x=*/4);
  std::vector<uint8_t> replacement_data =
      MakeMockExecutableData(/*constant_count=*/2, /*binding_count=*/3,
                             /*workgroup_size_x=*/4);
  std::vector<uint8_t> storage(32768, 0);
  CaptureMockExecutableLoad(
      iree_make_const_byte_span(captured_data.data(), captured_data.size()),
      &storage);

  TestExecutableSubstitutionState substitution_state = {
      .source = iree_make_cstring_view("replacement.mock"),
      .executable_data = iree_make_const_byte_span(replacement_data.data(),
                                                   replacement_data.size()),
      .invocation_count = 0,
      .executable_id = IREE_HAL_REPLAY_OBJECT_ID_NONE,
  };
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  options.executable_substitution_callback.fn =
      TestExecutableSubstitutionCallback;
  options.executable_substitution_callback.user_data = &substitution_state;

  iree_hal_device_group_t* replay_group = CreateMockExecutableDeviceGroup();
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, &options,
                                              iree_allocator_system()));
  EXPECT_EQ(substitution_state.invocation_count, 1u);
  EXPECT_EQ(substitution_state.executable_id, 2u);
  iree_hal_device_group_release(replay_group);
}

TEST(ReplayExecuteTest, UsesRecordedExecutableMetadataForSubstitution) {
  std::vector<uint8_t> captured_data =
      MakeMockExecutableData(/*constant_count=*/2, /*binding_count=*/3,
                             /*workgroup_size_x=*/4);
  std::vector<uint8_t> replacement_data =
      MakeMockExecutableData(/*constant_count=*/2, /*binding_count=*/3,
                             /*workgroup_size_x=*/4);
  std::vector<uint8_t> storage(32768, 0);
  CaptureMockExecutableLoad(
      iree_make_const_byte_span(captured_data.data(), captured_data.size()),
      &storage);
  CorruptFirstCapturedExecutableData(&storage);

  TestExecutableSubstitutionState substitution_state = {
      .source = iree_make_cstring_view("replacement.mock"),
      .executable_data = iree_make_const_byte_span(replacement_data.data(),
                                                   replacement_data.size()),
      .invocation_count = 0,
      .executable_id = IREE_HAL_REPLAY_OBJECT_ID_NONE,
  };
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  options.executable_substitution_callback.fn =
      TestExecutableSubstitutionCallback;
  options.executable_substitution_callback.user_data = &substitution_state;

  iree_hal_device_group_t* replay_group = CreateMockExecutableDeviceGroup();
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, &options,
                                              iree_allocator_system()));
  EXPECT_EQ(substitution_state.invocation_count, 1u);
  iree_hal_device_group_release(replay_group);
}

TEST(ReplayExecuteTest, SubstitutesRecordedExecutablePayloadByName) {
  std::vector<uint8_t> captured_data = MakeNamedMockExecutableData({
      {
          .name = "first",
          .constant_count = 2,
          .binding_count = 3,
          .workgroup_size_x = 4,
      },
      {
          .name = "second",
          .constant_count = 5,
          .binding_count = 6,
          .workgroup_size_x = 7,
      },
  });
  std::vector<uint8_t> replacement_data = MakeNamedMockExecutableData({
      {
          .name = "second",
          .constant_count = 5,
          .binding_count = 6,
          .workgroup_size_x = 7,
      },
      {
          .name = "first",
          .constant_count = 2,
          .binding_count = 3,
          .workgroup_size_x = 4,
      },
  });
  std::vector<uint8_t> storage(32768, 0);
  CaptureMockExecutableLoad(
      iree_make_const_byte_span(captured_data.data(), captured_data.size()),
      &storage);
  CorruptFirstCapturedExecutableData(&storage);

  TestExecutableSubstitutionState substitution_state = {
      .source = iree_make_cstring_view("replacement.mock"),
      .executable_data = iree_make_const_byte_span(replacement_data.data(),
                                                   replacement_data.size()),
      .invocation_count = 0,
      .executable_id = IREE_HAL_REPLAY_OBJECT_ID_NONE,
  };
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  options.executable_substitution_callback.fn =
      TestExecutableSubstitutionCallback;
  options.executable_substitution_callback.user_data = &substitution_state;

  iree_hal_device_group_t* replay_group = CreateMockExecutableDeviceGroup();
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, &options,
                                              iree_allocator_system()));
  EXPECT_EQ(substitution_state.invocation_count, 1u);
  iree_hal_device_group_release(replay_group);
}

TEST(ReplayExecuteTest, RejectsExecutableSubstitutionAbiMismatch) {
  std::vector<uint8_t> captured_data =
      MakeMockExecutableData(/*constant_count=*/2, /*binding_count=*/3,
                             /*workgroup_size_x=*/4);
  std::vector<uint8_t> replacement_data =
      MakeMockExecutableData(/*constant_count=*/2, /*binding_count=*/4,
                             /*workgroup_size_x=*/4);
  std::vector<uint8_t> storage(32768, 0);
  CaptureMockExecutableLoad(
      iree_make_const_byte_span(captured_data.data(), captured_data.size()),
      &storage);

  TestExecutableSubstitutionState substitution_state = {
      .source = iree_make_cstring_view("replacement.mock"),
      .executable_data = iree_make_const_byte_span(replacement_data.data(),
                                                   replacement_data.size()),
      .invocation_count = 0,
      .executable_id = IREE_HAL_REPLAY_OBJECT_ID_NONE,
  };
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  options.executable_substitution_callback.fn =
      TestExecutableSubstitutionCallback;
  options.executable_substitution_callback.user_data = &substitution_state;

  iree_hal_device_group_t* replay_group = CreateMockExecutableDeviceGroup();
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        iree_hal_replay_execute_file(
                            GetCapturedFileContents(storage), replay_group,
                            &options, iree_allocator_system()));
  EXPECT_EQ(substitution_state.invocation_count, 1u);
  iree_hal_device_group_release(replay_group);
}

TEST(ReplayExecuteTest,
     RejectsExecutableSubstitutionNativeParameterLayoutMismatch) {
  std::vector<uint8_t> captured_data = MakeMockExecutableData(
      /*constant_count=*/2, /*binding_count=*/3, /*workgroup_size_x=*/4,
      /*native_abi_offset=*/8);
  std::vector<uint8_t> replacement_data = MakeMockExecutableData(
      /*constant_count=*/2, /*binding_count=*/3, /*workgroup_size_x=*/4,
      /*native_abi_offset=*/16);
  std::vector<uint8_t> storage(32768, 0);
  CaptureMockExecutableLoad(
      iree_make_const_byte_span(captured_data.data(), captured_data.size()),
      &storage);
  CorruptFirstCapturedExecutableData(&storage);

  TestExecutableSubstitutionState substitution_state = {
      .source = iree_make_cstring_view("replacement.mock"),
      .executable_data = iree_make_const_byte_span(replacement_data.data(),
                                                   replacement_data.size()),
      .invocation_count = 0,
      .executable_id = IREE_HAL_REPLAY_OBJECT_ID_NONE,
  };
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  options.executable_substitution_callback.fn =
      TestExecutableSubstitutionCallback;
  options.executable_substitution_callback.user_data = &substitution_state;

  iree_hal_device_group_t* replay_group = CreateMockExecutableDeviceGroup();
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        iree_hal_replay_execute_file(
                            GetCapturedFileContents(storage), replay_group,
                            &options, iree_allocator_system()));
  EXPECT_EQ(substitution_state.invocation_count, 1u);
  iree_hal_device_group_release(replay_group);
}

TEST(ReplayExecuteTest, PreservesWideNativeParameterSize) {
  std::vector<uint8_t> captured_data = MakeMockExecutableData(
      /*constant_count=*/2, /*binding_count=*/3, /*workgroup_size_x=*/4,
      /*native_abi_offset=*/8, /*parameter_size=*/512);
  std::vector<uint8_t> replacement_data = MakeMockExecutableData(
      /*constant_count=*/2, /*binding_count=*/3, /*workgroup_size_x=*/4,
      /*native_abi_offset=*/8, /*parameter_size=*/512);
  std::vector<uint8_t> storage(32768, 0);
  CaptureMockExecutableLoad(
      iree_make_const_byte_span(captured_data.data(), captured_data.size()),
      &storage);

  TestExecutableSubstitutionState substitution_state = {
      .source = iree_make_cstring_view("replacement.mock"),
      .executable_data = iree_make_const_byte_span(replacement_data.data(),
                                                   replacement_data.size()),
      .invocation_count = 0,
      .executable_id = IREE_HAL_REPLAY_OBJECT_ID_NONE,
  };
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  options.executable_substitution_callback.fn =
      TestExecutableSubstitutionCallback;
  options.executable_substitution_callback.user_data = &substitution_state;

  iree_hal_device_group_t* replay_group = CreateMockExecutableDeviceGroup();
  const auto file_contents = GetCapturedFileContents(storage);
  constexpr size_t kAlignment =
      alignof(iree_hal_replay_executable_function_metadata_t);
  std::vector<uint8_t> replay_storage(file_contents.data_length + kAlignment -
                                      1);
  for (size_t offset = 0; offset < kAlignment; ++offset) {
    SCOPED_TRACE(offset);
    memcpy(replay_storage.data() + offset, file_contents.data,
           file_contents.data_length);
    IREE_EXPECT_OK(iree_hal_replay_execute_file(
        iree_make_const_byte_span(replay_storage.data() + offset,
                                  file_contents.data_length),
        replay_group, &options, iree_allocator_system()));
  }
  EXPECT_EQ(substitution_state.invocation_count, kAlignment);
  iree_hal_device_group_release(replay_group);
}

TEST(ReplayExecuteTest, RejectsTargetDeviceCountMismatch) {
  std::vector<uint8_t> storage(32768, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  iree_hal_device_t* replay_device_a = CreateTaskDevice();
  iree_hal_device_t* replay_device_b = CreateTaskDevice();
  iree_hal_device_t* replay_devices[] = {replay_device_a, replay_device_b};
  iree_hal_device_group_t* replay_group =
      CreateDeviceGroup(replay_devices, IREE_ARRAYSIZE(replay_devices));
  iree_hal_device_release(replay_device_a);
  iree_hal_device_release(replay_device_b);

  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        iree_hal_replay_execute_file(
                            GetCapturedFileContents(storage), replay_group,
                            nullptr, iree_allocator_system()));

  iree_hal_device_group_release(replay_group);
  iree_hal_replay_recorder_release(recorder);
}

#if IREE_FILE_IO_ENABLE && \
    (defined(IREE_PLATFORM_ANDROID) || defined(IREE_PLATFORM_LINUX))
iree::testing::TempFilePath WriteTempFile(iree_const_byte_span_t contents) {
  iree::testing::TempFilePath path("iree_hal_replay_file");
  IREE_EXPECT_OK(iree_io_file_contents_write(path.path_view(), contents,
                                             iree_allocator_system()));
  return path;
}

void RenameToUniquePath(iree::testing::TempFilePath* path) {
  iree::testing::TempFilePath new_path("iree_hal_replay_file");
  EXPECT_EQ(0, rename(path->path().c_str(), new_path.path().c_str()));
  *path = std::move(new_path);
}

static void CaptureFdBackedQueueRead(
    iree_string_view_t source_path,
    const iree_hal_replay_recorder_options_t* recorder_options,
    bool use_signal_semaphore, std::vector<uint8_t>* storage) {
  iree_hal_replay_recorder_t* recorder =
      CreateHostAllocationRecorder(storage, recorder_options);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);
  const iree_hal_queue_family_t* queue_family =
      iree_hal_device_queue_family(wrapped_device, /*family_ordinal=*/0);
  ASSERT_NE(nullptr, queue_family);
  iree_hal_queue_params_t queue_params;
  iree_hal_queue_params_initialize(&queue_params);
  iree_hal_queue_t* queue = nullptr;
  IREE_ASSERT_OK(iree_hal_queue_acquire(queue_family, &queue_params, &queue));

  iree_io_file_handle_t* file_handle = nullptr;
  IREE_ASSERT_OK(iree_io_file_handle_open(
      IREE_IO_FILE_MODE_READ | IREE_IO_FILE_MODE_RANDOM_ACCESS, source_path,
      iree_allocator_system(), &file_handle));
  iree_hal_file_t* file = nullptr;
  IREE_ASSERT_OK(iree_hal_file_import(wrapped_device, /*storage_pool=*/nullptr,
                                      IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
                                      IREE_HAL_MEMORY_ACCESS_READ, file_handle,
                                      IREE_HAL_EXTERNAL_FILE_FLAG_NONE, &file));
  iree_io_file_handle_release(file_handle);

  iree_hal_pool_t* target_pool = nullptr;
  IREE_ASSERT_OK(CreateTestPool(wrapped_group, IREE_HAL_BUFFER_USAGE_TRANSFER,
                                0, IREE_SV("replay.file.read.target"),
                                &target_pool));
  iree_hal_buffer_t* target_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      target_pool, iree_hal_make_pool_reservation_request(16, 1),
      iree_infinite_timeout(), &target_buffer));

  iree_hal_semaphore_t* signal_semaphore = nullptr;
  uint64_t signal_value = 1;
  iree_hal_semaphore_list_t signal_list = iree_hal_semaphore_list_empty();
  if (use_signal_semaphore) {
    IREE_ASSERT_OK(iree_hal_semaphore_create(
        wrapped_device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
        /*initial_value=*/0, IREE_HAL_SEMAPHORE_FLAG_DEFAULT,
        &signal_semaphore));
    signal_list = {
        /*count=*/1,
        &signal_semaphore,
        &signal_value,
    };
  }

  IREE_ASSERT_OK(iree_hal_queue_read_linear(
      queue, iree_hal_semaphore_list_empty(), signal_list, file,
      /*source_offset=*/4, target_buffer, /*target_offset=*/0, /*length=*/16,
      /*barriers=*/NULL, IREE_HAL_READ_FLAG_NONE));
  if (signal_list.count != 0) {
    IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
        signal_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
  }

  iree_hal_semaphore_release(signal_semaphore);
  // The read intentionally has no signal. Observe its dedicated one-allocation
  // target pool before dropping caller ownership, then wait for that allocation
  // to retire without treating nonblocking queue release as a completion fence.
  iree_async_notification_t* target_pool_notification =
      iree_hal_pool_notification(target_pool);
  ASSERT_NE(nullptr, target_pool_notification);
  const uint32_t target_pool_wait_token =
      iree_async_notification_begin_observe(target_pool_notification);
  iree_hal_queue_release(queue);
  iree_hal_buffer_release(target_buffer);
  iree_hal_file_release(file);
  const bool target_pool_released = iree_async_notification_wait_for_token(
      target_pool_notification, target_pool_wait_token,
      iree_infinite_timeout());
  iree_async_notification_end_observe(target_pool_notification);
  ASSERT_TRUE(target_pool_released);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_pool_release(target_pool);
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);
  iree_hal_replay_recorder_release(recorder);
}
#endif  // IREE_FILE_IO_ENABLE && (IREE_PLATFORM_ANDROID ||
        // IREE_PLATFORM_LINUX)

TEST(ReplayExecuteTest, ExecutesRecordedMappedBufferWrite) {
  std::vector<uint8_t> storage(32768, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(CreateTestPool(wrapped_group, IREE_HAL_BUFFER_USAGE_NONE,
                                IREE_HAL_MAPPING_MODE_SCOPED,
                                IREE_SV("replay.mapping"), &pool));
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(16, 1),
      iree_infinite_timeout(), &buffer));

  iree_hal_buffer_mapping_t mapping;
  IREE_ASSERT_OK(iree_hal_buffer_map_range(
      buffer, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_WRITE,
      IREE_HAL_BUFFER_MAP_FLAG_DISCARD, 0, 16, &mapping));
  iree_byte_span_t span;
  IREE_ASSERT_OK(iree_hal_buffer_mapping_subspan(
      &mapping, IREE_HAL_MEMORY_ACCESS_WRITE, 0, 16, &span));
  const uint8_t contents[16] = {
      0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
      0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F,
  };
  std::memcpy(span.data, contents, sizeof(contents));
  IREE_ASSERT_OK(iree_hal_buffer_mapping_flush_range(&mapping, 0, 16));
  IREE_ASSERT_OK(iree_hal_buffer_unmap_range(&mapping));
  iree_hal_buffer_release(buffer);
  iree_hal_pool_release(pool);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  const iree_const_byte_span_t captured_file = GetCapturedFileContents(storage);

  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  IREE_EXPECT_OK(iree_hal_replay_execute_file(
      captured_file, replay_group, &options, iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
  iree_hal_replay_recorder_release(recorder);
}

TEST(ReplayExecuteTest, ExecutesRecordedHostAllocationFileRead) {
  const uint8_t expected_file_contents[32] = {
      0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16,
      0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x21,
      0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B,
  };

  std::vector<uint8_t> storage(262144, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);
  iree_hal_queue_t* queue = iree_hal_device_queue(
      wrapped_device, /*family_ordinal=*/0, /*queue_ordinal=*/0);
  ASSERT_NE(nullptr, queue);

  const iree_hal_pool_family_access_t family_access = {
      .family = iree_hal_queue_family(queue),
      .usage = IREE_HAL_BUFFER_USAGE_TRANSFER,
  };
  const iree_hal_pool_scope_t pool_scope = {
      .family_count = 1,
      .families = &family_access,
  };
  const iree_hal_external_storage_class_t host_pointer_class =
      iree_hal_make_external_storage_class(
          IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER);
  const iree_hal_pool_import_class_t import_class = {
      .storage_class = host_pointer_class,
  };
  iree_hal_slab_pool_options_t pool_options;
  iree_hal_slab_pool_options_initialize(&pool_options);
  pool_options.owned.mode = IREE_HAL_SLAB_POOL_IMPORT_ONLY;
  pool_options.imports.class_count = 1;
  pool_options.imports.classes = &import_class;
  pool_options.trace_name = IREE_SV("replay.file.storage");
  iree_hal_pool_t* storage_pool = nullptr;
  IREE_ASSERT_OK(
      iree_hal_slab_pool_create(wrapped_group, pool_scope, &pool_options,
                                iree_allocator_system(), &storage_pool));

  iree_hal_pool_import_requirements_t import_requirements;
  ASSERT_TRUE(iree_hal_pool_query_import_requirements(
      storage_pool, host_pointer_class, &import_requirements));
  const iree_device_size_t file_length =
      ((std::max<iree_device_size_t>(sizeof(expected_file_contents),
                                     import_requirements.min_byte_length) -
        1) /
           import_requirements.byte_length_granularity +
       1) *
      import_requirements.byte_length_granularity;
  ASSERT_LE(file_length, static_cast<iree_device_size_t>(IREE_HOST_SIZE_MAX));
  ASSERT_TRUE(import_requirements.max_byte_length == 0 ||
              file_length <= import_requirements.max_byte_length);
  const iree_device_size_t file_alignment =
      std::max<iree_device_size_t>(64, import_requirements.base_alignment);
  ASSERT_LE(file_alignment,
            static_cast<iree_device_size_t>(IREE_HOST_SIZE_MAX));
  void* file_contents = nullptr;
  IREE_ASSERT_OK(iree_allocator_malloc_aligned(
      iree_allocator_system(), static_cast<iree_host_size_t>(file_length),
      static_cast<iree_host_size_t>(file_alignment), 0, &file_contents));
  memset(file_contents, 0, static_cast<iree_host_size_t>(file_length));
  memcpy(file_contents, expected_file_contents, sizeof(expected_file_contents));

  iree_io_file_handle_t* file_handle = nullptr;
  const iree_io_file_handle_release_callback_t release_callback = {
      ReleaseAlignedHostAllocation,
      file_contents,
  };
  IREE_ASSERT_OK(iree_io_file_handle_wrap_host_allocation(
      IREE_IO_FILE_ACCESS_READ,
      iree_make_byte_span(file_contents,
                          static_cast<iree_host_size_t>(file_length)),
      release_callback, iree_allocator_system(), &file_handle));
  iree_hal_file_t* file = nullptr;
  IREE_ASSERT_OK(iree_hal_file_import(wrapped_device, storage_pool,
                                      IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
                                      IREE_HAL_MEMORY_ACCESS_READ, file_handle,
                                      IREE_HAL_EXTERNAL_FILE_FLAG_NONE, &file));
  iree_io_file_handle_release(file_handle);
  iree_hal_slab_pool_options_t target_pool_options;
  iree_hal_slab_pool_options_initialize(&target_pool_options);
  target_pool_options.trace_name = IREE_SV("replay.file.target");
  iree_hal_pool_t* target_pool = nullptr;
  IREE_ASSERT_OK(
      iree_hal_slab_pool_create(wrapped_group, pool_scope, &target_pool_options,
                                iree_allocator_system(), &target_pool));
  iree_hal_buffer_t* target_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      target_pool, iree_hal_make_pool_reservation_request(16, 0),
      iree_infinite_timeout(), &target_buffer));

  iree_hal_semaphore_t* signal_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, /*initial_value=*/0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &signal_semaphore));
  iree_hal_semaphore_t* signal_semaphores[] = {signal_semaphore};
  uint64_t signal_value = 1;
  iree_hal_semaphore_list_t signal_list = {
      IREE_ARRAYSIZE(signal_semaphores),
      signal_semaphores,
      &signal_value,
  };

  IREE_ASSERT_OK(iree_hal_queue_read_linear(
      queue, iree_hal_semaphore_list_empty(), signal_list, file,
      /*source_offset=*/4, target_buffer, /*target_offset=*/0, /*length=*/16,
      /*barriers=*/NULL, IREE_HAL_READ_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      signal_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));

  iree_hal_semaphore_release(signal_semaphore);
  iree_hal_buffer_release(target_buffer);
  iree_hal_pool_release(target_pool);
  iree_hal_file_release(file);
  iree_hal_pool_release(storage_pool);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  const iree_const_byte_span_t captured_file = GetCapturedFileContents(storage);
  EXPECT_NE(IREE_HAL_REPLAY_OBJECT_ID_NONE,
            FindFileStoragePoolId(captured_file));

  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  IREE_EXPECT_OK(iree_hal_replay_execute_file(
      captured_file, replay_group, &options, iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
  iree_hal_replay_recorder_release(recorder);
}

TEST(ReplayExecuteTest, ExecutesRecordedFdBackedQueueRead) {
#if IREE_FILE_IO_ENABLE && \
    (defined(IREE_PLATFORM_ANDROID) || defined(IREE_PLATFORM_LINUX))
  const uint8_t file_contents[32] = {
      0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16,
      0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x21,
      0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B,
  };
  iree::testing::TempFilePath source_file = WriteTempFile(
      iree_make_const_byte_span(file_contents, sizeof(file_contents)));

  std::vector<uint8_t> storage(65536, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);
  iree_hal_queue_t* queue = iree_hal_device_queue(
      wrapped_device, /*family_ordinal=*/0, /*queue_ordinal=*/0);
  ASSERT_NE(nullptr, queue);

  iree_io_file_handle_t* file_handle = nullptr;
  IREE_ASSERT_OK(iree_io_file_handle_open(
      IREE_IO_FILE_MODE_READ | IREE_IO_FILE_MODE_RANDOM_ACCESS,
      source_file.path_view(), iree_allocator_system(), &file_handle));
  iree_hal_file_t* file = nullptr;
  IREE_ASSERT_OK(iree_hal_file_import(wrapped_device, /*storage_pool=*/nullptr,
                                      IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
                                      IREE_HAL_MEMORY_ACCESS_READ, file_handle,
                                      IREE_HAL_EXTERNAL_FILE_FLAG_NONE, &file));
  iree_io_file_handle_release(file_handle);

  iree_hal_pool_t* target_pool = nullptr;
  IREE_ASSERT_OK(CreateTestPool(wrapped_group, IREE_HAL_BUFFER_USAGE_TRANSFER,
                                0, IREE_SV("replay.fd_read.target"),
                                &target_pool));
  iree_hal_buffer_t* target_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      target_pool, iree_hal_make_pool_reservation_request(16, 1),
      iree_infinite_timeout(), &target_buffer));

  iree_hal_semaphore_t* signal_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, /*initial_value=*/0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &signal_semaphore));
  iree_hal_semaphore_t* signal_semaphores[] = {signal_semaphore};
  uint64_t signal_value = 1;
  iree_hal_semaphore_list_t signal_list = {
      IREE_ARRAYSIZE(signal_semaphores),
      signal_semaphores,
      &signal_value,
  };

  IREE_ASSERT_OK(iree_hal_queue_read_linear(
      queue, iree_hal_semaphore_list_empty(), signal_list, file,
      /*source_offset=*/4, target_buffer, /*target_offset=*/0, /*length=*/16,
      /*barriers=*/NULL, IREE_HAL_READ_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      signal_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));

  iree_hal_semaphore_release(signal_semaphore);
  iree_hal_buffer_release(target_buffer);
  iree_hal_pool_release(target_pool);
  iree_hal_file_release(file);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, &options,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
  iree_hal_replay_recorder_release(recorder);
#else
  GTEST_SKIP() << "FD-backed replay requires POSIX file IO.";
#endif  // IREE_FILE_IO_ENABLE && (IREE_PLATFORM_ANDROID ||
        // IREE_PLATFORM_LINUX)
}

TEST(ReplayExecuteTest, ExecutesCapturedFdBackedQueueReadWithoutSourceFile) {
#if IREE_FILE_IO_ENABLE && \
    (defined(IREE_PLATFORM_ANDROID) || defined(IREE_PLATFORM_LINUX))
  const uint8_t file_contents[32] = {
      0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16,
      0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x21,
      0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B,
  };
  iree::testing::TempFilePath source_file = WriteTempFile(
      iree_make_const_byte_span(file_contents, sizeof(file_contents)));

  std::vector<uint8_t> storage(65536, 0);
  iree_hal_replay_recorder_options_t recorder_options =
      iree_hal_replay_recorder_options_default();
  recorder_options.external_file_policy =
      IREE_HAL_REPLAY_RECORDER_EXTERNAL_FILE_POLICY_CAPTURE_ALL;
  CaptureFdBackedQueueRead(source_file.path_view(), &recorder_options,
                           /*use_signal_semaphore=*/true, &storage);

  RenameToUniquePath(&source_file);
  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, &options,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
#else
  GTEST_SKIP() << "FD-backed replay requires POSIX file IO.";
#endif  // IREE_FILE_IO_ENABLE && (IREE_PLATFORM_ANDROID ||
        // IREE_PLATFORM_LINUX)
}

TEST(ReplayExecuteTest,
     ExecutesRangeCapturedFdBackedQueueReadWithoutSignalOrSourceFile) {
#if IREE_FILE_IO_ENABLE && \
    (defined(IREE_PLATFORM_ANDROID) || defined(IREE_PLATFORM_LINUX))
  const uint8_t file_contents[32] = {
      0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16,
      0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x21,
      0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B,
  };
  iree::testing::TempFilePath source_file = WriteTempFile(
      iree_make_const_byte_span(file_contents, sizeof(file_contents)));

  std::vector<uint8_t> storage(65536, 0);
  iree_hal_replay_recorder_options_t recorder_options =
      iree_hal_replay_recorder_options_default();
  recorder_options.external_file_policy =
      IREE_HAL_REPLAY_RECORDER_EXTERNAL_FILE_POLICY_CAPTURE_RANGES;
  CaptureFdBackedQueueRead(source_file.path_view(), &recorder_options,
                           /*use_signal_semaphore=*/false, &storage);

  RenameToUniquePath(&source_file);
  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, &options,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
#else
  GTEST_SKIP() << "FD-backed replay requires POSIX file IO.";
#endif  // IREE_FILE_IO_ENABLE && (IREE_PLATFORM_ANDROID ||
        // IREE_PLATFORM_LINUX)
}

TEST(ReplayExecuteTest, ExecutesRemappedFdBackedQueueRead) {
#if IREE_FILE_IO_ENABLE && \
    (defined(IREE_PLATFORM_ANDROID) || defined(IREE_PLATFORM_LINUX))
  const uint8_t file_contents[32] = {
      0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16,
      0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x21,
      0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B,
  };
  iree::testing::TempFilePath source_file = WriteTempFile(
      iree_make_const_byte_span(file_contents, sizeof(file_contents)));
  std::string captured_path = source_file.path();

  std::vector<uint8_t> storage(65536, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);
  iree_hal_queue_t* queue = iree_hal_device_queue(
      wrapped_device, /*family_ordinal=*/0, /*queue_ordinal=*/0);
  ASSERT_NE(nullptr, queue);

  iree_io_file_handle_t* file_handle = nullptr;
  IREE_ASSERT_OK(iree_io_file_handle_open(
      IREE_IO_FILE_MODE_READ | IREE_IO_FILE_MODE_RANDOM_ACCESS,
      source_file.path_view(), iree_allocator_system(), &file_handle));
  iree_hal_file_t* file = nullptr;
  IREE_ASSERT_OK(iree_hal_file_import(wrapped_device, /*storage_pool=*/nullptr,
                                      IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
                                      IREE_HAL_MEMORY_ACCESS_READ, file_handle,
                                      IREE_HAL_EXTERNAL_FILE_FLAG_NONE, &file));
  iree_io_file_handle_release(file_handle);

  iree_hal_pool_t* target_pool = nullptr;
  IREE_ASSERT_OK(CreateTestPool(wrapped_group, IREE_HAL_BUFFER_USAGE_TRANSFER,
                                0, IREE_SV("replay.fd_read.remapped_target"),
                                &target_pool));
  iree_hal_buffer_t* target_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      target_pool, iree_hal_make_pool_reservation_request(16, 1),
      iree_infinite_timeout(), &target_buffer));

  iree_hal_semaphore_t* signal_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, /*initial_value=*/0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &signal_semaphore));
  iree_hal_semaphore_t* signal_semaphores[] = {signal_semaphore};
  uint64_t signal_value = 1;
  iree_hal_semaphore_list_t signal_list = {
      IREE_ARRAYSIZE(signal_semaphores),
      signal_semaphores,
      &signal_value,
  };

  IREE_ASSERT_OK(iree_hal_queue_read_linear(
      queue, iree_hal_semaphore_list_empty(), signal_list, file,
      /*source_offset=*/4, target_buffer, /*target_offset=*/0, /*length=*/16,
      /*barriers=*/NULL, IREE_HAL_READ_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      signal_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));

  iree_hal_semaphore_release(signal_semaphore);
  iree_hal_buffer_release(target_buffer);
  iree_hal_pool_release(target_pool);
  iree_hal_file_release(file);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  RenameToUniquePath(&source_file);
  iree_hal_replay_file_path_remap_t file_path_remap = {
      iree_make_string_view(captured_path.data(), captured_path.size()),
      source_file.path_view(),
  };
  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  options.file_path_remap_count = 1;
  options.file_path_remaps = &file_path_remap;
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, &options,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
  iree_hal_replay_recorder_release(recorder);
#else
  GTEST_SKIP() << "FD-backed replay requires POSIX file IO.";
#endif  // IREE_FILE_IO_ENABLE && (IREE_PLATFORM_ANDROID ||
        // IREE_PLATFORM_LINUX)
}

TEST(ReplayExecuteTest, CopiedFdBackedQueueReadFailsIdentityValidation) {
#if IREE_FILE_IO_ENABLE && \
    (defined(IREE_PLATFORM_ANDROID) || defined(IREE_PLATFORM_LINUX))
  const uint8_t file_contents[32] = {
      0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16,
      0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x21,
      0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B,
  };
  iree::testing::TempFilePath source_file = WriteTempFile(
      iree_make_const_byte_span(file_contents, sizeof(file_contents)));
  iree::testing::TempFilePath copied_file = WriteTempFile(
      iree_make_const_byte_span(file_contents, sizeof(file_contents)));

  std::vector<uint8_t> storage(65536, 0);
  CaptureFdBackedQueueRead(source_file.path_view(),
                           /*recorder_options=*/nullptr,
                           /*use_signal_semaphore=*/true, &storage);

  iree_hal_replay_file_path_remap_t file_path_remap = {
      source_file.path_view(),
      copied_file.path_view(),
  };
  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  options.file_path_remap_count = 1;
  options.file_path_remaps = &file_path_remap;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        iree_hal_replay_execute_file(
                            GetCapturedFileContents(storage), replay_group,
                            &options, iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
#else
  GTEST_SKIP() << "FD-backed replay requires POSIX file IO.";
#endif  // IREE_FILE_IO_ENABLE && (IREE_PLATFORM_ANDROID ||
        // IREE_PLATFORM_LINUX)
}

TEST(ReplayExecuteTest, ExecutesDigestValidatedCopiedFdBackedQueueRead) {
#if IREE_FILE_IO_ENABLE && \
    (defined(IREE_PLATFORM_ANDROID) || defined(IREE_PLATFORM_LINUX))
  const uint8_t file_contents[32] = {
      0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16,
      0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x21,
      0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B,
  };
  iree::testing::TempFilePath source_file = WriteTempFile(
      iree_make_const_byte_span(file_contents, sizeof(file_contents)));
  iree::testing::TempFilePath copied_file = WriteTempFile(
      iree_make_const_byte_span(file_contents, sizeof(file_contents)));

  std::vector<uint8_t> storage(65536, 0);
  iree_hal_replay_recorder_options_t recorder_options =
      iree_hal_replay_recorder_options_default();
  recorder_options.external_file_validation =
      IREE_HAL_REPLAY_RECORDER_EXTERNAL_FILE_VALIDATION_CONTENT_DIGEST;
  CaptureFdBackedQueueRead(source_file.path_view(), &recorder_options,
                           /*use_signal_semaphore=*/true, &storage);

  iree_hal_replay_file_path_remap_t file_path_remap = {
      source_file.path_view(),
      copied_file.path_view(),
  };
  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  options.file_path_remap_count = 1;
  options.file_path_remaps = &file_path_remap;
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, &options,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
#else
  GTEST_SKIP() << "FD-backed replay requires POSIX file IO.";
#endif  // IREE_FILE_IO_ENABLE && (IREE_PLATFORM_ANDROID ||
        // IREE_PLATFORM_LINUX)
}

TEST(ReplayExecuteTest, DigestValidatedFdBackedQueueReadRejectsWrongBytes) {
#if IREE_FILE_IO_ENABLE && \
    (defined(IREE_PLATFORM_ANDROID) || defined(IREE_PLATFORM_LINUX))
  const uint8_t file_contents[32] = {
      0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16,
      0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x21,
      0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B,
  };
  uint8_t wrong_file_contents[32];
  std::memcpy(wrong_file_contents, file_contents, sizeof(file_contents));
  wrong_file_contents[7] ^= 0xFF;
  iree::testing::TempFilePath source_file = WriteTempFile(
      iree_make_const_byte_span(file_contents, sizeof(file_contents)));
  iree::testing::TempFilePath wrong_file =
      WriteTempFile(iree_make_const_byte_span(wrong_file_contents,
                                              sizeof(wrong_file_contents)));

  std::vector<uint8_t> storage(65536, 0);
  iree_hal_replay_recorder_options_t recorder_options =
      iree_hal_replay_recorder_options_default();
  recorder_options.external_file_validation =
      IREE_HAL_REPLAY_RECORDER_EXTERNAL_FILE_VALIDATION_CONTENT_DIGEST;
  CaptureFdBackedQueueRead(source_file.path_view(), &recorder_options,
                           /*use_signal_semaphore=*/true, &storage);

  iree_hal_replay_file_path_remap_t file_path_remap = {
      source_file.path_view(),
      wrong_file.path_view(),
  };
  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  options.file_path_remap_count = 1;
  options.file_path_remaps = &file_path_remap;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        iree_hal_replay_execute_file(
                            GetCapturedFileContents(storage), replay_group,
                            &options, iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
#else
  GTEST_SKIP() << "FD-backed replay requires POSIX file IO.";
#endif  // IREE_FILE_IO_ENABLE && (IREE_PLATFORM_ANDROID ||
        // IREE_PLATFORM_LINUX)
}

TEST(ReplayExecuteTest, ExecutesRecordedFdBackedQueueWrite) {
#if IREE_FILE_IO_ENABLE && \
    (defined(IREE_PLATFORM_ANDROID) || defined(IREE_PLATFORM_LINUX))
  const uint8_t initial_file_contents[16] = {
      0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
      0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F,
  };
  const uint8_t source_contents[8] = {
      0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
  };
  iree::testing::TempFilePath target_file =
      WriteTempFile(iree_make_const_byte_span(initial_file_contents,
                                              sizeof(initial_file_contents)));

  std::vector<uint8_t> storage(65536, 0);
  iree_hal_replay_recorder_options_t recorder_options =
      iree_hal_replay_recorder_options_default();
  recorder_options.external_file_validation =
      IREE_HAL_REPLAY_RECORDER_EXTERNAL_FILE_VALIDATION_CONTENT_DIGEST;
  iree_hal_replay_recorder_t* recorder =
      CreateHostAllocationRecorder(&storage, &recorder_options);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));
  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);
  iree_hal_queue_t* queue = iree_hal_device_queue(
      wrapped_device, /*family_ordinal=*/0, /*queue_ordinal=*/0);
  ASSERT_NE(nullptr, queue);

  iree_io_file_handle_t* file_handle = nullptr;
  IREE_ASSERT_OK(iree_io_file_handle_open(
      IREE_IO_FILE_MODE_READ | IREE_IO_FILE_MODE_WRITE |
          IREE_IO_FILE_MODE_RANDOM_ACCESS,
      target_file.path_view(), iree_allocator_system(), &file_handle));
  iree_hal_file_t* file = nullptr;
  IREE_ASSERT_OK(iree_hal_file_import(
      wrapped_device, /*storage_pool=*/nullptr,
      IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
      IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE, file_handle,
      IREE_HAL_EXTERNAL_FILE_FLAG_NONE, &file));
  iree_io_file_handle_release(file_handle);

  iree_hal_pool_t* source_pool = nullptr;
  IREE_ASSERT_OK(
      CreateTestPool(wrapped_group, IREE_HAL_BUFFER_USAGE_TRANSFER_SOURCE,
                     IREE_HAL_MAPPING_MODE_SCOPED,
                     IREE_SV("replay.fd_write.source"), &source_pool));
  iree_hal_buffer_t* source_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      source_pool,
      iree_hal_make_pool_reservation_request(sizeof(source_contents), 1),
      iree_infinite_timeout(), &source_buffer));
  IREE_ASSERT_OK(iree_hal_buffer_map_write(source_buffer, /*target_offset=*/0,
                                           source_contents,
                                           sizeof(source_contents)));

  iree_hal_semaphore_t* signal_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device, iree_hal_make_queue_family_affinity(0),
      /*initial_value=*/0, IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &signal_semaphore));
  uint64_t signal_value = 1;
  const iree_hal_semaphore_list_t signal_list = {
      .count = 1,
      .semaphores = &signal_semaphore,
      .payload_values = &signal_value,
  };
  iree_hal_barrier_t publication = {
      .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
  };
  const iree_hal_barrier_list_t publication_list = {1, &publication};
  const iree_hal_queue_barriers_t barriers = {&publication_list, nullptr};
  IREE_ASSERT_OK(iree_hal_queue_write_linear(
      queue, iree_hal_semaphore_list_empty(), signal_list, source_buffer,
      /*source_offset=*/0, file, /*target_offset=*/4, sizeof(source_contents),
      &barriers, IREE_HAL_WRITE_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      signal_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));

  iree_hal_semaphore_release(signal_semaphore);
  iree_hal_buffer_release(source_buffer);
  iree_hal_pool_release(source_pool);
  iree_hal_file_release(file);
  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  IREE_ASSERT_OK(iree_io_file_contents_write(
      target_file.path_view(),
      iree_make_const_byte_span(initial_file_contents,
                                sizeof(initial_file_contents)),
      iree_allocator_system()));
  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  iree_hal_replay_execute_options_t execute_options =
      iree_hal_replay_execute_options_default();
  IREE_ASSERT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, &execute_options,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
  iree_hal_replay_recorder_release(recorder);

  uint8_t expected_contents[sizeof(initial_file_contents)];
  memcpy(expected_contents, initial_file_contents, sizeof(expected_contents));
  memcpy(expected_contents + 4, source_contents, sizeof(source_contents));
  iree_io_file_contents_t* actual_contents = nullptr;
  IREE_ASSERT_OK(iree_io_file_contents_read(
      target_file.path_view(), iree_allocator_system(), &actual_contents));
  ASSERT_EQ(sizeof(expected_contents),
            actual_contents->const_buffer.data_length);
  EXPECT_EQ(0, memcmp(expected_contents, actual_contents->const_buffer.data,
                      sizeof(expected_contents)));
  iree_io_file_contents_free(actual_contents);
#else
  GTEST_SKIP() << "FD-backed replay requires POSIX file IO.";
#endif  // IREE_FILE_IO_ENABLE && (IREE_PLATFORM_ANDROID ||
        // IREE_PLATFORM_LINUX)
}

TEST(ReplayExecuteTest, ReplaysRectangularQueueTransfersIntoFile) {
#if IREE_FILE_IO_ENABLE && \
    (defined(IREE_PLATFORM_ANDROID) || defined(IREE_PLATFORM_LINUX))
  std::vector<uint8_t> empty(256, 0xCD);
  auto target_file =
      WriteTempFile(iree_make_const_byte_span(empty.data(), empty.size()));
  std::vector<uint8_t> storage(65536, 0);
  auto recorder_options = iree_hal_replay_recorder_options_default();
  recorder_options.external_file_validation =
      IREE_HAL_REPLAY_RECORDER_EXTERNAL_FILE_VALIDATION_CONTENT_DIGEST;
  auto* recorder = CreateHostAllocationRecorder(&storage, &recorder_options);
  auto* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));
  auto* device = iree_hal_device_group_device_at(wrapped_group, 0);
  auto* queue = iree_hal_device_queue(device, 0, 0);
  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(CreateTestPool(wrapped_group, IREE_HAL_BUFFER_USAGE_TRANSFER,
                                IREE_HAL_MAPPING_MODE_SCOPED,
                                IREE_SV("replay.rectangles"), &pool));
  iree_hal_buffer_t* source = nullptr;
  iree_hal_buffer_t* target = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(128, 1),
      iree_infinite_timeout(), &source));
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(256, 1),
      iree_infinite_timeout(), &target));
  iree_io_file_handle_t* handle = nullptr;
  IREE_ASSERT_OK(iree_io_file_handle_open(
      IREE_IO_FILE_MODE_READ | IREE_IO_FILE_MODE_WRITE |
          IREE_IO_FILE_MODE_RANDOM_ACCESS,
      target_file.path_view(), iree_allocator_system(), &handle));
  iree_hal_file_t* file = nullptr;
  IREE_ASSERT_OK(iree_hal_file_import(
      device, nullptr, 1,
      IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE, handle, 0,
      &file));
  iree_io_file_handle_release(handle);
  iree_hal_semaphore_t* done = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(device, 1, 0, 0, &done));
  uint64_t value = 1;
  const iree_hal_semaphore_list_t signal = {1, &done, &value};
  const uint8_t padding = 0xCD;
  IREE_ASSERT_OK(
      iree_hal_queue_fill_linear(queue, iree_hal_semaphore_list_empty(), signal,
                                 target, 0, 256, &padding, 1, nullptr, 0));
  IREE_ASSERT_OK(
      iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(), 0));
  ++value;
  uint8_t input[64];
  uint8_t download[64];
  for (size_t i = 0; i < sizeof(input); ++i) {
    input[i] = (uint8_t)(i * 17 + 3);
  }
  memset(download, 0xCD, sizeof(download));
  const iree_hal_transfer_region_t update = {5, 3, 2, {8, 32}, {13, 64}};
  IREE_ASSERT_OK(iree_hal_queue_update(queue, iree_hal_semaphore_list_empty(),
                                       signal, input, 0, source, 1, &update,
                                       nullptr, 0));
  IREE_ASSERT_OK(
      iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(), 0));
  ++value;
  const iree_hal_transfer_region_t copy = {5, 3, 2, {13, 64}, {17, 128}};
  const iree_hal_fill_region_t fill = {2, 3, 2, {17, 128}};
  const iree_hal_transfer_region_t upload = {3, 3, 2, {8, 32}, {17, 128}};
  const iree_hal_transfer_region_t readback = {5, 3, 2, {13, 64}, {8, 32}};
  const uint8_t marker = 0xA7;
  const iree_hal_transfer_operation_t operations[] = {
      {
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY,
          .copy =
              {
                  .source_buffer = source,
                  .source_offset = 1,
                  .target_buffer = target,
                  .target_offset = 0,
                  .region = &copy,
              },
      },
      {
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
          .fill =
              {
                  .target_buffer = target,
                  .target_offset = 8,
                  .region = &fill,
                  .pattern = &marker,
                  .pattern_length = 1,
              },
      },
      {
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
          .upload =
              {
                  .source = input,
                  .target_buffer = target,
                  .target_offset = 12,
                  .region = &upload,
              },
      },
      {
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
          .download =
              {
                  .source_buffer = source,
                  .source_offset = 1,
                  .target = download,
                  .region = &readback,
              },
      },
  };
  IREE_ASSERT_OK(iree_hal_queue_transfer(queue, iree_hal_semaphore_list_empty(),
                                         signal, IREE_ARRAYSIZE(operations),
                                         operations, nullptr));
  IREE_ASSERT_OK(
      iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(), 0));
  ++value;
  std::vector<uint8_t> expected = empty;
  uint8_t expected_download[64];
  memset(expected_download, 0xCD, sizeof(expected_download));
  for (size_t z = 0; z < 2; ++z) {
    for (size_t y = 0; y < 3; ++y) {
      uint8_t* row = expected.data() + z * 128 + y * 17;
      memcpy(row, input + z * 32 + y * 8, 5);
      memset(row + 8, marker, 2);
      memcpy(row + 12, input + z * 32 + y * 8, 3);
      memcpy(expected_download + z * 32 + y * 8, input + z * 32 + y * 8, 5);
    }
  }
  EXPECT_EQ(memcmp(download, expected_download, sizeof(download)), 0);
  // The file is the observable replay output, including every padding byte.
  IREE_ASSERT_OK(
      iree_hal_queue_write_linear(queue, iree_hal_semaphore_list_empty(),
                                  signal, target, 0, file, 0, 256, nullptr, 0));
  IREE_ASSERT_OK(
      iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(), 0));
  iree_hal_semaphore_release(done);
  iree_hal_buffer_release(source);
  iree_hal_buffer_release(target);
  iree_hal_pool_release(pool);
  iree_hal_file_release(file);
  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);
  IREE_ASSERT_OK(iree_io_file_contents_write(
      target_file.path_view(),
      iree_make_const_byte_span(empty.data(), empty.size()),
      iree_allocator_system()));
  auto* replay_group = CreateTaskDeviceGroup();
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, nullptr,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
  iree_hal_replay_recorder_release(recorder);
  iree_io_file_contents_t* actual = nullptr;
  IREE_ASSERT_OK(iree_io_file_contents_read(target_file.path_view(),
                                            iree_allocator_system(), &actual));
  ASSERT_EQ(actual->const_buffer.data_length, expected.size());
  EXPECT_EQ(memcmp(actual->const_buffer.data, expected.data(), expected.size()),
            0);
  iree_io_file_contents_free(actual);
#else
  GTEST_SKIP() << "FD-backed replay requires POSIX file IO.";
#endif
}

TEST(ReplayExecuteTest, ExecutesRecordedQueueAllocaFromChildPool) {
  std::vector<uint8_t> storage(32768, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);
  iree_hal_queue_t* wrapped_queue = iree_hal_device_queue(wrapped_device, 0, 0);
  ASSERT_NE(wrapped_queue, nullptr);

  const iree_hal_pool_family_access_t family_access = {
      iree_hal_queue_family(wrapped_queue),
      IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE,
      /*interfaces=*/0,
      /*requirements=*/0,
      /*atomics=*/{},
  };
  const iree_hal_pool_scope_t scope = {
      /*family_count=*/1,
      /*families=*/&family_access,
      /*host=*/{},
  };
  iree_hal_slab_pool_options_t pool_options;
  iree_hal_slab_pool_options_initialize(&pool_options);
  pool_options.trace_name = IREE_SV("replay.queue_alloca");
  iree_hal_pool_t* root_pool = nullptr;
  IREE_ASSERT_OK(iree_hal_slab_pool_create(wrapped_group, scope, &pool_options,
                                           iree_allocator_system(),
                                           &root_pool));
  iree_hal_tlsf_pool_options_t tlsf_options = {};
  tlsf_options.tlsf_options.range_length = 4096;
  tlsf_options.tlsf_options.alignment = 16;
  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(iree_hal_tlsf_pool_create(root_pool, &tlsf_options,
                                           iree_allocator_system(), &pool));

  iree_hal_semaphore_t* signal_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, /*initial_value=*/0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &signal_semaphore));
  iree_hal_semaphore_t* signal_semaphores[] = {signal_semaphore};
  uint64_t signal_values[] = {1};
  iree_hal_semaphore_list_t signal_list = {
      IREE_ARRAYSIZE(signal_semaphores),
      signal_semaphores,
      signal_values,
  };

  const iree_hal_pool_reservation_request_t request =
      iree_hal_make_pool_reservation_request(/*allocation_size=*/16,
                                             /*min_alignment=*/0);
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_queue_alloca(
      wrapped_queue, iree_hal_semaphore_list_empty(), signal_list, pool,
      /*request_count=*/1, &request, &buffer));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      signal_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));

  iree_hal_buffer_release(buffer);
  iree_hal_semaphore_release(signal_semaphore);
  iree_hal_pool_release(pool);
  iree_hal_pool_release(root_pool);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, &options,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
  iree_hal_replay_recorder_release(recorder);
}

TEST(ReplayExecuteTest, RejectsUnsupportedHostCallRecord) {
  std::vector<uint8_t> storage(32768, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);
  iree_hal_queue_t* queue = iree_hal_device_queue(
      wrapped_device, /*family_ordinal=*/0, /*queue_ordinal=*/0);
  ASSERT_NE(nullptr, queue);
  iree_hal_host_call_t call =
      iree_hal_make_host_call(NoopHostCall, /*user_data=*/nullptr);
  const uint64_t args[4] = {0, 0, 0, 0};
  IREE_ASSERT_OK(iree_hal_queue_host_call(
      queue, iree_hal_semaphore_list_empty(), iree_hal_semaphore_list_empty(),
      call, args, IREE_HAL_HOST_CALL_FLAG_NONE));

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                        iree_hal_replay_execute_file(
                            GetCapturedFileContents(storage), replay_group,
                            nullptr, iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
  iree_hal_replay_recorder_release(recorder);
}

TEST(ReplayExecuteTest, ExecutesPoolAllocationImportAndTrimRecords) {
  std::vector<uint8_t> storage(32768, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);
  iree_hal_queue_t* wrapped_queue =
      iree_hal_device_queue(wrapped_device, /*family_ordinal=*/0,
                            /*queue_ordinal=*/0);
  ASSERT_NE(nullptr, wrapped_queue);

  const iree_hal_pool_family_access_t family_access = {
      iree_hal_queue_family(wrapped_queue),
      IREE_HAL_BUFFER_USAGE_TRANSFER,
      /*interfaces=*/0,
      /*requirements=*/0,
      /*atomics=*/{},
  };
  const iree_hal_pool_scope_t scope = {
      /*family_count=*/1,
      /*families=*/&family_access,
      /*host=*/
      {
          IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
          IREE_HAL_MAPPING_MODE_SCOPED,
          /*properties=*/IREE_HAL_HOST_MEMORY_PROPERTY_NONE,
      },
  };
  const iree_hal_external_storage_class_t host_pointer_class =
      iree_hal_make_external_storage_class(
          IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER);
  const iree_hal_pool_import_class_t import_class = {
      host_pointer_class,
      /*exports=*/{},
  };
  iree_hal_slab_pool_options_t pool_options;
  iree_hal_slab_pool_options_initialize(&pool_options);
  pool_options.imports.class_count = 1;
  pool_options.imports.classes = &import_class;
  pool_options.trace_name = IREE_SV("replay.pool_operations");
  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(iree_hal_slab_pool_create(wrapped_group, scope, &pool_options,
                                           iree_allocator_system(), &pool));
  iree_hal_tlsf_pool_options_t tlsf_options = {};
  tlsf_options.tlsf_options.range_length = 4096;
  tlsf_options.tlsf_options.alignment = 16;
  iree_hal_pool_t* child_pool = nullptr;
  IREE_ASSERT_OK(iree_hal_tlsf_pool_create(
      pool, &tlsf_options, iree_allocator_system(), &child_pool));

  alignas(64) uint8_t imported_storage[16] = {
      0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
      0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F,
  };
  iree_hal_external_storage_t external_buffer = {
      .storage_class = host_pointer_class,
      .byte_length = sizeof(imported_storage),
  };
  external_buffer.payload.host_pointer = imported_storage;
  external_buffer.host_properties = (IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED |
                                     IREE_HAL_HOST_MEMORY_PROPERTY_WRITE_BACK);
  external_buffer.maintenance_range =
      iree_hal_make_buffer_range(0, sizeof(imported_storage));
  iree_hal_buffer_t* imported_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_import_buffer(
      pool, &external_buffer,
      iree_hal_make_buffer_range(0, IREE_HAL_WHOLE_BUFFER), &imported_buffer));

  iree_hal_buffer_t* guard_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      child_pool, iree_hal_make_pool_reservation_request(64, 16),
      iree_infinite_timeout(), &guard_buffer));
  iree_hal_buffer_t* target_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      child_pool,
      iree_hal_make_pool_reservation_request(sizeof(imported_storage), 16),
      iree_infinite_timeout(), &target_buffer));
  EXPECT_GT(iree_hal_buffer_byte_offset(target_buffer), 0u);
  const uint8_t initial_target[sizeof(imported_storage)] = {0xA5};
  IREE_ASSERT_OK(iree_hal_buffer_map_write(target_buffer, 0, initial_target,
                                           sizeof(initial_target)));

  iree_hal_semaphore_t* semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, /*initial_value=*/0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &semaphore));
  iree_hal_semaphore_t* semaphores[] = {semaphore};
  uint64_t signal_value = 1;
  iree_hal_semaphore_list_t signal_list = {
      IREE_ARRAYSIZE(semaphores),
      semaphores,
      &signal_value,
  };
  IREE_ASSERT_OK(iree_hal_queue_copy_linear(
      wrapped_queue, iree_hal_semaphore_list_empty(), signal_list,
      imported_buffer,
      /*source_offset=*/0, target_buffer, /*target_offset=*/0,
      sizeof(imported_storage), /*barriers=*/NULL, IREE_HAL_COPY_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      signal_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));

  iree_hal_semaphore_release(semaphore);
  iree_hal_buffer_release(target_buffer);
  iree_hal_buffer_release(guard_buffer);
  iree_hal_buffer_release(imported_buffer);
  iree_hal_pool_release(child_pool);
  iree_hal_pool_trim(pool, IREE_HAL_POOL_TRIM_FLAG_ALL, 0);
  iree_hal_pool_release(pool);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, nullptr,
                                              iree_allocator_system()));
  // Reconstructing host bytes can satisfy a weaker cached-read guarantee,
  // but cannot reproduce uncached or write-combined mappings.
  const auto contents = GetCapturedFileContents(storage);
  iree_hal_replay_file_header_t header;
  iree_host_size_t offset = 0;
  IREE_ASSERT_OK(iree_hal_replay_file_parse_header(contents, &header, &offset));
  size_t import_count = 0;
  while (offset < contents.data_length) {
    iree_hal_replay_file_record_t record;
    IREE_ASSERT_OK(
        iree_hal_replay_file_parse_record(contents, offset, &record, &offset));
    if (record.header.payload_type !=
        IREE_HAL_REPLAY_PAYLOAD_TYPE_POOL_IMPORT_BUFFER) {
      continue;
    }
    iree_hal_replay_pool_import_buffer_payload_t payload;
    ASSERT_GE(record.payload.data_length, sizeof(payload));
    std::memcpy(&payload, record.payload.data, sizeof(payload));
    const uint32_t properties[] = {
        IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED,
        IREE_HAL_HOST_MEMORY_PROPERTY_READ_UNCACHED,
        IREE_HAL_HOST_MEMORY_PROPERTY_READ_UNCACHED |
            IREE_HAL_HOST_MEMORY_PROPERTY_WRITE_COMBINED,
    };
    for (uint32_t property : properties) {
      payload.host_properties = property;
      std::memcpy(storage.data() + (record.payload.data - storage.data()),
                  &payload, sizeof(payload));
      iree_status_t status = iree_hal_replay_execute_file(
          contents, replay_group, nullptr, iree_allocator_system());
      IREE_EXPECT_STATUS_IS(
          property == IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED
              ? IREE_STATUS_OK
              : IREE_STATUS_UNIMPLEMENTED,
          status);
    }
    ++import_count;
  }
  EXPECT_EQ(import_count, 1u);
  iree_hal_device_group_release(replay_group);
  iree_hal_replay_recorder_release(recorder);
}

TEST(ReplayExecuteTest, SkipsFailedOperationRecords) {
  std::vector<uint8_t> storage(32768, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);
  iree_hal_channel_params_t channel_params = {};
  iree_hal_channel_t* channel = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                        iree_hal_channel_create(
                            wrapped_device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
                            channel_params, &channel));
  EXPECT_EQ(nullptr, channel);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, nullptr,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
  iree_hal_replay_recorder_release(recorder);
}

TEST(ReplayExecuteTest, ExecutesRecordedExactQueueTransfer) {
  std::vector<uint8_t> storage(65536, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);
  iree_hal_queue_t* queue = iree_hal_device_queue(
      wrapped_device, /*family_ordinal=*/0, /*queue_ordinal=*/0);
  ASSERT_NE(nullptr, queue);
  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(CreateTestPool(wrapped_group, IREE_HAL_BUFFER_USAGE_TRANSFER,
                                IREE_HAL_MAPPING_MODE_SCOPED,
                                IREE_SV("replay.queue_transfer"), &pool));
  iree_hal_buffer_t* source_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(/*allocation_size=*/8, 1),
      iree_infinite_timeout(), &source_buffer));
  iree_hal_buffer_t* target_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(/*allocation_size=*/16, 1),
      iree_infinite_timeout(), &target_buffer));

  const uint8_t source_data[] = {0x10, 0x11, 0x12, 0x13,
                                 0x14, 0x15, 0x16, 0x17};
  IREE_ASSERT_OK(iree_hal_buffer_map_write(source_buffer, /*target_offset=*/0,
                                           source_data, sizeof(source_data)));

  iree_hal_semaphore_t* semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device, iree_hal_make_queue_family_affinity(0),
      /*initial_value=*/0, IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &semaphore));
  uint64_t signal_value = 1;
  const iree_hal_semaphore_list_t signal_list = {
      .count = 1,
      .semaphores = &semaphore,
      .payload_values = &signal_value,
  };
  const uint8_t fill_pattern = 0xA5;
  const uint8_t update_data[] = {0xE0, 0x21, 0x22, 0x23, 0x24, 0xE5};
  const uint8_t upload_data[] = {0x31, 0x32, 0x33, 0x34};
  uint8_t download_data[4] = {};
  iree_hal_transfer_operation_t operations[5] = {};
  iree_hal_fill_region_t operations_fill_regions[5] = {};
  iree_hal_transfer_region_t operations_transfer_regions[5] = {};
  operations[0].type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL;
  operations[0].fill.target_buffer = target_buffer;
  operations_fill_regions[0] = {
      .row_length = 4,
      .row_count = 1,
      .slice_count = 1,
  };
  operations[0].fill.region = &operations_fill_regions[0];
  operations[0].fill.pattern = &fill_pattern;
  operations[0].fill.pattern_length = sizeof(fill_pattern);
  operations[1].type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE;
  operations[1].update.source_buffer = update_data;
  operations[1].update.source_offset = 1;
  operations[1].update.target_buffer = target_buffer;
  operations[1].update.target_offset = 4;
  operations_transfer_regions[1] = {
      .row_length = 4,
      .row_count = 1,
      .slice_count = 1,
  };
  operations[1].update.region = &operations_transfer_regions[1];
  operations[2].type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY;
  operations[2].copy.source_buffer = source_buffer;
  operations[2].copy.target_buffer = target_buffer;
  operations[2].copy.target_offset = 8;
  operations_transfer_regions[2] = {
      .row_length = 4,
      .row_count = 1,
      .slice_count = 1,
  };
  operations[2].copy.region = &operations_transfer_regions[2];
  operations[3].type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD;
  operations[3].upload.source = upload_data;
  operations[3].upload.target_buffer = target_buffer;
  operations[3].upload.target_offset = 12;
  operations_transfer_regions[3] = {
      .row_length = 4,
      .row_count = 1,
      .slice_count = 1,
  };
  operations[3].upload.region = &operations_transfer_regions[3];
  operations[4].type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD;
  operations[4].download.source_buffer = source_buffer;
  operations[4].download.source_offset = 4;
  operations[4].download.target = download_data;
  operations_transfer_regions[4] = {
      .row_length = sizeof(download_data),
      .row_count = 1,
      .slice_count = 1,
  };
  operations[4].download.region = &operations_transfer_regions[4];
  iree_hal_buffer_t* barrier_view = nullptr;
  IREE_ASSERT_OK(iree_hal_buffer_subspan(
      target_buffer, 4, 8, iree_allocator_system(), &barrier_view));
  {
    const iree_hal_memory_transition_recipe_info_t operation = {
        .kind = IREE_HAL_MEMORY_TRANSITION_KIND_RANGE,
        .executor = IREE_HAL_MEMORY_TRANSITION_EXECUTOR_QUEUE,
        .operation = IREE_HAL_MEMORY_TRANSITION_OPERATION_RELEASE_TO_SYSTEM,
        .range_granularity = 64,
    };
    const iree_hal_memory_transition_recipe_t recipe = {
        .effects = {IREE_HAL_MEMORY_EFFECT_RANGE_RELEASE_TO_SYSTEM},
        .operation_count = 1,
        .operations = &operation,
    };
    iree_hal_buffer_barrier_t range = {
        .source_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE,
        .target_scope = IREE_HAL_ACCESS_SCOPE_HOST_READ,
        .buffer_ref = iree_hal_make_buffer_ref(barrier_view, 2, 4),
        .recipe = &recipe,
    };
    iree_hal_barrier_t after = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_HOST,
    };
    after.effects.bits = IREE_HAL_MEMORY_EFFECT_GLOBAL_RELEASE_TO_SYSTEM |
                         IREE_HAL_MEMORY_EFFECT_RANGE_RELEASE_TO_SYSTEM;
    after.buffer_barrier_count = 1;
    after.buffer_barriers = &range;
    const iree_hal_barrier_list_t after_list = {1, &after};
    const iree_hal_barrier_list_t empty = {};
    const iree_hal_queue_barriers_t barriers = {&empty, &after_list};
    IREE_ASSERT_OK(iree_hal_queue_transfer(
        queue, iree_hal_semaphore_list_empty(), signal_list,
        IREE_ARRAYSIZE(operations), operations, &barriers));
  }
  iree_hal_buffer_release(barrier_view);
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      signal_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
  EXPECT_EQ(0, memcmp(source_data + 4, download_data, sizeof(download_data)));

  iree_hal_semaphore_release(semaphore);
  iree_hal_buffer_release(target_buffer);
  iree_hal_buffer_release(source_buffer);
  iree_hal_pool_release(pool);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  auto contents = GetCapturedFileContents(storage);
  iree_hal_replay_file_header_t header;
  iree_host_size_t offset = 0;
  IREE_ASSERT_OK(iree_hal_replay_file_parse_header(contents, &header, &offset));
  bool found_transfer = false;
  while (offset < contents.data_length) {
    iree_hal_replay_file_record_t record;
    IREE_ASSERT_OK(
        iree_hal_replay_file_parse_record(contents, offset, &record, &offset));
    if (record.header.operation_code !=
        IREE_HAL_REPLAY_OPERATION_CODE_QUEUE_TRANSFER) {
      continue;
    }
    found_transfer = true;
    EXPECT_TRUE(record.header.record_flags &
                IREE_HAL_REPLAY_FILE_RECORD_FLAG_QUEUE_BARRIERS);
    EXPECT_TRUE(record.header.record_flags &
                IREE_HAL_REPLAY_FILE_RECORD_FLAG_MEMORY_TRANSITION_RECIPES);
    EXPECT_EQ(record.barriers.before.count, 0u);
    ASSERT_EQ(record.barriers.after.count, 1u);
    iree_hal_replay_command_buffer_execution_barrier_payload_t action;
    memcpy(&action, record.barriers.after.payload.data, sizeof(action));
    EXPECT_EQ(action.flags, IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE);
    ASSERT_EQ(action.buffer_barrier_count, 1u);
    iree_hal_replay_buffer_barrier_payload_t range;
    memcpy(&range, record.barriers.after.payload.data + sizeof(action),
           sizeof(range));
    EXPECT_NE(range.buffer_ref.buffer_id, IREE_HAL_REPLAY_OBJECT_ID_NONE);
    EXPECT_EQ(range.buffer_ref.offset, 6u);
    EXPECT_EQ(range.buffer_ref.length, 4u);
    iree_hal_replay_memory_transition_recipe_payload_t recipe;
    memcpy(&recipe,
           record.barriers.after.payload.data + sizeof(action) + sizeof(range),
           sizeof(recipe));
    EXPECT_EQ(recipe.effects, IREE_HAL_MEMORY_EFFECT_RANGE_RELEASE_TO_SYSTEM);
    ASSERT_EQ(recipe.operation_count, 1u);
    iree_hal_replay_memory_transition_operation_payload_t operation;
    memcpy(&operation,
           record.barriers.after.payload.data + sizeof(action) + sizeof(range) +
               sizeof(recipe),
           sizeof(operation));
    EXPECT_EQ(operation.kind, IREE_HAL_MEMORY_TRANSITION_KIND_RANGE);
    EXPECT_EQ(operation.executor, IREE_HAL_MEMORY_TRANSITION_EXECUTOR_QUEUE);
    EXPECT_EQ(operation.operation,
              IREE_HAL_MEMORY_TRANSITION_OPERATION_RELEASE_TO_SYSTEM);
    EXPECT_EQ(operation.range_granularity, 64u);
  }
  EXPECT_TRUE(found_transfer);

  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, &options,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
  iree_hal_replay_recorder_release(recorder);
}

TEST(ReplayExecuteTest, ExecutesRecordedQueueBarrier) {
  std::vector<uint8_t> storage(32768, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);
  iree_hal_queue_t* wrapped_queue = iree_hal_device_queue(
      wrapped_device, /*family_ordinal=*/0, /*queue_ordinal=*/0);
  ASSERT_NE(nullptr, wrapped_queue);

  iree_hal_semaphore_t* semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, /*initial_value=*/0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &semaphore));
  iree_hal_semaphore_t* semaphores[] = {semaphore};

  uint64_t signal_value = 1;
  iree_hal_semaphore_list_t signal_list = {
      IREE_ARRAYSIZE(semaphores),
      semaphores,
      &signal_value,
  };
  const iree_hal_barrier_list_t empty = {};
  const iree_hal_queue_barriers_t boundaries[] = {{nullptr, nullptr},
                                                  {&empty, nullptr},
                                                  {nullptr, &empty},
                                                  {&empty, &empty}};
  for (const auto& barriers : boundaries) {
    IREE_ASSERT_OK(iree_hal_queue_barrier(
        wrapped_queue, iree_hal_semaphore_list_empty(), signal_list, &barriers,
        IREE_HAL_QUEUE_BARRIER_FLAG_NONE));
    IREE_ASSERT_OK(iree_hal_queue_flush(wrapped_queue));
    IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
        signal_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
    ++signal_value;
  }

  iree_hal_semaphore_release(semaphore);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, &options,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
  iree_hal_replay_recorder_release(recorder);
}

TEST(ReplayExecuteTest, ExecutesRecordedCommandBufferTransfers) {
  std::vector<uint8_t> storage(65536, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);
  iree_hal_queue_t* wrapped_queue = iree_hal_device_queue(
      wrapped_device, /*family_ordinal=*/0, /*queue_ordinal=*/0);
  ASSERT_NE(nullptr, wrapped_queue);
  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(CreateTestPool(
      wrapped_group,
      IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE,
      IREE_HAL_MAPPING_MODE_SCOPED, IREE_SV("replay.command_transfer"), &pool));
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(32, 1),
      iree_infinite_timeout(), &buffer));

  iree_hal_command_buffer_t* command_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_command_buffer_create(
      iree_hal_queue_family(wrapped_queue),
      IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT, IREE_HAL_COMMAND_CATEGORY_TRANSFER,
      /*binding_capacity=*/0, &command_buffer));
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(command_buffer));
  uint32_t fill_pattern = 0xCDCDCDCDu;
  IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer_linear(
      command_buffer, iree_hal_make_buffer_ref(buffer, 0, 16), &fill_pattern,
      sizeof(fill_pattern), IREE_HAL_FILL_FLAG_NONE));
  const iree_hal_memory_barrier_t transfer_barrier = {
      .source_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE,
      .target_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE,
  };
  const iree_hal_barrier_t execution_barrier = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
      .flags = IREE_HAL_BARRIER_FLAG_NONE,
      .effects = {IREE_HAL_MEMORY_EFFECT_GLOBAL_ACQUIRE_FROM_SYSTEM |
                  IREE_HAL_MEMORY_EFFECT_GLOBAL_RELEASE_TO_SYSTEM},
      .memory_barrier_count = 1,
      .memory_barriers = &transfer_barrier,
      .buffer_barrier_count = 0,
      .buffer_barriers = nullptr,
  };
  IREE_ASSERT_OK(
      iree_hal_command_buffer_barrier(command_buffer, &execution_barrier));
  const uint8_t update_data[8] = {
      0xE0, 0x20, 0x21, 0x22, 0x23, 0xE1, 0xE2, 0xE3,
  };
  IREE_ASSERT_OK(iree_hal_command_buffer_update_buffer_linear(
      command_buffer, update_data, /*source_offset=*/1,
      iree_hal_make_buffer_ref(buffer, 4, 4), IREE_HAL_UPDATE_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(command_buffer));

  iree_hal_semaphore_t* semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, /*initial_value=*/0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &semaphore));
  iree_hal_semaphore_t* semaphores[] = {semaphore};
  uint64_t signal_value = 1;
  iree_hal_semaphore_list_t signal_list = {
      IREE_ARRAYSIZE(semaphores),
      semaphores,
      &signal_value,
  };
  IREE_ASSERT_OK(iree_hal_queue_execute(
      wrapped_queue, iree_hal_semaphore_list_empty(), signal_list,
      command_buffer, iree_hal_buffer_binding_table_empty(),
      IREE_HAL_QUEUE_EXECUTE_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_queue_flush(wrapped_queue));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      signal_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));

  uint8_t actual[16] = {};
  IREE_ASSERT_OK(iree_hal_buffer_map_read(buffer, 0, actual, sizeof(actual)));
  const uint8_t expected[16] = {
      0xCD, 0xCD, 0xCD, 0xCD, 0x20, 0x21, 0x22, 0x23,
      0xCD, 0xCD, 0xCD, 0xCD, 0xCD, 0xCD, 0xCD, 0xCD,
  };
  EXPECT_EQ(memcmp(actual, expected, sizeof(actual)), 0);

  iree_hal_semaphore_release(semaphore);
  iree_hal_command_buffer_release(command_buffer);
  iree_hal_buffer_release(buffer);
  iree_hal_pool_release(pool);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  // Replay captures the chosen semantics, not process-local contract keys.
  const auto contents = GetCapturedFileContents(storage);
  iree_hal_replay_file_header_t header;
  iree_host_size_t offset = 0;
  IREE_ASSERT_OK(iree_hal_replay_file_parse_header(contents, &header, &offset));
  size_t captured_barrier_count = 0;
  size_t barrier_payload_offset = 0;
  while (offset < contents.data_length) {
    iree_hal_replay_file_record_t record;
    IREE_ASSERT_OK(
        iree_hal_replay_file_parse_record(contents, offset, &record, &offset));
    if (record.header.payload_type !=
        IREE_HAL_REPLAY_PAYLOAD_TYPE_COMMAND_BUFFER_EXECUTION_BARRIER) {
      continue;
    }
    iree_hal_replay_command_buffer_execution_barrier_payload_t payload;
    ASSERT_GE(record.payload.data_length, sizeof(payload));
    memcpy(&payload, record.payload.data, sizeof(payload));
    EXPECT_EQ(payload.flags, IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE |
                                 IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE);
    barrier_payload_offset = record.payload.data - storage.data();
    ++captured_barrier_count;
  }
  ASSERT_EQ(captured_barrier_count, 1u);

  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, &options,
                                              iree_allocator_system()));
  // Wire stage masks are wider than HAL stage masks. Reject unknown high bits
  // instead of narrowing them into a different, apparently valid dependency.
  iree_hal_replay_command_buffer_execution_barrier_payload_t original_barrier;
  memcpy(&original_barrier, storage.data() + barrier_payload_offset,
         sizeof(original_barrier));
  for (int boundary = 0; boundary < 2; ++boundary) {
    auto invalid_barrier = original_barrier;
    if (boundary == 0) {
      invalid_barrier.source_stage_mask |= UINT64_C(1) << 32;
    } else {
      invalid_barrier.target_stage_mask |= UINT64_C(1) << 32;
    }
    memcpy(storage.data() + barrier_payload_offset, &invalid_barrier,
           sizeof(invalid_barrier));
    IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS,
                          iree_hal_replay_execute_file(
                              GetCapturedFileContents(storage), replay_group,
                              &options, iree_allocator_system()));
  }
  memcpy(storage.data() + barrier_payload_offset, &original_barrier,
         sizeof(original_barrier));
  iree_hal_device_group_release(replay_group);
  iree_hal_replay_recorder_release(recorder);
}

TEST(ReplayExecuteTest, ExecutesRecordedIndirectCommandBufferBindings) {
  std::vector<uint8_t> storage(65536, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);
  iree_hal_queue_t* wrapped_queue = iree_hal_device_queue(
      wrapped_device, /*family_ordinal=*/0, /*queue_ordinal=*/0);
  ASSERT_NE(nullptr, wrapped_queue);
  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(CreateTestPool(
      wrapped_group,
      IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE,
      IREE_HAL_MAPPING_MODE_SCOPED, IREE_SV("replay.indirect_binding"), &pool));
  iree_hal_buffer_t* source_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(16, 1),
      iree_infinite_timeout(), &source_buffer));
  iree_hal_buffer_t* target_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(16, 1),
      iree_infinite_timeout(), &target_buffer));

  iree_hal_command_buffer_t* command_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_command_buffer_create(
      iree_hal_queue_family(wrapped_queue),
      IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT, IREE_HAL_COMMAND_CATEGORY_TRANSFER,
      /*binding_capacity=*/1, &command_buffer));
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(command_buffer));
  IREE_ASSERT_OK(iree_hal_command_buffer_copy_buffer_linear(
      command_buffer, iree_hal_make_buffer_ref(source_buffer, 0, 16),
      iree_hal_make_indirect_buffer_ref(/*buffer_slot=*/0, 0, 16),
      IREE_HAL_COPY_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(command_buffer));

  iree_hal_semaphore_t* semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, /*initial_value=*/0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &semaphore));
  iree_hal_semaphore_t* semaphores[] = {semaphore};
  uint64_t signal_value = 1;
  iree_hal_semaphore_list_t signal_list = {
      IREE_ARRAYSIZE(semaphores),
      semaphores,
      &signal_value,
  };
  iree_hal_buffer_binding_t binding = {
      target_buffer,
      0,
      16,
  };
  iree_hal_buffer_binding_table_t binding_table = {
      1,
      &binding,
  };
  IREE_ASSERT_OK(iree_hal_queue_execute(
      wrapped_queue, iree_hal_semaphore_list_empty(), signal_list,
      command_buffer, binding_table, IREE_HAL_QUEUE_EXECUTE_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_queue_flush(wrapped_queue));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      signal_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));

  iree_hal_semaphore_release(semaphore);
  iree_hal_command_buffer_release(command_buffer);
  iree_hal_buffer_release(target_buffer);
  iree_hal_buffer_release(source_buffer);
  iree_hal_pool_release(pool);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  iree_hal_replay_execute_options_t options =
      iree_hal_replay_execute_options_default();
  IREE_EXPECT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, &options,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
  iree_hal_replay_recorder_release(recorder);
}

}  // namespace
