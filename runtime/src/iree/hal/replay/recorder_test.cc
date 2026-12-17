// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/replay/recorder.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/hal/driver/task/registration/driver_module.h"
#include "iree/hal/replay/execute.h"
#include "iree/hal/replay/file_reader.h"
#include "iree/hal/replay/recorder_allocator.h"
#include "iree/hal/replay/recorder_record.h"
#include "iree/hal/slab_pool.h"
#include "iree/hal/testing/mock_device.h"
#include "iree/io/file_contents.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/testing/temp_file.h"

namespace {

static iree_hal_device_t* CreateMockDevice(const char* identifier) {
  iree_hal_mock_device_options_t options;
  iree_hal_mock_device_options_initialize(&options);
  options.identifier = iree_make_cstring_view(identifier);
  iree_hal_device_t* device = nullptr;
  IREE_CHECK_OK(
      iree_hal_mock_device_create(&options, iree_allocator_system(), &device));
  return device;
}

static iree_hal_device_group_t* CreateDeviceGroup(iree_host_size_t device_count,
                                                  iree_hal_device_t** devices) {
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

static iree_hal_device_group_t* CreateMockDeviceGroup() {
  iree_hal_device_t* device_a = CreateMockDevice("mock");
  iree_hal_device_t* device_b = CreateMockDevice("mock");
  iree_hal_device_t* devices[] = {device_a, device_b};

  iree_hal_device_group_t* group = CreateDeviceGroup(2, devices);
  iree_hal_device_release(device_a);
  iree_hal_device_release(device_b);
  return group;
}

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

static iree_hal_device_group_t* CreateTaskDeviceGroup() {
  iree_hal_device_t* device = CreateTaskDevice();
  iree_hal_device_t* devices[] = {device};
  iree_hal_device_group_t* group = CreateDeviceGroup(1, devices);
  iree_hal_device_release(device);
  return group;
}

static iree_status_t CreateTestPool(
    iree_hal_device_group_t* group, iree_hal_buffer_usage_t family_usage,
    iree_hal_mapping_mode_t host_mapping_modes,
    iree_hal_atomic_operation_capabilities_t atomic_operations,
    iree_string_view_t trace_name, iree_hal_pool_t** out_pool) {
  *out_pool = nullptr;
  iree_hal_device_t* device = iree_hal_device_group_device_at(group, 0);
  const iree_hal_pool_family_access_t family_access = {
      .family = iree_hal_device_queue_family(device, 0),
      .usage = family_usage,
      .interfaces = 0,
      .requirements = 0,
      .atomics = {.queue = atomic_operations},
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

static iree_status_t CreateTestPool(iree_hal_device_group_t* group,
                                    iree_hal_buffer_usage_t family_usage,
                                    iree_hal_mapping_mode_t host_mapping_modes,
                                    iree_string_view_t trace_name,
                                    iree_hal_pool_t** out_pool) {
  return CreateTestPool(group, family_usage, host_mapping_modes,
                        /*atomic_operations=*/{}, trace_name, out_pool);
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

#if IREE_FILE_IO_ENABLE && \
    (defined(IREE_PLATFORM_ANDROID) || defined(IREE_PLATFORM_LINUX))
iree::testing::TempFilePath WriteTempFile(iree_const_byte_span_t contents) {
  iree::testing::TempFilePath path("iree_hal_replay_recorder_file");
  IREE_EXPECT_OK(iree_io_file_contents_write(path.path_view(), contents,
                                             iree_allocator_system()));
  return path;
}
#endif  // IREE_FILE_IO_ENABLE && (IREE_PLATFORM_ANDROID ||
        // IREE_PLATFORM_LINUX)

struct ReplayRecordSummary {
  // Capture-time thread identifier on the session record.
  uint64_t session_thread_id = 0;
  iree_host_size_t session_record_count = 0;
  iree_host_size_t device_object_record_count = 0;
  iree_host_size_t allocator_object_record_count = 0;
  iree_host_size_t buffer_object_record_count = 0;
  iree_host_size_t command_buffer_object_record_count = 0;
  iree_host_size_t semaphore_object_record_count = 0;
  iree_host_size_t file_object_record_count = 0;
  // Queue objects and exact-queue operation records.
  struct {
    // Session-local object identifiers assigned to provisioned queues.
    std::vector<iree_hal_replay_object_id_t> provisioned_object_ids;
    // Number of successful exact-queue execute operation records.
    iree_host_size_t execute_record_count = 0;
    // Number of exact-queue execute records carrying replayable payloads.
    iree_host_size_t execute_payload_count = 0;
    // Queue object identifier targeted by the last exact-queue execute.
    iree_hal_replay_object_id_t last_execute_object_id = 0;
    // Number of successful exact-transfer operation records.
    iree_host_size_t transfer_record_count = 0;
    // Number of exact-transfer records carrying replayable payloads.
    iree_host_size_t transfer_payload_count = 0;
    // Queue object identifier targeted by the last exact transfer.
    iree_hal_replay_object_id_t last_transfer_object_id = 0;
    // Number of sibling operations in the last exact transfer.
    uint64_t last_transfer_operation_count = 0;
    // Number of successful exact transfers marked unsupported.
    iree_host_size_t unsupported_transfer_record_count = 0;
  } queue;
  iree_host_size_t external_file_object_count = 0;
  iree_host_size_t inline_file_object_count = 0;
  uint64_t inline_file_reference_length = 0;
  iree_host_size_t assign_topology_record_count = 0;
  iree_host_size_t refine_topology_record_count = 0;
  iree_host_size_t pool_allocate_buffer_record_count = 0;
  iree_host_size_t pool_import_buffer_record_count = 0;
  // Most recently captured mapping and mapped-data publication.
  struct {
    // Map operation arguments, including its access permissions and flags.
    iree_hal_replay_buffer_range_payload_t request = {};
    // Publication metadata from the last flush or unmap carrying bytes.
    iree_hal_replay_buffer_range_data_payload_t data = {};
  } mapping;
  iree_host_size_t buffer_map_range_record_count = 0;
  iree_host_size_t buffer_flush_range_record_count = 0;
  iree_host_size_t buffer_unmap_range_record_count = 0;
  // Replay scope marker records.
  struct {
    // Number of scope begin records.
    iree_host_size_t begin_record_count = 0;
    // Number of scope end records.
    iree_host_size_t end_record_count = 0;
    // Name from the last parsed scope record.
    std::string last_name;
  } scope;
  iree_host_size_t unsupported_pool_import_buffer_record_count = 0;
  iree_host_size_t unsupported_export_buffer_record_count = 0;
  iree_host_size_t unsupported_host_call_record_count = 0;
  iree_host_size_t buffer_range_data_payload_count = 0;
  iree_host_size_t pool_import_buffer_payload_count = 0;
  uint64_t pool_import_buffer_captured_data_length = 0;
  iree_host_size_t semaphore_object_payload_count = 0;
  // Memory type from the last parsed buffer object payload.
  iree_hal_memory_type_t last_buffer_memory_type = 0;
};

static ReplayRecordSummary ParseReplayRecordSummary(
    const std::vector<uint8_t>& storage) {
  ReplayRecordSummary summary;

  iree_hal_replay_file_header_t file_header;
  iree_host_size_t offset = 0;
  IREE_CHECK_OK(iree_hal_replay_file_parse_header(
      iree_make_const_byte_span(storage.data(), storage.size()), &file_header,
      &offset));
  EXPECT_LE(file_header.file_length, storage.size());
  iree_const_byte_span_t file_contents = iree_make_const_byte_span(
      storage.data(), (iree_host_size_t)file_header.file_length);

  uint64_t expected_sequence_ordinal = 0;
  while (offset < file_header.file_length) {
    iree_hal_replay_file_record_t record;
    IREE_CHECK_OK(iree_hal_replay_file_parse_record(file_contents, offset,
                                                    &record, &offset));
    EXPECT_EQ(expected_sequence_ordinal++, record.header.sequence_ordinal);
    switch (record.header.record_type) {
      case IREE_HAL_REPLAY_FILE_RECORD_TYPE_SESSION:
        summary.session_thread_id = record.header.thread_id;
        ++summary.session_record_count;
        break;
      case IREE_HAL_REPLAY_FILE_RECORD_TYPE_OBJECT:
        if (record.header.object_type == IREE_HAL_REPLAY_OBJECT_TYPE_DEVICE) {
          ++summary.device_object_record_count;
        } else if (record.header.object_type ==
                   IREE_HAL_REPLAY_OBJECT_TYPE_ALLOCATOR) {
          ++summary.allocator_object_record_count;
        } else if (record.header.object_type ==
                   IREE_HAL_REPLAY_OBJECT_TYPE_BUFFER) {
          ++summary.buffer_object_record_count;
          EXPECT_EQ(IREE_HAL_REPLAY_PAYLOAD_TYPE_BUFFER_OBJECT,
                    record.header.payload_type);
          iree_hal_replay_buffer_object_payload_t buffer_payload;
          if (record.payload.data_length != sizeof(buffer_payload)) {
            ADD_FAILURE() << "buffer object payload size mismatch";
            return summary;
          }
          memcpy(&buffer_payload, record.payload.data, sizeof(buffer_payload));
          summary.last_buffer_memory_type = buffer_payload.memory_type;
        } else if (record.header.object_type ==
                   IREE_HAL_REPLAY_OBJECT_TYPE_COMMAND_BUFFER) {
          ++summary.command_buffer_object_record_count;
        } else if (record.header.object_type ==
                   IREE_HAL_REPLAY_OBJECT_TYPE_SEMAPHORE) {
          ++summary.semaphore_object_record_count;
        } else if (record.header.object_type ==
                   IREE_HAL_REPLAY_OBJECT_TYPE_FILE) {
          ++summary.file_object_record_count;
          EXPECT_EQ(IREE_HAL_REPLAY_PAYLOAD_TYPE_FILE_OBJECT,
                    record.header.payload_type);
          iree_hal_replay_file_object_payload_t file_payload;
          if (record.payload.data_length < sizeof(file_payload)) {
            ADD_FAILURE() << "file object payload is short";
            return summary;
          }
          memcpy(&file_payload, record.payload.data, sizeof(file_payload));
          if (file_payload.reference_length > IREE_HOST_SIZE_MAX ||
              sizeof(file_payload) +
                      (iree_host_size_t)file_payload.reference_length !=
                  record.payload.data_length) {
            ADD_FAILURE() << "file object reference length mismatch";
            return summary;
          }
          if (file_payload.reference_type ==
              IREE_HAL_REPLAY_FILE_REFERENCE_TYPE_EXTERNAL_PATH) {
            ++summary.external_file_object_count;
          } else if (file_payload.reference_type ==
                     IREE_HAL_REPLAY_FILE_REFERENCE_TYPE_INLINE_BYTES) {
            ++summary.inline_file_object_count;
            summary.inline_file_reference_length +=
                file_payload.reference_length;
          }
        } else if (record.header.object_type ==
                   IREE_HAL_REPLAY_OBJECT_TYPE_QUEUE) {
          if (record.header.payload_type ==
              IREE_HAL_REPLAY_PAYLOAD_TYPE_PROVISIONED_QUEUE_OBJECT) {
            summary.queue.provisioned_object_ids.push_back(
                record.header.object_id);
          }
        }
        break;
      case IREE_HAL_REPLAY_FILE_RECORD_TYPE_OPERATION:
        if (record.header.operation_code ==
            IREE_HAL_REPLAY_OPERATION_CODE_DEVICE_ASSIGN_TOPOLOGY_INFO) {
          ++summary.assign_topology_record_count;
        } else if (record.header.operation_code ==
                   IREE_HAL_REPLAY_OPERATION_CODE_DEVICE_REFINE_TOPOLOGY_EDGE) {
          ++summary.refine_topology_record_count;
        } else if (record.header.operation_code ==
                   IREE_HAL_REPLAY_OPERATION_CODE_POOL_ALLOCATE_BUFFER) {
          ++summary.pool_allocate_buffer_record_count;
        } else if (record.header.operation_code ==
                   IREE_HAL_REPLAY_OPERATION_CODE_POOL_IMPORT_BUFFER) {
          ++summary.pool_import_buffer_record_count;
        } else if (record.header.operation_code ==
                   IREE_HAL_REPLAY_OPERATION_CODE_BUFFER_MAP_RANGE) {
          ++summary.buffer_map_range_record_count;
          if (record.payload.data_length != sizeof(summary.mapping.request)) {
            ADD_FAILURE() << "buffer map payload size mismatch";
            return summary;
          }
          memcpy(&summary.mapping.request, record.payload.data,
                 sizeof(summary.mapping.request));
        } else if (record.header.operation_code ==
                   IREE_HAL_REPLAY_OPERATION_CODE_BUFFER_FLUSH_RANGE) {
          ++summary.buffer_flush_range_record_count;
        } else if (record.header.operation_code ==
                   IREE_HAL_REPLAY_OPERATION_CODE_BUFFER_UNMAP_RANGE) {
          ++summary.buffer_unmap_range_record_count;
        } else if (record.header.operation_code ==
                   IREE_HAL_REPLAY_OPERATION_CODE_QUEUE_EXECUTE) {
          ++summary.queue.execute_record_count;
          summary.queue.last_execute_object_id = record.header.object_id;
        } else if (record.header.operation_code ==
                   IREE_HAL_REPLAY_OPERATION_CODE_QUEUE_TRANSFER) {
          ++summary.queue.transfer_record_count;
          summary.queue.last_transfer_object_id = record.header.object_id;
        } else if (record.header.operation_code ==
                   IREE_HAL_REPLAY_OPERATION_CODE_REPLAY_SCOPE_BEGIN) {
          ++summary.scope.begin_record_count;
        } else if (record.header.operation_code ==
                   IREE_HAL_REPLAY_OPERATION_CODE_REPLAY_SCOPE_END) {
          ++summary.scope.end_record_count;
        }
        if (record.header.payload_type ==
            IREE_HAL_REPLAY_PAYLOAD_TYPE_BUFFER_RANGE_DATA) {
          ++summary.buffer_range_data_payload_count;
          if (record.payload.data_length < sizeof(summary.mapping.data)) {
            ADD_FAILURE() << "buffer data payload is short";
            return summary;
          }
          memcpy(&summary.mapping.data, record.payload.data,
                 sizeof(summary.mapping.data));
        } else if (record.header.payload_type ==
                   IREE_HAL_REPLAY_PAYLOAD_TYPE_POOL_IMPORT_BUFFER) {
          ++summary.pool_import_buffer_payload_count;
          iree_hal_replay_pool_import_buffer_payload_t import_payload;
          if (record.payload.data_length < sizeof(import_payload)) {
            ADD_FAILURE() << "import buffer payload is short";
            return summary;
          }
          memcpy(&import_payload, record.payload.data, sizeof(import_payload));
          summary.pool_import_buffer_captured_data_length +=
              import_payload.data_length;
        } else if (record.header.payload_type ==
                   IREE_HAL_REPLAY_PAYLOAD_TYPE_QUEUE_EXECUTE) {
          ++summary.queue.execute_payload_count;
        } else if (record.header.payload_type ==
                   IREE_HAL_REPLAY_PAYLOAD_TYPE_SEMAPHORE_OBJECT) {
          ++summary.semaphore_object_payload_count;
        } else if (record.header.payload_type ==
                   IREE_HAL_REPLAY_PAYLOAD_TYPE_QUEUE_TRANSFER) {
          ++summary.queue.transfer_payload_count;
          iree_hal_replay_queue_transfer_payload_t transfer_payload;
          if (record.payload.data_length < sizeof(transfer_payload)) {
            ADD_FAILURE() << "queue transfer payload is short";
            return summary;
          }
          memcpy(&transfer_payload, record.payload.data,
                 sizeof(transfer_payload));
          summary.queue.last_transfer_operation_count =
              transfer_payload.operation_count;
        } else if (record.header.payload_type ==
                   IREE_HAL_REPLAY_PAYLOAD_TYPE_REPLAY_SCOPE) {
          iree_hal_replay_scope_payload_t scope_payload;
          if (record.payload.data_length < sizeof(scope_payload)) {
            ADD_FAILURE() << "scope payload is short";
            return summary;
          }
          memcpy(&scope_payload, record.payload.data, sizeof(scope_payload));
          if (scope_payload.name_length > IREE_HOST_SIZE_MAX ||
              sizeof(scope_payload) +
                      (iree_host_size_t)scope_payload.name_length !=
                  record.payload.data_length) {
            ADD_FAILURE() << "scope payload name length mismatch";
            return summary;
          }
          summary.scope.last_name.assign(
              (const char*)record.payload.data + sizeof(scope_payload),
              (iree_host_size_t)scope_payload.name_length);
        }
        EXPECT_EQ((uint32_t)IREE_STATUS_OK, record.header.status_code);
        break;
      case IREE_HAL_REPLAY_FILE_RECORD_TYPE_UNSUPPORTED:
        if (record.header.operation_code ==
            IREE_HAL_REPLAY_OPERATION_CODE_POOL_IMPORT_BUFFER) {
          ++summary.unsupported_pool_import_buffer_record_count;
        } else if (record.header.operation_code ==
                   IREE_HAL_REPLAY_OPERATION_CODE_BUFFER_EXPORT) {
          ++summary.unsupported_export_buffer_record_count;
          EXPECT_EQ(IREE_HAL_REPLAY_OBJECT_TYPE_BUFFER,
                    record.header.object_type);
          EXPECT_NE(IREE_HAL_REPLAY_OBJECT_ID_NONE, record.header.object_id);
        } else if (record.header.operation_code ==
                   IREE_HAL_REPLAY_OPERATION_CODE_QUEUE_HOST_CALL) {
          ++summary.unsupported_host_call_record_count;
        } else if (record.header.operation_code ==
                   IREE_HAL_REPLAY_OPERATION_CODE_QUEUE_TRANSFER) {
          ++summary.queue.unsupported_transfer_record_count;
          EXPECT_EQ(IREE_HAL_REPLAY_PAYLOAD_TYPE_NONE,
                    record.header.payload_type);
        }
        EXPECT_EQ((uint32_t)IREE_STATUS_OK, record.header.status_code);
        break;
      default:
        break;
    }
  }

  return summary;
}

static std::vector<iree_hal_replay_file_record_t> ParseOperationRecords(
    const std::vector<uint8_t>& storage) {
  iree_hal_replay_file_header_t file_header;
  iree_host_size_t offset = 0;
  IREE_CHECK_OK(iree_hal_replay_file_parse_header(
      iree_make_const_byte_span(storage.data(), storage.size()), &file_header,
      &offset));
  iree_const_byte_span_t file_contents = iree_make_const_byte_span(
      storage.data(), (iree_host_size_t)file_header.file_length);

  std::vector<iree_hal_replay_file_record_t> records;
  while (offset < file_header.file_length) {
    iree_hal_replay_file_record_t record;
    IREE_CHECK_OK(iree_hal_replay_file_parse_record(file_contents, offset,
                                                    &record, &offset));
    if (record.header.record_type ==
        IREE_HAL_REPLAY_FILE_RECORD_TYPE_OPERATION) {
      records.push_back(record);
    }
  }
  return records;
}

static const iree_hal_replay_file_record_t* FindOperationRecord(
    const std::vector<iree_hal_replay_file_record_t>& records,
    iree_hal_replay_operation_code_t operation_code) {
  for (const auto& record : records) {
    if (record.header.operation_code == operation_code) {
      return &record;
    }
  }
  return nullptr;
}

static void ReadQueueSemaphoreTail(
    const iree_hal_replay_file_record_t& record,
    iree_host_size_t fixed_payload_size,
    iree_hal_replay_semaphore_timepoint_payload_t* out_wait_payload,
    iree_hal_replay_semaphore_timepoint_payload_t* out_signal_payload) {
  ASSERT_EQ(fixed_payload_size +
                2 * sizeof(iree_hal_replay_semaphore_timepoint_payload_t),
            record.payload.data_length);
  memcpy(out_wait_payload, record.payload.data + fixed_payload_size,
         sizeof(*out_wait_payload));
  memcpy(out_signal_payload,
         record.payload.data + fixed_payload_size + sizeof(*out_wait_payload),
         sizeof(*out_signal_payload));
}

static iree_status_t CountHostCall(void* user_data, const uint64_t args[4],
                                   iree_hal_host_call_context_t* context) {
  (void)args;
  (void)context;
  ++*(int*)user_data;
  return iree_ok_status();
}

TEST(ReplayRecorderTest, RecordsAvailableThreadIdentifier) {
  std::vector<uint8_t> storage(4096, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);
  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);

  ReplayRecordSummary summary = ParseReplayRecordSummary(storage);
  EXPECT_EQ(1u, summary.session_record_count);
#if IREE_SYNCHRONIZATION_DISABLE_UNSAFE
  EXPECT_EQ(0u, summary.session_thread_id);
#elif defined(IREE_PLATFORM_ANDROID) || defined(IREE_PLATFORM_APPLE) || \
    defined(IREE_PLATFORM_LINUX) || defined(IREE_PLATFORM_WINDOWS)
  EXPECT_NE(0u, summary.session_thread_id);
#else
  EXPECT_EQ(0u, summary.session_thread_id);
#endif  // native thread identifiers available
}

TEST(ReplayRecorderTest, RecordsNamedScopes) {
  std::vector<uint8_t> storage(4096, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  IREE_ASSERT_OK(iree_hal_replay_recorder_scope_begin(
      recorder, iree_make_cstring_view("execute")));
  IREE_ASSERT_OK(iree_hal_replay_recorder_scope_end(
      recorder, iree_make_cstring_view("execute")));
  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);

  ReplayRecordSummary summary = ParseReplayRecordSummary(storage);
  EXPECT_EQ(1u, summary.session_record_count);
  EXPECT_EQ(1u, summary.scope.begin_record_count);
  EXPECT_EQ(1u, summary.scope.end_record_count);
  EXPECT_EQ("execute", summary.scope.last_name);
}

TEST(ReplayRecorderTest, RecordingFailurePreservesOperationStatus) {
  std::vector<uint8_t> storage(1024, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_replay_pending_record_t pending_record = {};
  IREE_ASSERT_OK(iree_hal_replay_recorder_begin_operation(
      recorder, IREE_HAL_REPLAY_OBJECT_ID_NONE, IREE_HAL_REPLAY_OBJECT_ID_NONE,
      IREE_HAL_REPLAY_OBJECT_ID_NONE, IREE_HAL_REPLAY_OBJECT_TYPE_QUEUE,
      IREE_HAL_REPLAY_OPERATION_CODE_QUEUE_BARRIER,
      IREE_HAL_REPLAY_PAYLOAD_TYPE_QUEUE_BARRIER, &pending_record));
  std::vector<uint8_t> oversized_payload(storage.size() * 2, 0);
  const iree_const_byte_span_t payload = iree_make_const_byte_span(
      oversized_payload.data(), oversized_payload.size());
  IREE_EXPECT_OK(iree_hal_replay_recorder_end_operation_with_payload(
      &pending_record, iree_ok_status(), /*iovec_count=*/1, &payload));

  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);
}

TEST(ReplayRecorderTest, WrapDeviceGroupRecordsOrderedDeviceOperations) {
  std::vector<uint8_t> storage(16384, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateMockDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);
  iree_hal_topology_edge_t edge = {};
  IREE_ASSERT_OK(iree_hal_device_refine_topology_edge(
      wrapped_device, iree_hal_device_group_device_at(wrapped_group, 1),
      &edge));

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  ReplayRecordSummary summary = ParseReplayRecordSummary(storage);
  EXPECT_EQ(1u, summary.session_record_count);
  EXPECT_EQ(2u, summary.device_object_record_count);
  EXPECT_EQ(2u, summary.assign_topology_record_count);
  EXPECT_EQ(1u, summary.refine_topology_record_count);
}

TEST(ReplayRecorderTest, RecordsExactQueueTransferTransaction) {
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

  const uint8_t fill_pattern = 0xA5;
  const uint8_t update_data[] = {0xE0, 0x21, 0x22, 0x23, 0x24, 0xE5};
  const uint8_t upload_data[] = {0x31, 0x32, 0x33, 0x34};
  uint8_t download_data[4] = {};
  iree_hal_transfer_operation_t operations[5] = {};
  iree_hal_fill_region_t operations_fill_regions[5] = {};
  iree_hal_transfer_region_t operations_transfer_regions[5] = {};
  operations[0].type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL;
  operations[0].fill.target_buffer = target_buffer;
  operations[0].fill.target_offset = 0;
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
  operations[2].copy.source_offset = 0;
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
  IREE_ASSERT_OK(iree_hal_queue_transfer(
      queue, iree_hal_semaphore_list_empty(), signal_list,
      IREE_ARRAYSIZE(operations), operations, /*barriers=*/NULL));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      signal_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));

  const uint8_t expected_target[] = {
      0xA5, 0xA5, 0xA5, 0xA5, 0x21, 0x22, 0x23, 0x24,
      0x10, 0x11, 0x12, 0x13, 0x31, 0x32, 0x33, 0x34,
  };
  uint8_t actual_target[sizeof(expected_target)] = {};
  IREE_ASSERT_OK(iree_hal_buffer_map_read(target_buffer, /*source_offset=*/0,
                                          actual_target,
                                          sizeof(actual_target)));
  EXPECT_EQ(0, memcmp(expected_target, actual_target, sizeof(expected_target)));
  EXPECT_EQ(0, memcmp(source_data + 4, download_data, sizeof(download_data)));

  iree_hal_semaphore_release(signal_semaphore);
  iree_hal_buffer_release(target_buffer);
  iree_hal_buffer_release(source_buffer);
  iree_hal_pool_release(pool);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  const ReplayRecordSummary summary = ParseReplayRecordSummary(storage);
  EXPECT_FALSE(summary.queue.provisioned_object_ids.empty());
  EXPECT_EQ(1u, summary.queue.transfer_record_count);
  EXPECT_EQ(1u, summary.queue.transfer_payload_count);
  EXPECT_EQ(IREE_ARRAYSIZE(operations),
            summary.queue.last_transfer_operation_count);
  bool transfer_targets_provisioned_queue = false;
  for (iree_hal_replay_object_id_t queue_id :
       summary.queue.provisioned_object_ids) {
    transfer_targets_provisioned_queue |=
        queue_id == summary.queue.last_transfer_object_id;
  }
  EXPECT_TRUE(transfer_targets_provisioned_queue);
}

TEST(ReplayRecorderTest, UploadWithDeviceDependencyCanBeCapturedAndReplayed) {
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

  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(CreateTestPool(wrapped_group, IREE_HAL_BUFFER_USAGE_TRANSFER,
                                IREE_HAL_MAPPING_MODE_SCOPED,
                                IREE_SV("replay.waitful_upload"), &pool));
  iree_hal_buffer_t* target_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(/*allocation_size=*/4, 1),
      iree_infinite_timeout(), &target_buffer));

  iree_hal_semaphore_t* wait_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device, iree_hal_make_queue_family_affinity(0),
      /*initial_value=*/0, IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &wait_semaphore));
  iree_hal_semaphore_t* signal_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device, iree_hal_make_queue_family_affinity(0),
      /*initial_value=*/0, IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &signal_semaphore));
  uint64_t wait_value = 1;
  const iree_hal_semaphore_list_t wait_list = {
      .count = 1,
      .semaphores = &wait_semaphore,
      .payload_values = &wait_value,
  };
  uint64_t signal_value = 1;
  const iree_hal_semaphore_list_t signal_list = {
      .count = 1,
      .semaphores = &signal_semaphore,
      .payload_values = &signal_value,
  };

  // The upload source is ready even though the destination has a dependency.
  // Capture may read it immediately without waiting for the fill to complete.
  const uint8_t fill_pattern = 0xA5;
  const uint8_t upload_data[] = {0x10, 0x11, 0x12, 0x13};
  IREE_ASSERT_OK(iree_hal_queue_fill_linear(
      queue, iree_hal_semaphore_list_empty(), wait_list, target_buffer, 0,
      sizeof(upload_data), &fill_pattern, sizeof(fill_pattern), nullptr,
      IREE_HAL_FILL_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_queue_upload_linear(
      queue, wait_list, signal_list, upload_data, target_buffer,
      /*target_offset=*/0, sizeof(upload_data), /*barriers=*/NULL));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      signal_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
  uint8_t actual_data[sizeof(upload_data)] = {};
  IREE_ASSERT_OK(iree_hal_buffer_map_read(target_buffer, /*source_offset=*/0,
                                          actual_data, sizeof(actual_data)));
  EXPECT_EQ(0, memcmp(upload_data, actual_data, sizeof(upload_data)));

  iree_hal_semaphore_release(signal_semaphore);
  iree_hal_semaphore_release(wait_semaphore);
  iree_hal_buffer_release(target_buffer);
  iree_hal_pool_release(pool);
  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  const ReplayRecordSummary summary = ParseReplayRecordSummary(storage);
  EXPECT_EQ(2u, summary.queue.transfer_record_count);
  EXPECT_EQ(2u, summary.queue.transfer_payload_count);
  EXPECT_EQ(0u, summary.queue.unsupported_transfer_record_count);

  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  IREE_ASSERT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, /*options=*/nullptr,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
  iree_hal_replay_recorder_release(recorder);
}

TEST(ReplayRecorderTest, WrappedDeviceRecordsHostCallAsUnsupported) {
  std::vector<uint8_t> storage(16384, 0);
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
  int call_count = 0;
  iree_hal_host_call_t call =
      iree_hal_make_host_call(CountHostCall, &call_count);
  iree_hal_semaphore_t* signal_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, /*initial_value=*/0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &signal_semaphore));
  uint64_t signal_value = 1;
  const iree_hal_semaphore_list_t signal_semaphore_list = {
      .count = 1,
      .semaphores = &signal_semaphore,
      .payload_values = &signal_value,
  };
  const uint64_t args[4] = {0, 1, 2, 3};
  IREE_ASSERT_OK(iree_hal_queue_host_call(
      queue, iree_hal_semaphore_list_empty(), signal_semaphore_list, call, args,
      IREE_HAL_HOST_CALL_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_wait(signal_semaphore, signal_value,
                                         iree_infinite_timeout(),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
  EXPECT_EQ(1, call_count);
  iree_hal_semaphore_release(signal_semaphore);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  ReplayRecordSummary summary = ParseReplayRecordSummary(storage);
  EXPECT_EQ(1u, summary.unsupported_host_call_record_count);
}

TEST(ReplayRecorderTest, WrappedImportsAndExportsPreserveNativeBufferViews) {
  std::vector<uint8_t> storage(32768, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);

  // Wrapper families name the same memory sites without sharing mutable
  // family objects. Pool contracts prepared before wrapping stay applicable.
  iree_hal_device_t* source_device =
      iree_hal_device_group_device_at(source_group, 0);
  for (auto kind : {IREE_HAL_MEMORY_SITE_HOST, IREE_HAL_MEMORY_SITE_QUEUE,
                    IREE_HAL_MEMORY_SITE_PROGRAM}) {
    iree_hal_memory_site_t source_site = {
        kind, iree_hal_device_queue_family(source_device, 0)};
    iree_hal_memory_site_t wrapped_site = {
        kind, iree_hal_device_queue_family(wrapped_device, 0)};
    iree_hal_memory_scope_t source_scope;
    iree_hal_memory_scope_t wrapped_scope;
    IREE_ASSERT_OK(iree_hal_device_group_resolve_memory_scope(
        source_group, source_site, &source_scope));
    IREE_ASSERT_OK(iree_hal_device_group_resolve_memory_scope(
        wrapped_group, wrapped_site, &wrapped_scope));
    EXPECT_EQ(source_scope.domain, wrapped_scope.domain);
    EXPECT_EQ(source_scope.id, wrapped_scope.id);
    EXPECT_NE(source_site.family, wrapped_site.family);
  }

  alignas(64) uint8_t imported_storage[16] = {0, 1, 2,  3,  4,  5,  6,  7,
                                              8, 9, 10, 11, 12, 13, 14, 15};
  const iree_hal_external_storage_class_t host_pointer_class =
      iree_hal_make_external_storage_class(
          IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER);
  const iree_hal_pool_import_class_t import_class = {
      .storage_class = host_pointer_class,
      .exports =
          {
              .class_count = 1,
              .classes = &host_pointer_class,
          },
  };
  const iree_hal_pool_scope_t scope = {
      .family_count = 0,
      .families = nullptr,
      .host =
          {
              .access = IREE_HAL_MEMORY_ACCESS_ALL,
              .modes = IREE_HAL_MAPPING_MODE_PERSISTENT,
              .properties = IREE_HAL_HOST_MEMORY_PROPERTY_NONE,
          },
  };
  iree_hal_slab_pool_options_t pool_options;
  iree_hal_slab_pool_options_initialize(&pool_options);
  pool_options.owned.exports.class_count = 1;
  pool_options.owned.exports.classes = &host_pointer_class;
  pool_options.imports.class_count = 1;
  pool_options.imports.classes = &import_class;
  pool_options.trace_name = IREE_SV("replay.host_interop");
  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(iree_hal_slab_pool_create(wrapped_group, scope, &pool_options,
                                           iree_allocator_system(), &pool));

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

  iree_hal_buffer_t* allocated_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(sizeof(imported_storage), 1),
      iree_infinite_timeout(), &allocated_buffer));
  iree_hal_external_storage_t exported_buffer = {};
  iree_hal_buffer_range_t logical_range = {};
  IREE_ASSERT_OK(iree_hal_buffer_export(
      allocated_buffer, iree_hal_make_buffer_range(0, IREE_HAL_WHOLE_BUFFER),
      iree_hal_make_external_storage_class(
          IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER),
      &exported_buffer, &logical_range));
  EXPECT_EQ(IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER,
            exported_buffer.storage_class.type);
  iree_hal_external_storage_release(&exported_buffer);

  iree_hal_buffer_t* subspan = nullptr;
  IREE_ASSERT_OK(iree_hal_buffer_subspan(imported_buffer, 4, 8,
                                         iree_allocator_system(), &subspan));
  iree_hal_buffer_t* nested_subspan = nullptr;
  IREE_ASSERT_OK(iree_hal_buffer_subspan(subspan, 2, 4, iree_allocator_system(),
                                         &nested_subspan));
  iree_hal_buffer_release(subspan);
  iree_hal_buffer_release(imported_buffer);
  IREE_ASSERT_OK(iree_hal_buffer_export(
      nested_subspan, iree_hal_make_buffer_range(0, IREE_HAL_WHOLE_BUFFER),
      iree_hal_make_external_storage_class(
          IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER),
      &exported_buffer, &logical_range));
  EXPECT_EQ(imported_storage, exported_buffer.payload.host_pointer);
  EXPECT_EQ(sizeof(imported_storage), exported_buffer.byte_length);
  EXPECT_EQ(6u, logical_range.byte_offset);
  EXPECT_EQ(4u, logical_range.byte_length);
  const uint8_t expected[] = {6, 7, 8, 9};
  EXPECT_EQ(0,
            memcmp(expected,
                   static_cast<uint8_t*>(exported_buffer.payload.host_pointer) +
                       logical_range.byte_offset,
                   sizeof(expected)));
  iree_hal_external_storage_release(&exported_buffer);
  iree_hal_buffer_release(nested_subspan);
  iree_hal_buffer_release(allocated_buffer);
  iree_hal_pool_release(pool);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  ReplayRecordSummary summary = ParseReplayRecordSummary(storage);
  EXPECT_EQ(1u, summary.pool_import_buffer_record_count);
  EXPECT_EQ(1u, summary.pool_import_buffer_payload_count);
  EXPECT_EQ(sizeof(imported_storage),
            summary.pool_import_buffer_captured_data_length);
  EXPECT_EQ(2u, summary.unsupported_export_buffer_record_count);
  EXPECT_EQ(2u, summary.buffer_object_record_count);
}

TEST(ReplayRecorderTest, WrappedPoolRecordsBuffersAndMapping) {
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
  iree_hal_pool_capabilities_t capabilities;
  iree_hal_pool_query_capabilities(pool, &capabilities);
  ASSERT_NE(capabilities.allocation_limits, nullptr);
  EXPECT_TRUE(iree_hal_memory_limit_id_equal(
      capabilities.allocation_limits->storage_id,
      iree_hal_pool_host_allocation_limits()->storage_id));
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(16, 1),
      iree_infinite_timeout(), &buffer));

  iree_hal_buffer_mapping_t mapping;
  IREE_ASSERT_OK(iree_hal_buffer_map_range(
      buffer, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_WRITE,
      IREE_HAL_BUFFER_MAP_FLAG_DISCARD | IREE_HAL_BUFFER_MAP_FLAG_MAY_ALIAS, 0,
      16, &mapping));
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
  iree_hal_replay_recorder_release(recorder);
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  ReplayRecordSummary summary = ParseReplayRecordSummary(storage);
  EXPECT_EQ(1u, summary.session_record_count);
  EXPECT_EQ(1u, summary.device_object_record_count);
  EXPECT_EQ(1u, summary.allocator_object_record_count);
  EXPECT_EQ(1u, summary.buffer_object_record_count);
  EXPECT_EQ(1u, summary.pool_allocate_buffer_record_count);
  EXPECT_EQ(1u, summary.buffer_map_range_record_count);
  EXPECT_EQ(1u, summary.buffer_flush_range_record_count);
  EXPECT_EQ(1u, summary.buffer_unmap_range_record_count);
  EXPECT_EQ(2u, summary.buffer_range_data_payload_count);
  EXPECT_EQ(IREE_HAL_MAPPING_MODE_SCOPED, summary.mapping.request.mapping_mode);
  EXPECT_EQ(IREE_HAL_MEMORY_ACCESS_WRITE,
            summary.mapping.request.memory_access);
  EXPECT_EQ(
      IREE_HAL_BUFFER_MAP_FLAG_DISCARD | IREE_HAL_BUFFER_MAP_FLAG_MAY_ALIAS,
      summary.mapping.request.map_flags);
  EXPECT_EQ(summary.mapping.request.map_flags, summary.mapping.data.map_flags);
  EXPECT_EQ(IREE_HAL_MEMORY_ACCESS_WRITE, summary.mapping.data.memory_access);
}

TEST(ReplayRecorderTest, PersistentWriteMapsFailLoud) {
  std::vector<uint8_t> storage(32768, 0);
  iree_hal_replay_recorder_t* recorder = CreateHostAllocationRecorder(&storage);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));

  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(CreateTestPool(wrapped_group, IREE_HAL_BUFFER_USAGE_NONE,
                                IREE_HAL_MAPPING_MODE_PERSISTENT,
                                IREE_SV("replay.persistent_mapping"), &pool));
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(16, 1),
      iree_infinite_timeout(), &buffer));

  iree_hal_buffer_mapping_t mapping;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                        iree_hal_buffer_map_range(
                            buffer, IREE_HAL_MAPPING_MODE_PERSISTENT,
                            IREE_HAL_MEMORY_ACCESS_WRITE,
                            IREE_HAL_BUFFER_MAP_FLAG_NONE, 0, 16, &mapping));
  iree_hal_buffer_release(buffer);
  iree_hal_pool_release(pool);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);
}

TEST(ReplayRecorderTest, ExternalFileFailPolicyRejectsFdBackedFiles) {
#if IREE_FILE_IO_ENABLE && \
    (defined(IREE_PLATFORM_ANDROID) || defined(IREE_PLATFORM_LINUX))
  const uint8_t file_contents[4] = {0x00, 0x01, 0x02, 0x03};
  iree::testing::TempFilePath source_file = WriteTempFile(
      iree_make_const_byte_span(file_contents, sizeof(file_contents)));

  std::vector<uint8_t> storage(32768, 0);
  iree_hal_replay_recorder_options_t options =
      iree_hal_replay_recorder_options_default();
  options.external_file_policy =
      IREE_HAL_REPLAY_RECORDER_EXTERNAL_FILE_POLICY_FAIL;
  iree_hal_replay_recorder_t* recorder =
      CreateHostAllocationRecorder(&storage, &options);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));
  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);

  iree_io_file_handle_t* file_handle = nullptr;
  IREE_ASSERT_OK(iree_io_file_handle_open(
      IREE_IO_FILE_MODE_READ | IREE_IO_FILE_MODE_RANDOM_ACCESS,
      source_file.path_view(), iree_allocator_system(), &file_handle));
  iree_hal_file_t* file = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_FAILED_PRECONDITION,
      iree_hal_file_import(wrapped_device, /*storage_pool=*/nullptr,
                           IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
                           IREE_HAL_MEMORY_ACCESS_READ, file_handle,
                           IREE_HAL_EXTERNAL_FILE_FLAG_NONE, &file));
  EXPECT_EQ(nullptr, file);
  iree_io_file_handle_release(file_handle);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);
#else
  GTEST_SKIP() << "FD-backed replay requires POSIX file IO.";
#endif  // IREE_FILE_IO_ENABLE && (IREE_PLATFORM_ANDROID ||
        // IREE_PLATFORM_LINUX)
}

TEST(ReplayRecorderTest, ExternalFileCaptureAllPolicyEmbedsFdBackedFiles) {
#if IREE_FILE_IO_ENABLE && \
    (defined(IREE_PLATFORM_ANDROID) || defined(IREE_PLATFORM_LINUX))
  const uint8_t file_contents[4] = {0x00, 0x01, 0x02, 0x03};
  iree::testing::TempFilePath source_file = WriteTempFile(
      iree_make_const_byte_span(file_contents, sizeof(file_contents)));

  std::vector<uint8_t> storage(32768, 0);
  iree_hal_replay_recorder_options_t options =
      iree_hal_replay_recorder_options_default();
  options.external_file_policy =
      IREE_HAL_REPLAY_RECORDER_EXTERNAL_FILE_POLICY_CAPTURE_ALL;
  iree_hal_replay_recorder_t* recorder =
      CreateHostAllocationRecorder(&storage, &options);

  iree_hal_device_group_t* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));
  iree_hal_device_t* wrapped_device =
      iree_hal_device_group_device_at(wrapped_group, 0);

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
  iree_hal_file_release(file);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  ReplayRecordSummary summary = ParseReplayRecordSummary(storage);
  EXPECT_EQ(1u, summary.file_object_record_count);
  EXPECT_EQ(0u, summary.external_file_object_count);
  EXPECT_EQ(1u, summary.inline_file_object_count);
  EXPECT_EQ(sizeof(file_contents), summary.inline_file_reference_length);
#else
  GTEST_SKIP() << "FD-backed replay requires POSIX file IO.";
#endif  // IREE_FILE_IO_ENABLE && (IREE_PLATFORM_ANDROID ||
        // IREE_PLATFORM_LINUX)
}

TEST(ReplayRecorderTest, WrappedDeviceRecordsQueueExecuteWithSparseBindings) {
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

  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(CreateTestPool(wrapped_group,
                                IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET, 0,
                                IREE_SV("replay.sparse_bindings"), &pool));
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(64, 1),
      iree_infinite_timeout(), &buffer));

  iree_hal_command_buffer_t* command_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_command_buffer_create(
      iree_hal_queue_family(wrapped_queue),
      IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT, IREE_HAL_COMMAND_CATEGORY_TRANSFER,
      /*binding_capacity=*/2, &command_buffer));
  const uint32_t fill_pattern = 0xA5A5A5A5u;
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(command_buffer));
  IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer_linear(
      command_buffer,
      iree_hal_make_indirect_buffer_ref(/*buffer_slot=*/1, /*offset=*/0,
                                        /*length=*/64),
      &fill_pattern, sizeof(fill_pattern), IREE_HAL_FILL_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(command_buffer));

  iree_hal_semaphore_t* wait_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, /*initial_value=*/0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &wait_semaphore));
  iree_hal_semaphore_t* signal_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, /*initial_value=*/0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &signal_semaphore));

  iree_hal_semaphore_t* wait_semaphores[] = {wait_semaphore};
  uint64_t wait_values[] = {0};
  iree_hal_semaphore_list_t wait_list = {
      IREE_ARRAYSIZE(wait_semaphores),
      wait_semaphores,
      wait_values,
  };
  iree_hal_semaphore_t* signal_semaphores[] = {signal_semaphore};
  uint64_t signal_values[] = {1};
  iree_hal_semaphore_list_t signal_list = {
      IREE_ARRAYSIZE(signal_semaphores),
      signal_semaphores,
      signal_values,
  };
  const iree_hal_buffer_binding_t bindings[] = {
      {.buffer = nullptr, .offset = 0, .length = 0},
      {buffer, /*offset=*/0, IREE_HAL_WHOLE_BUFFER},
  };
  IREE_ASSERT_OK(iree_hal_queue_execute(
      wrapped_queue, wait_list, signal_list, command_buffer,
      {IREE_ARRAYSIZE(bindings), bindings}, IREE_HAL_QUEUE_EXECUTE_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_queue_flush(wrapped_queue));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      signal_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));

  iree_hal_semaphore_release(signal_semaphore);
  iree_hal_semaphore_release(wait_semaphore);
  iree_hal_command_buffer_release(command_buffer);
  iree_hal_buffer_release(buffer);
  iree_hal_pool_release(pool);

  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  ReplayRecordSummary summary = ParseReplayRecordSummary(storage);
  EXPECT_EQ(1u, summary.command_buffer_object_record_count);
  EXPECT_EQ(2u, summary.semaphore_object_record_count);
  EXPECT_EQ(2u, summary.semaphore_object_payload_count);
  EXPECT_EQ(1u, summary.queue.execute_record_count);
  EXPECT_EQ(1u, summary.queue.execute_payload_count);
  ASSERT_FALSE(summary.queue.provisioned_object_ids.empty());
  EXPECT_EQ(summary.queue.provisioned_object_ids.front(),
            summary.queue.last_execute_object_id);
}

TEST(ReplayRecorderTest, RecordsAndExecutesRectangularTransfers) {
  std::vector<uint8_t> storage(65536, 0);
  auto* recorder = CreateHostAllocationRecorder(&storage);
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
      pool, iree_hal_make_pool_reservation_request(2048, 4),
      iree_infinite_timeout(), &source));
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(2048, 4),
      iree_infinite_timeout(), &target));
  std::vector<uint8_t> input(1024);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = uint8_t(i * 17 + 3);
  }
  std::vector<uint8_t> expected(2048, 0xCD);
  std::vector<uint8_t> packed;
  for (size_t slice = 0; slice < 2; ++slice) {
    for (size_t row = 0; row < 5; ++row) {
      const uint8_t* bytes = input.data() + slice * 512 + row * 64;
      packed.insert(packed.end(), bytes, bytes + 37);
      memcpy(expected.data() + 4 + slice * 1024 + row * 128, bytes, 37);
      expected[slice * 1024 + row * 128] = 0xA7;
    }
  }
  iree_hal_command_buffer_t* command_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_command_buffer_create(
      iree_hal_queue_family(queue), 0, IREE_HAL_COMMAND_CATEGORY_TRANSFER, 1,
      &command_buffer));
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(command_buffer));
  const uint8_t padding = 0xCD;
  IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer_linear(
      command_buffer, iree_hal_make_indirect_buffer_ref(0, 0, 2048), &padding,
      sizeof(padding), 0));
  const iree_hal_transfer_region_t update_region = {
      .row_length = 37,
      .row_count = 5,
      .slice_count = 2,
      .source_strides = {.row_stride = 64, .slice_stride = 512},
      .target_strides = {.row_stride = 80, .slice_stride = 640},
  };
  IREE_ASSERT_OK(iree_hal_command_buffer_update_buffer(
      command_buffer, input.data(), 0,
      iree_hal_make_buffer_ref(source, 0, 2048), &update_region, 0));
  std::fill(input.begin(), input.end(), 0xEE);
  const iree_hal_memory_barrier_t memory = {
      .source_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE,
      .target_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_READ |
                      IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE,
  };
  const iree_hal_barrier_t dependency = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
      .memory_barrier_count = 1,
      .memory_barriers = &memory,
  };
  IREE_ASSERT_OK(iree_hal_command_buffer_barrier(command_buffer, &dependency));
  const iree_hal_transfer_region_t copy_region = {
      .row_length = 37,
      .row_count = 5,
      .slice_count = 2,
      .source_strides = {.row_stride = 80, .slice_stride = 640},
      .target_strides = {.row_stride = 128, .slice_stride = 1024},
  };
  IREE_ASSERT_OK(iree_hal_command_buffer_copy_buffer(
      command_buffer, iree_hal_make_buffer_ref(source, 0, 2048),
      iree_hal_make_indirect_buffer_ref(0, 4, 2044), &copy_region, 0));
  const uint8_t pattern = 0xA7;
  const iree_hal_fill_region_t fill_region = {
      .row_length = 1,
      .row_count = 5,
      .slice_count = 2,
      .target_strides = {.row_stride = 128, .slice_stride = 1024},
  };
  IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer(
      command_buffer, iree_hal_make_indirect_buffer_ref(0, 0, 2048), &pattern,
      sizeof(pattern), &fill_region, 0));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(command_buffer));
  iree_hal_semaphore_t* semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0, 0, &semaphore));
  uint64_t one = 1;
  const iree_hal_buffer_binding_t binding = {target, 0, 2048};
  IREE_ASSERT_OK(iree_hal_queue_execute(queue, {}, {1, &semaphore, &one},
                                        command_buffer, {1, &binding}, 0));
  IREE_ASSERT_OK(iree_hal_semaphore_wait(
      semaphore, one, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
  std::vector<uint8_t> actual(2048);
  IREE_ASSERT_OK(
      iree_hal_buffer_map_read(target, 0, actual.data(), actual.size()));
  EXPECT_EQ(actual, expected);
  iree_hal_semaphore_release(semaphore);
  iree_hal_command_buffer_release(command_buffer);
  iree_hal_buffer_release(target);
  iree_hal_buffer_release(source);
  iree_hal_pool_release(pool);
  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  size_t update_count = 0;
  size_t copy_count = 0;
  for (const auto& record : ParseOperationRecords(storage)) {
    if (record.header.operation_code ==
        IREE_HAL_REPLAY_OPERATION_CODE_COMMAND_BUFFER_UPDATE_BUFFER) {
      iree_hal_replay_command_buffer_update_buffer_payload_t payload;
      ASSERT_EQ(record.payload.data_length, sizeof(payload) + packed.size());
      memcpy(&payload, record.payload.data, sizeof(payload));
      EXPECT_EQ(payload.data_length, packed.size());
      EXPECT_EQ(payload.region.source_strides.row_stride, 37u);
      EXPECT_EQ(payload.region.source_strides.slice_stride, 185u);
      EXPECT_EQ(payload.region.target_strides.row_stride, 80u);
      EXPECT_EQ(payload.region.target_strides.slice_stride, 640u);
      EXPECT_EQ(0, memcmp(record.payload.data + sizeof(payload), packed.data(),
                          packed.size()));
      ++update_count;
    } else if (record.header.operation_code ==
               IREE_HAL_REPLAY_OPERATION_CODE_COMMAND_BUFFER_COPY_BUFFER) {
      iree_hal_replay_command_buffer_copy_buffer_payload_t payload;
      ASSERT_EQ(record.payload.data_length, sizeof(payload));
      memcpy(&payload, record.payload.data, sizeof(payload));
      EXPECT_EQ(0, memcmp(&payload.region, &copy_region, sizeof(copy_region)));
      ++copy_count;
    }
  }
  EXPECT_EQ(update_count, 1u);
  EXPECT_EQ(copy_count, 1u);
  auto* replay_group = CreateTaskDeviceGroup();
  IREE_ASSERT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, nullptr,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
}

TEST(ReplayRecorderTest, RecordsAndExecutesDirectAndIndirectTimestamps) {
  std::vector<uint8_t> storage(65536, 0);
  auto* recorder = CreateHostAllocationRecorder(&storage);
  auto* source_group = CreateTaskDeviceGroup();
  iree_hal_device_group_t* wrapped_group = nullptr;
  IREE_ASSERT_OK(iree_hal_replay_wrap_device_group(
      recorder, source_group, iree_allocator_system(), &wrapped_group));
  auto* device = iree_hal_device_group_device_at(wrapped_group, 0);
  auto* queue = iree_hal_device_queue(device, 0, 0);
  ASSERT_NE(nullptr, queue);
  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(CreateTestPool(wrapped_group, IREE_HAL_BUFFER_USAGE_TRANSFER,
                                0, IREE_SV("replay.timestamps"), &pool));
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(64, 8),
      iree_infinite_timeout(), &buffer));
  iree_hal_command_buffer_t* command_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_command_buffer_create(
      iree_hal_queue_family(queue), 0, IREE_HAL_COMMAND_CATEGORY_TRANSFER, 1,
      &command_buffer));
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(command_buffer));
  IREE_ASSERT_OK(iree_hal_command_buffer_timestamp(
      command_buffer, IREE_HAL_EXECUTION_STAGE_DISPATCH,
      IREE_HAL_EXECUTION_STAGE_TRANSFER, iree_hal_make_buffer_ref(buffer, 8, 8),
      0));
  IREE_ASSERT_OK(iree_hal_command_buffer_timestamp(
      command_buffer, IREE_HAL_EXECUTION_STAGE_TRANSFER,
      IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
      iree_hal_make_indirect_buffer_ref(0, 16, 8), 0));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(command_buffer));
  iree_hal_semaphore_t* semaphore = nullptr;
  IREE_ASSERT_OK(
      iree_hal_semaphore_create(device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
                                IREE_HAL_SEMAPHORE_FLAG_NONE, &semaphore));
  uint64_t one = 1;
  const iree_hal_buffer_binding_t binding = {buffer, 8, 24};
  IREE_ASSERT_OK(iree_hal_queue_execute(queue, {}, {1, &semaphore, &one},
                                        command_buffer, {1, &binding}, 0));
  IREE_ASSERT_OK(iree_hal_semaphore_wait(
      semaphore, one, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
  iree_hal_semaphore_release(semaphore);
  iree_hal_command_buffer_release(command_buffer);
  iree_hal_buffer_release(buffer);
  iree_hal_pool_release(pool);
  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  size_t timestamp_count = 0;
  for (const auto& record : ParseOperationRecords(storage)) {
    if (record.header.operation_code !=
        IREE_HAL_REPLAY_OPERATION_CODE_COMMAND_BUFFER_TIMESTAMP) {
      continue;
    }
    ASSERT_LT(timestamp_count, 2u);
    ASSERT_EQ(record.header.payload_type,
              IREE_HAL_REPLAY_PAYLOAD_TYPE_COMMAND_BUFFER_TIMESTAMP);
    ASSERT_EQ(record.payload.data_length,
              sizeof(iree_hal_replay_command_buffer_timestamp_payload_t));
    iree_hal_replay_command_buffer_timestamp_payload_t payload;
    memcpy(&payload, record.payload.data, sizeof(payload));
    EXPECT_EQ(payload.target_ref.buffer_id != IREE_HAL_REPLAY_OBJECT_ID_NONE,
              timestamp_count == 0);
    EXPECT_EQ(payload.target_ref.buffer_slot, 0u);
    EXPECT_EQ(payload.target_ref.offset, timestamp_count == 0 ? 8u : 16u);
    EXPECT_EQ(payload.target_ref.length, 8u);
    EXPECT_EQ(payload.flags, 0u);
    EXPECT_EQ(payload.source_stage_mask,
              timestamp_count == 0 ? IREE_HAL_EXECUTION_STAGE_DISPATCH
                                   : IREE_HAL_EXECUTION_STAGE_TRANSFER);
    EXPECT_EQ(payload.target_stage_mask,
              timestamp_count == 0 ? IREE_HAL_EXECUTION_STAGE_TRANSFER
                                   : IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE);
    ++timestamp_count;
  }
  EXPECT_EQ(timestamp_count, 2u);
  auto* replay_group = CreateTaskDeviceGroup();
  IREE_ASSERT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, nullptr,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
}

TEST(ReplayRecorderTest, RecordsAndReplaysCommandBufferAtomicOperations) {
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

  const iree_hal_atomic_operation_capabilities_t atomic_operations = {
      .device_scope_32 = IREE_HAL_ATOMIC_OPERATION_FLAG_NONE,
      .device_scope_64 = IREE_HAL_ATOMIC_OPERATION_FLAG_NONE,
      .system_scope_32 = IREE_HAL_ATOMIC_OPERATION_FLAG_STORE |
                         IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_XOR,
      .system_scope_64 = IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT,
  };
  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(CreateTestPool(
      wrapped_group, IREE_HAL_BUFFER_USAGE_STORAGE, 0, atomic_operations,
      IREE_SV("replay.command_buffer_atomics"), &pool));
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(64, 8),
      iree_infinite_timeout(), &buffer));

  iree_hal_command_buffer_t* command_buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_command_buffer_create(
      iree_hal_queue_family(wrapped_queue),
      IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT, IREE_HAL_COMMAND_CATEGORY_ATOMIC,
      /*binding_capacity=*/1, &command_buffer));
  const iree_hal_atomic_wait_params_t wait_params = {
      .value = UINT64_C(0x1020304050607080),
      .mask = UINT64_C(0xFFEEDDCCBBAA9988),
      .flags = IREE_HAL_ATOMIC_FLAG_ACQUIRE | IREE_HAL_ATOMIC_FLAG_RELEASE |
               IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE,
      .width = IREE_HAL_ATOMIC_WIDTH_64,
      .condition = IREE_HAL_ATOMIC_WAIT_CONDITION_NOT_EQUAL,
      .target_error_mode = IREE_HAL_ATOMIC_TARGET_ERROR_MODE_INCOMPATIBLE,
  };
  const iree_hal_atomic_store_params_t store_params = {
      .value = UINT64_C(0xAABBCCDD),
      .flags = IREE_HAL_ATOMIC_FLAG_ACQUIRE | IREE_HAL_ATOMIC_FLAG_RELEASE |
               IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE,
      .width = IREE_HAL_ATOMIC_WIDTH_32,
      .target_error_mode = IREE_HAL_ATOMIC_TARGET_ERROR_MODE_INCOMPATIBLE,
  };
  const iree_hal_atomic_rmw_params_t rmw_params = {
      .operand = UINT64_C(0x11223344),
      .flags = IREE_HAL_ATOMIC_FLAG_ACQUIRE | IREE_HAL_ATOMIC_FLAG_RELEASE |
               IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE,
      .width = IREE_HAL_ATOMIC_WIDTH_32,
      .operation = IREE_HAL_ATOMIC_RMW_OPERATION_XOR,
      .target_error_mode = IREE_HAL_ATOMIC_TARGET_ERROR_MODE_INCOMPATIBLE,
  };

  IREE_ASSERT_OK(iree_hal_command_buffer_begin(command_buffer));
  IREE_ASSERT_OK(iree_hal_command_buffer_atomic_wait(
      command_buffer, IREE_HAL_EXECUTION_STAGE_DISPATCH,
      IREE_HAL_EXECUTION_STAGE_ATOMIC,
      iree_hal_make_buffer_ref(buffer, /*offset=*/8, /*length=*/8),
      wait_params));
  IREE_ASSERT_OK(iree_hal_command_buffer_atomic_store(
      command_buffer, IREE_HAL_EXECUTION_STAGE_TRANSFER,
      IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
      iree_hal_make_indirect_buffer_ref(/*buffer_slot=*/0, /*offset=*/12,
                                        /*length=*/4),
      store_params));
  IREE_ASSERT_OK(iree_hal_command_buffer_atomic_rmw(
      command_buffer, IREE_HAL_EXECUTION_STAGE_HOST,
      IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS,
      iree_hal_make_buffer_ref(buffer, /*offset=*/32, /*length=*/4),
      rmw_params));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(command_buffer));

  iree_hal_command_buffer_release(command_buffer);
  iree_hal_buffer_release(buffer);
  iree_hal_pool_release(pool);
  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  const ReplayRecordSummary summary = ParseReplayRecordSummary(storage);
  EXPECT_EQ(
      summary.last_buffer_memory_type,
      IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_HOST_COHERENT |
          IREE_HAL_MEMORY_TYPE_HOST_CACHED | IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL);

  const auto records = ParseOperationRecords(storage);
  const auto* wait_record = FindOperationRecord(
      records, IREE_HAL_REPLAY_OPERATION_CODE_COMMAND_BUFFER_ATOMIC_WAIT);
  ASSERT_NE(nullptr, wait_record);
  EXPECT_EQ(IREE_HAL_REPLAY_PAYLOAD_TYPE_COMMAND_BUFFER_ATOMIC_WAIT,
            wait_record->header.payload_type);
  EXPECT_EQ(IREE_STATUS_OK, wait_record->header.status_code);
  ASSERT_EQ(sizeof(iree_hal_replay_command_buffer_atomic_wait_payload_t),
            wait_record->payload.data_length);
  iree_hal_replay_command_buffer_atomic_wait_payload_t wait_payload;
  memcpy(&wait_payload, wait_record->payload.data, sizeof(wait_payload));
  EXPECT_NE(IREE_HAL_REPLAY_OBJECT_ID_NONE, wait_payload.target_ref.buffer_id);
  EXPECT_EQ(8u, wait_payload.target_ref.offset);
  EXPECT_EQ(8u, wait_payload.target_ref.length);
  EXPECT_EQ(IREE_HAL_EXECUTION_STAGE_DISPATCH, wait_payload.source_stage_mask);
  EXPECT_EQ(IREE_HAL_EXECUTION_STAGE_ATOMIC, wait_payload.target_stage_mask);
  EXPECT_EQ(wait_params.value, wait_payload.params.value);
  EXPECT_EQ(wait_params.mask, wait_payload.params.mask);
  EXPECT_EQ(wait_params.flags, wait_payload.params.flags);
  EXPECT_EQ(wait_params.width, wait_payload.params.width);
  EXPECT_EQ(wait_params.condition, wait_payload.params.condition);
  EXPECT_EQ(wait_params.target_error_mode,
            wait_payload.params.target_error_mode);
  EXPECT_EQ(0u, wait_payload.params.reserved0);

  const auto* store_record = FindOperationRecord(
      records, IREE_HAL_REPLAY_OPERATION_CODE_COMMAND_BUFFER_ATOMIC_STORE);
  ASSERT_NE(nullptr, store_record);
  EXPECT_EQ(IREE_HAL_REPLAY_PAYLOAD_TYPE_COMMAND_BUFFER_ATOMIC_STORE,
            store_record->header.payload_type);
  EXPECT_EQ(IREE_STATUS_OK, store_record->header.status_code);
  ASSERT_EQ(sizeof(iree_hal_replay_command_buffer_atomic_store_payload_t),
            store_record->payload.data_length);
  iree_hal_replay_command_buffer_atomic_store_payload_t store_payload;
  memcpy(&store_payload, store_record->payload.data, sizeof(store_payload));
  EXPECT_EQ(IREE_HAL_REPLAY_OBJECT_ID_NONE, store_payload.target_ref.buffer_id);
  EXPECT_EQ(0u, store_payload.target_ref.buffer_slot);
  EXPECT_EQ(12u, store_payload.target_ref.offset);
  EXPECT_EQ(4u, store_payload.target_ref.length);
  EXPECT_EQ(IREE_HAL_EXECUTION_STAGE_TRANSFER, store_payload.source_stage_mask);
  EXPECT_EQ(IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
            store_payload.target_stage_mask);
  EXPECT_EQ(store_params.value, store_payload.params.value);
  EXPECT_EQ(store_params.flags, store_payload.params.flags);
  EXPECT_EQ(store_params.width, store_payload.params.width);
  EXPECT_EQ(store_params.target_error_mode,
            store_payload.params.target_error_mode);
  EXPECT_EQ(0, memcmp(store_payload.params.reserved0, store_params.reserved,
                      sizeof(store_params.reserved)));

  const auto* rmw_record = FindOperationRecord(
      records, IREE_HAL_REPLAY_OPERATION_CODE_COMMAND_BUFFER_ATOMIC_RMW);
  ASSERT_NE(nullptr, rmw_record);
  EXPECT_EQ(IREE_HAL_REPLAY_PAYLOAD_TYPE_COMMAND_BUFFER_ATOMIC_RMW,
            rmw_record->header.payload_type);
  EXPECT_EQ(IREE_STATUS_OK, rmw_record->header.status_code);
  ASSERT_EQ(sizeof(iree_hal_replay_command_buffer_atomic_rmw_payload_t),
            rmw_record->payload.data_length);
  iree_hal_replay_command_buffer_atomic_rmw_payload_t rmw_payload;
  memcpy(&rmw_payload, rmw_record->payload.data, sizeof(rmw_payload));
  EXPECT_EQ(wait_payload.target_ref.buffer_id,
            rmw_payload.target_ref.buffer_id);
  EXPECT_EQ(32u, rmw_payload.target_ref.offset);
  EXPECT_EQ(4u, rmw_payload.target_ref.length);
  EXPECT_EQ(IREE_HAL_EXECUTION_STAGE_HOST, rmw_payload.source_stage_mask);
  EXPECT_EQ(IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS,
            rmw_payload.target_stage_mask);
  EXPECT_EQ(rmw_params.operand, rmw_payload.params.operand);
  EXPECT_EQ(rmw_params.flags, rmw_payload.params.flags);
  EXPECT_EQ(rmw_params.width, rmw_payload.params.width);
  EXPECT_EQ(rmw_params.operation, rmw_payload.params.operation);
  EXPECT_EQ(rmw_params.target_error_mode, rmw_payload.params.target_error_mode);
  EXPECT_EQ(0u, rmw_payload.params.reserved0);

  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  IREE_ASSERT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, /*options=*/nullptr,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
}

TEST(ReplayRecorderTest, RecordsAndReplaysVersion2ExactQueueAtomicOperations) {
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

  const iree_hal_atomic_operation_capabilities_t atomic_operations = {
      .device_scope_32 = IREE_HAL_ATOMIC_OPERATION_FLAG_NONE,
      .device_scope_64 = IREE_HAL_ATOMIC_OPERATION_FLAG_NONE,
      .system_scope_32 = IREE_HAL_ATOMIC_OPERATION_FLAG_STORE,
      .system_scope_64 = IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT |
                         IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_ADD,
  };
  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(CreateTestPool(wrapped_group, IREE_HAL_BUFFER_USAGE_STORAGE,
                                IREE_HAL_MAPPING_MODE_SCOPED, atomic_operations,
                                IREE_SV("replay.queue_atomics"), &pool));
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(64, 8),
      iree_infinite_timeout(), &buffer));
  const uint64_t initial_wait_value = UINT64_MAX;
  IREE_ASSERT_OK(iree_hal_buffer_map_write(buffer, /*target_offset=*/8,
                                           &initial_wait_value,
                                           sizeof(initial_wait_value)));

  iree_hal_semaphore_t* wait_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device,
      /*queue_family_affinity=*/iree_hal_make_queue_family_affinity(0),
      /*initial_value=*/7, IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &wait_semaphore));
  iree_hal_semaphore_t* signal_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      wrapped_device,
      /*queue_family_affinity=*/iree_hal_make_queue_family_affinity(0),
      /*initial_value=*/0, IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &signal_semaphore));
  iree_hal_semaphore_t* wait_semaphores[] = {wait_semaphore};
  uint64_t wait_values[] = {7};
  const iree_hal_semaphore_list_t wait_list = {
      IREE_ARRAYSIZE(wait_semaphores),
      wait_semaphores,
      wait_values,
  };
  iree_hal_semaphore_t* signal_semaphores[] = {signal_semaphore};
  uint64_t wait_signal_values[] = {9};
  const iree_hal_semaphore_list_t wait_signal_list = {
      IREE_ARRAYSIZE(signal_semaphores),
      signal_semaphores,
      wait_signal_values,
  };
  uint64_t store_signal_values[] = {10};
  const iree_hal_semaphore_list_t store_signal_list = {
      IREE_ARRAYSIZE(signal_semaphores),
      signal_semaphores,
      store_signal_values,
  };
  uint64_t rmw_signal_values[] = {11};
  const iree_hal_semaphore_list_t rmw_signal_list = {
      IREE_ARRAYSIZE(signal_semaphores),
      signal_semaphores,
      rmw_signal_values,
  };

  const iree_hal_atomic_wait_params_t wait_params = {
      .value = UINT64_C(0x1020304050607080),
      .mask = UINT64_C(0xFFEEDDCCBBAA9988),
      .flags = IREE_HAL_ATOMIC_FLAG_ACQUIRE | IREE_HAL_ATOMIC_FLAG_RELEASE |
               IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE,
      .width = IREE_HAL_ATOMIC_WIDTH_64,
      .condition = IREE_HAL_ATOMIC_WAIT_CONDITION_UNSIGNED_GREATER_EQUAL,
      .target_error_mode = IREE_HAL_ATOMIC_TARGET_ERROR_MODE_DEFAULT,
  };
  const iree_hal_atomic_store_params_t store_params = {
      .value = UINT64_C(0xAABBCCDD),
      .flags = IREE_HAL_ATOMIC_FLAG_ACQUIRE | IREE_HAL_ATOMIC_FLAG_RELEASE |
               IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE,
      .width = IREE_HAL_ATOMIC_WIDTH_32,
      .target_error_mode = IREE_HAL_ATOMIC_TARGET_ERROR_MODE_DEFAULT,
  };
  const iree_hal_atomic_rmw_params_t rmw_params = {
      .operand = UINT64_C(0x1122334455667788),
      .flags = IREE_HAL_ATOMIC_FLAG_ACQUIRE | IREE_HAL_ATOMIC_FLAG_RELEASE |
               IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE,
      .width = IREE_HAL_ATOMIC_WIDTH_64,
      .operation = IREE_HAL_ATOMIC_RMW_OPERATION_ADD,
      .target_error_mode = IREE_HAL_ATOMIC_TARGET_ERROR_MODE_DEFAULT,
  };

  IREE_ASSERT_OK(iree_hal_queue_atomic_wait(queue, wait_list, wait_signal_list,
                                            buffer, /*target_offset=*/8,
                                            wait_params, /*barriers=*/NULL));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      wait_signal_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_queue_atomic_store(
      queue, wait_list, store_signal_list, buffer,
      /*target_offset=*/16, store_params, /*barriers=*/NULL));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      store_signal_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_queue_atomic_rmw(queue, wait_list, rmw_signal_list,
                                           buffer, /*target_offset=*/24,
                                           rmw_params, /*barriers=*/NULL));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      rmw_signal_list, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));

  iree_hal_semaphore_release(signal_semaphore);
  iree_hal_semaphore_release(wait_semaphore);
  iree_hal_buffer_release(buffer);
  iree_hal_pool_release(pool);
  IREE_ASSERT_OK(iree_hal_replay_recorder_close(recorder));
  iree_hal_replay_recorder_release(recorder);
  iree_hal_device_group_release(wrapped_group);
  iree_hal_device_group_release(source_group);

  // The three target-error bytes occupied required-zero reserved storage in
  // 7.2. This capture uses their default value, so changing only the file minor
  // produces the exact legacy wire interpretation that current replay must
  // continue to decode and execute.
  auto* file_header =
      reinterpret_cast<iree_hal_replay_file_header_t*>(storage.data());
  file_header->version_minor = 2;

  const auto records = ParseOperationRecords(storage);
  const auto* wait_record = FindOperationRecord(
      records, IREE_HAL_REPLAY_OPERATION_CODE_QUEUE_ATOMIC_WAIT);
  ASSERT_NE(nullptr, wait_record);
  EXPECT_EQ(IREE_HAL_REPLAY_PAYLOAD_TYPE_QUEUE_ATOMIC_WAIT,
            wait_record->header.payload_type);
  EXPECT_EQ(IREE_HAL_REPLAY_OBJECT_TYPE_QUEUE, wait_record->header.object_type);
  EXPECT_EQ((uint32_t)IREE_STATUS_OK, wait_record->header.status_code);
  iree_hal_replay_queue_atomic_wait_payload_t wait_payload;
  ASSERT_GE(wait_record->payload.data_length, sizeof(wait_payload));
  memcpy(&wait_payload, wait_record->payload.data, sizeof(wait_payload));
  EXPECT_NE(IREE_HAL_REPLAY_OBJECT_ID_NONE, wait_payload.target_ref.buffer_id);
  EXPECT_EQ(wait_payload.target_ref.buffer_id,
            wait_record->header.related_object_id);
  EXPECT_EQ(8u, wait_payload.target_ref.offset);
  EXPECT_EQ(8u, wait_payload.target_ref.length);
  EXPECT_EQ(1u, wait_payload.wait_semaphore_count);
  EXPECT_EQ(1u, wait_payload.signal_semaphore_count);
  EXPECT_EQ(wait_params.value, wait_payload.params.value);
  EXPECT_EQ(wait_params.mask, wait_payload.params.mask);
  EXPECT_EQ(wait_params.flags, wait_payload.params.flags);
  EXPECT_EQ(wait_params.width, wait_payload.params.width);
  EXPECT_EQ(wait_params.condition, wait_payload.params.condition);
  EXPECT_EQ(wait_params.target_error_mode,
            wait_payload.params.target_error_mode);
  EXPECT_EQ(0u, wait_payload.params.reserved0);
  iree_hal_replay_semaphore_timepoint_payload_t wait_timepoint = {};
  iree_hal_replay_semaphore_timepoint_payload_t signal_timepoint = {};
  ReadQueueSemaphoreTail(*wait_record, sizeof(wait_payload), &wait_timepoint,
                         &signal_timepoint);
  EXPECT_NE(IREE_HAL_REPLAY_OBJECT_ID_NONE, wait_timepoint.semaphore_id);
  EXPECT_NE(IREE_HAL_REPLAY_OBJECT_ID_NONE, signal_timepoint.semaphore_id);
  EXPECT_NE(wait_timepoint.semaphore_id, signal_timepoint.semaphore_id);
  EXPECT_EQ(7u, wait_timepoint.value);
  EXPECT_EQ(9u, signal_timepoint.value);

  const auto* store_record = FindOperationRecord(
      records, IREE_HAL_REPLAY_OPERATION_CODE_QUEUE_ATOMIC_STORE);
  ASSERT_NE(nullptr, store_record);
  EXPECT_EQ(IREE_HAL_REPLAY_PAYLOAD_TYPE_QUEUE_ATOMIC_STORE,
            store_record->header.payload_type);
  EXPECT_EQ(IREE_HAL_REPLAY_OBJECT_TYPE_QUEUE,
            store_record->header.object_type);
  EXPECT_EQ((uint32_t)IREE_STATUS_OK, store_record->header.status_code);
  iree_hal_replay_queue_atomic_store_payload_t store_payload;
  ASSERT_GE(store_record->payload.data_length, sizeof(store_payload));
  memcpy(&store_payload, store_record->payload.data, sizeof(store_payload));
  EXPECT_EQ(wait_payload.target_ref.buffer_id,
            store_payload.target_ref.buffer_id);
  EXPECT_EQ(store_payload.target_ref.buffer_id,
            store_record->header.related_object_id);
  EXPECT_EQ(16u, store_payload.target_ref.offset);
  EXPECT_EQ(4u, store_payload.target_ref.length);
  EXPECT_EQ(1u, store_payload.wait_semaphore_count);
  EXPECT_EQ(1u, store_payload.signal_semaphore_count);
  EXPECT_EQ(store_params.value, store_payload.params.value);
  EXPECT_EQ(store_params.flags, store_payload.params.flags);
  EXPECT_EQ(store_params.width, store_payload.params.width);
  EXPECT_EQ(store_params.target_error_mode,
            store_payload.params.target_error_mode);
  EXPECT_EQ(0, memcmp(store_payload.params.reserved0, store_params.reserved,
                      sizeof(store_params.reserved)));
  iree_hal_replay_semaphore_timepoint_payload_t store_wait_timepoint = {};
  iree_hal_replay_semaphore_timepoint_payload_t store_signal_timepoint = {};
  ReadQueueSemaphoreTail(*store_record, sizeof(store_payload),
                         &store_wait_timepoint, &store_signal_timepoint);
  EXPECT_EQ(wait_timepoint.semaphore_id, store_wait_timepoint.semaphore_id);
  EXPECT_EQ(signal_timepoint.semaphore_id, store_signal_timepoint.semaphore_id);
  EXPECT_EQ(7u, store_wait_timepoint.value);
  EXPECT_EQ(10u, store_signal_timepoint.value);

  const auto* rmw_record = FindOperationRecord(
      records, IREE_HAL_REPLAY_OPERATION_CODE_QUEUE_ATOMIC_RMW);
  ASSERT_NE(nullptr, rmw_record);
  EXPECT_EQ(IREE_HAL_REPLAY_PAYLOAD_TYPE_QUEUE_ATOMIC_RMW,
            rmw_record->header.payload_type);
  EXPECT_EQ(IREE_HAL_REPLAY_OBJECT_TYPE_QUEUE, rmw_record->header.object_type);
  EXPECT_EQ((uint32_t)IREE_STATUS_OK, rmw_record->header.status_code);
  iree_hal_replay_queue_atomic_rmw_payload_t rmw_payload;
  ASSERT_GE(rmw_record->payload.data_length, sizeof(rmw_payload));
  memcpy(&rmw_payload, rmw_record->payload.data, sizeof(rmw_payload));
  EXPECT_EQ(wait_payload.target_ref.buffer_id,
            rmw_payload.target_ref.buffer_id);
  EXPECT_EQ(rmw_payload.target_ref.buffer_id,
            rmw_record->header.related_object_id);
  EXPECT_EQ(24u, rmw_payload.target_ref.offset);
  EXPECT_EQ(8u, rmw_payload.target_ref.length);
  EXPECT_EQ(1u, rmw_payload.wait_semaphore_count);
  EXPECT_EQ(1u, rmw_payload.signal_semaphore_count);
  EXPECT_EQ(rmw_params.operand, rmw_payload.params.operand);
  EXPECT_EQ(rmw_params.flags, rmw_payload.params.flags);
  EXPECT_EQ(rmw_params.width, rmw_payload.params.width);
  EXPECT_EQ(rmw_params.operation, rmw_payload.params.operation);
  EXPECT_EQ(rmw_params.target_error_mode, rmw_payload.params.target_error_mode);
  EXPECT_EQ(0u, rmw_payload.params.reserved0);
  iree_hal_replay_semaphore_timepoint_payload_t rmw_wait_timepoint = {};
  iree_hal_replay_semaphore_timepoint_payload_t rmw_signal_timepoint = {};
  ReadQueueSemaphoreTail(*rmw_record, sizeof(rmw_payload), &rmw_wait_timepoint,
                         &rmw_signal_timepoint);
  EXPECT_EQ(wait_timepoint.semaphore_id, rmw_wait_timepoint.semaphore_id);
  EXPECT_EQ(signal_timepoint.semaphore_id, rmw_signal_timepoint.semaphore_id);
  EXPECT_EQ(7u, rmw_wait_timepoint.value);
  EXPECT_EQ(11u, rmw_signal_timepoint.value);

  iree_hal_device_group_t* replay_group = CreateTaskDeviceGroup();
  IREE_ASSERT_OK(iree_hal_replay_execute_file(GetCapturedFileContents(storage),
                                              replay_group, /*options=*/nullptr,
                                              iree_allocator_system()));
  iree_hal_device_group_release(replay_group);
}

}  // namespace
