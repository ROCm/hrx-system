// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>

#include "iree/hal/cts/util/profile_test_util.h"
#include "iree/hal/cts/util/test_base.h"
#include "iree/hal/slab_pool.h"

namespace iree::hal::cts {
namespace {

enum class DispatchMode { kQueue, kInlineQueue, kDirect, kIndirect };

class TaskBufferAccessTest : public CtsTestBase<> {
 protected:
  void SetUp() override {
    CtsTestBase::SetUp();
    if (HasFatalFailure() || IsSkipped()) {
      return;
    }
    LoadExecutableOrSkipUnsupported("elementwise_mul.bin", &executable_);
  }

  void TearDown() override {
    iree_hal_executable_release(executable_);
    CtsTestBase::TearDown();
  }

  // Real ELF executable loaded by the device's native executable loader.
  iree_hal_executable_t* executable_ = nullptr;
};

static iree_status_t CreateHostImportPool(
    iree_hal_device_group_t* device_group,
    const iree_hal_queue_family_t* family, iree_hal_buffer_usage_t usage,
    iree_hal_atomic_operation_capabilities_t atomic_operations,
    iree_hal_pool_t** out_pool) {
  const iree_hal_pool_family_access_t family_access = {
      .family = family,
      .usage = usage,
      .interfaces = 0,
      .requirements = 0,
      .atomics = {.queue = atomic_operations},
  };
  const iree_hal_pool_scope_t scope = {
      .family_count = 1,
      .families = &family_access,
  };
  const iree_hal_pool_import_class_t import_class = {
      .storage_class = iree_hal_make_external_storage_class(
          IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER),
  };
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  options.owned.mode = IREE_HAL_SLAB_POOL_IMPORT_ONLY;
  options.imports.class_count = 1;
  options.imports.classes = &import_class;
  options.trace_name = IREE_SV("task.buffer_access.import");
  return iree_hal_slab_pool_create(device_group, scope, &options,
                                   iree_allocator_system(), out_pool);
}

TEST_P(TaskBufferAccessTest, DirectionalStorageBindings) {
  iree_hal_queue_t* queue =
      QueueForCommandCategories(IREE_HAL_COMMAND_CATEGORY_DISPATCH);
  ASSERT_NE(queue, nullptr);
  std::array<float, 4> values[3] = {
      {1.0f, 2.0f, 3.0f, 4.0f},
      {100.0f, 200.0f, 300.0f, 400.0f},
      {},
  };
  const iree_hal_atomic_operation_capabilities_t no_atomics = {};
  const iree_hal_atomic_operation_capabilities_t write_atomics = {
      .system_scope_32 = IREE_HAL_ATOMIC_OPERATION_FLAG_STORE,
  };
  Ref<iree_hal_pool_t> read_pool;
  IREE_ASSERT_OK(CreateHostImportPool(
      device_group_, iree_hal_queue_family(queue),
      IREE_HAL_BUFFER_USAGE_STORAGE_READ, no_atomics, read_pool.out()));
  Ref<iree_hal_pool_t> write_pool;
  IREE_ASSERT_OK(CreateHostImportPool(
      device_group_, iree_hal_queue_family(queue),
      IREE_HAL_BUFFER_USAGE_STORAGE_WRITE, write_atomics, write_pool.out()));
  const iree_hal_buffer_usage_t usages[] = {
      IREE_HAL_BUFFER_USAGE_STORAGE_READ,
      IREE_HAL_BUFFER_USAGE_STORAGE_READ,
      IREE_HAL_BUFFER_USAGE_STORAGE_WRITE,
  };
  const iree_hal_memory_access_t accesses[] = {
      IREE_HAL_MEMORY_ACCESS_READ,
      IREE_HAL_MEMORY_ACCESS_READ,
      IREE_HAL_MEMORY_ACCESS_WRITE,
  };
  Ref<iree_hal_buffer_t> buffers[3];
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(buffers); ++i) {
    iree_hal_external_storage_t external = {};
    external.storage_class.type = IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER;
    external.byte_length = sizeof(values[i]);
    external.payload.host_pointer = values[i].data();
    external.host_properties = (IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED |
                                IREE_HAL_HOST_MEMORY_PROPERTY_WRITE_BACK);
    IREE_ASSERT_OK(iree_hal_pool_import_buffer(
        i == 2 ? write_pool.get() : read_pool.get(), &external,
        iree_hal_make_buffer_range(0, IREE_HAL_WHOLE_BUFFER),
        buffers[i].out()));
    EXPECT_EQ(iree_hal_buffer_allowed_usage(buffers[i]), usages[i]);
    iree_hal_buffer_mapping_t mapping = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_PERMISSION_DENIED,
        iree_hal_buffer_map_range(buffers[i], IREE_HAL_MAPPING_MODE_SCOPED,
                                  accesses[i], IREE_HAL_BUFFER_MAP_FLAG_NONE, 0,
                                  sizeof(values[i]), &mapping));
  }

  for (DispatchMode mode : {DispatchMode::kQueue, DispatchMode::kInlineQueue,
                            DispatchMode::kDirect, DispatchMode::kIndirect}) {
    SCOPED_TRACE(static_cast<int>(mode));
    values[2].fill(-1.0f);
    const bool indirect = mode == DispatchMode::kIndirect;
    iree_hal_buffer_ref_t refs[3] = {};
    for (uint32_t i = 0; i < IREE_ARRAYSIZE(refs); ++i) {
      refs[i] =
          indirect ? iree_hal_make_indirect_buffer_ref(i, 0, sizeof(values[i]))
                   : iree_hal_make_buffer_ref(buffers[i], 0, sizeof(values[i]));
    }
    const iree_hal_buffer_ref_list_t bindings = {IREE_ARRAYSIZE(refs), refs};
    SemaphoreList signal(device_, {0}, {1});
    if (mode == DispatchMode::kQueue || mode == DispatchMode::kInlineQueue) {
      IREE_ASSERT_OK(iree_hal_queue_dispatch(
          queue, iree_hal_semaphore_list_empty(), signal, executable_,
          iree_hal_executable_function_from_index(0),
          iree_hal_make_static_dispatch_config(1, 1, 1),
          iree_const_byte_span_empty(), bindings, /*barriers=*/NULL,
          mode == DispatchMode::kInlineQueue
              ? IREE_HAL_DISPATCH_FLAG_ALLOW_INLINE_EXECUTION
              : IREE_HAL_DISPATCH_FLAG_NONE));
    } else {
      Ref<iree_hal_command_buffer_t> command_buffer;
      IREE_ASSERT_OK(iree_hal_command_buffer_create(
          iree_hal_queue_family(queue), IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT,
          IREE_HAL_COMMAND_CATEGORY_DISPATCH | IREE_HAL_COMMAND_CATEGORY_ATOMIC,
          indirect ? 3 : 0, command_buffer.out()));
      IREE_ASSERT_OK(iree_hal_command_buffer_begin(command_buffer));
      const iree_hal_buffer_ref_t atomic_ref =
          indirect ? iree_hal_make_indirect_buffer_ref(2, 0, sizeof(uint32_t))
                   : iree_hal_make_buffer_ref(buffers[2], 0, sizeof(uint32_t));
      iree_hal_atomic_store_params_t store = {
          .flags = IREE_HAL_ATOMIC_FLAG_RELEASE,
          .width = IREE_HAL_ATOMIC_WIDTH_32,
      };
      IREE_ASSERT_OK(iree_hal_command_buffer_atomic_store(
          command_buffer, IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
          IREE_HAL_EXECUTION_STAGE_DISPATCH, atomic_ref, store));
      IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
          command_buffer, executable_,
          iree_hal_executable_function_from_index(0),
          iree_hal_make_static_dispatch_config(1, 1, 1),
          iree_const_byte_span_empty(), bindings, IREE_HAL_DISPATCH_FLAG_NONE));
      IREE_ASSERT_OK(iree_hal_command_buffer_end(command_buffer));
      iree_hal_buffer_binding_t entries[] = {
          {buffers[0], 0, sizeof(values[0])},
          {buffers[1], 0, sizeof(values[1])},
          {buffers[2], 0, sizeof(values[2])},
      };
      const iree_hal_buffer_binding_table_t table = {
          indirect ? IREE_ARRAYSIZE(entries) : 0,
          indirect ? entries : nullptr,
      };
#if IREE_HAL_COMMAND_BUFFER_VALIDATION_ENABLE
      if (indirect) {
        // The opaque dispatch must preserve the atomic store's exact WRITE
        // requirement on the same slot. Rejection occurs before submission.
        iree_hal_external_storage_t external = {};
        external.storage_class.type =
            IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER;
        external.byte_length = sizeof(values[2]);
        external.payload.host_pointer = values[2].data();
        external.host_properties = (IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED |
                                    IREE_HAL_HOST_MEMORY_PROPERTY_WRITE_BACK);
        Ref<iree_hal_buffer_t> storage_read_only;
        IREE_ASSERT_OK(iree_hal_pool_import_buffer(
            read_pool.get(), &external,
            iree_hal_make_buffer_range(0, IREE_HAL_WHOLE_BUFFER),
            storage_read_only.out()));
        entries[2].buffer = storage_read_only;
        IREE_EXPECT_STATUS_IS(
            IREE_STATUS_PERMISSION_DENIED,
            iree_hal_command_buffer_validate_submission(command_buffer, table));
        entries[2].buffer = buffers[2];
      }
#endif  // IREE_HAL_COMMAND_BUFFER_VALIDATION_ENABLE
      IREE_ASSERT_OK(iree_hal_queue_execute(
          queue, iree_hal_semaphore_list_empty(), signal, command_buffer, table,
          IREE_HAL_QUEUE_EXECUTE_FLAG_NONE));
    }
    IREE_ASSERT_OK(iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(),
                                                IREE_ASYNC_WAIT_FLAG_NONE));
    EXPECT_THAT(values[2],
                ::testing::ElementsAre(100.0f, 400.0f, 900.0f, 1600.0f));
  }
}

TEST_P(TaskBufferAccessTest, CommandProfileIncludesGridBinding) {
  const iree_hal_dispatch_indirect_parameters_t counts = {{1, 1, 1}};
  const float values[16] = {1, 2, 3, 4, 5, 6, 7, 8};
  Ref<iree_hal_buffer_t> grid;
  Ref<iree_hal_buffer_t> data;
  IREE_ASSERT_OK(
      CreateDeviceBufferWithData(&counts, sizeof(counts), grid.out()));
  IREE_ASSERT_OK(
      CreateDeviceBufferWithData(values, sizeof(values), data.out()));

  Ref<iree_hal_command_buffer_t> commands;
  IREE_ASSERT_OK(
      CreateCommandBuffer(IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_PROFILE_METADATA,
                          IREE_HAL_COMMAND_CATEGORY_DISPATCH,
                          /*binding_capacity=*/2, commands.out()));
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(commands));
  // The grid is the only table reference in the first launch and the only
  // fixed reference in the second. The two products occupy disjoint rows.
  for (bool bind_grid : {true, false}) {
    auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
    config.workgroup_count_ref =
        bind_grid ? iree_hal_make_indirect_buffer_ref(0, 0, sizeof(counts))
                  : iree_hal_make_buffer_ref(grid, 0, sizeof(counts));
    auto row = [&](uint32_t index) {
      constexpr iree_device_size_t kRowBytes = 4 * sizeof(float);
      return bind_grid
                 ? iree_hal_make_buffer_ref(data, index * kRowBytes, kRowBytes)
                 : iree_hal_make_indirect_buffer_ref(1, index * kRowBytes,
                                                     kRowBytes);
    };
    const iree_hal_buffer_ref_t refs[] = {row(0), row(1),
                                          row(bind_grid ? 2 : 3)};
    IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
        commands, executable_, iree_hal_executable_function_from_index(0),
        config, iree_const_byte_span_empty(), {IREE_ARRAYSIZE(refs), refs},
        IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS));
  }
  IREE_ASSERT_OK(iree_hal_command_buffer_end(commands));

  TestProfileSink sink = {};
  TestProfileSinkInitialize(&sink);
  DeviceProfilingScope profiling(device_);
  IREE_ASSERT_OK(
      profiling.Begin(IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA,
                      TestProfileSinkAsBase(&sink)));
  iree_hal_buffer_binding_t entries[] = {{grid, 0, sizeof(counts)},
                                         {data, 0, sizeof(values)}};
  IREE_ASSERT_OK(SubmitCommandBufferAndWait(commands, {2, entries}));
  IREE_ASSERT_OK(profiling.End());
  EXPECT_THAT(ReadBufferData<float>(data),
              ::testing::ElementsAre(1, 2, 3, 4, 5, 6, 7, 8, 5, 12, 21, 32, 5,
                                     12, 21, 32));
  ASSERT_EQ(2u, sink.command_operations.size());
  for (const auto& operation : sink.command_operations) {
    EXPECT_EQ(IREE_HAL_PROFILE_COMMAND_OPERATION_FLAG_INDIRECT_PARAMETERS |
                  IREE_HAL_PROFILE_COMMAND_OPERATION_FLAG_STATIC_BINDINGS |
                  IREE_HAL_PROFILE_COMMAND_OPERATION_FLAG_DYNAMIC_BINDINGS,
              operation.flags);
    EXPECT_EQ(3u, operation.binding_count);
    EXPECT_THAT(operation.workgroup_count, ::testing::ElementsAre(0, 0, 0));
  }
}

TEST_P(TaskBufferAccessTest, TimestampedDispatch) {
  auto* queue = QueueForCommandCategories(IREE_HAL_COMMAND_CATEGORY_DISPATCH |
                                          IREE_HAL_COMMAND_CATEGORY_TRANSFER);
  ASSERT_NE(queue, nullptr);
  const std::array<float, 4> inputs[] = {{1.0f, 2.0f, 3.0f, 4.0f},
                                         {100.0f, 200.0f, 300.0f, 400.0f}};
  Ref<iree_hal_buffer_t> buffers[4];
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(inputs); ++i) {
    IREE_ASSERT_OK(CreateDeviceBufferWithData(
        inputs[i].data(), sizeof(inputs[i]), buffers[i].out()));
  }
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(sizeof(inputs[0]), buffers[2].out()));
  IREE_ASSERT_OK(
      CreateFilledDeviceBuffer<uint32_t>(32, UINT32_MAX, buffers[3].out()));
  for (bool indirect : {false, true}) {
    SCOPED_TRACE(indirect);
    Ref<iree_hal_command_buffer_t> command_buffer;
    IREE_ASSERT_OK(iree_hal_command_buffer_create(
        iree_hal_queue_family(queue), 0,
        IREE_HAL_COMMAND_CATEGORY_DISPATCH | IREE_HAL_COMMAND_CATEGORY_TRANSFER,
        indirect ? 4 : 0, command_buffer.out()));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(command_buffer));
    iree_hal_buffer_ref_t refs[4];
    iree_hal_buffer_binding_t entries[4];
    for (uint32_t i = 0; i < IREE_ARRAYSIZE(refs); ++i) {
      const auto length = iree_hal_buffer_byte_length(buffers[i]);
      refs[i] = indirect ? iree_hal_make_indirect_buffer_ref(i, 0, length)
                         : iree_hal_make_buffer_ref(buffers[i], 0, length);
      entries[i] = {buffers[i], 0, length};
    }
    auto timestamp = refs[3];
    timestamp.offset = 8;
    timestamp.length = 8;
    IREE_ASSERT_OK(iree_hal_command_buffer_timestamp(
        command_buffer, 0, IREE_HAL_EXECUTION_STAGE_DISPATCH, timestamp, 0));
    IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
        command_buffer, executable_, iree_hal_executable_function_from_index(0),
        iree_hal_make_static_dispatch_config(1, 1, 1),
        iree_const_byte_span_empty(), {3, refs}, IREE_HAL_DISPATCH_FLAG_NONE));
    timestamp.offset = 16;
    IREE_ASSERT_OK(iree_hal_command_buffer_timestamp(
        command_buffer, IREE_HAL_EXECUTION_STAGE_DISPATCH,
        IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE, timestamp, 0));
    const iree_hal_barrier_t publish = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH |
                             IREE_HAL_EXECUTION_STAGE_TRANSFER,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
        .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
    };
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(command_buffer, &publish));
    IREE_ASSERT_OK(iree_hal_command_buffer_end(command_buffer));
    IREE_ASSERT_OK(SubmitCommandBufferAndWait(
        command_buffer, {indirect ? 4u : 0u, indirect ? entries : nullptr}));
    EXPECT_THAT(ReadBufferData<float>(buffers[2]),
                ::testing::ElementsAre(100.0f, 400.0f, 900.0f, 1600.0f));
    const auto ticks = ReadBufferData<uint64_t>(buffers[3]);
    ASSERT_EQ(ticks.size(), 4u);
    EXPECT_EQ(ticks[0], UINT64_MAX);
    EXPECT_EQ(ticks[3], UINT64_MAX);
    EXPECT_NE(ticks[1], UINT64_MAX);
    EXPECT_NE(ticks[2], UINT64_MAX);
    EXPECT_LE(ticks[1], ticks[2]);
  }
}

// Releases a deliberately parked allocation even when a recording assertion
// fails, so fixture teardown can drain the queue's retained operations.
class AllocationGate {
 public:
  explicit AllocationGate(iree_hal_semaphore_t* semaphore)
      : semaphore_(semaphore) {}
  ~AllocationGate() {
    if (semaphore_) {
      IREE_EXPECT_OK(Signal());
    }
  }
  iree_status_t Signal() {
    auto* semaphore = semaphore_;
    semaphore_ = nullptr;
    return iree_hal_semaphore_signal(semaphore, 1, nullptr);
  }

 private:
  // Borrowed semaphore owned by the test until this guard is destroyed.
  iree_hal_semaphore_t* semaphore_;
};

TEST_P(TaskBufferAccessTest, ExecutionOnlyNestedViews) {
  iree_hal_queue_t* queue = QueueForCommandCategories(
      IREE_HAL_COMMAND_CATEGORY_DISPATCH | IREE_HAL_COMMAND_CATEGORY_TRANSFER);
  ASSERT_NE(queue, nullptr);
  const iree_hal_buffer_usage_t usage =
      IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_TRANSFER;
  const iree_hal_pool_family_access_t family_access = {
      .family = iree_hal_queue_family(queue),
      .usage = usage,
      .interfaces = 0,
      .requirements = 0,
      .atomics =
          {
              .queue =
                  {
                      .system_scope_32 = IREE_HAL_ATOMIC_OPERATION_FLAG_STORE,
                  },
          },
  };
  const iree_hal_pool_scope_t scope = {
      .family_count = 1,
      .families = &family_access,
  };
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  Ref<iree_hal_pool_t> pool;
  IREE_ASSERT_OK(iree_hal_slab_pool_create(
      device_group_, scope, &options, iree_allocator_system(), pool.out()));

  for (bool transient : {false, true}) {
    SCOPED_TRACE(transient ? "queue allocation" : "immediate allocation");
    for (DispatchMode mode : {DispatchMode::kQueue, DispatchMode::kInlineQueue,
                              DispatchMode::kDirect, DispatchMode::kIndirect}) {
      SCOPED_TRACE(static_cast<int>(mode));
      const std::array<float, 8> inputs[3] = {
          {11, 22, 1, 2, 3, 4, 77, 88},
          {11, 22, 100, 200, 300, 400, 77, 88},
          {11, 22, -1, -1, -1, -1, 77, 88},
      };
      Ref<iree_hal_buffer_t> roots[3];
      Ref<iree_hal_buffer_t> views[3];
      SemaphoreList gate(device_, {0}, {1});
      SemaphoreList allocated(device_, {0}, {1});
      SemaphoreList uploaded(device_, {0, 0, 0}, {1, 1, 1});
      SemaphoreList executed(device_, {0}, {1});
      SemaphoreList downloaded(device_, {0}, {1});
      AllocationGate release_gate(gate.semaphores[0]);
      const iree_hal_pool_reservation_request_t requests[] = {
          iree_hal_make_pool_reservation_request(sizeof(inputs[0]), 1),
          iree_hal_make_pool_reservation_request(sizeof(inputs[1]), 1),
          iree_hal_make_pool_reservation_request(sizeof(inputs[2]), 1),
      };
      if (transient) {
        iree_hal_buffer_t* buffers[3] = {};
        IREE_ASSERT_OK(iree_hal_queue_alloca(queue, gate, allocated, pool,
                                             IREE_ARRAYSIZE(requests), requests,
                                             buffers));
        for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(roots); ++i) {
          roots[i].reset(buffers[i]);
        }
      } else {
        for (auto& root : roots) {
          IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
              pool, requests[0], iree_infinite_timeout(), root.out()));
        }
      }
      for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(views); ++i) {
        Ref<iree_hal_buffer_t> outer;
        IREE_ASSERT_OK(
            iree_hal_buffer_subspan(roots[i], sizeof(float), 6 * sizeof(float),
                                    iree_allocator_system(), outer.out()));
        IREE_ASSERT_OK(
            iree_hal_buffer_subspan(outer, sizeof(float), 4 * sizeof(float),
                                    iree_allocator_system(), views[i].out()));
        EXPECT_EQ(iree_hal_buffer_allowed_usage(views[i]), usage);
        iree_hal_buffer_mapping_t mapping = {};
        IREE_EXPECT_STATUS_IS(
            IREE_STATUS_PERMISSION_DENIED,
            iree_hal_buffer_map_range(views[i], IREE_HAL_MAPPING_MODE_SCOPED,
                                      IREE_HAL_MEMORY_ACCESS_READ,
                                      IREE_HAL_BUFFER_MAP_FLAG_NONE, 0,
                                      IREE_HAL_WHOLE_BUFFER, &mapping));
        const iree_hal_semaphore_list_t upload_done = {
            1, &uploaded.semaphores[i], &uploaded.payload_values[i]};
        IREE_ASSERT_OK(iree_hal_queue_upload_linear(
            queue, transient ? allocated : gate, upload_done, inputs[i].data(),
            roots[i], 0, sizeof(inputs[i]), /*barriers=*/NULL));
      }

      const bool indirect = mode == DispatchMode::kIndirect;
      iree_hal_buffer_ref_t refs[3] = {};
      iree_hal_buffer_binding_t entries[3] = {};
      for (uint32_t i = 0; i < IREE_ARRAYSIZE(refs); ++i) {
        refs[i] =
            indirect
                ? iree_hal_make_indirect_buffer_ref(i, 0, 4 * sizeof(float))
                : iree_hal_make_buffer_ref(views[i], 0, 4 * sizeof(float));
        entries[i] = {views[i], 0, 4 * sizeof(float)};
      }
      const iree_hal_buffer_ref_list_t bindings = {IREE_ARRAYSIZE(refs), refs};
      if (mode == DispatchMode::kQueue || mode == DispatchMode::kInlineQueue) {
        IREE_ASSERT_OK(iree_hal_queue_dispatch(
            queue, uploaded, executed, executable_,
            iree_hal_executable_function_from_index(0),
            iree_hal_make_static_dispatch_config(1, 1, 1),
            iree_const_byte_span_empty(), bindings, /*barriers=*/NULL,
            mode == DispatchMode::kInlineQueue
                ? IREE_HAL_DISPATCH_FLAG_ALLOW_INLINE_EXECUTION
                : IREE_HAL_DISPATCH_FLAG_NONE));
      } else {
        // Record before the allocation gate opens. Both direct transient views
        // and explicit binding-table slots resolve only after allocation waits.
        Ref<iree_hal_command_buffer_t> command_buffer;
        IREE_ASSERT_OK(iree_hal_command_buffer_create(
            iree_hal_queue_family(queue), IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT,
            IREE_HAL_COMMAND_CATEGORY_DISPATCH, indirect ? 3 : 0,
            command_buffer.out()));
        IREE_ASSERT_OK(iree_hal_command_buffer_begin(command_buffer));
        IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
            command_buffer, executable_,
            iree_hal_executable_function_from_index(0),
            iree_hal_make_static_dispatch_config(1, 1, 1),
            iree_const_byte_span_empty(), bindings,
            IREE_HAL_DISPATCH_FLAG_NONE));
        IREE_ASSERT_OK(iree_hal_command_buffer_end(command_buffer));
        const iree_hal_buffer_binding_table_t table = {
            indirect ? IREE_ARRAYSIZE(entries) : 0,
            indirect ? entries : nullptr,
        };
        IREE_ASSERT_OK(
            iree_hal_queue_execute(queue, uploaded, executed, command_buffer,
                                   table, IREE_HAL_QUEUE_EXECUTE_FLAG_NONE));
      }
      IREE_ASSERT_OK(release_gate.Signal());
      std::array<float, 8> result = {};
      IREE_ASSERT_OK(iree_hal_queue_download_linear(
          queue, executed, downloaded, roots[2], 0, result.data(),
          sizeof(result), /*barriers=*/NULL));
      IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
          downloaded, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
      EXPECT_THAT(result,
                  ::testing::ElementsAre(11, 22, 100, 400, 900, 1600, 77, 88));
      if (transient) {
        iree_hal_buffer_t* buffers[] = {roots[0], roots[1], roots[2]};
        SemaphoreList deallocated(device_, {0}, {1});
        IREE_ASSERT_OK(iree_hal_queue_dealloca(
            queue, downloaded, deallocated, IREE_ARRAYSIZE(buffers), buffers));
        IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
            deallocated, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
      }
    }
  }
}

CTS_REGISTER_EXECUTABLE_TEST_SUITE(TaskBufferAccessTest);

}  // namespace
}  // namespace iree::hal::cts
