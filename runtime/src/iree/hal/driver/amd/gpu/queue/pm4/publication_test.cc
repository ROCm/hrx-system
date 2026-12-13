// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/pm4/publication.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <utility>
#include <vector>

#include "iree/hal/driver/amd/gpu/queue/pm4/state.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

// Model the USER ring, mapped allocations and GPU completion. Submission
// capture, packet emission, host copies and credit return are production HAL.
class PublicationTest
    : public ::testing::TestWithParam<iree_hal_amd_gpu_gfxip_version_t> {
 protected:
  static constexpr uint32_t kAcquire = 0x58, kBind = 0x76, kDispatch = 0x15,
                            kJoin = 0x46, kRelease = 0x49;
  using Operations = std::vector<std::pair<uint32_t, uint64_t>>;

  void SetUp() override {
    iree_slim_mutex_initialize(&completion_.drain_mutex);
    iree_hal_amd_gpu_capture_pool_initialize(2048, iree_allocator_system(),
                                             &queue_.captures);
    queue_.context = &context_;
    queue_.options.programs = &programs_;
    queue_.options.signals = &signals_;
    queue_.options.retirement_capacity = issued_.size();
    queue_.issued = issued_.data();
    iree_hal_amd_gpu_pm4_retirement_ring_initialize(
        records_.data(), 0x10000, records_.size(), &queue_.retirement);
    queue_.producer.frontier.published = &frontier_;
    queue_.producer.frontier.pending = &frontier_;
    queue_.producer.frontier.count = 1;
    queue_.producer.write_index = &write_index_;
    queue_.producer.doorbell = &doorbell_;
    iree_hal_amd_gpu_pm4_ring_initialize(words_.data(), words_.size(),
                                         AMDF_CACHE_TRANSITION_EXECUTOR_NONE,
                                         &queue_.producer.ring);
    arguments_.address = 0x20000;
    arguments_.capacity = bytes_.size();
    bytes_.fill(0xCD);
    arguments_.memory.contents =
        iree_make_byte_span(bytes_.data(), bytes_.size());
    queue_.producer.arguments = &arguments_;
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_barrier_profile_initialize(
        GetParam(), &queue_.options.barriers));
    iree_const_byte_span_t code = iree_const_byte_span_empty();
    iree_hal_amd_gpu_image_kernel_t kernel = {};
    IREE_ASSERT_OK(
        iree_hal_amd_gpu_blit_program_query(GetParam(), &code, &kernel));
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_launch_initialize(
        GetParam(), AMDF_GPU_PM4_FORMAT_FEATURE_ACQUIRE_MEM_GCR, &kernel,
        0x30000, &programs_.blit));
    family_.spec = &spec_;
    family_.memory.domain = this;
    queue_.base.queue_family = &family_;
  }

  void TearDown() override {
    iree_hal_buffer_release(buffer_);
    iree_hal_memory_contract_release(contract_);
    iree_hal_amd_gpu_capture_pool_deinitialize(&queue_.captures);
    iree_slim_mutex_deinitialize(&completion_.drain_mutex);
  }

  void PrepareBuffer(size_t length, iree_hal_buffer_usage_t usage) {
    const uint16_t type = IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS;
    const iree_hal_buffer_binding_layout_t layout = {
        sizeof(iree_hal_buffer_native_binding_t), 1, 0, &type};
    IREE_ASSERT_OK(iree_hal_memory_contract_create(
        this, 2, &layout, iree_allocator_system(), &contract_));
    for (uint32_t i = 0; i < 2; ++i) {
      contract_->scopes[i].interfaces = 1u << type;
      contract_->scopes[i].bindings[type] = 0;
      contract_->scopes[i].usage = usage;
    }
    buffer_bytes_.resize(length);
    IREE_ASSERT_OK(iree_hal_heap_buffer_wrap(
        {}, IREE_HAL_MEMORY_TYPE_HOST_LOCAL, IREE_HAL_MEMORY_ACCESS_ALL, usage,
        length, iree_make_byte_span(buffer_bytes_.data(), length), {},
        iree_allocator_system(), &buffer_));
    buffer_->memory = {.contract = contract_, .bindings = &binding_};
  }

  // Read the actual binding and ordered cache actions up to the doorbell.
  // USER_DATA_0:1 contains the input pointer for each test launch.
  void ExpectOperations(const Operations& expected) {
    ASSERT_EQ(doorbell_,
              iree_atomic_load(&write_index_, iree_memory_order_acquire));
    ASSERT_LE(doorbell_, words_.size());
    Operations emitted;
    while (inspected_ < doorbell_) {
      const uint32_t* packet = words_.data() + inspected_;
      const uint32_t length = 2 + ((packet[0] >> 16) & 0x3FFF);
      ASSERT_LE(length, doorbell_ - inspected_);
      const uint32_t opcode = (packet[0] >> 8) & 255;
      if (opcode == kBind && packet[1] == 0x240) {
        ASSERT_GE(length, 4u);
        emitted.emplace_back(opcode, packet[2] | (uint64_t(packet[3]) << 32));
      } else if (opcode == kAcquire) {
        ASSERT_EQ(length, 8u);
        emitted.emplace_back(opcode, packet[7]);
      } else if (opcode == kRelease) {
        ASSERT_EQ(length, 8u);
        // The second RELEASE_MEM interrupts the host after the real marker.
        if (((packet[2] >> 24) & 7) == 3) {
          emitted.emplace_back(opcode, packet[1] >> 12);
        }
      } else if (opcode == kJoin || opcode == kDispatch) {
        emitted.emplace_back(opcode, 0);
      }
      inspected_ += length;
    }
    EXPECT_EQ(emitted, expected);
  }

  void Retire(uint32_t position) {
    const uint32_t slot = position % issued_.size();
    records_[slot].action = reinterpret_cast<uintptr_t>(&issued_[slot].action);
    iree_atomic_store(&records_[slot].generation, position / issued_.size() + 1,
                      iree_memory_order_release);
    auto source = iree_hal_amd_gpu_pm4_queue_completion_source(&queue_.base);
    iree_hal_amd_gpu_completion_copy_t copy;
    do {
      copy = {};
      iree_slim_mutex_lock(&completion_.drain_mutex);
      iree_hal_amd_gpu_completion_scope_t scope = {
          .completion = &completion_,
          .source = &source,
          .fn = source.fn,
      };
      iree_hal_amd_gpu_completion_wait_t wait = {};
      source.fn(source.user_data, AMDF_STATUS_OK, &scope, &wait, &copy);
      EXPECT_FALSE(iree_hal_amd_gpu_completion_scope_finish(&scope));
      iree_slim_mutex_unlock(&completion_.drain_mutex);
      if (copy.fn) {
        copy.fn(copy.user_data);
      }
    } while (copy.fn);
    EXPECT_EQ(
        iree_atomic_load(&queue_.completed.count, iree_memory_order_acquire),
        position + 1);
  }

  void Dispatch(uint32_t position,
                iree_hal_amd_gpu_pm4_dispatch_request_t request,
                iree_hal_amd_gpu_pm4_publication_result_t expected =
                    IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED) {
    auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
    config.workgroup_count_ref = request.parameters;
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_dispatch_prepare(
        request.function, 65536, 0, config, request.constants,
        request.bindings.count, request.flags, &request.launch));
    const iree_hal_amd_gpu_pm4_dispatch_publication_t publication = {
        .dispatch = &request,
    };
    iree_hal_amd_gpu_pm4_submission_t* submission = nullptr;
    iree_status_t status = iree_ok_status();
    ASSERT_EQ(
        iree_hal_amd_gpu_pm4_publish_dispatch(
            &queue_, position, 0, &publication, nullptr, &submission, &status),
        expected);
    IREE_ASSERT_OK(status);
  }

  uint32_t granule() const {
    return queue_.options.barriers.shader_input_granule;
  }
  uint32_t acquire() const { return queue_.options.barriers.acquire; }
  uint32_t release() const {
    return GetParam().major == 12 && GetParam().minor == 5 ? 0x1602 : 0x1600;
  }

  // Native USER queue and backing held through the final host retirement.
  iree_hal_amd_gpu_pm4_queue_t queue_ = {};
  // Owner of the queue's notification address.
  iree_hal_amd_gpu_context_t context_ = {};
  // Builtin register images for the selected ISA.
  iree_hal_amd_gpu_pm4_program_pool_t programs_ = {};
  // Membership for local dependency joins.
  iree_hal_amd_gpu_signal_cache_t signals_ = {};
  // Native completion domain.
  iree_hal_amd_gpu_completion_t completion_ = {};
  // Host retirement slots in publication order.
  std::array<iree_hal_amd_gpu_pm4_retirement_slot_t, 4> issued_ = {};
  // Matching generation markers written by the GPU.
  std::array<iree_hal_amd_gpu_pm4_retirement_record_t, 4> records_ = {};
  // Single-queue causal frontier.
  uint64_t frontier_ = 0;
  // Published word prefix.
  iree_atomic_int64_t write_index_ = IREE_ATOMIC_VAR_INIT(0);
  // Word prefix submitted to the native queue.
  uint64_t doorbell_ = 0;
  // End of the last inspected publication.
  uint64_t inspected_ = 0;
  // Native command mapping.
  std::array<uint32_t, 1024> words_ = {};
  // Current argument generation.
  iree_hal_amd_gpu_byte_storage_t arguments_ = {};
  // Host mapping with a sentinel in unwritten bytes.
  alignas(256) std::array<uint8_t, 1024> bytes_;
  // Capabilities used by ordinary submission capture.
  iree_hal_queue_family_spec_t spec_ = {
      .role_flags = IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH |
                    IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER,
  };
  // Shared native address domain.
  iree_hal_queue_family_t family_ = {};
  // Public buffer retained by each capture.
  iree_hal_buffer_t* buffer_ = nullptr;
  // Host backing for the public buffer.
  std::vector<uint8_t> buffer_bytes_;
  // Queue and program access to the same device address.
  iree_hal_memory_contract_t* contract_ = nullptr;
  // Committed binding borrowed by the public buffer.
  iree_hal_buffer_native_binding_t binding_ = {.device_address = 0x1000000};
};

TEST_P(PublicationTest, SplitDownloadAcquiresDisjointArgumentsWithoutAJoin) {
  constexpr uint32_t kLength =
      IREE_HAL_AMD_GPU_PM4_TRANSFER_MAX_DOWNLOAD_LENGTH;
  ASSERT_NO_FATAL_FAILURE(
      PrepareBuffer(kLength, IREE_HAL_BUFFER_USAGE_TRANSFER));
  std::vector<uint8_t> staging_bytes(kLength), result(kLength);
  iree_hal_amd_gpu_byte_storage_t staging = {};
  staging.memory.contents = iree_make_byte_span(staging_bytes.data(), kLength);
  staging.address = 0x2000000;
  staging.capacity = kLength;
  queue_.producer.transfers.current = &staging;
  const iree_hal_transfer_region_t region = {
      .row_length = kLength,
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_operation_t operation = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
      .download =
          {
              .source_buffer = buffer_,
              .target = result.data(),
              .region = &region,
          },
  };
  const iree_hal_barrier_list_t empty = {};
  const iree_hal_queue_barriers_t barriers = {nullptr, &empty};
  iree_hal_amd_gpu_pm4_submission_t* submission = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_submission_create_transfer(
      &queue_.captures, false, &family_, {}, {}, 1, &operation,
      &queue_.options.barriers, &barriers, {}, &submission));
  ASSERT_EQ(iree_hal_amd_gpu_pm4_publish_transfer(&queue_, submission, 0),
            IREE_HAL_AMD_GPU_PM4_PUBLICATION_MORE);
  ExpectOperations({{kJoin, 0},
                    {kAcquire, acquire()},
                    {kBind, arguments_.address},
                    {kDispatch, 0},
                    {kRelease, release()}});
  ASSERT_EQ(iree_hal_amd_gpu_pm4_publish_transfer(&queue_, submission, 1),
            IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED);
  ExpectOperations({{kAcquire, acquire()},
                    {kBind, arguments_.address + granule()},
                    {kDispatch, 0},
                    {kRelease, release()}});
  EXPECT_EQ(arguments_.end, 2 * granule());
  for (uint32_t i = 0; i < 2; ++i) {
    const uint8_t* bytes = bytes_.data() + i * granule();
    iree_hal_amd_gpu_blit_arguments_t blit;
    std::memcpy(&blit, bytes, sizeof(blit));
    EXPECT_EQ(blit.source, binding_.device_address + i * kLength / 2);
    EXPECT_EQ(blit.target, staging.address + i * kLength / 2);
    EXPECT_EQ(blit.length, kLength / 2);
    EXPECT_TRUE(std::all_of(bytes + sizeof(blit), bytes + granule(),
                            [](uint8_t byte) { return byte == 0xCD; }));
    std::fill_n(staging_bytes.begin() + i * kLength / 2, kLength / 2, i + 1);
    Retire(i);
    EXPECT_EQ(iree_atomic_load(&queue_.completed.arguments,
                               iree_memory_order_acquire),
              (i + 1) * granule());
  }
  EXPECT_EQ(result, staging_bytes);
}

TEST_P(PublicationTest, CopiesWithinOnePublicationStayPacked) {
  ASSERT_NO_FATAL_FAILURE(PrepareBuffer(64, IREE_HAL_BUFFER_USAGE_TRANSFER));
  const iree_hal_transfer_region_t region = {
      .row_length = 4,
      .row_count = 1,
      .slice_count = 1,
  };
  iree_hal_transfer_operation_t operations[2] = {};
  for (uint32_t i = 0; i < 2; ++i) {
    operations[i].type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY;
    operations[i].copy = {buffer_, i * 4, buffer_, 32 + i * 4, &region};
  }
  const iree_hal_barrier_list_t empty = {};
  const iree_hal_queue_barriers_t barriers = {&empty, &empty};
  iree_hal_amd_gpu_pm4_submission_t* submission = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_submission_create_transfer(
      &queue_.captures, false, &family_, {}, {}, 2, operations,
      &queue_.options.barriers, &barriers, {}, &submission));
  ASSERT_EQ(iree_hal_amd_gpu_pm4_publish_transfer(&queue_, submission, 0),
            IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED);
  ExpectOperations({{kAcquire, acquire()},
                    {kBind, arguments_.address},
                    {kDispatch, 0},
                    {kBind, arguments_.address + 80},
                    {kDispatch, 0},
                    {kRelease, 0}});
  EXPECT_EQ(arguments_.end, 256u);
  EXPECT_TRUE(std::all_of(bytes_.begin() + 160, bytes_.begin() + 256,
                          [](uint8_t byte) { return byte == 0xCD; }));
  Retire(0);
}

TEST_P(PublicationTest, RetiringAShortRecordReturnsTheWholeGranule) {
  arguments_.capacity = 2 * granule();
  const uint64_t constants[3] = {11, 17, 29};
  const iree_hal_amd_gpu_metadata_kernel_t metadata = {};
  iree_hal_amd_gpu_kernarg_layout_t layouts[3] = {};
  iree_hal_amd_gpu_pm4_function_t functions[3] = {};
  iree_hal_amd_gpu_pm4_dispatch_request_t requests[3] = {};
  for (uint32_t i = 0; i < 3; ++i) {
    layouts[i].alignment = 8;
    layouts[i].native_byte_length = layouts[i].byte_length = (i + 1) * 8;
    functions[i].base.metadata = &metadata;
    functions[i].base.kernarg = &layouts[i];
    functions[i].launch = programs_.blit;
    requests[i].function = &functions[i];
    requests[i].flags = IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS;
    requests[i].constants =
        iree_make_const_byte_span(constants, layouts[i].byte_length);
  }

  ASSERT_NO_FATAL_FAILURE(Dispatch(0, requests[0]));
  // A larger ABI alignment skips the second granule. Wrapping would hit
  // the live first record. A still larger alignment needs new backing.
  layouts[2].alignment = 4 * granule();
  Dispatch(1, requests[2], IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_ARGUMENTS);
  layouts[2].alignment = 2 * granule();
  Dispatch(1, requests[2], IREE_HAL_AMD_GPU_PM4_PUBLICATION_CAPACITY);
  EXPECT_EQ(arguments_.end, granule());
  ASSERT_NO_FATAL_FAILURE(Dispatch(1, requests[1]));
  Retire(0);
  ASSERT_NO_FATAL_FAILURE(Dispatch(2, requests[2]));
  ExpectOperations({{kAcquire, acquire()},
                    {kBind, arguments_.address},
                    {kDispatch, 0},
                    {kRelease, 0},
                    {kAcquire, acquire()},
                    {kBind, arguments_.address + granule()},
                    {kDispatch, 0},
                    {kRelease, 0},
                    {kAcquire, acquire()},
                    {kBind, arguments_.address},
                    {kDispatch, 0},
                    {kRelease, 0}});
  EXPECT_EQ(arguments_.end, 3 * granule());
  EXPECT_EQ(std::memcmp(bytes_.data(), constants, sizeof(constants)), 0);
  EXPECT_EQ(std::memcmp(bytes_.data() + granule(), constants, 16), 0);
  Retire(1);
  Retire(2);
}

TEST_P(PublicationTest, ShaderAtomicAcquiresReusedArgumentsWithEmptyBarriers) {
  ASSERT_NO_FATAL_FAILURE(PrepareBuffer(16, IREE_HAL_BUFFER_USAGE_STORAGE));
  const uint32_t operations = IREE_HAL_ATOMIC_OPERATION_FLAG_RMW_ADD |
                              IREE_HAL_ATOMIC_OPERATION_FLAG_STORE;
  contract_->scopes[0].atomic_operations = operations;
  contract_->scopes[1].atomic_operations = operations;
  contract_->zero_compute_atomic_operations[0] =
      IREE_HAL_ATOMIC_OPERATION_FLAG_STORE;
  iree_const_byte_span_t code = iree_const_byte_span_empty();
  iree_hal_amd_gpu_image_kernel_t kernel = {};
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_control_program_query(GetParam(), 0, &code, &kernel));
  IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_launch_initialize(
      GetParam(), AMDF_GPU_PM4_FORMAT_FEATURE_ACQUIRE_MEM_GCR, &kernel, 0x40000,
      &programs_.control[0]));
  const iree_hal_barrier_list_t empty = {};
  const iree_hal_queue_barriers_t barriers = {&empty, &empty};
  for (uint32_t i = 0; i < 3; ++i) {
    // Two shader atomics reuse one slot. The last runs on the CP and
    // needs neither a shader argument slot nor an acquire for one.
    const iree_hal_atomic_rmw_params_t params = {
        .operand = 10 + i,
        .width = IREE_HAL_ATOMIC_WIDTH_32,
        .operation = IREE_HAL_ATOMIC_RMW_OPERATION_ADD,
    };
    auto command = i == 2
                       ? iree_hal_amd_gpu_control_store(
                             {.value = params.operand, .width = params.width})
                       : iree_hal_amd_gpu_control_rmw(params);
    iree_hal_amd_gpu_pm4_submission_t* submission = nullptr;
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_submission_create_control(
        &queue_.captures, false, &family_, {}, {}, buffer_, i * 4, command,
        &queue_.options.barriers, &barriers, &submission));
    if (i == 0) {
      arguments_.capacity =
          sizeof(iree_hal_amd_gpu_control_program_arguments_t);
      ASSERT_EQ(iree_hal_amd_gpu_pm4_publish_control(&queue_, submission, i),
                IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_ARGUMENTS);
      EXPECT_EQ(arguments_.end, 0u);
      EXPECT_EQ(doorbell_, 0u);
      arguments_.capacity = granule();
    }
    ASSERT_EQ(iree_hal_amd_gpu_pm4_publish_control(&queue_, submission, i),
              IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED);
    if (i == 2) {
      ExpectOperations({{kRelease, 0}});
      EXPECT_EQ(arguments_.end, 2 * granule());
    } else {
      ExpectOperations({{kAcquire, acquire()},
                        {kBind, arguments_.address},
                        {kDispatch, 0},
                        {kRelease, 0}});
      iree_hal_amd_gpu_control_program_arguments_t inputs;
      std::memcpy(&inputs, bytes_.data(), sizeof(inputs));
      EXPECT_EQ(inputs.target, binding_.device_address + i * 4);
      EXPECT_EQ(inputs.value, params.operand);
    }
    Retire(i);
  }
}

INSTANTIATE_TEST_SUITE_P(
    PhysicalTargets, PublicationTest,
    ::testing::Values(iree_hal_amd_gpu_gfxip_version_t{11, 5, 1},
                      iree_hal_amd_gpu_gfxip_version_t{12, 0, 1},
                      iree_hal_amd_gpu_gfxip_version_t{12, 5, 0}));

}  // namespace
