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

#include "iree/hal/driver/amd/gpu/queue/builtin.h"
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
                            kIndirect = 0x16, kJoin = 0x46, kRelease = 0x49,
                            kDma = 0x50, kWrite = 0x37;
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
    const auto* builtins = iree_hal_amd_gpu_builtin_set(GetParam());
    ASSERT_NE(builtins, nullptr);
    const auto kernel = iree_hal_amd_gpu_builtin_kernel(&builtins->blit, 0);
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

  void PrepareContract(iree_hal_buffer_usage_t usage) {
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
  }

  void PrepareBuffer(size_t length, iree_hal_buffer_usage_t usage) {
    ASSERT_NO_FATAL_FAILURE(PrepareContract(usage));
    buffer_bytes_.resize(length);
    IREE_ASSERT_OK(iree_hal_heap_buffer_wrap(
        {},
        IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
        IREE_HAL_MEMORY_ACCESS_ALL, usage, length,
        iree_make_byte_span(buffer_bytes_.data(), length), {},
        iree_allocator_system(), &buffer_));
    buffer_->memory = {.contract = contract_, .bindings = &binding_};
  }

  void PublishRecordedCopy(uint32_t position, iree_hal_buffer_ref_t source,
                           iree_hal_buffer_ref_t target,
                           const iree_hal_transfer_region_t& region) {
    iree_hal_command_buffer_t* recording = nullptr;
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_command_buffer_create(
        &family_, &programs_, IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT,
        IREE_HAL_COMMAND_CATEGORY_TRANSFER, 0, 65536, 0,
        &queue_.options.barriers, iree_allocator_system(), &recording));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
    IREE_ASSERT_OK(iree_hal_command_buffer_copy_buffer(recording, source,
                                                       target, &region, 0));
    IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
    iree_hal_amd_gpu_pm4_submission_t* submission = nullptr;
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_submission_create_execute(
        &queue_.captures, false, {}, {}, recording, {},
        &queue_.options.barriers, 0, &submission));
    iree_hal_command_buffer_release(recording);
    ASSERT_EQ(
        iree_hal_amd_gpu_pm4_publish_execute(&queue_, submission, position),
        IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED);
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
      } else if (opcode == kDma) {
        ASSERT_EQ(length, 7u);
        emitted.emplace_back(opcode, packet[6]);
      } else if (opcode == kRelease) {
        ASSERT_EQ(length, 8u);
        // The second RELEASE_MEM interrupts the host after the real marker.
        if (((packet[2] >> 24) & 7) == 3) {
          emitted.emplace_back(opcode, packet[1] >> 12);
        }
      } else if (opcode == kWrite && packet[1] == ((2u << 8) | (1u << 20))) {
        // Confirmed TC/L2 writes to private data, excluding the retirement
        // protocol's writes to the queue's separate completion records.
        ASSERT_GE(length, 5u);
        const uint64_t address = packet[2] | (uint64_t(packet[3]) << 32);
        if (address >= arguments_.address &&
            address - arguments_.address < arguments_.capacity) {
          emitted.emplace_back(opcode, address);
        }
      } else if (opcode == kJoin || opcode == kDispatch ||
                 opcode == kIndirect) {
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
    std::vector<uint64_t> addresses(request.bindings.count);
    iree_hal_amd_gpu_pm4_submission_t* submission = nullptr;
    iree_status_t status = iree_ok_status();
    ASSERT_EQ(iree_hal_amd_gpu_pm4_publish_dispatch(
                  &queue_, position, 0, &publication, addresses.data(),
                  &submission, &status),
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

TEST_P(PublicationTest, ShaderStagingOwnsWholeLinesBetweenDmaPayloads) {
  ASSERT_NO_FATAL_FAILURE(PrepareBuffer(32, IREE_HAL_BUFFER_USAGE_TRANSFER));
  alignas(256) std::array<uint8_t, 512> payload;
  payload.fill(0xCD);
  iree_hal_amd_gpu_byte_storage_t staging = {};
  staging.memory.contents = iree_make_byte_span(payload.data(), payload.size());
  staging.address = 0x2000000;
  staging.capacity = 2 * granule();
  queue_.producer.transfers.current = &staging;
  const iree_hal_barrier_list_t empty = {};
  const iree_hal_queue_barriers_t barriers = {&empty, &empty};
  auto capture = [&](iree_hal_transfer_operation_t operation,
                     iree_hal_amd_gpu_pm4_submission_t** out_submission) {
    return iree_hal_amd_gpu_pm4_submission_create_transfer(
        &queue_.captures, false, &family_, {}, {}, 1, &operation,
        &queue_.options.barriers, &barriers, {}, out_submission);
  };
  const iree_hal_transfer_region_t linear = {
      .row_length = 8,
      .row_count = 1,
      .slice_count = 1,
  };
  const uint8_t input[] = {1, 2, 3, 4, 5, 6, 7, 8};
  iree_hal_transfer_operation_t upload = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
      .upload = {.source = input, .target_buffer = buffer_, .region = &linear},
  };
  iree_hal_amd_gpu_pm4_submission_t* submission = nullptr;
  // Until the argument ring can isolate a shader input, both uploads use DMA.
  arguments_.capacity = granule() / 2;
  for (uint32_t i = 0; i < 2; ++i) {
    upload.upload.target_offset = i * 8;
    IREE_ASSERT_OK(capture(upload, &submission));
    ASSERT_EQ(iree_hal_amd_gpu_pm4_publish_transfer(&queue_, submission, i),
              IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED);
  }
  EXPECT_EQ(staging.end, 16u);
  EXPECT_EQ(arguments_.end, 0u);
  arguments_.capacity = bytes_.size();

  // The shader writes the second line, which remains live through the host
  // copy. The first line still holds two independent DMA inputs.
  uint8_t result[8] = {};
  const iree_hal_transfer_operation_t download = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
      .download = {buffer_, 16, result, &linear},
  };
  IREE_ASSERT_OK(capture(download, &submission));
  ASSERT_EQ(iree_hal_amd_gpu_pm4_publish_transfer(&queue_, submission, 2),
            IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED);
  iree_hal_amd_gpu_blit_arguments_t blit;
  std::memcpy(&blit, bytes_.data(), sizeof(blit));
  EXPECT_EQ(blit.target, staging.address + granule());
  EXPECT_EQ(staging.end, 2 * granule());
  std::fill_n(payload.begin() + granule(), sizeof(result), 0x5A);
  Retire(0);

  // A wrapped shader upload fits in the eight retired bytes, but would
  // share a cache line with the still-live second DMA input.
  const iree_hal_transfer_region_t rectangle = {
      .row_length = 4,
      .row_count = 2,
      .slice_count = 1,
      .source_strides = {.row_stride = 4},
      .target_strides = {.row_stride = 8},
  };
  upload.upload.target_offset = 0;
  upload.upload.region = &rectangle;
  IREE_ASSERT_OK(capture(upload, &submission));
  const uint64_t published = doorbell_;
  ASSERT_EQ(iree_hal_amd_gpu_pm4_publish_transfer(&queue_, submission, 3),
            IREE_HAL_AMD_GPU_PM4_PUBLICATION_CAPACITY);
  EXPECT_EQ(doorbell_, published);
  Retire(1);
  Retire(2);
  EXPECT_TRUE(std::all_of(std::begin(result), std::end(result),
                          [](uint8_t byte) { return byte == 0x5A; }));

  // The drained generation also works when smaller than a shader line.
  staging.capacity = 64;
  payload.fill(0xCD);
  ASSERT_EQ(iree_hal_amd_gpu_pm4_publish_transfer(&queue_, submission, 3),
            IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED);
  EXPECT_EQ(staging.end - staging.begin, staging.capacity);
  EXPECT_EQ(std::memcmp(payload.data(), input, sizeof(input)), 0);
  EXPECT_EQ(payload[sizeof(input)], 0xCD);
  Retire(3);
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
  const auto* builtins = iree_hal_amd_gpu_builtin_set(GetParam());
  ASSERT_NE(builtins, nullptr);
  const auto kernel =
      iree_hal_amd_gpu_builtin_kernel(&builtins->control_device_32, 0);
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

TEST_P(PublicationTest, PrivateIndirectWritesReleaseEvenWithEmptyBarriers) {
  ASSERT_NO_FATAL_FAILURE(
      PrepareBuffer(32, IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS));
  const iree_hal_amd_gpu_metadata_argument_t field = {
      .size = 4,
      .kind = IREE_HAL_AMD_GPU_METADATA_ARGUMENT_KIND_HIDDEN_BLOCK_COUNT_X,
  };
  const iree_hal_amd_gpu_metadata_kernel_t metadata = {
      .kernarg_segment_size = 4,
      .kernarg_segment_alignment = 4,
      .has_argument_metadata = true,
      .argument_count = 1,
      .arguments = &field,
  };
  iree_hal_amd_gpu_kernarg_layout_t* layout = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_kernarg_layout_allocate(
      &metadata, iree_allocator_system(), &layout));
  iree_hal_amd_gpu_pm4_function_t function = {
      .base = {.metadata = &metadata, .kernarg = layout},
      .launch = programs_.blit,
  };
  iree_hal_amd_gpu_pm4_dispatch_request_t request = {
      .function = &function,
      .parameters = iree_hal_make_buffer_ref(buffer_, 0, 12),
      .flags = IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS,
  };

  // The shared writer populates only the private hidden destinations.
  const auto* builtins = iree_hal_amd_gpu_builtin_set(GetParam());
  ASSERT_NE(builtins, nullptr);
  const auto kernel =
      iree_hal_amd_gpu_builtin_kernel(&builtins->prepare_grids, 0);
  IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_launch_initialize(
      GetParam(), AMDF_GPU_PM4_FORMAT_FEATURE_ACQUIRE_MEM_GCR, &kernel, 0x40000,
      &programs_.grids));
  ASSERT_NO_FATAL_FAILURE(Dispatch(0, request));
  ExpectOperations({{kAcquire, acquire()},
                    {kBind, arguments_.address + 8},
                    {kDispatch, 0},
                    {kJoin, 0},
                    {kAcquire, queue_.options.barriers.shader},
                    {kBind, arguments_.address},
                    {kIndirect, 0},
                    {kRelease, release()}});
  Retire(0);

  // With caller-owned native arguments there are no hidden count writes.
  iree_hal_buffer_ref_t external = iree_hal_make_buffer_ref(buffer_, 16, 4);
  request.flags |= IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS;
  request.bindings = {1, &external};
  ASSERT_NO_FATAL_FAILURE(Dispatch(1, request));
  ExpectOperations({{kAcquire, acquire()},
                    {kBind, binding_.device_address + 16},
                    {kIndirect, 0},
                    {kRelease, 0}});
  EXPECT_EQ(arguments_.end, granule());
  Retire(1);

  // A dispatch pointer independently requires a device-filled grid in the
  // queue's packet slot, even with the same external native arguments.
  function.packet_kernel_object = 0x60000;
  function.launch.requirements |=
      IREE_HAL_AMD_GPU_PM4_LAUNCH_REQUIREMENT_DISPATCH_POINTER;
  function.launch.user_data.dispatch_pointer = 0;
  function.launch.user_data.kernarg_pointer = UINT8_MAX;
  alignas(256) std::array<uint8_t, 1024> packet_bytes = {};
  iree_hal_amd_gpu_byte_storage_t packets = {};
  packets.memory.contents =
      iree_make_byte_span(packet_bytes.data(), packet_bytes.size());
  packets.address = 0x70000;
  packets.capacity = issued_.size() * granule();
  queue_.packets = &packets;
  ASSERT_NO_FATAL_FAILURE(Dispatch(2, request));
  ExpectOperations({{kAcquire, acquire()},
                    {kBind, arguments_.address + granule()},
                    {kDispatch, 0},
                    {kJoin, 0},
                    {kAcquire, queue_.options.barriers.shader},
                    {kBind, packets.address + 2 * granule()},
                    {kIndirect, 0},
                    {kRelease, release()}});
  iree_hal_amd_gpu_pm4_dispatch_packet_t packet;
  std::memcpy(&packet, packet_bytes.data() + 2 * granule(), sizeof(packet));
  EXPECT_EQ(packet.kernarg_address, binding_.device_address + 16);
  Retire(2);
  iree_hal_amd_gpu_kernarg_layout_free(layout);
}

TEST_P(PublicationTest, InlineTimestampReleasesItsPrivateDrainWord) {
  ASSERT_NO_FATAL_FAILURE(
      PrepareBuffer(8, IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET));
  spec_.flags = IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_COMMAND_TIMESTAMPS;
  spec_.timestamp_valid_bits = 64;
  spec_.timestamp_frequency_hz = 1000000;
  for (uint32_t i = 0; i < 3; ++i) {
    SCOPED_TRACE(i);
    const bool shader_release = i == 2;
    iree_hal_command_buffer_t* recording = nullptr;
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_command_buffer_create(
        &family_, &programs_, IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT,
        IREE_HAL_COMMAND_CATEGORY_ANY, 0, 65536, 0, &queue_.options.barriers,
        iree_allocator_system(), &recording));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
    if (i == 0) {
      // A barrier-only invocation fits even when the backing cannot hold a
      // single argument granule.
      arguments_.capacity = 64;
      const iree_hal_barrier_t barrier = {
          .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
          .target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      };
      IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &barrier));
    } else {
      arguments_.capacity = granule();
      IREE_ASSERT_OK(iree_hal_command_buffer_timestamp(
          recording, IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
          IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
          iree_hal_make_buffer_ref(buffer_, 0, 8),
          IREE_HAL_TIMESTAMP_FLAG_NONE));
      if (shader_release) {
        const iree_hal_memory_barrier_t memory = {
            .source_scope = IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE,
        };
        const iree_hal_barrier_t barrier = {
            .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
            .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
            .memory_barrier_count = 1,
            .memory_barriers = &memory,
        };
        IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &barrier));
      }
    }
    IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
    iree_hal_amd_gpu_pm4_submission_t* submission = nullptr;
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_submission_create_execute(
        &queue_.captures, false, {}, {}, recording, {},
        &queue_.options.barriers, 0, &submission));
    ASSERT_NE(submission->execute.program->inline_program, nullptr);
    ASSERT_EQ(iree_hal_amd_gpu_pm4_publish_execute(&queue_, submission, i),
              IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED);
    if (i == 0) {
      ExpectOperations({{kAcquire, acquire()}, {kRelease, 0}});
      EXPECT_EQ(arguments_.end, 0u);
    } else {
      // The authored shader cache action and the private drain word's
      // system writeback must both survive on the same release.
      const uint32_t shader = GetParam().major == 11 ? 0x4140e : 0x41404;
      ExpectOperations({{kAcquire, acquire()},
                        {kWrite, arguments_.address},
                        {kRelease, release() | (shader_release ? shader : 0)}});
      EXPECT_EQ(arguments_.end, i * granule());
    }
    Retire(i);
    iree_hal_command_buffer_release(recording);
  }
}

TEST_P(PublicationTest, RecordedCopyRequiresBothProgramGrants) {
  constexpr uint32_t kLength = 1024 * 1024 + 4;
  ASSERT_NO_FATAL_FAILURE(
      PrepareBuffer(2 * kLength, IREE_HAL_BUFFER_USAGE_TRANSFER));
  uint32_t position = 0;
  for (auto usage : {IREE_HAL_BUFFER_USAGE_TRANSFER_SOURCE,
                     IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET}) {
    SCOPED_TRACE(usage);
    contract_->scopes[1].usage = usage;
    ASSERT_NO_FATAL_FAILURE(PublishRecordedCopy(
        position, iree_hal_make_buffer_ref(buffer_, 0, kLength),
        iree_hal_make_buffer_ref(buffer_, kLength, kLength), {kLength, 1, 1}));
    ExpectOperations(
        {{kAcquire, acquire()}, {kDma, kLength}, {kDma, 0}, {kRelease, 0}});
    Retire(position++);
  }
}

TEST_P(PublicationTest, DirectAndRecordedCopiesRespectMemoryLocality) {
  constexpr uint32_t kSmall = 1024 * 1024;
  constexpr uint32_t kCapacity = kSmall + 64;
  ASSERT_NO_FATAL_FAILURE(PrepareContract(IREE_HAL_BUFFER_USAGE_TRANSFER));
  arguments_.capacity = granule();
  const iree_hal_buffer_vtable_t vtable = {
      .destroy = [](iree_hal_buffer_t*) {},
  };
  uint32_t position = 0;
  auto check = [&](iree_hal_memory_type_t source_type,
                   iree_hal_memory_type_t target_type,
                   const iree_hal_transfer_region_t& region, uint32_t opcode) {
    SCOPED_TRACE(source_type);
    SCOPED_TRACE(target_type);
    iree_hal_buffer_t buffers[2];
    const iree_hal_buffer_native_binding_t bindings[] = {
        {.device_address = 0x1000000}, {.device_address = 0x2000000}};
    for (int i = 0; i < 2; ++i) {
      iree_hal_buffer_initialize(
          {}, &buffers[i], kCapacity, 0, kCapacity,
          i == 0 ? source_type : target_type, IREE_HAL_MEMORY_ACCESS_ALL,
          IREE_HAL_BUFFER_USAGE_TRANSFER, &vtable, &buffers[i]);
      buffers[i].memory = {.contract = contract_, .bindings = &bindings[i]};
    }
    auto* source = &buffers[0];
    auto* target = &buffers[1];
    for (bool recorded : {false, true}) {
      SCOPED_TRACE(recorded);
      if (recorded) {
        ASSERT_NO_FATAL_FAILURE(PublishRecordedCopy(
            position, iree_hal_make_buffer_ref(source, 7, kCapacity - 7),
            iree_hal_make_buffer_ref(target, 0, kCapacity), region));
      } else {
        const iree_hal_transfer_operation_t operation = {
            .type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY,
            .copy = {source, 7, target, 0, &region},
        };
        const iree_hal_barrier_list_t empty = {};
        const iree_hal_queue_barriers_t barriers = {&empty, &empty};
        iree_hal_amd_gpu_pm4_submission_t* submission = nullptr;
        IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_submission_create_transfer(
            &queue_.captures, false, &family_, {}, {}, 1, &operation,
            &queue_.options.barriers, &barriers, {}, &submission));
        ASSERT_EQ(iree_hal_amd_gpu_pm4_publish_transfer(&queue_, submission,
                                                        position),
                  IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED);
      }
      if (opcode == kDma) {
        Operations expected;
        if (recorded) {
          expected.emplace_back(kAcquire, acquire());
        }
        expected.emplace_back(kDma, iree_hal_transfer_region_length(&region));
        expected.emplace_back(kDma, 0);
        expected.emplace_back(kRelease, 0);
        ExpectOperations(expected);
      } else {
        ExpectOperations({{kAcquire, acquire()},
                          {kBind, arguments_.address},
                          {kDispatch, 0},
                          {kRelease, 0}});
      }
      Retire(position++);
    }
    iree_hal_buffer_release(target);
    iree_hal_buffer_release(source);
  };

  constexpr auto kHost =
      IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE;
  constexpr auto kDevice = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  constexpr auto kMapped =
      IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL | IREE_HAL_MEMORY_TYPE_HOST_VISIBLE;
  constexpr auto kUnified =
      IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL | IREE_HAL_MEMORY_TYPE_HOST_LOCAL;
  const iree_hal_transfer_region_t bulk = {kSmall + 1, 1, 1};
  ASSERT_NO_FATAL_FAILURE(check(kHost, kMapped, {kSmall, 1, 1}, kDispatch));
  ASSERT_NO_FATAL_FAILURE(check(kHost, kMapped, bulk, kDma));
  ASSERT_NO_FATAL_FAILURE(check(kMapped, kDevice, bulk, kDispatch));
  ASSERT_NO_FATAL_FAILURE(check(kUnified, kDevice, bulk, kDispatch));
  ASSERT_NO_FATAL_FAILURE(check(kHost, kUnified, bulk, kDispatch));
  ASSERT_NO_FATAL_FAILURE(
      check(IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE, kHost, bulk, kDispatch));

  // Flatten two dense rows into one download. A gap still needs the blit.
  constexpr uint32_t kRow = kSmall / 2 + 1;
  iree_hal_transfer_region_t rows = {kRow, 2, 1, {kRow, 0}, {kRow, 0}};
  ASSERT_NO_FATAL_FAILURE(check(kDevice, kHost, rows, kDma));
  rows.target_strides.row_stride += 8;
  ASSERT_NO_FATAL_FAILURE(check(kDevice, kHost, rows, kDispatch));
}

TEST_P(PublicationTest, OnlyTheFinalReleaseCanMoveToCompletion) {
  // Exercise a shader fill between two barriers on every target.
  constexpr size_t kLength = 512;
  ASSERT_NO_FATAL_FAILURE(
      PrepareBuffer(kLength, IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET));
  for (uint32_t i = 0; i < 2; ++i) {
    const bool acquire_at_exit = i == 1;
    SCOPED_TRACE(acquire_at_exit);
    iree_hal_command_buffer_t* recording = nullptr;
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_command_buffer_create(
        &family_, &programs_, IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT,
        IREE_HAL_COMMAND_CATEGORY_ANY, 0, 65536, 0, &queue_.options.barriers,
        iree_allocator_system(), &recording));
    IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
    iree_hal_barrier_t barrier = {
        .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
        .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
    };
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &barrier));
    const uint32_t pattern = 42;
    IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer_linear(
        recording, iree_hal_make_buffer_ref(buffer_, 0, kLength), &pattern,
        sizeof(pattern), 0));
    barrier.source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER;
    barrier.target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE;
    if (acquire_at_exit) {
      barrier.flags |= IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE;
    }
    IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &barrier));
    IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
    iree_hal_amd_gpu_pm4_submission_t* submission = nullptr;
    IREE_ASSERT_OK(iree_hal_amd_gpu_pm4_submission_create_execute(
        &queue_.captures, false, {}, {}, recording, {},
        &queue_.options.barriers, 0, &submission));
    EXPECT_EQ(submission->execute.program->operation_count, 3u);
    iree_hal_command_buffer_release(recording);
    ASSERT_EQ(iree_hal_amd_gpu_pm4_publish_execute(&queue_, submission, i),
              IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED);
    Operations expected = {{kAcquire, acquire()},
                           {kJoin, 0},
                           {kAcquire, queue_.options.barriers.release},
                           {kBind, arguments_.address + i * granule()},
                           {kDispatch, 0}};
    if (acquire_at_exit) {
      expected.emplace_back(kJoin, 0);
      expected.emplace_back(kAcquire, acquire());
    }
    expected.emplace_back(kRelease, acquire_at_exit ? 0 : release());
    ExpectOperations(expected);
    Retire(i);
  }
}

INSTANTIATE_TEST_SUITE_P(
    PhysicalTargets, PublicationTest,
    ::testing::Values(iree_hal_amd_gpu_gfxip_version_t{11, 0, 0},
                      iree_hal_amd_gpu_gfxip_version_t{11, 5, 1},
                      iree_hal_amd_gpu_gfxip_version_t{11, 7, 0},
                      iree_hal_amd_gpu_gfxip_version_t{12, 0, 1},
                      iree_hal_amd_gpu_gfxip_version_t{12, 5, 0}));

}  // namespace
