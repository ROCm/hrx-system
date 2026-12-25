// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/executable.h"

#include <algorithm>
#include <cstring>
#include <semaphore>
#include <set>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include "iree/base/alignment.h"
#include "iree/hal/driver/amd/fabric/event.h"
#include "iree/hal/driver/amd/gpu/code_queue.h"
#include "iree/hal/driver/amd/gpu/feedback.h"
#include "iree/hal/driver/amd/gpu/image/hsaco.h"
#include "iree/hal/driver/amd/gpu/image/hsaco_test_util.h"
#include "iree/hal/driver/amd/gpu/source_context.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree::hal::amd::gpu {
namespace {

// Native memory is the dependency under control. Parsing, placement,
// relocation, reflection, global views, and HAL ownership use the production
// implementation.
struct NativeMemory {
  // API table borrowed by the executable's native context.
  amdf_api_t api = {};
  // Live native backing, zeroed only by the production image uploader.
  std::vector<uint8_t> bytes;
  // Construction geometry captured from the actual allocation request.
  amdf_memory_create_info_t request = {};
  // Independent device address assigned to this native allocation domain.
  uint64_t device_address = UINT64_C(0x1200000000);
  // Ordinal of the fallible native call to fail, or zero for normal operation.
  uint32_t fail_at = 0;
  // Number of fallible calls performed in this construction.
  uint32_t calls = 0;
  // Number of live native allocations.
  uint32_t allocations = 0;
  // Number of live native host mappings.
  uint32_t mappings = 0;
  // Number of successful image-publication flushes.
  uint32_t flushes = 0;
  // Achieved coherence; write-back caching alone does not imply this.
  amdf_memory_flags_t access_flags = AMDF_MEMORY_FLAG_HOST_COHERENT;
  // Achieved shader transaction capabilities, independent of CP operations.
  amdf_memory_atomic_capabilities_t program_atomics = {};
  // Native host-view features supplied by this mapping dependency.
  amdf_host_mapping_features_t host_features = 0;
  // Thread running the last native allocation, captured for placement checks.
  std::thread::id allocation_thread;
  // Thread publishing the image after caller-side relocation and preparation.
  std::thread::id publication_thread;
  // Thread running native destruction, captured after the native backing join.
  std::thread::id destruction_thread;
  // Optional externally controlled stall inside the native allocation.
  struct {
    // Signals that the allocation worker has entered the native call.
    std::binary_semaphore* entered = nullptr;
    // Allows that call to finish independently of executable loading.
    std::binary_semaphore* resume = nullptr;
  } acquisition;
  // Optional externally controlled stall inside the native cleanup dependency.
  struct {
    // Signals that the simulated driver has entered its blocking operation.
    std::binary_semaphore* entered = nullptr;
    // Releases that operation without a timer or polling loop.
    std::binary_semaphore* resume = nullptr;
  } cleanup;

  NativeMemory() {
    api.memory_scope_query_info = QueryScope;
    api.memory_create = Create;
    api.memory_query_info = QueryInfo;
    api.memory_query_access_info = QueryAccess;
    api.memory_query_address = QueryAddress;
    api.memory_query_pair_info = QueryPair;
    api.memory_map = Map;
    api.host_mapping_query_info = MappingInfo;
    api.host_mapping_cache_control = CacheControl;
    api.host_mapping_destroy = Unmap;
    api.memory_destroy = Destroy;
  }
  amdf_memory_scope_t* scope() {
    return reinterpret_cast<amdf_memory_scope_t*>(this);
  }
  amdf_status_t Step() {
    return ++calls == fail_at
               ? amdf_make_api_status(AMDF_STATUS_CODE_RESOURCE_EXHAUSTED)
               : AMDF_STATUS_OK;
  }
  static amdf_status_t AMDF_CALL QueryScope(amdf_memory_scope_t*,
                                            amdf_memory_scope_info_t* info) {
    info->kind = AMDF_MEMORY_SCOPE_KIND_LOCAL;
    info->memory_profile_count = 1;
    info->capacity_byte_length = UINT64_MAX;
    return AMDF_STATUS_OK;
  }
  static amdf_status_t AMDF_CALL
  Create(amdf_memory_scope_t* scope, const amdf_memory_create_info_t* info,
         amdf_memory_t** out_memory, amdf_memory_create_result_t* out_result) {
    if (out_result) {
      *out_result = {.access_ordinal = UINT32_MAX};
    }
    auto& self = *reinterpret_cast<NativeMemory*>(scope);
    const auto status = self.Step();
    if (!amdf_status_is_ok(status)) {
      if (out_result) {
        out_result->failed_step = AMDF_MEMORY_CREATE_STEP_ALLOCATE_BACKING;
      }
      return status;
    }
    EXPECT_EQ(self.allocations, 0u);
    EXPECT_EQ(info->access_count, 1u);
    EXPECT_EQ(info->accesses[0].requirements.access,
              AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE |
                  AMDF_MEMORY_ACCESS_EXECUTE);
    self.request = *info;
    self.allocation_thread = std::this_thread::get_id();
    if (self.acquisition.entered) {
      self.acquisition.entered->release();
      self.acquisition.resume->acquire();
    }
    self.bytes.assign(info->byte_length, 0xa5);
    ++self.allocations;
    *out_memory = reinterpret_cast<amdf_memory_t*>(&self);
    return AMDF_STATUS_OK;
  }
  static amdf_status_t AMDF_CALL QueryInfo(amdf_memory_t* memory,
                                           amdf_memory_info_t* info) {
    auto& self = *reinterpret_cast<NativeMemory*>(memory);
    const auto status = self.Step();
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    info->byte_length = self.bytes.size();
    info->alignment = self.request.minimum_alignment;
    info->native_allocation_byte_length = self.bytes.size();
    info->native_allocation_granularity = 4096;
    info->flags = self.request.required_flags;
    return AMDF_STATUS_OK;
  }
  static amdf_status_t AMDF_CALL QueryAccess(amdf_memory_t* memory,
                                             uint32_t ordinal,
                                             amdf_memory_access_info_t* info) {
    auto& self = *reinterpret_cast<NativeMemory*>(memory);
    const auto status = self.Step();
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    EXPECT_EQ(ordinal, 0u);
    info->flags = self.access_flags | AMDF_MEMORY_FLAG_DEVICE_ADDRESS;
    info->access = self.request.accesses[0].requirements.access;
    if (info->next) {
      auto* program = static_cast<amdf_memory_program_atomics_t*>(info->next);
      EXPECT_EQ(program->type, AMDF_STRUCTURE_TYPE_MEMORY_PROGRAM_ATOMICS);
      program->operations = self.program_atomics;
    }
    return AMDF_STATUS_OK;
  }
  static amdf_status_t AMDF_CALL QueryAddress(amdf_memory_t* memory,
                                              uint32_t ordinal,
                                              amdf_memory_address_kind_t kind,
                                              uint64_t* out_address) {
    auto& self = *reinterpret_cast<NativeMemory*>(memory);
    const auto status = self.Step();
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    EXPECT_EQ(ordinal, 0u);
    EXPECT_EQ(kind, AMDF_MEMORY_ADDRESS_GPU);
    *out_address = self.device_address;
    return AMDF_STATUS_OK;
  }
  static amdf_status_t AMDF_CALL QueryPair(const amdf_memory_site_t* producer,
                                           const amdf_memory_site_t* consumer,
                                           amdf_memory_pair_info_t* info) {
    auto* self =
        producer->kind == AMDF_MEMORY_SITE_KIND_HOST
            ? reinterpret_cast<NativeMemory*>(producer->value.host.mapping)
        : producer->kind == AMDF_MEMORY_SITE_KIND_PROGRAM
            ? reinterpret_cast<NativeMemory*>(producer->value.program.memory)
            : reinterpret_cast<NativeMemory*>(producer->value.device.memory);
    const auto status = self->Step();
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    for (const auto* site : {producer, consumer}) {
      if (site->kind == AMDF_MEMORY_SITE_KIND_DEVICE) {
        EXPECT_EQ(site->value.device.access_ordinal, 0u);
        EXPECT_EQ(site->value.device.queue_family_ordinal, 1u);
      } else if (site->kind == AMDF_MEMORY_SITE_KIND_PROGRAM) {
        EXPECT_EQ(site->value.program.access_ordinal, 0u);
      }
    }
    info->flags = AMDF_MEMORY_PAIR_FLAG_SHARED_BACKING_REACHABLE;
    info->release.kind = AMDF_CACHE_TRANSITION_KIND_NONE;
    info->acquire.kind = AMDF_CACHE_TRANSITION_KIND_NONE;
    if (info->next) {
      auto* pair = static_cast<amdf_memory_pair_atomics_t*>(info->next);
      EXPECT_EQ(pair->type, AMDF_STRUCTURE_TYPE_MEMORY_PAIR_ATOMICS);
      for (auto* operations : {&pair->producer, &pair->consumer}) {
        const auto* site = operations == &pair->producer ? producer : consumer;
        if (site->kind == AMDF_MEMORY_SITE_KIND_PROGRAM) {
          *operations = self->program_atomics;
        } else if (site->kind == AMDF_MEMORY_SITE_KIND_HOST &&
                   (self->host_features &
                    AMDF_HOST_MAPPING_FEATURE_ATOMIC_ACCESS)) {
          operations->system_scope_32 = operations->system_scope_64 =
              AMDF_ATOMIC_OPERATION_LOAD | AMDF_ATOMIC_OPERATION_STORE;
        }
      }
      const bool device_pair =
          producer->kind == AMDF_MEMORY_SITE_KIND_PROGRAM &&
          consumer->kind == AMDF_MEMORY_SITE_KIND_PROGRAM;
      if (!device_pair) {
        pair->producer.device_scope_32 = pair->producer.device_scope_64 = 0;
        pair->consumer.device_scope_32 = pair->consumer.device_scope_64 = 0;
      }
      for (auto cell : {&amdf_memory_atomic_capabilities_t::device_scope_32,
                        &amdf_memory_atomic_capabilities_t::device_scope_64,
                        &amdf_memory_atomic_capabilities_t::system_scope_32,
                        &amdf_memory_atomic_capabilities_t::system_scope_64}) {
        if (!(pair->producer.*cell) || !(pair->consumer.*cell)) {
          pair->producer.*cell = pair->consumer.*cell = 0;
        }
      }
      info->atomic_reach.scope_32 =
          pair->producer.system_scope_32   ? AMDF_ATOMIC_SCOPE_SYSTEM
          : pair->producer.device_scope_32 ? AMDF_ATOMIC_SCOPE_DEVICE
                                           : AMDF_ATOMIC_SCOPE_NONE;
      info->atomic_reach.scope_64 =
          pair->producer.system_scope_64   ? AMDF_ATOMIC_SCOPE_SYSTEM
          : pair->producer.device_scope_64 ? AMDF_ATOMIC_SCOPE_DEVICE
                                           : AMDF_ATOMIC_SCOPE_NONE;
    }
    return AMDF_STATUS_OK;
  }
  static amdf_status_t AMDF_CALL Map(amdf_memory_t* memory,
                                     const amdf_memory_map_info_t* info,
                                     amdf_host_mapping_t** out_mapping) {
    auto& self = *reinterpret_cast<NativeMemory*>(memory);
    const auto status = self.Step();
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    EXPECT_EQ(info->byte_length, self.bytes.size());
    ++self.mappings;
    *out_mapping = reinterpret_cast<amdf_host_mapping_t*>(&self);
    return AMDF_STATUS_OK;
  }
  static amdf_status_t AMDF_CALL MappingInfo(amdf_host_mapping_t* mapping,
                                             amdf_host_mapping_info_t* info) {
    auto& self = *reinterpret_cast<NativeMemory*>(mapping);
    const auto status = self.Step();
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    info->pointer = self.bytes.data();
    info->byte_length = self.bytes.size();
    info->properties = (AMDF_HOST_MEMORY_PROPERTY_READ_CACHED |
                        AMDF_HOST_MEMORY_PROPERTY_WRITE_BACK);
    info->features = self.host_features;
    return AMDF_STATUS_OK;
  }
  static amdf_status_t AMDF_CALL CacheControl(
      amdf_host_mapping_t* mapping, amdf_host_cache_operation_t operation,
      uint64_t offset, uint64_t length) {
    auto& self = *reinterpret_cast<NativeMemory*>(mapping);
    const auto status = self.Step();
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    EXPECT_LE(offset + length, self.bytes.size());
    if (operation == AMDF_HOST_CACHE_OPERATION_FLUSH) {
      ++self.flushes;
      self.publication_thread = std::this_thread::get_id();
    }
    return AMDF_STATUS_OK;
  }
  static amdf_status_t AMDF_CALL Unmap(amdf_host_mapping_t* mapping) {
    auto& self = *reinterpret_cast<NativeMemory*>(mapping);
    EXPECT_EQ(self.mappings, 1u);
    --self.mappings;
    return AMDF_STATUS_OK;
  }
  static amdf_status_t AMDF_CALL
  Destroy(amdf_memory_t* memory, amdf_memory_release_info_t* out_release_info) {
    if (out_release_info) {
      *out_release_info = {};
    }
    auto& self = *reinterpret_cast<NativeMemory*>(memory);
    self.destruction_thread = std::this_thread::get_id();
    if (self.cleanup.entered) {
      self.cleanup.entered->release();
      self.cleanup.resume->acquire();
    }
    EXPECT_EQ(self.mappings, 0u);
    EXPECT_EQ(self.allocations, 1u);
    --self.allocations;
    self.bytes.clear();
    return AMDF_STATUS_OK;
  }
};

struct FailingAllocator {
  // One-based allocation ordinal to reject.
  size_t fail_at;
  // Number of attempted allocations.
  size_t calls = 0;
  // Live host ownership, independent of the native-memory dependency.
  std::set<void*> live;

  static iree_status_t Control(void* data, iree_allocator_command_t command,
                               const void* parameters, void** pointer) {
    auto& self = *static_cast<FailingAllocator*>(data);
    if (command == IREE_ALLOCATOR_COMMAND_FREE) {
      EXPECT_EQ(self.live.erase(*pointer), 1u);
    } else if (++self.calls == self.fail_at) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED);
    }
    const auto system = iree_allocator_system();
    iree_status_t status =
        system.ctl(system.self, command, parameters, pointer);
    if (iree_status_is_ok(status) && command != IREE_ALLOCATOR_COMMAND_FREE) {
      self.live.insert(*pointer);
    }
    return status;
  }
};

class ExecutableTest : public ::testing::TestWithParam<
                           std::tuple<size_t, amdf_queue_command_type_t>> {
 protected:
  bool UsesAql() const {
    return std::get<1>(GetParam()) == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL;
  }
  void SetUp() override {
    iree_hal_amd_gpu_source_context_registry_initialize(iree_allocator_system(),
                                                        &feedback_.sources);
    const auto& file =
        iree_hal_amd_gpu_hip_images_create()[std::get<0>(GetParam())];
    bytes_.assign(file.data, file.data + file.size);
    RecordProperty("target", file.name);
    auto* source = testing::ByteSequence::Create(
        iree_make_const_byte_span(bytes_.data(), bytes_.size()), 0);
    IREE_ASSERT_OK(iree_hal_amd_gpu_hsaco_image_initialize(
        source, iree_allocator_system(), &image_));
    iree_byte_sequence_release(source);
    target_ = image_.target;
    if (!UsesAql() && target_.version.major < 11) {
      GTEST_SKIP() << "The PM4 launch encoder does not yet admit this ISA";
    }
    if (target_.kind == IREE_HAL_AMD_GPU_TARGET_KIND_GENERIC) {
      const auto physical =
          target_.version.major == 9
              ? (target_.version.minor == 4 ? IREE_SV("gfx942")
                                            : IREE_SV("gfx900"))
          : target_.version.major == 10
              ? (target_.version.minor == 1 ? IREE_SV("gfx1010")
                                            : IREE_SV("gfx1030"))
          : target_.version.major == 11 ? IREE_SV("gfx1100")
          : target_.version.minor == 5  ? IREE_SV("gfx1250")
                                        : IREE_SV("gfx1201");
      IREE_ASSERT_OK(iree_hal_amd_gpu_target_identity_parse_artifact_key(
          physical, &target_));
    }
    native_families_[1].command_type = std::get<1>(GetParam());
    context_.api = &native_.api;
    context_.families = native_families_;
    context_.gpu = &gpu_;
    context_.device = reinterpret_cast<amdf_device_t*>(this);
    // Only identity is borrowed from the parent. These tests never invoke a
    // device method or pretend to qualify public queue execution.
    family_.device = reinterpret_cast<iree_hal_device_t*>(this);
    family_.ordinal = 3;
    family_spec_.role_flags = IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH |
                              IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_ATOMIC;
    family_spec_.atomic_capabilities.operations = {
        IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL,
        IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL,
        IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL,
        IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL};
    family_.spec = &family_spec_;
    family_.memory.domain = this;
    family_.memory.queue_scope_id = 4;
    access_.device = reinterpret_cast<amdf_device_t*>(this);
    access_.requirements.access = AMDF_MEMORY_ACCESS_READ |
                                  AMDF_MEMORY_ACCESS_WRITE |
                                  AMDF_MEMORY_ACCESS_EXECUTE;
    memory_.scope = native_.scope();
    memory_.profile.memory_class = AMDF_MEMORY_CLASS_LOCAL;
    memory_.profile.roles =
        AMDF_MEMORY_PROFILE_ROLE_CREATE | AMDF_MEMORY_PROFILE_ROLE_HOST_MAP;
    memory_.profile.allocation.byte_length_granularity = 4096;
    memory_.profile.allocation.minimum_alignment = 4096;
    memory_.profile.allocation.maximum_byte_length = UINT64_MAX;
    memory_.access_count = 1;
    memory_.accesses = &access_;
    memory_.required_flags =
        AMDF_MEMORY_FLAG_DEVICE_LOCAL | AMDF_MEMORY_FLAG_HOST_VISIBLE;
    memory_.host_access =
        AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE;
    options_ = {
        .target = &target_,
        .native_family_ordinal = 1,
        .memory = &memory_,
        .code_publication_timeout = iree_infinite_timeout(),
        .placement = {IREE_HAL_POOL_PLACEMENT_REQUIRED, 17},
    };
    IREE_ASSERT_OK(iree_allocator_malloc(iree_allocator_system(),
                                         sizeof(*fabric_),
                                         reinterpret_cast<void**>(&fabric_)));
    iree_atomic_ref_count_init(&fabric_->ref_count);
    iree_slim_mutex_initialize(&fabric_->allocation_mutex);
    fabric_->host_allocator = iree_allocator_system();
    context_.fabric = fabric_;
    IREE_ASSERT_OK(
        iree_hal_amd_gpu_context_prepare_memory(&context_, UINT32_MAX));
    ASSERT_NO_FATAL_FAILURE(InitializePublisher());
  }
  void TearDown() override {
    iree_hal_executable_release(executable_);
    EXPECT_EQ(iree_hal_amd_gpu_code_queue_free(options_.code_queue),
              AMDF_STATUS_OK);
    iree_hal_amd_gpu_context_deinitialize_memory(&context_);
    iree_async_event_native_deinitialize(&context_.kernel_event);
    iree_hal_amd_fabric_release(fabric_);
    iree_hal_amd_gpu_source_context_registry_deinitialize(&feedback_.sources);
    EXPECT_EQ(native_.mappings, 0u);
    EXPECT_EQ(native_.allocations, 0u);
    EXPECT_EQ(publication_memory_.mappings, 0u);
    EXPECT_EQ(publication_memory_.allocations, 0u);
    iree_hal_amd_gpu_image_deinitialize(&image_);
  }
  void InitializePublisher() {
    // One supported native cache protocol serves the loader dependency.
    // Artifact-family cases exercise placement/reflection, not ISA execution.
    context_.target_info.gfx_ip.major = 11;
    native_families_[0].command_type = AMDF_QUEUE_COMMAND_TYPE_GPU_PM4;
    gpu_.kernel_queue_create =
        [](amdf_device_t* device,
           const amdf_gpu_kernel_queue_create_info_t* info,
           amdf_kernel_queue_t** out_queue) {
          EXPECT_EQ(info->queue_family_ordinal, 0u);
          *out_queue = reinterpret_cast<amdf_kernel_queue_t*>(device);
          return AMDF_STATUS_OK;
        };
    native_.api.kernel_queue_query_info = [](amdf_kernel_queue_t* queue,
                                             amdf_kernel_queue_info_t* info) {
      auto* self = reinterpret_cast<ExecutableTest*>(queue);
      info->maximum_pending_submission_count = 1;
      info->notification_types = UINT64_C(1)
                                 << self->context_.kernel_notification.type;
      return AMDF_STATUS_OK;
    };
    gpu_.kernel_queue_submit =
        [](amdf_kernel_queue_t* queue,
           const amdf_gpu_kernel_queue_submission_info_t* info,
           uint64_t* out_point) {
          auto* self = reinterpret_cast<ExecutableTest*>(queue);
          EXPECT_EQ(info->command_count, 1u);
          const auto& command = info->commands[0];
          const auto& memory = *reinterpret_cast<NativeMemory*>(command.memory);
          const auto* words = reinterpret_cast<const uint32_t*>(
              memory.bytes.data() + command.byte_offset);
          EXPECT_EQ(command.byte_length, 32u);
          EXPECT_EQ(words[0], 0xc0065800u);
          EXPECT_NE(words[7] & 1u, 0u);
          EXPECT_GT(self->native_.flushes, 0u);
          *out_point = ++self->published_;
          return AMDF_STATUS_OK;
        };
    native_.api.kernel_queue_request_notification =
        [](amdf_kernel_queue_t*, uint64_t, const amdf_native_event_t*) {
          return AMDF_STATUS_OK;
        };
    native_.api.kernel_queue_refresh_status =
        [](amdf_kernel_queue_t* queue, amdf_kernel_queue_status_t* info) {
          info->retired_submission =
              reinterpret_cast<ExecutableTest*>(queue)->published_;
          return AMDF_STATUS_OK;
        };
    native_.api.kernel_queue_wait = [](amdf_kernel_queue_t* queue,
                                       uint64_t point, uint64_t, uint64_t) {
      EXPECT_LE(point, reinterpret_cast<ExecutableTest*>(queue)->published_);
      return AMDF_STATUS_OK;
    };
    native_.api.kernel_queue_destroy = [](amdf_kernel_queue_t*) {
      return AMDF_STATUS_OK;
    };
    IREE_ASSERT_OK(iree_async_event_native_initialize(&context_.kernel_event));
    context_.kernel_notification =
        iree_hal_amd_fabric_event_native_handle(&context_.kernel_event);
    auto control = memory_;
    publication_memory_.device_address = UINT64_C(0x1300000000);
    control.scope = publication_memory_.scope();
    IREE_ASSERT_OK(iree_hal_amd_gpu_code_queue_allocate(
        &context_, 0, AMDF_QUEUE_PUBLICATION_MODE_KERNEL, &control,
        iree_allocator_system(), &options_.code_queue));
  }
  void Release() {
    iree_hal_executable_release(executable_);
    executable_ = nullptr;
    iree_hal_amd_gpu_context_join_memory(&context_);
  }
  iree_status_t Load(iree_allocator_t allocator = iree_allocator_system()) {
    iree_hal_executable_load_params_t params;
    iree_hal_executable_load_params_initialize(&params);
    params.executable_data =
        iree_make_const_byte_span(bytes_.data(), bytes_.size());
    return iree_hal_amd_gpu_executable_create(&family_, &context_, &options_,
                                              &params, allocator, &executable_);
  }
  iree_hal_executable_global_t Global(const char* name) {
    bool found = false;
    iree_hal_executable_global_t global;
    IREE_CHECK_OK(iree_hal_executable_try_lookup_global_by_name(
        executable_, iree_make_cstring_view(name), &found, &global));
    EXPECT_TRUE(found);
    return global;
  }
  void RenameConfiguration(const char* name) {
    constexpr char source[] = "image_runtime_config";
    size_t replacements = 0;
    auto cursor = bytes_.begin();
    while ((cursor = std::search(cursor, bytes_.end(), std::begin(source),
                                 std::end(source))) != bytes_.end()) {
      std::fill_n(cursor, sizeof(source), uint8_t{0});
      std::memcpy(&*cursor, name, std::strlen(name));
      cursor += sizeof(source);
      ++replacements;
    }
    ASSERT_GT(replacements, 0u);
  }
  // Leaves the descriptors of the kernels as the only exported data symbols, as
  // in a module of kernels without global variables.
  void HideGlobals() {
    uint8_t* file = bytes_.data();
    const uint8_t* sections = file + iree_unaligned_load_le_u64(file + 40);
    const uint16_t stride = iree_unaligned_load_le_u16(file + 58);
    const uint16_t count = iree_unaligned_load_le_u16(file + 60);
    size_t hidden = 0;
    for (uint16_t i = 0; i < count; ++i) {
      const uint8_t* section = sections + i * stride;
      if (iree_unaligned_load_le_u32(section + 4) != 11) {  // SHT_DYNSYM
        continue;
      }
      const uint32_t link = iree_unaligned_load_le_u32(section + 40);
      const char* names = reinterpret_cast<const char*>(
          file + iree_unaligned_load_le_u64(sections + link * stride + 24));
      uint8_t* symbols = file + iree_unaligned_load_le_u64(section + 24);
      const uint64_t length = iree_unaligned_load_le_u64(section + 32);
      for (uint64_t offset = 0; offset < length; offset += 24) {
        uint8_t* symbol = symbols + offset;
        const std::string_view name =
            names + iree_unaligned_load_le_u32(symbol);
        if ((symbol[4] & 15) == 1 && !name.ends_with(".kd")) {  // STT_OBJECT
          symbol[4] &= 15;                                      // STB_LOCAL
          ++hidden;
        }
      }
    }
    ASSERT_GT(hidden, 0u);
  }
  // Real fabric allocation domain shared by this fixture's native backings.
  iree_hal_amd_fabric_t* fabric_ = nullptr;
  // Real compiler-produced artifact borrowed only for each load call.
  std::vector<uint8_t> bytes_;
  // Independent parse supplies fixture expectations and physical target.
  iree_hal_amd_gpu_image_t image_ = {};
  // Qualified physical identity for this test's selected artifact.
  iree_hal_amd_gpu_target_identity_t target_ = {};
  // Native allocation/mapping dependency with explicit failure points.
  NativeMemory native_;
  // Independent native backing for the cold publisher's command storage.
  NativeMemory publication_memory_;
  // Native queue dependency; image loading and publication remain real.
  amdf_gpu_api_t gpu_ = {};
  // Native points completed by the synchronous queue dependency.
  uint64_t published_ = 0;
  // Parent native owner, borrowed without executable ownership cycles.
  iree_hal_amd_gpu_context_t context_ = {};
  // Selected native protocol family differs from the HAL family ordinal.
  amdf_queue_family_info_t native_families_[2] = {};
  // Sealed-group identity and exact family selected by the parent.
  iree_hal_queue_family_t family_ = {};
  // Queue execution capabilities independent of native memory qualification.
  iree_hal_queue_family_spec_t family_spec_ = {};
  // Qualified native access for the executable's physical device.
  amdf_memory_device_access_t access_ = {};
  // Explicit backing policy; no implicit allocator or pool.
  iree_hal_amd_fabric_memory_options_t memory_ = {};
  // Call-only construction arguments.
  iree_hal_amd_gpu_executable_options_t options_ = {};
  // Device-owned feedback metadata surviving individual image releases.
  iree_hal_amd_gpu_feedback_t feedback_ = {};
  // Owning HAL resource reference.
  iree_hal_executable_t* executable_ = nullptr;
};

TEST_P(ExecutableTest, OwnsArtifactAndReflectsPreparedFunctions) {
  IREE_ASSERT_OK(Load());
  EXPECT_EQ(native_.flushes, 1u);
  EXPECT_EQ(published_, 1u);
  EXPECT_EQ(native_.allocation_thread, std::this_thread::get_id());
  std::vector<uint64_t> descriptors;
  for (size_t i = 0; i < image_.metadata.kernel_count; ++i) {
    descriptors.push_back(UINT64_C(0x1200000000) +
                          image_.kernels[i].descriptor_offset);
  }
  std::fill(bytes_.begin(), bytes_.end(), 0xa5);
  iree_hal_amd_gpu_image_deinitialize(&image_);
  EXPECT_EQ(iree_hal_executable_queue_family(executable_), &family_);
  EXPECT_EQ(iree_hal_executable_function_count(executable_), 6u);
  iree_hal_executable_function_t unreachable;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      iree_hal_executable_lookup_function_by_name(
          executable_, IREE_SV("image_unreachable"), &unreachable));
  for (auto name :
       {"image_transform", "image_increment", "image_accumulate",
        "image_counts", "image_geometry", "image_dispatch_packet"}) {
    iree_hal_executable_function_t token;
    IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
        executable_, iree_make_cstring_view(name), &token));
    iree_hal_executable_function_info_t info;
    IREE_ASSERT_OK(
        iree_hal_executable_function_info(executable_, token, &info));
    EXPECT_TRUE(
        iree_string_view_equal(info.name, iree_make_cstring_view(name)));
    const bool count_producer = std::strcmp(name, "image_counts") == 0;
    const bool geometry_consumer = std::strcmp(name, "image_geometry") == 0;
    const bool packet_consumer =
        std::strcmp(name, "image_dispatch_packet") == 0;
    EXPECT_EQ(info.binding_count, count_producer ? 2u : 1u);
    EXPECT_EQ(info.constant_byte_length, count_producer ? 0u : 4u);
    EXPECT_EQ(info.parameter_count, 2u);
    iree_hal_executable_function_parameter_t parameters[2];
    IREE_ASSERT_OK(iree_hal_executable_function_parameters(executable_, token,
                                                           2, parameters));
    EXPECT_EQ(parameters[0].native_abi_offset, 0u);
    EXPECT_EQ(parameters[1].native_abi_offset, 8u);
    const iree_hal_amd_gpu_function_t* base = nullptr;
    if (UsesAql()) {
      const iree_hal_amd_gpu_aql_function_t* function = nullptr;
      IREE_ASSERT_OK(iree_hal_amd_gpu_executable_lookup_aql_for_queue(
          executable_, token, 0, &function));
      EXPECT_EQ(reinterpret_cast<uintptr_t>(function) & 31u, 0u);
      EXPECT_EQ(function->kernel_object, descriptors[token.value]);
      base = &function->base;
    } else {
      const iree_hal_amd_gpu_pm4_function_t* function = nullptr;
      IREE_ASSERT_OK(iree_hal_amd_gpu_executable_lookup_pm4(executable_, token,
                                                            &function));
      EXPECT_EQ(reinterpret_cast<uintptr_t>(function) & 63u, 0u);
      EXPECT_EQ(function->launch.requirements,
                packet_consumer
                    ? IREE_HAL_AMD_GPU_PM4_LAUNCH_REQUIREMENT_DISPATCH_POINTER
                    : 0u);
      EXPECT_EQ(function->packet_kernel_object != 0, packet_consumer);
      base = &function->base;
    }
    EXPECT_EQ(base->kernarg->alignment, 16u);
    EXPECT_EQ(base->kernarg->native_byte_length, count_producer ? 16u : 12u);
    if (geometry_consumer) {
      EXPECT_GT(base->kernarg->byte_length, base->kernarg->native_byte_length);
      EXPECT_EQ(base->kernarg->grid.end, 0u);
      EXPECT_NE(base->kernarg->grid.axes[0], 0u);
    } else {
      EXPECT_EQ(base->kernarg->byte_length, count_producer ? 16u : 12u);
    }
  }
}

TEST_P(ExecutableTest, NativePacketAbiUsesProtocolSpecificImageBacking) {
  IREE_ASSERT_OK(Load());
  if (UsesAql()) {
    // The descriptor operand points into the image actually uploaded. AQL
    // functions keep their native property bits and a compact 32-byte stride.
    const iree_hal_amd_gpu_aql_function_t* first = nullptr;
    for (uint32_t i = 0; i < image_.metadata.kernel_count; ++i) {
      const iree_hal_amd_gpu_aql_function_t* function = nullptr;
      IREE_ASSERT_OK(iree_hal_amd_gpu_executable_lookup_aql_for_queue(
          executable_, iree_hal_executable_function_from_index(i), 0,
          &function));
      if (!i) {
        first = function;
      }
      EXPECT_EQ(function, first + i);
      const uint64_t offset = image_.kernels[i].descriptor_offset;
      EXPECT_EQ(function->kernel_object, UINT64_C(0x1200000000) + offset);
      EXPECT_EQ(function->code_properties,
                iree_unaligned_load_le_u16(native_.bytes.data() + offset + 56));
    }
    EXPECT_EQ(native_.allocations, 1u);
    return;
  }
  const iree_hal_amd_gpu_pm4_function_t* first = nullptr;
  for (uint32_t i = 0; i < image_.metadata.kernel_count; ++i) {
    const iree_hal_amd_gpu_pm4_function_t* function = nullptr;
    IREE_ASSERT_OK(iree_hal_amd_gpu_executable_lookup_pm4(
        executable_, iree_hal_executable_function_from_index(i), &function));
    if (!i) {
      first = function;
    }
    EXPECT_EQ(function, first + i);
    const auto& kernel = image_.kernels[i];
    const uint64_t object =
        (kernel.code_properties & 2u)
            ? UINT64_C(0x1200000000) + kernel.descriptor_offset
            : 0;
    EXPECT_EQ(function->packet_kernel_object, object);
  }
  EXPECT_EQ(native_.allocations, 1u);
}

TEST_P(ExecutableTest, GlobalsPreserveRelocationsPermissionsAndBorrowIdentity) {
  IREE_ASSERT_OK(Load());
  const auto global = Global("image_value");
  iree_hal_buffer_t* value = nullptr;
  IREE_ASSERT_OK(
      iree_hal_executable_global_buffer(executable_, global, &value));
  iree_hal_buffer_t* same = nullptr;
  IREE_ASSERT_OK(iree_hal_executable_global_buffer(executable_, global, &same));
  EXPECT_EQ(same, value);
  EXPECT_EQ(iree_hal_buffer_byte_length(value), 4u);
  const auto memory = iree_hal_buffer_memory_view(value);
  const auto& layout = memory.contract->binding_layout;
  EXPECT_EQ(layout.byte_length,
            layout.binding_count * sizeof(iree_hal_buffer_native_binding_t) +
                sizeof(iree_hal_amd_fabric_memory_binding_facts_t));
  const auto* facts =
      reinterpret_cast<const iree_hal_amd_fabric_memory_binding_facts_t*>(
          memory.bindings + layout.binding_count);
  EXPECT_EQ(facts->memory->handle, reinterpret_cast<amdf_memory_t*>(&native_));
  EXPECT_EQ(facts->scope_facts[family_.memory.queue_scope_id].access_ordinal,
            0u);
  EXPECT_EQ(facts->memory->contents.data + memory.offset,
            native_.bytes.data() + value->memory.binding_offset);
  iree_hal_buffer_mapping_t mapping;
  IREE_ASSERT_OK(iree_hal_buffer_map_range(value, IREE_HAL_MAPPING_MODE_SCOPED,
                                           IREE_HAL_MEMORY_ACCESS_READ, 0, 0, 4,
                                           &mapping));
  EXPECT_EQ(iree_unaligned_load_le_u32(mapping.contents.data), 19u);
  IREE_ASSERT_OK(iree_hal_buffer_unmap_range(&mapping));
  iree_hal_buffer_t* pointer = nullptr;
  IREE_ASSERT_OK(iree_hal_executable_global_buffer(
      executable_, Global("image_pointer"), &pointer));
  IREE_ASSERT_OK(iree_hal_buffer_map_range(
      pointer, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_READ, 0, 0,
      8, &mapping));
  EXPECT_EQ(iree_unaligned_load_le_u64(mapping.contents.data),
            UINT64_C(0x1200000000) + value->memory.binding_offset);
  IREE_ASSERT_OK(iree_hal_buffer_unmap_range(&mapping));
  const auto* descriptor = iree_hal_amd_gpu_image_find_symbol(
      &image_, image_.metadata.kernels[0].symbol_name);
  ASSERT_NE(descriptor, nullptr);
  ASSERT_EQ(descriptor->access, IREE_HAL_AMD_GPU_IMAGE_ACCESS_READ);
  bool found = false;
  iree_hal_executable_global_t descriptor_token;
  IREE_ASSERT_OK(iree_hal_executable_try_lookup_global_by_name(
      executable_, descriptor->name, &found, &descriptor_token));
  ASSERT_TRUE(found);
  iree_hal_buffer_t* read_only = nullptr;
  IREE_ASSERT_OK(iree_hal_executable_global_buffer(
      executable_, descriptor_token, &read_only));
  EXPECT_EQ(read_only->memory.contract->host.access,
            IREE_HAL_MEMORY_ACCESS_READ);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_PERMISSION_DENIED,
                        iree_hal_buffer_map_range(
                            read_only, IREE_HAL_MAPPING_MODE_SCOPED,
                            IREE_HAL_MEMORY_ACCESS_WRITE, 0, 0, 4, &mapping));
  EXPECT_NE(value->memory.contract, read_only->memory.contract);
  EXPECT_EQ(value->memory.contract, pointer->memory.contract);
  EXPECT_EQ(value->memory.contract->placement.mode,
            IREE_HAL_POOL_PLACEMENT_REQUIRED);
  EXPECT_EQ(value->memory.contract->placement.node, 17u);
  EXPECT_EQ(value->memory.contract->domain, family_.memory.domain);
  IREE_EXPECT_OK(iree_hal_buffer_validate_family_usage(
      value, &family_, IREE_HAL_BUFFER_USAGE_STORAGE_READ));
  auto excluded_family = family_;
  excluded_family.memory.queue_scope_id = 2;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_PERMISSION_DENIED,
      iree_hal_buffer_validate_family_usage(
          value, &excluded_family, IREE_HAL_BUFFER_USAGE_STORAGE_READ));
}

TEST_P(ExecutableTest, HostMappingPermissionsStayWithinTheNativeView) {
  memory_.host_access = AMDF_MEMORY_MAP_FLAG_WRITE;
  IREE_ASSERT_OK(Load());
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_executable_global_buffer(
      executable_, Global("image_value"), &buffer));
  EXPECT_EQ(buffer->memory.contract->host.access, IREE_HAL_MEMORY_ACCESS_WRITE);
  iree_hal_buffer_mapping_t mapping;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_PERMISSION_DENIED,
                        iree_hal_buffer_map_range(
                            buffer, IREE_HAL_MAPPING_MODE_SCOPED,
                            IREE_HAL_MEMORY_ACCESS_READ, 0, 0, 4, &mapping));
}

TEST_P(ExecutableTest, GlobalsCaptureExactShaderAndHostAtomicPairs) {
  const auto transactions = AMDF_ATOMIC_OPERATION_LOAD |
                            AMDF_ATOMIC_OPERATION_STORE |
                            AMDF_ATOMIC_OPERATION_COMPARE_EXCHANGE;
  native_.program_atomics = {transactions, transactions, 0, 0,
                             transactions, transactions};
  native_.host_features = AMDF_HOST_MAPPING_FEATURE_ATOMIC_ACCESS;
  IREE_ASSERT_OK(Load());
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_executable_global_buffer(
      executable_, Global("image_value"), &buffer));
  const iree_hal_memory_scope_t host = {this, 1};
  const iree_hal_memory_scope_t queue = {this, family_.memory.queue_scope_id};
  const iree_hal_memory_scope_t program = {this, queue.id + 1};
  const auto table = iree_hal_buffer_transition_table(buffer);
  const auto pair = [&](iree_hal_memory_scope_t producer,
                        iree_hal_memory_scope_t consumer) {
    iree_hal_memory_transition_pair_t prepared;
    IREE_CHECK_OK(iree_hal_memory_transition_prepare_pair(
        table, producer, consumer, IREE_HAL_MEMORY_TRANSITION_RELEASE,
        &prepared));
    return iree_hal_memory_transition_query_info(table, prepared);
  };
  const uint32_t calls = native_.calls;
  for (auto site : {queue, program}) {
    const auto available =
        iree_hal_buffer_query_atomic_operations(buffer, site);
    EXPECT_EQ(available.device_scope_32, IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL);
    EXPECT_EQ(available.device_scope_64, IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL);
    EXPECT_EQ(available.system_scope_32, IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL);
    EXPECT_EQ(available.system_scope_64, IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL);
    for (auto peer : {queue, program}) {
      const auto info = pair(site, peer);
      EXPECT_EQ(info.producer_atomics.device_scope_32,
                IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL);
      EXPECT_EQ(info.consumer_atomics.device_scope_64,
                IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL);
      EXPECT_EQ(info.producer_atomics.system_scope_64,
                IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL);
      EXPECT_EQ(info.consumer_atomics.system_scope_32,
                IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL);
    }
    const auto to_host = pair(site, host);
    const auto from_host = pair(host, site);
    EXPECT_EQ(to_host.producer_atomics.system_scope_32,
              IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL);
    EXPECT_EQ(to_host.consumer_atomics.system_scope_32,
              IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT |
                  IREE_HAL_ATOMIC_OPERATION_FLAG_STORE);
    EXPECT_EQ(from_host.producer_atomics.system_scope_64,
              IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT |
                  IREE_HAL_ATOMIC_OPERATION_FLAG_STORE);
    EXPECT_EQ(from_host.consumer_atomics.system_scope_64,
              IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL);
    EXPECT_EQ(to_host.producer_atomics.device_scope_32, 0u);
    EXPECT_EQ(from_host.consumer_atomics.device_scope_64, 0u);
  }
  const auto cpu = pair(host, host);
  EXPECT_EQ(cpu.producer_atomics.system_scope_32,
            IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL);
  EXPECT_EQ(cpu.consumer_atomics.system_scope_64,
            IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL);
  EXPECT_EQ(native_.calls, calls);
  EXPECT_TRUE(iree_hal_atomic_operation_capabilities_is_empty(
      iree_hal_buffer_query_zero_compute_atomic_operations(buffer, queue)));
}

TEST_P(ExecutableTest, CapturesExportClassesAndPreservesGlobalRange) {
  iree_hal_external_storage_class_t storage_class = {
      .type = IREE_HAL_EXTERNAL_STORAGE_TYPE_HOST_POINTER,
  };
  const auto requested_class = storage_class;
  memory_.exports = {1, &storage_class};
  IREE_ASSERT_OK(Load());
  storage_class = {};
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_executable_global_buffer(
      executable_, Global("image_value"), &buffer));
  iree_hal_external_storage_t storage;
  iree_hal_buffer_range_t range;
  IREE_ASSERT_OK(iree_hal_buffer_export(
      buffer, iree_hal_make_buffer_range(0, IREE_HAL_WHOLE_BUFFER),
      requested_class, &storage, &range));
  EXPECT_EQ(storage.payload.host_pointer, native_.bytes.data());
  EXPECT_EQ(storage.byte_length, native_.bytes.size());
  EXPECT_EQ(range.byte_offset, buffer->memory.binding_offset);
  EXPECT_EQ(range.byte_length, 4u);
  EXPECT_EQ(iree_unaligned_load_le_u32(
                static_cast<uint8_t*>(storage.payload.host_pointer) +
                range.byte_offset),
            19u);
  iree_hal_external_storage_release(&storage);
}

TEST_P(ExecutableTest, InvalidTokensCannotSelectImageStorage) {
  IREE_ASSERT_OK(Load());
  const auto invalid = iree_hal_executable_function_from_value(UINT64_MAX);
  if (UsesAql()) {
    const iree_hal_amd_gpu_aql_function_t* function = nullptr;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                          iree_hal_amd_gpu_executable_lookup_aql_for_queue(
                              executable_, invalid, 0, &function));
    EXPECT_EQ(function, nullptr);
  } else {
    const iree_hal_amd_gpu_pm4_function_t* function = nullptr;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                          iree_hal_amd_gpu_executable_lookup_pm4(
                              executable_, invalid, &function));
    EXPECT_EQ(function, nullptr);
  }
  iree_hal_executable_global_info_t info;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_hal_executable_global_info(
          executable_, iree_hal_executable_global_from_value(UINT64_MAX),
          &info));
  bool found = true;
  iree_hal_executable_global_t global;
  IREE_ASSERT_OK(iree_hal_executable_try_lookup_global_by_name(
      executable_, IREE_SV("absent"), &found, &global));
  EXPECT_FALSE(found);
  EXPECT_FALSE(iree_hal_executable_global_is_valid(global));
}

TEST_P(ExecutableTest, ConcurrentGlobalQueriesPublishOneOwnedView) {
  IREE_ASSERT_OK(Load());
  const auto token = Global("image_zero");
  std::vector<iree_hal_buffer_t*> buffers(16);
  std::vector<std::thread> threads;
  for (size_t i = 0; i < buffers.size(); ++i) {
    threads.emplace_back([&, i] {
      IREE_EXPECT_OK(
          iree_hal_executable_global_buffer(executable_, token, &buffers[i]));
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  ASSERT_NE(buffers[0], nullptr);
  for (auto* buffer : buffers) {
    EXPECT_EQ(buffer, buffers[0]);
  }
}

TEST_P(ExecutableTest, WriteBackHostMappingDoesNotInventCoherence) {
  native_.access_flags = 0;
  IREE_ASSERT_OK(Load());
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_executable_global_buffer(
      executable_, Global("image_value"), &buffer));
  EXPECT_FALSE(iree_any_bit_set(iree_hal_buffer_memory_type(buffer),
                                IREE_HAL_MEMORY_TYPE_HOST_COHERENT));
}

TEST_P(ExecutableTest, RejectsWrongTargetBeforeAllocatingNativeStorage) {
  const auto wrong_target =
      target_.version.major == 9 ? IREE_SV("gfx1100") : IREE_SV("gfx942");
  IREE_ASSERT_OK(iree_hal_amd_gpu_target_identity_parse_artifact_key(
      wrong_target, &target_));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INCOMPATIBLE, Load());
  EXPECT_EQ(executable_, nullptr);
  EXPECT_EQ(native_.calls, 0u);
}

TEST_P(ExecutableTest, Gfx1250RevisionMustQualifyTheWholeImage) {
  // Test machine-only admission with a real linked image. The test controls
  // native allocation and never dispatches these modified code objects.
  std::string_view elf(reinterpret_cast<const char*>(bytes_.data()),
                       bytes_.size());
  for (size_t i = elf.find("amdhsa.target"); i != elf.npos;
       i = elf.find("amdhsa.target", i + 1)) {
    bytes_[i] = '_';
  }
  std::vector<size_t> revisions;
  for (size_t i = 0; i < image_.metadata.kernel_count; ++i) {
    const auto revision = image_.metadata.kernels[i].gfx1250_revision;
    if (!iree_string_view_is_empty(revision)) {
      // The decoded strings borrow the contiguous input in bytes_.
      ASSERT_EQ(revision.size, 2u);
      revisions.push_back(revision.data - elf.data());
      std::memcpy(&bytes_[revisions.back()], "B0", 2);
    }
  }

  // A strict machine cannot run on B0 even if every kernel claims B0.
  iree_unaligned_store_le_u32(bytes_.data() + 48, 0x0eb);
  IREE_ASSERT_OK(iree_hal_amd_gpu_target_identity_parse_artifact_key(
      IREE_SV("gfx1250"), &target_));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INCOMPATIBLE, Load());
  ASSERT_EQ(executable_, nullptr);
  EXPECT_EQ(native_.calls, 0u);

  // Older HIP compilers annotate all kernels. A base machine qualifies for
  // A0 only with a complete set of matching annotations.
  iree_unaligned_store_le_u32(bytes_.data() + 48, 0x049);
  IREE_ASSERT_OK(iree_hal_amd_gpu_target_identity_parse_artifact_key(
      IREE_SV("gfx1250-strict"), &target_));
  for (size_t offset : revisions) {
    std::memcpy(&bytes_[offset], "A0", 2);
  }
  if (!revisions.empty() && revisions.size() == image_.metadata.kernel_count) {
    IREE_ASSERT_OK(Load());
    Release();
    const size_t key = elf.rfind(".gfx1250_revision", revisions.front());
    ASSERT_NE(key, elf.npos);
    bytes_[key] = '_';
  }
  const uint32_t calls = native_.calls;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INCOMPATIBLE, Load());
  EXPECT_EQ(executable_, nullptr);
  EXPECT_EQ(native_.calls, calls);
}

TEST_P(ExecutableTest, RuntimeConfigurationRequiresProvisionedServices) {
  const auto original = bytes_;
  for (const char* name :
       {"iree_asan_config", "iree_tsan_config", "iree_feedback_config"}) {
    SCOPED_TRACE(name);
    bytes_ = original;
    RenameConfiguration(name);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Load());
    EXPECT_EQ(executable_, nullptr);
    EXPECT_EQ(native_.calls, 0u);
  }
}

TEST_P(ExecutableTest, SanitizerProvisioningDoesNotSerializeOrdinaryFunctions) {
  iree_hal_amd_gpu_tsan_registry_t registry = {.provisioned_count = 2};
  options_.tsan = &registry;
  options_.feedback = &feedback_;
  IREE_ASSERT_OK(Load());
  EXPECT_EQ(native_.allocations, 1u);
  EXPECT_EQ(iree_hal_amd_gpu_executable_queue_image_addresses(executable_),
            nullptr);
  iree_hal_executable_function_t token;
  IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
      executable_, IREE_SV("image_transform"), &token));
  if (UsesAql()) {
    const iree_hal_amd_gpu_aql_function_t* first = nullptr;
    const iree_hal_amd_gpu_aql_function_t* second = nullptr;
    IREE_ASSERT_OK(iree_hal_amd_gpu_executable_lookup_aql_for_queue(
        executable_, token, 0, &first));
    IREE_ASSERT_OK(iree_hal_amd_gpu_executable_lookup_aql_for_queue(
        executable_, token, 1, &second));
    EXPECT_EQ(first, second);
    EXPECT_FALSE(first->uses_feedback);
  } else {
    const iree_hal_amd_gpu_pm4_function_t* function = nullptr;
    IREE_ASSERT_OK(iree_hal_amd_gpu_executable_lookup_pm4_for_queue(
        executable_, token, 1, &function));
    EXPECT_EQ(function->launch.requirements &
                  IREE_HAL_AMD_GPU_PM4_LAUNCH_REQUIREMENT_TSAN,
              0u);
    EXPECT_FALSE(function->launch.uses_feedback);
  }
}

TEST_P(ExecutableTest,
       RejectsOversizedTsanConfigurationBeforeNativeAllocation) {
  const auto* symbol = iree_hal_amd_gpu_image_find_symbol(
      &image_, IREE_SV("image_runtime_config"));
  ASSERT_NE(symbol, nullptr);
  ASSERT_GT(symbol->length, sizeof(iree_hal_amd_gpu_tsan_config_t));
  RenameConfiguration("iree_tsan_config");
  iree_hal_amd_gpu_tsan_registry_t registry = {.provisioned_count = 1};
  options_.tsan = &registry;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Load());
  EXPECT_EQ(executable_, nullptr);
  EXPECT_EQ(native_.calls, 0u);
}

TEST_P(ExecutableTest, PublishesSharedFeedbackWithRetainedSourceIdentity) {
  RenameConfiguration("iree_feedback_config");
  feedback_.config.record_length = sizeof(feedback_.config);
  feedback_.config.flags = 1;
  feedback_.config.channel_base = 0x1201000000;
  feedback_.config.notify_signal = 0x1201000040;
  options_.feedback = &feedback_;
  for (uint64_t identity = 1; identity <= 2; ++identity) {
    IREE_ASSERT_OK(Load());
    iree_hal_executable_function_t token;
    IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
        executable_, IREE_SV("image_transform"), &token));
    if (UsesAql()) {
      const iree_hal_amd_gpu_aql_function_t* function = nullptr;
      IREE_ASSERT_OK(iree_hal_amd_gpu_executable_lookup_aql_for_queue(
          executable_, token, 0, &function));
      EXPECT_TRUE(function->uses_feedback);
    } else {
      const iree_hal_amd_gpu_pm4_function_t* function = nullptr;
      IREE_ASSERT_OK(iree_hal_amd_gpu_executable_lookup_pm4(executable_, token,
                                                            &function));
      EXPECT_TRUE(function->launch.uses_feedback);
    }
    iree_hal_buffer_t* buffer = nullptr;
    IREE_ASSERT_OK(iree_hal_executable_global_buffer(
        executable_, Global("iree_feedback_config"), &buffer));
    iree_hal_buffer_mapping_t mapping;
    IREE_ASSERT_OK(iree_hal_buffer_map_range(
        buffer, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_READ, 0, 0,
        sizeof(feedback_.config), &mapping));
    iree_hal_amd_gpu_feedback_config_t config;
    std::memcpy(&config, mapping.contents.data, sizeof(config));
    IREE_ASSERT_OK(iree_hal_buffer_unmap_range(&mapping));
    EXPECT_EQ(config.record_length, sizeof(config));
    EXPECT_EQ(config.flags, 1u);
    EXPECT_EQ(config.channel_base, feedback_.config.channel_base);
    EXPECT_EQ(config.notify_signal, feedback_.config.notify_signal);
    ASSERT_NE(config.source_context, 0u);
    Release();
    EXPECT_EQ(native_.allocations, 0u);
    const auto* source =
        reinterpret_cast<const iree_hal_amd_gpu_source_context_t*>(
            config.source_context);
    EXPECT_EQ(iree_hal_amd_gpu_source_context_executable_id(source), identity);
  }
}

TEST_P(ExecutableTest, KernelsWithoutGlobalsShareOneNativeAllocation) {
  ASSERT_NO_FATAL_FAILURE(HideGlobals());
  iree_hal_amd_gpu_code_blocks_t blocks;
  iree_hal_amd_gpu_code_blocks_initialize(iree_allocator_system(), &blocks);
  options_.code_blocks = &blocks;
  iree_hal_executable_t* executables[2] = {};
  for (auto& executable : executables) {
    // The native dependency rejects a second live allocation.
    IREE_ASSERT_OK(Load());
    executable = executable_;
    executable_ = nullptr;
  }
  EXPECT_EQ(native_.allocations, 1u);
  EXPECT_EQ(published_, 2u);
  ASSERT_NE(blocks.head, nullptr);
  EXPECT_EQ(blocks.head->next, nullptr);
  const uint64_t distance = uint64_t{blocks.head->used_page_count / 2} * 4096;
  EXPECT_GE(distance, image_.byte_length);
  // Entry points, descriptors and views name each image's own range.
  for (uint32_t k = 0; k < image_.metadata.kernel_count; ++k) {
    const auto token = iree_hal_executable_function_from_index(k);
    const uint64_t offset = image_.kernels[k].descriptor_offset;
    for (uint64_t i = 0; i < 2; ++i) {
      if (UsesAql()) {
        const iree_hal_amd_gpu_aql_function_t* function = nullptr;
        IREE_ASSERT_OK(iree_hal_amd_gpu_executable_lookup_aql_for_queue(
            executables[i], token, 0, &function));
        EXPECT_EQ(function->kernel_object,
                  UINT64_C(0x1200000000) + i * distance + offset);
      } else {
        const iree_hal_amd_gpu_pm4_function_t* function = nullptr;
        IREE_ASSERT_OK(iree_hal_amd_gpu_executable_lookup_pm4(
            executables[i], token, &function));
        EXPECT_EQ(function->packet_kernel_object,
                  (image_.kernels[k].code_properties & 2u)
                      ? UINT64_C(0x1200000000) + i * distance + offset
                      : 0u);
      }
      bool found = false;
      iree_hal_executable_global_t descriptor;
      IREE_ASSERT_OK(iree_hal_executable_try_lookup_global_by_name(
          executables[i], image_.metadata.kernels[k].symbol_name, &found,
          &descriptor));
      ASSERT_TRUE(found);
      iree_hal_buffer_t* view = nullptr;
      IREE_ASSERT_OK(
          iree_hal_executable_global_buffer(executables[i], descriptor, &view));
      EXPECT_EQ(view->memory.offset, i * distance + offset);
      // The host properties are those of the mapping of the block.
      ASSERT_NE(blocks.head->memory.host_properties, 0u);
      EXPECT_EQ(view->memory.contract->host.properties,
                blocks.head->memory.host_properties);
      EXPECT_EQ(view->memory.contract->host.access,
                IREE_HAL_MEMORY_ACCESS_READ);
      iree_hal_buffer_mapping_t mapping;
      IREE_ASSERT_OK(iree_hal_buffer_map_range(
          view, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_READ, 0, 0,
          64, &mapping));
      EXPECT_EQ(mapping.contents.data,
                native_.bytes.data() + i * distance + offset);
      EXPECT_EQ(iree_unaligned_load_le_u16(mapping.contents.data + 56),
                image_.kernels[k].code_properties);
      IREE_ASSERT_OK(iree_hal_buffer_unmap_range(&mapping));
    }
  }
  iree_hal_executable_release(executables[0]);
  executable_ = executables[1];
  Release();
  EXPECT_EQ(blocks.head->used_page_count, 0u);
  EXPECT_EQ(native_.allocations, 1u);
  iree_hal_amd_gpu_code_blocks_deinitialize(&context_, &blocks);
  EXPECT_EQ(native_.allocations, 0u);
}

TEST_P(ExecutableTest, ImageWithGlobalsKeepsItsOwnBacking) {
  iree_hal_amd_gpu_code_blocks_t blocks;
  iree_hal_amd_gpu_code_blocks_initialize(iree_allocator_system(), &blocks);
  options_.code_blocks = &blocks;
  IREE_ASSERT_OK(Load());
  EXPECT_EQ(blocks.head, nullptr);
  EXPECT_EQ(native_.allocations, 1u);
  Release();
  EXPECT_EQ(native_.allocations, 0u);
  iree_hal_amd_gpu_code_blocks_deinitialize(&context_, &blocks);
}

TEST_P(ExecutableTest, NativeConstructionFailuresReleasePartialOwnership) {
  IREE_ASSERT_OK(Load());
  const uint32_t call_count = native_.calls;
  Release();
  for (uint32_t i = 1; i <= call_count; ++i) {
    SCOPED_TRACE(i);
    native_.fail_at = i;
    native_.calls = 0;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, Load());
    EXPECT_EQ(executable_, nullptr);
    EXPECT_EQ(native_.allocations, 0u);
    EXPECT_EQ(native_.mappings, 0u);
  }
}

TEST_P(ExecutableTest, LoadingAndRollbackProgressDuringBulkAllocation) {
  IREE_ASSERT_OK(Load());
  const uint32_t call_count = native_.calls;
  Release();

  NativeMemory bulk;
  std::binary_semaphore entered{0};
  std::binary_semaphore resume{0};
  bulk.acquisition = {&entered, &resume};
  auto bulk_options = memory_;
  bulk_options.scope = bulk.scope();
  const iree_hal_amd_fabric_memory_request_t request = {
      .options = &bulk_options,
      .byte_length = 4096,
      .alignment = 4096,
  };
  iree_hal_amd_fabric_memory_t backing = {};
  iree_hal_amd_gpu_memory_acquire_t operation;
  iree_hal_amd_gpu_context_acquire_memory(
      &context_, 1, &request, &backing,
      {[](void*, iree_status_t status) { IREE_EXPECT_OK(status); }, nullptr},
      &operation);
  entered.acquire();

  // No allocation-worker completion can run until resume is released. Every
  // failed load must reclaim its unpublished storage on the loading caller.
  for (uint32_t i = 1; i <= call_count; ++i) {
    SCOPED_TRACE(i);
    native_.fail_at = i;
    native_.calls = 0;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, Load());
    EXPECT_EQ(executable_, nullptr);
    EXPECT_EQ(native_.allocations, 0u);
    EXPECT_EQ(native_.mappings, 0u);
  }
  native_.fail_at = 0;
  IREE_EXPECT_OK(Load());
  EXPECT_EQ(native_.allocation_thread, std::this_thread::get_id());
  EXPECT_EQ(native_.publication_thread, std::this_thread::get_id());
  EXPECT_NE(bulk.allocation_thread, std::this_thread::get_id());

  resume.release();
  iree_hal_amd_gpu_context_join_memory(&context_);
  iree_hal_amd_fabric_memory_deinitialize(context_.api, context_.event_sink,
                                          &backing);
}

TEST_P(ExecutableTest, HostConstructionFailuresReleasePartialOwnership) {
  FailingAllocator baseline = {.fail_at = 0};
  IREE_ASSERT_OK(Load({&baseline, FailingAllocator::Control}));
  Release();
  ASSERT_TRUE(baseline.live.empty());
  for (size_t i = 1; i <= baseline.calls; ++i) {
    SCOPED_TRACE(i);
    FailingAllocator state = {.fail_at = i};
    const iree_allocator_t allocator = {&state, FailingAllocator::Control};
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, Load(allocator));
    EXPECT_EQ(executable_, nullptr);
    EXPECT_TRUE(state.live.empty());
    EXPECT_EQ(native_.allocations, 0u);
    EXPECT_EQ(native_.mappings, 0u);
  }
}

TEST_P(ExecutableTest, FinalReleaseDoesNotWaitForNativeCleanup) {
  IREE_ASSERT_OK(Load());
  EXPECT_EQ(native_.publication_thread, std::this_thread::get_id());
  EXPECT_EQ(native_.allocation_thread, native_.publication_thread);
  std::binary_semaphore entered{0};
  std::binary_semaphore resume{0};
  native_.cleanup = {&entered, &resume};
  iree_hal_executable_release(executable_);
  executable_ = nullptr;
  entered.acquire();
  EXPECT_EQ(native_.allocations, 1u);
  EXPECT_EQ(native_.mappings, 0u);
  EXPECT_NE(native_.destruction_thread, native_.allocation_thread);
  EXPECT_NE(native_.destruction_thread, std::this_thread::get_id());
  resume.release();
  iree_hal_amd_gpu_context_join_memory(&context_);
  EXPECT_EQ(native_.allocations, 0u);
}

INSTANTIATE_TEST_SUITE_P(
    HipImages, ExecutableTest,
    ::testing::Combine(
        ::testing::Range(size_t{0}, iree_hal_amd_gpu_hip_images_size()),
        ::testing::Values(
            amdf_queue_command_type_t{AMDF_QUEUE_COMMAND_TYPE_GPU_PM4},
            amdf_queue_command_type_t{AMDF_QUEUE_COMMAND_TYPE_GPU_AQL})));
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(ExecutableTest);

}  // namespace
}  // namespace iree::hal::amd::gpu
