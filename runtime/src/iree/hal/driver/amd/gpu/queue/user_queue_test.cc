// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/user_queue.h"

#include <array>
#include <cerrno>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

// Native allocation and mapping dependency. Ownership and cleanup run through
// the real shared owner; packet publication is exercised by each protocol.
struct NativeRing {
  struct Mapping {
    // Native dependency containing the borrowed producer operands.
    NativeRing* owner;
    // True for the exact-device view, false for the host view.
    bool device;
  };
  // Emulated native primary-ring storage returned by the mapping query.
  std::array<uint32_t, 1024> words = {};
  // Host publication operand returned with the primary-ring view.
  uint64_t write_index = 0;
  // Emulated write-only aperture; native execution uses the hardware CTS.
  uint64_t doorbell = 0;
  // Creation input whose exact pointer and scratch payload must be forwarded.
  const amdf_gpu_user_queue_create_info_t* create_info = nullptr;
  // Native operation to fail, or empty for successful calls.
  std::string fail_operation;
  // Original native result supplied at the selected failure boundary.
  amdf_status_t failure =
      amdf_make_api_status(AMDF_STATUS_CODE_RESOURCE_EXHAUSTED);
  // Diagnostic supplied when creation fails before publishing a handle.
  amdf_gpu_user_queue_create_result_t creation_failure = {
      .failed_step = AMDF_GPU_USER_QUEUE_CREATE_STEP_CREATE_NATIVE,
  };
  // Ordered calls made by the real owner.
  std::vector<std::string> calls;
  // Whether an owned native queue handle is still live.
  bool queue_live = false;
  // Whether the host producer mapping is still live.
  bool mapping_live = false;
  // Whether the exact-device producer mapping is still live.
  bool device_mapping_live = false;
  // Host mapping handle, distinct from the exact-device handle.
  Mapping host_mapping{this, false};
  // Exact-device mapping handle.
  Mapping device_mapping{this, true};
  // Final published index joined during destruction.
  uint64_t consumed_target = 0;

  amdf_status_t Call(const char* operation) {
    calls.push_back(operation);
    return fail_operation == operation ? failure : AMDF_STATUS_OK;
  }

  static amdf_status_t AMDF_CALL
  Create(amdf_device_t* device, const amdf_gpu_user_queue_create_info_t* info,
         amdf_user_queue_t** out_queue,
         amdf_gpu_user_queue_create_result_t* out_result) {
    auto* self = reinterpret_cast<NativeRing*>(device);
    EXPECT_EQ(info, self->create_info);
    EXPECT_FALSE(self->queue_live);
    amdf_status_t status = self->Call("create");
    if (out_result) {
      *out_result = amdf_status_is_ok(status)
                        ? amdf_gpu_user_queue_create_result_t{}
                        : self->creation_failure;
    }
    if (amdf_status_is_ok(status)) {
      self->queue_live = true;
      *out_queue = reinterpret_cast<amdf_user_queue_t*>(self);
    }
    return status;
  }

  static amdf_status_t AMDF_CALL Info(amdf_user_queue_t* queue,
                                      amdf_user_queue_info_t* out_info) {
    auto* self = reinterpret_cast<NativeRing*>(queue);
    EXPECT_TRUE(self->queue_live);
    EXPECT_EQ(out_info->type, AMDF_STRUCTURE_TYPE_USER_QUEUE_INFO);
    EXPECT_EQ(out_info->structure_size, sizeof(*out_info));
    amdf_status_t status = self->Call("info");
    if (amdf_status_is_ok(status)) {
      out_info->placement =
          self->create_info->placement == AMDF_QUEUE_PLACEMENT_DEFAULT
              ? AMDF_QUEUE_PLACEMENT_HOST_LOCAL
              : self->create_info->placement;
    }
    return status;
  }

  static amdf_status_t AMDF_CALL Map(amdf_user_queue_t* queue,
                                     amdf_device_t* producer,
                                     amdf_user_queue_mapping_t** out_mapping) {
    auto* self = reinterpret_cast<NativeRing*>(queue);
    EXPECT_TRUE(self->queue_live);
    EXPECT_TRUE(!producer ||
                producer == reinterpret_cast<amdf_device_t*>(self));
    bool& live = producer ? self->device_mapping_live : self->mapping_live;
    EXPECT_FALSE(live);
    amdf_status_t status = self->Call(producer ? "device_map" : "map");
    if (amdf_status_is_ok(status)) {
      live = true;
      *out_mapping = reinterpret_cast<amdf_user_queue_mapping_t*>(
          producer ? &self->device_mapping : &self->host_mapping);
    }
    return status;
  }

  static amdf_status_t AMDF_CALL
  Query(amdf_user_queue_mapping_t* mapping,
        amdf_user_queue_mapping_info_t* out_info) {
    auto* view = reinterpret_cast<Mapping*>(mapping);
    auto* self = view->owner;
    EXPECT_TRUE(view->device ? self->device_mapping_live : self->mapping_live);
    EXPECT_EQ(out_info->type, AMDF_STRUCTURE_TYPE_USER_QUEUE_MAPPING_INFO);
    EXPECT_EQ(out_info->structure_size, sizeof(*out_info));
    amdf_status_t status = self->Call(view->device ? "device_query" : "query");
    if (amdf_status_is_ok(status)) {
      out_info->command_type = AMDF_QUEUE_COMMAND_TYPE_GPU_PM4;
      out_info->format_version = AMDF_GPU_PM4_QUEUE_FORMAT_VERSION_1;
      out_info->ring_address =
          view->device ? UINT64_C(0x12340000)
                       : reinterpret_cast<uintptr_t>(self->words.data());
      out_info->ring_byte_length = sizeof(self->words);
      out_info->write_index_address =
          reinterpret_cast<uintptr_t>(&self->write_index);
      out_info->doorbell_address = reinterpret_cast<uintptr_t>(&self->doorbell);
      out_info->index_bits = 64;
      out_info->doorbell_bits = 64;
      out_info->host_publish_executor =
          !view->device && self->create_info->placement ==
                               AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL
              ? AMDF_CACHE_TRANSITION_EXECUTOR_HOST_API
              : AMDF_CACHE_TRANSITION_EXECUTOR_NONE;
      out_info->host_publish_fence = AMDF_HOST_CACHE_FENCE_NONE;
    }
    return status;
  }

  static amdf_status_t AMDF_CALL Flush(amdf_user_queue_mapping_t* mapping) {
    auto* view = reinterpret_cast<Mapping*>(mapping);
    EXPECT_FALSE(view->device);
    EXPECT_TRUE(view->owner->mapping_live);
    return view->owner->Call("flush");
  }

  static amdf_status_t AMDF_CALL Wait(amdf_user_queue_t* queue,
                                      uint64_t published_index,
                                      uint64_t timeout,
                                      uint64_t poll_duration) {
    auto* self = reinterpret_cast<NativeRing*>(queue);
    EXPECT_TRUE(self->queue_live);
    EXPECT_EQ(timeout, AMDF_TIMEOUT_INFINITE);
    EXPECT_EQ(poll_duration, 0u);
    self->consumed_target = published_index;
    return self->Call("wait");
  }

  static amdf_status_t AMDF_CALL Unmap(amdf_user_queue_mapping_t* mapping) {
    auto* view = reinterpret_cast<Mapping*>(mapping);
    auto* self = view->owner;
    EXPECT_TRUE(self->queue_live);
    bool& live = view->device ? self->device_mapping_live : self->mapping_live;
    EXPECT_TRUE(live);
    amdf_status_t status = self->Call(view->device ? "device_unmap" : "unmap");
    if (amdf_status_is_ok(status)) {
      live = false;
    }
    return status;
  }

  static amdf_status_t AMDF_CALL Inactivate(amdf_user_queue_t* queue) {
    auto* self = reinterpret_cast<NativeRing*>(queue);
    EXPECT_TRUE(self->queue_live);
    EXPECT_TRUE(self->mapping_live);
    return self->Call("inactivate");
  }

  static amdf_status_t AMDF_CALL Destroy(amdf_user_queue_t* queue) {
    auto* self = reinterpret_cast<NativeRing*>(queue);
    EXPECT_TRUE(self->queue_live);
    EXPECT_FALSE(self->mapping_live);
    EXPECT_FALSE(self->device_mapping_live);
    amdf_status_t status = self->Call("destroy");
    if (status != amdf_make_api_status(AMDF_STATUS_CODE_BUSY)) {
      self->queue_live = false;
    }
    return status;
  }
};

class UserQueueTest : public ::testing::Test {
 protected:
  void SetUp() override {
    api_.user_queue_query_info = NativeRing::Info;
    api_.user_queue_map = NativeRing::Map;
    api_.user_queue_mapping_query_info = NativeRing::Query;
    api_.user_queue_wait_consumed = NativeRing::Wait;
    api_.user_queue_mapping_flush = NativeRing::Flush;
    api_.user_queue_mapping_destroy = NativeRing::Unmap;
    api_.user_queue_destroy = NativeRing::Destroy;
    gpu_.user_queue_create = NativeRing::Create;
    gpu_.user_queue_inactivate = NativeRing::Inactivate;
    context_.api = &api_;
    context_.gpu = &gpu_;
    context_.device = reinterpret_cast<amdf_device_t*>(&native_);
    context_.event_sink = iree_hal_device_event_sink_discard();
    context_.families = families_.data();
    context_.endpoint_info.queue_family_count =
        static_cast<uint32_t>(families_.size());
    families_[3].command_type = AMDF_QUEUE_COMMAND_TYPE_GPU_PM4;
    native_.create_info = &create_info_;
  }

  iree_status_t Initialize(amdf_user_queue_mapping_info_t* device = nullptr) {
    if (device) {
      create_info_.required_capabilities |=
          AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER;
    }
    return iree_hal_amd_gpu_user_queue_initialize(
        &context_, &create_info_, &storage_, &mapping_info_, device);
  }

  amdf_status_t Deinitialize(uint64_t published_words = 0) {
    return iree_hal_amd_gpu_user_queue_deinitialize(&storage_, published_words);
  }

  void TearDown() override {
    if (storage_.queue && !amdf_status_is_ok(storage_.removal_status)) {
      // The dependency is stack-owned. Failed native stop intentionally leaves
      // its opaque queue and mappings live instead of fabricating retirement.
      EXPECT_TRUE(native_.mapping_live);
      EXPECT_TRUE(native_.queue_live);
      return;
    }
    EXPECT_FALSE(native_.mapping_live);
    EXPECT_FALSE(native_.device_mapping_live);
    EXPECT_FALSE(native_.queue_live);
  }

  // Dependency state; the native API tables borrow it through the device.
  NativeRing native_;
  // Controlled core native resource operations.
  amdf_api_t api_ = {};
  // Controlled GPU queue constructor.
  amdf_gpu_api_t gpu_ = {};
  // Cached native queue families indexed by the admitted ordinal.
  std::array<amdf_queue_family_info_t, 4> families_ = {};
  // Borrowed native context retained through all cleanup attempts.
  iree_hal_amd_gpu_context_t context_ = {};
  // Admitted queue configuration forwarded intact to the native constructor.
  amdf_gpu_user_queue_create_info_t create_info_ = {
      .type = AMDF_STRUCTURE_TYPE_GPU_USER_QUEUE_CREATE_INFO,
      .structure_size = sizeof(create_info_),
      .queue_family_ordinal = 3,
      .priority = AMDF_QUEUE_PRIORITY_HIGH,
      .producer_mode = AMDF_QUEUE_PRODUCER_MODE_SINGLE,
      .required_capabilities = AMDF_USER_QUEUE_CAPABILITY_HOST_PRODUCER,
      .ring_byte_length = 4096,
  };
  // Embedded real native owner under test.
  iree_hal_amd_gpu_user_queue_t storage_ = {};
  // Immutable publication addresses returned on successful initialization.
  amdf_user_queue_mapping_info_t mapping_info_ = {};
};

TEST_F(UserQueueTest, CapturesMappedStorageWithoutPublication) {
  IREE_ASSERT_OK(Initialize());
  EXPECT_EQ(storage_.context, &context_);
  EXPECT_EQ(storage_.placement, IREE_HAL_QUEUE_PLACEMENT_HOST_LOCAL);
  EXPECT_EQ(storage_.host_publish_fence, IREE_HAL_HOST_CACHE_FENCE_NONE);
  EXPECT_EQ(mapping_info_.ring_address,
            reinterpret_cast<uintptr_t>(native_.words.data()));
  EXPECT_EQ(mapping_info_.ring_byte_length, sizeof(native_.words));
  EXPECT_EQ(mapping_info_.write_index_address,
            reinterpret_cast<uintptr_t>(&native_.write_index));
  EXPECT_EQ(mapping_info_.doorbell_address,
            reinterpret_cast<uintptr_t>(&native_.doorbell));
  EXPECT_EQ(native_.write_index, 0u);
  EXPECT_EQ(native_.doorbell, 0u);
  EXPECT_EQ(Deinitialize(), AMDF_STATUS_OK);
  EXPECT_EQ(native_.calls,
            (std::vector<std::string>{"create", "info", "map", "query", "unmap",
                                      "destroy"}));
  EXPECT_EQ(Deinitialize(), AMDF_STATUS_OK);
  EXPECT_EQ(native_.calls.size(), 6u);
}

TEST_F(UserQueueTest, NativeReleaseFailureRetainsMappedOwnership) {
  create_info_.placement = AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL;
  IREE_ASSERT_OK(Initialize());
  EXPECT_EQ(iree_hal_amd_gpu_user_queue_flush(&storage_), AMDF_STATUS_OK);
  native_.fail_operation = "flush";
  native_.failure = amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  EXPECT_EQ(iree_hal_amd_gpu_user_queue_flush(&storage_), native_.failure);
  EXPECT_TRUE(native_.queue_live);
  EXPECT_TRUE(native_.mapping_live);
  EXPECT_EQ(native_.write_index, 0u);
  EXPECT_EQ(native_.doorbell, 0u);
  native_.fail_operation = "wait";
  EXPECT_EQ(Deinitialize(8), native_.failure);
  EXPECT_TRUE(native_.queue_live);
  EXPECT_TRUE(native_.mapping_live);
  // The native dependency independently supplies proof for test teardown.
  native_.fail_operation.clear();
  EXPECT_EQ(Deinitialize(8), AMDF_STATUS_OK);
}

TEST_F(UserQueueTest, ConstructionFailurePreservesPartialOwnerForCleanup) {
  for (const char* operation : {"create", "info", "map", "query"}) {
    SCOPED_TRACE(operation);
    native_.fail_operation = operation;
    mapping_info_.format_version = 57;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, Initialize());
    EXPECT_EQ(mapping_info_.format_version, 57u);
    EXPECT_EQ(native_.queue_live, native_.fail_operation != "create");
    EXPECT_EQ(native_.mapping_live, native_.fail_operation == "query");
    EXPECT_EQ(Deinitialize(), AMDF_STATUS_OK);
    EXPECT_FALSE(native_.queue_live);
    EXPECT_FALSE(native_.mapping_live);
  }
}

TEST_F(UserQueueTest, SameNativeErrorIdentifiesDifferentCreationFailures) {
  native_.fail_operation = "create";
  native_.failure = amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, ENOMEM);
  using Reports = std::vector<std::pair<amdf_status_t, std::string>>;
  Reports reports;
  context_.event_sink = {
      .fn =
          [](void* data, const iree_hal_device_event_t* event) {
            ASSERT_EQ(event->type, IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE);
            const auto* failure =
                reinterpret_cast<const iree_hal_device_driver_failure_event_t*>(
                    event->payload.data);
            static_cast<Reports*>(data)->emplace_back(
                failure->backend_result_code,
                std::string(failure->message.data, failure->message.size));
          },
      .user_data = &reports,
  };
  auto check = [&](amdf_queue_command_type_t protocol,
                   amdf_gpu_user_queue_create_result_t failure,
                   const char* operation) {
    SCOPED_TRACE(operation);
    families_[3].command_type = protocol;
    native_.calls.clear();
    reports.clear();
    native_.creation_failure = failure;
    amdf_user_queue_mapping_info_t device_mapping = {};
    iree_status_t status = Initialize(&device_mapping);
    if constexpr (IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS) {
      const std::string message = iree::Status::ToString(status);
      EXPECT_THAT(message,
                  ::testing::HasSubstr(std::string("[") + operation +
                                       "] libamdf ERRNO status 0x0000000C"));
      if (!amdf_status_is_ok(failure.rollback_status)) {
        EXPECT_THAT(message,
                    ::testing::HasSubstr(
                        "[queue rollback] libamdf ERRNO status 0x00000005"));
      }
    }
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
    Reports expected = {{native_.failure, operation}};
    if (!amdf_status_is_ok(failure.rollback_status)) {
      expected.emplace_back(failure.rollback_status,
                            std::string("cleanup after ") + operation);
    }
    EXPECT_EQ(reports, expected);
    EXPECT_EQ(storage_.queue, nullptr);
    EXPECT_EQ(Deinitialize(), AMDF_STATUS_OK);
    EXPECT_EQ(native_.calls, std::vector<std::string>{"create"});
  };
  create_info_.ring_byte_length = 0;
  check(AMDF_QUEUE_COMMAND_TYPE_GPU_AQL,
        {
            .failed_step = AMDF_GPU_USER_QUEUE_CREATE_STEP_RING,
            .memory_step = AMDF_MEMORY_CREATE_STEP_ALLOCATE_BACKING,
        },
        "gpu.user_queue_create(AQL) / ring storage / allocate backing "
        "(family 3, requested ring default)");
  create_info_.ring_byte_length = 4096;
  check(AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA,
        {.failed_step = AMDF_GPU_USER_QUEUE_CREATE_STEP_CREATE_NATIVE},
        "gpu.user_queue_create(SDMA) / create native queue "
        "(family 3, requested ring 4096 bytes)");
  check(AMDF_QUEUE_COMMAND_TYPE_GPU_PM4,
        {
            .failed_step = AMDF_GPU_USER_QUEUE_CREATE_STEP_DEVICE_DOORBELL,
            .memory_step = AMDF_MEMORY_CREATE_STEP_MAP_DEVICE,
            .rollback_status = amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, EIO),
        },
        "gpu.user_queue_create(PM4) / device doorbell / map device "
        "(family 3, requested ring 4096 bytes)");
}

TEST_F(UserQueueTest, DeviceViewSharesQueueAndJoinsBeforeHostView) {
  create_info_.placement = AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL;
  create_info_.required_capabilities |=
      AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER;
  amdf_user_queue_mapping_info_t device = {};
  IREE_ASSERT_OK(Initialize(&device));
  EXPECT_NE(storage_.device_mapping, nullptr);
  EXPECT_EQ(storage_.placement, IREE_HAL_QUEUE_PLACEMENT_DEVICE_LOCAL);
  EXPECT_EQ(storage_.host_publish_executor,
            AMDF_CACHE_TRANSITION_EXECUTOR_HOST_API);
  EXPECT_EQ(storage_.host_publish_fence, IREE_HAL_HOST_CACHE_FENCE_NONE);
  EXPECT_EQ(device.host_publish_executor, AMDF_CACHE_TRANSITION_EXECUTOR_NONE);
  EXPECT_EQ(device.host_publish_fence, AMDF_HOST_CACHE_FENCE_NONE);
  EXPECT_EQ(device.ring_address, UINT64_C(0x12340000));
  EXPECT_NE(device.ring_address, mapping_info_.ring_address);
  EXPECT_EQ(device.ring_byte_length, mapping_info_.ring_byte_length);
  EXPECT_EQ(Deinitialize(113), AMDF_STATUS_OK);
  EXPECT_EQ(native_.consumed_target, 113u);
  EXPECT_EQ(native_.calls,
            (std::vector<std::string>{"create", "info", "map", "query",
                                      "device_map", "device_query", "wait",
                                      "device_unmap", "unmap", "destroy"}));
}

TEST_F(UserQueueTest, DeviceMappingFailurePreservesBothOutputTransactions) {
  for (const char* operation : {"device_map", "device_query"}) {
    SCOPED_TRACE(operation);
    native_.fail_operation = operation;
    mapping_info_.ring_address = 17;
    amdf_user_queue_mapping_info_t device = {.ring_address = 23};
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, Initialize(&device));
    EXPECT_EQ(mapping_info_.ring_address, 17u);
    EXPECT_EQ(device.ring_address, 23u);
    EXPECT_TRUE(native_.queue_live);
    EXPECT_TRUE(native_.mapping_live);
    EXPECT_EQ(native_.device_mapping_live,
              native_.fail_operation == "device_query");
    native_.fail_operation.clear();
    EXPECT_EQ(Deinitialize(), AMDF_STATUS_OK);
  }
}

TEST_F(UserQueueTest, DeviceUnmapFailureRetainsBothViewsAndQueue) {
  amdf_user_queue_mapping_info_t device = {};
  IREE_ASSERT_OK(Initialize(&device));
  native_.fail_operation = "device_unmap";
  EXPECT_EQ(Deinitialize(113), native_.failure);
  EXPECT_TRUE(native_.queue_live);
  EXPECT_TRUE(native_.mapping_live);
  EXPECT_TRUE(native_.device_mapping_live);
  EXPECT_NE(storage_.mapping, nullptr);
  EXPECT_NE(storage_.device_mapping, nullptr);
  native_.fail_operation.clear();
  EXPECT_EQ(Deinitialize(113), AMDF_STATUS_OK);
}

TEST_F(UserQueueTest, JoinsThePublishedTailBeforeRemovingProducerView) {
  IREE_ASSERT_OK(Initialize());
  // The protocol's final index includes any trailing notifications or padding.
  // The owner forwards that exact index without interpreting its unit.
  EXPECT_EQ(Deinitialize(80), AMDF_STATUS_OK);
  EXPECT_EQ(native_.consumed_target, 80u);
  EXPECT_EQ(native_.calls,
            (std::vector<std::string>{"create", "info", "map", "query", "wait",
                                      "unmap", "destroy"}));
}

TEST_F(UserQueueTest, FailedConsumptionPreservesQueueAndMapping) {
  IREE_ASSERT_OK(Initialize());
  native_.fail_operation = "wait";
  native_.failure = amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  EXPECT_EQ(Deinitialize(80), native_.failure);
  EXPECT_TRUE(native_.queue_live);
  EXPECT_TRUE(native_.mapping_live);
  EXPECT_NE(storage_.queue, nullptr);
  EXPECT_NE(storage_.mapping, nullptr);
  EXPECT_EQ(native_.calls.back(), "wait");
  native_.fail_operation.clear();
  EXPECT_EQ(Deinitialize(80), AMDF_STATUS_OK);
}

TEST_F(UserQueueTest, InactivationRetainsViewsAndReplacesFailedConsumption) {
  amdf_user_queue_mapping_info_t device = {};
  IREE_ASSERT_OK(Initialize(&device));
  native_.fail_operation = "wait";
  native_.failure = amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  EXPECT_EQ(Deinitialize(80), native_.failure);
  native_.calls.clear();
  EXPECT_EQ(iree_hal_amd_gpu_user_queue_inactivate(&storage_), AMDF_STATUS_OK);
  EXPECT_TRUE(storage_.inactivated);
  EXPECT_TRUE(native_.queue_live);
  EXPECT_TRUE(native_.mapping_live);
  EXPECT_TRUE(native_.device_mapping_live);
  EXPECT_EQ(iree_hal_amd_gpu_user_queue_inactivate(&storage_), AMDF_STATUS_OK);
  EXPECT_EQ(Deinitialize(80), AMDF_STATUS_OK);
  EXPECT_EQ(native_.calls,
            (std::vector<std::string>{"inactivate", "device_unmap", "unmap",
                                      "destroy"}));
}

TEST_F(UserQueueTest, FailedInactivationPreservesBackingWithoutNativeRetry) {
  IREE_ASSERT_OK(Initialize());
  native_.fail_operation = "inactivate";
  native_.failure = amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, 5);
  native_.calls.clear();
  EXPECT_EQ(iree_hal_amd_gpu_user_queue_inactivate(&storage_), native_.failure);
  EXPECT_FALSE(storage_.inactivated);
  EXPECT_EQ(iree_hal_amd_gpu_user_queue_inactivate(&storage_), native_.failure);
  EXPECT_EQ(Deinitialize(80), native_.failure);
  EXPECT_EQ(native_.calls, (std::vector<std::string>{"inactivate"}));
}

TEST_F(UserQueueTest, FailedUnmapPreservesQueueAndMapping) {
  IREE_ASSERT_OK(Initialize());
  native_.fail_operation = "unmap";
  EXPECT_EQ(Deinitialize(), native_.failure);
  EXPECT_TRUE(native_.queue_live);
  EXPECT_TRUE(native_.mapping_live);
  native_.fail_operation.clear();
  EXPECT_EQ(Deinitialize(), AMDF_STATUS_OK);
}

TEST_F(UserQueueTest, ApiBusyPreservesQueueWithoutRepeatingSuccessfulUnmap) {
  IREE_ASSERT_OK(Initialize());
  native_.fail_operation = "destroy";
  native_.failure = amdf_make_api_status(AMDF_STATUS_CODE_BUSY);
  EXPECT_EQ(Deinitialize(), native_.failure);
  EXPECT_TRUE(native_.queue_live);
  EXPECT_FALSE(native_.mapping_live);
  EXPECT_NE(storage_.queue, nullptr);
  EXPECT_EQ(storage_.mapping, nullptr);
  native_.fail_operation.clear();
  EXPECT_EQ(Deinitialize(), AMDF_STATUS_OK);
  EXPECT_EQ(native_.calls,
            (std::vector<std::string>{"create", "info", "map", "query", "unmap",
                                      "destroy", "destroy"}));
}

TEST_F(UserQueueTest, NativeRemovalFailureCannotBecomeSuccessfulReclamation) {
  IREE_ASSERT_OK(Initialize());
  native_.fail_operation = "destroy";
  // An error with the same numeric code in a native domain is not API BUSY.
  native_.failure =
      amdf_make_status(AMDF_STATUS_DOMAIN_FIRMWARE, AMDF_STATUS_CODE_BUSY);
  EXPECT_EQ(Deinitialize(), native_.failure);
  EXPECT_FALSE(native_.queue_live);
  EXPECT_FALSE(native_.mapping_live);
  EXPECT_EQ(storage_.queue, nullptr);
  EXPECT_EQ(storage_.mapping, nullptr);
  EXPECT_EQ(storage_.context, &context_);
  EXPECT_EQ(storage_.removal_status, native_.failure);
  const size_t call_count = native_.calls.size();
  native_.fail_operation.clear();
  EXPECT_EQ(Deinitialize(), native_.failure);
  EXPECT_EQ(native_.calls.size(), call_count);
}

TEST_F(UserQueueTest, FailedRollbackKeepsItsNativeOwner) {
  native_.fail_operation = "query";
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, Initialize());
  native_.fail_operation = "unmap";
  EXPECT_EQ(Deinitialize(), native_.failure);
  EXPECT_TRUE(native_.queue_live);
  EXPECT_TRUE(native_.mapping_live);
  native_.fail_operation.clear();
  EXPECT_EQ(Deinitialize(), AMDF_STATUS_OK);
}

}  // namespace
