// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/tsan.h"

#include <array>
#include <atomic>
#include <cerrno>
#include <functional>
#include <semaphore>
#include <thread>
#include <vector>

#include "iree/base/threading/mutex.h"
#include "iree/hal/driver/amd/gpu/context.h"
#include "iree/hal/queue.h"
#include "iree/hal/resource.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree::hal::amd::gpu {
namespace {

TEST(TsanTest, DefaultArenaPreservesShaderAbi) {
  iree_hal_amd_gpu_tsan_options_t options;
  iree_hal_amd_gpu_tsan_options_initialize(&options);
  iree_hal_amd_gpu_tsan_config_t config;
  IREE_ASSERT_OK(iree_hal_amd_gpu_tsan_calculate_config(&options, &config));
  EXPECT_EQ(config.record_length, 32u);
  EXPECT_EQ(config.abi_version, 0u);
  EXPECT_EQ(config.flags, 3u);
  EXPECT_EQ(config.reserved0, 0u);
  EXPECT_EQ(config.shadow_size, UINT64_C(512) * 1024 * 1024);
  EXPECT_EQ(config.shadow_base, 0u);
}

TEST(TsanTest, ExplicitByteBudgetIsIndependentOfWorkgroupGeometry) {
  const iree_hal_amd_gpu_tsan_options_t options = {.shadow_size = 2176};
  iree_hal_amd_gpu_tsan_config_t config;
  IREE_ASSERT_OK(iree_hal_amd_gpu_tsan_calculate_config(&options, &config));
  EXPECT_EQ(config.shadow_size, 2176u);
}

TEST(TsanTest, ArenaMustFitCompilerByteOffsets) {
  iree_hal_amd_gpu_tsan_options_t options = {};
  iree_hal_amd_gpu_tsan_config_t config;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_amd_gpu_tsan_calculate_config(&options, &config));
  EXPECT_EQ(config.record_length, 0u);
  options.shadow_size = UINT64_C(1) << 32;
  IREE_ASSERT_OK(iree_hal_amd_gpu_tsan_calculate_config(&options, &config));
  EXPECT_EQ(config.shadow_size, UINT64_C(1) << 32);
  for (uint64_t size : {(UINT64_C(1) << 32) + 1, UINT64_MAX}) {
    options.shadow_size = size;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_OUT_OF_RANGE,
        iree_hal_amd_gpu_tsan_calculate_config(&options, &config));
    EXPECT_EQ(config.record_length, 0u);
  }
}

// The production initializer selects, allocates, zeros, and publishes shadow
// storage. Only its native memory dependency is substituted here.
class TsanPlacementTest : public ::testing::TestWithParam<bool> {
 protected:
  struct Scope {
    // Availability of the native CPU-to-device publication path.
    amdf_status_t publication_status = AMDF_STATUS_OK;
    // Result of the native backing construction attempt.
    amdf_status_t allocation_status = AMDF_STATUS_OK;
    // Storage and owner class reported for failure attribution.
    amdf_memory_scope_kind_t kind = AMDF_MEMORY_SCOPE_KIND_SYSTEM;
    // Immutable physical storage capacity in bytes.
    uint64_t capacity = 0;
    // Physical endpoint identity for local storage.
    amdf_endpoint_id_t endpoint_id = {};
    // Whether exact cold native capacity observation is supported.
    bool observable = false;
    // Current physical storage capacity in bytes.
    uint64_t observed_capacity = 0;
    // Current native allocation headroom in bytes.
    uint64_t available = 0;
    // Total native capacity observations.
    uint32_t observation_count = 0;
    // Total physical allocation attempts.
    std::atomic<uint32_t> allocation_count = 0;
    // Next aligned address the native allocator will assign.
    std::atomic<uint64_t> next_address = 0x10000;
    // Native allocations that have not yet been destroyed.
    std::atomic<uint32_t> live_count = 0;
    // Optional pause inside the native free.
    std::function<void()> on_free;
  };

  struct Backing {
    // Scope that accounts for this allocation through its physical release.
    Scope* scope;
    // Shader address valid until this allocation is destroyed.
    uint64_t address;
    // Bytes owned from native creation until destruction.
    std::vector<uint8_t> bytes;
  };

  void SetUp() override {
    local_.kind = AMDF_MEMORY_SCOPE_KIND_LOCAL;
    local_.capacity = UINT64_C(192) * 1024 * 1024 * 1024;
    local_.endpoint_id = {{0x000000b8000000e2, 0x12345678}};
    local_.observable = true;
    local_.observed_capacity = local_.capacity;
    local_.available = UINT64_C(7) * 1024 * 1024 * 1024;
    system_.capacity = UINT64_C(512) * 1024 * 1024 * 1024;
    api_.memory_scope_query_info = [](amdf_memory_scope_t* scope,
                                      amdf_memory_scope_info_t* out) {
      const auto& storage = *reinterpret_cast<Scope*>(scope);
      out->memory_profile_count = 1;
      out->kind = storage.kind;
      out->capacity_byte_length = storage.capacity;
      out->physical_endpoint_id = storage.endpoint_id;
      out->flags =
          storage.observable ? AMDF_MEMORY_SCOPE_FLAG_AVAILABLE_BYTES : 0;
      return AMDF_STATUS_OK;
    };
    api_.memory_scope_sample_observation =
        [](amdf_memory_scope_t* scope, amdf_memory_scope_observation_t* out) {
          auto& storage = *reinterpret_cast<Scope*>(scope);
          ++storage.observation_count;
          out->capacity_byte_length = storage.observed_capacity;
          out->available_byte_length = storage.available;
          return AMDF_STATUS_OK;
        };
    api_.memory_scope_query_device_profile =
        [](amdf_memory_scope_t*, uint32_t, uint32_t,
           const amdf_memory_device_access_t*, amdf_memory_profile_t* out,
           amdf_memory_access_capabilities_t*) {
          out->roles = AMDF_MEMORY_PROFILE_ROLE_CREATE |
                       AMDF_MEMORY_PROFILE_ROLE_HOST_MAP;
          out->supported_flags = AMDF_MEMORY_FLAG_HOST_VISIBLE;
          out->host_mapping.supported_access =
              AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE;
          out->allocation.byte_length_granularity = 64;
          out->allocation.minimum_alignment = 64;
          out->allocation.maximum_alignment = 64;
          out->allocation.maximum_byte_length = UINT64_MAX;
          return AMDF_STATUS_OK;
        };
    api_.memory_scope_query_pair_info =
        [](amdf_memory_scope_t* scope,
           const amdf_memory_profile_pair_query_t* query,
           amdf_memory_pair_info_t*) {
          EXPECT_EQ(query->producer.kind, AMDF_MEMORY_SITE_KIND_HOST);
          EXPECT_EQ(query->producer.value.host_access,
                    AMDF_MEMORY_MAP_FLAG_WRITE);
          EXPECT_EQ(query->consumer.kind, AMDF_MEMORY_SITE_KIND_DEVICE);
          EXPECT_EQ(query->consumer.value.device.access_ordinal, 0u);
          EXPECT_EQ(query->consumer.value.device.queue_family_ordinal, 5u);
          return reinterpret_cast<Scope*>(scope)->publication_status;
        };
    api_.memory_create = [](amdf_memory_scope_t* scope,
                            const amdf_memory_create_info_t* info,
                            amdf_memory_t** out,
                            amdf_memory_create_result_t* out_result) {
      if (out_result) {
        *out_result = {.access_ordinal = UINT32_MAX};
      }
      auto* storage = reinterpret_cast<Scope*>(scope);
      EXPECT_EQ(storage->publication_status, AMDF_STATUS_OK);
      ++storage->allocation_count;
      if (!amdf_status_is_ok(storage->allocation_status)) {
        if (out_result) {
          out_result->failed_step = AMDF_MEMORY_CREATE_STEP_ALLOCATE_BACKING;
        }
        return storage->allocation_status;
      }
      auto* backing =
          new Backing{storage, storage->next_address.fetch_add(0x1000),
                      std::vector<uint8_t>(info->byte_length, 0xcc)};
      ++storage->live_count;
      *out = reinterpret_cast<amdf_memory_t*>(backing);
      return AMDF_STATUS_OK;
    };
    api_.memory_query_info = [](amdf_memory_t* memory,
                                amdf_memory_info_t* out) {
      out->byte_length = reinterpret_cast<Backing*>(memory)->bytes.size();
      out->alignment = 64;
      return AMDF_STATUS_OK;
    };
    api_.memory_map = [](amdf_memory_t* memory, const amdf_memory_map_info_t*,
                         amdf_host_mapping_t** out) {
      *out = reinterpret_cast<amdf_host_mapping_t*>(memory);
      return AMDF_STATUS_OK;
    };
    api_.host_mapping_query_info = [](amdf_host_mapping_t* mapping,
                                      amdf_host_mapping_info_t* out) {
      auto* backing = reinterpret_cast<Backing*>(mapping);
      out->pointer = backing->bytes.data();
      out->byte_length = backing->bytes.size();
      out->properties = (AMDF_HOST_MEMORY_PROPERTY_READ_CACHED |
                         AMDF_HOST_MEMORY_PROPERTY_WRITE_BACK);
      return AMDF_STATUS_OK;
    };
    api_.memory_query_address = [](amdf_memory_t* memory, uint32_t,
                                   amdf_memory_address_kind_t, uint64_t* out) {
      *out = reinterpret_cast<Backing*>(memory)->address;
      return AMDF_STATUS_OK;
    };
    api_.host_mapping_cache_control = [](amdf_host_mapping_t* mapping,
                                         amdf_host_cache_operation_t,
                                         uint64_t offset, uint64_t length) {
      const auto& bytes = reinterpret_cast<Backing*>(mapping)->bytes;
      EXPECT_EQ(offset, 0u);
      EXPECT_EQ(length, bytes.size());
      EXPECT_EQ(bytes, std::vector<uint8_t>(bytes.size(), 0));
      return AMDF_STATUS_OK;
    };
    api_.host_mapping_destroy = [](amdf_host_mapping_t*) {
      return AMDF_STATUS_OK;
    };
    api_.memory_destroy = [](amdf_memory_t* memory,
                             amdf_memory_release_info_t*) {
      auto* backing = reinterpret_cast<Backing*>(memory);
      if (backing->scope->on_free) {
        backing->scope->on_free();
      }
      --backing->scope->live_count;
      delete backing;
      return AMDF_STATUS_OK;
    };
    fabric_.system_scope = reinterpret_cast<amdf_memory_scope_t*>(&system_);
    scopes_[0] = reinterpret_cast<amdf_memory_scope_t*>(&local_);
    context_.api = &api_;
    context_.fabric = &fabric_;
    context_.memory_scope_count = IREE_ARRAYSIZE(scopes_);
    context_.memory_scopes = scopes_;
    context_.event_sink = iree_hal_device_event_sink_stderr();
  }

  void TearDown() override {
    iree_hal_amd_gpu_tsan_deinitialize(&context_, &tsan_);
    EXPECT_EQ(local_.live_count, 0u);
    EXPECT_EQ(system_.live_count, 0u);
  }

  // Native memory API substituted at the production dependency boundary.
  amdf_api_t api_ = {};
  // Preferred local storage with an independently qualified host aperture.
  Scope local_;
  // Host storage supporting the same device access.
  Scope system_;
  // Native local scopes borrowed by the context.
  amdf_memory_scope_t* scopes_[1] = {};
  // Shared fabric supplying the system scope.
  iree_hal_amd_fabric_t fabric_ = {};
  // Production context selecting between native placements.
  iree_hal_amd_gpu_context_t context_ = {};
  // Production shadow owner, released even after partial construction.
  iree_hal_amd_gpu_tsan_t tsan_ = {};
};

TEST_P(TsanPlacementTest, QualifiesPublicationBeforeAllocatingShadow) {
  if (!GetParam()) {
    local_.publication_status =
        amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  const iree_hal_amd_gpu_tsan_options_t options = {.shadow_size = 256};
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_tsan_initialize(&context_, 5, &options, &tsan_));
  EXPECT_EQ(local_.allocation_count, GetParam() ? 1u : 0u);
  EXPECT_EQ(system_.allocation_count, GetParam() ? 0u : 1u);
  EXPECT_EQ(local_.observation_count, 0u);
  EXPECT_EQ(system_.observation_count, 0u);
  EXPECT_EQ(tsan_.live.config.shadow_base, 0x10000u);
  EXPECT_EQ(tsan_.live.config.shadow_size, 256u);
}

TEST_P(TsanPlacementTest, AllocationFailureReportsSelectedScopeAndHeadroom) {
  Scope* selected = &local_;
  if (!GetParam()) {
    local_.publication_status =
        amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
    selected = &system_;
  }
  selected->allocation_status =
      amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, ENOMEM);
  const iree_hal_amd_gpu_tsan_options_t options = {.shadow_size = 256};
  iree::Status status(
      iree_hal_amd_gpu_tsan_initialize(&context_, 5, &options, &tsan_));
  EXPECT_EQ(status.code(), iree::StatusCode::kResourceExhausted);
  const std::string text = status.ToString();
  EXPECT_THAT(text, ::testing::HasSubstr("byte_length=256"));
  EXPECT_THAT(text, ::testing::HasSubstr("minimum_alignment=64"));
  EXPECT_THAT(text, ::testing::HasSubstr("profile_ordinal=0"));
  EXPECT_THAT(text,
              ::testing::HasSubstr(GetParam() ? "kind=local" : "kind=system"));
  EXPECT_THAT(text,
              ::testing::HasSubstr(
                  GetParam() ? "endpoint=000000b8000000e20000000012345678"
                             : "endpoint=00000000000000000000000000000000"));
  if (GetParam()) {
    EXPECT_THAT(text, ::testing::HasSubstr(
                          "capacity=206158430208 available=7516192768"));
    EXPECT_EQ(local_.observation_count, 1u);
  } else {
    EXPECT_THAT(text, ::testing::HasSubstr(
                          "AMD allocation scope observation: unavailable"));
    EXPECT_EQ(system_.observation_count, 0u);
  }
  EXPECT_EQ(selected->allocation_count, 1u);
}

class TsanRegistryTest : public TsanPlacementTest {
 protected:
  void SetUp() override {
    TsanPlacementTest::SetUp();
    fabric_.host_allocator = iree_allocator_system();
    iree_slim_mutex_initialize(&fabric_.allocation_mutex);
    IREE_ASSERT_OK(
        iree_hal_amd_gpu_context_prepare_memory(&context_, UINT32_MAX));
    if (!GetParam()) {
      local_.publication_status =
          amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
    }
    const iree_hal_amd_gpu_tsan_options_t options = {.shadow_size = 256};
    iree_hal_amd_gpu_tsan_registry_initialize(
        &context_, 5, 0, &options, iree_allocator_system(), &registry_);
  }

  void TearDown() override {
    iree_hal_amd_gpu_tsan_registry_deinitialize(&registry_);
    iree_hal_amd_gpu_context_deinitialize_memory(&context_);
    iree_slim_mutex_deinitialize(&fabric_.allocation_mutex);
    TsanPlacementTest::TearDown();
  }

  struct Queue : iree_hal_queue_t {
    // Admission closes before the driver observes the queue's final release.
    std::atomic<bool> closed = false;
  };

  iree_status_t AddQueue(uint32_t ordinal) {
    queues_[ordinal].closed = false;
    return iree_hal_amd_gpu_tsan_registry_add_queue(
        &registry_, ordinal, &queues_[ordinal], [](iree_hal_queue_t* queue) {
          return static_cast<Queue*>(queue)->closed.load();
        });
  }

  // Image preparation substitutes the native upload dependency. The production
  // registry and HAL resource refcount own traversal and final release.
  struct Image {
    // Resource prefix using the same final-reference boundary as an executable.
    iree_hal_resource_t resource = {};
    // Embedded registry node, removed only by the resource destructor.
    iree_hal_amd_gpu_tsan_client_t client = {};
    // Dependency whose native placement can fail independently of shadow setup.
    bool fail = false;
    // Addresses embedded in the placed images, zero for absent placements.
    std::array<uint64_t, 4> placements = {};
    // Placements attempted across queue and image construction.
    std::atomic<uint32_t> prepare_count = 0;
    // Final destruction observation; test storage remains available for checks.
    std::atomic<bool> destroyed = false;
    // Controlled native-upload dependency invoked during placement.
    std::function<void()> on_prepare;
    // Controlled native-cleanup dependency invoked during queue removal.
    std::function<void()> on_release;
    // Scheduling boundary after zero references, before registry removal.
    std::function<void()> on_destroy;

    Image() {
      static const iree_hal_resource_vtable_t vtable = {
          .destroy =
              [](iree_hal_resource_t* resource) {
                auto& image = *reinterpret_cast<Image*>(resource);
                if (image.on_destroy) {
                  image.on_destroy();
                }
                iree_hal_amd_gpu_tsan_registry_unregister(&image.client);
                for (uint32_t i = 0; i < image.placements.size(); ++i) {
                  image.client.release(&image, i);
                }
                image.destroyed = true;
              },
      };
      iree_hal_resource_initialize(&vtable, &resource);
      client.resource = &resource;
      client.prepare = [](void* user_data, uint32_t ordinal,
                          const iree_hal_amd_gpu_tsan_config_t* config) {
        auto& image = *static_cast<Image*>(user_data);
        EXPECT_EQ(image.placements[ordinal], 0u);
        ++image.prepare_count;
        if (image.on_prepare) {
          image.on_prepare();
        }
        image.placements[ordinal] = config->shadow_base;
        return image.fail
                   ? iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED)
                   : iree_ok_status();
      };
      client.release = [](void* user_data, uint32_t ordinal) {
        auto& image = *static_cast<Image*>(user_data);
        if (image.placements[ordinal]) {
          image.placements[ordinal] = 0;
          if (image.on_release) {
            image.on_release();
          }
        }
      };
    }

    ~Image() {
      if (!destroyed) {
        iree_hal_resource_release(&resource);
      }
      EXPECT_TRUE(destroyed);
    }
  };

  // Queue admission predicates remain valid until registry detachment.
  std::array<Queue, 4> queues_ = {};
  // Actual registry outlives every stack-owned image's resource destruction.
  iree_hal_amd_gpu_tsan_registry_t registry_ = {};
};

TEST_P(TsanRegistryTest, AllocationFailureReportsQueueCoordinate) {
  if (!GetParam()) {
    local_.publication_status =
        amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
    system_.allocation_status =
        amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, ENOMEM);
  } else {
    local_.allocation_status =
        amdf_make_status(AMDF_STATUS_DOMAIN_ERRNO, ENOMEM);
  }
  registry_.provisioned_count = 4;
  context_.endpoint_info.id = {{0x00000080000000e2, 0xabcdef}};
  context_.endpoint_info.native_identity.type =
      AMDF_ENDPOINT_NATIVE_IDENTITY_TYPE_LINUX_DEVICE;
  context_.endpoint_info.native_identity.value.linux_device = {226, 128};
  context_.target_info.unique_id = 0x123456789abcdef0;
  iree::Status status(iree_hal_amd_gpu_tsan_registry_add_queue(
      &registry_, 3, /*queue=*/nullptr, /*is_closed=*/nullptr));
  EXPECT_EQ(status.code(), iree::StatusCode::kResourceExhausted);
  const std::string text = status.ToString();
  EXPECT_THAT(
      text, ::testing::HasSubstr("endpoint=00000080000000e20000000000abcdef"));
  EXPECT_THAT(text, ::testing::HasSubstr("queue_ordinal=3"));
  EXPECT_THAT(text, ::testing::HasSubstr("provisioned_queue_count=4"));
  EXPECT_THAT(text, ::testing::HasSubstr("byte_length=256"));
  EXPECT_THAT(text, ::testing::HasSubstr("gpu_unique_id=123456789abcdef0"));
  EXPECT_THAT(
      text, ::testing::HasSubstr("GPU native identity: linux_device:226:128"));
}

TEST_P(TsanRegistryTest, FailedImagePreparationRollsBackOnlyNewMembership) {
  Image first, second, rejected;
  IREE_EXPECT_OK(
      iree_hal_amd_gpu_tsan_registry_register(&registry_, &first.client));
  IREE_EXPECT_OK(
      iree_hal_amd_gpu_tsan_registry_register(&registry_, &second.client));
  first.fail = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, AddQueue(3));
  EXPECT_EQ(first.placements[3], 0u);
  EXPECT_EQ(second.placements[3], 0u);
  EXPECT_EQ(registry_.queues[3], nullptr);
  iree_hal_amd_gpu_context_join_memory(&context_);
  EXPECT_EQ(local_.live_count, 0u);
  EXPECT_EQ(system_.live_count, 0u);
  first.fail = false;
  IREE_EXPECT_OK(AddQueue(3));
  EXPECT_NE(first.placements[3], 0u);
  EXPECT_NE(second.placements[3], 0u);
  rejected.fail = true;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_hal_amd_gpu_tsan_registry_register(&registry_, &rejected.client));
  EXPECT_EQ(rejected.client.registry, nullptr);
  EXPECT_EQ(rejected.placements[3], 0u);
  EXPECT_NE(first.placements[3], 0u);
  EXPECT_NE(second.placements[3], 0u);
  iree_hal_amd_gpu_tsan_registry_remove_queue(&registry_, 3);
  EXPECT_EQ(first.placements[3], 0u);
  EXPECT_EQ(second.placements[3], 0u);
}

TEST_P(TsanRegistryTest, PreparationAllowsFinalReleaseBeforeUploadCompletion) {
  Image retiring, preparing;
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_tsan_registry_register(&registry_, &retiring.client));
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_tsan_registry_register(&registry_, &preparing.client));
  std::binary_semaphore upload_started(0), upload_completed(0);
  preparing.on_prepare = [&] {
    upload_started.release();
    upload_completed.acquire();
  };
  std::thread completion([&] {
    upload_started.acquire();
    iree_hal_resource_release(&retiring.resource);
    upload_completed.release();
  });
  IREE_EXPECT_OK(AddQueue(3));
  completion.join();
  EXPECT_TRUE(retiring.destroyed);
  EXPECT_EQ(retiring.prepare_count, 0u);
  EXPECT_NE(preparing.placements[3], 0u);
}

TEST_P(TsanRegistryTest, PreparationRetainsItsImageThroughSuccessAndFailure) {
  for (bool fail : {false, true}) {
    Image image;
    IREE_ASSERT_OK(
        iree_hal_amd_gpu_tsan_registry_register(&registry_, &image.client));
    image.fail = fail;
    image.on_prepare = [&] {
      iree_hal_resource_release(&image.resource);
      EXPECT_FALSE(image.destroyed);
    };
    iree_status_t status = AddQueue(3);
    if (fail) {
      IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
    } else {
      IREE_EXPECT_OK(status);
    }
    EXPECT_TRUE(image.destroyed);
    EXPECT_EQ(image.prepare_count, 1u);
    EXPECT_EQ(registry_.clients, nullptr);
    iree_hal_amd_gpu_tsan_registry_remove_queue(&registry_, 3);
  }
}

TEST_P(TsanRegistryTest, TraversalDoesNotResurrectAnImageBeingDestroyed) {
  Image retiring, live;
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_tsan_registry_register(&registry_, &retiring.client));
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_tsan_registry_register(&registry_, &live.client));
  std::binary_semaphore destroy_entered(0), resume_destroy(0);
  retiring.on_destroy = [&] {
    destroy_entered.release();
    resume_destroy.acquire();
  };
  std::thread completion(
      [&] { iree_hal_resource_release(&retiring.resource); });
  destroy_entered.acquire();
  IREE_EXPECT_OK(AddQueue(3));
  EXPECT_EQ(retiring.prepare_count, 0u);
  EXPECT_EQ(iree_atomic_ref_count_load(&retiring.resource.ref_count), 0);
  EXPECT_EQ(live.prepare_count, 1u);
  resume_destroy.release();
  completion.join();
  EXPECT_TRUE(retiring.destroyed);
}

TEST_P(TsanRegistryTest, QueueRemovalAllowsAnotherImageToFinishDestruction) {
  Image retiring, live;
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_tsan_registry_register(&registry_, &retiring.client));
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_tsan_registry_register(&registry_, &live.client));
  IREE_ASSERT_OK(AddQueue(3));
  std::binary_semaphore release_started(0), release_completed(0);
  live.on_release = [&] {
    release_started.release();
    release_completed.acquire();
  };
  std::thread completion([&] {
    release_started.acquire();
    iree_hal_resource_release(&retiring.resource);
    release_completed.release();
  });
  iree_hal_amd_gpu_tsan_registry_remove_queue(&registry_, 3);
  completion.join();
  live.on_release = nullptr;
  EXPECT_TRUE(retiring.destroyed);
  EXPECT_EQ(live.placements[3], 0u);
}

TEST_P(TsanRegistryTest, ImageRegistrationAllowsPriorImageDestruction) {
  Image retiring, loading;
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_tsan_registry_register(&registry_, &retiring.client));
  IREE_ASSERT_OK(AddQueue(3));
  loading.on_prepare = [&] { iree_hal_resource_release(&retiring.resource); };
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_tsan_registry_register(&registry_, &loading.client));
  EXPECT_TRUE(retiring.destroyed);
  EXPECT_EQ(loading.prepare_count, 1u);
  EXPECT_NE(loading.placements[3], 0u);
}

TEST_P(TsanRegistryTest, QueueUploadAllowsRetirementAndNewImageRegistration) {
  for (bool fail : {false, true}) {
    Image earlier, later;
    IREE_ASSERT_OK(AddQueue(1));
    IREE_ASSERT_OK(
        iree_hal_amd_gpu_tsan_registry_register(&registry_, &earlier.client));
    std::binary_semaphore uploading(0), resume(0);
    earlier.fail = fail;
    earlier.on_prepare = [&] {
      uploading.release();
      resume.acquire();
    };
    std::thread constructor([&] {
      iree_status_t status = AddQueue(3);
      if (fail) {
        IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
      } else {
        IREE_EXPECT_OK(status);
      }
    });
    uploading.acquire();
    iree_hal_amd_gpu_tsan_registry_remove_queue(&registry_, 1);
    iree_hal_amd_gpu_context_join_memory(&context_);
    EXPECT_EQ(earlier.placements[1], 0u);
    IREE_EXPECT_OK(
        iree_hal_amd_gpu_tsan_registry_register(&registry_, &later.client));
    const uint64_t base = later.placements[3];
    EXPECT_NE(base, 0u);
    resume.release();
    constructor.join();
    EXPECT_EQ(earlier.prepare_count, 2u);
    EXPECT_EQ(later.prepare_count, 1u);
    EXPECT_EQ(earlier.placements[3], fail ? 0u : base);
    EXPECT_EQ(later.placements[3], fail ? 0u : base);
    iree_hal_amd_gpu_tsan_registry_remove_queue(&registry_, 3);
  }
}

TEST_P(TsanRegistryTest, PrivateImageReconcilesReusedAndNewCoordinates) {
  IREE_ASSERT_OK(AddQueue(2));
  IREE_ASSERT_OK(AddQueue(3));
  Image loading;
  std::binary_semaphore uploading(0), resume(0);
  loading.on_prepare = [&] {
    if (loading.prepare_count == 2) {
      uploading.release();
      resume.acquire();
    }
  };
  std::thread loader([&] {
    IREE_EXPECT_OK(
        iree_hal_amd_gpu_tsan_registry_register(&registry_, &loading.client));
  });
  uploading.acquire();
  // Destroy both shadows before the paused upload reads its config.
  iree_hal_amd_gpu_tsan_registry_remove_queue(&registry_, 2);
  iree_hal_amd_gpu_tsan_registry_remove_queue(&registry_, 3);
  iree_hal_amd_gpu_context_join_memory(&context_);
  EXPECT_EQ(local_.live_count, 0u);
  EXPECT_EQ(system_.live_count, 0u);
  // Reassign the same address to queue 2 and a different one to queue 3.
  // Only queues 1 and 3 need an upload when the loader resumes.
  Scope& scope = GetParam() ? local_ : system_;
  scope.next_address = 0x10000;
  IREE_EXPECT_OK(AddQueue(2));
  IREE_EXPECT_OK(AddQueue(1));
  IREE_EXPECT_OK(AddQueue(3));
  resume.release();
  loader.join();
  EXPECT_EQ(loading.prepare_count, 4u);
  EXPECT_EQ(loading.placements[1], 0x11000u);
  EXPECT_EQ(loading.placements[2], 0x10000u);
  EXPECT_EQ(loading.placements[3], 0x12000u);
}

TEST_P(TsanRegistryTest, ClosedQueuesKeepExistingImagesAndAdmitNoNewOnes) {
  IREE_ASSERT_OK(AddQueue(1));
  IREE_ASSERT_OK(AddQueue(3));
  Image earlier, loading;
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_tsan_registry_register(&registry_, &earlier.client));
  queues_[1].closed = true;
  loading.on_prepare = [&] { queues_[3].closed = true; };
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_tsan_registry_register(&registry_, &loading.client));
  EXPECT_EQ(loading.prepare_count, 1u);
  EXPECT_EQ(loading.placements[1], 0u);
  EXPECT_EQ(loading.placements[3], 0u);
  EXPECT_NE(earlier.placements[1], 0u);
  EXPECT_NE(earlier.placements[3], 0u);
}

TEST_P(TsanRegistryTest, PhysicalFreeDoesNotHoldUpCoordinateReuse) {
  IREE_ASSERT_OK(AddQueue(3));
  Image image;
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_tsan_registry_register(&registry_, &image.client));
  std::binary_semaphore freeing(0), resume(0);
  Scope& scope = GetParam() ? local_ : system_;
  scope.on_free = [&] {
    freeing.release();
    resume.acquire();
  };
  iree_hal_amd_gpu_tsan_registry_remove_queue(&registry_, 3);
  freeing.acquire();
  EXPECT_EQ(image.placements[3], 0u);
  IREE_EXPECT_OK(AddQueue(3));
  EXPECT_EQ(image.placements[3], 0x11000u);
  EXPECT_EQ(scope.live_count, 2u);
  resume.release();
  iree_hal_amd_gpu_context_join_memory(&context_);
  EXPECT_EQ(scope.live_count, 1u);
  scope.on_free = nullptr;
}

INSTANTIATE_TEST_SUITE_P(LocalPublication, TsanPlacementTest,
                         ::testing::Bool());
INSTANTIATE_TEST_SUITE_P(LocalPublication, TsanRegistryTest, ::testing::Bool());

}  // namespace
}  // namespace iree::hal::amd::gpu
