// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/context.h"

#include <array>
#include <cstddef>
#include <future>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

// The dependency exposes the native borrowed-owner contract. Only dependency
// calls fail: allocation, rollback and captured facts use the production owner.
struct NativeState {
  // Next native acquisition/query call, starting at one.
  uint32_t call_count = 0;
  // Call to reject, or zero for successful native construction.
  uint32_t fail_call = 0;
  // Number of physical-local scopes advertised by this endpoint.
  uint32_t scope_count = 2;
  // Number of native queue families, independently of memory availability.
  uint32_t family_count = 3;
  // Cached host attachment identity, independent of target or queue protocol.
  uint32_t host_numa_node = UINT32_MAX;
  // Target identity deliberately independent of its queue protocols.
  uint32_t gfx_major = 11;
  // Whether the dependency currently owns an endpoint.
  bool endpoint_live = false;
  // Whether the dependency currently owns a device borrowing the endpoint.
  bool device_live = false;
  // Whether the dependency currently owns an event borrowing the device.
  bool event_live = false;
  // Endpoint-owned identities used by borrowed scope handles.
  std::array<int, 2> scopes = {};
  // Native destruction order, checked independently of acquisition failures.
  std::vector<std::string> released;
  // Native teardown boundary to reject, or empty for successful cleanup.
  std::string fail_release;
  // Borrowed identity when the allocation worker supplies a rich failure.
  iree_status_t allocation_failure = iree_ok_status();
  // Text delivered through the device's event sink.
  std::vector<std::string> reports;
  // Live backings borrowing the native address domain.
  uint32_t memory_count = 0;
  // Thread that performed final native device destruction.
  std::thread::id destruction_thread;

  amdf_status_t NextCall() {
    return ++call_count == fail_call
               ? amdf_make_api_status(AMDF_STATUS_CODE_RESOURCE_EXHAUSTED)
               : AMDF_STATUS_OK;
  }
};

amdf_status_t AMDF_CALL OpenEndpoint(amdf_instance_t* instance,
                                     const amdf_endpoint_id_t* id,
                                     amdf_endpoint_t** out_endpoint) {
  auto* state = reinterpret_cast<NativeState*>(instance);
  amdf_status_t status = state->NextCall();
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  EXPECT_EQ(id->words[0], 37u);
  EXPECT_FALSE(state->endpoint_live);
  state->endpoint_live = true;
  *out_endpoint = reinterpret_cast<amdf_endpoint_t*>(state);
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL QueryEndpoint(amdf_endpoint_t* endpoint,
                                      amdf_endpoint_info_t* out_info) {
  auto* state = reinterpret_cast<NativeState*>(endpoint);
  amdf_status_t status = state->NextCall();
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  EXPECT_EQ(out_info->type, AMDF_STRUCTURE_TYPE_ENDPOINT_INFO);
  out_info->queue_family_count = state->family_count;
  auto* locality = static_cast<amdf_endpoint_host_locality_t*>(out_info->next);
  EXPECT_NE(locality, nullptr);
  if (locality) {
    EXPECT_EQ(locality->type, AMDF_STRUCTURE_TYPE_ENDPOINT_HOST_LOCALITY);
    locality->numa_node = state->host_numa_node;
  }
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL QueryTarget(amdf_endpoint_t* endpoint,
                                    amdf_gpu_endpoint_info_t* out_info) {
  auto* state = reinterpret_cast<NativeState*>(endpoint);
  amdf_status_t status = state->NextCall();
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  EXPECT_EQ(out_info->type, AMDF_STRUCTURE_TYPE_GPU_ENDPOINT_INFO);
  out_info->gfx_ip.major = state->gfx_major;
  out_info->compute.compute_unit_count = 12;
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL QueryFamily(amdf_endpoint_t* endpoint, uint32_t ordinal,
                                    amdf_queue_family_info_t* out_info) {
  auto* state = reinterpret_cast<NativeState*>(endpoint);
  amdf_status_t status = state->NextCall();
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  EXPECT_EQ(out_info->type, AMDF_STRUCTURE_TYPE_QUEUE_FAMILY_INFO);
  out_info->ordinal = ordinal;
  out_info->command_type = ordinal == 1 ? AMDF_QUEUE_COMMAND_TYPE_GPU_AQL
                                        : AMDF_QUEUE_COMMAND_TYPE_GPU_PM4;
  out_info->publication_modes = ordinal == 2
                                    ? AMDF_QUEUE_PUBLICATION_MODE_KERNEL
                                    : AMDF_QUEUE_PUBLICATION_MODE_USER;
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL CreateDevice(amdf_endpoint_t* endpoint,
                                     const amdf_gpu_device_create_info_t* info,
                                     amdf_device_t** out_device) {
  auto* state = reinterpret_cast<NativeState*>(endpoint);
  amdf_status_t status = state->NextCall();
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  EXPECT_EQ(info->type, AMDF_STRUCTURE_TYPE_GPU_DEVICE_CREATE_INFO);
  EXPECT_TRUE(state->endpoint_live);
  state->device_live = true;
  *out_device = reinterpret_cast<amdf_device_t*>(state);
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL QueryDevice(amdf_device_t* device,
                                    amdf_gpu_device_info_t* out_info) {
  auto* state = reinterpret_cast<NativeState*>(device);
  amdf_status_t status = state->NextCall();
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  EXPECT_EQ(out_info->type, AMDF_STRUCTURE_TYPE_GPU_DEVICE_INFO);
  out_info->reset_epoch = 91;
  out_info->features = AMDF_GPU_DEVICE_FEATURE_NATIVE_EVENTS;
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL EnumerateScopes(amdf_device_t* device,
                                        uint32_t capacity,
                                        amdf_memory_scope_t** scopes,
                                        uint32_t* out_count) {
  auto* state = reinterpret_cast<NativeState*>(device);
  amdf_status_t status = state->NextCall();
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  *out_count = state->scope_count;
  for (uint32_t i = 0; i < capacity && i < state->scope_count; ++i) {
    scopes[i] = reinterpret_cast<amdf_memory_scope_t*>(&state->scopes[i]);
  }
  return capacity < state->scope_count
             ? amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL)
             : AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL CreateEvent(amdf_device_t* device,
                                    const amdf_gpu_event_create_info_t* info,
                                    amdf_gpu_event_t** out_event) {
  auto* state = reinterpret_cast<NativeState*>(device);
  amdf_status_t status = state->NextCall();
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  EXPECT_EQ(info->type, AMDF_STRUCTURE_TYPE_GPU_EVENT_CREATE_INFO);
  EXPECT_TRUE(state->device_live);
  state->event_live = true;
  *out_event = reinterpret_cast<amdf_gpu_event_t*>(state);
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL QueryEvent(amdf_gpu_event_t* event,
                                   amdf_gpu_event_info_t* out_info) {
  auto* state = reinterpret_cast<NativeState*>(event);
  amdf_status_t status = state->NextCall();
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  EXPECT_EQ(out_info->type, AMDF_STRUCTURE_TYPE_GPU_EVENT_INFO);
  out_info->format = AMDF_GPU_EVENT_FORMAT_KFD_SIGNAL;
  out_info->format_version = 1;
  out_info->mailbox_address = 0x10000;
  out_info->trigger_data = 73;
  out_info->reset_epoch = 91;
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL DestroyEvent(amdf_gpu_event_t* event) {
  auto* state = reinterpret_cast<NativeState*>(event);
  EXPECT_TRUE(state->event_live);
  EXPECT_TRUE(state->device_live);
  if (state->fail_release == "event") {
    return amdf_make_api_status(AMDF_STATUS_CODE_PERMISSION_DENIED);
  }
  state->event_live = false;
  state->released.push_back("event");
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL DestroyDevice(amdf_device_t* device) {
  auto* state = reinterpret_cast<NativeState*>(device);
  EXPECT_FALSE(state->event_live);
  EXPECT_TRUE(state->device_live);
  EXPECT_TRUE(state->endpoint_live);
  EXPECT_EQ(state->memory_count, 0u);
  if (state->fail_release == "device") {
    return amdf_make_api_status(AMDF_STATUS_CODE_PERMISSION_DENIED);
  }
  state->device_live = false;
  state->destruction_thread = std::this_thread::get_id();
  state->released.push_back("device");
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL CloseEndpoint(amdf_endpoint_t* endpoint) {
  auto* state = reinterpret_cast<NativeState*>(endpoint);
  EXPECT_FALSE(state->device_live);
  EXPECT_TRUE(state->endpoint_live);
  if (state->fail_release == "endpoint") {
    return amdf_make_api_status(AMDF_STATUS_CODE_PERMISSION_DENIED);
  }
  state->endpoint_live = false;
  state->released.push_back("endpoint");
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL QueryExtension(amdf_extension_id_t id,
                                       uint32_t minimum_version,
                                       uint32_t maximum_version,
                                       const void** out_api) {
  static const amdf_gpu_api_t gpu = {
      .structure_size = offsetof(amdf_gpu_api_t, device_query_fault_info),
      .extension_version = AMDF_GPU_EXTENSION_VERSION_6,
      .endpoint_query_info = QueryTarget,
      .device_create = CreateDevice,
      .device_query_info = QueryDevice,
      .event_create = CreateEvent,
      .event_query_info = QueryEvent,
      .event_destroy = DestroyEvent,
  };
  EXPECT_EQ(id, AMDF_EXTENSION_GPU);
  EXPECT_EQ(minimum_version, AMDF_GPU_EXTENSION_VERSION_6);
  EXPECT_GE(maximum_version, minimum_version);
  *out_api = &gpu;
  return AMDF_STATUS_OK;
}

class ContextTest : public ::testing::Test {
 protected:
  void SetUp() override {
    api_.query_extension = QueryExtension;
    api_.endpoint_open = OpenEndpoint;
    api_.endpoint_query_info = QueryEndpoint;
    api_.endpoint_query_queue_family_info = QueryFamily;
    api_.endpoint_close = CloseEndpoint;
    api_.device_destroy = DestroyDevice;
    api_.device_enumerate_memory_scopes = EnumerateScopes;
    api_.instance_destroy = [](amdf_instance_t* instance) {
      auto* native = reinterpret_cast<NativeState*>(instance);
      EXPECT_FALSE(native->endpoint_live);
      return AMDF_STATUS_OK;
    };
    IREE_ASSERT_OK(iree_allocator_malloc(iree_allocator_system(),
                                         sizeof(*fabric_),
                                         reinterpret_cast<void**>(&fabric_)));
    iree_atomic_ref_count_init(&fabric_->ref_count);
    iree_slim_mutex_initialize(&fabric_->allocation_mutex);
    fabric_->host_allocator = iree_allocator_system();
    fabric_->api = &api_;
    fabric_->instance = reinterpret_cast<amdf_instance_t*>(&native_);
  }

  void TearDown() override {
    EXPECT_FALSE(native_.endpoint_live);
    EXPECT_FALSE(native_.device_live);
    EXPECT_FALSE(native_.event_live);
    EXPECT_EQ(iree_atomic_ref_count_load(&fabric_->ref_count), 1);
    iree_hal_amd_fabric_release(fabric_);
  }

  iree_status_t Allocate(iree_hal_amd_gpu_context_t** out_context) {
    const amdf_endpoint_id_t id = {{37, 0}};
    const iree_hal_device_event_sink_t sink = {
        .fn =
            [](void* user_data, const iree_hal_device_event_t* event) {
              auto* state = static_cast<NativeState*>(user_data);
              iree_hal_device_driver_failure_view_t failure;
              ASSERT_TRUE(
                  iree_hal_device_event_read_driver_failure(event, &failure));
              if (iree_status_is_ok(state->allocation_failure)) {
                EXPECT_EQ(failure.report.flags,
                          IREE_HAL_DEVICE_DRIVER_FAILURE_FLAG_NONE);
                EXPECT_EQ(
                    failure.report.backend_result_code,
                    amdf_make_api_status(AMDF_STATUS_CODE_PERMISSION_DENIED));
              } else {
                EXPECT_EQ(failure.status, state->allocation_failure);
              }
              ASSERT_TRUE(iree_hal_device_driver_failure_format_to(
                  &failure,
                  [](iree_string_view_t chunk, void* text) {
                    static_cast<std::string*>(text)->append(chunk.data,
                                                            chunk.size);
                    return true;
                  },
                  &state->reports.emplace_back()));
            },
        .user_data = &native_,
    };
    iree_status_t status = iree_hal_amd_gpu_context_allocate(
        fabric_, &id, sink, iree_allocator_system(), out_context);
    if (iree_status_is_ok(status)) {
      status = iree_hal_amd_gpu_context_prepare_completion(
          *out_context, AMDF_QUEUE_PUBLICATION_MODE_USER);
    }
    if (!iree_status_is_ok(status)) {
      iree_hal_amd_gpu_context_free(*out_context);
      *out_context = nullptr;
    }
    return status;
  }

  // Dependency-owned identities and construction failure schedule.
  NativeState native_;
  // Native entry points supplied to the real context constructor.
  amdf_api_t api_ = {};
  // Existing fabric reference retained independently of the context.
  iree_hal_amd_fabric_t* fabric_ = nullptr;
};

TEST_F(ContextTest, EndpointOpeningDoesNotRequireUserPublication) {
  const amdf_endpoint_id_t id = {{37, 0}};
  iree_hal_amd_gpu_context_t* context = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_context_allocate(
      fabric_, &id, {}, iree_allocator_system(), &context));
  ASSERT_NE(context, nullptr);
  EXPECT_EQ(context->event, nullptr);
  EXPECT_FALSE(native_.event_live);
  const auto native_call_count = native_.call_count;
  IREE_ASSERT_OK(iree_hal_amd_gpu_context_prepare_completion(
      context, AMDF_QUEUE_PUBLICATION_MODE_KERNEL));
  EXPECT_EQ(native_.call_count, native_call_count);
  EXPECT_FALSE(native_.event_live);
  iree_hal_amd_gpu_context_free(context);
}

TEST_F(ContextTest, CompletionRollbackAllowsDifferentPublication) {
  iree_hal_amd_gpu_context_t* context = nullptr;
  IREE_ASSERT_OK(Allocate(&context));
  EXPECT_TRUE(native_.event_live);
  EXPECT_EQ(iree_hal_amd_gpu_context_deinitialize_completion(context),
            AMDF_STATUS_OK);
  EXPECT_FALSE(native_.event_live);
  EXPECT_EQ(context->event, nullptr);
  IREE_ASSERT_OK(iree_hal_amd_gpu_context_prepare_completion(
      context, AMDF_QUEUE_PUBLICATION_MODE_KERNEL));
  EXPECT_FALSE(
      iree_async_primitive_is_none(context->kernel_event.wait_primitive));
  EXPECT_EQ(iree_hal_amd_gpu_context_deinitialize_completion(context),
            AMDF_STATUS_OK);
  EXPECT_TRUE(
      iree_async_primitive_is_none(context->kernel_event.wait_primitive));
  IREE_ASSERT_OK(iree_hal_amd_gpu_context_prepare_completion(
      context, AMDF_QUEUE_PUBLICATION_MODE_USER));
  EXPECT_TRUE(native_.event_live);
  iree_hal_amd_gpu_context_free(context);
  EXPECT_FALSE(native_.event_live);
}

TEST_F(ContextTest, CapturesFamiliesIndependentlyOfIsa) {
  for (uint32_t gfx_major : {9u, 11u, 12u}) {
    native_.gfx_major = gfx_major;
    iree_hal_amd_gpu_context_t* context = nullptr;
    IREE_ASSERT_OK(Allocate(&context));
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(iree_atomic_ref_count_load(&fabric_->ref_count), 2);
    EXPECT_EQ(context->target_info.gfx_ip.major, gfx_major);
    EXPECT_EQ(context->target_info.compute.compute_unit_count, 12u);
    EXPECT_EQ(context->device_info.reset_epoch, 91u);
    EXPECT_EQ(context->event_info.mailbox_address, 0x10000u);
    EXPECT_EQ(context->event_info.trigger_data, 73u);
    ASSERT_EQ(context->endpoint_info.queue_family_count, 3u);
    EXPECT_EQ(context->families[0].command_type,
              AMDF_QUEUE_COMMAND_TYPE_GPU_PM4);
    EXPECT_EQ(context->families[1].command_type,
              AMDF_QUEUE_COMMAND_TYPE_GPU_AQL);
    EXPECT_EQ(context->families[2].publication_modes,
              AMDF_QUEUE_PUBLICATION_MODE_KERNEL);
    ASSERT_EQ(context->memory_scope_count, 2u);
    for (uint32_t i = 0; i < context->memory_scope_count; ++i) {
      EXPECT_EQ(context->memory_scopes[i],
                reinterpret_cast<amdf_memory_scope_t*>(&native_.scopes[i]));
    }
    iree_hal_amd_gpu_context_free(context);
    EXPECT_EQ(native_.released,
              (std::vector<std::string>{"event", "device", "endpoint"}));
    native_.released.clear();
  }
}

TEST_F(ContextTest, CapturesHostLocalityWithoutRetainingQueryStorage) {
  for (uint32_t node : {0u, 7u, UINT32_MAX}) {
    SCOPED_TRACE(node);
    native_.host_numa_node = node;
    iree_hal_amd_gpu_context_t* context = nullptr;
    IREE_ASSERT_OK(Allocate(&context));
    EXPECT_EQ(context->host_numa_node, node);
    EXPECT_EQ(context->endpoint_info.next, nullptr);
    iree_hal_amd_gpu_context_free(context);
  }
}

TEST_F(ContextTest, NoPhysicalLocalStorageStillHasSystemStorage) {
  native_.scope_count = 0;
  iree_hal_amd_gpu_context_t* context = nullptr;
  IREE_ASSERT_OK(Allocate(&context));
  EXPECT_EQ(context->memory_scope_count, 0u);
  EXPECT_EQ(context->memory_scopes, nullptr);
  EXPECT_EQ(context->fabric, fabric_);
  iree_hal_amd_gpu_context_free(context);
}

TEST_F(ContextTest, NoQueueFamiliesPreservesNativeMemoryContext) {
  native_.family_count = 0;
  const amdf_endpoint_id_t id = {{37, 0}};
  iree_hal_amd_gpu_context_t* context = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_gpu_context_allocate(
      fabric_, &id, {}, iree_allocator_system(), &context));
  ASSERT_NE(context, nullptr);
  EXPECT_EQ(context->endpoint_info.queue_family_count, 0u);
  EXPECT_EQ(context->families, nullptr);
  EXPECT_EQ(context->memory_scope_count, 2u);
  EXPECT_TRUE(native_.device_live);
  EXPECT_FALSE(native_.event_live);
  iree_hal_amd_gpu_context_free(context);
  EXPECT_EQ(native_.released, (std::vector<std::string>{"device", "endpoint"}));
}

TEST_F(ContextTest, EveryNativeConstructionFailureUnwindsAcquiredOwners) {
  iree_hal_amd_gpu_context_t* context = nullptr;
  IREE_ASSERT_OK(Allocate(&context));
  const uint32_t call_count = native_.call_count;
  iree_hal_amd_gpu_context_free(context);
  for (uint32_t failure = 1; failure <= call_count; ++failure) {
    SCOPED_TRACE(failure);
    native_.call_count = 0;
    native_.fail_call = failure;
    context = nullptr;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, Allocate(&context));
    EXPECT_EQ(context, nullptr);
    EXPECT_FALSE(native_.endpoint_live);
    EXPECT_FALSE(native_.device_live);
    EXPECT_FALSE(native_.event_live);
    EXPECT_EQ(iree_atomic_ref_count_load(&fabric_->ref_count), 1);
  }
}

TEST_F(ContextTest, FailedCleanupPreservesBorrowedParentsAndReportsFailure) {
  for (const char* boundary : {"event", "device", "endpoint"}) {
    SCOPED_TRACE(boundary);
    iree_hal_amd_gpu_context_t* context = nullptr;
    IREE_ASSERT_OK(Allocate(&context));
    native_.fail_release = boundary;
    iree_hal_amd_gpu_context_free(context);
    EXPECT_EQ(native_.event_live, native_.fail_release == "event");
    EXPECT_EQ(native_.device_live, native_.fail_release != "endpoint");
    EXPECT_TRUE(native_.endpoint_live);
    EXPECT_EQ(iree_atomic_ref_count_load(&fabric_->ref_count), 2);
    ASSERT_EQ(native_.reports.size(), 1u);
    const std::string operation =
        native_.fail_release == "event"    ? "gpu.event_destroy"
        : native_.fail_release == "device" ? "device_destroy"
                                           : "endpoint_close";
    EXPECT_EQ(native_.reports[0], operation);

    // The dependency now permits teardown. The saved, preserved owner remains
    // available to the test, and already-consumed children must not be retried.
    native_.fail_release.clear();
    iree_hal_amd_gpu_context_free(context);
    EXPECT_EQ(native_.released,
              (std::vector<std::string>{"event", "device", "endpoint"}));
    native_.released.clear();
    native_.reports.clear();
  }
}

TEST_F(ContextTest, FailedChildJoinPreservesTheCompleteNativeOwner) {
  iree_hal_amd_gpu_context_t* context = nullptr;
  IREE_ASSERT_OK(Allocate(&context));
  iree_atomic_store(&context->cleanup_blocked, 1, iree_memory_order_relaxed);
  iree_hal_amd_gpu_context_free(context);
  EXPECT_TRUE(native_.event_live);
  EXPECT_TRUE(native_.device_live);
  EXPECT_TRUE(native_.endpoint_live);
  EXPECT_TRUE(native_.released.empty());
  EXPECT_EQ(iree_atomic_ref_count_load(&fabric_->ref_count), 2);

  // The controlled dependency has no remaining child. Reclaim only this test
  // fixture; production cannot clear the latch after an unproven native join.
  iree_atomic_store(&context->cleanup_blocked, 0, iree_memory_order_relaxed);
  iree_hal_amd_gpu_context_free(context);
}

// Only native storage is substituted. Context lifetime, the shared allocation
// domain, request publication, and callback joins use their production paths.
struct NativeBacking {
  struct Memory {
    // Native allocator owning this dependency handle.
    NativeBacking* owner;
    // Achieved native extent in bytes.
    uint64_t length;
  };

  static amdf_status_t AMDF_CALL
  QueryScope(amdf_memory_scope_t*, amdf_memory_scope_info_t* out_info) {
    out_info->kind = AMDF_MEMORY_SCOPE_KIND_SYSTEM;
    out_info->memory_profile_count = 1;
    out_info->capacity_byte_length = 4096;
    return AMDF_STATUS_OK;
  }

  static amdf_status_t AMDF_CALL Allocate(
      amdf_memory_scope_t* scope, const amdf_memory_create_info_t* info,
      amdf_memory_t** out_memory, amdf_memory_create_result_t* out_result) {
    if (out_result) {
      *out_result = {.access_ordinal = UINT32_MAX};
    }
    auto* self = reinterpret_cast<NativeBacking*>(scope);
    EXPECT_TRUE(self->native->device_live);
    self->threads.push_back(std::this_thread::get_id());
    if (++self->allocate_count == self->fail_allocate) {
      if (out_result) {
        out_result->failed_step = AMDF_MEMORY_CREATE_STEP_ALLOCATE_BACKING;
      }
      return amdf_make_api_status(AMDF_STATUS_CODE_RESOURCE_EXHAUSTED);
    }
    ++self->native->memory_count;
    *out_memory =
        reinterpret_cast<amdf_memory_t*>(new Memory{self, info->byte_length});
    return AMDF_STATUS_OK;
  }

  static amdf_status_t AMDF_CALL Query(amdf_memory_t* handle,
                                       amdf_memory_info_t* out_info) {
    auto* memory = reinterpret_cast<Memory*>(handle);
    out_info->byte_length = memory->length;
    out_info->alignment = 64;
    out_info->native_allocation_byte_length = memory->length;
    out_info->native_allocation_granularity = 64;
    return AMDF_STATUS_OK;
  }

  static amdf_status_t AMDF_CALL
  Free(amdf_memory_t* handle, amdf_memory_release_info_t* out_release_info) {
    if (out_release_info) {
      *out_release_info = {};
    }
    auto* memory = reinterpret_cast<Memory*>(handle);
    auto* self = memory->owner;
    EXPECT_TRUE(self->native->device_live);
    self->threads.push_back(std::this_thread::get_id());
    if (self->free_entered) {
      self->free_entered->set_value();
      self->free_resume.wait();
      self->free_entered = nullptr;
    }
    --self->native->memory_count;
    ++self->free_count;
    delete memory;
    return AMDF_STATUS_OK;
  }

  // Native device whose destruction requires every backing to have retired.
  NativeState* native = nullptr;
  // Number of native allocation attempts, including the selected failure.
  uint32_t allocate_count = 0;
  // Number of native owners consumed by release or rollback.
  uint32_t free_count = 0;
  // Native allocation to reject, or zero for successful acquisition.
  uint32_t fail_allocate = 0;
  // Worker observed by each native storage operation.
  std::vector<std::thread::id> threads;
  // Optional explicit gate at the native free boundary.
  std::promise<void>* free_entered = nullptr;
  // Permission to return from the held native free.
  std::shared_future<void> free_resume;
};

class ContextMemoryTest : public ContextTest {
 protected:
  void SetUp() override {
    ContextTest::SetUp();
    native_backing_.native = &native_;
    api_.memory_scope_query_info = NativeBacking::QueryScope;
    api_.memory_create = NativeBacking::Allocate;
    api_.memory_query_info = NativeBacking::Query;
    api_.memory_destroy = NativeBacking::Free;
    options_.scope = reinterpret_cast<amdf_memory_scope_t*>(&native_backing_);
    options_.profile.memory_class = AMDF_MEMORY_CLASS_SYSTEM;
    options_.profile.roles = AMDF_MEMORY_PROFILE_ROLE_CREATE;
    options_.profile.allocation.byte_length_granularity = 64;
    options_.profile.allocation.minimum_alignment = 64;
    options_.profile.allocation.maximum_byte_length = 4096;
    IREE_ASSERT_OK(Allocate(&context_));
    IREE_ASSERT_OK(
        iree_hal_amd_gpu_context_prepare_memory(context_, UINT32_MAX));
  }

  void TearDown() override {
    iree_hal_amd_gpu_context_free(context_);
    EXPECT_EQ(native_.memory_count, 0u);
    ContextTest::TearDown();
  }

  // The fixture observes asynchronous completion before inspecting dependency
  // state. Production construction calls the native allocator directly.
  iree_status_t Acquire(iree_host_size_t count,
                        const iree_hal_amd_fabric_memory_request_t* requests,
                        iree_hal_amd_fabric_memory_t* memories) {
    std::promise<iree::Status> completed;
    iree_hal_amd_gpu_memory_acquire_t operation;
    iree_hal_amd_gpu_context_acquire_memory(
        context_, count, requests, memories,
        {[](void* user_data, iree_status_t status) {
           static_cast<std::promise<iree::Status>*>(user_data)->set_value(
               iree::Status(std::move(status)));
         },
         &completed},
        &operation);
    auto status = completed.get_future().get();
    iree_hal_amd_gpu_context_join_memory(context_);
    return status.release();
  }

  void Release(iree_host_size_t count, iree_hal_amd_fabric_memory_t* memories) {
    std::promise<void> completed;
    iree_hal_amd_gpu_memory_release_t operation;
    iree_hal_amd_gpu_context_release_memory(
        context_, count, memories,
        {[](void* user_data) {
           static_cast<std::promise<void>*>(user_data)->set_value();
         },
         &completed},
        &operation);
    completed.get_future().get();
    iree_hal_amd_gpu_context_join_memory(context_);
  }

  // Native dependency outlives context cleanup and all worker callbacks.
  NativeBacking native_backing_;
  // Qualified native acquisition geometry borrowed by every request.
  iree_hal_amd_fabric_memory_options_t options_ = {};
  // Unique native owner, freed on this fixture unless transferred to teardown.
  iree_hal_amd_gpu_context_t* context_ = nullptr;
};

TEST_F(ContextMemoryTest, AsyncBatchesUseSharedNativeDomain) {
  iree_hal_amd_fabric_allocation_queue_t* shared = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_fabric_acquire_allocation_queue(
      fabric_, &context_->endpoint_info.id, UINT32_MAX, &shared));
  EXPECT_EQ(context_->memory.queue, shared);
  iree_hal_amd_fabric_release_allocation_queue(fabric_, shared);

  const iree_hal_amd_fabric_memory_request_t requests[] = {
      {&options_, 65, 16}, {&options_, 130, 16}, {&options_, 195, 16}};
  iree_hal_amd_fabric_memory_t memories[IREE_ARRAYSIZE(requests)] = {};
  IREE_ASSERT_OK(Acquire(IREE_ARRAYSIZE(requests), requests, memories));
  for (size_t i = 0; i < IREE_ARRAYSIZE(requests); ++i) {
    EXPECT_NE(memories[i].handle, nullptr);
    EXPECT_EQ(memories[i].info.byte_length, 128u + 64u * i);
  }
  Release(IREE_ARRAYSIZE(memories), memories);
  iree_hal_amd_gpu_context_join_memory(context_);
  EXPECT_EQ(native_backing_.allocate_count, 3u);
  EXPECT_EQ(native_backing_.free_count, 3u);
  ASSERT_EQ(native_backing_.threads.size(), 6u);
  for (auto thread : native_backing_.threads) {
    EXPECT_EQ(thread, native_backing_.threads.front());
    EXPECT_NE(thread, std::this_thread::get_id());
  }
}

TEST_F(ContextMemoryTest, FailedBatchReturnsEveryPartialOwnerBeforeCompletion) {
  native_backing_.fail_allocate = 3;
  const iree_hal_amd_fabric_memory_request_t requests[] = {
      {&options_, 64, 64}, {&options_, 128, 64}, {&options_, 192, 64}};
  iree_hal_amd_fabric_memory_t memories[IREE_ARRAYSIZE(requests)] = {};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        Acquire(IREE_ARRAYSIZE(requests), requests, memories));
  iree_hal_amd_gpu_context_join_memory(context_);
  for (auto& memory : memories) {
    EXPECT_EQ(memory.handle, nullptr);
  }
  EXPECT_EQ(native_backing_.free_count, 2u);
  EXPECT_EQ(native_.memory_count, 0u);
}

TEST_F(ContextMemoryTest, ReportsOriginalAllocationAndScopeQueryFailures) {
  native_backing_.fail_allocate = 1;
  api_.memory_scope_query_info = [](amdf_memory_scope_t*,
                                    amdf_memory_scope_info_t*) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
  };
  const iree_hal_amd_fabric_memory_request_t request = {&options_, 192, 64};
  iree_hal_amd_fabric_memory_t memory = {};
  iree_status_t status = Acquire(1, &request, &memory);
  const std::string expected = iree::Status::ToString(status);
  native_.allocation_failure = status;
  iree_hal_amd_gpu_context_report_status(context_, nullptr, status);
  native_.allocation_failure = iree_ok_status();
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
  ASSERT_EQ(native_.reports.size(), 1u);
  EXPECT_EQ(native_.reports.front(), expected);
  if constexpr (IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS) {
    EXPECT_NE(expected.find("byte_length=192"), std::string::npos);
    EXPECT_NE(expected.find("memory_scope_query_info"), std::string::npos);
  }
}

TEST_F(ContextMemoryTest, CallbackCanReuseAndFreeItsCapture) {
  struct Capture {
    // Borrowed native owner protected by the outstanding batch join.
    iree_hal_amd_gpu_context_t* context;
    // Geometry borrowed by native acquisition.
    iree_hal_amd_fabric_memory_request_t request;
    // Acquired native owner transferred immediately into release.
    iree_hal_amd_fabric_memory_t memory;
    // Presecured operation storage reused from its terminal callback.
    union {
      iree_hal_amd_gpu_memory_acquire_t acquire;
      iree_hal_amd_gpu_memory_release_t release;
    } operation;
    // Final result observer, independent of the reclaimable capture.
    std::promise<iree::Status>* completed;
  };
  for (uint32_t i = 0; i < 128; ++i) {
    std::promise<iree::Status> completed;
    auto* capture = new Capture{
        .context = context_,
        .request = {&options_, 64, 64},
        .memory = {},
        .operation = {},
        .completed = &completed,
    };
    const iree_hal_amd_fabric_memory_callback_t acquired = {
        .fn =
            [](void* user_data, iree_status_t status) {
              auto* capture = static_cast<Capture*>(user_data);
              if (!iree_status_is_ok(status)) {
                auto* completed = capture->completed;
                delete capture;
                completed->set_value(iree::Status(std::move(status)));
                return;
              }
              const iree_hal_amd_fabric_memory_release_callback_t released = {
                  .fn =
                      [](void* user_data) {
                        auto* capture = static_cast<Capture*>(user_data);
                        EXPECT_EQ(capture->memory.handle, nullptr);
                        auto* completed = capture->completed;
                        delete capture;
                        completed->set_value(iree::Status());
                      },
                  .user_data = capture,
              };
              iree_hal_amd_gpu_context_release_memory(
                  capture->context, 1, &capture->memory, released,
                  &capture->operation.release);
            },
        .user_data = capture,
    };
    iree_hal_amd_gpu_context_acquire_memory(context_, 1, &capture->request,
                                            &capture->memory, acquired,
                                            &capture->operation.acquire);
    IREE_ASSERT_OK(completed.get_future().get());
    iree_hal_amd_gpu_context_join_memory(context_);
  }
  iree_hal_amd_gpu_context_join_memory(context_);
  EXPECT_EQ(native_backing_.allocate_count, 128u);
  EXPECT_EQ(native_backing_.free_count, 128u);
}

TEST_F(ContextMemoryTest, NativeTeardownJoinsReleaseOnItsOwnThread) {
  struct Capture {
    // Presecured release descriptor, consumed before host storage is reclaimed.
    iree_hal_amd_gpu_memory_release_t operation;
    // Last native backing borrowing the device address domain.
    iree_hal_amd_fabric_memory_t memory;
  };
  auto* capture = new Capture{};
  const iree_hal_amd_fabric_memory_request_t request = {&options_, 64, 64};
  IREE_ASSERT_OK(Acquire(1, &request, &capture->memory));
  std::promise<void> entered, resume;
  native_backing_.free_entered = &entered;
  native_backing_.free_resume = resume.get_future().share();
  iree_hal_amd_gpu_context_release_memory(
      context_, 1, &capture->memory,
      {
          .fn =
              [](void* user_data) { delete static_cast<Capture*>(user_data); },
          .user_data = capture,
      },
      &capture->operation);
  entered.get_future().get();
  std::promise<void> teardown_started;
  std::thread teardown([&, context = std::exchange(context_, nullptr)] {
    teardown_started.set_value();
    iree_hal_amd_gpu_context_free(context);
  });
  const auto teardown_thread = teardown.get_id();
  teardown_started.get_future().get();
  resume.set_value();
  teardown.join();
  EXPECT_EQ(native_backing_.free_count, 1u);
  EXPECT_EQ(native_.destruction_thread, teardown_thread);
  EXPECT_NE(native_.destruction_thread, native_backing_.threads.front());
}

TEST_F(ContextMemoryTest, ConcurrentCallersRetainAsyncBatchesUntilCompletion) {
  std::array<std::thread, 8> callers;
  for (auto& caller : callers) {
    caller = std::thread([&] {
      const iree_hal_amd_fabric_memory_request_t request = {&options_, 64, 64};
      for (uint32_t i = 0; i < 64; ++i) {
        iree_hal_amd_fabric_memory_t memory = {};
        IREE_ASSERT_OK(Acquire(1, &request, &memory));
        Release(1, &memory);
        EXPECT_EQ(memory.handle, nullptr);
      }
    });
  }
  for (auto& caller : callers) {
    caller.join();
  }
  iree_hal_amd_gpu_context_join_memory(context_);
  EXPECT_EQ(native_backing_.allocate_count, 512u);
  EXPECT_EQ(native_backing_.free_count, 512u);
}

TEST_F(ContextMemoryTest, ConstructionRollbackCanReattachSharedDomain) {
  iree_hal_amd_gpu_context_deinitialize_memory(context_);
  EXPECT_EQ(context_->memory.queue, nullptr);
  iree_hal_amd_gpu_context_deinitialize_memory(context_);
  IREE_ASSERT_OK(iree_hal_amd_gpu_context_prepare_memory(context_, UINT32_MAX));
  const iree_hal_amd_fabric_memory_request_t request = {&options_, 64, 64};
  iree_hal_amd_fabric_memory_t memory = {};
  IREE_ASSERT_OK(Acquire(1, &request, &memory));
  Release(1, &memory);
}

}  // namespace
