// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/hostcall.h"

#include <string.h>

#include "iree/base/internal/math.h"
#include "iree/hal/driver/amd/status.h"

// Native USER signal ABI shared with the shader feedback channel.
enum {
  IREE_HAL_AMD_GPU_HOSTCALL_SIGNAL_LENGTH = 64,
  IREE_HAL_AMD_GPU_HOSTCALL_SIGNAL_VALUE_OFFSET = 8,
  IREE_HAL_AMD_GPU_HOSTCALL_SIGNAL_MAILBOX_OFFSET = 16,
  IREE_HAL_AMD_GPU_HOSTCALL_SIGNAL_EVENT_ID_OFFSET = 24,
};

const iree_hal_hostcall_provider_t* iree_hal_amd_gpu_hostcall_find_provider(
    const iree_hal_device_create_params_t* create_params) {
  for (const iree_hal_device_create_params_extension_t* extension =
           (const iree_hal_device_create_params_extension_t*)
               create_params->next;
       extension;
       extension =
           (const iree_hal_device_create_params_extension_t*)extension->next) {
    if (extension->type ==
        IREE_HAL_DEVICE_CREATE_PARAMS_EXTENSION_TYPE_HOSTCALL_PROVIDER) {
      return &((const iree_hal_hostcall_provider_extension_t*)extension)
                  ->provider;
    }
  }
  return NULL;
}

bool iree_hal_amd_gpu_hostcall_is_supported(
    const iree_hal_amd_gpu_context_t* context) {
  // The compiler signal ABI uses one ID for the mailbox and the sendmsg.
  return context->event &&
         context->event_info.format == AMDF_GPU_EVENT_FORMAT_KFD_SIGNAL &&
         context->event_info.format_version == 1 &&
         context->event_info.trigger_data ==
             context->event_info.interrupt_context;
}

void iree_hal_amd_gpu_hostcall_initialize(
    iree_hal_amd_gpu_context_t* context, iree_hal_device_t* device,
    const iree_hal_hostcall_provider_t* provider,
    const iree_hal_amd_fabric_memory_options_t* memory,
    iree_hal_amd_gpu_hostcall_t* out_hostcall) {
  *out_hostcall = (iree_hal_amd_gpu_hostcall_t){0};
  out_hostcall->context = context;
  out_hostcall->device = device;
  if (provider) {
    out_hostcall->provider = *provider;
  }
  out_hostcall->memory = memory;
  iree_slim_mutex_initialize(&out_hostcall->mutex);
  iree_notification_initialize(&out_hostcall->request_notification);
  iree_notification_initialize(&out_hostcall->served_notification);
}

// Releases the service thread, provider state and native storage. Called with
// the mutex held or after every other access has joined.
static void iree_hal_amd_gpu_hostcall_release(
    iree_hal_amd_gpu_hostcall_t* hostcall) {
  if (hostcall->thread) {
    // The thread finishes its pending pass, then exits; the final release from
    // this thread waits for it, so the provider is idle below.
    iree_atomic_store(&hostcall->stop, 1, iree_memory_order_release);
    iree_notification_post(&hostcall->request_notification, IREE_ALL_WAITERS);
    iree_thread_release(hostcall->thread);
    hostcall->thread = NULL;
    iree_atomic_store(&hostcall->stop, 0, iree_memory_order_relaxed);
  }
  // A context published by a failed provider initialization is deinitialized
  // exactly once while the allocation and notification are still live.
  if (hostcall->provider_context) {
    hostcall->provider.deinitialize(hostcall->provider_context);
    hostcall->provider_context = NULL;
  }
  iree_hal_amd_fabric_memory_deinitialize(
      hostcall->context->api, hostcall->context->event_sink, &hostcall->shared);
  hostcall->shared = (iree_hal_amd_fabric_memory_t){0};
  hostcall->notification_value = NULL;
}

void iree_hal_amd_gpu_hostcall_deinitialize(
    iree_hal_amd_gpu_hostcall_t* hostcall) {
  if (!hostcall->context) {
    return;
  }
  iree_hal_amd_gpu_hostcall_release(hostcall);
  iree_atomic_store(&hostcall->buffer_address, 0, iree_memory_order_relaxed);
  iree_notification_deinitialize(&hostcall->request_notification);
  iree_notification_deinitialize(&hostcall->served_notification);
  iree_slim_mutex_deinitialize(&hostcall->mutex);
  hostcall->context = NULL;
}

// Handles a terminal provider error from the serialized service pass. Reports
// the status, stops servicing, and refuses further dispatches that need the
// service; it never touches the queues.
static void iree_hal_amd_gpu_hostcall_error(void* user_data,
                                            iree_status_t status) {
  iree_hal_amd_gpu_hostcall_t* hostcall = user_data;
  iree_hal_amd_gpu_context_report_status(hostcall->context, hostcall->device,
                                         status);
  const iree_status_code_t code = iree_status_code(status);
  iree_status_free(status);
  int32_t expected = IREE_STATUS_OK;
  iree_atomic_compare_exchange_strong(&hostcall->failure_code, &expected,
                                      (int32_t)code, iree_memory_order_acq_rel,
                                      iree_memory_order_acquire);
}

static bool iree_hal_amd_gpu_hostcall_has_work(void* user_data) {
  iree_hal_amd_gpu_hostcall_t* hostcall = user_data;
  return iree_atomic_load(&hostcall->requested, iree_memory_order_acquire) !=
             iree_atomic_load(&hostcall->served, iree_memory_order_relaxed) ||
         iree_atomic_load(&hostcall->stop, iree_memory_order_acquire) != 0;
}

// Runs the provider, one pass per batch of requests. Pending requests are
// served before a stop request is honored.
static int iree_hal_amd_gpu_hostcall_service_thread(void* user_data) {
  iree_hal_amd_gpu_hostcall_t* hostcall = user_data;
  int64_t served = 0;
  while (true) {
    iree_notification_await(&hostcall->request_notification,
                            iree_hal_amd_gpu_hostcall_has_work, hostcall,
                            iree_infinite_timeout());
    const int64_t target =
        iree_atomic_load(&hostcall->requested, iree_memory_order_acquire);
    if (target != served) {
      if (!iree_atomic_load(&hostcall->failure_code,
                            iree_memory_order_acquire)) {
        hostcall->provider.service(hostcall->provider_context);
      }
      served = target;
      iree_atomic_store(&hostcall->served, served, iree_memory_order_release);
      iree_notification_post(&hostcall->served_notification, IREE_ALL_WAITERS);
      continue;
    }
    if (iree_atomic_load(&hostcall->stop, iree_memory_order_acquire)) {
      return 0;
    }
  }
}

static iree_status_t iree_hal_amd_gpu_hostcall_provision(
    iree_hal_amd_gpu_hostcall_t* hostcall) {
  iree_hal_amd_gpu_context_t* context = hostcall->context;
  const iree_hal_hostcall_provider_t* provider = &hostcall->provider;
  if (!iree_hal_amd_gpu_hostcall_is_supported(context)) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "GPU hostcall requires native shader notification "
                            "operands supported by the executable signal ABI");
  }
  const iree_hal_hostcall_provider_device_info_t device_info = {
      .physical_device_ordinal = 0,
      .execution_unit_count = context->target_info.compute.compute_unit_count,
      .maximum_resident_subgroup_count =
          context->target_info.compute.maximum_wave_count_per_compute_unit,
  };
  iree_hal_hostcall_provider_requirements_t requirements = {0};
  IREE_RETURN_IF_ERROR(provider->query_requirements(
      provider->user_data, &device_info, &requirements));
  if (!requirements.allocation_size || !requirements.allocation_alignment ||
      !iree_host_size_is_power_of_two(requirements.allocation_alignment) ||
      requirements.allocation_size >
          IREE_HAL_AMD_GPU_HOSTCALL_MAXIMUM_BYTE_LENGTH) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "hostcall provider returned invalid allocation requirements: "
        "size=%" PRIhsz " (limit %u), alignment=%" PRIhsz,
        requirements.allocation_size,
        (unsigned)IREE_HAL_AMD_GPU_HOSTCALL_MAXIMUM_BYTE_LENGTH,
        requirements.allocation_alignment);
  }
  if (requirements.notification_type !=
      IREE_HAL_HOSTCALL_NOTIFICATION_TYPE_HSA_SIGNAL) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "hostcall provider notification type %u is unsupported",
        (unsigned)requirements.notification_type);
  }
  // The notification signal occupies the first 64 bytes; provider bytes follow
  // at the first offset meeting the provider's alignment.
  const iree_host_size_t alignment =
      iree_max(requirements.allocation_alignment,
               (iree_host_size_t)IREE_HAL_AMD_GPU_HOSTCALL_SIGNAL_LENGTH);
  iree_host_size_t provider_offset = 0;
  iree_host_size_t total_size = 0;
  if (!iree_host_size_checked_align(IREE_HAL_AMD_GPU_HOSTCALL_SIGNAL_LENGTH,
                                    requirements.allocation_alignment,
                                    &provider_offset) ||
      !iree_host_size_checked_add(provider_offset, requirements.allocation_size,
                                  &total_size)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "hostcall allocation size overflows");
  }

  iree_status_t status = iree_hal_amd_fabric_memory_allocate(
      context->api, hostcall->memory, total_size, alignment,
      context->event_sink, &hostcall->shared, NULL);
  uint64_t base_address = 0;
  if (iree_status_is_ok(status)) {
    // The access info's own operation masks describe what the command
    // processor can do to the backing. Shader transactions are qualified
    // separately, through the program atomics extension.
    amdf_memory_program_atomics_t program = {
        .type = AMDF_STRUCTURE_TYPE_MEMORY_PROGRAM_ATOMICS,
        .structure_size = sizeof(program),
    };
    amdf_memory_access_info_t access = {
        .type = AMDF_STRUCTURE_TYPE_MEMORY_ACCESS_INFO,
        .structure_size = sizeof(access),
        .next = &program,
    };
    status =
        IREE_HAL_AMD_STATUS_FROM_AMDF(context->api->memory_query_access_info(
                                          hostcall->shared.handle, 0, &access),
                                      "hostcall memory access");
    // Shader notification uses 64-bit ADD; the packet stacks use 64-bit
    // exchange and compare-exchange, and the host observes all of them, so
    // the shader transactions must be system scope.
    const uint64_t required_atomics = AMDF_ATOMIC_OPERATION_ADD |
                                      AMDF_ATOMIC_OPERATION_EXCHANGE |
                                      AMDF_ATOMIC_OPERATION_COMPARE_EXCHANGE;
    if (iree_status_is_ok(status) && (program.operations.system_scope_64 &
                                      required_atomics) != required_atomics) {
      status = iree_make_status(
          IREE_STATUS_UNAVAILABLE,
          "GPU hostcall requires shader memory transactions supporting "
          "system-scope 64-bit atomic add, exchange and compare-exchange; "
          "native backing supports operation mask 0x%016" PRIX64,
          program.operations.system_scope_64);
    }
  }
  if (iree_status_is_ok(status)) {
    if (!iree_all_bits_set(hostcall->shared.host_properties,
                           IREE_HAL_HOST_MEMORY_PROPERTY_WRITE_BACK)) {
      status = iree_make_status(IREE_STATUS_UNAVAILABLE,
                                "GPU hostcall requires coherent write-back "
                                "host memory");
    } else {
      status = IREE_HAL_AMD_STATUS_FROM_AMDF(
          context->api->memory_query_address(hostcall->shared.handle, 0,
                                             AMDF_MEMORY_ADDRESS_GPU,
                                             &base_address),
          "hostcall memory address");
    }
  }
  if (iree_status_is_ok(status)) {
    uint8_t* base = hostcall->shared.contents.data;
    memset(base, 0, total_size);
    // Native USER signal: kind, value, mailbox, and event ID at ABI offsets.
    iree_unaligned_store_le_u64(base, 1);
    iree_unaligned_store_le_u64(
        base + IREE_HAL_AMD_GPU_HOSTCALL_SIGNAL_MAILBOX_OFFSET,
        context->event_info.mailbox_address);
    iree_unaligned_store_le_u32(
        base + IREE_HAL_AMD_GPU_HOSTCALL_SIGNAL_EVENT_ID_OFFSET,
        context->event_info.trigger_data);
    hostcall->notification_value =
        (iree_atomic_int64_t*)(base +
                               IREE_HAL_AMD_GPU_HOSTCALL_SIGNAL_VALUE_OFFSET);
    const iree_hal_hostcall_notification_t notification = {
        .type = IREE_HAL_HOSTCALL_NOTIFICATION_TYPE_HSA_SIGNAL,
        .token = base_address,
    };
    const iree_hal_hostcall_error_callback_t error_callback = {
        .fn = iree_hal_amd_gpu_hostcall_error,
        .user_data = hostcall,
    };
    status =
        provider->initialize(provider->user_data, &device_info,
                             iree_make_byte_span(base + provider_offset,
                                                 requirements.allocation_size),
                             base_address + provider_offset, notification,
                             error_callback, &hostcall->provider_context);
    if (iree_status_is_ok(status) && !hostcall->provider_context) {
      status = iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "hostcall provider initialization returned no context");
    }
  }
  if (iree_status_is_ok(status)) {
    iree_atomic_store(&hostcall->requested, 0, iree_memory_order_relaxed);
    iree_atomic_store(&hostcall->served, 0, iree_memory_order_relaxed);
    iree_atomic_store(&hostcall->stop, 0, iree_memory_order_relaxed);
    iree_thread_create_params_t thread_params;
    memset(&thread_params, 0, sizeof(thread_params));
    thread_params.name = iree_make_cstring_view("hrx-hostcall");
    status = iree_thread_create(iree_hal_amd_gpu_hostcall_service_thread,
                                hostcall, thread_params,
                                context->host_allocator, &hostcall->thread);
  }
  if (iree_status_is_ok(status)) {
    // Publish only after every field above is written; the completion worker
    // and concurrent dispatch preparation acquire-load this address.
    iree_atomic_store(&hostcall->buffer_address,
                      (int64_t)(base_address + provider_offset),
                      iree_memory_order_release);
  } else {
    iree_hal_amd_gpu_hostcall_release(hostcall);
  }
  return status;
}

iree_status_t iree_hal_amd_gpu_hostcall_acquire(
    iree_hal_amd_gpu_hostcall_t* hostcall, uint64_t* out_buffer_address) {
  *out_buffer_address = 0;
  if (!hostcall || !hostcall->provider.query_requirements ||
      !hostcall->provider.initialize || !hostcall->provider.service ||
      !hostcall->provider.deinitialize) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "kernel requires the hostcall argument service but no hostcall "
        "provider was supplied when the device was created");
  }
  const int32_t failure =
      iree_atomic_load(&hostcall->failure_code, iree_memory_order_acquire);
  if (failure) {
    return iree_make_status((iree_status_code_t)failure,
                            "GPU hostcall provider failed");
  }
  int64_t address =
      iree_atomic_load(&hostcall->buffer_address, iree_memory_order_acquire);
  if (!address) {
    iree_slim_mutex_lock(&hostcall->mutex);
    address =
        iree_atomic_load(&hostcall->buffer_address, iree_memory_order_acquire);
    iree_status_t status = iree_ok_status();
    if (!address) {
      status = iree_hal_amd_gpu_hostcall_provision(hostcall);
      address = iree_atomic_load(&hostcall->buffer_address,
                                 iree_memory_order_relaxed);
    }
    iree_slim_mutex_unlock(&hostcall->mutex);
    IREE_RETURN_IF_ERROR(status);
  }
  *out_buffer_address = (uint64_t)address;
  return iree_ok_status();
}

iree_status_t iree_hal_amd_gpu_hostcall_resolve(
    iree_hal_amd_gpu_hostcall_t* hostcall,
    const iree_hal_amd_gpu_kernarg_layout_t* layout,
    uint64_t* out_buffer_address) {
  *out_buffer_address = 0;
  if (!(layout->requirements & IREE_HAL_AMD_GPU_KERNARG_REQUIREMENT_HOSTCALL)) {
    return iree_ok_status();
  }
  return iree_hal_amd_gpu_hostcall_acquire(hostcall, out_buffer_address);
}

// Posts one service request and returns the request's sequence number.
static int64_t iree_hal_amd_gpu_hostcall_request(
    iree_hal_amd_gpu_hostcall_t* hostcall) {
  const int64_t sequence = iree_atomic_fetch_add(&hostcall->requested, 1,
                                                 iree_memory_order_release) +
                           1;
  iree_notification_post(&hostcall->request_notification, IREE_ALL_WAITERS);
  return sequence;
}

typedef struct iree_hal_amd_gpu_hostcall_wait_t {
  iree_hal_amd_gpu_hostcall_t* hostcall;
  int64_t sequence;
} iree_hal_amd_gpu_hostcall_wait_t;

static bool iree_hal_amd_gpu_hostcall_is_served(void* user_data) {
  const iree_hal_amd_gpu_hostcall_wait_t* wait = user_data;
  return iree_atomic_load(&wait->hostcall->served, iree_memory_order_acquire) >=
         wait->sequence;
}

bool iree_hal_amd_gpu_hostcall_poll(
    void* user_data, amdf_status_t wait_status,
    iree_hal_amd_gpu_completion_scope_t* scope,
    iree_hal_amd_gpu_completion_wait_t* out_wait,
    iree_hal_amd_gpu_completion_copy_t* out_copy) {
  iree_hal_amd_gpu_hostcall_t* hostcall = user_data;
  if (!amdf_status_is_ok(wait_status) ||
      !iree_atomic_load(&hostcall->buffer_address, iree_memory_order_acquire)) {
    return false;
  }
  // Snapshot before requesting: a request pushed after the provider detaches
  // its ready chain advances the value again and requests another drain.
  // Requests never keep an idle worker polling; the native notification wakes
  // it.
  const int64_t value =
      iree_atomic_load(hostcall->notification_value, iree_memory_order_acquire);
  *out_wait = (iree_hal_amd_gpu_completion_wait_t){
      .address = hostcall->notification_value,
      .value = value,
      .is_64_bit = true};
  if (value != hostcall->serviced_value) {
    hostcall->serviced_value = value;
    iree_hal_amd_gpu_hostcall_request(hostcall);
  }
  return false;
}

void iree_hal_amd_gpu_hostcall_drain(iree_hal_amd_gpu_hostcall_t* hostcall) {
  if (!iree_atomic_load(&hostcall->buffer_address, iree_memory_order_acquire)) {
    return;
  }
  hostcall->serviced_value =
      iree_atomic_load(hostcall->notification_value, iree_memory_order_acquire);
  iree_hal_amd_gpu_hostcall_wait_t wait = {
      .hostcall = hostcall,
      .sequence = iree_hal_amd_gpu_hostcall_request(hostcall),
  };
  iree_notification_await(&hostcall->served_notification,
                          iree_hal_amd_gpu_hostcall_is_served, &wait,
                          iree_infinite_timeout());
}
