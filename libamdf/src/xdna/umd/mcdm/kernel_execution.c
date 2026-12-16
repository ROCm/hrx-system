// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/xdna/umd/mcdm/kernel_execution.h"

#include <ntstatus.h>
#include <stddef.h>
#include <string.h>

#include "libamdf/src/allocator.h"
#include "libamdf/src/atomics.h"
#include "libamdf/src/platform/native_event.h"
#include "libamdf/src/platform/wait.h"
#include "libamdf/src/wait.h"
#include "libamdf/src/xdna/bootstrap.h"
#include "libamdf/src/xdna/elf_packet.h"
#include "libamdf/src/xdna/umd/mcdm/context.h"
#include "libamdf/src/xdna/umd/mcdm/submission.h"

enum {
  AMDF_WINDOWS_WAIT_SIGNALED = 0,
  // Page-rounded transport extent, including every supported native header.
  AMDF_WINDOWS_XDNA_KERNEL_EXECUTION_PACKET_STRIDE = 8192,
  // The first page holds the context PDI. Each subsequent cell holds one list.
  AMDF_WINDOWS_XDNA_KERNEL_EXECUTION_LIST_CAPACITY = 7,
};

typedef enum amdf_windows_xdna_kernel_execution_preparation_phase_e {
  AMDF_WINDOWS_XDNA_KERNEL_EXECUTION_PHASE_INERT = 0,
  AMDF_WINDOWS_XDNA_KERNEL_EXECUTION_PHASE_COMMAND_STORAGE_READY,
  AMDF_WINDOWS_XDNA_KERNEL_EXECUTION_PHASE_READY,
} amdf_windows_xdna_kernel_execution_preparation_phase_t;

struct amdf_windows_xdna_kernel_execution_t {
  // Platform device borrowed until destruction succeeds.
  amdf_xdna_umd_device_t* device;
  // KMT context borrowed from the owning public context.
  D3DKMT_HANDLE context;
  // Coupled native interface established by the owning context's adapter query.
  amdf_windows_xdna_protocol_t protocol;
  // Packet format of the exclusive queue lease, fixed before publication.
  bool uses_elf_packets;
  // First observed command or bootstrap failure, scoped to this context.
  amdf_atomic_uint64_t terminal_status;
  // Serializes native preparation, private binding, and queue leasing.
  SRWLOCK state_lock;
  // Serializes use of the one reusable asynchronous wait event.
  SRWLOCK wait_lock;
  // Native hardware queue owned by this execution path.
  D3DKMT_HANDLE hardware_queue;
  // Monitored fence signaled as hardware-queue commands retire.
  D3DKMT_HANDLE progress_fence;
  // CPU-readable monotonic hardware-queue progress value.
  const volatile uint64_t* progress_fence_pointer;
  // GPU-visible progress address retained for later queue interoperability.
  uint64_t progress_fence_device_address;
  // Manual-reset event reused by externally serialized native waits.
  HANDLE wait_event;
  // Native point whose notification a waiter can reuse, or zero when idle.
  // Older registrations may still signal the same event after a consumed wake.
  uint64_t wait_event_submission;
  // Native completion and context-initialization allocation.
  amdf_windows_xdna_private_allocation_t command_allocation;
  // Queue-owned fixed-stride packet ring, resident through checked retirement.
  amdf_windows_xdna_private_allocation_t packet_storage;
  // Queue-owned backing with one eight-byte response cell per existing slot.
  amdf_windows_xdna_private_allocation_t responses;
  // Bounded list cells borrowed from the caller-owned instruction allocation.
  // Accepted commands keep this allocation live through checked retirement.
  struct {
    // Bound instruction allocation, cleared before its final release.
    amdf_windows_xdna_private_allocation_t* allocation;
    // Next list cell to publish after the bootstrap PDI page.
    uint32_t next;
    // Number of accepted lists, written only by the exclusive publisher.
    uint64_t published;
    // Number of lists whose fence and result have both been consumed.
    amdf_atomic_uint64_t retired;
  } lists;
  // One after the context's singular native instruction binding is claimed.
  uint32_t instruction_binding_claimed;
  // One while a public queue exclusively leases the hardware queue.
  uint32_t queue_lease_count;
  // Completed storage or bootstrap preparation phase.
  uint32_t preparation_phase;
  // Native setup submission accepted but not yet observed retired.
  uint64_t preparation_submission;
  // Greatest progress value assigned to a native submission.
  uint64_t last_native_submission;
};

static uint64_t amdf_windows_xdna_elf_admission_offset(uint64_t alignment) {
  const uint64_t list_end =
      (1 + AMDF_WINDOWS_XDNA_KERNEL_EXECUTION_LIST_CAPACITY) *
      AMDF_WINDOWS_XDNA_COMMAND_LIST_BYTE_LENGTH;
  return (list_end + alignment - 1) & ~(alignment - 1);
}

uint64_t amdf_windows_xdna_instruction_prefix_size(uint64_t alignment) {
  const uint64_t end = amdf_windows_xdna_elf_admission_offset(alignment) +
                       AMDF_XDNA_ELF_ADMISSION_BYTE_LENGTH;
  return (end + alignment - 1) & ~(alignment - 1);
}

uint64_t amdf_windows_xdna_kernel_execution_query_progress(
    const amdf_windows_xdna_kernel_execution_t* execution) {
  return execution->progress_fence_pointer == NULL
             ? 0
             : amdf_kmt_device_status_query_fence_progress(
                   &execution->device->status, execution->device->kmt,
                   execution->device->device,
                   execution->progress_fence_pointer);
}

static amdf_status_t amdf_windows_xdna_kernel_execution_submit_native(
    amdf_windows_xdna_kernel_execution_t* execution, uint64_t command_address,
    uint32_t command_byte_length,
    const amdf_windows_xdna_submission_t* submission,
    uint64_t* out_native_submission) {
  const amdf_status_t terminal_status =
      amdf_windows_xdna_kernel_execution_query_terminal_status(execution);
  if (!amdf_status_is_ok(terminal_status)) {
    return terminal_status;
  }
  // UINT64_MAX is reserved for the monitored fence's reset indication.
  if (execution->last_native_submission >= UINT64_MAX - 1) {
    return amdf_make_api_status(AMDF_STATUS_CODE_RESOURCE_EXHAUSTED);
  }
  const uint64_t native_submission = execution->last_native_submission + 1;
  D3DKMT_SUBMITCOMMANDTOHWQUEUE submit = {0};
  submit.hHwQueue = execution->hardware_queue;
  submit.HwQueueProgressFenceId = native_submission;
  submit.CommandBuffer = command_address;
  submit.CommandLength = command_byte_length;
  submit.PrivateDriverDataSize = submission->byte_length;
  submit.pPrivateDriverData = (void*)submission->bytes;
  MemoryBarrier();
  const amdf_status_t status = amdf_kmt_make_status(
      execution->device->kmt->submit_command_to_hardware_queue(&submit));
  if (amdf_status_is_ok(status)) {
    execution->last_native_submission = native_submission;
    *out_native_submission = native_submission;
  } else {
    return amdf_kmt_device_status_observe_error(
        &execution->device->status, execution->device->kmt,
        execution->device->device, status);
  }
  return status;
}

amdf_status_t amdf_windows_xdna_kernel_execution_query_terminal_status(
    const amdf_windows_xdna_kernel_execution_t* execution) {
  const amdf_status_t status =
      amdf_atomic_uint64_load_acquire(&execution->terminal_status);
  return amdf_status_is_ok(status)
             ? amdf_kmt_device_status_query(&execution->device->status)
             : status;
}

static void amdf_windows_xdna_kernel_execution_record_failure(
    amdf_windows_xdna_kernel_execution_t* execution, amdf_status_t failure) {
  uint64_t expected = AMDF_STATUS_OK;
  amdf_atomic_uint64_compare_exchange_acq_rel(&execution->terminal_status,
                                              &expected, failure);
}

static amdf_status_t amdf_windows_xdna_kernel_execution_wait_synchronous(
    amdf_windows_xdna_kernel_execution_t* execution, uint64_t submission) {
  const uint64_t progress =
      amdf_windows_xdna_kernel_execution_query_progress(execution);
  // An ordinary native point still proves retirement after a separate error.
  // The reset sentinel supplies no such point and is filtered by the reader.
  if (progress >= submission) {
    return AMDF_STATUS_OK;
  }
  const amdf_status_t terminal_status =
      amdf_windows_xdna_kernel_execution_query_terminal_status(execution);
  if (!amdf_status_is_ok(terminal_status)) {
    return terminal_status;
  }
  D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU wait = {0};
  wait.hDevice = execution->device->device;
  wait.ObjectCount = 1;
  wait.ObjectHandleArray = &execution->progress_fence;
  wait.FenceValueArray = &submission;
  const amdf_status_t status =
      amdf_kmt_make_status(execution->device->kmt->wait_from_cpu(&wait));
  if (!amdf_status_is_ok(status)) {
    return amdf_kmt_device_status_observe_error(
        &execution->device->status, execution->device->kmt,
        execution->device->device, status);
  }
  const uint64_t completed =
      amdf_windows_xdna_kernel_execution_query_progress(execution);
  if (completed >= submission) {
    return AMDF_STATUS_OK;
  }
  const amdf_status_t completed_status =
      amdf_windows_xdna_kernel_execution_query_terminal_status(execution);
  return amdf_status_is_ok(completed_status)
             ? amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL)
             : completed_status;
}

static amdf_status_t amdf_windows_xdna_kernel_execution_submit_preparation(
    amdf_windows_xdna_kernel_execution_t* execution, uint64_t command_address,
    uint32_t command_byte_length,
    const amdf_windows_xdna_submission_t* submission) {
  amdf_status_t status = AMDF_STATUS_OK;
  if (execution->preparation_submission == 0) {
    status = amdf_windows_xdna_kernel_execution_submit_native(
        execution, command_address, command_byte_length, submission,
        &execution->preparation_submission);
  }
  if (amdf_status_is_ok(status)) {
    status = amdf_windows_xdna_kernel_execution_wait_synchronous(
        execution, execution->preparation_submission);
  }
  if (amdf_status_is_ok(status)) {
    execution->preparation_submission = 0;
  }
  return status;
}

amdf_status_t amdf_windows_xdna_kernel_execution_result_buffer(
    amdf_windows_xdna_kernel_execution_t* execution,
    amdf_xdna_result_buffer_operation_t operation,
    const amdf_windows_xdna_private_allocation_t* allocation,
    uint64_t native_byte_offset, uint64_t byte_length) {
  const uint32_t opcode =
      operation == AMDF_XDNA_RESULT_BUFFER_OPERATION_ATTACH    ? 7
      : operation == AMDF_XDNA_RESULT_BUFFER_OPERATION_COLLECT ? 1
                                                               : 8;
  amdf_windows_xdna_submission_t submission;
  amdf_windows_xdna_submission_build_result_buffer(
      opcode, allocation, native_byte_offset, byte_length, &submission);
  // Public callers exclude queue publication. The state lock also excludes
  // native preparation and teardown; this path owns no reusable packet slots.
  AcquireSRWLockExclusive(&execution->state_lock);
  uint64_t point = 0;
  amdf_status_t status = amdf_windows_xdna_kernel_execution_submit_native(
      execution, 0, 0, &submission, &point);
  if (amdf_status_is_ok(status)) {
    status =
        amdf_windows_xdna_kernel_execution_wait_synchronous(execution, point);
  }
  ReleaseSRWLockExclusive(&execution->state_lock);
  return status;
}

static amdf_status_t amdf_windows_xdna_kernel_execution_prepare_wait_state(
    amdf_windows_xdna_kernel_execution_t* execution) {
  if (execution->wait_event == NULL) {
    execution->wait_event = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (execution->wait_event == NULL) {
      return amdf_make_status(AMDF_STATUS_DOMAIN_WIN32, GetLastError());
    }
  }
  return AMDF_STATUS_OK;
}

static amdf_status_t amdf_windows_xdna_kernel_execution_realize_queue(
    amdf_windows_xdna_kernel_execution_t* execution) {
  amdf_status_t status =
      amdf_windows_xdna_kernel_execution_prepare_wait_state(execution);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  if (execution->hardware_queue != 0) {
    return execution->progress_fence != 0 &&
                   execution->progress_fence_pointer != NULL &&
                   execution->progress_fence_device_address != 0
               ? AMDF_STATUS_OK
               : amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
  }
  D3DKMT_CREATEHWQUEUE create = {0};
  create.hHwContext = execution->context;
  status = amdf_kmt_make_status(
      execution->device->kmt->create_hardware_queue(&create));
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  execution->hardware_queue = create.hHwQueue;
  execution->progress_fence = create.hHwQueueProgressFence;
  execution->progress_fence_pointer =
      (const volatile uint64_t*)create.HwQueueProgressFenceCPUVirtualAddress;
  execution->progress_fence_device_address =
      create.HwQueueProgressFenceGPUVirtualAddress;
  if (execution->hardware_queue == 0 || execution->progress_fence == 0 ||
      execution->progress_fence_pointer == NULL ||
      execution->progress_fence_device_address == 0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
  }
  execution->last_native_submission =
      amdf_windows_xdna_kernel_execution_query_progress(execution);
  return AMDF_STATUS_OK;
}

static amdf_status_t amdf_windows_xdna_kernel_execution_realize_command_storage(
    amdf_windows_xdna_kernel_execution_t* execution) {
  amdf_status_t status = amdf_windows_xdna_private_allocation_realize(
      &execution->command_allocation);
  if (amdf_status_is_ok(status)) {
    status = amdf_windows_xdna_private_allocation_lock(
        &execution->command_allocation);
  }
  return status;
}

static amdf_status_t amdf_windows_xdna_kernel_execution_publish_aperture(
    amdf_windows_xdna_kernel_execution_t* execution,
    const amdf_windows_xdna_private_allocation_t* allocation) {
  amdf_windows_xdna_submission_t submission;
  amdf_windows_xdna_submission_build_aperture(execution->protocol, allocation,
                                              &submission);
  return amdf_windows_xdna_kernel_execution_submit_preparation(
      execution, allocation->device_address,
      (uint32_t)allocation->descriptor.allocation_byte_length, &submission);
}

static amdf_status_t amdf_windows_xdna_kernel_execution_publish_pdi(
    amdf_windows_xdna_private_allocation_t* allocation) {
  _Static_assert(AMDF_XDNA_BOOTSTRAP_PDI_BYTE_LENGTH <=
                     AMDF_WINDOWS_XDNA_COMMAND_LIST_BYTE_LENGTH,
                 "native admission PDI must fit its reserved page");
  // CONFIG_CU encodes the PDI address in device-memory alignment units.
  amdf_xdna_bootstrap_write_pdi(allocation->host_pointer);
  return amdf_windows_xdna_private_allocation_publish(
      allocation, 0, AMDF_XDNA_BOOTSTRAP_PDI_BYTE_LENGTH);
}

static amdf_status_t amdf_windows_xdna_kernel_execution_activate_context(
    amdf_windows_xdna_kernel_execution_t* execution,
    uint64_t firmware_address) {
  if (execution->preparation_submission == 0) {
    memset(execution->command_allocation.host_pointer, 0,
           (size_t)
               execution->command_allocation.descriptor.allocation_byte_length);
    // One interpreter CU uses function zero in the bootstrap PDI.
    uint64_t* command_words =
        (uint64_t*)execution->command_allocation.host_pointer;
    command_words[0] = 1;
    command_words[1] = firmware_address;
  }
  amdf_windows_xdna_submission_t submission;
  amdf_windows_xdna_submission_build_context_initialize(
      execution->protocol, &execution->command_allocation, &submission);
  amdf_status_t status = amdf_windows_xdna_kernel_execution_submit_preparation(
      execution, 0, 0, &submission);
  if (amdf_status_is_ok(status)) {
    status = amdf_windows_xdna_submission_query_initialize_result(
        &execution->command_allocation);
    if (!amdf_status_is_ok(status)) {
      amdf_windows_xdna_kernel_execution_record_failure(execution, status);
    }
  }
  return status;
}

static amdf_status_t amdf_windows_xdna_kernel_execution_prepare_through(
    amdf_windows_xdna_kernel_execution_t* execution,
    amdf_windows_xdna_kernel_execution_preparation_phase_t target_phase) {
  if (!amdf_kmt_api_supports_xdna_kernel_execution(execution->device->kmt)) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  AcquireSRWLockExclusive(&execution->state_lock);
  amdf_status_t status =
      amdf_windows_xdna_kernel_execution_query_terminal_status(execution);
  while (amdf_status_is_ok(status) &&
         execution->preparation_phase < target_phase) {
    switch (execution->preparation_phase) {
      case AMDF_WINDOWS_XDNA_KERNEL_EXECUTION_PHASE_INERT:
        status = amdf_windows_xdna_kernel_execution_realize_command_storage(
            execution);
        break;
      case AMDF_WINDOWS_XDNA_KERNEL_EXECUTION_PHASE_COMMAND_STORAGE_READY:
        status = amdf_windows_xdna_kernel_execution_realize_queue(execution);
        break;
      case AMDF_WINDOWS_XDNA_KERNEL_EXECUTION_PHASE_READY:
      default:
        status = amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
        break;
    }
    if (amdf_status_is_ok(status)) {
      ++execution->preparation_phase;
    }
  }
  ReleaseSRWLockExclusive(&execution->state_lock);
  return status;
}

amdf_status_t amdf_windows_xdna_kernel_execution_prepare_memory(
    amdf_windows_xdna_kernel_execution_t* execution,
    amdf_windows_xdna_private_allocation_t* allocation,
    amdf_memory_create_step_t* out_failed_step) {
  *out_failed_step = AMDF_MEMORY_CREATE_STEP_ATTACH_ACCESS;
  amdf_status_t status = amdf_windows_xdna_kernel_execution_prepare_through(
      execution, AMDF_WINDOWS_XDNA_KERNEL_EXECUTION_PHASE_READY);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  AcquireSRWLockExclusive(&execution->state_lock);
  if (execution->instruction_binding_claimed != 0) {
    ReleaseSRWLockExclusive(&execution->state_lock);
    return amdf_make_api_status(AMDF_STATUS_CODE_RESOURCE_EXHAUSTED);
  }
  execution->instruction_binding_claimed = 1;
  status = amdf_windows_xdna_private_allocation_realize(allocation);
  if (!amdf_status_is_ok(status)) {
    *out_failed_step = allocation->allocation == 0
                           ? AMDF_MEMORY_CREATE_STEP_ALLOCATE_BACKING
                           : allocation->pending_step;
  }
  const uint64_t maximum_address =
      (UINT64_C(1) << execution->device->profile->dma.address_bit_count) - 1;
  if (amdf_status_is_ok(status) &&
      (allocation->firmware_address == 0 ||
       allocation->firmware_address > maximum_address ||
       allocation->descriptor.allocation_byte_length - 1 >
           maximum_address - allocation->firmware_address ||
       allocation->firmware_address % execution->device->profile->info
                                          ->instruction.address_alignment !=
           0)) {
    *out_failed_step = AMDF_MEMORY_CREATE_STEP_MAP_DEVICE;
    status = amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
  }
  if (amdf_status_is_ok(status)) {
    *out_failed_step = AMDF_MEMORY_CREATE_STEP_MAP_HOST;
    status = amdf_windows_xdna_private_allocation_lock(allocation);
  }
  if (amdf_status_is_ok(status) &&
      (uintptr_t)allocation->host_pointer % 4096 != 0) {
    status = amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
  }
  if (amdf_status_is_ok(status)) {
    *out_failed_step = AMDF_MEMORY_CREATE_STEP_ATTACH_ACCESS;
    status = amdf_windows_xdna_kernel_execution_publish_aperture(execution,
                                                                 allocation);
  }
  if (amdf_status_is_ok(status)) {
    status = amdf_windows_xdna_kernel_execution_publish_pdi(allocation);
  }
  if (amdf_status_is_ok(status)) {
    status = amdf_windows_xdna_kernel_execution_activate_context(
        execution, allocation->firmware_address);
  }
  if (amdf_status_is_ok(status)) {
    amdf_windows_xdna_submission_t submission;
    amdf_windows_xdna_submission_build_accounting(
        execution->protocol, allocation,
        allocation->descriptor.allocation_byte_length, &submission);
    status = amdf_windows_xdna_kernel_execution_submit_preparation(
        execution, 0, 0, &submission);
  }
  if (amdf_status_is_ok(status)) {
    *out_failed_step = AMDF_MEMORY_CREATE_STEP_NONE;
    execution->lists.allocation = allocation;
  } else {
    amdf_windows_xdna_kernel_execution_record_failure(execution, status);
  }
  ReleaseSRWLockExclusive(&execution->state_lock);
  return status;
}

amdf_status_t amdf_windows_xdna_kernel_execution_release_memory(
    amdf_windows_xdna_kernel_execution_t* execution,
    amdf_windows_xdna_private_allocation_t* allocation) {
  AcquireSRWLockExclusive(&execution->state_lock);
  amdf_status_t status = AMDF_STATUS_OK;
  if (execution->preparation_submission != 0) {
    status = amdf_windows_xdna_kernel_execution_wait_synchronous(
        execution, execution->preparation_submission);
    if (amdf_status_is_ok(status)) {
      execution->preparation_submission = 0;
    }
  }
  if (amdf_status_is_ok(status) && execution->lists.allocation == allocation) {
    execution->lists.allocation = NULL;
  }
  ReleaseSRWLockExclusive(&execution->state_lock);
  return status;
}

static void amdf_windows_xdna_kernel_execution_initialize_storage(
    amdf_windows_xdna_kernel_execution_t* execution,
    bool shared_kernel_buffers) {
  const bool direct = execution->protocol == AMDF_WINDOWS_XDNA_PROTOCOL_DIRECT;
  const amdf_windows_xdna_private_allocation_descriptor_t command_descriptor = {
      .requested_byte_length = 4096,
      .allocation_byte_length = 4096,
      .type = direct ? 0x332C : 0x332B,
      .policy = direct ? 2 : 0,
      .xcl_flags = direct ? 0x02000000 : 0,
      .flags =
          (direct ? AMDF_WINDOWS_XDNA_PRIVATE_ALLOCATION_FLAG_DEVICE_ADDRESS
                  : 0) |
          (shared_kernel_buffers
               ? AMDF_WINDOWS_XDNA_PRIVATE_ALLOCATION_FLAG_SHARED_RESOURCE
               : 0),
  };
  amdf_windows_xdna_private_allocation_initialize(
      execution->device, &command_descriptor, &execution->command_allocation);
}

static void amdf_windows_xdna_kernel_packet_storage_initialize(
    amdf_windows_xdna_kernel_execution_t* execution, uint32_t capacity,
    amdf_windows_xdna_private_allocation_t* packet) {
  const uint64_t byte_length =
      (uint64_t)capacity * AMDF_WINDOWS_XDNA_KERNEL_EXECUTION_PACKET_STRIDE;
  const amdf_windows_xdna_private_allocation_descriptor_t packet_descriptor = {
      .requested_byte_length = byte_length,
      .allocation_byte_length = byte_length,
      .type = 0x3328,
      .policy = 2,
      .xcl_flags = 0x80000000u,
      .flags = AMDF_WINDOWS_XDNA_PRIVATE_ALLOCATION_FLAG_DEVICE_ADDRESS,
  };
  amdf_windows_xdna_private_allocation_initialize(execution->device,
                                                  &packet_descriptor, packet);
}

amdf_status_t amdf_windows_xdna_kernel_execution_create(
    amdf_xdna_umd_context_t* context,
    amdf_windows_xdna_kernel_execution_t** out_execution) {
  if (context == NULL || out_execution == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  amdf_xdna_umd_device_t* device = context->device;
  amdf_windows_xdna_kernel_execution_t* execution = NULL;
  amdf_status_t status = amdf_calloc(
      device->host_allocator, sizeof(*execution),
      amdf_alignof(amdf_windows_xdna_kernel_execution_t), (void**)&execution);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  execution->device = device;
  execution->context = context->handle;
  execution->protocol = context->adapter_info.protocol;
  amdf_atomic_uint64_initialize(&execution->terminal_status, AMDF_STATUS_OK);
  amdf_atomic_uint64_initialize(&execution->lists.retired, 0);
  InitializeSRWLock(&execution->state_lock);
  InitializeSRWLock(&execution->wait_lock);
  amdf_windows_xdna_kernel_execution_initialize_storage(
      execution, context->adapter_info.shared_kernel_buffers);
  *out_execution = execution;
  return AMDF_STATUS_OK;
}

amdf_status_t amdf_windows_xdna_kernel_execution_prepare_context_destroy(
    amdf_windows_xdna_kernel_execution_t* execution) {
  if (execution == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  AcquireSRWLockExclusive(&execution->state_lock);
  if (execution->queue_lease_count != 0) {
    ReleaseSRWLockExclusive(&execution->state_lock);
    return amdf_make_api_status(AMDF_STATUS_CODE_BUSY);
  }
  if (execution->preparation_submission != 0 &&
      amdf_windows_xdna_kernel_execution_query_progress(execution) <
          execution->preparation_submission) {
    ReleaseSRWLockExclusive(&execution->state_lock);
    return amdf_make_api_status(AMDF_STATUS_CODE_BUSY);
  }
  execution->preparation_submission = 0;
  if (execution->wait_event_submission != 0) {
    const DWORD wait_result = WaitForSingleObject(execution->wait_event, 0);
    if (wait_result == WAIT_TIMEOUT) {
      ReleaseSRWLockExclusive(&execution->state_lock);
      return amdf_make_api_status(AMDF_STATUS_CODE_BUSY);
    }
    if (wait_result != AMDF_WINDOWS_WAIT_SIGNALED) {
      const amdf_status_t status =
          wait_result == WAIT_FAILED
              ? amdf_make_status(AMDF_STATUS_DOMAIN_WIN32, GetLastError())
              : amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
      ReleaseSRWLockExclusive(&execution->state_lock);
      return status;
    }
    execution->wait_event_submission = 0;
  }

  amdf_status_t status = AMDF_STATUS_OK;
  if (execution->hardware_queue != 0) {
    D3DKMT_DESTROYHWQUEUE destroy = {0};
    destroy.hHwQueue = execution->hardware_queue;
    status = amdf_kmt_make_status(
        execution->device->kmt->destroy_hardware_queue(&destroy));
    if (amdf_status_is_ok(status)) {
      execution->hardware_queue = 0;
      execution->progress_fence = 0;
      execution->progress_fence_pointer = NULL;
      execution->progress_fence_device_address = 0;
    }
  }
  ReleaseSRWLockExclusive(&execution->state_lock);
  return status;
}

static amdf_status_t amdf_windows_xdna_kernel_execution_release_queue_storage(
    amdf_windows_xdna_kernel_execution_t* execution) {
  const amdf_status_t status =
      amdf_windows_xdna_private_allocation_destroy(&execution->packet_storage);
  const amdf_status_t response_status =
      amdf_windows_xdna_private_allocation_destroy(&execution->responses);
  // Final release consumes both owners even if native cleanup fails.
  memset(&execution->packet_storage, 0, sizeof(execution->packet_storage));
  memset(&execution->responses, 0, sizeof(execution->responses));
  return amdf_status_is_ok(status) ? response_status : status;
}

amdf_status_t amdf_windows_xdna_kernel_execution_destroy(
    amdf_windows_xdna_kernel_execution_t* execution) {
  if (execution == NULL) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  }
  AcquireSRWLockExclusive(&execution->state_lock);
  amdf_assert(execution->queue_lease_count == 0);
  amdf_assert(execution->preparation_submission == 0);
  amdf_assert(execution->wait_event_submission == 0);
  amdf_assert(execution->hardware_queue == 0);

  amdf_status_t status = AMDF_STATUS_OK;
  // A failed admission wait retains ring storage until native teardown.
  if (execution->packet_storage.device != NULL) {
    status =
        amdf_windows_xdna_kernel_execution_release_queue_storage(execution);
  }
  if (amdf_status_is_ok(status) &&
      execution->command_allocation.device != NULL) {
    status = amdf_windows_xdna_private_allocation_destroy(
        &execution->command_allocation);
  }
  if (amdf_status_is_ok(status) && execution->wait_event != NULL) {
    if (!CloseHandle(execution->wait_event)) {
      status = amdf_make_status(AMDF_STATUS_DOMAIN_WIN32, GetLastError());
    } else {
      execution->wait_event = NULL;
    }
  }
  ReleaseSRWLockExclusive(&execution->state_lock);
  if (amdf_status_is_ok(status)) {
    amdf_free(execution->device->host_allocator, execution);
  }
  return status;
}

static amdf_status_t amdf_windows_xdna_kernel_execution_publish_commands(
    amdf_windows_xdna_kernel_execution_t* execution, uint32_t slot,
    uint32_t command_count, const amdf_xdna_umd_kernel_command_t* commands,
    amdf_windows_xdna_submission_t* submission) {
  amdf_windows_xdna_private_allocation_t* storage = &execution->packet_storage;
  const uint64_t packet_byte_offset =
      (uint64_t)slot * AMDF_WINDOWS_XDNA_KERNEL_EXECUTION_PACKET_STRIDE;
  uint8_t* packet_pointer =
      (uint8_t*)storage->host_pointer + packet_byte_offset;
  const uint32_t response_byte_offset = slot * sizeof(uint64_t);
  const bool uses_elf_packets = execution->uses_elf_packets;
  uint32_t packet_byte_length;
  amdf_status_t status = AMDF_STATUS_OK;
  if (command_count == 1) {
    packet_byte_length = amdf_windows_xdna_submission_build_execute(
        execution->protocol, uses_elf_packets, storage, &execution->responses,
        response_byte_offset, commands, packet_pointer, submission);
  } else {
    amdf_windows_xdna_private_allocation_t* allocation =
        execution->lists.allocation;
    const uint32_t list_byte_offset =
        (execution->lists.next + 1) *
        AMDF_WINDOWS_XDNA_COMMAND_LIST_BYTE_LENGTH;
    uint32_t list_byte_length;
    packet_byte_length = amdf_windows_xdna_submission_build_execute_list(
        uses_elf_packets, storage, &execution->responses, response_byte_offset,
        allocation->firmware_address + list_byte_offset, command_count,
        commands, (uint8_t*)allocation->host_pointer + list_byte_offset,
        packet_pointer, &list_byte_length, submission);
    status = amdf_windows_xdna_private_allocation_publish(
        allocation, list_byte_offset, list_byte_length);
  }
  if (amdf_status_is_ok(status)) {
    status = amdf_windows_xdna_private_allocation_publish(
        storage, packet_byte_offset, packet_byte_length);
  }
  return status;
}

static amdf_status_t amdf_windows_xdna_kernel_execution_submit_slot(
    amdf_windows_xdna_kernel_execution_t* execution, uint32_t slot,
    const amdf_windows_xdna_submission_t* submission,
    uint64_t* out_native_submission) {
  // The public slot or exclusive admission owns this cell until retirement.
  ((uint64_t*)execution->responses.host_pointer)[slot] = 0;
  return amdf_windows_xdna_kernel_execution_submit_native(
      execution,
      execution->packet_storage.device_address +
          (uint64_t)slot * AMDF_WINDOWS_XDNA_KERNEL_EXECUTION_PACKET_STRIDE,
      4096 + amdf_windows_xdna_submission_header_size(execution->protocol),
      submission, out_native_submission);
}

// Slot zero and the admission program belong exclusively to queue construction.
// Only an explicit native rejection of this known-valid packet denotes an
// unavailable command interface. Once accepted, both the fence and the
// independent ERT result are required before either storage can be reused.
static amdf_status_t amdf_windows_xdna_kernel_execution_admit_elf(
    amdf_windows_xdna_kernel_execution_t* execution) {
  amdf_windows_xdna_private_allocation_t* allocation =
      execution->lists.allocation;
  const amdf_xdna_device_profile_t* profile = execution->device->profile;
  const uint64_t offset = amdf_windows_xdna_elf_admission_offset(
      profile->info->instruction.address_alignment);
  amdf_xdna_elf_admission_write(profile->transaction.device_generation,
                                (uint8_t)profile->info->array.row_count,
                                (uint8_t)profile->rows.memory_count,
                                allocation->firmware_address,
                                AMDF_XDNA_BOOTSTRAP_PDI_BYTE_LENGTH,
                                (uint8_t*)allocation->host_pointer + offset);
  amdf_status_t status = amdf_windows_xdna_private_allocation_publish(
      allocation, offset, AMDF_XDNA_ELF_ADMISSION_BYTE_LENGTH);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  const amdf_xdna_umd_kernel_command_t command = {
      .instruction_address = allocation->firmware_address + offset,
      .instruction_byte_length = AMDF_XDNA_ELF_ADMISSION_BYTE_LENGTH,
  };
  amdf_windows_xdna_submission_t submission;
  status = amdf_windows_xdna_kernel_execution_publish_commands(
      execution, 0, 1, &command, &submission);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  status = amdf_windows_xdna_kernel_execution_submit_slot(
      execution, 0, &submission, &execution->preparation_submission);
  if (!amdf_status_is_ok(status)) {
    if (status == amdf_kmt_make_status(STATUS_NOT_SUPPORTED) ||
        status == amdf_kmt_make_status(STATUS_NOT_IMPLEMENTED) ||
        status == amdf_kmt_make_status(STATUS_INVALID_DEVICE_REQUEST) ||
        status == amdf_kmt_make_status(STATUS_INVALID_PARAMETER)) {
      return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
    }
    return status;
  }
  status = amdf_windows_xdna_kernel_execution_wait_synchronous(
      execution, execution->preparation_submission);
  if (!amdf_status_is_ok(status)) {
    amdf_windows_xdna_kernel_execution_record_failure(execution, status);
    return status;
  }
  execution->preparation_submission = 0;
  return amdf_windows_xdna_submission_query_execute_result(
      &execution->responses, 0);
}

amdf_status_t amdf_windows_xdna_kernel_execution_acquire_queue(
    amdf_windows_xdna_kernel_execution_t* execution, uint32_t capacity,
    amdf_xdna_instruction_features_t required_features) {
  // The native response descriptor has a 32-bit allocation-relative offset.
  if (capacity > UINT32_MAX / sizeof(uint64_t) + 1) {
    return amdf_make_api_status(AMDF_STATUS_CODE_OUT_OF_RANGE);
  }
  // Metadata queues execute transactions through the bootstrap interpreter.
  // Their interface provides no rejecting completion for an unknown ERT
  // opcode, so an ELF packet cannot safely serve as a capability query.
  if ((required_features & AMDF_XDNA_INSTRUCTION_FEATURE_LOAD_PDI) != 0 &&
      execution->protocol != AMDF_WINDOWS_XDNA_PROTOCOL_DIRECT) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  amdf_status_t status = amdf_windows_xdna_kernel_execution_prepare_through(
      execution, AMDF_WINDOWS_XDNA_KERNEL_EXECUTION_PHASE_READY);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  AcquireSRWLockExclusive(&execution->state_lock);
  if (execution->queue_lease_count != 0) {
    status = amdf_make_api_status(AMDF_STATUS_CODE_RESOURCE_EXHAUSTED);
  } else if (required_features && execution->lists.allocation == NULL) {
    status = amdf_make_api_status(AMDF_STATUS_CODE_FAILED_PRECONDITION);
  } else {
    execution->uses_elf_packets =
        (required_features & AMDF_XDNA_INSTRUCTION_FEATURE_LOAD_PDI) != 0;
    amdf_windows_xdna_private_allocation_descriptor_t response_descriptor =
        execution->command_allocation.descriptor;
    const uint64_t response_byte_length =
        ((uint64_t)capacity * sizeof(uint64_t) + 4095) & ~UINT64_C(4095);
    response_descriptor.requested_byte_length = response_byte_length;
    response_descriptor.allocation_byte_length = response_byte_length;
    amdf_windows_xdna_private_allocation_initialize(
        execution->device, &response_descriptor, &execution->responses);
    amdf_windows_xdna_kernel_packet_storage_initialize(
        execution, capacity, &execution->packet_storage);
    status =
        amdf_windows_xdna_private_allocation_realize(&execution->responses);
    if (amdf_status_is_ok(status)) {
      status = amdf_windows_xdna_private_allocation_lock(&execution->responses);
    }
    if (amdf_status_is_ok(status)) {
      status = amdf_windows_xdna_private_allocation_realize(
          &execution->packet_storage);
    }
    if (amdf_status_is_ok(status)) {
      status =
          amdf_windows_xdna_private_allocation_lock(&execution->packet_storage);
    }
    if (amdf_status_is_ok(status) && execution->uses_elf_packets) {
      status = amdf_windows_xdna_kernel_execution_admit_elf(execution);
    }
    if (amdf_status_is_ok(status)) {
      execution->lists.next = 0;
      execution->lists.published = 0;
      amdf_atomic_uint64_store_release(&execution->lists.retired, 0);
      execution->queue_lease_count = 1;
    } else if (execution->preparation_submission == 0) {
      const amdf_status_t release_status =
          amdf_windows_xdna_kernel_execution_release_queue_storage(execution);
      if (!amdf_status_is_ok(release_status)) {
        status = release_status;
      }
    }
  }
  ReleaseSRWLockExclusive(&execution->state_lock);
  return status;
}

amdf_status_t amdf_windows_xdna_kernel_execution_release_queue(
    amdf_windows_xdna_kernel_execution_t* execution) {
  AcquireSRWLockExclusive(&execution->state_lock);
  amdf_assert(execution->queue_lease_count == 1 &&
              "releasing an unowned XDNA hardware queue");
  const amdf_status_t status =
      amdf_windows_xdna_kernel_execution_release_queue_storage(execution);
  execution->queue_lease_count = 0;
  ReleaseSRWLockExclusive(&execution->state_lock);
  return status;
}

uint32_t amdf_windows_xdna_kernel_execution_maximum_command_count(
    const amdf_windows_xdna_kernel_execution_t* execution) {
  // The metadata interfaces have different private layouts and currently only
  // establish single-command execution. Direct admission defines opcode six.
  return execution->protocol == AMDF_WINDOWS_XDNA_PROTOCOL_DIRECT
             ? amdf_windows_xdna_submission_list_capacity(
                   execution->uses_elf_packets)
             : 1;
}

bool amdf_windows_xdna_kernel_execution_has_capacity(
    const amdf_windows_xdna_kernel_execution_t* execution,
    uint32_t command_count) {
  return command_count == 1 ||
         execution->lists.published -
                 amdf_atomic_uint64_load_acquire(&execution->lists.retired) <
             AMDF_WINDOWS_XDNA_KERNEL_EXECUTION_LIST_CAPACITY;
}

amdf_status_t amdf_windows_xdna_kernel_execution_submit(
    amdf_windows_xdna_kernel_execution_t* execution, uint32_t slot,
    uint32_t command_count, const amdf_xdna_umd_kernel_command_t* commands,
    uint64_t* out_native_submission) {
  amdf_windows_xdna_submission_t submission;
  amdf_status_t status = amdf_windows_xdna_kernel_execution_publish_commands(
      execution, slot, command_count, commands, &submission);
  if (amdf_status_is_ok(status)) {
    status = amdf_windows_xdna_kernel_execution_submit_slot(
        execution, slot, &submission, out_native_submission);
  }
  if (amdf_status_is_ok(status) && command_count > 1) {
    ++execution->lists.published;
    if (++execution->lists.next ==
        AMDF_WINDOWS_XDNA_KERNEL_EXECUTION_LIST_CAPACITY) {
      execution->lists.next = 0;
    }
  }
  return status;
}

void amdf_windows_xdna_kernel_execution_retire_command(
    amdf_windows_xdna_kernel_execution_t* execution, uint32_t slot) {
  const amdf_status_t status =
      amdf_windows_xdna_submission_query_execute_result(
          &execution->responses, slot * sizeof(uint64_t));
  if (!amdf_status_is_ok(status)) {
    amdf_windows_xdna_kernel_execution_record_failure(execution, status);
  }
  // The immutable root opcode is the slot's list-credit ledger. Capture it
  // before returning a credit that permits another publisher to reuse storage.
  const uint64_t packet_byte_offset =
      (uint64_t)slot * AMDF_WINDOWS_XDNA_KERNEL_EXECUTION_PACKET_STRIDE;
  uint32_t header;
  memcpy(&header,
         (uint8_t*)execution->packet_storage.host_pointer + packet_byte_offset,
         sizeof(header));
  if (((header >> 23) & 0x1f) == AMDF_WINDOWS_XDNA_COMMAND_LIST_OPCODE) {
    const uint64_t retired =
        amdf_atomic_uint64_load_acquire(&execution->lists.retired) + 1;
    amdf_atomic_uint64_store_release(&execution->lists.retired, retired);
  }
}

amdf_status_t amdf_windows_xdna_kernel_execution_request_notification(
    amdf_windows_xdna_kernel_execution_t* execution, uint64_t native_submission,
    const amdf_native_event_t* event) {
  if (amdf_windows_xdna_kernel_execution_query_progress(execution) >=
      native_submission) {
    return amdf_platform_native_event_signal(event);
  }
  D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU wait = {0};
  wait.hDevice = execution->device->device;
  wait.ObjectCount = 1;
  wait.ObjectHandleArray = &execution->progress_fence;
  wait.FenceValueArray = &native_submission;
  wait.hAsyncEvent = event->payload.native_handle;
  const amdf_status_t status =
      amdf_kmt_make_status(execution->device->kmt->wait_from_cpu(&wait));
  return amdf_status_is_ok(status)
             ? status
             : amdf_kmt_device_status_observe_error(
                   &execution->device->status, execution->device->kmt,
                   execution->device->device, status);
}

amdf_status_t amdf_windows_xdna_kernel_execution_wait(
    amdf_windows_xdna_kernel_execution_t* execution, uint64_t native_submission,
    const amdf_wait_deadline_t* deadline) {
  const amdf_status_t terminal_status =
      amdf_windows_xdna_kernel_execution_query_terminal_status(execution);
  if (!amdf_status_is_ok(terminal_status)) {
    return terminal_status;
  }
  amdf_wait_budget_t remaining;
  while (amdf_windows_xdna_kernel_execution_query_progress(execution) <
         native_submission) {
    amdf_status_t status =
        amdf_windows_xdna_kernel_execution_query_terminal_status(execution);
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    status = amdf_wait_deadline_query_remaining(deadline, &remaining);
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    if (remaining.poll == 0) {
      break;
    }
    YieldProcessor();
  }
  // A finite waiter never blocks acquiring the reusable event behind an
  // infinite native wait. Contention consumes the same original deadline.
  for (;;) {
    const uint64_t progress =
        amdf_windows_xdna_kernel_execution_query_progress(execution);
    amdf_status_t status =
        amdf_windows_xdna_kernel_execution_query_terminal_status(execution);
    if (!amdf_status_is_ok(status) || progress >= native_submission) {
      return status;
    }
    status = amdf_wait_deadline_query_remaining(deadline, &remaining);
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    if (remaining.timeout == 0) {
      return amdf_make_api_status(AMDF_STATUS_CODE_DEADLINE_EXCEEDED);
    }
    if (TryAcquireSRWLockExclusive(&execution->wait_lock)) {
      break;
    }
    amdf_platform_wait_yield();
  }
  amdf_status_t status = AMDF_STATUS_OK;
  while (amdf_status_is_ok(status) &&
         amdf_windows_xdna_kernel_execution_query_progress(execution) <
             native_submission) {
    status =
        amdf_windows_xdna_kernel_execution_query_terminal_status(execution);
    if (!amdf_status_is_ok(status)) {
      break;
    }
    status = amdf_wait_deadline_query_remaining(deadline, &remaining);
    if (!amdf_status_is_ok(status)) {
      break;
    }
    if (remaining.timeout == 0) {
      status = amdf_make_api_status(AMDF_STATUS_CODE_DEADLINE_EXCEEDED);
      break;
    }
    // A timed-out later wait cannot supply an earlier point's wake. Register
    // that earlier point independently; all wakes still require a fence check.
    if (execution->wait_event_submission == 0 ||
        native_submission < execution->wait_event_submission) {
      if (!ResetEvent(execution->wait_event)) {
        status = amdf_make_status(AMDF_STATUS_DOMAIN_WIN32, GetLastError());
        break;
      }
      D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU wait = {0};
      wait.hDevice = execution->device->device;
      wait.ObjectCount = 1;
      wait.ObjectHandleArray = &execution->progress_fence;
      wait.FenceValueArray = &native_submission;
      wait.hAsyncEvent = execution->wait_event;
      status =
          amdf_kmt_make_status(execution->device->kmt->wait_from_cpu(&wait));
      if (!amdf_status_is_ok(status)) {
        status = amdf_kmt_device_status_observe_error(
            &execution->device->status, execution->device->kmt,
            execution->device->device, status);
        break;
      }
      execution->wait_event_submission = native_submission;
    }
    // Native event registration may itself consume time, so sample again.
    status = amdf_wait_deadline_query_remaining(deadline, &remaining);
    if (!amdf_status_is_ok(status)) {
      break;
    }
    DWORD wait_milliseconds = INFINITE;
    if (remaining.timeout != AMDF_TIMEOUT_INFINITE) {
      const uint64_t milliseconds =
          remaining.timeout / UINT64_C(1000000) +
          (remaining.timeout % UINT64_C(1000000) != 0);
      wait_milliseconds =
          milliseconds >= MAXDWORD ? MAXDWORD - 1 : (DWORD)milliseconds;
    }
    const DWORD wait_result =
        WaitForSingleObject(execution->wait_event, wait_milliseconds);
    if (wait_result == WAIT_TIMEOUT) {
      continue;
    }
    if (wait_result != AMDF_WINDOWS_WAIT_SIGNALED) {
      status = wait_result == WAIT_FAILED
                   ? amdf_make_status(AMDF_STATUS_DOMAIN_WIN32, GetLastError())
                   : amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
      break;
    }
    execution->wait_event_submission = 0;
  }
  ReleaseSRWLockExclusive(&execution->wait_lock);
  if (amdf_status_is_ok(status)) {
    status =
        amdf_windows_xdna_kernel_execution_query_terminal_status(execution);
  }
  return status;
}
