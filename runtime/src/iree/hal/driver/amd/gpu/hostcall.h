// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_HOSTCALL_H_
#define IREE_HAL_DRIVER_AMD_GPU_HOSTCALL_H_

#include "iree/base/internal/atomics.h"
#include "iree/base/threading/mutex.h"
#include "iree/base/threading/notification.h"
#include "iree/base/threading/thread.h"
#include "iree/hal/device.h"
#include "iree/hal/driver/amd/fabric/memory.h"
#include "iree/hal/driver/amd/gpu/completion.h"
#include "iree/hal/driver/amd/gpu/context.h"
#include "iree/hal/driver/amd/gpu/kernarg.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Upper bound on the provider's shared allocation. The provider sizes it from
// the device's resident wave count; larger requests are rejected rather than
// allocated.
#define IREE_HAL_AMD_GPU_HOSTCALL_MAXIMUM_BYTE_LENGTH (64u * 1024u * 1024u)

// One device's hostcall argument service for kernels whose metadata names a
// hidden hostcall buffer. A host layer supplies an opaque provider as a device
// creation extension; it owns the wire protocol. The HAL owns the shared
// device-visible allocation and the native notification signal.
//
// Nothing is allocated until the first dispatch that needs the service. The
// first provisioning also starts one service thread for the device. The
// notification is the native 64-byte USER signal ABI also used by the shader
// feedback channel: a device-side add wakes the device's completion worker,
// which only posts a request to the service thread. Provider callbacks run on
// that thread, one at a time, so a slow callback (blocking printf formats and
// writes synchronously) never delays completions on other streams.
typedef struct iree_hal_amd_gpu_hostcall_t {
  // Borrowed native owner, alive through all shader and host accesses.
  iree_hal_amd_gpu_context_t* context;
  // Borrowed public source identity, alive through completion-worker shutdown.
  iree_hal_device_t* device;
  // Provider copied from the device creation extension; all callbacks are NULL
  // when the device was created without one.
  iree_hal_hostcall_provider_t provider;
  // Borrowed coherent host read/write and GPU access placement policy.
  const iree_hal_amd_fabric_memory_options_t* memory;
  // Serializes lazy provisioning. Dispatch preparation takes it only until the
  // service exists.
  iree_slim_mutex_t mutex;
  // Provider state; written under mutex before buffer_address is published.
  void* provider_context;
  // Native allocation holding the notification signal then the provider bytes.
  iree_hal_amd_fabric_memory_t shared;
  // Borrowed coherent host view of the signal value written by shaders.
  iree_atomic_int64_t* notification_value;
  // Last signal value that was followed by a service request. Accessed only
  // within the serialized completion drain.
  int64_t serviced_value;
  // Service thread, created by the first provisioning; NULL before.
  iree_thread_t* thread;
  // Wakes the service thread when requested advances or stop is set.
  iree_notification_t request_notification;
  // Wakes waiters when served advances.
  iree_notification_t served_notification;
  // Service passes requested by the completion worker or a drain.
  iree_atomic_int64_t requested;
  // Service passes the thread has finished. Written only by the thread.
  iree_atomic_int64_t served;
  // Set to ask the thread to finish its pending pass and exit.
  iree_atomic_int32_t stop;
  // Device address of the provider's bytes, which is the value of the kernel's
  // hidden hostcall buffer argument. Zero until the service is provisioned;
  // the release store publishes every field above.
  iree_atomic_int64_t buffer_address;
  // First terminal provider failure code, or zero. A failed service admits no
  // further dispatches and is no longer serviced.
  iree_atomic_int32_t failure_code;
} iree_hal_amd_gpu_hostcall_t;

// Returns the hostcall provider named by a device creation extension chain, or
// NULL when the chain carries none. Unknown extension types are skipped.
const iree_hal_hostcall_provider_t* iree_hal_amd_gpu_hostcall_find_provider(
    const iree_hal_device_create_params_t* create_params);

// Returns true when the native event operands can notify the host from a
// shader. Qualification matches the shader feedback channel.
bool iree_hal_amd_gpu_hostcall_is_supported(
    const iree_hal_amd_gpu_context_t* context);

// Captures the provider and placement policy. Allocates nothing. provider may
// be NULL, in which case dispatches requiring the service are rejected. The
// provider is copied and its user_data must outlive the device; memory and
// context are borrowed until deinitialization.
void iree_hal_amd_gpu_hostcall_initialize(
    iree_hal_amd_gpu_context_t* context, iree_hal_device_t* device,
    const iree_hal_hostcall_provider_t* provider,
    const iree_hal_amd_fabric_memory_options_t* memory,
    iree_hal_amd_gpu_hostcall_t* out_hostcall);

// Deinitializes the provider and releases the allocation, if any. Called after
// the completion worker and every queue that could launch a kernel have joined.
// Safe on a zeroed or initialized-but-never-provisioned value.
void iree_hal_amd_gpu_hostcall_deinitialize(
    iree_hal_amd_gpu_hostcall_t* hostcall);

// Provisions the service on first use and returns the native address for the
// kernel's hidden hostcall buffer argument. Concurrent callers provision once.
// Returns UNIMPLEMENTED without a provider or when the device cannot notify
// from a shader, UNAVAILABLE when native memory lacks the required atomics, and
// the latched failure after the provider reported a terminal error. A failure
// to provision leaves nothing allocated and a later call may retry.
iree_status_t iree_hal_amd_gpu_hostcall_acquire(
    iree_hal_amd_gpu_hostcall_t* hostcall, uint64_t* out_buffer_address);

// Returns the address to write for a kernel with the given layout: zero when
// the kernel names no hidden hostcall buffer, otherwise the result of acquire.
// hostcall may be NULL for a queue constructed without the service.
iree_status_t iree_hal_amd_gpu_hostcall_resolve(
    iree_hal_amd_gpu_hostcall_t* hostcall,
    const iree_hal_amd_gpu_kernarg_layout_t* layout,
    uint64_t* out_buffer_address);

// Requests a provider service pass when the shader notification advanced.
// Dormant until the service is provisioned. Never waits and never calls the
// provider: the service thread does.
bool iree_hal_amd_gpu_hostcall_poll(
    void* user_data, amdf_status_t wait_status,
    iree_hal_amd_gpu_completion_scope_t* scope,
    iree_hal_amd_gpu_completion_wait_t* out_wait,
    iree_hal_amd_gpu_completion_copy_t* out_copy);

// Requests one service pass unconditionally and waits until the service thread
// has completed it. Called within the serialized completion drain after every
// producer has retired, so a final request that raced the last poll is not
// lost. Waits for any pass already running.
void iree_hal_amd_gpu_hostcall_drain(iree_hal_amd_gpu_hostcall_t* hostcall);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_AMD_GPU_HOSTCALL_H_
