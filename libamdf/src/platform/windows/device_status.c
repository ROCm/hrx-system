// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/platform/windows/device_status.h"

#include <ntstatus.h>
#include <stdio.h>

void amdf_kmt_device_status_initialize(
    amdf_kmt_device_status_t* device_status) {
  amdf_atomic_uint64_initialize(&device_status->terminal_status,
                                AMDF_STATUS_OK);
}

amdf_status_t amdf_kmt_device_status_query(
    const amdf_kmt_device_status_t* device_status) {
  return amdf_atomic_uint64_load_acquire(&device_status->terminal_status);
}

static bool amdf_kmt_status_is_device_lost(NTSTATUS status) {
  return status == STATUS_DEVICE_REMOVED || status == STATUS_DEVICE_HUNG ||
         status == STATUS_GRAPHICS_GPU_EXCEPTION_ON_DEVICE;
}

static amdf_status_t amdf_kmt_device_status_publish(
    amdf_kmt_device_status_t* device_status, amdf_status_t terminal_status) {
  uint64_t expected = AMDF_STATUS_OK;
  return amdf_atomic_uint64_compare_exchange_acq_rel(
             &device_status->terminal_status, &expected, terminal_status)
             ? terminal_status
             : expected;
}

static amdf_status_t amdf_kmt_device_execution_status(
    uint32_t execution_state) {
  switch (execution_state) {
    case D3DKMT_DEVICEEXECUTION_ACTIVE:
      return AMDF_STATUS_OK;
    case D3DKMT_DEVICEEXECUTION_RESET:
    case D3DKMT_DEVICEEXECUTION_HUNG:
    case D3DKMT_DEVICEEXECUTION_STOPPED:
    case D3DKMT_DEVICEEXECUTION_ERROR_OUTOFMEMORY:
    case D3DKMT_DEVICEEXECUTION_ERROR_DMAFAULT:
    case D3DKMT_DEVICEEXECUTION_ERROR_DMAPAGEFAULT:
      return amdf_make_status(AMDF_STATUS_DOMAIN_D3DKMT_DEVICE_EXECUTION,
                              execution_state);
    default:
      return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
}

// Paging retirement requires an independent device result: native paging may
// signal an ordinary fence value even when the logical device has stopped.
static amdf_status_t amdf_kmt_device_status_refresh(
    amdf_kmt_device_status_t* device_status, const amdf_kmt_api_t* api,
    D3DKMT_HANDLE device) {
  D3DKMT_GETDEVICESTATE query = {0};
  query.hDevice = device;
  query.StateType = D3DKMT_DEVICESTATE_EXECUTION;
  const NTSTATUS query_status = api->get_device_state(&query);
  if (amdf_kmt_status_is_device_lost(query_status)) {
    return amdf_kmt_device_status_publish(device_status,
                                          amdf_kmt_make_status(query_status));
  }
  if (query_status != STATUS_SUCCESS) {
    return amdf_kmt_make_status(query_status);
  }
  const amdf_status_t execution_status =
      amdf_kmt_device_execution_status((uint32_t)query.ExecutionState);
  if (amdf_status_is_ok(execution_status)) {
    return amdf_kmt_device_status_query(device_status);
  }
  if (amdf_status_domain(execution_status) ==
      AMDF_STATUS_DOMAIN_D3DKMT_DEVICE_EXECUTION) {
    return amdf_kmt_device_status_publish(device_status, execution_status);
  }
  return execution_status;
}

void amdf_kmt_device_status_record_reset(
    amdf_kmt_device_status_t* device_status, const amdf_kmt_api_t* api,
    D3DKMT_HANDLE device) {
  if (!amdf_status_is_ok(amdf_kmt_device_status_query(device_status))) {
    return;
  }
  (void)amdf_kmt_device_status_refresh(device_status, api, device);
  if (amdf_status_is_ok(amdf_kmt_device_status_query(device_status))) {
    amdf_kmt_device_status_publish(
        device_status, amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST));
  }
}

amdf_status_t amdf_kmt_device_status_observe_error(
    amdf_kmt_device_status_t* device_status, const amdf_kmt_api_t* api,
    D3DKMT_HANDLE device, amdf_status_t operation_status) {
  const amdf_status_t terminal_status =
      amdf_kmt_device_status_query(device_status);
  if (!amdf_status_is_ok(terminal_status)) {
    return terminal_status;
  }
  if (amdf_status_is_ok(operation_status) ||
      amdf_status_domain(operation_status) != AMDF_STATUS_DOMAIN_NTSTATUS) {
    return operation_status;
  }
  if (amdf_kmt_status_is_device_lost(
          (NTSTATUS)amdf_status_code(operation_status))) {
    return amdf_kmt_device_status_publish(device_status, operation_status);
  }
#if defined(AMDF_OBSERVE_NATIVE_STARTUP)
  const ULONGLONG start = GetTickCount64();
  fprintf(stderr, "GetDeviceState after rejection status=%08x enter\n",
          amdf_status_code(operation_status));
#endif  // AMDF_OBSERVE_NATIVE_STARTUP
  const amdf_status_t status =
      amdf_kmt_device_status_refresh(device_status, api, device);
#if defined(AMDF_OBSERVE_NATIVE_STARTUP)
  fprintf(
      stderr,
      "GetDeviceState after rejection elapsed_ms=%llu domain=%u code=%08x\n",
      GetTickCount64() - start, amdf_status_domain(status),
      amdf_status_code(status));
#endif  // AMDF_OBSERVE_NATIVE_STARTUP
  return amdf_status_is_ok(status) ? operation_status : status;
}

amdf_status_t amdf_kmt_device_status_wait_for_paging(
    amdf_kmt_device_status_t* device_status, const amdf_kmt_api_t* api,
    D3DKMT_HANDLE device, D3DKMT_HANDLE paging_sync_object,
    const volatile uint64_t* current_paging_fence, uint64_t target_value) {
  // Zero describes synchronous completion by the native operation itself. No
  // deferred paging result needs observation, including during terminal clear.
  if (target_value == 0) {
    return AMDF_STATUS_OK;
  }
  amdf_status_t status = amdf_kmt_device_status_query(device_status);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  uint64_t progress = 0;
  if (current_paging_fence != NULL) {
    progress = amdf_kmt_device_status_query_fence_progress(
        device_status, api, device, current_paging_fence);
    status = amdf_kmt_device_status_query(device_status);
    if (!amdf_status_is_ok(status)) {
      return status;
    }
  }
  if (progress < target_value) {
    D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU wait = {0};
    wait.hDevice = device;
    wait.ObjectCount = 1;
    wait.ObjectHandleArray = &paging_sync_object;
    wait.FenceValueArray = &target_value;
    status = amdf_kmt_make_status(api->wait_from_cpu(&wait));
    if (!amdf_status_is_ok(status)) {
      return amdf_kmt_device_status_observe_error(device_status, api, device,
                                                  status);
    }
    if (current_paging_fence != NULL) {
      amdf_kmt_device_status_query_fence_progress(device_status, api, device,
                                                  current_paging_fence);
      status = amdf_kmt_device_status_query(device_status);
      if (!amdf_status_is_ok(status)) {
        return status;
      }
    }
  }
  return amdf_kmt_device_status_refresh(device_status, api, device);
}
