// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/dxg/device_fault.h"

static amdf_gpu_fault_kind_t amdf_gpu_dxg_fault_kind(
    DXGK_FAULT_ERROR_CODE error) {
  if (error.IsDeviceSpecificCode) {
    return AMDF_GPU_FAULT_KIND_DEVICE_SPECIFIC;
  }
  switch (error.GeneralErrorCode) {
    case DXGK_GENERAL_ERROR_PAGE_FAULT:
      return AMDF_GPU_FAULT_KIND_PAGE_FAULT;
    case DXGK_GENERAL_ERROR_INVALID_INSTRUCTION:
      return AMDF_GPU_FAULT_KIND_INVALID_INSTRUCTION;
    default:
      return AMDF_GPU_FAULT_KIND_UNKNOWN;
  }
}

amdf_status_t amdf_gpu_dxg_query_device_fault_info(
    const amdf_dxg_kmt_t* kmt, D3DKMT_HANDLE device,
    amdf_gpu_device_fault_info_t* out_info) {
  D3DKMT_GETDEVICESTATE query = {0};
  query.hDevice = device;
  query.StateType = D3DKMT_DEVICESTATE_PAGE_FAULT;
  const amdf_status_t status = AMDF_DXG_KMT_CALL(kmt, get_device_state, &query);
  if (!amdf_status_is_ok(status)) {
    return status;
  }

  // A healthy device can return success with a zero record or unknown
  // sequence/binding sentinels. The general page-fault code itself is zero.
  const D3DKMT_DEVICEPAGEFAULT_STATE* fault = &query.PageFaultState;
  const amdf_gpu_fault_kind_t kind =
      amdf_gpu_dxg_fault_kind(fault->FaultErrorCode);
  if (kind == AMDF_GPU_FAULT_KIND_PAGE_FAULT && !fault->PageFaultFlags &&
      !fault->FaultedVirtualAddress) {
    return amdf_make_api_status(AMDF_STATUS_CODE_NOT_FOUND);
  }

  amdf_gpu_fault_flags_t flags = 0;
  if (fault->FaultedVirtualAddress) {
    flags |= AMDF_GPU_FAULT_FLAG_ADDRESS_VALID;
  }
  if (fault->PageFaultFlags & DXGK_PAGE_FAULT_WRITE) {
    flags |= AMDF_GPU_FAULT_FLAG_WRITE;
  }
  if (fault->PageFaultFlags & DXGK_PAGE_FAULT_ENGINE_RESET_REQUIRED) {
    flags |= AMDF_GPU_FAULT_FLAG_ENGINE_RESET_REQUIRED;
  }
  if (fault->PageFaultFlags & DXGK_PAGE_FAULT_ADAPTER_RESET_REQUIRED) {
    flags |= AMDF_GPU_FAULT_FLAG_ADAPTER_RESET_REQUIRED;
  }
  if (fault->PageFaultFlags & DXGK_PAGE_FAULT_FATAL_HARDWARE_ERROR) {
    flags |= AMDF_GPU_FAULT_FLAG_FATAL_HARDWARE_ERROR;
  }
  out_info->kind = kind;
  out_info->flags = flags;
  out_info->virtual_address = fault->FaultedVirtualAddress;
  return AMDF_STATUS_OK;
}
