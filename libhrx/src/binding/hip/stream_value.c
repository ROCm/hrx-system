// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "binding/hip/stream_value.h"

#include <string.h>

iree_status_t iree_hip_stream_write_value_operation_initialize(
    uint64_t value, unsigned int flags, hrx_atomic_width_t width,
    hrx_atomic_operation_t* out_operation) {
  IREE_ASSERT_ARGUMENT(out_operation);
  memset(out_operation, 0, sizeof(*out_operation));

  switch (width) {
    case HRX_ATOMIC_WIDTH_32:
      value &= UINT32_MAX;
      break;
    case HRX_ATOMIC_WIDTH_64:
      break;
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported HIP stream value width %u", width);
  }

  out_operation->width = width;
  switch (flags) {
    case IREE_HIP_STREAM_WRITE_VALUE_DEFAULT:
      out_operation->kind = HRX_ATOMIC_OPERATION_STORE;
      out_operation->flags = HRX_ATOMIC_FLAG_RELEASE;
      out_operation->params.store.value = value;
      break;
    case IREE_HIP_EXT_STREAM_WRITE_VALUE_INCREMENT:
    case IREE_HIP_EXT_STREAM_WRITE_VALUE_DECREMENT:
      out_operation->kind = HRX_ATOMIC_OPERATION_RMW;
      out_operation->flags = HRX_ATOMIC_FLAG_ACQUIRE | HRX_ATOMIC_FLAG_RELEASE;
      out_operation->params.rmw.operand = value;
      out_operation->params.rmw.operation =
          flags == IREE_HIP_EXT_STREAM_WRITE_VALUE_INCREMENT
              ? HRX_ATOMIC_RMW_OPERATION_ADD
              : HRX_ATOMIC_RMW_OPERATION_SUBTRACT;
      break;
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported HIP stream write flags 0x%x", flags);
  }
  return iree_ok_status();
}

iree_status_t iree_hip_stream_wait_value_operation_initialize(
    uint64_t value, uint64_t mask, unsigned int flags, hrx_atomic_width_t width,
    hrx_atomic_operation_t* out_operation) {
  IREE_ASSERT_ARGUMENT(out_operation);
  memset(out_operation, 0, sizeof(*out_operation));

  uint64_t width_mask = 0;
  switch (width) {
    case HRX_ATOMIC_WIDTH_32:
      width_mask = UINT32_MAX;
      break;
    case HRX_ATOMIC_WIDTH_64:
      width_mask = UINT64_MAX;
      break;
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported HIP stream value width %u", width);
  }

  value &= width_mask;
  mask &= width_mask;
  *out_operation = (hrx_atomic_operation_t){
      .kind = HRX_ATOMIC_OPERATION_WAIT,
      .width = width,
      .flags = HRX_ATOMIC_FLAG_ACQUIRE | HRX_ATOMIC_FLAG_ZERO_COMPUTE,
      .params.wait = {.value = value, .mask = mask},
  };
  switch (flags) {
    case IREE_HIP_STREAM_WAIT_VALUE_GTE:
      out_operation->params.wait.condition =
          HRX_ATOMIC_WAIT_CONDITION_UNSIGNED_GREATER_EQUAL;
      break;
    case IREE_HIP_STREAM_WAIT_VALUE_EQ:
      out_operation->params.wait.condition = HRX_ATOMIC_WAIT_CONDITION_EQUAL;
      break;
    case IREE_HIP_STREAM_WAIT_VALUE_AND:
      // ((observed & mask) & value) != 0
      out_operation->params.wait.value = 0;
      out_operation->params.wait.mask = mask & value;
      out_operation->params.wait.condition =
          HRX_ATOMIC_WAIT_CONDITION_NOT_EQUAL;
      break;
    case IREE_HIP_STREAM_WAIT_VALUE_NOR: {
      // A NOR wait completes when at least one masked bit is clear in both the
      // observed value and the requested value.
      const uint64_t required_zero_bits = (~value) & mask & width_mask;
      out_operation->params.wait.value = required_zero_bits;
      out_operation->params.wait.mask = required_zero_bits;
      out_operation->params.wait.condition =
          HRX_ATOMIC_WAIT_CONDITION_NOT_EQUAL;
      break;
    }
    default:
      memset(out_operation, 0, sizeof(*out_operation));
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported HIP stream wait condition 0x%x",
                              flags);
  }
  return iree_ok_status();
}
