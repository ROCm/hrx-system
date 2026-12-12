// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef HRX_BINDING_HIP_STREAM_VALUE_H_
#define HRX_BINDING_HIP_STREAM_VALUE_H_

#include "common/memory.h"
#include "hrx_atomic.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

enum {
  IREE_HIP_STREAM_WAIT_VALUE_GTE = 0x0,
  IREE_HIP_STREAM_WAIT_VALUE_EQ = 0x1,
  IREE_HIP_STREAM_WAIT_VALUE_AND = 0x2,
  IREE_HIP_STREAM_WAIT_VALUE_NOR = 0x3,
  IREE_HIP_STREAM_WRITE_VALUE_DEFAULT = 0x0,
  IREE_HIP_EXT_STREAM_WRITE_VALUE_INCREMENT = 0x1000,
  IREE_HIP_EXT_STREAM_WRITE_VALUE_DECREMENT = 0x1001,
};

// Selects the coherence domain promised by the API allocation identity. A
// private CPU mapping of device memory does not make the allocation a
// host-shared atomic target. The caller holds the target's preparation lease.
static inline hrx_atomic_flags_t iree_hip_stream_value_target_scope(
    const iree_hal_streaming_retained_buffer_ref_t* target) {
  return target->is_cross_context || target->owner_wrapper->memory_kind !=
                                         IREE_HAL_STREAMING_MEMORY_KIND_DEVICE
             ? HRX_ATOMIC_FLAG_SYSTEM_SCOPE
             : HRX_ATOMIC_FLAG_NONE;
}

// Translates one HIP write into a queue-independent HRX atomic descriptor.
iree_status_t iree_hip_stream_write_value_operation_initialize(
    uint64_t value, unsigned int flags, hrx_atomic_width_t width,
    hrx_atomic_operation_t* out_operation);

// Translates one HIP wait predicate into a queue-independent HRX descriptor.
// Values and masks are narrowed to |width| before the predicate is built.
iree_status_t iree_hip_stream_wait_value_operation_initialize(
    uint64_t value, uint64_t mask, unsigned int flags, hrx_atomic_width_t width,
    hrx_atomic_operation_t* out_operation);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // HRX_BINDING_HIP_STREAM_VALUE_H_
