// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef HRX_BINDING_HIP_COPY_ENDPOINTS_H_
#define HRX_BINDING_HIP_COPY_ENDPOINTS_H_

#include "binding/hip/api.h"
#include "common/memory.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// One resolved pointer. The application keeps the allocation alive; resolving
// an address does not retain its buffer or pool.
typedef struct iree_hip_copy_endpoint_t {
  // Borrowed allocation and byte offset, or empty for pageable host memory.
  iree_hal_streaming_buffer_ref_t reference;
  // Allocation context, borrowed when local and retained when foreign.
  // NULL for pageable host memory.
  iree_hal_streaming_context_t* context;
} iree_hip_copy_endpoint_t;

// Device and managed allocations select device copy directions.
static inline bool iree_hip_copy_endpoint_is_device(
    const iree_hip_copy_endpoint_t* endpoint) {
  return endpoint->reference.buffer &&
         endpoint->reference.buffer->memory_kind !=
             IREE_HAL_STREAMING_MEMORY_KIND_HOST;
}

// Resolves one pointer, borrowing local ownership and optionally retaining its
// foreign context. Unknown pointers remain pageable host memory. Release the
// result with the same preferred context after consuming it.
iree_hip_copy_endpoint_t iree_hip_copy_endpoint_resolve(
    iree_hal_streaming_context_t* context, const void* pointer,
    bool search_foreign);

// Checks the requested span against the application-visible allocation size.
// An unknown pointer is valid only as a host operand.
bool iree_hip_copy_endpoint_contains(const iree_hip_copy_endpoint_t* endpoint,
                                     iree_host_size_t span,
                                     bool device_operand);

// Releases a resolved foreign context; local ownership remains borrowed.
void iree_hip_copy_endpoint_deinitialize(iree_hal_streaming_context_t* context,
                                         iree_hip_copy_endpoint_t* endpoint);

// Temporary preparation state shared by direct execution, copy recording, and
// parameter updates.
typedef struct iree_hip_copy_endpoints_t {
  // Effective direction, with Default classified and NoCU normalized.
  hipMemcpyKind kind;
  // Source mapping and its context lifetime during preparation.
  iree_hip_copy_endpoint_t source;
  // Destination mapping and its context lifetime during preparation.
  iree_hip_copy_endpoint_t target;
} iree_hip_copy_endpoints_t;

// Resolves each endpoint once, preferring |context|, and validates the supplied
// spans. Explicit host operands only consult local registrations. Unknown
// host storage remains pageable and its extent is the caller's responsibility.
// On success, deinitialize with the same |context| after consuming the result.
// On failure, no references remain owned by |out_endpoints|.
hipError_t iree_hip_copy_endpoints_initialize(
    iree_hal_streaming_context_t* context, hipMemcpyKind kind,
    const void* target, iree_host_size_t target_span, const void* source,
    iree_host_size_t source_span, iree_hip_copy_endpoints_t* out_endpoints);

// Releases only foreign-context references; local preparation does no reference
// counting because its caller already owns the selected context.
void iree_hip_copy_endpoints_deinitialize(iree_hal_streaming_context_t* context,
                                          iree_hip_copy_endpoints_t* endpoints);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // HRX_BINDING_HIP_COPY_ENDPOINTS_H_
