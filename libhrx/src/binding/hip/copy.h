// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef HRX_BINDING_HIP_COPY_H_
#define HRX_BINDING_HIP_COPY_H_

#include "binding/hip/copy_endpoints.h"
#include "binding/hip/copy_geometry.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct iree_hip_memcpy3d_array_ownership_t {
  // Source array retained while translated pointers are in use.
  struct hipArray_st* src_array;
  // Destination array retained while translated pointers are in use.
  struct hipArray_st* dst_array;
} iree_hip_memcpy3d_array_ownership_t;

typedef struct iree_hip_prepared_memcpy_t {
  // Array owners held through submission, graph construction, or an edit.
  iree_hip_memcpy3d_array_ownership_t arrays;
  // Resolved endpoints, including temporary foreign-context references.
  iree_hip_copy_endpoints_t endpoints;
  // First destination byte, including the descriptor origin.
  void* target;
  // First source byte, including the descriptor origin.
  const void* source;
  // Checked offsets, spans, and strides for execution and staging.
  iree_hip_copy_geometry_t geometry;
} iree_hip_prepared_memcpy_t;

// Resolves any arrays once and checks both complete pointer windows. In a
// batch the pointer pitches are measured in the same elements as the width.
hipError_t iree_hip_prepare_owned_memcpy3d(
    iree_hal_streaming_context_t* context, const hipMemcpy3DParms* params,
    bool pitches_in_elements, iree_hip_prepared_memcpy_t* out_copy);
void iree_hip_prepared_memcpy_deinitialize(
    iree_hal_streaming_context_t* context, iree_hip_prepared_memcpy_t* copy);

static inline hipMemcpy3DParms iree_hip_memcpy_1d_params(void* target,
                                                         const void* source,
                                                         size_t length,
                                                         hipMemcpyKind kind) {
  return (hipMemcpy3DParms){
      .srcPtr = {(void*)source, length, length, 1},
      .dstPtr = {target, length, length, 1},
      .extent = {length, 1, 1},
      .kind = kind,
  };
}

// Constructs the geometry of a checked contiguous range without parsing a
// synthetic 3D descriptor or resolving either allocation again.
static inline iree_hip_prepared_memcpy_t iree_hip_memcpy_contiguous(
    void* target, const void* source, size_t length,
    iree_hip_copy_endpoints_t endpoints) {
  return (iree_hip_prepared_memcpy_t){
      .endpoints = endpoints,
      .target = target,
      .source = source,
      .geometry =
          {
              .extent = {length, 1, 1},
              .length = length,
              .source = {.span = length,
                         .row_pitch = length,
                         .slice_pitch = length},
              .target = {.span = length,
                         .row_pitch = length,
                         .slice_pitch = length},
          },
  };
}

static inline iree_hal_transfer_region_t iree_hip_memcpy_region(
    const iree_hip_copy_geometry_t* geometry) {
  return (iree_hal_transfer_region_t){
      .row_length = geometry->extent.width,
      .row_count = geometry->extent.height,
      .slice_count = geometry->extent.depth,
      .source_strides = {geometry->source.row_pitch,
                         geometry->source.slice_pitch},
      .target_strides = {geometry->target.row_pitch,
                         geometry->target.slice_pitch},
  };
}

// Submits a validated copy after the caller has established stream ordering.
iree_status_t iree_hip_memcpy_execute(
    iree_hal_streaming_context_t* context,
    const iree_hip_copy_endpoints_t* endpoints, void* dst, const void* src,
    const iree_hal_transfer_region_t* region,
    iree_hal_streaming_stream_t* stream, bool wait);

typedef struct iree_hip_capture_copy_t {
  // HIP coordinates retained in the node for graph queries and updates.
  hipMemcpy3DParms params;
  // Checked byte geometry and retained endpoints for recording.
  const iree_hip_prepared_memcpy_t* copy;
} iree_hip_capture_copy_t;

// Validates the whole batch before recording it in one capture transaction.
hipError_t iree_hip_capture_memcpy_nodes(iree_hal_streaming_stream_t* stream,
                                         size_t count,
                                         const iree_hip_capture_copy_t* copies,
                                         size_t* failure_index,
                                         bool* out_was_capturing);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // HRX_BINDING_HIP_COPY_H_
