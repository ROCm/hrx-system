// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "binding/hip/copy.h"

#include "binding/hip/error_state.h"
#include "binding/hip/staged_copy.h"
#include "binding/hip/status_conversion.h"
#include "binding/hip/stream.h"
#include "common/context.h"
#include "common/direct_transfer.h"
#include "common/graph.h"
#include "common/stream.h"
#include "libhrx/src/libhrx/stream.h"

// Consumes the frontend's checked endpoint facts. Pointer classification and
// foreign-context ownership stay at admission; transfer execution performs no
// pointer-table lookup and does not acquire allocation ownership.
iree_status_t iree_hip_memcpy_execute(
    iree_hal_streaming_context_t* context,
    const iree_hip_copy_endpoints_t* endpoints, void* dst, const void* src,
    const iree_hal_transfer_region_t* region,
    iree_hal_streaming_stream_t* stream, bool wait) {
  const iree_hal_streaming_buffer_ref_t dst_ref = endpoints->target.reference;
  const iree_hal_streaming_buffer_ref_t src_ref = endpoints->source.reference;
  switch (endpoints->kind) {
    case hipMemcpyHostToDevice:
      return iree_hal_streaming_memcpy_host_to_device_resolved(
          endpoints->target.context, context, dst_ref, src, src_ref, region,
          stream, wait);
    case hipMemcpyDeviceToHost:
      return iree_hal_streaming_memcpy_device_to_host_resolved(
          endpoints->source.context, context, dst, dst_ref, src_ref, region,
          stream, wait);
    case hipMemcpyDeviceToDevice:
      if (wait &&
          dst_ref.buffer->memory_kind ==
              IREE_HAL_STREAMING_MEMORY_KIND_MANAGED &&
          src_ref.buffer->memory_kind ==
              IREE_HAL_STREAMING_MEMORY_KIND_MANAGED) {
        return iree_hal_streaming_direct_transfer_host_and_wait(
            stream, (const uint8_t*)src_ref.buffer->host_ptr + src_ref.offset,
            (uint8_t*)dst_ref.buffer->host_ptr + dst_ref.offset, region);
      }
      if (endpoints->source.context != context ||
          endpoints->target.context != context) {
        const iree_hip_staged_copy_endpoint_t source = {
            .context = endpoints->source.context,
            .buffer = src_ref.buffer->buffer,
            .offset = src_ref.offset,
            .row_pitch = region->source_strides.row_stride,
            .slice_pitch = region->source_strides.slice_stride,
        };
        const iree_hip_staged_copy_endpoint_t target = {
            .context = endpoints->target.context,
            .buffer = dst_ref.buffer->buffer,
            .offset = dst_ref.offset,
            .row_pitch = region->target_strides.row_stride,
            .slice_pitch = region->target_strides.slice_stride,
        };
        return iree_hip_staged_copy_3d(stream, &target, &source,
                                       region->row_length, region->row_count,
                                       region->slice_count);
      }
      return iree_hal_streaming_memcpy_device_to_device_resolved(
          context, dst_ref, src_ref, region, stream, wait);
    case hipMemcpyHostToHost:
      return iree_hal_streaming_direct_transfer_host_and_wait(stream, src, dst,
                                                              region);
    default:
      IREE_CHECK_UNREACHABLE("copy direction is resolved at admission");
  }
}

typedef struct iree_hip_copy_options_t {
  // When the native queue may read or capture the source bytes.
  hipMemcpySrcAccessOrder source_order;
  // Prefer an eligible transfer-only queue for this operation alone.
  bool prefer_transfer;
} iree_hip_copy_options_t;

static hipError_t iree_hip_copy_options(hipMemcpySrcAccessOrder order,
                                        unsigned int flags,
                                        iree_hip_copy_options_t* out_options) {
  const unsigned int transfer_hints =
      hipMemcpyFlagPreferOverlapWithCompute | hipMemcpyFlagExtPreferCE;
  const unsigned int operations = hipMemcpyFlagExtOpSwap |
                                  hipMemcpyFlagExtOpIndirectSrc |
                                  hipMemcpyFlagExtOpIndirectDst;
  if (order < hipMemcpySrcAccessOrderStream ||
      order > hipMemcpySrcAccessOrderAny ||
      (flags & ~(transfer_hints | operations))) {
    return hipErrorInvalidValue;
  }
  if (flags & operations) {
    return hipErrorNotSupported;
  }
  *out_options = (iree_hip_copy_options_t){
      .source_order = order,
      .prefer_transfer = (flags & transfer_hints) != 0,
  };
  return hipSuccess;
}

// A captured copy reads the source on replay. It cannot satisfy a request
// to finish reading that source before returning to the caller.
static hipError_t iree_hip_copy_reject_capture(
    iree_hal_streaming_stream_t* stream) {
  switch (iree_hal_streaming_capture_invalidate(stream)) {
    case IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE:
      return hipErrorStreamCaptureUnsupported;
    case IREE_HAL_STREAMING_CAPTURE_STATUS_INVALIDATED:
      return hipErrorStreamCaptureInvalidated;
    default:
      return hipSuccess;
  }
}

static iree_status_t iree_hip_copy_submit(
    const iree_hip_resolved_stream_t* execution,
    const iree_hip_prepared_memcpy_t* copy, iree_hip_copy_options_t options) {
  iree_hal_streaming_context_t* context = execution->context;
  iree_hal_streaming_stream_t* stream = execution->stream;
  const iree_hal_transfer_region_t region =
      iree_hip_memcpy_region(&copy->geometry);
  const iree_hip_copy_endpoints_t* endpoints = &copy->endpoints;
  const bool during_call =
      options.source_order == hipMemcpySrcAccessOrderDuringApiCall;
  if (endpoints->kind == hipMemcpyHostToHost ||
      (endpoints->source.context && endpoints->source.context != context) ||
      (endpoints->target.context && endpoints->target.context != context)) {
    // Host transactions and foreign-context staging finish in stream order.
    return iree_hip_memcpy_execute(context, endpoints, copy->target,
                                   copy->source, &region, stream, true);
  }

  const iree_hal_streaming_buffer_ref_t source = endpoints->source.reference;
  const iree_hal_streaming_buffer_ref_t target = endpoints->target.reference;
  iree_hal_buffer_t* source_buffer =
      source.buffer ? source.buffer->buffer : NULL;
  iree_hal_buffer_t* target_buffer =
      target.buffer ? target.buffer->buffer : NULL;
  iree_hal_transfer_operation_t operation;
  bool wait = during_call;
  if (!source_buffer ||
      (during_call && endpoints->kind == hipMemcpyHostToDevice)) {
    // UPDATE captures host bytes before returning. Stream-ordered pageable
    // sources must first see preceding host producers.
    if (options.source_order == hipMemcpySrcAccessOrderStream) {
      IREE_RETURN_IF_ERROR(
          iree_hal_streaming_stream_synchronize_flushed(stream));
    }
    operation = (iree_hal_transfer_operation_t){
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
        .update = {.source_buffer = copy->source,
                   .target_buffer = target_buffer,
                   .target_offset = target.offset,
                   .region = &region},
    };
    source_buffer = NULL;
    wait = false;
  } else if (!target_buffer) {
    // A pageable destination is borrowed through completion. Retire its
    // earlier users before allowing the transfer to touch it.
    IREE_RETURN_IF_ERROR(iree_hal_streaming_stream_synchronize_flushed(stream));
    operation = (iree_hal_transfer_operation_t){
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download = {.source_buffer = source_buffer,
                     .source_offset = source.offset,
                     .target = copy->target,
                     .region = &region},
    };
    wait = true;
  } else {
    operation = (iree_hal_transfer_operation_t){
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY,
        .copy = {.source_buffer = source_buffer,
                 .source_offset = source.offset,
                 .target_buffer = target_buffer,
                 .target_offset = target.offset,
                 .region = &region},
    };
  }
  hrx_stream_queue_selection_t selection = hrx_stream_queue_follow();
  if (options.prefer_transfer && !hrx_stream_has_lane(stream->hrx_stream)) {
    IREE_RETURN_IF_ERROR(iree_hal_streaming_queue_lease_prefer_transfer(
        &stream->queue_lease, source_buffer, target_buffer, &selection));
  }
  return iree_hal_streaming_direct_transfer_selected(context, stream, selection,
                                                     1, &operation, wait);
}

HIPAPI hipError_t hipMemcpyWithAttributesAsync(void* dst, const void* src,
                                               size_t size,
                                               hipMemcpyAttributes* attr,
                                               hipStream_t stream) {
  HIP_API_BEGIN();
  if (!dst || !src || !size || !attr) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  iree_hip_copy_options_t options;
  hipError_t result =
      iree_hip_copy_options(attr->srcAccessOrder, attr->flags, &options);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hip_resolved_stream_t execution;
  result = iree_hip_resolve_registered_stream(stream, &execution);
  if (result != hipSuccess) {
    HIP_RETURN_ERROR(result);
  }
  iree_hip_copy_endpoints_t endpoints;
  result = iree_hip_copy_endpoints_initialize(
      execution.context, hipMemcpyDefault, dst, size, src, size, &endpoints);
  if (result == hipSuccess) {
    const iree_hip_prepared_memcpy_t copy =
        iree_hip_memcpy_contiguous(dst, src, size, endpoints);
    bool captured = false;
    if (iree_hip_copy_geometry_overlaps(&copy.geometry, (uintptr_t)src,
                                        (uintptr_t)dst)) {
      result = hipErrorInvalidValue;
    } else if (iree_hal_streaming_context_has_capture_streams(
                   execution.context)) {
      if (options.source_order == hipMemcpySrcAccessOrderDuringApiCall) {
        result = iree_hip_copy_reject_capture(execution.stream);
      } else {
        const hipMemcpy3DParms params =
            iree_hip_memcpy_1d_params(dst, src, size, hipMemcpyDefault);
        result = iree_hip_capture_memcpy3d_node(execution.stream, &params,
                                                &copy, &captured);
      }
    }
    if (result == hipSuccess && !captured) {
      iree_status_t status = iree_hal_streaming_context_order_stream(
          execution.context, execution.stream);
      if (iree_status_is_ok(status)) {
        status = iree_hip_copy_submit(&execution, &copy, options);
      }
      result = iree_status_to_hip_result(status);
    }
    iree_hip_copy_endpoints_deinitialize(execution.context, &endpoints);
  }
  iree_hip_resolved_stream_release(&execution);
  HIP_RETURN_ERROR(result);
}
