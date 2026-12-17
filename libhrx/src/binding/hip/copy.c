// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "binding/hip/copy.h"

#include <string.h>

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
// foreign-context ownership stay at admission. Transfer execution performs no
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
                                        unsigned int flags, bool extended,
                                        iree_hip_copy_options_t* out_options) {
  const unsigned int transfer_hints =
      hipMemcpyFlagPreferOverlapWithCompute | hipMemcpyFlagExtPreferCE;
  const unsigned int indirect =
      hipMemcpyFlagExtOpIndirectSrc | hipMemcpyFlagExtOpIndirectDst;
  const unsigned int operations = hipMemcpyFlagExtOpSwap | indirect;
  const unsigned int linear_only =
      hipMemcpyFlagExtPreferComputeEngine | hipMemcpyFlagExtPreferBroadcast;
  const unsigned int extended_hints =
      extended ? linear_only | hipMemcpyFlagExtPreferLinear : 0;
  if (order < hipMemcpySrcAccessOrderStream ||
      order > hipMemcpySrcAccessOrderAny ||
      (flags & ~(transfer_hints | operations | extended_hints)) ||
      ((flags & hipMemcpyFlagExtOpSwap) && (flags & indirect)) ||
      ((flags & linear_only) && (flags & operations)) ||
      iree_all_bits_set(flags, hipMemcpyFlagExtPreferCE |
                                   hipMemcpyFlagExtPreferComputeEngine) ||
      iree_all_bits_set(flags, hipMemcpyFlagExtPreferLinear |
                                   hipMemcpyFlagExtPreferBroadcast)) {
    return hipErrorInvalidValue;
  }
  if (flags & operations) {
    return hipErrorNotSupported;
  }
  // A specific engine preference takes precedence over the overlap hint.
  // Grouping and locality are advisory. Each entry can execute individually.
  *out_options = (iree_hip_copy_options_t){
      .source_order = order,
      .prefer_transfer = (flags & transfer_hints) &&
                         !(flags & hipMemcpyFlagExtPreferComputeEngine),
  };
  return hipSuccess;
}

typedef struct iree_hip_linear_copies_t {
  // First destination byte of each copy.
  void* const* targets;
  // First source byte of each copy.
  void* const* sources;
  // Forward byte lengths.
  const size_t* lengths;
  // Optional reverse byte lengths, reserved for swaps.
  const size_t* reverse_lengths;
  // Number of attribute ranges. Zero selects ordinary stream ordering.
  size_t range_count;
  // Inclusive start of each range in the copy list.
  const size_t* starts;
  // Selects the attribute layout and the extended API's capture policy.
  bool extended;
  // Exactly one array with the caller's declared element stride.
  union {
    // Single-copy or original batch attributes.
    const hipMemcpyAttributes* ordinary;
    // Beta batch attributes with reserved words after each entry.
    const hipExtMemcpyAttributes* extended;
  } attributes;
} iree_hip_linear_copies_t;

typedef struct iree_hip_copy_entry_t {
  // Owned endpoints and geometry, held until the batch has been submitted.
  iree_hip_prepared_memcpy_t copy;
  // Effective preferences of this entry.
  iree_hip_copy_options_t options;
} iree_hip_copy_entry_t;

static hipError_t iree_hip_copy_range_options(
    const iree_hip_linear_copies_t* linear, size_t index,
    iree_hip_copy_options_t* out_options) {
  if (linear->extended) {
    const hipExtMemcpyAttributes* attr = &linear->attributes.extended[index];
    static const uint32_t reserved[8] = {0};
    if (memcmp(attr->reserved, reserved, sizeof(reserved)) != 0) {
      return hipErrorInvalidValue;
    }
    return iree_hip_copy_options(attr->srcAccessOrder, attr->flags,
                                 /*extended=*/true, out_options);
  }
  const hipMemcpyAttributes* attr = &linear->attributes.ordinary[index];
  return iree_hip_copy_options(attr->srcAccessOrder, attr->flags,
                               /*extended=*/false, out_options);
}

static hipError_t iree_hip_prepare_linear_copy(
    iree_hal_streaming_context_t* context,
    const iree_hip_linear_copies_t* linear, size_t index,
    iree_hip_prepared_memcpy_t* out_copy,
    hipMemcpy3DParms* out_capture_params) {
  void* target = linear->targets[index];
  const void* source = linear->sources[index];
  size_t length = linear->lengths[index];
  if (!target || !source || !length ||
      (linear->reverse_lengths && linear->reverse_lengths[index])) {
    return hipErrorInvalidValue;
  }
  iree_hip_copy_endpoints_t endpoints;
  hipError_t result = iree_hip_copy_endpoints_initialize(
      context, hipMemcpyDefault, target, length, source, length, &endpoints);
  if (result != hipSuccess) {
    return result;
  }
  *out_copy = iree_hip_memcpy_contiguous(target, source, length, endpoints);
  if (out_capture_params) {
    *out_capture_params =
        iree_hip_memcpy_1d_params(target, source, length, hipMemcpyDefault);
  }
  return hipSuccess;
}

static bool iree_hip_copy_operand(const hipMemcpy3DOperand* operand,
                                  hipExtent extent, hipArray_t* array,
                                  hipPos* position, hipPitchedPtr* pointer) {
  switch (operand->type) {
    case hipMemcpyOperandTypePointer: {
      const size_t width =
          operand->op.ptr.rowLength ? operand->op.ptr.rowLength : extent.width;
      const size_t height = operand->op.ptr.layerHeight
                                ? operand->op.ptr.layerHeight
                                : extent.height;
      *pointer = (hipPitchedPtr){operand->op.ptr.ptr, width, width, height};
      return pointer->ptr != NULL;
    }
    case hipMemcpyOperandTypeArray: {
      const hipOffset3D offset = operand->op.array.offset;
      *position = (hipPos){offset.x, offset.y, offset.z};
      *array = operand->op.array.array;
      return *array != NULL;
    }
    default:
      return false;
  }
}

static hipError_t iree_hip_prepare_rectangular_copy(
    iree_hal_streaming_context_t* context, const hipMemcpy3DBatchOp* op,
    iree_hip_prepared_memcpy_t* out_copy,
    hipMemcpy3DParms* out_capture_params) {
  hipMemcpy3DParms params = {.extent = op->extent, .kind = hipMemcpyDefault};
  if (!iree_hip_copy_operand(&op->src, op->extent, &params.srcArray,
                             &params.srcPos, &params.srcPtr) ||
      !iree_hip_copy_operand(&op->dst, op->extent, &params.dstArray,
                             &params.dstPos, &params.dstPtr)) {
    return hipErrorInvalidValue;
  }
  hipError_t result = iree_hip_prepare_owned_memcpy3d(
      context, &params, /*pitches_in_elements=*/true, out_copy);
  if (result == hipSuccess && out_capture_params) {
    // HIP graph queries express pointer pitch in bytes and array positions
    // and width in elements.
    if (!params.srcArray) {
      params.srcPtr.pitch = out_copy->geometry.source.row_pitch;
    }
    if (!params.dstArray) {
      params.dstPtr.pitch = out_copy->geometry.target.row_pitch;
    }
    *out_capture_params = params;
  }
  return result;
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

// Validate every descriptor and retain its owners before submitting work.
// A one-copy call uses only stack storage. HIP graph coordinates are needed
// only during capture and share the allocation with the prepared entries.
static hipError_t iree_hip_copy_batch(hipStream_t stream, size_t count,
                                      const iree_hip_linear_copies_t* linear,
                                      const hipMemcpy3DBatchOp* rectangles,
                                      size_t* failure_index) {
  if (failure_index) {
    *failure_index = SIZE_MAX;
  }
  if (!count || (!linear && !rectangles)) {
    return hipErrorInvalidValue;
  }
  if (linear) {
    const bool has_attributes = linear->extended
                                    ? linear->attributes.extended != NULL
                                    : linear->attributes.ordinary != NULL;
    if (!linear->targets || !linear->sources || !linear->lengths ||
        linear->range_count > count ||
        (linear->range_count &&
         (!has_attributes || !linear->starts || linear->starts[0] != 0))) {
      return hipErrorInvalidValue;
    }
  }
  iree_hip_resolved_stream_t execution;
  hipError_t result = iree_hip_resolve_registered_stream(stream, &execution);
  if (result != hipSuccess) {
    return result;
  }
  iree_hal_streaming_context_t* context = execution.context;
  iree_hal_streaming_capture_status_t capture_status =
      IREE_HAL_STREAMING_CAPTURE_STATUS_NONE;
  if (iree_hal_streaming_context_has_capture_streams(context)) {
    if (linear && linear->extended) {
      result = iree_hip_copy_reject_capture(execution.stream);
    } else {
      result = iree_status_to_hip_result(iree_hal_streaming_capture_status(
          execution.stream, &capture_status, NULL));
      if (capture_status == IREE_HAL_STREAMING_CAPTURE_STATUS_INVALIDATED) {
        result = hipErrorStreamCaptureInvalidated;
      }
    }
  }

  iree_hip_copy_entry_t single;
  iree_hip_capture_copy_t single_capture;
  iree_hip_copy_entry_t* entries = &single;
  iree_hip_capture_copy_t* captures =
      capture_status == IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE
          ? &single_capture
          : NULL;
  if (result == hipSuccess && count > 1) {
    static_assert(sizeof(*entries) % iree_alignof(iree_hip_capture_copy_t) == 0,
                  "capture descriptors must remain aligned");
    const size_t stride = sizeof(*entries) + (captures ? sizeof(*captures) : 0);
    result =
        iree_status_to_hip_result(iree_allocator_malloc_array_uninitialized(
            context->host_allocator, count, stride, (void**)&entries));
    if (result == hipSuccess && captures) {
      captures = (iree_hip_capture_copy_t*)(entries + count);
    }
  }

  size_t prepared_count = 0;
  size_t next_range = 0;
  iree_hip_copy_options_t options = {.source_order =
                                         hipMemcpySrcAccessOrderStream};
  for (size_t i = 0; i < count && result == hipSuccess; ++i) {
    iree_hip_prepared_memcpy_t* copy = &entries[i].copy;
    hipMemcpy3DParms* capture_params = captures ? &captures[i].params : NULL;
    if (linear) {
      // Attribute indices mark the start of a contiguous range. A malformed
      // range is a batch-level error, with no single failing copy.
      if (next_range < linear->range_count && linear->starts[next_range] == i) {
        result = iree_hip_copy_range_options(linear, next_range, &options);
        ++next_range;
        if (next_range < linear->range_count &&
            (linear->starts[next_range] <= i ||
             linear->starts[next_range] >= count)) {
          result = hipErrorInvalidValue;
        }
        if (result != hipSuccess) {
          break;
        }
      }
      result = iree_hip_prepare_linear_copy(context, linear, i, copy,
                                            capture_params);
    } else {
      const hipMemcpy3DBatchOp* op = &rectangles[i];
      result = iree_hip_copy_options(op->srcAccessOrder, op->flags,
                                     /*extended=*/false, &options);
      if (result == hipSuccess) {
        result = iree_hip_prepare_rectangular_copy(context, op, copy,
                                                   capture_params);
      }
    }
    if (result == hipSuccess) {
      ++prepared_count;
      entries[i].options = options;
      if (captures) {
        captures[i].copy = copy;
        if (options.source_order == hipMemcpySrcAccessOrderDuringApiCall) {
          result = iree_hip_copy_reject_capture(execution.stream);
        }
      } else if (iree_hip_copy_geometry_overlaps(&copy->geometry,
                                                 (uintptr_t)copy->source,
                                                 (uintptr_t)copy->target)) {
        result = hipErrorInvalidValue;
      }
    }
    if (result != hipSuccess && failure_index) {
      *failure_index = i;
    }
  }

  bool captured = false;
  if (result == hipSuccess && captures) {
    result = iree_hip_capture_memcpy_nodes(execution.stream, count, captures,
                                           failure_index, &captured);
  }
  if (result == hipSuccess && !captured) {
    iree_status_t status =
        iree_hal_streaming_context_order_stream(context, execution.stream);
    for (size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
      status = iree_hip_copy_submit(&execution, &entries[i].copy,
                                    entries[i].options);
      if (!iree_status_is_ok(status) && failure_index) {
        *failure_index = i;
      }
    }
    result = iree_status_to_hip_result(status);
  }
  for (size_t i = 0; i < prepared_count; ++i) {
    iree_hip_prepared_memcpy_deinitialize(context, &entries[i].copy);
  }
  if (entries != &single) {
    iree_allocator_free(context->host_allocator, entries);
  }
  iree_hip_resolved_stream_release(&execution);
  return result;
}

HIPAPI hipError_t hipMemcpyWithAttributesAsync(void* dst, const void* src,
                                               size_t size,
                                               hipMemcpyAttributes* attr,
                                               hipStream_t stream) {
  HIP_API_BEGIN();
  void* source = (void*)src;
  const size_t start = 0;
  const iree_hip_linear_copies_t linear = {
      .targets = &dst,
      .sources = &source,
      .lengths = &size,
      .range_count = 1,
      .starts = &start,
      .attributes.ordinary = attr,
  };
  HIP_RETURN_ERROR(iree_hip_copy_batch(stream, 1, &linear, NULL, NULL));
}

HIPAPI hipError_t hipMemcpyBatchAsync(void** dsts, void** srcs, size_t* sizes,
                                      size_t count, hipMemcpyAttributes* attrs,
                                      size_t* attrsIdxs, size_t numAttrs,
                                      size_t* failIdx, hipStream_t stream) {
  HIP_API_BEGIN();
  const iree_hip_linear_copies_t linear = {
      .targets = dsts,
      .sources = srcs,
      .lengths = sizes,
      .range_count = numAttrs,
      .starts = attrsIdxs,
      .attributes.ordinary = attrs,
  };
  HIP_RETURN_ERROR(iree_hip_copy_batch(stream, count, &linear, NULL, failIdx));
}

HIPAPI hipError_t hipExtMemcpyBatchAsync(
    void** dsts, void** srcs, size_t* sizes, size_t* sizesDst,
    hipExtMemcpyWait* waits, hipExtMemcpySignal* signals, size_t count,
    hipExtMemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs,
    hipStream_t stream) {
  HIP_API_BEGIN();
  if (waits || signals) {
    HIP_RETURN_ERROR(hipErrorNotSupported);
  }
  const iree_hip_linear_copies_t linear = {
      .targets = dsts,
      .sources = srcs,
      .lengths = sizes,
      .reverse_lengths = sizesDst,
      .range_count = numAttrs,
      .starts = attrsIdxs,
      .extended = true,
      .attributes.extended = attrs,
  };
  HIP_RETURN_ERROR(iree_hip_copy_batch(stream, count, &linear, NULL, NULL));
}

HIPAPI hipError_t hipMemcpy3DWithAttributesAsync(hipMemcpy3DBatchOp* op,
                                                 unsigned long long flags,
                                                 hipStream_t stream) {
  HIP_API_BEGIN();
  if (flags) {
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  HIP_RETURN_ERROR(iree_hip_copy_batch(stream, 1, NULL, op, NULL));
}

HIPAPI hipError_t hipMemcpy3DBatchAsync(size_t numOps,
                                        hipMemcpy3DBatchOp* opList,
                                        size_t* failIdx,
                                        unsigned long long flags,
                                        hipStream_t stream) {
  HIP_API_BEGIN();
  if (flags) {
    if (failIdx) {
      *failIdx = SIZE_MAX;
    }
    HIP_RETURN_ERROR(hipErrorInvalidValue);
  }
  HIP_RETURN_ERROR(iree_hip_copy_batch(stream, numOps, NULL, opList, failIdx));
}
