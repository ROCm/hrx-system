// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/device.h"
#include "common/graph.h"
#include "common/host_callback.h"
#include "common/stream.h"
#include "libhrx/src/libhrx/stream.h"

typedef struct iree_hal_streaming_capture_host_function_t {
  // Host function copied into the captured graph node.
  void (*fn)(void* user_data);
  // Opaque application payload copied into the captured graph node.
  void* user_data;
} iree_hal_streaming_capture_host_function_t;

static iree_status_t iree_hal_streaming_capture_record_host_function(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, void* user_data,
    iree_hal_streaming_graph_node_t** out_terminal_node) {
  iree_hal_streaming_capture_host_function_t* capture =
      (iree_hal_streaming_capture_host_function_t*)user_data;
  return iree_hal_streaming_graph_add_host_call_node(
      graph, dependencies, dependency_count, capture->fn, capture->user_data,
      out_terminal_node);
}

iree_status_t iree_hal_streaming_queue_host_call(
    iree_hal_streaming_stream_t* stream, iree_hal_host_call_t call,
    const uint64_t args[4], iree_hal_host_call_flags_t flags,
    uint64_t* out_stream_value) {
  IREE_ASSERT_ARGUMENT(stream);
  IREE_ASSERT_ARGUMENT(call.fn);
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_slim_mutex_lock(&stream->mutex);
  iree_status_t status =
      stream->context
          ? hrx_stream_queue_host_call(stream->hrx_stream, call, args, flags,
                                       out_stream_value)
          : iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                             "stream execution context has been destroyed");
  iree_slim_mutex_unlock(&stream->mutex);

  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t iree_hal_streaming_enqueue_host_function(
    iree_hal_streaming_stream_t* stream, void (*fn)(void*), void* user_data,
    iree_host_size_t user_data_size, uint64_t* out_stream_value) {
  *out_stream_value = 0;
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_streaming_context_t* context = NULL;
  if (!iree_hal_streaming_stream_retain_context(stream, &context)) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "stream execution context has been destroyed");
  }
  iree_hal_host_call_t call;
  iree_status_t status = iree_hal_streaming_host_callback_prepare(
      context->device_entry->host_callbacks,
      iree_hal_streaming_make_host_function(fn), user_data, user_data_size,
      /*resource=*/NULL, &call);

  if (iree_status_is_ok(status)) {
    const uint64_t args[4] = {0, 0, 0, 0};
    status = iree_hal_streaming_queue_host_call(
        stream, call, args, IREE_HAL_HOST_CALL_FLAG_NONE, out_stream_value);
    iree_hal_resource_release(call.resource);
  }
  iree_hal_streaming_context_release(context);

  IREE_TRACE_ZONE_END(z0);
  return status;
}

iree_status_t iree_hal_streaming_launch_host_function(
    iree_hal_streaming_stream_t* stream, void (*fn)(void*), void* user_data) {
  IREE_ASSERT_ARGUMENT(stream);
  IREE_ASSERT_ARGUMENT(fn);
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_streaming_capture_host_function_t capture = {
      .fn = fn,
      .user_data = user_data,
  };
  bool was_capturing = false;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_hal_streaming_capture_try_record_node(
              stream, iree_hal_streaming_capture_record_host_function, &capture,
              &was_capturing));
  if (was_capturing) {
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }

  uint64_t accepted_value = 0;
  iree_status_t status = iree_hal_streaming_enqueue_host_function(
      stream, fn, user_data, /*user_data_size=*/0, &accepted_value);
  status = iree_hal_streaming_stream_retire_on_error(
      stream, accepted_value != 0, status);
  IREE_TRACE_ZONE_END(z0);
  return status;
}
