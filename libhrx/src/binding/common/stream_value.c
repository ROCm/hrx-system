// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/stream_value.h"

#include "common/hrx_bridge.h"
#include "common/stream.h"

static iree_status_t iree_hal_streaming_validate_value_stream_locked(
    iree_hal_streaming_stream_t* stream) {
  if (IREE_UNLIKELY(!stream->context || !stream->hrx_stream)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "stream execution context has been destroyed");
  }
  if (IREE_UNLIKELY(stream->capture_status !=
                    IREE_HAL_STREAMING_CAPTURE_STATUS_NONE)) {
    if (stream->capture_status == IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE) {
      return iree_make_status(
          IREE_STATUS_ABORTED,
          "stream capture began before value operation submission");
    }
    return iree_make_status(
        IREE_STATUS_DATA_LOSS,
        "stream capture was already invalidated before value operation");
  }
  return iree_ok_status();
}

iree_status_t iree_hal_streaming_queue_value_operations(
    iree_hal_streaming_stream_t* stream, iree_host_size_t operation_count,
    const hrx_atomic_operation_t* operations) {
  IREE_ASSERT_ARGUMENT(stream);
  if (IREE_UNLIKELY(operation_count == 0 || !operations)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "stream value operation batch is empty");
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, operation_count);

  iree_slim_mutex_lock(&stream->mutex);
  iree_status_t status =
      iree_hal_streaming_validate_value_stream_locked(stream);
  if (iree_status_is_ok(status)) {
    status = HRX_CALL(hrx_stream_atomic_batch(stream->hrx_stream,
                                              operation_count, operations));
  }
  iree_slim_mutex_unlock(&stream->mutex);

  IREE_TRACE_ZONE_END(z0);
  return status;
}
