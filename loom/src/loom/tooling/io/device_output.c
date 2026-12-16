// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tooling/io/device_output.h"

#include <inttypes.h>
#include <string.h>

#include "iree/base/threading/mutex.h"
#include "iree/base/threading/notification.h"
#include "iree/base/threading/thread.h"

struct loom_tooling_device_output_t {
  // Allocator owning this object and its writer.
  iree_allocator_t host_allocator;
  // Private to the writer after creation.
  loom_output_stream_t stream;
  // The only thread that may block on the destination.
  iree_thread_t* writer;
  // Serializes producers and the buffer swap, never held during I/O.
  iree_slim_mutex_t mutex;
  // Wakes the writer when an empty batch gains work or producers retire.
  iree_notification_t wake;
  // The host has joined all producers and requested a final drain.
  bool closing;
  // Owned terminal write error, transferred to the host upon release.
  iree_status_t failure;
  // Index of the buffer currently owned by producers.
  uint32_t pending;
  // Bytes committed to the pending batch.
  iree_host_size_t length;
  // Whole records that could not be captured in the pending batch.
  uint64_t omitted;
  // Preallocated text, so even a device allocation failure can be reported.
  char buffers[2][64 * 1024];
};

static bool loom_tooling_device_output_append(iree_string_view_t text,
                                              void* user_data) {
  loom_tooling_device_output_t* output = user_data;
  if (text.size > sizeof(output->buffers[0]) - output->length) {
    return false;
  }
  memcpy(output->buffers[output->pending] + output->length, text.data,
         text.size);
  output->length += text.size;
  return true;
}

static void IREE_API_PTR loom_tooling_device_output_publish(
    void* user_data, const iree_hal_device_event_t* event) {
  loom_tooling_device_output_t* output = user_data;
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_slim_mutex_lock(&output->mutex);
  bool wake = false;
  if (iree_status_is_ok(output->failure)) {
    const iree_host_size_t start = output->length;
    wake = start == 0 && output->omitted == 0;
    if (!iree_hal_device_event_format_to(
            event, loom_tooling_device_output_append, output)) {
      // Roll back the entire report. A smaller report may still fit.
      output->length = start;
      ++output->omitted;
    }
  }
  iree_slim_mutex_unlock(&output->mutex);
  if (wake) {
    iree_notification_post(&output->wake, 1);
  }
  IREE_TRACE_ZONE_END(z0);
}

iree_hal_device_event_sink_t loom_tooling_device_output_sink(
    loom_tooling_device_output_t* output) {
  return (iree_hal_device_event_sink_t){
      .fn = loom_tooling_device_output_publish, .user_data = output};
}

static bool loom_tooling_device_output_ready(void* user_data) {
  loom_tooling_device_output_t* output = user_data;
  iree_slim_mutex_lock(&output->mutex);
  const bool ready = output->length || output->omitted || output->closing;
  iree_slim_mutex_unlock(&output->mutex);
  return ready;
}

static int loom_tooling_device_output_write(void* user_data) {
  loom_tooling_device_output_t* output = user_data;
  iree_status_t status = iree_ok_status();
  bool closing = false;
  while (!closing && iree_status_is_ok(status)) {
    iree_notification_await(&output->wake, loom_tooling_device_output_ready,
                            output, iree_infinite_timeout());
    iree_slim_mutex_lock(&output->mutex);
    const iree_string_view_t text =
        iree_make_string_view(output->buffers[output->pending], output->length);
    const uint64_t omitted = output->omitted;
    closing = output->closing;
    output->pending ^= 1;
    output->length = 0;
    output->omitted = 0;
    iree_slim_mutex_unlock(&output->mutex);

    IREE_TRACE_ZONE_BEGIN(z0);
    status = loom_output_stream_write(&output->stream, text);
    if (iree_status_is_ok(status) && omitted) {
      status = loom_output_stream_write_format(
          &output->stream,
          "IREE HAL device output: omitted %" PRIu64
          " event%s from this batch\n",
          omitted, omitted == 1 ? "" : "s");
    }
    IREE_TRACE_ZONE_END(z0);
  }
  iree_slim_mutex_lock(&output->mutex);
  output->failure = status;
  iree_slim_mutex_unlock(&output->mutex);
  return 0;
}

iree_status_t loom_tooling_device_output_allocate(
    loom_output_stream_t stream, iree_allocator_t host_allocator,
    loom_tooling_device_output_t** out_output) {
  *out_output = NULL;
  loom_tooling_device_output_t* output = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*output), (void**)&output));
  output->host_allocator = host_allocator;
  output->stream = stream;
  iree_slim_mutex_initialize(&output->mutex);
  iree_notification_initialize(&output->wake);
  const iree_thread_create_params_t params = {.name = IREE_SV("device-output")};
  iree_status_t status =
      iree_thread_create(loom_tooling_device_output_write, output, params,
                         host_allocator, &output->writer);
  if (iree_status_is_ok(status)) {
    *out_output = output;
  } else {
    iree_notification_deinitialize(&output->wake);
    iree_slim_mutex_deinitialize(&output->mutex);
    iree_allocator_free(host_allocator, output);
  }
  return status;
}

iree_status_t loom_tooling_device_output_free(
    loom_tooling_device_output_t* output) {
  if (!output) {
    return iree_ok_status();
  }
  iree_slim_mutex_lock(&output->mutex);
  output->closing = true;
  iree_slim_mutex_unlock(&output->mutex);
  iree_notification_post(&output->wake, 1);
  // The writer's only reference belongs to the host. Final release joins it.
  iree_thread_release(output->writer);
  iree_status_t status = output->failure;
  iree_notification_deinitialize(&output->wake);
  iree_slim_mutex_deinitialize(&output->mutex);
  iree_allocator_free(output->host_allocator, output);
  return status;
}
