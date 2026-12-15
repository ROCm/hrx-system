// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/server/device_log.h"

#include <string.h>

static void IREE_API_PTR loom_serve_device_log_publish(
    void* user_data, const iree_hal_device_event_t* event) {
  iree_hal_device_driver_failure_event_t failure;
  if (event->type == IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE &&
      event->payload.data && event->payload.data_length >= sizeof(failure)) {
    memcpy(&failure, event->payload.data, sizeof(failure));
    if (failure.record_length >= sizeof(failure) &&
        failure.abi_version ==
            IREE_HAL_DEVICE_DRIVER_FAILURE_EVENT_ABI_VERSION_0) {
      // The temporary status borrows the message. The recorder copies it into
      // the bounded server log before the driver reclaims its storage.
      const iree_string_view_t message =
          iree_string_view_is_empty(failure.message)
              ? IREE_SV("HAL driver failure")
              : failure.message;
      iree_status_t status = iree_status_allocate(failure.status_code, __FILE__,
                                                  __LINE__, message);
      loom_serve_http_server_record_error(user_data, status);
      iree_status_free(status);
    }
  }
  iree_hal_device_event_sink_publish(iree_hal_device_event_sink_stderr(),
                                     event);
}

iree_hal_device_event_sink_t loom_serve_device_log_sink(
    loom_serve_http_server_t* server) {
  return (iree_hal_device_event_sink_t){.fn = loom_serve_device_log_publish,
                                        .user_data = server};
}
