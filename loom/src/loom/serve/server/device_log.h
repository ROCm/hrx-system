// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVER_DEVICE_LOG_H_
#define LOOM_SERVE_SERVER_DEVICE_LOG_H_

#include "iree/hal/device_event.h"
#include "loom/serve/transport/http/server.h"

#ifdef __cplusplus
extern "C" {
#endif

// Immutable binding established before opening a device.
typedef struct loom_serve_device_log_t {
  // Owner of the shared server history.
  loom_serve_http_server_t* server;
  // Device index in the host's resource inventory.
  iree_host_size_t device_index;
  // Optional trusted host destination for every original HAL event.
  iree_hal_device_event_sink_t details;
} loom_serve_device_log_t;

// Publishes the numeric facts of a driver failure to the server log. Calls
// the host's details sink outside publication with the original borrowed
// event, including non-failure events. The binding, server, and host context
// must outlive every device and resource that can still report through them.
iree_hal_device_event_sink_t loom_serve_device_log_sink(
    loom_serve_device_log_t* log);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVER_DEVICE_LOG_H_
