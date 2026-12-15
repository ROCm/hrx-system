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

// Records HAL driver failures in the server diagnostic stream and forwards
// every device event to stderr. |server| must outlive all devices using the
// sink. No event storage is retained after the callback returns.
iree_hal_device_event_sink_t loom_serve_device_log_sink(
    loom_serve_http_server_t* server);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVER_DEVICE_LOG_H_
