// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_TRANSPORT_WEBSOCKET_HANDSHAKE_H_
#define LOOM_SERVE_TRANSPORT_WEBSOCKET_HANDSHAKE_H_

#include "loom/serve/transport/http/origin.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_serve_websocket_handshake_t {
  // Base64 RFC 6455 challenge response, always completely initialized.
  char accept[28];
  // Borrowed offered application subprotocol selected by validation, or empty.
  iree_string_view_t subprotocol;
} loom_serve_websocket_handshake_t;

// Validates an RFC 6455 server upgrade into fixed protocol data. HTTP has
// already established HTTP/1.1 framing and unique headers. Browser admission
// uses the HTTP owner's origin policy; absence permits non-browser clients.
// Selects |subprotocol| only when nonempty and present in the client's offer.
// No compression or extensions are negotiated. Failure leaves an empty value
// and the HTTP owner available for a normal rejection.
iree_status_t loom_serve_websocket_handshake_prepare(
    const loom_serve_http_request_t* request,
    loom_serve_http_origin_policy_t origin_policy,
    iree_string_view_t subprotocol,
    loom_serve_websocket_handshake_t* out_handshake);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_TRANSPORT_WEBSOCKET_HANDSHAKE_H_
