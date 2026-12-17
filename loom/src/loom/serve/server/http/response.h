// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVER_HTTP_RESPONSE_H_
#define LOOM_SERVE_SERVER_HTTP_RESPONSE_H_

#include "loom/serve/transport/http/server.h"

#ifdef __cplusplus
extern "C" {
#endif

// Copies a complete response body into transport and consumes the claim. Peer
// closure is request-local; local framing failure propagates after consumption.
iree_status_t loom_serve_http_response_send(
    loom_serve_http_claim_t* claim, const loom_serve_http_response_head_t* head,
    iree_string_view_t body, bool* out_delivered);

// Sends a JSON routing error with the public |explanation|, or the HTTP code
// and reason phrase when empty. Consumes the claim even on framing failure.
iree_status_t loom_serve_http_response_reject(loom_serve_http_claim_t* claim,
                                              loom_serve_http_status_t status,
                                              iree_string_view_t explanation,
                                              iree_string_builder_t* scratch);

// Records the failure code and sends the public |explanation|, or the IREE
// code name when empty. The explanation may borrow |status|. Consumes both
// |status| and |claim| on every path.
iree_status_t loom_serve_http_response_error(loom_serve_http_server_t* server,
                                             loom_serve_http_claim_t* claim,
                                             iree_status_t status,
                                             iree_string_view_t explanation,
                                             iree_string_builder_t* scratch);

// An authorized management operation may report its own setup or configuration
// failure to the operator. Consumes |status|. Request execution has a separate
// owner even on a listener granting both inference and management access.
iree_status_t loom_serve_http_response_management_error(
    loom_serve_http_server_t* server, loom_serve_http_claim_t* claim,
    iree_status_t status, iree_string_builder_t* scratch);

// Sends a 404 with model_not_found. The selector may borrow |scratch|. Long
// explanations use its allocator. If the copy fails, attempts the code-only
// reply and returns the failure.
iree_status_t loom_serve_http_response_model_not_found(
    loom_serve_http_server_t* server, loom_serve_http_claim_t* claim,
    iree_string_view_t name, iree_string_builder_t* scratch);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVER_HTTP_RESPONSE_H_
