// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_HTTP_H_
#define LOOM_SERVE_SERVICE_TEXT_HTTP_H_

#include "loom/serve/service/text/lifecycle.h"
#include "loom/serve/service/text/sink.h"
#include "loom/serve/transport/http/server.h"
#include "loom/service/outcome.h"

#ifdef __cplusplus
extern "C" {
#endif

// Takes the claim only on success. The owner moves its body into the queue.
// The receipt preserves the headers and stages output after row admission.
iree_status_t loom_serve_text_http_sink_allocate(
    loom_serve_http_claim_t* claim, loom_serve_text_protocol_t protocol,
    iree_allocator_t host_allocator, loom_serve_text_sink_t** out_sink);

// Refuses admission with a fixed public reason and no work error.
void loom_serve_text_http_decline(loom_serve_text_lifecycle_t* lifecycle,
                                  loom_serve_http_claim_t* claim,
                                  loom_serve_text_receipt_t receipt,
                                  loom_serve_http_status_t response_status,
                                  iree_status_code_t code,
                                  iree_string_view_t reason,
                                  iree_allocator_t host_allocator);

// Ends an immediate HTTP receipt and consumes its cause and claim. The
// owner specifies the work disposition independently of the wire status.
void loom_serve_text_http_answer_error(loom_serve_text_lifecycle_t* lifecycle,
                                       loom_serve_http_claim_t* claim,
                                       loom_serve_text_receipt_t receipt,
                                       loom_service_work_result_t work,
                                       loom_serve_http_status_t response_status,
                                       iree_status_t failure,
                                       iree_allocator_t host_allocator);

// Consumes the claim and the formatting result on every path. A failed
// encoder discards its partial response. On OK, returns carrier acceptance.
iree_status_t loom_serve_text_http_reply_json(
    loom_serve_http_claim_t* claim, loom_serve_http_status_t response_status,
    iree_status_t status, iree_string_view_t response, bool* out_delivered);

// Consumes the claim with only the code and authorized explanation. Returns
// the independent delivery status and reports carrier acceptance on OK.
iree_status_t loom_serve_text_http_reply_error(
    loom_serve_http_claim_t* claim, loom_serve_http_status_t response_status,
    iree_status_code_t code, iree_string_view_t explanation,
    iree_allocator_t host_allocator, bool* out_delivered);

// Consumes the claim on model failure. The registration retains the original
// failure. Reports carrier acceptance of the bounded notice on OK.
iree_status_t loom_serve_text_http_unavailable(loom_serve_http_claim_t* claim,
                                               iree_status_code_t code,
                                               bool* out_delivered);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_HTTP_H_
