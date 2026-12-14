// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_HTTP_H_
#define LOOM_SERVE_SERVICE_TEXT_HTTP_H_

#include "loom/serve/service/text/consumer.h"
#include "loom/serve/service/text/telemetry.h"
#include "loom/serve/transport/http/server.h"

#ifdef __cplusplus
extern "C" {
#endif

// Takes the claim only on success. The owner moves its body into the queue.
// The receipt preserves the headers and stages output after row admission.
// Telemetry outlives the receipt and is touched only by its owner.
iree_status_t loom_serve_text_http_consumer_allocate(
    loom_serve_http_claim_t* claim, loom_serve_text_telemetry_t* telemetry,
    loom_serve_text_receipt_t receipt, loom_serve_text_protocol_t protocol,
    iree_allocator_t host_allocator, loom_serve_text_consumer_t* out_consumer);

// Ends a rejected protocol receipt, consumes failure, and relinquishes its
// request claim. Independent scratch permits rejection during CPU output;
// response construction and delivery failure remain owned by this receipt.
void loom_serve_text_http_reject(loom_serve_text_telemetry_t* telemetry,
                                 loom_serve_http_claim_t* claim,
                                 loom_serve_text_receipt_t receipt,
                                 loom_serve_http_status_t response_status,
                                 iree_status_t failure,
                                 iree_allocator_t host_allocator);

// Consumes an already-accounted claim on model failure. Reports unavailability
// and the original code. The registration retains the shared diagnostic.
void loom_serve_text_http_unavailable(loom_serve_text_telemetry_t* telemetry,
                                      loom_serve_text_receipt_t receipt,
                                      loom_serve_http_claim_t* claim,
                                      iree_status_code_t code);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_HTTP_H_
