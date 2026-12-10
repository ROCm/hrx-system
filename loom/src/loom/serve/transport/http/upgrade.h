// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Private ownership bridge from a claimed HTTP request to one upgraded
// protocol implementation. This target is visible only to WebSocket transport.

#ifndef LOOM_SERVE_TRANSPORT_HTTP_UPGRADE_H_
#define LOOM_SERVE_TRANSPORT_HTTP_UPGRADE_H_

#include "iree/net/carrier.h"
#include "loom/serve/transport/http/server.h"

#ifdef __cplusplus
extern "C" {
#endif

// Receiver installed before the protocol response is published. HTTP retains
// its carrier, parser, and provided-receive scratch through I/O retirement.
typedef struct loom_serve_http_protocol_t {
  // Ordered borrowed bytes; an empty span denotes peer EOF.
  iree_status_t (*receive)(void* self, iree_const_byte_span_t bytes);
  // Releases protocol ownership exactly once after I/O retirement.
  void (*release)(void* self);
  // Owned receiver context.
  void* self;
} loom_serve_http_protocol_t;

// Installs and replays retained protocol bytes. False means the receiver became
// terminal; protocol ownership still transferred.
bool loom_serve_http_upgrade_install(loom_serve_http_claim_t* claim,
                                     loom_serve_http_protocol_t protocol);

bool loom_serve_http_upgrade_is_open(const loom_serve_http_claim_t* claim);
bool loom_serve_http_upgrade_can_send(const loom_serve_http_claim_t* claim,
                                      iree_host_size_t byte_length);

// Submits the protocol-switch response, selecting the suffix when HTTP already
// elicited reader loss with its invariant version prefix.
iree_status_t loom_serve_http_upgrade_accept(
    loom_serve_http_claim_t* claim, iree_net_send_prefix_t response,
    iree_net_send_prefix_t response_after_version,
    loom_serve_transport_delivery_t* out_delivery);

// Submits a protocol packet after acceptance.
iree_status_t loom_serve_http_upgrade_send(
    loom_serve_http_claim_t* claim, iree_net_send_prefix_t packet,
    loom_serve_transport_delivery_t* out_delivery);

void loom_serve_http_upgrade_finish(loom_serve_http_claim_t* claim);
void loom_serve_http_upgrade_abort(loom_serve_http_claim_t* claim);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_TRANSPORT_HTTP_UPGRADE_H_
