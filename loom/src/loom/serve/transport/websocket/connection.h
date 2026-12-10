// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_TRANSPORT_WEBSOCKET_CONNECTION_H_
#define LOOM_SERVE_TRANSPORT_WEBSOCKET_CONNECTION_H_

#include "loom/serve/transport/http/server.h"
#include "loom/serve/transport/websocket/handshake.h"

#ifdef __cplusplus
extern "C" {
#endif

// Complete messages, including control frames interleaved with fragments.
typedef enum loom_serve_websocket_message_type_e {
  LOOM_SERVE_WEBSOCKET_TEXT = 1,
  LOOM_SERVE_WEBSOCKET_BINARY = 2,
  LOOM_SERVE_WEBSOCKET_CLOSE = 8,
  LOOM_SERVE_WEBSOCKET_PING = 9,
  LOOM_SERVE_WEBSOCKET_PONG = 10,
} loom_serve_websocket_message_type_t;

typedef struct loom_serve_websocket_limits_t {
  // Maximum complete data message, including all of its fragments, in bytes.
  iree_host_size_t message_byte_capacity;
  // Allocated payload bound across incomplete, queued, and taken messages.
  iree_host_size_t retained_byte_capacity;
  // Record bound including incomplete data/control and application receipts.
  iree_host_size_t message_capacity;
} loom_serve_websocket_limits_t;

// Defaults to 512 KiB per message, 1 MiB retained payload, and 64 records.
// Storage is allocated on demand; budget exhaustion fails this peer explicitly.
loom_serve_websocket_limits_t loom_serve_websocket_limits_default(void);

typedef struct loom_serve_websocket_t loom_serve_websocket_t;
typedef struct loom_serve_websocket_message_t loom_serve_websocket_message_t;

// Installs a bounded RFC 6455 receiver, replays bytes already received after
// the request, and publishes the prepared 101 response in that order. Consumes
// |claim| on every result. Success transfers sole application ownership
// to *out_socket. A peer that terminates during acceptance returns OK with a
// NULL socket; local setup or send failure returns a status with a NULL socket.
// HTTP retains its private parser and receive scratch until carrier retirement.
iree_status_t loom_serve_websocket_accept(
    loom_serve_http_claim_t* claim,
    const loom_serve_websocket_handshake_t* handshake,
    loom_serve_websocket_limits_t limits, iree_allocator_t host_allocator,
    loom_serve_websocket_t** out_socket);

// True until the peer or transport becomes terminal. A received close remains
// open long enough for the application to publish its close reply.
bool loom_serve_websocket_is_open(loom_serve_websocket_t* socket);

// True once a valid peer close was received, independently of queued messages.
bool loom_serve_websocket_peer_closed(loom_serve_websocket_t* socket);

// True when the session may send and the underlying transport has credit for
// one frame carrying |payload_length| bytes. False after a local close.
bool loom_serve_websocket_can_send(loom_serve_websocket_t* socket,
                                   iree_host_size_t payload_length);

// Takes the oldest complete message, or returns NULL when none is available.
// The receipt and its immutable views survive subsequent receives and takes;
// all allocated bytes and record credit remain charged until message_release.
// A CPU job can borrow an earlier receipt while the serialized application
// consumes later controls. Text and close reasons are validated UTF-8. Empty
// messages still return a receipt. Interleaved controls publish immediately.
// The receipt retains only the socket's bookkeeping and allocator state; it
// does not retain an HTTP slot or parser. No additional payload copy occurs.
loom_serve_websocket_message_t* loom_serve_websocket_take(
    loom_serve_websocket_t* socket,
    loom_serve_websocket_message_type_t* out_type,
    iree_const_byte_span_t* out_payload);
// Consumes a non-NULL receipt after all its borrowers retire, returning credit.
void loom_serve_websocket_message_release(
    loom_serve_websocket_message_t* message);

// Sends one text, binary, ping, or pong message directly into admitted
// transport storage. Payload is borrowed only during this call. Text is valid
// UTF-8, messages fit message_byte_capacity, and controls fit 125 bytes. The
// application serializes send, close, finish, and abort operations. Close uses
// the structured operations below so its single transition is enforced.
iree_status_t loom_serve_websocket_send(
    loom_serve_websocket_t* socket, loom_serve_websocket_message_type_t type,
    iree_const_byte_span_t payload,
    loom_serve_transport_delivery_t* out_delivery);

// Sends the sole local close. Code zero emits an empty close and requires an
// empty reason. Other codes and their UTF-8 reasons are validated by RFC 6455.
iree_status_t loom_serve_websocket_close(
    loom_serve_websocket_t* socket, uint16_t code, iree_string_view_t reason,
    loom_serve_transport_delivery_t* out_delivery);

// Echoes one validated peer-close receipt from this socket and records the sole
// local close. The receipt remains caller-owned and independently releasable.
iree_status_t loom_serve_websocket_reply_close(
    loom_serve_websocket_t* socket,
    const loom_serve_websocket_message_t* peer_close,
    loom_serve_transport_delivery_t* out_delivery);

// Consumes the application socket owner. Finish drains accepted frames after
// both peer and local close; abort cancels every non-orderly terminal path.
// Taken message receipts remain independently releasable after either call.
void loom_serve_websocket_finish(loom_serve_websocket_t* socket);
void loom_serve_websocket_abort(loom_serve_websocket_t* socket);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_TRANSPORT_WEBSOCKET_CONNECTION_H_
