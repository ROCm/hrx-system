// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TOOLS_LOOM_ROUTER_CLIENT_H_
#define LOOM_TOOLS_LOOM_ROUTER_CLIENT_H_

#include "iree/async/address.h"
#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LOOM_ROUTER_CLIENT_BUFFER_SIZE (64 * 1024)
#define LOOM_ROUTER_CLIENT_HEADER_CAPACITY 128

typedef enum loom_router_client_framing_e {
  // The response carries no body.
  LOOM_ROUTER_CLIENT_FRAMING_NONE = 0,
  LOOM_ROUTER_CLIENT_FRAMING_LENGTH,
  LOOM_ROUTER_CLIENT_FRAMING_CHUNKED,
  // The body ends when the instance closes the connection.
  LOOM_ROUTER_CLIENT_FRAMING_CLOSE,
} loom_router_client_framing_t;

// One blocking HTTP/1.1 exchange with an instance over a socket owned by this
// object. The request always carries Connection: close. Every socket wait is
// bounded by the inactivity timeout and ends early when the cancel descriptor
// becomes readable. Storage is reused across exchanges by one thread.
typedef struct loom_router_client_t {
  // Connected socket, or -1.
  int descriptor;
  // Borrowed descriptor whose readability cancels every wait; -1 for none.
  int cancel_descriptor;
  // Asked between waits whether the downstream client is still there; a
  // false answer cancels the wait. NULL asks nothing.
  bool (*alive)(void* user_data);
  void* alive_user_data;
  // Inactivity limit applied to each socket wait.
  iree_duration_t timeout;
  // Response status code and reason phrase.
  int status_code;
  iree_string_view_t reason;
  // Response headers in wire order. Views borrow |buffer| and remain valid
  // only until the first body read.
  iree_host_size_t header_count;
  iree_string_pair_t headers[LOOM_ROUTER_CLIENT_HEADER_CAPACITY];
  loom_router_client_framing_t framing;
  // Remaining bytes of a Content-Length body or of the current chunk.
  uint64_t remaining;
  // Chunked decoder position.
  int chunk_state;
  // Received bytes not yet consumed lie in buffer[begin, end).
  iree_host_size_t begin;
  iree_host_size_t end;
  char buffer[LOOM_ROUTER_CLIENT_BUFFER_SIZE];
} loom_router_client_t;

void loom_router_client_initialize(int cancel_descriptor,
                                   iree_duration_t timeout,
                                   loom_router_client_t* out_client);

// Closes any open exchange.
void loom_router_client_deinitialize(loom_router_client_t* client);

// Cancels the waits of later calls once alive answers false; NULL clears it.
void loom_router_client_watch(loom_router_client_t* client,
                              bool (*alive)(void* user_data), void* user_data);

// Connects, sends |head| and |body|, and reads the response head, skipping
// interim 1xx responses. |head| holds the request line and headers through the
// blank line. A HEAD request's response has no body. On failure the exchange
// is closed.
iree_status_t loom_router_client_exchange(loom_router_client_t* client,
                                          const iree_async_address_t* address,
                                          iree_string_view_t head,
                                          iree_string_view_t body,
                                          bool head_request);

// Looks up a response header using ASCII case-insensitive comparison.
bool loom_router_client_lookup_header(const loom_router_client_t* client,
                                      iree_string_view_t name,
                                      iree_string_view_t* out_value);

// Reads decoded body bytes. Zero |out_length| marks the end of the body.
iree_status_t loom_router_client_read(loom_router_client_t* client,
                                      char* buffer, iree_host_size_t capacity,
                                      iree_host_size_t* out_length);

// Closes the socket of the current exchange. Idempotent.
void loom_router_client_close(loom_router_client_t* client);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TOOLS_LOOM_ROUTER_CLIENT_H_
