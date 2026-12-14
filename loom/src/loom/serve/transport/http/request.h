// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Strict bounded HTTP/1.1 request framing.

#ifndef LOOM_SERVE_TRANSPORT_HTTP_REQUEST_H_
#define LOOM_SERVE_TRANSPORT_HTTP_REQUEST_H_

#include "iree/base/api.h"
#include "loom/serve/transport/http/multipart.h"

#ifdef __cplusplus
extern "C" {
#endif

// Hard storage and structure limits for one HTTP request.
typedef struct loom_serve_http_request_limits_t {
  // Maximum request-line/header bytes and cumulative chunk framing bytes.
  iree_host_size_t header_byte_capacity;
  // Maximum body bytes after transfer decoding.
  iree_host_size_t body_byte_capacity;
  // Maximum unique request headers.
  iree_host_size_t header_capacity;
  // Maximum cumulative MIME header bytes, independent of payload bytes.
  iree_host_size_t multipart_header_byte_capacity;
  // Maximum retained multipart records, including repeated field names.
  iree_host_size_t multipart_part_capacity;
} loom_serve_http_request_limits_t;

// HTTP response class for a client-authored request parsing failure.
// Infrastructure and API misuse failures are not client rejections.
typedef enum loom_serve_http_request_rejection_e {
  LOOM_SERVE_HTTP_REQUEST_REJECTION_NONE = 0,
  LOOM_SERVE_HTTP_REQUEST_REJECTION_BAD_REQUEST,
  LOOM_SERVE_HTTP_REQUEST_REJECTION_BODY_TOO_LARGE,
  LOOM_SERVE_HTTP_REQUEST_REJECTION_CONTENT_TOO_LARGE,
  LOOM_SERVE_HTTP_REQUEST_REJECTION_HEADERS_TOO_LARGE,
} loom_serve_http_request_rejection_t;

// One fully framed HTTP/1.1 request.
typedef struct loom_serve_http_request_t {
  // Case-sensitive HTTP method token.
  iree_string_view_t method;
  // Complete origin-form request target, including any query string.
  iree_string_view_t target;
  // Encoded path beginning with '/', up to the first literal '?' in target.
  iree_string_view_t path;
  // Case-preserving unique headers in wire order.
  iree_string_pair_list_t headers;
  // Trimmed Content-Type type/subtype before parameters, or empty if absent.
  iree_string_view_t media_type;
  // Body after Content-Length or chunked framing, empty without either.
  // Chunk extensions and trailers are discarded, never merged into headers.
  // Owned by the parser until explicitly taken, after which it is NULL.
  iree_byte_sequence_t* body;
  // Parsed ordered form fields borrowing this request; NULL for other media.
  const loom_serve_http_multipart_t* multipart;
} loom_serve_http_request_t;

// Shared HTTP field grammar used at both wire boundaries. Tokens are nonempty
// visible ASCII field/method atoms. Field values admit horizontal tabs and
// visible ASCII only; line breaks, other controls, and extended bytes fail.
bool loom_serve_http_token_valid(iree_string_view_t value);
bool loom_serve_http_field_value_valid(iree_string_view_t value);

// Stateful parser for exactly one HTTP/1.1 request.
typedef struct loom_serve_http_request_parser_t
    loom_serve_http_request_parser_t;

// Creates an empty parser with explicit request capacities.
iree_status_t loom_serve_http_request_parser_allocate(
    loom_serve_http_request_limits_t limits, iree_allocator_t host_allocator,
    loom_serve_http_request_parser_t** out_parser);

// Destroys a parser and invalidates its completed request views. NULL is valid.
void loom_serve_http_request_parser_free(
    loom_serve_http_request_parser_t* parser);

// Appends arbitrary request-stream bytes.
//
// |out_request| is NULL until the complete framed request is present. Once
// returned, it and all nested views are borrowed until parser destruction
// unless the caller takes the body.
// When supplied, |out_send_continue| is true only for the feed that accepts
// Expect: 100-continue headers while the peer still owes the entire body.
// Trailing bytes are rejected because this parser owns one request per
// connection, except that a body-free protocol-upgrade candidate retains its
// bounded suffix for transfer to the selected protocol receiver.
iree_status_t loom_serve_http_request_parser_feed(
    loom_serve_http_request_parser_t* parser, iree_const_byte_span_t chunk,
    const loom_serve_http_request_t** out_request, bool* out_send_continue);

// Prepares parser-owned storage for one direct transport receive.
//
// The prepared buffer remains stable until it is consumed, finalized at EOF,
// or the parser is destroyed. Preparation may allocate one segmented body
// block. Once prepared, loom_serve_http_request_parser_receive_buffer() is an
// infallible query suitable for a carrier receive-buffer provider.
iree_status_t loom_serve_http_request_parser_prepare_receive(
    loom_serve_http_request_parser_t* parser);

// Returns the parser-owned buffer prepared for the next transport receive.
// The buffer is nonempty after successful preparation and may be written by
// the transport. The parser retains ownership of the backing storage.
iree_byte_span_t loom_serve_http_request_parser_receive_buffer(
    loom_serve_http_request_parser_t* parser);

// Commits bytes written directly into the current terminal scratch cursor
// without parsing them as a second HTTP request. The retained prefix remains
// stable for a possible protocol transition. One byte of cursor capacity stays
// available so a provided-receive carrier can continue until the transition.
iree_status_t loom_serve_http_request_parser_retain_protocol_receive(
    loom_serve_http_request_parser_t* parser, iree_host_size_t length);

// Copies post-request bytes into the same bounded transition prefix. The input
// may overlap parser scratch when a body-free request and the first protocol
// packet share one provided receive. No storage is allocated.
iree_status_t loom_serve_http_request_parser_append_protocol_receive(
    loom_serve_http_request_parser_t* parser, iree_const_byte_span_t bytes);

// Takes the retained transition prefix and resets provided scratch for future
// protocol receives. The returned span remains parser-owned through carrier
// deactivation and is consumed synchronously while receive callbacks are
// joined.
iree_const_byte_span_t loom_serve_http_request_parser_take_protocol_receive(
    loom_serve_http_request_parser_t* parser);

// Consumes bytes written into the prefix of the prepared receive buffer.
//
// Body payloads already reside in the mutable segmented owner and are
// published in place. Chunked framing is removed by compacting decoded payload
// bytes within that same unpublished tail. This function prepares the next
// receive buffer before returning, including terminal scratch storage needed
// by an upgraded protocol.
iree_status_t loom_serve_http_request_parser_consume_receive(
    loom_serve_http_request_parser_t* parser, iree_host_size_t length,
    const loom_serve_http_request_t** out_request, bool* out_send_continue);

// Completes an EOF boundary or diagnoses a truncated request.
//
// A previously completed request is returned unchanged. Incomplete headers or
// body bytes fail with DATA_LOSS and terminally fail the parser.
iree_status_t loom_serve_http_request_parser_finalize(
    loom_serve_http_request_parser_t* parser,
    const loom_serve_http_request_t** out_request);

// Transfers the completed request's body reference and clears request.body.
// Header views and any independently retained multipart slices remain valid.
iree_byte_sequence_t* loom_serve_http_request_parser_take_body(
    loom_serve_http_request_parser_t* parser);

// Returns the response class for a terminal client-authored parse failure.
// Active and completed parsers, infrastructure failures, and API misuse return
// LOOM_SERVE_HTTP_REQUEST_REJECTION_NONE.
loom_serve_http_request_rejection_t loom_serve_http_request_parser_rejection(
    const loom_serve_http_request_parser_t* parser);

// Looks up one completed header name using ASCII case-insensitive comparison.
// Returns false when absent and leaves |out_value| empty.
bool loom_serve_http_request_lookup_header(
    const loom_serve_http_request_t* request, iree_string_view_t name,
    iree_string_view_t* out_value);

// Returns the normalized type/subtype view recorded during request completion.
iree_string_view_t loom_serve_http_request_media_type(
    const loom_serve_http_request_t* request);

// True when a completed request carries a nonempty Upgrade field and the
// corresponding Connection token. This identifies a possible protocol
// transition; the selected protocol still validates its complete handshake.
bool loom_serve_http_request_may_upgrade(
    const loom_serve_http_request_t* request);

// Returns the logical decoded body length. NULL returns zero.
uint64_t loom_serve_http_request_body_length(
    const loom_serve_http_request_t* request);

// Borrows a contiguous text view of a completed non-multipart request body.
// The HTTP parser materializes non-multipart bodies because current JSON and
// text decoders require contiguous input. Multipart payloads remain segmented
// and must be consumed through their byte sequences instead.
iree_string_view_t loom_serve_http_request_body_text(
    const loom_serve_http_request_t* request);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_TRANSPORT_HTTP_REQUEST_H_
