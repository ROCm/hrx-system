// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_TRANSPORT_HTTP_SERVER_H_
#define LOOM_SERVE_TRANSPORT_HTTP_SERVER_H_

#include "iree/async/semaphore.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/threading/notification.h"
#include "iree/net/carrier.h"
#include "loom/runtime/telemetry/stream.h"
#include "loom/runtime/wake.h"
#include "loom/serve/transport/http/origin.h"
#include "loom/serve/transport/http/request.h"

#ifdef __cplusplus
extern "C" {
#endif

// HTTP connection owner independent of socket listeners and process signals.
// Raw ordered carriers deliver bytes using the shared proactor pool while the
// application claims requests on serialized scheduler turns. Each connection
// carries one request and a close-delimited response or an explicitly upgraded
// protocol. This layer knows neither model rows nor chat/SSE semantics and
// creates no private workers.
typedef struct loom_serve_http_server_t loom_serve_http_server_t;
typedef struct loom_serve_http_connection_t loom_serve_http_connection_t;

// Owned protocol receiver installed after claiming an upgrade request. Carrier
// handlers and connection ownership remain with HTTP through I/O retirement.
typedef struct loom_serve_http_protocol_t {
  // Receives ordered borrowed bytes; an empty span denotes peer EOF. Callbacks
  // for this connection never overlap and may not wait for application work.
  iree_status_t (*receive)(void* user_data, iree_const_byte_span_t bytes);
  // Releases the receiver exactly once after application and I/O retirement.
  void (*release)(void* user_data);
  // Owned context outliving all receive callbacks and the application claim.
  void* user_data;
} loom_serve_http_protocol_t;

// Transport budgets are independent of active model rows and queued admission.
typedef struct loom_serve_http_server_options_t {
  // Maximum simultaneous connections, including queued and draining requests.
  iree_host_size_t connection_capacity;
  // Per-connection framing limits; completed bytes remain owned until release.
  loom_serve_http_request_limits_t request_limits;
  // Additional exact browser origins, validated during allocation and borrowed
  // until server retirement. Empty retains automatic same-origin admission.
  iree_string_view_list_t allowed_origins;
} loom_serve_http_server_options_t;

// Defaults to 64 connections, 16 KiB headers, 64 headers and 8 MiB
// bodies. Body storage grows on demand within these explicit bounds.
loom_serve_http_server_options_t loom_serve_http_server_options_default(void);

// Creates a connection owner without binding listeners or registering signals.
// Retains |proactor_pool| to keep shared I/O progress alive through connection
// retirement, including after their originating listeners have stopped.
iree_status_t loom_serve_http_server_allocate(
    iree_async_proactor_pool_t* proactor_pool,
    const loom_serve_http_server_options_t* options,
    iree_allocator_t host_allocator, loom_serve_http_server_t** out_server);

// Cancels/drains accepted I/O and releases shared progress ownership. All
// listeners have retired and the application has relinquished all request
// views. This outer application join never runs on a task or proactor callback.
// Individual peer failures remain in diagnostic history. NULL is accepted.
void loom_serve_http_server_free(loom_serve_http_server_t* server);

// Borrowed progress infrastructure and notification, live until destruction.
iree_async_proactor_pool_t* loom_serve_http_server_proactor_pool(
    loom_serve_http_server_t* server);
iree_notification_t* loom_serve_http_server_notification(
    loom_serve_http_server_t* server);

// Immutable transport credit across all listeners, including claimed requests.
iree_host_size_t loom_serve_http_server_connection_capacity(
    const loom_serve_http_server_t* server);

// Immutable framing limits applied independently to every accepted connection.
loom_serve_http_request_limits_t loom_serve_http_server_request_limits(
    const loom_serve_http_server_t* server);

// Borrowed diagnostic stream, valid until server destruction. Readers use
// independent cursors and never acquire the transport's mutex. This stream
// includes routing failures, connection rejection and retired peer failures.
const loom_runtime_telemetry_stream_t* loom_serve_http_server_diagnostics(
    const loom_serve_http_server_t* server);

// Copies a borrowed error into the bounded diagnostic history, without
// formatting, allocation or I/O. The transport mutex serializes network and
// application producers; slow readers never delay them. Status ownership is
// unchanged, including when callers also propagate the error normally. A
// publication wakes the installed application observer so live diagnostic
// readers progress independently of request/model activity.
void loom_serve_http_server_record_error(loom_serve_http_server_t* server,
                                         const iree_status_t status);

// Single application wakeup target. The callback only publishes a task wake;
// it never calls back into the transport or waits. Registration immediately
// wakes the observer so requests published before registration are consumed.
// Replacing with an empty callback joins all prior callback accesses. The
// observer's storage remains live until replacement or server destruction.
void loom_serve_http_server_set_observer(loom_serve_http_server_t* server,
                                         loom_runtime_wake_callback_t observer);

// Stops request admission and wakes the application to drain its services.
// Does not cancel active connections or stop shared I/O infrastructure.
void loom_serve_http_server_request_stop(loom_serve_http_server_t* server);

// True after request_stop, independent of individual listener lifetimes.
bool loom_serve_http_server_is_stopping(loom_serve_http_server_t* server);

// True while a finished response still owns transport work. The application
// joins this retirement before destroying the server, even after every model
// releases its requests. Claimed requests and idle incoming connections are
// excluded. Send completion and carrier retirement wake the installed observer.
bool loom_serve_http_server_has_pending_responses(
    loom_serve_http_server_t* server);

// Borrowed capacity timeline, live until server destruction. Its value advances
// when the owner reclaims a connection or closes admission. Callers can park an
// asynchronous wait using the value returned by try_accept without a lost wake.
iree_async_semaphore_t* loom_serve_http_server_capacity_semaphore(
    loom_serve_http_server_t* server);

// Tries to transfer a CREATED reliable ordered carrier to HTTP ownership. True
// consumes it, activating it or releasing it if admission is closed or setup
// fails. False leaves it caller-owned and sets out_wait_value to the next
// capacity generation. No request bytes are consumed while waiting. Per-peer
// failures are recorded without stopping other peers.
// Callers join all accept/wait callbacks before destroying the server;
// concurrent accepts are permitted. |origin_source| records trusted transport
// provenance, independently of any headers later received on the carrier.
bool loom_serve_http_server_try_accept(
    loom_serve_http_server_t* server, iree_net_carrier_t* carrier,
    loom_serve_http_origin_source_t origin_source, uint64_t* out_wait_value);

// Collects retired connections, advances half-closed deferred responses and
// claims one completed request, or returns null. The request and connection
// are borrowed until finish or abort. The application owns each claimed
// connection through serialized scheduler turns.
loom_serve_http_connection_t* loom_serve_http_server_take_request(
    loom_serve_http_server_t* server,
    const loom_serve_http_request_t** out_request);

// Browser admission policy combining immutable carrier provenance and server
// configuration. Borrowed origins remain live through the connection claim.
loom_serve_http_origin_policy_t loom_serve_http_connection_origin_policy(
    const loom_serve_http_connection_t* connection);

// Transfers |protocol| to this claimed connection, once, before sending the
// upgrade response. Joins any previous HTTP receive callback, replays bounded
// post-request bytes retained in parser scratch, and preserves that scratch for
// active native receives through deactivation. The request stays borrowed
// until finish/abort. Each successful protocol receive posts the ordinary
// application wake. False means retained input or EOF failed the protocol and
// terminal peer handling has begun; protocol ownership was still transferred.
bool loom_serve_http_connection_upgrade(
    loom_serve_http_connection_t* connection,
    loom_serve_http_protocol_t protocol);

// A failed peer cannot accept more output. Cancellation of model work belongs
// to the application and occurs at its safe stage boundary.
bool loom_serve_http_connection_failed(
    loom_serve_http_connection_t* connection);

// True when a send slot is available. Completions post the server notification;
// a slow client therefore pauses only the application row using that peer.
bool loom_serve_http_connection_can_send(
    loom_serve_http_connection_t* connection);

// True when one send slot and at least |byte_length| bytes are available.
// Upgraded protocols use this to project their framing into carrier credit
// without exposing the carrier outside the HTTP owner.
bool loom_serve_http_connection_can_send_bytes(
    loom_serve_http_connection_t* connection, iree_host_size_t byte_length);

// Declares a delayed HTTP/1.1 response before the first application send.
// On peer EOF the owner may send the invariant version prefix early. A lost
// reader can then produce a transport failure during otherwise quiet work.
// The application retains the choice of status and must use send_response
// for the entire reply, including admission errors.
void loom_serve_http_connection_defer_response(
    loom_serve_http_connection_t* connection);

// Sends the complete status line and response, or one packet of an event
// stream. The first packet includes the HTTP/1.1 status line even when the
// transport has already sent its version. |event_stream| permits a comment
// between packets after EOF and requires complete SSE events in each packet.
iree_status_t loom_serve_http_connection_send_response(
    loom_serve_http_connection_t* connection, iree_string_view_t bytes,
    bool event_stream);

// Copies bytes during admission; caller storage is not borrowed afterward.
// The single application producer checks can_send before calling. Failure
// accepts no bytes and must be handled by the application.
iree_status_t loom_serve_http_connection_send(
    loom_serve_http_connection_t* connection, iree_string_view_t bytes);

// Generates bytes directly into admitted transport storage. The writer runs
// synchronously, at most once, before this call returns; none of its context is
// borrowed afterward. Uses the same single producer and send credit as send.
// This preserves connection-owned completion while allowing framed protocols
// to avoid an intermediate header/payload copy.
iree_status_t loom_serve_http_connection_send_generated(
    loom_serve_http_connection_t* connection, iree_net_send_prefix_t prefix);

// Cancels peer I/O immediately while preserving the application claim and all
// request views. Idempotent; failed becomes true. The owner must still finish
// or abort after its input borrowers retire. Does not wait for network
// retirement.
void loom_serve_http_connection_cancel(
    loom_serve_http_connection_t* connection);

// Relinquishes the connection and all request views. Finish drains every
// accepted send before closing; abort cancels outstanding network work. Neither
// waits for the network. Both invalidate the application's borrowed pointers.
void loom_serve_http_connection_finish(
    loom_serve_http_connection_t* connection);
void loom_serve_http_connection_abort(loom_serve_http_connection_t* connection);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_TRANSPORT_HTTP_SERVER_H_
