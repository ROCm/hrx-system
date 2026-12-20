// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/transport/http/server.h"

#include <limits.h>
#include <stdio.h>
#include <string.h>

#include "iree/base/threading/mutex.h"
#include "loom/runtime/wake.h"
#include "loom/serve/transport/http/upgrade.h"
#include "loom/service/telemetry/record.h"

typedef enum loom_serve_http_connection_flag_bits_e {
  HTTP_CONNECTION_OCCUPIED = 1u << 0,
  HTTP_CONNECTION_REQUEST_READY = 1u << 1,
  HTTP_CONNECTION_CLAIMED = 1u << 2,
  HTTP_CONNECTION_FINISHED = 1u << 3,
  HTTP_CONNECTION_DEACTIVATING = 1u << 4,
  HTTP_CONNECTION_DRAINED = 1u << 5,
  HTTP_CONNECTION_INITIALIZING = 1u << 6,
  HTTP_CONNECTION_EOF_PENDING = 1u << 7,
  // The interim response owns capacity needed for the final response.
  HTTP_CONNECTION_CONTINUE_BLOCKED = 1u << 8,
} loom_serve_http_connection_flag_bits_t;
typedef uint32_t loom_serve_http_connection_flags_t;

typedef enum loom_serve_http_response_phase_e {
  HTTP_RESPONSE_NONE = 0,
  HTTP_RESPONSE_PENDING,
  HTTP_RESPONSE_VERSION_SENT,
  HTTP_RESPONSE_BODY_STREAM,
  HTTP_RESPONSE_CHUNKED_STREAM,
  HTTP_RESPONSE_EVENT_STREAM,
} loom_serve_http_response_phase_t;

static const char loom_serve_http_version_prefix[] = "HTTP/1.1 ";

struct loom_serve_http_claim_t {
  // Borrowed server outliving all callbacks and application claims.
  loom_serve_http_server_t* server;
  // Ownership and completion facts protected by the server mutex.
  loom_serve_http_connection_flags_t flags;
  // Immutable accepted-carrier provenance, live through the application claim.
  loom_serve_http_binding_t binding;
  // Carrier owns its socket and dedicated registered receive pool.
  iree_net_carrier_t* carrier;
  // Parser owns the complete request bytes through application release.
  loom_serve_http_request_parser_t* parser;
  // Carrier receives into storage prepared and owned by |parser|.
  bool provided_receive;
  // Joins the single protocol transition with ordered receive callbacks.
  iree_slim_mutex_t receive_mutex;
  // Optional owned receiver replacing HTTP parsing after request claim.
  loom_serve_http_protocol_t protocol;
  // Peer EOF observed under receive_mutex, including before an upgrade.
  bool receive_eof;
  // Completed request may transfer to a protocol; owned by receive_mutex.
  bool protocol_candidate;
  // Set once by ordered receive, published to completion under server->mutex.
  loom_serve_http_request_rejection_t rejection;
  // Reply framing owned by the serialized application producer.
  loom_serve_http_response_phase_t response_phase;
  // Ordered chunked trailer names borrowed through terminal stream ownership.
  iree_string_view_list_t response_trailer_names;
  // Borrowed complete request, protected and published by the server mutex.
  const loom_serve_http_request_t* request;
  // Accepted sends not yet returned by completion callbacks.
  uint32_t pending_sends;
  // Owned terminal peer failures, diagnosed during reclamation.
  iree_status_t failure;
};

// A connection slot is exposed to applications through one state-specific
// opaque pointer at a time. Stream pointers are converted back to the original
// claim object before access; no stream object is separately allocated.
typedef loom_serve_http_claim_t loom_serve_http_connection_t;

struct loom_serve_http_server_t {
  // Allocator owning this server and its connection resources.
  iree_allocator_t host_allocator;
  // Immutable connection and request budgets established before network I/O.
  loom_serve_http_server_options_t options;
  // Protects peer publication, ownership, send counts and shutdown facts.
  iree_slim_mutex_t mutex;
  // Advisory wakeup for the single application owner.
  iree_notification_t notification;
  // Monotonic connection-credit publication, serialized by mutex.
  iree_async_semaphore_t* capacity_semaphore;
  // Readers hold either mutex. Replacement joins both classes of publisher.
  loom_runtime_wake_callback_t observer;
  // Retained shared progress owner, outliving all accepted carrier callbacks.
  iree_async_proactor_pool_t* proactor_pool;
  // Admission closure, protected by the mutex; active claims remain owned.
  bool stopping;
  // Serializes log writers without acquiring the connection mutex.
  iree_slim_mutex_t diagnostics_mutex;
  // Bounded shared history, with independent nonblocking readers.
  loom_runtime_telemetry_stream_t* diagnostics;
  // Fixed connection identities; a slot is reused only after caller and I/O
  // retire.
  loom_serve_http_connection_t* connections;
};

static iree_status_t loom_serve_http_connection_send_generated(
    loom_serve_http_connection_t* connection, iree_net_send_prefix_t prefix);
static iree_status_t loom_serve_http_connection_submit(
    loom_serve_http_connection_t* connection, iree_net_send_prefix_t prefix,
    iree_async_span_list_t data, void (*release)(void*), void* release_self,
    bool* out_local_failure);
static iree_status_t loom_serve_http_connection_send(
    loom_serve_http_connection_t* connection, iree_string_view_t bytes);
static void loom_serve_http_connection_finish(
    loom_serve_http_connection_t* connection);
static void loom_serve_http_connection_abort(
    loom_serve_http_connection_t* connection);

// Hold the mutex protecting this publication through the final callback
// access. Observer replacement takes both locks.
static void loom_serve_http_notify_locked(loom_serve_http_server_t* server) {
  if (server->observer.wake) {
    server->observer.wake(server->observer.user_data);
  }
  iree_notification_post(&server->notification, IREE_ALL_WAITERS);
}

static void loom_serve_http_connection_deactivated(void* user_data) {
  loom_serve_http_connection_t* connection = user_data;
  loom_serve_http_server_t* server = connection->server;
  iree_slim_mutex_lock(&server->mutex);
  connection->flags |= HTTP_CONNECTION_DRAINED;
  loom_serve_http_notify_locked(server);
  iree_slim_mutex_unlock(&server->mutex);
}

// All deactivation intent converges here. The occupied slot retains the carrier
// across a synchronous deactivation callback; reclamation is application-owned.
static void loom_serve_http_connection_close(
    loom_serve_http_connection_t* connection) {
  loom_serve_http_server_t* server = connection->server;
  iree_slim_mutex_lock(&server->mutex);
  const bool begin =
      !iree_any_bit_set(connection->flags,
                        HTTP_CONNECTION_DEACTIVATING | HTTP_CONNECTION_DRAINED);
  connection->flags |= HTTP_CONNECTION_DEACTIVATING;
  iree_slim_mutex_unlock(&server->mutex);
  if (begin) {
    iree_net_carrier_deactivate(connection->carrier,
                                loom_serve_http_connection_deactivated,
                                connection);
  }
}

static void loom_serve_http_connection_error(void* user_data,
                                             iree_status_t status) {
  loom_serve_http_connection_t* connection = user_data;
  loom_serve_http_server_t* server = connection->server;
  iree_slim_mutex_lock(&server->mutex);
  connection->failure = iree_status_join(connection->failure, status);
  loom_serve_http_notify_locked(server);
  iree_slim_mutex_unlock(&server->mutex);
  loom_serve_http_connection_close(connection);
}

static iree_status_t loom_serve_http_connection_send_rejection(
    loom_serve_http_connection_t* connection,
    loom_serve_http_request_rejection_t rejection) {
  loom_serve_http_server_t* server = connection->server;
  int code = 400;
  const char* reason = "Bad Request";
  const char* body =
      "{\"error\":{\"message\":\"malformed HTTP request\","
      "\"code\":\"bad_request\",\"type\":\"http_request_error\"}}";
  char body_storage[256];
  switch (rejection) {
    case LOOM_SERVE_HTTP_REQUEST_REJECTION_BAD_REQUEST:
      break;
    case LOOM_SERVE_HTTP_REQUEST_REJECTION_BODY_TOO_LARGE: {
      code = 413;
      reason = "Content Too Large";
      const int body_storage_length =
          snprintf(body_storage, sizeof(body_storage),
                   "{\"error\":{\"message\":\"request body exceeds "
                   "--request_body_bytes=%zu\",\"code\":"
                   "\"request_body_too_large\",\"type\":"
                   "\"http_request_error\"}}",
                   (size_t)server->options.request_limits.body_byte_capacity);
      if (body_storage_length < 0 || (iree_host_size_t)body_storage_length >=
                                         IREE_ARRAYSIZE(body_storage)) {
        return iree_make_status(IREE_STATUS_INTERNAL,
                                "HTTP rejection body exceeds storage");
      }
      body = body_storage;
      break;
    }
    case LOOM_SERVE_HTTP_REQUEST_REJECTION_CONTENT_TOO_LARGE:
      code = 413;
      reason = "Content Too Large";
      body =
          "{\"error\":{\"message\":\"request content exceeds configured "
          "transport limits\",\"code\":\"request_content_too_large\","
          "\"type\":\"http_request_error\"}}";
      break;
    case LOOM_SERVE_HTTP_REQUEST_REJECTION_HEADERS_TOO_LARGE:
      code = 431;
      reason = "Request Header Fields Too Large";
      body =
          "{\"error\":{\"message\":\"request headers exceed configured "
          "transport limits\",\"code\":\"request_headers_too_large\","
          "\"type\":\"http_request_error\"}}";
      break;
    case LOOM_SERVE_HTTP_REQUEST_REJECTION_NONE:
      IREE_CHECK_UNREACHABLE("request rejection requires a response class");
      break;
  }

  const iree_host_size_t body_length = strlen(body);
  char response[512];
  const int response_length = snprintf(
      response, sizeof(response),
      "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: "
      "%zu\r\nConnection: close\r\n\r\n%s",
      code, reason, (size_t)body_length, body);
  if (response_length < 0 ||
      (iree_host_size_t)response_length >= IREE_ARRAYSIZE(response)) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "HTTP rejection response exceeds storage");
  }
  iree_status_t send_status = loom_serve_http_connection_send(
      connection,
      iree_make_string_view(response, (iree_host_size_t)response_length));
  if (iree_status_is_ok(send_status)) {
    loom_serve_http_connection_finish(connection);
  }
  return send_status;
}

static iree_status_t loom_serve_http_connection_receive(
    void* user_data, iree_async_span_t data, iree_async_buffer_lease_t* lease) {
  loom_serve_http_connection_t* connection = user_data;
  const loom_serve_http_request_t* request = NULL;
  bool send_continue = false;
  loom_serve_http_request_rejection_t rejection =
      LOOM_SERVE_HTTP_REQUEST_REJECTION_NONE;
  iree_slim_mutex_lock(&connection->receive_mutex);
  connection->receive_eof |= data.length == 0;
  const bool upgraded = connection->protocol.receive != NULL;
  const bool awaiting_upgrade = !upgraded && connection->protocol_candidate;
  iree_status_t status;
  if (connection->rejection != LOOM_SERVE_HTTP_REQUEST_REJECTION_NONE) {
    status = iree_ok_status();
  } else if (upgraded) {
    status = connection->protocol.receive(connection->protocol.self,
                                          iree_async_span_const_data(data));
  } else if (awaiting_upgrade) {
    status = !data.length ? iree_ok_status()
             : connection->provided_receive
                 ? loom_serve_http_request_parser_retain_protocol_receive(
                       connection->parser, data.length)
                 : loom_serve_http_request_parser_append_protocol_receive(
                       connection->parser, iree_async_span_const_data(data));
  } else if (data.length) {
    status =
        connection->provided_receive
            ? loom_serve_http_request_parser_consume_receive(
                  connection->parser, data.length, &request, &send_continue)
            : loom_serve_http_request_parser_feed(
                  connection->parser, iree_async_span_const_data(data),
                  &request, &send_continue);
  } else {
    status =
        loom_serve_http_request_parser_finalize(connection->parser, &request);
  }
  if (request) {
    // Subsequent ordered receives need only the protocol-transition fact. The
    // request pointer itself remains owned and published by the server mutex.
    connection->protocol_candidate =
        loom_serve_http_request_may_upgrade(request);
  }
  if (!iree_status_is_ok(status) && !upgraded) {
    rejection = loom_serve_http_request_parser_rejection(connection->parser);
  }
  iree_slim_mutex_unlock(&connection->receive_mutex);
  if (!iree_status_is_ok(status)) {
    if (rejection == LOOM_SERVE_HTTP_REQUEST_REJECTION_NONE) {
      return status;
    }
    // The parser owns this final reply. Either the receive or the interim
    // completion submits it, whichever publishes its result last.
    loom_serve_http_server_t* server = connection->server;
    iree_slim_mutex_lock(&server->mutex);
    connection->rejection = rejection;
    const bool deferred =
        iree_any_bit_set(connection->flags, HTTP_CONNECTION_CONTINUE_BLOCKED);
    iree_slim_mutex_unlock(&server->mutex);
    loom_serve_http_server_record_error(server, IREE_SV("HTTP parsing failed"),
                                        iree_status_code(status));
    iree_status_free(status);
    return deferred ? iree_ok_status()
                    : loom_serve_http_connection_send_rejection(connection,
                                                                rejection);
  }
  if (send_continue) {
    // This is the first send and ordered receive is still the only producer.
    // A consuming reply needs a spare slot and its length is not yet known.
    // Publish the dependency before submission can run the completion.
    const iree_net_carrier_send_budget_t budget =
        iree_net_carrier_query_send_budget(connection->carrier);
    if (budget.slots < 2 || budget.bytes != IREE_HOST_SIZE_MAX) {
      iree_slim_mutex_lock(&connection->server->mutex);
      connection->flags |= HTTP_CONNECTION_CONTINUE_BLOCKED;
      iree_slim_mutex_unlock(&connection->server->mutex);
    }
    return loom_serve_http_connection_send(
        connection, IREE_SV("HTTP/1.1 100 Continue\r\n\r\n"));
  }
  if (request || upgraded || awaiting_upgrade) {
    iree_slim_mutex_lock(&connection->server->mutex);
    if (request) {
      // Finalization returns an already completed request unchanged. Publish
      // its pointer only once so a later EOF callback cannot race claim reads.
      if (!iree_any_bit_set(connection->flags, HTTP_CONNECTION_REQUEST_READY)) {
        connection->request = request;
        connection->flags |= HTTP_CONNECTION_REQUEST_READY;
      }
      if (!data.length) {
        connection->flags |= HTTP_CONNECTION_EOF_PENDING;
      }
    } else if (awaiting_upgrade && !data.length) {
      connection->flags |= HTTP_CONNECTION_EOF_PENDING;
    }
    loom_serve_http_notify_locked(connection->server);
    iree_slim_mutex_unlock(&connection->server->mutex);
  }
  // EOF is a half-close: a complete request may still receive its response.
  return iree_ok_status();
}

static iree_async_span_t loom_serve_http_connection_receive_buffer(
    void* user_data) {
  loom_serve_http_connection_t* connection = user_data;
  iree_slim_mutex_lock(&connection->receive_mutex);
  const iree_byte_span_t buffer =
      loom_serve_http_request_parser_receive_buffer(connection->parser);
  iree_slim_mutex_unlock(&connection->receive_mutex);
  return iree_async_span_from_ptr(buffer.data, buffer.data_length);
}

static void loom_serve_http_connection_send_completed(
    void* user_data, iree_status_t status, iree_host_size_t bytes_transferred) {
  loom_serve_http_connection_t* connection = user_data;
  loom_serve_http_server_t* server = connection->server;
  iree_slim_mutex_lock(&server->mutex);
  --connection->pending_sends;
  connection->failure = iree_status_join(connection->failure, status);
  loom_serve_http_request_rejection_t rejection =
      LOOM_SERVE_HTTP_REQUEST_REJECTION_NONE;
  if (iree_any_bit_set(connection->flags, HTTP_CONNECTION_CONTINUE_BLOCKED)) {
    connection->flags &= ~HTTP_CONNECTION_CONTINUE_BLOCKED;
    rejection = connection->rejection;
  }
  const bool close =
      !iree_status_is_ok(connection->failure) ||
      (iree_any_bit_set(connection->flags, HTTP_CONNECTION_FINISHED) &&
       !connection->pending_sends);
  loom_serve_http_notify_locked(server);
  iree_slim_mutex_unlock(&server->mutex);
  if (close) {
    loom_serve_http_connection_close(connection);
  } else if (rejection != LOOM_SERVE_HTTP_REQUEST_REJECTION_NONE) {
    iree_status_t send_status =
        loom_serve_http_connection_send_rejection(connection, rejection);
    if (!iree_status_is_ok(send_status)) {
      loom_serve_http_connection_error(connection, send_status);
    }
  }
}

typedef struct loom_serve_http_send_receipt_t {
  // Connection whose pending operation retires with this receipt.
  loom_serve_http_connection_t* connection;
  // Application release paired with accepted borrowed data.
  void (*release)(void* self);
  // Owned application release context.
  void* release_self;
} loom_serve_http_send_receipt_t;

static void loom_serve_http_send_receipt_completed(
    void* user_data, iree_status_t status, iree_host_size_t bytes_transferred) {
  loom_serve_http_send_receipt_t* receipt = user_data;
  loom_serve_http_connection_t* connection = receipt->connection;
  loom_serve_http_server_t* server = connection->server;
  receipt->release(receipt->release_self);
  iree_allocator_free(server->host_allocator, receipt);
  loom_serve_http_connection_send_completed(connection, status,
                                            bytes_transferred);
}

bool loom_serve_http_server_try_accept(loom_serve_http_server_t* server,
                                       iree_net_carrier_t* carrier,
                                       loom_serve_http_binding_t binding,
                                       uint64_t* out_wait_value) {
  *out_wait_value = 0;
  loom_serve_http_connection_t* connection = NULL;
  iree_slim_mutex_lock(&server->mutex);
  if (!server->stopping) {
    for (iree_host_size_t i = 0; i < server->options.connection_capacity; ++i) {
      if (!server->connections[i].flags) {
        connection = &server->connections[i];
        connection->flags =
            HTTP_CONNECTION_OCCUPIED | HTTP_CONNECTION_INITIALIZING;
        connection->binding = binding;
        connection->carrier = carrier;
        break;
      }
    }
    if (!connection) {
      *out_wait_value =
          iree_async_semaphore_query(server->capacity_semaphore) + 1;
      iree_slim_mutex_unlock(&server->mutex);
      return false;
    }
  }
  iree_slim_mutex_unlock(&server->mutex);
  if (!connection) {
    iree_net_carrier_release(carrier);
    return true;
  }

  iree_slim_mutex_initialize(&connection->receive_mutex);
  iree_status_t status = loom_serve_http_request_parser_allocate(
      server->options.request_limits, server->host_allocator,
      &connection->parser);
  const bool can_provide_receive =
      iree_any_bit_set(iree_net_carrier_capabilities(carrier),
                       IREE_NET_CARRIER_CAPABILITY_PROVIDED_RX);
  if (iree_status_is_ok(status) && can_provide_receive) {
    status = loom_serve_http_request_parser_prepare_receive(connection->parser);
  }
  if (iree_status_is_ok(status) && can_provide_receive) {
    status = iree_net_carrier_set_receive_buffer_provider(
        carrier, (iree_net_carrier_receive_buffer_provider_t){
                     loom_serve_http_connection_receive_buffer, connection});
    connection->provided_receive = iree_status_is_ok(status);
  }
  if (iree_status_is_ok(status)) {
    status = iree_net_carrier_set_handlers(
        carrier, (iree_net_carrier_handlers_t){
                     loom_serve_http_connection_receive,
                     loom_serve_http_connection_error, connection});
  }
  if (iree_status_is_ok(status)) {
    status = iree_net_carrier_activate(carrier);
  }
  iree_slim_mutex_lock(&server->mutex);
  if (!iree_status_is_ok(status)) {
    // Failed activation accepts no I/O. The owner reclaims the occupied slot.
    connection->failure = iree_status_join(connection->failure, status);
    connection->flags |= HTTP_CONNECTION_DRAINED;
  }
  connection->flags &= ~HTTP_CONNECTION_INITIALIZING;
  loom_serve_http_notify_locked(server);
  iree_slim_mutex_unlock(&server->mutex);
  return true;
}

static bool loom_serve_http_server_drained(void* user_data) {
  loom_serve_http_server_t* server = user_data;
  iree_slim_mutex_lock(&server->mutex);
  bool drained = true;
  for (iree_host_size_t i = 0; i < server->options.connection_capacity; ++i) {
    const loom_serve_http_connection_flags_t flags =
        server->connections[i].flags;
    drained &= !flags || iree_any_bit_set(flags, HTTP_CONNECTION_DRAINED);
  }
  iree_slim_mutex_unlock(&server->mutex);
  return drained;
}

void loom_serve_http_server_publish_diagnostic(
    loom_serve_http_server_t* server,
    const loom_runtime_telemetry_record_t* record) {
  iree_slim_mutex_lock(&server->diagnostics_mutex);
  loom_runtime_telemetry_stream_append(server->diagnostics, record);
  loom_serve_http_notify_locked(server);
  iree_slim_mutex_unlock(&server->diagnostics_mutex);
}

void loom_serve_http_server_record_error(loom_serve_http_server_t* server,
                                         iree_string_view_t operation,
                                         iree_status_code_t code) {
  loom_runtime_telemetry_record_t record = {
      .time_ns = iree_time_now(), .event = &LOOM_SERVICE_TELEMETRY_ERROR};
  loom_service_telemetry_diagnostic_t diagnostic;
  loom_service_telemetry_diagnostic_capture(operation, code, &diagnostic);
  memcpy(record.data.words, &diagnostic, sizeof(diagnostic));
  loom_serve_http_server_publish_diagnostic(server, &record);
}

// Called only after the slot has returned both application and I/O ownership.
static void loom_serve_http_connection_reclaim(
    loom_serve_http_connection_t* connection) {
  loom_serve_http_server_t* server = connection->server;
  iree_net_carrier_release(connection->carrier);
  if (connection->protocol.release) {
    connection->protocol.release(connection->protocol.self);
  }
  iree_slim_mutex_deinitialize(&connection->receive_mutex);
  loom_serve_http_request_parser_free(connection->parser);
  if (!iree_status_is_ok(connection->failure)) {
    loom_serve_http_server_record_error(server,
                                        IREE_SV("HTTP connection failed"),
                                        iree_status_code(connection->failure));
    iree_status_free(connection->failure);
  }
  iree_slim_mutex_lock(&server->mutex);
  memset(connection, 0, sizeof(*connection));
  connection->server = server;
  IREE_CHECK_OK(iree_async_semaphore_signal(
      server->capacity_semaphore,
      iree_async_semaphore_query(server->capacity_semaphore) + 1, NULL));
  iree_slim_mutex_unlock(&server->mutex);
}

void loom_serve_http_server_free(loom_serve_http_server_t* server) {
  if (!server) {
    return;
  }
  loom_serve_http_server_request_stop(server);
  for (iree_host_size_t i = 0; i < server->options.connection_capacity; ++i) {
    loom_serve_http_connection_t* connection = &server->connections[i];
    if (connection->carrier) {
      loom_serve_http_connection_close(connection);
    }
  }
  iree_notification_await(&server->notification, loom_serve_http_server_drained,
                          server, iree_infinite_timeout());
  for (iree_host_size_t i = 0; i < server->options.connection_capacity; ++i) {
    if (server->connections[i].flags) {
      loom_serve_http_connection_reclaim(&server->connections[i]);
    }
  }
  iree_async_semaphore_release(server->capacity_semaphore);
  iree_async_proactor_pool_release(server->proactor_pool);
  loom_runtime_telemetry_stream_free(server->diagnostics);
  iree_notification_deinitialize(&server->notification);
  iree_slim_mutex_deinitialize(&server->diagnostics_mutex);
  iree_slim_mutex_deinitialize(&server->mutex);
  iree_allocator_free(server->host_allocator, server->connections);
  iree_allocator_free(server->host_allocator, server);
}

loom_serve_http_server_options_t loom_serve_http_server_options_default(void) {
  return (loom_serve_http_server_options_t){
      .connection_capacity = 64,
      .request_limits =
          {
              .header_byte_capacity = 16384,
              .body_byte_capacity = 8 * 1024 * 1024,
              .header_capacity = 64,
              .multipart_header_byte_capacity = 64 * 1024,
              .multipart_part_capacity = 1024,
          },
  };
}

iree_status_t loom_serve_http_server_allocate(
    iree_async_proactor_pool_t* proactor_pool,
    const loom_serve_http_server_options_t* options,
    iree_allocator_t host_allocator, loom_serve_http_server_t** out_server) {
  *out_server = NULL;
  if (!options->connection_capacity || options->connection_capacity > INT_MAX) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "connection_capacity must be in [1, INT_MAX]");
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_http_origin_validate_allowed(options->allowed_origins));
  loom_serve_http_server_t* server = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*server), (void**)&server));
  server->host_allocator = host_allocator;
  server->proactor_pool = proactor_pool;
  iree_async_proactor_pool_retain(proactor_pool);
  iree_slim_mutex_initialize(&server->mutex);
  iree_slim_mutex_initialize(&server->diagnostics_mutex);
  iree_notification_initialize(&server->notification);
  iree_status_t status = loom_runtime_telemetry_stream_allocate(
      128, host_allocator, &server->diagnostics);
  if (iree_status_is_ok(status)) {
    iree_async_proactor_t* proactor = NULL;
    status = iree_async_proactor_pool_get(proactor_pool, 0, &proactor);
    if (iree_status_is_ok(status)) {
      status = iree_async_semaphore_create(proactor, 0, 0, host_allocator,
                                           &server->capacity_semaphore);
    }
  }
  if (iree_status_is_ok(status)) {
    const loom_runtime_telemetry_record_t begin = {
        .time_ns = iree_time_now(),
        .event = &LOOM_SERVICE_TELEMETRY_STREAM_BEGIN};
    loom_runtime_telemetry_stream_append(server->diagnostics, &begin);
    status = iree_allocator_malloc_array(
        host_allocator, options->connection_capacity,
        sizeof(*server->connections), (void**)&server->connections);
  }
  if (iree_status_is_ok(status)) {
    server->options = *options;
    for (iree_host_size_t i = 0; i < options->connection_capacity; ++i) {
      server->connections[i].server = server;
    }
  }
  if (iree_status_is_ok(status)) {
    *out_server = server;
  } else {
    loom_serve_http_server_free(server);
  }
  return status;
}

iree_async_proactor_pool_t* loom_serve_http_server_proactor_pool(
    loom_serve_http_server_t* server) {
  return server->proactor_pool;
}

iree_notification_t* loom_serve_http_server_notification(
    loom_serve_http_server_t* server) {
  return &server->notification;
}

iree_host_size_t loom_serve_http_server_connection_capacity(
    const loom_serve_http_server_t* server) {
  return server->options.connection_capacity;
}

loom_serve_http_request_limits_t loom_serve_http_server_request_limits(
    const loom_serve_http_server_t* server) {
  return server->options.request_limits;
}

const loom_runtime_telemetry_stream_t* loom_serve_http_server_diagnostics(
    const loom_serve_http_server_t* server) {
  return server->diagnostics;
}

void loom_serve_http_server_set_observer(
    loom_serve_http_server_t* server, loom_runtime_wake_callback_t observer) {
  iree_slim_mutex_lock(&server->mutex);
  iree_slim_mutex_lock(&server->diagnostics_mutex);
  server->observer = observer;
  iree_slim_mutex_unlock(&server->diagnostics_mutex);
  if (observer.wake) {
    observer.wake(observer.user_data);
  }
  iree_slim_mutex_unlock(&server->mutex);
}

void loom_serve_http_server_request_stop(loom_serve_http_server_t* server) {
  iree_slim_mutex_lock(&server->mutex);
  if (!server->stopping && server->capacity_semaphore) {
    IREE_CHECK_OK(iree_async_semaphore_signal(
        server->capacity_semaphore,
        iree_async_semaphore_query(server->capacity_semaphore) + 1, NULL));
  }
  server->stopping = true;
  loom_serve_http_notify_locked(server);
  iree_slim_mutex_unlock(&server->mutex);
}

bool loom_serve_http_server_is_stopping(loom_serve_http_server_t* server) {
  iree_slim_mutex_lock(&server->mutex);
  const bool stopping = server->stopping;
  iree_slim_mutex_unlock(&server->mutex);
  return stopping;
}

bool loom_serve_http_server_has_pending_responses(
    loom_serve_http_server_t* server) {
  iree_slim_mutex_lock(&server->mutex);
  bool pending = false;
  for (iree_host_size_t i = 0;
       i < server->options.connection_capacity && !pending; ++i) {
    const loom_serve_http_connection_t* connection = &server->connections[i];
    // A parser rejection is final even while it awaits interim send credit.
    pending =
        (iree_any_bit_set(connection->flags, HTTP_CONNECTION_FINISHED) ||
         connection->rejection != LOOM_SERVE_HTTP_REQUEST_REJECTION_NONE) &&
        !iree_any_bit_set(connection->flags, HTTP_CONNECTION_DRAINED);
  }
  iree_slim_mutex_unlock(&server->mutex);
  return pending;
}

iree_async_semaphore_t* loom_serve_http_server_capacity_semaphore(
    loom_serve_http_server_t* server) {
  return server->capacity_semaphore;
}

// FIN cannot distinguish a client waiting for its response from one that
// closed the socket. Sending ordinary response bytes can elicit a reset from
// the latter. The single application producer orders this write with headers
// and events and leaves one slot free for an immediate admission rejection.
// False preserves the EOF publication for a later owner turn with send credit.
static bool loom_serve_http_connection_write_after_eof(
    loom_serve_http_connection_t* connection) {
  const bool pending = connection->response_phase == HTTP_RESPONSE_PENDING;
  const bool event_stream =
      connection->response_phase == HTTP_RESPONSE_EVENT_STREAM;
  if (!pending && !event_stream) {
    return true;
  }
  const iree_string_view_t bytes = pending
                                       ? IREE_SV(loom_serve_http_version_prefix)
                                       : IREE_SV(": keep-alive\n\n");
  const iree_net_carrier_send_budget_t budget =
      iree_net_carrier_query_send_budget(connection->carrier);
  if (budget.slots < 2 || budget.bytes < bytes.size) {
    return false;
  }
  iree_status_t status = loom_serve_http_connection_send(connection, bytes);
  if (!iree_status_is_ok(status)) {
    loom_serve_http_connection_error(connection, status);
  } else if (pending) {
    connection->response_phase = HTTP_RESPONSE_VERSION_SENT;
  }
  return true;
}

loom_serve_http_claim_t* loom_serve_http_server_take_request(
    loom_serve_http_server_t* server) {
  loom_serve_http_connection_t* selected = NULL;
  for (iree_host_size_t i = 0; i < server->options.connection_capacity; ++i) {
    loom_serve_http_connection_t* connection = &server->connections[i];
    iree_slim_mutex_lock(&server->mutex);
    const loom_serve_http_connection_flags_t flags = connection->flags;
    const bool reclaim =
        iree_any_bit_set(flags, HTTP_CONNECTION_DRAINED) &&
        !iree_any_bit_set(
            flags, HTTP_CONNECTION_CLAIMED | HTTP_CONNECTION_INITIALIZING);
    const bool write_after_eof =
        iree_all_bits_set(
            flags, HTTP_CONNECTION_CLAIMED | HTTP_CONNECTION_EOF_PENDING) &&
        connection->response_phase != HTTP_RESPONSE_NONE &&
        !connection->pending_sends && iree_status_is_ok(connection->failure);
    if (!selected && iree_any_bit_set(flags, HTTP_CONNECTION_REQUEST_READY) &&
        !iree_any_bit_set(
            flags, HTTP_CONNECTION_CLAIMED | HTTP_CONNECTION_FINISHED |
                       HTTP_CONNECTION_DEACTIVATING | HTTP_CONNECTION_DRAINED |
                       HTTP_CONNECTION_INITIALIZING |
                       HTTP_CONNECTION_CONTINUE_BLOCKED) &&
        iree_status_is_ok(connection->failure)) {
      connection->flags |= HTTP_CONNECTION_CLAIMED;
      connection->response_phase = HTTP_RESPONSE_PENDING;
      selected = connection;
    }
    iree_slim_mutex_unlock(&server->mutex);
    if (reclaim) {
      loom_serve_http_connection_reclaim(connection);
    } else if (write_after_eof) {
      const bool consumed =
          loom_serve_http_connection_write_after_eof(connection);
      if (consumed) {
        iree_slim_mutex_lock(&server->mutex);
        connection->flags &= ~HTTP_CONNECTION_EOF_PENDING;
        iree_slim_mutex_unlock(&server->mutex);
      }
    }
  }
  return (loom_serve_http_claim_t*)selected;
}

bool loom_serve_http_upgrade_install(loom_serve_http_claim_t* claim,
                                     loom_serve_http_protocol_t protocol) {
  loom_serve_http_connection_t* connection = claim;
  iree_slim_mutex_lock(&connection->receive_mutex);
  connection->protocol = protocol;
  const iree_const_byte_span_t retained =
      loom_serve_http_request_parser_take_protocol_receive(connection->parser);
  const bool receive_eof = connection->receive_eof;
  iree_status_t status = retained.data_length
                             ? protocol.receive(protocol.self, retained)
                             : iree_ok_status();
  if (iree_status_is_ok(status) && receive_eof) {
    status = protocol.receive(protocol.self, iree_const_byte_span_empty());
  }
  iree_slim_mutex_unlock(&connection->receive_mutex);
  if (!iree_status_is_ok(status)) {
    loom_serve_http_connection_error(connection, status);
    return false;
  }
  if (retained.data_length || receive_eof) {
    iree_slim_mutex_lock(&connection->server->mutex);
    loom_serve_http_notify_locked(connection->server);
    iree_slim_mutex_unlock(&connection->server->mutex);
  }
  return true;
}

static bool loom_serve_http_connection_is_open(
    const loom_serve_http_connection_t* connection) {
  iree_slim_mutex_lock(&connection->server->mutex);
  // The carrier publishes its terminal status before invoking the HTTP error
  // callback. Observe both facts so application delivery cannot misclassify
  // that callback window as ordinary send backpressure.
  const bool open = iree_status_is_ok(connection->failure) &&
                    !iree_net_carrier_has_terminal_error(connection->carrier);
  iree_slim_mutex_unlock(&connection->server->mutex);
  return open;
}

const loom_serve_http_request_t* loom_serve_http_claim_request(
    const loom_serve_http_claim_t* claim) {
  return claim->request;
}

iree_byte_sequence_t* loom_serve_http_claim_take_body(
    loom_serve_http_claim_t* claim) {
  return loom_serve_http_request_parser_take_body(claim->parser);
}

loom_serve_http_origin_policy_t loom_serve_http_claim_origin_policy(
    const loom_serve_http_claim_t* claim) {
  return (loom_serve_http_origin_policy_t){
      .source = claim->binding.origin_source,
      .allowed_origins = claim->server->options.allowed_origins};
}

loom_serve_http_access_t loom_serve_http_claim_access(
    const loom_serve_http_claim_t* claim) {
  return claim->binding.access;
}

bool loom_serve_http_claim_is_open(const loom_serve_http_claim_t* claim) {
  return loom_serve_http_connection_is_open(claim);
}

bool loom_serve_http_upgrade_is_open(const loom_serve_http_claim_t* claim) {
  return loom_serve_http_connection_is_open(claim);
}

iree_string_view_t loom_serve_http_status_line(
    loom_serve_http_status_t status) {
  switch (status) {
    case LOOM_SERVE_HTTP_STATUS_OK:
      return IREE_SV("200 OK");
    case LOOM_SERVE_HTTP_STATUS_CREATED:
      return IREE_SV("201 Created");
    case LOOM_SERVE_HTTP_STATUS_ACCEPTED:
      return IREE_SV("202 Accepted");
    case LOOM_SERVE_HTTP_STATUS_FOUND:
      return IREE_SV("302 Found");
    case LOOM_SERVE_HTTP_STATUS_NOT_MODIFIED:
      return IREE_SV("304 Not Modified");
    case LOOM_SERVE_HTTP_STATUS_BAD_REQUEST:
      return IREE_SV("400 Bad Request");
    case LOOM_SERVE_HTTP_STATUS_FORBIDDEN:
      return IREE_SV("403 Forbidden");
    case LOOM_SERVE_HTTP_STATUS_NOT_FOUND:
      return IREE_SV("404 Not Found");
    case LOOM_SERVE_HTTP_STATUS_METHOD_NOT_ALLOWED:
      return IREE_SV("405 Method Not Allowed");
    case LOOM_SERVE_HTTP_STATUS_NOT_ACCEPTABLE:
      return IREE_SV("406 Not Acceptable");
    case LOOM_SERVE_HTTP_STATUS_CONFLICT:
      return IREE_SV("409 Conflict");
    case LOOM_SERVE_HTTP_STATUS_GONE:
      return IREE_SV("410 Gone");
    case LOOM_SERVE_HTTP_STATUS_PRECONDITION_FAILED:
      return IREE_SV("412 Precondition Failed");
    case LOOM_SERVE_HTTP_STATUS_CONTENT_TOO_LARGE:
      return IREE_SV("413 Content Too Large");
    case LOOM_SERVE_HTTP_STATUS_UNSUPPORTED_MEDIA_TYPE:
      return IREE_SV("415 Unsupported Media Type");
    case LOOM_SERVE_HTTP_STATUS_UNPROCESSABLE_ENTITY:
      return IREE_SV("422 Unprocessable Entity");
    case LOOM_SERVE_HTTP_STATUS_TOO_MANY_REQUESTS:
      return IREE_SV("429 Too Many Requests");
    case LOOM_SERVE_HTTP_STATUS_INTERNAL_SERVER_ERROR:
      return IREE_SV("500 Internal Server Error");
    case LOOM_SERVE_HTTP_STATUS_NOT_IMPLEMENTED:
      return IREE_SV("501 Not Implemented");
    case LOOM_SERVE_HTTP_STATUS_BAD_GATEWAY:
      return IREE_SV("502 Bad Gateway");
    case LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE:
      return IREE_SV("503 Service Unavailable");
  }
  return iree_string_view_empty();
}

static bool loom_serve_http_header_is_reserved(iree_string_view_t name) {
  return iree_string_view_equal_case(name, IREE_SV("Connection")) ||
         iree_string_view_equal_case(name, IREE_SV("Content-Length")) ||
         iree_string_view_equal_case(name, IREE_SV("Content-Type")) ||
         iree_string_view_equal_case(name, IREE_SV("Trailer")) ||
         iree_string_view_equal_case(name, IREE_SV("Transfer-Encoding")) ||
         iree_string_view_equal_case(name, IREE_SV("Upgrade"));
}

static iree_status_t loom_serve_http_field_name_validate(
    iree_string_view_t name) {
  if (!loom_serve_http_token_valid(name)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP response field name is invalid");
  }
  if (loom_serve_http_header_is_reserved(name)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP response field overrides framing");
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_http_response_head_validate(
    const loom_serve_http_response_head_t* head, bool streaming) {
  if (!head || iree_string_view_is_empty(
                   loom_serve_http_status_line(head ? head->status : 0))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP response status is unsupported");
  }
  if (streaming && head->status == LOOM_SERVE_HTTP_STATUS_NOT_MODIFIED) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP 304 cannot start a body stream");
  }
  if (!loom_serve_http_field_value_valid(head->content_type)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP Content-Type contains invalid bytes");
  }
  if (head->fields.count && !head->fields.pairs) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP response fields have null storage");
  }
  for (iree_host_size_t i = 0; i < head->fields.count; ++i) {
    const iree_string_view_t name = head->fields.pairs[i].key;
    const iree_string_view_t value = head->fields.pairs[i].value;
    IREE_RETURN_IF_ERROR(loom_serve_http_field_name_validate(name));
    if (!loom_serve_http_field_value_valid(value)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "HTTP response field value is invalid");
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_http_trailer_names_validate(
    iree_string_view_list_t names) {
  if (names.count && !names.values) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP trailer names have null storage");
  }
  for (iree_host_size_t i = 0; i < names.count; ++i) {
    IREE_RETURN_IF_ERROR(loom_serve_http_field_name_validate(names.values[i]));
    for (iree_host_size_t j = 0; j < i; ++j) {
      if (iree_string_view_equal_case(names.values[i], names.values[j])) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "HTTP trailer field is duplicated");
      }
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_http_packet_validate(
    const loom_serve_http_packet_t* packet, iree_host_size_t* out_length) {
  *out_length = 0;
  if (!packet) {
    return iree_ok_status();
  }
  if ((packet->generated_length == 0) != (packet->write == NULL) ||
      (!packet->generated_length && packet->write_self)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP packet generated length and writer disagree");
  }
  if (packet->borrowed_data.count && !packet->borrowed_data.values) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP packet span list has null storage");
  }
  if (packet->release && !packet->borrowed_data.count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP packet release has no borrowed data");
  }
  if (!packet->release && packet->release_self) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP packet release context has no callback");
  }
  iree_host_size_t length = packet->generated_length;
  for (iree_host_size_t i = 0; i < packet->borrowed_data.count; ++i) {
    const iree_async_span_t span = packet->borrowed_data.values[i];
    if (span.length && !span.region && !span.offset) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "HTTP packet has a null borrowed span");
    }
    if (!iree_host_size_checked_add(length, span.length, &length)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "HTTP packet length overflows host storage");
    }
  }
  *out_length = length;
  return iree_ok_status();
}

static iree_host_size_t loom_serve_http_decimal_length(iree_host_size_t value) {
  iree_host_size_t length = 1;
  while (value >= 10) {
    value /= 10;
    ++length;
  }
  return length;
}

static bool loom_serve_http_length_add(iree_host_size_t value,
                                       iree_host_size_t* total) {
  return iree_host_size_checked_add(*total, value, total);
}

static iree_status_t loom_serve_http_response_header_length(
    const loom_serve_http_connection_t* connection,
    const loom_serve_http_response_head_t* head, iree_host_size_t body_length,
    bool streaming, bool chunked, iree_string_view_list_t trailer_names,
    iree_host_size_t* out_length) {
  iree_host_size_t length =
      connection->response_phase == HTTP_RESPONSE_VERSION_SENT
          ? 0
          : sizeof(loom_serve_http_version_prefix) - 1;
  const iree_string_view_t status_line =
      loom_serve_http_status_line(head->status);
  if (!loom_serve_http_length_add(status_line.size, &length) ||
      !loom_serve_http_length_add(2, &length) ||
      (head->content_type.size &&
       (!loom_serve_http_length_add(sizeof("Content-Type: ") - 1, &length) ||
        !loom_serve_http_length_add(head->content_type.size, &length) ||
        !loom_serve_http_length_add(2, &length)))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "HTTP response header length overflow");
  }
  if (!streaming && head->status != LOOM_SERVE_HTTP_STATUS_NOT_MODIFIED &&
      (!loom_serve_http_length_add(sizeof("Content-Length: ") - 1, &length) ||
       !loom_serve_http_length_add(
           loom_serve_http_decimal_length(body_length) + 2, &length))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "HTTP response header length overflow");
  }
  for (iree_host_size_t i = 0; i < head->fields.count; ++i) {
    if (!loom_serve_http_length_add(head->fields.pairs[i].key.size, &length) ||
        !loom_serve_http_length_add(2, &length) ||
        !loom_serve_http_length_add(head->fields.pairs[i].value.size,
                                    &length) ||
        !loom_serve_http_length_add(2, &length)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "HTTP response header length overflow");
    }
  }
  if (chunked && !loom_serve_http_length_add(
                     sizeof("Transfer-Encoding: chunked\r\n") - 1, &length)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "HTTP response header length overflow");
  }
  if (trailer_names.count) {
    if (!loom_serve_http_length_add(sizeof("Trailer: ") - 1, &length)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "HTTP response header length overflow");
    }
    for (iree_host_size_t i = 0; i < trailer_names.count; ++i) {
      if ((i && !loom_serve_http_length_add(2, &length)) ||
          !loom_serve_http_length_add(trailer_names.values[i].size, &length)) {
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "HTTP response header length overflow");
      }
    }
    if (!loom_serve_http_length_add(2, &length)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "HTTP response header length overflow");
    }
  }
  if (!loom_serve_http_length_add(sizeof("Connection: close\r\n\r\n") - 1,
                                  &length)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "HTTP response header length overflow");
  }
  *out_length = length;
  return iree_ok_status();
}

static uint8_t* loom_serve_http_write_bytes(uint8_t* target, const void* source,
                                            iree_host_size_t length) {
  if (length) {
    memcpy(target, source, length);
  }
  return target + length;
}

static uint8_t* loom_serve_http_write_view(uint8_t* target,
                                           iree_string_view_t value) {
  return loom_serve_http_write_bytes(target, value.data, value.size);
}

static uint8_t* loom_serve_http_write_decimal(uint8_t* target,
                                              iree_host_size_t value) {
  const iree_host_size_t length = loom_serve_http_decimal_length(value);
  for (iree_host_size_t i = length; i; --i) {
    target[i - 1] = (uint8_t)('0' + value % 10);
    value /= 10;
  }
  return target + length;
}

typedef struct loom_serve_http_response_writer_t {
  // Borrowed structured response facts, valid through synchronous submission.
  const loom_serve_http_response_head_t* head;
  // Optional application packet whose writer follows the response head.
  const loom_serve_http_packet_t* packet;
  // Exact body length used for final-response framing.
  iree_host_size_t body_length;
  // Whether Content-Length is omitted for a close-delimited stream.
  bool streaming;
  // Whether HTTP wraps the body in chunked transfer framing.
  bool chunked;
  // Ordered chunked trailer names borrowed through synchronous submission.
  iree_string_view_list_t trailer_names;
  // Whether the invariant HTTP version prefix was already accepted.
  bool version_sent;
} loom_serve_http_response_writer_t;

static iree_status_t loom_serve_http_response_write(void* self,
                                                    iree_byte_span_t target) {
  const loom_serve_http_response_writer_t* writer = self;
  uint8_t* cursor = target.data;
  if (!writer->version_sent) {
    cursor =
        loom_serve_http_write_bytes(cursor, loom_serve_http_version_prefix,
                                    sizeof(loom_serve_http_version_prefix) - 1);
  }
  cursor = loom_serve_http_write_view(
      cursor, loom_serve_http_status_line(writer->head->status));
  cursor = loom_serve_http_write_bytes(cursor, "\r\n", 2);
  if (writer->head->content_type.size) {
    cursor = loom_serve_http_write_bytes(
        cursor, "Content-Type: ", sizeof("Content-Type: ") - 1);
    cursor = loom_serve_http_write_view(cursor, writer->head->content_type);
    cursor = loom_serve_http_write_bytes(cursor, "\r\n", 2);
  }
  if (!writer->streaming &&
      writer->head->status != LOOM_SERVE_HTTP_STATUS_NOT_MODIFIED) {
    cursor = loom_serve_http_write_bytes(
        cursor, "Content-Length: ", sizeof("Content-Length: ") - 1);
    cursor = loom_serve_http_write_decimal(cursor, writer->body_length);
    cursor = loom_serve_http_write_bytes(cursor, "\r\n", 2);
  }
  for (iree_host_size_t i = 0; i < writer->head->fields.count; ++i) {
    cursor =
        loom_serve_http_write_view(cursor, writer->head->fields.pairs[i].key);
    cursor = loom_serve_http_write_bytes(cursor, ": ", 2);
    cursor =
        loom_serve_http_write_view(cursor, writer->head->fields.pairs[i].value);
    cursor = loom_serve_http_write_bytes(cursor, "\r\n", 2);
  }
  if (writer->chunked) {
    cursor = loom_serve_http_write_bytes(
        cursor, "Transfer-Encoding: chunked\r\n",
        sizeof("Transfer-Encoding: chunked\r\n") - 1);
  }
  if (writer->trailer_names.count) {
    cursor = loom_serve_http_write_bytes(cursor,
                                         "Trailer: ", sizeof("Trailer: ") - 1);
    for (iree_host_size_t i = 0; i < writer->trailer_names.count; ++i) {
      if (i) {
        cursor = loom_serve_http_write_bytes(cursor, ", ", 2);
      }
      cursor =
          loom_serve_http_write_view(cursor, writer->trailer_names.values[i]);
    }
    cursor = loom_serve_http_write_bytes(cursor, "\r\n", 2);
  }
  cursor = loom_serve_http_write_bytes(cursor, "Connection: close\r\n\r\n",
                                       sizeof("Connection: close\r\n\r\n") - 1);
  if (writer->packet && writer->packet->generated_length) {
    writer->packet->write(
        writer->packet->write_self,
        iree_make_byte_span(cursor, writer->packet->generated_length));
    cursor += writer->packet->generated_length;
  }
  IREE_ASSERT((iree_host_size_t)(cursor - target.data) == target.data_length);
  return iree_ok_status();
}

static iree_status_t loom_serve_http_packet_write(void* self,
                                                  iree_byte_span_t target) {
  const loom_serve_http_packet_t* packet = self;
  packet->write(packet->write_self, target);
  return iree_ok_status();
}

static void loom_serve_http_packet_copy(void* self, iree_byte_span_t target) {
  memcpy(target.data, self, target.data_length);
}

loom_serve_http_packet_t loom_serve_http_packet_from_bytes(
    iree_string_view_t bytes) {
  return bytes.size
             ? (loom_serve_http_packet_t){.generated_length = bytes.size,
                                          .write = loom_serve_http_packet_copy,
                                          .write_self = (void*)bytes.data}
             : (loom_serve_http_packet_t){0};
}

static iree_host_size_t loom_serve_http_hexadecimal_length(
    iree_host_size_t value) {
  iree_host_size_t length = 1;
  while (value >= 16) {
    value >>= 4;
    ++length;
  }
  return length;
}

// Empty initial bytes publish only the chunked response head. A zero-length
// chunk is reserved for the consuming terminal operation.
static bool loom_serve_http_chunk_length(iree_host_size_t body_length,
                                         iree_host_size_t* out_length) {
  *out_length = 0;
  if (!body_length) {
    return true;
  }
  iree_host_size_t length = loom_serve_http_hexadecimal_length(body_length);
  return iree_host_size_checked_add(length, 4, &length) &&
         iree_host_size_checked_add(length, body_length, out_length);
}

static uint8_t* loom_serve_http_write_hexadecimal(uint8_t* target,
                                                  iree_host_size_t value) {
  static const char digits[] = "0123456789abcdef";
  const iree_host_size_t length = loom_serve_http_hexadecimal_length(value);
  for (iree_host_size_t i = length; i; --i) {
    target[i - 1] = (uint8_t)digits[value & 15u];
    value >>= 4;
  }
  return target + length;
}

typedef struct loom_serve_http_chunk_writer_t {
  // Semantic application bytes borrowed through synchronous submission.
  iree_string_view_t bytes;
} loom_serve_http_chunk_writer_t;

static void loom_serve_http_chunk_write(void* self, iree_byte_span_t target) {
  const loom_serve_http_chunk_writer_t* writer = self;
  uint8_t* cursor =
      loom_serve_http_write_hexadecimal(target.data, writer->bytes.size);
  cursor = loom_serve_http_write_bytes(cursor, "\r\n", 2);
  cursor = loom_serve_http_write_view(cursor, writer->bytes);
  cursor = loom_serve_http_write_bytes(cursor, "\r\n", 2);
  IREE_ASSERT((iree_host_size_t)(cursor - target.data) == target.data_length);
}

static iree_status_t loom_serve_http_chunk_prefix_write(
    void* self, iree_byte_span_t target) {
  loom_serve_http_chunk_write(self, target);
  return iree_ok_status();
}

static bool loom_serve_http_terminal_length(iree_string_view_list_t names,
                                            iree_host_size_t value_bytes,
                                            iree_host_size_t* out_length) {
  iree_host_size_t length = sizeof("0\r\n\r\n") - 1;
  for (iree_host_size_t i = 0; i < names.count; ++i) {
    if (!iree_host_size_checked_add(length, names.values[i].size, &length) ||
        !iree_host_size_checked_add(length, 4, &length)) {
      return false;
    }
  }
  return iree_host_size_checked_add(length, value_bytes, out_length);
}

static iree_status_t loom_serve_http_trailers_validate(
    iree_string_view_list_t names, iree_string_pair_list_t fields) {
  if (fields.count != names.count || (fields.count && !fields.pairs)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP trailers do not match the declared schema");
  }
  for (iree_host_size_t i = 0; i < fields.count; ++i) {
    if (!iree_string_view_equal_case(fields.pairs[i].key, names.values[i])) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "HTTP trailer field does not match the declared schema");
    }
    if (!loom_serve_http_field_value_valid(fields.pairs[i].value)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "HTTP trailer field value is invalid");
    }
  }
  return iree_ok_status();
}

typedef struct loom_serve_http_terminal_writer_t {
  // Validated ordered fields borrowed through synchronous submission.
  iree_string_pair_list_t fields;
} loom_serve_http_terminal_writer_t;

static iree_status_t loom_serve_http_terminal_value_length(
    iree_string_pair_list_t fields, iree_host_size_t* out_length) {
  iree_host_size_t value_bytes = 0;
  for (iree_host_size_t i = 0; i < fields.count; ++i) {
    if (!iree_host_size_checked_add(value_bytes, fields.pairs[i].value.size,
                                    &value_bytes)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "HTTP trailer length overflow");
    }
  }
  *out_length = value_bytes;
  return iree_ok_status();
}

static iree_status_t loom_serve_http_terminal_write(void* self,
                                                    iree_byte_span_t target) {
  const loom_serve_http_terminal_writer_t* writer = self;
  uint8_t* cursor = loom_serve_http_write_bytes(target.data, "0\r\n", 3);
  for (iree_host_size_t i = 0; i < writer->fields.count; ++i) {
    cursor = loom_serve_http_write_view(cursor, writer->fields.pairs[i].key);
    cursor = loom_serve_http_write_bytes(cursor, ": ", 2);
    cursor = loom_serve_http_write_view(cursor, writer->fields.pairs[i].value);
    cursor = loom_serve_http_write_bytes(cursor, "\r\n", 2);
  }
  cursor = loom_serve_http_write_bytes(cursor, "\r\n", 2);
  IREE_ASSERT((iree_host_size_t)(cursor - target.data) == target.data_length);
  return iree_ok_status();
}

static iree_status_t loom_serve_http_connection_submit(
    loom_serve_http_connection_t* connection, iree_net_send_prefix_t prefix,
    iree_async_span_list_t data, void (*release)(void*), void* release_self,
    bool* out_local_failure) {
  if (out_local_failure) {
    *out_local_failure = false;
  }
  loom_serve_http_send_receipt_t* receipt = NULL;
  if (release) {
    iree_status_t status = iree_allocator_malloc(
        connection->server->host_allocator, sizeof(*receipt), (void**)&receipt);
    if (!iree_status_is_ok(status)) {
      if (out_local_failure) {
        *out_local_failure = true;
      }
      return status;
    }
    receipt->connection = connection;
    receipt->release = release;
    receipt->release_self = release_self;
  }
  iree_slim_mutex_lock(&connection->server->mutex);
  ++connection->pending_sends;
  iree_slim_mutex_unlock(&connection->server->mutex);
  const iree_net_send_params_t params = {
      .generated_prefix = prefix,
      .data = data,
      .completion_callback =
          receipt
              ? (iree_net_send_completion_callback_t){loom_serve_http_send_receipt_completed,
                                                      receipt}
              : (iree_net_send_completion_callback_t){loom_serve_http_connection_send_completed,
                                                      connection},
  };
  iree_status_t status = iree_net_carrier_send(connection->carrier, &params);
  if (!iree_status_is_ok(status)) {
    iree_slim_mutex_lock(&connection->server->mutex);
    --connection->pending_sends;
    iree_slim_mutex_unlock(&connection->server->mutex);
    iree_allocator_free(connection->server->host_allocator, receipt);
  }
  return status;
}

static iree_status_t loom_serve_http_connection_deliver(
    loom_serve_http_connection_t* connection, iree_net_send_prefix_t prefix,
    iree_async_span_list_t data, iree_host_size_t total_length,
    void (*release)(void*), void* release_self,
    loom_serve_transport_delivery_t* out_delivery) {
  *out_delivery = LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  if (!loom_serve_http_connection_is_open(connection)) {
    return iree_ok_status();
  }
  const iree_net_carrier_send_budget_t budget =
      iree_net_carrier_query_send_budget(connection->carrier);
  const bool had_advisory_credit = budget.slots && budget.bytes >= total_length;
  // The budget is only an advisory capacity snapshot. In particular, a
  // carrier may withdraw send admission while it is still publishing the
  // terminal error that explains the withdrawal. Submit authoritatively so
  // that lifecycle loss cannot be mistaken for retryable backpressure.
  bool local_failure = false;
  iree_status_t status = loom_serve_http_connection_submit(
      connection, prefix, data, release, release_self, &local_failure);
  if (iree_status_is_ok(status)) {
    *out_delivery = LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED;
    return status;
  }
  if (local_failure) {
    return status;
  }
  if (iree_status_is_resource_exhausted(status)) {
    if (!loom_serve_http_connection_is_open(connection)) {
      iree_status_free(status);
      return iree_ok_status();
    }
    if (!had_advisory_credit) {
      iree_status_free(status);
      *out_delivery = LOOM_SERVE_TRANSPORT_DELIVERY_BACKPRESSURED;
      return iree_ok_status();
    }
    // One serialized HTTP producer cannot lose reported operation credit to
    // another submission. Preserve transport allocation/resource failures as
    // application errors instead of converting them into an endless retry.
    return status;
  }
  if (iree_status_is_invalid_argument(status) ||
      iree_status_is_out_of_range(status)) {
    return status;
  }
  loom_serve_http_connection_error(connection, status);
  return iree_ok_status();
}

static iree_status_t loom_serve_http_response_prefix(
    loom_serve_http_connection_t* connection,
    const loom_serve_http_response_head_t* head,
    const loom_serve_http_packet_t* packet, iree_host_size_t body_length,
    bool streaming, bool chunked, iree_string_view_list_t trailer_names,
    loom_serve_http_response_writer_t* out_writer,
    iree_net_send_prefix_t* out_prefix, iree_host_size_t* out_total_length) {
  iree_host_size_t header_length = 0;
  IREE_RETURN_IF_ERROR(loom_serve_http_response_header_length(
      connection, head, body_length, streaming, chunked, trailer_names,
      &header_length));
  iree_host_size_t generated_length = 0;
  if (!iree_host_size_checked_add(header_length,
                                  packet ? packet->generated_length : 0,
                                  &generated_length) ||
      !iree_host_size_checked_add(
          generated_length,
          body_length - (packet ? packet->generated_length : 0),
          out_total_length) ||
      generated_length == 0) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "HTTP response length overflows host storage");
  }
  *out_writer = (loom_serve_http_response_writer_t){
      .head = head,
      .packet = packet,
      .body_length = body_length,
      .streaming = streaming,
      .chunked = chunked,
      .trailer_names = trailer_names,
      .version_sent = connection->response_phase == HTTP_RESPONSE_VERSION_SENT,
  };
  *out_prefix = (iree_net_send_prefix_t){
      .length = generated_length,
      .write = loom_serve_http_response_write,
      .user_data = out_writer,
  };
  return iree_ok_status();
}

iree_status_t loom_serve_http_claim_reply(
    loom_serve_http_claim_t* claim, const loom_serve_http_response_head_t* head,
    const loom_serve_http_packet_t* body, bool* out_delivered) {
  *out_delivered = false;
  iree_status_t status =
      claim->response_phase == HTTP_RESPONSE_PENDING ||
              claim->response_phase == HTTP_RESPONSE_VERSION_SENT
          ? loom_serve_http_response_head_validate(head, false)
          : iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                             "HTTP claim has no pending response");
  iree_host_size_t body_length = 0;
  if (iree_status_is_ok(status)) {
    status = loom_serve_http_packet_validate(body, &body_length);
  }
  if (iree_status_is_ok(status) &&
      head->status == LOOM_SERVE_HTTP_STATUS_NOT_MODIFIED && body_length) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "HTTP 304 response must not contain a body");
  }
  loom_serve_http_response_writer_t writer;
  iree_net_send_prefix_t prefix = iree_net_send_prefix_empty();
  iree_host_size_t total_length = 0;
  if (iree_status_is_ok(status)) {
    status = loom_serve_http_response_prefix(
        claim, head, body, body_length, false, false,
        iree_string_view_list_empty(), &writer, &prefix, &total_length);
  }
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  if (iree_status_is_ok(status)) {
    status = loom_serve_http_connection_deliver(
        claim, prefix,
        body ? body->borrowed_data : iree_async_span_list_empty(), total_length,
        body ? body->release : NULL, body ? body->release_self : NULL,
        &delivery);
  }
  if (iree_status_is_ok(status) &&
      delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED) {
    *out_delivered = true;
    loom_serve_http_connection_finish(claim);
  } else {
    if (iree_status_is_ok(status) &&
        delivery == LOOM_SERVE_TRANSPORT_DELIVERY_BACKPRESSURED) {
      status = iree_make_status(
          IREE_STATUS_RESOURCE_EXHAUSTED,
          "reserved HTTP final-response credit was unavailable");
    }
    loom_serve_http_connection_abort(claim);
  }
  return status;
}

static bool loom_serve_http_claim_can_send_response(
    const loom_serve_http_claim_t* claim,
    const loom_serve_http_response_head_t* head,
    iree_host_size_t maximum_body_length, bool streaming, bool chunked,
    iree_string_view_list_t trailer_names) {
  if ((claim->response_phase != HTTP_RESPONSE_PENDING &&
       claim->response_phase != HTTP_RESPONSE_VERSION_SENT) ||
      !loom_serve_http_connection_is_open(claim)) {
    return false;
  }
  iree_status_t status =
      loom_serve_http_response_head_validate(head, streaming);
  if (iree_status_is_ok(status) && chunked) {
    status = loom_serve_http_trailer_names_validate(trailer_names);
  }
  if (!iree_status_is_ok(status)) {
    iree_status_free(status);
    return false;
  }
  if (!streaming && head->status == LOOM_SERVE_HTTP_STATUS_NOT_MODIFIED &&
      maximum_body_length) {
    return false;
  }
  iree_host_size_t header_length = 0;
  status = loom_serve_http_response_header_length(
      claim, head, maximum_body_length, streaming, chunked, trailer_names,
      &header_length);
  if (!iree_status_is_ok(status)) {
    iree_status_free(status);
    return false;
  }
  iree_host_size_t total_length = 0;
  if (!iree_host_size_checked_add(header_length, maximum_body_length,
                                  &total_length)) {
    return false;
  }
  const iree_net_carrier_send_budget_t budget =
      iree_net_carrier_query_send_budget(claim->carrier);
  return budget.slots && budget.bytes >= total_length;
}

bool loom_serve_http_claim_can_reply(
    const loom_serve_http_claim_t* claim,
    const loom_serve_http_response_head_t* head, iree_host_size_t body_length) {
  return loom_serve_http_claim_can_send_response(claim, head, body_length,
                                                 /*streaming=*/false,
                                                 /*chunked=*/false,
                                                 iree_string_view_list_empty());
}

bool loom_serve_http_claim_can_start_stream(
    const loom_serve_http_claim_t* claim,
    const loom_serve_http_response_head_t* head,
    iree_host_size_t maximum_body_length) {
  return loom_serve_http_claim_can_send_response(
      claim, head, maximum_body_length, /*streaming=*/true,
      /*chunked=*/false, iree_string_view_list_empty());
}

static iree_status_t loom_serve_http_claim_start_stream(
    loom_serve_http_claim_t* claim, const loom_serve_http_response_head_t* head,
    const loom_serve_http_packet_t* first_packet,
    loom_serve_http_response_phase_t response_phase,
    iree_string_view_list_t trailer_names,
    loom_serve_http_connection_t** out_stream,
    loom_serve_transport_delivery_t* out_delivery) {
  *out_stream = NULL;
  *out_delivery = LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  if (claim->response_phase != HTTP_RESPONSE_PENDING &&
      claim->response_phase != HTTP_RESPONSE_VERSION_SENT) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "HTTP claim has no pending response");
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_http_response_head_validate(head, /*streaming=*/true));
  const bool chunked = response_phase == HTTP_RESPONSE_CHUNKED_STREAM;
  if (chunked) {
    IREE_RETURN_IF_ERROR(loom_serve_http_trailer_names_validate(trailer_names));
  }
  iree_host_size_t body_length = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_http_packet_validate(first_packet, &body_length));
  loom_serve_http_response_writer_t writer;
  iree_net_send_prefix_t prefix;
  iree_host_size_t total_length = 0;
  IREE_RETURN_IF_ERROR(loom_serve_http_response_prefix(
      claim, head, first_packet, body_length, true, chunked, trailer_names,
      &writer, &prefix, &total_length));
  IREE_RETURN_IF_ERROR(loom_serve_http_connection_deliver(
      claim, prefix,
      first_packet ? first_packet->borrowed_data : iree_async_span_list_empty(),
      total_length, first_packet ? first_packet->release : NULL,
      first_packet ? first_packet->release_self : NULL, out_delivery));
  if (*out_delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED) {
    claim->response_phase = response_phase;
    claim->response_trailer_names =
        chunked ? trailer_names : iree_string_view_list_empty();
    *out_stream = claim;
  }
  return iree_ok_status();
}

iree_status_t loom_serve_http_claim_start_body_stream(
    loom_serve_http_claim_t* claim, const loom_serve_http_response_head_t* head,
    const loom_serve_http_packet_t* first_body,
    loom_serve_http_stream_t** out_stream,
    loom_serve_transport_delivery_t* out_delivery) {
  *out_stream = NULL;
  loom_serve_http_connection_t* connection = NULL;
  iree_status_t status = loom_serve_http_claim_start_stream(
      claim, head, first_body, HTTP_RESPONSE_BODY_STREAM,
      iree_string_view_list_empty(), &connection, out_delivery);
  *out_stream = (loom_serve_http_stream_t*)connection;
  return status;
}

bool loom_serve_http_claim_can_start_chunked_stream(
    const loom_serve_http_claim_t* claim,
    const loom_serve_http_response_head_t* head,
    iree_string_view_list_t trailer_names,
    iree_host_size_t maximum_body_length) {
  iree_host_size_t framed_length = 0;
  return loom_serve_http_chunk_length(maximum_body_length, &framed_length) &&
         loom_serve_http_claim_can_send_response(
             claim, head, framed_length, /*streaming=*/true,
             /*chunked=*/true, trailer_names);
}

iree_status_t loom_serve_http_claim_start_chunked_stream(
    loom_serve_http_claim_t* claim, const loom_serve_http_response_head_t* head,
    iree_string_view_list_t trailer_names, iree_string_view_t first_bytes,
    loom_serve_http_chunked_stream_t** out_stream,
    loom_serve_transport_delivery_t* out_delivery) {
  *out_stream = NULL;
  *out_delivery = LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  if (first_bytes.size && !first_bytes.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP chunk bytes have null storage");
  }
  iree_host_size_t chunk_length = 0;
  if (!loom_serve_http_chunk_length(first_bytes.size, &chunk_length)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "HTTP chunk length overflow");
  }
  const loom_serve_http_chunk_writer_t chunk_writer = {.bytes = first_bytes};
  const loom_serve_http_packet_t packet =
      chunk_length
          ? (loom_serve_http_packet_t){.generated_length = chunk_length,
                                       .write = loom_serve_http_chunk_write,
                                       .write_self = (void*)&chunk_writer}
          : (loom_serve_http_packet_t){0};
  loom_serve_http_connection_t* connection = NULL;
  iree_status_t status = loom_serve_http_claim_start_stream(
      claim, head, chunk_length ? &packet : NULL, HTTP_RESPONSE_CHUNKED_STREAM,
      trailer_names, &connection, out_delivery);
  *out_stream = (loom_serve_http_chunked_stream_t*)connection;
  return status;
}

iree_status_t loom_serve_http_claim_start_event_stream(
    loom_serve_http_claim_t* claim, const loom_serve_http_response_head_t* head,
    const loom_serve_http_packet_t* first_event,
    loom_serve_http_stream_t** out_stream,
    loom_serve_transport_delivery_t* out_delivery) {
  *out_stream = NULL;
  loom_serve_http_connection_t* connection = NULL;
  iree_status_t status = loom_serve_http_claim_start_stream(
      claim, head, first_event, HTTP_RESPONSE_EVENT_STREAM,
      iree_string_view_list_empty(), &connection, out_delivery);
  *out_stream = (loom_serve_http_stream_t*)connection;
  return status;
}

bool loom_serve_http_stream_can_send(const loom_serve_http_stream_t* stream,
                                     iree_host_size_t maximum_length) {
  const loom_serve_http_connection_t* connection =
      (const loom_serve_http_connection_t*)stream;
  if ((connection->response_phase != HTTP_RESPONSE_BODY_STREAM &&
       connection->response_phase != HTTP_RESPONSE_EVENT_STREAM) ||
      !loom_serve_http_connection_is_open(connection)) {
    return false;
  }
  const iree_net_carrier_send_budget_t budget =
      iree_net_carrier_query_send_budget(connection->carrier);
  return budget.slots && budget.bytes >= maximum_length;
}

iree_status_t loom_serve_http_stream_send(
    loom_serve_http_stream_t* stream, const loom_serve_http_packet_t* packet,
    loom_serve_transport_delivery_t* out_delivery) {
  loom_serve_http_connection_t* connection =
      (loom_serve_http_connection_t*)stream;
  *out_delivery = LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  if (connection->response_phase != HTTP_RESPONSE_BODY_STREAM &&
      connection->response_phase != HTTP_RESPONSE_EVENT_STREAM) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "HTTP stream session is not active");
  }
  iree_host_size_t total_length = 0;
  IREE_RETURN_IF_ERROR(loom_serve_http_packet_validate(packet, &total_length));
  if (!total_length) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP stream packet must be nonempty");
  }
  const iree_net_send_prefix_t prefix =
      packet->generated_length
          ? (iree_net_send_prefix_t){packet->generated_length,
                                     loom_serve_http_packet_write,
                                     (void*)packet}
          : iree_net_send_prefix_empty();
  return loom_serve_http_connection_deliver(
      connection, prefix, packet->borrowed_data, total_length, packet->release,
      packet->release_self, out_delivery);
}

bool loom_serve_http_chunked_stream_can_send(
    const loom_serve_http_chunked_stream_t* stream,
    iree_host_size_t maximum_length) {
  const loom_serve_http_connection_t* connection =
      (const loom_serve_http_connection_t*)stream;
  iree_host_size_t chunk_length = 0;
  if (connection->response_phase != HTTP_RESPONSE_CHUNKED_STREAM ||
      !loom_serve_http_connection_is_open(connection) || !maximum_length ||
      !loom_serve_http_chunk_length(maximum_length, &chunk_length)) {
    return false;
  }
  const iree_net_carrier_send_budget_t budget =
      iree_net_carrier_query_send_budget(connection->carrier);
  return budget.slots && budget.bytes >= chunk_length;
}

iree_status_t loom_serve_http_chunked_stream_send(
    loom_serve_http_chunked_stream_t* stream, iree_string_view_t bytes,
    loom_serve_transport_delivery_t* out_delivery) {
  loom_serve_http_connection_t* connection =
      (loom_serve_http_connection_t*)stream;
  *out_delivery = LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  if (connection->response_phase != HTTP_RESPONSE_CHUNKED_STREAM) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "HTTP chunked stream session is not active");
  }
  if (!bytes.size || !bytes.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "HTTP chunk payload must be nonempty");
  }
  iree_host_size_t chunk_length = 0;
  if (!loom_serve_http_chunk_length(bytes.size, &chunk_length)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "HTTP chunk length overflow");
  }
  const loom_serve_http_chunk_writer_t writer = {.bytes = bytes};
  return loom_serve_http_connection_deliver(
      connection,
      (iree_net_send_prefix_t){chunk_length, loom_serve_http_chunk_prefix_write,
                               (void*)&writer},
      iree_async_span_list_empty(), chunk_length, NULL, NULL, out_delivery);
}

bool loom_serve_http_chunked_stream_can_finish(
    const loom_serve_http_chunked_stream_t* stream,
    iree_host_size_t maximum_value_bytes) {
  const loom_serve_http_connection_t* connection =
      (const loom_serve_http_connection_t*)stream;
  iree_host_size_t terminal_length = 0;
  if (connection->response_phase != HTTP_RESPONSE_CHUNKED_STREAM ||
      !loom_serve_http_connection_is_open(connection) ||
      !loom_serve_http_terminal_length(connection->response_trailer_names,
                                       maximum_value_bytes, &terminal_length)) {
    return false;
  }
  const iree_net_carrier_send_budget_t budget =
      iree_net_carrier_query_send_budget(connection->carrier);
  return budget.slots && budget.bytes >= terminal_length;
}

iree_status_t loom_serve_http_chunked_stream_finish(
    loom_serve_http_chunked_stream_t* stream, iree_string_pair_list_t trailers,
    bool* out_delivered) {
  loom_serve_http_connection_t* connection =
      (loom_serve_http_connection_t*)stream;
  *out_delivered = false;
  iree_status_t status =
      connection->response_phase == HTTP_RESPONSE_CHUNKED_STREAM
          ? loom_serve_http_trailers_validate(
                connection->response_trailer_names, trailers)
          : iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                             "HTTP chunked stream session is not active");
  iree_host_size_t value_length = 0;
  if (iree_status_is_ok(status)) {
    status = loom_serve_http_terminal_value_length(trailers, &value_length);
  }
  iree_host_size_t terminal_length = 0;
  if (iree_status_is_ok(status) &&
      !loom_serve_http_terminal_length(connection->response_trailer_names,
                                       value_length, &terminal_length)) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "HTTP trailer length overflow");
  }
  loom_serve_transport_delivery_t delivery =
      LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
  if (iree_status_is_ok(status)) {
    const loom_serve_http_terminal_writer_t writer = {.fields = trailers};
    status = loom_serve_http_connection_deliver(
        connection,
        (iree_net_send_prefix_t){
            terminal_length, loom_serve_http_terminal_write, (void*)&writer},
        iree_async_span_list_empty(), terminal_length, NULL, NULL, &delivery);
  }
  if (iree_status_is_ok(status) &&
      delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED) {
    *out_delivered = true;
    loom_serve_http_connection_finish(connection);
  } else {
    if (iree_status_is_ok(status) &&
        delivery == LOOM_SERVE_TRANSPORT_DELIVERY_BACKPRESSURED) {
      status = iree_make_status(
          IREE_STATUS_RESOURCE_EXHAUSTED,
          "reserved HTTP chunked terminal credit was unavailable");
    }
    loom_serve_http_connection_abort(connection);
  }
  return status;
}

bool loom_serve_http_stream_is_open(const loom_serve_http_stream_t* stream) {
  return loom_serve_http_connection_is_open(
      (const loom_serve_http_connection_t*)stream);
}

bool loom_serve_http_chunked_stream_is_open(
    const loom_serve_http_chunked_stream_t* stream) {
  const loom_serve_http_connection_t* connection =
      (const loom_serve_http_connection_t*)stream;
  return connection->response_phase == HTTP_RESPONSE_CHUNKED_STREAM &&
         loom_serve_http_connection_is_open(connection);
}

bool loom_serve_http_upgrade_can_send(const loom_serve_http_claim_t* claim,
                                      iree_host_size_t byte_length) {
  if (!loom_serve_http_connection_is_open(claim)) {
    return false;
  }
  const iree_net_carrier_send_budget_t budget =
      iree_net_carrier_query_send_budget(claim->carrier);
  return budget.slots && budget.bytes >= byte_length;
}

iree_status_t loom_serve_http_upgrade_accept(
    loom_serve_http_claim_t* claim, iree_net_send_prefix_t response,
    iree_net_send_prefix_t response_after_version,
    loom_serve_transport_delivery_t* out_delivery) {
  if (claim->response_phase != HTTP_RESPONSE_PENDING &&
      claim->response_phase != HTTP_RESPONSE_VERSION_SENT) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "HTTP claim has no pending upgrade response");
  }
  const iree_net_send_prefix_t selected =
      claim->response_phase == HTTP_RESPONSE_VERSION_SENT
          ? response_after_version
          : response;
  IREE_RETURN_IF_ERROR(loom_serve_http_connection_deliver(
      claim, selected, iree_async_span_list_empty(), selected.length, NULL,
      NULL, out_delivery));
  if (*out_delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED) {
    claim->response_phase = HTTP_RESPONSE_NONE;
  }
  return iree_ok_status();
}

iree_status_t loom_serve_http_upgrade_send(
    loom_serve_http_claim_t* claim, iree_net_send_prefix_t packet,
    loom_serve_transport_delivery_t* out_delivery) {
  return loom_serve_http_connection_deliver(
      claim, packet, iree_async_span_list_empty(), packet.length, NULL, NULL,
      out_delivery);
}

static iree_status_t loom_serve_http_connection_send_generated(
    loom_serve_http_connection_t* connection, iree_net_send_prefix_t prefix) {
  return loom_serve_http_connection_submit(
      connection, prefix, iree_async_span_list_empty(), NULL, NULL, NULL);
}

static iree_status_t loom_serve_http_connection_send(
    loom_serve_http_connection_t* connection, iree_string_view_t bytes) {
  return loom_serve_http_connection_send_generated(
      connection, iree_net_send_prefix_from_bytes(
                      iree_make_const_byte_span(bytes.data, bytes.size)));
}

static void loom_serve_http_connection_finish(
    loom_serve_http_connection_t* connection) {
  iree_slim_mutex_lock(&connection->server->mutex);
  connection->flags &= ~HTTP_CONNECTION_CLAIMED;
  connection->flags |= HTTP_CONNECTION_FINISHED;
  const bool close = !connection->pending_sends;
  iree_slim_mutex_unlock(&connection->server->mutex);
  if (close) {
    loom_serve_http_connection_close(connection);
  }
}

static void loom_serve_http_connection_cancel(
    loom_serve_http_connection_t* connection) {
  iree_slim_mutex_lock(&connection->server->mutex);
  if (iree_status_is_ok(connection->failure)) {
    connection->failure = iree_status_from_code(IREE_STATUS_CANCELLED);
    loom_serve_http_notify_locked(connection->server);
  }
  iree_slim_mutex_unlock(&connection->server->mutex);
  loom_serve_http_connection_close(connection);
}

static void loom_serve_http_connection_abort(
    loom_serve_http_connection_t* connection) {
  iree_slim_mutex_lock(&connection->server->mutex);
  connection->flags &= ~HTTP_CONNECTION_CLAIMED;
  connection->flags |= HTTP_CONNECTION_FINISHED;
  iree_slim_mutex_unlock(&connection->server->mutex);
  loom_serve_http_connection_close(connection);
}

void loom_serve_http_claim_cancel(loom_serve_http_claim_t* claim) {
  loom_serve_http_connection_cancel(claim);
}

void loom_serve_http_claim_abort(loom_serve_http_claim_t* claim) {
  loom_serve_http_connection_abort(claim);
}

void loom_serve_http_stream_cancel(loom_serve_http_stream_t* stream) {
  loom_serve_http_connection_cancel((loom_serve_http_connection_t*)stream);
}

void loom_serve_http_chunked_stream_cancel(
    loom_serve_http_chunked_stream_t* stream) {
  loom_serve_http_connection_cancel((loom_serve_http_connection_t*)stream);
}

void loom_serve_http_stream_finish(loom_serve_http_stream_t* stream) {
  loom_serve_http_connection_finish((loom_serve_http_connection_t*)stream);
}

void loom_serve_http_stream_abort(loom_serve_http_stream_t* stream) {
  loom_serve_http_connection_abort((loom_serve_http_connection_t*)stream);
}

void loom_serve_http_chunked_stream_abort(
    loom_serve_http_chunked_stream_t* stream) {
  loom_serve_http_connection_abort((loom_serve_http_connection_t*)stream);
}

void loom_serve_http_upgrade_finish(loom_serve_http_claim_t* claim) {
  loom_serve_http_connection_finish(claim);
}

void loom_serve_http_upgrade_abort(loom_serve_http_claim_t* claim) {
  loom_serve_http_connection_abort(claim);
}
