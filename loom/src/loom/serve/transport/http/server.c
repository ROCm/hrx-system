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
} loom_serve_http_connection_flag_bits_t;
typedef uint32_t loom_serve_http_connection_flags_t;

typedef enum loom_serve_http_response_phase_e {
  HTTP_RESPONSE_NONE = 0,
  HTTP_RESPONSE_DEFERRED,
  HTTP_RESPONSE_VERSION_SENT,
  HTTP_RESPONSE_EVENT_STREAM,
} loom_serve_http_response_phase_t;

static const char loom_serve_http_version_prefix[] = "HTTP/1.1 ";

struct loom_serve_http_connection_t {
  // Borrowed server outliving all callbacks and application claims.
  loom_serve_http_server_t* server;
  // Ownership and completion facts protected by the server mutex.
  loom_serve_http_connection_flags_t flags;
  // Immutable accepted-carrier provenance, live through the application claim.
  loom_serve_http_origin_source_t origin_source;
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
  // Parser rejection response owns the connection until its send retires.
  bool request_rejected;
  // Reply framing owned by the serialized application producer.
  loom_serve_http_response_phase_t response_phase;
  // Borrowed complete request, protected and published by the server mutex.
  const loom_serve_http_request_t* request;
  // Accepted sends not yet returned by completion callbacks.
  uint32_t pending_sends;
  // Owned terminal peer failures, diagnosed during reclamation.
  iree_status_t failure;
};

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
  // Application task wake target, with publication joined by the server mutex.
  loom_runtime_wake_callback_t observer;
  // Retained shared progress owner, outliving all accepted carrier callbacks.
  iree_async_proactor_pool_t* proactor_pool;
  // Admission closure, protected by the mutex; active claims remain owned.
  bool stopping;
  // Bounded history, with network/application writers serialized by mutex.
  loom_runtime_telemetry_stream_t* diagnostics;
  // Fixed connection identities; a slot is reused only after caller and I/O
  // retire.
  loom_serve_http_connection_t* connections;
};

// Publication and the final callback access share the same mutex. A consumer
// observing retirement may immediately reclaim storage after acquiring it.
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

static iree_status_t loom_serve_http_connection_reject_request(
    loom_serve_http_connection_t* connection,
    loom_serve_http_request_rejection_t rejection, iree_status_t status) {
  loom_serve_http_server_t* server = connection->server;
  loom_serve_http_server_record_error(server, status);
  iree_status_free(status);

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
  if (connection->request_rejected) {
    status = iree_ok_status();
  } else if (upgraded) {
    status = connection->protocol.receive(connection->protocol.user_data,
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
    connection->request_rejected =
        rejection != LOOM_SERVE_HTTP_REQUEST_REJECTION_NONE;
  }
  iree_slim_mutex_unlock(&connection->receive_mutex);
  if (!iree_status_is_ok(status)) {
    if (rejection != LOOM_SERVE_HTTP_REQUEST_REJECTION_NONE) {
      return loom_serve_http_connection_reject_request(connection, rejection,
                                                       status);
    }
    return status;
  }
  if (send_continue) {
    return loom_serve_http_connection_send(
        connection, IREE_SV("HTTP/1.1 100 Continue\r\n\r\n"));
  }
  if (request || upgraded || awaiting_upgrade) {
    iree_slim_mutex_lock(&connection->server->mutex);
    if (request) {
      connection->request = request;
      connection->flags |= HTTP_CONNECTION_REQUEST_READY;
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
  const bool close =
      !iree_status_is_ok(connection->failure) ||
      (iree_any_bit_set(connection->flags, HTTP_CONNECTION_FINISHED) &&
       !connection->pending_sends);
  loom_serve_http_notify_locked(server);
  iree_slim_mutex_unlock(&server->mutex);
  if (close) {
    loom_serve_http_connection_close(connection);
  }
}

bool loom_serve_http_server_try_accept(
    loom_serve_http_server_t* server, iree_net_carrier_t* carrier,
    loom_serve_http_origin_source_t origin_source, uint64_t* out_wait_value) {
  *out_wait_value = 0;
  loom_serve_http_connection_t* connection = NULL;
  iree_slim_mutex_lock(&server->mutex);
  if (!server->stopping) {
    for (iree_host_size_t i = 0; i < server->options.connection_capacity; ++i) {
      if (!server->connections[i].flags) {
        connection = &server->connections[i];
        connection->flags =
            HTTP_CONNECTION_OCCUPIED | HTTP_CONNECTION_INITIALIZING;
        connection->origin_source = origin_source;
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

void loom_serve_http_server_record_error(loom_serve_http_server_t* server,
                                         const iree_status_t status) {
  loom_runtime_telemetry_record_t record = {
      .time_ns = iree_time_now(), .event = &LOOM_SERVICE_TELEMETRY_ERROR};
  loom_service_telemetry_diagnostic_t telemetry_payload = {0};
  loom_service_telemetry_diagnostic_capture(status, &telemetry_payload);
  iree_slim_mutex_lock(&server->mutex);
  memcpy(record.data.words, &telemetry_payload, sizeof(telemetry_payload));
  loom_runtime_telemetry_stream_append(server->diagnostics, &record);
  loom_serve_http_notify_locked(server);
  iree_slim_mutex_unlock(&server->mutex);
}

// Called only after the slot has returned both application and I/O ownership.
static void loom_serve_http_connection_reclaim(
    loom_serve_http_connection_t* connection) {
  loom_serve_http_server_t* server = connection->server;
  iree_net_carrier_release(connection->carrier);
  if (connection->protocol.release) {
    connection->protocol.release(connection->protocol.user_data);
  }
  iree_slim_mutex_deinitialize(&connection->receive_mutex);
  loom_serve_http_request_parser_free(connection->parser);
  if (!iree_status_is_ok(connection->failure)) {
    loom_serve_http_server_record_error(server, connection->failure);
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
  server->observer = observer;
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
    const loom_serve_http_connection_flags_t flags =
        server->connections[i].flags;
    pending = iree_any_bit_set(flags, HTTP_CONNECTION_FINISHED) &&
              !iree_any_bit_set(flags, HTTP_CONNECTION_DRAINED);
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
static void loom_serve_http_connection_write_after_eof(
    loom_serve_http_connection_t* connection) {
  const bool deferred = connection->response_phase == HTTP_RESPONSE_DEFERRED;
  const iree_string_view_t bytes = deferred
                                       ? IREE_SV(loom_serve_http_version_prefix)
                                       : IREE_SV(": keep-alive\n\n");
  const iree_net_carrier_send_budget_t budget =
      iree_net_carrier_query_send_budget(connection->carrier);
  if (budget.slots < 2 || budget.bytes < bytes.size) {
    return;
  }
  iree_status_t status = loom_serve_http_connection_send(connection, bytes);
  if (!iree_status_is_ok(status)) {
    loom_serve_http_connection_error(connection, status);
  } else if (deferred) {
    connection->response_phase = HTTP_RESPONSE_VERSION_SENT;
  }
}

loom_serve_http_connection_t* loom_serve_http_server_take_request(
    loom_serve_http_server_t* server,
    const loom_serve_http_request_t** out_request) {
  *out_request = NULL;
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
    if (write_after_eof) {
      connection->flags &= ~HTTP_CONNECTION_EOF_PENDING;
    }
    if (!selected && iree_any_bit_set(flags, HTTP_CONNECTION_REQUEST_READY) &&
        !iree_any_bit_set(
            flags, HTTP_CONNECTION_CLAIMED | HTTP_CONNECTION_FINISHED |
                       HTTP_CONNECTION_DEACTIVATING | HTTP_CONNECTION_DRAINED |
                       HTTP_CONNECTION_INITIALIZING) &&
        iree_status_is_ok(connection->failure)) {
      connection->flags |= HTTP_CONNECTION_CLAIMED;
      selected = connection;
      *out_request = connection->request;
    }
    iree_slim_mutex_unlock(&server->mutex);
    if (reclaim) {
      loom_serve_http_connection_reclaim(connection);
    } else if (write_after_eof) {
      loom_serve_http_connection_write_after_eof(connection);
    }
  }
  return selected;
}

bool loom_serve_http_connection_upgrade(
    loom_serve_http_connection_t* connection,
    loom_serve_http_protocol_t protocol) {
  iree_slim_mutex_lock(&connection->receive_mutex);
  connection->protocol = protocol;
  const iree_const_byte_span_t retained =
      loom_serve_http_request_parser_take_protocol_receive(connection->parser);
  const bool receive_eof = connection->receive_eof;
  iree_status_t status = retained.data_length
                             ? protocol.receive(protocol.user_data, retained)
                             : iree_ok_status();
  if (iree_status_is_ok(status) && receive_eof) {
    status = protocol.receive(protocol.user_data, iree_const_byte_span_empty());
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

bool loom_serve_http_connection_failed(
    loom_serve_http_connection_t* connection) {
  iree_slim_mutex_lock(&connection->server->mutex);
  const bool failed = !iree_status_is_ok(connection->failure);
  iree_slim_mutex_unlock(&connection->server->mutex);
  return failed;
}

loom_serve_http_origin_policy_t loom_serve_http_connection_origin_policy(
    const loom_serve_http_connection_t* connection) {
  return (loom_serve_http_origin_policy_t){
      .source = connection->origin_source,
      .allowed_origins = connection->server->options.allowed_origins};
}

bool loom_serve_http_connection_can_send(
    loom_serve_http_connection_t* connection) {
  return iree_net_carrier_query_send_budget(connection->carrier).slots != 0;
}

bool loom_serve_http_connection_can_send_bytes(
    loom_serve_http_connection_t* connection, iree_host_size_t byte_length) {
  const iree_net_carrier_send_budget_t budget =
      iree_net_carrier_query_send_budget(connection->carrier);
  return budget.slots != 0 && budget.bytes >= byte_length;
}

void loom_serve_http_connection_defer_response(
    loom_serve_http_connection_t* connection) {
  connection->response_phase = HTTP_RESPONSE_DEFERRED;
}

iree_status_t loom_serve_http_connection_send_response(
    loom_serve_http_connection_t* connection, iree_string_view_t bytes,
    bool event_stream) {
  if (connection->response_phase == HTTP_RESPONSE_VERSION_SENT) {
    const iree_string_view_t version = IREE_SV(loom_serve_http_version_prefix);
    IREE_ASSERT(iree_string_view_starts_with(bytes, version));
    bytes = iree_string_view_remove_prefix(bytes, version.size);
  }
  IREE_RETURN_IF_ERROR(loom_serve_http_connection_send(connection, bytes));
  connection->response_phase =
      event_stream ? HTTP_RESPONSE_EVENT_STREAM : HTTP_RESPONSE_NONE;
  return iree_ok_status();
}

iree_status_t loom_serve_http_connection_send(
    loom_serve_http_connection_t* connection, iree_string_view_t bytes) {
  return loom_serve_http_connection_send_generated(
      connection, iree_net_send_prefix_from_bytes(
                      iree_make_const_byte_span(bytes.data, bytes.size)));
}

iree_status_t loom_serve_http_connection_send_generated(
    loom_serve_http_connection_t* connection, iree_net_send_prefix_t prefix) {
  iree_slim_mutex_lock(&connection->server->mutex);
  ++connection->pending_sends;
  iree_slim_mutex_unlock(&connection->server->mutex);
  const iree_net_send_params_t params = {
      .generated_prefix = prefix,
      .completion_callback = {loom_serve_http_connection_send_completed,
                              connection},
  };
  iree_status_t status = iree_net_carrier_send(connection->carrier, &params);
  if (!iree_status_is_ok(status)) {
    iree_slim_mutex_lock(&connection->server->mutex);
    --connection->pending_sends;
    iree_slim_mutex_unlock(&connection->server->mutex);
  }
  return status;
}

void loom_serve_http_connection_finish(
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

void loom_serve_http_connection_cancel(
    loom_serve_http_connection_t* connection) {
  iree_slim_mutex_lock(&connection->server->mutex);
  if (iree_status_is_ok(connection->failure)) {
    connection->failure = iree_status_from_code(IREE_STATUS_CANCELLED);
    loom_serve_http_notify_locked(connection->server);
  }
  iree_slim_mutex_unlock(&connection->server->mutex);
  loom_serve_http_connection_close(connection);
}

void loom_serve_http_connection_abort(
    loom_serve_http_connection_t* connection) {
  iree_slim_mutex_lock(&connection->server->mutex);
  connection->flags &= ~HTTP_CONNECTION_CLAIMED;
  connection->flags |= HTTP_CONNECTION_FINISHED;
  iree_slim_mutex_unlock(&connection->server->mutex);
  loom_serve_http_connection_close(connection);
}
