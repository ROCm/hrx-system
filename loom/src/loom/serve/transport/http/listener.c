// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/transport/http/listener.h"

#include <errno.h>

#if defined(IREE_PLATFORM_LINUX)
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#endif  // IREE_PLATFORM_LINUX

#include <errno.h>
#include <stdio.h>
#include <string.h>

#include "iree/async/api.h"
#include "iree/base/threading/mutex.h"
#include "loom/serve/transport/http/receive_cache.h"

enum {
  HTTP_LISTENER_OPERATION = 1u << 0,
  HTTP_LISTENER_STOP = 1u << 1,
  HTTP_LISTENER_CANCEL = 1u << 2,
};

struct loom_serve_http_listener_t {
  // Allocator owning the listener and connection construction resources.
  iree_allocator_t host_allocator;
  // Borrowed HTTP owner, joined after this listener retires.
  loom_serve_http_server_t* server;
  // Retained shared poll runner and proactor, independent of this binding.
  iree_async_proactor_pool_entry_t* entry;
  // Borrowed proactor owned by entry.
  iree_async_proactor_t* proactor;
  // Owned listening socket, unrelated to accepted socket lifetimes.
  iree_async_socket_t* socket;
  // Bound address including any kernel-selected ephemeral port.
  iree_async_address_t address;
  // Exclusively owned filesystem path after successful Unix bind, else empty.
  char path[IREE_ASYNC_ADDRESS_MAX_FORMAT_LENGTH];
  // Idle registered receive storage, retained independently by acquired slots.
  loom_serve_http_receive_cache_t* receive_cache;
  // Per-connection bounded send policy copied during construction.
  iree_net_stream_carrier_options_t send;
  // Immutable browser-origin trust established by the listener binding.
  loom_serve_http_origin_source_t origin_source;
  // Joins publication and final callback accesses with retirement queries.
  iree_slim_mutex_t mutex;
  // Advisory wake for listener pressure and retirement, not model readiness.
  iree_notification_t notification;
  // Admission has closed, either explicitly or on a terminal accept failure.
  bool stopping;
  // Current operation, stop handoff, and cancellation receipt ownership bits.
  uint32_t pending;
  // Owned terminal listener failure, returned by destroy.
  iree_status_t failure;
  // Reused accept operation; cancellation joins before this storage retires.
  iree_async_socket_accept_operation_t accept;
  // Current accept or capacity wait, selected only by this poll owner.
  iree_async_operation_t* operation;
  // One unadmitted peer; further peers remain in the kernel listen backlog.
  struct {
    // Owned CREATED carrier until the server consumes it or the listener stops.
    iree_net_carrier_t* carrier;
    // Exclusive receive slot transferred with the carrier to HTTP ownership.
    loom_serve_http_receive_slot_t* receive_slot;
    // Borrowed capacity timeline and owned listener-local stop timeline.
    iree_async_semaphore_t* semaphores[2];
    // Next capacity generation and one-shot listener stop value (1).
    uint64_t values[2];
    // Reused wait completing on either capacity or this listener's stop.
    iree_async_semaphore_wait_operation_t wait;
  } admission;
  // Poll-owner handoff for cancellation without blocking the caller.
  iree_async_nop_operation_t stop;
  // Independent receipt joining any native cancellation key.
  iree_async_cancel_request_t cancellation;
};

// Accepted sockets inherit these. A peer that closed its end answers the first
// idle probe with a reset; one that died without closing is dropped by the
// kernel once probes or an unacknowledged send go unanswered.
static iree_status_t loom_serve_http_listener_watch_peers(
    iree_async_socket_t* socket) {
#if defined(IREE_PLATFORM_LINUX)
  const int fd = socket->primitive.value.fd;
  const int enable = 1, idle_s = 2, interval_s = 2, probes = 5;
  const unsigned int user_timeout_ms = 12000;
  if (setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &enable, sizeof(enable)) < 0 ||
      setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle_s, sizeof(idle_s)) < 0 ||
      setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &interval_s,
                 sizeof(interval_s)) < 0 ||
      setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &probes, sizeof(probes)) < 0 ||
      setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &user_timeout_ms,
                 sizeof(user_timeout_ms)) < 0) {
    return iree_make_status(iree_status_code_from_errno(errno),
                            "configuring TCP keepalive on the listener");
  }
#endif  // IREE_PLATFORM_LINUX
  return iree_ok_status();
}

static iree_status_t loom_serve_http_listener_create_carrier(
    loom_serve_http_listener_t* listener, iree_async_socket_t* socket) {
  IREE_TRACE_ZONE_BEGIN(z0);
  loom_serve_http_receive_slot_t* slot = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0, loom_serve_http_receive_cache_acquire(
                                            listener->receive_cache, &slot));
  iree_status_t status = iree_net_stream_carrier_create(
      listener->proactor, socket, loom_serve_http_receive_slot_buffers(slot),
      &listener->send, listener->host_allocator, &listener->admission.carrier);
  if (iree_status_is_ok(status)) {
    listener->admission.receive_slot = slot;
  } else {
    loom_serve_http_receive_slot_recycle(slot);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void loom_serve_http_listener_recycle_receive_slot(void* user_data) {
  loom_serve_http_receive_slot_recycle(user_data);
}

static void loom_serve_http_listener_cancel_retired(void* user_data) {
  loom_serve_http_listener_t* listener = user_data;
  iree_slim_mutex_lock(&listener->mutex);
  listener->pending &= ~HTTP_LISTENER_CANCEL;
  iree_notification_post(&listener->notification, IREE_ALL_WAITERS);
  iree_slim_mutex_unlock(&listener->mutex);
}

static void loom_serve_http_listener_completed(
    void* user_data, iree_async_operation_t* operation, iree_status_t status,
    iree_async_completion_flags_t flags) {
  loom_serve_http_listener_t* listener = user_data;
  iree_slim_mutex_lock(&listener->mutex);
  const bool admit =
      !listener->stopping && iree_status_is_ok(status) &&
      !iree_any_bit_set(flags, IREE_ASYNC_COMPLETION_FLAG_CANCELLED);
  iree_slim_mutex_unlock(&listener->mutex);
  if (operation == &listener->accept.base) {
    if (admit) {
      iree_status_t peer_status = loom_serve_http_listener_create_carrier(
          listener, listener->accept.accepted_socket);
      if (!iree_status_is_ok(peer_status)) {
        loom_serve_http_server_record_error(listener->server, peer_status);
        iree_status_free(peer_status);
      }
    }
    iree_async_socket_release(listener->accept.accepted_socket);
    listener->accept.accepted_socket = NULL;
  }
  if (admit && listener->admission.carrier &&
      loom_serve_http_server_try_accept(
          listener->server, listener->admission.carrier,
          listener->origin_source,
          (loom_serve_http_connection_release_callback_t){
              loom_serve_http_listener_recycle_receive_slot,
              listener->admission.receive_slot},
          &listener->admission.values[0])) {
    listener->admission.carrier = NULL;
    listener->admission.receive_slot = NULL;
  }

  iree_slim_mutex_lock(&listener->mutex);
  if (iree_status_is_ok(status) && !listener->stopping) {
    // Pressure parks this listener instead of accepting and resetting peers.
    // Capacity waits complete through their private stop edge; socket accepts
    // retain their native cancellation receipt.
    if (listener->admission.carrier) {
      iree_async_semaphore_wait_operation_t* wait = &listener->admission.wait;
      listener->operation = &wait->base;
      iree_async_operation_initialize(
          &wait->base, IREE_ASYNC_OPERATION_TYPE_SEMAPHORE_WAIT,
          IREE_ASYNC_OPERATION_FLAG_CANCELLATION_IS_SUCCESS,
          loom_serve_http_listener_completed, listener);
      wait->semaphores = listener->admission.semaphores;
      wait->values = listener->admission.values;
      wait->count = 2;
      wait->mode = IREE_ASYNC_WAIT_MODE_ANY;
    } else {
      listener->operation = &listener->accept.base;
      iree_async_operation_initialize(
          listener->operation, IREE_ASYNC_OPERATION_TYPE_SOCKET_ACCEPT,
          IREE_ASYNC_OPERATION_FLAG_CANCELLATION_IS_SUCCESS,
          loom_serve_http_listener_completed, listener);
    }
    status =
        iree_async_proactor_submit_one(listener->proactor, listener->operation);
  } else {
    listener->pending &= ~HTTP_LISTENER_OPERATION;
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_http_server_record_error(listener->server, status);
    listener->failure = iree_status_join(listener->failure, status);
    listener->stopping = true;
    listener->pending &= ~HTTP_LISTENER_OPERATION;
  }
  if (!iree_any_bit_set(listener->pending, HTTP_LISTENER_OPERATION)) {
    // This carrier was never activated or transferred to the HTTP owner.
    iree_net_carrier_release(listener->admission.carrier);
    listener->admission.carrier = NULL;
    loom_serve_http_receive_slot_recycle(listener->admission.receive_slot);
    listener->admission.receive_slot = NULL;
  }
  const bool cancel_pending =
      iree_any_bit_set(listener->pending, HTTP_LISTENER_CANCEL);
  iree_notification_post(&listener->notification, IREE_ALL_WAITERS);
  iree_slim_mutex_unlock(&listener->mutex);
  if (cancel_pending) {
    // The receipt can release the last borrowed access; nothing follows it.
    iree_async_proactor_cancel_request_target_retired(listener->proactor,
                                                      &listener->cancellation);
  }
}

static void loom_serve_http_listener_stop_received(
    void* user_data, iree_async_operation_t* operation, iree_status_t status,
    iree_async_completion_flags_t flags) {
  IREE_CHECK_OK(status);
  loom_serve_http_listener_t* listener = user_data;
  iree_slim_mutex_lock(&listener->mutex);
  const bool pending =
      iree_any_bit_set(listener->pending, HTTP_LISTENER_OPERATION);
  const bool capacity_wait =
      pending && listener->operation == &listener->admission.wait.base;
  const bool cancel = pending && !capacity_wait;
  if (cancel) {
    listener->pending |= HTTP_LISTENER_CANCEL;
  }
  iree_slim_mutex_unlock(&listener->mutex);
  if (capacity_wait) {
    // Semaphore waits have no native cancellation receipt. A private stop
    // timeline completes this wait without waking unrelated listeners.
    IREE_CHECK_OK(iree_async_semaphore_signal(listener->admission.semaphores[1],
                                              1, NULL));
  }
  if (cancel) {
    // This poll owner holds one private live operation and an idle receipt.
    IREE_CHECK_OK(iree_async_proactor_request_cancel(
        listener->proactor, listener->operation, &listener->cancellation));
  }
  iree_slim_mutex_lock(&listener->mutex);
  listener->pending &= ~HTTP_LISTENER_STOP;
  iree_notification_post(&listener->notification, IREE_ALL_WAITERS);
  iree_slim_mutex_unlock(&listener->mutex);
}

void loom_serve_http_listener_request_stop(
    loom_serve_http_listener_t* listener) {
  iree_slim_mutex_lock(&listener->mutex);
  const bool submit = !listener->stopping && listener->pending;
  listener->stopping = true;
  if (submit) {
    listener->pending |= HTTP_LISTENER_STOP;
  }
  iree_slim_mutex_unlock(&listener->mutex);
  if (submit) {
    iree_async_operation_initialize(
        &listener->stop.base, IREE_ASYNC_OPERATION_TYPE_NOP,
        IREE_ASYNC_OPERATION_FLAG_NONE, loom_serve_http_listener_stop_received,
        listener);
    IREE_CHECK_OK(iree_async_proactor_submit_one(listener->proactor,
                                                 &listener->stop.base));
  }
}

bool loom_serve_http_listener_is_stopped(loom_serve_http_listener_t* listener) {
  iree_slim_mutex_lock(&listener->mutex);
  const bool stopped = listener->stopping && !listener->pending;
  iree_slim_mutex_unlock(&listener->mutex);
  return stopped;
}

bool loom_serve_http_listener_is_waiting_for_capacity(
    loom_serve_http_listener_t* listener) {
  iree_slim_mutex_lock(&listener->mutex);
  const bool waiting =
      !listener->stopping &&
      iree_any_bit_set(listener->pending, HTTP_LISTENER_OPERATION) &&
      listener->operation == &listener->admission.wait.base;
  iree_slim_mutex_unlock(&listener->mutex);
  return waiting;
}

iree_notification_t* loom_serve_http_listener_notification(
    loom_serve_http_listener_t* listener) {
  return &listener->notification;
}

static bool loom_serve_http_listener_stopped(void* user_data) {
  return loom_serve_http_listener_is_stopped(user_data);
}

iree_status_t loom_serve_http_listener_free(
    loom_serve_http_listener_t* listener) {
  if (!listener) {
    return iree_ok_status();
  }
  loom_serve_http_listener_request_stop(listener);
  iree_notification_await(&listener->notification,
                          loom_serve_http_listener_stopped, listener,
                          iree_infinite_timeout());
  iree_async_socket_release(listener->socket);
  loom_serve_http_receive_cache_release(listener->receive_cache);
  iree_async_semaphore_release(listener->admission.semaphores[1]);
  iree_status_t status = listener->failure;
  if (listener->path[0] && remove(listener->path) != 0) {
    status = iree_status_join(
        status,
        iree_make_status(iree_status_code_from_errno(errno),
                         "removing Unix listener path '%s'", listener->path));
  }
  iree_async_proactor_pool_entry_release(listener->entry);
  iree_notification_deinitialize(&listener->notification);
  iree_slim_mutex_deinitialize(&listener->mutex);
  iree_allocator_free(listener->host_allocator, listener);
  return status;
}

loom_serve_http_listener_options_t loom_serve_http_listener_options_default(
    void) {
  loom_serve_http_listener_options_t options = {
      .address = IREE_SV("127.0.0.1:8080"),
      .backlog = 64,
      .receive_buffer_size = 16384,
      .receive_buffer_count = 4,
      .send = iree_net_stream_carrier_options_default(),
  };
  options.send.max_send_operations = 8;
  return options;
}

iree_status_t loom_serve_http_listener_allocate(
    loom_serve_http_server_t* server,
    const loom_serve_http_listener_options_t* options,
    iree_allocator_t host_allocator,
    loom_serve_http_listener_t** out_listener) {
  *out_listener = NULL;
  if (options->backlog < 1 || !options->receive_buffer_size ||
      !iree_host_size_is_power_of_two(options->receive_buffer_count) ||
      !options->send.max_send_operations ||
      options->send.max_send_operations == UINT32_MAX) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid listener backlog or carrier budgets");
  }
  iree_async_address_t address;
  IREE_RETURN_IF_ERROR(
      iree_async_address_from_string(options->address, &address));
  const bool is_unix =
      iree_string_view_starts_with(options->address, IREE_SV("unix:"));
  const iree_async_socket_type_t socket_type =
      is_unix                           ? IREE_ASYNC_SOCKET_TYPE_UNIX_STREAM
      : options->address.data[0] == '[' ? IREE_ASYNC_SOCKET_TYPE_TCP6
                                        : IREE_ASYNC_SOCKET_TYPE_TCP;
  loom_serve_http_listener_t* listener = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, sizeof(*listener),
                                             (void**)&listener));
  listener->host_allocator = host_allocator;
  listener->server = server;
  listener->origin_source =
      is_unix ? LOOM_SERVE_HTTP_ORIGIN_RELAY : LOOM_SERVE_HTTP_ORIGIN_DIRECT;
  listener->admission.semaphores[0] =
      loom_serve_http_server_capacity_semaphore(server);
  listener->admission.values[1] = 1;
  listener->send = options->send;
  iree_slim_mutex_initialize(&listener->mutex);
  iree_notification_initialize(&listener->notification);
  iree_async_cancel_request_initialize(
      (iree_async_cancel_callback_t){loom_serve_http_listener_cancel_retired,
                                     listener},
      &listener->cancellation);
  iree_status_t status = iree_async_proactor_pool_acquire(
      loom_serve_http_server_proactor_pool(server), options->proactor_index,
      &listener->entry);
  if (iree_status_is_ok(status)) {
    listener->proactor =
        iree_async_proactor_pool_entry_proactor(listener->entry);
    status = loom_serve_http_receive_cache_create(
        listener->entry, options->receive_buffer_size,
        options->receive_buffer_count, host_allocator,
        &listener->receive_cache);
  }
  if (iree_status_is_ok(status)) {
    status =
        iree_async_semaphore_create(listener->proactor, 0, 0, host_allocator,
                                    &listener->admission.semaphores[1]);
  }
  if (iree_status_is_ok(status)) {
    status = iree_async_socket_create(
        listener->proactor, socket_type,
        is_unix ? IREE_ASYNC_SOCKET_OPTION_NONE
                : IREE_ASYNC_SOCKET_OPTION_REUSE_ADDR |
                      IREE_ASYNC_SOCKET_OPTION_NO_DELAY,
        &listener->socket);
  }
  if (iree_status_is_ok(status) && !is_unix) {
    status = loom_serve_http_listener_watch_peers(listener->socket);
  }
  if (iree_status_is_ok(status)) {
    status = iree_async_socket_bind(listener->socket, &address);
    if (iree_status_is_ok(status) && is_unix &&
        options->address.data[5] != '@') {
      const iree_string_view_t path =
          iree_string_view_substr(options->address, 5, IREE_HOST_SIZE_MAX);
      memcpy(listener->path, path.data, path.size);
      listener->path[path.size] = 0;
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_async_socket_listen(listener->socket, options->backlog);
  }
  if (iree_status_is_ok(status)) {
    status = iree_async_socket_query_local_address(listener->socket,
                                                   &listener->address);
  }
  if (iree_status_is_ok(status)) {
    iree_async_operation_initialize(
        &listener->accept.base, IREE_ASYNC_OPERATION_TYPE_SOCKET_ACCEPT,
        IREE_ASYNC_OPERATION_FLAG_CANCELLATION_IS_SUCCESS,
        loom_serve_http_listener_completed, listener);
    listener->accept.listen_socket = listener->socket;
    listener->operation = &listener->accept.base;
    listener->pending |= HTTP_LISTENER_OPERATION;
    status = iree_async_proactor_submit_one(listener->proactor,
                                            &listener->accept.base);
    if (!iree_status_is_ok(status)) {
      listener->pending &= ~HTTP_LISTENER_OPERATION;
    }
  }
  if (iree_status_is_ok(status)) {
    *out_listener = listener;
  } else {
    status = iree_status_join(status, loom_serve_http_listener_free(listener));
  }
  return status;
}

const iree_async_address_t* loom_serve_http_listener_address(
    const loom_serve_http_listener_t* listener) {
  return &listener->address;
}
