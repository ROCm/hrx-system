// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tools/loom-router/router.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "iree/base/threading/mutex.h"
#include "iree/base/threading/notification.h"
#include "iree/base/threading/thread.h"
#include "loom/serve/server/http/response.h"
#include "loom/tools/loom-router/affinity.h"
#include "loom/tools/loom-router/client.h"
#include "loom/tools/loom-router/policy.h"
#include "loom/util/json.h"
#include "loom/util/stream.h"

#define LOOM_ROUTER_REFUSAL_BODY_CAPACITY (1024 * 1024)
#define LOOM_ROUTER_STATUS_BODY_CAPACITY (16 * 1024 * 1024)

typedef struct loom_router_instance_t {
  const loom_router_instance_configuration_t* configuration;
  // Requests the router has in flight here, including streaming relays.
  iree_host_size_t inflight;
  // Estimated prompt tokens of those requests.
  int64_t tokens;
  uint64_t requests;
  uint64_t errors;
  uint64_t refusals;
  // Placement skips the instance until this time after a failure.
  iree_time_t down_until;
  // Advanced when a probe starts. A request ending in the epoch it began in
  // was never seen by a report.
  uint64_t epoch;
  // Requests begun since the latest probe started and still in flight.
  iree_host_size_t unreported;
  // A probe has completed, and whether the latest one succeeded.
  bool probed;
  bool reachable;
  iree_time_t probe_time;
  // Latest successful report; empty when unreachable.
  loom_router_status_report_t report;
} loom_router_instance_t;

typedef struct loom_router_job_t {
  loom_serve_http_claim_t* claim;
} loom_router_job_t;

typedef struct loom_router_worker_t {
  loom_router_t* router;
  iree_thread_t* thread;
  // Instance request head, or response formatting scratch.
  iree_string_builder_t head;
  iree_string_builder_t model;
  // Affinity keys of the current request; empty when absent.
  iree_string_builder_t conversation;
  iree_string_builder_t session;
  iree_string_builder_t checkpoint;
  // Response owner of the current request: its claim until a body stream
  // starts, then the stream.
  loom_serve_http_claim_t* claim;
  loom_serve_http_stream_t* stream;
  // Fields of a response head being relayed, borrowing the instance's head or
  // |refusal_fields|.
  iree_host_size_t field_count;
  iree_string_pair_t fields[LOOM_ROUTER_CLIENT_HEADER_CAPACITY];
  // Last refusal, relayed if every instance refuses: its status, its content
  // type and field bytes in |refusal_fields| and its body in |refusal|.
  loom_serve_http_status_t refusal_status;
  iree_host_size_t refusal_content_type_length;
  iree_string_builder_t refusal_fields;
  iree_string_builder_t refusal;
  iree_string_builder_t failures;
  iree_host_size_t* order;
  loom_router_instance_view_t* views;
  char body[LOOM_ROUTER_CLIENT_BUFFER_SIZE];
  loom_router_client_t client;
} loom_router_worker_t;

struct loom_router_t {
  iree_allocator_t host_allocator;
  const loom_router_configuration_t* configuration;
  loom_serve_http_server_t* server;
  // Serializes claim and stream operations with take_request, which writes to
  // claimed connections whose peer has half-closed.
  iree_slim_mutex_t transport_mutex;
  // Protects instances, affinity, jobs and stopping.
  iree_slim_mutex_t mutex;
  // Wakes workers for jobs and the prober for shutdown.
  iree_notification_t notification;
  loom_router_affinity_t* affinity;
  loom_router_instance_t* instances;
  // Claimed requests awaiting a worker; a ring of connection capacity.
  loom_router_job_t* jobs;
  iree_host_size_t job_head;
  iree_host_size_t job_count;
  bool stopping;
  // The read end becomes readable on stop, cancelling instance socket waits.
  int cancel_pipe[2];
  // Serializes probes, which share one client and body buffer.
  iree_slim_mutex_t probe_mutex;
  loom_router_client_t* probe_client;
  iree_string_builder_t probe_body;
  iree_host_size_t worker_count;
  loom_router_worker_t** workers;
  iree_thread_t* prober;
};

typedef enum loom_router_checkpoint_action_e {
  LOOM_ROUTER_CHECKPOINT_NONE = 0,
  LOOM_ROUTER_CHECKPOINT_CREATE,
  LOOM_ROUTER_CHECKPOINT_RELEASE,
} loom_router_checkpoint_action_t;

typedef struct loom_router_route_t {
  int64_t tokens;
  bool head_request;
  // State only its holder can serve; empty when none.
  iree_string_view_t pinned_key;
  loom_router_checkpoint_action_t checkpoint_action;
} loom_router_route_t;

static bool loom_router_is_stopping(loom_router_t* router) {
  iree_slim_mutex_lock(&router->mutex);
  const bool stopping = router->stopping;
  iree_slim_mutex_unlock(&router->mutex);
  return stopping;
}

static void loom_router_record_error(loom_router_t* router,
                                     iree_status_t status) {
  if (!iree_status_is_ok(status)) {
    loom_serve_http_server_record_error(router->server, status);
    iree_status_free(status);
  }
}

static bool loom_router_hop_by_hop(iree_string_view_t name) {
  static const char* const names[] = {
      "Connection",
      "Keep-Alive",
      "Transfer-Encoding",
      "TE",
      "Trailer",
      "Upgrade",
      "Proxy-Authenticate",
      "Proxy-Authorization",
      "Content-Length",
  };
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(names); ++i) {
    if (iree_string_view_equal_case(name, iree_make_cstring_view(names[i]))) {
      return true;
    }
  }
  return false;
}

static bool loom_router_instance_healthy(const loom_router_instance_t* instance,
                                         iree_time_t now) {
  return now >= instance->down_until &&
         (!instance->probed || instance->reachable);
}

static const loom_router_model_report_t* loom_router_reported_model(
    const loom_router_instance_t* instance, iree_string_view_t model) {
  for (iree_host_size_t i = 0; i < instance->report.model_count; ++i) {
    if (iree_string_view_equal(instance->report.models[i].id, model)) {
      return &instance->report.models[i];
    }
  }
  return NULL;
}

static void loom_router_view(const loom_router_instance_t* instance,
                             iree_string_view_t model, iree_time_t now,
                             loom_router_instance_view_t* out_view) {
  const loom_router_instance_configuration_t* configuration =
      instance->configuration;
  *out_view = (loom_router_instance_view_t){
      .pending = instance->reachable
                     ? instance->report.pending + instance->unreported
                     : instance->inflight,
      .tokens = instance->tokens,
      .weight = configuration->weight,
      .healthy = loom_router_instance_healthy(instance, now),
      .eligible = true,
  };
  if (!model.size) {
    return;
  }
  const loom_router_model_report_t* reported =
      instance->reachable ? loom_router_reported_model(instance, model) : NULL;
  if (configuration->models.count) {
    out_view->eligible = false;
    for (iree_host_size_t i = 0; i < configuration->models.count; ++i) {
      out_view->eligible |=
          iree_string_view_equal(configuration->models.values[i], model);
    }
  } else if (instance->reachable) {
    out_view->eligible = reported != NULL;
  }
  if (instance->reachable) {
    out_view->healthy &= reported && reported->ready;
  }
}

static iree_status_t loom_router_append_key(iree_string_builder_t* builder,
                                            const char* prefix,
                                            iree_string_view_t value) {
  iree_string_builder_reset(builder);
  if (!value.size) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, prefix));
  return iree_string_builder_append_string(builder, value);
}

static iree_status_t loom_router_classify(
    loom_router_worker_t* worker, const loom_serve_http_request_t* request,
    loom_router_route_t* out_route) {
  *out_route = (loom_router_route_t){
      .head_request = iree_string_view_equal(request->method, IREE_SV("HEAD")),
  };
  IREE_RETURN_IF_ERROR(loom_router_body_model(
      loom_serve_http_request_body_text(request), &worker->model));
  iree_string_view_t value;
  if (!iree_string_builder_size(&worker->model) &&
      loom_serve_http_request_lookup_header(request, IREE_SV("X-Loom-Model"),
                                            &value)) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_string(&worker->model, value));
  }
  const bool post = iree_string_view_equal(request->method, IREE_SV("POST"));
  iree_string_builder_reset(&worker->conversation);
  if (post &&
      iree_string_view_equal(request->path, IREE_SV("/v1/chat/completions"))) {
    loom_serve_http_request_lookup_header(request, IREE_SV("X-Session-Id"),
                                          &value);
    IREE_RETURN_IF_ERROR(loom_router_chat_identity(
        loom_serve_http_request_body_text(request), value,
        &worker->conversation, &out_route->tokens));
  }
  loom_serve_http_request_lookup_header(request, IREE_SV("X-Loom-Session"),
                                        &value);
  IREE_RETURN_IF_ERROR(
      loom_router_append_key(&worker->session, "session:", value));
  iree_string_view_t name = request->path;
  if (iree_string_view_consume_prefix(&name, IREE_SV("/v1/checkpoints/"))) {
    const bool suspend =
        iree_string_view_consume_suffix(&name, IREE_SV("/suspend"));
    IREE_RETURN_IF_ERROR(
        loom_router_append_key(&worker->checkpoint, "checkpoint:", name));
    if (post && !suspend) {
      out_route->checkpoint_action = LOOM_ROUTER_CHECKPOINT_CREATE;
      out_route->pinned_key = iree_string_builder_view(&worker->session);
      return iree_ok_status();
    }
    if (iree_string_view_equal(request->method, IREE_SV("DELETE"))) {
      out_route->checkpoint_action = LOOM_ROUTER_CHECKPOINT_RELEASE;
    }
  } else {
    loom_serve_http_request_lookup_header(request, IREE_SV("X-Loom-Checkpoint"),
                                          &value);
    IREE_RETURN_IF_ERROR(
        loom_router_append_key(&worker->checkpoint, "checkpoint:", value));
  }
  out_route->pinned_key = iree_string_builder_view(&worker->checkpoint);
  return iree_ok_status();
}

// Fills the worker's order; zero means no instance serves the model.
static iree_host_size_t loom_router_plan(loom_router_worker_t* worker,
                                         const loom_router_route_t* route) {
  loom_router_t* router = worker->router;
  const iree_host_size_t count = router->configuration->instance_count;
  const iree_string_view_t model = iree_string_builder_view(&worker->model);
  const iree_time_t now = iree_time_now();
  iree_slim_mutex_lock(&router->mutex);
  bool any_eligible = false;
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_router_view(&router->instances[i], model, now, &worker->views[i]);
    any_eligible |= worker->views[i].eligible;
  }
  iree_host_size_t length = 0;
  iree_host_size_t holder = LOOM_ROUTER_NO_HOME;
  if (!any_eligible) {
    length = 0;
  } else if (route->pinned_key.size &&
             loom_router_affinity_lookup(router->affinity, route->pinned_key,
                                         &holder)) {
    worker->order[0] = holder;
    length = 1;
  } else {
    iree_host_size_t home = LOOM_ROUTER_NO_HOME;
    bool movable = false;
    if (!iree_string_builder_size(&worker->session) ||
        !loom_router_affinity_lookup(router->affinity,
                                     iree_string_builder_view(&worker->session),
                                     &home)) {
      movable = true;
      if (iree_string_builder_size(&worker->conversation)) {
        loom_router_affinity_lookup(
            router->affinity, iree_string_builder_view(&worker->conversation),
            &home);
      }
    }
    const loom_router_placement_t placement =
        loom_router_place(&router->configuration->policy, worker->views, count,
                          home, route->tokens, movable);
    length = loom_router_fallback_order(&router->configuration->policy,
                                        worker->views, count, placement.index,
                                        worker->order);
  }
  iree_slim_mutex_unlock(&router->mutex);
  return length;
}

static uint64_t loom_router_begin(loom_router_t* router, iree_host_size_t index,
                                  int64_t tokens) {
  iree_slim_mutex_lock(&router->mutex);
  loom_router_instance_t* instance = &router->instances[index];
  ++instance->inflight;
  instance->tokens += tokens;
  ++instance->requests;
  ++instance->unreported;
  const uint64_t epoch = instance->epoch;
  iree_slim_mutex_unlock(&router->mutex);
  return epoch;
}

static void loom_router_end(loom_router_t* router, iree_host_size_t index,
                            int64_t tokens, uint64_t epoch) {
  iree_slim_mutex_lock(&router->mutex);
  loom_router_instance_t* instance = &router->instances[index];
  --instance->inflight;
  instance->tokens -= tokens;
  if (epoch == instance->epoch && instance->unreported) {
    --instance->unreported;
  }
  iree_slim_mutex_unlock(&router->mutex);
}

static void loom_router_record_failure(loom_router_t* router,
                                       iree_host_size_t index) {
  iree_slim_mutex_lock(&router->mutex);
  loom_router_instance_t* instance = &router->instances[index];
  ++instance->errors;
  instance->down_until = iree_time_now() + router->configuration->cooloff;
  iree_slim_mutex_unlock(&router->mutex);
}

static void loom_router_record_served(loom_router_worker_t* worker,
                                      const loom_router_route_t* route,
                                      iree_host_size_t index, int status_code) {
  loom_router_t* router = worker->router;
  iree_status_t status = iree_ok_status();
  iree_slim_mutex_lock(&router->mutex);
  router->instances[index].down_until = 0;
  const iree_string_builder_t* keys[] = {&worker->conversation,
                                         &worker->session};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(keys); ++i) {
    if (iree_string_builder_size(keys[i]) && iree_status_is_ok(status)) {
      status = loom_router_affinity_insert(
          router->affinity, iree_string_builder_view(keys[i]), index);
    }
  }
  const iree_string_view_t checkpoint =
      iree_string_builder_view(&worker->checkpoint);
  const bool succeeded = status_code >= 200 && status_code < 300;
  if (succeeded && checkpoint.size && iree_status_is_ok(status)) {
    if (route->checkpoint_action == LOOM_ROUTER_CHECKPOINT_CREATE) {
      status = loom_router_affinity_insert(router->affinity, checkpoint, index);
    } else if (route->checkpoint_action == LOOM_ROUTER_CHECKPOINT_RELEASE) {
      loom_router_affinity_remove(router->affinity, checkpoint);
    }
  }
  iree_slim_mutex_unlock(&router->mutex);
  loom_router_record_error(router, status);
}

static bool loom_router_response_status(int code,
                                        loom_serve_http_status_t* out_status) {
  static const loom_serve_http_status_t statuses[] = {
      LOOM_SERVE_HTTP_STATUS_OK,
      LOOM_SERVE_HTTP_STATUS_CREATED,
      LOOM_SERVE_HTTP_STATUS_ACCEPTED,
      LOOM_SERVE_HTTP_STATUS_FOUND,
      LOOM_SERVE_HTTP_STATUS_NOT_MODIFIED,
      LOOM_SERVE_HTTP_STATUS_BAD_REQUEST,
      LOOM_SERVE_HTTP_STATUS_FORBIDDEN,
      LOOM_SERVE_HTTP_STATUS_NOT_FOUND,
      LOOM_SERVE_HTTP_STATUS_METHOD_NOT_ALLOWED,
      LOOM_SERVE_HTTP_STATUS_NOT_ACCEPTABLE,
      LOOM_SERVE_HTTP_STATUS_CONFLICT,
      LOOM_SERVE_HTTP_STATUS_GONE,
      LOOM_SERVE_HTTP_STATUS_CONTENT_TOO_LARGE,
      LOOM_SERVE_HTTP_STATUS_UNSUPPORTED_MEDIA_TYPE,
      LOOM_SERVE_HTTP_STATUS_UNPROCESSABLE_ENTITY,
      LOOM_SERVE_HTTP_STATUS_TOO_MANY_REQUESTS,
      LOOM_SERVE_HTTP_STATUS_INTERNAL_SERVER_ERROR,
      LOOM_SERVE_HTTP_STATUS_NOT_IMPLEMENTED,
      LOOM_SERVE_HTTP_STATUS_BAD_GATEWAY,
      LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
  };
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(statuses); ++i) {
    if (code == (int)statuses[i]) {
      *out_status = statuses[i];
      return true;
    }
  }
  return false;
}

static bool loom_router_response_open(const loom_router_worker_t* worker) {
  return worker->stream ? loom_serve_http_stream_is_open(worker->stream)
                        : worker->claim &&
                              loom_serve_http_claim_is_open(worker->claim);
}

// Ends the current response: finishes a started stream when |complete|, and
// otherwise abandons whichever of the claim or stream still owns it.
static void loom_router_response_end(loom_router_worker_t* worker,
                                     bool complete) {
  loom_router_t* router = worker->router;
  iree_slim_mutex_lock(&router->transport_mutex);
  if (worker->stream) {
    if (complete) {
      loom_serve_http_stream_finish(worker->stream);
    } else {
      loom_serve_http_stream_abort(worker->stream);
    }
  } else if (worker->claim) {
    loom_serve_http_claim_abort(worker->claim);
  }
  iree_slim_mutex_unlock(&router->transport_mutex);
  worker->stream = NULL;
  worker->claim = NULL;
}

// Replies once with a complete response, consuming the claim.
static iree_status_t loom_router_reply(
    loom_router_worker_t* worker, const loom_serve_http_response_head_t* head,
    iree_string_view_t body) {
  loom_router_t* router = worker->router;
  bool delivered = false;
  iree_slim_mutex_lock(&router->transport_mutex);
  iree_status_t status =
      loom_serve_http_response_send(worker->claim, head, body, &delivered);
  iree_slim_mutex_unlock(&router->transport_mutex);
  worker->claim = NULL;
  return status;
}

static iree_status_t loom_router_reject(loom_router_worker_t* worker,
                                        loom_serve_http_status_t status,
                                        iree_string_view_t message) {
  loom_router_t* router = worker->router;
  iree_slim_mutex_lock(&router->transport_mutex);
  iree_status_t result = loom_serve_http_response_reject(
      worker->claim, status, message, &worker->head);
  iree_slim_mutex_unlock(&router->transport_mutex);
  worker->claim = NULL;
  return result;
}

static iree_status_t loom_router_error(loom_router_worker_t* worker,
                                       iree_status_t failure) {
  loom_router_t* router = worker->router;
  iree_slim_mutex_lock(&router->transport_mutex);
  iree_status_t result = loom_serve_http_response_error(
      router->server, worker->claim, failure, &worker->head);
  iree_slim_mutex_unlock(&router->transport_mutex);
  worker->claim = NULL;
  return result;
}

static bool loom_router_client_alive(void* user_data) {
  return loom_router_response_open(user_data);
}

typedef struct loom_router_send_wait_t {
  loom_router_worker_t* worker;
  // Head of a stream the claim has not started yet; NULL once it has.
  const loom_serve_http_response_head_t* head;
  iree_host_size_t length;
} loom_router_send_wait_t;

static bool loom_router_send_ready(void* user_data) {
  loom_router_send_wait_t* wait = user_data;
  loom_router_worker_t* worker = wait->worker;
  loom_router_t* router = worker->router;
  if (loom_router_is_stopping(router)) {
    return true;
  }
  iree_slim_mutex_lock(&router->transport_mutex);
  const bool ready =
      !loom_router_response_open(worker) ||
      (worker->stream ? loom_serve_http_stream_can_send(worker->stream,
                                                        wait->length)
                      : loom_serve_http_claim_can_start_stream(
                            worker->claim, wait->head, wait->length));
  iree_slim_mutex_unlock(&router->transport_mutex);
  return ready;
}

// Sends |bytes| on the response's body stream, first starting it with |head|
// while the claim still owns the response.
static iree_status_t loom_router_send(
    loom_router_worker_t* worker, const loom_serve_http_response_head_t* head,
    iree_string_view_t bytes) {
  loom_router_t* router = worker->router;
  const loom_serve_http_packet_t packet =
      loom_serve_http_packet_from_bytes(bytes);
  for (;;) {
    loom_router_send_wait_t wait = {worker, head, bytes.size};
    if (!iree_notification_await(
            loom_serve_http_server_notification(router->server),
            loom_router_send_ready, &wait,
            iree_make_timeout_ns(router->configuration->timeout))) {
      return iree_make_status(IREE_STATUS_DEADLINE_EXCEEDED,
                              "client accepted no output within the timeout");
    }
    if (loom_router_is_stopping(router)) {
      return iree_make_status(IREE_STATUS_CANCELLED, "router is stopping");
    }
    loom_serve_transport_delivery_t delivery =
        LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED;
    iree_status_t status = iree_ok_status();
    iree_slim_mutex_lock(&router->transport_mutex);
    if (!loom_router_response_open(worker)) {
    } else if (worker->stream) {
      status = loom_serve_http_stream_send(worker->stream, &packet, &delivery);
    } else {
      loom_serve_http_stream_t* stream = NULL;
      status = loom_serve_http_claim_start_body_stream(
          worker->claim, head, bytes.size ? &packet : NULL, &stream,
          &delivery);
      if (iree_status_is_ok(status) &&
          delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED) {
        worker->claim = NULL;
        worker->stream = stream;
      }
    }
    iree_slim_mutex_unlock(&router->transport_mutex);
    IREE_RETURN_IF_ERROR(status);
    if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED) {
      return iree_ok_status();
    }
    if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED) {
      return iree_make_status(IREE_STATUS_CANCELLED, "client disconnected");
    }
  }
}

// Builds a response head from the instance's, borrowing its header views.
static loom_serve_http_response_head_t loom_router_response_head(
    loom_router_worker_t* worker, loom_serve_http_status_t status) {
  loom_router_client_t* client = &worker->client;
  loom_serve_http_response_head_t head = {.status = status};
  worker->field_count = 0;
  for (iree_host_size_t i = 0; i < client->header_count; ++i) {
    const iree_string_pair_t* header = &client->headers[i];
    if (iree_string_view_equal_case(header->key, IREE_SV("Content-Type"))) {
      head.content_type = header->value;
    } else if (!loom_router_hop_by_hop(header->key)) {
      worker->fields[worker->field_count++] = *header;
    }
  }
  head.fields =
      (iree_string_pair_list_t){worker->field_count, worker->fields};
  return head;
}

static iree_status_t loom_router_relay(loom_router_worker_t* worker,
                                       loom_serve_http_status_t status) {
  loom_router_client_t* client = &worker->client;
  const loom_serve_http_response_head_t head =
      loom_router_response_head(worker, status);
  if (status == LOOM_SERVE_HTTP_STATUS_NOT_MODIFIED) {
    return loom_router_reply(worker, &head, iree_string_view_empty());
  }
  IREE_RETURN_IF_ERROR(loom_router_send(worker, &head, iree_string_view_empty()));
  for (;;) {
    iree_host_size_t count = 0;
    IREE_RETURN_IF_ERROR(loom_router_client_read(client, worker->body,
                                                 sizeof(worker->body), &count));
    if (!count) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(
        loom_router_send(worker, NULL, iree_make_string_view(worker->body, count)));
  }
}

static iree_status_t loom_router_capture_refusal(
    loom_router_worker_t* worker, loom_serve_http_status_t status) {
  loom_router_client_t* client = &worker->client;
  iree_string_builder_t* fields = &worker->refusal_fields;
  iree_string_builder_t* body = &worker->refusal;
  iree_string_builder_reset(fields);
  iree_string_builder_reset(body);
  const loom_serve_http_response_head_t head =
      loom_router_response_head(worker, status);
  worker->refusal_status = status;
  worker->refusal_content_type_length = head.content_type.size;
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_string(fields, head.content_type));
  for (iree_host_size_t i = 0; i < worker->field_count; ++i) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_string(fields, worker->fields[i].key));
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_string(fields, worker->fields[i].value));
    worker->fields[i].key.data = NULL;
    worker->fields[i].value.data = NULL;
  }
  for (;;) {
    iree_host_size_t count = 0;
    IREE_RETURN_IF_ERROR(loom_router_client_read(client, worker->body,
                                                 sizeof(worker->body), &count));
    if (!count) {
      return iree_ok_status();
    }
    if (iree_string_builder_size(body) + count >
        LOOM_ROUTER_REFUSAL_BODY_CAPACITY) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "refusal body exceeds %d bytes",
                              LOOM_ROUTER_REFUSAL_BODY_CAPACITY);
    }
    IREE_RETURN_IF_ERROR(iree_string_builder_append_string(
        body, iree_make_string_view(worker->body, count)));
  }
}

// Relays the captured refusal. Its fields are rebuilt over the refusal storage,
// which no longer grows.
static iree_status_t loom_router_reply_refusal(loom_router_worker_t* worker) {
  const char* cursor = iree_string_builder_buffer(&worker->refusal_fields);
  loom_serve_http_response_head_t head = {
      .status = worker->refusal_status,
      .content_type = iree_make_string_view(
          cursor, worker->refusal_content_type_length),
      .fields = {worker->field_count, worker->fields},
  };
  cursor += worker->refusal_content_type_length;
  for (iree_host_size_t i = 0; i < worker->field_count; ++i) {
    worker->fields[i].key.data = cursor;
    cursor += worker->fields[i].key.size;
    worker->fields[i].value.data = cursor;
    cursor += worker->fields[i].value.size;
  }
  return loom_router_reply(worker, &head,
                           iree_string_builder_view(&worker->refusal));
}

static iree_status_t loom_router_format_request(
    loom_router_worker_t* worker, const loom_router_instance_t* instance,
    const loom_serve_http_request_t* request) {
  iree_string_builder_t* head = &worker->head;
  iree_string_builder_reset(head);
  const iree_string_view_t address = instance->configuration->address_text;
  const iree_string_view_t host =
      iree_string_view_starts_with(address, IREE_SV("unix:"))
          ? IREE_SV("localhost")
          : address;
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      head, "%.*s %.*s HTTP/1.1\r\nHost: %.*s\r\n", (int)request->method.size,
      request->method.data, (int)request->target.size, request->target.data,
      (int)host.size, host.data));
  for (iree_host_size_t i = 0; i < request->headers.count; ++i) {
    const iree_string_pair_t* header = &request->headers.pairs[i];
    if (loom_router_hop_by_hop(header->key) ||
        iree_string_view_equal_case(header->key, IREE_SV("Host")) ||
        iree_string_view_equal_case(header->key, IREE_SV("Expect"))) {
      continue;
    }
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        head, "%.*s: %.*s\r\n", (int)header->key.size, header->key.data,
        (int)header->value.size, header->value.data));
  }
  return iree_string_builder_append_format(
      head, "Content-Length: %zu\r\nConnection: close\r\n\r\n",
      loom_serve_http_request_body_text(request).size);
}

static iree_status_t loom_router_append_failure(
    iree_string_builder_t* failures,
    const loom_router_instance_configuration_t* instance, const char* code,
    iree_string_view_t message) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      failures, "%s%.*s (%.*s): %s",
      iree_string_builder_size(failures) ? "; " : "", (int)instance->name.size,
      instance->name.data, (int)instance->address_text.size,
      instance->address_text.data, code));
  if (message.size) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        failures, ": %.*s", (int)message.size, message.data));
  }
  return iree_ok_status();
}

typedef enum loom_router_attempt_e {
  LOOM_ROUTER_ATTEMPT_FAILED = 0,
  LOOM_ROUTER_ATTEMPT_REFUSED,
  LOOM_ROUTER_ATTEMPT_SERVED,
  LOOM_ROUTER_ATTEMPT_CANCELLED,
} loom_router_attempt_t;

static loom_router_attempt_t loom_router_attempt(
    loom_router_worker_t* worker, const loom_serve_http_request_t* request,
    const loom_router_route_t* route, iree_host_size_t index) {
  loom_router_t* router = worker->router;
  const loom_router_instance_t* instance = &router->instances[index];
  const loom_router_instance_configuration_t* configuration =
      instance->configuration;
  loom_router_client_t* client = &worker->client;
  iree_status_t status = loom_router_format_request(worker, instance, request);
  if (iree_status_is_ok(status)) {
    status =
        loom_router_client_exchange(client, &configuration->address,
                                    iree_string_builder_view(&worker->head),
                                    loom_serve_http_request_body_text(request),
                                    route->head_request);
  }
  if (iree_status_is_cancelled(status)) {
    iree_status_free(status);
    return LOOM_ROUTER_ATTEMPT_CANCELLED;
  }
  if (!iree_status_is_ok(status)) {
    loom_router_record_failure(router, index);
    iree_status_t append = loom_router_append_failure(
        &worker->failures, configuration,
        iree_status_code_string(iree_status_code(status)),
        iree_status_message(status));
    iree_status_free(status);
    loom_router_record_error(router, append);
    return LOOM_ROUTER_ATTEMPT_FAILED;
  }
  const int code = client->status_code;
  loom_serve_http_status_t response_status = LOOM_SERVE_HTTP_STATUS_OK;
  const bool relayable = loom_router_response_status(code, &response_status);
  if (code == 429 || code == 503) {
    iree_slim_mutex_lock(&router->mutex);
    ++router->instances[index].refusals;
    iree_slim_mutex_unlock(&router->mutex);
    status = loom_router_capture_refusal(worker, response_status);
    loom_router_client_close(client);
    if (iree_status_is_ok(status)) {
      return LOOM_ROUTER_ATTEMPT_REFUSED;
    }
    iree_string_builder_reset(&worker->refusal);
    iree_status_t append = loom_router_append_failure(
        &worker->failures, configuration,
        iree_status_code_string(iree_status_code(status)),
        iree_status_message(status));
    loom_router_record_error(router, status);
    loom_router_record_error(router, append);
    return LOOM_ROUTER_ATTEMPT_FAILED;
  }
  if (code >= 500 || !relayable) {
    loom_router_client_close(client);
    if (code >= 500) {
      loom_router_record_failure(router, index);
    }
    char reason[16];
    snprintf(reason, sizeof(reason), "HTTP %d", code);
    loom_router_record_error(
        router, loom_router_append_failure(&worker->failures, configuration,
                                           reason, iree_string_view_empty()));
    return LOOM_ROUTER_ATTEMPT_FAILED;
  }
  loom_router_record_served(worker, route, index, code);
  status = loom_router_relay(worker, response_status);
  loom_router_client_close(client);
  loom_router_response_end(worker, iree_status_is_ok(status));
  loom_router_record_error(router, status);
  return LOOM_ROUTER_ATTEMPT_SERVED;
}

static void loom_router_forward(loom_router_worker_t* worker,
                                const loom_serve_http_request_t* request,
                                const loom_router_route_t* route,
                                iree_host_size_t count) {
  loom_router_t* router = worker->router;
  worker->refusal_status = 0;
  iree_string_builder_reset(&worker->refusal);
  iree_string_builder_reset(&worker->failures);
  for (iree_host_size_t i = 0; i < count; ++i) {
    const iree_host_size_t index = worker->order[i];
    const uint64_t epoch = loom_router_begin(router, index, route->tokens);
    // Resetting the instance connection is how a client that went away cancels
    // its request there, so every wait on the instance watches the client.
    loom_router_client_watch(&worker->client, loom_router_client_alive,
                             worker);
    const loom_router_attempt_t attempt =
        loom_router_attempt(worker, request, route, index);
    loom_router_client_watch(&worker->client, NULL, NULL);
    loom_router_end(router, index, route->tokens, epoch);
    if (attempt == LOOM_ROUTER_ATTEMPT_CANCELLED) {
      loom_router_response_end(worker, false);
      return;
    }
    if (attempt == LOOM_ROUTER_ATTEMPT_SERVED) {
      return;
    }
  }
  if (worker->refusal_status) {
    loom_router_record_error(router, loom_router_reply_refusal(worker));
    return;
  }
  iree_string_builder_t* message = &worker->refusal;
  iree_status_t status = iree_string_builder_append_cstring(
      message, "no instance served the request: ");
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(
        message, iree_string_builder_view(&worker->failures));
  }
  if (iree_status_is_ok(status)) {
    status = loom_router_reject(worker, LOOM_SERVE_HTTP_STATUS_BAD_GATEWAY,
                                iree_string_builder_view(message));
  } else {
    loom_router_response_end(worker, false);
  }
  loom_router_record_error(router, status);
}

static iree_status_t loom_router_format_status(loom_router_t* router,
                                               iree_string_builder_t* output) {
  loom_output_stream_t stream;
  loom_output_stream_for_builder(output, &stream);
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, "{\"instances\":["));
  const iree_time_t now = iree_time_now();
  for (iree_host_size_t i = 0; i < router->configuration->instance_count; ++i) {
    const loom_router_instance_t* instance = &router->instances[i];
    const loom_router_instance_configuration_t* configuration =
        instance->configuration;
    loom_router_instance_view_t view;
    loom_router_view(instance, iree_string_view_empty(), now, &view);
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
        output, i ? ",{\"name\":" : "{\"name\":"));
    IREE_RETURN_IF_ERROR(
        loom_json_write_escaped_string(&stream, configuration->name));
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(output, ",\"address\":"));
    IREE_RETURN_IF_ERROR(
        loom_json_write_escaped_string(&stream, configuration->address_text));
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output,
        ",\"weight\":%.17g,\"healthy\":%s,\"inflight\":%zu,\"pending\":%zu,"
        "\"tokens\":%" PRId64 ",\"requests\":%" PRIu64 ",\"errors\":%" PRIu64
        ",\"refusals\":%" PRIu64 ",\"probe\":",
        configuration->weight, view.healthy ? "true" : "false",
        instance->inflight, view.pending, instance->tokens, instance->requests,
        instance->errors, instance->refusals));
    if (!instance->probed) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "null}"));
      continue;
    }
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output, "{\"reachable\":%s,\"age_seconds\":%.3f",
        instance->reachable ? "true" : "false",
        (double)(now - instance->probe_time) / 1e9));
    if (instance->reachable) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          output, ",\"pending\":%zu,\"models\":[", instance->report.pending));
      for (iree_host_size_t j = 0; j < instance->report.model_count; ++j) {
        const loom_router_model_report_t* model = &instance->report.models[j];
        IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
            output, j ? ",{\"id\":" : "{\"id\":"));
        IREE_RETURN_IF_ERROR(
            loom_json_write_escaped_string(&stream, model->id));
        IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
            output, ",\"ready\":%s}", model->ready ? "true" : "false"));
      }
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "]"));
    }
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "}}"));
  }
  return iree_string_builder_append_format(
      output, "],\"affinity_size\":%zu,\"affinity_capacity\":%zu}",
      loom_router_affinity_size(router->affinity),
      loom_router_affinity_capacity(router->affinity));
}

static void loom_router_handle(loom_router_worker_t* worker,
                               loom_serve_http_claim_t* claim) {
  loom_router_t* router = worker->router;
  worker->claim = claim;
  worker->stream = NULL;
  const loom_serve_http_request_t* request =
      loom_serve_http_claim_request(claim);
  if (iree_string_view_equal(request->method, IREE_SV("GET")) &&
      iree_string_view_equal(request->path, IREE_SV("/router/status"))) {
    iree_string_builder_reset(&worker->head);
    iree_slim_mutex_lock(&router->mutex);
    iree_status_t status = loom_router_format_status(router, &worker->head);
    iree_slim_mutex_unlock(&router->mutex);
    if (iree_status_is_ok(status)) {
      const loom_serve_http_response_head_t head = {
          .status = LOOM_SERVE_HTTP_STATUS_OK,
          .content_type = IREE_SV("application/json"),
      };
      status = loom_router_reply(worker, &head,
                                 iree_string_builder_view(&worker->head));
    } else {
      status = loom_router_error(worker, status);
    }
    loom_router_record_error(router, status);
    return;
  }
  loom_router_route_t route;
  iree_status_t status = loom_router_classify(worker, request, &route);
  if (!iree_status_is_ok(status)) {
    loom_router_record_error(router, loom_router_error(worker, status));
    return;
  }
  const iree_host_size_t count = loom_router_plan(worker, &route);
  if (!count) {
    iree_slim_mutex_lock(&router->transport_mutex);
    status = loom_serve_http_response_model_not_found(
        router->server, worker->claim,
        iree_string_builder_view(&worker->model), &worker->head);
    iree_slim_mutex_unlock(&router->transport_mutex);
    worker->claim = NULL;
    loom_router_record_error(router, status);
    return;
  }
  loom_router_forward(worker, request, &route, count);
}

static bool loom_router_job_ready(void* user_data) {
  loom_router_t* router = user_data;
  iree_slim_mutex_lock(&router->mutex);
  const bool ready = router->job_count || router->stopping;
  iree_slim_mutex_unlock(&router->mutex);
  return ready;
}

static bool loom_router_next_job(loom_router_t* router,
                                 loom_router_job_t* out_job) {
  for (;;) {
    iree_notification_await(&router->notification, loom_router_job_ready,
                            router, iree_infinite_timeout());
    iree_slim_mutex_lock(&router->mutex);
    if (router->job_count) {
      *out_job = router->jobs[router->job_head];
      router->job_head = (router->job_head + 1) % router->worker_count;
      --router->job_count;
      iree_slim_mutex_unlock(&router->mutex);
      return true;
    }
    const bool stopping = router->stopping;
    iree_slim_mutex_unlock(&router->mutex);
    if (stopping) {
      return false;
    }
  }
}

static int loom_router_worker_main(void* user_data) {
  loom_router_worker_t* worker = user_data;
  loom_router_job_t job;
  while (loom_router_next_job(worker->router, &job)) {
    loom_router_handle(worker, job.claim);
  }
  return 0;
}

static bool loom_router_stop_requested(void* user_data) {
  return loom_router_is_stopping(user_data);
}

static int loom_router_prober_main(void* user_data) {
  loom_router_t* router = user_data;
  while (!iree_notification_await(
      &router->notification, loom_router_stop_requested, router,
      iree_make_timeout_ns(router->configuration->probe_interval))) {
    loom_router_probe(router);
  }
  return 0;
}

static iree_status_t loom_router_probe_instance(
    loom_router_t* router, const loom_router_instance_configuration_t* instance,
    loom_router_status_report_t* out_report) {
  loom_router_client_t* client = router->probe_client;
  iree_string_builder_t* body = &router->probe_body;
  iree_string_builder_reset(body);
  const iree_string_view_t host =
      iree_string_view_starts_with(instance->address_text, IREE_SV("unix:"))
          ? IREE_SV("localhost")
          : instance->address_text;
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      body,
      "GET /v1/status HTTP/1.1\r\nHost: %.*s\r\nAccept: application/json\r\n"
      "Connection: close\r\n\r\n",
      (int)host.size, host.data));
  iree_status_t status = loom_router_client_exchange(
      client, &instance->address, iree_string_builder_view(body),
      iree_string_view_empty(), false);
  if (iree_status_is_ok(status) && client->status_code != 200) {
    status =
        iree_make_status(IREE_STATUS_UNAVAILABLE, "/v1/status returned HTTP %d",
                         client->status_code);
  }
  iree_string_builder_reset(body);
  while (iree_status_is_ok(status)) {
    char* buffer = NULL;
    iree_host_size_t capacity = 0;
    status = iree_string_builder_reserve_for_append(
        body, LOOM_ROUTER_CLIENT_BUFFER_SIZE, &buffer, &capacity);
    iree_host_size_t count = 0;
    if (iree_status_is_ok(status)) {
      status = loom_router_client_read(client, buffer, capacity, &count);
    }
    if (!iree_status_is_ok(status) || !count) {
      break;
    }
    iree_string_builder_commit_append(body, count);
    if (iree_string_builder_size(body) > LOOM_ROUTER_STATUS_BODY_CAPACITY) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "/v1/status body exceeds %d bytes",
                                LOOM_ROUTER_STATUS_BODY_CAPACITY);
    }
  }
  loom_router_client_close(client);
  if (iree_status_is_ok(status)) {
    status = loom_router_status_report_initialize(
        iree_string_builder_view(body), router->host_allocator, out_report);
  }
  return status;
}

void loom_router_probe(loom_router_t* router) {
  iree_slim_mutex_lock(&router->probe_mutex);
  for (iree_host_size_t i = 0; i < router->configuration->instance_count; ++i) {
    loom_router_instance_t* instance = &router->instances[i];
    iree_slim_mutex_lock(&router->mutex);
    ++instance->epoch;
    instance->unreported = 0;
    iree_slim_mutex_unlock(&router->mutex);
    loom_router_status_report_t report = {0};
    iree_status_t status =
        loom_router_probe_instance(router, instance->configuration, &report);
    iree_slim_mutex_lock(&router->mutex);
    loom_router_status_report_deinitialize(&instance->report);
    instance->report = report;
    instance->reachable = iree_status_is_ok(status);
    instance->probed = true;
    instance->probe_time = iree_time_now();
    iree_slim_mutex_unlock(&router->mutex);
    iree_status_free(status);
  }
  iree_slim_mutex_unlock(&router->probe_mutex);
}

static void loom_router_worker_free(loom_router_t* router,
                                    loom_router_worker_t* worker) {
  if (!worker) {
    return;
  }
  loom_router_client_deinitialize(&worker->client);
  iree_string_builder_deinitialize(&worker->head);
  iree_string_builder_deinitialize(&worker->model);
  iree_string_builder_deinitialize(&worker->conversation);
  iree_string_builder_deinitialize(&worker->session);
  iree_string_builder_deinitialize(&worker->checkpoint);
  iree_string_builder_deinitialize(&worker->refusal_fields);
  iree_string_builder_deinitialize(&worker->refusal);
  iree_string_builder_deinitialize(&worker->failures);
  iree_allocator_free(router->host_allocator, worker->order);
  iree_allocator_free(router->host_allocator, worker->views);
  iree_allocator_free(router->host_allocator, worker);
}

static iree_status_t loom_router_worker_allocate(
    loom_router_t* router, loom_router_worker_t** out_worker) {
  const iree_allocator_t allocator = router->host_allocator;
  const iree_host_size_t count = router->configuration->instance_count;
  loom_router_worker_t* worker = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(allocator, sizeof(*worker), (void**)&worker));
  worker->router = router;
  loom_router_client_initialize(
      router->cancel_pipe[0], router->configuration->timeout, &worker->client);
  iree_string_builder_initialize(allocator, &worker->head);
  iree_string_builder_initialize(allocator, &worker->model);
  iree_string_builder_initialize(allocator, &worker->conversation);
  iree_string_builder_initialize(allocator, &worker->session);
  iree_string_builder_initialize(allocator, &worker->checkpoint);
  iree_string_builder_initialize(allocator, &worker->refusal_fields);
  iree_string_builder_initialize(allocator, &worker->refusal);
  iree_string_builder_initialize(allocator, &worker->failures);
  iree_status_t status = iree_allocator_malloc_array(
      allocator, count, sizeof(*worker->order), (void**)&worker->order);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(
        allocator, count, sizeof(*worker->views), (void**)&worker->views);
  }
  if (iree_status_is_ok(status)) {
    *out_worker = worker;
  } else {
    loom_router_worker_free(router, worker);
  }
  return status;
}

iree_status_t loom_router_allocate(
    const loom_router_configuration_t* configuration,
    loom_serve_http_server_t* server, iree_allocator_t host_allocator,
    loom_router_t** out_router) {
  *out_router = NULL;
  loom_router_t* router = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*router), (void**)&router));
  router->host_allocator = host_allocator;
  router->configuration = configuration;
  router->server = server;
  router->cancel_pipe[0] = router->cancel_pipe[1] = -1;
  router->worker_count = loom_serve_http_server_connection_capacity(server);
  iree_slim_mutex_initialize(&router->transport_mutex);
  iree_slim_mutex_initialize(&router->mutex);
  iree_slim_mutex_initialize(&router->probe_mutex);
  iree_notification_initialize(&router->notification);
  iree_string_builder_initialize(host_allocator, &router->probe_body);
  iree_status_t status = iree_ok_status();
  if (pipe(router->cancel_pipe) != 0 ||
      fcntl(router->cancel_pipe[0], F_SETFD, FD_CLOEXEC) != 0 ||
      fcntl(router->cancel_pipe[1], F_SETFD, FD_CLOEXEC) != 0) {
    status = iree_make_status(iree_status_code_from_errno(errno),
                              "creating the router cancellation pipe");
  }
  if (iree_status_is_ok(status)) {
    status = loom_router_affinity_allocate(configuration->affinity_capacity,
                                           host_allocator, &router->affinity);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(
        host_allocator, configuration->instance_count,
        sizeof(*router->instances), (void**)&router->instances);
  }
  for (iree_host_size_t i = 0;
       iree_status_is_ok(status) && i < configuration->instance_count; ++i) {
    router->instances[i] = (loom_router_instance_t){
        .configuration = &configuration->instances[i],
        .report = {.host_allocator = host_allocator},
    };
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, router->worker_count,
                                         sizeof(*router->jobs),
                                         (void**)&router->jobs);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, router->worker_count,
                                         sizeof(*router->workers),
                                         (void**)&router->workers);
  }
  if (iree_status_is_ok(status)) {
    memset(router->workers, 0, router->worker_count * sizeof(*router->workers));
    status =
        iree_allocator_malloc(host_allocator, sizeof(*router->probe_client),
                              (void**)&router->probe_client);
  }
  if (iree_status_is_ok(status)) {
    const iree_duration_t timeout =
        configuration->probe_interval < configuration->timeout
            ? configuration->probe_interval
            : configuration->timeout;
    loom_router_client_initialize(router->cancel_pipe[0], timeout,
                                  router->probe_client);
  }
  for (iree_host_size_t i = 0;
       iree_status_is_ok(status) && i < router->worker_count; ++i) {
    status = loom_router_worker_allocate(router, &router->workers[i]);
  }
  if (iree_status_is_ok(status)) {
    *out_router = router;
  } else {
    loom_router_free(router);
  }
  return status;
}

void loom_router_free(loom_router_t* router) {
  if (!router) {
    return;
  }
  for (iree_host_size_t i = 0; router->workers && i < router->worker_count;
       ++i) {
    loom_router_worker_free(router, router->workers[i]);
  }
  if (router->probe_client) {
    loom_router_client_deinitialize(router->probe_client);
  }
  for (iree_host_size_t i = 0;
       router->instances && i < router->configuration->instance_count; ++i) {
    loom_router_status_report_deinitialize(&router->instances[i].report);
  }
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(router->cancel_pipe); ++i) {
    if (router->cancel_pipe[i] >= 0) {
      close(router->cancel_pipe[i]);
    }
  }
  const iree_allocator_t allocator = router->host_allocator;
  iree_allocator_free(allocator, router->probe_client);
  iree_allocator_free(allocator, router->workers);
  iree_allocator_free(allocator, router->jobs);
  iree_allocator_free(allocator, router->instances);
  loom_router_affinity_free(router->affinity);
  iree_string_builder_deinitialize(&router->probe_body);
  iree_notification_deinitialize(&router->notification);
  iree_slim_mutex_deinitialize(&router->probe_mutex);
  iree_slim_mutex_deinitialize(&router->mutex);
  iree_slim_mutex_deinitialize(&router->transport_mutex);
  iree_allocator_free(allocator, router);
}

static void loom_router_enqueue(loom_router_t* router,
                                loom_serve_http_claim_t* claim) {
  iree_slim_mutex_lock(&router->mutex);
  router->jobs[(router->job_head + router->job_count) % router->worker_count] =
      (loom_router_job_t){claim};
  ++router->job_count;
  iree_slim_mutex_unlock(&router->mutex);
  iree_notification_post(&router->notification, IREE_ALL_WAITERS);
}

static void loom_router_stop(loom_router_t* router) {
  iree_slim_mutex_lock(&router->mutex);
  router->stopping = true;
  iree_slim_mutex_unlock(&router->mutex);
  iree_notification_post(&router->notification, IREE_ALL_WAITERS);
  const char byte = 0;
  while (write(router->cancel_pipe[1], &byte, 1) < 0 && errno == EINTR) {
  }
  iree_notification_post(loom_serve_http_server_notification(router->server),
                         IREE_ALL_WAITERS);
}

static iree_status_t loom_router_start_threads(loom_router_t* router) {
  for (iree_host_size_t i = 0; i < router->worker_count; ++i) {
    loom_router_worker_t* worker = router->workers[i];
    IREE_RETURN_IF_ERROR(iree_thread_create(
        loom_router_worker_main, worker,
        (iree_thread_create_params_t){.name = IREE_SV("loom-router-worker")},
        router->host_allocator, &worker->thread));
  }
  return iree_thread_create(
      loom_router_prober_main, router,
      (iree_thread_create_params_t){.name = IREE_SV("loom-router-probe")},
      router->host_allocator, &router->prober);
}

static void loom_router_join_thread(iree_thread_t** thread) {
  iree_thread_release(*thread);
  *thread = NULL;
}

iree_status_t loom_router_run(loom_router_t* router) {
  loom_serve_http_server_t* server = router->server;
  iree_notification_t* notification =
      loom_serve_http_server_notification(server);
  loom_router_probe(router);
  iree_status_t status = loom_router_start_threads(router);
  while (iree_status_is_ok(status)) {
    const iree_wait_token_t token =
        iree_notification_prepare_wait(notification);
    iree_slim_mutex_lock(&router->transport_mutex);
    loom_serve_http_claim_t* claim = loom_serve_http_server_take_request(server);
    iree_slim_mutex_unlock(&router->transport_mutex);
    if (claim) {
      iree_notification_cancel_wait(notification);
      loom_router_enqueue(router, claim);
      continue;
    }
    if (loom_serve_http_server_is_stopping(server)) {
      iree_notification_cancel_wait(notification);
      break;
    }
    iree_notification_commit_wait(notification, token, IREE_DURATION_ZERO,
                                  IREE_TIME_INFINITE_FUTURE);
  }
  loom_serve_http_server_request_stop(server);
  loom_router_stop(router);
  for (iree_host_size_t i = 0; i < router->worker_count; ++i) {
    loom_router_join_thread(&router->workers[i]->thread);
  }
  loom_router_join_thread(&router->prober);
  for (;;) {
    const iree_wait_token_t token =
        iree_notification_prepare_wait(notification);
    loom_serve_http_claim_t* claim = loom_serve_http_server_take_request(server);
    if (claim) {
      iree_notification_cancel_wait(notification);
      loom_serve_http_claim_abort(claim);
      continue;
    }
    if (!loom_serve_http_server_has_pending_responses(server)) {
      iree_notification_cancel_wait(notification);
      break;
    }
    iree_notification_commit_wait(notification, token, IREE_DURATION_ZERO,
                                  IREE_TIME_INFINITE_FUTURE);
  }
  return status;
}
