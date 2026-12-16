// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/server/router.h"

#include <inttypes.h>

#include "iree/base/internal/json.h"
#include "iree/base/internal/unicode.h"
#include "iree/base/threading/mutex.h"
#include "iree/task/owner.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/wake.h"
#include "loom/serve/dashboard/assets.h"
#include "loom/serve/server/driver.h"
#include "loom/serve/server/http/live.h"
#include "loom/serve/server/http/logs.h"
#include "loom/serve/server/http/metrics.h"
#include "loom/serve/server/http/model.h"
#include "loom/serve/server/http/package.h"
#include "loom/serve/server/http/response.h"
#include "loom/serve/server/http/tokenization.h"
#include "loom/serve/server/http/variants.h"
#include "loom/serve/server/maintenance.h"
#include "loom/serve/service/endpoint.h"
#include "loom/serve/service/inspection.h"
#include "loom/serve/transport/http/multipart.h"
#include "loom/service/kind.h"
#include "loom/service/telemetry/record.h"
#include "loom/util/json.h"

typedef struct loom_serve_router_tokenization_t {
  // Owner-only list link, bounded by the transport's connection credit.
  struct loom_serve_router_tokenization_t* next;
  // Independent finite CPU process, never waiting on model or device work.
  iree_task_process_t process;
  // Borrowed tokenizer, immutable and live through final process release.
  const iree_tokenizer_t* tokenizer;
  // Selected service whose tokenizer remains borrowed through task release.
  iree_host_size_t service_index;
  // Owner-only response claim; peer loss may retire it before CPU release.
  loom_serve_http_claim_t* claim;
  // Route and request body independent of parser-owned request metadata.
  loom_serve_http_tokenization_input_t input;
  // Completed HTTP bytes copied by transport before this job is freed.
  iree_string_builder_t output;
  // Allocator owning this job and independent tokenizer scratch.
  iree_allocator_t host_allocator;
  // Nonblocking router wake, valid until all accepted jobs retire.
  loom_runtime_wake_callback_t observer;
  // Joins release publication's final access before owner destruction.
  iree_slim_mutex_t mutex;
  // Owned outcome, transferred by completion and consumed after release.
  iree_status_t status;
  // The sole CPU drain rejected the caller's input before running the utility.
  bool input_error;
  // The executor and its callbacks have relinquished job storage.
  bool released;
} loom_serve_router_tokenization_t;

typedef struct loom_serve_router_held_request_t {
  // Claim retaining completed request bytes until admission or cancellation.
  loom_serve_http_claim_t* claim;
  // Borrowed immutable body and headers protected by the connection claim.
  const loom_serve_http_request_t* request;
  // Stable registration slot, not reusable while this claim remains held.
  iree_host_size_t service_index;
  // Inference-route classification retained until this claim is released.
  bool demands_parameters;
} loom_serve_router_held_request_t;

typedef struct loom_serve_router_log_reader_t {
  // Retained request before the first event is accepted.
  loom_serve_http_claim_t* claim;
  // Event stream after the initial response and event are accepted.
  loom_serve_http_stream_t* stream;
  // Stable registry slot, or router capacity for the server stream.
  iree_host_size_t service_index;
  // Original stream lifetime, compared before borrowing current storage.
  loom_runtime_telemetry_identity_t identity;
  // Next absolute record position; send admission never retains a ring slot.
  uint64_t position;
  // Whether the last emitted snapshot had complete counter ownership.
  bool counters_available;
  // Last emitted owner snapshot; unchanged counters do not sustain a send loop.
  loom_service_telemetry_counters_t counters;
} loom_serve_router_log_reader_t;

typedef struct loom_serve_router_t {
  // Allocator for independently owned utility jobs and routing output.
  iree_allocator_t host_allocator;
  // Shared serialized compute owner, entered by transport and native callers.
  iree_task_owner_t owner;
  // Transport owning network readiness and claimed request storage.
  loom_serve_http_server_t* server;
  // Common service/registration turn, serialized with transport admission.
  loom_serve_driver_t driver;
  // Cold executable management, retired before registry and transport owners.
  loom_serve_http_variants_t* variants;
  // Lazily allocated live readers; never owns a registration or model borrow.
  loom_serve_http_live_t* live;
  // Immutable borrowed resource view, outliving the outer routing call.
  loom_serve_resources_t resources;
  // Shared-proactor expiry, joined before this owner's wake target disappears.
  loom_serve_maintenance_t maintenance;
  // Maximum claims per turn, independent of model batch sizes.
  iree_host_size_t request_capacity;
  // Bounded parked claims, independent of each modality's admission queue.
  struct {
    // Owned contiguous entries, compacted in arrival order on owner turns.
    loom_serve_router_held_request_t* values;
    // Maximum held requests across every service.
    iree_host_size_t capacity;
    // Claims retained by closed gates.
    iree_host_size_t count;
  } held;
  // Live observation claims, independent of model and stream lifetimes.
  struct {
    // Fixed slots; entries never retain rendered output or producer storage.
    loom_serve_router_log_reader_t* values;
    // Transport capacity minus one, shared with held claims for control credit.
    iree_host_size_t capacity;
    // Occupied observation slots, including backpressured peers.
    iree_host_size_t count;
    // Rotating formatting priority under the ordinary per-turn request quota.
    iree_host_size_t cursor;
  } logs;
  // Routing response scratch, used only by the exclusive turn owner.
  iree_string_builder_t output;
  // Accepted utilities; input and response ownership may retire independently.
  loom_serve_router_tokenization_t* tokenizations;
} loom_serve_router_t;

static const iree_string_pair_t loom_serve_router_no_store[] = {
    {.key = IREE_SVL("Cache-Control"), .value = IREE_SVL("no-store")},
};

static iree_status_t loom_serve_router_reply(loom_serve_http_claim_t* claim,
                                             loom_serve_http_status_t status,
                                             iree_string_view_t content_type,
                                             bool no_store,
                                             iree_string_view_t body) {
  const loom_serve_http_response_head_t head = {
      .status = status,
      .content_type = content_type,
      .fields = no_store
                    ? (iree_string_pair_list_t){IREE_ARRAYSIZE(
                                                    loom_serve_router_no_store),
                                                loom_serve_router_no_store}
                    : iree_string_pair_list_empty(),
  };
  bool delivered = false;
  return loom_serve_http_response_send(claim, &head, body, &delivered);
}

static iree_status_t loom_serve_router_reply_json(
    loom_serve_http_claim_t* claim, loom_serve_http_status_t status,
    bool no_store, iree_string_view_t body) {
  return loom_serve_router_reply(claim, status, IREE_SV("application/json"),
                                 no_store, body);
}

// Diagnoses and consumes a request-local failure without changing shared
// service state. The caller remains responsible for any claim it owns.
static void loom_serve_router_consume_request_status(
    loom_serve_router_t* router, iree_status_t status) {
  if (!iree_status_is_ok(status)) {
    loom_serve_http_server_record_error(router->server,
                                        IREE_SV("HTTP request failed"),
                                        iree_status_code(status));
  }
  iree_status_free(status);
}

static loom_serve_registered_model_t* loom_serve_router_model_at(
    const loom_serve_router_t* router, iree_host_size_t index) {
  return loom_serve_registry_at(router->driver.registry, index);
}

static void loom_serve_router_wake(void* user_data) {
  loom_serve_router_t* router = user_data;
  iree_task_owner_wake(&router->owner);
}

static iree_status_t loom_serve_router_quote(iree_string_builder_t* output,
                                             iree_string_view_t value) {
  loom_output_stream_t stream;
  loom_output_stream_for_builder(output, &stream);
  return loom_json_write_escaped_string(&stream, value);
}

static iree_status_t loom_serve_router_tokenization_run(
    iree_task_process_t* process, const iree_task_worker_context_t* context,
    iree_task_process_drain_result_t* result) {
  loom_serve_router_tokenization_t* job = process->user_data;
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, job->input.operation);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, job->service_index);
  result->did_work = true;
  result->completed = true;
  const iree_status_t status = loom_serve_http_tokenization_execute(
      &job->input, job->tokenizer, &job->output, job->host_allocator,
      &job->input_error);
  IREE_RETURN_AND_END_ZONE(z0, status);
}

static void loom_serve_router_tokenization_completed(
    iree_task_process_t* process, iree_status_t status) {
  loom_serve_router_tokenization_t* job = process->user_data;
  iree_slim_mutex_lock(&job->mutex);
  job->status = status;
  iree_slim_mutex_unlock(&job->mutex);
}

static void loom_serve_router_tokenization_released(
    iree_task_process_t* process) {
  loom_serve_router_tokenization_t* job = process->user_data;
  iree_slim_mutex_lock(&job->mutex);
  job->released = true;
  job->observer.wake(job->observer.user_data);
  iree_slim_mutex_unlock(&job->mutex);
}

static void loom_serve_router_tokenization_accept(
    loom_serve_router_t* router, iree_host_size_t service_index,
    loom_serve_http_claim_t* claim, const loom_serve_http_request_t* request,
    loom_serve_http_tokenization_operation_t operation) {
  const iree_tokenizer_t* tokenizer =
      loom_serve_router_model_at(router, service_index)->service.tokenizer;
  if (!tokenizer) {
    loom_serve_router_consume_request_status(
        router,
        loom_serve_http_response_reject(
            claim, LOOM_SERVE_HTTP_STATUS_NOT_FOUND,
            IREE_SV("model has no tokenizer capability"), &router->output));
    return;
  }
  loom_serve_router_tokenization_t* job = NULL;
  iree_status_t status = iree_allocator_malloc_aligned(
      router->host_allocator, sizeof(*job),
      iree_alignof(loom_serve_router_tokenization_t), 0, (void**)&job);
  if (!iree_status_is_ok(status)) {
    loom_serve_http_claim_abort(claim);
    loom_serve_router_consume_request_status(router, status);
    return;
  }
  iree_status_free(status);
  *job = (loom_serve_router_tokenization_t){0};
  job->host_allocator = router->host_allocator;
  job->tokenizer = tokenizer;
  job->service_index = service_index;
  job->claim = claim;
  loom_serve_http_tokenization_input_initialize(request, operation,
                                                &job->input);
  job->observer =
      (loom_runtime_wake_callback_t){loom_serve_router_wake, router};
  iree_slim_mutex_initialize(&job->mutex);
  iree_string_builder_initialize(router->host_allocator, &job->output);
  iree_task_process_initialize(loom_serve_router_tokenization_run, 0, 1,
                               &job->process);
  job->process.user_data = job;
  job->process.completion_fn = loom_serve_router_tokenization_completed;
  job->process.release_fn = loom_serve_router_tokenization_released;
  job->next = router->tokenizations;
  router->tokenizations = job;
  ++loom_serve_router_model_at(router, service_index)->tokenizer_count;
  iree_task_executor_schedule_process(router->owner.executor, &job->process);
}

static void loom_serve_router_tokenizations_collect(loom_serve_router_t* router,
                                                    bool* out_progress) {
  loom_serve_router_tokenization_t** link = &router->tokenizations;
  while (*link) {
    loom_serve_router_tokenization_t* job = *link;
    if (job->claim && !loom_serve_http_claim_is_open(job->claim)) {
      loom_serve_http_claim_abort(job->claim);
      job->claim = NULL;
      *out_progress = true;
    }
    iree_slim_mutex_lock(&job->mutex);
    const bool released = job->released;
    iree_slim_mutex_unlock(&job->mutex);
    if (!released) {
      link = &job->next;
      continue;
    }
    *out_progress = true;
    *link = job->next;
    loom_serve_registered_model_t* model =
        loom_serve_router_model_at(router, job->service_index);
    --model->tokenizer_count;
    const bool cancelled = router->driver.runtime.stopping ||
                           model->removal == LOOM_SERVE_REMOVAL_ABORT;
    iree_status_t status = job->status;
    if (!iree_status_is_ok(status)) {
      const bool invalid = iree_status_is_invalid_argument(status);
      const bool too_large = iree_status_is_out_of_range(status);
      iree_string_view_t message = job->input_error
                                       ? iree_status_message(status)
                                       : iree_string_view_empty();
      if (!message.size) {
        message = IREE_SV("tokenization failed");
      }
      iree_status_t response_status = iree_ok_status();
      if (!job->claim) {
        response_status = iree_ok_status();
      } else if (cancelled) {
        loom_serve_http_claim_abort(job->claim);
      } else {
        response_status = loom_serve_http_response_reject(
            job->claim,
            too_large ? LOOM_SERVE_HTTP_STATUS_CONTENT_TOO_LARGE
            : invalid ? LOOM_SERVE_HTTP_STATUS_BAD_REQUEST
                      : LOOM_SERVE_HTTP_STATUS_INTERNAL_SERVER_ERROR,
            message, &job->output);
      }
      // A utility owns only independent CPU state. Its failure cannot poison
      // a model timeline or authorize cancellation of another request.
      loom_serve_http_server_record_error(router->server,
                                          IREE_SV("tokenization failed"),
                                          iree_status_code(status));
      iree_status_free(status);
      status = response_status;
    } else if (!job->claim) {
      status = iree_ok_status();
    } else if (cancelled) {
      loom_serve_http_claim_abort(job->claim);
    } else {
      status = loom_serve_router_reply_json(
          job->claim, LOOM_SERVE_HTTP_STATUS_OK, false,
          iree_string_builder_view(&job->output));
    }
    loom_serve_router_consume_request_status(router, status);
    loom_serve_http_tokenization_input_deinitialize(&job->input);
    iree_string_builder_deinitialize(&job->output);
    iree_slim_mutex_deinitialize(&job->mutex);
    iree_allocator_free_aligned(router->host_allocator, job);
  }
}

typedef struct loom_serve_router_selector_t {
  // Undecoded selected name borrowed from a JSON body.
  iree_string_view_t model;
  // Unescaped model name borrowed from a multipart body.
  const loom_serve_http_part_t* model_part;
  // Control bodies contain only the selector, unlike modality-specific bodies.
  bool control;
  // Optional unregister mode destination; other controls reject this field.
  loom_serve_removal_t* removal;
  // Whether the optional removal mode has already occurred.
  iree_string_view_t mode;
  // Optional parameter-component destination; other control routes reject it.
  loom_serve_model_component_t* component;
  // Raw component selector used to reject duplicate fields.
  iree_string_view_t component_name;
} loom_serve_router_selector_t;

static iree_status_t loom_serve_router_model_visit(void* user_data,
                                                   iree_string_view_t key,
                                                   iree_json_value_type_t type,
                                                   iree_string_view_t value) {
  loom_serve_router_selector_t* selector = user_data;
  iree_string_view_t* model = &selector->model;
  if (selector->component &&
      iree_string_view_equal(key, IREE_SV("component"))) {
    if (selector->component_name.data || type != IREE_JSON_VALUE_TYPE_STRING) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "component must occur once as a string");
    }
    selector->component_name = value;
    char decoded[7];
    iree_host_size_t length = 0;
    IREE_RETURN_IF_ERROR(
        iree_json_unescape_string(value, sizeof(decoded), decoded, &length));
    const iree_string_view_t name = iree_make_string_view(decoded, length);
    if (iree_string_view_equal(name, IREE_SV("primary"))) {
      *selector->component = LOOM_SERVE_MODEL_COMPONENT_PRIMARY;
    } else if (iree_string_view_equal(name, IREE_SV("image"))) {
      *selector->component = LOOM_SERVE_MODEL_COMPONENT_IMAGE;
    } else {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "component must be primary or image");
    }
    return iree_ok_status();
  }
  if (selector->removal && iree_string_view_equal(key, IREE_SV("mode"))) {
    if (selector->mode.data || type != IREE_JSON_VALUE_TYPE_STRING) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "mode must occur once as a string");
    }
    selector->mode = value;
    if (iree_string_view_equal(value, IREE_SV("drain"))) {
      *selector->removal = LOOM_SERVE_REMOVAL_DRAIN;
    } else if (iree_string_view_equal(value, IREE_SV("abort"))) {
      *selector->removal = LOOM_SERVE_REMOVAL_ABORT;
    } else {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "mode must be drain or abort");
    }
    return iree_ok_status();
  }
  if (!iree_string_view_equal(key, IREE_SV("model"))) {
    if (selector->control) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "model control accepts only a model selector");
    }
    return iree_ok_status();
  }
  if (model->data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "duplicate model field");
  }
  if (type != IREE_JSON_VALUE_TYPE_STRING) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "model must be a string");
  }
  *model = value;
  return iree_ok_status();
}

// Validates only the request. All diagnostics belong to its caller.
static iree_status_t loom_serve_router_parse_selector(
    const loom_serve_http_request_t* request,
    loom_serve_router_selector_t* selector) {
  if (request->multipart) {
    const loom_serve_http_part_list_t parts =
        loom_serve_http_multipart_parts(request->multipart);
    const loom_serve_http_part_t* model_part = NULL;
    for (iree_host_size_t i = 0; i < parts.count; ++i) {
      const loom_serve_http_part_t* part = &parts.values[i];
      if (!iree_string_view_equal(part->name, IREE_SV("model"))) {
        continue;
      }
      if (model_part || part->filename.data ||
          !iree_byte_sequence_length(part->contents)) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "multipart model must occur once as nonempty text");
      }
      model_part = part;
    }
    if (!model_part) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "multipart model field is required");
    }
    const uint64_t model_length =
        iree_byte_sequence_length(model_part->contents);
    if (model_length > IREE_HOST_SIZE_MAX) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "multipart model exceeds host storage");
    }
    selector->model_part = model_part;
    return iree_ok_status();
  }
  const iree_string_view_t body = loom_serve_http_request_body_text(request);
  iree_string_view_t cursor = body;
  iree_string_view_t object;
  iree_status_t status = iree_json_consume_object(&cursor, &object);
  if (iree_status_is_ok(status)) {
    status = iree_json_consume_insignificant(&cursor);
  }
  if (!iree_status_is_ok(status)) {
    const iree_string_view_t cause = iree_status_message(status);
    iree_status_t error =
        iree_make_status(iree_status_code(status),
                         "invalid request JSON near byte %" PRIhsz " (%.*s)",
                         body.size - cursor.size, (int)cause.size, cause.data);
    iree_status_free(status);
    return error;
  }
  if (cursor.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "trailing request JSON");
  }
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      object, loom_serve_router_model_visit, selector));
  if (selector->model.data && !selector->model.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "request requires a nonempty model string");
  }
  return iree_ok_status();
}

// Returns a present selector in scratch. An omitted JSON field has NULL data.
static iree_status_t loom_serve_router_read_model(
    const loom_serve_http_request_t* request, bool control,
    loom_serve_removal_t* removal, loom_serve_model_component_t* component,
    iree_string_builder_t* scratch, iree_string_view_t* out_model,
    iree_string_view_t* out_explanation) {
  *out_model = iree_string_view_empty();
  loom_serve_router_selector_t selector = {
      .control = control, .removal = removal, .component = component};
  iree_status_t status = loom_serve_router_parse_selector(request, &selector);
  if (!iree_status_is_ok(status)) {
    *out_explanation = iree_status_message(status);
    return status;
  }
  if (!selector.model.data && !selector.model_part) {
    return iree_ok_status();
  }
  iree_host_size_t length = selector.model_part
                                ? (iree_host_size_t)iree_byte_sequence_length(
                                      selector.model_part->contents)
                                : selector.model.size;
  iree_string_builder_reset(scratch);
  char* data = NULL;
  iree_host_size_t capacity = 0;
  status =
      iree_string_builder_reserve_for_append(scratch, length, &data, &capacity);
  if (iree_status_is_ok(status) && selector.model_part) {
    status = iree_byte_sequence_read(selector.model_part->contents, 0,
                                     iree_make_byte_span(data, length));
  }
  if (!iree_status_is_ok(status)) {
    *out_explanation = IREE_SV("model lookup failed");
    return status;
  }
  if (!selector.model_part) {
    status = iree_json_unescape_string(selector.model, capacity, data, &length);
    if (!iree_status_is_ok(status)) {
      *out_explanation = iree_status_message(status);
      return status;
    }
  }
  iree_string_builder_commit_append(scratch, length);
  *out_model = iree_string_builder_view(scratch);
  return iree_ok_status();
}

static iree_status_t loom_serve_router_describe_server(
    const loom_serve_router_t* router, iree_string_builder_t* output) {
  const loom_serve_http_request_limits_t limits =
      loom_serve_http_server_request_limits(router->server);
  const loom_runtime_telemetry_identity_t identity =
      loom_runtime_telemetry_stream_identity(
          loom_serve_http_server_diagnostics(router->server));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      output,
      "{\"identity\":\"%" PRIu64 ":%" PRIu64 "\",\"time_ns\":\"%" PRId64
      "\",\"worker_count\":%zu,\"model_capacity\":%zu,"
      "\"connection_capacity\":%zu,\"request_limits\":{"
      "\"header_byte_capacity\":%zu,\"body_byte_capacity\":%zu,"
      "\"header_capacity\":%zu,\"multipart_header_byte_capacity\":%zu,"
      "\"multipart_part_capacity\":%zu},\"held_request_capacity\":%zu,"
      "\"held_requests\":%zu,\"observer_capacity\":%zu,\"observers\":%zu,"
      "\"resources\":",
      identity.created_ns, identity.ordinal, iree_time_now(),
      iree_task_executor_worker_count(router->owner.executor),
      router->driver.runtime.capacity,
      loom_serve_http_server_connection_capacity(router->server),
      limits.header_byte_capacity, limits.body_byte_capacity,
      limits.header_capacity, limits.multipart_header_byte_capacity,
      limits.multipart_part_capacity, router->held.capacity, router->held.count,
      router->logs.capacity,
      router->logs.count + loom_serve_http_live_count(router->live)));
  loom_output_stream_t stream;
  loom_output_stream_for_builder(output, &stream);
  IREE_RETURN_IF_ERROR(
      loom_serve_resources_write_json(&router->resources, &stream));
  return iree_string_builder_append_cstring(output, "}");
}

static iree_status_t loom_serve_router_logs(
    loom_serve_router_t* router, loom_serve_http_claim_t* claim,
    const loom_serve_http_request_t* request) {
  const bool streaming =
      iree_string_view_equal(request->path, IREE_SV("/logz/stream"));
  iree_host_size_t service_index = router->driver.runtime.capacity;
  const loom_runtime_telemetry_stream_t* stream =
      loom_serve_http_server_diagnostics(router->server);
  const loom_service_telemetry_counters_t* counters = NULL;
  loom_service_telemetry_counters_t total;
  iree_string_view_t name;
  if (loom_serve_http_request_lookup_header(request, IREE_SV("X-Loom-Model"),
                                            &name)) {
    const loom_serve_service_t* service = NULL;
    for (iree_host_size_t i = 0; i < router->driver.runtime.capacity; ++i) {
      const loom_serve_service_t* candidate =
          &loom_serve_router_model_at(router, i)->service;
      if (candidate->name.size &&
          iree_string_view_equal(name, candidate->name)) {
        service = candidate;
        service_index = i;
        break;
      }
    }
    if (!service) {
      return loom_serve_http_response_model_not_found(router->server, claim,
                                                      name, &router->output);
    }
    if (!service->telemetry.stream) {
      return loom_serve_http_response_reject(
          claim, LOOM_SERVE_HTTP_STATUS_NOT_IMPLEMENTED,
          IREE_SV("model service has no telemetry stream"), &router->output);
    }
    stream = service->telemetry.stream;
    counters = service->telemetry.counters;
  } else if (loom_serve_registry_counters(router->driver.registry, &total)) {
    counters = &total;
  }
  iree_string_view_t cursor;
  loom_serve_http_request_lookup_header(request, IREE_SV("X-Loom-Cursor"),
                                        &cursor);
  if (streaming) {
    iree_string_view_t previous;
    loom_serve_http_request_lookup_header(request, IREE_SV("Last-Event-ID"),
                                          &previous);
    if (cursor.size && previous.size &&
        !iree_string_view_equal(cursor, previous)) {
      return loom_serve_http_response_reject(
          claim, LOOM_SERVE_HTTP_STATUS_BAD_REQUEST,
          IREE_SV("conflicting telemetry resume cursors"), &router->output);
    }
    if (previous.size) {
      cursor = previous;
    }
  }
  uint64_t position = 0;
  iree_status_t status = loom_serve_http_logs_resume(stream, cursor, &position);
  if (!iree_status_is_ok(status)) {
    const bool stale = iree_status_is_failed_precondition(status);
    iree_status_t response_status = loom_serve_http_response_reject(
        claim,
        stale ? LOOM_SERVE_HTTP_STATUS_CONFLICT
              : LOOM_SERVE_HTTP_STATUS_BAD_REQUEST,
        iree_status_message(status), &router->output);
    // The HTTP error owns the copied diagnostic before this status retires.
    iree_status_free(status);
    return response_status;
  }
  if (streaming) {
    if (router->logs.count + router->held.count +
            loom_serve_http_live_count(router->live) +
            loom_serve_http_variants_claims(router->variants) ==
        router->logs.capacity) {
      return loom_serve_http_response_reject(
          claim, LOOM_SERVE_HTTP_STATUS_TOO_MANY_REQUESTS,
          IREE_SV("observation and holding capacity is full"), &router->output);
    }
    for (iree_host_size_t i = 0; i < router->logs.capacity; ++i) {
      if (!router->logs.values[i].claim && !router->logs.values[i].stream) {
        router->logs.values[i] = (loom_serve_router_log_reader_t){
            .claim = claim,
            .service_index = service_index,
            .identity = loom_runtime_telemetry_stream_identity(stream),
            .position = position};
        ++router->logs.count;
        break;
      }
    }
    return iree_ok_status();
  }
  status = loom_serve_http_logs_format(stream, counters, name,
                                       LOOM_SERVE_HTTP_LOGS_FLAG_NONE,
                                       &position, &router->output);
  if (iree_status_is_ok(status)) {
    status = loom_serve_router_reply(claim, LOOM_SERVE_HTTP_STATUS_OK,
                                     IREE_SV("application/x-ndjson"), true,
                                     iree_string_builder_view(&router->output));
  } else {
    loom_serve_http_claim_abort(claim);
  }
  return status;
}

static void loom_serve_router_log_abort(
    loom_serve_router_log_reader_t* reader) {
  if (reader->claim) {
    loom_serve_http_claim_abort(reader->claim);
  }
  if (reader->stream) {
    loom_serve_http_stream_abort(reader->stream);
  }
  *reader = (loom_serve_router_log_reader_t){0};
}

// Observation never owns a model or telemetry stream across turns. Native
// removal may reclaim and reuse the recorded registry slot while the HTTP
// event stream has no credit.
static iree_status_t loom_serve_router_logs_advance(loom_serve_router_t* router,
                                                    bool* out_progress) {
  if (!router->logs.count) {
    return iree_ok_status();
  }
  const loom_serve_http_response_head_t head = {
      .status = LOOM_SERVE_HTTP_STATUS_OK,
      .content_type = IREE_SV("text/event-stream"),
      .fields = {IREE_ARRAYSIZE(loom_serve_router_no_store),
                 loom_serve_router_no_store},
  };
  loom_service_telemetry_counters_t total;
  const bool total_available =
      loom_serve_registry_counters(router->driver.registry, &total);
  const iree_host_size_t start = router->logs.cursor;
  iree_host_size_t quota = router->request_capacity;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < router->logs.capacity && iree_status_is_ok(status); ++i) {
    const iree_host_size_t index = (start + i) % router->logs.capacity;
    loom_serve_router_log_reader_t* reader = &router->logs.values[index];
    if (!reader->claim && !reader->stream) {
      continue;
    }
    const bool open = reader->claim
                          ? loom_serve_http_claim_is_open(reader->claim)
                          : loom_serve_http_stream_is_open(reader->stream);
    if (router->driver.runtime.stopping || !open) {
      loom_serve_router_log_abort(reader);
      --router->logs.count;
      *out_progress = true;
      continue;
    }
    if (!quota) {
      continue;
    }
    const loom_runtime_telemetry_stream_t* telemetry =
        loom_serve_http_server_diagnostics(router->server);
    const loom_service_telemetry_counters_t* counters =
        total_available ? &total : NULL;
    iree_string_view_t model = iree_string_view_empty();
    if (reader->service_index < router->driver.runtime.capacity) {
      const loom_serve_service_t* service =
          &loom_serve_router_model_at(router, reader->service_index)->service;
      telemetry = service->telemetry.stream;
      counters = service->telemetry.counters;
      model = service->name;
    }
    const loom_runtime_telemetry_identity_t identity =
        telemetry ? loom_runtime_telemetry_stream_identity(telemetry)
                  : (loom_runtime_telemetry_identity_t){0};
    const bool ended = !telemetry ||
                       identity.created_ns != reader->identity.created_ns ||
                       identity.ordinal != reader->identity.ordinal;
    const bool counters_changed =
        !ended &&
        (reader->counters_available != (counters != NULL) ||
         (counters && memcmp(&reader->counters, counters, sizeof(*counters))));
    if (!ended && reader->stream && !counters_changed &&
        reader->position == loom_runtime_telemetry_stream_head(telemetry)) {
      continue;
    }

    // Formatting uses tentative state. A pressured delivery must replay the
    // same telemetry range and counter snapshot on the next owner turn.
    --quota;
    router->logs.cursor = (index + 1) % router->logs.capacity;
    uint64_t next_position = reader->position;
    if (ended) {
      iree_string_builder_reset(&router->output);
      status = iree_string_builder_append_format(
          &router->output,
          "event: stream_end\ndata: {\"identity\":\"%" PRIu64 ":%" PRIu64
          "\",\"reason\":\"model_unregistered\"}\n\n",
          reader->identity.created_ns, reader->identity.ordinal);
    } else {
      status = loom_serve_http_logs_format(telemetry, counters, model,
                                           LOOM_SERVE_HTTP_LOGS_FLAG_SSE,
                                           &next_position, &router->output);
      if (iree_status_is_ok(status) && reader->stream && !counters_changed &&
          next_position == reader->position) {
        // Concurrent overwrite can make a read attempt busy without advancing
        // its cursor. The producer publication will retry it.
        continue;
      }
    }
    if (!iree_status_is_ok(status)) {
      loom_serve_router_log_abort(reader);
      --router->logs.count;
      *out_progress = true;
      continue;
    }

    const iree_string_view_t body = iree_string_builder_view(&router->output);
    const loom_serve_http_packet_t packet =
        loom_serve_http_packet_from_bytes(body);
    loom_serve_transport_delivery_t delivery =
        LOOM_SERVE_TRANSPORT_DELIVERY_BACKPRESSURED;
    if (reader->claim) {
      if (!loom_serve_http_claim_can_start_stream(reader->claim, &head,
                                                  body.size)) {
        continue;
      }
      loom_serve_http_stream_t* stream = NULL;
      status = loom_serve_http_claim_start_event_stream(
          reader->claim, &head, &packet, &stream, &delivery);
      if (iree_status_is_ok(status) &&
          delivery == LOOM_SERVE_TRANSPORT_DELIVERY_ACCEPTED) {
        reader->claim = NULL;
        reader->stream = stream;
      }
    } else {
      if (!loom_serve_http_stream_can_send(reader->stream, body.size)) {
        continue;
      }
      status = loom_serve_http_stream_send(reader->stream, &packet, &delivery);
    }
    if (!iree_status_is_ok(status)) {
      loom_serve_router_log_abort(reader);
      --router->logs.count;
      *out_progress = true;
      continue;
    }
    if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_CLOSED) {
      loom_serve_router_log_abort(reader);
      --router->logs.count;
      *out_progress = true;
      continue;
    }
    if (delivery == LOOM_SERVE_TRANSPORT_DELIVERY_BACKPRESSURED) {
      continue;
    }

    if (ended) {
      loom_serve_http_stream_finish(reader->stream);
      *reader = (loom_serve_router_log_reader_t){0};
      --router->logs.count;
    } else {
      reader->position = next_position;
      reader->counters_available = counters != NULL;
      if (counters) {
        reader->counters = *counters;
      }
    }
    *out_progress = true;
  }
  return status;
}

static bool loom_serve_router_is_tokenization(iree_string_view_t path) {
  return iree_string_view_equal(path, IREE_SV("/tokenize")) ||
         iree_string_view_equal(path, IREE_SV("/detokenize"));
}

static void loom_serve_router_admit(loom_serve_router_t* router,
                                    iree_host_size_t service_index,
                                    loom_serve_http_claim_t* claim,
                                    const loom_serve_http_request_t* request) {
  if (iree_string_view_equal(request->method, IREE_SV("POST"))) {
    if (iree_string_view_equal(request->path, IREE_SV("/tokenize"))) {
      loom_serve_router_tokenization_accept(
          router, service_index, claim, request,
          LOOM_SERVE_HTTP_TOKENIZATION_ENCODE);
      return;
    }
    if (iree_string_view_equal(request->path, IREE_SV("/detokenize"))) {
      loom_serve_router_tokenization_accept(
          router, service_index, claim, request,
          LOOM_SERVE_HTTP_TOKENIZATION_DECODE);
      return;
    }
  }
  const loom_serve_service_t* service =
      &loom_serve_router_model_at(router, service_index)->service;
  service->http.accept(service->http.self, claim, 0);
}

static iree_status_t loom_serve_router_reject_unavailable_model(
    loom_serve_router_t* router, loom_serve_http_claim_t* claim,
    const loom_serve_registered_model_t* model) {
  if (model->removal) {
    return loom_serve_http_response_reject(
        claim, LOOM_SERVE_HTTP_STATUS_GONE,
        IREE_SV("model is being unregistered"), &router->output);
  }
  return loom_serve_http_response_reject(
      claim, LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
      IREE_SV("model is unavailable"), &router->output);
}

static void loom_serve_router_held_collect(loom_serve_router_t* router,
                                           bool* out_progress) {
  iree_host_size_t remaining = 0;
  iree_host_size_t admitted = 0;
  for (iree_host_size_t i = 0; i < router->held.count; ++i) {
    const loom_serve_router_held_request_t entry = router->held.values[i];
    loom_serve_registered_model_t* state =
        loom_serve_router_model_at(router, entry.service_index);
    if (router->driver.runtime.stopping ||
        !loom_serve_http_claim_is_open(entry.claim)) {
      loom_serve_http_claim_abort(entry.claim);
    } else if (state->removal || !iree_status_is_ok(state->status)) {
      loom_serve_router_consume_request_status(
          router, loom_serve_router_reject_unavailable_model(
                      router, entry.claim, state));
    } else if (loom_serve_registry_can_admit(state) &&
               admitted < router->request_capacity) {
      loom_serve_router_admit(router, entry.service_index, entry.claim,
                              entry.request);
      ++admitted;
    } else {
      router->held.values[remaining++] = entry;
      continue;
    }
    --state->held_count;
    state->parameter_demand_count -= entry.demands_parameters;
    *out_progress = true;
  }
  router->held.count = remaining;
}

static iree_status_t loom_serve_router_send_model(
    loom_serve_router_t* router, const loom_serve_registered_model_t* model,
    loom_serve_http_claim_t* claim, loom_serve_http_status_t response_status,
    loom_serve_http_model_view_t view) {
  iree_string_builder_t* output = &router->output;
  iree_string_builder_reset(output);
  iree_status_t status = loom_serve_http_model_write_json(model, view, output);
  if (iree_status_is_ok(status)) {
    status = loom_serve_router_reply_json(
        claim, response_status, view != LOOM_SERVE_HTTP_MODEL_DISCOVERY,
        iree_string_builder_view(output));
  } else {
    loom_serve_http_claim_abort(claim);
  }
  return status;
}

static iree_status_t loom_serve_router_register(
    loom_serve_router_t* router, loom_serve_http_claim_t* claim,
    const loom_serve_http_request_t* request) {
  loom_serve_model_configuration_t configuration = {0};
  iree_string_view_t json;
  loom_runtime_package_t* package = NULL;
  iree_status_t status = loom_serve_http_package_parse(
      request, router->host_allocator, &router->output, &json, &package);
  if (iree_status_is_ok(status)) {
    status = loom_serve_model_configuration_initialize(
        json, iree_string_view_empty(), package, router->host_allocator,
        &configuration);
  }
  loom_runtime_package_release(package);
  iree_host_size_t index = 0;
  if (iree_status_is_ok(status)) {
    status = loom_serve_registry_register(router->driver.registry,
                                          &configuration, &index);
  }
  loom_serve_model_configuration_deinitialize(&configuration);
  if (!iree_status_is_ok(status)) {
    return loom_serve_http_response_management_error(router->server, claim,
                                                     status, &router->output);
  }
  return loom_serve_router_send_model(
      router, loom_serve_router_model_at(router, index), claim,
      LOOM_SERVE_HTTP_STATUS_ACCEPTED, LOOM_SERVE_HTTP_MODEL_MANAGEMENT);
}

typedef enum loom_serve_router_trim_kind_e {
  LOOM_SERVE_ROUTER_TRIM_POOL,
  LOOM_SERVE_ROUTER_TRIM_PROGRAMS,
} loom_serve_router_trim_kind_t;

static iree_status_t loom_serve_router_trim(
    loom_serve_router_t* router, loom_serve_http_claim_t* claim,
    const loom_serve_http_request_t* request,
    loom_serve_router_trim_kind_t kind) {
  iree_host_size_t resource_index = 0;
  uint64_t target_bytes = 0;
  const iree_string_view_t body = loom_serve_http_request_body_text(request);
  iree_status_t status =
      kind == LOOM_SERVE_ROUTER_TRIM_PROGRAMS
          ? loom_serve_resources_parse_trim_programs(&router->resources, body,
                                                     router->host_allocator,
                                                     &resource_index)
          : loom_serve_resources_parse_trim(&router->resources, body,
                                            router->host_allocator,
                                            &resource_index, &target_bytes);
  if (!iree_status_is_ok(status)) {
    return loom_serve_http_response_management_error(router->server, claim,
                                                     status, &router->output);
  }
  iree_string_builder_reset(&router->output);
  loom_output_stream_t output;
  loom_output_stream_for_builder(&router->output, &output);
  loom_runtime_device_group_t* group = router->resources.device_group;
  if (kind == LOOM_SERVE_ROUTER_TRIM_PROGRAMS) {
    loom_runtime_device_trim_programs(
        loom_runtime_device_group_at(group, resource_index));
    status = loom_serve_resources_write_program_trim(&router->resources,
                                                     resource_index, &output);
  } else {
    status = loom_runtime_pool_trim(
        loom_runtime_device_group_pool_at(group, resource_index), target_bytes);
    if (!iree_status_is_ok(status)) {
      // A partial physical release can invalidate shared backing. Latch the
      // failure at the operation so admission stops before the next claim.
      router->driver.runtime.status = status;
      loom_serve_http_claim_abort(claim);
      return iree_ok_status();
    }
    status = loom_serve_resources_write_pool_trim(
        &router->resources, resource_index, target_bytes, &output);
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_router_consume_request_status(router, status);
    return loom_serve_http_response_reject(
        claim, LOOM_SERVE_HTTP_STATUS_INTERNAL_SERVER_ERROR,
        IREE_SV("trim accepted but resource accounting could not be reported"),
        &router->output);
  }
  return loom_serve_router_reply_json(
      claim, LOOM_SERVE_HTTP_STATUS_OK, true,
      iree_string_builder_view(&router->output));
}

static iree_status_t loom_serve_router_inspect(
    loom_serve_router_t* router, loom_serve_http_claim_t* claim,
    const loom_serve_http_request_t* request,
    loom_serve_http_inspection_kind_t kind) {
  iree_string_view_t name;
  if (!loom_serve_http_request_lookup_header(request, IREE_SV("X-Loom-Model"),
                                             &name) ||
      !name.size || loom_serve_http_request_body_length(request)) {
    return loom_serve_http_response_reject(
        claim, LOOM_SERVE_HTTP_STATUS_BAD_REQUEST,
        IREE_SV("inspection requires X-Loom-Model and no body"),
        &router->output);
  }
  iree_host_size_t offset = 0;
  iree_string_view_t offset_value;
  if (loom_serve_http_request_lookup_header(request, IREE_SV("X-Loom-Offset"),
                                            &offset_value) &&
      !loom_serve_http_inspection_offset(offset_value, &offset)) {
    return loom_serve_http_response_reject(
        claim, LOOM_SERVE_HTTP_STATUS_BAD_REQUEST,
        IREE_SV("X-Loom-Offset must be an unsigned decimal index"),
        &router->output);
  }
  loom_serve_registered_model_t* model = NULL;
  for (iree_host_size_t i = 0; i < router->driver.runtime.capacity; ++i) {
    loom_serve_registered_model_t* candidate =
        loom_serve_router_model_at(router, i);
    if (iree_string_view_equal(name, candidate->service.name)) {
      model = candidate;
      break;
    }
  }
  if (!model) {
    return loom_serve_http_response_model_not_found(router->server, claim, name,
                                                    &router->output);
  }
  if (model->phase != LOOM_SERVE_REGISTRATION_READY) {
    return loom_serve_http_response_reject(
        claim, LOOM_SERVE_HTTP_STATUS_CONFLICT,
        IREE_SV("model has no live service; inspect /v1/status"),
        &router->output);
  }
  const loom_service_inspection_t* inspection = &model->service.inspection;
  if (kind == LOOM_SERVE_HTTP_INSPECT_REQUESTS ? !inspection->request_at
                                               : !inspection->session_at) {
    return loom_serve_http_response_reject(
        claim, LOOM_SERVE_HTTP_STATUS_NOT_IMPLEMENTED,
        IREE_SV("model service does not expose this inventory"),
        &router->output);
  }
  iree_string_builder_t* output = &router->output;
  iree_string_builder_reset(output);
  const iree_time_t now = iree_time_now();
  iree_status_t status = iree_string_builder_append_cstring(
      output, "{\"object\":\"list\",\"model\":");
  if (iree_status_is_ok(status)) {
    status = loom_serve_router_quote(output, name);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_format(
        output,
        ",\"incarnation\":%" PRIu64 ",\"time_ns\":%" PRId64
        ",\"offset\":%zu,\"held_requests\":%zu,\"tokenizer_requests\":%zu",
        model->incarnation, now, offset, model->held_count,
        model->tokenizer_count);
  }
  if (iree_status_is_ok(status)) {
    if (model->service.telemetry.stream) {
      const loom_runtime_telemetry_identity_t identity =
          loom_runtime_telemetry_stream_identity(
              model->service.telemetry.stream);
      status = iree_string_builder_append_format(
          output, ",\"identity\":\"%" PRIu64 ":%" PRIu64 "\"",
          identity.created_ns, identity.ordinal);
    } else {
      status = iree_string_builder_append_cstring(output, ",\"identity\":null");
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_http_inspection_format(
        inspection, model->service.runtime.self, kind, offset, now, output);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(output, "}");
  }
  if (iree_status_is_ok(status)) {
    status =
        loom_serve_router_reply_json(claim, LOOM_SERVE_HTTP_STATUS_OK, true,
                                     iree_string_builder_view(output));
  } else {
    loom_serve_http_claim_abort(claim);
  }
  return status;
}

static bool loom_serve_router_model_is_published(
    const loom_serve_registered_model_t* model) {
  return model->phase == LOOM_SERVE_REGISTRATION_READY &&
         model->removal == LOOM_SERVE_REMOVAL_NONE &&
         iree_status_is_ok(model->status);
}

// Plain IDs borrow the request. Escaped IDs borrow the router's response
// scratch until lookup completes. A '+' is literal in a path component.
static iree_status_t loom_serve_router_decode_model_id(
    iree_string_view_t encoded, iree_string_builder_t* scratch,
    iree_string_view_t* out_name, iree_string_view_t* out_explanation) {
  if (iree_string_view_find_char(encoded, '%', 0) == IREE_STRING_VIEW_NPOS) {
    *out_name = encoded;
    return iree_ok_status();
  }
  iree_string_builder_reset(scratch);
  char* data = NULL;
  iree_host_size_t capacity = 0;
  iree_status_t status = iree_string_builder_reserve_for_append(
      scratch, encoded.size, &data, &capacity);
  if (!iree_status_is_ok(status)) {
    *out_explanation = IREE_SV("model lookup failed");
    return status;
  }
  const char* invalid = NULL;
  iree_host_size_t length = 0;
  for (iree_host_size_t i = 0; i < encoded.size; ++i) {
    uint8_t byte = (uint8_t)encoded.data[i];
    if (byte == '%') {
      if (!iree_string_view_parse_hex_bytes(
              iree_string_view_substr(encoded, i + 1, 2), 1, &byte)) {
        invalid = "invalid percent escape in model ID";
        break;
      }
      if (!byte) {
        invalid = "model ID must not contain NUL";
        break;
      }
      i += 2;
    }
    data[length++] = (char)byte;
  }
  if (!invalid &&
      !iree_unicode_utf8_validate(iree_make_string_view(data, length))) {
    invalid = "model ID must be valid UTF-8";
  }
  if (invalid) {
    *out_explanation = iree_make_cstring_view(invalid);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, invalid);
  }
  iree_string_builder_commit_append(scratch, length);
  *out_name = iree_string_builder_view(scratch);
  return iree_ok_status();
}

static iree_status_t loom_serve_router_retrieve_model(
    loom_serve_router_t* router, loom_serve_http_claim_t* claim,
    iree_string_view_t encoded_name) {
  iree_string_view_t name;
  iree_string_view_t explanation = iree_string_view_empty();
  iree_status_t status = loom_serve_router_decode_model_id(
      encoded_name, &router->output, &name, &explanation);
  if (!iree_status_is_ok(status)) {
    return loom_serve_http_response_error(router->server, claim, status,
                                          explanation, &router->output);
  }
  for (iree_host_size_t i = 0; i < router->driver.runtime.capacity; ++i) {
    const loom_serve_registered_model_t* model =
        loom_serve_router_model_at(router, i);
    if (iree_string_view_equal(model->service.name, name) &&
        loom_serve_router_model_is_published(model)) {
      return loom_serve_router_send_model(router, model, claim,
                                          LOOM_SERVE_HTTP_STATUS_OK,
                                          LOOM_SERVE_HTTP_MODEL_DISCOVERY);
    }
  }
  return loom_serve_http_response_model_not_found(router->server, claim, name,
                                                  &router->output);
}

static iree_status_t loom_serve_router_inference_readiness(
    loom_serve_router_t* router, loom_serve_http_claim_t* claim,
    bool identify_model) {
  // A second eligible model rules out naming a single deployment.
  const iree_host_size_t limit = identify_model ? 2 : 1;
  iree_host_size_t count = 0;
  iree_string_view_t name = iree_string_view_empty();
  for (iree_host_size_t i = 0;
       i < router->driver.runtime.capacity && count < limit; ++i) {
    const loom_serve_registered_model_t* model =
        loom_serve_router_model_at(router, i);
    if (!loom_serve_router_model_is_published(model) || model->closed ||
        !model->service.http.endpoint) {
      continue;
    }
    name = model->service.name;
    ++count;
  }
  iree_string_builder_t* output = &router->output;
  if (!count) {
    return loom_serve_http_response_reject(
        claim, LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE,
        IREE_SV("No model is ready for HTTP inference."), output);
  }
  iree_string_builder_reset(output);
  iree_status_t status = iree_string_builder_append_format(
      output, "{\"status\":\"%s\"", identify_model ? "ready" : "ok");
  if (iree_status_is_ok(status) && identify_model && count == 1) {
    status = iree_string_builder_append_cstring(output, ",\"model\":");
    if (iree_status_is_ok(status)) {
      status = loom_serve_router_quote(output, name);
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(output, "}");
  }
  if (iree_status_is_ok(status)) {
    status =
        loom_serve_router_reply_json(claim, LOOM_SERVE_HTTP_STATUS_OK, false,
                                     iree_string_builder_view(output));
  } else {
    loom_serve_http_claim_abort(claim);
  }
  return status;
}

static iree_status_t loom_serve_router_forbidden(
    loom_serve_router_t* router, loom_serve_http_claim_t* claim) {
  return loom_serve_http_response_reject(
      claim, LOOM_SERVE_HTTP_STATUS_FORBIDDEN,
      IREE_SV("operation is disabled on this listener"), &router->output);
}

// Consumes or transfers the claim. Returned failures belong to this request.
// Operations on shared backing latch terminal failures in the driver.
static iree_status_t loom_serve_router_route(loom_serve_router_t* router,
                                             loom_serve_http_claim_t* claim) {
  iree_string_builder_t* output = &router->output;
  const loom_serve_http_request_t* request =
      loom_serve_http_claim_request(claim);
  const iree_string_view_t path = request->path;
  const bool get = iree_string_view_equal(request->method, IREE_SV("GET"));
  const loom_serve_http_access_t access = loom_serve_http_claim_access(claim);
  if (get && iree_string_view_equal(path, IREE_SV("/v1/config"))) {
    if (!(access & LOOM_SERVE_HTTP_ACCESS_MANAGE)) {
      return loom_serve_router_forbidden(router, claim);
    }
    iree_string_builder_reset(output);
    iree_status_t status =
        loom_serve_registry_write_catalog(router->driver.registry, output);
    if (!iree_status_is_ok(status)) {
      return loom_serve_http_response_management_error(router->server, claim,
                                                       status, output);
    }
    const iree_string_pair_t fields[] = {
        {.key = IREE_SV("Content-Disposition"),
         .value = IREE_SV("attachment; filename=\"loom-models.json\"")},
        {.key = IREE_SV("Cache-Control"),
         .value = IREE_SV("private, no-store")},
        {.key = IREE_SV("X-Content-Type-Options"), .value = IREE_SV("nosniff")},
    };
    const loom_serve_http_response_head_t head = {
        .status = LOOM_SERVE_HTTP_STATUS_OK,
        .content_type = IREE_SV("application/json"),
        .fields = {IREE_ARRAYSIZE(fields), fields},
    };
    bool delivered = false;
    return loom_serve_http_response_send(
        claim, &head, iree_string_builder_view(output), &delivered);
  }
  if (get && iree_string_view_equal(path, IREE_SV("/v1/dashboard"))) {
    iree_string_builder_reset(output);
    iree_status_t status = iree_string_builder_append_format(
        output, "{\"conversation\":%s,\"management\":%s,\"telemetry\":%s}",
        access & LOOM_SERVE_HTTP_PAGE_CONVERSATION ? "true" : "false",
        access & LOOM_SERVE_HTTP_PAGE_MANAGEMENT ? "true" : "false",
        access & LOOM_SERVE_HTTP_PAGE_TELEMETRY ? "true" : "false");
    if (!iree_status_is_ok(status)) {
      loom_serve_http_claim_abort(claim);
      return status;
    }
    return loom_serve_router_reply_json(claim, LOOM_SERVE_HTTP_STATUS_OK, true,
                                        iree_string_builder_view(output));
  }
  if (get && loom_serve_dashboard_try_send(router->server, claim, output)) {
    return iree_ok_status();
  }
  if (get && iree_string_view_equal(path, IREE_SV("/v1/observe"))) {
    if (!(access & LOOM_SERVE_HTTP_ACCESS_OBSERVE)) {
      return loom_serve_router_forbidden(router, claim);
    }
    if (router->held.count + router->logs.count +
            loom_serve_http_live_count(router->live) +
            loom_serve_http_variants_claims(router->variants) >=
        router->logs.capacity) {
      return loom_serve_http_response_reject(
          claim, LOOM_SERVE_HTTP_STATUS_TOO_MANY_REQUESTS,
          IREE_SV("observation and holding capacity is full"), output);
    }
    if (!router->live) {
      iree_status_t status = loom_serve_http_live_allocate(
          router->server, router->driver.registry, &router->resources,
          (loom_runtime_wake_callback_t){loom_serve_router_wake, router},
          router->host_allocator, &router->live);
      if (!iree_status_is_ok(status)) {
        return loom_serve_http_response_error(
            router->server, claim, status,
            IREE_SV("live observation is unavailable"), output);
      }
    }
    loom_serve_http_live_accept(router->live, claim);
    return iree_ok_status();
  }
  if (loom_serve_http_variants_handles(request)) {
    if (!(access & LOOM_SERVE_HTTP_ACCESS_MANAGE)) {
      return loom_serve_router_forbidden(router, claim);
    }
    const bool allow_wait =
        router->held.count + router->logs.count +
            loom_serve_http_live_count(router->live) +
            loom_serve_http_variants_claims(router->variants) <
        router->logs.capacity;
    return loom_serve_http_variants_accept(router->variants, claim, allow_wait,
                                           output);
  }
  if (get && iree_string_view_equal(path, IREE_SV("/v1/requests"))) {
    if (!(access &
          (LOOM_SERVE_HTTP_ACCESS_MANAGE | LOOM_SERVE_HTTP_ACCESS_INFER))) {
      return loom_serve_router_forbidden(router, claim);
    }
    return loom_serve_router_inspect(router, claim, request,
                                     LOOM_SERVE_HTTP_INSPECT_REQUESTS);
  }
  if (get && iree_string_view_equal(path, IREE_SV("/v1/sessions"))) {
    if (!(access &
          (LOOM_SERVE_HTTP_ACCESS_MANAGE | LOOM_SERVE_HTTP_ACCESS_INFER))) {
      return loom_serve_router_forbidden(router, claim);
    }
    return loom_serve_router_inspect(router, claim, request,
                                     LOOM_SERVE_HTTP_INSPECT_SESSIONS);
  }
  if (get && (iree_string_view_equal(path, IREE_SV("/logz")) ||
              iree_string_view_equal(path, IREE_SV("/logz/stream")))) {
    if (!(access &
          (LOOM_SERVE_HTTP_ACCESS_MANAGE | LOOM_SERVE_HTTP_ACCESS_OBSERVE))) {
      return loom_serve_router_forbidden(router, claim);
    }
    return loom_serve_router_logs(router, claim, request);
  }
  if (get && iree_string_view_equal(path, IREE_SV("/metrics"))) {
    if (!(access & LOOM_SERVE_HTTP_ACCESS_OBSERVE)) {
      return loom_serve_router_forbidden(router, claim);
    }
    iree_status_t status =
        loom_serve_http_metrics_format(router->driver.registry, output);
    if (iree_status_is_ok(status)) {
      status = loom_serve_router_reply(
          claim, LOOM_SERVE_HTTP_STATUS_OK,
          IREE_SV("text/plain; version=0.0.4; charset=utf-8"), false,
          iree_string_builder_view(output));
    } else {
      loom_serve_http_claim_abort(claim);
    }
    return status;
  }
  if (get && (iree_string_view_equal(path, IREE_SV("/healthz")) ||
              iree_string_view_equal(path, IREE_SV("/readyz")))) {
    return loom_serve_router_reply_json(claim, LOOM_SERVE_HTTP_STATUS_OK, false,
                                        IREE_SV("{\"status\":\"ready\"}"));
  }
  const bool include_status =
      iree_string_view_equal(path, IREE_SV("/v1/status"));
  bool list_models = false;
  if (get) {
    iree_string_view_t unversioned_path = path;
    iree_string_view_consume_prefix(&unversioned_path, IREE_SV("/v1"));
    const bool ready =
        iree_string_view_equal(unversioned_path, IREE_SV("/ready"));
    if (ready || iree_string_view_equal(unversioned_path, IREE_SV("/health"))) {
      return loom_serve_router_inference_readiness(router, claim, ready);
    }
    list_models = iree_string_view_equal(unversioned_path, IREE_SV("/models"));
    if (iree_string_view_consume_prefix(&unversioned_path,
                                        IREE_SV("/models/")) &&
        unversioned_path.size) {
      return loom_serve_router_retrieve_model(router, claim, unversioned_path);
    }
  }
  if (get && (include_status || list_models)) {
    if (include_status && !(access & (LOOM_SERVE_HTTP_ACCESS_MANAGE |
                                      LOOM_SERVE_HTTP_ACCESS_OBSERVE))) {
      return loom_serve_router_forbidden(router, claim);
    }
    const loom_serve_http_model_view_t view =
        !include_status ? LOOM_SERVE_HTTP_MODEL_DISCOVERY
        : (access & LOOM_SERVE_HTTP_ACCESS_MANAGE)
            ? LOOM_SERVE_HTTP_MODEL_MANAGEMENT
            : LOOM_SERVE_HTTP_MODEL_OBSERVATION;
    iree_string_builder_reset(output);
    iree_status_t status = iree_string_builder_append_cstring(
        output, "{\"object\":\"list\",\"data\":[");
    bool first = true;
    for (iree_host_size_t i = 0;
         i < router->driver.runtime.capacity && iree_status_is_ok(status);
         ++i) {
      const loom_serve_registered_model_t* model =
          loom_serve_router_model_at(router, i);
      if (!model->service.name.size ||
          (!include_status && !loom_serve_router_model_is_published(model))) {
        continue;
      }
      if (!first) {
        status = iree_string_builder_append_cstring(output, ",");
      }
      first = false;
      if (iree_status_is_ok(status)) {
        status = loom_serve_http_model_write_json(model, view, output);
      }
    }
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_cstring(output, "]");
    }
    if (iree_status_is_ok(status) && include_status) {
      status = iree_string_builder_append_cstring(output, ",\"server\":");
      if (iree_status_is_ok(status)) {
        status = loom_serve_router_describe_server(router, output);
      }
    }
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_cstring(output, "}");
    }
    if (iree_status_is_ok(status)) {
      status = loom_serve_router_reply_json(claim, LOOM_SERVE_HTTP_STATUS_OK,
                                            include_status,
                                            iree_string_builder_view(output));
    } else {
      loom_serve_http_claim_abort(claim);
    }
    return status;
  }
  const bool checkpoint =
      iree_string_view_starts_with(path, IREE_SV("/v1/checkpoints/"));
  const bool drain = iree_string_view_equal(path, IREE_SV("/v1/models/drain"));
  const bool undrain =
      iree_string_view_equal(path, IREE_SV("/v1/models/undrain"));
  const bool unregister =
      iree_string_view_equal(path, IREE_SV("/v1/models/unregister"));
  const bool deactivate =
      iree_string_view_equal(path, IREE_SV("/v1/models/deactivate"));
  const bool trim = iree_string_view_equal(path, IREE_SV("/v1/models/trim"));
  const bool activate =
      iree_string_view_equal(path, IREE_SV("/v1/models/activate"));
  const bool pin = iree_string_view_equal(path, IREE_SV("/v1/models/pin"));
  const bool unpin = iree_string_view_equal(path, IREE_SV("/v1/models/unpin"));
  const bool component_control = activate || deactivate || pin || unpin;
  const bool model_control =
      component_control || trim || drain || undrain || unregister;
  const bool post = iree_string_view_equal(request->method, IREE_SV("POST"));
  if ((!checkpoint && !post) ||
      (checkpoint && !post &&
       !iree_string_view_equal(request->method, IREE_SV("DELETE")))) {
    return loom_serve_http_response_reject(
        claim, LOOM_SERVE_HTTP_STATUS_NOT_FOUND,
        IREE_SV("unknown service endpoint"), output);
  }
  const bool remove_voice =
      iree_string_view_equal(path, IREE_SV("/v1/audio/voices/remove"));
  const bool control =
      iree_string_view_starts_with(path, IREE_SV("/v1/models/")) ||
      iree_string_view_starts_with(path, IREE_SV("/v1/pools/")) ||
      iree_string_view_starts_with(path, IREE_SV("/v1/devices/")) ||
      iree_string_view_equal(path, IREE_SV("/v1/audio/voices")) || remove_voice;
  if (!(access & (control ? LOOM_SERVE_HTTP_ACCESS_MANAGE
                          : LOOM_SERVE_HTTP_ACCESS_INFER))) {
    return loom_serve_router_forbidden(router, claim);
  }
  if (post && iree_string_view_equal(path, IREE_SV("/v1/models/register"))) {
    return loom_serve_router_register(router, claim, request);
  }
  const bool trim_pool =
      iree_string_view_equal(path, IREE_SV("/v1/pools/trim"));
  const bool trim_programs =
      iree_string_view_equal(path, IREE_SV("/v1/devices/trim"));
  // Reject forms before borrowing contiguous JSON or holding a model claim.
  if (request->multipart &&
      (model_control || trim_pool || trim_programs || remove_voice ||
       loom_serve_router_is_tokenization(path) ||
       loom_serve_service_path_requires_json(path))) {
    return loom_serve_http_response_reject(
        claim, LOOM_SERVE_HTTP_STATUS_UNSUPPORTED_MEDIA_TYPE,
        IREE_SV("this operation requires a JSON body"), output);
  }
  if (trim_pool || trim_programs) {
    return loom_serve_router_trim(router, claim, request,
                                  trim_pool ? LOOM_SERVE_ROUTER_TRIM_POOL
                                            : LOOM_SERVE_ROUTER_TRIM_PROGRAMS);
  }
  iree_string_view_t name;
  bool has_name;
  loom_serve_removal_t removal = LOOM_SERVE_REMOVAL_DRAIN;
  loom_serve_model_component_t component = LOOM_SERVE_MODEL_COMPONENT_PRIMARY;
  if (checkpoint) {
    has_name = loom_serve_http_request_lookup_header(
        request, IREE_SV("X-Loom-Model"), &name);
    if (!has_name && loom_serve_registry_count(router->driver.registry) != 1) {
      return loom_serve_http_response_reject(
          claim, LOOM_SERVE_HTTP_STATUS_BAD_REQUEST,
          IREE_SV("checkpoint operations require X-Loom-Model"), output);
    }
  } else {
    iree_string_view_t explanation = iree_string_view_empty();
    iree_status_t status = loom_serve_router_read_model(
        request, model_control, unregister ? &removal : NULL,
        component_control ? &component : NULL, output, &name, &explanation);
    has_name = name.data != NULL;
    if (iree_status_is_ok(status) && !has_name) {
      const iree_host_size_t count =
          loom_serve_registry_count(router->driver.registry);
      if (!loom_serve_router_is_tokenization(path)) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "request requires a nonempty model string");
      } else if (count == 0) {
        status =
            iree_make_status(IREE_STATUS_NOT_FOUND, "no models are registered");
      } else if (count > 1) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "multiple models are registered. Specify a "
                                  "model ID from GET /v1/models");
      }
      explanation = iree_status_message(status);
    }
    if (!iree_status_is_ok(status)) {
      return loom_serve_http_response_error(router->server, claim, status,
                                            explanation, output);
    }
  }
  // An omitted selector reaches this lookup only for a single registration.
  // Its ordinary admission and lifetime rules still apply.
  for (iree_host_size_t i = 0; i < router->driver.runtime.capacity; ++i) {
    loom_serve_registered_model_t* state =
        loom_serve_router_model_at(router, i);
    if (state->service.name.size &&
        (!has_name || iree_string_view_equal(name, state->service.name))) {
      if (model_control) {
        iree_string_view_t expected;
        char storage[36];
        if (loom_serve_http_request_lookup_header(
                request, IREE_SV("X-Loom-If-Admission"), &expected) &&
            (!state->incarnation || state->removal ||
             !iree_string_view_equal(
                 expected,
                 loom_serve_http_model_admission_revision(state, storage)))) {
          return loom_serve_http_response_reject(
              claim, LOOM_SERVE_HTTP_STATUS_PRECONDITION_FAILED,
              IREE_SV(
                  "registration or admission changed; refresh before retrying"),
              output);
        }
      }
      if (unregister || trim) {
        iree_status_t status = unregister
                                   ? loom_serve_registry_remove(state, removal)
                                   : loom_serve_registry_trim(state);
        if (!iree_status_is_ok(status)) {
          return loom_serve_http_response_management_error(
              router->server, claim, status, output);
        }
        return loom_serve_router_send_model(
            router, state, claim,
            unregister || state->deactivating_components
                ? LOOM_SERVE_HTTP_STATUS_ACCEPTED
                : LOOM_SERVE_HTTP_STATUS_OK,
            LOOM_SERVE_HTTP_MODEL_MANAGEMENT);
      }
      if (pin || unpin) {
        iree_status_t status =
            loom_serve_registry_set_pinned(state, component, pin);
        if (!iree_status_is_ok(status)) {
          return loom_serve_http_response_management_error(
              router->server, claim, status, &router->output);
        }
        return loom_serve_router_send_model(router, state, claim,
                                            LOOM_SERVE_HTTP_STATUS_OK,
                                            LOOM_SERVE_HTTP_MODEL_MANAGEMENT);
      }
      if (deactivate || activate) {
        iree_status_t status =
            activate ? loom_serve_registry_activate(state, component)
                     : loom_serve_registry_deactivate(state, component);
        if (!iree_status_is_ok(status)) {
          return loom_serve_http_response_management_error(
              router->server, claim, status, &router->output);
        }
        return loom_serve_router_send_model(router, state, claim,
                                            LOOM_SERVE_HTTP_STATUS_ACCEPTED,
                                            LOOM_SERVE_HTTP_MODEL_MANAGEMENT);
      }
      if (drain || undrain) {
        if (undrain &&
            state->parameter_operation != LOOM_SERVE_PARAMETER_OPERATION_NONE) {
          return loom_serve_http_response_reject(
              claim, LOOM_SERVE_HTTP_STATUS_CONFLICT,
              IREE_SV("parameter operation is still pending"), output);
        }
        if (state->removal || (undrain && !iree_status_is_ok(state->status))) {
          return loom_serve_http_response_reject(
              claim, LOOM_SERVE_HTTP_STATUS_CONFLICT,
              IREE_SV("removing or failed registrations cannot be reopened"),
              output);
        }
        loom_serve_registry_set_admission_closed(state, drain);
        return loom_serve_router_send_model(router, state, claim,
                                            LOOM_SERVE_HTTP_STATUS_OK,
                                            LOOM_SERVE_HTTP_MODEL_MANAGEMENT);
      }
      if (state->removal || !iree_status_is_ok(state->status)) {
        return loom_serve_router_reject_unavailable_model(router, claim, state);
      }
      if (!state->service.http.endpoint &&
          !loom_serve_router_is_tokenization(path)) {
        return loom_serve_http_response_reject(
            claim, LOOM_SERVE_HTTP_STATUS_NOT_FOUND,
            IREE_SV("model has no HTTP inference endpoint"), output);
      }
      if ((remove_voice && state->service.kind == LOOM_SERVICE_KIND_SPEECH) ||
          (checkpoint && !post &&
           (state->service.kind == LOOM_SERVICE_KIND_TEXT ||
            state->service.kind == LOOM_SERVICE_KIND_SEQUENCE))) {
        // Deletion releases retained state without opening inference. The
        // owning modality validates and retires its retained references.
        if (state->phase != LOOM_SERVE_REGISTRATION_READY) {
          return loom_serve_http_response_reject(
              claim, LOOM_SERVE_HTTP_STATUS_NOT_FOUND,
              IREE_SV("unprepared model has no retained state"), output);
        }
        loom_serve_router_admit(router, i, claim, request);
        return iree_ok_status();
      }
      if (!loom_serve_registry_can_admit(state) || state->held_count) {
        if (router->held.count == router->held.capacity ||
            router->held.count + router->logs.count +
                    loom_serve_http_live_count(router->live) +
                    loom_serve_http_variants_claims(router->variants) ==
                router->logs.capacity) {
          return loom_serve_http_response_reject(
              claim, LOOM_SERVE_HTTP_STATUS_TOO_MANY_REQUESTS,
              IREE_SV("model admission holding capacity is full"), output);
        }
        const bool demands_parameters =
            post && loom_serve_service_path_demands_parameters(
                        state->service.kind, path);
        router->held.values[router->held.count++] =
            (loom_serve_router_held_request_t){
                .claim = claim,
                .request = request,
                .service_index = i,
                .demands_parameters = demands_parameters,
            };
        ++state->held_count;
        state->parameter_demand_count += demands_parameters;
        return iree_ok_status();
      }
      loom_serve_router_admit(router, i, claim, request);
      return iree_ok_status();
    }
  }
  return loom_serve_http_response_model_not_found(router->server, claim, name,
                                                  output);
}

static iree_status_t loom_serve_router_observe_model(void* self,
                                                     iree_host_size_t index,
                                                     bool stopping,
                                                     bool* out_progress) {
  loom_serve_router_t* router = self;
  router->driver.runtime.stopping |=
      loom_serve_http_server_is_stopping(router->server);
  iree_status_t status = loom_serve_http_variants_advance(
      router->variants, index, stopping || router->driver.runtime.stopping,
      &router->output, out_progress);
  loom_serve_router_consume_request_status(router, status);
  return iree_ok_status();
}

static void loom_serve_router_advance(
    void* self, const iree_task_worker_context_t* context,
    iree_task_process_drain_result_t* result) {
  loom_serve_router_t* router = self;
  bool* out_progress = &result->did_work;
  router->driver.runtime.stopping |=
      loom_serve_http_server_is_stopping(router->server);
  router->driver.runtime.status = iree_status_join(
      router->driver.runtime.status,
      loom_runtime_device_group_advance(router->resources.device_group));
  router->driver.runtime.stopping |=
      !iree_status_is_ok(router->driver.runtime.status);
  *out_progress = false;
  loom_serve_router_tokenizations_collect(router, out_progress);
  loom_serve_router_held_collect(router, out_progress);
  for (iree_host_size_t i = 0;
       i < router->request_capacity && !router->driver.runtime.stopping; ++i) {
    loom_serve_http_claim_t* claim =
        loom_serve_http_server_take_request(router->server);
    if (!claim) {
      break;
    }
    loom_serve_router_consume_request_status(
        router, loom_serve_router_route(router, claim));
    router->driver.runtime.stopping =
        !iree_status_is_ok(router->driver.runtime.status) ||
        loom_serve_http_server_is_stopping(router->server);
    *out_progress = true;
  }
  bool service_progress = false;
  loom_serve_driver_advance(
      &router->driver,
      (loom_runtime_wake_callback_t){loom_serve_router_wake, router},
      (loom_serve_registry_observer_t){
          .self = router,
          .observe = loom_serve_router_observe_model,
      },
      &service_progress);
  *out_progress |= service_progress;
  loom_serve_router_consume_request_status(
      router, loom_serve_router_logs_advance(router, out_progress));
  loom_serve_http_live_advance(router->live, router->driver.runtime.stopping,
                               router->request_capacity, out_progress);
  bool maintenance_progress = false;
  router->driver.runtime.status = iree_status_join(
      router->driver.runtime.status,
      loom_serve_maintenance_advance(&router->maintenance,
                                     router->driver.runtime.stopping,
                                     &maintenance_progress));
  router->driver.runtime.stopping |=
      !iree_status_is_ok(router->driver.runtime.status);
  *out_progress |= maintenance_progress;
  if (router->driver.runtime.stopping) {
    loom_serve_router_held_collect(router, out_progress);
  }
  bool pending = router->tokenizations != NULL || router->held.count != 0 ||
                 router->logs.count != 0 ||
                 loom_serve_http_variants_pending(router->variants);
  pending |=
      loom_runtime_device_group_is_pending(router->resources.device_group);
  pending |= loom_serve_maintenance_is_pending(&router->maintenance);
  pending |= loom_serve_http_live_is_pending(router->live);
  pending |= loom_serve_driver_collect(&router->driver, out_progress);
  if (router->driver.runtime.stopping && !pending &&
      !loom_serve_http_server_has_pending_responses(router->server)) {
    loom_serve_maintenance_set_observer(&router->maintenance,
                                        (loom_runtime_wake_callback_t){0});
    loom_runtime_device_group_set_observer(router->resources.device_group,
                                           (loom_runtime_wake_callback_t){0});
    loom_serve_driver_set_observer(&router->driver,
                                   (loom_runtime_wake_callback_t){0});
    loom_serve_http_server_set_observer(router->server,
                                        (loom_runtime_wake_callback_t){0});
    result->completed = true;
  }
}

static void loom_serve_router_start(void* self) {
  loom_serve_router_t* router = self;
  const loom_runtime_wake_callback_t observer = {loom_serve_router_wake,
                                                 router};
  loom_serve_maintenance_set_observer(&router->maintenance, observer);
  loom_runtime_device_group_set_observer(router->resources.device_group,
                                         observer);
  loom_serve_driver_set_observer(&router->driver, observer);
  loom_serve_http_server_set_observer(router->server, observer);
}

iree_status_t loom_serve_router_run(iree_task_executor_t* executor,
                                    loom_serve_http_server_t* server,
                                    loom_serve_registry_t* registry,
                                    loom_serve_router_options_t options,
                                    iree_allocator_t host_allocator) {
  if (!options.request_quota ||
      options.holding_capacity >=
          loom_serve_http_server_connection_capacity(server)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "router requires a positive request quota and "
                            "holding capacity below transport capacity");
  }
  loom_serve_router_t router = {
      .host_allocator = host_allocator,
      .server = server,
      .resources = options.resources,
      .request_capacity = options.request_quota,
      .held = {.capacity = options.holding_capacity},
      .logs = {.capacity =
                   loom_serve_http_server_connection_capacity(server) - 1}};
  loom_serve_driver_initialize(registry, &router.driver);
  iree_status_t status = loom_serve_maintenance_initialize(
      options.resources.device_group, options.resources.idle_policy_count,
      options.resources.idle_policies, &router.maintenance);
  if (iree_status_is_ok(status) && options.holding_capacity) {
    status = iree_allocator_malloc_array(
        host_allocator, options.holding_capacity, sizeof(*router.held.values),
        (void**)&router.held.values);
  }
  if (iree_status_is_ok(status) && router.logs.capacity) {
    status = iree_allocator_malloc_array(host_allocator, router.logs.capacity,
                                         sizeof(*router.logs.values),
                                         (void**)&router.logs.values);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_http_variants_allocate(server, registry, host_allocator,
                                               &router.variants);
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_maintenance_deinitialize(&router.maintenance);
    iree_allocator_free(host_allocator, router.logs.values);
    iree_allocator_free(host_allocator, router.held.values);
    return status;
  }
  iree_string_builder_initialize(host_allocator, &router.output);
  iree_task_owner_initialize(executor, loom_serve_router_advance, &router,
                             &router.owner);
  iree_task_owner_call(&router.owner, loom_serve_router_start, &router);
  iree_task_owner_await(&router.owner);
  iree_string_builder_deinitialize(&router.output);
  loom_serve_maintenance_deinitialize(&router.maintenance);
  loom_serve_http_variants_free(router.variants);
  loom_serve_http_live_free(router.live);
  iree_allocator_free(host_allocator, router.logs.values);
  iree_allocator_free(host_allocator, router.held.values);
  iree_task_owner_deinitialize(&router.owner);
  return router.driver.runtime.status;
}
