// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/media_projector.h"

#include <string.h>

#include "loom/runtime/execution/wait.h"
#include "loom/runtime/host/readiness.h"
#include "loom/service/media/image_request.h"
#include "loom/service/outcome.h"
#include "loom/service/prepared_request.h"

typedef struct loom_serve_text_media_projection_result_t {
  // Owned cohort reference, independent of producer parameter residency.
  loom_service_finite_result_t* result;
  // Original projection ordinal in that cohort, including cancelled peers.
  uint32_t result_index;
  // A preparation-window job owns this projection until publication/removal.
  bool selected;
} loom_serve_text_media_projection_result_t;

struct loom_serve_text_media_request_t {
  // Allocator for this single request allocation.
  iree_allocator_t host_allocator;
  // Pending chat lending its compressed inputs through language admission.
  loom_serve_text_chat_t* chat;
  // One owned result reference per source projection.
  loom_serve_text_media_projection_result_t* results;
  // Sorted source input spans rebuilt when retained input coordinates change.
  loom_serve_text_media_input_span_t* spans;
  // Number of allocated projection/coordinate records.
  iree_host_size_t count;
  // First projection still needed by prefill. Checked source spans name a
  // contiguous suffix of chat projections; no parallel ordinal array is
  // necessary.
  iree_host_size_t first_projection;
  // Current immutable view borrowed by epoch submission.
  loom_serve_text_media_input_t input;
  // Captured language continuation footprint, excluding image features.
  uint64_t consumer_bytes;
  // The declared producer and consumer fit only as sequential phases. Keep
  // future results private until producer completion releases its residency.
  bool await_producer;
  // CPU planning has settled the bound suffix, including a failed forecast.
  bool forecasted;
  // One selected cohort may share output backing with peers. All subsequent
  // cohorts are private, bounding retained peer storage independently of the
  // number of projections and preparation windows.
  bool shared_cohort;
  // While preparing, the CPU borrower owns all projection results for this
  // request. The serialized owner regains access at readiness.
  loom_serve_text_preparation_t preparation;
};

static iree_const_byte_span_t loom_serve_text_media_projection_metadata(
    const loom_serve_text_chat_t* chat,
    const loom_serve_text_media_projection_t* projection) {
  return iree_make_const_byte_span(
      projection->metadata_length
          ? iree_string_builder_buffer(&chat->projections.metadata) +
                projection->metadata_offset
          : NULL,
      projection->metadata_length);
}

// Sizing, forecasting, and realization all see the same inspected frames.
static loom_service_media_image_request_t loom_serve_text_media_image_request(
    const loom_serve_text_chat_t* chat, iree_host_size_t index) {
  const loom_serve_text_media_projection_t* projection =
      &chat->projections.values[index];
  return (loom_service_media_image_request_t){
      .image_count = projection->image_count,
      .images = &chat->images.values[projection->image_begin].input,
      .image_stride = sizeof(*chat->images.values),
      .metadata = loom_serve_text_media_projection_metadata(chat, projection),
      .output_rows = projection->feature_count,
  };
}

iree_status_t loom_serve_text_media_request_allocate(
    loom_serve_text_chat_t* chat, iree_allocator_t host_allocator,
    loom_serve_text_media_request_t** out_request) {
  *out_request = NULL;
  iree_host_size_t length = 0, results_offset = 0, spans_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(loom_serve_text_media_request_t), &length,
      IREE_STRUCT_FIELD(chat->projections.count,
                        loom_serve_text_media_projection_result_t,
                        &results_offset),
      IREE_STRUCT_FIELD(chat->projections.count,
                        loom_serve_text_media_input_span_t, &spans_offset)));
  uint8_t* storage = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, length, (void**)&storage));
  loom_serve_text_media_request_t* request = (void*)storage;
  *request = (loom_serve_text_media_request_t){
      .host_allocator = host_allocator,
      .chat = chat,
      .results = (void*)(storage + results_offset),
      .spans = (void*)(storage + spans_offset),
      .count = chat->projections.count,
  };
  *out_request = request;
  return iree_ok_status();
}

bool loom_serve_text_media_request_bind(
    loom_serve_text_media_request_t* request,
    const loom_serve_text_input_t* input, iree_host_size_t consumed) {
  const iree_host_size_t previous_first = request->first_projection;
  request->first_projection = request->count;
  request->input = (loom_serve_text_media_input_t){.spans = request->spans};
  bool ready = true;
  for (iree_host_size_t i = 0; i < input->media_span_count; ++i) {
    const loom_serve_text_media_span_t* span = &input->media_spans[i];
    if ((iree_host_size_t)span->input_offset + span->input_count <= consumed) {
      continue;
    }
    const uint32_t index = span->projection_index;
    const loom_serve_text_media_projection_t* projection =
        &request->chat->projections.values[index];
    const loom_serve_text_media_projection_result_t* projected =
        &request->results[index];
    const iree_host_size_t position = request->input.span_count++;
    if (!position) {
      request->first_projection = index;
    }
    request->spans[position] = (loom_serve_text_media_input_span_t){
        .input_offset = span->input_offset,
        .input_count = span->input_count,
        .request_index = projected->result_index,
        .result = projected->result,
        .metadata = loom_serve_text_media_projection_metadata(request->chat,
                                                              projection),
    };
    ready &= projected->result != NULL;
  }
  // A declined prefix reservation can expose earlier projections. Forecast
  // the expanded suffix including the features already produced for it.
  if (request->first_projection < previous_first) {
    request->forecasted = false;
  }
  return ready;
}

void loom_serve_text_media_request_begin(
    loom_serve_text_media_request_t* request) {
  if (!request) {
    return;
  }
  // From here on, accepted prefill can consume the retained features.
  for (iree_host_size_t i = 0; i < request->count; ++i) {
    loom_service_finite_result_resolve_pending(request->results[i].result);
    if (i < request->first_projection) {
      loom_service_finite_result_release(request->results[i].result);
      request->results[i].result = NULL;
    }
  }
  request->chat = NULL;
}

loom_serve_text_preparation_t loom_serve_text_media_request_take_preparation(
    loom_serve_text_media_request_t* request) {
  if (!request) {
    return (loom_serve_text_preparation_t){0};
  }
  loom_serve_text_preparation_t preparation = request->preparation;
  request->preparation = (loom_serve_text_preparation_t){0};
  preparation.location.stage = LOOM_SERVE_TEXT_REQUEST_STAGE_MEDIA;
  return preparation;
}

const loom_serve_text_media_input_t* loom_serve_text_media_request_input(
    const loom_serve_text_media_request_t* request) {
  return request ? &request->input : NULL;
}

bool loom_serve_text_media_request_consume(
    loom_serve_text_media_request_t* request, iree_host_size_t consumed) {
  if (!request || !request->input.span_count) {
    return false;
  }
  while (request->input.span_count) {
    const loom_serve_text_media_input_span_t* span = request->input.spans;
    if ((iree_host_size_t)span->input_offset + span->input_count > consumed) {
      break;
    }
    loom_serve_text_media_projection_result_t* projected =
        &request->results[request->first_projection++];
    loom_service_finite_result_release(projected->result);
    projected->result = NULL;
    ++request->input.spans;
    --request->input.span_count;
  }
  return !request->input.span_count;
}

void loom_serve_text_media_request_free(
    loom_serve_text_media_request_t* request) {
  if (!request) {
    return;
  }
  for (iree_host_size_t i = 0; i < request->count; ++i) {
    if (request->chat) {
      loom_service_finite_result_resolve_pending(request->results[i].result);
    }
    loom_service_finite_result_release(request->results[i].result);
  }
  iree_status_free(request->preparation.result.status);
  iree_allocator_free(request->host_allocator, request);
}

typedef struct loom_serve_text_media_job_t {
  // Borrowed request until publication/cancellation; CPU decode borrows chat.
  loom_serve_text_media_request_t* request;
  // Checked projection ordinal, independent of input-coordinate changes.
  uint32_t projection_index;
  // Expected source feature count, captured before request detachment.
  iree_host_size_t rows;
  // Owned source input, which can itself retain the decoded packet.
  loom_service_prepared_request_t prepared;
} loom_serve_text_media_job_t;

typedef enum loom_serve_text_media_phase_e {
  MEDIA_GATHER = 0,
  MEDIA_PREPARING,
  MEDIA_PREPARED,
  MEDIA_BATCHING,
  MEDIA_SPECIALIZING,
  MEDIA_WAITING,
  MEDIA_RUNNING,
  MEDIA_COLLECTING,
  MEDIA_FAILED,
} loom_serve_text_media_phase_t;

struct loom_serve_text_media_projector_t {
  // Allocator owning this single bounded window allocation.
  iree_allocator_t host_allocator;
  // Borrowed component model; its owner excludes trim during these loans.
  loom_service_finite_model_t* model;
  // Independent publication channels, never serialized behind text readiness.
  loom_runtime_readiness_t readiness;
  // Finite preparation borrower, independent of accepted device readiness.
  loom_runtime_readiness_task_t cpu_task;
  // Captured producer execution frontier through result collection.
  loom_runtime_execution_wait_t device_wait;
  // Exclusive producer/VM phase.
  loom_serve_text_media_phase_t phase;
  // Maximum projections in one host preparation window.
  iree_host_size_t capacity;
  // Exact decoded packet bytes selected into the gathering window.
  iree_host_size_t packet_bytes;
  // Populated window extent, retaining holes until the window drains.
  iree_host_size_t count;
  // Stable projection records across source preparation and cohort execution.
  loom_serve_text_media_job_t* jobs;
  // Selected compatible cohort, or valid codec inputs during CPU preparation.
  loom_serve_text_media_job_t** cohort;
  // Number of selected source requests.
  iree_host_size_t cohort_count;
  // Owned running-cohort result, including unpublished cancelled peer rows.
  // Failed readiness retains it through the owner's normal retirement path.
  loom_service_finite_result_t* result;
  // Contiguous codec descriptors borrowing the selected jobs.
  loom_service_media_image_request_t* requests;
  // Codec result buffers transferred into jobs after realization.
  iree_vm_buffer_t** packets;
  // Per-projection realization results transferred into jobs.
  iree_status_t* statuses;
  // Contiguous borrowed source arguments for the selected device cohort.
  loom_service_prepared_request_t* prepared;
  // Expected feature counts for the selected device cohort.
  iree_host_size_t* rows;
};

iree_status_t loom_serve_text_media_projector_allocate(
    loom_service_finite_model_t* model, iree_host_size_t capacity,
    iree_task_executor_t* executor, iree_async_proactor_t* proactor,
    loom_runtime_wake_callback_t observer, iree_allocator_t host_allocator,
    loom_serve_text_media_projector_t** out_projector) {
  *out_projector = NULL;
  capacity = (iree_host_size_t)iree_min(
      capacity, loom_service_finite_model_batch_limit(model));
  capacity = iree_min(capacity, UINT32_MAX);
  iree_host_size_t length = 0, jobs_offset = 0, cohort_offset = 0,
                   requests_offset = 0, packets_offset = 0, statuses_offset = 0,
                   prepared_offset = 0, rows_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(loom_serve_text_media_projector_t), &length,
      IREE_STRUCT_FIELD(capacity, loom_serve_text_media_job_t, &jobs_offset),
      IREE_STRUCT_FIELD(capacity, loom_serve_text_media_job_t*, &cohort_offset),
      IREE_STRUCT_FIELD(capacity, loom_service_media_image_request_t,
                        &requests_offset),
      IREE_STRUCT_FIELD(capacity, iree_vm_buffer_t*, &packets_offset),
      IREE_STRUCT_FIELD(capacity, iree_status_t, &statuses_offset),
      IREE_STRUCT_FIELD(capacity, loom_service_prepared_request_t,
                        &prepared_offset),
      IREE_STRUCT_FIELD(capacity, iree_host_size_t, &rows_offset)));
  uint8_t* storage = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_aligned(
      host_allocator, length, iree_alignof(loom_serve_text_media_projector_t),
      0, (void**)&storage));
  loom_serve_text_media_projector_t* projector = (void*)storage;
  *projector = (loom_serve_text_media_projector_t){
      .host_allocator = host_allocator,
      .model = model,
      .capacity = capacity,
      .jobs = (void*)(storage + jobs_offset),
      .cohort = (void*)(storage + cohort_offset),
      .requests = (void*)(storage + requests_offset),
      .packets = (void*)(storage + packets_offset),
      .statuses = (void*)(storage + statuses_offset),
      .prepared = (void*)(storage + prepared_offset),
      .rows = (void*)(storage + rows_offset),
  };
  loom_runtime_readiness_initialize(executor, proactor, &projector->readiness);
  loom_runtime_readiness_set_observer(&projector->readiness, observer);
  loom_service_finite_model_set_observer(model, observer);
  *out_projector = projector;
  return iree_ok_status();
}

bool loom_serve_text_media_projector_offer(
    loom_serve_text_media_projector_t* projector,
    loom_serve_text_media_request_t* request, uint64_t consumer_bytes) {
  if (projector->phase != MEDIA_GATHER) {
    return false;
  }
  if (request->preparation.result.work != LOOM_SERVICE_WORK_COMPLETED) {
    return true;
  }
  request->consumer_bytes = consumer_bytes;
  const iree_host_size_t budget =
      loom_service_finite_model_input_capacity(projector->model);
  for (iree_host_size_t i = 0; i < request->input.span_count; ++i) {
    const uint32_t index = (uint32_t)(request->first_projection + i);
    loom_serve_text_media_projection_result_t* projected =
        &request->results[index];
    if (projected->result || projected->selected) {
      continue;
    }
    const loom_service_media_image_request_t images =
        loom_serve_text_media_image_request(request->chat, index);
    iree_host_size_t length = 0;
    iree_status_t status =
        loom_service_media_image_request_size(&images, &length);
    if (!iree_status_is_ok(status)) {
      loom_serve_text_preparation_decline(&request->preparation, status);
      return true;
    }
    if (projector->count == projector->capacity ||
        (projector->count && (projector->packet_bytes >= budget ||
                              length > budget - projector->packet_bytes))) {
      return false;
    }
    projector->jobs[projector->count++] = (loom_serve_text_media_job_t){
        .request = request,
        .projection_index = index,
        .rows = images.output_rows,
    };
    projector->packet_bytes += length;
    projected->selected = true;
  }
  return true;
}

// Forecast the complete suffix, not just this bounded decode window. A later
// cohort can specialize different commands while earlier output roots remain
// live. The source consumes image headers and its own resize metadata; no
// pixels, device compilation, or parameter activation are needed here.
static void loom_serve_text_media_request_forecast(
    loom_serve_text_media_request_t* request,
    loom_service_finite_model_t* model) {
  request->forecasted = true;
  const uint64_t limit = loom_service_finite_model_memory_limit(model);
  if (!loom_service_finite_model_has_memory_forecast(model)) {
    if (limit != UINT64_MAX) {
      loom_serve_text_preparation_decline(
          &request->preparation,
          iree_make_status(
              IREE_STATUS_UNIMPLEMENTED,
              "bounded image composition requires a source memory forecast"));
    }
    return;
  }
  const iree_host_size_t count = request->input.span_count;
  loom_service_prepared_request_t* descriptions = NULL;
  iree_status_t status =
      iree_allocator_malloc_array(request->host_allocator, count,
                                  sizeof(*descriptions), (void**)&descriptions);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_preparation_join(
        &request->preparation, LOOM_SERVICE_WORK_FAILED,
        IREE_SV("image preparation failed"), status);
    return;
  }
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    const loom_service_media_image_request_t images =
        loom_serve_text_media_image_request(request->chat,
                                            request->first_projection + i);
    status = loom_service_media_image_request_describe(
        &images, request->host_allocator, &descriptions[i].bytes);
  }
  iree_vm_buffer_t* ranges = NULL;
  iree_vm_buffer_t* packed = NULL;
  if (iree_status_is_ok(status)) {
    status = loom_service_prepared_requests_pack(
        count, descriptions, request->host_allocator, &ranges, &packed);
  }
  loom_service_finite_memory_forecast_t forecast;
  if (iree_status_is_ok(status)) {
    status = loom_service_finite_model_forecast_memory(model, ranges, packed,
                                                       &forecast);
  }
  iree_vm_buffer_release(ranges);
  iree_vm_buffer_release(packed);
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_service_prepared_request_release(&descriptions[i]);
  }
  iree_allocator_free(request->host_allocator, descriptions);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_preparation_join(
        &request->preparation, LOOM_SERVICE_WORK_FAILED,
        IREE_SV("image preparation failed"), status);
    return;
  }
  // Reject impossible sequential phases before selecting publication order.
  // Their combined footprint permits overlap within this request; neither
  // check reserves completion credit against independent peer requests.
  uint64_t available = limit;
  if (forecast.retained_bytes > available) {
    status = iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "retained image features exceed the serving memory limit");
  } else {
    available -= forecast.retained_bytes;
    if (forecast.private_peak_bytes > available ||
        forecast.expanded_bytes > available ||
        request->consumer_bytes > available - forecast.expanded_bytes) {
      status =
          iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                           "image producer or language continuation exceeds "
                           "the serving memory limit of %" PRIu64 " bytes",
                           limit);
    } else {
      request->await_producer =
          forecast.private_peak_bytes >
          available - forecast.expanded_bytes - request->consumer_bytes;
    }
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_text_preparation_join(
        &request->preparation, LOOM_SERVICE_WORK_DECLINED,
        IREE_SV("image composition exceeds the serving memory limit"), status);
  }
}

static iree_status_t loom_serve_text_media_projector_prepare(void* user_data) {
  loom_serve_text_media_projector_t* projector = user_data;
  iree_host_size_t valid_count = 0;
  for (iree_host_size_t i = 0; i < projector->count; ++i) {
    loom_serve_text_media_job_t* job = &projector->jobs[i];
    if (!job->request) {
      continue;
    }
    // A later sibling can exceed the packet extent during gathering after
    // this job was selected. Keep that result through the CPU loan.
    if (!job->request->forecasted &&
        job->request->preparation.result.work == LOOM_SERVICE_WORK_COMPLETED) {
      loom_serve_text_media_request_forecast(job->request, projector->model);
    }
    if (job->request->preparation.result.work != LOOM_SERVICE_WORK_COMPLETED) {
      continue;
    }
    projector->cohort[valid_count] = job;
    projector->requests[valid_count++] = loom_serve_text_media_image_request(
        job->request->chat, job->projection_index);
  }
  iree_status_t status = loom_service_media_image_request_create_batch(
      valid_count, projector->requests, projector->host_allocator,
      projector->packets, projector->statuses);
  // Checked projection ranges are disjoint. Retire all consumed files before
  // a source allocates its own pixel representation, even on a codec failure.
  for (iree_host_size_t i = 0; i < valid_count; ++i) {
    loom_serve_text_media_job_t* job = projector->cohort[i];
    loom_serve_text_chat_t* chat = job->request->chat;
    const loom_serve_text_media_projection_t* projection =
        &chat->projections.values[job->projection_index];
    for (iree_host_size_t j = 0; j < projection->image_count; ++j) {
      loom_service_media_image_input_release_data(
          &chat->images.values[projection->image_begin + j].input);
    }
  }
  for (iree_host_size_t i = 0; i < valid_count; ++i) {
    loom_serve_text_media_job_t* job = projector->cohort[i];
    iree_status_t decode = projector->statuses[i];
    if (!iree_status_is_ok(decode)) {
      // Layout was checked before gathering. Per-packet errors here are
      // either a codec refusing the input or failure to produce its pixels.
      const bool invalid = iree_status_is_invalid_argument(decode) ||
                           iree_status_is_out_of_range(decode) ||
                           iree_status_is_unimplemented(decode) ||
                           iree_status_is_data_loss(decode);
      if (invalid) {
        loom_serve_text_preparation_decline(&job->request->preparation, decode);
      } else {
        loom_serve_text_preparation_join(
            &job->request->preparation, LOOM_SERVICE_WORK_FAILED,
            IREE_SV("image decoding failed"), decode);
      }
    } else if (iree_status_is_ok(status)) {
      loom_service_input_rejection_t rejection = {0};
      status = loom_service_finite_model_prepare_request(
          projector->model, projector->packets[i], &job->prepared, &rejection);
      if (!iree_status_is_ok(rejection.status)) {
        const iree_string_view_t explanation = loom_service_input_explanation(
            rejection.status, rejection.has_explanation);
        loom_serve_text_preparation_join(&job->request->preparation,
                                         LOOM_SERVICE_WORK_DECLINED,
                                         explanation, rejection.status);
      }
    }
    // The packet owns its pixels. A returned VM view retains the packet
    // itself, and an independent source input no longer needs it.
    iree_vm_buffer_release(projector->packets[i]);
  }
  return status;
}

bool loom_serve_text_media_projector_start(
    loom_serve_text_media_projector_t* projector) {
  if (!projector || projector->phase != MEDIA_GATHER || !projector->count) {
    return false;
  }
  projector->phase = MEDIA_PREPARING;
  loom_runtime_readiness_schedule(&projector->readiness,
                                  loom_serve_text_media_projector_prepare,
                                  projector, &projector->cpu_task);
  return true;
}

bool loom_serve_text_media_projector_is_collecting(
    const loom_serve_text_media_projector_t* projector) {
  return !projector || projector->phase == MEDIA_GATHER;
}

bool loom_serve_text_media_projector_cancel(
    loom_serve_text_media_projector_t* projector,
    loom_serve_text_media_request_t* request) {
  if (!projector || !request) {
    return true;
  }
  for (iree_host_size_t i = 0; i < projector->count; ++i) {
    loom_serve_text_media_job_t* job = &projector->jobs[i];
    if (job->request != request) {
      continue;
    }
    if (projector->phase == MEDIA_PREPARING) {
      return false;
    }
    request->results[job->projection_index].selected = false;
    job->request = NULL;
  }
  return true;
}

bool loom_serve_text_media_projector_borrows(
    const loom_serve_text_media_projector_t* projector,
    const loom_serve_text_media_request_t* request) {
  if (!projector || !request || projector->phase != MEDIA_PREPARING) {
    return false;
  }
  for (iree_host_size_t i = 0; i < projector->count; ++i) {
    if (projector->jobs[i].request == request) {
      return true;
    }
  }
  return false;
}

static void loom_serve_text_media_job_release(
    loom_serve_text_media_job_t* job) {
  if (job->request) {
    job->request->results[job->projection_index].selected = false;
  }
  loom_service_prepared_request_release(&job->prepared);
  memset(job, 0, sizeof(*job));
}

static iree_status_t loom_serve_text_media_projector_batch(void* user_data) {
  loom_serve_text_media_projector_t* projector = user_data;
  return loom_service_finite_model_prepare_batch(
      projector->model, projector->cohort_count, projector->prepared,
      projector->rows);
}

static iree_status_t loom_serve_text_media_projector_collect(void* user_data) {
  loom_serve_text_media_projector_t* projector = user_data;
  return loom_service_finite_model_collect_batch(
      projector->model, projector->cohort_count, projector->prepared,
      projector->result);
}

static void loom_serve_text_media_projector_select(
    loom_serve_text_media_projector_t* projector) {
  uint64_t remaining = loom_service_finite_model_batch_limit(projector->model);
  uint64_t tag = 0;
  loom_serve_text_media_request_t* first_request = NULL;
  bool shared = false;
  projector->cohort_count = 0;
  for (iree_host_size_t i = 0; i < projector->count; ++i) {
    loom_serve_text_media_job_t* job = &projector->jobs[i];
    if (!job->request ||
        job->request->preparation.result.work != LOOM_SERVICE_WORK_COMPLETED) {
      loom_serve_text_media_job_release(job);
      continue;
    }
    if (!projector->cohort_count) {
      tag = job->prepared.tag;
      first_request = job->request;
    }
    if (job->prepared.tag != tag || job->prepared.units > remaining) {
      continue;
    }
    if (job->request != first_request &&
        (first_request->shared_cohort || job->request->shared_cohort)) {
      continue;
    }
    shared |= job->request != first_request;
    remaining -= job->prepared.units;
    const iree_host_size_t index = projector->cohort_count++;
    projector->cohort[index] = job;
    projector->prepared[index] = job->prepared;
    projector->rows[index] = job->rows;
  }
  if (projector->cohort_count) {
    // Commit sharing after selection so later projections of the same owners
    // remain eligible in this cohort. Cancellation cannot restore this credit:
    // a surviving peer may already retain the complete output root.
    if (shared) {
      for (iree_host_size_t i = 0; i < projector->cohort_count; ++i) {
        projector->cohort[i]->request->shared_cohort = true;
      }
    }
    projector->phase = MEDIA_BATCHING;
    loom_runtime_readiness_schedule(&projector->readiness,
                                    loom_serve_text_media_projector_batch,
                                    projector, &projector->cpu_task);
  } else {
    projector->count = 0;
    projector->packet_bytes = 0;
    projector->phase = MEDIA_GATHER;
  }
}

static void loom_serve_text_media_projector_retire_cohort(
    loom_serve_text_media_projector_t* projector) {
  loom_service_finite_result_release(projector->result);
  projector->result = NULL;
  projector->cohort_count = 0;
  projector->phase = MEDIA_PREPARED;
}

static void loom_serve_text_media_projector_complete(
    loom_serve_text_media_projector_t* projector) {
  for (iree_host_size_t i = 0; i < projector->cohort_count; ++i) {
    loom_serve_text_media_job_release(projector->cohort[i]);
  }
  loom_serve_text_media_projector_retire_cohort(projector);
}

static void loom_serve_text_media_projector_publish(
    loom_serve_text_media_projector_t* projector, bool completed) {
  for (iree_host_size_t i = 0; i < projector->cohort_count; ++i) {
    loom_serve_text_media_job_t* job = projector->cohort[i];
    if (!job->request ||
        !loom_service_finite_result_row_count(projector->result, i) ||
        (job->request->await_producer && !completed)) {
      continue;
    }
    loom_serve_text_media_projection_result_t* projected =
        &job->request->results[job->projection_index];
    projected->result =
        loom_service_finite_result_retain_pending(projector->result);
    projected->result_index = (uint32_t)i;
    projected->selected = false;
    job->request = NULL;
  }
}

static iree_status_t loom_serve_text_media_projector_submit(
    loom_serve_text_media_projector_t* projector) {
  loom_runtime_execution_frontier_t ready;
  IREE_RETURN_IF_ERROR(loom_service_finite_model_submit(
      projector->model, &projector->result, &ready));
  loom_serve_text_media_projector_publish(projector, false);
  IREE_RETURN_IF_ERROR(loom_runtime_execution_await(
      &projector->readiness, &ready, &projector->device_wait));
  projector->phase = MEDIA_RUNNING;
  return iree_ok_status();
}

bool loom_serve_text_media_projector_is_pending(
    const loom_serve_text_media_projector_t* projector) {
  return projector && (projector->phase == MEDIA_PREPARING ||
                       projector->phase == MEDIA_BATCHING ||
                       projector->phase == MEDIA_SPECIALIZING ||
                       projector->phase == MEDIA_RUNNING ||
                       projector->phase == MEDIA_COLLECTING);
}

void loom_serve_text_media_projector_set_observer(
    loom_serve_text_media_projector_t* projector,
    loom_runtime_wake_callback_t observer) {
  if (projector) {
    loom_runtime_readiness_set_observer(&projector->readiness, observer);
    loom_service_finite_model_set_observer(projector->model, observer);
  }
}

const char* loom_serve_text_media_projector_phase(
    const loom_serve_text_media_projector_t* projector) {
  if (!projector || !projector->count) {
    return NULL;
  }
  static const char* const phases[] = {
      "image_gather",  "image_prepare",    "image_prepared",
      "image_batch",   "image_specialize", "image_wait",
      "image_execute", "image_collect",    "image_failed",
  };
  return phases[projector->phase];
}

// Request-owned input/source preparation failures do not poison the language
// model. A failure with no remaining requester still propagates to the owner.
static iree_status_t loom_serve_text_media_projector_end_batch(
    iree_host_size_t count, loom_serve_text_media_job_t* const* jobs,
    loom_service_work_result_t work, iree_string_view_t summary,
    iree_status_t status) {
  loom_serve_text_media_request_t* first = NULL;
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_serve_text_media_request_t* request = jobs[i]->request;
    if (!request || request == first) {
      continue;
    }
    if (!first) {
      first = request;
    } else if (request->preparation.result.work ==
                   LOOM_SERVICE_WORK_COMPLETED ||
               (work == LOOM_SERVICE_WORK_FAILED &&
                request->preparation.result.work ==
                    LOOM_SERVICE_WORK_DECLINED)) {
      loom_serve_text_preparation_join(&request->preparation, work, summary,
                                       iree_status_clone(status));
    }
  }
  if (!first) {
    if (work == LOOM_SERVICE_WORK_DECLINED) {
      // An abandoned specialization refusal has no reply left to deliver.
      iree_status_free(status);
      return iree_ok_status();
    }
    return status;
  }
  loom_serve_text_preparation_join(&first->preparation, work, summary, status);
  return iree_ok_status();
}

iree_status_t loom_serve_text_media_projector_advance(
    loom_serve_text_media_projector_t* projector,
    loom_runtime_service_flags_t flags, bool* out_progress) {
  *out_progress = false;
  if (!projector || projector->phase == MEDIA_FAILED) {
    return iree_ok_status();
  }
  const bool stopping =
      iree_any_bit_set(flags, LOOM_RUNTIME_SERVICE_FLAG_STOPPING);
  iree_status_t status = iree_ok_status();
  if (projector->phase == MEDIA_PREPARING ||
      projector->phase == MEDIA_BATCHING ||
      projector->phase == MEDIA_COLLECTING) {
    if (!loom_runtime_readiness_take(&projector->readiness,
                                     &projector->cpu_task.result, &status)) {
      return status;
    }
    *out_progress = true;
    if (projector->phase == MEDIA_COLLECTING) {
      if (iree_status_is_ok(status)) {
        loom_service_finite_model_complete(projector->model);
        loom_serve_text_media_projector_publish(projector, true);
        for (iree_host_size_t i = 0; i < projector->cohort_count; ++i) {
          loom_serve_text_media_job_t* job = projector->cohort[i];
          job->prepared = projector->prepared[i];
          if (!job->request || !job->prepared.units) {
            loom_serve_text_media_job_release(job);
          }
        }
        loom_serve_text_media_projector_retire_cohort(projector);
      }
    } else if (projector->phase == MEDIA_PREPARING) {
      if (!iree_status_is_ok(status)) {
        for (iree_host_size_t i = 0; i < projector->count; ++i) {
          projector->cohort[i] = &projector->jobs[i];
        }
        status = loom_serve_text_media_projector_end_batch(
            projector->count, projector->cohort, LOOM_SERVICE_WORK_FAILED,
            IREE_SV("image preparation failed"), status);
      }
      // The CPU loan has published one result per owner. Selection drops
      // every sibling of a terminal request before forming the next cohort.
      projector->phase = MEDIA_PREPARED;
    } else if (!iree_status_is_ok(status)) {
      status = loom_serve_text_media_projector_end_batch(
          projector->cohort_count, projector->cohort, LOOM_SERVICE_WORK_FAILED,
          IREE_SV("image batch preparation failed"), status);
      loom_serve_text_media_projector_complete(projector);
    } else {
      projector->phase = MEDIA_SPECIALIZING;
    }
  } else if (projector->phase == MEDIA_RUNNING) {
    if (!loom_runtime_readiness_take(&projector->readiness,
                                     &projector->device_wait.wait.result,
                                     &status)) {
      return status;
    }
    *out_progress = true;
    if (iree_status_is_ok(status)) {
      projector->phase = MEDIA_COLLECTING;
      loom_runtime_readiness_schedule(&projector->readiness,
                                      loom_serve_text_media_projector_collect,
                                      projector, &projector->cpu_task);
    }
  }
  if (!iree_status_is_ok(status)) {
    projector->phase = MEDIA_FAILED;
    return status;
  }
  if (projector->phase == MEDIA_SPECIALIZING) {
    bool live = false;
    for (iree_host_size_t i = 0; i < projector->cohort_count; ++i) {
      live |= projector->cohort[i]->request != NULL;
    }
    const bool cancel = stopping || !live;
    loom_service_specialization_result_t result;
    const loom_service_specialization_flags_t specialization_flags =
        cancel ? LOOM_SERVICE_SPECIALIZATION_FLAG_CANCEL
               : LOOM_SERVICE_SPECIALIZATION_FLAG_NONE;
    status = loom_service_finite_model_advance_batch(
        projector->model, specialization_flags, &result);
    if (!iree_status_is_ok(status)) {
      loom_service_finite_model_release_batch(projector->model);
      projector->phase = MEDIA_FAILED;
      *out_progress = true;
    } else if (!iree_status_is_ok(result.rejection)) {
      loom_service_finite_model_release_batch(projector->model);
      status = loom_serve_text_media_projector_end_batch(
          projector->cohort_count, projector->cohort,
          LOOM_SERVICE_WORK_DECLINED,
          iree_make_cstring_view(result.rejection_summary), result.rejection);
      loom_serve_text_media_projector_complete(projector);
      *out_progress = true;
    } else if (result.complete) {
      if (cancel) {
        loom_service_finite_model_release_batch(projector->model);
        loom_serve_text_media_projector_complete(projector);
      } else {
        projector->phase = MEDIA_WAITING;
      }
      *out_progress = true;
    }
  }
  if (iree_status_is_ok(status) && projector->phase == MEDIA_WAITING) {
    bool live = false;
    for (iree_host_size_t i = 0; i < projector->cohort_count; ++i) {
      live |= projector->cohort[i]->request != NULL;
    }
    if (stopping || !live) {
      loom_runtime_residency_cancel_admission(
          loom_service_finite_model_residency(projector->model));
      loom_service_finite_model_release_batch(projector->model);
      loom_serve_text_media_projector_complete(projector);
      *out_progress = true;
    } else {
      loom_runtime_residency_admission_t admission;
      status = loom_runtime_residency_try_admit(
          loom_service_finite_model_residency(projector->model), &admission);
      if (iree_status_is_ok(status) &&
          admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
        status = loom_serve_text_media_projector_submit(projector);
        *out_progress = true;
      } else if (iree_status_is_ok(status) &&
                 admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY) {
        const iree_string_view_t explanation =
            IREE_SV("image projection exceeds available capacity");
        status = loom_serve_text_media_projector_end_batch(
            projector->cohort_count, projector->cohort,
            LOOM_SERVICE_WORK_DECLINED, explanation,
            iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, explanation.data));
        loom_runtime_residency_cancel_admission(
            loom_service_finite_model_residency(projector->model));
        loom_service_finite_model_release_batch(projector->model);
        loom_serve_text_media_projector_complete(projector);
        *out_progress = true;
      }
    }
  }
  if (!iree_status_is_ok(status)) {
    projector->phase = MEDIA_FAILED;
  } else if (stopping &&
             !loom_serve_text_media_projector_is_pending(projector)) {
    for (iree_host_size_t i = 0; i < projector->count; ++i) {
      loom_serve_text_media_job_release(&projector->jobs[i]);
    }
    projector->count = 0;
    projector->phase = MEDIA_GATHER;
  } else if (projector->phase == MEDIA_PREPARED) {
    loom_serve_text_media_projector_select(projector);
    *out_progress = true;
  }
  return status;
}

void loom_serve_text_media_projector_free(
    loom_serve_text_media_projector_t* projector) {
  if (!projector) {
    return;
  }
  loom_service_finite_model_set_observer(projector->model,
                                         (loom_runtime_wake_callback_t){0});
  for (iree_host_size_t i = 0; i < projector->count; ++i) {
    loom_serve_text_media_job_release(&projector->jobs[i]);
  }
  loom_runtime_readiness_deinitialize(&projector->readiness);
  loom_service_finite_result_release(projector->result);
  iree_allocator_free_aligned(projector->host_allocator, projector);
}
