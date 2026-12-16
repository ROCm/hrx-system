// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/image/http.h"

#include <inttypes.h>
#include <math.h>
#include <string.h>

#include "iree/base/internal/base64.h"
#include "iree/base/internal/json.h"
#include "iree/base/internal/unicode.h"
#include "loom/runtime/host/clock.h"
#include "loom/serve/http/json_error.h"
#include "loom/serve/service/endpoint.h"
#include "loom/serve/service/image/consumer.h"
#include "loom/serve/service/image/output.h"
#include "loom/serve/transport/http/request.h"
#include "loom/serve/transport/http/server.h"
#include "loom/service/json.h"
#include "loom/service/kind.h"
#include "loom/service/telemetry/record.h"

#define IMAGE_STRING (1u << IREE_JSON_VALUE_TYPE_STRING)
#define IMAGE_NUMBER (1u << IREE_JSON_VALUE_TYPE_NUMBER)
#define IMAGE_ARRAY (1u << IREE_JSON_VALUE_TYPE_ARRAY)

typedef struct loom_serve_image_field_t {
  // Literal protocol key, without JSON escapes.
  const char* name;
  // Accepted JSON types as bit positions.
  uint32_t types;
  // Borrowed raw JSON value; NULL data means absent.
  iree_string_view_t value;
} loom_serve_image_field_t;

typedef struct loom_serve_image_fields_t {
  // Accepted fields for this object, mutated once during enumeration.
  loom_serve_image_field_t* values;
  // Number of entries in values.
  iree_host_size_t count;
} loom_serve_image_fields_t;

static iree_status_t loom_serve_image_field_visit(void* user_data,
                                                  iree_string_view_t key,
                                                  iree_json_value_type_t type,
                                                  iree_string_view_t value) {
  loom_serve_image_fields_t* fields = user_data;
  for (iree_host_size_t i = 0; i < fields->count; ++i) {
    loom_serve_image_field_t* field = &fields->values[i];
    if (iree_string_view_equal(key, iree_make_cstring_view(field->name))) {
      if (field->value.data || !(field->types & (1u << type))) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "duplicate or wrongly typed image field '%s'",
                                field->name);
      }
      field->value = value;
      return iree_ok_status();
    }
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unsupported image field '%.*s'", (int)key.size,
                          key.data);
}

static iree_status_t loom_serve_image_lora_visit(void* user_data,
                                                 iree_host_size_t index,
                                                 iree_json_value_type_t type,
                                                 iree_string_view_t value) {
  iree_string_builder_t* selections = user_data;
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "each LoRA selection must be an object");
  }
  loom_serve_image_field_t values[] = {{"id", IMAGE_STRING},
                                       {"scale", IMAGE_NUMBER}};
  loom_serve_image_fields_t fields = {values, IREE_ARRAYSIZE(values)};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      value, loom_serve_image_field_visit, &fields));
  if (!values[0].value.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "LoRA selection requires a nonempty id");
  }
  float scale = 1.0f;
  if (values[1].value.data &&
      (!iree_string_view_atof(values[1].value, &scale) || !isfinite(scale))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "LoRA scale must be a finite F32 number");
  }
  const iree_host_size_t header_length = 16;
  const iree_host_size_t padding = 7;
  const iree_host_size_t maximum_length = (iree_host_size_t)iree_min(
      (uint64_t)IREE_HOST_SIZE_MAX, (uint64_t)INT64_MAX);
  if (values[0].value.size > maximum_length - header_length - padding ||
      selections->size >
          maximum_length - header_length - padding - values[0].value.size) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "LoRA selections exceed source buffer storage");
  }
  char* record = NULL;
  iree_host_size_t capacity = 0;
  IREE_RETURN_IF_ERROR(iree_string_builder_reserve_for_append(
      selections, header_length + values[0].value.size + padding, &record,
      &capacity));
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(
      iree_json_unescape_string(values[0].value, capacity - header_length,
                                record + header_length, &length));
  if (!iree_unicode_utf8_validate(
          iree_make_string_view(record + header_length, length))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "decoded LoRA id must be UTF-8");
  }
  const iree_host_size_t record_length =
      header_length + iree_host_align(length, 8);
  memset(record, 0, header_length);
  iree_unaligned_store_le_u64(record, length);
  iree_unaligned_store_le_f32(record + 8, scale);
  memset(record + header_length + length, 0,
         record_length - header_length - length);
  iree_string_builder_commit_append(selections, record_length);
  return iree_ok_status();
}

static iree_status_t loom_serve_image_request_decode(
    iree_string_view_t object,
    const loom_serve_image_request_options_t* options,
    loom_serve_image_request_t* request) {
  loom_serve_image_field_t fields[] = {
      {"prompt", IMAGE_STRING},         {"seed", IMAGE_STRING | IMAGE_NUMBER},
      {"loras", IMAGE_ARRAY},           {"model", IMAGE_STRING},
      {"size", IMAGE_STRING},           {"n", IMAGE_NUMBER},
      {"response_format", IMAGE_STRING}};
  loom_serve_image_fields_t object_fields = {fields, IREE_ARRAYSIZE(fields)};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      object, loom_serve_image_field_visit, &object_fields));
  if (!fields[0].value.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "image prompt is required");
  }
  if (fields[1].value.data) {
    IREE_RETURN_IF_ERROR(
        iree_json_parse_uint64(fields[1].value, &request->seed));
  }
  if (fields[2].value.data) {
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        fields[2].value, loom_serve_image_lora_visit, &request->loras));
  }
  if (fields[3].value.data &&
      !iree_string_view_equal(fields[3].value, options->model)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "select model '%.*s'",
                            (int)options->model.size, options->model.data);
  }
  request->width = options->width;
  request->height = options->height;
  if (fields[4].value.data) {
    const iree_string_view_t size = fields[4].value;
    iree_string_view_t dimensions[2];
    iree_string_view_split(size, 'x', &dimensions[0], &dimensions[1]);
    uint32_t values[2] = {0};
    for (iree_host_size_t i = 0; i < 2; ++i) {
      for (iree_host_size_t j = 0; j < dimensions[i].size; ++j) {
        const unsigned digit = (unsigned)(dimensions[i].data[j] - '0');
        if (digit > 9 || values[i] > (UINT32_MAX - digit) / 10) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "size requires positive decimal WIDTHxHEIGHT");
        }
        values[i] = values[i] * 10 + digit;
      }
    }
    request->width = values[0];
    request->height = values[1];
  }
  iree_host_size_t encoded_length = 0;
  IREE_RETURN_IF_ERROR(loom_serve_image_rgba8_png_size(
      request->width, request->height, &encoded_length));
  uint64_t count = 1;
  if (fields[5].value.data) {
    IREE_RETURN_IF_ERROR(iree_json_parse_uint64(fields[5].value, &count));
  }
  if (count != 1 ||
      (fields[6].value.data &&
       !iree_string_view_equal(fields[6].value, IREE_SV("b64_json")))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "select n=1 and response_format='b64_json'");
  }
  char* decoded = NULL;
  iree_host_size_t capacity = 0;
  IREE_RETURN_IF_ERROR(iree_string_builder_reserve_for_append(
      &request->prompt, fields[0].value.size, &decoded, &capacity));
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(
      iree_json_unescape_string(fields[0].value, capacity, decoded, &length));
  iree_string_builder_commit_append(&request->prompt, length);
  if (!iree_unicode_utf8_validate(iree_string_builder_view(&request->prompt))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "decoded prompt must be UTF-8");
  }
  return iree_ok_status();
}

loom_service_preparation_result_t loom_serve_image_http_parse(
    iree_string_view_t body, const loom_serve_image_request_options_t* options,
    loom_serve_image_request_t* out_request) {
  memset(out_request, 0, sizeof(*out_request));
  if (!iree_unicode_utf8_validate(body)) {
    return loom_service_json_decline(iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT, "image JSON must be UTF-8"));
  }
  iree_string_view_t object;
  iree_status_t status = loom_service_json_read_object(body, "image", &object);
  if (!iree_status_is_ok(status)) {
    return loom_service_json_decline(status);
  }
  iree_string_builder_initialize(options->host_allocator, &out_request->prompt);
  iree_string_builder_initialize(options->host_allocator, &out_request->loras);
  status = loom_serve_image_request_decode(object, options, out_request);
  if (!iree_status_is_ok(status)) {
    loom_serve_image_request_deinitialize(out_request);
  }
  return loom_service_json_decode_result(status);
}

static double loom_serve_image_duration_ms(uint64_t duration_ns) {
  return (double)duration_ns / 1000000.0;
}

static iree_status_t loom_serve_image_http_encode(
    const loom_serve_image_request_t* request, iree_const_byte_span_t png,
    iree_host_size_t batch_size, uint64_t submission_count,
    iree_time_t arrival_time, loom_service_image_work_t* work,
    iree_string_builder_t* output) {
  iree_string_builder_reset(output);
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      output, "{\"created\":%" PRId64 ",\"data\":[{\"b64_json\":\"",
      loom_runtime_clock_now_unix_seconds()));
  const iree_time_t base64_begin = iree_time_now();
  const iree_host_size_t encoded_size =
      iree_base64_encoded_size(png.data_length);
  char* encoded = NULL;
  iree_host_size_t capacity = 0;
  IREE_RETURN_IF_ERROR(iree_string_builder_reserve_for_append(
      output, encoded_size, &encoded, &capacity));
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(iree_base64_encode(
      png, iree_make_mutable_string_view(encoded, capacity), &length));
  iree_string_builder_commit_append(output, length);
  const iree_time_t base64_end = iree_time_now();
  work->base64_ns = base64_end - base64_begin;
  work->service_ns = base64_end - arrival_time;
  const uint64_t pixels = (uint64_t)request->width * request->height;
  return iree_string_builder_append_format(
      output,
      "\"}],\"timings\":{\"batch_size\":%zu,\"submission_n\":%" PRIu64
      ",\"pixels\":%" PRIu64 ",\"png_bytes\":%" PRIu64
      ",\"base64_bytes\":%zu,\"queue_ms\":%.9g,\"prepare_ms\":%.9g,"
      "\"specialization_ms\":%.9g,\"admission_ms\":%.9g,"
      "\"submission_ms\":%.9g,\"completion_wait_ms\":%.9g,"
      "\"png_encode_ms\":%.9g,\"base64_encode_ms\":%.9g,"
      "\"image_ready_ms\":%.9g,\"service_ms\":%.9g}}",
      batch_size, submission_count, pixels, work->png_bytes, length,
      loom_serve_image_duration_ms(work->queue_ns),
      loom_serve_image_duration_ms(work->prepare_ns),
      loom_serve_image_duration_ms(work->specialization_ns),
      loom_serve_image_duration_ms(work->admission_ns),
      loom_serve_image_duration_ms(work->submit_ns),
      loom_serve_image_duration_ms(work->execution_ns),
      loom_serve_image_duration_ms(work->png_ns),
      loom_serve_image_duration_ms(work->base64_ns),
      loom_serve_image_duration_ms(work->image_ready_ns),
      loom_serve_image_duration_ms(work->service_ns));
}

static bool loom_serve_image_http_is_open(void* self) {
  return loom_serve_http_claim_is_open(self);
}

static void loom_serve_image_http_discard(void* self) {
  loom_serve_http_claim_abort(self);
}

static iree_status_t loom_serve_image_http_send(
    loom_serve_http_claim_t* claim, loom_serve_http_status_t response_status,
    iree_string_view_t response, bool* out_delivered) {
  const loom_serve_http_response_head_t head = {
      .status = response_status,
      .content_type = IREE_SV("application/json"),
  };
  const loom_serve_http_packet_t body =
      loom_serve_http_packet_from_bytes(response);
  return loom_serve_http_claim_reply(claim, &head, &body, out_delivered);
}

static loom_serve_http_status_t loom_serve_image_http_error_status(
    loom_serve_image_result_t result, const iree_status_t status) {
  if (result == LOOM_SERVE_IMAGE_RESULT_REQUEST_REJECTED) {
    if (iree_status_is_not_found(status)) {
      return LOOM_SERVE_HTTP_STATUS_NOT_FOUND;
    }
    if (iree_status_is_failed_precondition(status)) {
      return LOOM_SERVE_HTTP_STATUS_UNSUPPORTED_MEDIA_TYPE;
    }
    if (iree_status_is_resource_exhausted(status) ||
        iree_status_is_unavailable(status)) {
      return LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE;
    }
    return LOOM_SERVE_HTTP_STATUS_BAD_REQUEST;
  }
  if (result == LOOM_SERVE_IMAGE_RESULT_GENERATION_REJECTED) {
    return iree_status_is_resource_exhausted(status)
               ? LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE
               : LOOM_SERVE_HTTP_STATUS_UNPROCESSABLE_ENTITY;
  }
  return iree_status_is_resource_exhausted(status)
             ? LOOM_SERVE_HTTP_STATUS_SERVICE_UNAVAILABLE
             : LOOM_SERVE_HTTP_STATUS_INTERNAL_SERVER_ERROR;
}

static iree_status_t loom_serve_image_http_end(void* self,
                                               loom_serve_image_result_t result,
                                               const iree_status_t status,
                                               iree_string_view_t explanation,
                                               iree_string_builder_t* output,
                                               bool* out_delivered) {
  loom_serve_http_claim_t* claim = self;
  *out_delivered = false;
  if (result == LOOM_SERVE_IMAGE_RESULT_CANCELLED ||
      !loom_serve_http_claim_is_open(claim)) {
    loom_serve_http_claim_abort(claim);
    return iree_ok_status();
  }
  loom_serve_http_status_t response_status = LOOM_SERVE_HTTP_STATUS_OK;
  if (result != LOOM_SERVE_IMAGE_RESULT_COMPLETED) {
    const iree_string_view_t message =
        loom_serve_http_error_message(iree_status_code(status), explanation);
    const iree_string_view_t type =
        result == LOOM_SERVE_IMAGE_RESULT_GENERATION_FAILED
            ? IREE_SV("loom_execution_error")
            : IREE_SV("image_request_error");
    response_status = loom_serve_image_http_error_status(result, status);
    iree_status_t format_status = loom_serve_http_json_error_format(
        type, iree_string_view_empty(), message, output);
    if (!iree_status_is_ok(format_status)) {
      loom_serve_http_claim_abort(claim);
      return format_status;
    }
  }
  return loom_serve_image_http_send(
      claim, response_status, iree_string_builder_view(output), out_delivered);
}

static loom_serve_image_consumer_t loom_serve_image_http_consumer(
    loom_serve_http_claim_t* claim) {
  static const loom_serve_image_consumer_vtable_t vtable = {
      .is_open = loom_serve_image_http_is_open,
      .encode = loom_serve_image_http_encode,
      .end = loom_serve_image_http_end,
      .discard = loom_serve_image_http_discard,
  };
  return (loom_serve_image_consumer_t){.self = claim, .vtable = &vtable};
}

static void loom_serve_image_http_decline(loom_serve_image_service_t* service,
                                          iree_time_t arrival_time,
                                          loom_serve_image_consumer_t* consumer,
                                          iree_status_code_t code,
                                          const char* message) {
  loom_serve_image_service_decline(
      service, arrival_time, consumer, LOOM_SERVE_IMAGE_RESULT_REQUEST_REJECTED,
      code, iree_make_cstring_view(message), iree_ok_status());
}

static void loom_serve_image_http_accept(void* self,
                                         loom_serve_http_claim_t* claim,
                                         loom_runtime_service_flags_t flags) {
  loom_serve_image_service_t* service = self;
  const loom_serve_http_request_t* request =
      loom_serve_http_claim_request(claim);
  const iree_time_t arrival_time = iree_time_now();
  loom_serve_image_consumer_t consumer = loom_serve_image_http_consumer(claim);
  if (flags & LOOM_RUNTIME_SERVICE_FLAG_STOPPING) {
    loom_serve_image_http_decline(service, arrival_time, &consumer,
                                  IREE_STATUS_UNAVAILABLE,
                                  "image generation is stopping");
    return;
  }
  if (!iree_string_view_equal(request->method, IREE_SV("POST")) ||
      !iree_string_view_equal(request->path,
                              IREE_SV("/v1/images/generations"))) {
    loom_serve_image_http_decline(service, arrival_time, &consumer,
                                  IREE_STATUS_NOT_FOUND,
                                  "unknown image endpoint");
    return;
  }
  if (!iree_string_view_equal_case(loom_serve_http_request_media_type(request),
                                   IREE_SV("application/json"))) {
    loom_serve_image_http_decline(service, arrival_time, &consumer,
                                  IREE_STATUS_FAILED_PRECONDITION,
                                  "Content-Type must be application/json");
    return;
  }
  const loom_serve_image_request_options_t options =
      loom_serve_image_service_request_options(service);
  loom_serve_image_request_t image_request = {0};
  loom_service_preparation_result_t parsed = loom_serve_image_http_parse(
      loom_serve_http_request_body_text(request), &options, &image_request);
  iree_status_t request_status = parsed.status;
  iree_string_view_t explanation = parsed.work == LOOM_SERVICE_WORK_DECLINED
                                       ? iree_status_message(parsed.status)
                                       : iree_string_view_empty();
  loom_serve_image_result_t result =
      parsed.work == LOOM_SERVICE_WORK_FAILED
          ? LOOM_SERVE_IMAGE_RESULT_REQUEST_FAILED
          : LOOM_SERVE_IMAGE_RESULT_REQUEST_REJECTED;
  if (parsed.work == LOOM_SERVICE_WORK_COMPLETED) {
    bool accepted = false;
    request_status = loom_serve_image_service_try_accept(
        service, &image_request, arrival_time, &consumer, &accepted);
    if (accepted) {
      iree_status_free(request_status);
      return;
    }
    if (iree_status_is_ok(request_status)) {
      loom_serve_image_http_decline(service, arrival_time, &consumer,
                                    IREE_STATUS_RESOURCE_EXHAUSTED,
                                    "image admission queue is full");
      loom_serve_image_request_deinitialize(&image_request);
      return;
    }
    if (!iree_status_is_unavailable(request_status) &&
        !iree_status_is_invalid_argument(request_status) &&
        !iree_status_is_out_of_range(request_status)) {
      result = LOOM_SERVE_IMAGE_RESULT_REQUEST_FAILED;
    }
  }
  const iree_status_code_t code = iree_status_code(request_status);
  loom_serve_image_service_decline(service, arrival_time, &consumer, result,
                                   code, explanation, request_status);
  loom_serve_image_request_deinitialize(&image_request);
  iree_status_free(request_status);
}

loom_serve_service_t loom_serve_image_http_interface(
    loom_serve_image_service_t* service) {
  loom_serve_service_t interface = loom_serve_image_service_interface(service);
  if (interface.kind == LOOM_SERVICE_KIND_IMAGE) {
    interface.http = (loom_serve_http_service_t){
        .self = service,
        .endpoint = loom_serve_service_endpoint(interface.kind),
        .accept = loom_serve_image_http_accept,
    };
  }
  return interface;
}
