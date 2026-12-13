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
#include "loom/serve/media/image.h"
#include "loom/serve/media/image_request.h"
#include "loom/serve/service/endpoint.h"
#include "loom/serve/service/image/consumer.h"
#include "loom/serve/service/image/output.h"
#include "loom/serve/transport/http/request.h"
#include "loom/serve/transport/http/server.h"
#include "loom/service/kind.h"
#include "loom/service/telemetry/record.h"
#include "loom/util/json.h"
#include "loom/util/stream.h"

#define IMAGE_STRING (1u << IREE_JSON_VALUE_TYPE_STRING)
#define IMAGE_NUMBER (1u << IREE_JSON_VALUE_TYPE_NUMBER)
#define IMAGE_ARRAY (1u << IREE_JSON_VALUE_TYPE_ARRAY)
#define IMAGE_OBJECT (1u << IREE_JSON_VALUE_TYPE_OBJECT)

typedef struct loom_serve_image_field_t {
  // Literal protocol key, without JSON escapes.
  const char* name;
  // Accepted JSON types as bit positions, plus present type for edit parsing.
  uint32_t types;
  // Borrowed raw JSON value; NULL data means absent.
  iree_string_view_t value;
  // Matched JSON value type when value.data is non-NULL.
  iree_json_value_type_t matched_type;
} loom_serve_image_field_t;

typedef struct loom_serve_image_fields_t {
  // Accepted fields for this object, mutated once during enumeration.
  loom_serve_image_field_t* values;
  // Number of entries in values.
  iree_host_size_t count;
} loom_serve_image_fields_t;

typedef struct loom_serve_image_edit_controls_t {
  // Validated presence flags for scalar optional fields.
  bool has_strength;
  bool has_steps;
  bool has_guidance_scale;
  // Normalized validated scalar values.
  float strength;
  uint32_t steps;
  float guidance_scale;
  // Validated negative_prompt and edit_mode UTF-8 slices.
  iree_string_view_t negative_prompt;
  bool has_negative_prompt;
  iree_string_view_t edit_mode;
} loom_serve_image_edit_controls_t;

static iree_status_t loom_serve_image_field_visit(void* user_data,
                                                  iree_string_view_t key,
                                                  iree_json_value_type_t type,
                                                  iree_string_view_t value) {
  loom_serve_image_fields_t* fields = user_data;
  // Every recognized protocol key fits here, including after JSON unescaping.
  char decoded_name[32];
  iree_host_size_t name_length = 0;
  iree_status_t name_status = iree_json_unescape_string(
      key, sizeof(decoded_name), decoded_name, &name_length);
  if (iree_status_is_resource_exhausted(name_status)) {
    iree_status_free(name_status);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported image field '%.*s'", (int)key.size,
                            key.data);
  }
  IREE_RETURN_IF_ERROR(name_status);
  key = iree_make_string_view(decoded_name, name_length);
  for (iree_host_size_t i = 0; i < fields->count; ++i) {
    loom_serve_image_field_t* field = &fields->values[i];
    if (!field->types) {
      continue;
    }
    if (iree_string_view_equal(key, iree_make_cstring_view(field->name))) {
      if (field->value.data || !(field->types & (1u << type))) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "duplicate or wrongly typed image field '%s'",
                                field->name);
      }
      field->value = value;
      field->matched_type = type;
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

static iree_status_t loom_serve_image_decode_json_string(
    iree_string_view_t escaped, iree_string_builder_t* output) {
  char* decoded = NULL;
  iree_host_size_t capacity = 0;
  IREE_RETURN_IF_ERROR(iree_string_builder_reserve_for_append(
      output, escaped.size, &decoded, &capacity));
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(
      iree_json_unescape_string(escaped, capacity, decoded, &length));
  iree_string_builder_commit_append(output, length);
  if (!iree_unicode_utf8_validate(iree_string_builder_view(output))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "decoded string must be UTF-8");
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_image_unescape_fixed(
    iree_string_view_t escaped, char* buffer, iree_host_size_t capacity,
    iree_string_view_t* out_decoded, const char* error_message) {
  iree_host_size_t length = 0;
  iree_status_t status =
      iree_json_unescape_string(escaped, capacity, buffer, &length);
  if (iree_status_is_resource_exhausted(status)) {
    iree_status_free(status);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "%s", error_message);
  }
  IREE_RETURN_IF_ERROR(status);
  const iree_string_view_t decoded = iree_make_string_view(buffer, length);
  if (!iree_unicode_utf8_validate(decoded)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "decoded string must be UTF-8");
  }
  *out_decoded = decoded;
  return iree_ok_status();
}

static iree_status_t loom_serve_image_check_json_model(
    iree_string_view_t escaped_model, iree_string_view_t expected_model,
    iree_allocator_t host_allocator) {
  iree_string_builder_t decoded;
  iree_string_builder_initialize(host_allocator, &decoded);
  iree_status_t status =
      loom_serve_image_decode_json_string(escaped_model, &decoded);
  if (iree_status_is_ok(status) &&
      !iree_string_view_equal(iree_string_builder_view(&decoded),
                              expected_model)) {
    status =
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "select model '%.*s'",
                         (int)expected_model.size, expected_model.data);
  }
  iree_string_builder_deinitialize(&decoded);
  return status;
}

static iree_status_t loom_serve_image_parse_dimensions(iree_string_view_t size,
                                                       uint32_t* out_width,
                                                       uint32_t* out_height) {
  iree_string_view_t dimensions[2];
  iree_string_view_split(size, 'x', &dimensions[0], &dimensions[1]);
  if (!dimensions[0].size || !dimensions[1].size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "size requires positive decimal WIDTHxHEIGHT");
  }
  uint32_t values[2] = {0};
  for (iree_host_size_t i = 0; i < 2; ++i) {
    for (iree_host_size_t j = 0; j < dimensions[i].size; ++j) {
      const unsigned digit = (unsigned)(dimensions[i].data[j] - '0');
      if (digit > 9 || values[i] > (UINT32_MAX - digit) / 10) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "size requires positive decimal WIDTHxHEIGHT");
      }
      values[i] = values[i] * 10 + digit;
    }
  }
  iree_host_size_t encoded_length = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_image_rgba8_png_size(values[0], values[1], &encoded_length));
  *out_width = values[0];
  *out_height = values[1];
  return iree_ok_status();
}

static iree_status_t loom_serve_image_resolve_size(
    iree_string_view_t size, bool has_size, bool is_edit,
    const loom_serve_image_request_options_t* options, uint32_t* out_width,
    uint32_t* out_height) {
  const bool supports_auto =
      is_edit &&
      iree_any_bit_set(options->media.flags,
                       LOOM_SERVE_IMAGE_MEDIA_FLAG_SUPPORTS_AUTO_SIZE);
  if (!has_size) {
    if (supports_auto) {
      *out_width = 0;
      *out_height = 0;
      return iree_ok_status();
    }
    iree_host_size_t encoded_length = 0;
    IREE_RETURN_IF_ERROR(loom_serve_image_rgba8_png_size(
        options->width, options->height, &encoded_length));
    *out_width = options->width;
    *out_height = options->height;
    return iree_ok_status();
  }
  if (is_edit && iree_string_view_equal(size, IREE_SV("auto"))) {
    if (!supports_auto) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "model does not support size='auto'");
    }
    *out_width = 0;
    *out_height = 0;
    return iree_ok_status();
  }
  return loom_serve_image_parse_dimensions(size, out_width, out_height);
}

static iree_status_t loom_serve_image_parse_float_field(
    iree_string_view_t value, const char* name, float* out_value) {
  double parsed = 0.0;
  IREE_RETURN_IF_ERROR(iree_json_parse_double(value, &parsed));
  const float f = (float)parsed;
  if (!isfinite(f)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "%s must be a finite F32 number", name);
  }
  *out_value = f;
  return iree_ok_status();
}

static iree_status_t loom_serve_image_parse_edit_controls(
    iree_string_view_t strength_view, iree_string_view_t steps_view,
    iree_string_view_t num_inference_steps_view,
    iree_string_view_t guidance_scale_view, iree_string_view_t edit_mode_view,
    loom_serve_image_edit_controls_t* controls) {
  if (strength_view.data) {
    IREE_RETURN_IF_ERROR(loom_serve_image_parse_float_field(
        strength_view, "strength", &controls->strength));
    if (controls->strength <= 0.0f || controls->strength > 1.0f) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "strength must be in (0.0, 1.0]");
    }
    controls->has_strength = true;
  }
  if (steps_view.data && num_inference_steps_view.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "specify steps or num_inference_steps, not both");
  }
  const iree_string_view_t effective_steps =
      steps_view.data ? steps_view : num_inference_steps_view;
  if (effective_steps.data) {
    uint64_t parsed = 0;
    IREE_RETURN_IF_ERROR(iree_json_parse_uint64(effective_steps, &parsed));
    if (!parsed || parsed > UINT32_MAX) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "steps must be between 1 and UINT32_MAX");
    }
    controls->steps = (uint32_t)parsed;
    controls->has_steps = true;
  }
  if (guidance_scale_view.data) {
    IREE_RETURN_IF_ERROR(loom_serve_image_parse_float_field(
        guidance_scale_view, "guidance_scale", &controls->guidance_scale));
    if (controls->guidance_scale < 0.0f) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "guidance_scale must be nonnegative");
    }
    controls->has_guidance_scale = true;
  }
  if (edit_mode_view.data) {
    if (!iree_string_view_equal(edit_mode_view, IREE_SV("auto")) &&
        !iree_string_view_equal(edit_mode_view, IREE_SV("sdedit")) &&
        !iree_string_view_equal(edit_mode_view, IREE_SV("reference"))) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "edit_mode must be auto, sdedit, or reference");
    }
    controls->edit_mode = edit_mode_view;
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_image_write_options_json(
    loom_serve_image_endpoint_kind_t endpoint,
    const loom_serve_image_edit_controls_t* controls,
    iree_string_builder_t* output) {
  loom_output_stream_t stream;
  loom_output_stream_for_builder(output, &stream);
  loom_json_object_writer_t writer;
  IREE_RETURN_IF_ERROR(loom_json_object_begin(&stream, &writer));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &writer, IREE_SV("endpoint"),
      endpoint == LOOM_SERVE_IMAGE_ENDPOINT_EDITS ? IREE_SV("edits")
                                                  : IREE_SV("generations")));
  if (controls->has_strength) {
    IREE_RETURN_IF_ERROR(
        loom_json_object_begin_field(&writer, IREE_SV("strength")));
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output, "%.9g", (double)controls->strength));
  }
  if (controls->has_steps) {
    IREE_RETURN_IF_ERROR(loom_json_object_write_uint32_field(
        &writer, IREE_SV("steps"), controls->steps));
  }
  if (controls->has_guidance_scale) {
    IREE_RETURN_IF_ERROR(
        loom_json_object_begin_field(&writer, IREE_SV("guidance_scale")));
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output, "%.9g", (double)controls->guidance_scale));
  }
  if (controls->has_negative_prompt) {
    IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
        &writer, IREE_SV("negative_prompt"), controls->negative_prompt));
  }
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field_if_nonempty(
      &writer, IREE_SV("edit_mode"), controls->edit_mode));
  return loom_json_object_end(&writer);
}

static void loom_serve_image_request_init_builders(
    iree_allocator_t host_allocator, loom_serve_image_request_t* out_request) {
  memset(out_request, 0, sizeof(*out_request));
  out_request->host_allocator = host_allocator;
  iree_string_builder_initialize(host_allocator, &out_request->prompt);
  iree_string_builder_initialize(host_allocator, &out_request->loras);
  iree_string_builder_initialize(host_allocator, &out_request->options_json);
}

static iree_status_t loom_serve_image_request_decode(
    iree_string_view_t body, const loom_serve_image_request_options_t* options,
    loom_serve_image_request_t* request) {
  if (!iree_unicode_utf8_validate(body)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "image JSON must be UTF-8");
  }
  iree_string_view_t cursor = body;
  iree_string_view_t object;
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
  IREE_RETURN_IF_ERROR(iree_json_consume_object(&cursor, &object));
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
  if (cursor.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "trailing image JSON");
  }
  loom_serve_image_field_t fields[] = {
      {"prompt", IMAGE_STRING},
      {"seed", IMAGE_STRING | IMAGE_NUMBER},
      {"loras", IMAGE_ARRAY},
      {"model", IMAGE_STRING},
      {"size", IMAGE_STRING},
      {"n", IMAGE_NUMBER},
      {"response_format", IMAGE_STRING},
      {"steps", options->supports_v2_options ? IMAGE_NUMBER : 0},
      {"num_inference_steps", options->supports_v2_options ? IMAGE_NUMBER : 0},
      {"guidance_scale", options->supports_v2_options ? IMAGE_NUMBER : 0},
      {"negative_prompt", options->supports_v2_options ? IMAGE_STRING : 0},
  };
  loom_serve_image_fields_t object_fields = {fields, IREE_ARRAYSIZE(fields)};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      object, loom_serve_image_field_visit, &object_fields));
  if (!fields[0].value.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "image prompt is required");
  }
  if (fields[1].value.data) {
    char seed_buf[64];
    iree_string_view_t seed_view = iree_string_view_empty();
    IREE_RETURN_IF_ERROR(loom_serve_image_unescape_fixed(
        fields[1].value, seed_buf, sizeof(seed_buf), &seed_view,
        "seed must be an unsigned integer"));
    IREE_RETURN_IF_ERROR(iree_json_parse_uint64(seed_view, &request->seed));
  }
  if (fields[2].value.data) {
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        fields[2].value, loom_serve_image_lora_visit, &request->loras));
  }
  if (fields[3].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_image_check_json_model(
        fields[3].value, options->model, options->host_allocator));
  }
  char size_buf[32];
  iree_string_view_t size_view = iree_string_view_empty();
  if (fields[4].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_image_unescape_fixed(
        fields[4].value, size_buf, sizeof(size_buf), &size_view,
        "size requires positive decimal WIDTHxHEIGHT"));
  }
  IREE_RETURN_IF_ERROR(loom_serve_image_resolve_size(
      size_view, fields[4].value.data != NULL, /*is_edit=*/false, options,
      &request->width, &request->height));
  uint64_t count = 1;
  if (fields[5].value.data) {
    IREE_RETURN_IF_ERROR(iree_json_parse_uint64(fields[5].value, &count));
  }
  char fmt_buf[16];
  iree_string_view_t fmt_view = iree_string_view_empty();
  if (fields[6].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_image_unescape_fixed(
        fields[6].value, fmt_buf, sizeof(fmt_buf), &fmt_view,
        "select n=1 and response_format='b64_json'"));
  }
  if (count != 1 || (fields[6].value.data &&
                     !iree_string_view_equal(fmt_view, IREE_SV("b64_json")))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "select n=1 and response_format='b64_json'");
  }
  loom_serve_image_edit_controls_t controls = {0};
  if (options->supports_v2_options) {
    IREE_RETURN_IF_ERROR(loom_serve_image_parse_edit_controls(
        iree_string_view_empty(), fields[7].value, fields[8].value,
        fields[9].value, iree_string_view_empty(), &controls));
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_image_decode_json_string(fields[0].value, &request->prompt));
  iree_string_builder_t negative_prompt;
  iree_string_builder_initialize(options->host_allocator, &negative_prompt);
  iree_status_t status = iree_ok_status();
  if (fields[10].value.data) {
    status =
        loom_serve_image_decode_json_string(fields[10].value, &negative_prompt);
    controls.has_negative_prompt = iree_status_is_ok(status);
    controls.negative_prompt = iree_string_builder_view(&negative_prompt);
  }
  if (iree_status_is_ok(status) && options->supports_v2_options) {
    status = loom_serve_image_write_options_json(
        LOOM_SERVE_IMAGE_ENDPOINT_GENERATIONS, &controls,
        &request->options_json);
  }
  iree_string_builder_deinitialize(&negative_prompt);
  request->endpoint = LOOM_SERVE_IMAGE_ENDPOINT_GENERATIONS;
  return status;
}

typedef struct loom_serve_image_json_edit_array_state_t {
  // Expected media bounds for data-URL inspection.
  const loom_serve_media_image_limits_t* limits;
  // Allocator owning inspected compressed inputs.
  iree_allocator_t host_allocator;
  // Pre-allocated destination array of size max_images.
  loom_serve_media_image_input_t* inputs;
  // Declared maximum array length.
  uint32_t capacity;
  // Count populated so far.
  uint32_t count;
} loom_serve_image_json_edit_array_state_t;

static iree_status_t loom_serve_image_extract_json_image_url(
    iree_json_value_type_t type, iree_string_view_t value,
    iree_string_view_t* out_url) {
  *out_url = iree_string_view_empty();
  if (type == IREE_JSON_VALUE_TYPE_STRING) {
    *out_url = value;
    return iree_ok_status();
  }
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "image input must be a data URL string or an object with image_url");
  }
  loom_serve_image_field_t fields[] = {{"image_url", IMAGE_STRING}};
  loom_serve_image_fields_t object_fields = {fields, IREE_ARRAYSIZE(fields)};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      value, loom_serve_image_field_visit, &object_fields));
  if (!fields[0].value.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "image object requires an image_url string");
  }
  *out_url = fields[0].value;
  return iree_ok_status();
}

static iree_status_t loom_serve_image_check_media_budget(
    const loom_serve_image_request_t* request, uint64_t max_media_bytes) {
  if (!request->image_count || !request->media_inputs) {
    return iree_ok_status();
  }
  iree_host_size_t packet_bytes = 0;
  const iree_host_size_t plane_count =
      (iree_host_size_t)request->image_count + (request->has_mask ? 1u : 0u);
  const loom_serve_media_image_request_t media_request = {
      .image_count = plane_count,
      .images = request->media_inputs,
      .image_stride = sizeof(*request->media_inputs),
      .metadata = {.data_length = LOOM_SERVE_IMAGE_MEDIA_METADATA_BYTES},
  };
  IREE_RETURN_IF_ERROR(
      loom_serve_media_image_request_size(&media_request, &packet_bytes));
  if ((uint64_t)packet_bytes > max_media_bytes) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "edit request decoded media exceeds model max_media_bytes");
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_image_edit_json_image_visit(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_image_json_edit_array_state_t* state = user_data;
  iree_string_view_t image_url = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(
      loom_serve_image_extract_json_image_url(type, value, &image_url));
  if (state->count >= state->capacity) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "edit request exceeds maximum %u input images",
                            state->capacity);
  }
  return loom_serve_media_image_input_initialize(
      loom_serve_media_image_source_from_data_url(image_url), state->limits,
      state->host_allocator, &state->inputs[state->count++]);
}

static iree_status_t loom_serve_image_edit_json_decode(
    iree_string_view_t body, const loom_serve_image_request_options_t* options,
    loom_serve_image_request_t* request) {
  if (!options->media.max_images) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "model does not support image inputs");
  }
  if (!iree_unicode_utf8_validate(body)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "image edit JSON must be UTF-8");
  }
  iree_string_view_t cursor = body;
  iree_string_view_t object;
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
  IREE_RETURN_IF_ERROR(iree_json_consume_object(&cursor, &object));
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
  if (cursor.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "trailing image edit JSON");
  }
  loom_serve_image_field_t fields[] = {
      {"prompt", IMAGE_STRING},
      {"images", IMAGE_ARRAY},
      {"mask", IMAGE_STRING | IMAGE_OBJECT},
      {"seed", IMAGE_STRING | IMAGE_NUMBER},
      {"loras", IMAGE_ARRAY},
      {"model", IMAGE_STRING},
      {"size", IMAGE_STRING},
      {"n", IMAGE_NUMBER},
      {"response_format", IMAGE_STRING},
      {"strength", IMAGE_NUMBER},
      {"steps", IMAGE_NUMBER},
      {"num_inference_steps", IMAGE_NUMBER},
      {"guidance_scale", IMAGE_NUMBER},
      {"negative_prompt", IMAGE_STRING},
      {"edit_mode", IMAGE_STRING},
      {"image", IMAGE_STRING | IMAGE_OBJECT},
  };
  loom_serve_image_fields_t object_fields = {fields, IREE_ARRAYSIZE(fields)};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      object, loom_serve_image_field_visit, &object_fields));
  const bool has_images = fields[1].value.data != NULL;
  const bool has_image = fields[15].value.data != NULL;
  if (!fields[0].value.data || (!has_images && !has_image)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "image edit requires prompt and image or images");
  }
  if (has_images && has_image) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "specify image or images, not both");
  }
  const bool has_mask = fields[2].value.data != NULL;
  if (has_mask && !iree_any_bit_set(options->media.flags,
                                    LOOM_SERVE_IMAGE_MEDIA_FLAG_ACCEPTS_MASK)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "model does not support mask inputs");
  }
  if (fields[3].value.data) {
    char seed_buf[64];
    iree_string_view_t seed_view = iree_string_view_empty();
    IREE_RETURN_IF_ERROR(loom_serve_image_unescape_fixed(
        fields[3].value, seed_buf, sizeof(seed_buf), &seed_view,
        "seed must be an unsigned integer"));
    IREE_RETURN_IF_ERROR(iree_json_parse_uint64(seed_view, &request->seed));
  }
  if (fields[4].value.data) {
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        fields[4].value, loom_serve_image_lora_visit, &request->loras));
  }
  if (fields[5].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_image_check_json_model(
        fields[5].value, options->model, options->host_allocator));
  }
  char size_buf[32];
  iree_string_view_t size_view = iree_string_view_empty();
  if (fields[6].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_image_unescape_fixed(
        fields[6].value, size_buf, sizeof(size_buf), &size_view,
        "size requires positive decimal WIDTHxHEIGHT"));
  }
  IREE_RETURN_IF_ERROR(loom_serve_image_resolve_size(
      size_view, fields[6].value.data != NULL, /*is_edit=*/true, options,
      &request->width, &request->height));
  uint64_t count = 1;
  if (fields[7].value.data) {
    IREE_RETURN_IF_ERROR(iree_json_parse_uint64(fields[7].value, &count));
  }
  char fmt_buf[16];
  iree_string_view_t fmt_view = iree_string_view_empty();
  if (fields[8].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_image_unescape_fixed(
        fields[8].value, fmt_buf, sizeof(fmt_buf), &fmt_view,
        "select n=1 and response_format='b64_json'"));
  }
  if (count != 1 || (fields[8].value.data &&
                     !iree_string_view_equal(fmt_view, IREE_SV("b64_json")))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "select n=1 and response_format='b64_json'");
  }
  char mode_buf[16];
  iree_string_view_t mode_view = iree_string_view_empty();
  if (fields[14].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_image_unescape_fixed(
        fields[14].value, mode_buf, sizeof(mode_buf), &mode_view,
        "edit_mode must be auto, sdedit, or reference"));
  }
  loom_serve_image_edit_controls_t controls = {0};
  IREE_RETURN_IF_ERROR(loom_serve_image_parse_edit_controls(
      fields[9].value, fields[10].value, fields[11].value, fields[12].value,
      mode_view, &controls));
  iree_host_size_t ref_count = 1;
  if (has_images) {
    IREE_RETURN_IF_ERROR(iree_json_array_length(fields[1].value, &ref_count));
    if (!ref_count || ref_count > options->media.max_images) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "edit request requires between 1 and %u input images",
          options->media.max_images);
    }
  }
  const iree_host_size_t plane_count = ref_count + (has_mask ? 1u : 0u);
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      options->host_allocator, plane_count, sizeof(*request->media_inputs),
      (void**)&request->media_inputs));
  memset(request->media_inputs, 0,
         plane_count * sizeof(*request->media_inputs));
  request->image_count = (uint32_t)ref_count;
  request->has_mask = has_mask;
  if (has_images) {
    loom_serve_image_json_edit_array_state_t array_state = {
        .limits = &options->media.limits,
        .host_allocator = options->host_allocator,
        .inputs = request->media_inputs,
        .capacity = (uint32_t)ref_count,
        .count = 0,
    };
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        fields[1].value, loom_serve_image_edit_json_image_visit, &array_state));
  } else {
    iree_string_view_t image_url = iree_string_view_empty();
    IREE_RETURN_IF_ERROR(loom_serve_image_extract_json_image_url(
        fields[15].matched_type, fields[15].value, &image_url));
    IREE_RETURN_IF_ERROR(loom_serve_media_image_input_initialize(
        loom_serve_media_image_source_from_data_url(image_url),
        &options->media.limits, options->host_allocator,
        &request->media_inputs[0]));
  }
  if (has_mask) {
    iree_string_view_t mask_url = iree_string_view_empty();
    IREE_RETURN_IF_ERROR(loom_serve_image_extract_json_image_url(
        fields[2].matched_type, fields[2].value, &mask_url));
    IREE_RETURN_IF_ERROR(loom_serve_media_image_input_initialize(
        loom_serve_media_image_source_from_data_url(mask_url),
        &options->media.limits, options->host_allocator,
        &request->media_inputs[ref_count]));
  }
  IREE_RETURN_IF_ERROR(loom_serve_image_check_media_budget(
      request, options->media.max_media_bytes));
  IREE_RETURN_IF_ERROR(
      loom_serve_image_decode_json_string(fields[0].value, &request->prompt));
  iree_string_builder_t negative_prompt;
  iree_string_builder_initialize(options->host_allocator, &negative_prompt);
  iree_status_t status = iree_ok_status();
  if (fields[13].value.data) {
    status =
        loom_serve_image_decode_json_string(fields[13].value, &negative_prompt);
    controls.has_negative_prompt = iree_status_is_ok(status);
    controls.negative_prompt = iree_string_builder_view(&negative_prompt);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_image_write_options_json(
        LOOM_SERVE_IMAGE_ENDPOINT_EDITS, &controls, &request->options_json);
  }
  iree_string_builder_deinitialize(&negative_prompt);
  request->endpoint = LOOM_SERVE_IMAGE_ENDPOINT_EDITS;
  return status;
}

static iree_status_t loom_serve_image_read_multipart_binary(
    const loom_serve_http_part_t* part,
    const loom_serve_media_image_limits_t* limits,
    iree_allocator_t host_allocator,
    loom_serve_media_image_input_t* out_input) {
  const uint64_t length = iree_byte_sequence_length(part->contents);
  if (!length || length > limits->compressed_bytes) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "compressed image must contain between 1 and %" PRIhsz " bytes",
        limits->compressed_bytes);
  }
  iree_const_byte_span_t contiguous = iree_const_byte_span_empty();
  if (iree_byte_sequence_try_get_contiguous_span(part->contents, &contiguous)) {
    return loom_serve_media_image_input_initialize_bytes(
        contiguous, part->content_type, limits, host_allocator, out_input);
  }
  iree_byte_span_t raw = iree_byte_span_empty();
  IREE_RETURN_IF_ERROR(
      iree_byte_sequence_clone(part->contents, host_allocator, &raw));
  const iree_status_t status = loom_serve_media_image_input_initialize_bytes(
      iree_make_const_byte_span(raw.data, raw.data_length), part->content_type,
      limits, host_allocator, out_input);
  iree_allocator_free(host_allocator, raw.data);
  return status;
}

static iree_status_t loom_serve_image_edit_multipart_decode(
    loom_serve_http_part_list_t parts,
    const loom_serve_image_request_options_t* options,
    loom_serve_image_request_t* request) {
  if (!options->media.max_images) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "model does not support image inputs");
  }
  enum {
    PART_MODEL = 0,
    PART_PROMPT,
    PART_SIZE,
    PART_SEED,
    PART_LORAS,
    PART_N,
    PART_RESPONSE_FORMAT,
    PART_STRENGTH,
    PART_STEPS,
    PART_NUM_INFERENCE_STEPS,
    PART_GUIDANCE_SCALE,
    PART_NEGATIVE_PROMPT,
    PART_EDIT_MODE,
    PART_COUNT,
  };
  static const char* const names[PART_COUNT] = {
      "model",
      "prompt",
      "size",
      "seed",
      "loras",
      "n",
      "response_format",
      "strength",
      "steps",
      "num_inference_steps",
      "guidance_scale",
      "negative_prompt",
      "edit_mode",
  };
  const loom_serve_http_part_t* text_parts[PART_COUNT] = {0};
  const loom_serve_http_part_t* image_parts[LOOM_SERVE_IMAGE_MAX_INPUT_IMAGES] =
      {0};
  const loom_serve_http_part_t* mask_part = NULL;
  iree_host_size_t ref_count = 0;
  uint64_t text_length = 0;
  for (iree_host_size_t i = 0; i < parts.count; ++i) {
    const loom_serve_http_part_t* part = &parts.values[i];
    if (!part->contents) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "multipart field '%.*s' has no contents",
                              (int)part->name.size, part->name.data);
    }
    if (iree_string_view_equal(part->name, IREE_SV("image")) ||
        iree_string_view_equal(part->name, IREE_SV("image[]"))) {
      if (ref_count >= options->media.max_images ||
          ref_count >= IREE_ARRAYSIZE(image_parts)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "edit request exceeds maximum %u input images",
                                options->media.max_images);
      }
      image_parts[ref_count++] = part;
      continue;
    }
    if (iree_string_view_equal(part->name, IREE_SV("mask"))) {
      if (!iree_any_bit_set(options->media.flags,
                            LOOM_SERVE_IMAGE_MEDIA_FLAG_ACCEPTS_MASK)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "model does not support mask inputs");
      }
      if (mask_part) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "duplicate mask field");
      }
      mask_part = part;
      continue;
    }
    iree_host_size_t field = 0;
    for (; field < PART_COUNT; ++field) {
      if (iree_string_view_equal(part->name,
                                 iree_make_cstring_view(names[field]))) {
        break;
      }
    }
    if (field == PART_COUNT) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported image edit field '%.*s'",
                              (int)part->name.size, part->name.data);
    }
    if (text_parts[field] || part->filename.data) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "duplicate or file-valued image edit field '%s'",
                              names[field]);
    }
    if (!iree_checked_add_u64(text_length,
                              iree_byte_sequence_length(part->contents),
                              &text_length)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "image edit text fields are too large");
    }
    text_parts[field] = part;
  }
  if (!ref_count || !text_parts[PART_PROMPT]) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "image edit requires prompt and an image field");
  }
  if (text_length > IREE_HOST_SIZE_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "image edit text fields exceed host storage");
  }
  iree_byte_span_t text_storage = iree_byte_span_empty();
  if (text_length) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(options->host_allocator,
                                               (iree_host_size_t)text_length,
                                               (void**)&text_storage.data));
    text_storage.data_length = (iree_host_size_t)text_length;
  }
  iree_status_t status = iree_ok_status();
  iree_string_view_t values[PART_COUNT] = {0};
  iree_host_size_t offset = 0;
  for (iree_host_size_t i = 0; i < PART_COUNT && iree_status_is_ok(status);
       ++i) {
    if (!text_parts[i]) {
      continue;
    }
    const iree_host_size_t len =
        (iree_host_size_t)iree_byte_sequence_length(text_parts[i]->contents);
    uint8_t* dst = len ? text_storage.data + offset : text_storage.data;
    if (len) {
      status = iree_byte_sequence_read(text_parts[i]->contents, 0,
                                       iree_make_byte_span(dst, len));
    }
    if (iree_status_is_ok(status)) {
      values[i] = iree_make_string_view(len ? (const char*)dst : "", len);
      if (!iree_unicode_utf8_validate(values[i])) {
        status =
            iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "image edit field '%s' must be UTF-8", names[i]);
      }
      offset += len;
    }
  }
  if (iree_status_is_ok(status) && text_parts[PART_MODEL] &&
      !iree_string_view_equal(values[PART_MODEL], options->model)) {
    status =
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "select model '%.*s'",
                         (int)options->model.size, options->model.data);
  }
  if (iree_status_is_ok(status) && text_parts[PART_SEED]) {
    status = iree_json_parse_uint64(values[PART_SEED], &request->seed);
  }
  if (iree_status_is_ok(status) && text_parts[PART_LORAS]) {
    iree_string_view_t cursor = values[PART_LORAS];
    iree_string_view_t array;
    status = iree_json_consume_insignificant(&cursor);
    if (iree_status_is_ok(status)) {
      status = iree_json_consume_array(&cursor, &array);
    }
    if (iree_status_is_ok(status)) {
      status = iree_json_consume_insignificant(&cursor);
    }
    if (iree_status_is_ok(status) && cursor.size) {
      status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "trailing LoRA JSON");
    }
    if (iree_status_is_ok(status)) {
      status = iree_json_enumerate_array_typed(
          array, loom_serve_image_lora_visit, &request->loras);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_image_resolve_size(
        values[PART_SIZE], text_parts[PART_SIZE] != NULL, /*is_edit=*/true,
        options, &request->width, &request->height);
  }
  if (iree_status_is_ok(status)) {
    uint64_t count = 1;
    if (text_parts[PART_N]) {
      status = iree_json_parse_uint64(values[PART_N], &count);
    }
    if (iree_status_is_ok(status) &&
        (count != 1 || (text_parts[PART_RESPONSE_FORMAT] &&
                        !iree_string_view_equal(values[PART_RESPONSE_FORMAT],
                                                IREE_SV("b64_json"))))) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "select n=1 and response_format='b64_json'");
    }
  }
  loom_serve_image_edit_controls_t controls = {0};
  if (iree_status_is_ok(status)) {
    status = loom_serve_image_parse_edit_controls(
        values[PART_STRENGTH], values[PART_STEPS],
        values[PART_NUM_INFERENCE_STEPS], values[PART_GUIDANCE_SCALE],
        values[PART_EDIT_MODE], &controls);
  }
  if (iree_status_is_ok(status) && text_parts[PART_NEGATIVE_PROMPT]) {
    controls.has_negative_prompt = true;
    controls.negative_prompt = values[PART_NEGATIVE_PROMPT];
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(&request->prompt,
                                               values[PART_PROMPT]);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_image_write_options_json(
        LOOM_SERVE_IMAGE_ENDPOINT_EDITS, &controls, &request->options_json);
  }
  // Release text storage before allocating media inputs; values[] views are
  // dead after options serialization.
  iree_allocator_free(options->host_allocator, text_storage.data);
  if (!iree_status_is_ok(status)) {
    return status;
  }
  const bool has_mask = mask_part != NULL;
  const iree_host_size_t plane_count = ref_count + (has_mask ? 1u : 0u);
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      options->host_allocator, plane_count, sizeof(*request->media_inputs),
      (void**)&request->media_inputs));
  memset(request->media_inputs, 0,
         plane_count * sizeof(*request->media_inputs));
  request->image_count = (uint32_t)ref_count;
  request->has_mask = has_mask;
  for (iree_host_size_t i = 0; i < ref_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_serve_image_read_multipart_binary(
        image_parts[i], &options->media.limits, options->host_allocator,
        &request->media_inputs[i]));
  }
  if (has_mask) {
    IREE_RETURN_IF_ERROR(loom_serve_image_read_multipart_binary(
        mask_part, &options->media.limits, options->host_allocator,
        &request->media_inputs[ref_count]));
  }
  IREE_RETURN_IF_ERROR(loom_serve_image_check_media_budget(
      request, options->media.max_media_bytes));
  request->endpoint = LOOM_SERVE_IMAGE_ENDPOINT_EDITS;
  return iree_ok_status();
}

iree_status_t loom_serve_image_http_parse(
    iree_string_view_t body, const loom_serve_image_request_options_t* options,
    loom_serve_image_request_t* out_request) {
  loom_serve_image_request_init_builders(options->host_allocator, out_request);
  iree_status_t status =
      loom_serve_image_request_decode(body, options, out_request);
  if (!iree_status_is_ok(status)) {
    loom_serve_image_request_deinitialize(out_request);
  }
  return status;
}

iree_status_t loom_serve_image_http_parse_edit_json(
    iree_string_view_t body, const loom_serve_image_request_options_t* options,
    loom_serve_image_request_t* out_request) {
  loom_serve_image_request_init_builders(options->host_allocator, out_request);
  iree_status_t status =
      loom_serve_image_edit_json_decode(body, options, out_request);
  if (!iree_status_is_ok(status)) {
    loom_serve_image_request_deinitialize(out_request);
  }
  return status;
}

iree_status_t loom_serve_image_http_parse_edit_multipart(
    loom_serve_http_part_list_t parts,
    const loom_serve_image_request_options_t* options,
    loom_serve_image_request_t* out_request) {
  loom_serve_image_request_init_builders(options->host_allocator, out_request);
  iree_status_t status =
      loom_serve_image_edit_multipart_decode(parts, options, out_request);
  if (!iree_status_is_ok(status)) {
    loom_serve_image_request_deinitialize(out_request);
  }
  return status;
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
      "\"media_decode_ms\":%.9g,"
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
      loom_serve_image_duration_ms(work->media_decode_ns),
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
    iree_string_view_t message = iree_status_message(status);
    if (!message.size) {
      message = iree_make_cstring_view(
          iree_status_code_string(iree_status_code(status)));
    }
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
  iree_status_t request_status = iree_make_status(code, "%s", message);
  loom_serve_image_service_decline(service, arrival_time, consumer,
                                   LOOM_SERVE_IMAGE_RESULT_REQUEST_REJECTED,
                                   request_status);
  iree_status_free(request_status);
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
  if (!iree_string_view_equal(request->method, IREE_SV("POST"))) {
    loom_serve_image_http_decline(service, arrival_time, &consumer,
                                  IREE_STATUS_NOT_FOUND,
                                  "unknown image endpoint");
    return;
  }
  const bool is_generations =
      iree_string_view_equal(request->path, IREE_SV("/v1/images/generations"));
  const bool is_edits =
      iree_string_view_equal(request->path, IREE_SV("/v1/images/edits"));
  if (!is_generations && !is_edits) {
    loom_serve_image_http_decline(service, arrival_time, &consumer,
                                  IREE_STATUS_NOT_FOUND,
                                  "unknown image endpoint");
    return;
  }
  const loom_serve_image_request_options_t options =
      loom_serve_image_service_request_options(service);
  loom_serve_image_request_t image_request = {0};
  iree_status_t request_status = iree_ok_status();
  if (is_generations) {
    if (!iree_string_view_equal_case(
            loom_serve_http_request_media_type(request),
            IREE_SV("application/json"))) {
      loom_serve_image_http_decline(service, arrival_time, &consumer,
                                    IREE_STATUS_FAILED_PRECONDITION,
                                    "Content-Type must be application/json");
      return;
    }
    request_status = loom_serve_image_http_parse(
        loom_serve_http_request_body_text(request), &options, &image_request);
  } else if (request->multipart) {
    request_status = loom_serve_image_http_parse_edit_multipart(
        loom_serve_http_multipart_parts(request->multipart), &options,
        &image_request);
  } else if (iree_string_view_equal_case(
                 loom_serve_http_request_media_type(request),
                 IREE_SV("application/json"))) {
    request_status = loom_serve_image_http_parse_edit_json(
        loom_serve_http_request_body_text(request), &options, &image_request);
  } else {
    loom_serve_image_http_decline(
        service, arrival_time, &consumer, IREE_STATUS_FAILED_PRECONDITION,
        "Content-Type must be multipart/form-data or application/json");
    return;
  }
  bool accepted = false;
  if (iree_status_is_ok(request_status)) {
    request_status = loom_serve_image_service_try_accept(
        service, &image_request, arrival_time, &consumer, &accepted);
  }
  if (accepted) {
    iree_status_free(request_status);
    return;
  }
  if (iree_status_is_ok(request_status)) {
    request_status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                      "image admission queue is full");
  }
  loom_serve_image_service_decline(service, arrival_time, &consumer,
                                   LOOM_SERVE_IMAGE_RESULT_REQUEST_REJECTED,
                                   request_status);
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
