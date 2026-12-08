// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/request.h"

#include <math.h>
#include <string.h>

#include "iree/base/internal/base64.h"
#include "iree/base/internal/json.h"
#include "iree/base/internal/unicode.h"

typedef struct loom_serve_speech_field_t {
  // Literal decoded protocol key.
  const char* name;
  // Accepted JSON value types as bit positions.
  uint32_t types;
  // Raw value view, with NULL data denoting absence.
  iree_string_view_t value;
  // Actual JSON type, set only when value is present.
  iree_json_value_type_t type;
} loom_serve_speech_field_t;

typedef struct loom_serve_speech_fields_t {
  // Number of recognized fields in values.
  iree_host_size_t count;
  // Mutable parser results, borrowed during object enumeration.
  loom_serve_speech_field_t* values;
} loom_serve_speech_fields_t;

#define SPEECH_STRING (1u << IREE_JSON_VALUE_TYPE_STRING)
#define SPEECH_NUMBER (1u << IREE_JSON_VALUE_TYPE_NUMBER)
#define SPEECH_OBJECT (1u << IREE_JSON_VALUE_TYPE_OBJECT)

static iree_status_t loom_serve_speech_request_validate(
    iree_string_view_t input, iree_string_view_t instructions, float speed,
    bool has_conditioning) {
  if (!iree_unicode_utf8_validate(input) ||
      !iree_unicode_utf8_validate(instructions)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "speech strings must be UTF-8");
  }
  if (!input.size || !has_conditioning) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "speech requires input and either a voice identifier "
        "without NUL bytes or a portable reference");
  }
  if (!isfinite(speed) || speed < 0.25f || speed > 4.0f) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "speech speed must be between 0.25 and 4");
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_speech_field_visit(void* user_data,
                                                   iree_string_view_t key,
                                                   iree_json_value_type_t type,
                                                   iree_string_view_t value) {
  loom_serve_speech_fields_t* fields = user_data;
  // Every recognized protocol key fits here, including after JSON unescaping.
  char decoded[16];
  iree_host_size_t length = 0;
  iree_status_t status =
      iree_json_unescape_string(key, sizeof(decoded), decoded, &length);
  if (iree_status_is_resource_exhausted(status)) {
    iree_status_free(status);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported speech field name");
  }
  if (!iree_status_is_ok(status)) {
    return iree_status_annotate(status, IREE_SV("invalid speech field name"));
  }
  key = iree_make_string_view(decoded, length);
  for (iree_host_size_t i = 0; i < fields->count; ++i) {
    loom_serve_speech_field_t* field = &fields->values[i];
    if (iree_string_view_equal(key, iree_make_cstring_view(field->name))) {
      if (field->value.data || !(field->types & (1u << type))) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "duplicate or wrongly typed speech field '%s'",
                                field->name);
      }
      field->value = value;
      field->type = type;
      return iree_ok_status();
    }
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unsupported speech field '%.*s'", (int)key.size,
                          key.data);
}

static iree_status_t loom_serve_speech_decode_string(
    iree_string_view_t raw, iree_string_builder_t* output) {
  char* data = NULL;
  iree_host_size_t capacity = 0;
  IREE_RETURN_IF_ERROR(iree_string_builder_reserve_for_append(
      output, raw.size, &data, &capacity));
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(iree_json_unescape_string(raw, capacity, data, &length));
  iree_string_builder_commit_append(output, length);
  return iree_ok_status();
}

iree_string_view_t loom_serve_speech_voice_id(
    const loom_serve_speech_voice_ids_t* voices, iree_host_size_t ordinal) {
  const iree_string_view_t bytes = iree_string_builder_view(&voices->bytes);
  const iree_host_size_t begin = ordinal ? voices->offsets[ordinal - 1] : 0;
  const iree_host_size_t end =
      ordinal + 1 == voices->count ? bytes.size : voices->offsets[ordinal];
  return iree_make_string_view(bytes.data + begin, end - begin);
}

static iree_status_t loom_serve_speech_voice_id_append(
    loom_serve_speech_voice_ids_t* voices, iree_string_view_t value,
    bool escaped) {
  const iree_host_size_t begin = iree_string_builder_size(&voices->bytes);
  if (escaped) {
    IREE_RETURN_IF_ERROR(
        loom_serve_speech_decode_string(value, &voices->bytes));
  } else {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_string(&voices->bytes, value));
  }
  const iree_string_view_t id = iree_string_view_substr(
      iree_string_builder_view(&voices->bytes), begin, IREE_STRING_VIEW_NPOS);
  if (!id.size || !iree_unicode_utf8_validate(id) ||
      iree_string_view_find_char(id, '\0', 0) != IREE_STRING_VIEW_NPOS) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "voice at index %zu must be a nonempty UTF-8 ID without NUL bytes",
        voices->count);
  }
  if (voices->count) {
    if (voices->count > voices->offset_capacity) {
      IREE_RETURN_IF_ERROR(iree_allocator_grow_array(
          voices->bytes.allocator, voices->count, sizeof(*voices->offsets),
          &voices->offset_capacity, (void**)&voices->offsets));
    }
    voices->offsets[voices->count - 1] = begin;
  }
  ++voices->count;
  return iree_ok_status();
}

static iree_status_t loom_serve_speech_voice_id_visit(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  if (type == IREE_JSON_VALUE_TYPE_OBJECT) {
    loom_serve_speech_field_t id = {"id", SPEECH_STRING};
    loom_serve_speech_fields_t fields = {1, &id};
    IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
        value, loom_serve_speech_field_visit, &fields));
    if (!id.value.data) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "voice at index %zu requires id", index);
    }
    value = id.value;
  } else if (type != IREE_JSON_VALUE_TYPE_STRING) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "voice at index %zu requires an ID or an object with id", index);
  }
  return loom_serve_speech_voice_id_append(user_data, value, true);
}

static iree_status_t loom_serve_speech_match_string(
    iree_string_view_t raw, iree_string_view_t expected, const char* diagnostic,
    iree_allocator_t allocator) {
  iree_string_builder_t decoded;
  iree_string_builder_initialize(allocator, &decoded);
  iree_status_t status = loom_serve_speech_decode_string(raw, &decoded);
  if (iree_status_is_ok(status) &&
      !iree_string_view_equal(iree_string_builder_view(&decoded), expected)) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "%s", diagnostic);
  }
  iree_string_builder_deinitialize(&decoded);
  return status;
}

// The transport owns base64 and record framing. Only the model interprets a
// take's contents, including its identity, directed text and acoustic state.
static iree_status_t loom_serve_speech_take_visit(void* user_data,
                                                  iree_host_size_t index,
                                                  iree_json_value_type_t type,
                                                  iree_string_view_t value) {
  iree_string_builder_t* takes = user_data;
  if (type != IREE_JSON_VALUE_TYPE_STRING || !value.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "take at index %zu must be a nonempty base64 take",
                            index);
  }
  iree_string_builder_t unescaped;
  iree_string_builder_initialize(takes->allocator, &unescaped);
  iree_status_t status = iree_ok_status();
  if (iree_string_view_find_char(value, '\\', 0) != IREE_STRING_VIEW_NPOS) {
    status = loom_serve_speech_decode_string(value, &unescaped);
    value = iree_string_builder_view(&unescaped);
  }
  if (iree_status_is_ok(status)) {
    const iree_host_size_t size = iree_base64_decoded_size(value);
    iree_host_size_t record_length = 0;
    if (!size ||
        !iree_host_size_checked_add(sizeof(uint64_t), size, &record_length)) {
      status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "take at index %zu has invalid take length", index);
    } else {
      char* record = NULL;
      iree_host_size_t capacity = 0;
      status = iree_string_builder_reserve_for_append(takes, record_length,
                                                      &record, &capacity);
      if (iree_status_is_ok(status)) {
        iree_host_size_t decoded = 0;
        status = iree_base64_decode(
            value, iree_make_byte_span(record + sizeof(uint64_t), size),
            &decoded);
        if (iree_status_is_ok(status)) {
          iree_unaligned_store_le_u64(record, decoded);
          iree_string_builder_commit_append(takes, sizeof(uint64_t) + decoded);
        }
      }
    }
  }
  iree_string_builder_deinitialize(&unescaped);
  return status;
}

static iree_status_t loom_serve_speech_request_decode(
    iree_string_view_t body, iree_string_view_t model,
    iree_allocator_t host_allocator, loom_serve_speech_request_t* request,
    bool* native_pcm) {
  if (!iree_unicode_utf8_validate(body)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "speech JSON must be UTF-8");
  }
  iree_string_view_t cursor = body;
  iree_string_view_t object;
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
  IREE_RETURN_IF_ERROR(iree_json_consume_object(&cursor, &object));
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
  if (cursor.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "trailing speech JSON");
  }
  enum {
    INPUT,
    VOICE,
    INSTRUCTIONS,
    MODEL,
    SPEED,
    SEED,
    FORMAT,
    STREAM,
    REFERENCES,
    HISTORY,
    RETURN_TAKE
  };
  loom_serve_speech_field_t values[] = {
      {"input", SPEECH_STRING},
      {"voice",
       SPEECH_STRING | SPEECH_OBJECT | (1u << IREE_JSON_VALUE_TYPE_ARRAY)},
      {"instructions", SPEECH_STRING},
      {"model", SPEECH_STRING},
      {"speed", SPEECH_NUMBER},
      {"seed", SPEECH_NUMBER | SPEECH_STRING},
      {"response_format", SPEECH_STRING},
      {"stream_format", SPEECH_STRING},
      {"references", 1u << IREE_JSON_VALUE_TYPE_ARRAY},
      {"history", 1u << IREE_JSON_VALUE_TYPE_ARRAY},
      {"return_take",
       (1u << IREE_JSON_VALUE_TYPE_TRUE) | (1u << IREE_JSON_VALUE_TYPE_FALSE)}};
  loom_serve_speech_fields_t fields = {IREE_ARRAYSIZE(values), values};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      object, loom_serve_speech_field_visit, &fields));
  if (!values[INPUT].value.data || !values[MODEL].value.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "speech requires input and model");
  }
  IREE_RETURN_IF_ERROR(loom_serve_speech_match_string(
      values[MODEL].value, model, "speech model does not match this deployment",
      host_allocator));
  if (!values[FORMAT].value.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "select response_format='pcm' or 'pcm_native'");
  }
  char format[sizeof("pcm_native")];
  iree_host_size_t format_length = 0;
  iree_status_t format_status = iree_json_unescape_string(
      values[FORMAT].value, sizeof(format), format, &format_length);
  if (!iree_status_is_ok(format_status)) {
    if (!iree_status_is_resource_exhausted(format_status)) {
      return format_status;
    }
    iree_status_free(format_status);
    format_length = 0;
  }
  iree_string_view_t decoded_format =
      iree_make_string_view(format, format_length);
  *native_pcm = iree_string_view_equal(decoded_format, IREE_SV("pcm_native"));
  if (!*native_pcm && !iree_string_view_equal(decoded_format, IREE_SV("pcm"))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "select response_format='pcm' or 'pcm_native'");
  }
  if (values[STREAM].value.data) {
    iree_string_builder_t stream;
    iree_string_builder_initialize(host_allocator, &stream);
    iree_status_t status =
        loom_serve_speech_decode_string(values[STREAM].value, &stream);
    if (iree_status_is_ok(status)) {
      const iree_string_view_t name = iree_string_builder_view(&stream);
      request->event_stream = iree_string_view_equal(name, IREE_SV("sse"));
      if (!request->event_stream &&
          !iree_string_view_equal(name, IREE_SV("audio"))) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "select stream_format='audio' or 'sse'");
      }
    }
    iree_string_builder_deinitialize(&stream);
    IREE_RETURN_IF_ERROR(status);
  }
  request->return_take =
      values[RETURN_TAKE].type == IREE_JSON_VALUE_TYPE_TRUE &&
      values[RETURN_TAKE].value.data;
  if (request->return_take && !request->event_stream) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "return_take requires stream_format='sse'");
  }
  if (values[REFERENCES].value.data) {
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        values[REFERENCES].value, loom_serve_speech_take_visit,
        &request->references));
  }
  if (values[HISTORY].value.data) {
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        values[HISTORY].value, loom_serve_speech_take_visit,
        &request->history));
  }
  if (values[SPEED].value.data &&
      !iree_string_view_atof(values[SPEED].value, &request->speed)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "speech speed must be between 0.25 and 4");
  }
  if (values[SEED].value.data) {
    iree_string_builder_t decoded;
    iree_string_builder_initialize(host_allocator, &decoded);
    iree_string_view_t seed = values[SEED].value;
    iree_status_t status = iree_ok_status();
    if (values[SEED].type == IREE_JSON_VALUE_TYPE_STRING) {
      status = loom_serve_speech_decode_string(seed, &decoded);
      seed = iree_string_builder_view(&decoded);
    }
    if (iree_status_is_ok(status)) {
      status = iree_json_parse_uint64(seed, &request->seed);
    }
    iree_string_builder_deinitialize(&decoded);
    IREE_RETURN_IF_ERROR(status);
  }
  if (values[VOICE].type == IREE_JSON_VALUE_TYPE_ARRAY) {
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        values[VOICE].value, loom_serve_speech_voice_id_visit,
        &request->voices));
    if (!request->voices.count) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "voice array must contain at least one ID");
    }
  } else if (values[VOICE].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_speech_voice_id_visit(
        &request->voices, 0, values[VOICE].type, values[VOICE].value));
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_speech_decode_string(values[INPUT].value, &request->input));
  if (values[INSTRUCTIONS].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_speech_decode_string(
        values[INSTRUCTIONS].value, &request->instructions));
  }
  return loom_serve_speech_request_validate(
      iree_string_builder_view(&request->input),
      iree_string_builder_view(&request->instructions), request->speed,
      request->voices.count || iree_string_builder_size(&request->references));
}

void loom_serve_speech_request_deinitialize(
    loom_serve_speech_request_t* request) {
  iree_string_builder_deinitialize(&request->input);
  iree_allocator_free(request->voices.bytes.allocator, request->voices.offsets);
  iree_string_builder_deinitialize(&request->voices.bytes);
  iree_string_builder_deinitialize(&request->instructions);
  iree_string_builder_deinitialize(&request->references);
  iree_string_builder_deinitialize(&request->history);
  memset(request, 0, sizeof(*request));
}

iree_status_t loom_serve_speech_request_initialize_text(
    iree_string_view_t input, iree_string_view_t voice,
    iree_string_view_t instructions, uint64_t seed, float speed,
    iree_allocator_t host_allocator, loom_serve_speech_request_t* out_request) {
  const iree_string_view_list_t voices = {1, &voice};
  return loom_serve_speech_request_initialize_text_voices(
      input, voices, instructions, seed, speed, host_allocator, out_request);
}

iree_status_t loom_serve_speech_request_initialize_text_voices(
    iree_string_view_t input, iree_string_view_list_t voices,
    iree_string_view_t instructions, uint64_t seed, float speed,
    iree_allocator_t host_allocator, loom_serve_speech_request_t* out_request) {
  memset(out_request, 0, sizeof(*out_request));
  IREE_RETURN_IF_ERROR(loom_serve_speech_request_validate(
      input, instructions, speed, voices.count && voices.values));
  iree_string_builder_initialize(host_allocator, &out_request->input);
  iree_string_builder_initialize(host_allocator, &out_request->voices.bytes);
  iree_string_builder_initialize(host_allocator, &out_request->instructions);
  iree_string_builder_initialize(host_allocator, &out_request->references);
  iree_string_builder_initialize(host_allocator, &out_request->history);
  out_request->seed = seed;
  out_request->speed = speed;
  iree_status_t status =
      iree_string_builder_append_string(&out_request->input, input);
  for (iree_host_size_t i = 0; i < voices.count && iree_status_is_ok(status);
       ++i) {
    status = loom_serve_speech_voice_id_append(&out_request->voices,
                                               voices.values[i], false);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(&out_request->instructions,
                                               instructions);
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_speech_request_deinitialize(out_request);
  }
  return status;
}

iree_status_t loom_serve_speech_request_initialize(
    iree_string_view_t body, iree_string_view_t model,
    iree_allocator_t host_allocator, loom_serve_speech_request_t* out_request,
    bool* out_native_pcm) {
  memset(out_request, 0, sizeof(*out_request));
  iree_string_builder_initialize(host_allocator, &out_request->input);
  iree_string_builder_initialize(host_allocator, &out_request->voices.bytes);
  iree_string_builder_initialize(host_allocator, &out_request->instructions);
  iree_string_builder_initialize(host_allocator, &out_request->references);
  iree_string_builder_initialize(host_allocator, &out_request->history);
  out_request->speed = 1.0f;
  bool native_pcm = false;
  iree_status_t status = loom_serve_speech_request_decode(
      body, model, host_allocator, out_request, &native_pcm);
  if (out_native_pcm) {
    *out_native_pcm = iree_status_is_ok(status) && native_pcm;
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_speech_request_deinitialize(out_request);
  }
  return status;
}
