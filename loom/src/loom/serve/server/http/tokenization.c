// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/server/http/tokenization.h"

#include <inttypes.h>
#include <string.h>

#include "iree/base/internal/json.h"
#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/vocab/vocab.h"
#include "loom/util/json.h"

void loom_serve_http_tokenization_input_initialize(
    const loom_serve_http_request_t* request,
    loom_serve_http_tokenization_operation_t operation,
    loom_serve_http_tokenization_input_t* out_input) {
  *out_input = (loom_serve_http_tokenization_input_t){
      .body_sequence = request->body,
      .body = loom_serve_http_request_body_text(request),
      .operation = operation,
  };
  iree_byte_sequence_retain(out_input->body_sequence);
}

void loom_serve_http_tokenization_input_deinitialize(
    loom_serve_http_tokenization_input_t* input) {
  iree_byte_sequence_release(input->body_sequence);
  *input = (loom_serve_http_tokenization_input_t){0};
}

typedef struct loom_serve_http_tokenization_field_t {
  // Protocol key, without escapes.
  const char* name;
  // Permitted JSON types as bit positions.
  uint32_t types;
  // Borrowed JSON value; NULL data means the field has not occurred.
  iree_string_view_t value;
} loom_serve_http_tokenization_field_t;

typedef struct loom_serve_http_tokenization_fields_t {
  // Mutable field table consumed exactly once at the HTTP input boundary.
  loom_serve_http_tokenization_field_t* values;
  // Number of fields accepted by this route.
  iree_host_size_t count;
} loom_serve_http_tokenization_fields_t;

static iree_status_t loom_serve_http_tokenization_field_visit(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_http_tokenization_fields_t* fields = user_data;
  for (iree_host_size_t i = 0; i < fields->count; ++i) {
    loom_serve_http_tokenization_field_t* field = &fields->values[i];
    if (!iree_string_view_equal(key, iree_make_cstring_view(field->name))) {
      continue;
    }
    if (field->value.data || !(field->types & (1u << type))) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "duplicate or wrongly typed field '%s'",
                              field->name);
    }
    field->value = value;
    return iree_ok_status();
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unsupported tokenization field '%.*s'",
                          (int)key.size, key.data);
}

static iree_status_t loom_serve_http_tokenization_parse(
    iree_string_view_t body, loom_serve_http_tokenization_fields_t fields) {
  if (!iree_unicode_utf8_validate(body)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tokenization JSON must be UTF-8");
  }
  iree_string_view_t cursor = body, object;
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
  IREE_RETURN_IF_ERROR(iree_json_consume_object(&cursor, &object));
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
  if (cursor.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "trailing tokenization JSON");
  }
  return iree_json_enumerate_object_typed(
      object, loom_serve_http_tokenization_field_visit, &fields);
}

static iree_status_t loom_serve_http_tokenization_append_ids(
    iree_string_builder_t* output, iree_host_size_t count, const int32_t* ids,
    bool* first) {
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    status = iree_string_builder_append_format(output, "%s%" PRId32,
                                               *first ? "" : ",", ids[i]);
    *first = false;
  }
  return status;
}

// Output credit bounds temporary IDs, not the complete utility response.
static iree_status_t loom_serve_http_tokenization_encode(
    const iree_tokenizer_t* tokenizer, iree_string_view_t text,
    iree_tokenizer_encode_flags_t flags, iree_string_builder_t* output,
    iree_allocator_t host_allocator) {
  iree_host_size_t state_size = 0;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_encode_state_calculate_size(tokenizer, &state_size));
  const iree_host_size_t transform_size =
      iree_tokenizer_transform_buffer_recommended_size(text.size);
  iree_host_size_t storage_size = 0;
  if (!iree_host_size_checked_add(state_size, transform_size, &storage_size)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "tokenizer storage size overflow");
  }
  uint8_t* storage = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      host_allocator, storage_size, (void**)&storage));
  iree_tokenizer_encode_state_t* state = NULL;
  iree_status_t status = iree_tokenizer_encode_state_initialize(
      tokenizer, iree_make_byte_span(storage, state_size),
      iree_make_byte_span(storage + state_size, transform_size),
      (iree_tokenizer_offset_run_list_t){0},
      IREE_TOKENIZER_ENCODE_FLAG_AT_INPUT_START | flags, host_allocator,
      &state);
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(output, "{\"tokens\":[");
  }
  int32_t tokens[1024];
  bool first = true;
  while (iree_status_is_ok(status) && text.size) {
    iree_host_size_t consumed = 0, produced = 0;
    status = iree_tokenizer_encode_state_feed(
        state, text,
        iree_tokenizer_make_token_output(tokens, NULL, NULL,
                                         IREE_ARRAYSIZE(tokens)),
        &consumed, &produced);
    text = iree_string_view_substr(text, consumed, IREE_STRING_VIEW_NPOS);
    if (iree_status_is_ok(status)) {
      status = loom_serve_http_tokenization_append_ids(output, produced, tokens,
                                                       &first);
    }
  }
  if (iree_status_is_ok(status)) {
    do {
      iree_host_size_t produced = 0;
      status = iree_tokenizer_encode_state_finalize(
          state,
          iree_tokenizer_make_token_output(tokens, NULL, NULL,
                                           IREE_ARRAYSIZE(tokens)),
          &produced);
      if (iree_status_is_ok(status)) {
        status = loom_serve_http_tokenization_append_ids(output, produced,
                                                         tokens, &first);
      }
    } while (iree_status_is_ok(status) &&
             iree_tokenizer_encode_state_has_pending(state));
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(output, "]}");
  }
  if (state) {
    iree_tokenizer_encode_state_deinitialize(state);
  }
  iree_allocator_free(host_allocator, storage);
  return status;
}

static iree_status_t loom_serve_http_tokenization_parse_content(
    iree_string_view_t body, iree_string_view_t* out_content,
    iree_tokenizer_encode_flags_t* out_flags) {
  const uint32_t string_type = 1u << IREE_JSON_VALUE_TYPE_STRING;
  const uint32_t boolean_types =
      (1u << IREE_JSON_VALUE_TYPE_TRUE) | (1u << IREE_JSON_VALUE_TYPE_FALSE);
  loom_serve_http_tokenization_field_t fields[] = {
      {"model", string_type},
      {"content", string_type},
      {"add_special", boolean_types},
      {"parse_special", boolean_types},
      {"with_pieces", boolean_types}};
  IREE_RETURN_IF_ERROR(loom_serve_http_tokenization_parse(
      body,
      (loom_serve_http_tokenization_fields_t){fields, IREE_ARRAYSIZE(fields)}));
  if (!fields[1].value.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "content string is required");
  }
  bool add_special = false, parse_special = true, with_pieces = false;
  if (fields[2].value.data) {
    IREE_RETURN_IF_ERROR(iree_json_parse_bool(fields[2].value, &add_special));
  }
  if (fields[3].value.data) {
    IREE_RETURN_IF_ERROR(iree_json_parse_bool(fields[3].value, &parse_special));
  }
  if (fields[4].value.data) {
    IREE_RETURN_IF_ERROR(iree_json_parse_bool(fields[4].value, &with_pieces));
  }
  if (with_pieces) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "raw token pieces are not supported");
  }
  *out_content = fields[1].value;
  *out_flags =
      (add_special ? IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS : 0) |
      (parse_special ? 0
                     : IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING);
  return iree_ok_status();
}

static iree_status_t loom_serve_http_tokenize(const iree_tokenizer_t* tokenizer,
                                              iree_string_view_t body,
                                              iree_string_builder_t* output,
                                              iree_allocator_t host_allocator,
                                              bool* out_input_error) {
  iree_string_view_t content;
  iree_tokenizer_encode_flags_t flags;
  iree_status_t status =
      loom_serve_http_tokenization_parse_content(body, &content, &flags);
  if (!iree_status_is_ok(status)) {
    *out_input_error = true;
    return status;
  }
  char* text = NULL;
  // JSON unescaping cannot expand the transport-admitted source span.
  const iree_host_size_t capacity = content.size;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, iree_max(1, capacity), (void**)&text));
  iree_host_size_t length = 0;
  status = iree_json_unescape_string(content, capacity, text, &length);
  const iree_string_view_t value = iree_make_string_view(text, length);
  if (iree_status_is_ok(status) && !iree_unicode_utf8_validate(value)) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "decoded content must be UTF-8");
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_http_tokenization_encode(tokenizer, value, flags,
                                                 output, host_allocator);
  } else {
    *out_input_error = true;
  }
  iree_allocator_free(host_allocator, text);
  return status;
}

typedef struct loom_serve_http_tokenization_ids_t {
  // Borrowed immutable vocabulary for external ID validation.
  const iree_tokenizer_vocab_t* vocab;
  // Writable token array, sized to the validated JSON array length.
  int32_t* values;
} loom_serve_http_tokenization_ids_t;

static iree_status_t loom_serve_http_tokenization_id_visit(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_http_tokenization_ids_t* ids = user_data;
  uint64_t id = 0;
  // JSON integers have no leading zeros. Every nonnegative int32 token ID
  // fits in ten decimal digits and can be parsed without uint64 overflow.
  if (type != IREE_JSON_VALUE_TYPE_NUMBER || value.size > 10) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "token IDs must be nonnegative 32-bit integers");
  }
  IREE_RETURN_IF_ERROR(iree_json_parse_uint64(value, &id));
  if (id > INT32_MAX || id >= iree_tokenizer_vocab_capacity(ids->vocab) ||
      iree_any_bit_set(
          iree_tokenizer_vocab_token_attrs(ids->vocab, (int32_t)id),
          IREE_TOKENIZER_TOKEN_ATTR_UNUSED)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "token ID %" PRIu64 " is not in the vocabulary",
                            id);
  }
  ids->values[index] = (int32_t)id;
  return iree_ok_status();
}

static iree_status_t loom_serve_http_tokenization_decode(
    const iree_tokenizer_t* tokenizer, iree_tokenizer_token_id_list_t tokens,
    iree_string_builder_t* output, iree_allocator_t host_allocator) {
  iree_host_size_t state_size = 0;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_decode_state_calculate_size(tokenizer, &state_size));
  uint8_t* storage = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, state_size, (void**)&storage));
  iree_tokenizer_decode_state_t* state = NULL;
  iree_status_t status = iree_tokenizer_decode_state_initialize(
      tokenizer, IREE_TOKENIZER_DECODE_FLAG_NONE,
      iree_make_byte_span(storage, state_size), &state);
  loom_output_stream_t stream;
  loom_output_stream_for_builder(output, &stream);
  loom_json_string_writer_t string;
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(output, "{\"content\":");
  }
  if (iree_status_is_ok(status)) {
    status = loom_json_string_begin(&stream, &string);
  }
  iree_string_builder_t scratch;
  iree_string_builder_initialize(host_allocator, &scratch);
  iree_host_size_t minimum_capacity =
      IREE_TOKENIZER_DECODE_OUTPUT_RECOMMENDED_SIZE;
  while (iree_status_is_ok(status) && tokens.count) {
    char* text = NULL;
    iree_host_size_t capacity = 0;
    status = iree_string_builder_reserve_for_append(&scratch, minimum_capacity,
                                                    &text, &capacity);
    iree_host_size_t consumed = 0, produced = 0;
    if (iree_status_is_ok(status)) {
      status = iree_tokenizer_decode_state_feed(
          state, tokens, iree_make_mutable_string_view(text, capacity),
          &consumed, &produced);
    }
    tokens.values += consumed;
    tokens.count -= consumed;
    if (iree_status_is_ok(status)) {
      status = loom_output_stream_write(&string.stream,
                                        iree_make_string_view(text, produced));
      // An indivisible token may exceed the usual output chunk. Grow only
      // when fresh output credit could not consume or produce anything.
      if (!consumed && !produced) {
        minimum_capacity = capacity + 1;
      }
    }
  }
  bool complete = false;
  while (iree_status_is_ok(status) && !complete) {
    char* text = NULL;
    iree_host_size_t capacity = 0;
    status = iree_string_builder_reserve_for_append(&scratch, minimum_capacity,
                                                    &text, &capacity);
    iree_host_size_t produced = 0;
    if (iree_status_is_ok(status)) {
      status = iree_tokenizer_decode_state_finalize(
          state, iree_make_mutable_string_view(text, capacity), &produced);
      // Finalize allocates nothing and uses RESOURCE_EXHAUSTED for output
      // credit. Preserve its written prefix and resume the retained tail.
      complete = !iree_status_is_resource_exhausted(status);
      if (!complete) {
        iree_status_free(status);
        status = iree_ok_status();
        if (!produced) {
          minimum_capacity = capacity + 1;
        }
      }
    }
    if (iree_status_is_ok(status)) {
      status = loom_output_stream_write(&string.stream,
                                        iree_make_string_view(text, produced));
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_json_string_end(&string);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(output, "}");
  }
  if (state) {
    iree_tokenizer_decode_state_deinitialize(state);
  }
  iree_string_builder_deinitialize(&scratch);
  iree_allocator_free(host_allocator, storage);
  return status;
}

static iree_status_t loom_serve_http_tokenization_parse_ids(
    iree_string_view_t body, iree_string_view_t* out_array,
    iree_host_size_t* out_count) {
  loom_serve_http_tokenization_field_t fields[] = {
      {"model", 1u << IREE_JSON_VALUE_TYPE_STRING},
      {"tokens", 1u << IREE_JSON_VALUE_TYPE_ARRAY}};
  IREE_RETURN_IF_ERROR(loom_serve_http_tokenization_parse(
      body,
      (loom_serve_http_tokenization_fields_t){fields, IREE_ARRAYSIZE(fields)}));
  if (!fields[1].value.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tokens array is required");
  }
  *out_array = fields[1].value;
  return iree_json_array_length(fields[1].value, out_count);
}

static iree_status_t loom_serve_http_detokenize(
    const iree_tokenizer_t* tokenizer, iree_string_view_t body,
    iree_string_builder_t* output, iree_allocator_t host_allocator,
    bool* out_input_error) {
  iree_string_view_t array;
  iree_host_size_t count = 0;
  iree_status_t status =
      loom_serve_http_tokenization_parse_ids(body, &array, &count);
  if (!iree_status_is_ok(status)) {
    *out_input_error = true;
    return status;
  }
  loom_serve_http_tokenization_ids_t ids = {
      .vocab = iree_tokenizer_vocab(tokenizer)};
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc_array(host_allocator, iree_max(1, count),
                                  sizeof(*ids.values), (void**)&ids.values));
  status = iree_json_enumerate_array_typed(
      array, loom_serve_http_tokenization_id_visit, &ids);
  if (iree_status_is_ok(status)) {
    status = loom_serve_http_tokenization_decode(
        tokenizer, iree_tokenizer_make_token_id_list(ids.values, count), output,
        host_allocator);
  } else {
    *out_input_error = true;
  }
  iree_allocator_free(host_allocator, ids.values);
  return status;
}

iree_status_t loom_serve_http_tokenization_execute(
    const loom_serve_http_tokenization_input_t* input,
    const iree_tokenizer_t* tokenizer, iree_string_builder_t* output,
    iree_allocator_t host_allocator, bool* out_input_error) {
  *out_input_error = false;
  return input->operation == LOOM_SERVE_HTTP_TOKENIZATION_ENCODE
             ? loom_serve_http_tokenize(tokenizer, input->body, output,
                                        host_allocator, out_input_error)
             : loom_serve_http_detokenize(tokenizer, input->body, output,
                                          host_allocator, out_input_error);
}
