// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/completion.h"

#include <limits.h>

#include "iree/base/internal/json.h"
#include "iree/base/internal/unicode.h"
#include "loom/serve/service/text/chat_fields.h"
#include "loom/util/json.h"
#include "loom/util/stream.h"

static iree_status_t loom_serve_text_completion_fields(
    iree_string_view_t object, iree_host_size_t count,
    loom_serve_text_chat_field_t* fields) {
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_fields_read(
      object, count, fields, LOOM_SERVE_TEXT_CHAT_FIELDS_IGNORE_UNKNOWN));
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (fields[i].type == IREE_JSON_VALUE_TYPE_NULL) {
      fields[i].value = iree_string_view_empty();
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_text_completion_decode(
    iree_string_builder_t* output, iree_string_view_t raw) {
  char* data = NULL;
  iree_host_size_t capacity = 0;
  IREE_RETURN_IF_ERROR(iree_string_builder_reserve_for_append(
      output, raw.size, &data, &capacity));
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(iree_json_unescape_string(raw, capacity, data, &length));
  iree_string_builder_commit_append(output, length);
  return iree_ok_status();
}

static iree_status_t loom_serve_text_completion_parse(
    iree_string_view_t model_name, iree_string_view_t body,
    loom_serve_text_chat_t* request) {
  if (!iree_unicode_utf8_validate(body)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "completion JSON must be UTF-8");
  }
  iree_string_view_t cursor = body;
  iree_string_view_t object;
  IREE_RETURN_IF_ERROR(iree_json_consume_object(&cursor, &object));
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&cursor));
  if (cursor.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "trailing completion JSON");
  }
  loom_serve_text_chat_field_t fields[] = {
      {"model", LOOM_SERVE_TEXT_CHAT_STRING},
      {"prompt", LOOM_SERVE_TEXT_CHAT_STRING},
      {"stream", LOOM_SERVE_TEXT_CHAT_BOOL | LOOM_SERVE_TEXT_CHAT_NULL},
      {"max_tokens", LOOM_SERVE_TEXT_CHAT_NUMBER | LOOM_SERVE_TEXT_CHAT_NULL},
      {"stream_options",
       LOOM_SERVE_TEXT_CHAT_OBJECT | LOOM_SERVE_TEXT_CHAT_NULL},
      {"ignore_eos", LOOM_SERVE_TEXT_CHAT_BOOL | LOOM_SERVE_TEXT_CHAT_NULL},
  };
  IREE_RETURN_IF_ERROR(loom_serve_text_completion_fields(
      object, IREE_ARRAYSIZE(fields), fields));
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&fields[0]));
  IREE_RETURN_IF_ERROR(loom_serve_text_chat_required(&fields[1]));

  iree_string_builder_t decoded_model;
  iree_string_builder_initialize(request->host_allocator, &decoded_model);
  iree_status_t status =
      loom_serve_text_completion_decode(&decoded_model, fields[0].value);
  if (iree_status_is_ok(status) &&
      !iree_string_view_equal(iree_string_builder_view(&decoded_model),
                              model_name)) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "select model %.*s",
                              (int)model_name.size, model_name.data);
  }
  iree_string_builder_deinitialize(&decoded_model);
  IREE_RETURN_IF_ERROR(status);

  if (fields[2].type == IREE_JSON_VALUE_TYPE_TRUE) {
    request->flags |= LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM;
  }
  if (fields[3].value.data) {
    uint64_t max_tokens = 0;
    IREE_RETURN_IF_ERROR(iree_json_parse_uint64(fields[3].value, &max_tokens));
    if (!max_tokens || max_tokens > INT32_MAX) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "output limit must be in [1, %d]", INT32_MAX);
    }
    request->max_tokens = (iree_host_size_t)max_tokens;
    request->flags |= LOOM_SERVE_TEXT_REQUEST_FLAG_EXPLICIT_MAX_TOKENS;
  }
  if (fields[4].value.data &&
      iree_any_bit_set(request->flags, LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM)) {
    loom_serve_text_chat_field_t options[] = {
        {"include_usage",
         LOOM_SERVE_TEXT_CHAT_BOOL | LOOM_SERVE_TEXT_CHAT_NULL},
    };
    IREE_RETURN_IF_ERROR(loom_serve_text_completion_fields(
        fields[4].value, IREE_ARRAYSIZE(options), options));
    if (options[0].type == IREE_JSON_VALUE_TYPE_TRUE) {
      request->flags |= LOOM_SERVE_TEXT_REQUEST_FLAG_INCLUDE_USAGE;
    }
  }
  if (fields[5].type == IREE_JSON_VALUE_TYPE_TRUE) {
    if (!iree_any_bit_set(request->flags,
                          LOOM_SERVE_TEXT_REQUEST_FLAG_EXPLICIT_MAX_TOKENS)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "ignore_eos requires an explicit max_tokens output limit");
    }
    request->flags |= LOOM_SERVE_TEXT_REQUEST_FLAG_IGNORE_EOS;
  }
  return loom_serve_text_completion_decode(&request->prompt, fields[1].value);
}

iree_status_t loom_serve_text_completion_initialize(
    const loom_serve_text_chat_policy_t* policy, iree_string_view_t model_name,
    iree_vm_buffer_t* body, uint64_t request_id,
    iree_host_size_t default_max_tokens, iree_allocator_t host_allocator,
    loom_serve_text_chat_t* out_request) {
  loom_serve_text_chat_initialize_storage(policy, default_max_tokens,
                                          host_allocator, out_request);
  const iree_string_view_t json =
      iree_make_string_view((const char*)iree_vm_buffer_const_data(body),
                            iree_vm_buffer_length(body));
  iree_status_t status =
      loom_serve_text_completion_parse(model_name, json, out_request);
  if (iree_status_is_ok(status)) {
    status =
        loom_serve_text_chat_resolve_options(out_request, body, request_id);
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_text_chat_deinitialize(out_request);
  }
  return status;
}

static iree_status_t loom_serve_text_completion_quote(
    iree_string_builder_t* output, iree_string_view_t value) {
  loom_output_stream_t stream;
  loom_output_stream_for_builder(output, &stream);
  return loom_json_write_escaped_string(&stream, value);
}

iree_status_t loom_serve_text_completion_event(
    const loom_serve_text_response_t* response, iree_string_view_t text,
    iree_string_view_t finish_reason, iree_string_builder_t* output) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "data: "));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_response_begin(response, "text_completion", output));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      output, ",\"choices\":[{\"index\":0,\"text\":"));
  IREE_RETURN_IF_ERROR(loom_serve_text_completion_quote(output, text));
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, ",\"finish_reason\":"));
  if (finish_reason.size) {
    IREE_RETURN_IF_ERROR(
        loom_serve_text_completion_quote(output, finish_reason));
  } else {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "null"));
  }
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, ",\"logprobs\":null}]"));
  if (iree_any_bit_set(response->flags,
                       LOOM_SERVE_TEXT_REQUEST_FLAG_INCLUDE_USAGE)) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(output, ",\"usage\":null"));
  }
  return iree_string_builder_append_cstring(output, "}\n\n");
}

iree_status_t loom_serve_text_completion_usage(
    const loom_serve_text_response_t* response, iree_string_builder_t* output) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "data: "));
  IREE_RETURN_IF_ERROR(
      loom_serve_text_response_begin(response, "text_completion", output));
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, ",\"choices\":[],\"usage\":"));
  IREE_RETURN_IF_ERROR(loom_serve_text_response_usage(response, output));
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, ",\"timings\":"));
  IREE_RETURN_IF_ERROR(loom_serve_text_response_timings(response, output));
  return iree_string_builder_append_cstring(output, "}\n\n");
}

iree_status_t loom_serve_text_completion_response(
    const loom_serve_text_response_t* response, iree_string_view_t text,
    iree_string_view_t finish_reason, iree_string_builder_t* output) {
  IREE_RETURN_IF_ERROR(
      loom_serve_text_response_begin(response, "text_completion", output));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      output, ",\"choices\":[{\"index\":0,\"text\":"));
  IREE_RETURN_IF_ERROR(loom_serve_text_completion_quote(output, text));
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, ",\"finish_reason\":"));
  IREE_RETURN_IF_ERROR(loom_serve_text_completion_quote(output, finish_reason));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      output, ",\"logprobs\":null}],\"usage\":"));
  IREE_RETURN_IF_ERROR(loom_serve_text_response_usage(response, output));
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, ",\"timings\":"));
  IREE_RETURN_IF_ERROR(loom_serve_text_response_timings(response, output));
  return iree_string_builder_append_cstring(output, "}");
}
