// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/http/json_error.h"

#include "loom/util/json.h"

static iree_status_t loom_serve_http_json_error_quote(
    iree_string_builder_t* output, iree_string_view_t value) {
  loom_output_stream_t stream;
  loom_output_stream_for_builder(output, &stream);
  return loom_json_write_escaped_string(&stream, value);
}

iree_status_t loom_serve_http_json_error_format(iree_string_view_t type,
                                                iree_string_view_t code,
                                                iree_string_view_t message,
                                                iree_string_builder_t* output) {
  if (iree_string_view_is_empty(type) || iree_string_view_is_empty(message)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "JSON error type and message are required");
  }
  iree_string_builder_reset(output);
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, "{\"error\":{\"message\":"));
  IREE_RETURN_IF_ERROR(loom_serve_http_json_error_quote(output, message));
  if (!iree_string_view_is_empty(code)) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(output, ",\"code\":"));
    IREE_RETURN_IF_ERROR(loom_serve_http_json_error_quote(output, code));
  }
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, ",\"type\":"));
  IREE_RETURN_IF_ERROR(loom_serve_http_json_error_quote(output, type));
  return iree_string_builder_append_cstring(output, "}}");
}
