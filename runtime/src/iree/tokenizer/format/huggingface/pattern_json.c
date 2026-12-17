// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/format/huggingface/pattern_json.h"

#include "iree/base/internal/json.h"

static iree_status_t iree_tokenizer_huggingface_pattern_field(
    void* user_data, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  iree_tokenizer_huggingface_pattern_t* pattern = user_data;
  bool is_regex = iree_string_view_equal(key, IREE_SV("Regex"));
  if (pattern->escaped.data ||
      (!is_regex && !iree_string_view_equal(key, IREE_SV("String")))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected exactly one String or Regex pattern");
  }
  if (type != IREE_JSON_VALUE_TYPE_STRING || !value.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "%.*s pattern must be a nonempty string",
                            (int)key.size, key.data);
  }
  pattern->escaped = value;
  pattern->is_regex = is_regex;
  return iree_ok_status();
}

iree_status_t iree_tokenizer_huggingface_lookup_pattern(
    iree_string_view_t component,
    iree_tokenizer_huggingface_pattern_t* out_pattern) {
  *out_pattern = (iree_tokenizer_huggingface_pattern_t){0};
  iree_string_view_t value;
  IREE_RETURN_IF_ERROR(
      iree_json_lookup_object_value(component, IREE_SV("pattern"), &value));
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      value, iree_tokenizer_huggingface_pattern_field, out_pattern));
  if (!out_pattern->escaped.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing String or Regex pattern");
  }
  return iree_ok_status();
}
