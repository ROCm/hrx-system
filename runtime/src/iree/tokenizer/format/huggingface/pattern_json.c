// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/format/huggingface/pattern_json.h"

#include "iree/base/internal/json.h"

iree_status_t iree_tokenizer_huggingface_lookup_pattern(
    iree_tokenizer_huggingface_version_t version, iree_string_view_t component,
    iree_tokenizer_huggingface_pattern_t* out_pattern) {
  *out_pattern = (iree_tokenizer_huggingface_pattern_t){0};
  iree_string_view_t value;
  IREE_RETURN_IF_ERROR(
      iree_json_lookup_object_value(component, IREE_SV("pattern"), &value));

  enum { LITERAL, REGEX };
  const iree_tokenizer_huggingface_field_t alternatives[] = {
      [LITERAL] = {IREE_SVL("String"), IREE_JSON_VALUE_TYPE_STRING, false},
      [REGEX] = {IREE_SVL("Regex"),
                 version == IREE_TOKENIZER_HUGGINGFACE_V1
                     ? IREE_JSON_VALUE_TYPE_STRING
                     : IREE_JSON_VALUE_TYPE_OBJECT,
                 false},
  };
  iree_string_view_t parts[IREE_ARRAYSIZE(alternatives)];
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_huggingface_read_object(
          value, alternatives, IREE_ARRAYSIZE(alternatives), parts),
      "in pattern");
  if ((parts[LITERAL].data != NULL) == (parts[REGEX].data != NULL)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected exactly one String or Regex pattern");
  }

  out_pattern->is_regex = parts[REGEX].data != NULL;
  out_pattern->escaped = out_pattern->is_regex ? parts[REGEX] : parts[LITERAL];
  if (out_pattern->is_regex && version == IREE_TOKENIZER_HUGGINGFACE_V2) {
    enum { PATTERN, SYNTAX };
    static const iree_tokenizer_huggingface_field_t kFields[] = {
        [PATTERN] = {IREE_SVL("pattern"), IREE_JSON_VALUE_TYPE_STRING, false},
        [SYNTAX] = {IREE_SVL("syntax"), IREE_JSON_VALUE_TYPE_STRING, false},
    };
    iree_string_view_t fields[IREE_ARRAYSIZE(kFields)];
    IREE_RETURN_IF_ERROR(
        iree_tokenizer_huggingface_read_object(parts[REGEX], kFields,
                                               IREE_ARRAYSIZE(kFields), fields),
        "in Regex");
    out_pattern->escaped = fields[PATTERN];
    out_pattern->flags = IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_STRICT;
    if (iree_string_view_equal(fields[SYNTAX], IREE_SV("oniguruma"))) {
      out_pattern->flags |= IREE_TOKENIZER_UTIL_REGEX_COMPILE_FLAG_MULTILINE;
    } else if (!iree_string_view_equal(fields[SYNTAX],
                                       IREE_SV("fancy_regex"))) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "Regex syntax must be oniguruma or fancy_regex");
    }
  }
  if (!out_pattern->escaped.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected a nonempty pattern string");
  }
  return iree_ok_status();
}
