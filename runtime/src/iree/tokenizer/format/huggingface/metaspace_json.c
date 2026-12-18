// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/format/huggingface/metaspace_json.h"

#include "iree/base/internal/json.h"

static iree_status_t iree_tokenizer_huggingface_read_prepend(
    iree_string_view_t component, iree_string_view_t key, bool optional,
    iree_tokenizer_prepend_scheme_t* out_prepend) {
  // Schema 1.0 defaults to "always". An explicitly supplied scheme must be one
  // of the enum strings, including when written with JSON escapes.
  char storage[sizeof("always") - 1];
  iree_host_size_t length = 0;
  iree_status_t status = iree_json_lookup_string(
      component, key, iree_make_mutable_string_view(storage, sizeof(storage)),
      &length);
  iree_string_view_t scheme = IREE_SV("always");
  if (optional && iree_status_is_not_found(status)) {
    iree_status_free(status);
  } else if (iree_status_is_resource_exhausted(status) &&
             length > sizeof(storage)) {
    iree_status_free(status);
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "invalid Metaspace prefix policy (expected always, first, or never)");
  } else if (!iree_status_is_ok(status)) {
    return status;
  } else {
    scheme = iree_make_string_view(storage, length);
  }
  if (iree_string_view_equal(scheme, IREE_SV("always"))) {
    *out_prepend = IREE_TOKENIZER_PREPEND_ALWAYS;
  } else if (iree_string_view_equal(scheme, IREE_SV("first"))) {
    *out_prepend = IREE_TOKENIZER_PREPEND_FIRST;
  } else if (iree_string_view_equal(scheme, IREE_SV("never"))) {
    *out_prepend = IREE_TOKENIZER_PREPEND_NEVER;
  } else {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "invalid Metaspace prefix policy (expected always, first, or never)");
  }

  return iree_ok_status();
}

iree_status_t iree_tokenizer_huggingface_parse_piece_normalizer(
    iree_string_view_t component,
    iree_tokenizer_piece_normalizer_t* out_options) {
  enum { TYPE, REPLACEMENT, PREPEND, WHITESPACE };
  static const iree_tokenizer_huggingface_field_t kFields[] = {
      [TYPE] = {IREE_SVL("type"), IREE_JSON_VALUE_TYPE_STRING, false},
      [REPLACEMENT] = {IREE_SVL("replacement"), IREE_JSON_VALUE_TYPE_STRING,
                       false},
      [PREPEND] = {IREE_SVL("prepend"), IREE_JSON_VALUE_TYPE_STRING, false},
      [WHITESPACE] = {IREE_SVL("whitespace_match"), IREE_JSON_VALUE_TYPE_STRING,
                      false},
  };
  iree_string_view_t fields[IREE_ARRAYSIZE(kFields)];
  IREE_RETURN_IF_ERROR(iree_tokenizer_huggingface_read_object(
                           component, kFields, IREE_ARRAYSIZE(kFields), fields),
                       "in piece_normalizer");
  if (!fields[TYPE].size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "missing piece_normalizer type");
  }
  if (iree_string_view_equal(fields[TYPE], IREE_SV("PrefixSpace"))) {
    if (fields[REPLACEMENT].data || fields[PREPEND].data ||
        fields[WHITESPACE].data) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "PrefixSpace takes no options");
    }
    *out_options = (iree_tokenizer_piece_normalizer_t){
        .replacement = ' ',
        .prepend = IREE_TOKENIZER_PREPEND_ALWAYS,
        .whitespace = IREE_TOKENIZER_WHITESPACE_ONLY_SPACE,
    };
    return iree_ok_status();
  }
  if (!iree_string_view_equal(fields[TYPE], IREE_SV("Metaspace"))) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "unsupported piece_normalizer '%.*s'",
                            (int)fields[TYPE].size, fields[TYPE].data);
  }
  iree_tokenizer_piece_normalizer_t options;
  IREE_RETURN_IF_ERROR(iree_json_lookup_codepoint(
      component, IREE_SV("replacement"), &options.replacement));
  IREE_RETURN_IF_ERROR(iree_tokenizer_huggingface_read_prepend(
      component, IREE_SV("prepend"), /*optional=*/false, &options.prepend));
  if (iree_string_view_equal(fields[WHITESPACE], IREE_SV("only_space"))) {
    options.whitespace = IREE_TOKENIZER_WHITESPACE_ONLY_SPACE;
  } else if (iree_string_view_equal(fields[WHITESPACE],
                                    IREE_SV("any_unicode"))) {
    options.whitespace = IREE_TOKENIZER_WHITESPACE_ANY_UNICODE;
  } else {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "Metaspace whitespace_match must be only_space or any_unicode");
  }
  *out_options = options;
  return iree_ok_status();
}

iree_status_t iree_tokenizer_huggingface_parse_metaspace(
    iree_tokenizer_huggingface_version_t version, iree_string_view_t component,
    iree_tokenizer_huggingface_metaspace_t* out_options) {
  iree_tokenizer_huggingface_metaspace_t options;
  IREE_RETURN_IF_ERROR(iree_json_lookup_codepoint(
      component, IREE_SV("replacement"), &options.replacement));
  IREE_RETURN_IF_ERROR(iree_json_try_lookup_bool(
      component, IREE_SV("split"), /*default_value=*/true, &options.split));

  IREE_RETURN_IF_ERROR(iree_tokenizer_huggingface_read_prepend(
      component, IREE_SV("prepend_scheme"),
      version == IREE_TOKENIZER_HUGGINGFACE_V1, &options.prepend));

  bool add_prefix_space = true;
  IREE_RETURN_IF_ERROR(
      iree_json_try_lookup_bool(component, IREE_SV("add_prefix_space"),
                                /*default_value=*/true, &add_prefix_space));
  if (!add_prefix_space && options.prepend != IREE_TOKENIZER_PREPEND_NEVER) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "Metaspace add_prefix_space=false requires prepend_scheme=never");
  }
  *out_options = options;
  return iree_ok_status();
}
