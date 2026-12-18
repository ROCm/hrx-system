// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/format/huggingface/metaspace_json.h"

#include "iree/base/internal/json.h"

iree_status_t iree_tokenizer_huggingface_parse_metaspace(
    iree_string_view_t component,
    iree_tokenizer_huggingface_metaspace_t* out_options) {
  iree_tokenizer_huggingface_metaspace_t options;
  IREE_RETURN_IF_ERROR(iree_json_lookup_codepoint(
      component, IREE_SV("replacement"), &options.replacement));
  IREE_RETURN_IF_ERROR(iree_json_try_lookup_bool(
      component, IREE_SV("split"), /*default_value=*/true, &options.split));

  // Absence selects "always". An explicitly supplied scheme must be one
  // of the enum strings, including when written with JSON escapes.
  char storage[sizeof("always") - 1];
  iree_host_size_t length = 0;
  iree_status_t status = iree_json_lookup_string(
      component, IREE_SV("prepend_scheme"),
      iree_make_mutable_string_view(storage, sizeof(storage)), &length);
  iree_string_view_t scheme = IREE_SV("always");
  if (iree_status_is_not_found(status)) {
    iree_status_free(status);
  } else if (iree_status_is_resource_exhausted(status) &&
             length > sizeof(storage)) {
    iree_status_free(status);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid Metaspace prepend_scheme");
  } else if (!iree_status_is_ok(status)) {
    return status;
  } else {
    scheme = iree_make_string_view(storage, length);
  }
  if (iree_string_view_equal(scheme, IREE_SV("always"))) {
    options.prepend = IREE_TOKENIZER_PREPEND_ALWAYS;
  } else if (iree_string_view_equal(scheme, IREE_SV("first"))) {
    options.prepend = IREE_TOKENIZER_PREPEND_FIRST;
  } else if (iree_string_view_equal(scheme, IREE_SV("never"))) {
    options.prepend = IREE_TOKENIZER_PREPEND_NEVER;
  } else {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid Metaspace prepend_scheme");
  }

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
