// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_HTTP_JSON_ERROR_H_
#define LOOM_SERVE_HTTP_JSON_ERROR_H_

#include "iree/base/string_builder.h"

#ifdef __cplusplus
extern "C" {
#endif

// Formats one complete JSON error body from application policy. |code| is
// optional; type and message are required. The builder is reset before output.
iree_status_t loom_serve_http_json_error_format(iree_string_view_t type,
                                                iree_string_view_t code,
                                                iree_string_view_t message,
                                                iree_string_builder_t* output);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_HTTP_JSON_ERROR_H_
