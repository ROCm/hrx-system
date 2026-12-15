// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_IMAGE_HTTP_H_
#define LOOM_SERVE_SERVICE_IMAGE_HTTP_H_

#include "loom/serve/service/image/service.h"
#include "loom/service/outcome.h"

#ifdef __cplusplus
extern "C" {
#endif

// Decodes one bounded HTTP JSON/JSONC body into independently owned semantic
// input. prompt is required; optional model must match options->model. size is
// positive decimal WIDTHxHEIGHT with representable RGBA8/PNG storage; the
// source validates its supported geometry during preparation. Only n=1 and
// response_format="b64_json" are supported. seed accepts an unsigned integer
// or literal decimal string. Optional loras is an array of objects with a
// nonempty UTF-8 id and optional finite F32 scale (default one). IDs identify
// registered assets, never paths to open. Unknown, duplicate, wrongly typed,
// and trailing fields fail. No body storage is borrowed after return. Failure
// releases partial ownership and leaves a deinitializable empty value.
loom_service_preparation_result_t loom_serve_image_http_parse(
    iree_string_view_t body, const loom_serve_image_request_options_t* options,
    loom_serve_image_request_t* out_request);

// Composes route parsing and HTTP delivery over the transport-neutral image
// runtime/native interface.
loom_serve_service_t loom_serve_image_http_interface(
    loom_serve_image_service_t* service);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_IMAGE_HTTP_H_
