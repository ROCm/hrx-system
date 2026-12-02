// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_IMAGE_REQUEST_H_
#define LOOM_SERVE_SERVICE_IMAGE_REQUEST_H_

#include "iree/base/api.h"
#include "iree/base/string_builder.h"

#ifdef __cplusplus
extern "C" {
#endif

// Decoded single-image input, independent of tokenizers and model arithmetic.
typedef struct loom_serve_image_request_t {
  // Owned decoded UTF-8 prompt, including any embedded NUL bytes.
  iree_string_builder_t prompt;
  // Optional decoded RGB24 reference frame for a video request.
  iree_string_builder_t image;
  // Owned, validated LoRA selections in client order. Each eight-byte-aligned
  // record is a little-endian u64 ID byte length, F32 scale, four zero bytes,
  // and the decoded UTF-8 ID padded with zeros to eight bytes. Empty means no
  // selections. Source policy resolves IDs; repeated selections retain their
  // independent scales.
  // Total storage fits a nonnegative i64 source buffer extent.
  iree_string_builder_t loras;
  // Unsigned native noise key; zero when omitted.
  uint64_t seed;
  // Requested pixel width; the registered default when size is omitted.
  uint32_t width;
  // Requested pixel height; the registered default when size is omitted.
  uint32_t height;
} loom_serve_image_request_t;

// Decodes one bounded JSON/JSONC body with default pixel geometry. Requires
// prompt; optional model must match the supplied name. Size is positive decimal
// WIDTHxHEIGHT with representable RGBA8/PNG storage; the source validates its
// supported geometry during preparation. Only n=1 and
// response_format="b64_json" are supported. Seed accepts an unsigned integer or
// literal decimal string. Optional loras is an array of objects with a nonempty
// UTF-8 id and an optional finite F32 scale (default one). IDs identify
// registered assets, never paths to open. Unknown, duplicate, wrongly typed and
// trailing fields fail. No body storage is borrowed after return. Failure
// releases partial ownership and leaves a deinitializable empty value.
iree_status_t loom_serve_image_request_initialize(
    iree_string_view_t body, iree_string_view_t model, uint32_t width,
    uint32_t height, iree_allocator_t host_allocator,
    loom_serve_image_request_t* out_request);

iree_status_t loom_serve_visual_request_initialize(
    iree_string_view_t body, iree_string_view_t model, uint32_t width,
    uint32_t height, bool reference_image, iree_allocator_t allocator,
    loom_serve_image_request_t* request);

// Releases decoded request storage. An empty value is accepted.
void loom_serve_image_request_deinitialize(loom_serve_image_request_t* request);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_IMAGE_REQUEST_H_
