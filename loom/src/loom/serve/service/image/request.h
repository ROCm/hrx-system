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

typedef struct loom_serve_image_request_options_t {
  // Borrowed deployment name selected by an optional request model field.
  iree_string_view_t model;
  // Default output width when the request omits explicit geometry.
  uint32_t width;
  // Default output height when the request omits explicit geometry.
  uint32_t height;
  // Allocator for decoded prompt and LoRA selection storage.
  iree_allocator_t host_allocator;
} loom_serve_image_request_options_t;

// Releases decoded request storage. An empty value is accepted.
void loom_serve_image_request_deinitialize(loom_serve_image_request_t* request);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_IMAGE_REQUEST_H_
