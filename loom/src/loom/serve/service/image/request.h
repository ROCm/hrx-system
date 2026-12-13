// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_IMAGE_REQUEST_H_
#define LOOM_SERVE_SERVICE_IMAGE_REQUEST_H_

#include "iree/base/api.h"
#include "iree/base/string_builder.h"
#include "loom/serve/media/image.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum loom_serve_image_endpoint_kind_e {
  LOOM_SERVE_IMAGE_ENDPOINT_GENERATIONS = 0,
  LOOM_SERVE_IMAGE_ENDPOINT_EDITS = 1,
} loom_serve_image_endpoint_kind_t;

typedef enum loom_serve_image_media_capability_flag_bits_e {
  LOOM_SERVE_IMAGE_MEDIA_FLAG_NONE = 0u,
  // Accepts optional mask inputs on POST /v1/images/edits (requires max_images
  // > 0).
  LOOM_SERVE_IMAGE_MEDIA_FLAG_ACCEPTS_MASK = 1u << 0,
  // Resolves size="auto" or omitted edit size from the oriented primary input
  // image (requires max_images > 0).
  LOOM_SERVE_IMAGE_MEDIA_FLAG_SUPPORTS_AUTO_SIZE = 1u << 1,
} loom_serve_image_media_capability_flags_t;

// Source-declared image-edit capabilities published from image_prepare_v2.
typedef struct loom_serve_image_media_capabilities_t {
  // Maximum reference images admitted per edit request (0..16).
  uint32_t max_images;
  // Subset of loom_serve_image_media_capability_flag_bits_e.
  uint32_t flags;
  // Transport codec and geometry bounds enforced before pixel allocation.
  loom_serve_media_image_limits_t limits;
  // Maximum cohort decoded device media buffer bytes.
  uint64_t max_media_bytes;
} loom_serve_image_media_capabilities_t;

enum {
  LOOM_SERVE_IMAGE_MEDIA_CAPABILITIES_VERSION = 1,
  LOOM_SERVE_IMAGE_MEDIA_CAPABILITIES_BYTES = 48,
  LOOM_SERVE_IMAGE_MEDIA_METADATA_VERSION = 1,
  LOOM_SERVE_IMAGE_MEDIA_METADATA_BYTES = 16,
  LOOM_SERVE_IMAGE_MAX_INPUT_IMAGES = 16,
};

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
  // Owned canonical JSON request options passed to ABI v2 source prepare.
  iree_string_builder_t options_json;
  // Originating HTTP route role.
  loom_serve_image_endpoint_kind_t endpoint;
  // Unsigned native noise key; zero when omitted.
  uint64_t seed;
  // Requested pixel width; registered default or 0 ("auto" on edit) if omitted.
  uint32_t width;
  // Requested pixel height; registered default or 0 ("auto" on edit) if
  // omitted.
  uint32_t height;
  // Number of reference image planes (0..max_images).
  uint32_t image_count;
  // True when trailing media plane media_inputs[image_count] is a mask
  // (requires image_count > 0).
  bool has_mask;
  // Owned array of (image_count + (has_mask ? 1 : 0)) compressed inputs,
  // released immediately after cohort pixel decoding or request deinit.
  loom_serve_media_image_input_t* media_inputs;
  // Allocator owning |media_inputs|.
  iree_allocator_t host_allocator;
} loom_serve_image_request_t;

typedef struct loom_serve_image_request_options_t {
  // Borrowed deployment name selected by an optional request model field.
  iree_string_view_t model;
  // Default output width when the request omits explicit geometry.
  uint32_t width;
  // Default output height when the request omits explicit geometry.
  uint32_t height;
  // Source-declared image-edit capabilities (max_images == 0 if T2I only).
  loom_serve_image_media_capabilities_t media;
  // Whether the model accepts ABI v2 optional scalar request controls.
  bool supports_v2_options;
  // Allocator for decoded prompt, options, media, and LoRA selection storage.
  iree_allocator_t host_allocator;
} loom_serve_image_request_options_t;

// Releases compressed media inputs immediately after cohort pixel realization
// while leaving non-pixel fields (including image_count/has_mask) intact.
void loom_serve_image_request_release_media(
    loom_serve_image_request_t* request);

// Releases decoded request storage. An empty value is accepted.
void loom_serve_image_request_deinitialize(loom_serve_image_request_t* request);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_IMAGE_REQUEST_H_
