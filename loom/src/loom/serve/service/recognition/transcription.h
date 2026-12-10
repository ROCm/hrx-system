// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_RECOGNITION_TRANSCRIPTION_H_
#define LOOM_SERVE_SERVICE_RECOGNITION_TRANSCRIPTION_H_

#include "iree/base/api.h"
#include "loom/serve/media/audio_source.h"
#include "loom/serve/service/recognition/input.h"
#include "loom/serve/service/recognition/request.h"

#ifdef __cplusplus
extern "C" {
#endif

// Checked options and audio bytes owned independently of the multipart request.
typedef struct loom_serve_transcription_t {
  // Allocator owning gathered textual form fields.
  iree_allocator_t host_allocator;
  // Contiguous backing for language, prompt, and other textual fields.
  iree_byte_span_t text_storage;
  // Contiguous recording required by the current audio source and codec APIs.
  iree_byte_span_t audio_storage;
  // Source-owned language, context, and decoding policy.
  loom_serve_recognition_request_t request;
  // Recording declaration borrowing |audio_storage|.
  loom_serve_audio_source_t audio;
  // Exact normalized frame count for raw PCM; zero for an encoded upload.
  uint64_t normalized_frame_count;
} loom_serve_transcription_t;

// Stable semantic input-construction parameters copied by frontends.
typedef struct loom_serve_transcription_options_t {
  // Selected deployment name required by the input request.
  iree_string_view_t model;
  // Source sample rate and channel count required by the model.
  loom_serve_recognition_format_t format;
  // Allocator owning the initialized transcription input.
  iree_allocator_t host_allocator;
} loom_serve_transcription_options_t;

// Releases gathered text and audio storage.
void loom_serve_transcription_deinitialize(
    loom_serve_transcription_t* transcription);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_RECOGNITION_TRANSCRIPTION_H_
