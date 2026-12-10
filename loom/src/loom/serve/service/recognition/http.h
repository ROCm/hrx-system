// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_RECOGNITION_HTTP_H_
#define LOOM_SERVE_SERVICE_RECOGNITION_HTTP_H_

#include "loom/serve/service/recognition/document.h"
#include "loom/serve/service/recognition/service.h"
#include "loom/serve/transport/http/multipart.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum loom_serve_transcription_response_format_e {
  LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_JSON = 0,
  LOOM_SERVE_TRANSCRIPTION_RESPONSE_FORMAT_TEXT,
} loom_serve_transcription_response_format_t;

// Validates the finite HTTP transcription profile: required model/file,
// optional language/prompt/temperature, and json/text response_format.
// stream=false is accepted; streaming and alignment-specific response formats
// reject. Unknown and duplicate fields reject before decoding or source work.
// Text fields are gathered into request-owned storage. The audio part is
// materialized once at the current contiguous audio API boundary. audio/pcm
// file parts require a positive rate, channels matching format, and whole
// S16LE or explicitly declared F32LE frames. Their normalized duration is
// checked without rounding packet boundaries. Other media types defer format
// selection to encoded bytes.
iree_status_t loom_serve_transcription_parse(
    loom_serve_http_part_list_t parts,
    const loom_serve_transcription_options_t* options,
    loom_serve_transcription_t* out_transcription,
    loom_serve_transcription_response_format_t* out_response_format);

// Appends one successful response body. Segments are ordered by input start
// and identity, with a newline between nonempty segment texts. No timestamps,
// speaker names, or language guesses are fabricated from coverage intervals.
// The completed document remains borrowed during encoding.
iree_status_t loom_serve_transcription_format(
    const loom_serve_recognition_document_t* document,
    loom_serve_transcription_response_format_t response_format,
    iree_string_builder_t* output);

// Adds finite-transcription HTTP routing and delivery to the native recognition
// interface without allocating adapter state. The service and every borrowed
// capability remain owned by the registration.
loom_serve_service_t loom_serve_recognition_http_interface(
    loom_serve_recognition_service_t* service);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_RECOGNITION_HTTP_H_
