// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_SPEECH_REQUEST_H_
#define LOOM_SERVE_SERVICE_SPEECH_REQUEST_H_

#include "iree/base/api.h"
#include "iree/base/string_builder.h"
#include "loom/service/outcome.h"

#ifdef __cplusplus
extern "C" {
#endif

// Zero selects standard 24 kHz mono PCM16 over chunked HTTP.
typedef struct loom_serve_speech_http_profile_t {
  // HTTP permits any source geometry. Native readers also accept S16LE
  // blocks without expanding the samples to the default F32LE format.
  bool native_pcm;
  // Frame PCM16 blocks as server-sent events.
  bool event_stream;
} loom_serve_speech_http_profile_t;

// Owned synthesis input, independent of tokenization and voice conditioning.
typedef struct loom_serve_speech_request_t {
  // Decoded UTF-8 text to synthesize; never borrowed from the connection.
  iree_string_builder_t input;
  // Decoded voice selector, including custom voice objects' id field.
  iree_string_builder_t voice;
  // Optional decoded UTF-8 instructions, interpreted by the source model.
  iree_string_builder_t instructions;
  // Native sampling key; zero when omitted. Interpretation belongs to source.
  uint64_t seed;
  // Requested speech speed in [0.25, 4], with one meaning the natural speed.
  float speed;
  // HTTP waveform geometry and framing, independent of model controls.
  loom_serve_speech_http_profile_t profile;
  // Portable references in request order, framed as for history below.
  iree_string_builder_t references;
  // Ordered, client-owned history. Each artifact is prefixed by its exact
  // unaligned little-endian u64 byte length. Empty for a fresh performance.
  iree_string_builder_t history;
  // The client requested the model's portable completed take.
  bool return_take;
  // Additional names after voice, packed in request order. NULL for a
  // scalar selector or a request conditioned only by portable references.
  struct loom_serve_speech_voice_ids_t* additional;
} loom_serve_speech_request_t;

// Returns the number of named speakers, excluding portable references.
iree_host_size_t loom_serve_speech_voice_count(
    const loom_serve_speech_request_t* request);

// Borrows the ID of a named speaker below loom_serve_speech_voice_count().
iree_string_view_t loom_serve_speech_voice_id(
    const loom_serve_speech_request_t* request, iree_host_size_t ordinal);

// Copies a native request without JSON encoding. Text, voice, and instructions
// must be UTF-8; text and voice are nonempty and voice contains no NUL. Speed
// is finite and in [0.25, 4]. Source preparation owns model-specific limits and
// voice/instruction support. Failure leaves a deinitializable empty value.
iree_status_t loom_serve_speech_request_initialize_text(
    iree_string_view_t input, iree_string_view_t voice,
    iree_string_view_t instructions, uint64_t seed, float speed,
    iree_allocator_t host_allocator, loom_serve_speech_request_t* out_request);

// Native counterpart for an ordered, nonempty list of named voices.
iree_status_t loom_serve_speech_request_initialize_text_voices(
    iree_string_view_t input, iree_string_view_list_t voices,
    iree_string_view_t instructions, uint64_t seed, float speed,
    iree_allocator_t host_allocator, loom_serve_speech_request_t* out_request);

// Decodes one complete UTF-8 JSON/JSONC speech request. Model and nonempty
// input are required. Supply one voice ID, an object containing its ID, an
// ordered nonempty array of those selectors, or a nonempty collection of
// portable references. The response format selects 24 kHz mono ("pcm") or the
// model geometry ("pcm_native"). "sse" delivers incremental PCM and an
// optional take.
// The stream format defaults to "audio". Speed defaults to one.
// Seed accepts an unsigned integer or decimal string. Source preparation owns
// text capacity, voice availability, instruction and speed support. Unknown,
// duplicate, wrongly typed and trailing fields reject before model admission.
// Failure releases partial storage and leaves a deinitializable empty value.
loom_service_preparation_result_t loom_serve_speech_request_initialize(
    iree_string_view_t body, iree_string_view_t model,
    iree_allocator_t host_allocator, loom_serve_speech_request_t* out_request);

// Releases owned decoded strings. An empty value is accepted.
void loom_serve_speech_request_deinitialize(
    loom_serve_speech_request_t* request);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_SPEECH_REQUEST_H_
