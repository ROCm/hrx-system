// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_SPEECH_REQUEST_H_
#define LOOM_SERVE_SERVICE_SPEECH_REQUEST_H_

#include "iree/base/api.h"
#include "iree/base/string_builder.h"

#ifdef __cplusplus
extern "C" {
#endif

// Names share one allocation and remain valid when their request moves.
typedef struct loom_serve_speech_voice_ids_t {
  // Consecutive UTF-8 names in request order.
  iree_string_builder_t bytes;
  // Number of names. A scalar selector and a singleton array both supply one.
  iree_host_size_t count;
  // Starting offsets of all names after the first. NULL for a single name.
  iree_host_size_t* offsets;
  // Allocated entries in offsets.
  iree_host_size_t offset_capacity;
} loom_serve_speech_voice_ids_t;

// Returns one borrowed identifier for an ordinal below count.
iree_string_view_t loom_serve_speech_voice_id(
    const loom_serve_speech_voice_ids_t* voices, iree_host_size_t ordinal);

// Owned synthesis input, independent of tokenization and voice conditioning.
typedef struct loom_serve_speech_request_t {
  // Decoded UTF-8 text to synthesize; never borrowed from the connection.
  iree_string_builder_t input;
  // Ordered named speakers selected for this stream.
  loom_serve_speech_voice_ids_t voices;
  // Optional decoded UTF-8 instructions, interpreted by the source model.
  iree_string_builder_t instructions;
  // Ordered client-owned voice references in the model's portable take format.
  iree_string_builder_t references;
  // Ordered, client-owned history. Each artifact is prefixed by its exact
  // unaligned little-endian u64 byte length. Empty for a fresh performance.
  iree_string_builder_t history;
  // The client requested the model's portable completed take.
  bool return_take;
  // The HTTP consumer emits named audio and completion events.
  bool event_stream;
  // Native sampling key; zero when omitted. Interpretation belongs to source.
  uint64_t seed;
  // Requested speech speed in [0.25, 4], with one meaning the natural speed.
  float speed;
} loom_serve_speech_request_t;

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
// model geometry
// ("pcm_native"). If provided, |out_native_pcm| receives that transport
// selection. "sse" delivers incremental PCM and an optional completed take.
// The stream format defaults to "audio". Speed defaults to one.
// Seed accepts an unsigned integer or decimal string. Source preparation owns
// text capacity, voice availability, instruction and speed support. Unknown,
// duplicate, wrongly typed and trailing fields reject before model admission.
// Failure releases partial storage and leaves a deinitializable empty value.
iree_status_t loom_serve_speech_request_initialize(
    iree_string_view_t body, iree_string_view_t model,
    iree_allocator_t host_allocator, loom_serve_speech_request_t* out_request,
    bool* out_native_pcm);

// Releases owned decoded strings. An empty value is accepted.
void loom_serve_speech_request_deinitialize(
    loom_serve_speech_request_t* request);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_SPEECH_REQUEST_H_
