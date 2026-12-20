// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_SPEECH_VOICE_REGISTRY_H_
#define LOOM_SERVE_SERVICE_SPEECH_VOICE_REGISTRY_H_

#include "iree/base/api.h"
#include "iree/base/bitmap.h"
#include "loom/serve/service/speech/request.h"

#ifdef __cplusplus
extern "C" {
#endif

// A stable capture of one registration, including while its name is reused.
typedef struct loom_serve_speech_voice_t {
  // Immutable name stored immediately after the object.
  iree_string_view_t id;
  // Registry ownership plus outstanding upload and synthesis captures.
  iree_host_size_t references;
  // Models with fixed speaker slots retain this index through final release.
  iree_host_size_t ordinal;
  // Set after the enrollment's final numerical work retires successfully.
  bool ready;
  // Model-owned state published by the upload worker at its completion cut.
  void* prepared;
} loom_serve_speech_voice_t;

// Registrations retained by one accepted request. Moving this value preserves
// every capture, including a single inline entry.
typedef struct loom_serve_speech_voice_captures_t {
  // Registered selections. A provider with built-in IDs has no captures.
  iree_host_size_t count;
  union {
    // Inline registration when count is one.
    loom_serve_speech_voice_t* single;
    // Registrations in request order when count exceeds one.
    loom_serve_speech_voice_t** entries;
  };
} loom_serve_speech_voice_captures_t;

// Returns the model's prepared state for a named selection. Providers with
// built-in IDs receive NULL and interpret the request's identifier themselves.
static inline void* loom_serve_speech_voice_captures_at(
    const loom_serve_speech_voice_captures_t* voices,
    iree_host_size_t ordinal) {
  if (!voices->count) {
    return NULL;
  }
  return (voices->count == 1 ? voices->single : voices->entries[ordinal])
      ->prepared;
}

typedef struct loom_serve_speech_voice_registry_t {
  // Allocator for the sorted index and stable registration objects.
  iree_allocator_t host_allocator;
  // Borrowed model owning each prepared voice.
  void* model;
  // Releases the model state when the last capture retires.
  void (*release)(void* model, void* prepared);
  // Visible names, ordered lexicographically. Captures survive reallocation.
  loom_serve_speech_voice_t** names;
  // Number of preparing and published names.
  iree_host_size_t count;
  // Allocated index entries.
  iree_host_size_t capacity;
  // Leased indices into a device bank of fixed speaker slots, including
  // removed, captured voices.
  iree_bitmap_t ordinals;
} loom_serve_speech_voice_registry_t;

iree_status_t loom_serve_speech_voice_registry_initialize(
    iree_allocator_t allocator, void* model, void (*release)(void*, void*),
    iree_host_size_t slot_count,
    loom_serve_speech_voice_registry_t* out_registry);

// Called on the serialized service owner after all request captures retire.
void loom_serve_speech_voice_registry_deinitialize(
    loom_serve_speech_voice_registry_t* registry);

// Reserves a unique name for upload and returns a retained capture. A full
// device bank returns OK and no capture without allocating. Marking
// it ready publishes it. Releasing a failed upload also withdraws the name.
iree_status_t loom_serve_speech_voice_registry_reserve(
    loom_serve_speech_voice_registry_t* registry, iree_string_view_t id,
    loom_serve_speech_voice_t** out_voice);

// Captures a published incarnation. Model-defined static voices
// are resolved by the source program and return NULL.
iree_status_t loom_serve_speech_voice_registry_capture(
    loom_serve_speech_voice_registry_t* registry, iree_string_view_t id,
    loom_serve_speech_voice_t** out_voice);

void loom_serve_speech_voice_registry_release(
    loom_serve_speech_voice_registry_t* registry,
    loom_serve_speech_voice_t* voice);

// Takes all captures on the serialized owner before accepting a request.
// Failure releases earlier captures and leaves out_captures empty.
iree_status_t loom_serve_speech_voice_registry_capture_all(
    loom_serve_speech_voice_registry_t* registry,
    const loom_serve_speech_request_t* request,
    loom_serve_speech_voice_captures_t* out_captures);

// Releases a queued or retiring request's complete selection.
void loom_serve_speech_voice_registry_release_all(
    loom_serve_speech_voice_registry_t* registry,
    loom_serve_speech_voice_captures_t* captures);

// Makes the name immediately available for a new registration. Every existing
// request keeps its captured model state until its own completion.
iree_status_t loom_serve_speech_voice_registry_remove(
    loom_serve_speech_voice_registry_t* registry, iree_string_view_t id);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // LOOM_SERVE_SERVICE_SPEECH_VOICE_REGISTRY_H_
