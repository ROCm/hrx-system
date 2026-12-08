// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_SPEECH_SPEAKER_H_
#define LOOM_SERVE_SERVICE_SPEECH_SPEAKER_H_

#include "iree/vm/buffer.h"
#include "iree/vm/sync.h"
#include "loom/serve/media/audio_source.h"
#include "loom/serve/service/speech/checkpoint.h"

#ifdef __cplusplus
extern "C" {
#endif

// VM entry points for encoding a recording and conditioning an admitted row.
typedef struct loom_serve_speech_speaker_program_t {
  // Serialized invocation owned by the active model.
  iree_vm_invocation_t* invocation;
  // Canonical reference identities for this VM environment.
  const iree_vm_ref_types_t* types;
  // Model's opaque warm VM state.
  iree_vm_buffer_t* model_state;
  // Decodes one upload into the source's initial request state.
  iree_vm_function_t prepare;
  // Produces the compact registered speaker after final numerical retirement.
  iree_vm_function_t publish;
  // Seeds a synthesis request for cold reconstruction, population, or restore.
  iree_vm_function_t bind;
} loom_serve_speech_speaker_program_t;

typedef struct loom_serve_speech_speaker_t {
  // Canonical encoding retained by the registration and captured requests.
  iree_vm_buffer_t* state;
  // Exact optional numerical checkpoint size returned by the source.
  iree_device_size_t bytes;
  // Weak cache entry cleared before the range can be reclaimed.
  loom_serve_speech_checkpoint_t* checkpoint;
} loom_serve_speech_speaker_t;

// Decodes the recording once. Success transfers the new speaker and both VM
// references. ABI 2 supplies its leased ordinal and initial speaker state.
// ABI 3 publishes the canonical speaker after its last encoder work retires.
iree_status_t loom_serve_speech_speaker_prepare(
    const loom_serve_speech_speaker_program_t* program, uint32_t version,
    iree_host_size_t ordinal, const loom_serve_audio_source_t* audio,
    iree_host_size_t audio_capacity, uint32_t native_rate,
    iree_string_view_t transcript, iree_allocator_t allocator,
    loom_serve_speech_speaker_t** out_speaker, iree_vm_buffer_t** out_state,
    iree_vm_buffer_t** out_payload);

// Publishes a read-only view after the encoder retires and feedback is visible.
iree_status_t loom_serve_speech_speaker_publish(
    const loom_serve_speech_speaker_program_t* program,
    iree_vm_buffer_t* upload_state, iree_allocator_t allocator,
    loom_serve_speech_speaker_t* speaker);

// Replaces request state with the source's bound result, once per admission.
iree_status_t loom_serve_speech_speaker_bind(
    const loom_serve_speech_speaker_program_t* program,
    const loom_serve_speech_speaker_t* speaker,
    loom_serve_speech_checkpoint_t* checkpoint,
    loom_serve_speech_checkpoint_access_t access, iree_vm_buffer_t** state);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_SPEECH_SPEAKER_H_
