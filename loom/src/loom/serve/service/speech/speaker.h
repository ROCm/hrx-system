// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_SPEECH_SPEAKER_H_
#define LOOM_SERVE_SERVICE_SPEECH_SPEAKER_H_

#include "iree/codec/audio/source.h"
#include "iree/vm/buffer.h"
#include "loom/serve/service/speech/checkpoint.h"
#include "loom/serve/service/speech/control.h"
#include "loom/service/outcome.h"

#ifdef __cplusplus
extern "C" {
#endif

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
// ABI 3 publishes the canonical speaker after the encoder retires.
// The cold recording limits apply before model-owned resampling. Samples
// reach the source in the original geometry.
// An audio or source input rejection returns OK with an owned diagnostic
// and no speaker or request state.
iree_status_t loom_serve_speech_speaker_prepare(
    const loom_serve_speech_control_t* control, iree_host_size_t ordinal,
    const iree_codec_audio_source_t* audio, uint32_t native_rate,
    uint32_t native_channels, iree_string_view_t transcript,
    iree_allocator_t allocator, loom_serve_speech_speaker_t** out_speaker,
    iree_vm_buffer_t** out_state, iree_vm_buffer_t** out_payload,
    loom_service_input_rejection_t* out_rejection);

// Publishes a read-only view after the encoder retires and feedback is visible.
iree_status_t loom_serve_speech_speaker_publish(
    const loom_serve_speech_control_t* control, iree_vm_buffer_t* upload_state,
    iree_allocator_t allocator, loom_serve_speech_speaker_t* speaker);

// Replaces request state with the source's bound result, once per admission.
iree_status_t loom_serve_speech_speaker_bind(
    const loom_serve_speech_control_t* control,
    const loom_serve_speech_speaker_t* speaker,
    loom_serve_speech_checkpoint_t* checkpoint,
    loom_serve_speech_checkpoint_access_t access, iree_vm_buffer_t** state);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_SPEECH_SPEAKER_H_
