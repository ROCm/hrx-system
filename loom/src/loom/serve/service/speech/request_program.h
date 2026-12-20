// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_SPEECH_REQUEST_PROGRAM_H_
#define LOOM_SERVE_SERVICE_SPEECH_REQUEST_PROGRAM_H_

#include "iree/vm/buffer.h"
#include "loom/serve/service/speech/control.h"
#include "loom/serve/service/speech/request.h"
#include "loom/serve/service/speech/speaker.h"
#include "loom/serve/service/speech/voice_registry.h"
#include "loom/service/outcome.h"

#ifdef __cplusplus
extern "C" {
#endif

// Borrows the selection for one synchronous call. On success the caller owns
// both result buffers. The optional checkpoint speaker borrows its captured
// registration through request retirement. A source input rejection returns
// OK with an owned diagnostic and no request state.
iree_status_t loom_serve_speech_request_program_prepare(
    const loom_serve_speech_control_t* control,
    const loom_serve_speech_request_t* request,
    const loom_serve_speech_voice_captures_t* captures,
    iree_allocator_t allocator, iree_vm_buffer_t** out_state,
    iree_vm_buffer_t** out_payload, loom_serve_speech_speaker_t** out_speaker,
    iree_device_size_t* out_variable_length,
    loom_service_input_rejection_t* out_rejection);

// The returned view borrows the retained source buffer through final encode.
iree_status_t loom_serve_speech_request_program_take(
    const loom_serve_speech_control_t* control, iree_vm_buffer_t* state,
    iree_vm_buffer_t** out_storage, iree_const_byte_span_t* out_take);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_SPEECH_REQUEST_PROGRAM_H_
