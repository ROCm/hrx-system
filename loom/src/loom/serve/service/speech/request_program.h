// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_SPEECH_REQUEST_PROGRAM_H_
#define LOOM_SERVE_SERVICE_SPEECH_REQUEST_PROGRAM_H_

#include "iree/vm/buffer.h"
#include "iree/vm/sync.h"
#include "loom/serve/service/speech/request.h"
#include "loom/serve/service/speech/speaker.h"
#include "loom/serve/service/speech/voice_registry.h"

#ifdef __cplusplus
extern "C" {
#endif

// Selects the verified prepare_request signature of the loaded package.
typedef enum loom_serve_speech_request_abi_e {
  LOOM_SERVE_SPEECH_REQUEST_ABI_SINGLE = 0,
  LOOM_SERVE_SPEECH_REQUEST_ABI_TAKES,
  LOOM_SERVE_SPEECH_REQUEST_ABI_ORDERED,
  LOOM_SERVE_SPEECH_REQUEST_ABI_CONTEXT,
} loom_serve_speech_request_abi_t;

typedef struct loom_serve_speech_request_program_t {
  // Storage and results accepted by the bound export.
  loom_serve_speech_request_abi_t abi;
  // Declared upper bound for this request's variable device state.
  iree_device_size_t variable_capacity;
  // Synchronous VM invocation borrowed from the model's control program.
  iree_vm_invocation_t* invocation;
  // Reference identities owned by the VM environment.
  const iree_vm_ref_types_t* types;
  // Warm model state borrowed through the preparation call.
  iree_vm_buffer_t* model_state;
  // Resolved source prepare_request function.
  iree_vm_function_t prepare;
} loom_serve_speech_request_program_t;

// Borrows the selection for one synchronous call. On success the caller owns
// both result buffers. The optional checkpoint speaker borrows its captured
// registration through request retirement.
iree_status_t loom_serve_speech_request_program_prepare(
    const loom_serve_speech_request_program_t* program,
    const loom_serve_speech_request_t* request,
    const loom_serve_speech_voice_captures_t* captures,
    iree_allocator_t allocator, iree_vm_buffer_t** out_state,
    iree_vm_buffer_t** out_payload, loom_serve_speech_speaker_t** out_speaker,
    iree_device_size_t* out_variable_length);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_SPEECH_REQUEST_PROGRAM_H_
