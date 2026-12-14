// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_REQUEST_H_
#define LOOM_SERVE_SERVICE_TEXT_REQUEST_H_

#include "iree/base/api.h"
#include "iree/vm/buffer.h"

#ifdef __cplusplus
extern "C" {
#endif

// Immutable wire protocol selected at the request admission boundary.
typedef enum loom_serve_text_protocol_e {
  LOOM_SERVE_TEXT_PROTOCOL_CHAT = 0,
  LOOM_SERVE_TEXT_PROTOCOL_COMPLETION = 1,
  LOOM_SERVE_TEXT_PROTOCOL_SEQUENCE = 2,
} loom_serve_text_protocol_t;

enum loom_serve_text_request_flag_bits_e {
  // Publish incremental semantic spans; HTTP encodes them as SSE events.
  LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM = 1u << 0,
  // Append a final usage chunk and include usage:null on preceding chunks.
  LOOM_SERVE_TEXT_REQUEST_FLAG_INCLUDE_USAGE = 1u << 1,
  // The caller selected an output limit that must fit the complete input.
  LOOM_SERVE_TEXT_REQUEST_FLAG_EXPLICIT_MAX_TOKENS = 1u << 2,
  // Continue a raw completion after a selected EOS until its output limit.
  LOOM_SERVE_TEXT_REQUEST_FLAG_IGNORE_EOS = 1u << 3,
  // Validate and count the input. No image payload will reach a projector.
  LOOM_SERVE_TEXT_REQUEST_FLAG_COUNT_INPUT = 1u << 4,
};
typedef uint32_t loom_serve_text_request_flags_t;

// Moves a contiguous JSON body into a read-only VM buffer without copying.
// A source that retains the buffer or returns a subspan retains its backing.
// Failure leaves the sequence with the caller.
iree_status_t loom_serve_text_request_take_body(
    iree_byte_sequence_t** inout_body, iree_allocator_t host_allocator,
    iree_vm_buffer_t** out_buffer);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_REQUEST_H_
