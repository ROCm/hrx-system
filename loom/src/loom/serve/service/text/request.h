// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_REQUEST_H_
#define LOOM_SERVE_SERVICE_TEXT_REQUEST_H_

#include "iree/base/api.h"
#include "iree/vm/buffer.h"
#include "loom/service/outcome.h"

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

// The CPU borrower returns only host-owned facts for shared diagnostics.
// The original status is private to the caller and may contain input bytes.
typedef enum loom_serve_text_request_stage_e {
  LOOM_SERVE_TEXT_REQUEST_STAGE_DOCUMENT = 0,
  LOOM_SERVE_TEXT_REQUEST_STAGE_CHAT,
  LOOM_SERVE_TEXT_REQUEST_STAGE_COMPLETION,
  LOOM_SERVE_TEXT_REQUEST_STAGE_INPUT,
  LOOM_SERVE_TEXT_REQUEST_STAGE_SEQUENCE,
  LOOM_SERVE_TEXT_REQUEST_STAGE_MEDIA,
  LOOM_SERVE_TEXT_REQUEST_STAGE_ADMISSION,
} loom_serve_text_request_stage_t;

typedef struct loom_serve_text_preparation_t {
  // Work disposition and owned status for the requesting consumer.
  loom_service_preparation_result_t result;
  // Operation that produced the primary cause, meaningful only on error.
  loom_serve_text_request_stage_t stage;
} loom_serve_text_preparation_t;

// Appends a producer's outcome and consumes its status. Sibling image
// projections can fail independently. An operational failure takes precedence
// over a validation decline. Returns true if the new cause became primary.
bool loom_serve_text_preparation_join(loom_service_preparation_result_t* result,
                                      loom_service_work_result_t work,
                                      iree_status_t status);

// Takes an error after document validation. Request-local failures transfer to
// |out_result|. A shared failure stays with the caller of advance.
iree_status_t loom_serve_text_preparation_finish(
    iree_status_t status, loom_service_preparation_result_t* out_result);

// Source options can retain the original input independently of the protocol's
// view of the root object. Both views use the same backing storage.
typedef struct loom_serve_text_request_document_t {
  // Original read-only VM buffer, including insignificant bytes.
  iree_vm_buffer_t* body;
  // Validated root borrowing |body|. Sequence admission already parsed its
  // fields before queueing and needs only the original buffer.
  iree_string_view_t object;
} loom_serve_text_request_document_t;

// Borrows |body| and locates the root object for chat and completions.
// Sequence requests have already passed validation during admission.
iree_status_t loom_serve_text_request_parse_document(
    loom_serve_text_protocol_t protocol, iree_vm_buffer_t* body,
    loom_serve_text_request_document_t* out_document);

// Moves the contiguous sequence into an owning document. A failure to wrap it
// leaves the sequence with the caller. A declined document releases the body.
// On success the caller releases out_document->body after preparation.
void loom_serve_text_request_take_body(
    loom_serve_text_protocol_t protocol, iree_byte_sequence_t** inout_body,
    iree_allocator_t host_allocator,
    loom_serve_text_request_document_t* out_document,
    loom_service_preparation_result_t* out_result);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_REQUEST_H_
