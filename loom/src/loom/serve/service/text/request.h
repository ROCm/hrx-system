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
  LOOM_SERVE_TEXT_REQUEST_STAGE_CHAT_BEGIN,
  LOOM_SERVE_TEXT_REQUEST_STAGE_MESSAGE,
  LOOM_SERVE_TEXT_REQUEST_STAGE_CONTENT_PART,
  LOOM_SERVE_TEXT_REQUEST_STAGE_TOOL_CALL,
  LOOM_SERVE_TEXT_REQUEST_STAGE_RENDER_TOOL,
  LOOM_SERVE_TEXT_REQUEST_STAGE_CHAT_MESSAGE,
  LOOM_SERVE_TEXT_REQUEST_STAGE_CHAT_END,
  LOOM_SERVE_TEXT_REQUEST_STAGE_REQUEST_OPTIONS,
  LOOM_SERVE_TEXT_REQUEST_STAGE_COMPLETION,
  LOOM_SERVE_TEXT_REQUEST_STAGE_INPUT,
  LOOM_SERVE_TEXT_REQUEST_STAGE_SEQUENCE,
  LOOM_SERVE_TEXT_REQUEST_STAGE_MEDIA,
  LOOM_SERVE_TEXT_REQUEST_STAGE_ADMISSION,
} loom_serve_text_request_stage_t;

// Only the failing visitor contributes an ordinal. Zero is a valid index,
// so the stage determines which coordinates are present.
typedef struct loom_serve_text_request_location_t {
  // Host operation that produced the primary cause.
  loom_serve_text_request_stage_t stage;
  // Zero-based history entry for message, part and tool failures.
  iree_host_size_t message_ordinal;
  // Zero-based part or call within that message, when applicable.
  iree_host_size_t element_ordinal;
} loom_serve_text_request_location_t;

// Request feedback accompanying the original status on preparation failure.
typedef struct loom_serve_text_request_failure_t {
  // Operation and indices safe to report in shared history.
  loom_serve_text_request_location_t location;
  // Whether the primary message explains this caller's input.
  bool has_explanation;
} loom_serve_text_request_failure_t;

// The longest path is messages[i].tool_calls[j] with two 20-digit indices
// and a trailing NUL.
#define LOOM_SERVE_TEXT_REQUEST_HISTORY_PATH_CAPACITY 64

// Returns the path in |buffer|, or NULL for a request-wide operation. The
// path is safe for both the client diagnostic and shared service telemetry.
const char* loom_serve_text_request_history_path(
    loom_serve_text_request_location_t location,
    char buffer[LOOM_SERVE_TEXT_REQUEST_HISTORY_PATH_CAPACITY]);

typedef struct loom_serve_text_preparation_t {
  // Work disposition and owned status for the requesting consumer.
  loom_service_preparation_result_t result;
  // Explanation for this caller, static or borrowed from the primary cause.
  // Empty when only the code can leave the owner of the operation.
  iree_string_view_t explanation;
  // Location of the primary cause, meaningful only on error.
  loom_serve_text_request_location_t location;
} loom_serve_text_preparation_t;

// Appends a producer's outcome and consumes its status. Sibling image
// projections can fail independently. An operational failure takes precedence
// over a validation decline. Returns true if the new cause became primary.
bool loom_serve_text_preparation_join(
    loom_serve_text_preparation_t* preparation, loom_service_work_result_t work,
    iree_string_view_t explanation, iree_status_t status);

// Consumes a refusal authored for this request's input. Capture its message
// before a join can attach an independent cause to a code-only status.
void loom_serve_text_preparation_decline(
    loom_serve_text_preparation_t* preparation, iree_status_t status);

// Takes an error after document validation. Only generation resolves session
// references. Request-local failures transfer to |preparation|. A shared
// failure stays with the caller of advance.
iree_status_t loom_serve_text_preparation_finish(
    iree_status_t status, loom_serve_text_request_failure_t failure,
    bool resolves_sessions, loom_serve_text_preparation_t* preparation);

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
    loom_serve_text_preparation_t* out_preparation);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_REQUEST_H_
