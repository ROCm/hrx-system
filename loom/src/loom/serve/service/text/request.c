// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/request.h"

#include <stdio.h>

#include "iree/base/internal/unicode.h"
#include "loom/service/json.h"

const char* loom_serve_text_request_history_path(
    loom_serve_text_request_location_t location,
    char buffer[LOOM_SERVE_TEXT_REQUEST_HISTORY_PATH_CAPACITY]) {
  switch (location.stage) {
    case LOOM_SERVE_TEXT_REQUEST_STAGE_TOOL_CALL:
    case LOOM_SERVE_TEXT_REQUEST_STAGE_RENDER_TOOL:
      snprintf(buffer, LOOM_SERVE_TEXT_REQUEST_HISTORY_PATH_CAPACITY,
               "messages[%" PRIhsz "].tool_calls[%" PRIhsz "]",
               location.message_ordinal, location.element_ordinal);
      break;
    case LOOM_SERVE_TEXT_REQUEST_STAGE_CONTENT_PART:
      snprintf(buffer, LOOM_SERVE_TEXT_REQUEST_HISTORY_PATH_CAPACITY,
               "messages[%" PRIhsz "].content[%" PRIhsz "]",
               location.message_ordinal, location.element_ordinal);
      break;
    case LOOM_SERVE_TEXT_REQUEST_STAGE_MESSAGE:
    case LOOM_SERVE_TEXT_REQUEST_STAGE_CHAT_MESSAGE:
      snprintf(buffer, LOOM_SERVE_TEXT_REQUEST_HISTORY_PATH_CAPACITY,
               "messages[%" PRIhsz "]", location.message_ordinal);
      break;
    default:
      return NULL;
  }
  return buffer;
}

bool loom_serve_text_preparation_join(
    loom_serve_text_preparation_t* preparation, loom_service_work_result_t work,
    iree_string_view_t explanation, iree_status_t status) {
  loom_service_preparation_result_t* result = &preparation->result;
  if (result->work == LOOM_SERVICE_WORK_COMPLETED ||
      (result->work == LOOM_SERVICE_WORK_DECLINED &&
       work == LOOM_SERVICE_WORK_FAILED)) {
    preparation->explanation = explanation;
    result->work = work;
    result->status = iree_status_join(status, result->status);
    return work != LOOM_SERVICE_WORK_COMPLETED;
  }
  result->status = iree_status_join(result->status, status);
  return false;
}

void loom_serve_text_preparation_decline(
    loom_serve_text_preparation_t* preparation, iree_status_t status) {
  const iree_string_view_t explanation = iree_status_message(status);
  loom_serve_text_preparation_join(preparation, LOOM_SERVICE_WORK_DECLINED,
                                   explanation, status);
}

iree_status_t loom_serve_text_preparation_finish(
    iree_status_t status, loom_serve_text_request_failure_t failure,
    bool resolves_sessions, loom_serve_text_preparation_t* preparation) {
  preparation->location = failure.location;
  // The JSON depth limit and explicit admission limits have already been
  // resolved by their producers. Exhaustion while rendering or materializing
  // the source input is a failure of this request's work. Authored
  // input.require reports INVALID_ARGUMENT.
  if (iree_status_is_resource_exhausted(status)) {
    loom_serve_text_preparation_join(preparation, LOOM_SERVICE_WORK_FAILED,
                                     iree_string_view_empty(), status);
  } else if (iree_status_is_invalid_argument(status) ||
             iree_status_is_out_of_range(status) ||
             iree_status_is_unimplemented(status) ||
             (resolves_sessions &&
              (iree_status_is_not_found(status) ||
               iree_status_is_failed_precondition(status)))) {
    const iree_string_view_t explanation =
        failure.has_explanation ? iree_status_message(status)
                                : IREE_SV("model input preparation failed");
    loom_serve_text_preparation_join(preparation, LOOM_SERVICE_WORK_DECLINED,
                                     explanation, status);
  } else {
    return status;
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_request_parse_document(
    loom_serve_text_protocol_t protocol, iree_vm_buffer_t* body,
    loom_serve_text_request_document_t* out_document) {
  *out_document = (loom_serve_text_request_document_t){0};
  iree_string_view_t object = iree_string_view_empty();
  if (protocol != LOOM_SERVE_TEXT_PROTOCOL_SEQUENCE) {
    const char* kind =
        protocol == LOOM_SERVE_TEXT_PROTOCOL_CHAT ? "chat" : "completion";
    iree_string_view_t cursor =
        iree_make_string_view((const char*)iree_vm_buffer_const_data(body),
                              iree_vm_buffer_length(body));
    if (!iree_unicode_utf8_validate(cursor)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "%s JSON must be UTF-8", kind);
    }
    IREE_RETURN_IF_ERROR(loom_service_json_read_object(cursor, kind, &object));
  }
  *out_document = (loom_serve_text_request_document_t){body, object};
  return iree_ok_status();
}

static void loom_serve_text_request_release_body(void* user_data,
                                                 iree_byte_span_t storage) {
  iree_byte_sequence_release((iree_byte_sequence_t*)user_data);
}

void loom_serve_text_request_take_body(
    loom_serve_text_protocol_t protocol, iree_byte_sequence_t** inout_body,
    iree_allocator_t host_allocator,
    loom_serve_text_request_document_t* out_document,
    loom_serve_text_preparation_t* out_preparation) {
  *out_document = (loom_serve_text_request_document_t){0};
  *out_preparation = (loom_serve_text_preparation_t){0};
  iree_const_byte_span_t span;
  const bool contiguous =
      iree_byte_sequence_try_get_contiguous_span(*inout_body, &span);
  IREE_ASSERT(contiguous);
  const iree_vm_buffer_release_callback_t release = {
      .function = loom_serve_text_request_release_body,
      .user_data = *inout_body,
  };
  iree_vm_buffer_t* body = NULL;
  iree_status_t status = iree_vm_buffer_wrap(
      IREE_VM_BUFFER_ACCESS_FLAG_READ,
      iree_make_byte_span((void*)span.data, span.data_length), release,
      host_allocator, &body);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_preparation_join(out_preparation, LOOM_SERVICE_WORK_FAILED,
                                     iree_string_view_empty(), status);
    return;
  }
  *inout_body = NULL;
  status = loom_serve_text_request_parse_document(protocol, body, out_document);
  if (!iree_status_is_ok(status)) {
    iree_vm_buffer_release(body);
    loom_serve_text_preparation_decline(out_preparation, status);
  }
}
