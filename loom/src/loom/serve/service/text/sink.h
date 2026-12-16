// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_SINK_H_
#define LOOM_SERVE_SERVICE_TEXT_SINK_H_

#include "loom/serve/service/text/chat.h"
#include "loom/service/outcome.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_serve_text_sink_t loom_serve_text_sink_t;

// Operations for one request's bounded output delivery.
// CPU encoding may overlap owner interest queries and therefore never reads
// interest or delivery-slot fields. No operation waits or submits model work.
typedef struct loom_serve_text_sink_vtable_t {
  // Owner-only interest query; false cannot become true again.
  bool (*is_open)(const loom_serve_text_sink_t* sink);
  // Owner-only observation between CPU loans: staged output is waiting behind
  // an occupied delivery slot. An empty stage still permits another epoch.
  bool (*is_blocked)(const loom_serve_text_sink_t* sink);
  // Starts admitted output on the owner; metadata is borrowed for this call.
  iree_status_t (*begin)(loom_serve_text_sink_t* sink,
                         const loom_serve_text_response_t* response);
  // Encodes one source-classified span on the finite CPU output loan. Scratch
  // is shared by that loan; no source view or scratch borrow escapes this call.
  iree_status_t (*append)(loom_serve_text_sink_t* sink,
                          const loom_serve_text_response_t* response,
                          const loom_serve_text_chat_output_t* output,
                          iree_string_builder_t* scratch);
  // Encodes the complete successful source transaction on the same CPU loan.
  // May move content, reasoning, and calls, leaving their owners initialized
  // and empty. Canonical retained history is independent of these outputs.
  // finish_reason is a process-lifetime classification, safe to retain.
  iree_status_t (*complete)(loom_serve_text_sink_t* sink,
                            const loom_serve_text_response_t* response,
                            iree_string_builder_t* content,
                            iree_string_builder_t* reasoning,
                            loom_serve_text_tool_calls_t* calls,
                            iree_string_view_t finish_reason,
                            iree_string_builder_t* scratch);
  // Starts a known-token sequence on the owner. These two sequence operations
  // replace begin/append/complete for an encoding deployment; chat-only
  // consumers leave them null and cannot admit that deployment's requests.
  iree_status_t (*begin_sequence)(loom_serve_text_sink_t* sink,
                                  iree_string_view_t handle,
                                  iree_host_size_t position);
  // Encodes exact consumed IDs and opaque output on the finite CPU loan. No
  // view escapes the call. final closes this request, not the retained
  // sequence.
  iree_status_t (*append_sequence)(loom_serve_text_sink_t* sink,
                                   iree_string_view_t handle,
                                   iree_host_size_t position,
                                   iree_host_size_t count,
                                   const int32_t* tokens,
                                   iree_const_byte_span_t bytes, bool final);
  // Borrows only the code and explanation for this caller on the CPU loan.
  // Success replaces the partial stage with a terminal result. The original
  // status transfers at retirement. Failure leaves no publishable stage.
  iree_status_t (*stage_error)(loom_serve_text_sink_t* sink,
                               iree_status_code_t code,
                               iree_string_view_t explanation);
  // Owner-only publication after CPU retirement. The result is valid on OK.
  iree_status_t (*publish)(loom_serve_text_sink_t* sink,
                           loom_service_publication_t* out_result);
  // Submits a queued refusal or failure after preparation retires. Only the
  // code and authorized explanation reach the consumer before settlement.
  iree_status_t (*reply_error)(loom_serve_text_sink_t* sink,
                               iree_status_code_t code,
                               iree_string_view_t explanation,
                               bool* out_delivered);
  // Submits a final notice on model loss. Like reply_error, reports
  // acceptance on OK and leaves the sink alive through end.
  iree_status_t (*unavailable)(loom_serve_text_sink_t* sink,
                               iree_status_code_t code, bool* out_delivered);
  // Consumes the sink and both local statuses after settlement. A native
  // handle with no local work failure can retain the borrowed model cause
  // before joining any delivery failure. A published stage can carry either
  // a successful result or a terminal error.
  void (*end)(loom_serve_text_sink_t* sink, bool published,
              iree_status_t work_status, iree_status_t delivery_status,
              const iree_status_t model_failure);
} loom_serve_text_sink_vtable_t;

// First member of each output implementation. The service transfers one
// owning pointer from submission to queue to row. Only end consumes it.
// The caller may retain an independent native handle to the same allocation.
struct loom_serve_text_sink_t {
  // Immutable operations shared by all sinks of this implementation.
  const loom_serve_text_sink_vtable_t* vtable;
  // Deployment borrowed through the final service call.
  IREE_TRACE(iree_string_view_t model_name;)
  // Registration-local identity assigned at admission.
  IREE_TRACE(uint64_t request_serial;)
};

// Only immutable identity is shared across owner and CPU zones. A terminal
// method may free the sink, so capture it before dispatch.
IREE_TRACE(static inline void loom_serve_text_sink_trace(
    const loom_serve_text_sink_t* sink, iree_zone_id_t zone) {
  if (sink->model_name.size) {
    IREE_TRACE_ZONE_APPEND_TEXT(zone, sink->model_name.data,
                                sink->model_name.size);
  }
  IREE_TRACE_ZONE_APPEND_VALUE_I64(zone, sink->request_serial);
})

static inline bool loom_serve_text_sink_is_open(
    const loom_serve_text_sink_t* sink) {
  return sink->vtable->is_open(sink);
}

static inline bool loom_serve_text_sink_is_blocked(
    const loom_serve_text_sink_t* sink) {
  return sink->vtable->is_blocked(sink);
}

static inline iree_status_t loom_serve_text_sink_begin(
    loom_serve_text_sink_t* sink, const loom_serve_text_response_t* response) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE(loom_serve_text_sink_trace(sink, z0));
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, response->flags);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, response->usage.input_tokens);
  iree_status_t status = sink->vtable->begin(sink, response);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, iree_status_code(status));
  IREE_RETURN_AND_END_ZONE(z0, status);
}

static inline iree_status_t loom_serve_text_sink_append(
    loom_serve_text_sink_t* sink, const loom_serve_text_response_t* response,
    const loom_serve_text_chat_output_t* output,
    iree_string_builder_t* scratch) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE(loom_serve_text_sink_trace(sink, z0));
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, output->kind);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, output->text.size);
  iree_status_t status = sink->vtable->append(sink, response, output, scratch);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, iree_status_code(status));
  IREE_RETURN_AND_END_ZONE(z0, status);
}

static inline iree_status_t loom_serve_text_sink_complete(
    loom_serve_text_sink_t* sink, const loom_serve_text_response_t* response,
    iree_string_builder_t* content, iree_string_builder_t* reasoning,
    loom_serve_text_tool_calls_t* calls, iree_string_view_t finish_reason,
    iree_string_builder_t* scratch) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE(loom_serve_text_sink_trace(sink, z0));
  IREE_TRACE_ZONE_APPEND_TEXT(z0, finish_reason.data, finish_reason.size);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, response->usage.output_tokens);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, calls->count);
  iree_status_t status = sink->vtable->complete(
      sink, response, content, reasoning, calls, finish_reason, scratch);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, iree_status_code(status));
  IREE_RETURN_AND_END_ZONE(z0, status);
}

static inline iree_status_t loom_serve_text_sink_begin_sequence(
    loom_serve_text_sink_t* sink, iree_string_view_t handle,
    iree_host_size_t position) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE(loom_serve_text_sink_trace(sink, z0));
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, position);
  iree_status_t status = sink->vtable->begin_sequence(sink, handle, position);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, iree_status_code(status));
  IREE_RETURN_AND_END_ZONE(z0, status);
}

static inline iree_status_t loom_serve_text_sink_append_sequence(
    loom_serve_text_sink_t* sink, iree_string_view_t handle,
    iree_host_size_t position, iree_host_size_t count, const int32_t* tokens,
    iree_const_byte_span_t bytes, bool final) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE(loom_serve_text_sink_trace(sink, z0));
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, position);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, count);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, bytes.data_length);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, final);
  iree_status_t status = sink->vtable->append_sequence(
      sink, handle, position, count, tokens, bytes, final);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, iree_status_code(status));
  IREE_RETURN_AND_END_ZONE(z0, status);
}

static inline iree_status_t loom_serve_text_sink_stage_error(
    loom_serve_text_sink_t* sink, iree_status_code_t code,
    iree_string_view_t explanation) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE(loom_serve_text_sink_trace(sink, z0));
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, code);
  iree_status_t status = sink->vtable->stage_error(sink, code, explanation);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, iree_status_code(status));
  IREE_RETURN_AND_END_ZONE(z0, status);
}

static inline iree_status_t loom_serve_text_sink_publish(
    loom_serve_text_sink_t* sink, loom_service_publication_t* out_result) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE(loom_serve_text_sink_trace(sink, z0));
  iree_status_t status = sink->vtable->publish(sink, out_result);
  IREE_TRACE_ZONE_APPEND_TEXT(
      z0, iree_status_is_ok(status)
              ? loom_service_publication_name(*out_result)
              : iree_status_code_string(iree_status_code(status)));
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, iree_status_code(status));
  IREE_RETURN_AND_END_ZONE(z0, status);
}

static inline iree_status_t loom_serve_text_sink_reply_error(
    loom_serve_text_sink_t* sink, iree_status_code_t code,
    iree_string_view_t explanation, bool* out_delivered) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE(loom_serve_text_sink_trace(sink, z0));
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, code);
  iree_status_t status =
      sink->vtable->reply_error(sink, code, explanation, out_delivered);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, iree_status_code(status));
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0,
                                   iree_status_is_ok(status) && *out_delivered);
  IREE_RETURN_AND_END_ZONE(z0, status);
}

static inline void loom_serve_text_sink_end(loom_serve_text_sink_t* sink,
                                            bool published,
                                            iree_status_t work_status,
                                            iree_status_t delivery_status,
                                            const iree_status_t model_failure) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE(loom_serve_text_sink_trace(sink, z0));
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, published);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, iree_status_code(work_status));
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, iree_status_code(delivery_status));
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, iree_status_code(model_failure));
  sink->vtable->end(sink, published, work_status, delivery_status,
                    model_failure);
  IREE_TRACE_ZONE_END(z0);
}

static inline iree_status_t loom_serve_text_sink_unavailable(
    loom_serve_text_sink_t* sink, iree_status_code_t code,
    bool* out_delivered) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE(loom_serve_text_sink_trace(sink, z0));
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, code);
  iree_status_t status = sink->vtable->unavailable(sink, code, out_delivered);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, iree_status_code(status));
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0,
                                   iree_status_is_ok(status) && *out_delivered);
  IREE_RETURN_AND_END_ZONE(z0, status);
}

// Ownership transferred from either transport into the pending queue.
typedef struct loom_serve_text_submission_t {
  // Owned independently of the input through the final output publication.
  loom_serve_text_sink_t* sink;
  // Owned immutable contiguous JSON, consumed during preparation.
  iree_byte_sequence_t* body;
  // Optional session name borrowing the consumer's header or selector storage.
  iree_string_view_t name;
} loom_serve_text_submission_t;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_SINK_H_
