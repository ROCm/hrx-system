// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_RESPONSE_H_
#define LOOM_SERVE_SERVICE_TEXT_RESPONSE_H_

#include "iree/base/api.h"
#include "loom/serve/service/text/request.h"

#ifdef __cplusplus
extern "C" {
#endif

// Completed model work and host-observed request intervals. Durations exclude
// transport publication and are copied through every service consumer. Partial
// response publications contain the completed work observed so far; the final
// response is immutable.
typedef struct loom_serve_text_timings_t {
  // Time awaiting service admission before model request processing began.
  iree_duration_t queue_duration;
  // Admission through the first host-observed selected-output group.
  iree_duration_t prompt_duration;
  // First through last distinct host-observed selected-output group.
  iree_duration_t decode_duration;
  // Uncached caller input tokens consumed by completed prefill work.
  iree_host_size_t processed_input_tokens;
  // Selected outputs after the initial group with observable decode time.
  iree_host_size_t timed_output_tokens;
  // Source-reported speculative candidates; valid only when counts are known.
  iree_host_size_t proposed_draft_tokens;
  // Candidate inputs accepted by target verification.
  iree_host_size_t accepted_draft_tokens;
  // True when every contributing source result reported its proposal count.
  bool draft_counts_known;
} loom_serve_text_timings_t;

// Borrowed output metadata copied from a session at each publication. Identity
// and creation time remain fixed across a response; counters include only
// committed tokens, never rejected speculative predictions.
typedef struct loom_serve_text_response_t {
  // Deployment identity borrowed for the encoder call.
  iree_string_view_t model_name;
  // Server-assigned request identity shared by every chunk and tool call.
  uint64_t request_id;
  // Wall-clock Unix seconds at response creation, shared by all chunks.
  int64_t created_unix_seconds;
  // Validated request output options.
  loom_serve_text_request_flags_t flags;
  // Complete client transcript accounting, independent of output format.
  struct {
    // Total input tokens, including any retained prefix.
    iree_host_size_t input_tokens;
    // Input tokens reused from retained state.
    iree_host_size_t cached_tokens;
    // Selected output tokens, including a terminal EOS prediction.
    iree_host_size_t output_tokens;
  } usage;
  // Completed work and request-observed model intervals.
  loom_serve_text_timings_t timings;
} loom_serve_text_response_t;

// Appends the shared identity prefix of one JSON response object.
iree_status_t loom_serve_text_response_begin(
    const loom_serve_text_response_t* response, const char* object,
    iree_string_builder_t* output);

// Appends the shared token accounting object without a field name.
iree_status_t loom_serve_text_response_usage(
    const loom_serve_text_response_t* response, iree_string_builder_t* output);

// Appends the shared request timing object without a field name.
iree_status_t loom_serve_text_response_timings(
    const loom_serve_text_response_t* response, iree_string_builder_t* output);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_RESPONSE_H_
