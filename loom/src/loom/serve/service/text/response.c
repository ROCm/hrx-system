// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/response.h"

#include "loom/util/json.h"
#include "loom/util/stream.h"

iree_status_t loom_serve_text_response_begin(
    const loom_serve_text_response_t* response, const char* object,
    iree_string_builder_t* output) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      output,
      "{\"id\":\"loom-%" PRIu64 "\",\"object\":\"%s\",\"created\":%" PRId64
      ",\"model\":",
      response->request_id, object, response->created_unix_seconds));
  loom_output_stream_t stream;
  loom_output_stream_for_builder(output, &stream);
  return loom_json_write_escaped_string(&stream, response->model_name);
}

iree_status_t loom_serve_text_response_usage(
    const loom_serve_text_response_t* response, iree_string_builder_t* output) {
  return iree_string_builder_append_format(
      output,
      "{\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"total_tokens\":%zu,"
      "\"prompt_tokens_details\":{\"cached_tokens\":%zu}}",
      response->usage.input_tokens, response->usage.output_tokens,
      response->usage.input_tokens + response->usage.output_tokens,
      response->usage.cached_tokens);
}

static double loom_serve_text_duration_ms(iree_duration_t duration) {
  return (double)duration / 1000000.0;
}

static double loom_serve_text_tokens_per_second(iree_host_size_t count,
                                                iree_duration_t duration) {
  return duration > 0 ? (double)count * 1000000000.0 / (double)duration : 0.0;
}

iree_status_t loom_serve_text_response_timings(
    const loom_serve_text_response_t* response, iree_string_builder_t* output) {
  const loom_serve_text_timings_t* timings = &response->timings;
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      output,
      "{\"cache_n\":%zu,\"prompt_n\":%zu,\"prompt_ms\":%.9g,"
      "\"prompt_per_second\":%.9g,\"predicted_n\":%zu,"
      "\"predicted_ms\":%.9g,\"predicted_per_second\":%.9g,"
      "\"queue_ms\":%.9g",
      response->usage.cached_tokens, timings->processed_input_tokens,
      loom_serve_text_duration_ms(timings->prompt_duration),
      loom_serve_text_tokens_per_second(timings->processed_input_tokens,
                                        timings->prompt_duration),
      response->usage.output_tokens,
      loom_serve_text_duration_ms(timings->decode_duration),
      loom_serve_text_tokens_per_second(timings->timed_output_tokens,
                                        timings->decode_duration),
      loom_serve_text_duration_ms(timings->queue_duration)));
  if (timings->draft_counts_known && timings->proposed_draft_tokens) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output, ",\"draft_n\":%zu,\"draft_n_accepted\":%zu",
        timings->proposed_draft_tokens, timings->accepted_draft_tokens));
  }
  return iree_string_builder_append_cstring(output, "}");
}
