// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/service/finite/statistics.h"

#include <inttypes.h>

static double loom_service_finite_duration_ms(uint64_t duration_ns) {
  return (double)duration_ns / 1000000.0;
}

iree_status_t loom_service_finite_response_append_statistics(
    const loom_service_finite_request_statistics_t* statistics,
    iree_string_builder_t* response) {
  --response->size;
  response->buffer[response->size] = 0;
  return iree_string_builder_append_format(
      response,
      ",\"timings\":{\"batch_n\":%" PRIu64 ",\"batch_size_sum\":%" PRIu64
      ",\"batch_size_min\":%" PRIu64 ",\"batch_size_max\":%" PRIu64
      ",\"input_tokens\":%" PRIu64 ",\"output_rows\":%" PRIu64
      ",\"output_bytes\":%" PRIu64
      ",\"queue_ms\":%.9g,\"prepare_ms\":%.9g,"
      "\"specialization_ms\":%.9g,\"admission_ms\":%.9g,"
      "\"submission_ms\":%.9g,\"completion_wait_ms\":%.9g,"
      "\"collection_ms\":%.9g,\"response_encode_ms\":%.9g,"
      "\"service_ms\":%.9g}}",
      statistics->batch_count, statistics->batch_size_sum,
      statistics->batch_size_min, statistics->batch_size_max,
      statistics->input_tokens, statistics->output_rows,
      statistics->output_bytes,
      loom_service_finite_duration_ms(statistics->queue_ns),
      loom_service_finite_duration_ms(statistics->prepare_ns),
      loom_service_finite_duration_ms(statistics->specialization_ns),
      loom_service_finite_duration_ms(statistics->admission_ns),
      loom_service_finite_duration_ms(statistics->submit_ns),
      loom_service_finite_duration_ms(statistics->completion_wait_ns),
      loom_service_finite_duration_ms(statistics->collect_ns),
      loom_service_finite_duration_ms(statistics->response_encode_ns),
      loom_service_finite_duration_ms(statistics->service_ns));
}
