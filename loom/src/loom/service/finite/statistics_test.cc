// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/service/finite/statistics.h"

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

TEST(FiniteStatisticsTest, AppendsStableTopLevelSchema) {
  const loom_service_finite_request_statistics_t statistics = {
      .input_tokens = 1,
      .output_rows = 2,
      .output_bytes = 3,
      .batch_count = 2,
      .batch_size_sum = 13,
      .batch_size_min = 6,
      .batch_size_max = 7,
      .queue_ns = 8000000,
      .prepare_ns = 9000000,
      .specialization_ns = 10000000,
      .admission_ns = 11000000,
      .submit_ns = 12000000,
      .completion_wait_ns = 13000000,
      .collect_ns = 14000000,
      .response_encode_ns = 15000000,
      .service_ns = 16000000,
  };
  iree_string_builder_t response;
  iree_string_builder_initialize(iree_allocator_system(), &response);
  IREE_ASSERT_OK(
      iree_string_builder_append_cstring(&response, "{\"object\":\"list\"}"));
  IREE_ASSERT_OK(
      loom_service_finite_response_append_statistics(&statistics, &response));
  EXPECT_TRUE(iree_string_view_equal(
      iree_string_builder_view(&response),
      IREE_SV("{\"object\":\"list\",\"timings\":{\"batch_n\":2,"
              "\"batch_size_sum\":13,\"batch_size_min\":6,"
              "\"batch_size_max\":7,\"input_tokens\":1,"
              "\"output_rows\":2,\"output_bytes\":3,\"queue_ms\":8,"
              "\"prepare_ms\":9,\"specialization_ms\":10,"
              "\"admission_ms\":11,\"submission_ms\":12,"
              "\"completion_wait_ms\":13,\"collection_ms\":14,"
              "\"response_encode_ms\":15,\"service_ms\":16}}")));
  iree_string_builder_deinitialize(&response);
}

}  // namespace
