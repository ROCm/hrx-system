// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/segmenter/segmenter_test_util.h"

#include <algorithm>
#include <optional>

#include "iree/base/internal/unicode.h"

namespace iree::tokenizer::testing {

namespace {

// Output slots available to tests that don't explicitly limit capacity.
constexpr size_t kMaxSegments = 256;

// Follow the tokenizer's pull contract. The start of the view advances only
// past consumed bytes. Its end advances with each feed, even if a matcher
// needs several feeds before it accepts its first byte.
void CollectSegments(iree_tokenizer_segmenter_t* segmenter,
                     iree_string_view_t input, size_t chunk_size,
                     bool complete_scalars, size_t capacity,
                     std::optional<bool> expect_pending,
                     std::vector<std::string>& result) {
  SCOPED_TRACE(::testing::Message()
               << "chunk_size=" << chunk_size << ", capacity=" << capacity);
  ASSERT_TRUE(chunk_size > 0 || input.size == 0);
  ScopedSegmenterState state(segmenter);
  iree_tokenizer_segment_t segments[kMaxSegments];
  auto output = iree_tokenizer_make_segment_output(segments, capacity);
  size_t start = 0;
  size_t end = 0;
  size_t previous_end = 0;
  auto collect = [&](size_t count) {
    ASSERT_LE(count, output.capacity);
    for (size_t i = 0; i < count; ++i) {
      const auto segment = segments[i];
      ASSERT_LT(segment.start, segment.end);
      ASSERT_LE(segment.end, end - start);
      ASSERT_GE(start + segment.start, previous_end);
      previous_end = start + segment.end;
      result.emplace_back(input.data + start + segment.start,
                          segment.end - segment.start);
    }
  };
  do {
    end += std::min(chunk_size, input.size - end);
    while (complete_scalars && end < input.size &&
           iree_unicode_utf8_incomplete_tail_length(input.data, end)) {
      ++end;
    }
    size_t consumed = 0;
    size_t count = 0;
    IREE_ASSERT_OK(iree_tokenizer_segmenter_state_process(
        state.get(), iree_string_view_substr(input, start, end - start), output,
        &consumed, &count));
    ASSERT_LE(consumed, end - start);
    ASSERT_NO_FATAL_FAILURE(collect(count));
    start += consumed;
    if (end == input.size) {
      // Check the pending state of the last feed even if its output filled.
      // Capacity tests instead keep pulling until process needs more input.
      if (expect_pending.has_value()) {
        EXPECT_EQ(iree_tokenizer_segmenter_state_has_pending(state.get()),
                  *expect_pending);
        break;
      }
      if (!consumed && !count) {
        break;
      }
    }
  } while (start < input.size);

  // A final batch can borrow more bytes than fit in one output slot. Keep
  // the same input and offset origin until every batch has drained.
  const auto remaining = iree_string_view_substr(input, start, end - start);
  do {
    size_t count = 0;
    IREE_ASSERT_OK(iree_tokenizer_segmenter_state_finalize(
        state.get(), remaining, output, &count));
    ASSERT_NO_FATAL_FAILURE(collect(count));
    if (!iree_tokenizer_segmenter_state_has_pending(state.get())) {
      break;
    }
    ASSERT_GT(count, 0u);
  } while (true);
}

void CheckChunkSizes(iree_tokenizer_segmenter_t* segmenter,
                     iree_string_view_t input, bool complete_scalars,
                     const std::vector<std::string>& expected_segments,
                     bool expect_pending_after_process) {
  EXPECT_EQ(ProcessAndFinalize(segmenter, input, expect_pending_after_process),
            expected_segments);
  for (size_t chunk_size : kStandardChunkSizes) {
    if (chunk_size >= input.size) {
      break;  // Already tested the full view.
    }
    SCOPED_TRACE(::testing::Message() << "chunk_size=" << chunk_size);
    std::vector<std::string> result;
    CollectSegments(segmenter, input, chunk_size, complete_scalars,
                    kMaxSegments, expect_pending_after_process, result);
    EXPECT_EQ(result, expected_segments);
  }
}

}  // namespace

std::vector<std::string> ProcessAndFinalize(
    iree_tokenizer_segmenter_t* segmenter, iree_string_view_t input,
    bool expect_pending_after_process) {
  return ProcessChunkedAndFinalize(segmenter, input, input.size,
                                   expect_pending_after_process);
}

std::vector<std::string> ProcessChunkedAndFinalize(
    iree_tokenizer_segmenter_t* segmenter, iree_string_view_t input,
    size_t chunk_size, bool expect_pending_after_process) {
  std::vector<std::string> result;
  CollectSegments(segmenter, input, chunk_size, /*complete_scalars=*/false,
                  kMaxSegments, expect_pending_after_process, result);
  return result;
}

void TestWithAllChunkSizes(iree_tokenizer_segmenter_t* segmenter,
                           iree_string_view_t input,
                           const std::vector<std::string>& expected_segments,
                           bool expect_pending_after_process) {
  CheckChunkSizes(segmenter, input, /*complete_scalars=*/false,
                  expected_segments, expect_pending_after_process);
}

void TestWithAllChunkSizesUtf8(
    iree_tokenizer_segmenter_t* segmenter, iree_string_view_t input,
    const std::vector<std::string>& expected_segments,
    bool expect_pending_after_process) {
  CheckChunkSizes(segmenter, input, /*complete_scalars=*/true,
                  expected_segments, expect_pending_after_process);
}

void TestLimitedOutputCapacity(
    iree_tokenizer_segmenter_t* segmenter, iree_string_view_t input,
    const std::vector<std::string>& expected_segments) {
  std::vector<std::string> result;
  CollectSegments(segmenter, input, input.size, /*complete_scalars=*/false,
                  /*capacity=*/1, std::nullopt, result);
  EXPECT_EQ(result, expected_segments);
}

void TestZeroCapacityOutput(iree_tokenizer_segmenter_t* segmenter,
                            iree_string_view_t input) {
  ScopedSegmenterState state(segmenter);

  iree_host_size_t consumed = 0;
  iree_host_size_t segment_count = 0;

  // Process with capacity=0 should consume nothing and produce nothing.
  IREE_EXPECT_OK(iree_tokenizer_segmenter_state_process(
      state.get(), input, iree_tokenizer_segment_output_empty(), &consumed,
      &segment_count));

  EXPECT_EQ(consumed, 0u) << "Zero capacity should consume nothing";
  EXPECT_EQ(segment_count, 0u) << "Zero capacity should produce no segments";
}

}  // namespace iree::tokenizer::testing
