// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_TOKENIZER_SEGMENTER_DELIMITER_FUZZ_H_
#define IREE_TOKENIZER_SEGMENTER_DELIMITER_FUZZ_H_

#include <algorithm>
#include <vector>

#include "iree/base/api.h"
#include "iree/tokenizer/segmenter.h"

namespace iree::tokenizer::testing {

// Compare every segment from a single complete span with the same span
// streamed through a reused state. Input chunks can split a UTF-8 scalar.
// Output batches can end between the gap and the delimiter that closed it.
inline void FuzzDelimiter(
    iree_tokenizer_segmenter_t* segmenter, iree_string_view_t input,
    uint8_t schedule, bool preserves_input,
    const std::vector<iree_tokenizer_segment_t>* composed = nullptr) {
  iree_allocator_t allocator = iree_allocator_system();
  void* storage = nullptr;
  IREE_CHECK_OK(iree_allocator_malloc(
      allocator, iree_tokenizer_segmenter_state_size(segmenter), &storage));
  iree_tokenizer_segmenter_state_t* state = nullptr;
  IREE_CHECK_OK(
      iree_tokenizer_segmenter_state_initialize(segmenter, storage, &state));

  // One slot per byte fits every possible nonempty, disjoint segment.
  std::vector<iree_tokenizer_segment_t> expected(input.size);
  iree_host_size_t expected_count = 0;
  IREE_CHECK_OK(iree_tokenizer_segmenter_state_finalize(
      state, input,
      iree_tokenizer_make_segment_output(expected.data(), input.size),
      &expected_count));
  if (expected_count > input.size ||
      iree_tokenizer_segmenter_state_has_pending(state)) {
    iree_abort();
  }
  // Sequence also has an independent oracle that runs each stage in full.
  if (composed) {
    if (composed->size() != expected_count) {
      iree_abort();
    }
    for (size_t i = 0; i < expected_count; ++i) {
      if ((*composed)[i].start != expected[i].start ||
          (*composed)[i].end != expected[i].end) {
        iree_abort();
      }
    }
  }

  iree_tokenizer_segment_t segments[4];
  const auto output =
      iree_tokenizer_make_segment_output(segments, 1 + (schedule & 3));
  iree_host_size_t base = 0;
  iree_host_size_t next = 0;
  iree_host_size_t previous_end = 0;
  iree_host_size_t lent = 0;
  auto check = [&](iree_host_size_t count, iree_host_size_t limit) {
    if (count > output.capacity || count > expected_count - next) {
      iree_abort();
    }
    for (iree_host_size_t i = 0; i < count; ++i) {
      const auto segment = segments[i];
      const auto reference = expected[next++];
      if (segment.start >= segment.end || segment.end > limit ||
          reference.start + lent != base + segment.start ||
          reference.end != base + segment.end ||
          reference.start < previous_end ||
          (preserves_input && reference.start != previous_end)) {
        iree_abort();
      }
      lent = 0;
      previous_end = reference.end;
    }
  };

  // Each view contains the full unconsumed prefix plus new bytes. Leave
  // some inputs entirely or partially for the first finalize call.
  const iree_host_size_t step = 1 + ((schedule >> 2) & 7);
  const iree_host_size_t tail = schedule >> 5;
  const iree_host_size_t split = input.size - std::min(input.size, tail);
  iree_host_size_t available = 0;
  while (available < split) {
    available += std::min(step, split - available);
    iree_host_size_t consumed = 0;
    iree_host_size_t count = 0;
    IREE_CHECK_OK(iree_tokenizer_segmenter_state_process(
        state, iree_make_string_view(input.data + base, available - base),
        output, &consumed, &count));
    if (consumed > available - base) {
      iree_abort();
    }
    // Sequence can emit from a span still borrowed by one of its children.
    check(count, composed ? available - base : consumed);
    base += consumed;
    if (next < expected_count && expected[next].start + lent < base) {
      iree_abort();
    }
    if (!count && !consumed && (schedule & 1)) {
      // Each loan must extend the next segment, leaving a nonempty suffix
      // for the actual boundary even if a speculative match later fails.
      const size_t offered = iree_tokenizer_segmenter_state_prefix(state, 0);
      const size_t prefix = (schedule & 2) ? (offered + 1) / 2 : offered;
      if (prefix) {
        if (next == expected_count || expected[next].start + lent != base ||
            offered >= available - base ||
            offered >= expected[next].end - base ||
            iree_tokenizer_segmenter_state_prefix(state, prefix) != offered) {
          iree_abort();
        }
        lent += prefix;
        base += prefix;
      }
    }
  }

  const auto remaining =
      iree_make_string_view(input.data + base, input.size - base);
  bool pending;
  do {
    iree_host_size_t count = 0;
    IREE_CHECK_OK(iree_tokenizer_segmenter_state_finalize(state, remaining,
                                                          output, &count));
    check(count, remaining.size);
    pending = iree_tokenizer_segmenter_state_has_pending(state);
    if (pending && count != output.capacity) {
      iree_abort();
    }
  } while (pending);
  if (next != expected_count ||
      (preserves_input && previous_end != input.size)) {
    iree_abort();
  }
  iree_tokenizer_segmenter_state_deinitialize(state);
  iree_allocator_free(allocator, storage);
}

}  // namespace iree::tokenizer::testing

#endif  // IREE_TOKENIZER_SEGMENTER_DELIMITER_FUZZ_H_
