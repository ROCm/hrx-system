// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Byte-for-byte streaming oracle for original and independently sampled IDs.

#ifndef IREE_TOKENIZER_TESTING_STREAMING_FUZZ_H_
#define IREE_TOKENIZER_TESTING_STREAMING_FUZZ_H_

#include <inttypes.h>
#include <stdio.h>

#include <algorithm>
#include <vector>

#include "iree/base/api.h"
#include "iree/tokenizer/tokenizer.h"

namespace iree::tokenizer::testing {

struct Schedule {
  // Maximum bytes (encode) or IDs (decode) offered before extending a tail.
  size_t chunk;
  // Initial output capacity in IDs (encode) or bytes (decode).
  size_t credit;
  // Offer zero output initially and at EOF. Interleave empty decode feeds.
  bool starve;
};

inline void CheckEqual(const char* field, size_t index, uint64_t expected,
                       uint64_t actual) {
  if (expected != actual) {
    fprintf(stderr, "%s[%zu]: one-shot %" PRIu64 ", streaming %" PRIu64 "\n",
            field, index, expected, actual);
    iree_abort();
  }
}

inline void CheckCount(size_t count, size_t capacity) {
  if (count > capacity) {
    fprintf(stderr, "count %zu exceeds capacity %zu\n", count, capacity);
    iree_abort();
  }
}

// An imported vocabulary can expand text or emit a very long marker. Bound
// retries on a failed allocation or a decoder that never makes progress.
inline bool NeedsSpace(iree_status_t status, size_t capacity) {
  if (iree_status_is_resource_exhausted(status) && capacity < (1u << 20)) {
    iree_status_free(status);
    return true;
  }
  IREE_CHECK_OK(status);
  return false;
}

inline void CheckDecode(const iree_tokenizer_t* tokenizer,
                        iree_tokenizer_token_id_list_t tokens,
                        iree_tokenizer_decode_flags_t flags,
                        const Schedule& schedule) {
  std::vector<char> expected;
  size_t length = 0;
  iree_status_t rejection = iree_ok_status();
  for (size_t capacity = tokens.count * 4 + 16;; capacity *= 2) {
    expected.resize(capacity);
    iree_status_t status = iree_tokenizer_decode(
        tokenizer, tokens, flags, {expected.data(), capacity},
        iree_allocator_system(), &length);
    // A grouped string can exceed CTC's token size (INVALID_ARGUMENT) or
    // ByteLevel's lookahead (OUT_OF_RANGE). One-shot decode then publishes
    // no result. Require the stream to report the same error.
    if (iree_status_is_invalid_argument(status) ||
        iree_status_is_out_of_range(status)) {
      rejection = status;
      break;
    }
    if (!NeedsSpace(status, capacity)) {
      break;
    }
  }
  CheckCount(length, expected.size());

  size_t state_size = 0;
  IREE_CHECK_OK(
      iree_tokenizer_decode_state_calculate_size(tokenizer, &state_size));
  std::vector<uint8_t> storage(state_size);
  iree_tokenizer_decode_state_t* state = nullptr;
  IREE_CHECK_OK(iree_tokenizer_decode_state_initialize(
      tokenizer, flags, iree_make_byte_span(storage.data(), storage.size()),
      &state));

  // A feed can emit text before consuming an ID, or vice versa. Finalize
  // can return a valid prefix even on exhaustion. Retry with more contiguous
  // space only when neither cursor advanced.
  std::vector<char> output(std::max(schedule.credit, expected.size()));
  size_t position = 0;
  size_t credit = schedule.starve ? 0 : schedule.credit;
  bool empty_feed = false;
  for (;;) {
    size_t consumed = 0, written = 0;
    bool finalizing = !tokens.count;
    iree_status_t status;
    if (!finalizing) {
      auto chunk = empty_feed ? iree_tokenizer_token_id_list_empty()
                              : iree_tokenizer_make_token_id_list(
                                    tokens.values,
                                    std::min(tokens.count, schedule.chunk));
      status = iree_tokenizer_decode_state_feed(
          state, chunk, {output.data(), credit}, &consumed, &written);
      CheckCount(consumed, chunk.count);
      tokens.values += consumed;
      tokens.count -= consumed;
    } else {
      status = iree_tokenizer_decode_state_finalize(
          state, {output.data(), credit}, &written);
    }
    CheckCount(written, credit);
    if (!iree_status_is_ok(rejection) &&
        iree_status_code(status) == iree_status_code(rejection)) {
      iree_status_free(status);
      break;
    }
    if (!finalizing) {
      IREE_CHECK_OK(status);
    }
    bool done = finalizing && !NeedsSpace(status, credit);
    if (iree_status_is_ok(rejection)) {
      if (written > length - position) {
        CheckEqual("byte length", 0, length, position + written);
      }
      for (size_t i = 0; i < written; ++i, ++position) {
        CheckEqual("byte", position, (uint8_t)expected[position],
                   (uint8_t)output[i]);
      }
    }
    if (done) {
      IREE_CHECK_OK(rejection);
      CheckEqual("byte length", 0, length, position);
      break;
    }
    if (empty_feed) {
      empty_feed = false;
    } else if (!written && !consumed) {
      if (credit == output.size()) {
        fprintf(stderr, "decode made no progress with %zu bytes of credit\n",
                credit);
        iree_abort();
      }
      credit = credit ? std::min(output.size(), 2 * credit) : schedule.credit;
    } else {
      // Drain once before re-offering unconsumed IDs. An empty feed can
      // legitimately make no progress, even with ample output space.
      empty_feed = schedule.starve && tokens.count;
      credit =
          consumed && !tokens.count && schedule.starve ? 0 : schedule.credit;
    }
  }
  iree_status_free(rejection);
  iree_tokenizer_decode_state_deinitialize(state);
}

}  // namespace iree::tokenizer::testing

#endif  // IREE_TOKENIZER_TESTING_STREAMING_FUZZ_H_
