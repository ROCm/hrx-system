// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Compare complete one-shot and incremental encodes, then both decodes of
// the resulting IDs. Normalization may be lossy, so the decoded text need
// only agree across schedules. The other integration targets accept malformed
// input. See testing/fuzzing_util.h for model selection and optional offsets.

#include <inttypes.h>
#include <stdio.h>

#include <algorithm>
#include <cstdlib>
#include <utility>
#include <vector>

#include "iree/base/api.h"
#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/testing/fuzzing_util.h"
#include "iree/tokenizer/testing/streaming_fuzz.h"
#include "iree/tokenizer/tokenizer.h"

static iree_tokenizer_t* g_tokenizer = nullptr;
static uint64_t g_compared_inputs = 0;
static uint64_t g_compared_ids = 0;

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  g_tokenizer = iree_tokenizer_fuzz_initialize();
  // libFuzzer's run count includes mutations rejected as malformed UTF-8.
  std::atexit([] {
    fprintf(stderr, "Compared %" PRIu64 " streams (%" PRIu64 " tokens)\n",
            g_compared_inputs, g_compared_ids);
  });
  return 0;
}

namespace {

using iree::tokenizer::testing::CheckCount;
using iree::tokenizer::testing::CheckDecode;
using iree::tokenizer::testing::CheckEqual;
using iree::tokenizer::testing::NeedsSpace;
using iree::tokenizer::testing::Schedule;

struct Tokens {
  // Model and template IDs in delivery order.
  std::vector<iree_tokenizer_token_id_t> ids;
  // Optional spans. Raw added tokens can leave slots unwritten.
  std::vector<iree_tokenizer_offset_t> offsets;
  // Segment IDs, including those written by the template.
  std::vector<uint8_t> types;

  void Resize(size_t size) {
    ids.assign(size, IREE_TOKENIZER_TOKEN_ID_INVALID);
    if (iree_tokenizer_fuzz_track_offsets()) {
      offsets.assign(size, {SIZE_MAX, SIZE_MAX});
    }
    types.assign(size, UINT8_MAX);
  }

  iree_tokenizer_token_output_t Output(size_t position, size_t credit) {
    return iree_tokenizer_make_token_output(
        ids.data() + position,
        offsets.empty() ? nullptr : offsets.data() + position,
        types.data() + position, std::min(credit, ids.size() - position));
  }
};

std::vector<iree_tokenizer_token_id_t> CheckEncode(
    iree_string_view_t text, iree_tokenizer_encode_flags_t flags,
    const Schedule& schedule, size_t ring_size, bool reset) {
  Tokens expected;
  size_t count = 0;
  for (size_t capacity = text.size + 8;; capacity *= 2) {
    expected.Resize(capacity);
    iree_status_t status = iree_tokenizer_encode(
        g_tokenizer, text, flags, expected.Output(0, capacity),
        iree_allocator_system(), &count);
    if (!NeedsSpace(status, capacity)) {
      break;
    }
  }
  CheckCount(count, expected.ids.size());

  flags |= IREE_TOKENIZER_ENCODE_FLAG_AT_INPUT_START;
  if (iree_tokenizer_fuzz_track_offsets()) {
    flags |= IREE_TOKENIZER_ENCODE_FLAG_TRACK_OFFSETS;
  }
  size_t state_size = 0;
  IREE_CHECK_OK(
      iree_tokenizer_encode_state_calculate_size(g_tokenizer, &state_size));
  std::vector<uint8_t> storage(state_size);
  std::vector<uint8_t> ring(ring_size);
  iree_tokenizer_encode_state_t* state = nullptr;
  auto previous =
      flags ^ (IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS |
               IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING);
  IREE_CHECK_OK(iree_tokenizer_encode_state_initialize(
      g_tokenizer, iree_make_byte_span(storage.data(), storage.size()),
      iree_make_byte_span(ring.data(), ring.size()),
      iree_tokenizer_offset_run_list_empty(), reset ? previous : flags,
      iree_allocator_system(), &state));
  Tokens actual;
  if (reset) {
    actual.Resize(1);
    size_t consumed, written;
    IREE_CHECK_OK(iree_tokenizer_fuzz_feed(
        state, text, schedule.chunk, actual.Output(0, 1), &consumed, &written));
    IREE_CHECK_OK(iree_tokenizer_encode_state_reset(state, flags));
  }

  // Keep one slot of credit after the last expected ID so that excess output
  // is observable and the encoder can still consume trailing whitespace.
  actual.Resize(count + 1);
  size_t position = 0;
  bool starve = schedule.starve;
  bool done = false;
  while (!done) {
    auto output = actual.Output(position, starve ? 0 : schedule.credit);
    size_t consumed = 0, written = 0;
    if (text.size) {
      IREE_CHECK_OK(iree_tokenizer_fuzz_feed(state, text, schedule.chunk,
                                             output, &consumed, &written));
      CheckCount(consumed, text.size);
      text = iree_string_view_remove_prefix(text, consumed);
      starve = !text.size && schedule.starve;
    } else {
      IREE_CHECK_OK(
          iree_tokenizer_encode_state_finalize(state, output, &written));
      done = !iree_tokenizer_encode_state_has_pending(state);
      starve = false;
    }
    if (!done && output.capacity && !consumed && !written) {
      fprintf(stderr, "encode made no progress with %zu bytes left\n",
              text.size);
      iree_abort();
    }
    CheckCount(written, output.capacity);
    position += written;
    if (position > count) {
      CheckEqual("token count", 0, count, position);
    }
  }
  iree_tokenizer_encode_state_deinitialize(state);

  CheckEqual("token count", 0, count, position);
  for (size_t i = 0; i < count; ++i) {
    CheckEqual("ID", i, expected.ids[i], actual.ids[i]);
    CheckEqual("type ID", i, expected.types[i], actual.types[i]);
    if (!expected.offsets.empty()) {
      CheckEqual("start", i, expected.offsets[i].start,
                 actual.offsets[i].start);
      CheckEqual("end", i, expected.offsets[i].end, actual.offsets[i].end);
    }
  }
  actual.ids.resize(count);
  return std::move(actual.ids);
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 2) {
    return -1;
  }
  auto text =
      iree_make_string_view(reinterpret_cast<const char*>(data + 2), size - 2);
  if (!iree_unicode_utf8_validate(text)) {
    return -1;
  }

  Schedule schedule = {1u + (data[1] >> 3), 1u << (data[1] & 7),
                       (data[0] & 128) != 0};
  iree_tokenizer_encode_flags_t flags = IREE_TOKENIZER_ENCODE_FLAG_NONE;
  if (data[0] & 1) {
    flags |= IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS;
  }
  if (data[0] & 2) {
    flags |= IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING;
  }
  auto ids = CheckEncode(text, flags, schedule,
                         /*ring_size=*/8u << ((data[0] >> 4) & 7),
                         /*reset=*/(data[0] & 8) != 0);
  CheckDecode(g_tokenizer,
              iree_tokenizer_make_token_id_list(ids.data(), ids.size()),
              data[0] & 4 ? IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS
                          : IREE_TOKENIZER_DECODE_FLAG_NONE,
              schedule);
  ++g_compared_inputs;
  g_compared_ids += ids.size();
  return 0;
}
