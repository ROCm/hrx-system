// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Compare one-shot and streaming decode for up to 4096 little-endian
// IDs, independent of what the encoder emits. Whole words keep their
// signed ID interpretation. Optional trailing bytes select the input
// and output sizes, empty feeds, and sampling within the vocabulary.
// See testing/fuzzing_util.h for model selection.

#include <inttypes.h>
#include <stdio.h>

#include <algorithm>
#include <cstdlib>

#include "iree/base/api.h"
#include "iree/tokenizer/testing/fuzzing_util.h"
#include "iree/tokenizer/testing/streaming_fuzz.h"
#include "iree/tokenizer/tokenizer.h"
#include "iree/tokenizer/vocab/vocab.h"

static iree_tokenizer_t* g_tokenizer = nullptr;
static uint64_t g_compared_inputs = 0;
static uint64_t g_compared_ids = 0;

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  g_tokenizer = iree_tokenizer_fuzz_initialize();
  std::atexit([] {
    fprintf(stderr,
            "Compared %" PRIu64 " inputs (%" PRIu64
            " IDs) under both skip policies\n",
            g_compared_inputs, g_compared_ids);
  });
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  iree_tokenizer_token_id_t ids[4096];
  const size_t count = std::min(size / sizeof(int32_t), IREE_ARRAYSIZE(ids));
  if (!count) {
    return 0;
  }
  const size_t trailer = size % sizeof(int32_t);
  const uint8_t widths = trailer ? data[size - trailer] : 0;
  const uint8_t mode = trailer >= 2 ? data[size - trailer + 1] : 1;
  const iree::tokenizer::testing::Schedule schedule = {
      1u + (widths >> 3), 1u + (widths & 7), (mode & 1) != 0};

  // Most uniformly random 32-bit words are outside even a large vocabulary.
  // Alternate those inputs with valid indices, including sparse slots.
  const size_t capacity =
      iree_tokenizer_vocab_capacity(iree_tokenizer_vocab(g_tokenizer));
  for (size_t i = 0; i < count; ++i) {
    const uint32_t word = iree_unaligned_load_le_u32(data + i * sizeof(word));
    ids[i] = (int32_t)((mode & 2) && capacity ? word % capacity : word);
  }

  auto tokens = iree_tokenizer_make_token_id_list(ids, count);
  for (auto flags : {IREE_TOKENIZER_DECODE_FLAG_NONE,
                     IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS}) {
    iree::tokenizer::testing::CheckDecode(g_tokenizer, tokens, flags, schedule);
  }
  ++g_compared_inputs;
  g_compared_ids += count;
  return 0;
}
