// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Fuzz target for tokenizer encoding with adversarial inputs.
//
// Treat the entire input as text, including malformed UTF-8. Alternating
// whitespace and words creates many segment boundaries, while long runs
// of unknown characters or competing BPE merges can span many feeds.
// Exercise the one-shot and streaming APIs on the same bytes.
// See testing/fuzzing_util.h for model selection and optional offsets.

#include <stddef.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/tokenizer/testing/fuzzing_util.h"
#include "iree/tokenizer/tokenizer.h"

// Global tokenizer instance built once at fuzzer startup.
static iree_tokenizer_t* g_tokenizer = NULL;

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  g_tokenizer = iree_tokenizer_fuzz_initialize();
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  iree_string_view_t input =
      iree_make_string_view(reinterpret_cast<const char*>(data), size);

  iree_tokenizer_token_id_t one_shot_tokens[8192];
  iree_tokenizer_offset_t offset_storage[IREE_ARRAYSIZE(one_shot_tokens)];
  auto* offsets =
      iree_tokenizer_fuzz_track_offsets() ? offset_storage : nullptr;
  iree_tokenizer_encode_flags_t flags = IREE_TOKENIZER_ENCODE_FLAG_NONE;
  iree_tokenizer_offset_run_t runs[4096];
  iree_tokenizer_offset_run_list_t offset_runs = {};
  if (offsets) {
    offset_runs = {IREE_ARRAYSIZE(runs), runs};
    flags |= IREE_TOKENIZER_ENCODE_FLAG_TRACK_OFFSETS;
  }

  //===--------------------------------------------------------------------===//
  // Test 1: One-shot encode
  //===--------------------------------------------------------------------===//

  {
    iree_tokenizer_token_output_t output = iree_tokenizer_make_token_output(
        one_shot_tokens, offsets, NULL, IREE_ARRAYSIZE(one_shot_tokens));
    iree_host_size_t token_count = 0;
    iree_status_t status =
        iree_tokenizer_encode(g_tokenizer, input, flags, output,
                              iree_allocator_system(), &token_count);
    // RESOURCE_EXHAUSTED is expected for very large inputs.
    iree_status_ignore(status);
  }

  //===--------------------------------------------------------------------===//
  // Test 2: Streaming encode with varying chunk sizes
  //===--------------------------------------------------------------------===//

  {
    iree_host_size_t state_size = 0;
    iree_status_t status =
        iree_tokenizer_encode_state_calculate_size(g_tokenizer, &state_size);
    if (!iree_status_is_ok(status)) {
      iree_status_ignore(status);
      return 0;
    }

    void* state_storage = NULL;
    status = iree_allocator_malloc(iree_allocator_system(), state_size,
                                   &state_storage);
    if (!iree_status_is_ok(status)) {
      iree_status_ignore(status);
      return 0;
    }

    iree_host_size_t buffer_size =
        iree_tokenizer_transform_buffer_recommended_size(size);
    void* transform_buffer = NULL;
    status = iree_allocator_malloc(iree_allocator_system(), buffer_size,
                                   &transform_buffer);
    if (!iree_status_is_ok(status)) {
      iree_allocator_free(iree_allocator_system(), state_storage);
      iree_status_ignore(status);
      return 0;
    }

    iree_tokenizer_encode_state_t* state = NULL;
    status = iree_tokenizer_encode_state_initialize(
        g_tokenizer,
        iree_make_byte_span(reinterpret_cast<uint8_t*>(state_storage),
                            state_size),
        iree_make_byte_span(reinterpret_cast<uint8_t*>(transform_buffer),
                            buffer_size),
        offset_runs, IREE_TOKENIZER_ENCODE_FLAG_AT_INPUT_START | flags,
        iree_allocator_system(), &state);

    if (iree_status_is_ok(status)) {
      iree_tokenizer_token_id_t tokens[1024];
      iree_tokenizer_token_output_t output = iree_tokenizer_make_token_output(
          tokens, offsets, NULL, IREE_ARRAYSIZE(tokens));

      static constexpr size_t kChunks[] = {1, 7, 64, 256, 512};
      iree_host_size_t offset = 0;
      while (offset < size) {
        iree_host_size_t bytes_consumed = 0;
        iree_host_size_t token_count = 0;
        status = iree_tokenizer_fuzz_feed(
            state, iree_string_view_remove_prefix(input, offset),
            kChunks[offset % IREE_ARRAYSIZE(kChunks)], output, &bytes_consumed,
            &token_count);
        if (!iree_status_is_ok(status) || (!bytes_consumed && !token_count)) {
          break;
        }
        offset += bytes_consumed;
      }

      // Only accepted input belongs to completion. An invalid terminal UTF-8
      // prefix or processing error cancels this stream instead.
      if (iree_status_is_ok(status) && offset == size) {
        do {
          iree_host_size_t final_count = 0;
          status =
              iree_tokenizer_encode_state_finalize(state, output, &final_count);
        } while (iree_status_is_ok(status) &&
                 iree_tokenizer_encode_state_has_pending(state));
      }
      iree_status_ignore(status);

      iree_tokenizer_encode_state_deinitialize(state);
    } else {
      iree_status_ignore(status);
    }

    iree_allocator_free(iree_allocator_system(), transform_buffer);
    iree_allocator_free(iree_allocator_system(), state_storage);
  }

  return 0;
}
