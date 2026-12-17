// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Fuzz target for ring buffer wraparound in streaming encoding.
//
// A segment can cross the physical wrap, fill the ring exactly, or cause
// growth while part of the segment is still live. The mirror and any copy
// during growth must preserve those bytes and the logical segment positions.
// The first byte selects the initial allocation. The remaining bytes supply
// both the text and a sequence of small and large feeds.
// See testing/fuzzing_util.h for model selection and optional offsets.

#include <stddef.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/tokenizer/testing/fuzzing_util.h"
#include "iree/tokenizer/tokenizer.h"

// Global tokenizer instance.
static iree_tokenizer_t* g_tokenizer = NULL;

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  g_tokenizer = iree_tokenizer_fuzz_initialize();
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 2) {
    return 0;
  }

  // First byte controls buffer size (powers of 2 from 256 to 16KB).
  uint8_t size_selector = data[0] % 7;  // 0-6
  iree_host_size_t buffer_sizes[] = {256, 512, 1024, 2048, 4096, 8192, 16384};
  iree_host_size_t buffer_size = buffer_sizes[size_selector];
  data++;
  size--;

  // Remaining bytes are the input to encode.
  iree_string_view_t input =
      iree_make_string_view(reinterpret_cast<const char*>(data), size);

  //===--------------------------------------------------------------------===//
  // Test: Streaming encode with controlled buffer size
  //===--------------------------------------------------------------------===//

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

  void* transform_buffer = NULL;
  status = iree_allocator_malloc(iree_allocator_system(), buffer_size,
                                 &transform_buffer);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(iree_allocator_system(), state_storage);
    iree_status_ignore(status);
    return 0;
  }

  iree_tokenizer_token_id_t tokens[2048];
  iree_tokenizer_offset_t offset_storage[IREE_ARRAYSIZE(tokens)];
  auto* offsets =
      iree_tokenizer_fuzz_track_offsets() ? offset_storage : nullptr;
  iree_tokenizer_encode_flags_t encode_flags =
      IREE_TOKENIZER_ENCODE_FLAG_AT_INPUT_START;
  iree_tokenizer_offset_run_t runs[4096];
  iree_tokenizer_offset_run_list_t offset_runs = {};
  if (offsets) {
    offset_runs = {IREE_ARRAYSIZE(runs), runs};
    encode_flags |= IREE_TOKENIZER_ENCODE_FLAG_TRACK_OFFSETS;
  }

  iree_tokenizer_encode_state_t* state = NULL;
  status = iree_tokenizer_encode_state_initialize(
      g_tokenizer,
      iree_make_byte_span(reinterpret_cast<uint8_t*>(state_storage),
                          state_size),
      iree_make_byte_span(reinterpret_cast<uint8_t*>(transform_buffer),
                          buffer_size),
      offset_runs, encode_flags, iree_allocator_system(), &state);

  if (!iree_status_is_ok(status)) {
    iree_allocator_free(iree_allocator_system(), transform_buffer);
    iree_allocator_free(iree_allocator_system(), state_storage);
    iree_status_ignore(status);
    return 0;
  }

  iree_tokenizer_token_output_t output = iree_tokenizer_make_token_output(
      tokens, offsets, NULL, IREE_ARRAYSIZE(tokens));

  // Feed input using chunk sizes derived from the input itself.
  // This creates data-dependent access patterns that stress ring buffer edges.
  iree_host_size_t offset = 0;
  iree_host_size_t chunk_index = 0;
  while (offset < size) {
    iree_host_size_t selector = chunk_index < size ? data[chunk_index] + 1 : 0;
    // Start with 8-512 bytes. A partial UTF-8 sequence can extend the offer.
    iree_host_size_t chunk_size = ((selector % 64) + 1) * 8;
    iree_host_size_t bytes_consumed = 0;
    iree_host_size_t token_count = 0;
    status = iree_tokenizer_fuzz_feed(
        state, iree_string_view_remove_prefix(input, offset), chunk_size,
        output, &bytes_consumed, &token_count);
    if (!iree_status_is_ok(status) || (!bytes_consumed && !token_count)) {
      break;
    }
    offset += bytes_consumed;
    ++chunk_index;
  }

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
  iree_allocator_free(iree_allocator_system(), transform_buffer);
  iree_allocator_free(iree_allocator_system(), state_storage);

  return 0;
}
