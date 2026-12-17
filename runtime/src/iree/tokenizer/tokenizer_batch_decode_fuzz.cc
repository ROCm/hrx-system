// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Fuzz target for the batch decode API.
//
// iree_tokenizer_decode_batch reuses state storage across consecutive items.
// A partial character or first-token state from one item must not carry
// into the next. The first byte selects 1-16 items. The remaining bytes
// supply little-endian IDs, including negative and out-of-range values.
// Both special-token policies run on the same partition, even when some
// items are empty. See testing/fuzzing_util.h for model selection.

#include <stddef.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/tokenizer/testing/fuzzing_util.h"
#include "iree/tokenizer/tokenizer.h"

static iree_tokenizer_t* g_tokenizer = NULL;

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  g_tokenizer = iree_tokenizer_fuzz_initialize();
  return 0;
}

// Maximum items per batch.
static constexpr size_t kMaxBatchItems = 16;

// Maximum tokens per item.
static constexpr size_t kMaxTokensPerItem = 256;

// Maximum text output per item.
static constexpr size_t kMaxTextPerItem = 4096;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 1 + sizeof(int32_t)) {
    return 0;
  }

  // First byte: number of batch items (1-16).
  size_t item_count = (data[0] % kMaxBatchItems) + 1;
  data++;
  size--;

  // The count byte leaves the ID payload unaligned.
  iree_tokenizer_token_id_t token_ids[kMaxBatchItems * kMaxTokensPerItem];
  size_t total_tokens = size / sizeof(int32_t);
  if (total_tokens > item_count * kMaxTokensPerItem) {
    total_tokens = item_count * kMaxTokensPerItem;
  }
  for (size_t i = 0; i < total_tokens; ++i) {
    token_ids[i] =
        (int32_t)iree_unaligned_load_le_u32(data + i * sizeof(int32_t));
  }

  // Distribute the remainder so no item exceeds kMaxTokensPerItem.
  iree_tokenizer_decode_batch_item_t items[kMaxBatchItems];
  char text_storage[kMaxBatchItems * kMaxTextPerItem];
  size_t per_item = total_tokens / item_count;
  size_t remainder = total_tokens % item_count;
  size_t token_offset = 0;
  for (size_t i = 0; i < item_count; ++i) {
    size_t count = per_item + (i < remainder);
    items[i].tokens = iree_tokenizer_make_token_id_list(
        count ? token_ids + token_offset : nullptr, count);
    items[i].text_output = iree_make_mutable_string_view(
        text_storage + i * kMaxTextPerItem, kMaxTextPerItem);
    token_offset += count;
  }

  //===--------------------------------------------------------------------===//
  // Allocate shared state
  //===--------------------------------------------------------------------===//

  iree_host_size_t state_size = 0;
  iree_status_t status =
      iree_tokenizer_decode_state_calculate_size(g_tokenizer, &state_size);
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

  //===--------------------------------------------------------------------===//
  // Test: Batch decode
  //===--------------------------------------------------------------------===//

  status = iree_tokenizer_decode_batch(
      g_tokenizer, items, item_count, IREE_TOKENIZER_DECODE_FLAG_NONE,
      iree_make_byte_span(reinterpret_cast<uint8_t*>(state_storage),
                          state_size));
  iree_status_ignore(status);

  //===--------------------------------------------------------------------===//
  // Test: Batch decode with skip_special_tokens
  //===--------------------------------------------------------------------===//

  status = iree_tokenizer_decode_batch(
      g_tokenizer, items, item_count,
      IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS,
      iree_make_byte_span(reinterpret_cast<uint8_t*>(state_storage),
                          state_size));
  iree_status_ignore(status);

  //===--------------------------------------------------------------------===//
  // Cleanup
  //===--------------------------------------------------------------------===//

  iree_allocator_free(iree_allocator_system(), state_storage);

  return 0;
}
