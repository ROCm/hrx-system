// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Fuzz target for the batch encode API.
//
// iree_tokenizer_encode_batch reuses state storage via encode_state_reset.
// Alternating single sequences and pairs exercises both template selection
// and the reset between items, where pending text or type IDs could leak.
// The first two bytes select 1-16 items, template insertion, type ID output,
// and an item to replay with exactly enough output space. Each item's first
// byte determines whether and where to split it.
// See testing/fuzzing_util.h for model selection and optional offsets.

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "iree/base/api.h"
#include "iree/tokenizer/testing/fuzzing_util.h"
#include "iree/tokenizer/tokenizer.h"

static iree_tokenizer_t* g_tokenizer = NULL;

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  g_tokenizer = iree_tokenizer_fuzz_initialize();
  return 0;
}

// Maximum items per batch to avoid OOM.
static constexpr size_t kMaxBatchItems = 16;

// Maximum tokens per item.
static constexpr size_t kMaxTokensPerItem = 1024;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 2) {
    return 0;
  }

  // First byte: number of batch items (1-16).
  size_t item_count = (data[0] % kMaxBatchItems) + 1;
  uint8_t batch_control = data[1];
  data += 2;
  size -= 2;

  // Partition remaining bytes among items.
  // Each item gets a roughly equal share, with remainder going to last item.
  iree_tokenizer_encode_batch_item_t items[kMaxBatchItems] = {};
  iree_tokenizer_token_id_t token_storage[kMaxBatchItems * kMaxTokensPerItem];
  iree_tokenizer_offset_t offset_storage[kMaxBatchItems * kMaxTokensPerItem];
  uint8_t type_id_storage[kMaxBatchItems * kMaxTokensPerItem];

  size_t offset = 0;
  size_t base_item_size = size / item_count;
  for (size_t i = 0; i < item_count; ++i) {
    size_t item_size = (i == item_count - 1) ? (size - offset) : base_item_size;

    const uint8_t* item_data = data + offset;
    bool has_text_pair = item_size > 0 && (item_data[0] & 0x01) != 0;
    if (has_text_pair) {
      size_t payload_size = item_size - 1;
      size_t split = payload_size == 0 ? 0 : item_data[0] % (payload_size + 1);
      items[i].text = iree_make_string_view(
          reinterpret_cast<const char*>(item_data + 1), split);
      items[i].text_pair = iree_make_string_view(
          reinterpret_cast<const char*>(item_data + 1 + split),
          payload_size - split);
      items[i].flags = IREE_TOKENIZER_ENCODE_BATCH_ITEM_FLAG_HAS_TEXT_PAIR;
    } else {
      items[i].text = iree_make_string_view(
          reinterpret_cast<const char*>(item_data), item_size);
    }

    // Each item gets its own slice of the token output buffer.
    iree_tokenizer_token_id_t* item_tokens =
        &token_storage[i * kMaxTokensPerItem];
    iree_tokenizer_offset_t* item_offsets =
        &offset_storage[i * kMaxTokensPerItem];
    uint8_t* item_type_ids = &type_id_storage[i * kMaxTokensPerItem];
    items[i].output = iree_tokenizer_make_token_output(item_tokens, NULL, NULL,
                                                       kMaxTokensPerItem);
    if (iree_tokenizer_fuzz_track_offsets()) {
      items[i].output.token_offsets = item_offsets;
    }
    if (batch_control & 0x02) {
      items[i].output.type_ids = item_type_ids;
    }
    items[i].out_token_count = 0;

    offset += item_size;
  }

  //===--------------------------------------------------------------------===//
  // Allocate shared state and transform buffer
  //===--------------------------------------------------------------------===//

  iree_host_size_t state_size = 0;
  iree_status_t status =
      iree_tokenizer_encode_state_calculate_size(g_tokenizer, &state_size);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return 0;
  }

  void* state_storage_buf = NULL;
  status = iree_allocator_malloc(iree_allocator_system(), state_size,
                                 &state_storage_buf);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return 0;
  }

  iree_host_size_t buffer_size =
      iree_tokenizer_transform_buffer_recommended_size(
          base_item_size > 0 ? base_item_size : 64);
  void* transform_buffer = NULL;
  status = iree_allocator_malloc(iree_allocator_system(), buffer_size,
                                 &transform_buffer);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(iree_allocator_system(), state_storage_buf);
    iree_status_ignore(status);
    return 0;
  }

  //===--------------------------------------------------------------------===//
  // Test: Batch encode
  //===--------------------------------------------------------------------===//

  iree_tokenizer_encode_flags_t flags = IREE_TOKENIZER_ENCODE_FLAG_NONE;
  if (batch_control & 0x01) {
    flags |= IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS;
  }

  iree_tokenizer_offset_run_t offset_runs[4096];
  iree_tokenizer_offset_run_list_t offset_run_list = {
      .capacity = IREE_ARRAYSIZE(offset_runs),
      .values = offset_runs,
  };

  auto encode = [&](iree_tokenizer_encode_batch_item_t* batch, size_t count) {
    return iree_tokenizer_encode_batch(
        g_tokenizer, batch, count, flags,
        iree_make_byte_span(state_storage_buf, state_size),
        iree_make_byte_span(transform_buffer, buffer_size),
        iree_tokenizer_fuzz_track_offsets()
            ? offset_run_list
            : iree_tokenizer_offset_run_list_empty(),
        iree_allocator_system());
  };
  status = encode(items, item_count);
  if (iree_status_is_invalid_argument(status) ||
      iree_status_is_not_found(status) ||
      iree_status_is_resource_exhausted(status)) {
    // Input bytes and pair flags are arbitrary. A model may lack a pair
    // template or unknown token, and the output arrays have a fixed bound.
    iree_status_free(status);
  } else {
    IREE_CHECK_OK(status);
    // Dropped text and empty pair sequences can fit even with no slots left.
    // Replay just one item so the extra storage is independent of batch size.
    const auto& item = items[(batch_control >> 2) % item_count];
    iree_tokenizer_token_id_t ids[kMaxTokensPerItem];
    auto exact = item;
    exact.output.capacity = item.out_token_count;
    exact.output.token_ids = ids;
    IREE_CHECK_OK(encode(&exact, 1));
    if (exact.out_token_count != item.out_token_count ||
        memcmp(ids, item.output.token_ids,
               item.out_token_count * sizeof(*ids))) {
      fprintf(stderr, "batch and exact-fit IDs differ\n");
      iree_abort();
    }
  }
  //===--------------------------------------------------------------------===//
  // Cleanup
  //===--------------------------------------------------------------------===//

  iree_allocator_free(iree_allocator_system(), transform_buffer);
  iree_allocator_free(iree_allocator_system(), state_storage_buf);

  return 0;
}
