// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/byte_level_alphabet.h"
#include "iree/tokenizer/model/bpe_state.h"

// Each merge pops one candidate, removes a symbol, and queues at most two
// candidates. Starting with n-1, at most 2*n slots cover even stale entries.
static const iree_host_size_t iree_tokenizer_bpe_bytes_per_symbol =
    sizeof(iree_tokenizer_bpe_symbol_t) +
    2 * sizeof(iree_tokenizer_bpe_heap_entry_t);

// The next spelling no longer fits. Account for the live symbols and the
// largest expansion of the remaining input to grow at most once per segment.
static iree_status_t iree_tokenizer_bpe_symbols_grow(
    const iree_tokenizer_bpe_model_t* model, iree_tokenizer_bpe_state_t* state,
    uint32_t count, iree_host_size_t remaining) {
  // Only fallback emits multiple symbols for one spelling. Character bytes
  // already count toward |remaining|. A ByteLevel spelling takes up to two
  // bytes per input byte and the final spelling may also include the suffix.
  bool byte_fallback =
      !iree_any_bit_set(model->flags,
                        IREE_TOKENIZER_BPE_FLAG_NO_BYTE_FALLBACK) &&
      model->missing_atom != IREE_TOKENIZER_BPE_MISSING_DROP;
  bool byte_level =
      iree_any_bit_set(model->flags, IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT);
  iree_host_size_t symbols_per_byte = byte_fallback && byte_level ? 2 : 1;
  iree_host_size_t suffix_symbols =
      byte_fallback ? model->end_of_word_suffix_length : 0;
  // Bound the stable symbol indices and the combined symbol and heap bytes.
  iree_host_size_t limit =
      iree_min(UINT32_MAX, SIZE_MAX / iree_tokenizer_bpe_bytes_per_symbol);
  if (count > limit - suffix_symbols ||
      remaining > (limit - suffix_symbols - count) / symbols_per_byte) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "BPE segment exceeds symbol addressability");
  }
  iree_host_size_t capacity =
      count + remaining * symbols_per_byte + suffix_symbols;
  iree_host_size_t allocation = capacity * iree_tokenizer_bpe_bytes_per_symbol;
  if (allocation <= SIZE_MAX / 2 + 1) {
    allocation = iree_host_size_next_power_of_two(allocation);
  }
  void* storage = state->owned_symbol_capacity ? state->symbols : NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_realloc(state->workspace_allocator, allocation, &storage));
  if (!state->owned_symbol_capacity) {
    // Only the first growth moves symbols off the backtracking stack.
    memcpy(storage, state->symbols, count * sizeof(*state->symbols));
  }
  state->symbols = (iree_tokenizer_bpe_symbol_t*)storage;
  state->owned_symbol_capacity = (uint32_t)iree_min(
      limit, allocation / iree_tokenizer_bpe_bytes_per_symbol);
  return iree_ok_status();
}

static void iree_tokenizer_bpe_symbols_append(
    iree_tokenizer_bpe_symbol_t* symbols, uint32_t* count, int32_t token_id,
    uint32_t start_byte, uint32_t end_byte) {
  uint32_t index = (*count)++;
  symbols[index] = (iree_tokenizer_bpe_symbol_t){
      .token_id = token_id,
      .start_byte = start_byte,
      .end_byte = end_byte,
      .run_length = 1,
  };
}

// Keep one copy of the rank lookup and heap insertion for initial pairs
// and for the two pairs on either side of a completed merge.
static IREE_ATTRIBUTE_NOINLINE void iree_tokenizer_bpe_symbols_queue(
    const iree_tokenizer_bpe_model_t* model,
    const iree_tokenizer_bpe_symbol_t* symbols, uint32_t left, uint32_t right,
    iree_tokenizer_bpe_heap_t* heap) {
  iree_tokenizer_merge_hash_result_t merge =
      iree_tokenizer_vocab_merge_hash_lookup(
          model->merge_hash, symbols[left].token_id, symbols[right].token_id);
  if (iree_tokenizer_merge_hash_result_is_valid(merge)) {
    // Stable symbol order gives the leftmost tie break, including fallback
    // symbols that cover the same input byte range.
    iree_tokenizer_bpe_heap_push(
        heap, iree_tokenizer_make_bpe_heap_entry(merge.rank, left));
  }
}

// A long span can yield very few initial symbols after omissions, unknown
// fusion, or multi-byte spellings. Reserve space only as symbols materialize.
// No heap entries exist yet, so growing the slab preserves all live data.
static iree_status_t iree_tokenizer_bpe_seed_symbols(
    const iree_tokenizer_bpe_model_t* model, iree_tokenizer_bpe_state_t* state,
    iree_string_view_t segment, uint32_t* out_count) {
  if (segment.size > UINT32_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "BPE segment exceeds byte offset addressability");
  }
  uint32_t capacity = state->owned_symbol_capacity;
  if (!capacity) {
    state->symbols =
        (iree_tokenizer_bpe_symbol_t*)iree_tokenizer_bpe_state_backtrack_stack(
            state, model);
    capacity = (uint32_t)(model->backtrack_stack_capacity *
                          sizeof(iree_tokenizer_bpe_backtrack_entry_t) /
                          iree_tokenizer_bpe_bytes_per_symbol);
  }
  uint32_t count = 0;
  bool byte_level =
      iree_any_bit_set(model->flags, IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT);
  bool byte_fallback =
      !iree_any_bit_set(model->flags, IREE_TOKENIZER_BPE_FLAG_NO_BYTE_FALLBACK);
  bool previous_unknown = false;
  int32_t unknown = iree_tokenizer_vocab_model_unknown_id(model->vocab);
  iree_host_size_t end = 0;
  iree_status_t status = iree_ok_status();
  while (end < segment.size) {
    iree_host_size_t position = end;
    char spelling[IREE_UNICODE_UTF8_MAX_BYTE_LENGTH +
                  sizeof(model->end_of_word_suffix)];
    uint8_t first = (uint8_t)segment.data[position];
    iree_host_size_t input_length = 1;
    iree_host_size_t spelling_length = 0;
    if (byte_level) {
      spelling_length = iree_tokenizer_byte_level_encode_byte(first, spelling);
    } else {
      input_length = iree_tokenizer_bpe_character_length(
          (const uint8_t*)segment.data + position, segment.size - position);
      spelling_length = input_length;
      memcpy(spelling, segment.data + position, input_length);
    }
    end += input_length;
    if (end == segment.size) {
      memcpy(spelling + spelling_length, model->end_of_word_suffix,
             model->end_of_word_suffix_length);
      spelling_length += model->end_of_word_suffix_length;
    }
    int32_t token = iree_tokenizer_vocab_lookup_model_token(
        model->vocab, iree_make_string_view(spelling, spelling_length));
    bool fallback = token < 0 && byte_fallback;
    for (iree_host_size_t i = 0; i < spelling_length && fallback; ++i) {
      fallback = model->byte_fallback_token[(uint8_t)spelling[i]] >= 0;
    }
    const bool missing = token < 0 && !fallback;
    if (missing) {
      if (unknown < 0) {
        continue;
      }
      if (previous_unknown &&
          iree_any_bit_set(model->flags, IREE_TOKENIZER_BPE_FLAG_FUSE_UNK)) {
        state->symbols[count - 1].end_byte = (uint32_t)end;
        continue;
      }
      token = unknown;
    }
    previous_unknown = missing;
    const iree_host_size_t needed = fallback ? spelling_length : 1;
    if (IREE_UNLIKELY(needed > capacity - count)) {
      status = iree_tokenizer_bpe_symbols_grow(model, state, count,
                                               segment.size - position);
      if (!iree_status_is_ok(status)) {
        break;
      }
      capacity = state->owned_symbol_capacity;
    }
    if (!fallback) {
      iree_tokenizer_bpe_symbols_append(state->symbols, &count, token,
                                        (uint32_t)position, (uint32_t)end);
    } else {
      for (iree_host_size_t i = 0; i < spelling_length; ++i) {
        uint32_t start_byte =
            byte_level ? (uint32_t)position
                       : (uint32_t)(position + iree_min(i, input_length));
        uint32_t end_byte =
            byte_level ? (uint32_t)end
                       : (uint32_t)(position + iree_min(i + 1, input_length));
        iree_tokenizer_bpe_symbols_append(
            state->symbols, &count,
            model->byte_fallback_token[(uint8_t)spelling[i]], start_byte,
            end_byte);
      }
    }
  }
  *out_count = count;
  return status;
}

iree_status_t iree_tokenizer_bpe_encode_symbols(
    const iree_tokenizer_bpe_model_t* model, iree_tokenizer_bpe_state_t* state,
    iree_string_view_t segment) {
  uint32_t count = 0;
  IREE_RETURN_IF_ERROR(
      iree_tokenizer_bpe_seed_symbols(model, state, segment, &count));
  iree_tokenizer_bpe_symbol_t* symbols = state->symbols;
  iree_tokenizer_bpe_heap_t heap;
  iree_tokenizer_bpe_heap_initialize(
      &heap, (iree_tokenizer_bpe_heap_entry_t*)(symbols + count),
      2 * (iree_host_size_t)count);
  for (uint32_t i = 1; i < count; ++i) {
    iree_tokenizer_bpe_symbols_queue(model, symbols, i - 1, i, &heap);
  }
  while (!iree_tokenizer_bpe_heap_is_empty(&heap)) {
    iree_tokenizer_bpe_heap_entry_t entry = iree_tokenizer_bpe_heap_pop(&heap);
    uint32_t left = entry.position;
    if (symbols[left].token_id < 0) {
      continue;
    }
    uint32_t right = left + symbols[left].run_length;
    if (right == count) {
      continue;
    }
    iree_tokenizer_merge_hash_result_t merge =
        iree_tokenizer_vocab_merge_hash_lookup(
            model->merge_hash, symbols[left].token_id, symbols[right].token_id);
    if (merge.rank != entry.rank) {
      continue;
    }
    symbols[left].token_id = merge.result_id;
    symbols[left].end_byte = symbols[right].end_byte;
    // Combine the two runs without changing any neighboring run. The
    // right head becomes a tombstone for candidates already in the heap.
    uint32_t end = right + symbols[right].run_length;
    symbols[left].run_length = end - left;
    symbols[end - 1].run_length = end - left;
    symbols[right].token_id = -1;
    if (left > 0) {
      uint32_t previous = left - symbols[left - 1].run_length;
      iree_tokenizer_bpe_symbols_queue(model, symbols, previous, left, &heap);
    }
    if (end < count) {
      iree_tokenizer_bpe_symbols_queue(model, symbols, left, end, &heap);
    }
  }
  state->emit_index = 0;
  state->emit_end = count;
  return iree_ok_status();
}
