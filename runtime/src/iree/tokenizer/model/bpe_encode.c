// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// BPE complete-segment encoding. Partial spans remain caller-owned until the
// segmenter establishes a boundary; output backpressure retains computed
// tokens.

#include "iree/tokenizer/model/bpe_state.h"

//===----------------------------------------------------------------------===//
// Complete-word cache
//===----------------------------------------------------------------------===//

// The transform span often contains several words. A single unaligned load
// can cover a short word even when it ends mid-span. Mask subsequent bytes
// and copy only the word itself at the end of the buffer.
static inline uint64_t iree_tokenizer_bpe_word_prefix(
    const uint8_t* data, iree_host_size_t length, iree_host_size_t readable) {
  if (readable < sizeof(uint64_t)) {
    uint64_t prefix = 0;
    memcpy(&prefix, data, length);
    return iree_unaligned_convert_native_le_u64(prefix);
  }
  uint64_t prefix = iree_unaligned_load_le_u64(data);
  if (length < sizeof(prefix)) {
    prefix &= UINT64_MAX >> ((sizeof(prefix) - length) * 8);
  }
  return prefix;
}

// Sample both ends for placement. Words sharing these bytes still have to
// match the complete stored spelling before they can supply token IDs.
static inline iree_tokenizer_bpe_word_entry_t* iree_tokenizer_bpe_word_slot(
    iree_tokenizer_bpe_word_cache_t* cache, uint64_t prefix,
    const uint8_t* data, iree_host_size_t length) {
  const uint64_t multiplier = UINT64_C(0x9E3779B97F4A7C15);
  uint64_t hash = (prefix + length) * multiplier;
  if (length > sizeof(prefix)) {
    hash ^= iree_unaligned_load_le_u64(data + length - sizeof(prefix));
    hash *= multiplier;
  }
  return &cache->entries[hash >> (64 - IREE_TOKENIZER_BPE_WORD_INDEX_BITS)];
}

// The caller has at least one output slot and does not need byte offsets.
// A hit consumes the entire segment so no pending state can refer to a slot.
static inline bool iree_tokenizer_bpe_word_emit(
    const iree_tokenizer_bpe_word_cache_t* cache,
    const iree_tokenizer_bpe_word_entry_t* entry, uint64_t prefix,
    const uint8_t* data, iree_host_size_t length,
    iree_tokenizer_token_output_t* output) {
  if (entry->prefix != prefix || entry->length != length) {
    return false;
  }
  if (length <= sizeof(prefix) && entry->count == 1) {
    *output->token_ids++ = (int32_t)entry->value;
    --output->capacity;
    return true;
  }

  // A record expires as soon as the ring overwrites its first byte.
  const uint32_t position = entry->value;
  if (cache->end - position > sizeof(cache->data) ||
      entry->count > output->capacity) {
    return false;
  }
  const uint8_t* record = &cache->data[position % sizeof(cache->data)];
  const iree_host_size_t token_bytes =
      entry->count * sizeof(*output->token_ids);
  if (length > sizeof(prefix) &&
      memcmp(record + token_bytes, data + sizeof(prefix),
             length - sizeof(prefix)) != 0) {
    return false;
  }
  memcpy(output->token_ids, record, token_bytes);
  output->token_ids += entry->count;
  output->capacity -= entry->count;
  return true;
}

// Save the published IDs regardless of which merge algorithm produced them.
// Long records must fit contiguously, so skip the unused end of the ring.
static inline void iree_tokenizer_bpe_word_store(
    iree_tokenizer_bpe_word_cache_t* cache,
    iree_tokenizer_bpe_word_entry_t* entry, uint64_t prefix,
    const uint8_t* data, iree_host_size_t length,
    const iree_tokenizer_token_id_t* ids, iree_host_size_t count) {
  uint32_t value;
  if (length <= sizeof(prefix) && count == 1) {
    value = (uint32_t)ids[0];
  } else {
    const iree_host_size_t tail_length =
        length > sizeof(prefix) ? length - sizeof(prefix) : 0;
    if (count > (sizeof(cache->data) - tail_length) / sizeof(*ids)) {
      return;
    }
    const iree_host_size_t token_bytes = count * sizeof(*ids);
    const uint32_t record_length = (uint32_t)(token_bytes + tail_length);

    // Logical positions must never wrap and make an expired record appear
    // live again. A skip plus a write can consume at most two ring lengths.
    if (IREE_UNLIKELY(cache->end > UINT32_MAX - 2 * sizeof(cache->data))) {
      iree_tokenizer_bpe_word_cache_clear(cache);
    }
    uint32_t offset = cache->end % sizeof(cache->data);
    if (offset + record_length > sizeof(cache->data)) {
      cache->end += (uint32_t)sizeof(cache->data) - offset;
      offset = 0;
    }
    value = cache->end;
    cache->end += record_length;
    uint8_t* record = &cache->data[offset];
    memcpy(record, ids, token_bytes);
    if (tail_length) {
      memcpy(record + token_bytes, data + sizeof(prefix), tail_length);
    }
  }
  entry->prefix = prefix;
  entry->length = (uint16_t)length;
  entry->count = (uint16_t)count;
  entry->value = value;
}

//===----------------------------------------------------------------------===//
// BPE state encode
//===----------------------------------------------------------------------===//

// Emits one ID and its logical byte range when the caller has output credit.
static inline void iree_tokenizer_bpe_emit(
    iree_tokenizer_token_output_t* output, iree_tokenizer_token_id_t token,
    iree_host_size_t base, uint32_t start, uint32_t end) {
  *output->token_ids++ = token;
  if (output->token_offsets) {
    output->token_offsets->start = base + start;
    output->token_offsets->end = base + end;
    ++output->token_offsets;
  }
  --output->capacity;
}

// Drain the current result. An interior prefix stays on the stack until
// there is credit to continue from its last byte.
static void iree_tokenizer_bpe_emit_results(
    iree_tokenizer_bpe_state_t* state, const iree_tokenizer_bpe_model_t* model,
    iree_tokenizer_token_output_t* output) {
  if (state->phase != IREE_TOKENIZER_BPE_PHASE_SYMBOL_EMIT) {
    const iree_tokenizer_bpe_backtrack_entry_t* stack =
        iree_tokenizer_bpe_state_backtrack_stack(state, model);
    while (state->emit_index < state->emit_end) {
      if (!output->capacity) {
        return;
      }
      const iree_tokenizer_bpe_backtrack_entry_t entry =
          stack[state->emit_index++];
      iree_tokenizer_bpe_emit(output, entry.token_id, state->segment_offset,
                              entry.start_byte, entry.end_byte);
    }
    if (state->phase == IREE_TOKENIZER_BPE_PHASE_PREFIX_EMIT) {
      return;
    }
  } else {
    while (state->emit_index < state->emit_end) {
      if (!output->capacity) {
        return;
      }
      const iree_tokenizer_bpe_symbol_t* symbol =
          &state->symbols[state->emit_index];
      iree_tokenizer_bpe_emit(output, symbol->token_id, state->segment_offset,
                              symbol->start_byte, symbol->end_byte);
      state->emit_index += symbol->run_length;
    }
  }
  state->phase = IREE_TOKENIZER_BPE_PHASE_SEGMENT_START;
}

// Handles interrupted output and segments the complete-word stack could not
// encode. Reborrow the input at its logical origin after each interruption.
static IREE_ATTRIBUTE_NOINLINE iree_status_t
iree_tokenizer_bpe_encode_remainder(iree_tokenizer_bpe_state_t* state,
                                    const iree_tokenizer_bpe_model_t* model,
                                    const uint8_t* data,
                                    const iree_tokenizer_segment_t* segment,
                                    iree_tokenizer_token_output_t* output) {
  const iree_tokenizer_bpe_backtrack_entry_t* stack =
      iree_tokenizer_bpe_state_backtrack_stack(state, model);
  if (state->phase == IREE_TOKENIZER_BPE_PHASE_PREFIX_EMIT &&
      (segment->start > state->segment_offset ||
       segment->end <=
           state->segment_offset + stack[state->emit_end - 1].end_byte)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "resubmit the unconsumed BPE segment");
  }

  // Short words have already attempted backtracking or require a suffix.
  const iree_host_size_t limit = model->backtrack_stack_capacity;
  const bool oversized = segment->end - segment->start > limit;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status)) {
    if (state->phase != IREE_TOKENIZER_BPE_PHASE_SEGMENT_START) {
      iree_tokenizer_bpe_emit_results(state, model, output);
      if (state->phase != IREE_TOKENIZER_BPE_PHASE_PREFIX_EMIT ||
          !output->capacity) {
        break;
      }
      const iree_host_size_t step = stack[state->emit_end - 1].end_byte;
      const uint8_t* previous = data + (state->segment_offset - segment->start);
      state->segment_offset += step;
      // Equal interior windows prove the same IDs and relative offsets.
      // Compare the lookahead too. It can change the last emitted token.
      if (segment->end - state->segment_offset > limit &&
          memcmp(previous, previous + step, limit) == 0) {
        state->emit_index = 0;
        continue;
      }
    }

    const uint8_t* remaining = data + (state->segment_offset - segment->start);
    const iree_host_size_t size = segment->end - state->segment_offset;
    iree_host_size_t covered = oversized ? iree_tokenizer_bpe_backtrack_window(
                                               model, state, remaining, size)
                                         : 0;
    if (covered) {
      state->phase = covered == size ? IREE_TOKENIZER_BPE_PHASE_BACKTRACK_EMIT
                                     : IREE_TOKENIZER_BPE_PHASE_PREFIX_EMIT;
    } else {
      status = iree_tokenizer_bpe_encode_symbols(
          model, state, iree_make_string_view((const char*)remaining, size));
      state->phase = iree_status_is_ok(status)
                         ? IREE_TOKENIZER_BPE_PHASE_SYMBOL_EMIT
                         : IREE_TOKENIZER_BPE_PHASE_SEGMENT_START;
    }
  }
  return status;
}

iree_status_t iree_tokenizer_bpe_state_encode(
    iree_tokenizer_model_state_t* base_state,
    iree_const_byte_span_t transform_buffer,
    iree_tokenizer_segment_list_t segments,
    iree_tokenizer_token_output_t output,
    iree_host_size_t* out_segments_consumed,
    iree_host_size_t* out_token_count) {
  iree_tokenizer_bpe_state_t* state = (iree_tokenizer_bpe_state_t*)base_state;
  const iree_tokenizer_bpe_model_t* model =
      (const iree_tokenizer_bpe_model_t*)base_state->model;
  const bool ignore_merges =
      iree_any_bit_set(model->flags, IREE_TOKENIZER_BPE_FLAG_IGNORE_MERGES);
  const bool has_suffix = model->end_of_word_suffix_length != 0;
  iree_tokenizer_bpe_word_cache_t* cache =
      output.token_offsets ? NULL
                           : iree_tokenizer_bpe_state_word_cache(state, model);

  const iree_host_size_t capacity = output.capacity;
  iree_host_size_t consumed = 0;
  iree_status_t status = iree_ok_status();
  for (; consumed < segments.count && output.capacity; ++consumed) {
    const iree_tokenizer_segment_t* segment = &segments.values[consumed];
    if (segment->start < segments.buffer_offset ||
        segment->start > segment->end ||
        segment->end - segments.buffer_offset > transform_buffer.data_length) {
      status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "segment bounds out of range: [%" PRIhsz ", %" PRIhsz
                           ") in buffer at %" PRIhsz " of %" PRIhsz " bytes",
                           segment->start, segment->end, segments.buffer_offset,
                           transform_buffer.data_length);
      break;
    }
    // The caller resubmits a segment until we consume it. Never commit a
    // partial spelling or restart a merge whose output was interrupted.
    if (segments.last_is_partial && consumed == segments.count - 1) {
      break;
    }
    const iree_host_size_t length = segment->end - segment->start;
    if (!length) {
      continue;
    }
    const iree_host_size_t offset = segment->start - segments.buffer_offset;
    const uint8_t* data = transform_buffer.data + offset;
    if (state->phase != IREE_TOKENIZER_BPE_PHASE_SEGMENT_START) {
      status = iree_tokenizer_bpe_encode_remainder(state, model, data, segment,
                                                   &output);
      if (!iree_status_is_ok(status) ||
          state->phase != IREE_TOKENIZER_BPE_PHASE_SEGMENT_START) {
        break;
      }
      continue;
    }

    uint64_t key = 0;
    iree_tokenizer_bpe_word_entry_t* entry = NULL;
    if (cache && length <= sizeof(key) + sizeof(cache->data)) {
      key = iree_tokenizer_bpe_word_prefix(
          data, length, transform_buffer.data_length - offset);
      entry = iree_tokenizer_bpe_word_slot(cache, key, data, length);
      if (iree_tokenizer_bpe_word_emit(cache, entry, key, data, length,
                                       &output)) {
        continue;
      }
    }

    const iree_tokenizer_token_id_t* ids = output.token_ids;
    iree_tokenizer_bpe_prefix_t prefix = {-1, 0};
    if (!has_suffix || ignore_merges) {
      prefix =
          iree_tokenizer_bpe_match_prefix(model, data, length, ignore_merges);
    }
    if (prefix.length == length) {
      iree_tokenizer_bpe_emit(&output, prefix.token_id, segment->start, 0,
                              prefix.length);
    } else {
      state->segment_offset = segment->start;
      if (length <= model->backtrack_stack_capacity && !has_suffix &&
          iree_tokenizer_bpe_backtrack_encode(model, state, data, length,
                                              prefix)) {
        state->phase = IREE_TOKENIZER_BPE_PHASE_BACKTRACK_EMIT;
        iree_tokenizer_bpe_emit_results(state, model, &output);
      } else {
        status = iree_tokenizer_bpe_encode_remainder(state, model, data,
                                                     segment, &output);
        if (!iree_status_is_ok(status)) {
          break;
        }
      }
      if (state->phase != IREE_TOKENIZER_BPE_PHASE_SEGMENT_START) {
        break;
      }
    }

    // Only complete results in this output span can seed the cache.
    if (entry) {
      iree_tokenizer_bpe_word_store(cache, entry, key, data, length, ids,
                                    (iree_host_size_t)(output.token_ids - ids));
    }
  }
  *out_segments_consumed = consumed;
  *out_token_count = capacity - output.capacity;
  return status;
}

iree_status_t iree_tokenizer_bpe_state_finalize(
    iree_tokenizer_model_state_t* state, iree_tokenizer_token_output_t output,
    iree_host_size_t* out_token_count) {
  iree_tokenizer_bpe_state_t* bpe_state = (iree_tokenizer_bpe_state_t*)state;
  const iree_tokenizer_bpe_model_t* model =
      (const iree_tokenizer_bpe_model_t*)state->model;
  const iree_host_size_t capacity = output.capacity;
  if (iree_tokenizer_bpe_state_has_pending(state)) {
    iree_tokenizer_bpe_emit_results(bpe_state, model, &output);
  }
  *out_token_count = capacity - output.capacity;
  return iree_ok_status();
}

bool iree_tokenizer_bpe_state_has_pending(
    const iree_tokenizer_model_state_t* state) {
  const iree_tokenizer_bpe_state_t* bpe_state =
      (const iree_tokenizer_bpe_state_t*)state;
  return bpe_state->phase == IREE_TOKENIZER_BPE_PHASE_BACKTRACK_EMIT ||
         bpe_state->phase == IREE_TOKENIZER_BPE_PHASE_SYMBOL_EMIT;
}
