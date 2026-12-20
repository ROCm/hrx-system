// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string.h>

#include "iree/base/internal/math.h"
#include "iree/tokenizer/byte_level_alphabet.h"
#include "iree/tokenizer/model/bpe_state.h"

// Reverses the independent canonical histories at the boundary. At equal
// priorities, merges inside the left token preceded the boundary, and merges
// inside the right token followed it. The stored barriers also cover rules
// whose operands form at later priorities than the rule itself.
static bool iree_tokenizer_bpe_is_valid_token_pair(
    const iree_tokenizer_bpe_model_t* model, uint32_t left, uint32_t right) {
  const uint32_t id_mask = UINT32_MAX >> (32 - model->id_bit_count);
  uint64_t limit = UINT64_MAX;
  for (;;) {
    const iree_tokenizer_bpe_split_entry_t left_split =
        model->backtrack_tables.split_table[left];
    const iree_tokenizer_bpe_split_entry_t right_split =
        model->backtrack_tables.split_table[right];
    // A missing bit rules out only a direct merge. Earlier operands can
    // still merge across the boundary. Collisions get the exact rank check.
    const uint32_t partner =
        iree_tokenizer_bpe_partner_bit(right, model->id_bit_count);
    if (left_split.right_and_partners & partner) {
      iree_tokenizer_merge_hash_result_t merge =
          iree_tokenizer_vocab_merge_hash_lookup(model->merge_hash, left,
                                                 right);
      if (merge.rank != UINT32_MAX && merge.rank + 1 < limit) {
        return false;
      }
    }
    const uint32_t left_rank = iree_tokenizer_bpe_effective_rank(left_split);
    const uint32_t right_rank = iree_tokenizer_bpe_effective_rank(right_split);
    if (left_rank == 0 && right_rank == 0) {
      return true;
    }
    if (left_rank > right_rank) {
      limit = left_split.right_boundary_rank;
      left = left_split.right_and_partners & id_mask;
    } else {
      limit = (uint64_t)right_split.left_boundary_rank + 1;
      right = right_split.left_id;
    }
  }
}

static bool iree_tokenizer_bpe_cached_pair(
    const iree_tokenizer_bpe_model_t* model, iree_tokenizer_bpe_state_t* state,
    uint32_t left, uint32_t right) {
  void* cache = iree_tokenizer_bpe_state_pair_cache(state, model);
  const uint32_t index = iree_tokenizer_bpe_pair_cache_index(left, right);
  const bool compact =
      model->id_bit_count <= IREE_TOKENIZER_BPE_COMPACT_ID_BITS;
  const uint64_t key = iree_tokenizer_bpe_pair_cache_key(left, right, compact);
  const uint64_t cached =
      compact ? ((uint32_t*)cache)[index] : ((uint64_t*)cache)[index];
  if ((cached >> 1) == key) {
    return (cached & 1) != 0;
  }
  const bool valid = iree_tokenizer_bpe_is_valid_token_pair(model, left, right);
  const uint64_t entry = (key << 1) | valid;
  if (compact) {
    ((uint32_t*)cache)[index] = (uint32_t)entry;
  } else {
    ((uint64_t*)cache)[index] = entry;
  }
  return valid;
}

// A proper prefix link skips unreachable spellings. Recover its input length
// from the match we already measured. ByteLevel maps each byte to one or
// two spelling bytes, so either extreme determines every prefix length.
// In a mixed spelling, walking only the removed suffix visits each input
// byte at most once along the entire chain of shorter candidates.
static iree_tokenizer_bpe_prefix_t iree_tokenizer_bpe_next_prefix(
    const iree_tokenizer_bpe_model_t* model, iree_tokenizer_bpe_prefix_t match,
    const uint8_t* data) {
  uint32_t prefix = model->backtrack_tables.next_prefix_match[match.token_id];
  if (prefix == UINT32_MAX) {
    return (iree_tokenizer_bpe_prefix_t){-1, 0};
  }
  const iree_tokenizer_token_t* tokens =
      iree_tokenizer_vocab_tokens(model->vocab);
  const uint32_t prefix_bytes = tokens[prefix].string_length;
  uint32_t spelling_bytes = tokens[match.token_id].string_length;
  uint32_t length = match.length;
  if (spelling_bytes == length) {
    length = prefix_bytes;
  } else if (spelling_bytes == 2 * length) {
    length = prefix_bytes / 2;
  } else {
    while (spelling_bytes > prefix_bytes) {
      spelling_bytes -= iree_tokenizer_byte_level_width(data[--length]);
    }
  }
  return (iree_tokenizer_bpe_prefix_t){(int32_t)prefix, length};
}

iree_tokenizer_bpe_prefix_t iree_tokenizer_bpe_match_prefix(
    const iree_tokenizer_bpe_model_t* model, const uint8_t* data,
    iree_host_size_t size, bool ignore_merges) {
  const bool byte_level =
      iree_any_bit_set(model->flags, IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT);
  iree_tokenizer_trie_cursor_t cursor;
  iree_tokenizer_trie_cursor_reset(&cursor, model->trie);
  iree_tokenizer_bpe_prefix_t match = {-1, 0};
  iree_host_size_t character_end = 0;
  for (iree_host_size_t i = 0; i < size; ++i) {
    const uint8_t byte = data[i];
    if (!iree_tokenizer_trie_cursor_advance(&cursor, byte)) {
      break;
    }
    if (!byte_level &&
        !iree_tokenizer_bpe_ends_character(data, size, i, &character_end)) {
      continue;
    }
    int32_t token = iree_tokenizer_trie_cursor_token_id(&cursor);
    if (token >= 0) {
      match = (iree_tokenizer_bpe_prefix_t){token, (uint32_t)(i + 1)};
    }
  }

  // Only a whole segment can bypass merge ordering. A dictionary word that
  // BPE cannot construct still points to its longest reachable prefix.
  if (match.token_id >= 0 && !(ignore_merges && match.length == size) &&
      !iree_tokenizer_bpe_is_token_reachable(model, (uint32_t)match.token_id)) {
    match = iree_tokenizer_bpe_next_prefix(model, match, data);
  }
  return match;
}

// A complete scalar stays recognizable inside every concatenation. Malformed
// bytes can instead form a scalar with other bytes. Decline those boundaries
// in character mode. ByteLevel spells each input byte as a complete scalar.
static iree_host_size_t iree_tokenizer_bpe_boundary_atom_length(
    const uint8_t* data, iree_host_size_t size, bool byte_level) {
  if (byte_level || data[0] < 0x80) {
    return 1;
  }
  iree_host_size_t length = iree_tokenizer_bpe_character_length(data, size);
  return length == 1 ? 0 : length;
}

// Both ends of this atom are known. Only the terminal ID matters, even
// if the trie contains spellings that end partway through a scalar.
static int32_t iree_tokenizer_bpe_atom_id(
    const iree_tokenizer_bpe_model_t* model, const uint8_t* data,
    iree_host_size_t length) {
  iree_tokenizer_trie_cursor_t cursor;
  iree_tokenizer_trie_cursor_reset(&cursor, model->trie);
  for (iree_host_size_t i = 0; i < length; ++i) {
    if (!iree_tokenizer_trie_cursor_advance(&cursor, data[i])) {
      return -1;
    }
  }
  return iree_tokenizer_trie_cursor_token_id(&cursor);
}

iree_host_size_t iree_tokenizer_bpe_find_split(
    const iree_tokenizer_bpe_model_t* model, iree_string_view_t input) {
  const iree_host_size_t limit = model->backtrack_stack_capacity;
  // A new segment would get its own suffix or whole-word override.
  if (model->end_of_word_suffix_length ||
      iree_any_bit_set(model->flags, IREE_TOKENIZER_BPE_FLAG_IGNORE_MERGES) ||
      input.size < 2) {
    return 0;
  }
  const bool byte_level =
      iree_any_bit_set(model->flags, IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT);
  const uint8_t* data = (const uint8_t*)input.data;

  // Find the longest prefix that fits the stack. If none does, find the
  // shortest larger one so only that region needs the explicit queue.
  iree_host_size_t pivot = iree_min(limit, input.size - 1);
  if (!byte_level) {
    pivot -= iree_unicode_utf8_incomplete_tail_length(input.data, pivot);
  }
  for (iree_host_size_t i = 0; i < input.size - 1; ++i) {
    iree_host_size_t start = i < pivot ? pivot - 1 - i : i;
    iree_host_size_t left_size = iree_tokenizer_bpe_boundary_atom_length(
        data + start, input.size - start, byte_level);
    iree_host_size_t split = start + left_size;
    if (!left_size || split == input.size) {
      continue;
    }
    iree_host_size_t right_size = iree_tokenizer_bpe_boundary_atom_length(
        data + split, input.size - split, byte_level);
    if (!right_size) {
      continue;
    }

    int32_t left = iree_tokenizer_bpe_atom_id(model, data + start, left_size);
    int32_t right =
        left < 0 ? -1
                 : iree_tokenizer_bpe_atom_id(model, data + split, right_size);
    if (right < 0) {
      // A missing atom might disappear, fuse with an unknown, or merge
      // under another spelling. Only isolated byte IDs guarantee a break.
      if (model->missing_atom == IREE_TOKENIZER_BPE_MISSING_ISOLATED_BYTES) {
        return split;
      }
      continue;
    }
    // The first merge crossing this edge would have to produce a vocabulary
    // spelling containing both adjacent atoms, regardless of merge priority.
    if (!(model->backtrack_tables.split_table[right].predecessors &
          iree_tokenizer_bpe_predecessor_bit(left))) {
      return split;
    }
  }
  return 0;
}

// Tests whether a literal ending at |position| can repeat on the stack.
static bool iree_tokenizer_bpe_can_repeat(
    const iree_tokenizer_bpe_model_t* model, const uint64_t* bitfield,
    const uint8_t* data, iree_host_size_t size, iree_host_size_t position,
    uint32_t length) {
  const iree_host_size_t end = position + length;
  if (end > size || !iree_tokenizer_bpe_bitfield_is_set(bitfield, end)) {
    return false;
  }
  // In character mode a continuation byte could complete a scalar that
  // was malformed at the end of the previous copy.
  if (end < size && (data[end] & 0xC0) == 0x80 &&
      !iree_any_bit_set(model->flags,
                        IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT)) {
    return false;
  }
  return memcmp(data + position - length, data + position, length) == 0;
}

bool iree_tokenizer_bpe_backtrack_encode(
    const iree_tokenizer_bpe_model_t* model, iree_tokenizer_bpe_state_t* state,
    const uint8_t* segment_data, iree_host_size_t segment_size,
    iree_tokenizer_bpe_prefix_t candidate) {
  iree_tokenizer_bpe_backtrack_entry_t* stack =
      iree_tokenizer_bpe_state_backtrack_stack(state, model);
  uint64_t* bitfield =
      iree_tokenizer_bpe_state_backtrack_bitfield(state, model);
  uint64_t dirty = state->backtrack_dirty_mask;
  while (dirty) {
    bitfield[iree_math_count_trailing_zeros_u64(dirty)] = UINT64_MAX;
    dirty &= dirty - 1;
  }
  state->backtrack_dirty_mask = 0;

  iree_host_size_t count = 0;
  iree_host_size_t committed = 0;
  iree_host_size_t position = 0;
  while (position < segment_size) {
    bool accepted = false;
    if (candidate.token_id < 0) {
      if (model->missing_atom == IREE_TOKENIZER_BPE_MISSING_DROP && !count) {
        // At the start of a proven window there is no left symbol to merge
        // across the gap. Keep the byte origin of the first surviving ID.
        position += iree_any_bit_set(model->flags,
                                     IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT)
                        ? 1
                        : iree_tokenizer_bpe_character_length(
                              segment_data + position, segment_size - position);
      } else if (model->missing_atom ==
                 IREE_TOKENIZER_BPE_MISSING_ISOLATED_BYTES) {
        // Each byte is already a final token. Freeze the stack through this
        // character so neither neighbor is compared with the merge history
        // of the literal spelling "<0xHH>".
        iree_host_size_t end =
            position + iree_tokenizer_bpe_character_length(
                           segment_data + position, segment_size - position);
        for (; position < end; ++position) {
          stack[count++] = (iree_tokenizer_bpe_backtrack_entry_t){
              .token_id = model->byte_fallback_token[segment_data[position]],
              .start_byte = (uint16_t)position,
              .end_byte = (uint16_t)(position + 1),
          };
        }
        committed = count;
      } else {
        return false;
      }
      accepted = true;
    }
    const int32_t previous =
        count == committed ? -1 : stack[count - 1].token_id;
    while (candidate.token_id >= 0) {
      if (iree_tokenizer_bpe_bitfield_is_set(bitfield,
                                             position + candidate.length) &&
          (previous < 0 || iree_tokenizer_bpe_cached_pair(
                               model, state, previous, candidate.token_id))) {
        // Two identical literal neighbors prove the pair compatible.
        // Each additional copy stays provisional on the stack, so a
        // later merge can still change the last token of the run.
        do {
          const iree_host_size_t start = position;
          position += candidate.length;
          stack[count++] = (iree_tokenizer_bpe_backtrack_entry_t){
              .token_id = candidate.token_id,
              .start_byte = (uint16_t)start,
              .end_byte = (uint16_t)position,
          };
        } while (IREE_UNLIKELY(previous == candidate.token_id) &&
                 iree_tokenizer_bpe_can_repeat(model, bitfield, segment_data,
                                               segment_size, position,
                                               candidate.length));
        accepted = true;
        break;
      }
      candidate = iree_tokenizer_bpe_next_prefix(model, candidate,
                                                 segment_data + position);
    }
    if (!accepted) {
      iree_tokenizer_bpe_bitfield_clear(bitfield, &state->backtrack_dirty_mask,
                                        position);
      if (count == committed) {
        return false;
      }
      const iree_tokenizer_bpe_backtrack_entry_t last = stack[--count];
      position = last.start_byte;
      // A repeated token may have skipped longer matches. Start again at
      // the longest prefix in that case. Its failed endpoint stays clear.
      if (count == committed || stack[count - 1].token_id != last.token_id) {
        candidate.token_id = last.token_id;
        candidate.length = last.end_byte - last.start_byte;
        continue;
      }
    }
    if (position < segment_size) {
      candidate = iree_tokenizer_bpe_match_prefix(
          model, segment_data + position, segment_size - position,
          /*ignore_merges=*/false);
    }
  }
  state->emit_end = (uint32_t)count;
  state->emit_index = 0;
  return true;
}

// paths[0] is the last token to the left of the proposed boundary. The
// remainder may begin with any reachable prefix, even one the window
// skipped. Queue only first tokens that would merge across the boundary.
// Extend each with every compatible successor. If all paths dead-end in
// the lookahead, no first token of the real remainder can undo the cut.
static bool iree_tokenizer_bpe_can_cut(
    const iree_tokenizer_bpe_model_t* model, const uint8_t* data,
    iree_host_size_t window_size, iree_host_size_t max_token_length,
    iree_tokenizer_bpe_backtrack_entry_t* paths, uint32_t* pair_budget) {
  uint32_t count = 1;
  for (uint32_t i = 0; i < count; ++i) {
    const iree_tokenizer_bpe_backtrack_entry_t left = paths[i];
    const uint8_t* start = data + left.end_byte;
    iree_tokenizer_bpe_prefix_t right = iree_tokenizer_bpe_match_prefix(
        model, start, window_size - left.end_byte, /*ignore_merges=*/false);
    if (right.token_id < 0) {
      // Backtracking covered these bytes. The only nonliteral possibility
      // is an isolated fallback ID. It can follow either the selected left
      // token (safe cut) or a competing path (cannot rule it out).
      return i == 0;
    }
    do {
      if (!*pair_budget) {
        return false;
      }
      --*pair_budget;
      const bool compatible = iree_tokenizer_bpe_is_valid_token_pair(
          model, left.token_id, right.token_id);
      const bool competing = i == 0 ? !compatible : compatible;
      if (competing) {
        const uint32_t end = left.end_byte + right.length;
        if (window_size - end < max_token_length) {
          return false;
        }
        paths[count++] = (iree_tokenizer_bpe_backtrack_entry_t){
            .token_id = right.token_id,
            .start_byte = left.end_byte,
            .end_byte = (uint16_t)end,
        };
      }
      right = iree_tokenizer_bpe_next_prefix(model, right, start);
    } while (right.token_id >= 0);
  }
  return true;
}

iree_host_size_t iree_tokenizer_bpe_backtrack_window(
    const iree_tokenizer_bpe_model_t* model, iree_tokenizer_bpe_state_t* state,
    const uint8_t* data, iree_host_size_t size, bool complete) {
  // A suffix changes the last atom. Leave it for the explicit merge path.
  iree_host_size_t window_size =
      iree_min(model->backtrack_stack_capacity,
               model->end_of_word_suffix_length ? size - 1 : size);
  bool interior = !complete || window_size < size;
  const bool byte_level =
      iree_any_bit_set(model->flags, IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT);
  if (interior && !byte_level) {
    window_size -= iree_unicode_utf8_incomplete_tail_length((const char*)data,
                                                            window_size);
  }
  const iree_host_size_t max_token_length =
      iree_tokenizer_vocab_max_token_length(model->vocab);
  if (interior && (!max_token_length || max_token_length > window_size / 4)) {
    return 0;
  }
  if (interior) {
    // A missing predecessor at the end of the window bypasses the path
    // search below. Probe at most two UTF-8 scalar widths so a long
    // vocabulary spelling cannot turn this into a second linear scan.
    const iree_host_size_t tail =
        window_size -
        2 * iree_min(max_token_length, IREE_UNICODE_UTF8_MAX_BYTE_LENGTH);
    const iree_host_size_t split = iree_tokenizer_bpe_find_split(
        model,
        iree_make_string_view((const char*)data + tail, window_size - tail));
    if (split) {
      window_size = tail + split;
      interior = false;
    }
  }
  iree_tokenizer_bpe_prefix_t prefix = iree_tokenizer_bpe_match_prefix(
      model, data, window_size, /*ignore_merges=*/false);
  if (!iree_tokenizer_bpe_backtrack_encode(model, state, data, window_size,
                                           prefix)) {
    return 0;
  }
  if (!interior) {
    return window_size;
  }
  if (!state->emit_end) {
    // Every atom disappeared. Leave the final atom of an open view with
    // the producer so it can deliver a nonempty end of segment.
    if (window_size == size) {
      --window_size;
      if (!byte_level) {
        window_size -= iree_unicode_utf8_incomplete_tail_length(
            (const char*)data, window_size);
      }
    }
    return window_size;
  }

  // Each prefix of the stack is canonical in isolation. It composes with
  // the true remainder if their adjacent merge histories are compatible.
  // From the first symbol onward the stack covers literal atoms or isolated
  // fallback. ByteLevel only expands spellings. Looking ahead by the maximum
  // spelling length therefore covers every possible next token.
  iree_tokenizer_bpe_backtrack_entry_t* stack =
      iree_tokenizer_bpe_state_backtrack_stack(state, model);
  // Leave at least two spellings to resolve competing first tokens. Work
  // backwards so each abandoned slot can hold a competing path. One pair
  // check can append at most one slot. Never test more pairs than there
  // are free slots or bytes we retain on a successful cut.
  uint32_t pair_budget = (uint32_t)window_size / 2;
  for (uint32_t count = state->emit_end; count && pair_budget; --count) {
    const iree_host_size_t cut = stack[count - 1].end_byte;
    if (cut < window_size / 2) {
      break;
    }
    if (window_size - cut < 2 * max_token_length) {
      continue;
    }
    // An isolated fallback ID can end inside a multibyte character.
    if (!byte_level && (data[cut] & 0xC0) == 0x80) {
      continue;
    }
    pair_budget = iree_min(pair_budget, (uint32_t)window_size - count);
    if (iree_tokenizer_bpe_can_cut(model, data, window_size, max_token_length,
                                   &stack[count - 1], &pair_budget)) {
      state->emit_end = count;
      return cut;
    }
  }
  return 0;
}
