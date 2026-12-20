// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string.h>

#include "iree/tokenizer/byte_level_alphabet.h"
#include "iree/tokenizer/model/bpe_state.h"

// Records the actual final merge, not the first dictionary rule producing the
// spelling. A surviving token boundary cannot have been crossed by a merge, so
// the canonical history of each operand is independent of its surroundings.
static void iree_tokenizer_bpe_record_merge(iree_tokenizer_bpe_model_t* model,
                                            uint32_t left, uint32_t right,
                                            uint32_t result, uint32_t rank) {
  const uint32_t left_rank = iree_tokenizer_bpe_effective_rank(
      model->backtrack_tables.split_table[left]);
  const uint32_t right_rank = iree_tokenizer_bpe_effective_rank(
      model->backtrack_tables.split_table[right]);
  model->backtrack_tables.split_table[result] =
      (iree_tokenizer_bpe_split_entry_t){
          .left_id = left,
          .right_and_partners = right,
          .left_boundary_rank =
              iree_max(rank, right_rank >= left_rank ? right_rank : 0),
          .right_boundary_rank =
              iree_max(rank, left_rank > right_rank ? left_rank : 0),
      };
  model->backtrack_tables.token_reachable[result / 64] |= 1ull << (result % 64);
}

// Compiles canonical histories by executing BPE on vocabulary spellings once.
// The work array is reused for every spelling. Each merge only invalidates its
// two neighboring pairs, so cached results avoid repeating hash probes while
// preserving the same left-to-right minimum-rank scan. Only character atoms
// are initial symbols; an arbitrary multi-character merge operand is not
// itself an atom.
typedef struct iree_tokenizer_bpe_history_entry_t {
  // Current token occupying this position.
  int32_t token_id;
  // Merge with the next live token, or no result at the final position.
  iree_tokenizer_merge_hash_result_t merge_with_next;
} iree_tokenizer_bpe_history_entry_t;

static void iree_tokenizer_bpe_update_history_merge(
    const iree_tokenizer_bpe_model_t* model,
    iree_tokenizer_bpe_history_entry_t* entries, iree_host_size_t count,
    iree_host_size_t position) {
  entries[position].merge_with_next =
      position + 1 < count ? iree_tokenizer_vocab_merge_hash_lookup(
                                 model->merge_hash, entries[position].token_id,
                                 entries[position + 1].token_id)
                           : iree_tokenizer_merge_hash_result_none();
}

static void iree_tokenizer_bpe_build_token_history(
    iree_tokenizer_bpe_model_t* model, iree_string_view_t text,
    iree_tokenizer_bpe_history_entry_t* entries) {
  iree_host_size_t count = 0;
  bool all_literal = true;
  for (iree_host_size_t position = 0; position < text.size;) {
    iree_host_size_t length = iree_tokenizer_bpe_character_length(
        (const uint8_t*)text.data + position, text.size - position);
    iree_host_size_t end = position + length;
    int32_t token = iree_tokenizer_vocab_lookup_model_token(
        model->vocab,
        iree_make_string_view(text.data + position, end - position));
    if (token >= 0) {
      model->backtrack_tables.token_reachable[(uint32_t)token / 64] |=
          1ull << ((uint32_t)token % 64);
      if (count && entries[count - 1].token_id >= 0) {
        model->backtrack_tables.split_table[token].predecessors |=
            iree_tokenizer_bpe_predecessor_bit(entries[count - 1].token_id);
      }
    } else {
      // Keep collecting literal neighbors. Substitution of an unknown or
      // fallback ID could produce this spelling even without a literal path.
      all_literal = false;
    }
    entries[count++].token_id = token;
    position = end;
  }
  if (!all_literal) {
    return;
  }

  for (iree_host_size_t i = 0; i < count; ++i) {
    iree_tokenizer_bpe_update_history_merge(model, entries, count, i);
  }
  while (count > 1) {
    iree_host_size_t best_position = 0;
    iree_tokenizer_merge_hash_result_t best =
        iree_tokenizer_merge_hash_result_none();
    for (iree_host_size_t i = 0; i + 1 < count; ++i) {
      iree_tokenizer_merge_hash_result_t merge = entries[i].merge_with_next;
      if (merge.rank < best.rank) {
        best = merge;
        best_position = i;
      }
    }
    if (!iree_tokenizer_merge_hash_result_is_valid(best)) {
      break;
    }
    iree_tokenizer_bpe_record_merge(model, entries[best_position].token_id,
                                    entries[best_position + 1].token_id,
                                    best.result_id, best.rank + 1);
    entries[best_position].token_id = best.result_id;
    memmove(entries + best_position + 1, entries + best_position + 2,
            (count - best_position - 2) * sizeof(*entries));
    --count;
    if (best_position > 0) {
      iree_tokenizer_bpe_update_history_merge(model, entries, count,
                                              best_position - 1);
    }
    iree_tokenizer_bpe_update_history_merge(model, entries, count,
                                            best_position);
  }
}

// Classify missing atoms once. Borrow the zeroed prefix column as a set of
// fallback IDs until we link all prefixes.
static iree_tokenizer_bpe_missing_atom_t iree_tokenizer_bpe_classify_missing(
    const iree_tokenizer_bpe_model_t* model, uint32_t* byte_ids) {
  iree_host_size_t byte_count = 0;
  if (!iree_any_bit_set(model->flags,
                        IREE_TOKENIZER_BPE_FLAG_NO_BYTE_FALLBACK)) {
    for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(model->byte_fallback_token);
         ++i) {
      int32_t id = model->byte_fallback_token[i];
      if (id >= 0) {
        byte_ids[id] = 1;
        ++byte_count;
      }
    }
  }
  if (!byte_count && iree_tokenizer_vocab_model_unknown_id(model->vocab) < 0) {
    return IREE_TOKENIZER_BPE_MISSING_DROP;
  }
  // The stack has room for one ID per input byte. ByteLevel can turn one
  // missing byte into two escaped bytes. In character mode every byte must
  // exist and no fallback ID may merge with either neighbor.
  if (byte_count != IREE_ARRAYSIZE(model->byte_fallback_token) ||
      iree_any_bit_set(model->flags,
                       IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT)) {
    return IREE_TOKENIZER_BPE_MISSING_EXPLICIT;
  }
  const iree_host_size_t count = iree_tokenizer_vocab_merge_count(model->vocab);
  for (iree_host_size_t i = 0; i < count; ++i) {
    iree_tokenizer_merge_t rule = model->merge_hash->rules[i];
    if (byte_ids[rule.left_id] || byte_ids[rule.right_id]) {
      return IREE_TOKENIZER_BPE_MISSING_EXPLICIT;
    }
  }
  return IREE_TOKENIZER_BPE_MISSING_ISOLATED_BYTES;
}

iree_status_t iree_tokenizer_bpe_build_backtrack_tables(
    iree_tokenizer_bpe_model_t* model) {
  const iree_host_size_t capacity = iree_tokenizer_vocab_capacity(model->vocab);
  if (!capacity) {
    return iree_ok_status();
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_host_size_t reachable_words = iree_host_size_ceil_div(capacity, 64);
  iree_host_size_t slab_size = 0;
  iree_host_size_t reachable_offset = 0;
  iree_host_size_t prefix_offset = 0;
  // Put the bitmap before the 32-bit prefixes so odd capacities need no
  // padding between the 16-byte splits and the 64-bit words.
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      IREE_STRUCT_LAYOUT(
          0, &slab_size,
          IREE_STRUCT_FIELD(capacity, iree_tokenizer_bpe_split_entry_t, NULL),
          IREE_STRUCT_FIELD_ALIGNED(reachable_words, uint64_t,
                                    iree_alignof(uint64_t), &reachable_offset),
          IREE_STRUCT_FIELD(capacity, uint32_t, &prefix_offset)));
  void* slab = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(model->allocator, slab_size, &slab));

  // The unpublished model owns the slab immediately. Zeroed entries have
  // neither a merge history nor any known predecessors.
  model->backtrack_tables = (iree_tokenizer_bpe_backtrack_tables_t){
      .split_table = (iree_tokenizer_bpe_split_entry_t*)slab,
      .next_prefix_match = (uint32_t*)((uint8_t*)slab + prefix_offset),
      .token_reachable = (uint64_t*)((uint8_t*)slab + reachable_offset),
  };
  model->missing_atom = iree_tokenizer_bpe_classify_missing(
      model, model->backtrack_tables.next_prefix_match);

  // Even a spelling with no merged pairs uses at most one atom per byte.
  const iree_host_size_t max_length =
      iree_tokenizer_vocab_max_token_length(model->vocab);
  iree_tokenizer_bpe_history_entry_t* history = NULL;
  if (max_length) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0,
        iree_allocator_malloc_array_uninitialized(
            model->allocator, max_length, sizeof(*history), (void**)&history));
  }
  for (iree_host_size_t i = 0; i < capacity; ++i) {
    // A reachable spelling was already visited as an atom or as a contiguous
    // substring of another spelling, including every pair of its atoms.
    if (iree_tokenizer_bpe_is_token_reachable(model, (uint32_t)i)) {
      continue;
    }
    iree_tokenizer_bpe_build_token_history(
        model, iree_tokenizer_vocab_model_token_text(model->vocab, (int32_t)i),
        history);
  }
  iree_allocator_free(model->allocator, history);

  // Histories retain one decomposition per spelling. A boundary can meet
  // any authored rule, so index every partner after the last history write.
  const iree_host_size_t rule_count =
      iree_tokenizer_vocab_merge_count(model->vocab);
  for (iree_host_size_t i = 0; i < rule_count; ++i) {
    const iree_tokenizer_merge_t rule = model->merge_hash->rules[i];
    model->backtrack_tables.split_table[rule.left_id].right_and_partners |=
        iree_tokenizer_bpe_partner_bit(rule.right_id, model->id_bit_count);
  }

  // Link proper prefixes once all histories are known. Walk each spelling
  // in the same alphabet and at the same symbol boundaries as the encoder.
  const bool byte_level =
      iree_any_bit_set(model->flags, IREE_TOKENIZER_BPE_FLAG_BYTE_LEVEL_INPUT);
  for (iree_host_size_t i = 0; i < capacity; ++i) {
    uint32_t longest_prefix = UINT32_MAX;
    iree_string_view_t text =
        iree_tokenizer_vocab_model_token_text(model->vocab, (int32_t)i);
    iree_tokenizer_trie_cursor_t cursor;
    iree_tokenizer_trie_cursor_reset(&cursor, model->trie);
    iree_host_size_t character_end = 0;
    for (iree_host_size_t j = 0; j + 1 < text.size;) {
      const int32_t byte = byte_level ? iree_tokenizer_byte_level_decode_byte(
                                            iree_unicode_utf8_decode(text, &j))
                                      : (uint8_t)text.data[j++];
      if (byte < 0 || j == text.size ||
          !iree_tokenizer_trie_cursor_advance(&cursor, (uint8_t)byte)) {
        break;
      }
      if (!byte_level &&
          !iree_tokenizer_bpe_ends_character(
              (const uint8_t*)text.data, text.size, j - 1, &character_end)) {
        continue;
      }
      int32_t prefix = iree_tokenizer_trie_cursor_token_id(&cursor);
      if (prefix >= 0 &&
          iree_tokenizer_bpe_is_token_reachable(model, (uint32_t)prefix)) {
        longest_prefix = (uint32_t)prefix;
      }
    }
    model->backtrack_tables.next_prefix_match[i] = longest_prefix;
  }
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}
