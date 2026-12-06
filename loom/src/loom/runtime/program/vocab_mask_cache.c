// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/program/vocab_mask_cache.h"

#include <string.h>

#include "iree/tokenizer/vocab/vocab.h"
#include "loom/runtime/program/json_string_dfa.h"

static inline void loom_vocab_set_bit(uint32_t* bitmap, iree_host_size_t bit) {
  bitmap[bit >> 5] |= (1u << (bit & 31u));
}

static inline bool loom_vocab_is_space_rule_ws(uint8_t b) {
  return b == ' ' || b == '\t' || b == '\n';
}

// Simulates SPACE_RULE on |prefix[0..len)| starting from (ws_phase, ws_count).
static bool loom_vocab_simulate_ws_run(const uint8_t* prefix,
                                       iree_host_size_t len, uint8_t phase,
                                       uint8_t count) {
  for (iree_host_size_t i = 0; i < len; ++i) {
    if (!loom_json_step_ws_fields(&phase, &count, prefix[i])) {
      return false;
    }
  }
  return true;
}

static bool loom_vocab_is_view_byte_token(
    const iree_tokenizer_vocab_table_view_t* view, iree_host_size_t id) {
  if (!view->needs_byte_accumulator) {
    return false;
  }
  if (view->partial_utf8_bitmap) {
    return (view->partial_utf8_bitmap[id >> 3] & (1u << (id & 7u))) != 0;
  }
  const int32_t tid = (int32_t)id;
  if (tid >= view->byte_token_first_id && tid <= view->byte_token_last_id) {
    const int32_t rel = tid - view->byte_token_first_id;
    return (view->byte_token_bitmap[rel >> 3] & (1u << (rel & 7u))) != 0;
  }
  return false;
}

typedef enum loom_vocab_boundary_kind_e {
  LOOM_VOCAB_BOUNDARY_NONE = 0,
  LOOM_VOCAB_BOUNDARY_STAY = 1,
  LOOM_VOCAB_BOUNDARY_CLOSE_EXACT = 2,
  LOOM_VOCAB_BOUNDARY_CLOSE_COLON = 3,
  LOOM_VOCAB_BOUNDARY_CLOSE_WS = 4,
  LOOM_VOCAB_BOUNDARY_CLOSE_OTHER = 5,
} loom_vocab_boundary_kind_t;

typedef enum loom_vocab_ws_bucket_e {
  LOOM_VOCAB_WS_NONE = 0,
  LOOM_VOCAB_WS_PURE = 1,
  LOOM_VOCAB_WS_LEAD = 2,
} loom_vocab_ws_bucket_t;

typedef struct loom_vocab_token_class_t {
  bool string_safe_utf8;
  uint32_t ws_bytes;
  uint32_t ascii_digits;
  uint32_t string_cp_len;
  uint32_t needed_cp;
  loom_vocab_ws_bucket_t ws_bucket;
  uint8_t ws_kind;
  uint8_t ws_follow_byte;
  loom_vocab_boundary_kind_t boundary_kind;
  uint32_t post_quote_offset;
} loom_vocab_token_class_t;

static loom_vocab_token_class_t loom_vocab_classify_token(
    const uint8_t* bytes, iree_host_size_t length, bool is_byte_token) {
  loom_vocab_token_class_t cls = {0};
  if (length == 0) {
    return cls;
  }

  bool safe_utf8 = true;
  uint8_t utf8 = LOOM_JSON_UTF8_ACCEPT;
  uint32_t ws_bytes = 0;
  uint32_t ascii_digits = 0;
  uint32_t safe_cp = 0;

  for (iree_host_size_t i = 0; i < length; ++i) {
    const uint8_t b = bytes[i];
    if (loom_vocab_is_space_rule_ws(b)) {
      ++ws_bytes;
    }
    if (b >= '0' && b <= '9') {
      ++ascii_digits;
    }
    if (safe_utf8) {
      if ((b & 0xC0u) != 0x80u) {
        ++safe_cp;
      }
      if (b < 0x20u || b == '"' || b == '\\') {
        safe_utf8 = false;
      } else {
        const uint8_t next_utf8 = loom_json_utf8_step(utf8, b);
        if (next_utf8 == LOOM_JSON_UTF8_REJECT) {
          safe_utf8 = false;
        } else {
          utf8 = next_utf8;
        }
      }
    }
  }
  if (utf8 != LOOM_JSON_UTF8_ACCEPT) {
    safe_utf8 = false;
  }
  cls.string_safe_utf8 = safe_utf8;
  cls.ws_bytes = ws_bytes;
  cls.ascii_digits = ascii_digits;

  if (loom_vocab_is_space_rule_ws(bytes[0])) {
    iree_host_size_t lead = 0;
    while (lead < length && loom_vocab_is_space_rule_ws(bytes[lead])) {
      ++lead;
    }
    if (lead <= LOOM_JSON_MAX_WS_INDENT + 2u) {
      uint8_t kind = 0;
      if (loom_vocab_simulate_ws_run(bytes, lead, LOOM_JSON_WS_NONE, 0)) {
        kind |= LOOM_VOCAB_WS_FROM_NONE;
      }
      if (loom_vocab_simulate_ws_run(bytes, lead, LOOM_JSON_WS_NL1, 0)) {
        kind |= LOOM_VOCAB_WS_FROM_NL1;
      }
      uint8_t indent_len = LOOM_VOCAB_WS_INDENT_INVALID;
      if (lead <= LOOM_JSON_MAX_WS_INDENT &&
          loom_vocab_simulate_ws_run(bytes, lead, LOOM_JSON_WS_INDENT, 0)) {
        indent_len = (uint8_t)lead;
      }
      if (kind || indent_len != LOOM_VOCAB_WS_INDENT_INVALID) {
        cls.ws_kind = (uint8_t)(kind | (indent_len << 2));
        if (lead == length) {
          cls.ws_bucket = LOOM_VOCAB_WS_PURE;
        } else {
          cls.ws_bucket = LOOM_VOCAB_WS_LEAD;
          cls.ws_follow_byte = bytes[lead];
        }
      }
    }
  }

  if (safe_utf8) {
    cls.string_cp_len = safe_cp;
    cls.needed_cp = safe_cp;
    return cls;
  }

  // Test whether the token has a valid JSON string-body prefix from UTF8_ACCEPT
  // up to an optional closing quote or end of token, sharing json_string_dfa.h.
  loom_json_string_dfa_state_t str = {.mode = LOOM_JSON_STR_DFA_BODY,
                                      .utf8_state = LOOM_JSON_UTF8_ACCEPT};
  iree_host_size_t quote_end = 0;
  uint32_t completed_cp = 0;
  bool hit_quote = false;
  for (iree_host_size_t i = 0; i < length; ++i) {
    const uint8_t prev_mode = str.mode;
    const uint8_t prev_utf8 = str.utf8_state;
    if (!loom_json_string_dfa_step(&str, bytes[i])) {
      return cls;
    }
    if (str.mode == LOOM_JSON_STR_DFA_CLOSED) {
      hit_quote = true;
      quote_end = i + 1;
      break;
    }
    if ((prev_utf8 != LOOM_JSON_UTF8_ACCEPT &&
         str.utf8_state == LOOM_JSON_UTF8_ACCEPT) ||
        (prev_utf8 == LOOM_JSON_UTF8_ACCEPT &&
         str.utf8_state == LOOM_JSON_UTF8_ACCEPT &&
         str.mode == LOOM_JSON_STR_DFA_BODY &&
         (prev_mode == LOOM_JSON_STR_DFA_BODY ||
          prev_mode == LOOM_JSON_STR_DFA_ESCAPE ||
          prev_mode == LOOM_JSON_STR_DFA_U4))) {
      ++completed_cp;
    }
  }
  cls.string_cp_len = completed_cp;
  if (!hit_quote) {
    if (str.utf8_state != LOOM_JSON_UTF8_ACCEPT && !is_byte_token) {
      return cls;
    }
    const bool has_pending = (str.mode != LOOM_JSON_STR_DFA_BODY ||
                              str.utf8_state != LOOM_JSON_UTF8_ACCEPT);
    cls.needed_cp = completed_cp + (has_pending ? 1u : 0u);
    cls.boundary_kind = LOOM_VOCAB_BOUNDARY_STAY;
    return cls;
  }
  cls.needed_cp = completed_cp;
  if (quote_end == length) {
    cls.boundary_kind = LOOM_VOCAB_BOUNDARY_CLOSE_EXACT;
    return cls;
  }
  cls.post_quote_offset = (uint32_t)quote_end;
  // Determine whether the trailing bytes immediately following '"' lead with
  // ':' (skipping bounded whitespace), consist solely of whitespace (legal in
  // both key and value contexts), or start with value/other punctuation.
  bool ws_only = false;
  uint8_t next_sig = bytes[quote_end];
  iree_host_size_t scan = quote_end;
  if (next_sig == ' ') {
    if (scan + 1 < length) {
      next_sig = bytes[scan + 1];
    } else {
      ws_only = true;
    }
  } else if (next_sig == '\n') {
    ++scan;
    if (scan < length && bytes[scan] == '\n') {
      ++scan;
    }
    while (scan < length && (bytes[scan] == ' ' || bytes[scan] == '\t')) {
      ++scan;
    }
    if (scan < length) {
      next_sig = bytes[scan];
    } else {
      ws_only = true;
    }
  }
  cls.boundary_kind = ws_only
                          ? LOOM_VOCAB_BOUNDARY_CLOSE_WS
                          : (next_sig == ':' ? LOOM_VOCAB_BOUNDARY_CLOSE_COLON
                                             : LOOM_VOCAB_BOUNDARY_CLOSE_OTHER);
  return cls;
}

iree_status_t loom_runtime_vocab_mask_cache_create(
    const iree_tokenizer_t* tokenizer, iree_allocator_t host_allocator,
    loom_runtime_vocab_mask_cache_t** out_cache) {
  *out_cache = NULL;
  loom_runtime_vocab_mask_cache_t* cache = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*cache), (void**)&cache));
  memset(cache, 0, sizeof(*cache));
  cache->host_allocator = host_allocator;
  cache->tokenizer = tokenizer;

  iree_tokenizer_vocab_table_view_t view;
  iree_tokenizer_query_vocab_table(tokenizer, &view);
  cache->vocab_capacity = view.vocab_capacity;
  if (!view.exact_predecoded || !view.vocab_capacity || !view.vocab) {
    *out_cache = cache;
    return iree_ok_status();
  }

  const iree_host_size_t vocab_capacity = view.vocab_capacity;
  const iree_host_size_t vocab_words = (vocab_capacity + 31u) / 32u;
  cache->vocab_words = vocab_words;
  cache->position_sensitive = view.position_sensitive;
  cache->offsets = view.offsets;
  cache->data = view.data;

  uint32_t bucket_counts[256] = {0};
  uint32_t ws_lead_counts[256] = {0};
  iree_host_size_t eligible_count = 0;
  iree_host_size_t ws_pure_count = 0;
  iree_host_size_t ws_lead_count = 0;
  iree_host_size_t stay_count = 0;
  iree_host_size_t close_colon_count = 0;
  iree_host_size_t close_ws_count = 0;
  iree_host_size_t close_other_count = 0;
  iree_host_size_t first_diff_count = 0;
  uint32_t max_ws_bytes = 0;
  uint32_t max_digits = 0;
  uint32_t max_cp = 0;

  // Pass 1: count CSR bucket sizes, ws sub-buckets, boundaries, and pos-0
  // diffs.
  for (iree_host_size_t id = 0; id < vocab_capacity; ++id) {
    const iree_tokenizer_token_attr_t attrs =
        iree_tokenizer_vocab_token_attrs(view.vocab, (int32_t)id);
    if (iree_any_bit_set(attrs, IREE_TOKENIZER_TOKEN_ATTR_SPECIAL |
                                    IREE_TOKENIZER_TOKEN_ATTR_UNUSED)) {
      continue;
    }
    const uint32_t begin = view.offsets[id];
    const uint32_t end = view.offsets[id + 1];
    const iree_host_size_t length = end - begin;
    const uint8_t* bytes = view.data + begin;
    const bool is_byte = loom_vocab_is_view_byte_token(&view, id);
    if (view.position_sensitive) {
      const iree_string_view_t first =
          iree_tokenizer_vocab_table_first_token_text(tokenizer, (int32_t)id);
      if (first.size != length ||
          (length && memcmp(first.data, bytes, length) != 0)) {
        ++first_diff_count;
      }
    }
    if (length == 0) {
      continue;
    }
    ++bucket_counts[bytes[0]];
    ++eligible_count;
    const loom_vocab_token_class_t cls =
        loom_vocab_classify_token(bytes, length, is_byte);
    if (cls.ws_bytes > max_ws_bytes) {
      max_ws_bytes = cls.ws_bytes;
    }
    if (cls.ascii_digits > max_digits) {
      max_digits = cls.ascii_digits;
    }
    if ((cls.string_safe_utf8 ||
         cls.boundary_kind != LOOM_VOCAB_BOUNDARY_NONE) &&
        cls.needed_cp > max_cp) {
      max_cp = cls.needed_cp;
    }
    if (cls.ws_bucket == LOOM_VOCAB_WS_PURE) {
      ++ws_pure_count;
    } else if (cls.ws_bucket == LOOM_VOCAB_WS_LEAD) {
      ++ws_lead_counts[cls.ws_follow_byte];
      ++ws_lead_count;
    }
    switch (cls.boundary_kind) {
      case LOOM_VOCAB_BOUNDARY_STAY:
        ++stay_count;
        break;
      case LOOM_VOCAB_BOUNDARY_CLOSE_COLON:
        ++close_colon_count;
        break;
      case LOOM_VOCAB_BOUNDARY_CLOSE_WS:
        ++close_ws_count;
        break;
      case LOOM_VOCAB_BOUNDARY_CLOSE_OTHER:
        ++close_other_count;
        break;
      default:
        break;
    }
  }

  cache->max_ws_bytes_in_token = max_ws_bytes;
  cache->max_ascii_digits_in_token = max_digits;
  cache->max_token_codepoints = max_cp;
  cache->bucket_token_count = eligible_count;
  cache->ws_pure_count = ws_pure_count;
  cache->ws_lead_token_count = ws_lead_count;
  cache->string_stay_count = stay_count;
  cache->string_close_colon_count = close_colon_count;
  cache->string_close_ws_count = close_ws_count;
  cache->string_close_other_count = close_other_count;
  cache->first_token_diff_count = first_diff_count;

  iree_host_size_t off_utf8 = 0, off_close = 0, off_excl = 0, off_byte = 0;
  iree_host_size_t off_buckets = 0, off_ws_pure_ids = 0, off_ws_lead_ids = 0;
  iree_host_size_t off_stay = 0, off_colon = 0, off_ws = 0, off_other = 0;
  iree_host_size_t off_diffs = 0, off_ws_pure_kinds = 0, off_ws_lead_kinds = 0;
  iree_host_size_t off_cp_len = 0;
  iree_host_size_t slab_bytes = 0;
  iree_status_t status = IREE_STRUCT_LAYOUT(
      0, &slab_bytes, IREE_STRUCT_FIELD(vocab_words, uint32_t, &off_utf8),
      IREE_STRUCT_FIELD(vocab_words, uint32_t, &off_close),
      IREE_STRUCT_FIELD(vocab_words, uint32_t, &off_excl),
      IREE_STRUCT_FIELD(vocab_words, uint32_t, &off_byte),
      IREE_STRUCT_FIELD(eligible_count, uint32_t, &off_buckets),
      IREE_STRUCT_FIELD(ws_pure_count, uint32_t, &off_ws_pure_ids),
      IREE_STRUCT_FIELD(ws_lead_count, uint32_t, &off_ws_lead_ids),
      IREE_STRUCT_FIELD(stay_count, uint32_t, &off_stay),
      IREE_STRUCT_FIELD(close_colon_count, loom_runtime_vocab_boundary_token_t,
                        &off_colon),
      IREE_STRUCT_FIELD(close_ws_count, loom_runtime_vocab_boundary_token_t,
                        &off_ws),
      IREE_STRUCT_FIELD(close_other_count, loom_runtime_vocab_boundary_token_t,
                        &off_other),
      IREE_STRUCT_FIELD(first_diff_count, uint32_t, &off_diffs),
      IREE_STRUCT_FIELD(ws_pure_count, uint8_t, &off_ws_pure_kinds),
      IREE_STRUCT_FIELD(ws_lead_count, uint8_t, &off_ws_lead_kinds),
      IREE_STRUCT_FIELD(vocab_capacity, uint8_t, &off_cp_len));
  uint8_t* slab = NULL;
  if (iree_status_is_ok(status) && slab_bytes) {
    status = iree_allocator_malloc(host_allocator, slab_bytes, (void**)&slab);
  }
  if (!iree_status_is_ok(status)) {
    loom_runtime_vocab_mask_cache_free(cache);
    return status;
  }

  memset(slab, 0, slab_bytes);
  cache->slab = slab;
  cache->mask_string_safe_utf8 = (uint32_t*)(slab + off_utf8);
  cache->mask_string_close_exact = (uint32_t*)(slab + off_close);
  cache->string_cp_len = (uint8_t*)(slab + off_cp_len);
  cache->excluded_bitmap = (uint32_t*)(slab + off_excl);
  cache->byte_token_bitmap = (uint32_t*)(slab + off_byte);
  cache->bucket_token_ids =
      eligible_count ? (uint32_t*)(slab + off_buckets) : NULL;
  cache->ws_pure_token_ids =
      ws_pure_count ? (uint32_t*)(slab + off_ws_pure_ids) : NULL;
  cache->ws_pure_kinds =
      ws_pure_count ? (uint8_t*)(slab + off_ws_pure_kinds) : NULL;
  cache->ws_lead_token_ids =
      ws_lead_count ? (uint32_t*)(slab + off_ws_lead_ids) : NULL;
  cache->ws_lead_kinds =
      ws_lead_count ? (uint8_t*)(slab + off_ws_lead_kinds) : NULL;
  cache->string_stay_ids = stay_count ? (uint32_t*)(slab + off_stay) : NULL;
  cache->string_close_colon =
      close_colon_count
          ? (loom_runtime_vocab_boundary_token_t*)(slab + off_colon)
          : NULL;
  cache->string_close_ws =
      close_ws_count ? (loom_runtime_vocab_boundary_token_t*)(slab + off_ws)
                     : NULL;
  cache->string_close_other =
      close_other_count
          ? (loom_runtime_vocab_boundary_token_t*)(slab + off_other)
          : NULL;
  cache->first_token_diff_ids =
      first_diff_count ? (uint32_t*)(slab + off_diffs) : NULL;

  uint32_t cursor[256];
  uint32_t running = 0;
  for (iree_host_size_t b = 0; b < 256; ++b) {
    cache->bucket_offsets[b] = running;
    cursor[b] = running;
    running += bucket_counts[b];
  }
  cache->bucket_offsets[256] = running;

  uint32_t ws_cursor[256];
  uint32_t ws_running = 0;
  for (iree_host_size_t b = 0; b < 256; ++b) {
    cache->ws_lead_offsets[b] = ws_running;
    ws_cursor[b] = ws_running;
    ws_running += ws_lead_counts[b];
  }
  cache->ws_lead_offsets[256] = ws_running;

  // Pass 2: populate bitmasks, CSR buckets, ws sub-buckets, boundaries, and
  // pos-0 diffs.
  iree_host_size_t ws_pure_write = 0;
  iree_host_size_t stay_write = 0;
  iree_host_size_t colon_write = 0;
  iree_host_size_t ws_write = 0;
  iree_host_size_t other_write = 0;
  iree_host_size_t diff_write = 0;
  for (iree_host_size_t id = 0; id < vocab_capacity; ++id) {
    const iree_tokenizer_token_attr_t attrs =
        iree_tokenizer_vocab_token_attrs(view.vocab, (int32_t)id);
    if (iree_any_bit_set(attrs, IREE_TOKENIZER_TOKEN_ATTR_SPECIAL |
                                    IREE_TOKENIZER_TOKEN_ATTR_UNUSED)) {
      loom_vocab_set_bit(cache->excluded_bitmap, id);
      continue;
    }
    const uint32_t begin = view.offsets[id];
    const uint32_t end = view.offsets[id + 1];
    const iree_host_size_t length = end - begin;
    const uint8_t* bytes = view.data + begin;
    const bool is_byte = loom_vocab_is_view_byte_token(&view, id);
    if (is_byte) {
      loom_vocab_set_bit(cache->byte_token_bitmap, id);
    }
    if (view.position_sensitive) {
      const iree_string_view_t first =
          iree_tokenizer_vocab_table_first_token_text(tokenizer, (int32_t)id);
      if (first.size != length ||
          (length && memcmp(first.data, bytes, length) != 0)) {
        cache->first_token_diff_ids[diff_write++] = (uint32_t)id;
      }
    }
    if (length == 0) {
      continue;
    }
    cache->bucket_token_ids[cursor[bytes[0]]++] = (uint32_t)id;
    const loom_vocab_token_class_t cls =
        loom_vocab_classify_token(bytes, length, is_byte);
    if (cls.string_safe_utf8) {
      loom_vocab_set_bit(cache->mask_string_safe_utf8, id);
      cache->string_cp_len[id] =
          (cls.string_cp_len >= 255u) ? 255u : (uint8_t)cls.string_cp_len;
    }
    if (cls.ws_bucket == LOOM_VOCAB_WS_PURE) {
      cache->ws_pure_token_ids[ws_pure_write] = (uint32_t)id;
      cache->ws_pure_kinds[ws_pure_write] = cls.ws_kind;
      ++ws_pure_write;
    } else if (cls.ws_bucket == LOOM_VOCAB_WS_LEAD) {
      const uint32_t slot = ws_cursor[cls.ws_follow_byte]++;
      cache->ws_lead_token_ids[slot] = (uint32_t)id;
      cache->ws_lead_kinds[slot] = cls.ws_kind;
    }
    switch (cls.boundary_kind) {
      case LOOM_VOCAB_BOUNDARY_STAY:
        cache->string_stay_ids[stay_write++] = (uint32_t)id;
        break;
      case LOOM_VOCAB_BOUNDARY_CLOSE_EXACT:
        loom_vocab_set_bit(cache->mask_string_close_exact, id);
        cache->string_cp_len[id] =
            (cls.string_cp_len >= 255u) ? 255u : (uint8_t)cls.string_cp_len;
        break;
      case LOOM_VOCAB_BOUNDARY_CLOSE_COLON:
        cache->string_close_colon[colon_write++] =
            (loom_runtime_vocab_boundary_token_t){
                .token_id = (uint32_t)id,
                .post_quote_offset = cls.post_quote_offset,
            };
        break;
      case LOOM_VOCAB_BOUNDARY_CLOSE_WS:
        cache->string_close_ws[ws_write++] =
            (loom_runtime_vocab_boundary_token_t){
                .token_id = (uint32_t)id,
                .post_quote_offset = cls.post_quote_offset,
            };
        break;
      case LOOM_VOCAB_BOUNDARY_CLOSE_OTHER:
        cache->string_close_other[other_write++] =
            (loom_runtime_vocab_boundary_token_t){
                .token_id = (uint32_t)id,
                .post_quote_offset = cls.post_quote_offset,
            };
        break;
      default:
        break;
    }
  }

  cache->supports_constrained_output = true;
  *out_cache = cache;
  return iree_ok_status();
}

void loom_runtime_vocab_mask_cache_free(
    loom_runtime_vocab_mask_cache_t* cache) {
  if (!cache) {
    return;
  }
  iree_allocator_t host_allocator = cache->host_allocator;
  iree_allocator_free(host_allocator, cache->slab);
  iree_allocator_free(host_allocator, cache);
}

iree_host_size_t loom_runtime_vocab_mask_cache_memory_bytes(
    const loom_runtime_vocab_mask_cache_t* cache) {
  if (!cache) {
    return 0;
  }
  iree_host_size_t bytes = sizeof(*cache);
  if (cache->supports_constrained_output) {
    bytes += 4u * cache->vocab_words * sizeof(uint32_t);
    bytes += cache->bucket_token_count * sizeof(uint32_t);
    bytes += cache->ws_pure_count * (sizeof(uint32_t) + sizeof(uint8_t));
    bytes += cache->ws_lead_token_count * (sizeof(uint32_t) + sizeof(uint8_t));
    bytes += cache->string_stay_count * sizeof(uint32_t);
    bytes += (cache->string_close_colon_count + cache->string_close_ws_count +
              cache->string_close_other_count) *
             sizeof(loom_runtime_vocab_boundary_token_t);
    bytes += cache->first_token_diff_count * sizeof(uint32_t);
    bytes += cache->vocab_capacity * sizeof(uint8_t);
  }
  return bytes;
}
