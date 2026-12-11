// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string.h>

#include "iree/tokenizer/vocab/vocab.h"
#include "loom/serve/service/text/grammar_internal.h"

void loom_serve_text_grammar_free(loom_serve_text_grammar_t* grammar) {
  if (!grammar) {
    return;
  }
  iree_allocator_t host_allocator = grammar->host_allocator;
  uint32_t* active_mask = grammar->active_mask;
  if (grammar->vtable && grammar->vtable->destroy) {
    grammar->vtable->destroy(grammar);
  }
  iree_allocator_free(host_allocator, active_mask);
  iree_allocator_free(host_allocator, grammar);
}

static bool loom_grammar_step_tool_branch(const char* prefix,
                                          uint8_t prefix_len, uint8_t* ws_phase,
                                          uint8_t* ws_count, uint8_t* pos,
                                          bool* matched, const uint8_t* bytes,
                                          iree_host_size_t length) {
  if (!length) {
    return false;
  }
  for (iree_host_size_t i = 0; i < length; ++i) {
    if (*matched) {
      return true;
    }
    const uint8_t b = bytes[i];
    if (*pos == 0 && b != (uint8_t)prefix[0]) {
      if (loom_grammar_step_ws_fields(ws_phase, ws_count, b)) {
        continue;
      }
      return false;
    }
    if (b != (uint8_t)prefix[*pos]) {
      return false;
    }
    ++(*pos);
    if (*pos == prefix_len) {
      *matched = true;
    }
  }
  return true;
}

static void loom_grammar_or_tool_prefix_mask_raw(
    const loom_runtime_vocab_mask_cache_t* cache, int32_t model_vocab_size,
    const char* tool_prefix, uint8_t tool_prefix_len, bool is_first_token,
    uint8_t tool_ws_phase, uint8_t tool_ws_count, uint8_t tool_prefix_pos,
    bool tool_branch_matched, uint32_t* out_mask) {
  const uint32_t vocab_limit =
      (uint32_t)(cache->vocab_capacity < (iree_host_size_t)model_vocab_size
                     ? cache->vocab_capacity
                     : (iree_host_size_t)model_vocab_size);
  const bool use_first = is_first_token && cache->position_sensitive;
  if (tool_prefix_pos == 0 && !use_first) {
    const uint8_t p0 = (uint8_t)tool_prefix[0];
    if (p0 != ' ' && p0 != '\n' && p0 != '\t') {
      for (iree_host_size_t i = 0; i < cache->ws_pure_count; ++i) {
        const uint32_t id = cache->ws_pure_token_ids[i];
        if (id < vocab_limit &&
            loom_grammar_ws_kind_matches(cache->ws_pure_kinds[i], tool_ws_phase,
                                         tool_ws_count)) {
          loom_grammar_set_bit(out_mask, id);
        }
      }
      const uint32_t ws_begin = cache->ws_lead_offsets[p0];
      const uint32_t ws_end = cache->ws_lead_offsets[p0 + 1];
      for (uint32_t idx = ws_begin; idx < ws_end; ++idx) {
        const uint32_t id = cache->ws_lead_token_ids[idx];
        if (id >= vocab_limit ||
            !loom_grammar_ws_kind_matches(cache->ws_lead_kinds[idx],
                                          tool_ws_phase, tool_ws_count)) {
          continue;
        }
        const uint32_t s = cache->offsets[id];
        uint8_t ws_p = tool_ws_phase;
        uint8_t ws_c = tool_ws_count;
        uint8_t pos = 0;
        bool matched = tool_branch_matched;
        if (loom_grammar_step_tool_branch(
                tool_prefix, tool_prefix_len, &ws_p, &ws_c, &pos, &matched,
                cache->data + s, cache->offsets[id + 1] - s)) {
          loom_grammar_set_bit(out_mask, id);
        }
      }
      const uint32_t begin = cache->bucket_offsets[p0];
      const uint32_t end = cache->bucket_offsets[p0 + 1];
      for (uint32_t idx = begin; idx < end; ++idx) {
        const uint32_t id = cache->bucket_token_ids[idx];
        if (id >= vocab_limit) {
          continue;
        }
        const uint32_t s = cache->offsets[id];
        uint8_t ws_p = tool_ws_phase;
        uint8_t ws_c = tool_ws_count;
        uint8_t pos = 0;
        bool matched = tool_branch_matched;
        if (loom_grammar_step_tool_branch(
                tool_prefix, tool_prefix_len, &ws_p, &ws_c, &pos, &matched,
                cache->data + s, cache->offsets[id + 1] - s)) {
          loom_grammar_set_bit(out_mask, id);
        }
      }
      return;
    }
  }
  uint8_t lead_bytes[4];
  uint32_t lead_count = 0;
  if (tool_prefix_pos == 0) {
    lead_bytes[lead_count++] = ' ';
    lead_bytes[lead_count++] = '\n';
    lead_bytes[lead_count++] = '\t';
    const uint8_t p0 = (uint8_t)tool_prefix[0];
    if (p0 != ' ' && p0 != '\n' && p0 != '\t') {
      lead_bytes[lead_count++] = p0;
    }
  } else {
    lead_bytes[lead_count++] = (uint8_t)tool_prefix[tool_prefix_pos];
  }
  for (uint32_t li = 0; li < lead_count; ++li) {
    const uint32_t b = lead_bytes[li];
    const uint32_t begin = cache->bucket_offsets[b];
    const uint32_t end = cache->bucket_offsets[b + 1];
    for (uint32_t idx = begin; idx < end; ++idx) {
      const uint32_t id = cache->bucket_token_ids[idx];
      if (id >= vocab_limit) {
        continue;
      }
      const bool is_byte =
          loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
      iree_string_view_t text;
      if (use_first && !is_byte) {
        text = iree_tokenizer_vocab_table_first_token_text(cache->tokenizer,
                                                           (int32_t)id);
      } else {
        const uint32_t s = cache->offsets[id];
        text = iree_make_string_view((const char*)(cache->data + s),
                                     cache->offsets[id + 1] - s);
      }
      uint8_t ws_p = tool_ws_phase;
      uint8_t ws_c = tool_ws_count;
      uint8_t pos = tool_prefix_pos;
      bool matched = tool_branch_matched;
      if (loom_grammar_step_tool_branch(tool_prefix, tool_prefix_len, &ws_p,
                                        &ws_c, &pos, &matched,
                                        (const uint8_t*)text.data, text.size)) {
        loom_grammar_set_bit(out_mask, id);
      }
    }
  }
  if (use_first) {
    for (iree_host_size_t k = 0; k < cache->first_token_diff_count; ++k) {
      const uint32_t id = cache->first_token_diff_ids[k];
      if (id >= vocab_limit ||
          loom_runtime_vocab_mask_cache_is_byte_token(cache, id)) {
        continue;
      }
      const iree_string_view_t first =
          iree_tokenizer_vocab_table_first_token_text(cache->tokenizer,
                                                      (int32_t)id);
      uint8_t ws_p = tool_ws_phase;
      uint8_t ws_c = tool_ws_count;
      uint8_t pos = tool_prefix_pos;
      bool matched = tool_branch_matched;
      if (loom_grammar_step_tool_branch(
              tool_prefix, tool_prefix_len, &ws_p, &ws_c, &pos, &matched,
              (const uint8_t*)first.data, first.size)) {
        loom_grammar_set_bit(out_mask, id);
      }
    }
  }
}

static void loom_grammar_or_tool_prefix_mask(
    const loom_serve_text_grammar_t* grammar, uint32_t* out_mask) {
  const loom_runtime_vocab_mask_cache_t* cache = grammar->vocab_cache;
  if (grammar->tool_prefix_pos == 0 &&
      grammar->tool_ws_phase == LOOM_GRAMMAR_WS_NONE &&
      grammar->tool_ws_count == 0) {
    const uint32_t* cached =
        (grammar->is_first_token && cache->position_sensitive)
            ? grammar->tool_prefix_pos0_first_mask
            : grammar->tool_prefix_pos0_normal_mask;
    if (cached) {
      for (iree_host_size_t w = 0; w < grammar->mask_words; ++w) {
        out_mask[w] |= cached[w];
      }
      return;
    }
  }
  loom_grammar_or_tool_prefix_mask_raw(
      cache, grammar->model_vocab_size, grammar->tool_prefix,
      grammar->tool_prefix_len, grammar->is_first_token, grammar->tool_ws_phase,
      grammar->tool_ws_count, grammar->tool_prefix_pos,
      grammar->tool_branch_matched, out_mask);
}

const uint32_t* loom_serve_text_grammar_compute_mask(
    loom_serve_text_grammar_t* grammar) {
  if (grammar->tool_branch_matched) {
    return NULL;
  }
  if (!grammar->json_branch_dead) {
    grammar->vtable->fill_mask(grammar, grammar->active_mask);
  } else {
    memset(grammar->active_mask, 0, grammar->mask_words * sizeof(uint32_t));
  }
  if (grammar->tool_branch_alive) {
    loom_grammar_or_tool_prefix_mask(grammar, grammar->active_mask);
  }
  const iree_host_size_t vocab_size =
      (iree_host_size_t)grammar->model_vocab_size;
  const iree_host_size_t mask_words = grammar->mask_words;
  const iree_host_size_t rem_bits = vocab_size & 31u;
  if (mask_words && rem_bits) {
    grammar->active_mask[mask_words - 1] &= (1u << rem_bits) - 1u;
  }
  if (grammar->eos_token >= 0 &&
      grammar->eos_token < grammar->model_vocab_size) {
    const uint32_t eos_id = (uint32_t)grammar->eos_token;
    if (!grammar->json_branch_dead && grammar->vtable->allows_eos(grammar)) {
      grammar->active_mask[eos_id >> 5] |= (1u << (eos_id & 31u));
    } else {
      grammar->active_mask[eos_id >> 5] &= ~(1u << (eos_id & 31u));
    }
  }
  return grammar->active_mask;
}

static iree_status_t loom_serve_text_grammar_token_slice(
    const loom_serve_text_grammar_t* grammar, int32_t token_id,
    iree_string_view_t* out_bytes, bool* out_is_byte_token,
    bool* out_is_excluded) {
  const loom_runtime_vocab_mask_cache_t* cache = grammar->vocab_cache;
  *out_bytes = iree_string_view_empty();
  *out_is_byte_token = false;
  *out_is_excluded = false;
  if (token_id < 0 || (iree_host_size_t)token_id >= cache->vocab_capacity) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "token id %d out of grammar vocab bounds",
                            token_id);
  }
  const uint32_t uid = (uint32_t)token_id;
  *out_is_excluded =
      (cache->excluded_bitmap[uid >> 5] & (1u << (uid & 31u))) != 0;
  *out_is_byte_token = loom_runtime_vocab_mask_cache_is_byte_token(cache, uid);
  if (grammar->is_first_token && cache->position_sensitive &&
      !*out_is_byte_token) {
    *out_bytes =
        iree_tokenizer_vocab_table_first_token_text(cache->tokenizer, token_id);
  } else {
    const uint32_t start = cache->offsets[uid];
    const uint32_t end = cache->offsets[uid + 1];
    *out_bytes =
        iree_make_string_view((const char*)(cache->data + start), end - start);
  }
  return iree_ok_status();
}

static iree_string_view_t loom_grammar_skip_leading_ws(
    iree_string_view_t text) {
  while (text.size > 0 && (text.data[0] == ' ' || text.data[0] == '\t' ||
                           text.data[0] == '\n' || text.data[0] == '\r')) {
    --text.size;
    ++text.data;
  }
  return text;
}

static void loom_grammar_record_accepted_bytes(
    loom_serve_text_grammar_t* grammar, iree_string_view_t bytes) {
  if (!grammar->accepted_started) {
    bytes = loom_grammar_skip_leading_ws(bytes);
    if (!bytes.size) {
      return;
    }
    grammar->accepted_started = true;
  }
  grammar->accepted_hash =
      loom_grammar_fnv1a_append(grammar->accepted_hash, bytes.data, bytes.size);
  grammar->accepted_byte_count += bytes.size;
}

static iree_status_t loom_grammar_advance_slice(
    loom_serve_text_grammar_t* grammar, iree_string_view_t bytes,
    bool is_byte_token) {
  if (grammar->tool_branch_matched) {
    grammar->is_first_token = false;
    return iree_ok_status();
  }
  bool tool_ok = false;
  if (grammar->tool_branch_alive) {
    uint8_t ws_p = grammar->tool_ws_phase;
    uint8_t ws_c = grammar->tool_ws_count;
    uint8_t pos = grammar->tool_prefix_pos;
    bool matched = grammar->tool_branch_matched;
    if (loom_grammar_step_tool_branch(
            grammar->tool_prefix, grammar->tool_prefix_len, &ws_p, &ws_c, &pos,
            &matched, (const uint8_t*)bytes.data, bytes.size)) {
      tool_ok = true;
      grammar->tool_ws_phase = ws_p;
      grammar->tool_ws_count = ws_c;
      grammar->tool_prefix_pos = pos;
      grammar->tool_branch_matched = matched;
    } else {
      grammar->tool_branch_alive = false;
    }
  }
  bool json_ok = false;
  if (!grammar->json_branch_dead) {
    if (!tool_ok) {
      IREE_RETURN_IF_ERROR(
          grammar->vtable->step_bytes(grammar, bytes, is_byte_token));
      json_ok = true;
    } else if (grammar->vtable->accepts_bytes(grammar, bytes, is_byte_token)) {
      IREE_RETURN_IF_ERROR(
          grammar->vtable->step_bytes(grammar, bytes, is_byte_token));
      json_ok = true;
    } else {
      grammar->json_branch_dead = true;
    }
  }
  if (grammar->tool_branch_matched) {
    grammar->json_branch_dead = true;
  }
  if (!json_ok && !tool_ok) {
    return iree_make_status(
        IREE_STATUS_INTERNAL,
        "generated bytes violated both json and tool_prefix branches");
  }
  if (json_ok && !grammar->json_branch_dead) {
    loom_grammar_record_accepted_bytes(grammar, bytes);
  }
  grammar->is_first_token = false;
  return iree_ok_status();
}

iree_status_t loom_serve_text_grammar_advance_token(
    loom_serve_text_grammar_t* grammar, int32_t token_id) {
  if (token_id == grammar->eos_token) {
    if (grammar->json_branch_dead || !grammar->vtable->allows_eos(grammar)) {
      return iree_make_status(IREE_STATUS_INTERNAL,
                              "grammar rejected EOS before root completion");
    }
    grammar->tool_branch_alive = false;
    return iree_ok_status();
  }
  iree_string_view_t bytes;
  bool is_byte_token = false;
  bool is_excluded = false;
  IREE_RETURN_IF_ERROR(loom_serve_text_grammar_token_slice(
      grammar, token_id, &bytes, &is_byte_token, &is_excluded));
  if (is_excluded || bytes.size == 0) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "grammar received excluded or empty token %d",
                            token_id);
  }
  return loom_grammar_advance_slice(grammar, bytes, is_byte_token);
}

bool loom_serve_text_grammar_allows_eos(
    const loom_serve_text_grammar_t* grammar) {
  return grammar && !grammar->json_branch_dead &&
         grammar->vtable->allows_eos(grammar);
}

bool loom_serve_text_grammar_matches_content(
    const loom_serve_text_grammar_t* grammar, iree_string_view_t content) {
  if (!grammar) {
    return true;
  }
  if (!loom_serve_text_grammar_allows_eos(grammar)) {
    return false;
  }
  const iree_string_view_t trimmed = loom_grammar_skip_leading_ws(content);
  if (trimmed.size != grammar->accepted_byte_count) {
    return false;
  }
  const uint64_t hash = loom_grammar_fnv1a_append(LOOM_GRAMMAR_FNV1A_OFFSET,
                                                  trimmed.data, trimmed.size);
  return hash == grammar->accepted_hash;
}

void loom_serve_text_grammar_format_state(
    const loom_serve_text_grammar_t* grammar, char* buffer,
    iree_host_size_t capacity) {
  if (!capacity) {
    return;
  }
  if (!grammar) {
    buffer[0] = '\0';
    return;
  }
  grammar->vtable->format_state(grammar, buffer, capacity);
}

bool loom_serve_text_grammar_accepts_bytes(
    const loom_serve_text_grammar_t* grammar, iree_string_view_t bytes,
    bool is_byte_token) {
  if (!grammar) {
    return false;
  }
  if (grammar->tool_branch_matched) {
    return true;
  }
  if (!grammar->json_branch_dead &&
      grammar->vtable->accepts_bytes(grammar, bytes, is_byte_token)) {
    return true;
  }
  if (grammar->tool_branch_alive) {
    uint8_t ws_p = grammar->tool_ws_phase;
    uint8_t ws_c = grammar->tool_ws_count;
    uint8_t pos = grammar->tool_prefix_pos;
    bool matched = grammar->tool_branch_matched;
    return loom_grammar_step_tool_branch(
        grammar->tool_prefix, grammar->tool_prefix_len, &ws_p, &ws_c, &pos,
        &matched, (const uint8_t*)bytes.data, bytes.size);
  }
  return false;
}

iree_status_t loom_serve_text_grammar_advance_bytes(
    loom_serve_text_grammar_t* grammar, iree_string_view_t bytes,
    bool is_byte_token) {
  if (!grammar) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "null grammar");
  }
  return loom_grammar_advance_slice(grammar, bytes, is_byte_token);
}

void loom_serve_text_grammar_note_emitted_token(
    loom_serve_text_grammar_t* grammar) {
  if (grammar) {
    grammar->is_first_token = false;
  }
}

bool loom_serve_text_grammar_is_first_token(
    const loom_serve_text_grammar_t* grammar) {
  return !grammar || grammar->is_first_token;
}

iree_status_t loom_serve_text_grammar_set_tool_prefix(
    loom_serve_text_grammar_t* grammar, iree_string_view_t tool_prefix,
    bool allow_json) {
  if (!grammar) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "null grammar");
  }
  if (!tool_prefix.size || tool_prefix.size > sizeof(grammar->tool_prefix)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "tool_prefix length must be in 1..64 bytes for constrained output");
  }
  grammar->json_branch_dead = !allow_json;
  grammar->tool_branch_alive = true;
  grammar->tool_branch_matched = false;
  grammar->tool_ws_phase = LOOM_GRAMMAR_WS_NONE;
  grammar->tool_ws_count = 0;
  grammar->tool_prefix_pos = 0;
  grammar->tool_prefix_len = (uint8_t)tool_prefix.size;
  grammar->tool_prefix_pos0_normal_mask = NULL;
  grammar->tool_prefix_pos0_first_mask = NULL;
  memcpy(grammar->tool_prefix, tool_prefix.data, tool_prefix.size);
  return iree_ok_status();
}

void loom_serve_text_grammar_bind_tool_prefix_pos0_masks(
    loom_serve_text_grammar_t* grammar, const uint32_t* normal_mask,
    const uint32_t* first_token_mask) {
  if (!grammar) {
    return;
  }
  grammar->tool_prefix_pos0_normal_mask = normal_mask;
  grammar->tool_prefix_pos0_first_mask = first_token_mask;
}

iree_status_t loom_serve_text_grammar_build_tool_prefix_pos0_mask(
    const loom_runtime_vocab_mask_cache_t* vocab_cache,
    int32_t model_vocab_size, int32_t eos_token, iree_string_view_t tool_prefix,
    bool is_first_token, iree_allocator_t host_allocator, uint32_t** out_mask) {
  *out_mask = NULL;
  if (!vocab_cache || !vocab_cache->supports_constrained_output ||
      model_vocab_size <= 0 || !tool_prefix.size || tool_prefix.size > 64) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid arguments for tool_prefix pos0 mask");
  }
  const iree_host_size_t mask_words =
      ((iree_host_size_t)model_vocab_size + 31u) / 32u;
  uint32_t* mask = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, mask_words * sizeof(uint32_t), (void**)&mask));
  memset(mask, 0, mask_words * sizeof(uint32_t));
  loom_grammar_or_tool_prefix_mask_raw(
      vocab_cache, model_vocab_size, tool_prefix.data,
      (uint8_t)tool_prefix.size, is_first_token, LOOM_GRAMMAR_WS_NONE, 0, 0,
      false, mask);
  const iree_host_size_t rem = (iree_host_size_t)model_vocab_size & 31u;
  if (mask_words && rem) {
    mask[mask_words - 1] &= (1u << rem) - 1u;
  }
  if (eos_token >= 0 && eos_token < model_vocab_size) {
    loom_grammar_clear_bit(mask, (iree_host_size_t)eos_token);
  }
  *out_mask = mask;
  return iree_ok_status();
}

bool loom_serve_text_grammar_entered_tool_call(
    const loom_serve_text_grammar_t* grammar) {
  return grammar && grammar->tool_branch_matched;
}

static bool loom_grammar_delimiter_allows_slice(const uint8_t* prev,
                                                iree_host_size_t prev_len,
                                                const uint8_t* tok,
                                                iree_host_size_t tok_len,
                                                const uint8_t* delim,
                                                iree_host_size_t delim_len) {
  const iree_host_size_t total = prev_len + tok_len;
  if (delim_len == 0 || total < delim_len) {
    return true;
  }
  const iree_host_size_t max_pos =
      prev_len > 0 ? prev_len : total - delim_len + 1;
  for (iree_host_size_t pos = 0; pos < max_pos; ++pos) {
    if (pos + delim_len > total) {
      break;
    }
    bool match = true;
    for (iree_host_size_t j = 0; j < delim_len; ++j) {
      const iree_host_size_t idx = pos + j;
      const uint8_t b = (idx < prev_len) ? prev[idx] : tok[idx - prev_len];
      if (b != delim[j]) {
        match = false;
        break;
      }
    }
    if (match) {
      const iree_host_size_t after = pos + delim_len;
      const iree_host_size_t rem = total - after;
      if (rem == 0) {
        return true;
      }
      if (rem == 1) {
        const uint8_t b0 =
            (after < prev_len) ? prev[after] : tok[after - prev_len];
        return b0 == ' ' || b0 == '\n';
      }
      if (rem == 2) {
        const uint8_t b0 =
            (after < prev_len) ? prev[after] : tok[after - prev_len];
        const uint8_t b1 = (after + 1 < prev_len) ? prev[after + 1]
                                                  : tok[after + 1 - prev_len];
        return b0 == '\n' && b1 == '\n';
      }
      return false;
    }
  }
  return true;
}

iree_status_t loom_serve_text_grammar_build_delimiter_mask(
    const loom_runtime_vocab_mask_cache_t* vocab_cache,
    int32_t model_vocab_size, int32_t eos_token, iree_string_view_t delim,
    iree_allocator_t host_allocator, uint32_t** out_mask) {
  *out_mask = NULL;
  if (!vocab_cache || !vocab_cache->supports_constrained_output ||
      model_vocab_size <= 0 || !delim.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid arguments for delimiter mask");
  }
  const iree_host_size_t mask_words =
      ((iree_host_size_t)model_vocab_size + 31u) / 32u;
  uint32_t* mask = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, mask_words * sizeof(uint32_t), (void**)&mask));
  memset(mask, 0, mask_words * sizeof(uint32_t));
  const uint32_t vocab_limit =
      (uint32_t)(vocab_cache->vocab_capacity <
                         (iree_host_size_t)model_vocab_size
                     ? vocab_cache->vocab_capacity
                     : (iree_host_size_t)model_vocab_size);
  for (uint32_t id = 0; id < vocab_limit; ++id) {
    if ((int32_t)id == eos_token ||
        (vocab_cache->excluded_bitmap[id >> 5] & (1u << (id & 31u))) != 0) {
      continue;
    }
    const uint32_t s = vocab_cache->offsets[id];
    const uint32_t len = vocab_cache->offsets[id + 1] - s;
    if (len == 0) {
      continue;
    }
    if (loom_grammar_delimiter_allows_slice(NULL, 0, vocab_cache->data + s, len,
                                            (const uint8_t*)delim.data,
                                            delim.size)) {
      loom_grammar_set_bit(mask, id);
    }
  }
  const iree_host_size_t rem = (iree_host_size_t)model_vocab_size & 31u;
  if (mask_words && rem) {
    mask[mask_words - 1] &= (1u << rem) - 1u;
  }
  *out_mask = mask;
  return iree_ok_status();
}

void loom_serve_text_grammar_patch_delimiter_mask(
    const loom_runtime_vocab_mask_cache_t* vocab_cache,
    int32_t model_vocab_size, int32_t eos_token, iree_string_view_t delim,
    iree_string_view_t response, bool is_first_token, uint32_t* out_mask) {
  if (!vocab_cache || !delim.size || model_vocab_size <= 0) {
    return;
  }
  const uint32_t vocab_limit =
      (uint32_t)(vocab_cache->vocab_capacity <
                         (iree_host_size_t)model_vocab_size
                     ? vocab_cache->vocab_capacity
                     : (iree_host_size_t)model_vocab_size);
  if (is_first_token && vocab_cache->position_sensitive) {
    for (iree_host_size_t k = 0; k < vocab_cache->first_token_diff_count; ++k) {
      const uint32_t id = vocab_cache->first_token_diff_ids[k];
      if (id >= vocab_limit || (int32_t)id == eos_token ||
          loom_runtime_vocab_mask_cache_is_byte_token(vocab_cache, id) ||
          (vocab_cache->excluded_bitmap[id >> 5] & (1u << (id & 31u))) != 0) {
        continue;
      }
      const iree_string_view_t first =
          iree_tokenizer_vocab_table_first_token_text(vocab_cache->tokenizer,
                                                      (int32_t)id);
      if (first.size > 0 && loom_grammar_delimiter_allows_slice(
                                NULL, 0, (const uint8_t*)first.data, first.size,
                                (const uint8_t*)delim.data, delim.size)) {
        loom_grammar_set_bit(out_mask, id);
      } else {
        loom_grammar_clear_bit(out_mask, id);
      }
    }
  }
  for (iree_host_size_t p = 1; p < delim.size; ++p) {
    if (response.size < p) {
      continue;
    }
    const char* prev = response.data + response.size - p;
    if (memcmp(prev, delim.data, p) != 0) {
      continue;
    }
    const uint8_t expected_next = (uint8_t)delim.data[p];
    const uint32_t begin = vocab_cache->bucket_offsets[expected_next];
    const uint32_t end = vocab_cache->bucket_offsets[expected_next + 1];
    for (uint32_t idx = begin; idx < end; ++idx) {
      const uint32_t id = vocab_cache->bucket_token_ids[idx];
      if (id >= vocab_limit || (int32_t)id == eos_token) {
        continue;
      }
      const uint32_t s = vocab_cache->offsets[id];
      const uint32_t len = vocab_cache->offsets[id + 1] - s;
      if (!loom_grammar_delimiter_allows_slice(
              (const uint8_t*)prev, p, vocab_cache->data + s, len,
              (const uint8_t*)delim.data, delim.size)) {
        loom_grammar_clear_bit(out_mask, id);
      }
    }
  }
}

void loom_grammar_patch_first_tokens(const loom_serve_text_grammar_t* base,
                                     loom_grammar_token_accept_fn_t accepts,
                                     const void* state, uint32_t* out_mask) {
  const loom_runtime_vocab_mask_cache_t* cache = base->vocab_cache;
  if (!cache->position_sensitive) {
    return;
  }
  const uint32_t vocab_limit =
      (uint32_t)(cache->vocab_capacity <
                         (iree_host_size_t)base->model_vocab_size
                     ? cache->vocab_capacity
                     : (iree_host_size_t)base->model_vocab_size);
  const uint32_t* diff_ids = cache->first_token_diff_ids;
  const iree_host_size_t diff_count = cache->first_token_diff_count;
  for (iree_host_size_t k = 0; k < diff_count; ++k) {
    const uint32_t id = diff_ids[k];
    if (id >= vocab_limit ||
        loom_runtime_vocab_mask_cache_is_byte_token(cache, id)) {
      continue;
    }
    const iree_string_view_t first =
        iree_tokenizer_vocab_table_first_token_text(cache->tokenizer,
                                                    (int32_t)id);
    if (accepts(state, (const uint8_t*)first.data, first.size, false)) {
      loom_grammar_set_bit(out_mask, id);
    } else {
      loom_grammar_clear_bit(out_mask, id);
    }
  }
}
