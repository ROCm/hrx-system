// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <stdio.h>
#include <string.h>

#include "loom/serve/service/text/grammar_internal.h"

typedef enum loom_json_mode_e {
  LOOM_JSON_MODE_ROOT_BEFORE_VALUE = 0,
  LOOM_JSON_MODE_ROOT_DONE,
  LOOM_JSON_MODE_OBJ_EXPECT_KEY_OR_END,
  LOOM_JSON_MODE_OBJ_EXPECT_KEY_ONLY,
  LOOM_JSON_MODE_OBJ_AFTER_KEY,
  LOOM_JSON_MODE_VALUE_START,
  LOOM_JSON_MODE_ARR_FIRST_OR_END,
  LOOM_JSON_MODE_AFTER_VALUE,
  LOOM_JSON_MODE_STRING_BODY,
  LOOM_JSON_MODE_STRING_ESCAPE,
  LOOM_JSON_MODE_STRING_U1,
  LOOM_JSON_MODE_STRING_U2,
  LOOM_JSON_MODE_STRING_U3,
  LOOM_JSON_MODE_STRING_U4,
  LOOM_JSON_MODE_STRING_SURR_BS,
  LOOM_JSON_MODE_STRING_SURR_U,
  LOOM_JSON_MODE_NUM_SIGN,
  LOOM_JSON_MODE_NUM_ZERO,
  LOOM_JSON_MODE_NUM_INT,
  LOOM_JSON_MODE_NUM_DOT,
  LOOM_JSON_MODE_NUM_FRAC,
  LOOM_JSON_MODE_NUM_EXP_E,
  LOOM_JSON_MODE_NUM_EXP_SIGN,
  LOOM_JSON_MODE_NUM_EXP_DIGITS,
  LOOM_JSON_MODE_LITERAL_TRUE_1,
  LOOM_JSON_MODE_LITERAL_TRUE_2,
  LOOM_JSON_MODE_LITERAL_TRUE_3,
  LOOM_JSON_MODE_LITERAL_FALSE_1,
  LOOM_JSON_MODE_LITERAL_FALSE_2,
  LOOM_JSON_MODE_LITERAL_FALSE_3,
  LOOM_JSON_MODE_LITERAL_FALSE_4,
  LOOM_JSON_MODE_LITERAL_NULL_1,
  LOOM_JSON_MODE_LITERAL_NULL_2,
  LOOM_JSON_MODE_LITERAL_NULL_3,
} loom_json_mode_t;

_Static_assert(LOOM_JSON_MODE_STRING_ESCAPE - LOOM_JSON_MODE_STRING_BODY ==
                   LOOM_JSON_STR_DFA_ESCAPE,
               "string escape mode offset must match json_string_dfa.h");
_Static_assert(LOOM_JSON_MODE_STRING_U1 - LOOM_JSON_MODE_STRING_BODY ==
                   LOOM_JSON_STR_DFA_U1,
               "string u1 mode offset must match json_string_dfa.h");
_Static_assert(LOOM_JSON_MODE_STRING_U2 - LOOM_JSON_MODE_STRING_BODY ==
                   LOOM_JSON_STR_DFA_U2,
               "string u2 mode offset must match json_string_dfa.h");
_Static_assert(LOOM_JSON_MODE_STRING_U3 - LOOM_JSON_MODE_STRING_BODY ==
                   LOOM_JSON_STR_DFA_U3,
               "string u3 mode offset must match json_string_dfa.h");
_Static_assert(LOOM_JSON_MODE_STRING_U4 - LOOM_JSON_MODE_STRING_BODY ==
                   LOOM_JSON_STR_DFA_U4,
               "string u4 mode offset must match json_string_dfa.h");
_Static_assert(LOOM_JSON_MODE_STRING_SURR_BS - LOOM_JSON_MODE_STRING_BODY ==
                   LOOM_JSON_STR_DFA_SURR_BS,
               "string surr_bs mode offset must match json_string_dfa.h");
_Static_assert(LOOM_JSON_MODE_STRING_SURR_U - LOOM_JSON_MODE_STRING_BODY ==
                   LOOM_JSON_STR_DFA_SURR_U,
               "string surr_u mode offset must match json_string_dfa.h");

// Compact zero-padded PDA snapshot used both as live state and as memo key.
typedef struct loom_json_object_state_t {
  uint64_t stack_is_array;
  uint16_t u16_accum;
  uint16_t reserved;
  uint8_t mode;
  uint8_t ws_phase;
  uint8_t ws_count;
  uint8_t num_count;
  uint8_t utf8_state;
  uint8_t in_object_key;
  uint8_t expect_low_surrogate;
  uint8_t depth;
  uint32_t padding;
} loom_json_object_state_t;

_Static_assert(sizeof(loom_json_object_state_t) == 24,
               "loom_json_object_state_t must have no implicit padding");

typedef struct loom_json_mask_slot_t {
  bool occupied;
  uint64_t last_use;
  loom_json_object_state_t key;
  uint32_t* mask;
} loom_json_mask_slot_t;

typedef struct loom_json_object_grammar_t {
  loom_serve_text_grammar_t base;
  loom_json_object_state_t state;
  uint64_t use_clock;
  loom_json_mask_slot_t memo[LOOM_SERVE_TEXT_GRAMMAR_MASK_CACHE_SLOTS];
} loom_json_object_grammar_t;

#define LOOM_JSON_MAX_NUM_DIGITS 32u

static inline bool loom_json_step_ws(loom_json_object_state_t* s, uint8_t b) {
  return loom_json_step_ws_fields(&s->ws_phase, &s->ws_count, b);
}

static inline void loom_json_reset_ws(loom_json_object_state_t* s) {
  s->ws_phase = LOOM_JSON_WS_NONE;
  s->ws_count = 0;
}

static inline void loom_json_pop_container(loom_json_object_state_t* s) {
  --s->depth;
  s->stack_is_array &= ~(1ull << s->depth);
  s->mode =
      s->depth == 0 ? LOOM_JSON_MODE_ROOT_DONE : LOOM_JSON_MODE_AFTER_VALUE;
  loom_json_reset_ws(s);
}

static bool loom_json_step_value_first_byte(loom_json_object_state_t* s,
                                            uint8_t b) {
  switch (b) {
    case '{':
      if (s->depth >= LOOM_SERVE_TEXT_GRAMMAR_MAX_DEPTH) {
        return false;
      }
      loom_json_reset_ws(s);
      s->stack_is_array &= ~(1ull << s->depth);
      ++s->depth;
      s->mode = LOOM_JSON_MODE_OBJ_EXPECT_KEY_OR_END;
      return true;
    case '[':
      if (s->depth >= LOOM_SERVE_TEXT_GRAMMAR_MAX_DEPTH) {
        return false;
      }
      loom_json_reset_ws(s);
      s->stack_is_array |= (1ull << s->depth);
      ++s->depth;
      s->mode = LOOM_JSON_MODE_ARR_FIRST_OR_END;
      return true;
    case '"':
      loom_json_reset_ws(s);
      s->in_object_key = 0;
      s->mode = LOOM_JSON_MODE_STRING_BODY;
      return true;
    case '-':
      loom_json_reset_ws(s);
      s->num_count = 0;
      s->mode = LOOM_JSON_MODE_NUM_SIGN;
      return true;
    case '0':
      loom_json_reset_ws(s);
      s->num_count = 1;
      s->mode = LOOM_JSON_MODE_NUM_ZERO;
      return true;
    case '1':
    case '2':
    case '3':
    case '4':
    case '5':
    case '6':
    case '7':
    case '8':
    case '9':
      loom_json_reset_ws(s);
      s->num_count = 1;
      s->mode = LOOM_JSON_MODE_NUM_INT;
      return true;
    case 't':
      loom_json_reset_ws(s);
      s->mode = LOOM_JSON_MODE_LITERAL_TRUE_1;
      return true;
    case 'f':
      loom_json_reset_ws(s);
      s->mode = LOOM_JSON_MODE_LITERAL_FALSE_1;
      return true;
    case 'n':
      loom_json_reset_ws(s);
      s->mode = LOOM_JSON_MODE_LITERAL_NULL_1;
      return true;
    default:
      return false;
  }
}

static bool loom_json_step_byte(loom_json_object_state_t* s, uint8_t b) {
  if (s->utf8_state != LOOM_JSON_UTF8_ACCEPT) {
    const uint8_t next_utf8 = loom_json_utf8_step(s->utf8_state, b);
    if (next_utf8 == LOOM_JSON_UTF8_REJECT) {
      return false;
    }
    s->utf8_state = next_utf8;
    return true;
  }

  switch (s->mode) {
    case LOOM_JSON_MODE_ROOT_BEFORE_VALUE:
      if (loom_json_step_ws(s, b)) {
        return true;
      }
      if (b == '{') {
        return loom_json_step_value_first_byte(s, b);
      }
      return false;

    case LOOM_JSON_MODE_ROOT_DONE:
      return false;

    case LOOM_JSON_MODE_OBJ_EXPECT_KEY_OR_END:
      if (loom_json_step_ws(s, b)) {
        return true;
      }
      if (b == '}') {
        loom_json_pop_container(s);
        return true;
      }
      if (b == '"') {
        loom_json_reset_ws(s);
        s->in_object_key = 1;
        s->mode = LOOM_JSON_MODE_STRING_BODY;
        return true;
      }
      return false;

    case LOOM_JSON_MODE_OBJ_EXPECT_KEY_ONLY:
      if (loom_json_step_ws(s, b)) {
        return true;
      }
      if (b == '"') {
        loom_json_reset_ws(s);
        s->in_object_key = 1;
        s->mode = LOOM_JSON_MODE_STRING_BODY;
        return true;
      }
      return false;

    case LOOM_JSON_MODE_OBJ_AFTER_KEY:
      if (loom_json_step_ws(s, b)) {
        return true;
      }
      if (b == ':') {
        loom_json_reset_ws(s);
        s->mode = LOOM_JSON_MODE_VALUE_START;
        return true;
      }
      return false;

    case LOOM_JSON_MODE_VALUE_START:
      if (loom_json_step_ws(s, b)) {
        return true;
      }
      return loom_json_step_value_first_byte(s, b);

    case LOOM_JSON_MODE_ARR_FIRST_OR_END:
      if (loom_json_step_ws(s, b)) {
        return true;
      }
      if (b == ']') {
        loom_json_pop_container(s);
        return true;
      }
      return loom_json_step_value_first_byte(s, b);

    case LOOM_JSON_MODE_AFTER_VALUE: {
      if (loom_json_step_ws(s, b)) {
        return true;
      }
      const bool in_array =
          s->depth > 0 && ((s->stack_is_array >> (s->depth - 1)) & 1u) != 0;
      if (b == ',') {
        loom_json_reset_ws(s);
        s->mode = in_array ? LOOM_JSON_MODE_VALUE_START
                           : LOOM_JSON_MODE_OBJ_EXPECT_KEY_ONLY;
        return true;
      }
      if (in_array && b == ']') {
        loom_json_pop_container(s);
        return true;
      }
      if (!in_array && b == '}') {
        loom_json_pop_container(s);
        return true;
      }
      return false;
    }

    case LOOM_JSON_MODE_STRING_BODY:
    case LOOM_JSON_MODE_STRING_ESCAPE:
    case LOOM_JSON_MODE_STRING_U1:
    case LOOM_JSON_MODE_STRING_U2:
    case LOOM_JSON_MODE_STRING_U3:
    case LOOM_JSON_MODE_STRING_U4:
    case LOOM_JSON_MODE_STRING_SURR_BS:
    case LOOM_JSON_MODE_STRING_SURR_U: {
      loom_json_string_dfa_state_t str = {
          .u16_accum = s->u16_accum,
          .mode = (uint8_t)(s->mode - LOOM_JSON_MODE_STRING_BODY),
          .utf8_state = s->utf8_state,
          .expect_low_surrogate = s->expect_low_surrogate,
      };
      if (!loom_json_string_dfa_step(&str, b)) {
        return false;
      }
      s->u16_accum = str.u16_accum;
      s->utf8_state = str.utf8_state;
      s->expect_low_surrogate = str.expect_low_surrogate;
      if (str.mode == LOOM_JSON_STR_DFA_CLOSED) {
        if (s->in_object_key) {
          s->in_object_key = 0;
          s->mode = LOOM_JSON_MODE_OBJ_AFTER_KEY;
        } else {
          s->mode = s->depth == 0 ? LOOM_JSON_MODE_ROOT_DONE
                                  : LOOM_JSON_MODE_AFTER_VALUE;
        }
        loom_json_reset_ws(s);
      } else {
        s->mode = (uint8_t)(LOOM_JSON_MODE_STRING_BODY + str.mode);
      }
      return true;
    }

    case LOOM_JSON_MODE_NUM_SIGN:
      if (b == '0') {
        s->num_count = 1;
        s->mode = LOOM_JSON_MODE_NUM_ZERO;
        return true;
      }
      if (b >= '1' && b <= '9') {
        s->num_count = 1;
        s->mode = LOOM_JSON_MODE_NUM_INT;
        return true;
      }
      return false;

    case LOOM_JSON_MODE_NUM_ZERO:
      if (b == '.') {
        s->num_count = 0;
        s->mode = LOOM_JSON_MODE_NUM_DOT;
        return true;
      }
      if (b == 'e' || b == 'E') {
        s->num_count = 0;
        s->mode = LOOM_JSON_MODE_NUM_EXP_E;
        return true;
      }
      s->num_count = 0;
      s->mode =
          s->depth == 0 ? LOOM_JSON_MODE_ROOT_DONE : LOOM_JSON_MODE_AFTER_VALUE;
      loom_json_reset_ws(s);
      return loom_json_step_byte(s, b);

    case LOOM_JSON_MODE_NUM_INT:
      if (b >= '0' && b <= '9') {
        if (s->num_count >= LOOM_JSON_MAX_NUM_DIGITS) {
          return false;
        }
        ++s->num_count;
        return true;
      }
      if (b == '.') {
        s->num_count = 0;
        s->mode = LOOM_JSON_MODE_NUM_DOT;
        return true;
      }
      if (b == 'e' || b == 'E') {
        s->num_count = 0;
        s->mode = LOOM_JSON_MODE_NUM_EXP_E;
        return true;
      }
      s->num_count = 0;
      s->mode =
          s->depth == 0 ? LOOM_JSON_MODE_ROOT_DONE : LOOM_JSON_MODE_AFTER_VALUE;
      loom_json_reset_ws(s);
      return loom_json_step_byte(s, b);

    case LOOM_JSON_MODE_NUM_DOT:
      if (b >= '0' && b <= '9') {
        s->num_count = 1;
        s->mode = LOOM_JSON_MODE_NUM_FRAC;
        return true;
      }
      return false;

    case LOOM_JSON_MODE_NUM_FRAC:
      if (b >= '0' && b <= '9') {
        if (s->num_count >= LOOM_JSON_MAX_NUM_DIGITS) {
          return false;
        }
        ++s->num_count;
        return true;
      }
      if (b == 'e' || b == 'E') {
        s->num_count = 0;
        s->mode = LOOM_JSON_MODE_NUM_EXP_E;
        return true;
      }
      s->num_count = 0;
      s->mode =
          s->depth == 0 ? LOOM_JSON_MODE_ROOT_DONE : LOOM_JSON_MODE_AFTER_VALUE;
      loom_json_reset_ws(s);
      return loom_json_step_byte(s, b);

    case LOOM_JSON_MODE_NUM_EXP_E:
      if (b == '+' || b == '-') {
        s->num_count = 0;
        s->mode = LOOM_JSON_MODE_NUM_EXP_SIGN;
        return true;
      }
      if (b >= '0' && b <= '9') {
        s->num_count = 1;
        s->mode = LOOM_JSON_MODE_NUM_EXP_DIGITS;
        return true;
      }
      return false;

    case LOOM_JSON_MODE_NUM_EXP_SIGN:
      if (b >= '0' && b <= '9') {
        s->num_count = 1;
        s->mode = LOOM_JSON_MODE_NUM_EXP_DIGITS;
        return true;
      }
      return false;

    case LOOM_JSON_MODE_NUM_EXP_DIGITS:
      if (b >= '0' && b <= '9') {
        if (s->num_count >= 3) {
          return false;
        }
        ++s->num_count;
        return true;
      }
      s->num_count = 0;
      s->mode =
          s->depth == 0 ? LOOM_JSON_MODE_ROOT_DONE : LOOM_JSON_MODE_AFTER_VALUE;
      loom_json_reset_ws(s);
      return loom_json_step_byte(s, b);

    case LOOM_JSON_MODE_LITERAL_TRUE_1:
      if (b != 'r') {
        return false;
      }
      s->mode = LOOM_JSON_MODE_LITERAL_TRUE_2;
      return true;
    case LOOM_JSON_MODE_LITERAL_TRUE_2:
      if (b != 'u') {
        return false;
      }
      s->mode = LOOM_JSON_MODE_LITERAL_TRUE_3;
      return true;
    case LOOM_JSON_MODE_LITERAL_TRUE_3:
      if (b != 'e') {
        return false;
      }
      s->mode =
          s->depth == 0 ? LOOM_JSON_MODE_ROOT_DONE : LOOM_JSON_MODE_AFTER_VALUE;
      loom_json_reset_ws(s);
      return true;

    case LOOM_JSON_MODE_LITERAL_FALSE_1:
      if (b != 'a') {
        return false;
      }
      s->mode = LOOM_JSON_MODE_LITERAL_FALSE_2;
      return true;
    case LOOM_JSON_MODE_LITERAL_FALSE_2:
      if (b != 'l') {
        return false;
      }
      s->mode = LOOM_JSON_MODE_LITERAL_FALSE_3;
      return true;
    case LOOM_JSON_MODE_LITERAL_FALSE_3:
      if (b != 's') {
        return false;
      }
      s->mode = LOOM_JSON_MODE_LITERAL_FALSE_4;
      return true;
    case LOOM_JSON_MODE_LITERAL_FALSE_4:
      if (b != 'e') {
        return false;
      }
      s->mode =
          s->depth == 0 ? LOOM_JSON_MODE_ROOT_DONE : LOOM_JSON_MODE_AFTER_VALUE;
      loom_json_reset_ws(s);
      return true;

    case LOOM_JSON_MODE_LITERAL_NULL_1:
      if (b != 'u') {
        return false;
      }
      s->mode = LOOM_JSON_MODE_LITERAL_NULL_2;
      return true;
    case LOOM_JSON_MODE_LITERAL_NULL_2:
      if (b != 'l') {
        return false;
      }
      s->mode = LOOM_JSON_MODE_LITERAL_NULL_3;
      return true;
    case LOOM_JSON_MODE_LITERAL_NULL_3:
      if (b != 'l') {
        return false;
      }
      s->mode =
          s->depth == 0 ? LOOM_JSON_MODE_ROOT_DONE : LOOM_JSON_MODE_AFTER_VALUE;
      loom_json_reset_ws(s);
      return true;

    default:
      return false;
  }
}

static bool loom_json_step_token_bytes(const loom_json_object_state_t* initial,
                                       const uint8_t* bytes,
                                       iree_host_size_t length,
                                       bool is_byte_token,
                                       loom_json_object_state_t* out_state) {
  if (length == 0) {
    return false;
  }
  if (initial->utf8_state != LOOM_JSON_UTF8_ACCEPT && !is_byte_token) {
    return false;
  }
  loom_json_object_state_t state = *initial;
  for (iree_host_size_t i = 0; i < length; ++i) {
    if (!loom_json_step_byte(&state, bytes[i])) {
      return false;
    }
  }
  if (state.utf8_state != LOOM_JSON_UTF8_ACCEPT && !is_byte_token) {
    return false;
  }
  if (out_state) {
    *out_state = state;
  }
  return true;
}

static inline void loom_json_set_bit(uint32_t* bitmap, uint32_t bit) {
  bitmap[bit >> 5] |= (1u << (bit & 31u));
}

static inline void loom_json_clear_bit(uint32_t* bitmap, uint32_t bit) {
  bitmap[bit >> 5] &= ~(1u << (bit & 31u));
}

static inline bool loom_json_ws_kind_matches(uint8_t kind, uint8_t ws_phase,
                                             uint8_t ws_count) {
  switch (ws_phase) {
    case LOOM_JSON_WS_NONE:
      return (kind & LOOM_VOCAB_WS_FROM_NONE) != 0;
    case LOOM_JSON_WS_NL1:
      return (kind & LOOM_VOCAB_WS_FROM_NL1) != 0;
    case LOOM_JSON_WS_INDENT: {
      const uint8_t indent = loom_runtime_vocab_ws_indent_len(kind);
      return indent != LOOM_VOCAB_WS_INDENT_INVALID &&
             (uint32_t)ws_count + indent <= LOOM_JSON_MAX_WS_INDENT;
    }
    default:
      return false;
  }
}

static loom_json_object_state_t loom_json_normalize_memo_key(
    const loom_runtime_vocab_mask_cache_t* cache,
    const loom_json_object_state_t* s) {
  loom_json_object_state_t key = *s;
  key.reserved = 0;
  key.padding = 0;
  if (key.depth < 64u) {
    key.stack_is_array &= key.depth ? ((1ull << key.depth) - 1ull) : 0ull;
  }
  if (key.mode < LOOM_JSON_MODE_STRING_U1 ||
      key.mode > LOOM_JSON_MODE_STRING_SURR_U) {
    key.u16_accum = 0;
    key.expect_low_surrogate = 0;
  }
  if (key.ws_phase == LOOM_JSON_WS_INDENT) {
    const uint32_t max_ws =
        iree_min(LOOM_JSON_MAX_WS_INDENT, cache->max_ws_bytes_in_token);
    if (key.ws_count <= LOOM_JSON_MAX_WS_INDENT - max_ws) {
      key.ws_count = 0;
    }
  }
  if (key.mode == LOOM_JSON_MODE_NUM_INT ||
      key.mode == LOOM_JSON_MODE_NUM_FRAC) {
    const uint32_t max_d = iree_min(LOOM_JSON_MAX_NUM_DIGITS - 1u,
                                    cache->max_ascii_digits_in_token);
    if (key.num_count >= 1u &&
        key.num_count <= LOOM_JSON_MAX_NUM_DIGITS - max_d) {
      key.num_count = 1u;
    }
  } else if (key.mode == LOOM_JSON_MODE_NUM_EXP_DIGITS) {
    const uint32_t max_d = iree_min(2u, cache->max_ascii_digits_in_token);
    if (key.num_count >= 1u && key.num_count <= 3u - max_d) {
      key.num_count = 1u;
    }
  }
  return key;
}

static void loom_json_compute_uncached(loom_json_object_grammar_t* g,
                                       bool is_first_token,
                                       uint32_t* out_mask) {
  const loom_runtime_vocab_mask_cache_t* cache = g->base.vocab_cache;
  const iree_host_size_t mask_words = g->base.mask_words;
  const uint32_t vocab_limit = (uint32_t)g->base.model_vocab_size;
  const iree_host_size_t copy_words = iree_min(cache->vocab_words, mask_words);

  if (g->state.mode == LOOM_JSON_MODE_ROOT_DONE) {
    memset(out_mask, 0, mask_words * sizeof(uint32_t));
    return;
  }

  if (!is_first_token && g->state.mode == LOOM_JSON_MODE_STRING_BODY &&
      g->state.utf8_state == LOOM_JSON_UTF8_ACCEPT) {
    for (iree_host_size_t w = 0; w < copy_words; ++w) {
      out_mask[w] =
          cache->mask_string_safe_utf8[w] | cache->mask_string_close_exact[w];
    }
    if (mask_words > copy_words) {
      memset(out_mask + copy_words, 0,
             (mask_words - copy_words) * sizeof(uint32_t));
    }
    const uint32_t* offsets = cache->offsets;
    const uint8_t* data = cache->data;
    for (iree_host_size_t k = 0; k < cache->string_stay_count; ++k) {
      const uint32_t id = cache->string_stay_ids[k];
      if (id >= vocab_limit) {
        continue;
      }
      const uint32_t start = offsets[id];
      const iree_host_size_t len = offsets[id + 1] - start;
      const bool is_byte =
          loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
      if (loom_json_step_token_bytes(&g->state, data + start, len, is_byte,
                                     NULL)) {
        loom_json_set_bit(out_mask, id);
      }
    }
    // State immediately after closing '"' of the current string.
    loom_json_object_state_t closed = g->state;
    loom_json_reset_ws(&closed);
    if (g->state.in_object_key) {
      closed.in_object_key = 0;
      closed.mode = LOOM_JSON_MODE_OBJ_AFTER_KEY;
    } else {
      closed.mode = g->state.depth == 0 ? LOOM_JSON_MODE_ROOT_DONE
                                        : LOOM_JSON_MODE_AFTER_VALUE;
    }
    const loom_runtime_vocab_boundary_token_t* trailing =
        g->state.in_object_key ? cache->string_close_colon
                               : cache->string_close_other;
    const iree_host_size_t trailing_count =
        g->state.in_object_key ? cache->string_close_colon_count
                               : cache->string_close_other_count;
    for (iree_host_size_t k = 0; k < trailing_count; ++k) {
      const uint32_t id = trailing[k].token_id;
      if (id >= vocab_limit) {
        continue;
      }
      const uint32_t start = offsets[id] + trailing[k].post_quote_offset;
      const uint32_t end = offsets[id + 1];
      const bool is_byte =
          loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
      if (loom_json_step_token_bytes(&closed, data + start, end - start,
                                     is_byte, NULL)) {
        loom_json_set_bit(out_mask, id);
      }
    }
    for (iree_host_size_t k = 0; k < cache->string_close_ws_count; ++k) {
      const uint32_t id = cache->string_close_ws[k].token_id;
      if (id >= vocab_limit) {
        continue;
      }
      const uint32_t start =
          offsets[id] + cache->string_close_ws[k].post_quote_offset;
      const uint32_t end = offsets[id + 1];
      const bool is_byte =
          loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
      if (loom_json_step_token_bytes(&closed, data + start, end - start,
                                     is_byte, NULL)) {
        loom_json_set_bit(out_mask, id);
      }
    }
    return;
  }

  memset(out_mask, 0, mask_words * sizeof(uint32_t));

  uint8_t allowed_first[256] = {0};
  for (uint32_t b = 0; b < 256; ++b) {
    loom_json_object_state_t probe = g->state;
    if (loom_json_step_byte(&probe, (uint8_t)b)) {
      allowed_first[b] = 1;
    }
  }

  const uint32_t* offsets = cache->offsets;
  const uint8_t* data = cache->data;
  const uint32_t* bucket_ids = cache->bucket_token_ids;
  const bool use_ws_subbuckets =
      allowed_first[' '] && g->state.mode != LOOM_JSON_MODE_STRING_BODY;
  for (uint32_t b = 0; b < 256; ++b) {
    if (!allowed_first[b]) {
      continue;
    }
    if (use_ws_subbuckets && (b == ' ' || b == '\t' || b == '\n')) {
      continue;
    }
    const uint32_t begin = cache->bucket_offsets[b];
    const uint32_t end = cache->bucket_offsets[b + 1];
    for (uint32_t idx = begin; idx < end; ++idx) {
      const uint32_t id = bucket_ids[idx];
      if (id >= vocab_limit) {
        continue;
      }
      const uint32_t start = offsets[id];
      const iree_host_size_t len = offsets[id + 1] - start;
      const bool is_byte =
          loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
      if (loom_json_step_token_bytes(&g->state, data + start, len, is_byte,
                                     NULL)) {
        loom_json_set_bit(out_mask, id);
      }
    }
  }
  if (use_ws_subbuckets) {
    const bool num_terminates =
        (g->state.mode == LOOM_JSON_MODE_NUM_ZERO ||
         g->state.mode == LOOM_JSON_MODE_NUM_INT ||
         g->state.mode == LOOM_JSON_MODE_NUM_FRAC ||
         g->state.mode == LOOM_JSON_MODE_NUM_EXP_DIGITS);
    const uint8_t eff_ws_phase =
        num_terminates ? LOOM_JSON_WS_NONE : g->state.ws_phase;
    const uint8_t eff_ws_count = num_terminates ? 0 : g->state.ws_count;
    for (iree_host_size_t k = 0; k < cache->ws_pure_count; ++k) {
      if (!loom_json_ws_kind_matches(cache->ws_pure_kinds[k], eff_ws_phase,
                                     eff_ws_count)) {
        continue;
      }
      const uint32_t id = cache->ws_pure_token_ids[k];
      if (id < vocab_limit) {
        loom_json_set_bit(out_mask, id);
      }
    }
    loom_json_object_state_t probe_ws = g->state;
    loom_json_step_byte(&probe_ws, ' ');
    for (uint32_t b2 = 0; b2 < 256; ++b2) {
      if (b2 == ' ' || b2 == '\t' || b2 == '\n') {
        continue;
      }
      loom_json_object_state_t probe2 = probe_ws;
      if (!loom_json_step_byte(&probe2, (uint8_t)b2)) {
        continue;
      }
      const uint32_t begin = cache->ws_lead_offsets[b2];
      const uint32_t end = cache->ws_lead_offsets[b2 + 1];
      for (uint32_t idx = begin; idx < end; ++idx) {
        if (!loom_json_ws_kind_matches(cache->ws_lead_kinds[idx], eff_ws_phase,
                                       eff_ws_count)) {
          continue;
        }
        const uint32_t id = cache->ws_lead_token_ids[idx];
        if (id >= vocab_limit) {
          continue;
        }
        const uint32_t start = offsets[id];
        const iree_host_size_t len = offsets[id + 1] - start;
        const bool is_byte =
            loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
        if (loom_json_step_token_bytes(&g->state, data + start, len, is_byte,
                                       NULL)) {
          loom_json_set_bit(out_mask, id);
        }
      }
    }
  }

  if (is_first_token && cache->position_sensitive) {
    const uint32_t* diff_ids = cache->first_token_diff_ids;
    const iree_host_size_t diff_count = cache->first_token_diff_count;
    for (iree_host_size_t k = 0; k < diff_count; ++k) {
      const uint32_t id = diff_ids[k];
      if (id >= vocab_limit) {
        continue;
      }
      const bool is_byte =
          loom_runtime_vocab_mask_cache_is_byte_token(cache, id);
      if (is_byte) {
        continue;
      }
      const iree_string_view_t first =
          iree_tokenizer_vocab_table_first_token_text(cache->tokenizer,
                                                      (int32_t)id);
      if (loom_json_step_token_bytes(&g->state, (const uint8_t*)first.data,
                                     first.size, false, NULL)) {
        loom_json_set_bit(out_mask, id);
      } else {
        loom_json_clear_bit(out_mask, id);
      }
    }
  }
}

static void loom_json_object_fill_mask(loom_serve_text_grammar_t* base,
                                       uint32_t* out_mask) {
  loom_json_object_grammar_t* g = (loom_json_object_grammar_t*)base;
  const iree_host_size_t mask_bytes = base->mask_words * sizeof(uint32_t);
  if (base->is_first_token && base->vocab_cache->position_sensitive) {
    loom_json_compute_uncached(g, true, out_mask);
    return;
  }
  // Skip memoization on the fast STRING_BODY bitwise path so streaming string
  // tokens do not evict structural states from the 16-slot ring.
  if (g->state.mode == LOOM_JSON_MODE_STRING_BODY &&
      g->state.utf8_state == LOOM_JSON_UTF8_ACCEPT) {
    loom_json_compute_uncached(g, false, out_mask);
    return;
  }
  const loom_json_object_state_t key =
      loom_json_normalize_memo_key(base->vocab_cache, &g->state);
  const uint64_t hash =
      loom_grammar_fnv1a_append(LOOM_GRAMMAR_FNV1A_OFFSET, &key, sizeof(key));
  const iree_host_size_t home =
      (iree_host_size_t)(hash &
                         (LOOM_SERVE_TEXT_GRAMMAR_MASK_CACHE_SLOTS - 1u));
  if (g->memo[home].occupied &&
      memcmp(&g->memo[home].key, &key, sizeof(key)) == 0) {
    g->memo[home].last_use = ++g->use_clock;
    memcpy(out_mask, g->memo[home].mask, mask_bytes);
    return;
  }
  // Probe the remaining cache slots, then compute and evict the LRU slot.
  for (iree_host_size_t i = 0; i < LOOM_SERVE_TEXT_GRAMMAR_MASK_CACHE_SLOTS;
       ++i) {
    if (g->memo[i].occupied &&
        memcmp(&g->memo[i].key, &key, sizeof(key)) == 0) {
      g->memo[i].last_use = ++g->use_clock;
      memcpy(out_mask, g->memo[i].mask, mask_bytes);
      return;
    }
  }
  loom_json_compute_uncached(g, false, out_mask);
  iree_host_size_t victim = home;
  if (g->memo[victim].occupied) {
    uint64_t oldest = g->memo[0].last_use;
    victim = 0;
    for (iree_host_size_t i = 0; i < LOOM_SERVE_TEXT_GRAMMAR_MASK_CACHE_SLOTS;
         ++i) {
      if (!g->memo[i].occupied) {
        victim = i;
        break;
      }
      if (g->memo[i].last_use < oldest) {
        oldest = g->memo[i].last_use;
        victim = i;
      }
    }
  }
  if (!g->memo[victim].mask) {
    iree_status_t alloc_status = iree_allocator_malloc(
        base->host_allocator, mask_bytes, (void**)&g->memo[victim].mask);
    if (!iree_status_is_ok(alloc_status)) {
      iree_status_ignore(alloc_status);
      return;
    }
  }
  g->memo[victim].occupied = true;
  g->memo[victim].last_use = ++g->use_clock;
  g->memo[victim].key = key;
  memcpy(g->memo[victim].mask, out_mask, mask_bytes);
}

static bool loom_json_object_allows_eos(const loom_serve_text_grammar_t* base) {
  const loom_json_object_grammar_t* g = (const loom_json_object_grammar_t*)base;
  return g->state.utf8_state == LOOM_JSON_UTF8_ACCEPT &&
         g->state.mode == LOOM_JSON_MODE_ROOT_DONE && g->state.depth == 0;
}

static iree_status_t loom_json_object_step_bytes(
    loom_serve_text_grammar_t* base, iree_string_view_t bytes,
    bool is_byte_token) {
  loom_json_object_grammar_t* g = (loom_json_object_grammar_t*)base;
  loom_json_object_state_t next = g->state;
  if (!loom_json_step_token_bytes(&g->state, (const uint8_t*)bytes.data,
                                  bytes.size, is_byte_token, &next)) {
    return iree_make_status(
        IREE_STATUS_INTERNAL,
        "generated bytes violated json_object grammar at mode=%u depth=%u",
        (unsigned)g->state.mode, (unsigned)g->state.depth);
  }
  g->state = next;
  return iree_ok_status();
}

static bool loom_json_object_accepts_bytes(
    const loom_serve_text_grammar_t* base, iree_string_view_t bytes,
    bool is_byte_token) {
  const loom_json_object_grammar_t* g = (const loom_json_object_grammar_t*)base;
  return loom_json_step_token_bytes(&g->state, (const uint8_t*)bytes.data,
                                    bytes.size, is_byte_token, NULL);
}

static void loom_json_object_format_state(const loom_serve_text_grammar_t* base,
                                          char* buffer,
                                          iree_host_size_t capacity) {
  const loom_json_object_grammar_t* g = (const loom_json_object_grammar_t*)base;
  snprintf(buffer, (size_t)capacity,
           "json_object(mode=%u depth=%u utf8=%u key=%u surr=%u ws=%u/%u)",
           (unsigned)g->state.mode, (unsigned)g->state.depth,
           (unsigned)g->state.utf8_state, (unsigned)g->state.in_object_key,
           (unsigned)g->state.expect_low_surrogate, (unsigned)g->state.ws_phase,
           (unsigned)g->state.ws_count);
}

static void loom_json_object_destroy(loom_serve_text_grammar_t* base) {
  loom_json_object_grammar_t* g = (loom_json_object_grammar_t*)base;
  for (iree_host_size_t i = 0; i < LOOM_SERVE_TEXT_GRAMMAR_MASK_CACHE_SLOTS;
       ++i) {
    iree_allocator_free(base->host_allocator, g->memo[i].mask);
    g->memo[i].mask = NULL;
  }
}

static const loom_serve_text_grammar_vtable_t loom_json_object_vtable = {
    .destroy = loom_json_object_destroy,
    .fill_mask = loom_json_object_fill_mask,
    .step_bytes = loom_json_object_step_bytes,
    .accepts_bytes = loom_json_object_accepts_bytes,
    .allows_eos = loom_json_object_allows_eos,
    .format_state = loom_json_object_format_state,
};

iree_status_t loom_serve_text_grammar_create_json_object(
    const loom_runtime_vocab_mask_cache_t* vocab_cache,
    int32_t model_vocab_size, int32_t eos_token,
    iree_allocator_t host_allocator, loom_serve_text_grammar_t** out_grammar) {
  *out_grammar = NULL;
  if (!loom_runtime_vocab_mask_cache_supports_constrained(vocab_cache) ||
      model_vocab_size <= 0 || eos_token < 0 || eos_token >= model_vocab_size) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "tokenizer or model does not support constrained output");
  }
  const iree_host_size_t mask_words =
      ((iree_host_size_t)model_vocab_size + 31u) / 32u;
  iree_host_size_t mask_bytes = 0;
  if (!iree_host_size_checked_mul(mask_words, sizeof(uint32_t), &mask_bytes)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "grammar mask size overflow");
  }
  loom_json_object_grammar_t* g = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*g), (void**)&g));
  memset(g, 0, sizeof(*g));
  g->base.vtable = &loom_json_object_vtable;
  g->base.host_allocator = host_allocator;
  g->base.vocab_cache = vocab_cache;
  g->base.model_vocab_size = model_vocab_size;
  g->base.eos_token = eos_token;
  g->base.mask_words = mask_words;
  g->base.is_first_token = true;
  g->base.accepted_byte_count = 0;
  g->base.accepted_hash = LOOM_GRAMMAR_FNV1A_OFFSET;
  g->state.mode = LOOM_JSON_MODE_ROOT_BEFORE_VALUE;

  iree_status_t status = iree_allocator_malloc(host_allocator, mask_bytes,
                                               (void**)&g->base.active_mask);
  if (!iree_status_is_ok(status)) {
    loom_serve_text_grammar_free(&g->base);
    return status;
  }
  memset(g->base.active_mask, 0, mask_bytes);
  *out_grammar = &g->base;
  return iree_ok_status();
}
