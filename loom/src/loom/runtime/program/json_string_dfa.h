// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_PROGRAM_JSON_STRING_DFA_H_
#define LOOM_RUNTIME_PROGRAM_JSON_STRING_DFA_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// 8-state RFC 3629 UTF-8 validator DFA shared across vocab cache classification
// and constrained-decoding runtime grammars.
typedef enum loom_json_utf8_state_e {
  LOOM_JSON_UTF8_ACCEPT = 0,
  LOOM_JSON_UTF8_EXP1_ANY = 1,  // 0x80..0xBF -> ACCEPT
  LOOM_JSON_UTF8_EXP2_ANY = 2,  // 0x80..0xBF -> EXP1_ANY
  LOOM_JSON_UTF8_EXP2_E0 = 3,   // 0xA0..0xBF -> EXP1_ANY
  LOOM_JSON_UTF8_EXP2_ED = 4,   // 0x80..0x9F -> EXP1_ANY
  LOOM_JSON_UTF8_EXP3_ANY = 5,  // 0x80..0xBF -> EXP2_ANY
  LOOM_JSON_UTF8_EXP3_F0 = 6,   // 0x90..0xBF -> EXP2_ANY
  LOOM_JSON_UTF8_EXP3_F4 = 7,   // 0x80..0x8F -> EXP2_ANY
  LOOM_JSON_UTF8_REJECT = 255,
} loom_json_utf8_state_t;

static inline uint8_t loom_json_utf8_step(uint8_t state, uint8_t byte) {
  switch (state) {
    case LOOM_JSON_UTF8_ACCEPT:
      if (byte <= 0x7Fu) {
        return LOOM_JSON_UTF8_ACCEPT;
      }
      if (byte >= 0xC2u && byte <= 0xDFu) {
        return LOOM_JSON_UTF8_EXP1_ANY;
      }
      if (byte == 0xE0u) {
        return LOOM_JSON_UTF8_EXP2_E0;
      }
      if ((byte >= 0xE1u && byte <= 0xECu) ||
          (byte >= 0xEEu && byte <= 0xEFu)) {
        return LOOM_JSON_UTF8_EXP2_ANY;
      }
      if (byte == 0xEDu) {
        return LOOM_JSON_UTF8_EXP2_ED;
      }
      if (byte == 0xF0u) {
        return LOOM_JSON_UTF8_EXP3_F0;
      }
      if (byte >= 0xF1u && byte <= 0xF3u) {
        return LOOM_JSON_UTF8_EXP3_ANY;
      }
      if (byte == 0xF4u) {
        return LOOM_JSON_UTF8_EXP3_F4;
      }
      return LOOM_JSON_UTF8_REJECT;
    case LOOM_JSON_UTF8_EXP1_ANY:
      return (byte >= 0x80u && byte <= 0xBFu) ? LOOM_JSON_UTF8_ACCEPT
                                              : LOOM_JSON_UTF8_REJECT;
    case LOOM_JSON_UTF8_EXP2_ANY:
      return (byte >= 0x80u && byte <= 0xBFu) ? LOOM_JSON_UTF8_EXP1_ANY
                                              : LOOM_JSON_UTF8_REJECT;
    case LOOM_JSON_UTF8_EXP2_E0:
      return (byte >= 0xA0u && byte <= 0xBFu) ? LOOM_JSON_UTF8_EXP1_ANY
                                              : LOOM_JSON_UTF8_REJECT;
    case LOOM_JSON_UTF8_EXP2_ED:
      return (byte >= 0x80u && byte <= 0x9Fu) ? LOOM_JSON_UTF8_EXP1_ANY
                                              : LOOM_JSON_UTF8_REJECT;
    case LOOM_JSON_UTF8_EXP3_ANY:
      return (byte >= 0x80u && byte <= 0xBFu) ? LOOM_JSON_UTF8_EXP2_ANY
                                              : LOOM_JSON_UTF8_REJECT;
    case LOOM_JSON_UTF8_EXP3_F0:
      return (byte >= 0x90u && byte <= 0xBFu) ? LOOM_JSON_UTF8_EXP2_ANY
                                              : LOOM_JSON_UTF8_REJECT;
    case LOOM_JSON_UTF8_EXP3_F4:
      return (byte >= 0x80u && byte <= 0x8Fu) ? LOOM_JSON_UTF8_EXP2_ANY
                                              : LOOM_JSON_UTF8_REJECT;
    default:
      return LOOM_JSON_UTF8_REJECT;
  }
}

static inline bool loom_json_hex_digit(uint8_t b, uint16_t* out_val) {
  if (b >= '0' && b <= '9') {
    *out_val = (uint16_t)(b - '0');
    return true;
  }
  if (b >= 'a' && b <= 'f') {
    *out_val = (uint16_t)(10 + (b - 'a'));
    return true;
  }
  if (b >= 'A' && b <= 'F') {
    *out_val = (uint16_t)(10 + (b - 'A'));
    return true;
  }
  return false;
}

// RFC 8259 string body + escape + UTF-16 surrogate pair DFA states.
typedef enum loom_json_string_dfa_mode_e {
  LOOM_JSON_STR_DFA_BODY = 0,
  LOOM_JSON_STR_DFA_ESCAPE,
  LOOM_JSON_STR_DFA_U1,
  LOOM_JSON_STR_DFA_U2,
  LOOM_JSON_STR_DFA_U3,
  LOOM_JSON_STR_DFA_U4,
  LOOM_JSON_STR_DFA_SURR_BS,
  LOOM_JSON_STR_DFA_SURR_U,
  LOOM_JSON_STR_DFA_CLOSED,
} loom_json_string_dfa_mode_t;

typedef struct loom_json_string_dfa_state_t {
  uint16_t u16_accum;
  uint8_t mode;
  uint8_t utf8_state;
  uint8_t expect_low_surrogate;
} loom_json_string_dfa_state_t;

// Advances one byte through RFC 8259 string syntax (unescaped bytes >= 0x20,
// including DEL 0x7F per RFC 8259 Section 7, plus standard escapes and paired
// \uD800..\uDBFF \uDC00..\uDFFF surrogates). Sets mode =
// LOOM_JSON_STR_DFA_CLOSED upon consuming an unescaped closing '"'.
static inline bool loom_json_string_dfa_step(loom_json_string_dfa_state_t* st,
                                             uint8_t b) {
  if (st->utf8_state != LOOM_JSON_UTF8_ACCEPT) {
    const uint8_t next_utf8 = loom_json_utf8_step(st->utf8_state, b);
    if (next_utf8 == LOOM_JSON_UTF8_REJECT) {
      return false;
    }
    st->utf8_state = next_utf8;
    return true;
  }

  switch (st->mode) {
    case LOOM_JSON_STR_DFA_BODY:
      if (b < 0x20u) {
        return false;
      }
      if (b == '"') {
        st->mode = LOOM_JSON_STR_DFA_CLOSED;
        return true;
      }
      if (b == '\\') {
        st->mode = LOOM_JSON_STR_DFA_ESCAPE;
        return true;
      }
      if (b >= 0x80u) {
        const uint8_t next_utf8 = loom_json_utf8_step(LOOM_JSON_UTF8_ACCEPT, b);
        if (next_utf8 == LOOM_JSON_UTF8_REJECT) {
          return false;
        }
        st->utf8_state = next_utf8;
      }
      return true;

    case LOOM_JSON_STR_DFA_ESCAPE:
      switch (b) {
        case '"':
        case '\\':
        case '/':
        case 'b':
        case 'f':
        case 'n':
        case 'r':
        case 't':
          st->mode = LOOM_JSON_STR_DFA_BODY;
          return true;
        case 'u':
          st->u16_accum = 0;
          st->expect_low_surrogate = 0;
          st->mode = LOOM_JSON_STR_DFA_U1;
          return true;
        default:
          return false;
      }

    case LOOM_JSON_STR_DFA_U1:
    case LOOM_JSON_STR_DFA_U2:
    case LOOM_JSON_STR_DFA_U3:
    case LOOM_JSON_STR_DFA_U4: {
      uint16_t hex = 0;
      if (!loom_json_hex_digit(b, &hex)) {
        return false;
      }
      st->u16_accum = (uint16_t)((st->u16_accum << 4) | hex);
      if (st->mode < LOOM_JSON_STR_DFA_U4) {
        ++st->mode;
        return true;
      }
      if (st->expect_low_surrogate) {
        if (st->u16_accum < 0xDC00u || st->u16_accum > 0xDFFFu) {
          return false;
        }
        st->expect_low_surrogate = 0;
        st->u16_accum = 0;
        st->mode = LOOM_JSON_STR_DFA_BODY;
        return true;
      }
      if (st->u16_accum >= 0xD800u && st->u16_accum <= 0xDBFFu) {
        st->u16_accum = 0;
        st->mode = LOOM_JSON_STR_DFA_SURR_BS;
        return true;
      }
      if (st->u16_accum >= 0xDC00u && st->u16_accum <= 0xDFFFu) {
        return false;
      }
      st->u16_accum = 0;
      st->mode = LOOM_JSON_STR_DFA_BODY;
      return true;
    }

    case LOOM_JSON_STR_DFA_SURR_BS:
      if (b != '\\') {
        return false;
      }
      st->mode = LOOM_JSON_STR_DFA_SURR_U;
      return true;

    case LOOM_JSON_STR_DFA_SURR_U:
      if (b != 'u') {
        return false;
      }
      st->u16_accum = 0;
      st->expect_low_surrogate = 1;
      st->mode = LOOM_JSON_STR_DFA_U1;
      return true;

    default:
      return false;
  }
}

// Bounded SPACE_RULE phases (`" " | "\n"{1,2} [ \t]{0,20}`) shared across
// vocabulary classification and constrained-decoding runtime grammars.
#define LOOM_JSON_MAX_WS_INDENT 20u

typedef enum loom_json_ws_phase_e {
  LOOM_JSON_WS_NONE = 0,
  LOOM_JSON_WS_DONE = 1,    // Single ASCII ' ' seen; no more WS allowed.
  LOOM_JSON_WS_NL1 = 2,     // Single '\n' seen; '\n' or indent allowed.
  LOOM_JSON_WS_INDENT = 3,  // 1-2 '\n' + ws_count in [0..20] of [ \t].
} loom_json_ws_phase_t;

static inline bool loom_json_step_ws_fields(uint8_t* ws_phase,
                                            uint8_t* ws_count, uint8_t b) {
  switch (*ws_phase) {
    case LOOM_JSON_WS_NONE:
      if (b == ' ') {
        *ws_phase = LOOM_JSON_WS_DONE;
        return true;
      }
      if (b == '\n') {
        *ws_phase = LOOM_JSON_WS_NL1;
        *ws_count = 0;
        return true;
      }
      return false;
    case LOOM_JSON_WS_NL1:
      if (b == '\n') {
        *ws_phase = LOOM_JSON_WS_INDENT;
        *ws_count = 0;
        return true;
      }
      if (b == ' ' || b == '\t') {
        *ws_phase = LOOM_JSON_WS_INDENT;
        *ws_count = 1;
        return true;
      }
      return false;
    case LOOM_JSON_WS_INDENT:
      if ((b == ' ' || b == '\t') && *ws_count < LOOM_JSON_MAX_WS_INDENT) {
        ++(*ws_count);
        return true;
      }
      return false;
    default:
      return false;
  }
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_PROGRAM_JSON_STRING_DFA_H_
