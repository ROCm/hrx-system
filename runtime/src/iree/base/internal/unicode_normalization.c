// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/internal/unicode_normalization.h"

#include <string.h>

#include "iree/base/internal/math.h"
#include "iree/base/internal/unicode.h"
#include "iree/base/internal/unicode_normalization_tables.h"

//===----------------------------------------------------------------------===//
// UAX #15 decomposition and composition data
//===----------------------------------------------------------------------===//

// The high byte of each expansion word is its canonical combining class.
// Backward composition includes a few starters as well as combining marks.
enum {
  IREE_UNICODE_SCALAR_MASK = (1u << 21) - 1,
  IREE_UNICODE_BACKWARD = 1u << 21,
  IREE_UNICODE_MORE = 1u << 22,
};

// Each offset has 14 index bits and selects a common expansion, one used
// only in the K forms, or a pair of alternatives. For example, the long s
// in the canonical expansion of U+1E9B is an ordinary s in the K forms.
enum {
  IREE_UNICODE_EXPANSION_INDEX = 0x3FFF,
  IREE_UNICODE_ALTERNATIVES = 0x4000,
  IREE_UNICODE_COMPATIBILITY_ONLY = 0x8000,
};

// Returns the index of the first fully decomposed word. Zero denotes a
// starter with no table mapping or backward composition. This skips whole
// pages of CJK text. Hangul syllables are handled arithmetically.
static uint16_t iree_unicode_expansion(uint32_t scalar, bool compatible) {
  uint32_t page = scalar >> 8;
  if (page >= IREE_ARRAYSIZE(iree_unicode_pages) || !iree_unicode_pages[page]) {
    return 0;
  }
  uint32_t group = (iree_unicode_pages[page] - 1) * 4 + ((scalar >> 6) & 3);
  uint64_t mask = iree_unicode_masks[group];
  uint64_t bit = UINT64_C(1) << (scalar & 63);
  if (!(mask & bit)) {
    return 0;
  }
  unsigned rank = iree_math_count_ones_u64(mask & (bit - 1));
  uint16_t offset = iree_unicode_offsets[iree_unicode_starts[group] + rank];
  if (offset & IREE_UNICODE_COMPATIBILITY_ONLY) {
    return compatible ? offset & IREE_UNICODE_EXPANSION_INDEX : 0;
  }
  if (offset & IREE_UNICODE_ALTERNATIVES) {
    return iree_unicode_alternatives[(offset & IREE_UNICODE_EXPANSION_INDEX) +
                                     compatible];
  }
  return offset;
}

// Hangul syllable arithmetic from Unicode section 3.12.
enum {
  IREE_HANGUL_S_BASE = 0xAC00,
  IREE_HANGUL_L_BASE = 0x1100,
  IREE_HANGUL_V_BASE = 0x1161,
  IREE_HANGUL_T_BASE = 0x11A7,
  IREE_HANGUL_L_COUNT = 19,
  IREE_HANGUL_V_COUNT = 21,
  IREE_HANGUL_T_COUNT = 28,
  IREE_HANGUL_N_COUNT = IREE_HANGUL_V_COUNT * IREE_HANGUL_T_COUNT,
  IREE_HANGUL_S_COUNT = IREE_HANGUL_L_COUNT * IREE_HANGUL_N_COUNT,
};

static iree_host_size_t iree_unicode_decompose_hangul(uint32_t syllable,
                                                      uint32_t* out_scalars) {
  uint32_t index = syllable - IREE_HANGUL_S_BASE;
  out_scalars[0] = IREE_HANGUL_L_BASE + index / IREE_HANGUL_N_COUNT;
  out_scalars[1] =
      IREE_HANGUL_V_BASE + (index % IREE_HANGUL_N_COUNT) / IREE_HANGUL_T_COUNT;
  uint32_t trailing = index % IREE_HANGUL_T_COUNT;
  if (!trailing) {
    return 2;
  }
  out_scalars[2] = IREE_HANGUL_T_BASE + trailing;
  return 3;
}

iree_unicode_decomposition_t iree_unicode_decompose(uint32_t scalar) {
  iree_unicode_decomposition_t result = {0};
  if (scalar - IREE_HANGUL_S_BASE < IREE_HANGUL_S_COUNT) {
    result.starter_count =
        (uint8_t)iree_unicode_decompose_hangul(scalar, result.starters);
    return result;
  }
  uint16_t offset = iree_unicode_expansion(scalar, /*compatible=*/false);
  if (!offset) {
    result.starters[0] = scalar;
    result.starter_count = 1;
    return result;
  }
  uint32_t symbol;
  do {
    symbol = iree_unicode_symbols[offset++];
    if (symbol >> 24) {
      ++result.mark_count;
    } else {
      result.starters[result.starter_count++] =
          symbol & IREE_UNICODE_SCALAR_MASK;
    }
  } while (symbol & IREE_UNICODE_MORE);
  if (result.mark_count) {
    result.first_mark = offset - result.mark_count;
  }
  return result;
}

uint32_t iree_unicode_mark_scalar(uint16_t mark) {
  return iree_unicode_symbols[mark] & IREE_UNICODE_SCALAR_MASK;
}

uint8_t iree_unicode_mark_class(uint16_t mark) {
  return (uint8_t)(iree_unicode_symbols[mark] >> 24);
}

void iree_unicode_insert_mark(uint16_t mark, uint16_t* marks, uint8_t count) {
  uint8_t combining_class = iree_unicode_mark_class(mark);
  uint8_t i = count;
  while (i && iree_unicode_mark_class(marks[i - 1]) > combining_class) {
    marks[i] = marks[i - 1];
    --i;
  }
  marks[i] = mark;
}

// Called only for right-hand operands of non-excluded composition pairs.
static uint32_t iree_unicode_join(uint32_t first, uint32_t second) {
  if (second - IREE_HANGUL_V_BASE < IREE_HANGUL_V_COUNT) {
    uint32_t leading = first - IREE_HANGUL_L_BASE;
    if (leading >= IREE_HANGUL_L_COUNT) {
      return 0;
    }
    return IREE_HANGUL_S_BASE +
           (leading * IREE_HANGUL_V_COUNT + second - IREE_HANGUL_V_BASE) *
               IREE_HANGUL_T_COUNT;
  }
  uint32_t trailing = second - IREE_HANGUL_T_BASE;
  if (trailing && trailing < IREE_HANGUL_T_COUNT) {
    uint32_t syllable = first - IREE_HANGUL_S_BASE;
    if (syllable >= IREE_HANGUL_S_COUNT || syllable % IREE_HANGUL_T_COUNT) {
      return 0;
    }
    return first + trailing;
  }

  // Each sorted triple packs two input scalars and their composition.
  uint64_t key = ((uint64_t)first << 21) | second;
  iree_host_size_t low = 0;
  iree_host_size_t high = IREE_ARRAYSIZE(iree_unicode_pairs);
  while (low < high) {
    iree_host_size_t mid = low + (high - low) / 2;
    uint64_t pair = iree_unicode_pairs[mid];
    if ((pair >> 21) < key) {
      low = mid + 1;
    } else if ((pair >> 21) > key) {
      high = mid;
    } else {
      return (uint32_t)(pair & IREE_UNICODE_SCALAR_MASK);
    }
  }
  return 0;
}

//===----------------------------------------------------------------------===//
// Streaming normalization
//===----------------------------------------------------------------------===//

// Marks are already in canonical order. Only a mark left in the output
// blocks a later mark of the same class. Leading marks have no starter.
static void iree_unicode_compose_marks(
    iree_unicode_normalization_state_t* state) {
  if (!state->starter) {
    return;
  }
  uint8_t kept = 0;
  uint32_t last_class = 0;
  for (uint8_t i = 0; i < state->mark_count; ++i) {
    uint16_t mark = state->marks[i];
    uint32_t symbol = iree_unicode_symbols[mark];
    uint32_t combining_class = symbol >> 24;
    if (combining_class > last_class && (symbol & IREE_UNICODE_BACKWARD)) {
      uint32_t joined = iree_unicode_join(state->starter - 1,
                                          symbol & IREE_UNICODE_SCALAR_MASK);
      if (joined) {
        state->starter = joined + 1;
        continue;
      }
    }
    state->marks[kept++] = mark;
    last_class = combining_class;
  }
  state->mark_count = kept;
}

// The Jamo of a Hangul syllable are all starters. D forms can expand the
// syllable directly at emission. C forms can retain it intact, including
// when a trailing Jamo in the next chunk turns an LV syllable into LVT.
static iree_host_size_t iree_unicode_render(uint32_t scalar, bool compose,
                                            char* output) {
  if (compose || scalar - IREE_HANGUL_S_BASE >= IREE_HANGUL_S_COUNT) {
    return (iree_host_size_t)iree_unicode_utf8_encode(scalar, output);
  }
  uint32_t jamo[3];
  iree_host_size_t count = iree_unicode_decompose_hangul(scalar, jamo);
  iree_host_size_t length = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    length +=
        (iree_host_size_t)iree_unicode_utf8_encode(jamo[i], output + length);
  }
  return length;
}

// Emits a closed sequence. When a caller splits a scalar across buffers,
// retain the byte cursor and render just that scalar again on the next call.
static void iree_unicode_drain(iree_unicode_normalization_state_t* state,
                               bool compose, iree_mutable_string_view_t output,
                               iree_host_size_t* written) {
  while (*written < output.size &&
         (state->starter || state->mark_position < state->mark_count)) {
    uint32_t scalar =
        state->starter
            ? state->starter - 1
            : iree_unicode_mark_scalar(state->marks[state->mark_position]);
    char* target = output.data + *written;
    iree_host_size_t capacity = output.size - *written;
    char utf8[3 * IREE_UNICODE_UTF8_MAX_BYTE_LENGTH];
    if (!state->byte_position && capacity >= sizeof(utf8)) {
      *written += iree_unicode_render(scalar, compose, target);
    } else {
      iree_host_size_t length = iree_unicode_render(scalar, compose, utf8);
      iree_host_size_t count =
          iree_min(capacity, length - state->byte_position);
      memcpy(target, utf8 + state->byte_position, count);
      *written += count;
      state->byte_position += (uint8_t)count;
      if (state->byte_position < length) {
        break;
      }
      state->byte_position = 0;
    }
    if (state->starter) {
      state->starter = 0;
    } else {
      ++state->mark_position;
    }
  }
  state->draining = state->starter || state->mark_position < state->mark_count;
  if (!state->draining) {
    state->mark_count = 0;
    state->mark_position = 0;
  }
}

iree_status_t iree_unicode_normalize(
    iree_unicode_normalization_state_t* state,
    iree_unicode_normalization_form_t form, iree_string_view_t input,
    iree_mutable_string_view_t output, bool final,
    iree_host_size_t* IREE_RESTRICT out_consumed,
    iree_host_size_t* IREE_RESTRICT out_written) {
  const bool compose = form == IREE_UNICODE_NFC || form == IREE_UNICODE_NFKC;
  const bool compatible =
      form == IREE_UNICODE_NFKD || form == IREE_UNICODE_NFKC;
  iree_host_size_t position = 0;
  iree_host_size_t written = 0;
  if (state->draining) {
    iree_unicode_drain(state, compose, output, &written);
  }

  iree_status_t status = iree_ok_status();
  while (written < output.size && (state->expansion || position < input.size)) {
    // Commit a source scalar once the first symbol enters the sequence. On
    // a short write, a multi-starter expansion resumes at its next symbol.
    iree_host_size_t next = position;
    uint16_t offset = state->expansion;
    uint32_t symbol = 0;
    if (!offset) {
      symbol = iree_unicode_utf8_decode(input, &next);
      if (symbol >= 0x80) {
        offset = iree_unicode_expansion(symbol, compatible);
      }
    }
    if (offset) {
      symbol = iree_unicode_symbols[offset];
    }

    uint32_t combining_class = symbol >> 24;
    if (combining_class) {
      if (state->mark_count == IREE_UNICODE_MAX_NONSTARTERS) {
        status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                  "Unicode normalization exceeds %d "
                                  "consecutive decomposed nonstarters",
                                  IREE_UNICODE_MAX_NONSTARTERS);
        break;
      }
      iree_unicode_insert_mark(offset, state->marks, state->mark_count++);
    } else {
      if (compose && state->mark_count) {
        iree_unicode_compose_marks(state);
      }
      uint32_t joined = 0;
      if (compose && (symbol & IREE_UNICODE_BACKWARD) && state->starter &&
          !state->mark_count) {
        joined = iree_unicode_join(state->starter - 1,
                                   symbol & IREE_UNICODE_SCALAR_MASK);
      }
      if (joined) {
        state->starter = joined + 1;
      } else {
        iree_unicode_drain(state, compose, output, &written);
        if (state->draining) {
          break;
        }

        // ASCII scalars never compose backwards. Deliver the whole run
        // unless its last byte can compose forwards (even '=' can become
        // '≠') or we need another output grant to write it.
        if (!offset && symbol < 0x80) {
          iree_host_size_t capacity = output.size - written;
          iree_host_size_t count = iree_unicode_ascii_prefix_length(
              input.data + next, iree_min(input.size - next, capacity));
          next += count;
          uint32_t last = (uint8_t)input.data[next - 1];
          if (count == capacity ||
              (compose &&
               ((iree_unicode_ascii_composes[last >> 6] >> (last & 63)) & 1))) {
            state->starter = last + 1;
          } else {
            ++count;
          }
          memcpy(output.data + written, input.data + position, count);
          written += count;
        } else {
          state->starter = (symbol & IREE_UNICODE_SCALAR_MASK) + 1;
        }
      }
    }
    position = next;
    state->expansion = (symbol & IREE_UNICODE_MORE) ? offset + 1 : 0;
  }
  if (final && written < output.size && iree_status_is_ok(status)) {
    if (compose && state->mark_count) {
      iree_unicode_compose_marks(state);
    }
    iree_unicode_drain(state, compose, output, &written);
  }
  *out_consumed = position;
  *out_written = written;
  return status;
}
