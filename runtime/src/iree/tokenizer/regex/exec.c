// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/regex/exec.h"

#include "iree/base/internal/math.h"
#include "iree/base/internal/unicode.h"

//===----------------------------------------------------------------------===//
// Unicode Category to Pseudo-Byte Mapping
//===----------------------------------------------------------------------===//

static_assert(
    IREE_UNICODE_CATEGORY_LETTER ==
            (1u << (IREE_TOKENIZER_UTIL_REGEX_PSEUDO_LETTER - 0x80)) &&
        IREE_UNICODE_CATEGORY_MARK ==
            (1u << (IREE_TOKENIZER_UTIL_REGEX_PSEUDO_MARK - 0x80)) &&
        IREE_UNICODE_CATEGORY_NUMBER ==
            (1u << (IREE_TOKENIZER_UTIL_REGEX_PSEUDO_NUMBER - 0x80)) &&
        IREE_UNICODE_CATEGORY_PUNCTUATION ==
            (1u << (IREE_TOKENIZER_UTIL_REGEX_PSEUDO_PUNCT - 0x80)) &&
        IREE_UNICODE_CATEGORY_SYMBOL ==
            (1u << (IREE_TOKENIZER_UTIL_REGEX_PSEUDO_SYMBOL - 0x80)) &&
        IREE_UNICODE_CATEGORY_SEPARATOR ==
            (1u << (IREE_TOKENIZER_UTIL_REGEX_PSEUDO_SEPARATOR - 0x80)) &&
        IREE_UNICODE_CATEGORY_OTHER ==
            (1u << (IREE_TOKENIZER_UTIL_REGEX_PSEUDO_OTHER - 0x80)),
    "category columns must match the major category bits");

// A single non-ASCII byte decoded to U+FFFD denotes malformed input. A
// literal U+FFFD has the ordinary Symbol category and uses three bytes.
static IREE_ATTRIBUTE_ALWAYS_INLINE uint8_t iree_tokenizer_regex_non_ascii_byte(
    uint32_t codepoint, iree_host_size_t byte_count) {
  if (byte_count == 1) {
    return IREE_TOKENIZER_UTIL_REGEX_PSEUDO_OTHER;
  }
  if (codepoint == 0x85) {
    return IREE_TOKENIZER_UTIL_REGEX_PSEUDO_NEL;
  }
  // Each scalar has exactly one major category. An additional nonspacing
  // mark flag in the high bit does not change the lowest set bit.
  return (uint8_t)(0x80 + iree_math_count_trailing_zeros_u32(
                              iree_unicode_category(codepoint)));
}

uint8_t iree_tokenizer_regex_range_categories(uint32_t first, uint32_t last) {
  if (first == 0x80 && last == IREE_UNICODE_MAX_CODEPOINT) {
    return UINT8_MAX;
  }
  // NEL has its own column. Either of its neighbors belongs to Other, so
  // only the singleton interval loses Other when NEL is split out.
  const uint8_t nel = 1u << (IREE_TOKENIZER_UTIL_REGEX_PSEUDO_NEL - 0x80);
  if (first == 0x85 && last == 0x85) {
    return nel;
  }
  uint8_t categories = (uint8_t)iree_unicode_non_ascii_categories(first, last);
  if (first <= 0x85 && last >= 0x85) {
    categories |= nel;
  }
  if (first <= IREE_UNICODE_REPLACEMENT_CHAR &&
      last >= IREE_UNICODE_REPLACEMENT_CHAR) {
    categories |= IREE_UNICODE_CATEGORY_OTHER;
  }
  return categories;
}

//===----------------------------------------------------------------------===//
// Shorthand Character Classes
//===----------------------------------------------------------------------===//

// The alphabet fits in two ASCII words and a category mask. Each range
// below is contained within a single word.
#define IREE_REGEX_COLUMN(c) (UINT64_C(1) << ((c) % 64))
#define IREE_REGEX_COLUMNS(first, last) \
  ((IREE_REGEX_COLUMN(last) << 1) - IREE_REGEX_COLUMN(first))

uint64_t iree_tokenizer_regex_shorthand_mask(
    iree_tokenizer_regex_shorthand_t shorthand, uint8_t word) {
  static const uint64_t masks[][3] = {
      // \s includes all separators and U+0085 NEXT LINE.
      {IREE_REGEX_COLUMNS('\t', '\r') | IREE_REGEX_COLUMN(' '), 0,
       IREE_REGEX_COLUMN(IREE_TOKENIZER_UTIL_REGEX_PSEUDO_SEPARATOR) |
           IREE_REGEX_COLUMN(IREE_TOKENIZER_UTIL_REGEX_PSEUDO_NEL)},
      // \d and \w are ASCII classes.
      {IREE_REGEX_COLUMNS('0', '9'), 0, 0},
      {IREE_REGEX_COLUMNS('0', '9'),
       IREE_REGEX_COLUMNS('A', 'Z') | IREE_REGEX_COLUMN('_') |
           IREE_REGEX_COLUMNS('a', 'z'),
       0},
  };
  const uint64_t mask = masks[shorthand / 2][word];
  return (shorthand & 1) ? ~mask : mask;
}

#undef IREE_REGEX_COLUMNS
#undef IREE_REGEX_COLUMN

//===----------------------------------------------------------------------===//
// DFA Loading
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_regex_dfa_load(
    iree_const_byte_span_t data, iree_tokenizer_regex_dfa_t* out_dfa) {
  if (!out_dfa) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "out_dfa is NULL");
  }

  memset(out_dfa, 0, sizeof(*out_dfa));

  if (!data.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "DFA data is NULL");
  }
  // Validate minimum size for header.
  if (data.data_length < sizeof(iree_tokenizer_regex_dfa_header_t)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "DFA data too small: %" PRIhsz " bytes < header %zu", data.data_length,
        sizeof(iree_tokenizer_regex_dfa_header_t));
  }

  // The header, interval directory and ranges have 32-bit alignment.
  if (!iree_host_ptr_has_alignment(data.data, sizeof(uint32_t))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "DFA data must be 4-byte aligned");
  }

  const iree_tokenizer_regex_dfa_header_t* header =
      (const iree_tokenizer_regex_dfa_header_t*)data.data;

  // Validate magic number.
  if (header->magic != IREE_TOKENIZER_UTIL_REGEX_DFA_MAGIC) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "invalid DFA magic: 0x%08X (expected 0x%08X)",
                            header->magic, IREE_TOKENIZER_UTIL_REGEX_DFA_MAGIC);
  }

  // Validate version.
  if (header->version != IREE_TOKENIZER_UTIL_REGEX_DFA_VERSION) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "unsupported DFA version: %u (supported: %u)",
                            header->version,
                            IREE_TOKENIZER_UTIL_REGEX_DFA_VERSION);
  }

  if (header->flags & ~(IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_UNICODE |
                        IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_ANCHORED |
                        IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_HAS_RANGES)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "invalid DFA flags");
  }
  if (!header->num_branches) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "DFA has zero branches");
  }

  // Validate state count.
  if (header->num_states == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "DFA has zero states");
  }

  // Validate state count doesn't collide with NO_TRANSITION sentinel.
  // max valid state is num_states-1, which must be < 0xFFFF.
  if (header->num_states >= IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "num_states %u collides with NO_TRANSITION sentinel "
        "(max supported: %u)",
        header->num_states, IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION - 1);
  }

  // Validate start state.
  if (header->start_state >= header->num_states) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "start state %u out of range [0, %u)",
                            header->start_state, header->num_states);
  }

  // Validate unanchored start state.
  if (header->unanchored_start_state >= header->num_states) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unanchored start state %u out of range [0, %u)",
                            header->unanchored_start_state, header->num_states);
  }

  const iree_tokenizer_regex_dfa_layout_t layout =
      iree_tokenizer_regex_dfa_layout(header->num_states, header->flags);
  if (data.data_length < layout.ranges) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "DFA data truncated: %" PRIhsz
                            " bytes < expected %" PRIhsz,
                            data.data_length, layout.ranges);
  }

  // Only publish a validated view. Every fixed-size section is within the
  // prefix above. The range directory gives the remaining extent.
  iree_tokenizer_regex_dfa_t dfa = {0};
  dfa.header = header;
  dfa.rows = (const iree_tokenizer_regex_dfa_row_t*)(header + 1);
  if (header->flags & IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_HAS_RANGES) {
    dfa.range_indices = (const uint32_t*)(data.data + layout.range_indices);
    const uint32_t count = dfa.range_indices[header->num_states];
    if (count > (data.data_length - layout.ranges) / sizeof(*dfa.ranges)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "DFA data truncated: expected %u ranges", count);
    }
    dfa.ranges =
        (const iree_tokenizer_regex_dfa_range_transition_t*)(data.data +
                                                             layout.ranges);
  }

  IREE_RETURN_IF_ERROR(iree_tokenizer_regex_dfa_validate(&dfa));
  *out_dfa = dfa;
  return iree_ok_status();
}

// The directory covers the array exactly once. Each state's intervals must
// be disjoint so a binary search yields at most one answer.
static iree_status_t iree_tokenizer_regex_validate_ranges(
    const iree_tokenizer_regex_dfa_t* dfa) {
  const uint16_t num_states = dfa->header->num_states;
  const uint32_t count = dfa->range_indices[num_states];
  if (dfa->range_indices[0] != 0 || !count) {
    return iree_make_status(IREE_STATUS_DATA_LOSS, "invalid range directory");
  }
  for (uint16_t state = 0; state < num_states; ++state) {
    const uint32_t lo = dfa->range_indices[state];
    const uint32_t hi = dfa->range_indices[state + 1];
    if (lo > hi || hi > count) {
      return iree_make_status(IREE_STATUS_DATA_LOSS,
                              "invalid range indices for state %u", state);
    }
    uint32_t next = 0x80;
    for (uint32_t i = lo; i < hi; ++i) {
      const iree_tokenizer_regex_dfa_range_transition_t* range =
          &dfa->ranges[i];
      if (range->start < next || range->start > range->end ||
          range->end > IREE_UNICODE_MAX_CODEPOINT ||
          (range->start >= 0xD800 && range->start <= 0xDFFF) ||
          (range->end >= 0xD800 && range->end <= 0xDFFF)) {
        return iree_make_status(IREE_STATUS_DATA_LOSS,
                                "invalid interval U+%04X..U+%04X in state %u",
                                range->start, range->end, state);
      }
      next = range->end + 1;
      for (int c = 0; c < IREE_TOKENIZER_UTIL_REGEX_PSEUDO_COUNT; ++c) {
        const uint16_t target = range->targets[c];
        if (target != IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION &&
            target >= num_states) {
          return iree_make_status(IREE_STATUS_DATA_LOSS,
                                  "range %u references invalid state %u", i,
                                  target);
        }
      }
    }
  }
  return iree_ok_status();
}

static bool iree_tokenizer_regex_range_can_consume(uint32_t first,
                                                   uint32_t last,
                                                   const uint16_t* targets) {
  if (first > last) {
    return false;
  }
  uint8_t live = 0;
  for (int c = 0; c < IREE_TOKENIZER_UTIL_REGEX_PSEUDO_COUNT; ++c) {
    if (targets[c] != IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION) {
      live |= 1u << c;
    }
  }
  return live && (live & iree_tokenizer_regex_range_categories(first, last));
}

// An end-anchored accepting start must also be able to consume input. Both
// a dead override and a dense category completely covered by overrides matter.
static bool iree_tokenizer_regex_row_can_consume(
    const uint16_t* row,
    const iree_tokenizer_regex_dfa_range_transition_t* ranges,
    uint32_t range_count) {
  for (int byte = 0; byte < 0x80; ++byte) {
    if (row[byte] != IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION) {
      return true;
    }
  }
  uint32_t first = 0x80;
  for (uint32_t i = 0; i < range_count; ++i) {
    const iree_tokenizer_regex_dfa_range_transition_t* range = &ranges[i];
    if (iree_tokenizer_regex_range_can_consume(first, range->start - 1,
                                               row + 0x80) ||
        iree_tokenizer_regex_range_can_consume(range->start, range->end,
                                               range->targets)) {
      return true;
    }
    first = range->end + 1;
  }
  return iree_tokenizer_regex_range_can_consume(
      first, IREE_UNICODE_MAX_CODEPOINT, row + 0x80);
}

const char* iree_tokenizer_regex_start_error(
    const iree_tokenizer_regex_dfa_row_t* start,
    const iree_tokenizer_regex_dfa_row_t* unanchored_start,
    const iree_tokenizer_regex_dfa_range_transition_t* ranges,
    uint32_t range_count) {
  if (start->accept_branch != IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH ||
      unanchored_start->accept_branch != IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH) {
    return "pattern matches empty string";
  }
  // ^.*$ is useful. Only input that consumes a character enters the
  // matching phase where finalization can emit a match.
  if (start->end_branch != IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH &&
      !iree_tokenizer_regex_row_can_consume(start->transitions, ranges,
                                            range_count)) {
    return "pattern can only match empty string";
  }
  return NULL;
}

// Priorities are ordered from the earliest possible live branch to the
// latest unconditional fallback. NONE sorts last in each comparison.
static bool iree_tokenizer_regex_valid_branch(uint8_t branch, uint8_t count) {
  return branch < count || branch == IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH;
}

static iree_status_t iree_tokenizer_regex_validate_row(
    const iree_tokenizer_regex_dfa_header_t* header, uint16_t state,
    const iree_tokenizer_regex_dfa_row_t* row) {
  const uint8_t count = header->num_branches;
  if (!iree_tokenizer_regex_valid_branch(row->live_branch, count) ||
      !iree_tokenizer_regex_valid_branch(row->accept_branch, count) ||
      !iree_tokenizer_regex_valid_branch(row->fallback_branch, count) ||
      !iree_tokenizer_regex_valid_branch(row->end_branch, count) ||
      row->live_branch > row->end_branch ||
      row->end_branch > row->accept_branch ||
      row->accept_branch > row->fallback_branch) {
    return iree_make_status(IREE_STATUS_DATA_LOSS,
                            "invalid acceptance priorities at state %u", state);
  }
  const uint8_t type = row->lookahead_type;
  const uint8_t data = row->lookahead_data;
  if ((type == IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NONE) !=
          (row->accept_branch == row->fallback_branch) ||
      type > IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_FOLDED_CHAR ||
      (type == IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NONE && data) ||
      (type == IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_CHAR && data >= 0x80) ||
      (type == IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_FOLDED_CHAR &&
       (data < 'a' || data > 'z')) ||
      (type == IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_SHORTHAND &&
       data > IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_W)) {
    return iree_make_status(IREE_STATUS_DATA_LOSS,
                            "invalid lookahead at state %u", state);
  }
  // Check the dense columns directly, even when an interval covers the
  // scalar with the same numeric value as a category column.
  for (int byte = 0; byte < IREE_TOKENIZER_UTIL_REGEX_COLUMN_COUNT; ++byte) {
    const uint16_t target = row->transitions[byte];
    if (target != IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION &&
        target >= header->num_states) {
      return iree_make_status(IREE_STATUS_DATA_LOSS,
                              "state %u column 0x%02X references state %u",
                              state, byte, target);
    }
  }
  return iree_ok_status();
}

iree_status_t iree_tokenizer_regex_dfa_validate(
    const iree_tokenizer_regex_dfa_t* dfa) {
  if (!dfa || !dfa->header) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "DFA is NULL");
  }
  const iree_tokenizer_regex_dfa_header_t* header = dfa->header;
  if (dfa->range_indices) {
    IREE_RETURN_IF_ERROR(iree_tokenizer_regex_validate_ranges(dfa));
  }
  uint16_t accepting_count = 0;
  for (uint16_t state = 0; state < header->num_states; ++state) {
    IREE_RETURN_IF_ERROR(
        iree_tokenizer_regex_validate_row(header, state, &dfa->rows[state]));
    accepting_count += iree_tokenizer_regex_dfa_is_accepting(dfa, state);
  }
  if (accepting_count != header->num_accepting) {
    return iree_make_status(
        IREE_STATUS_DATA_LOSS,
        "accepting state count mismatch: found %u, expected %u",
        accepting_count, header->num_accepting);
  }
  const uint16_t start = header->start_state;
  const uint32_t lo = dfa->range_indices ? dfa->range_indices[start] : 0;
  const uint32_t hi = dfa->range_indices ? dfa->range_indices[start + 1] : 0;
  const char* error = iree_tokenizer_regex_start_error(
      &dfa->rows[start], &dfa->rows[header->unanchored_start_state],
      dfa->ranges ? &dfa->ranges[lo] : NULL, hi - lo);
  if (error) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "%s", error);
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Streaming Executor
//===----------------------------------------------------------------------===//

// The winning branch is monotone within one match. Ties extend that
// branch greedily. Split's forced flush observes this same endpoint.
static inline void iree_tokenizer_regex_accept(
    iree_tokenizer_regex_cursor_t* state, uint8_t branch,
    iree_host_size_t position) {
  if (branch != IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH &&
      branch <= state->best_branch) {
    state->best_branch = branch;
    state->match_end = position;
  }
}

// Resolve the row using the same column as its outgoing transition.
// Literal predicates only match ASCII. The shorthand sets are shared with
// the compiler, including category columns for separators and NEXT LINE.
static inline uint8_t iree_tokenizer_regex_accepting_branch(
    const iree_tokenizer_regex_dfa_row_t* row, uint8_t column) {
  if (row->lookahead_type == IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NONE) {
    return row->fallback_branch;
  }
  bool rejected;
  if (row->lookahead_type ==
      IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_SHORTHAND) {
    uint64_t mask = iree_tokenizer_regex_shorthand_mask(
        (iree_tokenizer_regex_shorthand_t)row->lookahead_data, column / 64);
    rejected = (mask >> (column % 64)) & 1;
  } else {
    if (row->lookahead_type ==
        IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_FOLDED_CHAR) {
      column |= 0x20;
    }
    rejected = column == row->lookahead_data;
  }
  return rejected ? row->fallback_branch : row->accept_branch;
}

// Consume ASCII transitions while the current endpoint can be skipped.
// Exact Unicode intervals cannot override an ASCII column.
static inline iree_host_size_t iree_tokenizer_regex_advance_ascii(
    const iree_tokenizer_regex_dfa_t* dfa, iree_tokenizer_regex_cursor_t* state,
    uint16_t current, iree_string_view_t chunk, iree_host_size_t base_offset,
    iree_host_size_t position) {
  const iree_tokenizer_regex_dfa_row_t* row = &dfa->rows[current];
  while (position < chunk.size) {
    uint8_t byte = (uint8_t)chunk.data[position];
    if (byte >= 0x80) {
      break;
    }
    uint16_t target = row->transitions[byte];
    if (target == IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION) {
      break;
    }
    if (target != current) {
      const iree_tokenizer_regex_dfa_row_t* next = &dfa->rows[target];
      // The destination's unconditional choice must supersede even a
      // successful lookahead here. A prior winner must not force a commit.
      if (row->accept_branch < next->fallback_branch ||
          state->best_branch < next->live_branch) {
        break;
      }
      current = target;
      row = next;
      ++position;
    } else if (row->lookahead_type ==
               IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NONE) {
      // The last greedy endpoint wins for any sequence of these bytes.
      do {
        ++position;
      } while (position < chunk.size && (uint8_t)chunk.data[position] < 0x80 &&
               row->transitions[(uint8_t)chunk.data[position]] == current);
    } else {
      // Equal bytes give the same lookahead decision. Keep the endpoint
      // just before the last one. For \s+(?!\S) the last space can
      // belong to the following word.
      do {
        ++position;
      } while (position < chunk.size && (uint8_t)chunk.data[position] == byte);
      iree_tokenizer_regex_accept(
          state, iree_tokenizer_regex_accepting_branch(row, byte),
          base_offset + position - 1);
    }
  }
  state->dfa_state = current;
  return position;
}

static inline iree_status_t iree_tokenizer_regex_emit_match(
    iree_tokenizer_regex_cursor_t* state,
    iree_tokenizer_regex_match_callback_fn_t callback, void* user_data) {
  if (!callback) {
    return iree_ok_status();
  }
  iree_tokenizer_regex_match_t match = {
      .start = state->match_start,
      .end = state->match_end,
  };
  // If output is full, resume by delivering this exact span, even when
  // the scan stopped in the middle of a replayed suffix.
  state->phase = IREE_TOKENIZER_UTIL_REGEX_EMITTING;
  return callback(user_data, match);
}

// Replay can reach an earlier chunk of transient input. For a caller that
// retains its own input, the scan starts inside that view and never needs
// to switch to a prior chunk.
static iree_status_t iree_tokenizer_regex_seek(
    iree_string_view_t previous, iree_host_size_t previous_end,
    iree_host_size_t absolute_position, iree_string_view_t* chunk,
    iree_host_size_t* base_offset, iree_host_size_t* position) {
  if (absolute_position < *base_offset) {
    const iree_host_size_t previous_start = previous_end - previous.size;
    if (absolute_position < previous_start) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "streaming regex requires byte %" PRIhsz
                              " before the available input at %" PRIhsz,
                              absolute_position, previous_start);
    }
    *chunk = previous;
    *base_offset = previous_start;
  }
  *position = absolute_position - *base_offset;
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_regex_scan(
    const iree_tokenizer_regex_dfa_t* dfa, iree_tokenizer_regex_cursor_t* state,
    iree_string_view_t chunk, iree_host_size_t base_offset,
    iree_host_size_t position, iree_string_view_t previous,
    iree_tokenizer_regex_match_callback_fn_t callback, void* user_data) {
  // A consumer can restart the executor partway through the input. Only
  // absolute byte zero may enter the initial state's anchored branches.
  const bool requires_start =
      (dfa->header->flags & IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_ANCHORED) != 0;
  if ((base_offset || position) &&
      state->phase == IREE_TOKENIZER_UTIL_REGEX_SEARCHING) {
    if (requires_start) {
      return iree_ok_status();
    }
    state->dfa_state = dfa->header->unanchored_start_state;
  }

  // The active view may temporarily select retained bytes. Returning to the
  // incoming chunk preserves a single execution path for both kinds of input.
  const iree_string_view_t incoming_chunk = chunk;
  const iree_host_size_t incoming_base = base_offset;
  while (true) {
    if (position == chunk.size) {
      if (base_offset == incoming_base) {
        break;
      }
      chunk = incoming_chunk;
      base_offset = incoming_base;
      position = 0;
      continue;
    }
    const iree_tokenizer_regex_dfa_row_t* row = &dfa->rows[state->dfa_state];
    iree_host_size_t char_start = position;
    iree_host_size_t abs_pos = base_offset + char_start;

    uint16_t next_state;
    const uint8_t first_byte = (uint8_t)chunk.data[position];
    uint32_t codepoint = first_byte;
    uint8_t column = first_byte;
    if (IREE_LIKELY(first_byte < 0x80)) {
      ++position;
      next_state = row->transitions[first_byte];
    } else {
      codepoint = iree_unicode_utf8_decode(chunk, &position);
      column =
          iree_tokenizer_regex_non_ascii_byte(codepoint, position - char_start);
      next_state = iree_tokenizer_regex_dfa_step(dfa, state->dfa_state,
                                                 codepoint, column);
    }

    iree_tokenizer_regex_accept(
        state, iree_tokenizer_regex_accepting_branch(row, column), abs_pos);
    // Once the winner and every earlier branch have died, commit before
    // advancing the matcher. No acceptance in the next row can supersede it.
    if (state->best_branch != IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH &&
        (next_state == IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION ||
         state->best_branch < dfa->rows[next_state].live_branch)) {
      const iree_host_size_t resume_position = state->match_end;
      IREE_RETURN_IF_ERROR(
          iree_tokenizer_regex_emit_match(state, callback, user_data));
      iree_tokenizer_regex_cursor_reset(state, dfa, resume_position);
      if (requires_start) {
        return iree_ok_status();
      }
      if (resume_position != abs_pos) {
        IREE_RETURN_IF_ERROR(
            iree_tokenizer_regex_seek(previous, incoming_base, resume_position,
                                      &chunk, &base_offset, &position));
        continue;
      }
      // A greedy match commonly ends just before this character. Reuse
      // its decoded scalar and category instead of seeking and decoding twice.
      next_state = iree_tokenizer_regex_dfa_step(dfa, state->dfa_state,
                                                 codepoint, column);
    }

    if (next_state == IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION) {
      if (state->phase == IREE_TOKENIZER_UTIL_REGEX_SEARCHING) {
        // This character cannot begin a match. At the next position, paths
        // through ^ are no longer available.
        if (requires_start) {
          return iree_ok_status();
        }
        state->dfa_state = dfa->header->unanchored_start_state;
        // A start row cannot accept empty input. Its ASCII columns alone
        // rule out starts throughout a gap. Other bytes need scalar decoding.
        const uint16_t* starts = dfa->rows[state->dfa_state].transitions;
        while (position < chunk.size && (uint8_t)chunk.data[position] < 0x80 &&
               starts[(uint8_t)chunk.data[position]] ==
                   IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION) {
          ++position;
        }
        continue;
      }
      if (requires_start) {
        iree_tokenizer_regex_cursor_reset(state, dfa, abs_pos);
        return iree_ok_status();
      }
      // Retry after one complete character, or one malformed byte.
      IREE_RETURN_IF_ERROR(iree_tokenizer_regex_seek(previous, incoming_base,
                                                     state->match_start, &chunk,
                                                     &base_offset, &position));
      (void)iree_unicode_utf8_decode(chunk, &position);
      iree_tokenizer_regex_cursor_reset(state, dfa, base_offset + position);
      continue;
    }

    if (state->phase == IREE_TOKENIZER_UTIL_REGEX_SEARCHING) {
      state->match_start = abs_pos;
      state->phase = IREE_TOKENIZER_UTIL_REGEX_MATCHING;
    }
    position = iree_tokenizer_regex_advance_ascii(dfa, state, next_state, chunk,
                                                  base_offset, position);
  }
  // A caller can force a split at a chunk boundary. Publish the current
  // unconditional choice until another scalar or EOF resolves the row.
  if (state->phase == IREE_TOKENIZER_UTIL_REGEX_MATCHING) {
    iree_tokenizer_regex_accept(state,
                                dfa->rows[state->dfa_state].fallback_branch,
                                base_offset + position);
  }
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_regex_finish(
    const iree_tokenizer_regex_dfa_t* dfa, iree_tokenizer_regex_cursor_t* state,
    iree_host_size_t total_length, iree_string_view_t available_tail,
    iree_tokenizer_regex_match_callback_fn_t callback, void* user_data) {
  const iree_host_size_t tail_start = total_length - available_tail.size;
  const bool requires_start =
      (dfa->header->flags & IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_ANCHORED) != 0;
  while (iree_tokenizer_regex_cursor_has_pending(state)) {
    if (state->phase == IREE_TOKENIZER_UTIL_REGEX_MATCHING) {
      iree_tokenizer_regex_accept(state, dfa->rows[state->dfa_state].end_branch,
                                  total_length);
    }
    const bool matched =
        state->best_branch != IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH;
    iree_host_size_t resume_position =
        matched ? state->match_end : state->match_start;
    if (matched) {
      IREE_RETURN_IF_ERROR(
          iree_tokenizer_regex_emit_match(state, callback, user_data));
    }
    if (resume_position == total_length || requires_start) {
      iree_tokenizer_regex_cursor_reset(state, dfa, total_length);
      return iree_ok_status();
    }
    if (resume_position < tail_start) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "regex finalization requires byte %" PRIhsz
                              " before the available tail at %" PRIhsz,
                              resume_position, tail_start);
    }
    if (!matched) {
      // An unfinished match can conceal a later complete match at EOF.
      iree_host_size_t tail_position = resume_position - tail_start;
      (void)iree_unicode_utf8_decode(available_tail, &tail_position);
      resume_position = tail_start + tail_position;
    }
    iree_tokenizer_regex_cursor_reset(state, dfa, resume_position);
    // Resume inside the same immutable tail. It may even be the streaming
    // executor's own rewind buffer.
    IREE_RETURN_IF_ERROR(iree_tokenizer_regex_scan(
        dfa, state, available_tail, tail_start, resume_position - tail_start,
        iree_string_view_empty(), callback, user_data));
  }
  return iree_ok_status();
}

iree_status_t iree_tokenizer_regex_cursor_advance(
    const iree_tokenizer_regex_dfa_t* dfa,
    iree_tokenizer_regex_cursor_t* cursor, iree_string_view_t input,
    iree_host_size_t base_offset, iree_host_size_t scanned_prefix, bool final,
    iree_tokenizer_regex_match_callback_fn_t callback, void* user_data) {
  if (cursor->phase == IREE_TOKENIZER_UTIL_REGEX_EMITTING) {
    // The previous call chose this endpoint. End of input must not promote
    // any other path while a consumer is still delivering that match.
    IREE_RETURN_IF_ERROR(
        iree_tokenizer_regex_emit_match(cursor, callback, user_data));
    iree_tokenizer_regex_cursor_reset(cursor, dfa, cursor->match_end);
  }
  if (scanned_prefix < input.size) {
    IREE_RETURN_IF_ERROR(iree_tokenizer_regex_scan(
        dfa, cursor, input, base_offset, scanned_prefix,
        iree_string_view_empty(), callback, user_data));
  }
  if (final) {
    IREE_RETURN_IF_ERROR(iree_tokenizer_regex_finish(
        dfa, cursor, base_offset + input.size, input, callback, user_data));
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Transient Input
//===----------------------------------------------------------------------===//

void iree_tokenizer_regex_exec_initialize(
    iree_tokenizer_regex_exec_state_t* state,
    const iree_tokenizer_regex_dfa_t* dfa) {
  iree_tokenizer_regex_cursor_reset(&state->cursor, dfa, 0);
  state->rewind_buffer_length = 0;
  state->rewind_buffer_start = 0;
}

// Retain the suffix of the active match that fits. It consists of bytes
// at the end of the previous buffer followed by bytes from this chunk.
static void iree_tokenizer_regex_update_rewind_buffer(
    iree_tokenizer_regex_exec_state_t* state, iree_string_view_t chunk,
    iree_host_size_t base_offset) {
  const iree_host_size_t end = base_offset + chunk.size;
  const iree_host_size_t length =
      iree_tokenizer_regex_exec_has_pending(state)
          ? iree_min(end - state->cursor.match_start,
                     sizeof(state->rewind_buffer))
          : 0;
  const iree_host_size_t incoming = iree_min(chunk.size, length);
  const iree_host_size_t retained = length - incoming;
  if (retained && retained < state->rewind_buffer_length) {
    memmove(state->rewind_buffer,
            state->rewind_buffer + (state->rewind_buffer_length - retained),
            retained);
  }
  if (incoming) {
    memcpy(state->rewind_buffer + retained,
           chunk.data + (chunk.size - incoming), incoming);
  }
  state->rewind_buffer_start = end - length;
  state->rewind_buffer_length = length;
}

iree_status_t iree_tokenizer_regex_exec_feed(
    const iree_tokenizer_regex_dfa_t* dfa,
    iree_tokenizer_regex_exec_state_t* state, iree_string_view_t chunk,
    iree_host_size_t base_offset,
    iree_tokenizer_regex_match_callback_fn_t callback, void* user_data) {
  if (state->rewind_buffer_length &&
      state->rewind_buffer_start + state->rewind_buffer_length != base_offset) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "streaming regex chunks must be consecutive");
  }
  const iree_string_view_t previous = iree_make_string_view(
      (const char*)state->rewind_buffer, state->rewind_buffer_length);
  IREE_RETURN_IF_ERROR(iree_tokenizer_regex_scan(dfa, &state->cursor, chunk,
                                                 base_offset, 0, previous,
                                                 callback, user_data));
  iree_tokenizer_regex_update_rewind_buffer(state, chunk, base_offset);
  return iree_ok_status();
}

iree_status_t iree_tokenizer_regex_exec_finalize(
    const iree_tokenizer_regex_dfa_t* dfa,
    iree_tokenizer_regex_exec_state_t* state, iree_host_size_t total_length,
    iree_string_view_t available_tail,
    iree_tokenizer_regex_match_callback_fn_t callback, void* user_data) {
  if (available_tail.size > total_length) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "available regex tail exceeds the input length");
  }
  // Both views end at total_length. Keep the larger one, without copying or
  // mutating the retained bytes: streaming consumers may still need them for
  // unmatched passthrough after finalization.
  if (available_tail.size < state->rewind_buffer_length &&
      state->rewind_buffer_start + state->rewind_buffer_length ==
          total_length) {
    available_tail = iree_make_string_view((const char*)state->rewind_buffer,
                                           state->rewind_buffer_length);
  }
  return iree_tokenizer_regex_finish(dfa, &state->cursor, total_length,
                                     available_tail, callback, user_data);
}

//===----------------------------------------------------------------------===//
// Convenience Wrappers
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_regex_exec(
    const iree_tokenizer_regex_dfa_t* dfa, iree_string_view_t text,
    iree_tokenizer_regex_match_callback_fn_t callback, void* user_data) {
  iree_tokenizer_regex_cursor_t cursor;
  iree_tokenizer_regex_cursor_reset(&cursor, dfa, 0);
  return iree_tokenizer_regex_cursor_advance(dfa, &cursor, text, 0, 0,
                                             /*final=*/true, callback,
                                             user_data);
}

// Callback for counting matches.
typedef struct iree_tokenizer_regex_count_state_t {
  iree_host_size_t count;
} iree_tokenizer_regex_count_state_t;

static iree_status_t iree_tokenizer_regex_count_callback(
    void* user_data, iree_tokenizer_regex_match_t match) {
  (void)match;
  iree_tokenizer_regex_count_state_t* count_state =
      (iree_tokenizer_regex_count_state_t*)user_data;
  count_state->count++;
  return iree_ok_status();
}

iree_status_t iree_tokenizer_regex_count_matches(
    const iree_tokenizer_regex_dfa_t* dfa, iree_string_view_t text,
    iree_host_size_t* out_count) {
  if (!out_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "out_count is NULL");
  }

  iree_tokenizer_regex_count_state_t count_state = {.count = 0};
  IREE_RETURN_IF_ERROR(iree_tokenizer_regex_exec(
      dfa, text, iree_tokenizer_regex_count_callback, &count_state));
  *out_count = count_state.count;
  return iree_ok_status();
}

// Callback for has_match (aborts after first match).
static iree_status_t iree_tokenizer_regex_has_match_callback(
    void* user_data, iree_tokenizer_regex_match_t match) {
  (void)match;
  bool* found = (bool*)user_data;
  *found = true;
  // Return a "cancelled" status to abort execution early.
  return iree_status_from_code(IREE_STATUS_CANCELLED);
}

iree_status_t iree_tokenizer_regex_has_match(
    const iree_tokenizer_regex_dfa_t* dfa, iree_string_view_t text,
    bool* out_has_match) {
  if (!out_has_match) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "out_has_match is NULL");
  }

  *out_has_match = false;
  iree_status_t status = iree_tokenizer_regex_exec(
      dfa, text, iree_tokenizer_regex_has_match_callback, out_has_match);

  // CANCELLED means we found a match and aborted early - that's success.
  if (iree_status_is_cancelled(status)) {
    iree_status_ignore(status);
    return iree_ok_status();
  }
  return status;
}
