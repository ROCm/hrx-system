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
// Lookahead Checking
//===----------------------------------------------------------------------===//

// Checks if a codepoint matches the specified shorthand class.
static inline bool iree_tokenizer_regex_shorthand_matches(
    iree_tokenizer_regex_shorthand_t shorthand, uint32_t codepoint) {
  switch (shorthand) {
    case IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_s:
      return iree_unicode_is_whitespace(codepoint);
    case IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_S:
      return !iree_unicode_is_whitespace(codepoint);
    case IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_d:
      // \d matches ASCII digits only (common regex behavior).
      return codepoint >= '0' && codepoint <= '9';
    case IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_D:
      return !(codepoint >= '0' && codepoint <= '9');
    case IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_w:
      // \w matches [a-zA-Z0-9_].
      return (codepoint >= 'a' && codepoint <= 'z') ||
             (codepoint >= 'A' && codepoint <= 'Z') ||
             (codepoint >= '0' && codepoint <= '9') || codepoint == '_';
    case IREE_TOKENIZER_UTIL_REGEX_SHORTHAND_W:
      return !((codepoint >= 'a' && codepoint <= 'z') ||
               (codepoint >= 'A' && codepoint <= 'Z') ||
               (codepoint >= '0' && codepoint <= '9') || codepoint == '_');
    default:
      return false;
  }
}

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
// Stride (DFA execution acceleration)
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_regex_stride_allocate(
    const iree_tokenizer_regex_dfa_t* dfa, iree_allocator_t allocator,
    iree_tokenizer_regex_stride_t** out_stride) {
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_stride = NULL;

  uint16_t num_states = dfa->header->num_states;
  iree_host_size_t boring_bitmap_size = (num_states + 7) / 8;

  // Compute slab layout.
  iree_host_size_t total_size = 0;
  iree_host_size_t boring_bitmap_offset = 0;
  iree_host_size_t self_loop_category_offset = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      IREE_STRUCT_LAYOUT(
          sizeof(iree_tokenizer_regex_stride_t), &total_size,
          IREE_STRUCT_FIELD(boring_bitmap_size, uint8_t, &boring_bitmap_offset),
          IREE_STRUCT_FIELD(num_states, uint8_t, &self_loop_category_offset)));

  iree_tokenizer_regex_stride_t* stride = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(allocator, total_size, (void**)&stride));
  memset(stride, 0, total_size);

  stride->num_states = num_states;
  stride->boring_bitmap_offset = boring_bitmap_offset;
  stride->self_loop_category_offset = self_loop_category_offset;

  // Step 1: Compute byte equivalence classes for ASCII bytes.
  // Two bytes are equivalent if they produce the same transition in EVERY
  // state. Compare each unassigned column with the next representative.
  uint8_t category_assignment[128];
  memset(category_assignment, 0xFF, sizeof(category_assignment));
  uint8_t next_category = 0;

  for (uint8_t byte_a = 0; byte_a < 128; ++byte_a) {
    if (category_assignment[byte_a] != 0xFF) {
      continue;  // Already assigned.
    }
    category_assignment[byte_a] = next_category;

    // Compare byte_a's column against all unassigned bytes.
    for (uint8_t byte_b = byte_a + 1; byte_b < 128; ++byte_b) {
      if (category_assignment[byte_b] != 0xFF) {
        continue;
      }

      // Check if byte_a and byte_b have identical transitions in all states.
      bool equivalent = true;
      for (uint16_t s = 0; s < num_states; ++s) {
        if (dfa->rows[s].transitions[byte_a] !=
            dfa->rows[s].transitions[byte_b]) {
          equivalent = false;
          break;
        }
      }
      if (equivalent) {
        category_assignment[byte_b] = next_category;
      }
    }
    ++next_category;
  }

  memcpy(stride->category_table, category_assignment,
         sizeof(stride->category_table));
  stride->category_count = next_category;

  // A skipped transition must neither accept nor make an earlier match
  // committable. Keeping the highest-priority branch live rules out both
  // a priority change and an early commit.
  uint8_t* boring_bitmap =
      (uint8_t*)((uintptr_t)stride + stride->boring_bitmap_offset);
  for (uint16_t s = 0; s < num_states; ++s) {
    if (!iree_tokenizer_regex_dfa_is_accepting(dfa, s) &&
        dfa->rows[s].live_branch == 0) {
      boring_bitmap[s / 8] |= (uint8_t)(1 << (s % 8));
    }
  }

  // Step 3: Compute self-loop categories.
  // For each boring state, check if it has a self-loop on exactly one category.
  // self_loop_category[S] = C means ALL bytes in category C transition S→S.
  // 0xFF means no usable self-loop.
  uint8_t* self_loop_category =
      (uint8_t*)((uintptr_t)stride + stride->self_loop_category_offset);
  for (uint16_t s = 0; s < num_states; ++s) {
    if (!iree_tokenizer_regex_stride_is_boring(stride, s)) {
      self_loop_category[s] = 0xFF;
      continue;
    }

    // Category assignment established equality of the entire column.
    // A single self-loop in that category proves that all its bytes loop.
    uint8_t loop_category = UINT8_MAX;
    for (int byte = 0; byte < 128; ++byte) {
      if (dfa->rows[s].transitions[byte] != s) {
        continue;
      }
      const uint8_t category = stride->category_table[byte];
      if (loop_category != UINT8_MAX && loop_category != category) {
        loop_category = UINT8_MAX;
        break;
      }
      loop_category = category;
    }
    self_loop_category[s] = loop_category;
  }

  *out_stride = stride;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

void iree_tokenizer_regex_stride_free(iree_tokenizer_regex_stride_t* stride,
                                      iree_allocator_t allocator) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_free(allocator, stride);
  IREE_TRACE_ZONE_END(z0);
}

//===----------------------------------------------------------------------===//
// Streaming Executor
//===----------------------------------------------------------------------===//

// The winning branch is monotone within one match. Ties extend that
// branch greedily. Split's forced flush observes this same endpoint.
static inline void iree_tokenizer_regex_accept(
    iree_tokenizer_regex_exec_state_t* state, uint8_t branch,
    iree_host_size_t position) {
  if (branch != IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH &&
      branch <= state->best_branch) {
    state->best_branch = branch;
    state->match_end = position;
  }
}

// Entry to a row records its unconditional acceptance. The next decoded
// scalar resolves its predicate, even across a chunk or replay boundary.
// End of input resolves it in finalize. Neither case needs a second decode.
static inline void iree_tokenizer_regex_check_lookahead(
    const iree_tokenizer_regex_dfa_row_t* row,
    iree_tokenizer_regex_exec_state_t* state, uint32_t codepoint,
    iree_host_size_t position) {
  if (row->lookahead_type == IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NONE) {
    return;
  }
  bool rejected;
  if (row->lookahead_type ==
      IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_SHORTHAND) {
    rejected = iree_tokenizer_regex_shorthand_matches(
        (iree_tokenizer_regex_shorthand_t)row->lookahead_data, codepoint);
  } else {
    if (row->lookahead_type ==
        IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NEG_FOLDED_CHAR) {
      codepoint |= 0x20;
    }
    rejected = codepoint == row->lookahead_data;
  }
  if (!rejected) {
    iree_tokenizer_regex_accept(state, row->accept_branch, position);
  }
}

// Starts a fresh match attempt without changing the retained input.
static inline void iree_tokenizer_regex_reset_to_start(
    iree_tokenizer_regex_exec_state_t* state,
    const iree_tokenizer_regex_dfa_t* dfa, iree_host_size_t position) {
  state->dfa_state =
      position ? dfa->header->unanchored_start_state : dfa->header->start_state;
  state->match_start = position;
  state->best_branch = IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH;
  state->phase = IREE_TOKENIZER_UTIL_REGEX_SEARCHING;
}

void iree_tokenizer_regex_exec_initialize(
    iree_tokenizer_regex_exec_state_t* state,
    const iree_tokenizer_regex_dfa_t* dfa) {
  iree_tokenizer_regex_reset_to_start(state, dfa, 0);
  state->match_end = 0;
  state->rewind_buffer_length = 0;
  state->rewind_buffer_start = 0;
}

static inline iree_status_t iree_tokenizer_regex_emit_match(
    iree_tokenizer_regex_exec_state_t* state,
    iree_tokenizer_regex_match_callback_fn_t callback, void* user_data) {
  if (!callback) {
    return iree_ok_status();
  }
  iree_tokenizer_regex_match_t match = {
      .start = state->match_start,
      .end = state->match_end,
  };
  // If output is full, finalize will deliver this exact span, even when
  // the scan stopped in the middle of a replayed suffix.
  state->phase = IREE_TOKENIZER_UTIL_REGEX_EMITTING;
  return callback(user_data, match);
}

// Selects a prior chunk when a failed continuation must be replayed. Buffered
// bytes use the ordinary scan loop, including its predicates and callbacks.
static iree_status_t iree_tokenizer_regex_seek(
    const iree_tokenizer_regex_exec_state_t* state,
    iree_host_size_t absolute_position, iree_string_view_t* chunk,
    iree_host_size_t* base_offset, iree_host_size_t* position) {
  if (absolute_position < *base_offset) {
    iree_host_size_t buffer_end =
        state->rewind_buffer_start + state->rewind_buffer_length;
    if (absolute_position < state->rewind_buffer_start ||
        absolute_position >= buffer_end) {
      return iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "streaming regex requires byte %" PRIhsz
          " before the available input and outside the retained buffer "
          "[%" PRIhsz ", %" PRIhsz ")",
          absolute_position, state->rewind_buffer_start, buffer_end);
    }
    *chunk = iree_make_string_view((const char*)state->rewind_buffer,
                                   state->rewind_buffer_length);
    *base_offset = state->rewind_buffer_start;
  }
  *position = absolute_position - *base_offset;
  return iree_ok_status();
}

// Updates the rewind buffer at the end of chunk processing.
//
// When streaming across chunk boundaries, proper leftmost-longest matching
// requires the ability to resume after the first character if a partial match
// fails. If match_start is in a previous chunk, those bytes are normally lost.
// The rewind buffer preserves bytes from match_start onward so backtracking
// can succeed in the next chunk.
//
// This function is called at the end of exec_feed() and handles three cases:
//
// 1. No active match (SEARCHING):
//    Clear the buffer. No backtracking will be needed.
//
// 2. Match started in current chunk (match_start >= base_offset):
//    Copy bytes from match_start to end of chunk into the buffer.
//    These bytes will be available for backtracking in the next chunk.
//
// 3. Match started in previous chunk (match_start < base_offset):
//    Append current chunk bytes to the existing buffer contents.
//    The buffer should already contain bytes from match_start onward
//    (copied by the previous chunk's call to this function).
//
// If the buffer is too small to hold all needed bytes, we keep the most recent
// IREE_TOKENIZER_UTIL_REGEX_REWIND_BUFFER_SIZE bytes. Backtracking will fail
// with OUT_OF_RANGE if match_start falls outside the buffer range.
//
// Parameters:
//   state: Executor state with rewind buffer to update.
//   chunk: The chunk that was just processed.
//   base_offset: Absolute byte offset of the chunk's first byte.
static void iree_tokenizer_regex_update_rewind_buffer(
    iree_tokenizer_regex_exec_state_t* state, iree_string_view_t chunk,
    iree_host_size_t base_offset) {
  iree_host_size_t chunk_end = base_offset + chunk.size;

  if (state->phase == IREE_TOKENIZER_UTIL_REGEX_SEARCHING) {
    // No active match - clear the buffer.
    state->rewind_buffer_length = 0;
    state->rewind_buffer_start = chunk_end;
    return;
  }

  // We're in a partial match - preserve bytes from match_start onward.
  if (state->match_start >= base_offset) {
    // Match started in this chunk - copy from match_start to end.
    iree_host_size_t local_start = state->match_start - base_offset;
    iree_host_size_t bytes_to_copy = chunk.size - local_start;
    if (bytes_to_copy <= sizeof(state->rewind_buffer)) {
      memcpy(state->rewind_buffer, chunk.data + local_start, bytes_to_copy);
      state->rewind_buffer_length = bytes_to_copy;
      state->rewind_buffer_start = state->match_start;
    } else {
      // Buffer too small - keep the most recent bytes.
      iree_host_size_t skip = bytes_to_copy - sizeof(state->rewind_buffer);
      memcpy(state->rewind_buffer, chunk.data + local_start + skip,
             sizeof(state->rewind_buffer));
      state->rewind_buffer_length = sizeof(state->rewind_buffer);
      state->rewind_buffer_start = state->match_start + skip;
    }
    return;
  }

  // Match started in a previous chunk - append this chunk's bytes.
  iree_host_size_t buffer_end =
      state->rewind_buffer_start + state->rewind_buffer_length;
  if (buffer_end != base_offset) {
    // Gap between buffer and chunk - shouldn't happen in normal streaming.
    // Leave buffer as-is; backtracking will fail with an appropriate error.
    return;
  }

  // Append current chunk to buffer.
  // Guard against state corruption: buffer_length must not exceed buffer size.
  IREE_ASSERT(state->rewind_buffer_length <= sizeof(state->rewind_buffer));
  iree_host_size_t space_left =
      sizeof(state->rewind_buffer) - state->rewind_buffer_length;
  if (chunk.size <= space_left) {
    // Entire chunk fits - simple append.
    memcpy(state->rewind_buffer + state->rewind_buffer_length, chunk.data,
           chunk.size);
    state->rewind_buffer_length += chunk.size;
    IREE_ASSERT(state->rewind_buffer_length <= sizeof(state->rewind_buffer));
    return;
  }

  // Chunk doesn't fit - shift buffer to make room.
  // Invariant: chunk.size > space_left (otherwise we'd have returned).
  IREE_ASSERT(chunk.size > space_left);
  iree_host_size_t shift_needed = chunk.size - space_left;
  if (shift_needed < state->rewind_buffer_length) {
    // Shift out oldest bytes to make room for new chunk.
    memmove(state->rewind_buffer, state->rewind_buffer + shift_needed,
            state->rewind_buffer_length - shift_needed);
    state->rewind_buffer_length -= shift_needed;
    state->rewind_buffer_start += shift_needed;
    memcpy(state->rewind_buffer + state->rewind_buffer_length, chunk.data,
           chunk.size);
    state->rewind_buffer_length += chunk.size;
    IREE_ASSERT(state->rewind_buffer_length <= sizeof(state->rewind_buffer));
  } else {
    // Entire buffer replaced by this chunk's most recent bytes.
    iree_host_size_t copy_start = chunk.size - sizeof(state->rewind_buffer);
    memcpy(state->rewind_buffer, chunk.data + copy_start,
           sizeof(state->rewind_buffer));
    state->rewind_buffer_length = sizeof(state->rewind_buffer);
    state->rewind_buffer_start = base_offset + copy_start;
    IREE_ASSERT(state->rewind_buffer_length <= sizeof(state->rewind_buffer));
  }
}

static iree_status_t iree_tokenizer_regex_scan(
    const iree_tokenizer_regex_dfa_t* dfa,
    iree_tokenizer_regex_exec_state_t* state, iree_string_view_t chunk,
    iree_host_size_t base_offset, const iree_tokenizer_regex_stride_t* stride,
    iree_tokenizer_regex_match_callback_fn_t callback, void* user_data) {
  // A consumer can restart the executor partway through the input. Only
  // absolute byte zero may enter the initial state's anchored branches.
  const bool requires_start =
      (dfa->header->flags & IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_ANCHORED) != 0;
  if (base_offset && state->phase == IREE_TOKENIZER_UTIL_REGEX_SEARCHING) {
    if (requires_start) {
      return iree_ok_status();
    }
    state->dfa_state = dfa->header->unanchored_start_state;
  }

  // The active view may temporarily select retained bytes. Returning to the
  // incoming chunk preserves a single execution path for both kinds of input.
  const iree_string_view_t incoming_chunk = chunk;
  const iree_host_size_t incoming_base = base_offset;
  iree_host_size_t position = 0;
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
      // Exact intervals cannot override ASCII. Share the direct lookup with
      // the stride path, even in a state with Unicode intervals.
      ++position;
      iree_tokenizer_regex_check_lookahead(row, state, first_byte, abs_pos);
      next_state = row->transitions[first_byte];

      // Once a match has started, the stride can skip any transitions
      // requiring neither acceptance nor an early commit.
      if (stride && state->phase == IREE_TOKENIZER_UTIL_REGEX_MATCHING &&
          next_state != IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION &&
          iree_tokenizer_regex_stride_is_boring(stride, next_state)) {
        uint8_t byte = first_byte;
        while (true) {
          state->dfa_state = next_state;
          const uint8_t category = stride->category_table[byte];
          if (iree_tokenizer_regex_stride_self_loop_category(
                  stride, next_state) == category) {
            while (position < chunk.size) {
              const uint8_t next_byte = (uint8_t)chunk.data[position];
              if (next_byte >= 0x80 ||
                  stride->category_table[next_byte] != category) {
                break;
              }
              ++position;
            }
          }
          if (position == chunk.size) {
            break;
          }
          byte = (uint8_t)chunk.data[position];
          if (byte >= 0x80) {
            break;
          }
          next_state = dfa->rows[state->dfa_state].transitions[byte];
          if (next_state == IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION ||
              !iree_tokenizer_regex_stride_is_boring(stride, next_state)) {
            break;
          }
          ++position;
        }
        continue;
      }
    } else {
      codepoint = iree_unicode_utf8_decode(chunk, &position);
      iree_tokenizer_regex_check_lookahead(row, state, codepoint, abs_pos);
      column =
          iree_tokenizer_regex_non_ascii_byte(codepoint, position - char_start);
      next_state = iree_tokenizer_regex_dfa_step(dfa, state->dfa_state,
                                                 codepoint, column);
    }

    // Once the winner and every earlier branch have died, commit before
    // advancing the matcher. No acceptance in the next row can supersede it.
    if (state->best_branch != IREE_TOKENIZER_UTIL_REGEX_NO_BRANCH &&
        (next_state == IREE_TOKENIZER_UTIL_REGEX_NO_TRANSITION ||
         state->best_branch < dfa->rows[next_state].live_branch)) {
      const iree_host_size_t resume_position = state->match_end;
      IREE_RETURN_IF_ERROR(
          iree_tokenizer_regex_emit_match(state, callback, user_data));
      iree_tokenizer_regex_reset_to_start(state, dfa, resume_position);
      if (requires_start) {
        return iree_ok_status();
      }
      if (resume_position != abs_pos) {
        IREE_RETURN_IF_ERROR(iree_tokenizer_regex_seek(
            state, resume_position, &chunk, &base_offset, &position));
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
        continue;
      }
      if (requires_start) {
        iree_tokenizer_regex_reset_to_start(state, dfa, abs_pos);
        return iree_ok_status();
      }
      // Retry after one complete character, or one malformed byte.
      IREE_RETURN_IF_ERROR(iree_tokenizer_regex_seek(
          state, state->match_start, &chunk, &base_offset, &position));
      (void)iree_unicode_utf8_decode(chunk, &position);
      iree_tokenizer_regex_reset_to_start(state, dfa, base_offset + position);
      continue;
    }

    if (state->phase == IREE_TOKENIZER_UTIL_REGEX_SEARCHING) {
      state->match_start = abs_pos;
      state->phase = IREE_TOKENIZER_UTIL_REGEX_MATCHING;
    }
    const iree_tokenizer_regex_dfa_row_t* next = &dfa->rows[next_state];
    // Repeating a state cannot change branch priority. Without lookahead
    // only the last greedy endpoint in this run can matter.
    if (next_state == state->dfa_state &&
        next->lookahead_type == IREE_TOKENIZER_UTIL_REGEX_LOOKAHEAD_NONE) {
      while (position < chunk.size) {
        const uint8_t byte = (uint8_t)chunk.data[position];
        if (byte >= 0x80 || next->transitions[byte] != next_state) {
          break;
        }
        ++position;
      }
    }
    state->dfa_state = next_state;
    iree_tokenizer_regex_accept(state, next->fallback_branch,
                                base_offset + position);
  }
  return iree_ok_status();
}

iree_status_t iree_tokenizer_regex_exec_feed(
    const iree_tokenizer_regex_dfa_t* dfa,
    iree_tokenizer_regex_exec_state_t* state, iree_string_view_t chunk,
    iree_host_size_t base_offset, const iree_tokenizer_regex_stride_t* stride,
    iree_tokenizer_regex_match_callback_fn_t callback, void* user_data) {
  IREE_RETURN_IF_ERROR(iree_tokenizer_regex_scan(dfa, state, chunk, base_offset,
                                                 stride, callback, user_data));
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
  const iree_host_size_t tail_start = total_length - available_tail.size;
  const bool requires_start =
      (dfa->header->flags & IREE_TOKENIZER_UTIL_REGEX_DFA_FLAG_ANCHORED) != 0;
  while (iree_tokenizer_regex_exec_has_pending(state)) {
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
      iree_tokenizer_regex_reset_to_start(state, dfa, total_length);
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
    iree_tokenizer_regex_reset_to_start(state, dfa, resume_position);
    // Replay the unconsumed suffix through the same scan loop. Do not update
    // the retained buffer: available_tail may point directly into it.
    IREE_RETURN_IF_ERROR(iree_tokenizer_regex_scan(
        dfa, state,
        iree_make_string_view(
            available_tail.data + (resume_position - tail_start),
            total_length - resume_position),
        resume_position, /*stride=*/NULL, callback, user_data));
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Convenience Wrappers
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_regex_exec(
    const iree_tokenizer_regex_dfa_t* dfa, iree_string_view_t text,
    iree_tokenizer_regex_match_callback_fn_t callback, void* user_data) {
  iree_tokenizer_regex_exec_state_t state;
  iree_tokenizer_regex_exec_initialize(&state, dfa);

  IREE_RETURN_IF_ERROR(iree_tokenizer_regex_exec_feed(
      dfa, &state, text, 0, /*stride=*/NULL, callback, user_data));

  return iree_tokenizer_regex_exec_finalize(dfa, &state, text.size, text,
                                            callback, user_data);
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
