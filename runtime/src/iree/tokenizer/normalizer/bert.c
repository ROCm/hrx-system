// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/normalizer/bert.h"

#include <string.h>

#include "iree/base/internal/unicode.h"
#include "iree/base/internal/unicode_normalization.h"

//===----------------------------------------------------------------------===//
// BERT Normalizer Implementation
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_normalizer_bert_t {
  // Shared normalizer interface.
  iree_tokenizer_normalizer_t base;
  // Allocator owning this configuration.
  iree_allocator_t allocator;
  // Ordered cleanup, Han spacing, accent stripping, and lowercase policies.
  iree_tokenizer_bert_normalizer_flags_t flags;
} iree_tokenizer_normalizer_bert_t;

// Each starter needs at most four UTF-8 bytes even after lowercasing.
// The only expanding lowercase mapping, İ -> i + dot, needs three.
// A Han character additionally needs a space on each side.
#define IREE_BERT_MAX_STARTER_BYTES \
  (2 + IREE_UNICODE_MAX_CANONICAL_STARTERS * IREE_UNICODE_UTF8_MAX_BYTE_LENGTH)

// Keep a stream-safe run of surviving marks open for reordering. A scalar
// with no starter can extend that run by up to two marks before we emit
// the earliest ones. Discarded accents occupy no slots.
#define IREE_BERT_MARK_WINDOW 30
#define IREE_BERT_MARK_CAPACITY \
  (IREE_BERT_MARK_WINDOW + IREE_UNICODE_MAX_CANONICAL_LEADING_MARKS)

typedef struct iree_tokenizer_normalizer_bert_state_t {
  // Interface and back-pointer to the shared configuration.
  iree_tokenizer_normalizer_state_t base;
  // Immutable policies cached for use during emission.
  iree_tokenizer_bert_normalizer_flags_t flags;
  // Bytes left by a partial write of a starter expansion or ordered marks.
  char pending[IREE_BERT_MAX_STARTER_BYTES];
  // Encoded length of pending.
  uint8_t pending_length;
  // First pending byte to deliver.
  uint8_t pending_position;
  // Number of surviving nonstarters in canonical order.
  uint8_t mark_count;
  // First mark not yet rendered when output credit runs out.
  uint8_t mark_position;
  // Last combining class emitted from the open run, or zero for a new run.
  uint8_t emitted_class;
  // Immutable expansion indices. Present only when strip_accents is enabled.
  uint16_t marks[];
} iree_tokenizer_normalizer_bert_state_t;

static const iree_tokenizer_normalizer_vtable_t
    iree_tokenizer_normalizer_bert_vtable;

//===----------------------------------------------------------------------===//
// HuggingFace-Compatible Character Classification
//===----------------------------------------------------------------------===//

// BertNormalizer filters Cc, Cf and Co from unicode_categories 0.1.1.
// The general Other property also includes unassigned scalars, and newer
// Unicode tables classify additional scalars such as U+08E2 as format
// characters. Either change can silently turn an unknown word into a known
// one. Keep BERT's assigned set independent of the regex property tables.
static inline bool iree_tokenizer_bert_is_control(uint32_t codepoint) {
  if (codepoint < 0x20) {
    return codepoint != '\t' && codepoint != '\n' && codepoint != '\r';
  }
  if (codepoint < 0x600) {
    // DEL, C1 controls, and soft hyphen.
    return (codepoint >= 0x7F && codepoint <= 0x9F) || codepoint == 0xAD;
  }
  // Remaining format and private-use characters, in inclusive ranges.
  static const uint32_t ranges[][2] = {
      {0x600, 0x605},       {0x61C, 0x61C},     {0x6DD, 0x6DD},
      {0x70F, 0x70F},       {0x180E, 0x180E},   {0x200B, 0x200F},
      {0x202A, 0x202E},     {0x2060, 0x2064},   {0x2066, 0x206F},
      {0xE000, 0xF8FF},     {0xFEFF, 0xFEFF},   {0xFFF9, 0xFFFB},
      {0x110BD, 0x110BD},   {0x1BCA0, 0x1BCA3}, {0x1D173, 0x1D17A},
      {0xE0001, 0xE0001},   {0xE0020, 0xE007F}, {0xF0000, 0xFFFFD},
      {0x100000, 0x10FFFD},
  };
  iree_host_size_t low = 0;
  iree_host_size_t high = IREE_ARRAYSIZE(ranges);
  while (low < high) {
    iree_host_size_t mid = low + (high - low) / 2;
    if (codepoint < ranges[mid][0]) {
      high = mid;
    } else if (codepoint > ranges[mid][1]) {
      low = mid + 1;
    } else {
      return true;
    }
  }
  return false;
}

// The shared Han predicate includes CJK Extension E starting at U+2B820.
// BertNormalizer starts this range at U+2B920.
static inline bool iree_tokenizer_bert_is_chinese_char(uint32_t codepoint) {
  return iree_unicode_is_han(codepoint) &&
         !(codepoint >= 0x2B820 && codepoint < 0x2B920);
}

//===----------------------------------------------------------------------===//
// Pending Output Management
//===----------------------------------------------------------------------===//

// Flushes a partial UTF-8 write before accepting any more text.
static void iree_tokenizer_bert_emit_pending(
    iree_tokenizer_normalizer_bert_state_t* state,
    iree_mutable_string_view_t output, iree_host_size_t* written) {
  iree_host_size_t remaining = state->pending_length - state->pending_position;
  iree_host_size_t count = iree_min(output.size - *written, remaining);
  if (!count) {
    return;
  }
  memcpy(output.data + *written, state->pending + state->pending_position,
         count);
  *written += count;
  state->pending_position += (uint8_t)count;
  if (state->pending_position == state->pending_length) {
    state->pending_position = 0;
    state->pending_length = 0;
  }
}

// Lowercasing follows NFD and accent stripping. Write directly to a large
// output grant and use the small byte buffer only to bridge a short write.
static void iree_tokenizer_bert_emit(
    iree_tokenizer_normalizer_bert_state_t* state, const uint32_t* scalars,
    iree_host_size_t count, bool pad, iree_mutable_string_view_t output,
    iree_host_size_t* written) {
  bool direct = output.size - *written >= sizeof(state->pending);
  char* target = direct ? output.data + *written : state->pending;
  iree_host_size_t length = 0;
  if (pad) {
    target[length++] = ' ';
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    uint32_t lower[2] = {scalars[i]};
    iree_host_size_t lower_count = 1;
    if (state->flags & IREE_TOKENIZER_BERT_NORMALIZER_FLAG_LOWERCASE) {
      lower_count = iree_unicode_to_lower(scalars[i], lower);
    }
    for (iree_host_size_t j = 0; j < lower_count; ++j) {
      length +=
          (iree_host_size_t)iree_unicode_utf8_encode(lower[j], target + length);
    }
  }
  if (pad) {
    target[length++] = ' ';
  }
  if (direct) {
    *written += length;
  } else {
    state->pending_length = (uint8_t)length;
    iree_tokenizer_bert_emit_pending(state, output, written);
  }
}

// Closes the open run before a new starter or at the end of the stream.
// Once the cursor advances, pending owns any undelivered bytes of the mark.
static void iree_tokenizer_bert_emit_marks(
    iree_tokenizer_normalizer_bert_state_t* state,
    iree_mutable_string_view_t output, iree_host_size_t* written) {
  while (state->mark_position < state->mark_count && *written < output.size) {
    uint32_t scalar =
        iree_unicode_mark_scalar(state->marks[state->mark_position++]);
    iree_tokenizer_bert_emit(state, &scalar, 1, /*pad=*/false, output, written);
  }
  if (state->mark_position == state->mark_count) {
    state->mark_count = 0;
    state->mark_position = 0;
    state->emitted_class = 0;
  }
}

// Only a decomposition without a starter can overflow the ordering window.
// Release the smallest classes, keeping the rest available for reordering.
// This preserves unbounded ordered runs without retaining client input.
static IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD void
iree_tokenizer_bert_advance_marks(iree_tokenizer_normalizer_bert_state_t* state,
                                  iree_mutable_string_view_t output,
                                  iree_host_size_t* written) {
  uint8_t count = state->mark_count - IREE_BERT_MARK_WINDOW;
  uint32_t ready[IREE_UNICODE_MAX_CANONICAL_LEADING_MARKS];
  for (uint8_t i = 0; i < count; ++i) {
    ready[i] = iree_unicode_mark_scalar(state->marks[i]);
  }
  state->emitted_class = iree_unicode_mark_class(state->marks[count - 1]);
  iree_tokenizer_bert_emit(state, ready, count, /*pad=*/false, output, written);
  memmove(state->marks, state->marks + count,
          IREE_BERT_MARK_WINDOW * sizeof(state->marks[0]));
  state->mark_count = IREE_BERT_MARK_WINDOW;
}

//===----------------------------------------------------------------------===//
// VTable Implementation
//===----------------------------------------------------------------------===//

iree_status_t iree_tokenizer_normalizer_bert_allocate(
    iree_tokenizer_bert_normalizer_flags_t flags, iree_allocator_t allocator,
    iree_tokenizer_normalizer_t** out_normalizer) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_ASSERT_ARGUMENT(out_normalizer);
  *out_normalizer = NULL;

  iree_tokenizer_normalizer_bert_t* normalizer = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(allocator, sizeof(*normalizer),
                                (void**)&normalizer));

  iree_host_size_t state_size = sizeof(iree_tokenizer_normalizer_bert_state_t);
  if (flags & IREE_TOKENIZER_BERT_NORMALIZER_FLAG_STRIP_ACCENTS) {
    state_size += IREE_BERT_MARK_CAPACITY * sizeof(uint16_t);
  }
  iree_tokenizer_normalizer_initialize(
      &normalizer->base, &iree_tokenizer_normalizer_bert_vtable, state_size);
  normalizer->allocator = allocator;
  normalizer->flags = flags;

  *out_normalizer = &normalizer->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_normalizer_bert_destroy(
    iree_tokenizer_normalizer_t* normalizer) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_normalizer_bert_t* self =
      (iree_tokenizer_normalizer_bert_t*)normalizer;
  iree_allocator_t allocator = self->allocator;
  iree_allocator_free(allocator, self);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_tokenizer_normalizer_bert_state_initialize(
    const iree_tokenizer_normalizer_t* normalizer, void* storage,
    iree_tokenizer_normalizer_state_t** out_state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  const iree_tokenizer_normalizer_bert_t* bert_normalizer =
      (const iree_tokenizer_normalizer_bert_t*)normalizer;
  iree_tokenizer_normalizer_bert_state_t* state =
      (iree_tokenizer_normalizer_bert_state_t*)storage;
  memset(state, 0, sizeof(*state));
  state->base.normalizer = normalizer;
  // Cache flags in state for fast access during processing.
  state->flags = bert_normalizer->flags;
  *out_state = &state->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_normalizer_bert_state_deinitialize(
    iree_tokenizer_normalizer_state_t* state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  (void)state;
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_tokenizer_normalizer_bert_state_process(
    iree_tokenizer_normalizer_state_t* base_state, iree_string_view_t input,
    iree_mutable_string_view_t output, iree_tokenizer_normalizer_flags_t flags,
    iree_host_size_t* IREE_RESTRICT out_consumed,
    iree_host_size_t* IREE_RESTRICT out_written) {
  iree_tokenizer_normalizer_bert_state_t* state =
      (iree_tokenizer_normalizer_bert_state_t*)base_state;
  const iree_tokenizer_bert_normalizer_flags_t policies = state->flags;
  if (policies == IREE_TOKENIZER_BERT_NORMALIZER_FLAG_NONE) {
    iree_host_size_t count = iree_min(input.size, output.size);
    memcpy(output.data, input.data, count);
    *out_consumed = *out_written = count;
    return iree_ok_status();
  }

  const bool strip =
      (policies & IREE_TOKENIZER_BERT_NORMALIZER_FLAG_STRIP_ACCENTS) != 0;
  iree_host_size_t position = 0;
  iree_host_size_t written = 0;
  iree_tokenizer_bert_emit_pending(state, output, &written);
  iree_status_t status = iree_ok_status();
  while (position < input.size && written < output.size &&
         iree_status_is_ok(status)) {
    iree_host_size_t next = position;
    uint32_t scalar = (uint8_t)input.data[position];
    if (scalar >= 0x20 && scalar < 0x7F) {
      // Every printable ASCII byte, including space, survives cleanup as-is.
      ++next;
    } else {
      scalar = iree_unicode_utf8_decode(input, &next);
      if (policies & IREE_TOKENIZER_BERT_NORMALIZER_FLAG_CLEAN_TEXT) {
        // Control removal precedes NFD and leaves any mark run open. VT,
        // FF and NEL are removed even though they also count as whitespace.
        if (scalar == IREE_UNICODE_REPLACEMENT_CHAR ||
            iree_tokenizer_bert_is_control(scalar)) {
          position = next;
          continue;
        }
        if (iree_unicode_is_whitespace(scalar)) {
          scalar = ' ';
        }
      }
    }

    // Every surviving ASCII byte is a starter with a single output byte.
    if (scalar < 0x80 && !state->mark_count) {
      if ((policies & IREE_TOKENIZER_BERT_NORMALIZER_FLAG_LOWERCASE) &&
          scalar >= 'A' && scalar <= 'Z') {
        scalar += 'a' - 'A';
      }
      output.data[written++] = (char)scalar;
      position = next;
      continue;
    }

    bool pad =
        (policies & IREE_TOKENIZER_BERT_NORMALIZER_FLAG_HANDLE_CHINESE_CHARS) &&
        iree_tokenizer_bert_is_chinese_char(scalar);
    if (!strip) {
      iree_tokenizer_bert_emit(state, &scalar, 1, pad, output, &written);
    } else {
      iree_unicode_decomposition_t expanded = iree_unicode_decompose(scalar);
      if (expanded.starter_count) {
        // Even a subsequently filtered starter such as U+034F closes the
        // previous run. Leave the new input unconsumed until that run drains.
        if (state->mark_count) {
          iree_tokenizer_bert_emit_marks(state, output, &written);
          if (written == output.size) {
            break;
          }
        }
        uint8_t kept = 0;
        for (uint8_t i = 0; i < expanded.starter_count; ++i) {
          if (!iree_unicode_is_mark_nonspacing(expanded.starters[i])) {
            expanded.starters[kept++] = expanded.starters[i];
          }
        }
        // Padded Han ideographs have only a starter, even when mapped.
        iree_tokenizer_bert_emit(state, expanded.starters, kept, pad, output,
                                 &written);
      }
      // Filtering out Mn commutes with stable ordering inside a run.
      // Reject only a mark that would cross an already emitted prefix.
      for (uint8_t i = 0; i < expanded.mark_count; ++i) {
        uint16_t mark = expanded.first_mark + i;
        if (iree_unicode_is_mark_nonspacing(iree_unicode_mark_scalar(mark))) {
          continue;
        }
        if (state->emitted_class &&
            iree_unicode_mark_class(mark) < state->emitted_class) {
          status = iree_make_status(
              IREE_STATUS_RESOURCE_EXHAUSTED,
              "BERT normalization cannot move U+%04X across more than %d "
              "retained nonstarters",
              (unsigned)iree_unicode_mark_scalar(mark), IREE_BERT_MARK_WINDOW);
          break;
        }
        iree_unicode_insert_mark(mark, state->marks, state->mark_count++);
      }
      if (state->mark_count > IREE_BERT_MARK_WINDOW) {
        iree_tokenizer_bert_advance_marks(state, output, &written);
      }
    }
    position = next;
  }
  *out_consumed = position;
  *out_written = written;
  return status;
}

static iree_status_t iree_tokenizer_normalizer_bert_state_finalize(
    iree_tokenizer_normalizer_state_t* base_state,
    iree_mutable_string_view_t output,
    iree_host_size_t* IREE_RESTRICT out_written) {
  iree_tokenizer_normalizer_bert_state_t* state =
      (iree_tokenizer_normalizer_bert_state_t*)base_state;
  iree_host_size_t written = 0;
  iree_tokenizer_bert_emit_pending(state, output, &written);
  iree_tokenizer_bert_emit_marks(state, output, &written);
  *out_written = written;
  return iree_ok_status();
}

static bool iree_tokenizer_normalizer_bert_state_has_pending(
    const iree_tokenizer_normalizer_state_t* base_state) {
  const iree_tokenizer_normalizer_bert_state_t* state =
      (const iree_tokenizer_normalizer_bert_state_t*)base_state;
  return state->pending_length || state->mark_count;
}

static const iree_tokenizer_normalizer_vtable_t
    iree_tokenizer_normalizer_bert_vtable = {
        .destroy = iree_tokenizer_normalizer_bert_destroy,
        .state_initialize = iree_tokenizer_normalizer_bert_state_initialize,
        .state_deinitialize = iree_tokenizer_normalizer_bert_state_deinitialize,
        .state_process = iree_tokenizer_normalizer_bert_state_process,
        .state_finalize = iree_tokenizer_normalizer_bert_state_finalize,
        .state_has_pending = iree_tokenizer_normalizer_bert_state_has_pending,
};
