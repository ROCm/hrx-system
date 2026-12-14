// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Bounded bytecode decoding with structured malformed-input diagnostics.

#ifndef LOOM_FORMAT_BYTECODE_READER_DECODER_H_
#define LOOM_FORMAT_BYTECODE_READER_DECODER_H_

#include "iree/base/api.h"
#include "loom/error/parameter.h"
#include "loom/format/bytecode/diagnostic.h"
#include "loom/format/bytecode/varint.h"

#ifdef __cplusplus
extern "C" {
#endif

// Input and diagnostic state shared by bounded cursors in one public read.
//
// The decoder borrows all input, storage, and result state. Private readers
// return boolean completion; false stops decoding after a diagnostic or an
// infrastructure failure. Only the latter owns a status, consumed exactly once
// by the public invocation. Subordinate readers borrow this same decoder.
typedef struct loom_bytecode_reader_decoder_t {
  // Structured diagnostic destination and input identity.
  loom_bytecode_reader_diagnostic_context_t diagnostic_context;
  // Caller-owned number of emitted error diagnostics.
  uint32_t* error_count;
  // Borrowed for complete module or selected symbol reads. Indexing and
  // signature comparison retain opaque register identities.
  const struct loom_low_repr_environment_t* low_repr_environment;
  // Last register descriptor set resolved in that environment.
  const struct loom_low_repr_descriptor_set_t* register_descriptor_set;
  // Owned allocation or sink failure, transferred by consume_status.
  iree_status_t status;
} loom_bytecode_reader_decoder_t;

// Initializes a bounded decoder over caller-owned diagnostic state.
static inline void loom_bytecode_reader_decoder_initialize(
    loom_diagnostic_sink_t sink, iree_string_view_t filename,
    uint32_t* error_count, loom_bytecode_reader_decoder_t* out_decoder) {
  *out_decoder = (loom_bytecode_reader_decoder_t){
      /*.diagnostic_context=*/
      {
          /*.sink=*/sink,
          /*.filename=*/filename,
      },
      /*.error_count=*/error_count,
      /*.low_repr_environment=*/NULL,
      /*.register_descriptor_set=*/NULL,
      /*.status=*/iree_ok_status(),
  };
}

// Transfers the pending infrastructure failure and clears its ownership.
// Diagnosed malformed input does not produce a status.
static inline iree_status_t loom_bytecode_reader_consume_status(
    loom_bytecode_reader_decoder_t* decoder) {
  iree_status_t status = decoder->status;
  decoder->status = iree_ok_status();
  return status;
}

// Takes an infrastructure operation's status. A failure terminates the private
// read immediately, so the decoder owns at most one failure at a time.
static inline bool loom_bytecode_reader_check_status(
    loom_bytecode_reader_decoder_t* decoder, iree_status_t status) {
  if (IREE_UNLIKELY(!iree_status_is_ok(status))) {
    decoder->status = status;
    return false;
  }
  return true;
}

// Propagates private decoding completion without encoding rejection in a
// status. Allocation and other infrastructure calls use check_status first.
#define LOOM_BYTECODE_RETURN_IF_REJECTED(expr) \
  do {                                         \
    if (IREE_UNLIKELY(!(expr))) {              \
      return false;                            \
    }                                          \
  } while (0)

// Bounded cursor over one named bytecode range.
typedef struct loom_bytecode_reader_cursor_t {
  // Raw bounded cursor over the range bytes.
  loom_bytecode_cursor_t cursor;
  // Absolute file offset corresponding to cursor byte zero.
  uint64_t absolute_offset;
  // Human-readable range name used in diagnostics.
  iree_string_view_t range_name;
} loom_bytecode_reader_cursor_t;

// Initializes a bounded cursor over one bytecode range.
static inline void loom_bytecode_reader_cursor_initialize(
    const uint8_t* data, iree_host_size_t length, uint64_t absolute_offset,
    iree_string_view_t range_name, loom_bytecode_reader_cursor_t* out_cursor) {
  loom_bytecode_cursor_initialize(data, length, &out_cursor->cursor);
  out_cursor->absolute_offset = absolute_offset;
  out_cursor->range_name = range_name;
}

// Returns the cursor position as an absolute file byte offset.
static inline uint64_t loom_bytecode_reader_cursor_absolute_position(
    const loom_bytecode_reader_cursor_t* cursor) {
  return cursor->absolute_offset + (uint64_t)cursor->cursor.position;
}

// Error emitters stay out of line so parameter and diagnostic construction
// cannot inflate the hot parsing paths under LTO.
//
// Emits a structured bytecode error and increments the public error count.
//
// Always returns false. Successful diagnostic delivery leaves the status OK;
// a sink failure is retained unchanged for the owning public invocation.
IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD bool
loom_bytecode_reader_emit_error(loom_bytecode_reader_decoder_t* decoder,
                                const loom_error_def_t* error,
                                const loom_diagnostic_param_t* params,
                                iree_host_size_t param_count, uint64_t offset,
                                uint64_t length);

// Emits a truncated-range diagnostic at |offset|.
IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD bool
loom_bytecode_reader_emit_unexpected_end(
    loom_bytecode_reader_decoder_t* decoder, uint64_t offset, uint64_t needed,
    uint64_t available);

// Emits the structured diagnostic for a non-complete raw varint outcome.
IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD bool
loom_bytecode_reader_emit_invalid_varint(
    loom_bytecode_reader_decoder_t* decoder, uint64_t offset,
    loom_varint_decode_result_t result);

// Emits an invalid table-field diagnostic.
IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD bool
loom_bytecode_reader_emit_invalid_field(loom_bytecode_reader_decoder_t* decoder,
                                        iree_string_view_t section_name,
                                        iree_string_view_t table_name,
                                        uint64_t record_index,
                                        iree_string_view_t field_name,
                                        uint64_t offset,
                                        iree_string_view_t failure_code);

// Emits an invalid byte-range diagnostic.
IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD bool
loom_bytecode_reader_emit_range_error(loom_bytecode_reader_decoder_t* decoder,
                                      iree_string_view_t range_name,
                                      uint64_t offset, uint64_t length,
                                      uint64_t container_length);

// Emits a table-count limit diagnostic.
IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD bool
loom_bytecode_reader_emit_count_exceeds(loom_bytecode_reader_decoder_t* decoder,
                                        iree_string_view_t table_name,
                                        uint64_t count, uint64_t limit,
                                        uint64_t offset);

// Validates that |count| entries and required trailing bytes can fit in the
// unread cursor range. The division-based bound avoids multiplying an
// untrusted count and must run before any count-sized allocation.
static IREE_ATTRIBUTE_ALWAYS_INLINE bool
loom_bytecode_reader_validate_count_bytes(
    loom_bytecode_reader_decoder_t* decoder,
    const loom_bytecode_reader_cursor_t* cursor, iree_string_view_t table_name,
    uint64_t count, uint64_t minimum_entry_length,
    uint64_t minimum_trailing_length, uint64_t count_offset) {
  IREE_ASSERT(minimum_entry_length > 0);
  const uint64_t remaining = loom_bytecode_cursor_remaining(&cursor->cursor);
  if (minimum_trailing_length > remaining) {
    return loom_bytecode_reader_emit_unexpected_end(
        decoder, loom_bytecode_reader_cursor_absolute_position(cursor),
        minimum_trailing_length, remaining);
  }
  const uint64_t count_limit =
      (remaining - minimum_trailing_length) / minimum_entry_length;
  if (count > count_limit) {
    return loom_bytecode_reader_emit_count_exceeds(decoder, table_name, count,
                                                   count_limit, count_offset);
  }
  return true;
}

// Emits an out-of-range table-reference diagnostic.
IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD bool
loom_bytecode_reader_emit_table_ref(loom_bytecode_reader_decoder_t* decoder,
                                    iree_string_view_t table_name,
                                    uint64_t reference_id, uint64_t table_count,
                                    uint64_t offset);

// Emits an out-of-range dense-enum diagnostic.
IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD bool
loom_bytecode_reader_emit_enum_value(loom_bytecode_reader_decoder_t* decoder,
                                     iree_string_view_t field_name,
                                     uint64_t actual_value, uint64_t case_count,
                                     uint64_t offset);

// Reads an unsigned byte from |cursor|.
static inline bool loom_bytecode_reader_read_u8(
    loom_bytecode_reader_decoder_t* decoder,
    loom_bytecode_reader_cursor_t* cursor, uint8_t* out_value) {
  if (IREE_LIKELY(loom_bytecode_cursor_read_u8(&cursor->cursor, out_value))) {
    return true;
  }
  return loom_bytecode_reader_emit_unexpected_end(
      decoder, loom_bytecode_reader_cursor_absolute_position(cursor), 1,
      loom_bytecode_cursor_remaining(&cursor->cursor));
}

// Reads a little-endian unsigned 16-bit integer from |cursor|.
static inline bool loom_bytecode_reader_read_u16_le(
    loom_bytecode_reader_decoder_t* decoder,
    loom_bytecode_reader_cursor_t* cursor, uint16_t* out_value) {
  if (IREE_LIKELY(
          loom_bytecode_cursor_read_u16_le(&cursor->cursor, out_value))) {
    return true;
  }
  return loom_bytecode_reader_emit_unexpected_end(
      decoder, loom_bytecode_reader_cursor_absolute_position(cursor), 2,
      loom_bytecode_cursor_remaining(&cursor->cursor));
}

// Reads a little-endian unsigned 32-bit integer from |cursor|.
static inline bool loom_bytecode_reader_read_u32_le(
    loom_bytecode_reader_decoder_t* decoder,
    loom_bytecode_reader_cursor_t* cursor, uint32_t* out_value) {
  if (IREE_LIKELY(
          loom_bytecode_cursor_read_u32_le(&cursor->cursor, out_value))) {
    return true;
  }
  return loom_bytecode_reader_emit_unexpected_end(
      decoder, loom_bytecode_reader_cursor_absolute_position(cursor), 4,
      loom_bytecode_cursor_remaining(&cursor->cursor));
}

// Reads a little-endian unsigned 64-bit integer from |cursor|.
static inline bool loom_bytecode_reader_read_u64_le(
    loom_bytecode_reader_decoder_t* decoder,
    loom_bytecode_reader_cursor_t* cursor, uint64_t* out_value) {
  if (IREE_LIKELY(
          loom_bytecode_cursor_read_u64_le(&cursor->cursor, out_value))) {
    return true;
  }
  return loom_bytecode_reader_emit_unexpected_end(
      decoder, loom_bytecode_reader_cursor_absolute_position(cursor), 8,
      loom_bytecode_cursor_remaining(&cursor->cursor));
}

// Reads a canonical unsigned LEB128 integer with guaranteed successful-path
// inlining for measured parser inner loops.
static IREE_ATTRIBUTE_ALWAYS_INLINE bool
loom_bytecode_reader_read_uvarint_inline(
    loom_bytecode_reader_decoder_t* decoder,
    loom_bytecode_reader_cursor_t* cursor, uint64_t* out_value) {
  const uint64_t offset = loom_bytecode_reader_cursor_absolute_position(cursor);
  const loom_varint_decode_result_t result =
      loom_uvarint_decode(&cursor->cursor, out_value);
  if (IREE_LIKELY(result == LOOM_VARINT_DECODE_COMPLETE)) {
    return true;
  }
  return loom_bytecode_reader_emit_invalid_varint(decoder, offset, result);
}

// Reads a canonical unsigned LEB128 integer from |cursor| while allowing the
// compiler to outline the wrapper in code-size-sensitive grammars.
static inline bool loom_bytecode_reader_read_uvarint(
    loom_bytecode_reader_decoder_t* decoder,
    loom_bytecode_reader_cursor_t* cursor, uint64_t* out_value) {
  return loom_bytecode_reader_read_uvarint_inline(decoder, cursor, out_value);
}

// Reads a canonical zigzag-encoded signed LEB128 integer from |cursor|.
static inline bool loom_bytecode_reader_read_svarint(
    loom_bytecode_reader_decoder_t* decoder,
    loom_bytecode_reader_cursor_t* cursor, int64_t* out_value) {
  uint64_t zigzag = 0;
  LOOM_BYTECODE_RETURN_IF_REJECTED(
      loom_bytecode_reader_read_uvarint(decoder, cursor, &zigzag));
  *out_value = (int64_t)((zigzag >> 1) ^ -(zigzag & 1));
  return true;
}

// Reads a borrowed byte span from |cursor|.
static inline bool loom_bytecode_reader_read_span(
    loom_bytecode_reader_decoder_t* decoder,
    loom_bytecode_reader_cursor_t* cursor, uint64_t length,
    iree_const_byte_span_t* out_span) {
  if (IREE_UNLIKELY(length > (uint64_t)IREE_HOST_SIZE_MAX)) {
    return loom_bytecode_reader_emit_range_error(
        decoder, cursor->range_name,
        loom_bytecode_reader_cursor_absolute_position(cursor), length,
        cursor->absolute_offset + cursor->cursor.length);
  }
  const iree_host_size_t host_length = (iree_host_size_t)length;
  if (IREE_LIKELY(loom_bytecode_cursor_read_span(&cursor->cursor, host_length,
                                                 out_span))) {
    return true;
  }
  return loom_bytecode_reader_emit_unexpected_end(
      decoder, loom_bytecode_reader_cursor_absolute_position(cursor), length,
      loom_bytecode_cursor_remaining(&cursor->cursor));
}

// Requires that |cursor| has no unread trailing bytes.
static inline bool loom_bytecode_reader_expect_empty(
    loom_bytecode_reader_decoder_t* decoder,
    loom_bytecode_reader_cursor_t* cursor, iree_string_view_t table_name) {
  if (IREE_LIKELY(loom_bytecode_cursor_is_empty(&cursor->cursor))) {
    return true;
  }
  return loom_bytecode_reader_emit_invalid_field(
      decoder, cursor->range_name, table_name, 0, IREE_SV("trailing_bytes"),
      loom_bytecode_reader_cursor_absolute_position(cursor),
      IREE_SV("section_has_unread_trailing_bytes"));
}

// Validates a relative byte range against its containing byte length.
static inline bool loom_bytecode_reader_validate_range(
    loom_bytecode_reader_decoder_t* decoder, iree_string_view_t range_name,
    uint64_t offset, uint64_t length, uint64_t container_length) {
  if (IREE_UNLIKELY(length > UINT64_MAX - offset ||
                    offset + length > container_length)) {
    return loom_bytecode_reader_emit_range_error(decoder, range_name, offset,
                                                 length, container_length);
  }
  return true;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_FORMAT_BYTECODE_READER_DECODER_H_
