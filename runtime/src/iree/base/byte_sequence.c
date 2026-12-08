// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/byte_sequence.h"

#include <string.h>

IREE_API_EXPORT void iree_byte_sequence_retain(iree_byte_sequence_t* sequence) {
  if (IREE_LIKELY(sequence)) {
    iree_atomic_ref_count_inc(&sequence->ref_count);
  }
}

IREE_API_EXPORT void iree_byte_sequence_release(
    iree_byte_sequence_t* sequence) {
  if (IREE_LIKELY(sequence) &&
      iree_atomic_ref_count_dec(&sequence->ref_count) == 1) {
    sequence->vtable->destroy(sequence);
  }
}

IREE_API_EXPORT uint64_t
iree_byte_sequence_length(const iree_byte_sequence_t* sequence) {
  IREE_ASSERT_ARGUMENT(sequence);
  return sequence->length;
}

IREE_API_EXPORT bool iree_byte_sequence_try_get_contiguous_span(
    const iree_byte_sequence_t* sequence, iree_const_byte_span_t* out_span) {
  IREE_ASSERT_ARGUMENT(sequence);
  IREE_ASSERT_ARGUMENT(out_span);
  *out_span = iree_const_byte_span_empty();
  return sequence->vtable->try_get_contiguous_span != NULL &&
         sequence->vtable->try_get_contiguous_span(sequence, out_span);
}

IREE_API_EXPORT bool iree_byte_sequence_try_get_contiguous_range(
    const iree_byte_sequence_t* sequence, uint64_t offset, uint64_t length,
    iree_const_byte_span_t* out_span) {
  IREE_ASSERT_ARGUMENT(sequence);
  IREE_ASSERT_ARGUMENT(out_span);
  *out_span = iree_const_byte_span_empty();
  const uint64_t source_length = iree_byte_sequence_length(sequence);
  if (offset > source_length || length > source_length - offset) {
    return false;
  }
  if (length == 0) {
    return true;
  }
  if (sequence->vtable->try_get_contiguous_range) {
    return sequence->vtable->try_get_contiguous_range(sequence, offset, length,
                                                      out_span);
  }
  iree_const_byte_span_t source = iree_const_byte_span_empty();
  if (!iree_byte_sequence_try_get_contiguous_span(sequence, &source)) {
    return false;
  }
  *out_span = iree_make_const_byte_span(source.data + (iree_host_size_t)offset,
                                        (iree_host_size_t)length);
  return true;
}

IREE_API_EXPORT iree_status_t
iree_byte_sequence_enumerate(const iree_byte_sequence_t* sequence,
                             iree_byte_sequence_segment_callback_t callback) {
  IREE_ASSERT_ARGUMENT(sequence);
  IREE_ASSERT_ARGUMENT(callback.fn);
  return sequence->vtable->enumerate(sequence, callback);
}

typedef struct iree_byte_sequence_range_t {
  // Logical offset of the next source segment.
  uint64_t source_offset;
  // Inclusive start of the requested source range.
  uint64_t begin;
  // Exclusive end of the requested source range.
  uint64_t end;
  // Callback borrowing intersecting source bytes.
  iree_byte_sequence_segment_callback_t callback;
} iree_byte_sequence_range_t;

static iree_status_t iree_byte_sequence_enumerate_range_segment(
    void* user_data, iree_const_byte_span_t segment) {
  iree_byte_sequence_range_t* range = (iree_byte_sequence_range_t*)user_data;
  const uint64_t source_offset = range->source_offset;
  const uint64_t source_end = source_offset + segment.data_length;
  range->source_offset = source_end;
  const uint64_t begin = iree_max(source_offset, range->begin);
  const uint64_t end = iree_min(source_end, range->end);
  if (begin >= end) {
    return iree_ok_status();
  }
  return range->callback.fn(
      range->callback.user_data,
      iree_make_const_byte_span(
          segment.data + (iree_host_size_t)(begin - source_offset),
          (iree_host_size_t)(end - begin)));
}

IREE_API_EXPORT iree_status_t iree_byte_sequence_enumerate_range(
    const iree_byte_sequence_t* sequence, uint64_t offset, uint64_t length,
    iree_byte_sequence_segment_callback_t callback) {
  IREE_ASSERT_ARGUMENT(sequence);
  IREE_ASSERT_ARGUMENT(callback.fn);
  const uint64_t source_length = iree_byte_sequence_length(sequence);
  if (offset > source_length || length > source_length - offset) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "byte sequence range offset %" PRIu64
                            " length %" PRIu64
                            " exceeds the source length %" PRIu64,
                            offset, length, source_length);
  }
  if (length == 0) {
    return iree_ok_status();
  }
  iree_const_byte_span_t span = iree_const_byte_span_empty();
  if (iree_byte_sequence_try_get_contiguous_span(sequence, &span)) {
    return callback.fn(
        callback.user_data,
        iree_make_const_byte_span(span.data + (iree_host_size_t)offset,
                                  (iree_host_size_t)length));
  }
  iree_byte_sequence_range_t range = {
      .source_offset = 0,
      .begin = offset,
      .end = offset + length,
      .callback = callback,
  };
  return iree_byte_sequence_enumerate(
      sequence, (iree_byte_sequence_segment_callback_t){
                    .fn = iree_byte_sequence_enumerate_range_segment,
                    .user_data = &range,
                });
}

static iree_status_t iree_byte_sequence_read_segment(
    void* user_data, iree_const_byte_span_t segment) {
  uint8_t** cursor = (uint8_t**)user_data;
  memcpy(*cursor, segment.data, segment.data_length);
  *cursor += segment.data_length;
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t
iree_byte_sequence_read(const iree_byte_sequence_t* sequence, uint64_t offset,
                        iree_byte_span_t target) {
  if (target.data_length && !target.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "non-empty byte sequence read requires storage");
  }
  uint8_t* cursor = target.data;
  return iree_byte_sequence_enumerate_range(
      sequence, offset, target.data_length,
      (iree_byte_sequence_segment_callback_t){
          .fn = iree_byte_sequence_read_segment,
          .user_data = &cursor,
      });
}

//===----------------------------------------------------------------------===//
// Allocator-owned span sequence
//===----------------------------------------------------------------------===//

typedef struct iree_owned_span_byte_sequence_t {
  // Byte sequence interface exposed to callers.
  iree_byte_sequence_t base;
  // Allocator owning both the wrapper and span data.
  iree_allocator_t host_allocator;
  // Contiguous immutable sequence contents.
  iree_byte_span_t span;
} iree_owned_span_byte_sequence_t;

static iree_owned_span_byte_sequence_t* iree_owned_span_byte_sequence_cast(
    iree_byte_sequence_t* IREE_RESTRICT base_sequence) {
  return (iree_owned_span_byte_sequence_t*)base_sequence;
}

static const iree_owned_span_byte_sequence_t*
iree_owned_span_byte_sequence_const_cast(
    const iree_byte_sequence_t* IREE_RESTRICT base_sequence) {
  return (const iree_owned_span_byte_sequence_t*)base_sequence;
}

static void iree_owned_span_byte_sequence_destroy(
    iree_byte_sequence_t* IREE_RESTRICT base_sequence) {
  iree_owned_span_byte_sequence_t* sequence =
      iree_owned_span_byte_sequence_cast(base_sequence);
  iree_allocator_t host_allocator = sequence->host_allocator;
  iree_allocator_free(host_allocator, sequence->span.data);
  iree_allocator_free(host_allocator, sequence);
}

static iree_status_t iree_owned_span_byte_sequence_enumerate(
    const iree_byte_sequence_t* base_sequence,
    iree_byte_sequence_segment_callback_t callback) {
  const iree_owned_span_byte_sequence_t* sequence =
      iree_owned_span_byte_sequence_const_cast(base_sequence);
  if (sequence->span.data_length == 0) {
    return iree_ok_status();
  }
  return callback.fn(callback.user_data,
                     iree_const_cast_byte_span(sequence->span));
}

static bool iree_owned_span_byte_sequence_try_get_contiguous_span(
    const iree_byte_sequence_t* base_sequence,
    iree_const_byte_span_t* out_span) {
  const iree_owned_span_byte_sequence_t* sequence =
      iree_owned_span_byte_sequence_const_cast(base_sequence);
  *out_span = iree_const_cast_byte_span(sequence->span);
  return true;
}

static const iree_byte_sequence_vtable_t iree_owned_span_byte_sequence_vtable =
    {
        .destroy = iree_owned_span_byte_sequence_destroy,
        .enumerate = iree_owned_span_byte_sequence_enumerate,
        .try_get_contiguous_span =
            iree_owned_span_byte_sequence_try_get_contiguous_span,
        .try_get_contiguous_range = NULL,
};

IREE_API_EXPORT iree_status_t iree_byte_sequence_create_from_span_move(
    iree_byte_span_t* inout_span, iree_allocator_t host_allocator,
    iree_byte_sequence_t** out_sequence) {
  IREE_ASSERT_ARGUMENT(inout_span);
  IREE_ASSERT_ARGUMENT(out_sequence);
  *out_sequence = NULL;
  if (inout_span->data_length > 0 && !inout_span->data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "non-empty byte span has NULL data");
  }

  iree_owned_span_byte_sequence_t* sequence = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      host_allocator, sizeof(*sequence), (void**)&sequence));
  iree_byte_sequence_initialize(&iree_owned_span_byte_sequence_vtable,
                                inout_span->data_length, &sequence->base);
  sequence->host_allocator = host_allocator;
  sequence->span = *inout_span;

  *inout_span = iree_byte_span_empty();
  *out_sequence = &sequence->base;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Concatenated sequence
//===----------------------------------------------------------------------===//

typedef struct iree_concat_byte_sequence_t {
  // Byte sequence interface exposed to callers.
  iree_byte_sequence_t base;
  // Allocator owning this wrapper and its trailing sequence pointer array.
  iree_allocator_t host_allocator;
  // Number of retained non-empty sequences in |sequences|.
  iree_host_size_t sequence_count;
  // Retained non-empty sequences in logical order.
  iree_byte_sequence_t* sequences[];
} iree_concat_byte_sequence_t;

static iree_concat_byte_sequence_t* iree_concat_byte_sequence_cast(
    iree_byte_sequence_t* IREE_RESTRICT base_sequence) {
  return (iree_concat_byte_sequence_t*)base_sequence;
}

static const iree_concat_byte_sequence_t* iree_concat_byte_sequence_const_cast(
    const iree_byte_sequence_t* IREE_RESTRICT base_sequence) {
  return (const iree_concat_byte_sequence_t*)base_sequence;
}

static void iree_concat_byte_sequence_destroy(
    iree_byte_sequence_t* IREE_RESTRICT base_sequence) {
  iree_concat_byte_sequence_t* sequence =
      iree_concat_byte_sequence_cast(base_sequence);
  iree_allocator_t host_allocator = sequence->host_allocator;
  for (iree_host_size_t i = 0; i < sequence->sequence_count; ++i) {
    iree_byte_sequence_release(sequence->sequences[i]);
  }
  iree_allocator_free(host_allocator, sequence);
}

static iree_status_t iree_concat_byte_sequence_enumerate(
    const iree_byte_sequence_t* base_sequence,
    iree_byte_sequence_segment_callback_t callback) {
  const iree_concat_byte_sequence_t* sequence =
      iree_concat_byte_sequence_const_cast(base_sequence);
  for (iree_host_size_t i = 0; i < sequence->sequence_count; ++i) {
    IREE_RETURN_IF_ERROR(
        iree_byte_sequence_enumerate(sequence->sequences[i], callback));
  }
  return iree_ok_status();
}

static bool iree_concat_byte_sequence_try_get_contiguous_range(
    const iree_byte_sequence_t* base_sequence, uint64_t offset, uint64_t length,
    iree_const_byte_span_t* out_span) {
  const iree_concat_byte_sequence_t* sequence =
      iree_concat_byte_sequence_const_cast(base_sequence);
  for (iree_host_size_t i = 0; i < sequence->sequence_count; ++i) {
    iree_byte_sequence_t* child = sequence->sequences[i];
    const uint64_t child_length = iree_byte_sequence_length(child);
    if (offset >= child_length) {
      offset -= child_length;
      continue;
    }
    if (length > child_length - offset) {
      return false;
    }
    return iree_byte_sequence_try_get_contiguous_range(child, offset, length,
                                                       out_span);
  }
  return false;
}

static const iree_byte_sequence_vtable_t iree_concat_byte_sequence_vtable = {
    .destroy = iree_concat_byte_sequence_destroy,
    .enumerate = iree_concat_byte_sequence_enumerate,
    .try_get_contiguous_span = NULL,
    .try_get_contiguous_range =
        iree_concat_byte_sequence_try_get_contiguous_range,
};

IREE_API_EXPORT iree_status_t iree_byte_sequence_create_concat(
    iree_host_size_t sequence_count, iree_byte_sequence_t* const* sequences,
    iree_allocator_t host_allocator, iree_byte_sequence_t** out_sequence) {
  IREE_ASSERT_ARGUMENT(sequence_count == 0 || sequences);
  IREE_ASSERT_ARGUMENT(out_sequence);
  *out_sequence = NULL;

  iree_host_size_t non_empty_count = 0;
  uint64_t total_length = 0;
  for (iree_host_size_t i = 0; i < sequence_count; ++i) {
    if (!sequences[i]) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "byte sequence %" PRIhsz " is NULL", i);
    }
    const uint64_t length = iree_byte_sequence_length(sequences[i]);
    if (UINT64_MAX - total_length < length) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "concatenated byte sequence length overflows");
    }
    total_length += length;
    non_empty_count += length != 0;
  }

  if (non_empty_count <= 1 && sequence_count != 0) {
    iree_byte_sequence_t* selected = sequences[0];
    for (iree_host_size_t i = 0; i < sequence_count; ++i) {
      if (iree_byte_sequence_length(sequences[i]) != 0) {
        selected = sequences[i];
        break;
      }
    }
    iree_byte_sequence_retain(selected);
    *out_sequence = selected;
    return iree_ok_status();
  }

  if (sequence_count == 0) {
    iree_byte_span_t empty_span = iree_byte_span_empty();
    return iree_byte_sequence_create_from_span_move(&empty_span, host_allocator,
                                                    out_sequence);
  }

  iree_concat_byte_sequence_t* sequence = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_struct_array(
      host_allocator, sizeof(*sequence), non_empty_count,
      sizeof(sequence->sequences[0]), (void**)&sequence));
  iree_byte_sequence_initialize(&iree_concat_byte_sequence_vtable, total_length,
                                &sequence->base);
  sequence->host_allocator = host_allocator;
  sequence->sequence_count = 0;
  for (iree_host_size_t i = 0; i < sequence_count; ++i) {
    if (iree_byte_sequence_length(sequences[i]) == 0) {
      continue;
    }
    iree_byte_sequence_retain(sequences[i]);
    sequence->sequences[sequence->sequence_count++] = sequences[i];
  }

  *out_sequence = &sequence->base;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Sliced sequence
//===----------------------------------------------------------------------===//

typedef struct iree_slice_byte_sequence_t {
  // Byte sequence interface exposed to callers.
  iree_byte_sequence_t base;
  // Allocator owning this wrapper.
  iree_allocator_t host_allocator;
  // Retained source containing the sliced logical bytes.
  iree_byte_sequence_t* source;
  // First logical source byte exposed by this slice.
  uint64_t source_offset;
} iree_slice_byte_sequence_t;

static iree_slice_byte_sequence_t* iree_slice_byte_sequence_cast(
    iree_byte_sequence_t* IREE_RESTRICT base_sequence) {
  return (iree_slice_byte_sequence_t*)base_sequence;
}

static const iree_slice_byte_sequence_t* iree_slice_byte_sequence_const_cast(
    const iree_byte_sequence_t* IREE_RESTRICT base_sequence) {
  return (const iree_slice_byte_sequence_t*)base_sequence;
}

static void iree_slice_byte_sequence_destroy(
    iree_byte_sequence_t* IREE_RESTRICT base_sequence) {
  iree_slice_byte_sequence_t* sequence =
      iree_slice_byte_sequence_cast(base_sequence);
  iree_allocator_t host_allocator = sequence->host_allocator;
  iree_byte_sequence_release(sequence->source);
  iree_allocator_free(host_allocator, sequence);
}

static iree_status_t iree_slice_byte_sequence_enumerate(
    const iree_byte_sequence_t* base_sequence,
    iree_byte_sequence_segment_callback_t callback) {
  const iree_slice_byte_sequence_t* sequence =
      iree_slice_byte_sequence_const_cast(base_sequence);
  return iree_byte_sequence_enumerate_range(
      sequence->source, sequence->source_offset,
      iree_byte_sequence_length(base_sequence), callback);
}

static bool iree_slice_byte_sequence_try_get_contiguous_span(
    const iree_byte_sequence_t* base_sequence,
    iree_const_byte_span_t* out_span) {
  const iree_slice_byte_sequence_t* sequence =
      iree_slice_byte_sequence_const_cast(base_sequence);
  return iree_byte_sequence_try_get_contiguous_range(
      sequence->source, sequence->source_offset,
      iree_byte_sequence_length(base_sequence), out_span);
}

static bool iree_slice_byte_sequence_try_get_contiguous_range(
    const iree_byte_sequence_t* base_sequence, uint64_t offset, uint64_t length,
    iree_const_byte_span_t* out_span) {
  const iree_slice_byte_sequence_t* sequence =
      iree_slice_byte_sequence_const_cast(base_sequence);
  return iree_byte_sequence_try_get_contiguous_range(
      sequence->source, sequence->source_offset + offset, length, out_span);
}

static const iree_byte_sequence_vtable_t iree_slice_byte_sequence_vtable = {
    .destroy = iree_slice_byte_sequence_destroy,
    .enumerate = iree_slice_byte_sequence_enumerate,
    .try_get_contiguous_span = iree_slice_byte_sequence_try_get_contiguous_span,
    .try_get_contiguous_range =
        iree_slice_byte_sequence_try_get_contiguous_range,
};

IREE_API_EXPORT iree_status_t iree_byte_sequence_create_slice(
    iree_byte_sequence_t* source, uint64_t offset, uint64_t length,
    iree_allocator_t host_allocator, iree_byte_sequence_t** out_sequence) {
  IREE_ASSERT_ARGUMENT(source);
  IREE_ASSERT_ARGUMENT(out_sequence);
  *out_sequence = NULL;
  const uint64_t source_length = iree_byte_sequence_length(source);
  if (offset > source_length || length > source_length - offset) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "byte sequence slice offset %" PRIu64
                            " length %" PRIu64
                            " exceeds the source length %" PRIu64,
                            offset, length, source_length);
  }
  if (offset == 0 && length == source_length) {
    iree_byte_sequence_retain(source);
    *out_sequence = source;
    return iree_ok_status();
  }

  iree_slice_byte_sequence_t* sequence = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      host_allocator, sizeof(*sequence), (void**)&sequence));
  iree_byte_sequence_initialize(&iree_slice_byte_sequence_vtable, length,
                                &sequence->base);
  sequence->host_allocator = host_allocator;
  sequence->source = source;
  iree_byte_sequence_retain(source);
  sequence->source_offset = offset;
  *out_sequence = &sequence->base;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Contiguous clone
//===----------------------------------------------------------------------===//

typedef struct iree_byte_sequence_clone_state_t {
  // Allocation being populated with sequence contents.
  iree_byte_span_t target_span;
  // Number of bytes populated in |target_span|.
  iree_host_size_t offset;
} iree_byte_sequence_clone_state_t;

static iree_status_t iree_byte_sequence_clone_segment(
    void* user_data, iree_const_byte_span_t segment) {
  iree_byte_sequence_clone_state_t* state =
      (iree_byte_sequence_clone_state_t*)user_data;
  IREE_ASSERT_GT(segment.data_length, 0);
  IREE_ASSERT(segment.data != NULL);
  IREE_ASSERT_LE(segment.data_length,
                 state->target_span.data_length - state->offset);
  memcpy(state->target_span.data + state->offset, segment.data,
         segment.data_length);
  state->offset += segment.data_length;
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_byte_sequence_clone(
    const iree_byte_sequence_t* sequence, iree_allocator_t host_allocator,
    iree_byte_span_t* out_span) {
  IREE_ASSERT_ARGUMENT(sequence);
  IREE_ASSERT_ARGUMENT(out_span);
  *out_span = iree_byte_span_empty();

  const uint64_t sequence_length = iree_byte_sequence_length(sequence);
  if (sequence_length > IREE_HOST_SIZE_MAX) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "byte sequence length exceeds the host addressable range");
  }
  if (sequence_length == 0) {
    return iree_ok_status();
  }

  iree_byte_sequence_clone_state_t state = {
      .target_span = iree_byte_span_empty(),
      .offset = 0,
  };
  state.target_span.data_length = (iree_host_size_t)sequence_length;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      host_allocator, state.target_span.data_length,
      (void**)&state.target_span.data));

  iree_byte_sequence_segment_callback_t callback = {
      .fn = iree_byte_sequence_clone_segment,
      .user_data = &state,
  };
  iree_status_t status = iree_byte_sequence_enumerate(sequence, callback);
  if (iree_status_is_ok(status)) {
    IREE_ASSERT_EQ(state.offset, state.target_span.data_length);
    *out_span = state.target_span;
  } else {
    iree_allocator_free(host_allocator, state.target_span.data);
  }
  return status;
}
