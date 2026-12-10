// Copyright 2024 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/io/vec_stream.h"

//===----------------------------------------------------------------------===//
// iree_io_vec_stream_t
//===----------------------------------------------------------------------===//

#define IREE_IO_VEC_BLOCK_ALIGNMENT 16
#define IREE_IO_VEC_BLOCK_MIN_SIZE 1024

// Metadata and storage for a block.
// Block sizes provided by users include the metadata so that users can pick
// bucketing allocator-friendly sizes and not end up tripping into the next
// bucket. This means each block actually stores a bit less than whatever they
// request. Use IREE_IO_VEC_BLOCK_STORAGE_CAPACITY to determine the actual
// storage capacity per block based on a block size.
typedef struct iree_io_vec_block_t {
  // Next block in the stream's block linked list.
  struct iree_io_vec_block_t* next;
  // Previous block in the stream's block linked list.
  struct iree_io_vec_block_t* prev;
  // Global offset within the stream.
  iree_io_stream_pos_t offset;
  // Capacity of the block storage in bytes.
  iree_host_size_t capacity;
  // Current length of the block storage in bytes.
  // This will be under capacity if the block is at the end of the stream.
  iree_host_size_t length;
  // Block contents of size capacity.
  iree_alignas(IREE_IO_VEC_BLOCK_ALIGNMENT) uint8_t contents[/*capacity*/];
} iree_io_vec_block_t;

#define IREE_IO_VEC_BLOCK_STORAGE_CAPACITY(block_size) \
  ((block_size) - offsetof(iree_io_vec_block_t, contents))

typedef struct iree_io_vec_stream_t {
  // Base stream interface and reference count.
  iree_io_stream_t base;
  // Allocator owning the stream and its detached or retained blocks.
  iree_allocator_t host_allocator;
  // Current offset within the stream. block_pos is the block containing the
  // offset.
  iree_io_stream_pos_t offset;
  // Total length of the stream. The available capacity of all blocks allocated
  // will be greater than or equal to this.
  iree_io_stream_pos_t length;
  // Size of each block allocated in bytes.
  // Uniform block sizing prevents allocator fragmentation.
  iree_host_size_t block_size;
  // Head of the block linked list, NULL if none allocated.
  iree_io_vec_block_t* block_head;
  // Tail of the block linked list, NULL if none allocated.
  iree_io_vec_block_t* block_tail;
  // Block containing the current stream offset, NULL if none allocated.
  iree_io_vec_block_t* block_pos;
  // Unpublished capacity returned by begin_write, or zero when inactive.
  iree_host_size_t pending_write_capacity;
} iree_io_vec_stream_t;

static const iree_io_stream_vtable_t iree_io_vec_stream_vtable;

static iree_io_vec_stream_t* iree_io_vec_stream_cast(
    iree_io_stream_t* IREE_RESTRICT base_stream) {
  return (iree_io_vec_stream_t*)base_stream;
}

static void iree_io_vec_stream_assert_valid(iree_io_vec_stream_t* stream);

static iree_status_t iree_io_vec_stream_validate_no_pending_write(
    const iree_io_vec_stream_t* stream) {
  if (stream->pending_write_capacity) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "a direct write is pending");
  }
  return iree_ok_status();
}

static void iree_io_vec_block_list_free(iree_io_vec_block_t* block,
                                        iree_allocator_t host_allocator) {
  while (block) {
    iree_io_vec_block_t* next = block->next;
    iree_allocator_free(host_allocator, block);
    block = next;
  }
}

IREE_API_EXPORT iree_status_t iree_io_vec_stream_create(
    iree_io_stream_mode_t mode, iree_host_size_t block_size,
    iree_allocator_t host_allocator, iree_io_stream_t** out_stream) {
  IREE_ASSERT_ARGUMENT(out_stream);
  *out_stream = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);
  block_size =
      iree_max(IREE_IO_VEC_BLOCK_MIN_SIZE,
               iree_host_align(block_size, IREE_IO_VEC_BLOCK_ALIGNMENT));
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, (int64_t)block_size);

  iree_io_vec_stream_t* stream = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc_uninitialized(host_allocator, sizeof(*stream),
                                              (void**)&stream));
  iree_atomic_ref_count_init(&stream->base.ref_count);
  stream->base.vtable = &iree_io_vec_stream_vtable;
  stream->base.mode = mode;
  stream->host_allocator = host_allocator;
  stream->offset = 0;
  stream->length = 0;
  stream->block_size = block_size;
  stream->block_head = stream->block_tail = stream->block_pos = NULL;
  stream->pending_write_capacity = 0;

  *out_stream = &stream->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_io_vec_stream_destroy(
    iree_io_stream_t* IREE_RESTRICT base_stream) {
  iree_io_vec_stream_t* stream = iree_io_vec_stream_cast(base_stream);
  iree_allocator_t host_allocator = stream->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_io_vec_block_list_free(stream->block_head, host_allocator);
  iree_allocator_free(host_allocator, stream);

  IREE_TRACE_ZONE_END(z0);
}

IREE_API_EXPORT iree_status_t iree_io_vec_stream_enumerate_blocks(
    iree_io_stream_t* base_stream, iree_io_vec_stream_callback_fn_t callback,
    void* user_data) {
  IREE_ASSERT_ARGUMENT(base_stream);
  iree_io_vec_stream_t* stream = iree_io_vec_stream_cast(base_stream);
  IREE_RETURN_IF_ERROR(iree_io_vec_stream_validate_no_pending_write(stream));
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, (int64_t)stream->length);

  iree_status_t status = iree_ok_status();
  for (iree_io_vec_block_t* block = stream->block_head; block != NULL;
       block = block->next) {
    status = callback(
        user_data, iree_make_const_byte_span(block->contents, block->length));
    if (!iree_status_is_ok(status)) {
      break;
    }
  }

  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_io_vec_stream_begin_write(
    iree_io_stream_t* base_stream, iree_byte_span_t* out_span) {
  IREE_ASSERT_ARGUMENT(base_stream);
  IREE_ASSERT_ARGUMENT(out_span);
  *out_span = iree_byte_span_empty();
  iree_io_vec_stream_t* stream = iree_io_vec_stream_cast(base_stream);
  if (!iree_all_bits_set(base_stream->mode, IREE_IO_STREAM_MODE_WRITABLE)) {
    return iree_make_status(IREE_STATUS_PERMISSION_DENIED,
                            "direct writes require a writable vec stream");
  }
  if (stream->pending_write_capacity) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "a direct write is already pending");
  }
  if (stream->offset != stream->length) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "direct writes require end-of-stream position; offset %" PRIu64
        " and length %" PRIu64,
        stream->offset, stream->length);
  }
  if (stream->length == INT64_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "vec stream has reached maximum length");
  }

  iree_io_vec_block_t* block = stream->block_tail;
  if (!block || block->length == block->capacity) {
    IREE_TRACE_ZONE_BEGIN(z0);
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_allocator_malloc_uninitialized(
                stream->host_allocator, stream->block_size, (void**)&block));
    block->next = NULL;
    block->prev = stream->block_tail;
    block->offset = stream->length;
    block->capacity = IREE_IO_VEC_BLOCK_STORAGE_CAPACITY(stream->block_size);
    block->length = 0;
    if (stream->block_tail) {
      stream->block_tail->next = block;
    } else {
      stream->block_head = block;
      stream->block_pos = block;
    }
    stream->block_tail = block;
    IREE_TRACE_ZONE_END(z0);
  }

  stream->pending_write_capacity =
      iree_min(block->capacity - block->length,
               (iree_host_size_t)(INT64_MAX - stream->length));
  *out_span = iree_make_byte_span(block->contents + block->length,
                                  stream->pending_write_capacity);
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_io_vec_stream_commit_write(
    iree_io_stream_t* base_stream, iree_host_size_t length) {
  IREE_ASSERT_ARGUMENT(base_stream);
  iree_io_vec_stream_t* stream = iree_io_vec_stream_cast(base_stream);
  if (!stream->pending_write_capacity) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "no direct write is pending");
  }
  if (length > stream->pending_write_capacity) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "direct write length %" PRIhsz
                            " exceeds reserved capacity %" PRIhsz,
                            length, stream->pending_write_capacity);
  }

  stream->pending_write_capacity = 0;
  iree_io_vec_block_t* block = stream->block_tail;
  if (!length) {
    // A zero-length tail was allocated solely for this reservation. Remove it
    // so block enumeration and moved byte sequences never expose empty
    // segments.
    if (!block->length) {
      stream->block_tail = block->prev;
      if (stream->block_tail) {
        stream->block_tail->next = NULL;
        stream->block_pos = stream->block_tail;
      } else {
        stream->block_head = NULL;
        stream->block_pos = NULL;
      }
      iree_allocator_free(stream->host_allocator, block);
    }
    return iree_ok_status();
  }

  block->length += length;
  stream->length += length;
  stream->offset = stream->length;
  stream->block_pos = block;
  iree_io_vec_stream_assert_valid(stream);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Moved vector stream byte sequence
//===----------------------------------------------------------------------===//

typedef struct iree_io_vec_stream_byte_sequence_t {
  // Byte sequence interface exposed to callers.
  iree_byte_sequence_t base;
  // Allocator owning both the wrapper and detached stream blocks.
  iree_allocator_t host_allocator;
  // Head of the detached block list or NULL when empty.
  iree_io_vec_block_t* block_head;
} iree_io_vec_stream_byte_sequence_t;

static iree_io_vec_stream_byte_sequence_t*
iree_io_vec_stream_byte_sequence_cast(
    iree_byte_sequence_t* IREE_RESTRICT base_sequence) {
  return (iree_io_vec_stream_byte_sequence_t*)base_sequence;
}

static const iree_io_vec_stream_byte_sequence_t*
iree_io_vec_stream_byte_sequence_const_cast(
    const iree_byte_sequence_t* IREE_RESTRICT base_sequence) {
  return (const iree_io_vec_stream_byte_sequence_t*)base_sequence;
}

static void iree_io_vec_stream_byte_sequence_destroy(
    iree_byte_sequence_t* IREE_RESTRICT base_sequence) {
  iree_io_vec_stream_byte_sequence_t* sequence =
      iree_io_vec_stream_byte_sequence_cast(base_sequence);
  iree_allocator_t host_allocator = sequence->host_allocator;
  iree_io_vec_block_list_free(sequence->block_head, host_allocator);
  iree_allocator_free(host_allocator, sequence);
}

static iree_status_t iree_io_vec_stream_byte_sequence_enumerate(
    const iree_byte_sequence_t* base_sequence,
    iree_byte_sequence_segment_callback_t callback) {
  const iree_io_vec_stream_byte_sequence_t* sequence =
      iree_io_vec_stream_byte_sequence_const_cast(base_sequence);
  for (const iree_io_vec_block_t* block = sequence->block_head; block != NULL;
       block = block->next) {
    iree_status_t status =
        callback.fn(callback.user_data,
                    iree_make_const_byte_span(block->contents, block->length));
    if (!iree_status_is_ok(status)) {
      return status;
    }
  }
  return iree_ok_status();
}

static bool iree_io_vec_stream_byte_sequence_try_get_contiguous_span(
    const iree_byte_sequence_t* base_sequence,
    iree_const_byte_span_t* out_span) {
  const iree_io_vec_stream_byte_sequence_t* sequence =
      iree_io_vec_stream_byte_sequence_const_cast(base_sequence);
  if (sequence->block_head == NULL) {
    *out_span = iree_const_byte_span_empty();
    return true;
  }
  if (sequence->block_head->next != NULL) {
    return false;
  }
  *out_span = iree_make_const_byte_span(sequence->block_head->contents,
                                        sequence->block_head->length);
  return true;
}

static bool iree_io_vec_stream_byte_sequence_try_get_contiguous_range(
    const iree_byte_sequence_t* base_sequence, uint64_t offset, uint64_t length,
    iree_const_byte_span_t* out_span) {
  const iree_io_vec_stream_byte_sequence_t* sequence =
      iree_io_vec_stream_byte_sequence_const_cast(base_sequence);
  for (const iree_io_vec_block_t* block = sequence->block_head; block != NULL;
       block = block->next) {
    if (offset >= block->length) {
      offset -= block->length;
      continue;
    }
    if (length > block->length - offset) {
      return false;
    }
    *out_span = iree_make_const_byte_span(
        block->contents + (iree_host_size_t)offset, (iree_host_size_t)length);
    return true;
  }
  return false;
}

static const iree_byte_sequence_vtable_t
    iree_io_vec_stream_byte_sequence_vtable = {
        .destroy = iree_io_vec_stream_byte_sequence_destroy,
        .enumerate = iree_io_vec_stream_byte_sequence_enumerate,
        .try_get_contiguous_span =
            iree_io_vec_stream_byte_sequence_try_get_contiguous_span,
        .try_get_contiguous_range =
            iree_io_vec_stream_byte_sequence_try_get_contiguous_range,
};

IREE_API_EXPORT iree_status_t iree_io_vec_stream_move_contents(
    iree_io_stream_t* base_stream, iree_byte_sequence_t** out_sequence) {
  IREE_ASSERT_ARGUMENT(base_stream);
  IREE_ASSERT_ARGUMENT(out_sequence);
  *out_sequence = NULL;
  iree_io_vec_stream_t* stream = iree_io_vec_stream_cast(base_stream);
  IREE_RETURN_IF_ERROR(iree_io_vec_stream_validate_no_pending_write(stream));

  iree_io_vec_stream_byte_sequence_t* sequence = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      stream->host_allocator, sizeof(*sequence), (void**)&sequence));
  iree_byte_sequence_initialize(&iree_io_vec_stream_byte_sequence_vtable,
                                (uint64_t)stream->length, &sequence->base);
  sequence->host_allocator = stream->host_allocator;
  sequence->block_head = stream->block_head;

  stream->offset = 0;
  stream->length = 0;
  stream->block_head = NULL;
  stream->block_tail = NULL;
  stream->block_pos = NULL;

  *out_sequence = &sequence->base;
  return iree_ok_status();
}

static iree_io_stream_pos_t iree_io_vec_stream_offset(
    iree_io_stream_t* base_stream) {
  IREE_ASSERT_ARGUMENT(base_stream);
  iree_io_vec_stream_t* stream = iree_io_vec_stream_cast(base_stream);
  return stream->offset;
}

static iree_io_stream_pos_t iree_io_vec_stream_length(
    iree_io_stream_t* base_stream) {
  IREE_ASSERT_ARGUMENT(base_stream);
  iree_io_vec_stream_t* stream = iree_io_vec_stream_cast(base_stream);
  return stream->length;
}

// Asserts the block list and current offset match.
static void iree_io_vec_stream_assert_valid(iree_io_vec_stream_t* stream) {
  if (!stream->block_head) {
    return;
  }
  IREE_ASSERT(stream->block_pos);
  IREE_ASSERT_LE(stream->block_pos->offset, stream->offset);
  IREE_ASSERT_GE(stream->block_pos->offset + stream->block_pos->length,
                 stream->offset);
}

// Extends the stream up to the new total length.
// The current stream offset is not changed though both block_head and
// block_tail may be. When zero_fill is false, the caller initializes every
// new byte before exposing the stream. A failed extension zeroes any bytes
// already added so the partially extended stream remains readable.
static iree_status_t iree_io_vec_stream_extend(iree_io_vec_stream_t* stream,
                                               iree_io_stream_pos_t new_length,
                                               bool zero_fill) {
  IREE_ASSERT_ARGUMENT(stream);
  if (!new_length) {
    return iree_ok_status();
  }
  if (stream->length >= new_length) {
    return iree_ok_status();
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, new_length);

  iree_io_vec_block_t* initialization_block = stream->block_tail;
  iree_host_size_t initialization_offset =
      initialization_block ? initialization_block->length : 0;
  // Determine how many bytes we need to allocate and then allocate blocks up
  // until we reach that new total. We'll fill the current block (if any) first
  // and that may be all we need.
  iree_io_stream_pos_t remaining_bytes = new_length - stream->length;
  if (stream->block_tail != NULL) {
    // Fill the current block first. This may satisfy the entire request and
    // we can bail early.
    iree_host_size_t block_bytes =
        iree_min(remaining_bytes,
                 stream->block_tail->capacity - stream->block_tail->length);
    stream->block_tail->length += block_bytes;
    stream->length += block_bytes;
    remaining_bytes -= block_bytes;
  }
  iree_status_t status = iree_ok_status();
  iree_host_size_t block_capacity =
      IREE_IO_VEC_BLOCK_STORAGE_CAPACITY(stream->block_size);
  while (remaining_bytes > 0) {
    // Allocate a new block.
    iree_io_vec_block_t* block = NULL;
    status = iree_allocator_malloc_uninitialized(
        stream->host_allocator, stream->block_size, (void**)&block);
    if (!iree_status_is_ok(status)) {
      break;
    }
    iree_host_size_t block_bytes = iree_min(remaining_bytes, block_capacity);
    block->prev = stream->block_tail;
    if (block->prev) {
      block->prev->next = block;
    }
    stream->block_tail = block;
    block->next = NULL;
    if (!stream->block_head) {
      // First block, set as head.
      stream->block_head = block;
    }
    block->offset = stream->length;
    stream->length += block_bytes;
    block->capacity = block_capacity;
    block->length = block_bytes;
    remaining_bytes -= block_bytes;
  }
  if (zero_fill || !iree_status_is_ok(status)) {
    if (!initialization_block) {
      initialization_block = stream->block_head;
    }
    for (; initialization_block;
         initialization_block = initialization_block->next) {
      memset(&initialization_block->contents[initialization_offset], 0,
             initialization_block->length - initialization_offset);
      initialization_offset = 0;
    }
  }
  if (!stream->block_pos) {
    // If we just allocated the stream then set the offset 0 block.
    stream->block_pos = stream->block_head;
  }
  iree_io_vec_stream_assert_valid(stream);

  IREE_TRACE_ZONE_END(z0);
  return status;
}

static iree_status_t iree_io_vec_stream_seek(
    iree_io_stream_t* base_stream, iree_io_stream_seek_mode_t seek_mode,
    iree_io_stream_pos_t seek_offset) {
  IREE_ASSERT_ARGUMENT(base_stream);
  iree_io_vec_stream_t* stream = iree_io_vec_stream_cast(base_stream);
  IREE_RETURN_IF_ERROR(iree_io_vec_stream_validate_no_pending_write(stream));
  IREE_TRACE_ZONE_BEGIN(z0);

  // We compute a new global offset and then navigate the list based on that. We
  // could use the seek mode as a discriminator for that instead but before
  // walking we have to handle extends on the common path anyway.
  iree_io_stream_pos_t new_offset;
  switch (seek_mode) {
    case IREE_IO_STREAM_SEEK_SET:
      new_offset = seek_offset;
      break;
    case IREE_IO_STREAM_SEEK_FROM_CURRENT:
      new_offset = stream->offset + seek_offset;
      break;
    case IREE_IO_STREAM_SEEK_FROM_END:
      new_offset = stream->length + seek_offset;
      break;
    default:
      IREE_TRACE_ZONE_END(z0);
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unrecognized seek mode %u", (uint32_t)seek_mode);
  }
  if (new_offset == stream->offset) {
    // No change fast-path.
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  } else if (new_offset < 0) {
    // Trying to seek off the beginning of the stream.
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "seek %u offset %" PRIi64
                            " out of stream bounds; expected 0 <= %" PRIi64,
                            (uint32_t)seek_mode, seek_offset, new_offset);
  }

  // Seeking beyond the current end exposes zero-filled bytes without touching
  // unused capacity in the final block.
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_io_vec_stream_extend(stream, new_offset, /*zero_fill=*/true));

  // If the stream is not allocated then bail (seeking to offset 0 of an empty
  // stream doesn't allocate anything).
  if (!stream->block_head) {
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }

  // Seek to find the block containing the new offset.
  // Since we only have a linked list we have to do a walk but the direction we
  // walk will be based on where we are starting from. We special case some
  // common cases like 0 and end to avoid walking the whole list.
  if (new_offset == 0 ||
      (stream->block_head && new_offset < stream->block_head->length)) {
    // Within the first block.
    stream->block_pos = stream->block_head;
  } else if (new_offset == stream->length ||
             (stream->block_tail && new_offset >= stream->block_tail->offset)) {
    // Within the last block.
    stream->block_pos = stream->block_tail;
  } else {
    // Somewhere in the middle of the list; walk forward or backward.
    IREE_ASSERT(stream->block_pos);
    if (new_offset < stream->offset) {
      // Seeking backward.
      iree_io_vec_block_t* block = stream->block_pos;
      for (; block && block->offset > new_offset; block = block->prev) {
      }
      stream->block_pos = block;
    } else {
      // Seeking forward.
      iree_io_vec_block_t* block = stream->block_pos;
      for (; block && block->offset + block->length < new_offset;
           block = block->next) {
      }
      stream->block_pos = block;
    }
  }
  stream->offset = new_offset;
  iree_io_vec_stream_assert_valid(stream);

  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static iree_status_t iree_io_vec_stream_read(
    iree_io_stream_t* base_stream, iree_host_size_t buffer_capacity,
    void* buffer, iree_host_size_t* out_buffer_length) {
  IREE_ASSERT_ARGUMENT(base_stream);
  IREE_ASSERT_ARGUMENT(buffer);
  if (out_buffer_length) {
    *out_buffer_length = 0;
  }
  if (buffer_capacity == 0) {
    return iree_ok_status();
  }
  iree_io_vec_stream_t* stream = iree_io_vec_stream_cast(base_stream);
  IREE_RETURN_IF_ERROR(iree_io_vec_stream_validate_no_pending_write(stream));
  IREE_TRACE_ZONE_BEGIN(z0);

  // Determine how many bytes to read based on how many bytes are available
  // in the stream from the current offset.
  iree_io_stream_pos_t remaining_length = stream->length - stream->offset;
  iree_host_size_t read_bytes = buffer_capacity;
  if (buffer_capacity > remaining_length) {
    // Access exceeds remaining length.
    if (out_buffer_length) {
      // Read-to-end; we'll return less than the full capacity.
      read_bytes = remaining_length;
    } else {
      IREE_TRACE_ZONE_END(z0);
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "access to range [%" PRIu64 ", %" PRIu64
                              ") (%" PRIhsz
                              " bytes) out of range; stream offset %" PRIu64
                              " and length %" PRIu64 " insufficient",
                              stream->offset, stream->offset + buffer_capacity,
                              buffer_capacity, stream->offset, stream->length);
    }
  }

  if (read_bytes == 0) {
    IREE_TRACE_ZONE_END(z0);
    return iree_ok_status();
  }

  // Copy bytes from blocks for the entire read length.
  uint8_t* buffer_ptr = (uint8_t*)buffer;
  iree_host_size_t read_offset = 0;
  iree_io_stream_pos_t new_offset = stream->offset;
  iree_io_vec_block_t* block = stream->block_pos;
  iree_io_stream_pos_t block_offset = new_offset - block->offset;
  while (read_offset < read_bytes) {
    IREE_ASSERT(block);
    if (new_offset >= block->offset + block->length) {
      IREE_ASSERT(block->next,
                  "should have verified length and have a next block");
      block = block->next;
      block_offset = 0;
    }
    IREE_ASSERT(block);
    iree_host_size_t block_bytes =
        iree_min(read_bytes - read_offset, block->length - block_offset);
    memcpy(buffer_ptr, &block->contents[block_offset], block_bytes);
    buffer_ptr += block_bytes;
    read_offset += block_bytes;
    new_offset += block_bytes;
  }
  stream->offset = new_offset;
  stream->block_pos = block;
  iree_io_vec_stream_assert_valid(stream);

  if (out_buffer_length) {
    *out_buffer_length = read_bytes;
  }
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static iree_status_t iree_io_vec_stream_write(iree_io_stream_t* base_stream,
                                              iree_host_size_t buffer_length,
                                              const void* buffer) {
  IREE_ASSERT_ARGUMENT(base_stream);
  IREE_ASSERT_ARGUMENT(buffer);
  if (!buffer_length) {
    return iree_ok_status();
  }
  iree_io_vec_stream_t* stream = iree_io_vec_stream_cast(base_stream);
  IREE_RETURN_IF_ERROR(iree_io_vec_stream_validate_no_pending_write(stream));
  IREE_TRACE_ZONE_BEGIN(z0);

  // Extend the stream storage up to the final size from the current position.
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_io_vec_stream_extend(stream, stream->offset + buffer_length,
                                    /*zero_fill=*/false));

  // Copy the source buffer to the blocks.
  iree_host_size_t remaining_bytes = buffer_length;
  iree_io_vec_block_t* block = stream->block_pos;
  iree_host_size_t block_offset = stream->offset - block->offset;
  const uint8_t* buffer_ptr = (const uint8_t*)buffer;
  while (remaining_bytes > 0) {
    IREE_ASSERT(block);
    if (block_offset == block->capacity) {
      IREE_ASSERT(block->next, "should have resized and have a next block");
      block = block->next;
      block_offset = 0;
    }
    IREE_ASSERT(block);
    iree_host_size_t write_bytes =
        iree_min(block->capacity - block_offset, remaining_bytes);
    memcpy(&block->contents[block_offset], buffer_ptr, write_bytes);
    buffer_ptr += write_bytes;
    remaining_bytes -= write_bytes;
    block_offset += write_bytes;
  }

  // Update the offset and block containing it for future operations.
  stream->offset += buffer_length;
  stream->block_pos = block;
  iree_io_vec_stream_assert_valid(stream);

  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static iree_status_t iree_io_vec_stream_flush(iree_io_stream_t* base_stream) {
  // Writes immediately update the retained backing blocks.
  return iree_io_vec_stream_validate_no_pending_write(
      iree_io_vec_stream_cast(base_stream));
}

static iree_status_t iree_io_vec_stream_fill_1(iree_io_vec_stream_t* stream,
                                               iree_io_stream_pos_t count,
                                               uint8_t pattern) {
  // Copy the source buffer to the blocks.
  iree_host_size_t remaining_bytes = count;
  iree_io_vec_block_t* block = stream->block_pos;
  iree_host_size_t block_offset = stream->offset - block->offset;
  while (remaining_bytes > 0) {
    IREE_ASSERT(block);
    if (block_offset == block->capacity) {
      IREE_ASSERT(block->next, "should have resized and have a next block");
      block = block->next;
      block_offset = 0;
    }
    IREE_ASSERT(block);
    iree_host_size_t write_bytes =
        iree_min(block->capacity - block_offset, remaining_bytes);
    memset(&block->contents[block_offset], pattern, write_bytes);
    remaining_bytes -= write_bytes;
    block_offset += write_bytes;
  }

  // Update the offset and block containing it for future operations.
  stream->offset += count;
  stream->block_pos = block;
  iree_io_vec_stream_assert_valid(stream);

  return iree_ok_status();
}

static iree_status_t iree_io_vec_stream_fill(iree_io_stream_t* base_stream,
                                             iree_io_stream_pos_t count,
                                             const void* pattern,
                                             iree_host_size_t pattern_length) {
  IREE_ASSERT_ARGUMENT(base_stream);
  IREE_ASSERT_ARGUMENT(pattern);
  iree_io_vec_stream_t* stream = iree_io_vec_stream_cast(base_stream);
  IREE_RETURN_IF_ERROR(iree_io_vec_stream_validate_no_pending_write(stream));
  IREE_TRACE_ZONE_BEGIN(z0);

  // Grow the stream to the entire new length (if needed).
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_io_vec_stream_extend(stream, stream->offset + count * pattern_length,
                                /*zero_fill=*/false),
      "growing stream to fill bounds");

  // TODO(benvanik): efficient fill - we should be able to partition into
  // prior block and some new number of blocks. The tricky part is that the
  // alignment is 1 so we may need to split the pattern across the boundary.
  // For now we fast path pattern_length 1 and are slow for everything else.
  if (pattern_length == 1) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0,
        iree_io_vec_stream_fill_1(stream, count, *((const uint8_t*)pattern)));
  } else {
    for (iree_io_stream_pos_t i = 0; i < count; ++i) {
      IREE_RETURN_AND_END_ZONE_IF_ERROR(
          z0, iree_io_vec_stream_write(base_stream, pattern_length, pattern));
    }
  }

  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static iree_status_t iree_io_vec_stream_map_read(
    iree_io_stream_t* base_stream, iree_host_size_t length,
    iree_const_byte_span_t* out_span) {
  return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                          "vec streams do not support mapping");
}

static iree_status_t iree_io_vec_stream_map_write(iree_io_stream_t* base_stream,
                                                  iree_host_size_t length,
                                                  iree_byte_span_t* out_span) {
  return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                          "vec streams do not support mapping");
}

static const iree_io_stream_vtable_t iree_io_vec_stream_vtable = {
    .destroy = iree_io_vec_stream_destroy,
    .offset = iree_io_vec_stream_offset,
    .length = iree_io_vec_stream_length,
    .seek = iree_io_vec_stream_seek,
    .read = iree_io_vec_stream_read,
    .write = iree_io_vec_stream_write,
    .flush = iree_io_vec_stream_flush,
    .fill = iree_io_vec_stream_fill,
    .map_read = iree_io_vec_stream_map_read,
    .map_write = iree_io_vec_stream_map_write,
};
