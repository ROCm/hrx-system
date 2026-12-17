// Copyright 2022 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tooling/numpy_io.h"

//===----------------------------------------------------------------------===//
// .npy (multiple values concatenated)
//===----------------------------------------------------------------------===//

// File format spec:
// https://numpy.org/devdocs/reference/generated/numpy.lib.format.html
//
// 6b: magic `\x93NUMPY`
// 1b: major version
// 1b: minor version
// if major version == 1:
//   2b: length of the header
// elif major version > 1:
//   4b: length of the header
// [header length]b ascii/utf8 newline-terminated string
//   padded with spaces (\x20) such that
//   `len(magic string) + 2 + len(length) + HEADER_LEN` % 64 = 0

// Check the file extent before allocating from an untrusted byte length.
// A truncated array is distinct from EOF between two complete arrays.
static iree_status_t iree_numpy_require_bytes(
    iree_io_stream_t* stream, iree_io_stream_pos_t stream_length,
    uint64_t length) {
  iree_io_stream_pos_t offset = iree_io_stream_offset(stream);
  if (offset > stream_length || length > (uint64_t)(stream_length - offset)) {
    return iree_make_status(IREE_STATUS_DATA_LOSS, "truncated npy array");
  }
  return iree_ok_status();
}

// Reads the numpy file header string into an allocated |out_header_buffer|.
// Upon successful return the |stream| will be positioned immediately at the
// start of the file payload.
// |out_header_buffer| must be freed by the caller with |host_allocator|.
static iree_status_t iree_numpy_npy_read_header(
    iree_io_stream_t* stream, iree_io_stream_pos_t stream_length,
    iree_allocator_t host_allocator, iree_host_size_t* out_header_length,
    char** out_header_buffer) {
  IREE_ASSERT_ARGUMENT(stream);
  IREE_ASSERT_ARGUMENT(out_header_length);
  IREE_ASSERT_ARGUMENT(out_header_buffer);
  *out_header_length = 0;
  *out_header_buffer = NULL;

  // Since the header contents vary based on version we read the fixed prefix
  // first and then continue with the rest.
  struct {
    uint8_t magic[6];
    uint8_t version_major;
    uint8_t version_minor;
  } header;
  static_assert(sizeof(header) == 8, "packing");
  IREE_RETURN_IF_ERROR(
      iree_numpy_require_bytes(stream, stream_length, sizeof(header)));
  IREE_RETURN_IF_ERROR(
      iree_io_stream_read(stream, sizeof(header), &header, NULL),
      "unable to read entire header prefix");

  // Verify magic bytes to confirm this is an npy file.
  static const uint8_t kMagicBytes[6] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
  if (memcmp(header.magic, kMagicBytes, sizeof(kMagicBytes)) != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "npy header magic mismatch");
  }

  // Ensure we support the version; newer versions aren't expected to parse.
  // There's been no minor versions yet so we only need to check major.
  if (header.version_major <= 0 || header.version_major > 3) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "npy version %d.%d not supported",
                            header.version_major, header.version_minor);
  }

  // v1 uses a 16-bit length. v2 and v3 use a 32-bit length.
  IREE_RETURN_IF_ERROR(iree_numpy_require_bytes(
      stream, stream_length, header.version_major == 1 ? 2 : 4));
  iree_host_size_t header_length = 0;
  if (header.version_major == 1) {
    uint16_t header_length_u16 = 0;
    IREE_RETURN_IF_ERROR(iree_io_stream_read(stream, sizeof(header_length_u16),
                                             &header_length_u16, NULL),
                         "failed to read version %d.%d 2-byte header length",
                         header.version_major, header.version_minor);
    header_length = header_length_u16;
  } else {
    uint32_t header_length_u32 = 0;
    IREE_RETURN_IF_ERROR(iree_io_stream_read(stream, sizeof(header_length_u32),
                                             &header_length_u32, NULL),
                         "failed to read version %d.%d 4-byte header length",
                         header.version_major, header.version_minor);
    header_length = header_length_u32;
  }

  if (!header_length) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "empty npy header");
  }
  IREE_RETURN_IF_ERROR(
      iree_numpy_require_bytes(stream, stream_length, header_length));
  char* header_buffer = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, header_length,
                                             (void**)&header_buffer));

  // Read entire header string, including padding/newline.
  iree_status_t status = iree_ok_status();
  IREE_RETURN_IF_ERROR(
      iree_io_stream_read(stream, header_length, header_buffer, NULL),
      "failed to read header string of %" PRIhsz " bytes", header_length);

  if (iree_status_is_ok(status)) {
    // Caller must free the string buffer.
    *out_header_length = header_length;
    *out_header_buffer = header_buffer;
  } else {
    iree_allocator_free(host_allocator, header_buffer);
  }
  return status;
}

typedef struct {
  // Stream positioned at the first byte of the array payload.
  iree_io_stream_t* stream;
} iree_numpy_npy_read_params_t;
static iree_status_t iree_numpy_npy_read_into_contents(
    void* user_data, iree_byte_span_t contents) {
  iree_numpy_npy_read_params_t* params =
      (iree_numpy_npy_read_params_t*)user_data;
  IREE_RETURN_IF_ERROR(iree_io_stream_read(params->stream, contents.data_length,
                                           contents.data, NULL),
                       "failed to read npy contents of %" PRIhsz " bytes",
                       contents.data_length);
  return iree_ok_status();
}

// Consumes a quoted key or dtype descriptor from the Python literal header.
// Supported keys and scalar dtypes never require an escape sequence.
static bool iree_numpy_consume_string(iree_string_view_t* header,
                                      iree_string_view_t* out_value) {
  if (!header->size || (header->data[0] != '\'' && header->data[0] != '"')) {
    return false;
  }
  char quote = header->data[0];
  return iree_string_view_split(iree_string_view_remove_prefix(*header, 1),
                                quote, out_value, header) >= 0;
}

// Parses the |descr| string into an |out_element_type|.
// Returns failure if the descr is not supported.
// https://numpy.org/doc/stable/reference/arrays.dtypes.html
static iree_status_t iree_numpy_descr_to_element_type(
    iree_string_view_t descr, iree_hal_element_type_t* out_element_type) {
  if (descr.size) {
    char order = descr.data[0];
    if (order == '>') {
      return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "big-endian npy data is unsupported");
    }
    // Byte-order independent, native, and little-endian descriptors.
    if (order == '|' || order == '=' || order == '<') {
      descr = iree_string_view_remove_prefix(descr, 1);
    }
  }
  if (iree_string_view_is_empty(descr)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "descr missing kind");
  }

  // First char is kind and the remaining should be the byte width.
  // https://numpy.org/doc/stable/reference/arrays.interface.html#arrays-interface
  char kind = descr.data[0];
  descr = iree_string_view_remove_prefix(descr, 1);
  iree_hal_numerical_type_t numerical_type = IREE_HAL_NUMERICAL_TYPE_UNKNOWN;
  switch (kind) {
    case 'b':  // boolean
      numerical_type = IREE_HAL_NUMERICAL_TYPE_BOOLEAN;
      break;
    case 'i':  // (signed) integer
      numerical_type = IREE_HAL_NUMERICAL_TYPE_INTEGER_SIGNED;
      break;
    case 'u':  // unsigned integer
      numerical_type = IREE_HAL_NUMERICAL_TYPE_INTEGER_UNSIGNED;
      break;
    case 'f':  // floating-point
      numerical_type = IREE_HAL_NUMERICAL_TYPE_FLOAT_IEEE;
      break;
    case 'c':  // complex-floating point
      numerical_type = IREE_HAL_NUMERICAL_TYPE_FLOAT_COMPLEX;
      break;
    case 'V':  // raw data
      numerical_type = IREE_HAL_NUMERICAL_TYPE_UNKNOWN;
      break;
    default:
    case 'm':  // timedelta
    case 'M':  // datetime
    case 'O':  // python objects
    case 'U':  // unicode string (count is number of characters)
      return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "unsupported data type %c", kind);
  }

  // The HAL stores the element bit width in an unsigned byte.
  uint32_t byte_width = 0;
  if (!iree_string_view_atoi_uint32_base(descr, 10, &byte_width) ||
      byte_width == 0 || byte_width > UINT8_MAX / 8) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid descr byte width");
  }

  *out_element_type =
      IREE_HAL_ELEMENT_TYPE_VALUE(numerical_type, byte_width * 8);
  return iree_ok_status();
}

// Reads the contents of a Python shape tuple. A single dimension needs
// a trailing comma. Additional dimensions may have a trailing comma.
static iree_status_t iree_numpy_parse_shape(iree_string_view_t shape,
                                            iree_host_size_t capacity,
                                            iree_host_size_t* out_rank,
                                            iree_hal_dim_t* out_shape) {
  iree_status_t status = iree_ok_status();
  iree_host_size_t rank = 0;
  shape = iree_string_view_trim(shape);
  while (!iree_string_view_is_empty(shape) && iree_status_is_ok(status)) {
    iree_string_view_t field = iree_string_view_empty();
    bool has_comma = iree_string_view_split(shape, ',', &field, &shape) >= 0;
    uint64_t dimension = 0;
    if (rank == capacity) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "npy shape rank exceeds %" PRIhsz, capacity);
    } else if (rank == 0 && !has_comma) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "npy shape must be a tuple");
    } else if (!iree_string_view_atoi_uint64_base(iree_string_view_trim(field),
                                                  10, &dimension) ||
               dimension > IREE_DEVICE_SIZE_MAX) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "invalid npy dimension %" PRIhsz, rank);
    } else {
      out_shape[rank++] = (iree_hal_dim_t)dimension;
    }
    shape = iree_string_view_trim(shape);
  }
  *out_rank = rank;
  return status;
}

// The three fields may appear in any order. Keep the dtype string and
// shape tuple as views into the header until their values are validated.
static iree_status_t iree_numpy_parse_header(
    iree_string_view_t header, iree_host_size_t shape_capacity,
    iree_host_size_t* out_rank, iree_hal_dim_t* out_shape,
    iree_hal_element_type_t* out_element_type) {
  if (!iree_string_view_consume_prefix(&header, IREE_SV("{")) ||
      !iree_string_view_consume_suffix(&header, IREE_SV("}"))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "expected an npy header dictionary");
  }
  iree_string_view_t descr = iree_string_view_empty();
  iree_string_view_t shape = iree_string_view_empty();
  bool has_order = false;
  iree_status_t status = iree_ok_status();
  header = iree_string_view_trim(header);
  while (!iree_string_view_is_empty(header) && iree_status_is_ok(status)) {
    iree_string_view_t key = iree_string_view_empty();
    if (!iree_numpy_consume_string(&header, &key)) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "expected a quoted npy header key");
      break;
    }
    header = iree_string_view_trim(header);
    if (!iree_string_view_consume_prefix(&header, IREE_SV(":"))) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "expected colon after npy header key");
      break;
    }
    header = iree_string_view_trim(header);
    if (iree_string_view_equal(key, IREE_SV("descr")) && !descr.data) {
      if (!iree_numpy_consume_string(&header, &descr)) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "expected a quoted npy dtype");
      }
    } else if (iree_string_view_equal(key, IREE_SV("shape")) && !shape.data) {
      if (!iree_string_view_consume_prefix(&header, IREE_SV("(")) ||
          iree_string_view_split(header, ')', &shape, &header) < 0) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "expected an npy shape tuple");
      }
    } else if (iree_string_view_equal(key, IREE_SV("fortran_order")) &&
               !has_order) {
      if (iree_string_view_consume_prefix(&header, IREE_SV("False"))) {
        has_order = true;
      } else if (iree_string_view_consume_prefix(&header, IREE_SV("True"))) {
        status = iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                                  "fortran order arrays not supported");
      } else {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "expected a boolean npy fortran_order");
      }
    } else {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "unknown or duplicate npy header key");
    }
    header = iree_string_view_trim(header);
    if (iree_status_is_ok(status) && !iree_string_view_is_empty(header) &&
        !iree_string_view_consume_prefix(&header, IREE_SV(","))) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "missing comma between npy header fields");
    }
    header = iree_string_view_trim(header);
  }
  IREE_RETURN_IF_ERROR(status);
  // Even an empty tuple provides a view into the header.
  if (!descr.data || !has_order || !shape.data) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "npy header requires descr, fortran_order and shape");
  }
  IREE_RETURN_IF_ERROR(
      iree_numpy_descr_to_element_type(descr, out_element_type));
  return iree_numpy_parse_shape(shape, shape_capacity, out_rank, out_shape);
}

IREE_API_EXPORT iree_status_t iree_numpy_npy_load_ndarray(
    iree_io_stream_t* stream, iree_numpy_npy_load_options_t options,
    iree_hal_pool_t* pool, iree_device_size_t min_alignment,
    iree_hal_buffer_view_t** out_buffer_view) {
  IREE_ASSERT_ARGUMENT(stream);
  IREE_ASSERT_ARGUMENT(pool);
  IREE_ASSERT_ARGUMENT(out_buffer_view);
  *out_buffer_view = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_allocator_t host_allocator = iree_hal_pool_host_allocator(pool);

  // EOF is valid between arrays. Check all parts of an array against this
  // same file extent before allocating either the header or the payload.
  const iree_io_stream_pos_t stream_length = iree_io_stream_length(stream);
  if (iree_io_stream_offset(stream) == stream_length) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "end-of-file");
  }

  // Read header string.
  // The resulting header must be freed with host_allocator.
  char* header_buffer = NULL;
  iree_host_size_t header_length = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_numpy_npy_read_header(stream, stream_length, host_allocator,
                                     &header_length, &header_buffer));
  iree_string_view_t header = iree_string_view_trim(
      iree_make_string_view(header_buffer, header_length));

  iree_host_size_t shape_rank = 0;
  iree_hal_dim_t shape[128];
  iree_hal_element_type_t element_type = IREE_HAL_ELEMENT_TYPE_NONE;
  const iree_hal_encoding_type_t encoding_type =
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR;
  iree_status_t status = iree_numpy_parse_header(
      header, IREE_ARRAYSIZE(shape), &shape_rank, shape, &element_type);
  if (iree_status_is_ok(status)) {
    iree_device_size_t payload_length = 0;
    status = iree_hal_buffer_compute_view_size(shape_rank, shape, element_type,
                                               encoding_type, &payload_length);
    if (iree_status_is_ok(status)) {
      status = iree_numpy_require_bytes(stream, stream_length, payload_length);
    }
  }

  // Allocate the buffer view and directly read into the allocated memory.
  // On targets where we can perform host mapping this will be zero-copy; on
  // others it'll at least be _somewhat_ efficient.
  if (iree_status_is_ok(status)) {
    iree_numpy_npy_read_params_t read_params = {
        .stream = stream,
    };
    status = iree_hal_buffer_view_generate(
        pool, min_alignment, shape_rank, shape, element_type, encoding_type,
        iree_numpy_npy_read_into_contents, &read_params, out_buffer_view);
  }

  iree_allocator_free(host_allocator, header_buffer);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

// Builds a dtype string from |buffer_view|.
static iree_status_t iree_numpy_npy_build_dtype(
    iree_hal_buffer_view_t* buffer_view, iree_string_builder_t* builder) {
  iree_hal_element_type_t element_type =
      iree_hal_buffer_view_element_type(buffer_view);
  iree_hal_numerical_type_t numerical_type =
      iree_hal_element_numerical_type(element_type);
  if (!iree_hal_element_bit_count(element_type) ||
      !iree_hal_element_is_byte_aligned(element_type)) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "npy elements must occupy whole bytes");
  }
  iree_host_size_t byte_count = iree_hal_element_dense_byte_count(element_type);

  // Always little-endian, but 1 byte elements don't apply.
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(builder, byte_count == 1 ? "|" : "<"));

  // Type prefix.
  switch (numerical_type) {
    case IREE_HAL_NUMERICAL_TYPE_UNKNOWN: {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, "V"));
      break;
    }
    case IREE_HAL_NUMERICAL_TYPE_BOOLEAN: {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, "b"));
      break;
    }
    case IREE_HAL_NUMERICAL_TYPE_INTEGER:
    case IREE_HAL_NUMERICAL_TYPE_INTEGER_SIGNED: {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, "i"));
      break;
    }
    case IREE_HAL_NUMERICAL_TYPE_INTEGER_UNSIGNED: {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, "u"));
      break;
    }
    case IREE_HAL_NUMERICAL_TYPE_FLOAT_IEEE: {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, "f"));
      break;
    }
    case IREE_HAL_NUMERICAL_TYPE_FLOAT_COMPLEX: {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, "c"));
      break;
    }
    default:
      return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "unsupported data encoding");
  }

  // Width in bytes.
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_format(builder, "%" PRIhsz, byte_count));

  return iree_ok_status();
}

// Builds a shape string from |buffer_view|.
// Examples:
//   `` (rank 0)
//   `1,` (rank 1)
//   `2, 2, 1` (rank 3)
static iree_status_t iree_numpy_npy_build_shape(
    iree_hal_buffer_view_t* buffer_view, iree_string_builder_t* builder) {
  iree_host_size_t shape_rank = iree_hal_buffer_view_shape_rank(buffer_view);
  if (shape_rank == 0) {
    return iree_ok_status();
  }

  // dim, dim, ...
  for (iree_host_size_t i = 0; i < shape_rank; ++i) {
    if (i > 0) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, ", "));
    }
    iree_hal_dim_t dim = iree_hal_buffer_view_shape_dim(buffer_view, i);
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_format(builder, "%" PRIdim, dim));
  }

  // Trailing , needed for rank 1 because python.
  if (shape_rank == 1) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, ","));
  }
  return iree_ok_status();
}

// Builds a header dict string in |builder| for the given |buffer_view|.
static iree_status_t iree_numpy_npy_build_header(
    iree_numpy_npy_save_options_t options, iree_hal_buffer_view_t* buffer_view,
    iree_string_builder_t* builder) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, "{"));

  // 'descr': '{type}'
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(builder, "'descr': '"));
  IREE_RETURN_IF_ERROR(iree_numpy_npy_build_dtype(buffer_view, builder));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, "', "));

  // 'fortran_order': False
  iree_hal_encoding_type_t encoding_type =
      iree_hal_buffer_view_encoding_type(buffer_view);
  if (encoding_type != IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "non-row-major contiguous encoding not supported for serialization");
  }
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(builder, "'fortran_order': False, "));

  // 'shape': ({shape})
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(builder, "'shape': ("));
  IREE_RETURN_IF_ERROR(iree_numpy_npy_build_shape(buffer_view, builder));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, "), "));

  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, "}"));
  return iree_ok_status();
}

// Writes the numpy file |header_dict| and pads the file to the required
// alignment. |header_dict| should not have any trailing padding or the newline
// character.
static iree_status_t iree_numpy_npy_write_header(
    iree_io_stream_t* stream, iree_numpy_npy_save_options_t options,
    iree_string_view_t header_dict) {
  // The payload starts on a 64-byte boundary. The last aligned offset
  // encodable with N bits of header length is 2^N. Allow for the 10- or
  // 12-byte prefix and the terminating newline before choosing a version.
  if (header_dict.size > UINT32_MAX - 12u) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "npy header exceeds the 32-bit length field");
  }
  const bool requires_v2 = header_dict.size > UINT16_MAX - 10u;

  // Write the header.
  // We only use version 1 or 2 based on the header length for maximum
  // compatibility (same as what numpy does).
  struct {
    uint8_t magic[6];
    uint8_t version_major;
    uint8_t version_minor;
  } header = {
      .magic = {0x93, 'N', 'U', 'M', 'P', 'Y'},
      .version_major = requires_v2 ? 2 : 1,
      .version_minor = 0,
  };
  static_assert(sizeof(header) == 8, "padding");
  IREE_RETURN_IF_ERROR(iree_io_stream_write(stream, sizeof(header), &header),
                       "failed to write header prefix");

  // Reduce the dictionary length before aligning so the intermediate
  // file offset need not fit in a host size.
  iree_host_size_t unaligned =
      sizeof(header) + (requires_v2 ? 4 : 2) + (header_dict.size % 64) + 1;
  iree_host_size_t padding_length = iree_host_align(unaligned, 64) - unaligned;

  // Write header length.
  iree_host_size_t header_length = header_dict.size + padding_length + /*\n*/ 1;
  if (requires_v2) {
    uint32_t header_length_u32 = (uint32_t)header_length;
    IREE_RETURN_IF_ERROR(iree_io_stream_write(stream, sizeof(header_length_u32),
                                              &header_length_u32),
                         "failed to write header length");
  } else {
    uint16_t header_length_u16 = (uint16_t)header_length;
    IREE_RETURN_IF_ERROR(iree_io_stream_write(stream, sizeof(header_length_u16),
                                              &header_length_u16),
                         "failed to write header length");
  }

  // Write header contents (without padding/trailing newline).
  IREE_RETURN_IF_ERROR(
      iree_io_stream_write(stream, header_dict.size, header_dict.data),
      "failed to write header contents");

  // Add space padding up to 64b alignment (minus newline).
  const char space = ' ';
  IREE_RETURN_IF_ERROR(
      iree_io_stream_fill(stream, padding_length, &space, sizeof(space)),
      "failed to pad header");

  // Trailing newline, which should put us right at the %64=0 alignment.
  IREE_RETURN_IF_ERROR(iree_io_stream_write_char(stream, '\n'),
                       "failed to write trailing newline");

  return iree_ok_status();
}

// Writes |buffer_view| contents to |stream|.
static iree_status_t iree_numpy_npy_write_bytes(
    iree_io_stream_t* stream, iree_hal_buffer_view_t* buffer_view) {
  iree_hal_buffer_t* buffer = iree_hal_buffer_view_buffer(buffer_view);
  iree_device_size_t write_length =
      iree_hal_buffer_view_byte_length(buffer_view);

  iree_hal_buffer_mapping_t mapping;
  IREE_RETURN_IF_ERROR(iree_hal_buffer_map_range(
      buffer, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_READ,
      IREE_HAL_BUFFER_MAP_FLAG_NONE, 0, write_length, &mapping));

  iree_status_t status = iree_ok_status();
  if (write_length > 0 &&
      !iree_all_bits_set(iree_hal_buffer_memory_type(buffer),
                         IREE_HAL_MEMORY_TYPE_HOST_COHERENT)) {
    status =
        iree_hal_buffer_mapping_invalidate_range(&mapping, 0, write_length);
  }
  if (iree_status_is_ok(status)) {
    status = iree_status_annotate(
        iree_io_stream_write(stream, write_length, mapping.contents.data),
        IREE_SV("failed to write buffer contents"));
  }
  status = iree_status_join(status, iree_hal_buffer_unmap_range(&mapping));
  return status;
}

IREE_API_EXPORT iree_status_t iree_numpy_npy_save_ndarray(
    iree_io_stream_t* stream, iree_numpy_npy_save_options_t options,
    iree_hal_buffer_view_t* buffer_view, iree_allocator_t host_allocator) {
  IREE_ASSERT_ARGUMENT(stream);
  IREE_ASSERT_ARGUMENT(buffer_view);
  IREE_TRACE_ZONE_BEGIN(z0);

  // Build header dict string.
  iree_string_builder_t builder;
  iree_string_builder_initialize(host_allocator, &builder);
  iree_status_t status =
      iree_numpy_npy_build_header(options, buffer_view, &builder);

  // Write header magic and dict, padded to 64 bytes.
  if (iree_status_is_ok(status)) {
    status = iree_numpy_npy_write_header(stream, options,
                                         iree_string_builder_view(&builder));
  }

  // Write buffer contents.
  if (iree_status_is_ok(status)) {
    status = iree_numpy_npy_write_bytes(stream, buffer_view);
  }

  iree_string_builder_deinitialize(&builder);
  IREE_TRACE_ZONE_END(z0);
  return status;
}
