// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/buffer_view_util.h"

#include <inttypes.h>

#include "iree/base/api.h"
#include "iree/base/checked_math.h"
#include "iree/hal/resource.h"
#include "iree/hal/string_util.h"

//===----------------------------------------------------------------------===//
// Buffer view math
//===----------------------------------------------------------------------===//

// Walk from the innermost dimension out. At each step stride is the
// byte length of a full inner block and length is the selected part.
static iree_status_t iree_hal_buffer_compute_view_span(
    iree_host_size_t shape_rank, const iree_hal_dim_t* shape,
    iree_hal_element_type_t element_type,
    iree_hal_encoding_type_t encoding_type, iree_host_size_t indices_count,
    const iree_hal_dim_t* indices, const iree_hal_dim_t* lengths,
    iree_device_size_t* out_offset, iree_device_size_t* out_length) {
  IREE_ASSERT_ARGUMENT(!shape_rank || shape);
  IREE_ASSERT_ARGUMENT(!indices_count || indices);
  if (IREE_UNLIKELY(encoding_type != IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "only dense row-major views can be indexed");
  }
  if (IREE_UNLIKELY(!iree_hal_element_bit_count(element_type) ||
                    !iree_hal_element_is_byte_aligned(element_type))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "indexing requires a whole number of bytes per element");
  }
  if (IREE_UNLIKELY(shape_rank != indices_count)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "shape rank/indices mismatch: %" PRIhsz
                            " != %" PRIhsz,
                            shape_rank, indices_count);
  }

  iree_device_size_t stride = iree_hal_element_dense_byte_count(element_type);
  iree_device_size_t offset = 0;
  iree_device_size_t length = stride;
  bool contiguous = true;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = shape_rank; i > 0 && iree_status_is_ok(status);) {
    --i;
    const iree_hal_dim_t dim = shape[i];
    const iree_hal_dim_t start = indices[i];
    const iree_hal_dim_t extent = lengths ? lengths[i] : 1;
    iree_device_size_t outer_stride = 0;
    if (IREE_UNLIKELY(start >= dim || extent > dim - start)) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "slice of dimension %" PRIhsz
                                " exceeds size %" PRIdim " (start=%" PRIdim
                                ", length=%" PRIdim ")",
                                i, dim, start, extent);
    } else if (IREE_UNLIKELY(
                   !iree_device_size_checked_mul(stride, dim, &outer_stride))) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "buffer view byte length overflows");
    } else {
      // offset < stride and length <= stride. The dimension bounds keep
      // both results within the checked outer stride. Repeating a partial
      // inner block would leave gaps between consecutive blocks.
      offset += start * stride;
      if (extent > 1 && length != stride) {
        contiguous = false;
      }
      length *= extent;
      stride = outer_stride;
    }
  }
  if (iree_status_is_ok(status) && length && !contiguous) {
    status = iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "non-contiguous buffer view range");
  }
  if (iree_status_is_ok(status)) {
    *out_offset = offset;
    if (out_length) {
      *out_length = length;
    }
  }
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_buffer_compute_view_offset(
    iree_host_size_t shape_rank, const iree_hal_dim_t* shape,
    iree_hal_element_type_t element_type,
    iree_hal_encoding_type_t encoding_type, iree_host_size_t indices_count,
    const iree_hal_dim_t* indices, iree_device_size_t* out_offset) {
  IREE_ASSERT_ARGUMENT(out_offset);
  *out_offset = 0;
  return iree_hal_buffer_compute_view_span(shape_rank, shape, element_type,
                                           encoding_type, indices_count,
                                           indices, NULL, out_offset, NULL);
}

IREE_API_EXPORT iree_status_t iree_hal_buffer_compute_view_range(
    iree_host_size_t shape_rank, const iree_hal_dim_t* shape,
    iree_hal_element_type_t element_type,
    iree_hal_encoding_type_t encoding_type, iree_host_size_t indices_count,
    const iree_hal_dim_t* start_indices, iree_host_size_t lengths_count,
    const iree_hal_dim_t* lengths, iree_device_size_t* out_start_offset,
    iree_device_size_t* out_length) {
  IREE_ASSERT_ARGUMENT(!lengths_count || lengths);
  IREE_ASSERT_ARGUMENT(out_start_offset);
  IREE_ASSERT_ARGUMENT(out_length);
  *out_start_offset = 0;
  *out_length = 0;
  if (IREE_UNLIKELY(indices_count != lengths_count)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "indices/lengths mismatch: %" PRIhsz " != %" PRIhsz,
                            indices_count, lengths_count);
  }
  return iree_hal_buffer_compute_view_span(
      shape_rank, shape, element_type, encoding_type, indices_count,
      start_indices, lengths, out_start_offset, out_length);
}

//===----------------------------------------------------------------------===//
// Buffer view allocation and generation
//===----------------------------------------------------------------------===//

IREE_API_EXPORT iree_status_t iree_hal_buffer_view_create_uninitialized_like(
    iree_hal_pool_t* pool, iree_device_size_t min_alignment,
    const iree_hal_buffer_view_t* source_buffer_view,
    iree_hal_buffer_view_t** out_buffer_view) {
  IREE_ASSERT_ARGUMENT(source_buffer_view);
  return iree_hal_buffer_view_create_uninitialized(
      pool, min_alignment, iree_hal_buffer_view_shape_rank(source_buffer_view),
      iree_hal_buffer_view_shape_dims(source_buffer_view),
      iree_hal_buffer_view_element_type(source_buffer_view),
      iree_hal_buffer_view_encoding_type(source_buffer_view), out_buffer_view);
}

IREE_API_EXPORT iree_status_t iree_hal_buffer_view_generate(
    iree_hal_pool_t* pool, iree_device_size_t min_alignment,
    iree_host_size_t shape_rank, const iree_hal_dim_t* shape,
    iree_hal_element_type_t element_type,
    iree_hal_encoding_type_t encoding_type,
    iree_hal_buffer_view_generator_fn_t generator, void* user_data,
    iree_hal_buffer_view_t** out_buffer_view) {
  IREE_ASSERT_ARGUMENT(pool);
  IREE_ASSERT_ARGUMENT(generator);
  IREE_ASSERT_ARGUMENT(out_buffer_view);
  IREE_TRACE_ZONE_BEGIN(z0);

  const iree_hal_pool_host_access_t host_access =
      iree_hal_pool_query_host_access(pool);
  if (!iree_all_bits_set(host_access.access, IREE_HAL_MEMORY_ACCESS_WRITE) ||
      !iree_all_bits_set(host_access.modes, IREE_HAL_MAPPING_MODE_SCOPED)) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "buffer view generation requires a pool with scoped host write "
        "access");
  }

  iree_hal_buffer_view_t* buffer_view = NULL;
  iree_status_t status = iree_hal_buffer_view_create_uninitialized(
      pool, min_alignment, shape_rank, shape, element_type, encoding_type,
      &buffer_view);

  iree_hal_buffer_mapping_t mapping = {{0}};
  if (iree_status_is_ok(status)) {
    status = iree_hal_buffer_map_range(
        iree_hal_buffer_view_buffer(buffer_view), IREE_HAL_MAPPING_MODE_SCOPED,
        IREE_HAL_MEMORY_ACCESS_WRITE, IREE_HAL_BUFFER_MAP_FLAG_DISCARD, 0,
        iree_hal_buffer_view_byte_length(buffer_view), &mapping);
  }
  if (iree_status_is_ok(status)) {
    status = generator(
        user_data,
        iree_make_byte_span(
            mapping.contents.data,
            (iree_host_size_t)iree_hal_buffer_view_byte_length(buffer_view)));
  }
  if (iree_status_is_ok(status) &&
      iree_hal_buffer_view_byte_length(buffer_view) > 0 &&
      !iree_all_bits_set(
          iree_hal_buffer_memory_type(iree_hal_buffer_view_buffer(buffer_view)),
          IREE_HAL_MEMORY_TYPE_HOST_COHERENT)) {
    status = iree_hal_buffer_mapping_flush_range(
        &mapping, 0, iree_hal_buffer_view_byte_length(buffer_view));
  }
  status = iree_status_join(status, iree_hal_buffer_unmap_range(&mapping));

  if (iree_status_is_ok(status)) {
    *out_buffer_view = buffer_view;
  } else {
    iree_hal_buffer_view_release(buffer_view);
  }

  IREE_TRACE_ZONE_END(z0);
  return status;
}

//===----------------------------------------------------------------------===//
// Buffer view parsing and printing
//===----------------------------------------------------------------------===//

typedef struct iree_hal_buffer_view_parse_params_t {
  // Serialized element values to parse into the destination contents.
  iree_string_view_t data_string;
  // Element type controlling how serialized values are decoded.
  iree_hal_element_type_t element_type;
} iree_hal_buffer_view_parse_params_t;
static iree_status_t iree_hal_buffer_view_parse_into(
    void* user_data, iree_byte_span_t contents) {
  iree_hal_buffer_view_parse_params_t* params =
      (iree_hal_buffer_view_parse_params_t*)user_data;
  return iree_hal_parse_buffer_elements(params->data_string,
                                        params->element_type, contents);
}

static iree_status_t iree_hal_buffer_view_parse_impl(
    iree_string_view_t value, iree_hal_pool_t* pool,
    iree_device_size_t min_alignment,
    iree_hal_buffer_view_t** out_buffer_view) {
  // Strip whitespace that may come along (linefeeds/etc).
  value = iree_string_view_trim(value);
  value = iree_string_view_strip_prefix(value, IREE_SV("\""));
  value = iree_string_view_strip_suffix(value, IREE_SV("\""));
  if (iree_string_view_is_empty(value)) {
    // Empty lines are invalid; need at least the shape/type information.
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "empty string input");
  }

  // The part of the string corresponding to the shape, e.g. 1x2x3.
  iree_string_view_t shape_str = iree_string_view_empty();
  // The part of the string corresponding to the type, e.g. f32
  iree_string_view_t type_str = iree_string_view_empty();
  // The part of the string corresponding to the buffer data, e.g. 1 2 3 4 5 6
  iree_string_view_t data_string = iree_string_view_empty();

  iree_string_view_t shape_and_type_str = value;
  iree_string_view_split(value, '=', &shape_and_type_str, &data_string);
  iree_host_size_t last_x_index = iree_string_view_find_last_of(
      shape_and_type_str, IREE_SV("x"), IREE_STRING_VIEW_NPOS);
  if (last_x_index == IREE_STRING_VIEW_NPOS) {
    // Scalar.
    type_str = shape_and_type_str;
  } else {
    // Has a shape.
    shape_str = iree_string_view_substr(shape_and_type_str, 0, last_x_index);
    type_str = iree_string_view_substr(shape_and_type_str, last_x_index + 1,
                                       IREE_STRING_VIEW_NPOS);
  }

  // AxBxC...
  iree_host_size_t shape_rank = 0;
  iree_status_t shape_result =
      iree_hal_parse_shape(shape_str, 0, &shape_rank, NULL);
  if (!iree_status_is_ok(shape_result) &&
      !iree_status_is_out_of_range(shape_result)) {
    return shape_result;
  }
  iree_status_free(shape_result);
  if (shape_rank > 128) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "a shape rank of %" PRIhsz
                            " is just a little bit excessive, eh?",
                            shape_rank);
  }
  iree_hal_dim_t* shape =
      (iree_hal_dim_t*)iree_alloca(shape_rank * sizeof(iree_hal_dim_t));
  IREE_RETURN_IF_ERROR(
      iree_hal_parse_shape(shape_str, shape_rank, &shape_rank, shape));

  // f32, i32, etc
  iree_hal_element_type_t element_type = IREE_HAL_ELEMENT_TYPE_NONE;
  IREE_RETURN_IF_ERROR(iree_hal_parse_element_type(type_str, &element_type));

  // TODO(benvanik): allow specifying the encoding.
  iree_hal_encoding_type_t encoding_type =
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR;

  iree_hal_buffer_view_parse_params_t parse_params = {
      .data_string = data_string,
      .element_type = element_type,
  };
  return iree_hal_buffer_view_generate(
      pool, min_alignment, shape_rank, shape, element_type, encoding_type,
      iree_hal_buffer_view_parse_into, &parse_params, out_buffer_view);
}

IREE_API_EXPORT iree_status_t
iree_hal_buffer_view_parse(iree_string_view_t value, iree_hal_pool_t* pool,
                           iree_device_size_t min_alignment,
                           iree_hal_buffer_view_t** out_buffer_view) {
  IREE_ASSERT_ARGUMENT(pool);
  IREE_ASSERT_ARGUMENT(out_buffer_view);
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_status_t status = iree_hal_buffer_view_parse_impl(
      value, pool, min_alignment, out_buffer_view);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

#define APPEND_CHAR(c)                           \
  {                                              \
    if (buffer) {                                \
      if (buffer_length < buffer_capacity &&     \
          buffer_capacity - buffer_length > 1) { \
        buffer[buffer_length] = c;               \
        buffer[buffer_length + 1] = '\0';        \
      } else {                                   \
        buffer = NULL;                           \
      }                                          \
    }                                            \
    ++buffer_length;                             \
  }

static iree_status_t iree_hal_buffer_view_format_impl(
    const iree_hal_buffer_view_t* buffer_view, iree_const_byte_span_t contents,
    iree_host_size_t max_element_count, iree_host_size_t buffer_capacity,
    char* buffer, iree_host_size_t* out_buffer_length) {
  if (out_buffer_length) {
    *out_buffer_length = 0;
  }
  if (buffer && buffer_capacity) {
    buffer[0] = 0;
  }

  iree_host_size_t buffer_length = 0;
  if (iree_hal_buffer_view_shape_rank(buffer_view) > 0) {
    // Shape: 1x2x3
    iree_status_t status =
        iree_hal_format_shape(iree_hal_buffer_view_shape_rank(buffer_view),
                              iree_hal_buffer_view_shape_dims(buffer_view),
                              buffer_capacity, buffer, &buffer_length);
    if (iree_status_is_out_of_range(status)) {
      iree_status_free(status);
      buffer = NULL;
    } else if (!iree_status_is_ok(status)) {
      return status;
    }

    // Separator: <shape>x<format>
    APPEND_CHAR('x');
  }

  // Element type: f32
  iree_host_size_t element_type_length = 0;
  iree_status_t status = iree_hal_format_element_type(
      iree_hal_buffer_view_element_type(buffer_view),
      buffer ? buffer_capacity - buffer_length : 0,
      buffer ? buffer + buffer_length : NULL, &element_type_length);
  if (iree_status_is_out_of_range(status)) {
    iree_status_free(status);
    buffer = NULL;
  } else if (!iree_status_is_ok(status)) {
    return status;
  }

  if (element_type_length >= IREE_HOST_SIZE_MAX - buffer_length) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "formatted buffer view length overflows");
  }
  buffer_length += element_type_length;

  // TODO(benvanik): allow printing the encoding.

  // Separator: <meta>=<value>
  APPEND_CHAR('=');

  // Buffer contents: 0 1 2 3 ...
  iree_host_size_t elements_length = 0;
  status = iree_hal_format_buffer_elements(
      contents, iree_hal_buffer_view_shape_rank(buffer_view),
      iree_hal_buffer_view_shape_dims(buffer_view),
      iree_hal_buffer_view_element_type(buffer_view), max_element_count,
      buffer ? buffer_capacity - buffer_length : 0,
      buffer ? buffer + buffer_length : NULL, &elements_length);
  if (iree_status_is_out_of_range(status)) {
    iree_status_free(status);
    buffer = NULL;
  } else if (!iree_status_is_ok(status)) {
    return status;
  }

  if (!iree_host_size_checked_add(buffer_length, elements_length,
                                  &buffer_length) ||
      buffer_length == IREE_HOST_SIZE_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "formatted buffer view length overflows");
  }
  if (out_buffer_length) {
    *out_buffer_length = buffer_length;
  }
  return buffer ? iree_ok_status()
                : iree_status_from_code(IREE_STATUS_OUT_OF_RANGE);
}

IREE_API_EXPORT iree_status_t iree_hal_buffer_view_format_contents(
    const iree_hal_buffer_view_t* buffer_view, iree_const_byte_span_t contents,
    iree_host_size_t max_element_count, iree_host_size_t buffer_capacity,
    char* buffer, iree_host_size_t* out_buffer_length) {
  IREE_ASSERT_ARGUMENT(buffer_view);
  if (out_buffer_length) {
    *out_buffer_length = 0;
  }
  if (buffer && buffer_capacity) {
    buffer[0] = 0;
  }
  if (IREE_UNLIKELY(contents.data_length !=
                    iree_hal_buffer_view_byte_length(buffer_view))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "contents length %" PRIhsz
        " does not match buffer view length %" PRIu64,
        contents.data_length,
        (uint64_t)iree_hal_buffer_view_byte_length(buffer_view));
  }
  if (IREE_UNLIKELY(contents.data_length > 0 && !contents.data)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "contents data is NULL for a non-empty buffer view");
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_status_t status = iree_hal_buffer_view_format_impl(
      buffer_view, contents, max_element_count, buffer_capacity, buffer,
      out_buffer_length);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_buffer_view_format(
    const iree_hal_buffer_view_t* buffer_view,
    iree_host_size_t max_element_count, iree_host_size_t buffer_capacity,
    char* buffer, iree_host_size_t* out_buffer_length) {
  IREE_ASSERT_ARGUMENT(buffer_view);
  if (out_buffer_length) {
    *out_buffer_length = 0;
  }
  if (buffer && buffer_capacity) {
    buffer[0] = 0;
  }
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_buffer_t* hal_buffer = iree_hal_buffer_view_buffer(buffer_view);
  const iree_device_size_t byte_length =
      iree_hal_buffer_view_byte_length(buffer_view);
  iree_hal_buffer_mapping_t mapping = {{0}};
  iree_status_t status = iree_hal_buffer_map_range(
      hal_buffer, IREE_HAL_MAPPING_MODE_SCOPED, IREE_HAL_MEMORY_ACCESS_READ,
      IREE_HAL_BUFFER_MAP_FLAG_NONE, 0, byte_length, &mapping);
  if (iree_status_is_ok(status) && byte_length > 0 &&
      !iree_all_bits_set(iree_hal_buffer_memory_type(hal_buffer),
                         IREE_HAL_MEMORY_TYPE_HOST_COHERENT)) {
    status = iree_hal_buffer_mapping_invalidate_range(&mapping, 0, byte_length);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_buffer_view_format_impl(
        buffer_view,
        iree_make_const_byte_span(mapping.contents.data, byte_length),
        max_element_count, buffer_capacity, buffer, out_buffer_length);
  }
  status = iree_status_join(status, iree_hal_buffer_unmap_range(&mapping));
  IREE_TRACE_ZONE_END(z0);
  return status;
}

// TODO(benvanik): streaming all the way down (needs string_util updates).
IREE_API_EXPORT iree_status_t iree_hal_buffer_view_fprint(
    FILE* file, const iree_hal_buffer_view_t* buffer_view,
    iree_host_size_t max_element_count, iree_allocator_t host_allocator) {
  IREE_ASSERT_ARGUMENT(file);
  IREE_ASSERT_ARGUMENT(buffer_view);
  IREE_TRACE_ZONE_BEGIN(z0);

  // Query the string length (in characters).
  iree_host_size_t buffer_length = 0;
  iree_status_t status = iree_hal_buffer_view_format(
      buffer_view, max_element_count, 0, NULL, &buffer_length);
  if (!iree_status_is_out_of_range(status)) {
    IREE_TRACE_ZONE_END(z0);
    return status;
  }
  iree_status_free(status);

  // Allocate scratch space to format in to.
  // We should be streaming.
  iree_host_size_t buffer_capacity = buffer_length + 1;  // NUL
  char* buffer = NULL;
  status =
      iree_allocator_malloc(host_allocator, buffer_capacity, (void**)&buffer);

  // Format the buffer into the string storage.
  if (iree_status_is_ok(status)) {
    status =
        iree_hal_buffer_view_format(buffer_view, max_element_count,
                                    buffer_capacity, buffer, &buffer_length);
  }

  // Dump to the file.
  if (iree_status_is_ok(status)) {
    fprintf(file, "%.*s", (int)buffer_length, buffer);
  }

  iree_allocator_free(host_allocator, buffer);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_buffer_view_append_to_builder(
    const iree_hal_buffer_view_t* buffer_view,
    iree_host_size_t max_element_count, iree_string_builder_t* builder) {
  // NOTE: we could see how many bytes are available in the builder (capacity -
  // size) and then pass those in to the initial format - if there's enough
  // space it'll fill what it needs. We'd need to adjust the string builder
  // afterward somehow.
  iree_host_size_t required_length = 0;
  iree_status_t status = iree_hal_buffer_view_format(
      buffer_view, max_element_count, /*buffer_capacity=*/0, /*buffer=*/NULL,
      &required_length);
  if (!iree_status_is_out_of_range(status)) {
    return status;
  }
  iree_status_free(status);
  char* buffer = NULL;
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_inline(builder, required_length, &buffer));
  if (!buffer) {
    return iree_ok_status();
  }
  return iree_hal_buffer_view_format(buffer_view, max_element_count,
                                     required_length + /*NUL=*/1, buffer,
                                     &required_length);
}
