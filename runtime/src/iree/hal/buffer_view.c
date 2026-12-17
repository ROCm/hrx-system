// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/buffer_view.h"

#include "iree/base/api.h"
#include "iree/base/checked_math.h"
#include "iree/hal/allocator.h"
#include "iree/hal/buffer_view_util.h"
#include "iree/hal/resource.h"

struct iree_hal_buffer_view_t {
  // Number of references to this view.
  iree_atomic_ref_count_t ref_count;
  // Owns the view and its inline dimensions.
  iree_allocator_t host_allocator;
  // Retained backing buffer, possibly a subspan.
  iree_hal_buffer_t* buffer;
  // Logical type and bit width of each element.
  iree_hal_element_type_t element_type;
  // Layout of the elements in the buffer.
  iree_hal_encoding_type_t encoding_type;
  // Packed byte length, excluding any padding in the backing buffer.
  iree_device_size_t byte_length;
  // Number of inline dimensions, fixed at creation.
  iree_host_size_t shape_rank;
  // Mutable via reshape while preserving the element count.
  iree_hal_dim_t shape[];
};

// A zero anywhere in the shape makes it empty, even when earlier dimensions
// alone have an unrepresentable product.
static iree_status_t iree_hal_buffer_view_count_elements(
    iree_host_size_t shape_rank, const iree_hal_dim_t* shape,
    iree_device_size_t* out_count) {
  iree_device_size_t count = 1;
  bool overflow = false;
  for (iree_host_size_t i = 0; i < shape_rank; ++i) {
    if (!shape[i]) {
      count = 0;
      overflow = false;
      break;
    }
    overflow =
        overflow || !iree_device_size_checked_mul(count, shape[i], &count);
  }
  if (IREE_UNLIKELY(overflow || count > IREE_HOST_SIZE_MAX)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "buffer view element count overflows");
  }
  *out_count = count;
  return iree_ok_status();
}

static iree_status_t iree_hal_buffer_view_dense_size(
    iree_host_size_t shape_rank, const iree_hal_dim_t* shape,
    iree_hal_element_type_t element_type, iree_device_size_t* out_byte_length) {
  const iree_device_size_t bit_count = iree_hal_element_bit_count(element_type);
  if (IREE_UNLIKELY(bit_count == 0)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "buffer view requires a nonzero element width");
  }
  iree_device_size_t count = 0;
  IREE_RETURN_IF_ERROR(
      iree_hal_buffer_view_count_elements(shape_rank, shape, &count));

  // Eight packed elements occupy exactly bit_count bytes. Convert complete
  // groups to bytes before adding the rounded tail so the intermediate bit
  // count need not fit in a device size.
  const iree_device_size_t tail_bytes =
      iree_hal_element_packed_byte_count(element_type, count % 8);
  iree_device_size_t byte_length = 0;
  if (IREE_UNLIKELY(!iree_device_size_checked_mul_add(
          tail_bytes, count / 8, bit_count, &byte_length))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "buffer view byte length overflows");
  }
  *out_byte_length = byte_length;
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_hal_buffer_compute_view_size(
    iree_host_size_t shape_rank, const iree_hal_dim_t* shape,
    iree_hal_element_type_t element_type,
    iree_hal_encoding_type_t encoding_type,
    iree_device_size_t* out_allocation_size) {
  IREE_ASSERT_ARGUMENT(!shape_rank || shape);
  IREE_ASSERT_ARGUMENT(out_allocation_size);
  *out_allocation_size = 0;
  if (encoding_type != IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "unimplemented encoding type size calculation");
  }
  return iree_hal_buffer_view_dense_size(shape_rank, shape, element_type,
                                         out_allocation_size);
}

// Both direct wrapping and pool allocation supply a validated byte length.
static iree_status_t iree_hal_buffer_view_wrap(
    iree_hal_buffer_t* buffer, iree_device_size_t byte_length,
    iree_host_size_t shape_rank, const iree_hal_dim_t* shape,
    iree_hal_element_type_t element_type,
    iree_hal_encoding_type_t encoding_type, iree_allocator_t host_allocator,
    iree_hal_buffer_view_t** out_buffer_view) {
  if (IREE_UNLIKELY(byte_length > iree_hal_buffer_byte_length(buffer))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "buffer view needs %" PRIdsz
                            " bytes but buffer has %" PRIdsz,
                            byte_length, iree_hal_buffer_byte_length(buffer));
  }
  iree_host_size_t allocation_size = 0;
  if (IREE_UNLIKELY(!iree_host_size_checked_mul_add(
          sizeof(iree_hal_buffer_view_t), shape_rank, sizeof(*shape),
          &allocation_size))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "buffer view metadata size overflows");
  }
  iree_hal_buffer_view_t* buffer_view = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, allocation_size,
                                             (void**)&buffer_view));
  iree_atomic_ref_count_init(&buffer_view->ref_count);
  buffer_view->host_allocator = host_allocator;
  buffer_view->buffer = buffer;
  iree_hal_buffer_retain(buffer);
  buffer_view->element_type = element_type;
  buffer_view->encoding_type = encoding_type;
  buffer_view->byte_length = byte_length;
  buffer_view->shape_rank = shape_rank;
  if (shape_rank) {
    memcpy(buffer_view->shape, shape, shape_rank * sizeof(*shape));
  }
  *out_buffer_view = buffer_view;
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_hal_buffer_view_create(
    iree_hal_buffer_t* buffer, iree_host_size_t shape_rank,
    const iree_hal_dim_t* shape, iree_hal_element_type_t element_type,
    iree_hal_encoding_type_t encoding_type, iree_allocator_t host_allocator,
    iree_hal_buffer_view_t** out_buffer_view) {
  IREE_ASSERT_ARGUMENT(buffer);
  IREE_ASSERT_ARGUMENT(out_buffer_view);

  *out_buffer_view = NULL;
  if (IREE_UNLIKELY(shape_rank > 0 && !shape)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "no shape dimensions specified");
  }

  IREE_TRACE_ZONE_BEGIN(z0);

  iree_device_size_t byte_length = 0;
  iree_status_t status = iree_hal_buffer_view_dense_size(
      shape_rank, shape, element_type, &byte_length);
  if (iree_status_is_ok(status)) {
    status = iree_hal_buffer_view_wrap(buffer, byte_length, shape_rank, shape,
                                       element_type, encoding_type,
                                       host_allocator, out_buffer_view);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_buffer_view_create_like(
    iree_hal_buffer_t* buffer, iree_hal_buffer_view_t* like_view,
    iree_allocator_t host_allocator, iree_hal_buffer_view_t** out_buffer_view) {
  IREE_ASSERT_ARGUMENT(buffer);
  IREE_ASSERT_ARGUMENT(like_view);
  IREE_ASSERT_ARGUMENT(out_buffer_view);
  *out_buffer_view = NULL;
  return iree_hal_buffer_view_wrap(
      buffer, like_view->byte_length, like_view->shape_rank, like_view->shape,
      like_view->element_type, like_view->encoding_type, host_allocator,
      out_buffer_view);
}

IREE_API_EXPORT iree_status_t iree_hal_buffer_view_create_uninitialized(
    iree_hal_pool_t* pool, iree_device_size_t min_alignment,
    iree_host_size_t shape_rank, const iree_hal_dim_t* shape,
    iree_hal_element_type_t element_type,
    iree_hal_encoding_type_t encoding_type,
    iree_hal_buffer_view_t** out_buffer_view) {
  IREE_ASSERT_ARGUMENT(pool);
  IREE_ASSERT_ARGUMENT(out_buffer_view);
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_device_size_t allocation_size = 0;
  iree_status_t status = iree_hal_buffer_compute_view_size(
      shape_rank, shape, element_type, encoding_type, &allocation_size);

  iree_hal_buffer_t* buffer = NULL;
  if (iree_status_is_ok(status)) {
    const iree_device_size_t reservation_size = iree_max(allocation_size, 1u);
    status = iree_hal_pool_allocate_buffer(
        pool,
        iree_hal_make_pool_reservation_request(reservation_size, min_alignment),
        iree_infinite_timeout(), &buffer);
  }

  if (iree_status_is_ok(status)) {
    status = iree_hal_buffer_view_wrap(
        buffer, allocation_size, shape_rank, shape, element_type, encoding_type,
        iree_hal_pool_host_allocator(pool), out_buffer_view);
  }
  iree_hal_buffer_release(buffer);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT void iree_hal_buffer_view_retain(
    iree_hal_buffer_view_t* buffer_view) {
  if (IREE_LIKELY(buffer_view)) {
    iree_atomic_ref_count_inc(&buffer_view->ref_count);
  }
}

IREE_API_EXPORT void iree_hal_buffer_view_release(
    iree_hal_buffer_view_t* buffer_view) {
  if (IREE_LIKELY(buffer_view) &&
      iree_atomic_ref_count_dec(&buffer_view->ref_count) == 1) {
    iree_hal_buffer_view_destroy(buffer_view);
  }
}

IREE_API_EXPORT void iree_hal_buffer_view_destroy(
    iree_hal_buffer_view_t* buffer_view) {
  iree_allocator_t host_allocator = buffer_view->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_buffer_release(buffer_view->buffer);
  iree_allocator_free(host_allocator, buffer_view);
  IREE_TRACE_ZONE_END(z0);
}

IREE_API_EXPORT iree_hal_buffer_t* iree_hal_buffer_view_buffer(
    const iree_hal_buffer_view_t* buffer_view) {
  IREE_ASSERT_ARGUMENT(buffer_view);
  return buffer_view->buffer;
}

IREE_API_EXPORT iree_host_size_t
iree_hal_buffer_view_shape_rank(const iree_hal_buffer_view_t* buffer_view) {
  IREE_ASSERT_ARGUMENT(buffer_view);
  return buffer_view->shape_rank;
}

IREE_API_EXPORT const iree_hal_dim_t* iree_hal_buffer_view_shape_dims(
    const iree_hal_buffer_view_t* buffer_view) {
  IREE_ASSERT_ARGUMENT(buffer_view);
  return buffer_view->shape;
}

IREE_API_EXPORT iree_hal_dim_t iree_hal_buffer_view_shape_dim(
    const iree_hal_buffer_view_t* buffer_view, iree_host_size_t index) {
  IREE_ASSERT_ARGUMENT(buffer_view);
  if (IREE_UNLIKELY(index >= buffer_view->shape_rank)) {
    return 0;
  }
  return buffer_view->shape[index];
}

IREE_API_EXPORT iree_host_size_t
iree_hal_buffer_view_element_count(const iree_hal_buffer_view_t* buffer_view) {
  IREE_ASSERT_ARGUMENT(buffer_view);
  if (!buffer_view->byte_length) {
    return 0;
  }
  iree_host_size_t element_count = 1;
  for (iree_host_size_t i = 0; i < buffer_view->shape_rank; ++i) {
    element_count *= buffer_view->shape[i];
  }
  return element_count;
}

IREE_API_EXPORT iree_status_t iree_hal_buffer_view_shape(
    const iree_hal_buffer_view_t* buffer_view, iree_host_size_t rank_capacity,
    iree_hal_dim_t* out_shape, iree_host_size_t* out_shape_rank) {
  IREE_ASSERT_ARGUMENT(buffer_view);

  if (out_shape_rank) {
    *out_shape_rank = buffer_view->shape_rank;
  }
  if (rank_capacity < buffer_view->shape_rank) {
    // Not an error; just a size query.
    return iree_status_from_code(IREE_STATUS_OUT_OF_RANGE);
  }

  IREE_ASSERT(buffer_view->shape_rank == 0 || out_shape);
  for (iree_host_size_t i = 0; i < buffer_view->shape_rank; ++i) {
    out_shape[i] = buffer_view->shape[i];
  }

  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_hal_buffer_view_reshape(
    iree_hal_buffer_view_t* buffer_view, const iree_hal_dim_t* shape,
    iree_host_size_t shape_rank) {
  IREE_ASSERT_ARGUMENT(buffer_view);
  IREE_ASSERT_ARGUMENT(!shape_rank || shape);

  if (shape_rank != buffer_view->shape_rank) {
    // Rank changes require reallocation of the structure as we inline the
    // shape dimensions. We could lighten this restriction to allow for rank
    // reduction but knowing that rank changes aren't allowed is easier than
    // remembering all the conditions in which they may be.
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "buffer view reshapes must have the same rank; "
                            "target=%" PRIhsz ", existing=%" PRIhsz,
                            shape_rank, buffer_view->shape_rank);
  }

  iree_device_size_t new_element_count = 0;
  IREE_RETURN_IF_ERROR(iree_hal_buffer_view_count_elements(shape_rank, shape,
                                                           &new_element_count));
  iree_device_size_t old_element_count =
      iree_hal_buffer_view_element_count(buffer_view);
  if (new_element_count != old_element_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "buffer view reshapes must have the same element "
                            "count; target=%" PRIdsz ", existing=%" PRIdsz,
                            new_element_count, old_element_count);
  }

  for (iree_host_size_t i = 0; i < shape_rank; ++i) {
    buffer_view->shape[i] = shape[i];
  }

  return iree_ok_status();
}

IREE_API_EXPORT iree_hal_element_type_t
iree_hal_buffer_view_element_type(const iree_hal_buffer_view_t* buffer_view) {
  IREE_ASSERT_ARGUMENT(buffer_view);
  return buffer_view->element_type;
}

IREE_API_EXPORT iree_host_size_t
iree_hal_buffer_view_element_size(const iree_hal_buffer_view_t* buffer_view) {
  IREE_ASSERT_ARGUMENT(buffer_view);
  return iree_hal_element_dense_byte_count(buffer_view->element_type);
}

IREE_API_EXPORT iree_hal_encoding_type_t
iree_hal_buffer_view_encoding_type(const iree_hal_buffer_view_t* buffer_view) {
  IREE_ASSERT_ARGUMENT(buffer_view);
  return buffer_view->encoding_type;
}

IREE_API_EXPORT iree_device_size_t
iree_hal_buffer_view_byte_length(const iree_hal_buffer_view_t* buffer_view) {
  IREE_ASSERT_ARGUMENT(buffer_view);
  return buffer_view->byte_length;
}

IREE_API_EXPORT iree_status_t iree_hal_buffer_view_compute_offset(
    const iree_hal_buffer_view_t* buffer_view, iree_host_size_t indices_count,
    const iree_hal_dim_t* indices, iree_device_size_t* out_offset) {
  IREE_ASSERT_ARGUMENT(buffer_view);
  return iree_hal_buffer_compute_view_offset(
      buffer_view->shape_rank, buffer_view->shape, buffer_view->element_type,
      buffer_view->encoding_type, indices_count, indices, out_offset);
}

IREE_API_EXPORT iree_status_t iree_hal_buffer_view_compute_range(
    const iree_hal_buffer_view_t* buffer_view, iree_host_size_t indices_count,
    const iree_hal_dim_t* start_indices, iree_host_size_t lengths_count,
    const iree_hal_dim_t* lengths, iree_device_size_t* out_start_offset,
    iree_device_size_t* out_length) {
  IREE_ASSERT_ARGUMENT(buffer_view);
  return iree_hal_buffer_compute_view_range(
      buffer_view->shape_rank, buffer_view->shape, buffer_view->element_type,
      buffer_view->encoding_type, indices_count, start_indices, lengths_count,
      lengths, out_start_offset, out_length);
}
