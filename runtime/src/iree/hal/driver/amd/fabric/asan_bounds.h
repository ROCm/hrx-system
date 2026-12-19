// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_FABRIC_ASAN_BOUNDS_H_
#define IREE_HAL_DRIVER_AMD_FABRIC_ASAN_BOUNDS_H_

#include "iree/base/threading/mutex.h"
#include "iree/hal/buffer.h"

#ifdef __cplusplus
extern "C" {
#endif

// A shadow byte is zero for a full granule, the accessible prefix length
// for a partial granule, or poison for inaccessible storage.
#define IREE_HAL_AMD_ASAN_POISON 0xFAu

typedef struct iree_hal_amd_asan_span_t {
  // Inclusive first application byte, relative to the reservation.
  uint64_t begin;
  // Exclusive end in the same coordinates.
  uint64_t end;
} iree_hal_amd_asan_span_t;

typedef struct iree_hal_amd_asan_region_t {
  // Aligned portion of the reservation represented by this node.
  iree_hal_amd_asan_span_t span;
  // Single addressable interval when subdivision is NULL.
  iree_hal_amd_asan_span_t live;
  // Preparations that can update part of this region independently.
  iree_host_size_t users;
  // Two children for a branch or shadow bytes for a leaf.
  void* subdivision;
} iree_hal_amd_asan_region_t;

// Logical addressability, independent of installed mappings. A whole-range
// update needs only the inline interval. Subrange admission expands just the
// regions that may subsequently require finer updates.
typedef struct iree_hal_amd_asan_bounds_t {
  // Allocator for independently reclaimable subdivisions and claim owners.
  iree_allocator_t host_allocator;
  // Protects the tree through publication to a device shadow mapping.
  iree_slim_mutex_t mutex;
  // Log2 application bytes per shadow byte in a prepared allocator.
  uint32_t shift;
  // Initially all bytes of a raw reservation are eligible for mapping.
  iree_hal_amd_asan_region_t root;
} iree_hal_amd_asan_bounds_t;

void iree_hal_amd_asan_bounds_initialize(
    uint64_t length, uint32_t shift, iree_allocator_t host_allocator,
    iree_hal_amd_asan_bounds_t* out_bounds);

void iree_hal_amd_asan_bounds_deinitialize(iree_hal_amd_asan_bounds_t* bounds);

// Prepares capacity without changing addressability. The returned owner
// borrows |bounds| and must be released before the reservation.
iree_status_t iree_hal_amd_asan_bounds_prepare(
    iree_hal_amd_asan_bounds_t* bounds,
    iree_hal_buffer_asan_preparation_t* preparation);

// Replaces the live bytes of |span| at an ordered ownership boundary and
// returns the granule-aligned interval requiring device publication.
iree_hal_amd_asan_span_t iree_hal_amd_asan_bounds_update(
    iree_hal_amd_asan_bounds_t* bounds, iree_hal_amd_asan_span_t span,
    iree_hal_amd_asan_span_t live);

// Writes |span| into a device's precise shadow with bounds->mutex held.
// Raw reservations can project to devices with different shadow scales.
// Subrange advice requires an identical granule on all checked devices.
void iree_hal_amd_asan_bounds_write(const iree_hal_amd_asan_bounds_t* bounds,
                                    uint32_t shift,
                                    iree_hal_amd_asan_span_t span,
                                    uint8_t* target);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVER_AMD_FABRIC_ASAN_BOUNDS_H_
