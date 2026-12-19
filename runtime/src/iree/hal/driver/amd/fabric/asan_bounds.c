// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/fabric/asan_bounds.h"

// Limit the storage retained by a discontiguous pattern after all of its
// owners retire. Halving a larger interval bounds both tree depth and the
// work needed to locate an update, regardless of the order of admissions.
#define IREE_HAL_AMD_ASAN_LEAF_BYTES 1024u

typedef struct iree_hal_amd_asan_claim_t {
  // Shared by owning copies of an allocator range.
  iree_hal_resource_t resource;
  // Parent of the precise regions pinned by this preparation.
  iree_hal_amd_asan_bounds_t* bounds;
  // Exact backing interval of the preparation.
  iree_hal_amd_asan_span_t span;
  // Which boundaries may be changed during the claim.
  iree_hal_asan_prepare_flags_t flags;
} iree_hal_amd_asan_claim_t;

static iree_hal_amd_asan_span_t iree_hal_amd_asan_intersect(
    iree_hal_amd_asan_span_t a, iree_hal_amd_asan_span_t b) {
  const uint64_t begin = iree_max(a.begin, b.begin);
  const uint64_t end = iree_min(a.end, b.end);
  return begin < end ? (iree_hal_amd_asan_span_t){begin, end}
                     : (iree_hal_amd_asan_span_t){0, 0};
}

static bool iree_hal_amd_asan_is_leaf(const iree_hal_amd_asan_region_t* region,
                                      uint32_t shift) {
  return ((region->span.end - region->span.begin) >> shift) <=
         IREE_HAL_AMD_ASAN_LEAF_BYTES;
}

// Encode the intersection with one contiguous user extent. Only its end
// can be unaligned, so there is at most one partial shadow byte.
static void iree_hal_amd_asan_encode(uint32_t shift,
                                     iree_hal_amd_asan_span_t span,
                                     iree_hal_amd_asan_span_t live,
                                     uint8_t* target) {
  const uint64_t length = (span.end - span.begin) >> shift;
  live = iree_hal_amd_asan_intersect(span, live);
  if (!live.end) {
    memset(target, IREE_HAL_AMD_ASAN_POISON, length);
    return;
  }
  const uint64_t first = (live.begin - span.begin) >> shift;
  uint64_t last = (live.end - span.begin) >> shift;
  memset(target, IREE_HAL_AMD_ASAN_POISON, first);
  memset(target + first, 0, last - first);
  const uint8_t tail = live.end & ((1u << shift) - 1);
  if (tail) {
    target[last++] = tail;
  }
  memset(target + last, IREE_HAL_AMD_ASAN_POISON, length - last);
}

static void iree_hal_amd_asan_discard(iree_hal_amd_asan_bounds_t* bounds,
                                      iree_hal_amd_asan_region_t* region) {
  if (!region->subdivision) {
    return;
  }
  if (!iree_hal_amd_asan_is_leaf(region, bounds->shift)) {
    iree_hal_amd_asan_region_t* children = region->subdivision;
    iree_hal_amd_asan_discard(bounds, &children[0]);
    iree_hal_amd_asan_discard(bounds, &children[1]);
  }
  iree_allocator_free(bounds->host_allocator, region->subdivision);
  region->subdivision = NULL;
}

void iree_hal_amd_asan_bounds_initialize(
    uint64_t length, uint32_t shift, iree_allocator_t host_allocator,
    iree_hal_amd_asan_bounds_t* out_bounds) {
  *out_bounds = (iree_hal_amd_asan_bounds_t){
      .host_allocator = host_allocator,
      .shift = shift,
      .root = {.span = {0, length}, .live = {0, length}},
  };
  iree_slim_mutex_initialize(&out_bounds->mutex);
}

void iree_hal_amd_asan_bounds_deinitialize(iree_hal_amd_asan_bounds_t* bounds) {
  iree_hal_amd_asan_discard(bounds, &bounds->root);
  iree_slim_mutex_deinitialize(&bounds->mutex);
}

static iree_status_t iree_hal_amd_asan_expand(
    iree_hal_amd_asan_bounds_t* bounds, iree_hal_amd_asan_region_t* region) {
  const uint32_t shift = bounds->shift;
  const uint64_t length = (region->span.end - region->span.begin) >> shift;
  if (iree_hal_amd_asan_is_leaf(region, shift)) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
        bounds->host_allocator, length, &region->subdivision));
    iree_hal_amd_asan_encode(shift, region->span, region->live,
                             region->subdivision);
  } else {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(
        bounds->host_allocator, 2 * sizeof(*region), &region->subdivision));
    iree_hal_amd_asan_region_t* children = region->subdivision;
    const uint64_t middle = region->span.begin + ((length / 2) << shift);
    children[0].span = (iree_hal_amd_asan_span_t){region->span.begin, middle};
    children[1].span = (iree_hal_amd_asan_span_t){middle, region->span.end};
    for (int i = 0; i < 2; ++i) {
      children[i].live =
          iree_hal_amd_asan_intersect(children[i].span, region->live);
    }
  }
  return iree_ok_status();
}

// Retiring capacity must preserve even a hole between two live spans.
// Collapse only when one inline extent exactly represents the old bounds.
static void iree_hal_amd_asan_compact(iree_hal_amd_asan_bounds_t* bounds,
                                      iree_hal_amd_asan_region_t* region) {
  iree_hal_amd_asan_span_t live = {0};
  if (iree_hal_amd_asan_is_leaf(region, bounds->shift)) {
    const uint8_t* cells = region->subdivision;
    const uint64_t granule = UINT64_C(1) << bounds->shift;
    for (uint64_t offset = region->span.begin; offset < region->span.end;
         offset += granule) {
      const uint8_t cell = *cells++;
      if (cell == IREE_HAL_AMD_ASAN_POISON) {
        continue;
      }
      if (live.end && live.end != offset) {
        return;
      }
      if (!live.end) {
        live.begin = offset;
      }
      live.end = offset + (cell ? cell : granule);
    }
  } else {
    const iree_hal_amd_asan_region_t* children = region->subdivision;
    if (children[0].subdivision || children[1].subdivision) {
      return;
    }
    live = children[0].live;
    if (children[1].live.end) {
      if (live.end && live.end != children[1].live.begin) {
        return;
      }
      if (!live.end) {
        live.begin = children[1].live.begin;
      }
      live.end = children[1].live.end;
    }
  }
  iree_allocator_free(bounds->host_allocator, region->subdivision);
  region->subdivision = NULL;
  region->live = live;
}

// A whole-range claim pins only the paths to its two endpoints. A mutable
// claim also prepares every interior granule that may be changed separately.
static bool iree_hal_amd_asan_needs_precision(
    const iree_hal_amd_asan_claim_t* claim,
    const iree_hal_amd_asan_region_t* region) {
  return claim->span.begin < region->span.end &&
         claim->span.end > region->span.begin &&
         (iree_any_bit_set(claim->flags,
                           IREE_HAL_ASAN_PREPARE_FLAG_ALLOW_SUBRANGE_UPDATES) ||
          claim->span.begin > region->span.begin ||
          claim->span.end < region->span.end);
}

static void iree_hal_amd_asan_unpin_region(
    const iree_hal_amd_asan_claim_t* claim,
    iree_hal_amd_asan_region_t* region) {
  if (!iree_hal_amd_asan_needs_precision(claim, region)) {
    return;
  }
  if (!iree_hal_amd_asan_is_leaf(region, claim->bounds->shift)) {
    iree_hal_amd_asan_region_t* children = region->subdivision;
    iree_hal_amd_asan_unpin_region(claim, &children[0]);
    iree_hal_amd_asan_unpin_region(claim, &children[1]);
  }
  if (!--region->users) {
    iree_hal_amd_asan_compact(claim->bounds, region);
  }
}

static iree_status_t iree_hal_amd_asan_pin_region(
    const iree_hal_amd_asan_claim_t* claim,
    iree_hal_amd_asan_region_t* region) {
  if (!iree_hal_amd_asan_needs_precision(claim, region)) {
    return iree_ok_status();
  }
  if (!region->subdivision) {
    IREE_RETURN_IF_ERROR(iree_hal_amd_asan_expand(claim->bounds, region));
  }
  iree_status_t status = iree_ok_status();
  if (!iree_hal_amd_asan_is_leaf(region, claim->bounds->shift)) {
    iree_hal_amd_asan_region_t* children = region->subdivision;
    status = iree_hal_amd_asan_pin_region(claim, &children[0]);
    if (iree_status_is_ok(status)) {
      status = iree_hal_amd_asan_pin_region(claim, &children[1]);
      if (!iree_status_is_ok(status)) {
        iree_hal_amd_asan_unpin_region(claim, &children[0]);
      }
    }
  }
  if (iree_status_is_ok(status)) {
    ++region->users;
  } else if (!region->users) {
    iree_hal_amd_asan_compact(claim->bounds, region);
  }
  return status;
}

static void iree_hal_amd_asan_claim_destroy(iree_hal_resource_t* resource) {
  iree_hal_amd_asan_claim_t* claim = (iree_hal_amd_asan_claim_t*)resource;
  iree_hal_amd_asan_bounds_t* bounds = claim->bounds;
  iree_slim_mutex_lock(&bounds->mutex);
  iree_hal_amd_asan_unpin_region(claim, &bounds->root);
  iree_slim_mutex_unlock(&bounds->mutex);
  iree_allocator_free(bounds->host_allocator, claim);
}

static const iree_hal_resource_vtable_t iree_hal_amd_asan_claim_vtable = {
    .destroy = iree_hal_amd_asan_claim_destroy,
};

iree_status_t iree_hal_amd_asan_bounds_prepare(
    iree_hal_amd_asan_bounds_t* bounds,
    iree_hal_buffer_asan_preparation_t* preparation) {
  preparation->owner = NULL;
  const iree_hal_buffer_range_t range = preparation->range;
  if (!preparation->flags && !range.byte_offset &&
      range.byte_length == bounds->root.span.end) {
    return iree_ok_status();
  }
  iree_hal_amd_asan_claim_t* claim = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(bounds->host_allocator,
                                             sizeof(*claim), (void**)&claim));
  claim->bounds = bounds;
  claim->span = (iree_hal_amd_asan_span_t){
      range.byte_offset, range.byte_offset + range.byte_length};
  claim->flags = preparation->flags;
  iree_slim_mutex_lock(&bounds->mutex);
  iree_status_t status = iree_hal_amd_asan_pin_region(claim, &bounds->root);
  iree_slim_mutex_unlock(&bounds->mutex);
  if (iree_status_is_ok(status)) {
    iree_hal_resource_initialize(&iree_hal_amd_asan_claim_vtable,
                                 &claim->resource);
    preparation->owner = &claim->resource;
  } else {
    iree_allocator_free(bounds->host_allocator, claim);
  }
  return status;
}

static void iree_hal_amd_asan_set_bounds(iree_hal_amd_asan_bounds_t* bounds,
                                         iree_hal_amd_asan_region_t* region,
                                         iree_hal_amd_asan_span_t span,
                                         iree_hal_amd_asan_span_t live) {
  span = iree_hal_amd_asan_intersect(region->span, span);
  if (!span.end) {
    return;
  }
  if (!region->users) {
    // A partial edit pins every ancestor. Without such a pin this update
    // replaces the entire region, including any residual mixed pattern.
    IREE_ASSERT(span.begin == region->span.begin &&
                span.end == region->span.end);
    iree_hal_amd_asan_discard(bounds, region);
    region->live = iree_hal_amd_asan_intersect(span, live);
  } else if (iree_hal_amd_asan_is_leaf(region, bounds->shift)) {
    uint8_t* cells = region->subdivision;
    iree_hal_amd_asan_encode(
        bounds->shift, span, live,
        cells + ((span.begin - region->span.begin) >> bounds->shift));
  } else {
    iree_hal_amd_asan_region_t* children = region->subdivision;
    iree_hal_amd_asan_set_bounds(bounds, &children[0], span, live);
    iree_hal_amd_asan_set_bounds(bounds, &children[1], span, live);
  }
}

iree_hal_amd_asan_span_t iree_hal_amd_asan_bounds_update(
    iree_hal_amd_asan_bounds_t* bounds, iree_hal_amd_asan_span_t span,
    iree_hal_amd_asan_span_t live) {
  iree_slim_mutex_lock(&bounds->mutex);
  iree_hal_amd_asan_span_t changed = span;
  const iree_hal_amd_asan_span_t previous = bounds->root.live;
  if (!bounds->root.subdivision && live.begin == previous.begin) {
    // Same-address cache growth can change just one partial shadow byte.
    const uint64_t mask = (UINT64_C(1) << bounds->shift) - 1;
    changed.begin = iree_min(previous.end, live.end) & ~mask;
    changed.end = previous.end == live.end
                      ? changed.begin
                      : (iree_max(previous.end, live.end) + mask) & ~mask;
  }
  iree_hal_amd_asan_set_bounds(bounds, &bounds->root, span, live);
  iree_slim_mutex_unlock(&bounds->mutex);
  return changed;
}

static void iree_hal_amd_asan_copy_bounds(
    const iree_hal_amd_asan_region_t* region, uint32_t shift,
    iree_hal_amd_asan_span_t target_span, uint8_t* target) {
  const iree_hal_amd_asan_span_t span =
      iree_hal_amd_asan_intersect(target_span, region->span);
  if (!span.end) {
    return;
  }
  uint8_t* local = target + ((span.begin - target_span.begin) >> shift);
  if (!region->subdivision) {
    iree_hal_amd_asan_encode(shift, span, region->live, local);
  } else if (iree_hal_amd_asan_is_leaf(region, shift)) {
    const uint8_t* cells = region->subdivision;
    memcpy(local, cells + ((span.begin - region->span.begin) >> shift),
           (span.end - span.begin) >> shift);
  } else {
    const iree_hal_amd_asan_region_t* children = region->subdivision;
    iree_hal_amd_asan_copy_bounds(&children[0], shift, span, local);
    iree_hal_amd_asan_copy_bounds(&children[1], shift, span, local);
  }
}

void iree_hal_amd_asan_bounds_write(const iree_hal_amd_asan_bounds_t* bounds,
                                    uint32_t shift,
                                    iree_hal_amd_asan_span_t span,
                                    uint8_t* target) {
  iree_hal_amd_asan_copy_bounds(&bounds->root, shift, span, target);
}
