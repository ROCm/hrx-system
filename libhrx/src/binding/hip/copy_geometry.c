// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "binding/hip/copy_geometry.h"

static bool iree_hip_copy_layout_calculate(hipPitchedPtr pointer, size_t x,
                                           size_t y, size_t z, hipExtent extent,
                                           iree_hip_copy_layout_t* out_layout) {
  iree_host_size_t rows_per_slice = pointer.ysize;
  iree_host_size_t slice_pitch = 0;
  iree_host_size_t offset = 0;
  iree_host_size_t row_offset = 0;
  iree_host_size_t span = 0;
  iree_host_size_t leading_rows = 0;
  iree_host_size_t end = 0;
  if (IREE_UNLIKELY(
          (rows_per_slice == 0 &&
           !iree_host_size_checked_add(y, extent.height, &rows_per_slice)) ||
          !iree_host_size_checked_mul(pointer.pitch, rows_per_slice,
                                      &slice_pitch) ||
          !iree_host_size_checked_mul(z, slice_pitch, &offset) ||
          !iree_host_size_checked_mul(y, pointer.pitch, &row_offset) ||
          !iree_host_size_checked_add(offset, row_offset, &offset) ||
          !iree_host_size_checked_add(offset, x, &offset) ||
          !iree_host_size_checked_mul(extent.depth - 1, slice_pitch, &span) ||
          !iree_host_size_checked_mul(extent.height - 1, pointer.pitch,
                                      &leading_rows) ||
          !iree_host_size_checked_add(span, leading_rows, &span) ||
          !iree_host_size_checked_add(span, extent.width, &span) ||
          !iree_host_size_checked_add(offset, span, &end))) {
    return false;
  }
  *out_layout = (iree_hip_copy_layout_t){
      .offset = offset,
      .span = span,
      .row_pitch = pointer.pitch,
      .slice_pitch = slice_pitch,
  };
  return true;
}

bool iree_hip_copy_geometry_calculate(const hipMemcpy3DParms* params,
                                      iree_hip_copy_geometry_t* out_geometry) {
  out_geometry->extent = (hipExtent){
      params->extent.width, params->extent.height, params->extent.depth};
  iree_host_size_t slice_length = 0;
  return iree_host_size_checked_mul(params->extent.width, params->extent.height,
                                    &slice_length) &&
         iree_host_size_checked_mul(slice_length, params->extent.depth,
                                    &out_geometry->length) &&
         iree_hip_copy_layout_calculate(
             params->srcPtr, params->srcPos.x, params->srcPos.y,
             params->srcPos.z, out_geometry->extent, &out_geometry->source) &&
         iree_hip_copy_layout_calculate(
             params->dstPtr, params->dstPos.x, params->dstPos.y,
             params->dstPos.z, out_geometry->extent, &out_geometry->target);
}

// Returns the start of the first row whose end exceeds |offset|. The caller
// has already checked that |offset| is within the layout's span.
static uintptr_t iree_hip_copy_row_at(hipExtent extent,
                                      const iree_hip_copy_layout_t* layout,
                                      uintptr_t offset) {
  const uintptr_t tail = offset % layout->slice_pitch;
  const uintptr_t slice = offset - tail;
  const uintptr_t row =
      tail / layout->row_pitch + (tail % layout->row_pitch >= extent.width);
  return slice +
         (row < extent.height ? row * layout->row_pitch : layout->slice_pitch);
}

bool iree_hip_copy_geometry_overlaps(const iree_hip_copy_geometry_t* geometry,
                                     uintptr_t source, uintptr_t target) {
  const uintptr_t source_end = source + geometry->source.span;
  const uintptr_t target_end = target + geometry->target.span;
  if (source_end <= target || target_end <= source) {
    return false;
  }
  const hipExtent extent = geometry->extent;
  if (extent.height == 1 && extent.depth == 1) {
    return true;
  }

  // Two columns of the same pitched allocation can have interleaved rows.
  // Every slice starts on a row boundary, so check their alignment just once.
  const uintptr_t pitch = geometry->source.row_pitch;
  if (pitch == geometry->target.row_pitch) {
    const uintptr_t distance =
        source < target ? target - source : source - target;
    const uintptr_t column = distance % pitch;
    if (column >= extent.width && pitch - column >= extent.width) {
      return false;
    }
  }

  // Merge the two ordered sets of rows, skipping directly to the other
  // operand's current row even when it lies across a slice boundary.
  uintptr_t source_row = source;
  uintptr_t target_row = target;
  while (source_row < target_end && target_row < source_end) {
    if (source_row + extent.width <= target_row) {
      source_row = source + iree_hip_copy_row_at(extent, &geometry->source,
                                                 target_row - source);
    } else if (target_row + extent.width <= source_row) {
      target_row = target + iree_hip_copy_row_at(extent, &geometry->target,
                                                 source_row - target);
    } else {
      return true;
    }
  }
  return false;
}
