// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Local storage of a bounded XDNA kernel binding.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_KERNEL_BINDING_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_KERNEL_BINDING_H_

#include "loom/analysis/view_regions.h"
#include "loom/rewrite/rewriter.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_xdna_kernel_binding_plan_t {
  // Source kernel argument replaced by invocation-local storage.
  loom_value_id_t source_argument;

  // Corresponding external pipeline binding.
  loom_value_id_t external_binding;

  // External binding after applying the array ABI alignment contract.
  loom_value_id_t external_buffer;

  // One local snapshot. Ordinary kernels consume it once, then hand any
  // modified record back to the transfer strand through a second protocol.
  loom_value_id_t local_buffer;

  // Ingress credits, or INVALID when the kernel overwrites the whole record.
  loom_value_id_t input_channel;

  // Single-slot protocol for return of a writable record.
  loom_value_id_t output_channel;

  // Read or write obligation held by the compute strand.
  loom_value_id_t obligation;

  // External view used by both halves of the DMA strand.
  loom_value_id_t external_view;

  // Complete local allocation, relative to the original binding origin.
  int64_t byte_length;

  // First byte included in both the external and the local DMA views.
  int64_t transfer_begin;

  // Exclusive end of the DMA views.
  int64_t transfer_end;

  // End of the contiguous prefix of the transfer guaranteed to be written.
  int64_t initialized_end;

  // Required alignment of each invocation-local staging allocation.
  uint64_t byte_alignment;

  // Derived memory effects through this binding.
  loom_view_access_flags_t access;

  // An earlier operation wrote this binding during alias order analysis.
  bool written;

  // First byte of the external DMA record, relative to its binding.
  loom_value_id_t record_offset;

  // Conservative root identity and alias partition across accessed views.
  loom_view_region_t root_region;

  // True when the source kernel observes this binding.
  bool used;

  // Typed view of one byte record.
  loom_type_t record_view_type;
  // Channel obligation for consuming a record.
  loom_type_t read_type;
  // Channel obligation for producing a record.
  loom_type_t write_type;
} loom_xdna_kernel_binding_plan_t;

// Two potentially overlapping bindings with fixed DMA slots in one local
// allocation. At execution the mobile projection can move to share the
// fixed binding's coordinates. Other allocations remain independent.
typedef struct loom_xdna_kernel_binding_pair_t {
  // Binding placed after the mobile home slot.
  loom_xdna_kernel_binding_plan_t* fixed;
  // Binding placed at byte zero when the external records do not overlap.
  loom_xdna_kernel_binding_plan_t* mobile;
  // Local byte zero of the fixed binding.
  int64_t pivot;
  // Allocation size including the largest possible mobile overhang.
  int64_t byte_length;
  // Root and projection facts retained for rebasing buffer.view operations.
  const loom_view_region_t* regions;
  // Number of entries in |regions|.
  iree_host_size_t region_count;
  // Original external address of the fixed binding.
  loom_value_id_t fixed_address;
  // Original external address of the mobile binding.
  loom_value_id_t mobile_address;
  // Whether the transferred windows intersect for this invocation.
  loom_value_id_t overlap;
  // Local byte zero of the mobile binding in this invocation.
  loom_value_id_t position;
} loom_xdna_kernel_binding_pair_t;

// Forms the worker's local origins and moves any mobile ingress into place
// after the one-shot DMA handoffs. Rewrites the source's base projections.
iree_status_t loom_xdna_kernel_pair_prepare(
    loom_rewriter_t* rewriter, loom_xdna_kernel_binding_pair_t* pair,
    uint32_t address_alignment, loom_location_id_t location);

// Returns a mobile writer's final record to its fixed DMA slot.
iree_status_t loom_xdna_kernel_pair_finish(
    loom_builder_t* builder, const loom_xdna_kernel_binding_pair_t* pair,
    loom_location_id_t location);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_ARRAY_KERNEL_BINDING_H_
