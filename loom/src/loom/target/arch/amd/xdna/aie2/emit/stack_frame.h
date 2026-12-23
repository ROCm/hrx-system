// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AIE2 upward-growing function frames and stack reservation placement.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_STACK_FRAME_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_STACK_FRAME_H_

#include "iree/base/internal/arena.h"
#include "loom/codegen/low/storage_layout.h"
#include "loom/error/emitter.h"

#ifdef __cplusplus
extern "C" {
#endif

// AIE2 stack slots are aligned to native SP adjustment granularity.
#define LOOM_AIE2_STACK_ALIGNMENT_BYTES 32u
// Largest positive PADDA_sp_imm displacement (signed 18-bit, step 32).
#define LOOM_AIE2_STACK_MAX_FRAME_BYTES 131040u

// Append-only target placement of the shared storage reservation inventory.
typedef struct loom_aie2_stack_layout_t {
  // Arena whose lifetime spans every allocation repair and native planning.
  iree_arena_allocator_t* arena;
  // Distance below SP for each generic reservation ordinal; zero for non-stack.
  uint64_t* depths;
  // Number of projected reservations.
  iree_host_size_t count;
  // Allocated entries in depths.
  iree_host_size_t capacity;
  // Greatest occupied depth, excluding final frame alignment padding.
  uint64_t byte_length;
  // Strongest alignment of any stack reservation.
  uint64_t minimum_alignment;
} loom_aie2_stack_layout_t;

// Appends one verified reservation shape and returns its distance below SP.
iree_status_t loom_aie2_stack_layout_append(loom_storage_space_t space,
                                            uint64_t byte_size,
                                            uint64_t byte_alignment,
                                            loom_aie2_stack_layout_t* layout,
                                            uint64_t* out_depth);

// Extends the target projection with the suffix of a newer shared layout.
iree_status_t loom_aie2_stack_layout_extend(
    const loom_low_storage_layout_t* source, loom_aie2_stack_layout_t* layout);

typedef struct loom_aie2_stack_frame_t {
  // Aligned extent acquired on entry and released on every return.
  uint64_t byte_length;
  // Final storage positions borrowing the shared flattened handle index.
  loom_low_storage_layout_t storage_layout;
  // Complete stack requirement owned by a worker; zero when helper.
  uint64_t storage_byte_length;
  // Minimum placement alignment of owned stack storage, or zero.
  uint64_t storage_minimum_alignment;
} loom_aie2_stack_frame_t;

// Finishes the native frame and its source-address projection.
iree_status_t loom_aie2_stack_frame_build(
    const loom_module_t* module, const loom_op_t* function_op,
    const loom_low_storage_layout_t* source, loom_aie2_stack_layout_t* layout,
    uint64_t callee_byte_length, bool is_helper,
    iree_diagnostic_emitter_t emitter, bool* out_accepted,
    loom_aie2_stack_frame_t* out_frame);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2_EMIT_STACK_FRAME_H_
