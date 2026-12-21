// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_TASK_LIST_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_TASK_LIST_H_

#include <stdint.h>

// One controller-prepared argument record at the end of a selector tile's
// SRAM. Only the binding origin is relocated. The core streams derived
// tasks into column SRAM and never modifies the binding or the selectors.
enum {
  AIE4_LIST_BASE_HIGH,
  AIE4_LIST_BASE_LOW,
  AIE4_LIST_BOUND,
  AIE4_LIST_STEP,
  AIE4_LIST_OFFSETS,
  AIE4_LIST_OFFSET_STRIDE,
  AIE4_LIST_LENGTHS,
  AIE4_LIST_LENGTH_STRIDE,
  AIE4_LIST_LENGTH_SHIFT,
  AIE4_LIST_LENGTH_SCALE,
  AIE4_LIST_DESCRIPTOR,
  AIE4_LIST_QUEUE,
  AIE4_LIST_FIRST_SLOT,
  AIE4_LIST_MARKER,
  AIE4_LIST_FULL_LENGTH,
  // Pitched tasks always load a length. This word instead scales the
  // selected count to the shim descriptor's encoded row wrap.
  AIE4_LIST_WRAP_SCALE = AIE4_LIST_FULL_LENGTH,
  AIE4_LIST_ZERO,
  AIE4_LIST_ARGUMENT_BYTES = (AIE4_LIST_ZERO + 1) * 4,
};

// All segments of a transposed list have the same length. Its writer
// uses the four per-segment length fields to derive the live DMA shape.
enum {
  AIE4_PANEL_ORIGIN = AIE4_LIST_LENGTHS,
  AIE4_PANEL_PIECE_WORDS = AIE4_LIST_LENGTH_STRIDE,
  AIE4_PANEL_ACQUIRE = AIE4_LIST_LENGTH_SHIFT,
  AIE4_PANEL_SEGMENT_WORDS = AIE4_LIST_LENGTH_SCALE,
};

// The first argument words become descriptor fields after the last task.
enum {
  AIE4_PANEL_CORE_LENGTH,
  AIE4_PANEL_COLUMN_LENGTH,
  AIE4_PANEL_COLUMN_STRIDE,
  AIE4_PANEL_RESULTS,
};

enum {
  // At most two senders and one receiver share a 16-descriptor shim pool.
  // Each owns a ring and a separate word on which to signal its completion.
  AIE4_LIST_DEPTH = 4,
  AIE4_LIST_SLOTS = AIE4_LIST_DEPTH + 1,
  AIE4_LIST_TASK_WORDS = 6,
  // The memory sender has a private pool and an eight-bit iterator in
  // each descriptor. Striping adjacent tasks lets all iterators advance.
  AIE4_LIST_ITERATIONS = 256,
  AIE4_LIST_MAX_SEGMENTS = 16 * AIE4_LIST_ITERATIONS - AIE4_LIST_DEPTH,
  AIE4_LIST_WIDE = 1u,
  AIE4_LIST_PITCHED = 2u,
  AIE4_LIST_PANEL = 4u,
  // One bounded traversal issues its descriptor chain at most once.
  AIE4_TASK_REPEAT = 6,
  AIE4_TASK_PROGRAMS = 7,
};

// A single SRAM count chooses between one finite shim task and a write
// back to the helper's scratch. The first two words become the result.
enum {
  AIE4_REPEAT_LENGTH,
  AIE4_REPEAT_SHIFT,
  AIE4_REPEAT_SCALE,
  AIE4_REPEAT_FIRST_SLOT,
  AIE4_REPEAT_SCRATCH,
  AIE4_REPEAT_QUEUE_DELTA,
  AIE4_REPEAT_ARGUMENTS,
};

// Each terminal consumes one credit without issuing a payload transfer.
// The final terminal can pass only after all real tasks have returned their
// credits. The last word in SRAM receives the engine's completion tokens.
static inline uint32_t loom_aie4_task_list_bytes(uint32_t segments,
                                                 uint32_t mode) {
  const uint32_t words = AIE4_LIST_TASK_WORDS + !!(mode & AIE4_LIST_PITCHED);
  return ((segments + AIE4_LIST_DEPTH) * words + 1) * 4;
}

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_TASK_LIST_H_
