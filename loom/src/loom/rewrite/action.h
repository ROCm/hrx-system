// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Rewrites proved against one coherent fact snapshot.

#ifndef LOOM_REWRITE_ACTION_H_
#define LOOM_REWRITE_ACTION_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/ir/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_rewrite_action_t loom_rewrite_action_t;

// A regionless action may replace only its own root, preserving result counts
// and types. Its callback reads live operands and cannot query facts. Providers
// may embed this header before their payload.
//
// A region owner accepts only a proved choice of an argument-free, single-block
// arm whose terminator forwards the complete result tuple. The collector visits
// only that arm. No provider callback may erase another planned root.
struct loom_rewrite_action_t {
  // Temporary link managed by the collector.
  loom_rewrite_action_t* next;
  // Live root to rewrite. Its region count determines the payload.
  loom_op_t* root;
  union {
    // Provider callback for a regionless root.
    iree_status_t (*apply)(const loom_rewrite_action_t* action,
                           loom_rewriter_t* rewriter);
    // Proved selection for a branch. An absent arm executes nothing.
    uint8_t selected_region;
  };
};

// Matches against coherent read-only IR and facts. A match allocates its action
// and payload in |arena| and initializes its choice or callback. A miss returns
// NULL without allocating. No IR mutation occurs until all roots are prepared.
typedef struct loom_rewrite_prepare_callback_t {
  // Caller-owned policy borrowed during preparation only.
  void* user_data;
  // Optional action for this root, with every semantic decision already made.
  iree_status_t (*fn)(void* user_data, const loom_rewriter_t* rewriter,
                      const loom_op_t* op, iree_arena_allocator_t* arena,
                      loom_rewrite_action_t** out_action);
} loom_rewrite_prepare_callback_t;

#ifdef __cplusplus
}
#endif

#endif  // LOOM_REWRITE_ACTION_H_
