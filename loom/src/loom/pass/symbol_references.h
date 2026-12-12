// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_PASS_SYMBOL_REFERENCES_H_
#define LOOM_PASS_SYMBOL_REFERENCES_H_

#include "loom/analysis/symbol_references.h"

#ifdef __cplusplus
extern "C" {
#endif

// One immutable structural snapshot for a pass-program execution on a module.
// An unchanged invocation can reuse the borrowed operations, symbol ordinals,
// and execution scopes. A changing invocation retires all three together.
typedef struct loom_pass_symbol_references_t {
  // Owns only the current snapshot. Empty until the first request.
  iree_arena_allocator_t arena;
  // Borrowed from the arena until the next change or end of the program.
  const loom_symbol_reference_table_t* table;
} loom_pass_symbol_references_t;

// Acquires the current structural snapshot, building it on first use.
iree_status_t loom_pass_symbol_references_acquire(
    loom_pass_symbol_references_t* owner, const loom_module_t* module,
    const loom_symbol_reference_table_t** out_table);

// Drops an acquired snapshot after a changing pass or at program completion.
static inline void loom_pass_symbol_references_invalidate(
    loom_pass_symbol_references_t* owner) {
  if (owner->table) {
    owner->table = NULL;
    iree_arena_reset(&owner->arena);
  }
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_PASS_SYMBOL_REFERENCES_H_
