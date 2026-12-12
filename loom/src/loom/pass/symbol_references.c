// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/pass/symbol_references.h"

iree_status_t loom_pass_symbol_references_acquire(
    loom_pass_symbol_references_t* owner, const loom_module_t* module,
    const loom_symbol_reference_table_t** out_table) {
  if (!owner->table) {
    loom_symbol_reference_table_t* table = NULL;
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(&owner->arena, sizeof(*table), (void**)&table));
    IREE_RETURN_IF_ERROR(
        loom_symbol_reference_table_build(module, &owner->arena, table));
    owner->table = table;
  }
  *out_table = owner->table;
  return iree_ok_status();
}
