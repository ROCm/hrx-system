// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/pass/symbol_references.h"

static iree_status_t loom_pass_symbol_references_record_site(
    void* user_data, const loom_op_t* op, loom_symbol_id_t symbol,
    loom_symbol_reference_execution_scope_id_t execution_scope) {
  loom_pass_symbol_references_t* owner = user_data;
  if (owner->site_count == owner->site_capacity) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        &owner->arena, owner->site_count, 1, sizeof(*owner->sites),
        &owner->site_capacity, (void**)&owner->sites));
  }
  owner->sites[owner->site_count++] = (loom_pass_source_function_site_t){
      .op = op, .symbol = symbol, .execution_scope = execution_scope};
  return iree_ok_status();
}

iree_status_t loom_pass_symbol_references_acquire(
    loom_pass_symbol_references_t* owner, const loom_module_t* module,
    const loom_symbol_reference_table_t** out_table) {
  if (!owner->table) {
    loom_symbol_reference_table_t* table = NULL;
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(&owner->arena, sizeof(*table), (void**)&table));
    IREE_RETURN_IF_ERROR(loom_symbol_reference_table_build_observed(
        module, &owner->arena,
        (loom_symbol_reference_observer_t){
            .source_function = loom_pass_symbol_references_record_site,
            .user_data = owner},
        table));
    owner->table = table;
  }
  *out_table = owner->table;
  return iree_ok_status();
}
