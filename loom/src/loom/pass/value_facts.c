// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/pass/value_facts.h"

#include <string.h>

#include "loom/analysis/conditioned_value_facts.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/target/facts.h"
#include "loom/ops/type_registry.h"

static bool loom_pass_value_fact_scope_equal(loom_pass_value_fact_scope_t lhs,
                                             loom_pass_value_fact_scope_t rhs) {
  if (lhs.kind != rhs.kind || lhs.target_facts != rhs.target_facts ||
      lhs.seed_facts.table != rhs.seed_facts.table ||
      lhs.seed_facts.value_ids != rhs.seed_facts.value_ids ||
      lhs.seed_facts.value_count != rhs.seed_facts.value_count) {
    return false;
  }
  switch (lhs.kind) {
    case LOOM_PASS_VALUE_FACT_SCOPE_NONE:
    case LOOM_PASS_VALUE_FACT_SCOPE_MODULE:
      return true;
    case LOOM_PASS_VALUE_FACT_SCOPE_FUNCTION:
    case LOOM_PASS_VALUE_FACT_SCOPE_CONDITIONED_FUNCTION:
      return lhs.function.op == rhs.function.op &&
             lhs.function.vtable == rhs.function.vtable;
    case LOOM_PASS_VALUE_FACT_SCOPE_REGION:
      return lhs.function.op == rhs.function.op &&
             lhs.function.vtable == rhs.function.vtable &&
             lhs.region == rhs.region && lhs.parent_op == rhs.parent_op;
    default:
      return false;
  }
}

static iree_status_t loom_pass_value_fact_scope_validate(
    loom_pass_value_fact_scope_t scope) {
  switch (scope.kind) {
    case LOOM_PASS_VALUE_FACT_SCOPE_FUNCTION:
    case LOOM_PASS_VALUE_FACT_SCOPE_CONDITIONED_FUNCTION:
      if (!loom_func_like_isa(scope.function)) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "function fact scope requires a function");
      }
      return iree_ok_status();
    case LOOM_PASS_VALUE_FACT_SCOPE_MODULE:
      return iree_ok_status();
    case LOOM_PASS_VALUE_FACT_SCOPE_REGION:
      if (!scope.region) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "region fact scope requires a region");
      }
      return iree_ok_status();
    default:
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "unsupported value fact scope");
  }
}

static void loom_pass_value_fact_owner_record_scope_clear(
    loom_pass_value_fact_owner_t* owner) {
  if (!owner->lifecycle_counts) {
    return;
  }
  if (owner->active_scope.kind == LOOM_PASS_VALUE_FACT_SCOPE_NONE &&
      owner->table.touched_count == 0) {
    return;
  }
  ++owner->lifecycle_counts->scope_clear_count;
  owner->lifecycle_counts->cleared_value_count += owner->table.touched_count;
}

static void loom_pass_value_fact_owner_clear_scope(
    loom_pass_value_fact_owner_t* owner) {
  if (!iree_any_bit_set(owner->flags,
                        LOOM_PASS_VALUE_FACT_OWNER_FLAG_TABLE_INITIALIZED)) {
    owner->active_scope = loom_pass_value_fact_scope_none();
    return;
  }
  loom_pass_value_fact_owner_record_scope_clear(owner);
  loom_value_fact_table_clear_scope(&owner->table);
  iree_arena_reset(&owner->transient_arena);
  loom_symbol_fact_table_initialize(&owner->target_symbols,
                                    &owner->transient_arena);
  owner->active_scope = loom_pass_value_fact_scope_none();
}

static iree_status_t loom_pass_value_fact_resolve_region_target(
    void* user_data, const loom_module_t* module, loom_symbol_ref_t target,
    const loom_target_facts_t** out_facts) {
  loom_pass_value_fact_owner_t* owner = user_data;
  const loom_symbol_facts_base_t* base_facts = NULL;
  IREE_RETURN_IF_ERROR(loom_symbol_fact_table_lookup_ref(
      &owner->target_symbols, module, target, &base_facts));
  const loom_target_symbol_facts_t* facts =
      loom_target_symbol_facts_cast(base_facts);
  *out_facts = facts ? facts->projection : NULL;
  return iree_ok_status();
}

static iree_status_t loom_pass_value_fact_owner_initialize_table_storage(
    loom_pass_value_fact_owner_t* owner, iree_host_size_t initial_capacity) {
  owner->flags &= ~LOOM_PASS_VALUE_FACT_OWNER_FLAG_TABLE_INITIALIZED;
  IREE_RETURN_IF_ERROR(loom_value_fact_table_initialize_with_arenas(
      &owner->table, &owner->storage_arena, &owner->transient_arena,
      initial_capacity));
  owner->table.regions.storage_flags =
      LOOM_VALUE_FACT_REGION_STORAGE_FLAG_RECLAIM_CFG;
  loom_type_registry_configure_fact_context(&owner->table.context);
  owner->table.context.resolve_region_target.fn =
      loom_pass_value_fact_resolve_region_target;
  owner->table.context.resolve_region_target.user_data = owner;
  owner->flags |= LOOM_PASS_VALUE_FACT_OWNER_FLAG_TABLE_INITIALIZED;
  return iree_ok_status();
}

static iree_status_t loom_pass_value_fact_owner_ensure_table(
    loom_pass_value_fact_owner_t* owner, const loom_module_t* module,
    loom_value_fact_range_t reserved_values) {
  if (iree_any_bit_set(owner->flags,
                       LOOM_PASS_VALUE_FACT_OWNER_FLAG_TABLE_INITIALIZED) &&
      owner->module == module) {
    // Defining facts grows storage as needed. Module growth alone does not
    // invalidate the active scope or require storage for unanalyzed values.
    return iree_ok_status();
  }

  loom_pass_value_fact_owner_record_scope_clear(owner);
  if (iree_any_bit_set(owner->flags,
                       LOOM_PASS_VALUE_FACT_OWNER_FLAG_TABLE_INITIALIZED)) {
    loom_value_fact_table_clear_scope(&owner->table);
  }
  iree_arena_reset(&owner->storage_arena);
  iree_arena_reset(&owner->transient_arena);
  owner->module = module;
  owner->active_scope = loom_pass_value_fact_scope_none();
  // A producer-owned range supersedes the conservative module-wide initial
  // reservation. Other consumers retain the single-allocation behavior used
  // before range hints existed.
  const iree_host_size_t initial_capacity =
      reserved_values.capacity == 0 ? loom_value_table_capacity(&module->values)
                                    : 0;
  IREE_RETURN_IF_ERROR(loom_pass_value_fact_owner_initialize_table_storage(
      owner, initial_capacity));
  loom_symbol_fact_table_initialize(&owner->target_symbols,
                                    &owner->transient_arena);
  return iree_ok_status();
}

static iree_status_t loom_pass_value_fact_owner_reserve_scope(
    loom_pass_value_fact_owner_t* owner,
    loom_value_fact_range_t reserved_values, bool preserve_existing) {
  if (reserved_values.capacity == 0 || preserve_existing) {
    return loom_value_fact_table_reserve_range(&owner->table, reserved_values);
  }
  if (reserved_values.capacity > (iree_host_size_t)LOOM_VALUE_ID_INVALID -
                                     reserved_values.first_value_id) {
    return loom_value_fact_table_reserve_range(&owner->table, reserved_values);
  }
  const uint32_t first_page =
      reserved_values.first_value_id >> LOOM_VALUE_FACT_SEGMENT_SHIFT;
  const loom_value_id_t last_value_id =
      reserved_values.first_value_id +
      (loom_value_id_t)(reserved_values.capacity - 1);
  const uint32_t last_page = last_value_id >> LOOM_VALUE_FACT_SEGMENT_SHIFT;
  if (owner->table.page_count && first_page > owner->table.first_page &&
      last_page >= owner->table.first_page + owner->table.page_count) {
    // The previous scope is dead and its direct-address interval cannot serve
    // this later producer-owned range. Return its blocks instead of retaining
    // both intervals or widening through unrelated earlier module values.
    iree_arena_reset(&owner->storage_arena);
    IREE_RETURN_IF_ERROR(
        loom_pass_value_fact_owner_initialize_table_storage(owner, 0));
  }
  return loom_value_fact_table_reserve_range(&owner->table, reserved_values);
}

static iree_status_t loom_pass_value_fact_owner_compute_module(
    loom_pass_value_fact_owner_t* owner, const loom_module_t* module) {
  for (iree_host_size_t i = 0; i < module->symbols.count; ++i) {
    loom_symbol_t* symbol = &module->symbols.entries[i];
    if (!loom_symbol_implements(symbol, LOOM_SYMBOL_INTERFACE_FUNC_LIKE)) {
      continue;
    }
    loom_func_like_t function =
        loom_func_like_cast(module, symbol->defining_op);
    if (!loom_func_like_isa(function) || !loom_func_like_body(function)) {
      continue;
    }
    IREE_RETURN_IF_ERROR(
        loom_value_fact_table_compute(&owner->table, module, function));
  }
  return iree_ok_status();
}

void loom_pass_value_fact_owner_initialize(
    iree_arena_block_pool_t* block_pool,
    loom_pass_value_fact_owner_t* out_owner) {
  memset(out_owner, 0, sizeof(*out_owner));
  out_owner->block_pool = block_pool;
  out_owner->active_scope = loom_pass_value_fact_scope_none();
  iree_arena_initialize(block_pool, &out_owner->storage_arena);
  iree_arena_initialize(block_pool, &out_owner->transient_arena);
}

void loom_pass_value_fact_owner_deinitialize(
    loom_pass_value_fact_owner_t* owner) {
  loom_pass_value_fact_owner_invalidate(owner);
  iree_arena_deinitialize(&owner->transient_arena);
  iree_arena_deinitialize(&owner->storage_arena);
  memset(owner, 0, sizeof(*owner));
}

void loom_pass_value_fact_owner_invalidate(
    loom_pass_value_fact_owner_t* owner) {
  if (!iree_any_bit_set(owner->flags,
                        LOOM_PASS_VALUE_FACT_OWNER_FLAG_TABLE_INITIALIZED)) {
    owner->active_scope = loom_pass_value_fact_scope_none();
    return;
  }
  if (owner->lifecycle_counts) {
    ++owner->lifecycle_counts->invalidation_count;
  }
  loom_pass_value_fact_owner_clear_scope(owner);
}

iree_status_t loom_pass_value_fact_owner_prepare_range(
    loom_pass_value_fact_owner_t* owner, const loom_module_t* module,
    loom_pass_value_fact_scope_t scope, loom_value_fact_range_t reserved_values,
    loom_value_fact_table_t** out_table) {
  *out_table = NULL;
  IREE_ASSERT(scope.kind != LOOM_PASS_VALUE_FACT_SCOPE_CONDITIONED_FUNCTION);

  if (owner->lifecycle_counts) {
    ++owner->lifecycle_counts->preparation_count;
  }
  IREE_RETURN_IF_ERROR(loom_pass_value_fact_scope_validate(scope));
  IREE_RETURN_IF_ERROR(
      loom_pass_value_fact_owner_ensure_table(owner, module, reserved_values));
  loom_pass_value_fact_owner_clear_scope(owner);
  IREE_RETURN_IF_ERROR(loom_pass_value_fact_owner_reserve_scope(
      owner, reserved_values, /*preserve_existing=*/false));
  owner->table.context.target_facts = scope.target_facts;
  if (scope.seed_facts.table) {
    const iree_status_t status = loom_value_fact_table_seed_values(
        &owner->table, scope.seed_facts, module);
    if (!iree_status_is_ok(status)) {
      loom_pass_value_fact_owner_clear_scope(owner);
      return status;
    }
  }
  *out_table = &owner->table;
  return iree_ok_status();
}

iree_status_t loom_pass_value_fact_owner_prepare(
    loom_pass_value_fact_owner_t* owner, const loom_module_t* module,
    loom_pass_value_fact_scope_t scope, loom_value_fact_table_t** out_table) {
  return loom_pass_value_fact_owner_prepare_range(
      owner, module, scope, (loom_value_fact_range_t){0}, out_table);
}

const loom_value_fact_table_t* loom_pass_value_fact_owner_lookup(
    const loom_pass_value_fact_owner_t* owner, const loom_module_t* module,
    loom_pass_value_fact_scope_t scope) {
  if (!owner || owner->module != module ||
      owner->active_scope.kind == LOOM_PASS_VALUE_FACT_SCOPE_NONE) {
    return NULL;
  }
  loom_pass_value_fact_scope_t cached_scope = owner->active_scope;
  if (scope.kind == LOOM_PASS_VALUE_FACT_SCOPE_FUNCTION &&
      cached_scope.kind == LOOM_PASS_VALUE_FACT_SCOPE_CONDITIONED_FUNCTION &&
      !owner->table.has_conditioned_results) {
    cached_scope.kind = LOOM_PASS_VALUE_FACT_SCOPE_FUNCTION;
  }
  return loom_pass_value_fact_scope_equal(cached_scope, scope) ? &owner->table
                                                               : NULL;
}

iree_status_t loom_pass_value_fact_owner_acquire_range(
    loom_pass_value_fact_owner_t* owner, loom_module_t* module,
    loom_pass_value_fact_scope_t scope, loom_value_fact_range_t reserved_values,
    loom_value_fact_table_t** out_table) {
  *out_table = NULL;

  if (owner->lifecycle_counts) {
    ++owner->lifecycle_counts->acquisition_count;
  }
  IREE_RETURN_IF_ERROR(loom_pass_value_fact_scope_validate(scope));
  IREE_RETURN_IF_ERROR(
      loom_pass_value_fact_owner_ensure_table(owner, module, reserved_values));
  // Reusing an ordinary baseline after a conditioned solve also records the
  // downgrade. A later conditioned request must refine the current IR again.
  if (loom_pass_value_fact_owner_lookup(owner, module, scope)) {
    if (owner->lifecycle_counts) {
      ++owner->lifecycle_counts->cache_hit_count;
    }
    owner->active_scope = scope;
    *out_table = &owner->table;
    return iree_ok_status();
  }

  // An unchanged ordinary function scope is the conditioned solve's baseline.
  // Reuse it without repeating numeric inference or rebuilding its CFG tables.
  loom_pass_value_fact_scope_t baseline_scope = scope;
  baseline_scope.kind = LOOM_PASS_VALUE_FACT_SCOPE_FUNCTION;
  const bool refine_existing =
      scope.kind == LOOM_PASS_VALUE_FACT_SCOPE_CONDITIONED_FUNCTION &&
      loom_pass_value_fact_scope_equal(owner->active_scope, baseline_scope);
  if (!refine_existing) {
    loom_pass_value_fact_owner_clear_scope(owner);
  }
  IREE_RETURN_IF_ERROR(loom_pass_value_fact_owner_reserve_scope(
      owner, reserved_values, refine_existing));
  owner->table.context.target_facts = scope.target_facts;
  *out_table = &owner->table;
  if (owner->lifecycle_counts) {
    ++owner->lifecycle_counts->recomputation_count;
  }
  iree_status_t status = iree_ok_status();
  if (!refine_existing && scope.seed_facts.table) {
    status = loom_value_fact_table_seed_values(&owner->table, scope.seed_facts,
                                               module);
  }
  if (iree_status_is_ok(status)) {
    switch (scope.kind) {
      case LOOM_PASS_VALUE_FACT_SCOPE_FUNCTION:
      case LOOM_PASS_VALUE_FACT_SCOPE_CONDITIONED_FUNCTION:
        if (!refine_existing) {
          status = loom_value_fact_table_compute(&owner->table, module,
                                                 scope.function);
        }
        if (iree_status_is_ok(status) &&
            scope.kind == LOOM_PASS_VALUE_FACT_SCOPE_CONDITIONED_FUNCTION) {
          status = loom_conditioned_value_facts_compute(&owner->table, module,
                                                        scope.function);
        }
        break;
      case LOOM_PASS_VALUE_FACT_SCOPE_REGION:
        status = loom_value_fact_table_compute_region(
            &owner->table, module, scope.function, scope.region,
            scope.parent_op);
        break;
      case LOOM_PASS_VALUE_FACT_SCOPE_MODULE:
        status = loom_pass_value_fact_owner_compute_module(owner, module);
        break;
      default:
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "unsupported value fact scope");
        break;
    }
  }
  if (iree_status_is_ok(status)) {
    owner->active_scope = scope;
    if (owner->lifecycle_counts) {
      owner->lifecycle_counts->computed_value_count +=
          owner->table.touched_count;
    }
    return iree_ok_status();
  }
  loom_pass_value_fact_owner_clear_scope(owner);
  return status;
}

iree_status_t loom_pass_value_fact_owner_acquire(
    loom_pass_value_fact_owner_t* owner, loom_module_t* module,
    loom_pass_value_fact_scope_t scope, loom_value_fact_table_t** out_table) {
  return loom_pass_value_fact_owner_acquire_range(
      owner, module, scope, (loom_value_fact_range_t){0}, out_table);
}

iree_status_t loom_pass_value_facts_prepare(
    loom_pass_t* pass, loom_module_t* module,
    loom_pass_value_fact_scope_t scope, loom_value_fact_table_t** out_table) {
  return loom_pass_value_fact_owner_prepare(pass->value_facts, module, scope,
                                            out_table);
}

iree_status_t loom_pass_value_facts_acquire(
    loom_pass_t* pass, loom_module_t* module,
    loom_pass_value_fact_scope_t scope, loom_value_fact_table_t** out_table) {
  return loom_pass_value_fact_owner_acquire(pass->value_facts, module, scope,
                                            out_table);
}

iree_status_t loom_pass_value_facts_acquire_range(
    loom_pass_t* pass, loom_module_t* module,
    loom_pass_value_fact_scope_t scope, loom_value_fact_range_t reserved_values,
    loom_value_fact_table_t** out_table) {
  return loom_pass_value_fact_owner_acquire_range(
      pass->value_facts, module, scope, reserved_values, out_table);
}
