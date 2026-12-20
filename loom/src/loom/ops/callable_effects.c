// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/callable_effects.h"

#include <string.h>

#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/template/ops.h"
#include "loom/util/walk.h"

bool loom_callable_effects_may_access_memory(loom_func_like_t function) {
  if (!loom_func_like_isa(function)) {
    return true;
  }
  const loom_callable_effect_contract_t explicit_contract =
      loom_func_like_effect_contract(function);
  loom_region_t* body = loom_func_like_body(function);
  if (body && loom_region_has_memory_accesses(body)) {
    return true;
  }
  return explicit_contract != LOOM_CALLABLE_EFFECT_CONTRACT_PURE &&
         (explicit_contract != LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED ||
          !body);
}

bool loom_callable_effects_may_create_resources(loom_func_like_t function) {
  const loom_region_t* body = loom_func_like_body(function);
  if (body) {
    return loom_region_may_create_resources(body);
  }
  const loom_callable_effect_contract_t contract =
      loom_func_like_effect_contract(function);
  return contract != LOOM_CALLABLE_EFFECT_CONTRACT_PURE &&
         contract != LOOM_CALLABLE_EFFECT_CONTRACT_READONLY;
}

loom_memory_space_mask_t loom_callable_effects_read_memory_spaces(
    loom_func_like_t function) {
  if (loom_func_like_isa(function)) {
    const loom_region_t* body = loom_func_like_body(function);
    if (body) {
      return loom_region_read_memory_spaces(body);
    }
    if (loom_func_like_effect_contract(function) ==
        LOOM_CALLABLE_EFFECT_CONTRACT_PURE) {
      return 0;
    }
  }
  return (loom_memory_space_mask_t)(1u << LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN);
}

loom_memory_space_mask_t loom_callable_effects_written_memory_spaces(
    loom_func_like_t function) {
  if (!loom_func_like_isa(function)) {
    return (loom_memory_space_mask_t)(1u
                                      << LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN);
  }
  const loom_region_t* body = loom_func_like_body(function);
  if (body) {
    return loom_region_written_memory_spaces(body);
  }
  switch (loom_func_like_effect_contract(function)) {
    case LOOM_CALLABLE_EFFECT_CONTRACT_PURE:
    case LOOM_CALLABLE_EFFECT_CONTRACT_READONLY:
      return 0;
    default:
      return (
          loom_memory_space_mask_t)(1u << LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN);
  }
}

bool loom_callable_effects_is_pure(loom_func_like_t function) {
  if (!loom_func_like_isa(function)) {
    return false;
  }
  const loom_callable_effect_contract_t explicit_contract =
      loom_func_like_effect_contract(function);
  if (explicit_contract != LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED) {
    return explicit_contract == LOOM_CALLABLE_EFFECT_CONTRACT_PURE;
  }
  loom_region_t* body = loom_func_like_body(function);
  if (body) {
    return !loom_region_has_read_effects(body) &&
           !loom_region_has_write_effects(body) &&
           !loom_region_has_convergent_effects(body) &&
           !loom_region_has_observable_effects(body) &&
           !loom_region_may_create_resources(body);
  }
  return loom_func_like_effect_contract(function) ==
         LOOM_CALLABLE_EFFECT_CONTRACT_PURE;
}

bool loom_callable_effects_has_readonly_contract(loom_func_like_t function) {
  return loom_func_like_isa(function) &&
         loom_func_like_effect_contract(function) ==
             LOOM_CALLABLE_EFFECT_CONTRACT_READONLY;
}

// Effective traits can be requested while parsing a forward reference.
static loom_func_like_t loom_callable_effects_resolve(
    const loom_module_t* module, loom_symbol_ref_t callee) {
  if (!loom_symbol_ref_is_valid(callee) || callee.module_id != 0 ||
      callee.symbol_id >= module->symbols.count) {
    return (loom_func_like_t){0};
  }
  return loom_func_like_cast(
      module, module->symbols.entries[callee.symbol_id].defining_op);
}

loom_callable_effect_contract_t loom_callable_effects_callee_contract(
    const loom_module_t* module, loom_symbol_ref_t callee) {
  const loom_func_like_t function =
      loom_callable_effects_resolve(module, callee);
  const loom_callable_effect_contract_t explicit_contract =
      loom_func_like_effect_contract(function);
  if (explicit_contract != LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED) {
    return explicit_contract;
  }
  if (loom_callable_effects_is_pure(function)) {
    return LOOM_CALLABLE_EFFECT_CONTRACT_PURE;
  }
  if (loom_callable_effects_has_readonly_contract(function)) {
    return LOOM_CALLABLE_EFFECT_CONTRACT_READONLY;
  }
  return LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED;
}

bool loom_callable_effects_may_raise(const loom_module_t* module,
                                     const loom_op_t* op) {
  const loom_call_like_t call = loom_call_like_const_cast(module, op);
  if (!loom_call_like_isa(call)) {
    // Before selection only a family-wide promise can rule out a raise.
    return !loom_template_apply_isa(op) ||
           !loom_func_like_nothrow_promise(
               module, loom_callable_effects_resolve(
                           module, loom_template_apply_family(op)));
  }
  if (loom_call_like_kind(call) == LOOM_CALL_LIKE_KIND_LOW_INTERNAL ||
      loom_call_like_kind(call) == LOOM_CALL_LIKE_KIND_LOW_INVOKE) {
    // Ordinary Low calls have no exceptional successor.
    return false;
  }
  const loom_func_like_t function =
      loom_callable_effects_resolve(module, loom_call_like_callee(call));
  if (loom_func_like_nothrow_promise(module, function)) {
    return false;
  }
  // Unknown calls contribute writes. Throws, scopes, and qualified calls
  // without a proof contribute observable effects. Only use a completed
  // body after its summaries have been counted. Text assembly records the
  // summaries in bulk, and a recursive builder can still have an open body.
  const loom_region_t* body = loom_func_like_body(function);
  if (!body || body->block_count != 1) {
    return true;
  }
  const loom_op_t* exit = loom_region_const_entry_block(body)->last_op;
  return !exit ||
         !iree_any_bit_set(exit->flags, LOOM_OP_FLAG_SUMMARIES_COUNTED) ||
         exit->kind != function.vtable->return_terminator ||
         loom_region_has_write_effects(body) ||
         loom_region_has_observable_effects(body);
}

typedef struct loom_callable_binding_t {
  // Next pending site or site waiting for the same callee.
  struct loom_callable_binding_t* next;
  // Enclosing symbol, whose defining op may still be under construction.
  loom_symbol_id_t owner;
  // Application with a provisional control effect.
  loom_op_t* op;
} loom_callable_binding_t;

iree_status_t loom_callable_bindings_record(loom_callable_bindings_t* bindings,
                                            loom_symbol_id_t owner,
                                            loom_op_t* op) {
  loom_callable_binding_t* site = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(bindings->arena, sizeof(*site), (void**)&site));
  *site = (loom_callable_binding_t){
      .next = bindings->pending, .owner = owner, .op = op};
  bindings->pending = site;
  return iree_ok_status();
}

iree_status_t loom_callable_bindings_finish(loom_callable_bindings_t* bindings,
                                            loom_module_t* module) {
  // Only allocate the inverse index when one provisional call depends on
  // an observable body. Dropping the last effect in that body wakes all of
  // its waiting sites. Each site can wait at most once.
  loom_callable_binding_t** waiting = NULL;
  while (bindings->pending) {
    loom_callable_binding_t* site = bindings->pending;
    bindings->pending = site->next;
    const loom_call_like_t call = loom_call_like_cast(module, site->op);
    const loom_symbol_ref_t callee = loom_call_like_callee(call);
    const loom_func_like_t function =
        loom_callable_effects_resolve(module, callee);
    if (loom_region_has_observable_effects(loom_func_like_body(function)) &&
        !loom_func_like_nothrow_promise(module, function)) {
      if (!waiting) {
        IREE_RETURN_IF_ERROR(
            iree_arena_allocate_array(bindings->arena, module->symbols.count,
                                      sizeof(*waiting), (void**)&waiting));
        memset(waiting, 0, module->symbols.count * sizeof(*waiting));
      }
      site->next = waiting[callee.symbol_id];
      waiting[callee.symbol_id] = site;
      continue;
    }
    const loom_trait_flags_t previous = site->op->traits;
    loom_op_refresh_effective_traits(module, site->op);
    if (site->op->traits == previous) {
      continue;
    }
    loom_module_update_op_direct_summaries(module, site->op, previous,
                                           site->op->traits);
    const loom_symbol_id_t id = site->owner;
    if (!waiting || id == LOOM_SYMBOL_ID_INVALID || !waiting[id]) {
      continue;
    }
    const loom_func_like_t owner =
        loom_func_like_cast(module, module->symbols.entries[id].defining_op);
    if (loom_region_has_observable_effects(loom_func_like_body(owner))) {
      continue;
    }
    while (waiting[id]) {
      loom_callable_binding_t* ready = waiting[id];
      waiting[id] = ready->next;
      ready->next = bindings->pending;
      bindings->pending = ready;
    }
  }
  return iree_ok_status();
}

bool loom_callable_effects_contract_satisfies(
    loom_callable_effect_contract_t provided,
    loom_callable_effect_contract_t required) {
  if (required == LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED) {
    return true;
  }
  switch (required) {
    case LOOM_CALLABLE_EFFECT_CONTRACT_PURE:
      return provided == LOOM_CALLABLE_EFFECT_CONTRACT_PURE;
    case LOOM_CALLABLE_EFFECT_CONTRACT_READONLY:
      return provided == LOOM_CALLABLE_EFFECT_CONTRACT_PURE ||
             provided == LOOM_CALLABLE_EFFECT_CONTRACT_READONLY;
    default:
      return false;
  }
}

loom_callable_effect_contract_t loom_callable_effects_classify_traits(
    loom_trait_flags_t traits) {
  const loom_trait_flags_t forbidden_traits =
      LOOM_TRAIT_WRITES_MEMORY | LOOM_TRAIT_NON_DETERMINISTIC |
      LOOM_TRAIT_UNKNOWN_EFFECTS | LOOM_TRAIT_CONVERGENT |
      LOOM_TRAIT_MEMORY_FENCE | LOOM_TRAIT_OBSERVABLE_EFFECT;
  if (iree_any_bit_set(traits, forbidden_traits) ||
      loom_traits_may_create_resources(traits)) {
    return LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED;
  }
  return iree_any_bit_set(traits, LOOM_TRAIT_READS_MEMORY)
             ? LOOM_CALLABLE_EFFECT_CONTRACT_READONLY
             : LOOM_CALLABLE_EFFECT_CONTRACT_PURE;
}

static loom_callable_effect_contract_t loom_callable_effects_classify_region(
    const loom_module_t* module, const loom_region_t* region) {
  if (!region) {
    return LOOM_CALLABLE_EFFECT_CONTRACT_PURE;
  }
  loom_callable_effect_contract_t contract = LOOM_CALLABLE_EFFECT_CONTRACT_PURE;
  const loom_block_t* block = NULL;
  loom_region_for_each_block(region, block) {
    const loom_op_t* op = NULL;
    loom_block_for_each_op(block, op) {
      loom_callable_effect_contract_t op_contract =
          loom_callable_effects_classify_traits(
              loom_op_effective_traits(module, op));
      const loom_op_semantics_t semantics = loom_op_semantics(module, op);
      const loom_callable_effect_contract_t application_contract =
          loom_callable_effects_application_contract(op, semantics);
      if (semantics.lifetime_effects_only || loom_scf_try_isa(op) ||
          loom_scf_throw_isa(op)) {
        // Control transfer and ownership are independent of payload effects.
        // Clause payloads are classified recursively below.
        op_contract = LOOM_CALLABLE_EFFECT_CONTRACT_PURE;
      } else if (application_contract !=
                 LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED) {
        // The declared contract describes payload effects. Handle creation
        // and consumed arguments separately constrain ownership rewrites.
        op_contract = application_contract;
      }
      if (op_contract == LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED) {
        return LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED;
      }
      if (op_contract == LOOM_CALLABLE_EFFECT_CONTRACT_READONLY) {
        contract = LOOM_CALLABLE_EFFECT_CONTRACT_READONLY;
      }
      loom_region_t* const* regions = loom_op_regions(op);
      for (uint8_t i = 0; i < op->region_count; ++i) {
        const loom_callable_effect_contract_t nested_contract =
            loom_callable_effects_classify_region(module, regions[i]);
        if (nested_contract == LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED) {
          return LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED;
        }
        if (nested_contract == LOOM_CALLABLE_EFFECT_CONTRACT_READONLY) {
          contract = LOOM_CALLABLE_EFFECT_CONTRACT_READONLY;
        }
      }
    }
  }
  return contract;
}

loom_callable_effect_contract_t loom_callable_effects_classify_body(
    const loom_module_t* module, const loom_region_t* body) {
  return loom_callable_effects_classify_region(module, body);
}

loom_callable_effect_contract_t loom_callable_effects_classify_function(
    const loom_module_t* module, loom_func_like_t function) {
  if (!loom_func_like_isa(function)) {
    return LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED;
  }
  const loom_callable_effect_contract_t explicit_contract =
      loom_func_like_effect_contract(function);
  loom_region_t* body = loom_func_like_body(function);
  if (!body) {
    return explicit_contract;
  }
  const loom_callable_effect_contract_t body_contract =
      loom_callable_effects_classify_body(module, body);
  if (explicit_contract == LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED) {
    return body_contract;
  }
  return loom_callable_effects_contract_satisfies(body_contract,
                                                  explicit_contract)
             ? explicit_contract
             : LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED;
}

bool loom_callable_effects_body_is_readonly(const loom_module_t* module,
                                            const loom_region_t* body) {
  return loom_callable_effects_contract_satisfies(
      loom_callable_effects_classify_body(module, body),
      LOOM_CALLABLE_EFFECT_CONTRACT_READONLY);
}

static bool loom_callable_effects_consumes_owner(const loom_module_t* module,
                                                 const loom_op_t* op) {
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const loom_value_id_t value = loom_op_const_operands(op)[i];
    // Effective traits are also constructed for unresolved parser operands.
    if (value == LOOM_VALUE_ID_INVALID) {
      continue;
    }
    loom_type_t type = loom_module_value_type(module, value);
    const loom_type_t* element = loom_type_register_value_type(type);
    type = element ? *element : type;
    if (loom_type_is_reference(type) &&
        loom_type_reference_ownership(type) == LOOM_REFERENCE_OWNERSHIP_OWNED) {
      return true;
    }
  }
  return false;
}

// Collect only dependencies that can account for a provisional raise.
// A body with no observable operations needs no further proof. In particular,
// a declaration waiting for the linker has no body, while an import has its
// final ABI and must make the promise itself.
typedef struct loom_preparation_proof_t {
  // Symbols and maintained region summaries of the module being checked.
  const loom_module_t* module;
  // Caller scratch shared across preparation roots.
  iree_arena_allocator_t* arena;
  // Each ambiguous body is queued once, including recursive components.
  loom_preparation_cache_t* cache;
} loom_preparation_proof_t;

static iree_status_t loom_preparation_collect(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  (void)context;
  loom_preparation_proof_t* proof = user_data;
  *out_result = LOOM_WALK_CONTINUE;
  if (!loom_traits_have_observable_effects(op->traits)) {
    if (!loom_op_regions_have_observable_effects(op)) {
      *out_result = LOOM_WALK_SKIP;
    }
    return iree_ok_status();
  }
  // Consuming an owned reference is observable even when its callee cannot
  // throw. An unselected template is checked against its eventual provider.
  if (!loom_callable_effects_need_binding(op) ||
      loom_callable_effects_consumes_owner(proof->module, op)) {
    *out_result = LOOM_WALK_ABORT;
    return iree_ok_status();
  }
  if (loom_template_apply_isa(op)) {
    return iree_ok_status();
  }
  const loom_call_like_t call = loom_call_like_cast(proof->module, op);
  if (!loom_call_like_is_direct_semantic(call) && !loom_template_call_isa(op)) {
    *out_result = LOOM_WALK_ABORT;
    return iree_ok_status();
  }
  const loom_symbol_ref_t callee = loom_call_like_callee(call);
  const loom_func_like_t function =
      loom_callable_effects_resolve(proof->module, callee);
  if (!loom_func_like_isa(function) ||
      loom_func_like_import_module(function) != LOOM_STRING_ID_INVALID ||
      loom_func_like_import_symbol(function) != LOOM_STRING_ID_INVALID) {
    *out_result = LOOM_WALK_ABORT;
    return iree_ok_status();
  }
  loom_region_t* body = loom_func_like_body(function);
  if (!body) {
    return iree_ok_status();
  }
  if (body->block_count != 1 || loom_region_has_write_effects(body)) {
    *out_result = LOOM_WALK_ABORT;
    return iree_ok_status();
  }
  if (!loom_region_has_observable_effects(body)) {
    return iree_ok_status();
  }
  loom_preparation_cache_t* cache = proof->cache;
  if (!cache->visited) {
    const iree_host_size_t count = proof->module->symbols.count;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        proof->arena, count, sizeof(*cache->visited), (void**)&cache->visited));
    memset(cache->visited, 0, count * sizeof(*cache->visited));
  }
  if (!cache->visited[callee.symbol_id]) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        proof->arena, cache->count, cache->count + 1, sizeof(*cache->pending),
        &cache->capacity, (void**)&cache->pending));
    cache->pending[cache->count++] = body;
    cache->visited[callee.symbol_id] = true;
  }
  return iree_ok_status();
}

iree_status_t loom_callable_effects_check_preparation_call(
    const loom_module_t* module, const loom_op_t* op,
    iree_arena_allocator_t* arena, loom_preparation_cache_t* cache,
    bool* out_allowed) {
  loom_preparation_proof_t proof = {
      .module = module, .arena = arena, .cache = cache};
  loom_walk_result_t result = LOOM_WALK_CONTINUE;
  IREE_RETURN_IF_ERROR(
      loom_preparation_collect(&proof, (loom_op_t*)op, NULL, &result));
  while (cache->count > 0 && result != LOOM_WALK_ABORT) {
    loom_region_t* body = cache->pending[--cache->count];
    IREE_RETURN_IF_ERROR(loom_walk_region(
        module, body, LOOM_WALK_PRE_ORDER,
        (loom_walk_callback_t){loom_preparation_collect, &proof}, &result));
  }
  *out_allowed = result != LOOM_WALK_ABORT;
  if (!*out_allowed && cache->visited) {
    // Later diagnostics need an independent proof after a rejected root.
    memset(cache->visited, 0, module->symbols.count * sizeof(*cache->visited));
    cache->count = 0;
  }
  return iree_ok_status();
}

loom_trait_flags_t loom_callable_effects_traits(
    const loom_module_t* module, const loom_op_t* op,
    loom_callable_effect_contract_t contract) {
  loom_trait_flags_t traits = LOOM_TRAIT_CALLABLE_BOUNDARY;
  switch (contract) {
    case LOOM_CALLABLE_EFFECT_CONTRACT_PURE:
      traits |= LOOM_TRAIT_PURE;
      break;
    case LOOM_CALLABLE_EFFECT_CONTRACT_READONLY:
      traits |= LOOM_TRAIT_READS_MEMORY;
      break;
    default:
      traits |= LOOM_TRAIT_UNKNOWN_EFFECTS;
      break;
  }
  if (contract != LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED &&
      loom_callable_effects_may_raise(module, op)) {
    traits = (traits & ~LOOM_TRAIT_PURE) | LOOM_TRAIT_OBSERVABLE_EFFECT;
  }
  for (uint16_t i = 0; i < op->result_count; ++i) {
    loom_type_t type =
        loom_module_value_type(module, loom_op_const_results(op)[i]);
    const loom_type_t* element = loom_type_register_value_type(type);
    if (loom_type_is_reference(element ? *element : type)) {
      traits = (traits & ~LOOM_TRAIT_PURE) | LOOM_TRAIT_UNIQUE_IDENTITY;
      break;
    }
  }
  if (loom_callable_effects_consumes_owner(module, op)) {
    traits = (traits & ~LOOM_TRAIT_PURE) | LOOM_TRAIT_OBSERVABLE_EFFECT;
  }
  return traits;
}
