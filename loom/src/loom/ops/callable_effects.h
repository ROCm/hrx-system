// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Shared effect semantics for operations that reference callable symbols.

#ifndef LOOM_OPS_CALLABLE_EFFECTS_H_
#define LOOM_OPS_CALLABLE_EFFECTS_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/ir/ir.h"
#include "loom/ir/semantics.h"

#ifdef __cplusplus
extern "C" {
#endif

// Reads an application's payload effect contract from its generated semantic
// row. Ownership and handle identity constraints remain independent effects.
static inline loom_callable_effect_contract_t
loom_callable_effects_application_contract(const loom_op_t* op,
                                           loom_op_semantics_t semantics) {
  const uint8_t index = semantics.callable_effect_attr_index_plus_one;
  return index ? (loom_callable_effect_contract_t)loom_attr_as_enum(
                     loom_op_const_attrs(op)[index - 1])
               : LOOM_CALLABLE_EFFECT_CONTRACT_UNSPECIFIED;
}

// Returns true when |function| has pure callable semantics. Definitions are
// classified from their cached body effects while declarations use their
// explicit effect contract.
bool loom_callable_effects_is_pure(loom_func_like_t function);

// Returns true when |function| carries an explicit deterministic read-only
// contract. A pure function does not carry that contract.
bool loom_callable_effects_has_readonly_contract(loom_func_like_t function);

// Returns the strongest callable effect contract established by |callee| in
// |module|. Definitions may infer purity from their cached body summaries;
// deterministic read-only behavior requires an explicit contract. Unresolved
// symbols and effectful callees return zero.
loom_callable_effect_contract_t loom_callable_effects_callee_contract(
    const loom_module_t* module, loom_symbol_ref_t callee);

// Conservative control-effect check for a payload-qualified application.
// An explicit nothrow promise or a visible body with no possible source of
// raises permits ordinary value and lifetime optimization. The full lexical
// proof is only needed when checking promises or simplifying scopes.
bool loom_callable_effects_may_raise(const loom_module_t* module,
                                     const loom_op_t* op);

static inline bool loom_callable_effects_need_binding(const loom_op_t* op) {
  // Unqualified calls stay conservative regardless of the callee.
  const loom_trait_flags_t required =
      LOOM_TRAIT_CALLABLE_BOUNDARY | LOOM_TRAIT_OBSERVABLE_EFFECT;
  return (op->traits & (required | LOOM_TRAIT_UNKNOWN_EFFECTS)) == required;
}

// Scratch for verifying qualified calls in a single immutable module.
// Zero initialization is allocation free. Only visible helper bodies with
// provisional effects need worklist storage.
typedef struct loom_preparation_cache_t {
  // Membership of the closure of all successfully checked roots.
  bool* visited;
  // Reachable bodies whose provisional control effects remain to be checked.
  loom_region_t** pending;
  // Current worklist length.
  iree_host_size_t count;
  // Space for pending bodies.
  iree_host_size_t capacity;
} loom_preparation_cache_t;

// Checks whether an observable effect is solely a provisional raise from a
// relocatable helper or unselected family. The original traits remain in
// force for optimization until the implementation is bound.
iree_status_t loom_callable_effects_check_preparation_call(
    const loom_module_t* module, const loom_op_t* op,
    iree_arena_allocator_t* arena, loom_preparation_cache_t* cache,
    bool* out_allowed);

// The common case is a single trait test. Only qualified calls with a
// provisional control effect need to consult declarations or walk helpers.
static inline iree_status_t loom_callable_effects_check_preparation(
    const loom_module_t* module, const loom_op_t* op, loom_trait_flags_t traits,
    iree_arena_allocator_t* arena, loom_preparation_cache_t* cache,
    bool* out_allowed) {
  const loom_trait_flags_t forbidden =
      LOOM_TRAIT_WRITES_MEMORY | LOOM_TRAIT_NON_DETERMINISTIC |
      LOOM_TRAIT_UNKNOWN_EFFECTS | LOOM_TRAIT_CONVERGENT |
      LOOM_TRAIT_MEMORY_FENCE;
  *out_allowed =
      !iree_any_bit_set(traits, forbidden | LOOM_TRAIT_OBSERVABLE_EFFECT);
  if (*out_allowed || iree_any_bit_set(traits, forbidden) ||
      !loom_callable_effects_need_binding(op)) {
    return iree_ok_status();
  }
  return loom_callable_effects_check_preparation_call(module, op, arena, cache,
                                                      out_allowed);
}

// Readers and linkers can construct calls before callee definitions and body
// summaries are available. Bind provisional effects after selecting symbols.
typedef struct loom_callable_bindings_t {
  // Scratch that lives until all requested symbols are materialized.
  iree_arena_allocator_t* arena;
  // Applications awaiting final callee summaries.
  struct loom_callable_binding_t* pending;
} loom_callable_bindings_t;

// Records an observable application with its enclosing symbol, if any.
iree_status_t loom_callable_bindings_record(loom_callable_bindings_t* bindings,
                                            loom_symbol_id_t owner,
                                            loom_op_t* op);

// Discharges provisional effects to a fixed point. This updates the traits
// and containing-region summaries without modifying the authored contracts.
iree_status_t loom_callable_bindings_finish(loom_callable_bindings_t* bindings,
                                            loom_module_t* module);

// Returns true when |provided| satisfies the effects promised by |required|.
// An unspecified requirement accepts any provider. Pure providers satisfy
// both pure and read-only requirements; read-only providers do not satisfy a
// pure requirement.
bool loom_callable_effects_contract_satisfies(
    loom_callable_effect_contract_t provided,
    loom_callable_effect_contract_t required);

// Returns the strongest callable contract satisfied by |traits|. Pure is
// returned when no runtime effects are present, read-only when deterministic
// reads are the only effects, and unspecified for all other effect classes.
// Local register storage relations preserve values across the callable
// boundary; their distinct owners remain an operation-level optimization
// constraint.
loom_callable_effect_contract_t loom_callable_effects_classify_traits(
    loom_trait_flags_t traits);

// Returns the strongest callable contract satisfied by every operation nested
// in |body|. This is a cold verification query and walks the body once.
loom_callable_effect_contract_t loom_callable_effects_classify_body(
    const loom_module_t* module, const loom_region_t* body);

// Returns the exact contract established by |function|. Definitions are
// classified from their body and then limited by any explicit contract;
// declarations return their explicit contract. This is a cold verification
// query and may walk a definition body once.
loom_callable_effect_contract_t loom_callable_effects_classify_function(
    const loom_module_t* module, loom_func_like_t function);

// Returns true when every operation nested in |body| satisfies the
// deterministic read-only callable contract. This is a cold verification
// query and walks the body once; pass hot paths consume explicit contracts.
bool loom_callable_effects_body_is_readonly(const loom_module_t* module,
                                            const loom_region_t* body);

// Returns whether a callable may access storage. Definitions use their cached
// body summary; declarations require an explicit pure contract. A false result
// does not imply purity: clocks, counters, and fences remain effectful.
bool loom_callable_effects_may_access_memory(loom_func_like_t function);

// Returns whether a callable may create resource identities. Definitions use
// their cached body summary, including unknown nested effects. Declarations
// require a pure or read-only contract to exclude resource creation. Ordinary
// writes to borrowed storage do not create a resource identity.
bool loom_callable_effects_may_create_resources(loom_func_like_t function);

// Returns the retained upper bound on payload reads by a callable.
// Definitions use their cached body summary; only a pure declaration excludes
// reads. Nonmemory state observations contribute no memory spaces.
loom_memory_space_mask_t loom_callable_effects_read_memory_spaces(
    loom_func_like_t function);

// Returns the retained upper bound on memory spaces invalidated by a callable.
// Definitions use their cached body summary; pure and read-only declarations
// exclude writes. Unknown effects and fences that can import external writes
// remain conservative. This does not weaken the callable's ordinary write,
// ordering, or observability semantics.
loom_memory_space_mask_t loom_callable_effects_written_memory_spaces(
    loom_func_like_t function);

// Returns the effective traits for a callable application with |contract|.
// Managed results have independent handle identities. Consuming an owner
// preserves its lifetime boundary even when the callable is otherwise pure;
// only a closed lifetime rewrite may erase that ownership transfer.
loom_trait_flags_t loom_callable_effects_traits(
    const loom_module_t* module, const loom_op_t* op,
    loom_callable_effect_contract_t contract);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_OPS_CALLABLE_EFFECTS_H_
