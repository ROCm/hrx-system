// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/callable_effects.h"

#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/error/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/template/ops.h"

bool loom_error_has_nonempty_origin(const loom_module_t* module,
                                    loom_value_id_t value_id) {
  const loom_value_t* value = loom_module_value(module, value_id);
  if (!loom_value_is_block_arg(value)) {
    const loom_op_t* producer = loom_value_def_op(value);
    return loom_error_constant_isa(producer) ||
           loom_error_require_isa(producer);
  }
  const loom_block_t* block = loom_value_def_block(value);
  const loom_region_t* region = block->parent_region;
  return block->region_index == 0 && loom_scf_try_isa(region->parent_op) &&
         region == loom_scf_try_handler(region->parent_op);
}

uint16_t loom_callable_return_only_raised(const loom_module_t* module,
                                          loom_func_like_t function,
                                          const loom_op_t* exit) {
  const uint16_t raised = loom_func_like_raised_result(function);
  if (raised == UINT16_MAX) {
    return UINT16_MAX;
  }
  const loom_value_id_t* values = loom_op_const_operands(exit);
  if (loom_error_has_nonempty_origin(module, values[raised])) {
    return raised;
  }
  // Verification pairs inactive fields with a nonempty cause. A single
  // inactive field rules out success for the whole tuple.
  for (uint16_t i = 0; i < exit->operand_count; ++i) {
    const loom_value_t* value = loom_module_value(module, values[i]);
    if (!loom_value_is_block_arg(value) &&
        loom_error_poison_isa(loom_value_def_op(value))) {
      return raised;
    }
  }
  return UINT16_MAX;
}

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
  loom_symbol_ref_t callee;
  if (loom_template_apply_isa(op)) {
    callee = loom_template_apply_family(op);
  } else {
    const loom_call_like_t call = loom_call_like_const_cast(module, op);
    if (!loom_call_like_isa(call) ||
        loom_call_like_kind(call) == LOOM_CALL_LIKE_KIND_LOW_INTERNAL ||
        loom_call_like_kind(call) == LOOM_CALL_LIKE_KIND_LOW_INVOKE) {
      return false;
    }
    callee = loom_call_like_callee(call);
  }
  const loom_func_like_t boundary = loom_func_like_raise_boundary(
      module, loom_callable_effects_resolve(module, callee));
  return !loom_func_like_isa(boundary) ||
         loom_func_like_declares_throws(boundary);
}

void loom_callable_effects_bind(loom_module_t* module, loom_op_t* op) {
  const loom_trait_flags_t previous = op->traits;
  loom_op_refresh_effective_traits(module, op);
  if (op->traits != previous) {
    loom_module_update_op_direct_summaries(module, op, previous, op->traits);
  }
}

typedef struct loom_callable_binding_t {
  // Next provisional application.
  struct loom_callable_binding_t* next;
  // Site whose final control effect depends only on the callee's header.
  loom_op_t* op;
} loom_callable_binding_t;

iree_status_t loom_callable_bindings_record(loom_callable_bindings_t* bindings,
                                            loom_op_t* op) {
  loom_callable_binding_t* site = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(bindings->arena, sizeof(*site), (void**)&site));
  *site = (loom_callable_binding_t){.next = bindings->pending, .op = op};
  bindings->pending = site;
  return iree_ok_status();
}

void loom_callable_bindings_finish(loom_callable_bindings_t* bindings,
                                   loom_module_t* module) {
  while (bindings->pending) {
    loom_callable_binding_t* site = bindings->pending;
    bindings->pending = site->next;
    loom_callable_effects_bind(module, site->op);
  }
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
      traits = (traits & ~LOOM_TRAIT_PURE) | LOOM_TRAIT_OBSERVABLE_EFFECT;
      break;
    }
  }
  return traits;
}
