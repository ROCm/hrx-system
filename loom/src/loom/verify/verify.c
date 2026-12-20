// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string.h>

#include "loom/analysis/error_flow.h"
#include "loom/error/error_catalog.h"
#include "loom/ir/module_record.h"
#include "loom/ops/callable_effects.h"
#include "loom/ops/error/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/util/cfg_dominance.h"
#include "loom/util/cfg_graph.h"
#include "loom/verify/verify_argument_access.h"
#include "loom/verify/verify_constraints.h"
#include "loom/verify/verify_consumption.h"
#include "loom/verify/verify_diagnostics.h"
#include "loom/verify/verify_ownership.h"
#include "loom/verify/verify_state.h"
#include "loom/verify/verify_structure.h"
#include "loom/verify/verify_value_types.h"

// Static structural contract for one op-owned region traversal.
typedef struct loom_verify_region_contract_t {
  // Operation owning the region.
  const loom_op_t* op;
  // Vtable describing the owning operation.
  const loom_op_vtable_t* vtable;
  // Generated structural requirements for the region.
  const loom_region_descriptor_t* descriptor;
  // Whether the owner's own fields passed verification before any region.
  bool owner_valid;
  // Region ordinal within the owning operation.
  uint8_t region_index;
} loom_verify_region_contract_t;

// Operation verification is part of the recursive region loop. An out-of-line
// call here is paid for every operation and prevents the compiler from
// scheduling region bookkeeping with the operation checks.
static IREE_ATTRIBUTE_ALWAYS_INLINE iree_status_t
loom_verify_op(loom_verify_state_t* state, const loom_op_t* op,
               const loom_op_vtable_t* vtable);

static iree_string_view_t loom_verify_region_op_kind_name(
    loom_verify_state_t* state, loom_op_kind_t kind) {
  const loom_op_vtable_t* vtable = loom_verify_lookup_vtable(state, kind);
  return vtable ? loom_op_vtable_name(vtable) : IREE_SV("<unknown op>");
}

IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD static iree_status_t
loom_verify_emit_op_after_terminator(loom_verify_state_t* state,
                                     const loom_op_t* op,
                                     const loom_op_vtable_t* vtable,
                                     const loom_op_t* terminator_op) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(vtable ? loom_op_vtable_name(vtable)
                               : IREE_SV("<unknown op>")),
  };
  loom_diagnostic_related_op_t related_ops[] = {{
      .label = IREE_SV("terminator here"),
      .op = terminator_op,
  }};
  loom_diagnostic_emission_t emission = {
      .op = op,
      .error = LOOM_ERR_STRUCTURE_012,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params),
      .related_ops = related_ops,
      .related_op_count = IREE_ARRAYSIZE(related_ops),
  };
  loom_verify_emit_diagnostic(state, &emission);
  return loom_verify_pending_diagnostic_status(state);
}

IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD static iree_status_t
loom_verify_emit_missing_region(loom_verify_state_t* state,
                                const loom_verify_region_contract_t* contract) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_op_vtable_name(contract->vtable)),
      loom_param_u32(contract->op->region_count),
      loom_param_u32(contract->vtable->region_count),
  };
  loom_verify_emit_structured(state, contract->op, LOOM_ERR_STRUCTURE_004,
                              params, IREE_ARRAYSIZE(params));
  return loom_verify_pending_diagnostic_status(state);
}

IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD static iree_status_t
loom_verify_emit_single_block_region(
    loom_verify_state_t* state, const loom_verify_region_contract_t* contract,
    uint16_t block_count) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_op_vtable_name(contract->vtable)),
      loom_param_u32(contract->region_index),
      loom_param_u32(block_count),
  };
  loom_verify_emit_structured(state, contract->op, LOOM_ERR_STRUCTURE_006,
                              params, IREE_ARRAYSIZE(params));
  return loom_verify_pending_diagnostic_status(state);
}

IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD static iree_status_t
loom_verify_emit_missing_terminator(
    loom_verify_state_t* state, const loom_verify_region_contract_t* contract) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_op_vtable_name(contract->vtable)),
      loom_param_u32(contract->region_index),
  };
  loom_verify_emit_structured(state, contract->op, LOOM_ERR_STRUCTURE_005,
                              params, IREE_ARRAYSIZE(params));
  return loom_verify_pending_diagnostic_status(state);
}

IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD static iree_status_t
loom_verify_emit_wrong_terminator(loom_verify_state_t* state,
                                  const loom_verify_region_contract_t* contract,
                                  const loom_op_t* terminator_op) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_op_vtable_name(contract->vtable)),
      loom_param_u32(contract->region_index),
      loom_param_string(loom_verify_region_op_kind_name(
          state, contract->descriptor->execution == LOOM_REGION_EXECUTION_EXIT
                     ? state->region_scope.return_kind
                     : contract->descriptor->terminator)),
      loom_param_string(
          loom_verify_region_op_kind_name(state, terminator_op->kind)),
  };
  loom_verify_emit_structured(state, contract->op, LOOM_ERR_STRUCTURE_018,
                              params, IREE_ARRAYSIZE(params));
  return loom_verify_pending_diagnostic_status(state);
}

IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD static iree_status_t
loom_verify_emit_invalid_exit_owner(
    loom_verify_state_t* state, const loom_verify_region_contract_t* contract) {
  const loom_verify_region_scope_t* scope = &state->region_scope;
  const loom_op_t* actual =
      scope->callable ? scope->callable : contract->op->parent_op;
  iree_string_view_t constraint = IREE_SV("nearest function-like body");
  iree_string_view_t required = IREE_SV("function-like body");
  if (scope->in_template) {
    constraint = IREE_SV("runtime callable body");
    required = IREE_SV("function or kernel body");
  } else if (contract->descriptor->terminator != LOOM_OP_KIND_UNKNOWN) {
    constraint = IREE_SV("callable return kind");
    required = loom_verify_region_op_kind_name(
        state, contract->descriptor->terminator);
  }
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_op_vtable_name(contract->vtable)),
      loom_param_string(constraint),
      loom_param_string(required),
      loom_param_string(
          actual ? loom_verify_region_op_kind_name(state, actual->kind)
                 : IREE_SV("none")),
  };
  loom_verify_emit_structured(state, contract->op, LOOM_ERR_STRUCTURE_029,
                              params, IREE_ARRAYSIZE(params));
  return loom_verify_pending_diagnostic_status(state);
}

IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD static iree_status_t
loom_verify_emit_wrong_region_owner(loom_verify_state_t* state,
                                    const loom_op_t* op,
                                    const loom_op_vtable_t* vtable,
                                    uint8_t region_index) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_op_vtable_name(vtable)),
      loom_param_u32(region_index),
  };
  loom_verify_emit_structured(state, op, LOOM_ERR_STRUCTURE_067, params,
                              IREE_ARRAYSIZE(params));
  return loom_verify_pending_diagnostic_status(state);
}

IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD static void
loom_verify_emit_non_command_effect(loom_verify_state_t* state,
                                    const loom_op_t* op,
                                    const loom_op_vtable_t* vtable) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_op_vtable_name(vtable)),
  };
  loom_verify_emit_structured(state, op, LOOM_ERR_STRUCTURE_053, params,
                              IREE_ARRAYSIZE(params));
}

static IREE_ATTRIBUTE_ALWAYS_INLINE void loom_verify_command_effect_scope(
    loom_verify_state_t* state, const loom_op_t* op,
    const loom_op_vtable_t* vtable, loom_trait_flags_t traits) {
  if (!state->region_scope.command_effects_only) {
    return;
  }
  if (iree_any_bit_set(vtable->traits, LOOM_TRAIT_COMMAND_EFFECT)) {
    return;
  }
  const loom_trait_flags_t forbidden_traits =
      LOOM_TRAIT_WRITES_MEMORY | LOOM_TRAIT_NON_DETERMINISTIC |
      LOOM_TRAIT_UNKNOWN_EFFECTS | LOOM_TRAIT_CONVERGENT |
      LOOM_TRAIT_MEMORY_FENCE | LOOM_TRAIT_OBSERVABLE_EFFECT;
  if (!iree_any_bit_set(traits, forbidden_traits)) {
    return;
  }
  loom_verify_emit_non_command_effect(state, op, vtable);
}

// Region-local declarations used only when a CFG has unreachable blocks.
// Reachable definitions remain available to dead continuations. Dead blocks
// establish definitions in serialization order, preserving
// definition-before-use and lexical region boundaries. Retain the direct
// definitions once so entering a dead block never rescans its siblings.
typedef struct loom_verify_unreachable_definitions_t {
  // Direct block arguments/results, excluding all nested-region definitions.
  loom_value_id_t* values;
  // Number of retained definitions.
  iree_host_size_t count;
  // Allocated entries in values.
  iree_host_size_t capacity;
  // Starting value offset per block, followed by the region's ending offset.
  iree_host_size_t* block_offsets;
} loom_verify_unreachable_definitions_t;

static iree_status_t loom_verify_append_definitions(
    loom_verify_state_t* state, const loom_value_id_t* values,
    iree_host_size_t count,
    loom_verify_unreachable_definitions_t* definitions) {
  if (count == 0) {
    return iree_ok_status();
  }
  if (definitions->count + count > definitions->capacity) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        &state->arena, definitions->count, definitions->count + count,
        sizeof(*definitions->values), &definitions->capacity,
        (void**)&definitions->values));
  }
  memcpy(definitions->values + definitions->count, values,
         count * sizeof(*definitions->values));
  definitions->count += count;
  return iree_ok_status();
}

static iree_status_t loom_verify_collect_unreachable_definitions(
    loom_verify_state_t* state, const loom_region_t* region,
    loom_verify_unreachable_definitions_t* definitions) {
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      &state->arena, (iree_host_size_t)region->block_count + 1,
      sizeof(*definitions->block_offsets),
      (void**)&definitions->block_offsets));
  iree_status_t status = iree_ok_status();
  for (uint16_t b = 0; iree_status_is_ok(status) && b < region->block_count;
       ++b) {
    const loom_block_t* block = loom_region_const_block(region, b);
    definitions->block_offsets[b] = definitions->count;
    for (uint16_t a = 0; iree_status_is_ok(status) && a < block->arg_count;
         ++a) {
      loom_value_id_t value = loom_block_arg_id(block, a);
      status = loom_verify_append_definitions(state, &value, 1, definitions);
    }
    for (const loom_op_t* op = block->first_op; iree_status_is_ok(status) && op;
         op = op->next_op) {
      status = loom_verify_append_definitions(state, loom_op_const_results(op),
                                              op->result_count, definitions);
    }
  }
  definitions->block_offsets[region->block_count] = definitions->count;
  return status;
}

static void loom_verify_set_definition_visibility(
    loom_verify_state_t* state,
    const loom_verify_unreachable_definitions_t* definitions,
    iree_host_size_t begin, iree_host_size_t end, bool visible) {
  const uint8_t depth = visible ? (uint8_t)(state->scope_depth + 1) : 0;
  for (iree_host_size_t i = begin; i < end; ++i) {
    loom_value_id_t value = definitions->values[i];
    if (value == LOOM_VALUE_ID_INVALID) {
      continue;
    }
    state->visibility.definition_depths[value] = depth;
  }
}

// A region can complete locally, return to its callable, or transfer control
// without supplying either tuple. Conditional exits inherit the callable's
// terminator even when they have no static terminator of their own.
static iree_status_t loom_verify_block_terminator(
    loom_verify_state_t* state, const loom_verify_region_contract_t* contract,
    const loom_op_t* terminator, loom_op_kind_t callable_unreachable,
    bool operands_valid) {
  if (!terminator) {
    return loom_verify_emit_missing_terminator(state, contract);
  }
  const loom_verify_region_scope_t* scope = &state->region_scope;
  const loom_region_descriptor_t* descriptor = contract->descriptor;
  if (terminator->kind == scope->return_kind) {
    if (scope->in_finally &&
        (scope->allows_return || !loom_region_descriptor_matches_terminator(
                                     descriptor, terminator->kind))) {
      loom_diagnostic_param_t params[] = {
          loom_param_string(
              loom_verify_region_op_kind_name(state, terminator->kind)),
          loom_param_string(IREE_SV("cannot exit a finally clause")),
      };
      loom_verify_emit_structured(state, terminator, LOOM_ERR_STRUCTURE_072,
                                  params, IREE_ARRAYSIZE(params));
      return loom_verify_pending_diagnostic_status(state);
    }
    if (scope->allows_return) {
      if (operands_valid) {
        IREE_RETURN_IF_ERROR(
            loom_verify_exit_results(state, scope->callable, terminator));
      }
      return loom_verify_pending_diagnostic_status(state);
    }
  }
  if (descriptor->execution == LOOM_REGION_EXECUTION_EXIT) {
    return loom_verify_emit_wrong_terminator(state, contract, terminator);
  }
  if (loom_region_descriptor_matches_terminator(descriptor, terminator->kind)) {
    if (iree_any_bit_set(descriptor->flags, LOOM_REGION_YIELDS_RESULTS) &&
        operands_valid && contract->owner_valid) {
      IREE_RETURN_IF_ERROR(
          loom_verify_exit_results(state, contract->op, terminator));
    }
    return loom_verify_pending_diagnostic_status(state);
  }
  if (terminator->kind == callable_unreachable ||
      loom_scf_throw_isa(terminator) ||
      (terminator->successor_count &&
       !iree_any_bit_set(descriptor->flags, LOOM_REGION_SINGLE_BLOCK))) {
    return iree_ok_status();
  }
  return loom_verify_emit_wrong_terminator(state, contract, terminator);
}

static iree_status_t loom_verify_region(
    loom_verify_state_t* state, loom_region_t* region,
    const loom_verify_region_contract_t* contract, bool isolated) {
  const bool exits_callable =
      contract && contract->descriptor->execution == LOOM_REGION_EXECUTION_EXIT;
  if (exits_callable && contract->owner_valid) {
    if (!state->region_scope.callable || state->region_scope.in_template ||
        !loom_region_descriptor_matches_terminator(
            contract->descriptor, state->region_scope.return_kind)) {
      return loom_verify_emit_invalid_exit_owner(state, contract);
    }
    if (region && region->block_count && loom_region_entry_arg_count(region)) {
      const loom_diagnostic_param_t params[] = {
          loom_param_u32(loom_region_entry_arg_count(region)),
          loom_param_u32(0)};
      loom_verify_emit_structured(state, contract->op, LOOM_ERR_STRUCTURE_007,
                                  params, IREE_ARRAYSIZE(params));
      return loom_verify_pending_diagnostic_status(state);
    }
  }
  if (!region) {
    if (contract &&
        !iree_any_bit_set(contract->descriptor->flags, LOOM_REGION_OPTIONAL)) {
      return loom_verify_emit_missing_region(state, contract);
    }
    return iree_ok_status();
  }
  if (contract && region->block_count == 0) {
    return loom_verify_emit_missing_terminator(state, contract);
  }
  if (contract &&
      iree_any_bit_set(contract->descriptor->flags, LOOM_REGION_SINGLE_BLOCK) &&
      region->block_count != 1) {
    IREE_RETURN_IF_ERROR(loom_verify_emit_single_block_region(
        state, contract, region->block_count));
  }
  const loom_op_t* callable_op = NULL;
  loom_op_kind_t callable_unreachable = LOOM_OP_KIND_UNKNOWN;
  if (contract && contract->descriptor->terminator != LOOM_OP_KIND_UNKNOWN &&
      loom_verify_has_func_signature_scope(contract->vtable) &&
      contract->vtable->func_like->body_region_index ==
          contract->region_index &&
      contract->owner_valid) {
    callable_op = contract->op;
    callable_unreachable = contract->vtable->func_like->unreachable_terminator;
  }
  // One-block dominance needs only the ordinary lexical scope. Multi-block
  // regions share one graph between dominance and consumed-value queries.
  // Keep the indexed tree local: per-use checks remain a depth-table lookup.
  loom_cfg_graph_t graph = {0};
  loom_cfg_dominance_t dominance = {0};
  iree_host_size_t* block_scope_ends = NULL;
  const iree_host_size_t region_watermark = state->defined_stack_count;
  if (region->block_count > 1) {
    IREE_RETURN_IF_ERROR(
        loom_cfg_graph_build(state->module, region, &state->arena, &graph));
    IREE_RETURN_IF_ERROR(
        loom_cfg_dominance_build(&graph, &state->arena, &dominance));
    if (dominance.available) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          &state->arena, region->block_count, sizeof(*block_scope_ends),
          (void**)&block_scope_ends));
    }
  }
  const loom_verify_region_scope_t saved_region_scope = state->region_scope;
  uint32_t region_index = 0;
  IREE_RETURN_IF_ERROR(loom_verify_consumption_record_region(
      state, region,
      contract ? contract->descriptor->execution : LOOM_REGION_EXECUTION_ONCE,
      &graph, saved_region_scope.index, &region_index));
  loom_verify_region_scope_t* scope = &state->region_scope;
  scope->index = region_index;
  if (contract && contract->vtable->func_like) {
    scope->callable = callable_op;
    scope->return_kind = callable_op
                             ? contract->vtable->func_like->return_terminator
                             : LOOM_OP_KIND_UNKNOWN;
    scope->allows_raise = callable_op != NULL;
    scope->has_raise_target =
        callable_op && state->module->may_have_throws &&
        loom_func_like_declares_throws(loom_func_like_raise_boundary(
            state->module,
            (loom_func_like_t){.op = (loom_op_t*)callable_op,
                               .vtable = contract->vtable->func_like}));
    scope->in_template =
        contract->vtable->symbol_kind == LOOM_SYMBOL_TEMPLATE_DEF;
    scope->in_finally = false;
    scope->has_outcomes = false;
  }
  scope->allows_return =
      callable_op || (scope->callable && !scope->in_template && contract &&
                      iree_any_bit_set(contract->descriptor->flags,
                                       LOOM_REGION_ALLOWS_RETURN));
  scope->allows_raise &=
      contract &&
      (exits_callable ||
       iree_any_bit_set(contract->descriptor->flags, LOOM_REGION_ALLOWS_THROW));
  if (contract && loom_scf_try_isa(contract->op)) {
    if (loom_scf_try_cleanup(contract->op) == region) {
      scope->in_finally = true;
    } else if (loom_scf_try_body(contract->op) == region &&
               loom_scf_try_handler(contract->op)) {
      scope->has_raise_target = true;
    }
  }
  if (contract && iree_any_bit_set(contract->descriptor->flags,
                                   LOOM_REGION_COMMAND_EFFECTS_ONLY)) {
    state->region_scope.command_effects_only = true;
  }

  bool scope_pushed = false;
  iree_status_t status = loom_verify_push_scope(state, isolated);
  if (iree_status_is_ok(status)) {
    scope_pushed = true;
  }

  uint16_t source_block_index = 0;
  loom_verify_unreachable_definitions_t unreachable_definitions = {0};
  for (uint16_t position = 0;
       iree_status_is_ok(status) && position < region->block_count;
       ++position) {
    uint16_t b;
    iree_host_size_t block_watermark = region_watermark;
    if (position < dominance.preorder.count) {
      b = dominance.preorder.values[position];
      if (b != 0) {
        block_watermark = block_scope_ends[dominance.immediate_dominators[b]];
      }
    } else {
      // On a malformed CFG, check every block locally and let the structural
      // verifier diagnose its edges. Valid unreachable blocks are checked after
      // reachable ones, preserving definition-before-use between dead blocks.
      while (dominance.available &&
             graph.blocks[source_block_index].reachable) {
        ++source_block_index;
      }
      b = source_block_index++;
    }
    const uint32_t block_initial_error_count = state->result->error_count;
    loom_verify_restore_definitions(state, block_watermark);
    if (dominance.available && position >= dominance.preorder.count) {
      if (!unreachable_definitions.block_offsets) {
        status = loom_verify_collect_unreachable_definitions(
            state, region, &unreachable_definitions);
        if (!iree_status_is_ok(status)) {
          break;
        }
        for (uint16_t live = 0; live < region->block_count; ++live) {
          if (graph.blocks[live].reachable) {
            loom_verify_set_definition_visibility(
                state, &unreachable_definitions,
                unreachable_definitions.block_offsets[live],
                unreachable_definitions.block_offsets[live + 1],
                /*visible=*/true);
          }
        }
      }
    }
    loom_block_t* block = loom_region_block(region, b);
    // Define all block arguments before checking references in their types so
    // dependent types can name any argument in this block.
    for (uint16_t a = 0; iree_status_is_ok(status) && a < block->arg_count;
         ++a) {
      status = loom_verify_define_value(state, loom_block_arg_id(block, a));
    }
    if (iree_status_is_ok(status) && !state->type_summary.all_well_formed) {
      loom_verify_block_arg_type_well_formedness(state, block);
      status = loom_verify_pending_diagnostic_status(state);
    }
    if (iree_status_is_ok(status) && state->static_encodings.diagnosed_bits) {
      loom_verify_block_arg_static_encoding_refs(state, block);
      status = loom_verify_pending_diagnostic_status(state);
    }
    if (iree_status_is_ok(status) && state->type_summary.may_reference_values) {
      loom_verify_block_arg_type_refs(state, block,
                                      contract ? contract->op : NULL);
      status = loom_verify_pending_diagnostic_status(state);
    }
    const loom_op_t* terminator_op = NULL;
    loom_op_t* current = NULL;
    loom_block_for_each_op(block, current) {
      if (!iree_status_is_ok(status) || loom_verify_at_error_limit(state)) {
        break;
      }
      const loom_op_vtable_t* vtable =
          loom_verify_lookup_vtable(state, current->kind);
      if (contract) {
        if (terminator_op) {
          status = loom_verify_emit_op_after_terminator(state, current, vtable,
                                                        terminator_op);
          if (!iree_status_is_ok(status)) {
            break;
          }
        } else if (vtable &&
                   iree_any_bit_set(vtable->traits, LOOM_TRAIT_TERMINATOR)) {
          terminator_op = current;
        }
      }
      status = loom_verify_op(state, current, vtable);
    }
    if (contract && iree_status_is_ok(status) &&
        !loom_verify_at_error_limit(state)) {
      status = loom_verify_block_terminator(
          state, contract, terminator_op, callable_unreachable,
          state->result->error_count == block_initial_error_count);
    }
    if (block_scope_ends) {
      block_scope_ends[b] = state->defined_stack_count;
    }
    if (unreachable_definitions.block_offsets) {
      loom_verify_restore_definitions(state, region_watermark);
      loom_verify_set_definition_visibility(
          state, &unreachable_definitions,
          unreachable_definitions.block_offsets[b],
          unreachable_definitions.block_offsets[b + 1], /*visible=*/true);
    }
  }

  loom_verify_set_definition_visibility(state, &unreachable_definitions, 0,
                                        unreachable_definitions.count,
                                        /*visible=*/false);
  if (scope_pushed) {
    loom_verify_pop_scope(state);
  }
  const bool has_outcomes = scope->has_outcomes;
  if (iree_status_is_ok(status) && has_outcomes && dominance.available) {
    status = loom_verify_record_outcome_cfg(state, &graph, &dominance);
  }
  state->region_scope = saved_region_scope;
  if (has_outcomes && !callable_op) {
    state->region_scope.has_outcomes = true;
  }
  return status;
}

static IREE_ATTRIBUTE_ALWAYS_INLINE iree_status_t
loom_verify_op(loom_verify_state_t* state, const loom_op_t* op,
               const loom_op_vtable_t* vtable) {
  const uint32_t initial_error_count = state->result->error_count;
  if (!vtable) {
    // Unknown op kind — emit structured diagnostic.
    char kind_buffer[16];
    iree_snprintf(kind_buffer, sizeof(kind_buffer), "0x%04x", op->kind);
    loom_diagnostic_param_t params[] = {
        loom_param_u32(op->kind),
        loom_param_string(iree_make_cstring_view(kind_buffer)),
    };
    loom_verify_emit_structured(state, op, LOOM_ERR_STRUCTURE_009, params,
                                IREE_ARRAYSIZE(params));
    IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));
    // Still define results so downstream dominance checks don't cascade.
    for (uint16_t i = 0; i < op->result_count; ++i) {
      IREE_RETURN_IF_ERROR(
          loom_verify_define_value(state, loom_op_const_results(op)[i]));
    }
    return iree_ok_status();
  }

  loom_verify_op_placement(state, op, vtable);
  if ((loom_scf_try_isa(op) || loom_scf_throw_isa(op)) &&
      !state->region_scope.allows_raise) {
    loom_diagnostic_param_t params[] = {
        loom_param_string(loom_op_vtable_name(vtable)),
        loom_param_string(
            IREE_SV("requires a callable body that permits raises")),
    };
    loom_verify_emit_structured(state, op, LOOM_ERR_STRUCTURE_072, params,
                                IREE_ARRAYSIZE(params));
  }
  IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));

  const bool has_signature_scope = loom_verify_has_func_signature_scope(vtable);
  const bool isolated = loom_traits_is_isolated(op->traits);
  if (has_signature_scope) {
    IREE_RETURN_IF_ERROR(loom_verify_push_scope(state, isolated));
    if (loom_op_vtable_owns_operands(vtable)) {
      const loom_value_id_t* operands = loom_op_const_operands(op);
      for (uint16_t i = 0; i < op->operand_count; ++i) {
        IREE_RETURN_IF_ERROR(loom_verify_define_value(state, operands[i]));
      }
    } else {
      uint16_t arg_count = 0;
      const loom_value_id_t* arg_ids = loom_func_like_arg_ids(
          (loom_func_like_t){
              .op = (loom_op_t*)op,
              .vtable = vtable->func_like,
          },
          &arg_count);
      for (uint16_t i = 0; i < arg_count; ++i) {
        IREE_RETURN_IF_ERROR(loom_verify_define_value(state, arg_ids[i]));
      }
    }
  }

  // Operand references must be valid and in scope. This must run
  // before any type-level checks since those read operand types.
  loom_verify_operand_dominance(state, op, vtable);
  IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));

  // Structural checks: operand/result/attr/region counts match the
  // vtable declaration. Must pass before per-field checks below.
  loom_verify_op_structure(state, op, vtable);
  IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));

  // Successor targets are direct block pointers. Reject malformed edges before
  // region-structure and dominance-sensitive checks observe CFG shape.
  loom_verify_successor_targets(state, op, vtable);
  IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));

  // Per-instance trait callbacks may refine the static vtable declaration but
  // must preserve the same effect and optimization invariants as declared
  // traits. Run this after structural checks so callbacks can safely inspect
  // attributes.
  const loom_trait_flags_t effective_traits =
      loom_verify_op_effective_trait_consistency(state, op, vtable);
  IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));

  // Command programs may perform writes and other observable work only through
  // explicit command operations. Ordinary preparation may be deterministic
  // and read-only. This consumes the effective trait word already cached on
  // the op while the ordinary verifier traversal is visiting it.
  loom_verify_command_effect_scope(state, op, vtable, effective_traits);
  IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));

  // Operand and result type payloads must satisfy core representation
  // invariants before table-driven constraints interpret them.
  if (!state->type_summary.all_well_formed) {
    loom_verify_op_type_well_formedness(state, op, vtable);
    IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));
  }

  // Per-field type constraint checks (operand/result types satisfy
  // the type category declared in the vtable descriptors).
  loom_verify_type_constraints(state, op, vtable);
  IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));

  // Static encoding records are classified when constructed. Only malformed
  // modules pay for use-site diagnostics, preserving exact source locations
  // without rescanning valid records on every use.
  if (state->static_encodings.diagnosed_bits) {
    loom_verify_static_encoding_refs(state, op);
    IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));
  }

  // OperandDict format elements are stored as ordinary variadic operands plus
  // a key -> operand-ordinal DICT attribute. Verify that field metadata is
  // canonical and exactly describes the operand segment before later passes
  // depend on keyed lookup.
  if (iree_any_bit_set(vtable->vtable_flags, LOOM_OP_VTABLE_HAS_OPERAND_DICT)) {
    IREE_RETURN_IF_ERROR(loom_verify_operand_dicts(state, op, vtable));
    IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));
  }

  // References embedded in defined types must be visible in this scope.
  // Co-results and global declaration placeholders have explicit exceptions;
  // direct encoding attachments also retain their range and type checks.
  if (state->type_summary.may_reference_values) {
    loom_verify_value_type_refs(state, op, vtable);
    IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));
  }

  // Attribute payloads carry SSA references independently of value types.
  // Their retained edges obey the same scope and isolation boundaries.
  if (op->attribute_count) {
    loom_verify_attribute_value_refs(state, op, vtable);
    IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));
    if (state->result->error_count == initial_error_count &&
        iree_any_bit_set(vtable->vtable_flags,
                         LOOM_OP_VTABLE_HAS_PREDICATE_LIST)) {
      IREE_RETURN_IF_ERROR(loom_verify_predicate_attributes(state, op, vtable));
      IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));
    }
  }

  // Poison may flow through pure SSA computation, but it must not be consumed
  // by an operation that observes values outside ordinary use-def propagation.
  loom_verify_poison_boundaries(state, op, vtable);
  IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));

  // Semantic constraints: table-driven (relation, property) interpreter.
  // Requires structural and type checks to have passed so field refs
  // resolve to valid values with the expected type categories.
  loom_verify_semantic_constraints(state, op, vtable);
  IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));

  // Tied results, moved sources, and owning callable fields share the same
  // path-sensitive consumption check.
  IREE_RETURN_IF_ERROR(loom_verify_tied_results(state, op, vtable));
  IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));
  IREE_RETURN_IF_ERROR(loom_verify_moves(state, op));
  IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));
  IREE_RETURN_IF_ERROR(loom_verify_callable_ownership(state, op));
  IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));

  // Symbol reference attributes must point to valid symbol table entries.
  IREE_RETURN_IF_ERROR(loom_verify_symbol_definition(state, op, vtable));
  IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));
  loom_verify_symbol_references(state, op, vtable);
  IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));
  if (vtable->call_like &&
      vtable->call_like->effect_contract_attr_index != LOOM_ATTR_INDEX_NONE) {
    loom_verify_call_effect_contract(state, op, vtable);
    IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));
  }

  if (state->result->error_count == initial_error_count) {
    IREE_RETURN_IF_ERROR(loom_verify_consumption_record_aliases(state, op));
  }

  // Define result values. Must happen after all checks on this op
  // so that a result cannot appear to dominate its own defining op.
  const bool nested_results =
      op->region_count && loom_op_vtable_has_nested_results(vtable);
  if (has_signature_scope) {
    loom_verify_pop_scope(state);
  } else if (!loom_op_vtable_has_signature_only_results(vtable) &&
             !nested_results) {
    for (uint16_t i = 0; i < op->result_count; ++i) {
      IREE_RETURN_IF_ERROR(
          loom_verify_define_value(state, loom_op_const_results(op)[i]));
    }
  }

  // Isolated regions start with only their own block arguments. Other regions
  // inherit enclosing definitions. A tuple produced by these regions is
  // visible only after all nested work and cleanup.
  if (op->region_count != 0) {
    const bool owner_valid = state->result->error_count == initial_error_count;
    loom_region_t** regions = loom_op_regions(op);
    for (uint8_t i = 0; i < op->region_count; ++i) {
      if (loom_verify_at_error_limit(state)) {
        break;
      }
      const loom_region_descriptor_t* descriptor =
          loom_op_vtable_region_descriptor(vtable, i);
      loom_verify_region_contract_t contract = {
          .op = op,
          .vtable = vtable,
          .descriptor = descriptor,
          .owner_valid = owner_valid,
          .region_index = i,
      };
      if (regions[i] &&
          (regions[i]->parent_op != op || regions[i]->parent_index != i)) {
        IREE_RETURN_IF_ERROR(
            loom_verify_emit_wrong_region_owner(state, op, vtable, i));
      }
      IREE_RETURN_IF_ERROR(loom_verify_region(
          state, regions[i], descriptor ? &contract : NULL, isolated));
    }
    loom_verify_func_effect_contract_body_effects(state, op, vtable);
    IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));

    if (vtable->loop_like &&
        state->result->error_count == initial_error_count) {
      loom_verify_loop_entry_types(state, op, vtable->loop_like);
      IREE_RETURN_IF_ERROR(loom_verify_pending_diagnostic_status(state));
    }
    if (nested_results) {
      for (uint16_t i = 0; i < op->result_count; ++i) {
        IREE_RETURN_IF_ERROR(
            loom_verify_define_value(state, loom_op_const_results(op)[i]));
      }
    }
  }

  // Op-specific verification callback. Runs last, and only when this op and
  // its nested regions did not emit any prior verifier errors. Callbacks may
  // assume structurally sound, type-correct IR.
  if (vtable->verify && state->result->error_count == initial_error_count) {
    iree_diagnostic_emitter_t emitter = {
        .fn = loom_verify_diagnostic_emitter_fn,
        .user_data = state,
    };
    IREE_RETURN_IF_ERROR(vtable->verify(state->module, op, emitter));
  }
  // Most raises have a lexical destination. An unprotected site can still
  // be inside an unreachable handler. Only those sites need the scope proof.
  const loom_verify_region_scope_t* scope = &state->region_scope;
  if ((!scope->has_raise_target || !scope->allows_raise) &&
      (loom_scf_throw_isa(op) ||
       (state->module->may_have_throws &&
        iree_any_bit_set(op->traits, LOOM_TRAIT_CALLABLE_BOUNDARY) &&
        loom_callable_effects_may_raise(state->module, op))) &&
      state->result->error_count == initial_error_count) {
    if (!scope->allows_raise) {
      const loom_diagnostic_param_t params[] = {
          loom_param_string(loom_op_vtable_name(vtable)),
          loom_param_string(
              IREE_SV("cannot call a throws boundary in this region")),
      };
      loom_verify_emit_structured(state, op, LOOM_ERR_STRUCTURE_072, params,
                                  IREE_ARRAYSIZE(params));
    } else {
      const loom_func_like_t owner =
          loom_func_like_const_cast(state->module, scope->callable);
      IREE_RETURN_IF_ERROR(loom_verify_require_error_flow(
          state, loom_func_like_callee(owner).symbol_id));
    }
  }
  if (loom_error_poison_isa(op)) {
    IREE_RETURN_IF_ERROR(loom_verify_record_outcome(state, op, UINT16_MAX));
  } else if (vtable->call_like && op->result_count > 1 &&
             // Physical calls already supply safe values for inactive fields.
             vtable->call_like->kind != LOOM_CALL_LIKE_KIND_LOW_INTERNAL &&
             state->result->error_count == initial_error_count) {
    const loom_call_like_t call = {.op = (loom_op_t*)op,
                                   .vtable = vtable->call_like};
    const uint16_t raised =
        loom_signature_raised_result(loom_call_like_result_flags(call));
    if (raised != UINT16_MAX) {
      IREE_RETURN_IF_ERROR(loom_verify_record_outcome(state, op, raised));
    }
  }
  if (vtable->func_like && state->result->error_count == initial_error_count) {
    const loom_func_like_t function = {.op = (loom_op_t*)op,
                                       .vtable = vtable->func_like};
    IREE_RETURN_IF_ERROR(loom_verify_argument_access_record(state, function));
    if (loom_func_like_body(function) &&
        loom_func_like_raised_result(function) != UINT16_MAX) {
      IREE_RETURN_IF_ERROR(loom_verify_require_error_flow(
          state, loom_func_like_callee(function).symbol_id));
    }
  }
  return iree_ok_status();
}

// Solve the selected scopes after structural verification. Caller obligations
// follow the declared contract even if a visible body never raises.
static iree_status_t loom_verify_callable_contracts(
    loom_verify_state_t* state) {
  loom_error_flow_t flow = {0};
  if (state->error_flow.count) {
    IREE_RETURN_IF_ERROR(
        loom_error_flow_build(state->module, state->error_flow.roots,
                              state->error_flow.count, &state->arena, &flow));
  }
  if (state->outcomes.sources) {
    IREE_RETURN_IF_ERROR(loom_verify_outcomes(state, &flow));
  }
  IREE_RETURN_IF_ERROR(loom_verify_argument_access_check(state));
  if (state->error_flow.checks_returns) {
    state->error_flow.scopes = flow.scopes;
  }
  for (iree_host_size_t i = 0;
       i < state->error_flow.count && !loom_verify_at_error_limit(state); ++i) {
    const loom_symbol_id_t root = state->error_flow.roots[i];
    const loom_op_t* site = loom_error_flow_escape(&flow, root);
    if (!site) {
      continue;
    }
    const loom_func_like_t function = loom_func_like_cast(
        state->module, state->module->symbols.entries[root].defining_op);
    const loom_func_like_t boundary =
        loom_func_like_raise_boundary(state->module, function);
    if (loom_func_like_declares_throws(boundary)) {
      continue;
    }
    if (loom_func_like_raised_result(function) != UINT16_MAX) {
      const loom_diagnostic_param_t params[] = {
          loom_param_string(loom_op_name(state->module, site)),
          loom_param_string(IREE_SV("can raise implicitly out of a function "
                                    "with an explicit raised result")),
      };
      loom_verify_emit_structured(state, site, LOOM_ERR_STRUCTURE_072, params,
                                  IREE_ARRAYSIZE(params));
      continue;
    }
    const loom_diagnostic_param_t params[] = {
        loom_param_string(
            loom_op_vtable_name(loom_op_vtable(state->module, site))),
        loom_param_string(
            loom_verify_symbol_name(state, (loom_symbol_ref_t){0, root})),
    };
    const loom_diagnostic_related_op_t related = {
        .label = IREE_SV("enclosing callable contract"),
        .op = boundary.op,
    };
    const loom_diagnostic_emission_t emission = {
        .op = site,
        .error = LOOM_ERR_STRUCTURE_073,
        .params = params,
        .param_count = IREE_ARRAYSIZE(params),
        .related_ops = &related,
        .related_op_count = 1,
    };
    loom_verify_emit_diagnostic(state, &emission);
  }
  return loom_verify_pending_diagnostic_status(state);
}

//===----------------------------------------------------------------------===//
// Module and function verification entry points
//===----------------------------------------------------------------------===//

static void loom_verify_state_deinitialize(loom_verify_state_t* state);

static iree_status_t loom_verify_state_initialize(
    loom_verify_state_t* state, const loom_module_t* module,
    const loom_verify_options_t* options, loom_verify_result_t* out_result) {
  memset(state, 0, sizeof(*state));
  state->region_scope.index = UINT32_MAX;
  state->module = module;
  state->result = out_result;
  state->type_summary.may_reference_values = true;
  out_result->error_count = 0;
  out_result->warning_count = 0;

  if (options) {
    state->sink = options->sink;
    state->max_errors = options->max_errors;
    state->source_resolver = options->source_resolver;
  }

  iree_host_size_t value_count = module->values.count;
  iree_host_size_t value_capacity = value_count > 0 ? value_count : 1;
  state->visibility.minimum_depth = 1;
  state->visibility.scope_minimum_depth_storage =
      state->visibility.scope_minimum_depths;
  state->scope_watermark_storage = state->scope_watermarks;

  // Initialize scratch arena from the module's block pool. All
  // verification-time allocations go here; bulk O(1) free on exit.
  iree_arena_initialize(module->arena.block_pool, &state->arena);

  // Allocate visibility and definition storage. Arena allocation
  // uses checked multiplication (overflow → RESOURCE_EXHAUSTED).
  // On any failure, deinitialize returns all arena blocks to the pool.
  iree_status_t status =
      iree_arena_allocate_array(&state->arena, value_capacity, sizeof(uint8_t),
                                (void**)&state->visibility.definition_depths);
  if (iree_status_is_ok(status)) {
    memset(state->visibility.definition_depths, 0, value_capacity);
  }
  if (iree_status_is_ok(status)) {
    // Allocate defined stack. Start with value_count/4 capacity (most
    // values are results that get defined). Grows dynamically via
    // iree_arena_grow_array if the heuristic undersizes.
    state->defined_stack_capacity = value_count > 16 ? value_count / 4 : 16;
    status = iree_arena_allocate_array(
        &state->arena, state->defined_stack_capacity, sizeof(uint32_t),
        (void**)&state->defined_stack);
  }
  if (!iree_status_is_ok(status)) {
    loom_verify_state_deinitialize(state);
    return status;
  }

  return iree_ok_status();
}

static void loom_verify_state_deinitialize(loom_verify_state_t* state) {
  IREE_ASSERT(iree_status_is_ok(state->diagnostic_status));
  iree_arena_deinitialize(&state->arena);
}

static iree_status_t loom_verify_keyed_module_records(
    loom_verify_state_t* state) {
  loom_module_record_plan_t plan;
  IREE_RETURN_IF_ERROR(
      loom_module_record_plan_initialize(state->module, &plan));
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 1;
       iree_status_is_ok(status) && i < plan.record_count; ++i) {
    const loom_module_record_t* previous = &plan.records[i - 1];
    const loom_module_record_t* current = &plan.records[i];
    if (!loom_module_record_identity_equal(previous, current)) {
      continue;
    }
    loom_diagnostic_param_t params[] = {
        loom_param_string(loom_op_vtable_name(current->vtable)),
        loom_param_string(current->key),
    };
    loom_diagnostic_related_op_t related_ops[] = {{
        .label = IREE_SV("previous record here"),
        .op = previous->op,
    }};
    loom_diagnostic_emission_t emission = {
        .op = current->op,
        .error = LOOM_ERR_STRUCTURE_051,
        .params = params,
        .param_count = IREE_ARRAYSIZE(params),
        .related_ops = related_ops,
        .related_op_count = IREE_ARRAYSIZE(related_ops),
    };
    loom_verify_emit_diagnostic(state, &emission);
    status = loom_verify_pending_diagnostic_status(state);
  }
  loom_module_record_plan_deinitialize(&plan);
  return status;
}

iree_status_t loom_verify_module(const loom_module_t* module,
                                 const loom_verify_options_t* options,
                                 loom_verify_result_t* out_result) {
  if (!module || !out_result) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "module and out_result must be non-NULL");
  }
  if (!module->context) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "module has no context (vtables unavailable)");
  }

  loom_verify_state_t state;
  IREE_RETURN_IF_ERROR(
      loom_verify_state_initialize(&state, module, options, out_result));

  iree_status_t diagnostic_status =
      loom_verify_prepare_static_encodings(&state);
  if (!iree_status_is_ok(diagnostic_status)) {
    loom_verify_state_deinitialize(&state);
    return diagnostic_status;
  }
  diagnostic_status = loom_verify_prepare_available_symbols(&state);
  if (!iree_status_is_ok(diagnostic_status)) {
    loom_verify_state_deinitialize(&state);
    return diagnostic_status;
  }

  // Interned parameterized types are module-level values. Verify their symbol
  // parameters once instead of rediscovering the same type graph from every
  // SSA value that carries one of the types.
  loom_verify_module_type_symbol_references(&state);
  diagnostic_status = loom_verify_pending_diagnostic_status(&state);
  if (!iree_status_is_ok(diagnostic_status)) {
    loom_verify_state_deinitialize(&state);
    return diagnostic_status;
  }

  // Walk the module body.
  if (module->body) {
    // Module-level invariant: top-level operations either define a symbol or
    // explicitly declare module-scope ownership.
    if (module->body->block_count > 0) {
      loom_block_t* entry = loom_region_entry_block(module->body);
      const loom_op_t* op = NULL;
      loom_block_for_each_op(entry, op) {
        const loom_op_vtable_t* vtable =
            loom_verify_lookup_vtable(&state, op->kind);
        if (vtable &&
            !iree_any_bit_set(vtable->traits, LOOM_TRAIT_SYMBOL_DEFINE |
                                                  LOOM_TRAIT_MODULE_SCOPE)) {
          iree_string_view_t op_name = loom_op_vtable_name(vtable);
          loom_diagnostic_param_t params[] = {
              loom_param_string(op_name),
          };
          loom_verify_emit_structured(&state, op, LOOM_ERR_STRUCTURE_011,
                                      params, IREE_ARRAYSIZE(params));
          diagnostic_status = loom_verify_pending_diagnostic_status(&state);
          if (!iree_status_is_ok(diagnostic_status)) {
            loom_verify_state_deinitialize(&state);
            return diagnostic_status;
          }
        }
      }
    }

    iree_status_t walk_status =
        loom_verify_region(&state, module->body, /*contract=*/NULL,
                           /*isolated=*/false);
    if (!iree_status_is_ok(walk_status)) {
      loom_verify_state_deinitialize(&state);
      return walk_status;
    }

    // The record plan consumes generated key descriptors and verified string
    // attributes directly. Structural errors suppress this dependent check.
    if (out_result->error_count == 0) {
      diagnostic_status = loom_verify_keyed_module_records(&state);
      if (!iree_status_is_ok(diagnostic_status)) {
        loom_verify_state_deinitialize(&state);
        return diagnostic_status;
      }
    }
  }

  if (out_result->error_count == 0) {
    diagnostic_status = loom_verify_callable_contracts(&state);
    if (!iree_status_is_ok(diagnostic_status)) {
      loom_verify_state_deinitialize(&state);
      return diagnostic_status;
    }
  }

  if (out_result->error_count == 0) {
    diagnostic_status = loom_verify_consumption_check(&state);
    if (!iree_status_is_ok(diagnostic_status)) {
      loom_verify_state_deinitialize(&state);
      return diagnostic_status;
    }
  }

  // Static encoding aliases may be authored without an operation or type use.
  // Diagnose only those malformed records not already attributed during the
  // operation walk.
  loom_verify_remaining_static_encodings(&state);
  diagnostic_status = loom_verify_pending_diagnostic_status(&state);
  if (!iree_status_is_ok(diagnostic_status)) {
    loom_verify_state_deinitialize(&state);
    return diagnostic_status;
  }

  loom_verify_state_deinitialize(&state);
  return iree_ok_status();
}

iree_status_t loom_verify_function(const loom_module_t* module,
                                   loom_func_like_t function,
                                   const loom_verify_options_t* options,
                                   loom_verify_result_t* out_result) {
  return loom_verify_functions(module, &function, 1, options, out_result);
}

iree_status_t loom_verify_functions(const loom_module_t* module,
                                    const loom_func_like_t* functions,
                                    iree_host_size_t function_count,
                                    const loom_verify_options_t* options,
                                    loom_verify_result_t* out_result) {
  if (!module || (!functions && function_count) || !out_result) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "module, functions, and out_result must be non-NULL");
  }
  if (!module->context) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "module has no context (vtables unavailable)");
  }

  loom_verify_state_t state;
  IREE_RETURN_IF_ERROR(
      loom_verify_state_initialize(&state, module, options, out_result));

  iree_status_t verify_status = loom_verify_prepare_static_encodings(&state);
  if (!iree_status_is_ok(verify_status)) {
    loom_verify_state_deinitialize(&state);
    return verify_status;
  }
  verify_status = loom_verify_prepare_available_symbols(&state);
  if (!iree_status_is_ok(verify_status)) {
    loom_verify_state_deinitialize(&state);
    return verify_status;
  }

  for (iree_host_size_t i = 0;
       i < function_count && iree_status_is_ok(verify_status) &&
       !loom_verify_at_error_limit(&state);
       ++i) {
    if (!loom_func_like_isa(functions[i])) {
      verify_status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                       "expected a function handle");
    } else {
      const loom_op_t* op = functions[i].op;
      const loom_op_vtable_t* vtable =
          loom_verify_lookup_vtable(&state, op->kind);
      const struct loom_outcome_source_t* previous = state.outcomes.sources;
      verify_status = loom_verify_op(&state, op, vtable);
      // A module walk roots every marked definition. A partial walk may see
      // only its caller, whose proof also needs those visible dependencies.
      if (iree_status_is_ok(verify_status) && out_result->error_count == 0 &&
          state.outcomes.sources != previous) {
        verify_status = loom_verify_require_error_flow(
            &state, loom_func_like_callee(functions[i]).symbol_id);
      }
    }
  }

  if (iree_status_is_ok(verify_status) && out_result->error_count == 0) {
    verify_status = loom_verify_callable_contracts(&state);
  }
  if (iree_status_is_ok(verify_status) && out_result->error_count == 0) {
    verify_status = loom_verify_consumption_check(&state);
  }
  loom_verify_state_deinitialize(&state);
  return verify_status;
}
