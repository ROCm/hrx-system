// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/ownership_lifetime.h"

#include <inttypes.h>
#include <string.h>

#include "iree/base/internal/math.h"
#include "loom/analysis/liveness.h"
#include "loom/analysis/ownership.h"
#include "loom/analysis/ownership_callable.h"
#include "loom/analysis/ownership_cleanup.h"
#include "loom/analysis/ownership_retirement.h"
#include "loom/analysis/scc.h"
#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ir/context.h"
#include "loom/ir/local_value_domain.h"
#include "loom/ir/module.h"
#include "loom/ops/op_defs.h"
#include "loom/util/cfg_graph.h"

enum {
  LOOM_OWNERSHIP_LIFETIME_ARG_INDEX_NONE = UINT16_MAX,
  LOOM_OWNERSHIP_LIFETIME_SUCCESSOR_INDEX_NONE = UINT16_MAX,
};

typedef struct loom_ownership_lifetime_bitset_t {
  // Dense 64-bit words keyed by function-local value ordinal.
  uint64_t* words;
  // Number of initialized entries in |words|.
  iree_host_size_t word_count;
} loom_ownership_lifetime_bitset_t;

typedef struct loom_ownership_lifetime_state_bits_t {
  // Values that may be observed but do not carry a release obligation.
  loom_ownership_lifetime_bitset_t borrowed;
  // Values that carry an owned-resource release obligation.
  loom_ownership_lifetime_bitset_t owned;
} loom_ownership_lifetime_state_bits_t;

typedef struct loom_ownership_lifetime_block_state_t {
  // Ownership state at block entry after predecessor joins.
  loom_ownership_lifetime_state_bits_t in;
  // Ownership state after interpreting all operations in the block.
  loom_ownership_lifetime_state_bits_t out;
  // True once at least one predecessor initialized |in|.
  bool initialized;
  // True once this block has been transferred at least once.
  bool processed;
  // True while the block index is present in the work queue.
  bool queued;
} loom_ownership_lifetime_block_state_t;

typedef struct loom_ownership_lifetime_state_t {
  // Module whose function body is being checked.
  loom_module_t* module;
  // Module-level summary table and diagnostics sink.
  loom_ownership_lifetime_module_state_t* module_state;
  // Function-like symbol whose body is being checked.
  loom_func_like_t function;
  // Inferred summary for |function|.
  loom_ownership_lifetime_function_summary_t* summary;
  // Caller-owned analysis options.
  const loom_ownership_lifetime_options_t* options;
  // Domain selection and whether cleanup is checked or materialized.
  loom_ownership_lifetime_mode_t mode;
  // Result object receiving diagnostic and traversal counters.
  loom_ownership_lifetime_result_t* result;
  // Function body region being checked.
  const loom_region_t* body;
  // Caller-owned function-local value domain.
  const loom_local_value_domain_t* value_domain;
  // Value IDs indexed by region-local value ordinal.
  const loom_value_id_t* value_ids;
  // Number of initialized local value IDs.
  iree_host_size_t value_count;
  // Function argument index that a local value aliases, or NONE.
  uint16_t* value_origin_args;
  // Pre-transfer argument origins, sized for the largest block argument list.
  uint16_t* edge_origin_args;
  // Number of 64-bit words in local value bitsets.
  iree_host_size_t word_count;
  // Values matched by the active materialization policies.
  loom_ownership_lifetime_bitset_t policy_values;
  // Carriers with last-use cleanup, allocated only when a policy selects one.
  loom_ownership_lifetime_bitset_t last_use_values;
  // Retained liveness and final-use boundaries for this immutable body.
  const loom_liveness_analysis_t* liveness;
  // Per-operation and block-entry deaths over canonical carrier identities.
  loom_ownership_retirement_plan_t retirement;
  // Values produced by ownership-aware results or consumed from owned state.
  loom_ownership_lifetime_bitset_t ever_seen;
  // Per-block live-in bitsets used by materialization, or NULL.
  loom_ownership_lifetime_bitset_t* live_in_by_block;
  // Mutable per-block ownership states in region block order.
  loom_ownership_lifetime_block_state_t* blocks;
  // Work queue of block indices whose entry state changed.
  uint16_t* queue;
  // Index of the next queued block to process.
  iree_host_size_t queue_read;
  // One-past-last queued block index.
  iree_host_size_t queue_write;
  // Allocated capacity of |queue|.
  iree_host_size_t queue_capacity;
  // Materialization actions recorded during the final stable transfer.
  loom_ownership_cleanup_action_t* actions;
  // Number of initialized entries in |actions|.
  iree_host_size_t action_count;
  // Allocated capacity of |actions|.
  iree_host_size_t action_capacity;
  // True when materialization decisions should be appended to |actions|.
  bool record_materialization_actions;
  // True while computing monotone summaries without user diagnostics.
  bool inference;
  // True when user-facing diagnostics should be emitted.
  bool emit_diagnostics;
  // True when traversal counters should be recorded.
  bool count_statistics;
  // True once this run promoted an argument/result summary fact.
  bool summary_changed;
  // True once a consumed argument promotion requires the function to restart.
  bool needs_restart;
  // True once a user-facing ownership diagnostic has been emitted.
  bool failed;
} loom_ownership_lifetime_state_t;

//===----------------------------------------------------------------------===//
// Bitsets
//===----------------------------------------------------------------------===//

static iree_host_size_t loom_ownership_lifetime_word_count(
    iree_host_size_t bit_count) {
  return (bit_count + 63u) / 64u;
}

static iree_status_t loom_ownership_lifetime_bitset_allocate(
    iree_arena_allocator_t* arena, iree_host_size_t word_count,
    loom_ownership_lifetime_bitset_t* out_bitset) {
  out_bitset->word_count = word_count;
  if (word_count == 0) {
    out_bitset->words = NULL;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, word_count,
                                                 sizeof(*out_bitset->words),
                                                 (void**)&out_bitset->words));
  memset(out_bitset->words, 0, word_count * sizeof(*out_bitset->words));
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_state_bits_allocate(
    iree_arena_allocator_t* arena, iree_host_size_t word_count,
    loom_ownership_lifetime_state_bits_t* out_state) {
  IREE_RETURN_IF_ERROR(loom_ownership_lifetime_bitset_allocate(
      arena, word_count, &out_state->borrowed));
  return loom_ownership_lifetime_bitset_allocate(arena, word_count,
                                                 &out_state->owned);
}

static void loom_ownership_lifetime_bitset_copy(
    loom_ownership_lifetime_bitset_t target,
    loom_ownership_lifetime_bitset_t source) {
  IREE_ASSERT(target.word_count == source.word_count);
  if (target.word_count == 0) {
    return;
  }
  memcpy(target.words, source.words, target.word_count * sizeof(*target.words));
}

static bool loom_ownership_lifetime_bitset_test(
    loom_ownership_lifetime_bitset_t bitset,
    loom_value_ordinal_t value_ordinal) {
  iree_host_size_t word_index = value_ordinal / 64u;
  IREE_ASSERT(word_index < bitset.word_count);
  uint64_t mask = UINT64_C(1) << (value_ordinal % 64u);
  return (bitset.words[word_index] & mask) != 0;
}

static bool loom_ownership_lifetime_bitset_set(
    loom_ownership_lifetime_bitset_t bitset,
    loom_value_ordinal_t value_ordinal) {
  iree_host_size_t word_index = value_ordinal / 64u;
  IREE_ASSERT(word_index < bitset.word_count);
  uint64_t mask = UINT64_C(1) << (value_ordinal % 64u);
  uint64_t old_word = bitset.words[word_index];
  bitset.words[word_index] = old_word | mask;
  return old_word != bitset.words[word_index];
}

static bool loom_ownership_lifetime_bitset_reset(
    loom_ownership_lifetime_bitset_t bitset,
    loom_value_ordinal_t value_ordinal) {
  iree_host_size_t word_index = value_ordinal / 64u;
  IREE_ASSERT(word_index < bitset.word_count);
  uint64_t mask = UINT64_C(1) << (value_ordinal % 64u);
  uint64_t old_word = bitset.words[word_index];
  bitset.words[word_index] = old_word & ~mask;
  return old_word != bitset.words[word_index];
}

static iree_status_t loom_ownership_lifetime_initialize_policy_values(
    loom_ownership_lifetime_state_t* state, iree_arena_allocator_t* arena) {
  if (state->mode == LOOM_OWNERSHIP_LIFETIME_ANALYZE) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_ownership_lifetime_bitset_allocate(
      arena, state->word_count, &state->policy_values));
  for (iree_host_size_t i = 0; i < state->value_count; ++i) {
    const loom_value_id_t value_id = state->value_ids[i];
    for (iree_host_size_t j = 0; j < state->options->policy_count; ++j) {
      const loom_ownership_lifetime_policy_t* policy =
          &state->options->policies[j];
      if (loom_ownership_value_matches(state->module, &policy->family,
                                       value_id)) {
        loom_ownership_lifetime_bitset_set(state->policy_values,
                                           (loom_value_ordinal_t)i);
        if (iree_any_bit_set(policy->flags,
                             LOOM_OWNERSHIP_LIFETIME_POLICY_LAST_USE)) {
          if (!state->last_use_values.words) {
            IREE_RETURN_IF_ERROR(loom_ownership_lifetime_bitset_allocate(
                arena, state->word_count, &state->last_use_values));
          }
          const loom_value_ordinal_t owner =
              state->summary->alias_owners ? state->summary->alias_owners[i]
                                           : (loom_value_ordinal_t)i;
          loom_ownership_lifetime_bitset_set(state->last_use_values, owner);
        }
        break;
      }
    }
  }
  return iree_ok_status();
}

static bool loom_ownership_lifetime_state_bits_equal(
    loom_ownership_lifetime_state_bits_t lhs,
    loom_ownership_lifetime_state_bits_t rhs) {
  IREE_ASSERT(lhs.borrowed.word_count == rhs.borrowed.word_count);
  IREE_ASSERT(lhs.owned.word_count == rhs.owned.word_count);
  for (iree_host_size_t i = 0; i < lhs.owned.word_count; ++i) {
    if (lhs.owned.words[i] != rhs.owned.words[i]) {
      return false;
    }
    if (lhs.borrowed.words[i] != rhs.borrowed.words[i]) {
      return false;
    }
  }
  return true;
}

static void loom_ownership_lifetime_state_bits_copy(
    loom_ownership_lifetime_state_bits_t target,
    loom_ownership_lifetime_state_bits_t source) {
  loom_ownership_lifetime_bitset_copy(target.borrowed, source.borrowed);
  loom_ownership_lifetime_bitset_copy(target.owned, source.owned);
}

static loom_ownership_lifetime_value_state_t
loom_ownership_lifetime_state_bits_get(
    loom_ownership_lifetime_state_bits_t state,
    loom_value_ordinal_t value_ordinal) {
  if (loom_ownership_lifetime_bitset_test(state.owned, value_ordinal)) {
    return LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED;
  }
  if (loom_ownership_lifetime_bitset_test(state.borrowed, value_ordinal)) {
    return LOOM_OWNERSHIP_LIFETIME_VALUE_BORROWED;
  }
  return LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN;
}

static void loom_ownership_lifetime_state_bits_set(
    loom_ownership_lifetime_state_bits_t state,
    loom_value_ordinal_t value_ordinal,
    loom_ownership_lifetime_value_state_t value_state) {
  switch (value_state) {
    case LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN:
      loom_ownership_lifetime_bitset_reset(state.owned, value_ordinal);
      loom_ownership_lifetime_bitset_reset(state.borrowed, value_ordinal);
      return;
    case LOOM_OWNERSHIP_LIFETIME_VALUE_BORROWED:
      loom_ownership_lifetime_bitset_reset(state.owned, value_ordinal);
      loom_ownership_lifetime_bitset_set(state.borrowed, value_ordinal);
      return;
    case LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED:
      loom_ownership_lifetime_bitset_reset(state.borrowed, value_ordinal);
      loom_ownership_lifetime_bitset_set(state.owned, value_ordinal);
      return;
  }
}

static bool loom_ownership_lifetime_bitset_find_first(
    loom_ownership_lifetime_bitset_t bitset,
    loom_value_ordinal_t* out_value_ordinal) {
  for (iree_host_size_t word_index = 0; word_index < bitset.word_count;
       ++word_index) {
    uint64_t bits = bitset.words[word_index];
    if (bits == 0) {
      continue;
    }
    uint32_t bit_index = iree_math_count_trailing_zeros_u64(bits);
    *out_value_ordinal = (loom_value_ordinal_t)(word_index * 64u + bit_index);
    return true;
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Diagnostics
//===----------------------------------------------------------------------===//

static iree_string_view_t loom_ownership_lifetime_phase_name(
    const loom_ownership_lifetime_state_t* state) {
  if (!iree_string_view_is_empty(state->options->phase_name)) {
    return state->options->phase_name;
  }
  return IREE_SV("ownership-lifetime");
}

static iree_string_view_t loom_ownership_lifetime_op_name(
    const loom_ownership_lifetime_state_t* state, const loom_op_t* op) {
  const loom_op_vtable_t* vtable = loom_op_vtable(state->module, op);
  return vtable ? loom_op_vtable_name(vtable) : IREE_SV("<unknown>");
}

static iree_string_view_t loom_ownership_lifetime_value_name(
    const loom_ownership_lifetime_state_t* state, loom_value_id_t value_id) {
  if (value_id == LOOM_VALUE_ID_INVALID ||
      value_id >= state->module->values.count) {
    return IREE_SV("<unnamed>");
  }
  const loom_value_t* value = loom_module_value(state->module, value_id);
  if (value->name_id != LOOM_STRING_ID_INVALID &&
      value->name_id < state->module->strings.count) {
    return loom_string_table_get(&state->module->strings, value->name_id);
  }
  return IREE_SV("<unnamed>");
}

static iree_string_view_t loom_ownership_lifetime_value_state_name(
    loom_ownership_lifetime_value_state_t value_state, bool ever_seen) {
  switch (value_state) {
    case LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN:
      return ever_seen ? IREE_SV("not-owned") : IREE_SV("untracked");
    case LOOM_OWNERSHIP_LIFETIME_VALUE_BORROWED:
      return IREE_SV("borrowed");
    case LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED:
      return IREE_SV("owned");
  }
  return IREE_SV("unknown");
}

static iree_string_view_t loom_ownership_lifetime_operand_effect_name(
    loom_operand_ownership_effect_t effect) {
  switch (effect) {
    case LOOM_OPERAND_OWNERSHIP_BORROW:
      return IREE_SV("borrow");
    case LOOM_OPERAND_OWNERSHIP_CONSUME:
      return IREE_SV("consume");
    case LOOM_OPERAND_OWNERSHIP_RETAIN:
      return IREE_SV("retain");
    case LOOM_OPERAND_OWNERSHIP_COPY:
      return IREE_SV("copy");
    case LOOM_OPERAND_OWNERSHIP_RELEASE:
      return IREE_SV("release");
    case LOOM_OPERAND_OWNERSHIP_DISCARD:
      return IREE_SV("discard");
    case LOOM_OPERAND_OWNERSHIP_ESCAPE:
      return IREE_SV("escape");
    case LOOM_OPERAND_OWNERSHIP_MOVE:
      return IREE_SV("move");
    case LOOM_OPERAND_OWNERSHIP_NONE:
      return IREE_SV("none");
  }
  return IREE_SV("unknown");
}

static iree_status_t loom_ownership_lifetime_emit(
    loom_ownership_lifetime_state_t* state, const loom_op_t* op,
    const loom_error_def_t* error, const loom_diagnostic_param_t* params,
    iree_host_size_t param_count) {
  if (!state->emit_diagnostics) {
    if (state->summary) {
      state->summary->needs_diagnostic_rerun = true;
    }
    return iree_ok_status();
  }
  state->failed = true;
  ++state->result->error_count;
  loom_diagnostic_emission_t emission = {
      .op = op,
      .error = error,
      .params = params,
      .param_count = param_count,
  };
  return iree_diagnostic_emit(state->options->emitter, &emission);
}

static iree_status_t loom_ownership_lifetime_emit_use_after_consume(
    loom_ownership_lifetime_state_t* state, const loom_op_t* op,
    uint16_t operand_index, loom_value_id_t value_id) {
  loom_diagnostic_field_ref_t operand_ref =
      loom_diagnostic_field_ref(LOOM_DIAGNOSTIC_FIELD_OPERAND, operand_index);
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_ownership_lifetime_phase_name(state)),
      loom_param_with_field_ref(
          loom_param_string(
              loom_ownership_lifetime_value_name(state, value_id)),
          operand_ref),
      loom_param_string(loom_ownership_lifetime_op_name(state, op)),
  };
  return loom_ownership_lifetime_emit(state, op, LOOM_ERR_DOMINANCE_012, params,
                                      IREE_ARRAYSIZE(params));
}

static iree_status_t loom_ownership_lifetime_emit_requires_owned(
    loom_ownership_lifetime_state_t* state, const loom_op_t* op,
    uint16_t operand_index, loom_value_id_t value_id,
    loom_operand_ownership_effect_t effect,
    loom_ownership_lifetime_value_state_t value_state, bool ever_seen) {
  loom_diagnostic_field_ref_t operand_ref =
      loom_diagnostic_field_ref(LOOM_DIAGNOSTIC_FIELD_OPERAND, operand_index);
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_ownership_lifetime_phase_name(state)),
      loom_param_string(loom_ownership_lifetime_op_name(state, op)),
      loom_param_with_field_ref(
          loom_param_string(
              loom_ownership_lifetime_value_name(state, value_id)),
          operand_ref),
      loom_param_string(loom_ownership_lifetime_operand_effect_name(effect)),
      loom_param_string(
          loom_ownership_lifetime_value_state_name(value_state, ever_seen)),
  };
  return loom_ownership_lifetime_emit(state, op, LOOM_ERR_DOMINANCE_013, params,
                                      IREE_ARRAYSIZE(params));
}

static iree_status_t loom_ownership_lifetime_emit_leak(
    loom_ownership_lifetime_state_t* state, const loom_op_t* op,
    loom_value_id_t value_id) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_ownership_lifetime_phase_name(state)),
      loom_param_string(loom_ownership_lifetime_value_name(state, value_id)),
  };
  return loom_ownership_lifetime_emit(state, op, LOOM_ERR_DOMINANCE_014, params,
                                      IREE_ARRAYSIZE(params));
}

static iree_status_t loom_ownership_lifetime_emit_join_mismatch(
    loom_ownership_lifetime_state_t* state, const loom_op_t* terminator,
    loom_value_id_t value_id,
    loom_ownership_lifetime_value_state_t current_state,
    loom_ownership_lifetime_value_state_t incoming_state) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(loom_ownership_lifetime_phase_name(state)),
      loom_param_string(loom_ownership_lifetime_value_name(state, value_id)),
      loom_param_string(
          loom_ownership_lifetime_value_state_name(current_state, true)),
      loom_param_string(
          loom_ownership_lifetime_value_state_name(incoming_state, true)),
  };
  return loom_ownership_lifetime_emit(state, terminator, LOOM_ERR_DOMINANCE_015,
                                      params, IREE_ARRAYSIZE(params));
}

//===----------------------------------------------------------------------===//
// State mutation
//===----------------------------------------------------------------------===//

static loom_value_ordinal_t loom_ownership_lifetime_try_ordinal(
    const loom_ownership_lifetime_state_t* state, loom_value_id_t value_id) {
  if (value_id == LOOM_VALUE_ID_INVALID ||
      value_id >= state->module->values.count) {
    return LOOM_VALUE_ORDINAL_INVALID;
  }
  loom_value_ordinal_t value_ordinal =
      loom_local_value_domain_try_ordinal(state->value_domain, value_id);
  if (value_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
    return value_ordinal;
  }
  if (state->summary->alias_owners) {
    value_ordinal = state->summary->alias_owners[value_ordinal];
  }
  if (state->mode == LOOM_OWNERSHIP_LIFETIME_ANALYZE) {
    return value_ordinal;
  }
  return loom_ownership_lifetime_bitset_test(state->policy_values,
                                             value_ordinal)
             ? value_ordinal
             : LOOM_VALUE_ORDINAL_INVALID;
}

static bool loom_ownership_lifetime_value_ever_seen(
    const loom_ownership_lifetime_state_t* state,
    loom_value_ordinal_t value_ordinal) {
  return loom_ownership_lifetime_bitset_test(state->ever_seen, value_ordinal);
}

static void loom_ownership_lifetime_mark_ever_seen(
    loom_ownership_lifetime_state_t* state,
    loom_value_ordinal_t value_ordinal) {
  loom_ownership_lifetime_bitset_set(state->ever_seen, value_ordinal);
}

static uint16_t loom_ownership_lifetime_origin_arg(
    const loom_ownership_lifetime_state_t* state,
    loom_value_ordinal_t value_ordinal) {
  if (!state->value_origin_args || value_ordinal >= state->value_count) {
    return LOOM_OWNERSHIP_LIFETIME_ARG_INDEX_NONE;
  }
  return state->value_origin_args[value_ordinal];
}

static void loom_ownership_lifetime_set_origin_arg(
    loom_ownership_lifetime_state_t* state, loom_value_ordinal_t value_ordinal,
    uint16_t arg_index) {
  if (state->value_origin_args && value_ordinal < state->value_count) {
    state->value_origin_args[value_ordinal] = arg_index;
  }
}

static bool loom_ownership_lifetime_value_live_in_block(
    const loom_ownership_lifetime_state_t* state, uint16_t block_index,
    loom_value_ordinal_t value_ordinal) {
  if (!state->live_in_by_block || block_index >= state->body->block_count ||
      value_ordinal >= state->value_count) {
    return false;
  }
  return loom_ownership_lifetime_bitset_test(
      state->live_in_by_block[block_index], value_ordinal);
}

//===----------------------------------------------------------------------===//
// Materialization policy
//===----------------------------------------------------------------------===//

static bool loom_ownership_lifetime_plans_cleanup(
    const loom_ownership_lifetime_state_t* state) {
  return state->mode != LOOM_OWNERSHIP_LIFETIME_ANALYZE && !state->inference;
}

static const loom_ownership_lifetime_policy_t*
loom_ownership_lifetime_find_policy(
    const loom_ownership_lifetime_state_t* state, loom_value_id_t value_id,
    uint16_t* out_policy_index) {
  const loom_ownership_lifetime_options_t* options = state->options;
  for (iree_host_size_t i = 0; i < options->policy_count; ++i) {
    if (loom_ownership_value_matches(state->module,
                                     &options->policies[i].family, value_id)) {
      *out_policy_index = (uint16_t)i;
      return &options->policies[i];
    }
  }
  return NULL;
}

static iree_status_t loom_ownership_lifetime_append_action(
    loom_ownership_lifetime_state_t* state,
    const loom_ownership_cleanup_action_t* action) {
  if (!state->record_materialization_actions) {
    return iree_ok_status();
  }
  if (state->action_count >= state->action_capacity) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        state->options->arena, state->action_count, state->action_count + 1,
        sizeof(*state->actions), &state->action_capacity,
        (void**)&state->actions));
  }
  state->actions[state->action_count++] = *action;
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_record_release(
    loom_ownership_lifetime_state_t* state, loom_block_t* block,
    loom_op_t* before_op, loom_op_t* terminator, uint16_t successor_index,
    loom_value_id_t value_id, loom_location_id_t location) {
  uint16_t policy_index = 0;
  const loom_ownership_lifetime_policy_t* policy =
      loom_ownership_lifetime_find_policy(state, value_id, &policy_index);
  if (!policy) {
    const loom_op_t* diagnostic_op =
        before_op ? before_op : (terminator ? terminator : state->function.op);
    return loom_ownership_lifetime_emit_leak(state, diagnostic_op, value_id);
  }
  if (!policy->build_release) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "resource lifetime policy '%.*s' does not provide release "
        "materialization",
        (int)policy->family.name.size, policy->family.name.data);
  }
  loom_ownership_cleanup_action_t action = {
      .block = block,
      .before_op = before_op,
      .terminator = terminator,
      .successor_index = successor_index,
      .value_id = value_id,
      .policy_index = policy_index,
      .location = location,
  };
  return loom_ownership_lifetime_append_action(state, &action);
}

static iree_status_t loom_ownership_lifetime_end_owned_value(
    loom_ownership_lifetime_state_t* state,
    loom_ownership_lifetime_state_bits_t bits, loom_block_t* block,
    loom_op_t* before_op, loom_op_t* terminator, uint16_t successor_index,
    loom_value_ordinal_t value_ordinal, loom_location_id_t location) {
  if (value_ordinal >= state->value_count) {
    return iree_ok_status();
  }
  loom_value_id_t value_id = state->value_ids[value_ordinal];
  uint16_t policy_index = 0;
  const loom_ownership_lifetime_policy_t* policy =
      loom_ownership_lifetime_find_policy(state, value_id, &policy_index);
  if (!state->inference && state->mode == LOOM_OWNERSHIP_LIFETIME_MATERIALIZE &&
      policy && policy->build_release) {
    IREE_RETURN_IF_ERROR(loom_ownership_lifetime_record_release(
        state, block, before_op, terminator, successor_index, value_id,
        location));
  } else {
    const loom_op_t* diagnostic_op =
        before_op ? before_op : (terminator ? terminator : state->function.op);
    if (policy && iree_any_bit_set(policy->flags,
                                   LOOM_OWNERSHIP_LIFETIME_POLICY_LAST_USE)) {
      const loom_diagnostic_param_t params[] = {
          loom_param_string(loom_ownership_lifetime_phase_name(state)),
          loom_param_string(
              loom_ownership_lifetime_value_name(state, value_id)),
      };
      IREE_RETURN_IF_ERROR(loom_ownership_lifetime_emit(
          state, diagnostic_op, LOOM_ERR_DOMINANCE_020, params,
          IREE_ARRAYSIZE(params)));
    } else {
      IREE_RETURN_IF_ERROR(
          loom_ownership_lifetime_emit_leak(state, diagnostic_op, value_id));
    }
  }
  if (!state->failed) {
    loom_ownership_lifetime_state_bits_set(
        bits, value_ordinal, LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN);
    loom_ownership_lifetime_mark_ever_seen(state, value_ordinal);
  }
  return iree_ok_status();
}

// Applies retained deaths after effects, so an explicit move/release already
// ended its carrier. Borrowed ABI values may still hold acquired protection.
static iree_status_t loom_ownership_lifetime_retire(
    loom_ownership_lifetime_state_t* state,
    loom_ownership_lifetime_state_bits_t bits, uint32_t head,
    const loom_block_t* block, const loom_op_t* before_op) {
  while (head != UINT32_MAX) {
    const loom_ownership_retirement_entry_t* entry =
        &state->retirement.entries[head];
    if (entry->transferred) {
      loom_ownership_lifetime_state_bits_set(
          bits, entry->ordinal, LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN);
      loom_ownership_lifetime_mark_ever_seen(state, entry->ordinal);
    } else if (loom_ownership_lifetime_state_bits_get(bits, entry->ordinal) !=
               LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN) {
      IREE_RETURN_IF_ERROR(loom_ownership_lifetime_end_owned_value(
          state, bits, (loom_block_t*)block, (loom_op_t*)before_op, NULL,
          LOOM_OWNERSHIP_LIFETIME_SUCCESSOR_INDEX_NONE, entry->ordinal,
          before_op ? before_op->location : state->function.op->location));
    }
    head = entry->next;
  }
  return iree_ok_status();
}

static bool loom_ownership_lifetime_has_last_use(
    const loom_ownership_lifetime_state_t* state,
    loom_value_ordinal_t ordinal) {
  return state->last_use_values.words &&
         loom_ownership_lifetime_bitset_test(state->last_use_values, ordinal);
}

static bool loom_ownership_lifetime_promote_arg_consumed(
    loom_ownership_lifetime_state_t* state, uint16_t arg_index) {
  if (!state->inference || !state->summary ||
      arg_index >= state->summary->arg_count ||
      state->summary->arg_consumed[arg_index]) {
    return false;
  }
  state->summary->arg_consumed[arg_index] = true;
  state->summary->transfers_ownership = true;
  state->summary_changed = true;
  state->needs_restart = true;
  return true;
}

static iree_status_t loom_ownership_lifetime_merge_summary_result(
    loom_ownership_lifetime_state_t* state, const loom_op_t* op,
    uint16_t result_index, loom_value_id_t value_id,
    loom_ownership_lifetime_value_state_t incoming_state) {
  if (!state->summary || result_index >= state->summary->result_count ||
      incoming_state == LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN) {
    return iree_ok_status();
  }

  loom_ownership_lifetime_value_state_t current_state =
      state->summary->result_states[result_index];
  if (current_state == incoming_state) {
    return iree_ok_status();
  }
  if (current_state == LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN ||
      (state->inference &&
       current_state == LOOM_OWNERSHIP_LIFETIME_VALUE_BORROWED &&
       incoming_state == LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED)) {
    state->summary->result_states[result_index] = incoming_state;
    state->summary->transfers_ownership |=
        incoming_state == LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED;
    state->summary_changed = true;
    return iree_ok_status();
  }
  if (state->inference &&
      current_state == LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED &&
      incoming_state == LOOM_OWNERSHIP_LIFETIME_VALUE_BORROWED) {
    return iree_ok_status();
  }
  return loom_ownership_lifetime_emit_join_mismatch(
      state, op, value_id, current_state, incoming_state);
}

static iree_status_t loom_ownership_lifetime_apply_borrow(
    loom_ownership_lifetime_state_t* state,
    loom_ownership_lifetime_state_bits_t bits, const loom_op_t* op,
    const loom_ownership_operand_effect_t* effect) {
  loom_value_ordinal_t value_ordinal =
      loom_ownership_lifetime_try_ordinal(state, effect->value_id);
  if (value_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
    return iree_ok_status();
  }
  loom_ownership_lifetime_value_state_t value_state =
      loom_ownership_lifetime_state_bits_get(bits, value_ordinal);
  bool ever_seen =
      loom_ownership_lifetime_value_ever_seen(state, value_ordinal);
  if (value_state == LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN && ever_seen) {
    return loom_ownership_lifetime_emit_use_after_consume(
        state, op, effect->operand_index, effect->value_id);
  }
  if (value_state == LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN &&
      state->inference &&
      loom_ownership_lifetime_origin_arg(state, value_ordinal) ==
          LOOM_OWNERSHIP_LIFETIME_ARG_INDEX_NONE) {
    return iree_ok_status();
  }
  if (value_state == LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN) {
    loom_ownership_lifetime_state_bits_set(
        bits, value_ordinal, LOOM_OWNERSHIP_LIFETIME_VALUE_BORROWED);
  }
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_apply_owned_consume(
    loom_ownership_lifetime_state_t* state,
    loom_ownership_lifetime_state_bits_t bits, const loom_op_t* op,
    const loom_ownership_operand_effect_t* effect) {
  loom_value_ordinal_t value_ordinal =
      loom_ownership_lifetime_try_ordinal(state, effect->value_id);
  if (value_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
    return iree_ok_status();
  }
  loom_ownership_lifetime_value_state_t value_state =
      loom_ownership_lifetime_state_bits_get(bits, value_ordinal);
  bool ever_seen =
      loom_ownership_lifetime_value_ever_seen(state, value_ordinal);
  if (value_state != LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED) {
    uint16_t arg_index =
        loom_ownership_lifetime_origin_arg(state, value_ordinal);
    if (loom_ownership_lifetime_promote_arg_consumed(state, arg_index)) {
      return iree_ok_status();
    }
    return loom_ownership_lifetime_emit_requires_owned(
        state, op, effect->operand_index, effect->value_id, effect->effect,
        value_state, ever_seen);
  }
  loom_ownership_lifetime_state_bits_set(bits, value_ordinal,
                                         LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN);
  loom_ownership_lifetime_mark_ever_seen(state, value_ordinal);
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_apply_operand_effect(
    loom_ownership_lifetime_state_t* state,
    loom_ownership_lifetime_state_bits_t bits, const loom_op_t* op,
    const loom_ownership_operand_effect_t* effect) {
  if (state->count_statistics) {
    ++state->result->effects_checked;
  }
  switch (effect->effect) {
    case LOOM_OPERAND_OWNERSHIP_BORROW:
    case LOOM_OPERAND_OWNERSHIP_RETAIN:
    case LOOM_OPERAND_OWNERSHIP_COPY:
      return loom_ownership_lifetime_apply_borrow(state, bits, op, effect);
    case LOOM_OPERAND_OWNERSHIP_CONSUME:
    case LOOM_OPERAND_OWNERSHIP_RELEASE:
    case LOOM_OPERAND_OWNERSHIP_DISCARD:
    case LOOM_OPERAND_OWNERSHIP_ESCAPE:
      return loom_ownership_lifetime_apply_owned_consume(state, bits, op,
                                                         effect);
    case LOOM_OPERAND_OWNERSHIP_MOVE: {
      const loom_value_ordinal_t ordinal =
          loom_ownership_lifetime_try_ordinal(state, effect->value_id);
      if (ordinal == LOOM_VALUE_ORDINAL_INVALID) {
        return iree_ok_status();
      }
      if (loom_ownership_lifetime_state_bits_get(bits, ordinal) ==
              LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN &&
          loom_ownership_lifetime_value_ever_seen(state, ordinal)) {
        return loom_ownership_lifetime_emit_use_after_consume(
            state, op, effect->operand_index, effect->value_id);
      }
      loom_ownership_lifetime_state_bits_set(
          bits, ordinal, LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN);
      loom_ownership_lifetime_mark_ever_seen(state, ordinal);
      return iree_ok_status();
    }
    case LOOM_OPERAND_OWNERSHIP_NONE:
      return iree_ok_status();
  }
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_apply_source_state_result(
    loom_ownership_lifetime_state_t* state,
    loom_ownership_lifetime_state_bits_t bits, const loom_op_t* op,
    const loom_ownership_result_effect_t* effect) {
  if (effect->source_operand_index == LOOM_OWNERSHIP_SOURCE_OPERAND_NONE ||
      effect->source_operand_index >= op->operand_count) {
    return iree_ok_status();
  }
  const loom_value_id_t source_value_id =
      loom_op_const_operands(op)[effect->source_operand_index];
  loom_value_ordinal_t source_ordinal =
      loom_ownership_lifetime_try_ordinal(state, source_value_id);
  loom_value_ordinal_t result_ordinal =
      loom_ownership_lifetime_try_ordinal(state, effect->value_id);
  if (source_ordinal == LOOM_VALUE_ORDINAL_INVALID ||
      result_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
    return iree_ok_status();
  }
  loom_ownership_lifetime_value_state_t source_state =
      loom_ownership_lifetime_state_bits_get(bits, source_ordinal);
  bool source_seen =
      loom_ownership_lifetime_value_ever_seen(state, source_ordinal);
  if (source_state == LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN && source_seen) {
    return loom_ownership_lifetime_emit_use_after_consume(
        state, op, effect->source_operand_index, source_value_id);
  }
  const bool copies_source = effect->effect == LOOM_RESULT_OWNERSHIP_COPIED;
  if (!copies_source) {
    loom_ownership_lifetime_state_bits_set(
        bits, source_ordinal, LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN);
  }
  loom_ownership_lifetime_state_bits_set(bits, result_ordinal, source_state);
  loom_ownership_lifetime_set_origin_arg(
      state, result_ordinal,
      copies_source && source_state == LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED
          ? LOOM_OWNERSHIP_LIFETIME_ARG_INDEX_NONE
          : loom_ownership_lifetime_origin_arg(state, source_ordinal));
  if (source_state != LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN) {
    loom_ownership_lifetime_mark_ever_seen(state, source_ordinal);
    loom_ownership_lifetime_mark_ever_seen(state, result_ordinal);
  }
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_apply_result_effect(
    loom_ownership_lifetime_state_t* state,
    loom_ownership_lifetime_state_bits_t bits, const loom_op_t* op,
    const loom_ownership_result_effect_t* effect) {
  if (state->count_statistics) {
    ++state->result->effects_checked;
  }
  loom_value_ordinal_t value_ordinal =
      loom_ownership_lifetime_try_ordinal(state, effect->value_id);
  if (value_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
    return iree_ok_status();
  }
  switch (effect->effect) {
    case LOOM_RESULT_OWNERSHIP_FRESH:
    case LOOM_RESULT_OWNERSHIP_RETAINED:
      loom_ownership_lifetime_state_bits_set(
          bits, value_ordinal, LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED);
      loom_ownership_lifetime_mark_ever_seen(state, value_ordinal);
      loom_ownership_lifetime_set_origin_arg(
          state, value_ordinal, LOOM_OWNERSHIP_LIFETIME_ARG_INDEX_NONE);
      return iree_ok_status();
    case LOOM_RESULT_OWNERSHIP_BORROWED:
    case LOOM_RESULT_OWNERSHIP_ALIAS:
      loom_ownership_lifetime_state_bits_set(
          bits, value_ordinal, LOOM_OWNERSHIP_LIFETIME_VALUE_BORROWED);
      loom_ownership_lifetime_mark_ever_seen(state, value_ordinal);
      loom_ownership_lifetime_set_origin_arg(
          state, value_ordinal, LOOM_OWNERSHIP_LIFETIME_ARG_INDEX_NONE);
      return iree_ok_status();
    case LOOM_RESULT_OWNERSHIP_TIED:
    case LOOM_RESULT_OWNERSHIP_MOVED:
    case LOOM_RESULT_OWNERSHIP_COPIED:
      return loom_ownership_lifetime_apply_source_state_result(state, bits, op,
                                                               effect);
    case LOOM_RESULT_OWNERSHIP_NONE:
      return iree_ok_status();
  }
  return iree_ok_status();
}

static loom_ownership_lifetime_function_summary_t*
loom_ownership_lifetime_callee_summary(loom_ownership_lifetime_state_t* state,
                                       loom_call_like_t call) {
  loom_symbol_ref_t callee_ref = loom_call_like_callee(call);
  if (!loom_symbol_ref_is_valid(callee_ref) || callee_ref.module_id != 0 ||
      callee_ref.symbol_id >= state->module_state->summary_count) {
    return NULL;
  }
  return &state->module_state->summaries[callee_ref.symbol_id];
}

static loom_ownership_lifetime_value_state_t
loom_ownership_lifetime_call_result_state(
    const loom_ownership_lifetime_state_t* state,
    const loom_ownership_lifetime_function_summary_t* summary,
    uint16_t result_index) {
  if (!summary || result_index >= summary->result_count) {
    return LOOM_OWNERSHIP_LIFETIME_VALUE_BORROWED;
  }
  loom_ownership_lifetime_value_state_t result_state =
      summary->result_states[result_index];
  if (result_state == LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN &&
      !state->inference) {
    return LOOM_OWNERSHIP_LIFETIME_VALUE_BORROWED;
  }
  return result_state;
}

static iree_status_t loom_ownership_lifetime_transfer_call(
    loom_ownership_lifetime_state_t* state,
    loom_ownership_lifetime_state_bits_t bits, const loom_op_t* op,
    loom_call_like_t call) {
  loom_ownership_lifetime_function_summary_t* summary =
      loom_ownership_lifetime_callee_summary(state, call);
  loom_value_slice_t operands = loom_call_like_operands(call);
  uint16_t operand_offset = loom_call_like_operand_offset(call);
  for (uint16_t i = 0;
       i < operands.count && !state->failed && !state->needs_restart; ++i) {
    loom_operand_ownership_effect_t effect_kind =
        summary && i < summary->arg_count && summary->arg_consumed[i]
            ? LOOM_OPERAND_OWNERSHIP_CONSUME
            : LOOM_OPERAND_OWNERSHIP_BORROW;
    loom_ownership_operand_effect_t effect = {
        .operand_index = (uint16_t)(operand_offset + i),
        .value_id = operands.values[i],
        .effect = effect_kind,
    };
    IREE_RETURN_IF_ERROR(
        loom_ownership_lifetime_apply_operand_effect(state, bits, op, &effect));
  }

  loom_value_slice_t results = loom_call_like_results(call);
  for (uint16_t i = 0; i < results.count && !state->failed; ++i) {
    if (state->count_statistics) {
      ++state->result->effects_checked;
    }
    loom_value_ordinal_t value_ordinal =
        loom_ownership_lifetime_try_ordinal(state, results.values[i]);
    if (value_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
      continue;
    }
    loom_ownership_lifetime_value_state_t result_state =
        loom_ownership_lifetime_call_result_state(state, summary, i);
    if (result_state == LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN) {
      continue;
    }
    loom_ownership_lifetime_state_bits_set(bits, value_ordinal, result_state);
    loom_ownership_lifetime_mark_ever_seen(state, value_ordinal);
    loom_ownership_lifetime_set_origin_arg(
        state, value_ordinal, LOOM_OWNERSHIP_LIFETIME_ARG_INDEX_NONE);
  }
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_transfer_return(
    loom_ownership_lifetime_state_t* state,
    loom_ownership_lifetime_state_bits_t bits, const loom_op_t* op) {
  const loom_value_id_t* operands = loom_op_const_operands(op);
  iree_host_size_t count = 0;
  if (state->summary) {
    count = op->operand_count < state->summary->result_count
                ? op->operand_count
                : state->summary->result_count;
  }
  for (iree_host_size_t i = 0; i < count && !state->failed; ++i) {
    if (state->count_statistics) {
      ++state->result->effects_checked;
    }
    loom_value_ordinal_t value_ordinal =
        loom_ownership_lifetime_try_ordinal(state, operands[i]);
    if (value_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
      continue;
    }
    loom_ownership_lifetime_value_state_t value_state =
        loom_ownership_lifetime_state_bits_get(bits, value_ordinal);
    bool ever_seen =
        loom_ownership_lifetime_value_ever_seen(state, value_ordinal);
    if (value_state == LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN && ever_seen) {
      return loom_ownership_lifetime_emit_use_after_consume(
          state, op, (uint16_t)i, operands[i]);
    }
    if (value_state == LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN &&
        state->inference &&
        loom_ownership_lifetime_origin_arg(state, value_ordinal) ==
            LOOM_OWNERSHIP_LIFETIME_ARG_INDEX_NONE) {
      continue;
    }

    loom_ownership_lifetime_value_state_t result_state =
        value_state == LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED
            ? LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED
            : LOOM_OWNERSHIP_LIFETIME_VALUE_BORROWED;
    IREE_RETURN_IF_ERROR(loom_ownership_lifetime_merge_summary_result(
        state, op, (uint16_t)i, operands[i], result_state));
    if (value_state == LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED ||
        loom_ownership_lifetime_has_last_use(state, value_ordinal)) {
      loom_ownership_lifetime_state_bits_set(
          bits, value_ordinal, LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN);
      loom_ownership_lifetime_mark_ever_seen(state, value_ordinal);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_transfer_op(
    loom_ownership_lifetime_state_t* state,
    loom_ownership_lifetime_state_bits_t bits, const loom_op_t* op) {
  if (op->kind == state->summary->function.vtable->return_terminator &&
      op->parent_block->parent_region == state->body) {
    return loom_ownership_lifetime_transfer_return(state, bits, op);
  }
  loom_call_like_t call = loom_call_like_cast(state->module, (loom_op_t*)op);
  if (loom_call_like_isa(call) &&
      loom_call_like_kind_is_runtime(loom_call_like_kind(call))) {
    return loom_ownership_lifetime_transfer_call(state, bits, op, call);
  }
  for (uint16_t i = 0; i < op->operand_count && !state->failed; ++i) {
    loom_ownership_operand_effect_t effect = {0};
    if (!loom_ownership_operand_effect_at(
            state->module, &state->summary->effects, op, i, &effect)) {
      continue;
    }
    IREE_RETURN_IF_ERROR(
        loom_ownership_lifetime_apply_operand_effect(state, bits, op, &effect));
  }
  for (uint16_t i = 0; i < op->result_count && !state->failed; ++i) {
    loom_ownership_result_effect_t effect = {0};
    if (!loom_ownership_result_effect_at(
            state->module, &state->summary->effects, op, i, &effect)) {
      const loom_value_ordinal_t ordinal = loom_ownership_lifetime_try_ordinal(
          state, loom_op_const_results(op)[i]);
      uint16_t policy_index = 0;
      const loom_ownership_lifetime_policy_t* policy =
          loom_ownership_lifetime_find_policy(
              state, loom_op_const_results(op)[i], &policy_index);
      if (ordinal != LOOM_VALUE_ORDINAL_INVALID && policy) {
        // Typed ownership is the default contract for otherwise unannotated
        // definitions, including loads from frame-owned managed storage.
        const bool owned = iree_any_bit_set(
            policy->flags, LOOM_OWNERSHIP_LIFETIME_POLICY_OWNED_RESULTS);
        loom_ownership_lifetime_state_bits_set(
            bits, ordinal,
            owned ? LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED
                  : LOOM_OWNERSHIP_LIFETIME_VALUE_BORROWED);
        loom_ownership_lifetime_mark_ever_seen(state, ordinal);
      }
      continue;
    }
    IREE_RETURN_IF_ERROR(
        loom_ownership_lifetime_apply_result_effect(state, bits, op, &effect));
  }
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_transfer_block(
    loom_ownership_lifetime_state_t* state, const loom_block_t* block,
    loom_ownership_lifetime_state_bits_t in,
    loom_ownership_lifetime_state_bits_t out) {
  loom_ownership_lifetime_state_bits_copy(out, in);
  if (state->count_statistics) {
    ++state->result->blocks_checked;
  }
  uint32_t operation_index = 0;
  if (state->retirement.operations) {
    operation_index =
        state->liveness->blocks[block->region_index].operation_start;
    IREE_RETURN_IF_ERROR(loom_ownership_lifetime_retire(
        state, out, state->retirement.blocks[block->region_index], block,
        block->first_op));
  }
  const loom_op_t* op = NULL;
  loom_block_for_each_op(block, op) {
    if (state->count_statistics) {
      ++state->result->ops_checked;
    }
    IREE_RETURN_IF_ERROR(loom_ownership_lifetime_transfer_op(state, out, op));
    if (state->retirement.operations && !state->failed) {
      IREE_RETURN_IF_ERROR(loom_ownership_lifetime_retire(
          state, out, state->retirement.operations[operation_index++], block,
          op->next_op));
    }
    if (state->failed || state->needs_restart) {
      return iree_ok_status();
    }
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// CFG propagation
//===----------------------------------------------------------------------===//

static iree_status_t loom_ownership_lifetime_allocate_block_states(
    loom_ownership_lifetime_state_t* state, iree_host_size_t block_count) {
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      state->options->arena, block_count, sizeof(*state->blocks),
      (void**)&state->blocks));
  memset(state->blocks, 0, block_count * sizeof(*state->blocks));
  uint16_t maximum_arg_count = 0;
  for (iree_host_size_t i = 0; i < block_count; ++i) {
    uint16_t arg_count = loom_region_const_block(state->body, i)->arg_count;
    maximum_arg_count = iree_max(maximum_arg_count, arg_count);
    IREE_RETURN_IF_ERROR(loom_ownership_lifetime_state_bits_allocate(
        state->options->arena, state->word_count, &state->blocks[i].in));
    IREE_RETURN_IF_ERROR(loom_ownership_lifetime_state_bits_allocate(
        state->options->arena, state->word_count, &state->blocks[i].out));
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      state->options->arena, maximum_arg_count,
      sizeof(*state->edge_origin_args), (void**)&state->edge_origin_args));
  state->queue_capacity = block_count > 0 ? block_count : 1;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(state->options->arena, state->queue_capacity,
                                sizeof(*state->queue), (void**)&state->queue));
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_enqueue_block(
    loom_ownership_lifetime_state_t* state, uint16_t block_index) {
  loom_ownership_lifetime_block_state_t* block_state =
      &state->blocks[block_index];
  if (block_state->queued) {
    return iree_ok_status();
  }
  if (state->queue_write >= state->queue_capacity) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        state->options->arena, state->queue_write, state->queue_write + 1,
        sizeof(*state->queue), &state->queue_capacity, (void**)&state->queue));
  }
  state->queue[state->queue_write++] = block_index;
  block_state->queued = true;
  return iree_ok_status();
}

static void loom_ownership_lifetime_initialize_arguments(
    loom_ownership_lifetime_state_t* state,
    loom_ownership_lifetime_state_bits_t entry_state) {
  uint16_t arg_count = 0;
  const loom_value_id_t* arg_ids =
      loom_func_like_arg_ids(state->function, &arg_count);
  if (!arg_ids || !state->summary) {
    return;
  }
  uint16_t count = arg_count < state->summary->arg_count
                       ? arg_count
                       : state->summary->arg_count;
  for (uint16_t i = 0; i < count; ++i) {
    loom_value_ordinal_t value_ordinal =
        loom_ownership_lifetime_try_ordinal(state, arg_ids[i]);
    if (value_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
      continue;
    }
    loom_ownership_lifetime_set_origin_arg(state, value_ordinal, i);
    loom_ownership_lifetime_state_bits_set(
        entry_state, value_ordinal,
        state->summary->arg_consumed[i]
            ? LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED
            : LOOM_OWNERSHIP_LIFETIME_VALUE_BORROWED);
    loom_ownership_lifetime_mark_ever_seen(state, value_ordinal);
  }
}

static bool loom_ownership_lifetime_dequeue_block(
    loom_ownership_lifetime_state_t* state, uint16_t* out_block_index) {
  if (state->queue_read >= state->queue_write) {
    return false;
  }
  uint16_t block_index = state->queue[state->queue_read++];
  state->blocks[block_index].queued = false;
  *out_block_index = block_index;
  return true;
}

static iree_status_t loom_ownership_lifetime_apply_branch_payload(
    loom_ownership_lifetime_state_t* state,
    loom_ownership_lifetime_state_bits_t source_bits,
    loom_ownership_lifetime_state_bits_t edge_state,
    const loom_cfg_edge_info_t* edge) {
  if (!loom_direct_branch_isa(edge->terminator)) {
    return iree_ok_status();
  }
  const loom_block_t* target =
      loom_region_const_block(state->body, edge->target_block_index);
  const loom_value_id_t* operands = loom_op_const_operands(edge->terminator);
  iree_host_size_t count = target->arg_count;
  // A branch transfers its arguments in parallel. Retire owned source names
  // before assigning destinations, preserving the original states and origins
  // for backedges that permute their own block arguments. Borrowed sources
  // remain available under their dominating SSA names.
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_value_ordinal_t source_ordinal =
        loom_ownership_lifetime_try_ordinal(state, operands[i]);
    loom_value_ordinal_t target_ordinal = loom_ownership_lifetime_try_ordinal(
        state, loom_block_arg_id(target, (uint16_t)i));
    if (source_ordinal == LOOM_VALUE_ORDINAL_INVALID ||
        target_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
      continue;
    }
    loom_ownership_lifetime_value_state_t source_state =
        loom_ownership_lifetime_state_bits_get(source_bits, source_ordinal);
    bool source_seen =
        loom_ownership_lifetime_value_ever_seen(state, source_ordinal);
    bool already_transferred =
        source_state == LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED &&
        !loom_ownership_lifetime_has_last_use(state, source_ordinal) &&
        loom_ownership_lifetime_state_bits_get(edge_state, source_ordinal) !=
            LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED;
    if ((source_state == LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN &&
         source_seen) ||
        already_transferred) {
      return loom_ownership_lifetime_emit_use_after_consume(
          state, edge->terminator, (uint16_t)i, operands[i]);
    }
    state->edge_origin_args[i] =
        loom_ownership_lifetime_origin_arg(state, source_ordinal);
    if (loom_ownership_lifetime_has_last_use(state, source_ordinal)
            ? !loom_ownership_lifetime_value_live_in_block(
                  state, edge->target_block_index, source_ordinal)
            : source_state == LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED) {
      loom_ownership_lifetime_state_bits_set(
          edge_state, source_ordinal, LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN);
    }
  }
  for (iree_host_size_t i = 0; i < count && !state->failed; ++i) {
    loom_value_ordinal_t source_ordinal =
        loom_ownership_lifetime_try_ordinal(state, operands[i]);
    loom_value_ordinal_t target_ordinal = loom_ownership_lifetime_try_ordinal(
        state, loom_block_arg_id(target, (uint16_t)i));
    if (source_ordinal == LOOM_VALUE_ORDINAL_INVALID ||
        target_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
      continue;
    }
    if (loom_ownership_lifetime_state_bits_get(edge_state, target_ordinal) ==
        LOOM_OWNERSHIP_LIFETIME_VALUE_OWNED) {
      IREE_RETURN_IF_ERROR(loom_ownership_lifetime_end_owned_value(
          state, edge_state, edge->terminator->parent_block,
          (loom_op_t*)edge->terminator, (loom_op_t*)edge->terminator,
          edge->successor_index, target_ordinal, edge->terminator->location));
      if (state->failed) {
        return iree_ok_status();
      }
    }
    loom_ownership_lifetime_value_state_t source_state =
        loom_ownership_lifetime_state_bits_get(source_bits, source_ordinal);
    // The source check above distinguishes consumed values from ordinary
    // values without ownership effects. Forward the latter as available
    // borrows, just like callable arguments. Otherwise a scalar initialized
    // by a constant and updated by a call can appear consumed on the first
    // exit path after its backedge establishes borrowed state.
    if (source_state == LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN) {
      source_state = LOOM_OWNERSHIP_LIFETIME_VALUE_BORROWED;
    }
    loom_ownership_lifetime_state_bits_set(edge_state, target_ordinal,
                                           source_state);
    loom_ownership_lifetime_set_origin_arg(state, target_ordinal,
                                           state->edge_origin_args[i]);
    loom_ownership_lifetime_mark_ever_seen(state, target_ordinal);
  }
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_merge_value(
    loom_ownership_lifetime_state_t* state, const loom_op_t* terminator,
    loom_ownership_lifetime_state_bits_t target,
    loom_ownership_lifetime_state_bits_t incoming,
    loom_value_ordinal_t value_ordinal, bool* inout_changed) {
  loom_ownership_lifetime_value_state_t current_state =
      loom_ownership_lifetime_state_bits_get(target, value_ordinal);
  loom_ownership_lifetime_value_state_t incoming_state =
      loom_ownership_lifetime_state_bits_get(incoming, value_ordinal);
  if (current_state == incoming_state) {
    return iree_ok_status();
  }
  if (current_state == LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN &&
      incoming_state == LOOM_OWNERSHIP_LIFETIME_VALUE_BORROWED) {
    loom_ownership_lifetime_state_bits_set(target, value_ordinal,
                                           incoming_state);
    *inout_changed = true;
    return iree_ok_status();
  }
  if (current_state == LOOM_OWNERSHIP_LIFETIME_VALUE_BORROWED &&
      incoming_state == LOOM_OWNERSHIP_LIFETIME_VALUE_UNKNOWN) {
    return iree_ok_status();
  }
  loom_value_id_t value_id = state->value_ids[value_ordinal];
  return loom_ownership_lifetime_emit_join_mismatch(
      state, terminator, value_id, current_state, incoming_state);
}

static iree_status_t loom_ownership_lifetime_merge_state(
    loom_ownership_lifetime_state_t* state, const loom_op_t* terminator,
    loom_ownership_lifetime_state_bits_t target,
    loom_ownership_lifetime_state_bits_t incoming, bool* out_changed) {
  *out_changed = false;
  for (iree_host_size_t word_index = 0;
       word_index < state->word_count && !state->failed; ++word_index) {
    uint64_t touched =
        target.owned.words[word_index] | incoming.owned.words[word_index] |
        target.borrowed.words[word_index] | incoming.borrowed.words[word_index];
    while (touched != 0 && !state->failed) {
      uint32_t bit_index = iree_math_count_trailing_zeros_u64(touched);
      loom_value_ordinal_t value_ordinal =
          (loom_value_ordinal_t)(word_index * 64u + bit_index);
      if (value_ordinal < state->value_count) {
        IREE_RETURN_IF_ERROR(loom_ownership_lifetime_merge_value(
            state, terminator, target, incoming, value_ordinal, out_changed));
      }
      touched &= touched - 1u;
    }
  }
  return iree_ok_status();
}

static bool loom_ownership_lifetime_is_target_block_arg(
    const loom_ownership_lifetime_state_t* state,
    const loom_cfg_edge_info_t* edge, loom_value_ordinal_t value_ordinal) {
  if (value_ordinal >= state->value_count) {
    return false;
  }
  loom_value_id_t value_id = state->value_ids[value_ordinal];
  if (value_id >= state->module->values.count) {
    return false;
  }
  const loom_value_t* value = loom_module_value(state->module, value_id);
  return loom_value_is_block_arg(value) &&
         loom_value_def_block(value) ==
             loom_region_const_block(state->body, edge->target_block_index);
}

static iree_status_t loom_ownership_lifetime_materialize_edge_lifetimes(
    loom_ownership_lifetime_state_t* state,
    loom_ownership_lifetime_state_bits_t edge_state,
    const loom_cfg_edge_info_t* edge) {
  if (!loom_ownership_lifetime_plans_cleanup(state)) {
    return iree_ok_status();
  }
  for (iree_host_size_t word_index = 0;
       word_index < state->word_count && !state->failed; ++word_index) {
    uint64_t owned = edge_state.owned.words[word_index];
    if (state->last_use_values.words) {
      owned |= edge_state.borrowed.words[word_index] &
               state->last_use_values.words[word_index];
    }
    while (owned != 0 && !state->failed) {
      uint32_t bit_index = iree_math_count_trailing_zeros_u64(owned);
      loom_value_ordinal_t value_ordinal =
          (loom_value_ordinal_t)(word_index * 64u + bit_index);
      if (value_ordinal < state->value_count &&
          !loom_ownership_lifetime_is_target_block_arg(state, edge,
                                                       value_ordinal) &&
          !loom_ownership_lifetime_value_live_in_block(
              state, edge->target_block_index, value_ordinal)) {
        IREE_RETURN_IF_ERROR(loom_ownership_lifetime_end_owned_value(
            state, edge_state, (loom_block_t*)edge->terminator->parent_block,
            (loom_op_t*)edge->terminator, (loom_op_t*)edge->terminator,
            edge->successor_index, value_ordinal, edge->terminator->location));
      }
      owned &= owned - 1u;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_propagate_edge(
    loom_ownership_lifetime_state_t* state,
    loom_ownership_lifetime_state_bits_t scratch,
    const loom_cfg_edge_info_t* edge) {
  loom_ownership_lifetime_block_state_t* source_state =
      &state->blocks[edge->source_block_index];
  loom_ownership_lifetime_block_state_t* target_state =
      &state->blocks[edge->target_block_index];
  loom_ownership_lifetime_state_bits_copy(scratch, source_state->out);
  IREE_RETURN_IF_ERROR(loom_ownership_lifetime_apply_branch_payload(
      state, source_state->out, scratch, edge));
  IREE_RETURN_IF_ERROR(
      loom_ownership_lifetime_materialize_edge_lifetimes(state, scratch, edge));
  if (state->failed) {
    return iree_ok_status();
  }
  if (!target_state->initialized) {
    loom_ownership_lifetime_state_bits_copy(target_state->in, scratch);
    target_state->initialized = true;
    IREE_RETURN_IF_ERROR(
        loom_ownership_lifetime_enqueue_block(state, edge->target_block_index));
    return iree_ok_status();
  }
  bool changed = false;
  IREE_RETURN_IF_ERROR(loom_ownership_lifetime_merge_state(
      state, edge->terminator, target_state->in, scratch, &changed));
  if (changed && !state->failed) {
    IREE_RETURN_IF_ERROR(
        loom_ownership_lifetime_enqueue_block(state, edge->target_block_index));
  }
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_check_exit(
    loom_ownership_lifetime_state_t* state, const loom_block_t* block,
    loom_ownership_lifetime_state_bits_t bits) {
  loom_value_ordinal_t value_ordinal = LOOM_VALUE_ORDINAL_INVALID;
  while (
      loom_ownership_lifetime_bitset_find_first(bits.owned, &value_ordinal)) {
    if (value_ordinal >= state->value_count) {
      return iree_ok_status();
    }
    loom_op_t* before_op = block->last_op;
    loom_location_id_t location =
        before_op ? before_op->location : state->function.op->location;
    IREE_RETURN_IF_ERROR(loom_ownership_lifetime_end_owned_value(
        state, bits, (loom_block_t*)block, before_op, NULL,
        LOOM_OWNERSHIP_LIFETIME_SUCCESSOR_INDEX_NONE, value_ordinal, location));
    if (!loom_ownership_lifetime_plans_cleanup(state) || state->failed) {
      return iree_ok_status();
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_run_cfg(
    loom_ownership_lifetime_state_t* state, const loom_cfg_graph_t* graph) {
  if (graph->block_count == 0) {
    return iree_ok_status();
  }
  loom_ownership_lifetime_state_bits_t scratch = {0};
  IREE_RETURN_IF_ERROR(loom_ownership_lifetime_state_bits_allocate(
      state->options->arena, state->word_count, &scratch));
  loom_ownership_lifetime_state_bits_t old_out = {0};
  IREE_RETURN_IF_ERROR(loom_ownership_lifetime_state_bits_allocate(
      state->options->arena, state->word_count, &old_out));

  state->blocks[0].initialized = true;
  loom_ownership_lifetime_initialize_arguments(state, state->blocks[0].in);
  IREE_RETURN_IF_ERROR(loom_ownership_lifetime_enqueue_block(state, 0));
  uint16_t block_index = 0;
  while (!state->failed && !state->needs_restart &&
         loom_ownership_lifetime_dequeue_block(state, &block_index)) {
    if (!loom_cfg_graph_block_is_reachable(graph, block_index)) {
      continue;
    }
    const loom_block_t* block = graph->blocks[block_index].block;
    loom_ownership_lifetime_block_state_t* block_state =
        &state->blocks[block_index];
    bool first_process = !block_state->processed;
    block_state->processed = true;
    loom_ownership_lifetime_state_bits_copy(old_out, block_state->out);
    IREE_RETURN_IF_ERROR(loom_ownership_lifetime_transfer_block(
        state, block, block_state->in, block_state->out));
    if (state->failed || state->needs_restart) {
      return iree_ok_status();
    }
    if (!first_process &&
        loom_ownership_lifetime_state_bits_equal(old_out, block_state->out)) {
      continue;
    }
    loom_cfg_edge_index_span_t successor_edges =
        loom_cfg_graph_successor_edges(graph, block_index);
    for (iree_host_size_t i = 0;
         i < successor_edges.count && !state->failed && !state->needs_restart;
         ++i) {
      const loom_cfg_edge_info_t* edge =
          loom_cfg_graph_edge(graph, successor_edges.values[i]);
      IREE_RETURN_IF_ERROR(
          loom_ownership_lifetime_propagate_edge(state, scratch, edge));
    }
  }

  if (loom_ownership_lifetime_plans_cleanup(state) && !state->failed &&
      !state->needs_restart) {
    state->record_materialization_actions = true;
    for (uint16_t i = 0; i < graph->block_count && !state->failed; ++i) {
      if (!loom_cfg_graph_block_is_reachable(graph, i)) {
        continue;
      }
      IREE_RETURN_IF_ERROR(loom_ownership_lifetime_transfer_block(
          state, graph->blocks[i].block, state->blocks[i].in, scratch));
      loom_cfg_edge_index_span_t successor_edges =
          loom_cfg_graph_successor_edges(graph, i);
      for (iree_host_size_t j = 0; j < successor_edges.count && !state->failed;
           ++j) {
        const loom_cfg_edge_info_t* edge =
            loom_cfg_graph_edge(graph, successor_edges.values[j]);
        loom_ownership_lifetime_state_bits_copy(scratch, state->blocks[i].out);
        IREE_RETURN_IF_ERROR(loom_ownership_lifetime_apply_branch_payload(
            state, state->blocks[i].out, scratch, edge));
        IREE_RETURN_IF_ERROR(loom_ownership_lifetime_materialize_edge_lifetimes(
            state, scratch, edge));
      }
    }
  }

  for (uint16_t i = 0;
       i < graph->block_count && !state->failed && !state->needs_restart; ++i) {
    if (!loom_cfg_graph_block_is_reachable(graph, i)) {
      continue;
    }
    loom_cfg_block_index_span_t successors =
        loom_cfg_graph_successors(graph, i);
    if (successors.count != 0) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_ownership_lifetime_check_exit(
        state, graph->blocks[i].block, state->blocks[i].out));
  }
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_run_linear_regions(
    loom_ownership_lifetime_state_t* state) {
  loom_ownership_lifetime_state_bits_t empty = {0};
  IREE_RETURN_IF_ERROR(loom_ownership_lifetime_state_bits_allocate(
      state->options->arena, state->word_count, &empty));
  loom_ownership_lifetime_initialize_arguments(state, empty);
  state->record_materialization_actions =
      loom_ownership_lifetime_plans_cleanup(state);
  for (uint16_t block_index = 0; block_index < state->body->block_count &&
                                 !state->failed && !state->needs_restart;
       ++block_index) {
    const loom_block_t* block =
        loom_region_const_block(state->body, block_index);
    IREE_RETURN_IF_ERROR(loom_ownership_lifetime_transfer_block(
        state, block, empty, state->blocks[block_index].out));
    if (!state->failed && !state->needs_restart) {
      IREE_RETURN_IF_ERROR(loom_ownership_lifetime_check_exit(
          state, block, state->blocks[block_index].out));
    }
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Function analysis
//===----------------------------------------------------------------------===//

static iree_status_t loom_ownership_lifetime_initialize_live_in_bits(
    loom_ownership_lifetime_state_t* state,
    const loom_liveness_analysis_t* liveness) {
  if (!loom_ownership_lifetime_plans_cleanup(state) ||
      !iree_any_bit_set(state->body->flags, LOOM_REGION_INSTANCE_FLAG_CFG)) {
    return iree_ok_status();
  }
  if (state->body->block_count == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      state->options->arena, state->body->block_count,
      sizeof(*state->live_in_by_block), (void**)&state->live_in_by_block));
  memset(state->live_in_by_block, 0,
         state->body->block_count * sizeof(*state->live_in_by_block));
  for (uint16_t i = 0; i < state->body->block_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_ownership_lifetime_bitset_allocate(
        state->options->arena, state->word_count, &state->live_in_by_block[i]));
  }
  iree_host_size_t block_count =
      liveness->block_count < state->body->block_count
          ? liveness->block_count
          : state->body->block_count;
  for (iree_host_size_t block_index = 0; block_index < block_count;
       ++block_index) {
    const loom_liveness_block_info_t* block_info =
        &liveness->blocks[block_index];
    for (iree_host_size_t i = 0; i < block_info->live_in_count; ++i) {
      loom_value_ordinal_t value_ordinal = loom_ownership_lifetime_try_ordinal(
          state, block_info->live_in_values[i]);
      if (value_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
        continue;
      }
      loom_ownership_lifetime_bitset_set(state->live_in_by_block[block_index],
                                         value_ordinal);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_analyze_function(
    loom_ownership_lifetime_module_state_t* module_state,
    loom_ownership_lifetime_function_summary_t* summary,
    iree_arena_allocator_t* arena, bool inference, bool emit_diagnostics,
    bool count_statistics, bool* out_changed) {
  *out_changed = false;
  if (!summary->body) {
    return iree_ok_status();
  }
  if (!emit_diagnostics) {
    summary->needs_diagnostic_rerun = false;
  }

  const loom_op_t* boundary = loom_ownership_lifetime_cfg_boundary(summary);
  if (boundary) {
    loom_ownership_lifetime_state_t diagnostic_state = {
        .module = module_state->module,
        .summary = summary,
        .options = module_state->options,
        .result = module_state->result,
        .emit_diagnostics = emit_diagnostics,
    };
    loom_diagnostic_param_t params[] = {
        loom_param_string(
            loom_ownership_lifetime_phase_name(&diagnostic_state)),
        loom_param_string(
            loom_ownership_lifetime_op_name(&diagnostic_state, boundary)),
    };
    return loom_ownership_lifetime_emit(&diagnostic_state, boundary,
                                        LOOM_ERR_DOMINANCE_018, params,
                                        IREE_ARRAYSIZE(params));
  }

  IREE_RETURN_IF_ERROR(
      loom_ownership_lifetime_acquire_value_domain(module_state, summary));
  loom_local_value_domain_t* value_domain = summary->value_domain;
  loom_ownership_lifetime_options_t function_options = *module_state->options;
  function_options.arena = arena;
  loom_ownership_lifetime_state_t state = {
      .module = module_state->module,
      .module_state = module_state,
      .function = summary->function,
      .summary = summary,
      .options = &function_options,
      .mode = module_state->mode,
      .result = module_state->result,
      .body = summary->body,
      .value_domain = value_domain,
      .value_ids = value_domain->value_ids,
      .value_count = value_domain->value_count,
      .word_count =
          loom_ownership_lifetime_word_count(value_domain->value_count),
      .inference = inference,
      .emit_diagnostics = emit_diagnostics,
      .count_statistics = count_statistics,
  };

  iree_status_t status =
      loom_ownership_lifetime_initialize_policy_values(&state, arena);
  if (iree_status_is_ok(status)) {
    status = loom_ownership_lifetime_bitset_allocate(arena, state.word_count,
                                                     &state.ever_seen);
  }
  if (iree_status_is_ok(status) && state.value_count > 0) {
    status = iree_arena_allocate_array(arena, state.value_count,
                                       sizeof(*state.value_origin_args),
                                       (void**)&state.value_origin_args);
    if (iree_status_is_ok(status)) {
      memset(state.value_origin_args, 0xFF,
             state.value_count * sizeof(*state.value_origin_args));
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_ownership_lifetime_allocate_block_states(
        &state, summary->body->block_count);
  }
  loom_liveness_analysis_t liveness = {0};
  if (iree_status_is_ok(status) &&
      loom_ownership_lifetime_plans_cleanup(&state) &&
      (state.last_use_values.words ||
       iree_any_bit_set(summary->body->flags, LOOM_REGION_INSTANCE_FLAG_CFG))) {
    status = loom_liveness_analyze_local_value_domain(
        value_domain, loom_liveness_order_empty(), arena, &liveness);
    if (iree_status_is_ok(status)) {
      state.liveness = &liveness;
      status =
          loom_ownership_lifetime_initialize_live_in_bits(&state, &liveness);
    }
    if (iree_status_is_ok(status) && state.last_use_values.words) {
      status = loom_ownership_retirement_build(
          value_domain, summary->alias_owners, state.last_use_values.words,
          &liveness, arena, &state.retirement);
    }
  }

  if (iree_status_is_ok(status)) {
    if (!iree_any_bit_set(summary->body->flags,
                          LOOM_REGION_INSTANCE_FLAG_CFG)) {
      status = loom_ownership_lifetime_run_linear_regions(&state);
    } else {
      loom_cfg_graph_t graph = {0};
      status = loom_cfg_graph_build(module_state->module, summary->body, arena,
                                    &graph);
      if (iree_status_is_ok(status) && graph.malformed) {
        status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                  "CFG graph is malformed; run Loom "
                                  "verification before ownership lifetime "
                                  "analysis");
      }
      if (iree_status_is_ok(status)) {
        status = loom_ownership_lifetime_run_cfg(&state, &graph);
      }
    }
  }

  if (iree_status_is_ok(status) &&
      state.mode == LOOM_OWNERSHIP_LIFETIME_MATERIALIZE && !state.failed &&
      !state.needs_restart && state.action_count != 0) {
    status = loom_ownership_cleanup_apply(state.module, state.function,
                                          state.options, state.actions,
                                          state.action_count, state.result);
  }

  loom_local_value_domain_release(value_domain);
  if (iree_status_is_ok(status)) {
    *out_changed = state.summary_changed;
  }
  return status;
}

//===----------------------------------------------------------------------===//
// Module analysis
//===----------------------------------------------------------------------===//

static iree_host_size_t loom_ownership_lifetime_scc_max_iterations(
    const loom_scc_t* scc, const loom_ownership_lifetime_graph_t* graph) {
  iree_host_size_t max_iterations = 1;
  for (iree_host_size_t i = 0; i < scc->node_count; ++i) {
    const loom_ownership_lifetime_function_summary_t* summary =
        graph->nodes[scc->nodes[i]].summary;
    max_iterations += summary->arg_count + summary->result_count;
  }
  return max_iterations;
}

static iree_status_t loom_ownership_lifetime_analyze_scc(
    loom_ownership_lifetime_graph_t* graph, const loom_scc_t* scc,
    iree_arena_allocator_t* arena) {
  const iree_host_size_t max_iterations =
      loom_ownership_lifetime_scc_max_iterations(scc, graph);
  bool converged = false;
  for (iree_host_size_t iteration = 0; iteration < max_iterations;
       ++iteration) {
    bool changed = false;
    for (iree_host_size_t i = 0; i < scc->node_count; ++i) {
      loom_ownership_lifetime_function_summary_t* summary =
          graph->nodes[scc->nodes[i]].summary;
      iree_arena_reset(arena);
      bool function_changed = false;
      IREE_RETURN_IF_ERROR(loom_ownership_lifetime_analyze_function(
          graph->module_state, summary, arena, true, false, true,
          &function_changed));
      changed = changed || function_changed;
    }
    if (!changed) {
      converged = true;
      break;
    }
  }
  if (!converged) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "ownership lifetime function summaries did not converge");
  }
  for (iree_host_size_t i = 0; i < scc->node_count; ++i) {
    loom_ownership_lifetime_function_summary_t* summary =
        graph->nodes[scc->nodes[i]].summary;
    bool needs_final_transfer =
        graph->module_state->mode != LOOM_OWNERSHIP_LIFETIME_ANALYZE ||
        summary->needs_diagnostic_rerun;
    if (!needs_final_transfer) {
      continue;
    }
    iree_arena_reset(arena);
    bool ignored_changed = false;
    IREE_RETURN_IF_ERROR(loom_ownership_lifetime_analyze_function(
        graph->module_state, summary, arena, false, true, false,
        &ignored_changed));
  }
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_analyze_sccs(
    loom_ownership_lifetime_graph_t* graph, const loom_scc_list_t* sccs,
    iree_arena_allocator_t* arena) {
  for (iree_host_size_t i = 0; i < sccs->count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_ownership_lifetime_analyze_scc(graph, &sccs->values[i], arena));
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Entry point
//===----------------------------------------------------------------------===//

static iree_status_t loom_ownership_lifetime_validate_materialize_options(
    const loom_ownership_lifetime_options_t* options) {
  if (!options || !options->arena || !options->policies ||
      options->policy_count == 0 || !options->build_branch) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "ownership lifetime materialization requires options, arena, and at "
        "least one resource policy, plus an edge branch builder");
  }
  if (options->policy_count > UINT16_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "resource policy count exceeds uint16_t range");
  }
  for (iree_host_size_t i = 0; i < options->policy_count; ++i) {
    const loom_ownership_lifetime_policy_t* policy = &options->policies[i];
    if (!policy->family.type_matches) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "ownership lifetime materialization policy %" PRIhsz
          " requires a type predicate",
          i);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_ownership_lifetime_run_module(
    loom_module_t* module, const loom_ownership_lifetime_options_t* options,
    loom_ownership_lifetime_mode_t mode,
    loom_ownership_lifetime_result_t* out_result) {
  if (!module || !options || !options->arena || !out_result) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "ownership lifetime analysis requires module, options, arena, and "
        "output result");
  }
  *out_result = (loom_ownership_lifetime_result_t){0};
  if (mode != LOOM_OWNERSHIP_LIFETIME_ANALYZE) {
    bool selected = false;
    for (iree_host_size_t i = 0; i < module->types.count && !selected; ++i) {
      const loom_type_t type = loom_type_table_get(&module->types, i);
      for (iree_host_size_t j = 0; j < options->policy_count; ++j) {
        selected |=
            loom_ownership_type_matches(&options->policies[j].family, type);
      }
    }
    if (!selected) {
      return iree_ok_status();
    }
  }
  loom_ownership_lifetime_module_state_t module_state = {
      .module = module,
      .options = options,
      .mode = mode,
      .result = out_result,
  };

  iree_arena_allocator_t analysis_arena = {0};
  iree_arena_initialize(options->arena->block_pool, &analysis_arena);
  iree_status_t status =
      loom_ownership_lifetime_initialize_module_summaries(&module_state);
  if (iree_status_is_ok(status)) {
    loom_ownership_lifetime_graph_t graph = {0};
    loom_scc_list_t sccs = {0};
    status = loom_ownership_lifetime_build_graph(&module_state, options->arena,
                                                 &graph, &sccs);
    if (iree_status_is_ok(status)) {
      status =
          loom_ownership_lifetime_analyze_sccs(&graph, &sccs, &analysis_arena);
    }
  }
  iree_arena_deinitialize(&analysis_arena);
  return status;
}

iree_status_t loom_ownership_lifetime_analyze_module(
    loom_module_t* module, const loom_ownership_lifetime_options_t* options,
    loom_ownership_lifetime_result_t* out_result) {
  return loom_ownership_lifetime_run_module(
      module, options, LOOM_OWNERSHIP_LIFETIME_ANALYZE, out_result);
}

iree_status_t loom_ownership_lifetime_materialize_module(
    loom_module_t* module, const loom_ownership_lifetime_options_t* options,
    loom_ownership_lifetime_result_t* out_result) {
  IREE_RETURN_IF_ERROR(
      loom_ownership_lifetime_validate_materialize_options(options));
  return loom_ownership_lifetime_run_module(
      module, options, LOOM_OWNERSHIP_LIFETIME_MATERIALIZE, out_result);
}

iree_status_t loom_ownership_lifetime_verify_prepared_module(
    loom_module_t* module, const loom_ownership_lifetime_options_t* options,
    loom_ownership_lifetime_result_t* out_result) {
  return loom_ownership_lifetime_run_module(
      module, options, LOOM_OWNERSHIP_LIFETIME_VERIFY_PREPARED, out_result);
}
