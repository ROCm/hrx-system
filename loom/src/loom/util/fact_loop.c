// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/util/fact_loop.h"

#include <string.h>

#include "loom/analysis/condition_edge_projection.h"
#include "loom/analysis/loop_domain.h"
#include "loom/analysis/scc.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/op_defs.h"
#include "loom/util/fact_induction.h"
#include "loom/util/fact_loop_replay.h"
#include "loom/util/fact_relation_inference.h"

#define LOOM_VALUE_FACT_LOOP_MAX_ITERATIONS 8

struct loom_value_fact_condition_scratch_t {
  // Module bound to the reusable query state.
  const loom_module_t* module;
  // Reusable complete condition query state.
  loom_condition_query_t query;
};

static int64_t loom_value_fact_loop_iv_base_divisor(loom_value_facts_t facts) {
  if (!loom_value_facts_is_exact(facts) || facts.range_lo == INT64_MIN) {
    return facts.known_divisor;
  }
  // Preserve gcd(0, step) so a zero lower bound keeps step divisibility.
  return facts.range_lo >= 0 ? facts.range_lo : -facts.range_lo;
}

static bool loom_value_fact_counted_loop_trip_count(int64_t lower,
                                                    int64_t upper, int64_t step,
                                                    uint64_t* out_count) {
  if (step <= 0) {
    return false;
  }
  if (lower >= upper) {
    *out_count = 0;
    return true;
  }
  int64_t span = 0;
  if (!iree_checked_sub_i64(upper, lower, &span)) {
    return false;
  }
  *out_count = ((uint64_t)span + (uint64_t)step - 1) / (uint64_t)step;
  return true;
}

bool loom_value_fact_table_resolve_counted_range(
    const loom_value_fact_table_t* table, const loom_loop_domain_t* domain,
    int64_t first, int64_t upper, loom_counted_range_t* out_range) {
  int64_t step;
  uint64_t count;
  if (!loom_value_facts_as_exact_i64(
          loom_value_fact_table_lookup(table, domain->step), &step) ||
      !loom_value_fact_counted_loop_trip_count(first, upper, step, &count) ||
      count == 0) {
    return false;
  }
  // The counted-loop proof bounds count by the representable signed span.
  *out_range = (loom_counted_range_t){
      .first = first, .step = step, .trip_count = (int64_t)count};
  return true;
}

bool loom_value_fact_table_query_counted_range(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    loom_value_id_t induction, loom_counted_range_t* out_range) {
  const loom_loop_domain_t* domain =
      loom_value_fact_table_lookup_counted_loop_domain(table, module,
                                                       induction);
  int64_t first, upper;
  return domain &&
         loom_value_facts_as_exact_i64(
             loom_value_fact_table_lookup(table, domain->lower_bound),
             &first) &&
         loom_value_facts_as_exact_i64(
             loom_value_fact_table_lookup(table, domain->upper_bound),
             &upper) &&
         loom_value_fact_table_resolve_counted_range(table, domain, first,
                                                     upper, out_range);
}

static bool loom_value_fact_counted_loop_last_reachable_iv(
    loom_value_facts_t lower_bound, loom_value_facts_t upper_bound,
    loom_value_facts_t step, int64_t* out_hi) {
  if (!loom_value_facts_is_exact(step) || step.range_lo <= 0 ||
      lower_bound.range_lo >= upper_bound.range_hi) {
    return false;
  }

  if (loom_value_facts_is_exact(upper_bound)) {
    uint64_t lower_min_trip_count = 0;
    uint64_t lower_max_trip_count = 0;
    if (loom_value_fact_counted_loop_trip_count(
            lower_bound.range_lo, upper_bound.range_lo, step.range_lo,
            &lower_min_trip_count) &&
        loom_value_fact_counted_loop_trip_count(
            lower_bound.range_hi, upper_bound.range_hi, step.range_hi,
            &lower_max_trip_count) &&
        lower_min_trip_count == lower_max_trip_count &&
        lower_max_trip_count > 0 && lower_max_trip_count <= INT64_MAX) {
      int64_t stepped_offset = 0;
      if (iree_checked_mul_i64((int64_t)(lower_max_trip_count - 1),
                               step.range_lo, &stepped_offset) &&
          iree_checked_add_i64(lower_bound.range_hi, stepped_offset, out_hi)) {
        return true;
      }
    }
  }

  if (!loom_value_facts_is_exact(lower_bound)) {
    return false;
  }

  int64_t last_possible_offset = 0;
  if (!iree_checked_sub_i64(upper_bound.range_hi, lower_bound.range_lo,
                            &last_possible_offset) ||
      !iree_checked_sub_i64(last_possible_offset, 1, &last_possible_offset)) {
    return false;
  }

  int64_t stepped_offset = 0;
  const int64_t trip_index = last_possible_offset / step.range_lo;
  if (!iree_checked_mul_i64(trip_index, step.range_lo, &stepped_offset) ||
      !iree_checked_add_i64(lower_bound.range_lo, stepped_offset, out_hi)) {
    return false;
  }
  return true;
}

static loom_value_facts_t loom_value_fact_counted_loop_iv_facts(
    loom_value_facts_t lower_bound, loom_value_facts_t upper_bound,
    loom_value_facts_t step) {
  if (loom_value_facts_is_float(lower_bound) ||
      loom_value_facts_is_float(upper_bound) ||
      loom_value_facts_is_float(step) || !loom_value_facts_is_positive(step)) {
    return loom_value_facts_unknown();
  }

  int64_t lower_divisor = loom_value_fact_loop_iv_base_divisor(lower_bound);
  int64_t divisor = iree_math_gcd_i64(lower_divisor, step.known_divisor);

  int64_t hi = INT64_MAX;
  if (loom_value_fact_counted_loop_last_reachable_iv(lower_bound, upper_bound,
                                                     step, &hi)) {
    return loom_value_facts_make(lower_bound.range_lo, hi, divisor);
  }

  if (iree_checked_sub_i64(upper_bound.range_hi, 1, &hi)) {
    if (lower_bound.range_lo <= hi) {
      return loom_value_facts_make(lower_bound.range_lo, hi, divisor);
    }
  }
  return loom_value_facts_unknown();
}

iree_status_t loom_value_fact_table_seed_loop_iv_arg(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_block_t* block, loom_op_t* parent_op) {
  loom_loop_like_t loop = loom_loop_like_cast(module, parent_op);
  if (!loom_loop_like_has_counted_range(loop) || !block->arg_count ||
      block->parent_region != loom_loop_like_body(loop)) {
    return iree_ok_status();
  }

  const loom_loop_domain_t domain = {
      .lower_bound = loom_loop_like_lower_bound(loop),
      .upper_bound = loom_loop_like_upper_bound(loop),
      .step = loom_loop_like_step(loop),
  };
  const loom_value_facts_t lower_bound =
      loom_value_fact_table_lookup(table, domain.lower_bound);
  const loom_value_facts_t upper_bound =
      loom_value_fact_table_lookup(table, domain.upper_bound);
  const loom_value_facts_t step =
      loom_value_fact_table_lookup(table, domain.step);
  loom_value_facts_t iv_facts =
      loom_value_fact_counted_loop_iv_facts(lower_bound, upper_bound, step);
  loom_value_facts_refine_divisible_range(&iv_facts);
  loom_value_facts_propagate_ternary_distribution(lower_bound, upper_bound,
                                                  step, &iv_facts);
  const loom_value_id_t iv_id =
      loom_block_arg_id(block, loop.vtable->iv_block_arg_index);
  IREE_RETURN_IF_ERROR(loom_value_fact_table_set_counted_loop_domain(
      table, block->parent_region, iv_id, domain));
  IREE_RETURN_IF_ERROR(loom_value_fact_table_define(table, iv_id, iv_facts));
  return loom_value_fact_integer_relations_define_counted_range(
      table, iv_id, domain.lower_bound, domain.upper_bound);
}

static uint16_t loom_value_fact_loop_carried_arg_offset(loom_loop_like_t loop) {
  return loop.vtable->iv_block_arg_index == LOOM_BLOCK_ARG_INDEX_NONE
             ? 0
             : (uint16_t)loop.vtable->iv_block_arg_index + 1;
}

static uint16_t loom_value_fact_loop_state_count(loom_loop_like_t loop) {
  return loom_loop_like_iter_args(loop).count;
}

static iree_status_t loom_value_fact_table_allocate_fact_array(
    iree_arena_allocator_t* scratch_arena, iree_host_size_t count,
    loom_value_facts_t** out_facts) {
  *out_facts = NULL;
  if (count == 0) {
    return iree_ok_status();
  }
  return iree_arena_allocate_array(
      scratch_arena, count, sizeof(loom_value_facts_t), (void**)out_facts);
}

static iree_status_t loom_value_fact_table_initialize_loop_state(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_loop_like_t loop, iree_arena_allocator_t* scratch_arena,
    loom_value_facts_t** out_init_facts, loom_value_facts_t** out_current_facts,
    loom_type_t** out_types) {
  uint16_t count = loom_value_fact_loop_state_count(loop);
  IREE_RETURN_IF_ERROR(loom_value_fact_table_allocate_fact_array(
      scratch_arena, count, out_init_facts));
  IREE_RETURN_IF_ERROR(loom_value_fact_table_allocate_fact_array(
      scratch_arena, count, out_current_facts));
  *out_types = NULL;
  if (count > 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        scratch_arena, count, sizeof(loom_type_t), (void**)out_types));
  }

  loom_value_slice_t iter_args = loom_loop_like_iter_args(loop);
  for (uint16_t i = 0; i < count; ++i) {
    loom_value_id_t value_id = iter_args.values[i];
    (*out_init_facts)[i] = loom_value_fact_table_lookup(table, value_id);
    (*out_current_facts)[i] = (*out_init_facts)[i];
    (*out_types)[i] = value_id < module->values.count
                          ? loom_module_value_type(module, value_id)
                          : loom_type_none();
  }
  return iree_ok_status();
}

// Lack of change in one slot is not convergence: a long carried queue can
// delay another slot's change past the solve budget. Unknown state bounds all
// iterations and lets the final body evaluation publish sound derived facts.
static void loom_value_fact_loop_forget_state(const loom_type_t* types,
                                              uint16_t count,
                                              loom_value_facts_t* facts) {
  for (uint16_t i = 0; i < count; ++i) {
    facts[i] = loom_value_facts_unknown();
    int64_t range_lo = 0;
    int64_t range_hi = 0;
    if (loom_type_is_scalar(types[i]) &&
        loom_value_facts_scalar_type_domain(loom_type_element_type(types[i]),
                                            &range_lo, &range_hi)) {
      facts[i] = loom_value_facts_make(range_lo, range_hi, 1);
    }
  }
}

// A carried recurrence has distinct observations before and after its guard.
typedef enum loom_value_fact_loop_observation_e {
  LOOM_VALUE_FACT_LOOP_OBSERVATION_HEADER,
  LOOM_VALUE_FACT_LOOP_OBSERVATION_BODY,
  LOOM_VALUE_FACT_LOOP_OBSERVATION_EXIT,
} loom_value_fact_loop_observation_t;

// Direct state forwarding is solved in dependency order. Closed rotations
// contain only their initial values; computed producers remain outer feedback.
typedef struct loom_value_fact_loop_equations_t {
  // State-slot order, or NULL for a trivial loop body.
  uint16_t* order;
  // Earlier solved source slot, or UINT16_MAX to consume the evaluated yield.
  uint16_t* sources;
  // Additive state equations indexed by carried-state slot.
  loom_value_fact_recurrence_set_t recurrences;
  // Independently proven controlling domain. Counted ranges have an implicit
  // counter instead of a carried-state slot.
  struct {
    // Controlling before argument's state slot, or UINT16_MAX when
    // unrecognized.
    uint16_t index;
    // Whether the execution count is unknown, upper-bounded, or exact.
    loom_loop_trip_count_kind_t trip_count_kind;
    // Maximum body execution count when its kind is bounded or exact.
    uint64_t trip_count;
    // Proven header range, including the false-guard observation.
    loom_value_facts_t range;
  } domain;
} loom_value_fact_loop_equations_t;

static loom_value_facts_t loom_value_fact_loop_refine_recurrence(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_value_fact_loop_equations_t* equations, uint16_t slot,
    loom_value_fact_loop_observation_t observation, loom_value_facts_t facts) {
  const loom_value_fact_recurrence_t* equation =
      loom_value_fact_recurrence_set_lookup(&equations->recurrences, slot);
  loom_loop_recurrence_facts_t recurrence;
  if (!equation || !loom_value_fact_recurrence_evaluate(
                       table, module, equation, equations->domain.trip_count,
                       equations->domain.trip_count_kind, &recurrence)) {
    return facts;
  }
  const loom_value_facts_t range =
      observation == LOOM_VALUE_FACT_LOOP_OBSERVATION_BODY
          ? recurrence.body_values
      : observation == LOOM_VALUE_FACT_LOOP_OBSERVATION_EXIT
          ? recurrence.exit_value
          : recurrence.values;
  return loom_value_fact_recurrence_refine(facts, range);
}

// Replaces an iteratively discovered controlling domain with its independently
// proven recurrence envelope. The recurrence owns the complete numeric union;
// the evaluated backedge still owns the execution distribution and typed
// extension payload.
static loom_value_facts_t loom_value_fact_loop_domain_envelope(
    loom_value_facts_t observed, loom_value_facts_t proven) {
  proven.extension_id = observed.extension_id;
  loom_value_facts_propagate_unary_distribution(observed, &proven);
  return proven;
}

static uint16_t loom_value_fact_loop_forwarded_argument(
    const loom_module_t* module, loom_value_id_t value_id,
    const loom_block_t* block, uint16_t argument_offset, uint16_t count) {
  const loom_value_t* value = loom_module_value(module, value_id);
  if (!loom_value_is_block_arg(value) || loom_value_def_block(value) != block) {
    return UINT16_MAX;
  }
  const uint16_t index = loom_value_def_index(value);
  return index >= argument_offset && index - argument_offset < count
             ? index - argument_offset
             : UINT16_MAX;
}

static iree_status_t loom_value_fact_loop_visit_forwarded_argument(
    void* user_data, iree_host_size_t node,
    loom_scc_successor_callback_t successor) {
  const uint16_t* sources = user_data;
  return sources[node] != UINT16_MAX
             ? successor.fn(successor.user_data, sources[node])
             : iree_ok_status();
}

static iree_status_t loom_value_fact_table_initialize_loop_equations(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_loop_like_t loop, loom_loop_like_exits_t exits,
    iree_arena_allocator_t* scratch_arena, const loom_type_t* types,
    loom_value_facts_t* current_facts,
    loom_value_fact_loop_equations_t* out_forwarding) {
  *out_forwarding = (loom_value_fact_loop_equations_t){
      .domain = {.index = UINT16_MAX},
  };
  const uint16_t count = loom_value_fact_loop_state_count(loop);
  if (count < 2) {
    return iree_ok_status();
  }
  const loom_op_t* yield = exits.yield;
  const loom_op_t* condition = exits.condition;
  const loom_block_t* body_block = yield->parent_block;
  const uint16_t body_state_count = loop.op->result_count;
  const uint16_t argument_offset =
      loom_value_fact_loop_carried_arg_offset(loop);
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(scratch_arena, count, 2 * sizeof(uint16_t),
                                (void**)&out_forwarding->order));
  out_forwarding->sources = out_forwarding->order + count;
  for (uint16_t i = 0; i < count; ++i) {
    uint16_t source = loom_value_fact_loop_forwarded_argument(
        module, loom_op_const_operands(yield)[i], body_block, argument_offset,
        body_state_count);
    if (source != UINT16_MAX && condition) {
      source = loom_value_fact_loop_forwarded_argument(
          module, loom_op_const_operands(condition)[1 + source],
          condition->parent_block, 0, count);
    }
    out_forwarding->sources[i] = source;
  }
  const loom_scc_graph_t graph = {
      .node_count = count,
      .visit_successors = loom_scc_visit_successors_callback_make(
          loom_value_fact_loop_visit_forwarded_argument,
          out_forwarding->sources),
  };
  loom_scc_list_t components = {0};
  IREE_RETURN_IF_ERROR(
      loom_scc_compute(&graph, NULL, scratch_arena, &components));
  uint16_t ordinal = 0;
  for (iree_host_size_t i = 0; i < components.count; ++i) {
    const loom_scc_t* component = &components.values[i];
    for (iree_host_size_t j = 0; j < component->node_count; ++j) {
      out_forwarding->order[ordinal++] = component->nodes[j];
    }
    if (!component->is_cycle) {
      continue;
    }
    const loom_type_t type = types[component->nodes[0]];
    loom_value_facts_t facts = current_facts[component->nodes[0]];
    for (iree_host_size_t j = 1; j < component->node_count; ++j) {
      IREE_RETURN_IF_ERROR(loom_value_fact_table_meet_for_type(
          table, module, type, table, facts, table,
          current_facts[component->nodes[j]], &facts));
    }
    for (iree_host_size_t j = 0; j < component->node_count; ++j) {
      const iree_host_size_t slot = component->nodes[j];
      current_facts[slot] = facts;
      // Every cycle member has the same complete invariant. Its yielded
      // facts consume that invariant rather than a partially visited peer.
      out_forwarding->sources[slot] = UINT16_MAX;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_value_fact_table_define_loop_entry_args(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_region_t* region, uint16_t arg_offset, const loom_value_facts_t* facts,
    uint16_t count) {
  if (!region || region->block_count == 0) {
    return iree_ok_status();
  }
  loom_block_t* block = loom_region_entry_block(region);
  for (uint16_t i = 0; i < count; ++i) {
    uint16_t arg_index = arg_offset + i;
    if (arg_index >= block->arg_count) {
      break;
    }
    loom_value_id_t arg_id = loom_block_arg_id(block, arg_index);
    if (arg_id >= module->values.count) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_value_fact_table_define(
        table, arg_id,
        loom_value_fact_table_refine_definition_domain(module, arg_id,
                                                       facts[i])));
  }
  return iree_ok_status();
}

static void loom_value_fact_table_collect_terminator_operands(
    loom_value_fact_table_t* table, const loom_op_t* terminator,
    uint16_t operand_offset, loom_value_facts_t* facts, uint16_t count) {
  const loom_value_id_t* operands = loom_op_const_operands(terminator);
  for (uint16_t i = 0; i < count; ++i) {
    facts[i] =
        loom_value_fact_table_lookup(table, operands[operand_offset + i]);
  }
}

static iree_status_t loom_value_fact_table_compute_loop_region(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_loop_like_t loop, loom_region_t* region, uint16_t arg_offset,
    const loom_value_facts_t* facts, uint16_t count) {
  if (table->loop_update && table->loop_update->op == loop.op) {
    return table->loop_update->fn(table->loop_update->user_data, region,
                                  arg_offset, facts, count);
  }
  IREE_RETURN_IF_ERROR(loom_value_fact_table_define_loop_entry_args(
      table, module, region, arg_offset, facts, count));
  return loom_value_fact_table_compute_region_tree(table, module, region,
                                                   loop.op);
}

static iree_status_t loom_value_fact_table_join_loop_backedge(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_type_t* types, const loom_value_facts_t* init_facts,
    const loom_value_facts_t* yielded_facts, const loom_value_facts_t* current,
    uint16_t count, const loom_value_fact_loop_equations_t* forwarding,
    loom_value_fact_loop_observation_t observation, uint32_t feedback_round,
    loom_value_facts_t* next, bool* out_changed) {
  *out_changed = false;
  for (uint16_t ordinal = 0; ordinal < count; ++ordinal) {
    const uint16_t i = forwarding->order ? forwarding->order[ordinal] : ordinal;
    const uint16_t source =
        forwarding->sources ? forwarding->sources[i] : UINT16_MAX;
    const loom_value_facts_t yielded =
        source != UINT16_MAX ? next[source] : yielded_facts[i];
    loom_value_facts_t joined = loom_value_facts_unknown();
    IREE_RETURN_IF_ERROR(loom_value_fact_table_meet_for_type(
        table, module, types[i], table, init_facts[i], table, yielded,
        &joined));
    IREE_RETURN_IF_ERROR(loom_value_fact_table_widen_for_type(
        table, module, types[i], table, current[i], table, joined,
        feedback_round, &next[i]));
    if (i == forwarding->domain.index) {
      const bool has_proven_envelope =
          forwarding->domain.trip_count_kind != LOOM_LOOP_TRIP_COUNT_UNKNOWN &&
          !loom_value_facts_is_unknown(forwarding->domain.range);
      next[i] = has_proven_envelope
                    ? loom_value_fact_loop_domain_envelope(
                          next[i], forwarding->domain.range)
                    : loom_value_facts_clamp_domain(
                          next[i], forwarding->domain.range.range_lo,
                          forwarding->domain.range.range_hi);
    }
    next[i] = loom_value_fact_loop_refine_recurrence(table, module, forwarding,
                                                     i, observation, next[i]);
    if (!loom_value_fact_table_facts_equal_for_type(
            module, types[i], table, current[i], table, next[i])) {
      *out_changed = true;
    }
  }
  return iree_ok_status();
}

// Exact short loops can preserve integer transfers that do not fit the
// additive equation representation, including state returned by a nested
// loop. Replay is bounded by the existing solve budget and only selected when
// at least one integer state has no retained additive equation.
static bool loom_value_fact_counted_loop_needs_exact_replay(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    loom_loop_like_t loop, const loom_op_t* yield, const loom_type_t* types,
    const loom_value_fact_loop_equations_t* equations) {
  const uint16_t count = loom_value_fact_loop_state_count(loop);
  const loom_block_t* body_block = yield->parent_block;
  const uint16_t argument_offset =
      loom_value_fact_loop_carried_arg_offset(loop);
  const loom_value_slice_t initial_values = loom_loop_like_iter_args(loop);
  const loom_value_id_t* yielded_values = loom_op_const_operands(yield);
  for (uint16_t i = 0; i < count; ++i) {
    int64_t domain_lo = 0;
    int64_t domain_hi = 0;
    if (!loom_type_is_scalar(types[i]) ||
        !loom_value_facts_scalar_type_domain(loom_type_element_type(types[i]),
                                             &domain_lo, &domain_hi) ||
        loom_value_fact_recurrence_set_lookup(&equations->recurrences, i)) {
      continue;
    }
    const loom_value_id_t yielded =
        loom_value_fact_table_query_identity(table, yielded_values[i]);
    const loom_value_id_t argument = loom_value_fact_table_query_identity(
        table, loom_block_arg_id(body_block, argument_offset + i));
    const loom_value_id_t initial =
        loom_value_fact_table_query_identity(table, initial_values.values[i]);
    if (yielded != argument && yielded != initial) {
      return true;
    }
  }
  return false;
}

// Replays the remaining body executions from the first evaluated state,
// retaining both the union of body observations and the exact final state.
// The caller has already evaluated execution zero into |yielded_facts|.
static iree_status_t loom_value_fact_table_replay_counted_loop(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_loop_like_t loop, const loom_op_t* yield, const loom_type_t* types,
    const loom_value_facts_t* init_facts, loom_value_facts_t* current_facts,
    loom_value_facts_t* yielded_facts, loom_value_facts_t* body_facts,
    uint16_t count, uint64_t trip_count) {
  loom_region_t* body = loom_loop_like_body(loop);
  const uint16_t argument_offset =
      loom_value_fact_loop_carried_arg_offset(loop);
  memcpy(body_facts, init_facts, count * sizeof(*body_facts));
  for (uint64_t execution = 1; execution < trip_count; ++execution) {
    memcpy(current_facts, yielded_facts, count * sizeof(*current_facts));
    for (uint16_t i = 0; i < count; ++i) {
      loom_value_facts_t joined = loom_value_facts_unknown();
      IREE_RETURN_IF_ERROR(loom_value_fact_table_meet_for_type(
          table, module, types[i], table, body_facts[i], table,
          current_facts[i], &joined));
      body_facts[i] = joined;
    }
    IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_loop_region(
        table, module, loop, body, argument_offset, current_facts, count));
    loom_value_fact_table_collect_terminator_operands(
        table, yield, /*operand_offset=*/0, yielded_facts, count);
  }
  memcpy(current_facts, yielded_facts, count * sizeof(*current_facts));
  return loom_value_fact_table_compute_loop_region(
      table, module, loop, body, argument_offset, body_facts, count);
}

static iree_status_t loom_value_fact_table_compute_counted_loop_summary(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_loop_like_t loop, loom_loop_like_exits_t exits,
    iree_arena_allocator_t* scratch_arena, bool* out_changed) {
  loom_region_t* body = loom_loop_like_body(loop);
  const loom_op_t* yield = exits.yield;
  const uint16_t count = loom_value_fact_loop_state_count(loop);
  if (count == 0) {
    return loom_value_fact_table_compute_region_tree(table, module, body,
                                                     loop.op);
  }

  loom_value_facts_t* init_facts = NULL;
  loom_value_facts_t* current_facts = NULL;
  loom_type_t* types = NULL;
  IREE_RETURN_IF_ERROR(loom_value_fact_table_initialize_loop_state(
      table, module, loop, scratch_arena, &init_facts, &current_facts, &types));
  loom_value_fact_loop_equations_t forwarding;
  IREE_RETURN_IF_ERROR(loom_value_fact_table_initialize_loop_equations(
      table, module, loop, exits, scratch_arena, types, current_facts,
      &forwarding));

  loom_value_facts_t* yielded_facts = NULL;
  loom_value_facts_t* next_facts = NULL;
  IREE_RETURN_IF_ERROR(loom_value_fact_table_allocate_fact_array(
      scratch_arena, count, &yielded_facts));
  IREE_RETURN_IF_ERROR(loom_value_fact_table_allocate_fact_array(
      scratch_arena, count, &next_facts));

  uint16_t carried_arg_offset = loom_value_fact_loop_carried_arg_offset(loop);
  const loom_value_facts_t lower_bound =
      loom_value_fact_table_lookup(table, loom_loop_like_lower_bound(loop));
  const loom_value_facts_t upper_bound =
      loom_value_fact_table_lookup(table, loom_loop_like_upper_bound(loop));
  const loom_value_facts_t step =
      loom_value_fact_table_lookup(table, loom_loop_like_step(loop));
  // Counted ranges use mathematical cardinality; lowering guards a terminal
  // increment that would overflow. The widest span and smallest positive step
  // bound every execution even when the exact count is not known.
  uint64_t trip_count = 0;
  const bool trip_count_bounded = loom_value_fact_counted_loop_trip_count(
      lower_bound.range_lo, upper_bound.range_hi, step.range_lo, &trip_count);
  const loom_loop_trip_count_kind_t trip_count_kind =
      !trip_count_bounded ? LOOM_LOOP_TRIP_COUNT_UNKNOWN
      : trip_count == 0 || (loom_value_facts_is_exact(lower_bound) &&
                            loom_value_facts_is_exact(upper_bound) &&
                            loom_value_facts_is_exact(step))
          ? LOOM_LOOP_TRIP_COUNT_EXACT
          : LOOM_LOOP_TRIP_COUNT_BOUNDED;
  bool converged = false;
  bool exact_replayed = false;
  for (uint32_t feedback_round = 0;
       feedback_round < LOOM_VALUE_FACT_LOOP_MAX_ITERATIONS; ++feedback_round) {
    IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_loop_region(
        table, module, loop, body, carried_arg_offset, current_facts, count));
    // One body traversal establishes constant results and selector roots.
    // Operand-dependent equations still change during widening and replay.
    table->replaying = true;
    loom_value_fact_table_collect_terminator_operands(
        table, yield, /*operand_offset=*/0, yielded_facts, count);

    if (feedback_round == 0 && trip_count_bounded) {
      IREE_RETURN_IF_ERROR(loom_value_fact_loop_build_recurrences(
          table, module, loop, exits, scratch_arena, &forwarding.recurrences));
      forwarding.domain.trip_count = trip_count;
      forwarding.domain.trip_count_kind = trip_count_kind;
      if (trip_count_kind == LOOM_LOOP_TRIP_COUNT_EXACT && trip_count > 0 &&
          trip_count <= LOOM_VALUE_FACT_LOOP_MAX_ITERATIONS &&
          loom_value_fact_counted_loop_needs_exact_replay(
              table, module, loop, yield, types, &forwarding)) {
        IREE_RETURN_IF_ERROR(loom_value_fact_table_replay_counted_loop(
            table, module, loop, yield, types, init_facts, current_facts,
            yielded_facts, next_facts, count, trip_count));
        converged = true;
        exact_replayed = true;
        break;
      }
    }

    bool changed = false;
    IREE_RETURN_IF_ERROR(loom_value_fact_table_join_loop_backedge(
        table, module, types, init_facts, yielded_facts, current_facts, count,
        &forwarding, LOOM_VALUE_FACT_LOOP_OBSERVATION_BODY, feedback_round,
        next_facts, &changed));
    memcpy(current_facts, next_facts, count * sizeof(loom_value_facts_t));
    if (!changed) {
      converged = true;
      break;
    }
  }
  if (!converged) {
    loom_value_fact_loop_forget_state(types, count, current_facts);
    for (uint16_t i = 0; i < count; ++i) {
      current_facts[i] = loom_value_fact_loop_refine_recurrence(
          table, module, &forwarding, i, LOOM_VALUE_FACT_LOOP_OBSERVATION_BODY,
          current_facts[i]);
    }
    IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_loop_region(
        table, module, loop, body, carried_arg_offset, current_facts, count));
    loom_value_fact_table_collect_terminator_operands(
        table, yield, /*operand_offset=*/0, yielded_facts, count);
  }

  bool zero_trip =
      loom_loop_domain_proven_empty(lower_bound, upper_bound, step);
  bool at_least_one_trip =
      loom_loop_domain_proven_nonempty(lower_bound, upper_bound, step);

  loom_value_facts_t* result_facts = NULL;
  IREE_RETURN_IF_ERROR(loom_value_fact_table_allocate_fact_array(
      scratch_arena, count, &result_facts));
  loom_value_facts_t trip_facts = loom_value_facts_unknown();
  loom_value_facts_propagate_ternary_distribution(lower_bound, upper_bound,
                                                  step, &trip_facts);
  const loom_block_t* body_block = loom_region_const_entry_block(body);
  const loom_value_id_t* yielded_values = loom_op_const_operands(yield);
  const loom_value_slice_t initial_values = loom_loop_like_iter_args(loop);
  for (uint16_t i = 0; i < count; ++i) {
    if (zero_trip) {
      result_facts[i] = init_facts[i];
    } else if (exact_replayed) {
      result_facts[i] = current_facts[i];
    } else if (at_least_one_trip) {
      result_facts[i] = yielded_facts[i];
    } else {
      IREE_RETURN_IF_ERROR(loom_value_fact_table_meet_for_type(
          table, module, types[i], table, init_facts[i], table,
          yielded_facts[i], &result_facts[i]));
    }
    result_facts[i] = loom_value_fact_loop_refine_recurrence(
        table, module, &forwarding, i, LOOM_VALUE_FACT_LOOP_OBSERVATION_EXIT,
        result_facts[i]);
    // Uniform state at one iteration need not be uniform after invocations
    // exit on different iterations. Directly unchanged state is independent
    // of the trip count, as is a result proven exact by the scalar domain.
    const bool unchanged =
        yielded_values[i] ==
            loom_block_arg_id(body_block, carried_arg_offset + i) ||
        yielded_values[i] == initial_values.values[i];
    if (!zero_trip && !unchanged) {
      loom_value_facts_propagate_binary_distribution(
          result_facts[i], trip_facts, &result_facts[i]);
      if (loom_value_facts_is_lane_varying(result_facts[i])) {
        loom_value_facts_mark_lane_distribution_for_type(types[i],
                                                         &result_facts[i]);
      }
    }
  }
  return loom_value_fact_table_define_results(table, module, loop.op,
                                              result_facts, count, out_changed);
}

static iree_status_t loom_value_fact_condition_scratch_get(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_value_fact_condition_scratch_t** out_scratch) {
  loom_value_fact_condition_scratch_t* scratch = table->scratch.condition;
  if (!scratch) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate(
        table->transient_arena, sizeof(*scratch), (void**)&scratch));
    memset(scratch, 0, sizeof(*scratch));
    scratch->module = module;
    loom_condition_query_initialize(module, /*value_domain=*/NULL,
                                    table->transient_arena, &scratch->query);
    table->scratch.condition = scratch;
  }
  IREE_ASSERT_EQ(scratch->module, module,
                 "fact scope condition query must remain module-local");
  *out_scratch = scratch;
  return iree_ok_status();
}

static iree_status_t loom_value_fact_condition_projection_update(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_region_t* condition_region, loom_region_t* body,
    const loom_op_t* condition,
    const loom_value_fact_table_t* derivation_fact_table,
    loom_condition_edge_projection_t* projection) {
  const loom_block_t* body_block = loom_region_const_entry_block(body);
  loom_value_fact_condition_scratch_t* scratch = NULL;
  IREE_RETURN_IF_ERROR(
      loom_value_fact_condition_scratch_get(table, module, &scratch));
  IREE_RETURN_IF_ERROR(loom_condition_facts_query_complete(
      &scratch->query, derivation_fact_table,
      loom_op_const_operands(condition)[0], /*assumed_truth=*/true,
      &projection->source_derivation));
  return loom_condition_edge_projection_update_mapping(
      projection, module, condition_region, body_block,
      loom_op_const_operands(condition) + 1, body_block->arg_count);
}

static bool loom_value_fact_condition_operand_is_loop_carried(
    const loom_condition_edge_projection_t* projection,
    loom_condition_integer_operand_t operand) {
  if (operand.kind != LOOM_CONDITION_INTEGER_OPERAND_VALUE) {
    return false;
  }
  for (iree_host_size_t i = 0; i < projection->mapping_count; ++i) {
    if (projection->target_sources[i] == operand.value_id) {
      return true;
    }
  }
  return false;
}

// Retains coupled relations between loop-carried values. Unary bounds already
// remain available through the ordinary body condition scope and do not repair
// independently widened state. Ambient operands may depend on interprocedural
// boundary summaries; feeding those dependencies back into the recurrence can
// make an outer fixed point advance one endpoint per round.
static void loom_value_fact_condition_projection_retain_feedback_relations(
    loom_condition_edge_projection_t* projection) {
  loom_condition_fact_set_t* facts =
      &projection->source_derivation.integer_facts;
  iree_host_size_t retained_count = 0;
  for (iree_host_size_t i = 0; i < facts->integer_relation_count; ++i) {
    const loom_condition_integer_relation_t relation =
        facts->integer_relations[i];
    if (!loom_value_fact_condition_operand_is_loop_carried(projection,
                                                           relation.left) ||
        !loom_value_fact_condition_operand_is_loop_carried(projection,
                                                           relation.right)) {
      continue;
    }
    facts->integer_relations[retained_count++] = relation;
  }
  facts->integer_relation_count = retained_count;
  projection->visible_integer_relation_count = retained_count;
}

static iree_status_t loom_value_fact_table_retain_condition_body_facts(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_region_t* condition_region, loom_region_t* body,
    const loom_op_t* condition) {
  loom_condition_edge_projection_t* projection =
      loom_value_fact_table_lookup_mutable_region_condition_projection(table,
                                                                       body);
  const bool had_integer_relations =
      projection && projection->visible_integer_relation_count != 0;
  if (!condition) {
    if (projection) {
      loom_condition_edge_projection_reset(projection);
    }
    if (had_integer_relations) {
      --table->condition_integer_projection_count;
    }
    return iree_ok_status();
  }

  if (!projection) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate(
        table->transient_arena, sizeof(*projection), (void**)&projection));
    loom_condition_edge_projection_initialize(table->transient_arena,
                                              projection);
    IREE_RETURN_IF_ERROR(loom_value_fact_table_set_region_condition_projection(
        table, body, projection));
  }
  IREE_RETURN_IF_ERROR(loom_value_fact_condition_projection_update(
      table, module, condition_region, body, condition,
      /*derivation_fact_table=*/table, projection));
  const bool has_integer_relations =
      projection->visible_integer_relation_count != 0;
  if (had_integer_relations != has_integer_relations) {
    if (has_integer_relations) {
      ++table->condition_integer_projection_count;
    } else {
      --table->condition_integer_projection_count;
    }
  }
  return iree_ok_status();
}

static void loom_value_fact_table_refine_condition_body_args(
    loom_value_fact_table_t* table,
    const loom_condition_edge_projection_t* projection,
    const loom_op_t* condition, const loom_block_t* body_block,
    loom_value_facts_t* facts, uint16_t count) {
  bool condition_value = false;
  if (loom_value_facts_as_exact_bool(
          loom_value_fact_table_lookup(table,
                                       loom_op_const_operands(condition)[0]),
          &condition_value) &&
      !condition_value) {
    return;
  }
  for (uint16_t i = 0; i < count; ++i) {
    (void)loom_condition_edge_projection_apply_to_value_facts(
        projection, table, loom_block_arg_id(body_block, i), &facts[i]);
  }
}

static iree_status_t loom_value_fact_loop_build_condition_induction(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_loop_like_t loop, loom_loop_like_exits_t exits,
    iree_arena_allocator_t* scratch_arena,
    loom_value_fact_induction_t* out_induction) {
  const loom_value_id_t selector = loom_value_fact_table_query_identity(
      table, loom_op_const_operands(exits.condition)[0]);
  *out_induction = loom_value_fact_condition_loop_induction(
      table, module, loop, exits, selector, /*guard_truth=*/true);
  if (out_induction->value != LOOM_VALUE_ID_INVALID ||
      iree_any_bit_set(out_induction->flags,
                       LOOM_VALUE_FACT_INDUCTION_EXITS_AT_HEADER)) {
    return iree_ok_status();
  }

  // The expression owner supplies necessary guards without consulting the
  // first iteration's numeric facts. Those observations may change on the
  // backedge and cannot authorize a retained loop equation.
  loom_value_fact_condition_scratch_t* scratch = NULL;
  IREE_RETURN_IF_ERROR(
      loom_value_fact_condition_scratch_get(table, module, &scratch));
  loom_condition_derivation_t derivation;
  loom_condition_derivation_initialize(scratch_arena, &derivation);
  IREE_RETURN_IF_ERROR(loom_condition_facts_query_complete(
      &scratch->query, /*fact_table=*/NULL, selector, /*assumed_truth=*/true,
      &derivation));
  for (iree_host_size_t i = 0; i < derivation.boolean_fact_count; ++i) {
    const loom_condition_boolean_fact_t guard = derivation.boolean_facts[i];
    if (guard.value_id == selector) {
      continue;
    }
    const loom_value_fact_induction_t candidate =
        loom_value_fact_condition_loop_induction(table, module, loop, exits,
                                                 guard.value_id, guard.value);
    const loom_loop_recurrence_facts_t recurrence =
        loom_value_fact_induction_facts(table, module, &candidate);
    if (recurrence.trip_count_kind != LOOM_LOOP_TRIP_COUNT_UNKNOWN) {
      *out_induction = candidate;
      break;
    }
  }
  return iree_ok_status();
}

// The condition's tuple has separate true-edge and false-edge observations.
// Directly forwarded state identities receive the selected recurrence
// observation. Computations in the before region cover every header visit.
static void loom_value_fact_table_collect_condition_operands(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_block_t* header, const loom_op_t* condition,
    loom_value_id_t counter, loom_value_facts_t range,
    const loom_value_fact_loop_equations_t* equations,
    loom_value_fact_loop_observation_t observation, loom_value_facts_t* facts,
    uint16_t count) {
  loom_value_fact_table_collect_terminator_operands(
      table, condition, /*operand_offset=*/1, facts, count);
  const loom_value_id_t* operands = loom_op_const_operands(condition);
  for (uint16_t i = 0; i < count; ++i) {
    const loom_value_id_t identity =
        loom_value_fact_table_query_identity(table, operands[1 + i]);
    if (identity == counter) {
      facts[i] = loom_value_facts_clamp_domain(facts[i], range.range_lo,
                                               range.range_hi);
    }
    const loom_value_t* value = loom_module_value(module, identity);
    if (loom_value_is_block_arg(value) &&
        loom_value_def_block(value) == header) {
      facts[i] = loom_value_fact_loop_refine_recurrence(
          table, module, equations, loom_value_def_index(value), observation,
          facts[i]);
    }
  }
}

// An outside capture is invariant. A header argument is invariant when its
// own backedge restores the initial input or directly forwards that argument
// through a body slot. Both slot indices come from the SSA definitions.
static bool loom_value_fact_condition_result_is_unchanged(
    const loom_module_t* module, loom_value_slice_t initial,
    loom_loop_like_exits_t exits, uint16_t result_index) {
  const loom_block_t* header = exits.condition->parent_block;
  const loom_value_id_t* forwarded =
      loom_op_const_operands(exits.condition) + 1;
  const loom_value_t* value =
      loom_module_value(module, forwarded[result_index]);
  if (!loom_value_is_block_arg(value)) {
    return loom_value_def_op(value)->parent_block != header;
  }
  if (loom_value_def_block(value) != header) {
    return true;
  }
  const uint16_t slot = loom_value_def_index(value);
  const loom_value_id_t backedge = loom_op_const_operands(exits.yield)[slot];
  if (backedge == initial.values[slot]) {
    return true;
  }
  const loom_value_t* source = loom_module_value(module, backedge);
  return loom_value_is_block_arg(source) &&
         loom_value_def_block(source) == exits.yield->parent_block &&
         forwarded[loom_value_def_index(source)] == forwarded[result_index];
}

// A bit-clearing loop counts visits if its other state advances by one.
// A predicate visits the body at most once, so a literal seed and its
// folded successor also establish the equation, including across wrap.
static bool loom_value_fact_loop_counts_bits(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    loom_loop_like_t loop, const loom_op_t* yield, const loom_type_t* types,
    const loom_value_fact_loop_equations_t* equations) {
  const uint16_t mask = equations->domain.index;
  const uint16_t tally = 1 - mask;
  if (loom_value_fact_recurrence_increments_by_one(
          loom_value_fact_recurrence_set_lookup(&equations->recurrences,
                                                tally))) {
    return true;
  }
  if (loom_type_element_type(types[mask]) != LOOM_SCALAR_TYPE_I1) {
    return false;
  }
  const loom_value_fact_recurrence_operand_t seed =
      loom_value_fact_recurrence_operand_make(
          table, module, loom_loop_like_iter_args(loop).values[tally]);
  const loom_value_fact_recurrence_operand_t next =
      loom_value_fact_recurrence_operand_make(
          table, module, loom_op_const_operands(yield)[tally]);
  if (!seed.is_literal || !next.is_literal) {
    return false;
  }
  const int32_t width =
      loom_scalar_type_bitwidth(loom_type_element_type(types[tally]));
  const uint64_t delta = (uint64_t)next.literal - (uint64_t)seed.literal;
  return (delta & (UINT64_MAX >> (64 - width))) == 1;
}

static iree_status_t loom_value_fact_table_compute_condition_loop_summary(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_loop_like_t loop, loom_loop_like_exits_t exits,
    iree_arena_allocator_t* scratch_arena, bool* out_changed) {
  loom_region_t* condition_region = loom_loop_like_condition_region(loop);
  loom_region_t* body = loom_loop_like_body(loop);
  const loom_op_t* condition = exits.condition;
  const loom_op_t* yield = exits.yield;
  const uint16_t header_count = loom_value_fact_loop_state_count(loop);
  const uint16_t result_count = loop.op->result_count;
  const loom_block_t* header = loom_region_const_entry_block(condition_region);

  loom_value_facts_t* init_facts = NULL;
  loom_value_facts_t* current_facts = NULL;
  loom_type_t* types = NULL;
  IREE_RETURN_IF_ERROR(loom_value_fact_table_initialize_loop_state(
      table, module, loop, scratch_arena, &init_facts, &current_facts, &types));

  loom_value_fact_loop_equations_t forwarding;
  IREE_RETURN_IF_ERROR(loom_value_fact_table_initialize_loop_equations(
      table, module, loop, exits, scratch_arena, types, current_facts,
      &forwarding));

  loom_value_facts_t* forwarded_facts = NULL;
  loom_value_facts_t* yielded_facts = NULL;
  loom_value_facts_t* next_facts = NULL;
  IREE_RETURN_IF_ERROR(loom_value_fact_table_allocate_fact_array(
      scratch_arena, result_count, &forwarded_facts));
  IREE_RETURN_IF_ERROR(loom_value_fact_table_allocate_fact_array(
      scratch_arena, header_count, &yielded_facts));
  IREE_RETURN_IF_ERROR(loom_value_fact_table_allocate_fact_array(
      scratch_arena, header_count, &next_facts));

  // The successful condition edge is part of the loop transfer. Derive only
  // consequences independent of the evolving loop envelope: using a
  // provisional exact value to select one arm of an or/xor condition can
  // otherwise make that value self-reinforcing. The stable derivation remains
  // solve-local and never publishes provisional state to other consumers.
  loom_condition_edge_projection_t feedback_projection;
  loom_condition_edge_projection_initialize(scratch_arena,
                                            &feedback_projection);
  const loom_block_t* body_block = loom_region_const_entry_block(body);
  IREE_RETURN_IF_ERROR(loom_value_fact_condition_projection_update(
      table, module, condition_region, body, condition,
      /*derivation_fact_table=*/NULL, &feedback_projection));
  loom_value_fact_condition_projection_retain_feedback_relations(
      &feedback_projection);

  loom_value_fact_induction_t induction = {.value = LOOM_VALUE_ID_INVALID};
  loom_loop_recurrence_facts_t recurrence =
      loom_value_fact_induction_facts(table, module, &induction);
  bool converged = false;
  for (uint32_t feedback_round = 0;
       feedback_round < LOOM_VALUE_FACT_LOOP_MAX_ITERATIONS; ++feedback_round) {
    IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_loop_region(
        table, module, loop, condition_region, /*arg_offset=*/0, current_facts,
        header_count));
    loom_value_fact_table_collect_condition_operands(
        table, module, header, condition, induction.value,
        recurrence.body_values, &forwarding,
        LOOM_VALUE_FACT_LOOP_OBSERVATION_BODY, forwarded_facts, result_count);

    loom_value_fact_table_refine_condition_body_args(
        table, &feedback_projection, condition, body_block, forwarded_facts,
        result_count);

    IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_loop_region(
        table, module, loop, body, /*arg_offset=*/0, forwarded_facts,
        result_count));
    // Both regions have established constant results and selector roots.
    // Operand-dependent facts may still need another condition/body evaluation.
    table->replaying = true;
    loom_value_fact_table_collect_terminator_operands(
        table, yield, /*operand_offset=*/0, yielded_facts, header_count);

    if (feedback_round == 0) {
      IREE_RETURN_IF_ERROR(loom_value_fact_loop_build_condition_induction(
          table, module, loop, exits, scratch_arena, &induction));
      recurrence = loom_value_fact_induction_facts(table, module, &induction);
      if (induction.value != LOOM_VALUE_ID_INVALID) {
        forwarding.domain.index =
            loom_value_def_index(loom_module_value(module, induction.value));
        forwarding.domain.range = recurrence.values;
      }
      if (recurrence.trip_count_kind != LOOM_LOOP_TRIP_COUNT_UNKNOWN) {
        IREE_RETURN_IF_ERROR(loom_value_fact_loop_build_recurrences(
            table, module, loop, exits, scratch_arena,
            &forwarding.recurrences));
        forwarding.domain.trip_count = recurrence.trip_count;
        forwarding.domain.trip_count_kind = recurrence.trip_count_kind;
        // Preserve the tally equation after the solve releases its scratch.
        if (induction.update ==
                LOOM_VALUE_FACT_INDUCTION_UPDATE_CLEAR_LOWEST_BIT &&
            header_count == 2 &&
            loom_value_fact_loop_counts_bits(table, module, loop, yield, types,
                                             &forwarding)) {
          induction.flags |= LOOM_VALUE_FACT_INDUCTION_COUNTS_BITS;
        }
      }
      IREE_RETURN_IF_ERROR(loom_value_fact_table_set_condition_induction(
          table, condition_region, induction));
    }
    if (recurrence.trip_count_kind == LOOM_LOOP_TRIP_COUNT_EXACT &&
        recurrence.trip_count == 0) {
      // The before region has already run with initial state. A dead body
      // cannot contribute a backedge or change its forwarded exit values.
      converged = true;
      break;
    }
    bool changed = false;
    IREE_RETURN_IF_ERROR(loom_value_fact_table_join_loop_backedge(
        table, module, types, init_facts, yielded_facts, current_facts,
        header_count, &forwarding, LOOM_VALUE_FACT_LOOP_OBSERVATION_HEADER,
        feedback_round, next_facts, &changed));
    if (header_count != 0) {
      memcpy(current_facts, next_facts,
             header_count * sizeof(loom_value_facts_t));
    }
    if (!changed) {
      converged = true;
      break;
    }
  }
  if (!converged) {
    loom_value_fact_loop_forget_state(types, header_count, current_facts);
    if (forwarding.domain.index != UINT16_MAX) {
      current_facts[forwarding.domain.index] = recurrence.values;
    }
    for (uint16_t i = 0; i < header_count; ++i) {
      current_facts[i] = loom_value_fact_loop_refine_recurrence(
          table, module, &forwarding, i,
          LOOM_VALUE_FACT_LOOP_OBSERVATION_HEADER, current_facts[i]);
    }
    IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_loop_region(
        table, module, loop, condition_region, /*arg_offset=*/0, current_facts,
        header_count));
    loom_value_fact_table_collect_condition_operands(
        table, module, header, condition, induction.value,
        recurrence.body_values, &forwarding,
        LOOM_VALUE_FACT_LOOP_OBSERVATION_BODY, forwarded_facts, result_count);

    loom_value_fact_table_refine_condition_body_args(
        table, &feedback_projection, condition, body_block, forwarded_facts,
        result_count);

    IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_loop_region(
        table, module, loop, body, /*arg_offset=*/0, forwarded_facts,
        result_count));
  }

  IREE_RETURN_IF_ERROR(loom_value_fact_table_retain_condition_body_facts(
      table, module, condition_region, body, condition));
  loom_value_fact_table_collect_condition_operands(
      table, module, header, condition, induction.value, recurrence.exit_value,
      &forwarding, LOOM_VALUE_FACT_LOOP_OBSERVATION_EXIT, forwarded_facts,
      result_count);
  const loom_value_facts_t condition_facts = loom_value_fact_table_lookup(
      table, loom_op_const_operands(exits.condition)[0]);
  const loom_value_slice_t initial = loom_loop_like_iter_args(loop);
  for (uint16_t i = 0; i < result_count; ++i) {
    const bool unchanged = loom_value_fact_condition_result_is_unchanged(
        module, initial, exits, i);
    if (!unchanged) {
      loom_value_facts_propagate_binary_distribution(
          forwarded_facts[i], condition_facts, &forwarded_facts[i]);
      if (loom_value_facts_is_lane_varying(forwarded_facts[i])) {
        const loom_type_t result_type =
            loom_module_value_type(module, loom_op_const_results(loop.op)[i]);
        loom_value_facts_mark_lane_distribution_for_type(result_type,
                                                         &forwarded_facts[i]);
      }
    }
  }
  return loom_value_fact_table_define_results(
      table, module, loop.op, forwarded_facts, result_count, out_changed);
}

// Without a backedge the header sees just its initial state. A counted loop
// can complete only by skipping its body. A condition loop must first
// evaluate its header, which can compute a different tuple for the false
// edge. A nonlocal header exit supplies neither a body nor a result tuple.
static iree_status_t loom_value_fact_table_compute_loop_without_feedback(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_loop_like_t loop, loom_loop_like_exits_t exits,
    iree_arena_allocator_t* scratch_arena, bool* out_changed) {
  loom_region_t* body = loom_loop_like_body(loop);
  loom_region_t* header = loom_loop_like_condition_region(loop);
  const loom_value_slice_t initial = loom_loop_like_iter_args(loop);
  const uint16_t count = loop.op->result_count;
  loom_value_facts_t* values = NULL;
  IREE_RETURN_IF_ERROR(loom_value_fact_table_allocate_fact_array(
      scratch_arena, iree_max(initial.count, count), &values));
  for (uint16_t i = 0; i < initial.count; ++i) {
    values[i] = loom_value_fact_table_lookup(table, initial.values[i]);
  }

  bool completes = loom_single_block_region_is_terminated(body);
  if (header) {
    // Removing either terminator invalidates any previously inferred cycle.
    if (loom_value_fact_table_lookup_condition_induction(table, header)) {
      IREE_RETURN_IF_ERROR(loom_value_fact_table_set_condition_induction(
          table, header,
          (loom_value_fact_induction_t){.value = LOOM_VALUE_ID_INVALID}));
    }
    IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_loop_region(
        table, module, loop, header, 0, values, initial.count));
    IREE_RETURN_IF_ERROR(loom_value_fact_table_retain_condition_body_facts(
        table, module, header, body, completes ? exits.condition : NULL));
    if (exits.condition) {
      loom_value_fact_table_collect_terminator_operands(
          table, exits.condition, /*operand_offset=*/1, values, count);
      completes &= !loom_value_facts_is_true(loom_value_fact_table_lookup(
          table, loom_op_const_operands(exits.condition)[0]));
    } else {
      completes = false;
      for (uint16_t i = 0; i < count; ++i) {
        values[i] = loom_value_facts_unknown();
      }
    }
  } else {
    completes &= !loom_loop_domain_proven_nonempty(
        loom_value_fact_table_lookup(table, loom_loop_like_lower_bound(loop)),
        loom_value_fact_table_lookup(table, loom_loop_like_upper_bound(loop)),
        loom_value_fact_table_lookup(table, loom_loop_like_step(loop)));
  }
  IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_loop_region(
      table, module, loop, body, loom_value_fact_loop_carried_arg_offset(loop),
      values, count));
  return loom_value_fact_table_define_results(
      table, module, loop.op, values, completes ? count : 0, out_changed);
}

iree_status_t loom_value_fact_table_compute_loop_like_summary(
    loom_value_fact_table_t* table, const loom_module_t* module, loom_op_t* op,
    const loom_op_vtable_t* vtable, bool* out_changed) {
  const loom_loop_like_t loop = {.op = op, .vtable = vtable->loop_like};
  IREE_RETURN_IF_ERROR(loom_value_fact_table_enable_replay_generations(table));
  // Each solve owns its working tuples and equations, so a reentrant child
  // releases only its own scratch. Published facts copy extension IDs into
  // table-owned entries; extension payloads and condition projections retain
  // the fact scope's lifetime.
  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(table->transient_arena->block_pool, &scratch_arena);
  // An enclosing solve can already be replaying this entire subtree. Restore
  // that state on failure as well as success so later edits refresh roots.
  const bool was_replaying = table->replaying;
  loom_value_fact_loop_replay_t replay;
  bool reused = false;
  iree_status_t status = loom_value_fact_loop_replay_begin(
      table, module, op, &scratch_arena, &replay, &reused);
  if (iree_status_is_ok(status)) {
    if (!reused) {
      const loom_loop_like_exits_t exits = loom_loop_like_exits(vtable, op);
      const bool has_header = !loom_loop_like_has_counted_range(loop);
      if (!exits.yield || (has_header && !exits.condition)) {
        status = loom_value_fact_table_compute_loop_without_feedback(
            table, module, loop, exits, &scratch_arena, out_changed);
      } else if (has_header) {
        status = loom_value_fact_table_compute_condition_loop_summary(
            table, module, loop, exits, &scratch_arena, out_changed);
      } else {
        status = loom_value_fact_table_compute_counted_loop_summary(
            table, module, loop, exits, &scratch_arena, out_changed);
      }
    } else if (out_changed) {
      *out_changed = false;
    }
    iree_status_t end_status = loom_value_fact_loop_replay_end(
        table, &replay, iree_status_is_ok(status));
    status = iree_status_join(status, end_status);
  }
  table->replaying = was_replaying;
  iree_arena_deinitialize(&scratch_arena);
  return status;
}
