// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/kernel_synchronization_legality.h"

#include "iree/base/internal/arena.h"
#include "loom/analysis/control_uniformity.h"
#include "loom/analysis/loop_domain.h"
#include "loom/analysis/movement.h"
#include "loom/analysis/scc.h"
#include "loom/analysis/storage_access.h"
#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/kernel/launch_config.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scf/ops.h"
#include "loom/util/adaptive_sort.h"
#include "loom/util/cfg_graph.h"
#include "loom/util/fact_cfg.h"

//===----------------------------------------------------------------------===//
// State and helpers
//===----------------------------------------------------------------------===//

typedef struct loom_kernel_synchronization_legality_state_t {
  // Module whose function body is being checked.
  const loom_module_t* module;

  // Function-like symbol whose body is being checked.
  loom_func_like_t function;

  // Caller-owned analysis options.
  const loom_kernel_synchronization_legality_options_t* options;

  // Call-scoped arena owning all legality analysis storage.
  iree_arena_allocator_t* arena;

  // Diagnostic and stream counters, or NULL for a participation-only walk.
  loom_kernel_synchronization_legality_result_t* result;

  // Caller-owned function-local value facts.
  const loom_value_fact_table_t* fact_table;

  // Tail link for streams in order of first asynchronous operation.
  loom_kernel_async_stream_t** next_stream;

  // Scope-aware proof of enclosing control for collectives and exits.
  loom_control_uniformity_info_t control_uniformity;

  // Widest required scope. Ordinary code needs no exit proof.
  loom_value_fact_uniform_scope_t maximum_scope;

  // Optional projection of the first loss of participation in a block.
  struct {
    // Scope requested by the consumer, or NONE when no positions are needed.
    loom_value_fact_uniform_scope_t scope;
    // Arena-backed block positions, sorted when the walk completes.
    loom_control_partial_block_t* blocks;
    // Number of restrictions recorded.
    iree_host_size_t count;
    // Capacity of blocks.
    iree_host_size_t capacity;
  } partial;

  // True once the movement analysis in result has been populated.
  bool movement_analysis_ready;

  // True once a user legality diagnostic was emitted and the walk should stop.
  bool failed;
} loom_kernel_synchronization_legality_state_t;

typedef loom_kernel_async_group_t loom_kernel_synchronization_legality_group_t;
typedef loom_kernel_async_transfer_t
    loom_kernel_synchronization_legality_endpoint_t;

typedef struct loom_kernel_synchronization_legality_stream_t {
  // Groups committed in the current block, in program order.
  loom_kernel_synchronization_legality_group_t* groups;

  // Number of committed groups in groups.
  iree_host_size_t count;

  // Prefix retired by waits. Every later group remains pending.
  iree_host_size_t completed_group_count;

  // Async endpoints issued by transfer ops, in program order.
  loom_kernel_synchronization_legality_endpoint_t* endpoints;

  // Number of issued entries in endpoints.
  iree_host_size_t endpoint_count;

  // Prefix of endpoints committed to groups.
  iree_host_size_t committed_endpoint_count;

  // Prefix belonging to retired groups. Later endpoints remain pending,
  // including transfers that have not yet been committed to a group.
  iree_host_size_t completed_endpoint_count;
} loom_kernel_synchronization_legality_stream_t;

// A sequence can require all lanes at a collective, or lose some of them
// before reaching the next sequence. Keep the strongest collective requirement
// and the least uniform escape for each destination. A catch can intercept
// a raise without intercepting a return.
typedef struct loom_kernel_partial_exit_t {
  // Operation whose control can select only part of the collective scope.
  const loom_op_t* controller;
  // Selector named by the control proof, or LOOM_VALUE_ID_INVALID.
  loom_value_id_t selector;
  // Role of the selector in the control proof.
  uint8_t source;
  // Smallest affected collective scope, or NONE if participation is uniform.
  uint8_t scope;
} loom_kernel_partial_exit_t;

typedef struct loom_kernel_participation_t {
  // A collective requiring the largest uniform scope in the sequence.
  const loom_op_t* collective;
  // Uniformity required by that collective, or NONE if no collective occurs.
  loom_value_fact_uniform_scope_t required;
  // Some path returns, possibly only for lanes that bypassed a raise.
  bool may_return;
  // Callable return that can skip a subsequent collective.
  loom_kernel_partial_exit_t returns;
  // Deliberate raise that can skip a collective until the matching catch.
  loom_kernel_partial_exit_t raises;
} loom_kernel_participation_t;

static iree_string_view_t loom_kernel_synchronization_legality_op_name(
    const loom_module_t* module, const loom_op_t* op) {
  if (!op) {
    return IREE_SV("<null>");
  }
  const loom_op_vtable_t* vtable = loom_op_vtable(module, op);
  if (!vtable) {
    return IREE_SV("<unknown>");
  }
  return loom_op_vtable_name(vtable);
}

static iree_string_view_t loom_kernel_synchronization_legality_value_name(
    const loom_module_t* module, loom_value_id_t value_id) {
  if (value_id == LOOM_VALUE_ID_INVALID) {
    return IREE_SV("<unexposed>");
  }
  if (value_id >= module->values.count) {
    return IREE_SV("<invalid>");
  }
  const iree_string_view_t name = loom_module_value_name(module, value_id);
  return iree_string_view_is_empty(name) ? IREE_SV("<unnamed>") : name;
}

static iree_string_view_t loom_kernel_synchronization_legality_phase_name(
    const loom_kernel_synchronization_legality_state_t* state) {
  if (!iree_string_view_is_empty(state->options->phase_name)) {
    return state->options->phase_name;
  }
  return IREE_SV("kernel-synchronization-legality");
}

static iree_status_t loom_kernel_synchronization_legality_emit(
    loom_kernel_synchronization_legality_state_t* state, const loom_op_t* op,
    const loom_error_def_t* error, const loom_diagnostic_param_t* params,
    iree_host_size_t param_count) {
  state->failed = true;
  loom_diagnostic_emission_t emission = {
      .op = op,
      .error = error,
      .params = params,
      .param_count = param_count,
  };
  ++state->result->error_count;
  return iree_diagnostic_emit(state->options->emitter, &emission);
}

static iree_status_t loom_kernel_synchronization_legality_fail(
    loom_kernel_synchronization_legality_state_t* state, const loom_op_t* op,
    const loom_error_def_t* error) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(
          loom_kernel_synchronization_legality_op_name(state->module, op)),
      loom_param_string(loom_kernel_synchronization_legality_phase_name(state)),
  };
  return loom_kernel_synchronization_legality_emit(state, op, error, params,
                                                   IREE_ARRAYSIZE(params));
}

static iree_status_t
loom_kernel_synchronization_legality_fail_movement_rejection(
    loom_kernel_synchronization_legality_state_t* state, const loom_op_t* op,
    uint64_t rejection_bits) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(
          loom_kernel_synchronization_legality_op_name(state->module, op)),
      loom_param_string(loom_kernel_synchronization_legality_phase_name(state)),
      loom_param_u64(rejection_bits),
  };
  return loom_kernel_synchronization_legality_emit(
      state, op, LOOM_ERR_LOWERING_024, params, IREE_ARRAYSIZE(params));
}

static iree_status_t loom_kernel_synchronization_legality_fail_newer_groups(
    loom_kernel_synchronization_legality_state_t* state, const loom_op_t* op,
    int64_t actual_newer_groups, iree_host_size_t expected_newer_groups) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(
          loom_kernel_synchronization_legality_op_name(state->module, op)),
      loom_param_string(loom_kernel_synchronization_legality_phase_name(state)),
      loom_param_i64(actual_newer_groups),
      loom_param_u64((uint64_t)expected_newer_groups),
  };
  return loom_kernel_synchronization_legality_emit(
      state, op, LOOM_ERR_LOWERING_031, params, IREE_ARRAYSIZE(params));
}

static iree_status_t loom_kernel_synchronization_legality_fail_memory_space(
    loom_kernel_synchronization_legality_state_t* state, const loom_op_t* op,
    iree_string_view_t operand_name, const loom_movement_endpoint_t* endpoint,
    iree_string_view_t expected_constraint) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(operand_name),
      loom_param_type(endpoint->type),
      loom_param_string(expected_constraint),
  };
  return loom_kernel_synchronization_legality_emit(
      state, op, LOOM_ERR_TYPE_003, params, IREE_ARRAYSIZE(params));
}

static loom_value_fact_uniform_scope_t loom_kernel_collective_uniform_scope(
    const loom_kernel_synchronization_legality_state_t* state,
    const loom_op_t* op) {
  loom_atomic_scope_t scope = LOOM_ATOMIC_SCOPE_COUNT_;
  switch (op->kind) {
    case LOOM_OP_BUFFER_ALLOCA_INIT:
      return loom_buffer_alloca_init_memory_space(op) ==
                     LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP
                 ? LOOM_VALUE_FACT_UNIFORM_SCOPE_WORKGROUP
                 : LOOM_VALUE_FACT_UNIFORM_SCOPE_NONE;
    case LOOM_OP_KERNEL_ASYNC_CLUSTER_GATHER:
    case LOOM_OP_KERNEL_ASYNC_CLUSTER_GATHER_MASK:
      return LOOM_VALUE_FACT_UNIFORM_SCOPE_CLUSTER;
    case LOOM_OP_KERNEL_BARRIER:
      scope = loom_kernel_barrier_scope(op);
      break;
    case LOOM_OP_KERNEL_BARRIER_ARRIVE:
      scope = loom_kernel_barrier_arrive_scope(op);
      break;
    case LOOM_OP_KERNEL_BARRIER_WAIT: {
      const loom_value_t* phase =
          loom_module_value(state->module, loom_kernel_barrier_wait_phase(op));
      scope = loom_kernel_barrier_arrive_scope(loom_value_def_op(phase));
      break;
    }
    default:
      return LOOM_VALUE_FACT_UNIFORM_SCOPE_NONE;
  }
  return scope == LOOM_ATOMIC_SCOPE_SUBGROUP
             ? LOOM_VALUE_FACT_UNIFORM_SCOPE_SUBGROUP
             : LOOM_VALUE_FACT_UNIFORM_SCOPE_WORKGROUP;
}

static iree_status_t loom_kernel_synchronization_legality_fail_control(
    loom_kernel_synchronization_legality_state_t* state, const loom_op_t* op,
    loom_value_fact_uniform_scope_t required_scope,
    loom_control_uniformity_failure_t failure) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(
          loom_kernel_synchronization_legality_op_name(state->module, op)),
      loom_param_string(loom_control_uniformity_scope_name(required_scope)),
      loom_param_string(loom_control_uniformity_source_name(failure.source)),
      loom_param_string(loom_kernel_synchronization_legality_value_name(
          state->module, failure.control_value)),
      loom_param_string(loom_kernel_synchronization_legality_op_name(
          state->module, failure.control_op)),
      loom_param_string(loom_control_uniformity_fact_distribution_name(
          failure.control_facts)),
  };
  return loom_kernel_synchronization_legality_emit(
      state, op, LOOM_ERR_STRUCTURE_038, params, IREE_ARRAYSIZE(params));
}

static loom_kernel_partial_exit_t loom_kernel_partial_exit(
    const loom_kernel_synchronization_legality_state_t* state,
    const loom_op_t* op) {
  // A kernel exit without a body has no return terminator on which to
  // query the participation of the taken edge.
  const loom_value_id_t predicate = loom_kernel_exit_isa(op)
                                        ? loom_kernel_exit_condition(op)
                                        : LOOM_VALUE_ID_INVALID;
  loom_value_facts_t predicate_facts = loom_value_facts_unknown();
  if (predicate != LOOM_VALUE_ID_INVALID) {
    predicate_facts =
        loom_value_fact_table_lookup(state->fact_table, predicate);
    if (loom_value_facts_is_false(predicate_facts)) {
      return (loom_kernel_partial_exit_t){0};
    }
  }
  // A proof at the widest scope also covers every smaller scope.
  loom_kernel_partial_exit_t exit = {0};
  for (loom_value_fact_uniform_scope_t scope = state->maximum_scope;
       scope > LOOM_VALUE_FACT_UNIFORM_SCOPE_NONE; --scope) {
    loom_control_uniformity_failure_t failure;
    if (predicate != LOOM_VALUE_ID_INVALID &&
        !loom_value_facts_is_uniform_at_scope(predicate_facts, scope)) {
      exit = (loom_kernel_partial_exit_t){
          .controller = op,
          .selector = predicate,
          .source = LOOM_CONTROL_UNIFORMITY_SOURCE_REGION_SELECTOR,
          .scope = scope};
    } else if (!loom_control_uniformity_prove_enclosing(
                   &state->control_uniformity, op, scope, &failure)) {
      exit = (loom_kernel_partial_exit_t){.controller = failure.control_op,
                                          .selector = failure.control_value,
                                          .source = failure.source,
                                          .scope = scope};
    } else {
      break;
    }
  }
  return exit;
}

static loom_kernel_partial_exit_t loom_kernel_least_uniform_exit(
    loom_kernel_partial_exit_t lhs, loom_kernel_partial_exit_t rhs) {
  return !lhs.scope || (rhs.scope && rhs.scope < lhs.scope) ? rhs : lhs;
}

static loom_kernel_partial_exit_t loom_kernel_participation_exit(
    const loom_kernel_participation_t* summary) {
  return loom_kernel_least_uniform_exit(summary->returns, summary->raises);
}

// Alternatives contribute their own collectives and exits independently.
static void loom_kernel_participation_union(
    loom_kernel_participation_t* summary,
    const loom_kernel_participation_t* next) {
  if (next->required > summary->required) {
    summary->collective = next->collective;
    summary->required = next->required;
  }
  summary->may_return |= next->may_return;
  summary->returns =
      loom_kernel_least_uniform_exit(summary->returns, next->returns);
  summary->raises =
      loom_kernel_least_uniform_exit(summary->raises, next->raises);
}

// Sequential execution and loop backedges also require that the prefix
// has not already removed an arbitrary subset of the collective participants.
static iree_status_t loom_kernel_check_continuation(
    loom_kernel_synchronization_legality_state_t* state,
    loom_kernel_partial_exit_t exit, loom_kernel_participation_t* suffix) {
  // A handler can rejoin lanes that skipped a later return. The return
  // inherited the restricted participation even when its own guard was uniform.
  if (suffix->may_return) {
    suffix->returns = loom_kernel_least_uniform_exit(suffix->returns, exit);
  }
  if (!exit.scope || exit.scope > suffix->required) {
    return iree_ok_status();
  }
  const loom_control_uniformity_failure_t failure = {
      .control_op = exit.controller,
      .control_value = exit.selector,
      .control_facts =
          exit.selector == LOOM_VALUE_ID_INVALID
              ? loom_value_facts_unknown()
              : loom_value_fact_table_lookup(state->fact_table, exit.selector),
      .source = exit.source,
  };
  return loom_kernel_synchronization_legality_fail_control(
      state, suffix->collective, suffix->required, failure);
}

// Endpoint placement is checked after composition and specialization, using the
// same retained movement facts as the lifetime checks below. Source helpers can
// borrow views whose memory spaces are supplied by their callers.
static iree_status_t loom_kernel_synchronization_legality_check_memory_spaces(
    loom_kernel_synchronization_legality_state_t* state,
    const loom_movement_request_t* request) {
  const loom_value_fact_memory_space_t source_space =
      request->source.memory_space;
  const loom_value_fact_memory_space_t dest_space = request->dest.memory_space;
  if (request->direction == LOOM_KERNEL_DIRECTION_WORKGROUP_TO_GLOBAL) {
    if (source_space != LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) {
      return loom_kernel_synchronization_legality_fail_memory_space(
          state, request->op, IREE_SV("source"), &request->source,
          IREE_SV("workgroup memory-space fact"));
    }
    if (dest_space != LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL &&
        dest_space != LOOM_VALUE_FACT_MEMORY_SPACE_DESCRIPTOR) {
      return loom_kernel_synchronization_legality_fail_memory_space(
          state, request->op, IREE_SV("dest"), &request->dest,
          IREE_SV("global or descriptor memory-space fact"));
    }
  } else {
    if (source_space != LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL &&
        source_space != LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT &&
        source_space != LOOM_VALUE_FACT_MEMORY_SPACE_DESCRIPTOR) {
      return loom_kernel_synchronization_legality_fail_memory_space(
          state, request->op, IREE_SV("source"), &request->source,
          IREE_SV("global, constant, or descriptor memory-space fact"));
    }
    if (dest_space != LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) {
      return loom_kernel_synchronization_legality_fail_memory_space(
          state, request->op, IREE_SV("dest"), &request->dest,
          IREE_SV("workgroup memory-space fact"));
    }
  }
  return iree_ok_status();
}

static bool loom_kernel_synchronization_legality_use_is_wait(
    const loom_use_t* use) {
  return loom_kernel_async_wait_isa(loom_use_user_op(*use));
}

static iree_status_t loom_kernel_synchronization_legality_check_group_uses(
    loom_kernel_synchronization_legality_state_t* state, const loom_op_t* op,
    loom_value_id_t group_id) {
  const loom_value_t* group_value = loom_module_value(state->module, group_id);
  if (group_value->use_count == 0) {
    return loom_kernel_synchronization_legality_fail(state, op,
                                                     LOOM_ERR_LOWERING_022);
  }
  const loom_use_t* use = NULL;
  loom_value_for_each_use(group_value, use) {
    if (!loom_kernel_synchronization_legality_use_is_wait(use)) {
      return loom_kernel_synchronization_legality_fail(state, op,
                                                       LOOM_ERR_LOWERING_023);
    }
  }
  return iree_ok_status();
}

static iree_status_t
loom_kernel_synchronization_legality_ensure_movement_analysis(
    loom_kernel_synchronization_legality_state_t* state) {
  if (state->movement_analysis_ready) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_movement_analysis_initialize(
      state->fact_table, state->options->value_domain, state->arena,
      &state->result->movement));
  IREE_RETURN_IF_ERROR(
      loom_movement_analysis_analyze(&state->result->movement));
  state->movement_analysis_ready = true;
  return iree_ok_status();
}

static bool loom_kernel_synchronization_legality_exact_value(
    const loom_kernel_synchronization_legality_state_t* state,
    loom_value_id_t value_id, int64_t expected_value) {
  if (value_id == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  int64_t actual_value = 0;
  return loom_value_facts_as_exact_i64(
             loom_value_fact_table_lookup(state->fact_table, value_id),
             &actual_value) &&
         actual_value == expected_value;
}

static bool loom_kernel_synchronization_legality_cluster_shape(
    const loom_kernel_synchronization_legality_state_t* state,
    loom_target_workgroup_cluster_size_t* out_size, uint32_t* out_volume) {
  *out_size = (loom_target_workgroup_cluster_size_t){0};
  *out_volume = 0;
  if (!loom_kernel_def_isa(state->function.op) ||
      !loom_kernel_def_static_workgroup_cluster_size_from_facts(
          state->module, state->function.op, state->fact_table, out_size)) {
    return false;
  }

  // gfx1250 encodes at most sixteen participant ranks in the semantic set.
  // Reject each dimension before multiplication so malformed large extents
  // cannot overflow while proving the bounded product.
  if (out_size->x > 16 || out_size->y > 16 || out_size->z > 16) {
    return false;
  }
  const uint32_t volume = out_size->x * out_size->y * out_size->z;
  if (volume <= 1 || volume > 16) {
    return false;
  }
  *out_volume = volume;
  return true;
}

static uint32_t loom_kernel_synchronization_legality_cluster_axis_extent(
    const loom_target_workgroup_cluster_size_t* size,
    loom_value_fact_topology_axis_t axis) {
  switch (axis) {
    case LOOM_VALUE_FACT_TOPOLOGY_AXIS_X:
      return size->x;
    case LOOM_VALUE_FACT_TOPOLOGY_AXIS_Y:
      return size->y;
    case LOOM_VALUE_FACT_TOPOLOGY_AXIS_Z:
      return size->z;
    case LOOM_VALUE_FACT_TOPOLOGY_AXIS_LANE:
    case LOOM_VALUE_FACT_TOPOLOGY_AXIS_COUNT_:
      return 0;
  }
  return 0;
}

static bool loom_kernel_synchronization_legality_cluster_expression_agrees(
    const loom_kernel_synchronization_legality_state_t* state,
    const loom_target_workgroup_cluster_size_t* cluster_size,
    const loom_symbolic_expr_t* expression) {
  if (!loom_symbolic_expr_is_linear(expression)) {
    return false;
  }
  for (iree_host_size_t i = 0; i < expression->term_count; ++i) {
    const loom_symbolic_term_t* term = &expression->terms[i];
    const loom_value_id_t relation_value_id =
        term->relation_value_id != LOOM_VALUE_ID_INVALID
            ? term->relation_value_id
            : term->value_id;
    const loom_value_facts_t facts =
        loom_value_fact_table_lookup(state->fact_table, relation_value_id);
    if (loom_value_facts_is_uniform_at_scope(
            facts, LOOM_VALUE_FACT_UNIFORM_SCOPE_CLUSTER)) {
      continue;
    }

    const loom_value_fact_topology_domain_t* topology =
        loom_value_facts_topology_domain(facts);
    if (!topology) {
      return false;
    }
    switch (topology->value_kind) {
      case LOOM_VALUE_FACT_TOPOLOGY_VALUE_WORKITEM_ID:
      case LOOM_VALUE_FACT_TOPOLOGY_VALUE_SUBGROUP_LANE_ID:
        // Corresponding lanes have the same local coordinates in every
        // participating workgroup.
        continue;
      case LOOM_VALUE_FACT_TOPOLOGY_VALUE_WORKGROUP_ID:
      case LOOM_VALUE_FACT_TOPOLOGY_VALUE_CLUSTER_WORKGROUP_ID:
        // A workgroup coordinate agrees only on an unclustered axis.
        if (loom_kernel_synchronization_legality_cluster_axis_extent(
                cluster_size, topology->axis) == 1) {
          continue;
        }
        return false;
      case LOOM_VALUE_FACT_TOPOLOGY_VALUE_CLUSTER_ID:
      case LOOM_VALUE_FACT_TOPOLOGY_VALUE_NONE:
      case LOOM_VALUE_FACT_TOPOLOGY_VALUE_COUNT_:
        return false;
    }
  }
  return true;
}

static iree_status_t loom_kernel_synchronization_legality_check_cluster_request(
    loom_kernel_synchronization_legality_state_t* state,
    const loom_op_t* producer_op, const loom_movement_request_t* request) {
  if (request->layout_kind != LOOM_MOVEMENT_LAYOUT_CLUSTER_GATHER) {
    return iree_ok_status();
  }

  loom_target_workgroup_cluster_size_t cluster_size = {0};
  uint32_t cluster_volume = 0;
  if (!loom_kernel_synchronization_legality_cluster_shape(state, &cluster_size,
                                                          &cluster_volume)) {
    return loom_kernel_synchronization_legality_fail_movement_rejection(
        state, producer_op, LOOM_MOVEMENT_REJECTION_CLUSTER_SHAPE);
  }

  const uint32_t expected_participants = (UINT32_C(1) << cluster_volume) - 1;
  if (!loom_kernel_synchronization_legality_exact_value(
          state, request->cluster_mask_value_id, expected_participants)) {
    return loom_kernel_synchronization_legality_fail_movement_rejection(
        state, producer_op, LOOM_MOVEMENT_REJECTION_CLUSTER_PARTICIPANTS);
  }
  if (iree_any_bit_set(request->flags, LOOM_MOVEMENT_REQUEST_MASKED) &&
      !loom_kernel_synchronization_legality_exact_value(
          state, request->mask_value_id, 1)) {
    return loom_kernel_synchronization_legality_fail_movement_rejection(
        state, producer_op, LOOM_MOVEMENT_REJECTION_CLUSTER_PREDICATE);
  }

  if (!loom_kernel_synchronization_legality_cluster_expression_agrees(
          state, &cluster_size, &request->source.begin_byte_offset)) {
    return loom_kernel_synchronization_legality_fail_movement_rejection(
        state, producer_op, LOOM_MOVEMENT_REJECTION_CLUSTER_SOURCE_AGREEMENT);
  }
  if (!loom_kernel_synchronization_legality_cluster_expression_agrees(
          state, &cluster_size, &request->dest.begin_byte_offset)) {
    return loom_kernel_synchronization_legality_fail_movement_rejection(
        state, producer_op, LOOM_MOVEMENT_REJECTION_CLUSTER_DEST_AGREEMENT);
  }
  return iree_ok_status();
}

static iree_status_t loom_kernel_synchronization_legality_endpoints_conflict(
    loom_kernel_synchronization_legality_state_t* state,
    const loom_movement_endpoint_t* pending_endpoint,
    const loom_view_region_t* access_region,
    loom_view_access_flags_t access_flags, loom_scalar_type_t access_alias_type,
    bool* out_conflict) {
  *out_conflict = false;
  if (pending_endpoint->kind != LOOM_MOVEMENT_ENDPOINT_VIEW || !access_region) {
    *out_conflict = true;
    return iree_ok_status();
  }
  if (pending_endpoint->root_value_id == LOOM_VALUE_ID_INVALID ||
      access_region->root_value_id == LOOM_VALUE_ID_INVALID) {
    *out_conflict = true;
    return iree_ok_status();
  }
  loom_view_region_t pending_region = {0};
  if (!loom_movement_endpoint_as_view_region(pending_endpoint,
                                             &pending_region)) {
    *out_conflict = true;
    return iree_ok_status();
  }
  const loom_view_region_observation_t pending_observation = {
      .region = &pending_region,
      .flags = pending_region.access_flags,
      .alias_type = pending_endpoint->alias_type,
  };
  const loom_view_region_observation_t access_observation = {
      .region = access_region,
      .flags = access_flags,
      .alias_type = access_alias_type,
  };
  bool nonconflicting = false;
  IREE_RETURN_IF_ERROR(loom_view_region_observations_prove_no_conflict(
      &state->result->movement.view_regions, &pending_observation,
      &access_observation, &nonconflicting));
  *out_conflict = !nonconflicting;
  return iree_ok_status();
}

static iree_status_t
loom_kernel_synchronization_legality_pending_dest_conflicts(
    loom_kernel_synchronization_legality_state_t* state,
    const loom_kernel_synchronization_legality_stream_t* stream,
    const loom_view_region_t* access_region,
    loom_view_access_flags_t access_flags, loom_scalar_type_t access_alias_type,
    bool* out_conflicts) {
  *out_conflicts = false;
  for (iree_host_size_t i = stream->completed_endpoint_count;
       i < stream->endpoint_count; ++i) {
    const loom_kernel_synchronization_legality_endpoint_t* endpoint =
        &stream->endpoints[i];

    bool conflicts = false;
    IREE_RETURN_IF_ERROR(
        loom_kernel_synchronization_legality_endpoints_conflict(
            state, &endpoint->request.dest, access_region, access_flags,
            access_alias_type, &conflicts));
    if (!conflicts) {
      continue;
    }
    *out_conflicts = true;
    return iree_ok_status();
  }
  return iree_ok_status();
}

static iree_status_t
loom_kernel_synchronization_legality_pending_source_conflicts(
    loom_kernel_synchronization_legality_state_t* state,
    const loom_kernel_synchronization_legality_stream_t* stream,
    const loom_view_region_t* access_region,
    loom_view_access_flags_t access_flags, loom_scalar_type_t access_alias_type,
    bool* out_conflicts) {
  *out_conflicts = false;
  for (iree_host_size_t i = stream->completed_endpoint_count;
       i < stream->endpoint_count; ++i) {
    const loom_kernel_synchronization_legality_endpoint_t* endpoint =
        &stream->endpoints[i];
    if (endpoint->request.source.kind != LOOM_MOVEMENT_ENDPOINT_VIEW) {
      continue;
    }

    bool conflicts = false;
    IREE_RETURN_IF_ERROR(
        loom_kernel_synchronization_legality_endpoints_conflict(
            state, &endpoint->request.source, access_region, access_flags,
            access_alias_type, &conflicts));
    if (!conflicts) {
      continue;
    }
    *out_conflicts = true;
    return iree_ok_status();
  }
  return iree_ok_status();
}

static iree_status_t
loom_kernel_synchronization_legality_check_pending_dest_hazard(
    loom_kernel_synchronization_legality_state_t* state,
    const loom_kernel_synchronization_legality_stream_t* stream,
    const loom_op_t* op, const loom_view_region_t* access_region,
    loom_operand_flags_t flags, loom_scalar_type_t access_alias_type) {
  bool conflicts = false;
  loom_view_access_flags_t access_flags = 0;
  if (iree_any_bit_set(flags, LOOM_OPERAND_READS)) {
    access_flags |= LOOM_VIEW_ACCESS_READ;
  }
  if (iree_any_bit_set(flags, LOOM_OPERAND_WRITES)) {
    access_flags |= LOOM_VIEW_ACCESS_WRITE;
  }
  IREE_RETURN_IF_ERROR(
      loom_kernel_synchronization_legality_pending_dest_conflicts(
          state, stream, access_region, access_flags, access_alias_type,
          &conflicts));
  if (conflicts) {
    if (iree_any_bit_set(flags, LOOM_OPERAND_WRITES)) {
      return loom_kernel_synchronization_legality_fail(state, op,
                                                       LOOM_ERR_LOWERING_027);
    }
    if (iree_any_bit_set(flags, LOOM_OPERAND_READS)) {
      return loom_kernel_synchronization_legality_fail(state, op,
                                                       LOOM_ERR_LOWERING_028);
    }
  }
  return iree_ok_status();
}

static iree_status_t
loom_kernel_synchronization_legality_check_pending_source_hazard(
    loom_kernel_synchronization_legality_state_t* state,
    const loom_kernel_synchronization_legality_stream_t* stream,
    const loom_op_t* op, const loom_view_region_t* access_region,
    loom_operand_flags_t flags, loom_scalar_type_t access_alias_type) {
  if (!iree_any_bit_set(flags, LOOM_OPERAND_WRITES)) {
    return iree_ok_status();
  }
  bool conflicts = false;
  IREE_RETURN_IF_ERROR(
      loom_kernel_synchronization_legality_pending_source_conflicts(
          state, stream, access_region, LOOM_VIEW_ACCESS_WRITE,
          access_alias_type, &conflicts));
  if (conflicts) {
    return loom_kernel_synchronization_legality_fail(state, op,
                                                     LOOM_ERR_LOWERING_037);
  }
  return iree_ok_status();
}

static iree_status_t
loom_kernel_synchronization_legality_resolve_reference_region(
    loom_kernel_synchronization_legality_state_t* state,
    loom_value_id_t value_id, loom_view_region_t* buffer_region,
    const loom_view_region_t** out_region) {
  const loom_view_region_t* access_region = NULL;
  IREE_RETURN_IF_ERROR(loom_view_region_table_get(
      &state->result->movement.view_regions, value_id, &access_region));
  if (!access_region &&
      loom_type_is_buffer(loom_module_value_type(state->module, value_id))) {
    loom_value_fact_buffer_reference_t reference = {
        .root_value_id = value_id,
        .byte_origin_value_id = value_id,
        .maximum_byte_extent = loom_value_facts_make(0, INT64_MAX, 1),
    };
    (void)loom_value_facts_query_buffer_reference(
        &state->fact_table->context,
        loom_value_fact_table_lookup(state->fact_table, value_id), &reference);
    buffer_region->root_value_id =
        loom_value_fact_buffer_reference_resolve_root_value(reference,
                                                            value_id);
    buffer_region->byte_origin_value_id = loom_value_fact_reference_resolve(
        reference.byte_origin_value_id, value_id);
    buffer_region->alias_scope_id = reference.alias_scope_id;
    buffer_region->restrict_access = reference.restrict_access;
    buffer_region->memory_space = reference.memory_space;
    buffer_region->nullability = reference.nullability;
    buffer_region->origin = reference.origin;
    loom_symbolic_expr_constant(0, &buffer_region->begin_byte_offset);
    loom_symbolic_expr_unknown(reference.maximum_byte_extent,
                               &buffer_region->byte_length);
    buffer_region->end_byte_offset = buffer_region->byte_length;
    access_region = buffer_region;
  }
  *out_region = access_region;
  return iree_ok_status();
}

static iree_status_t loom_kernel_synchronization_legality_check_region_access(
    loom_kernel_synchronization_legality_state_t* state,
    const loom_kernel_synchronization_legality_stream_t* stream,
    const loom_op_t* op, const loom_view_region_t* access_region,
    loom_operand_flags_t flags, loom_scalar_type_t access_alias_type) {
  if (!access_region) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_kernel_synchronization_legality_check_pending_dest_hazard(
          state, stream, op, access_region, flags, access_alias_type));
  if (state->failed) {
    return iree_ok_status();
  }
  return loom_kernel_synchronization_legality_check_pending_source_hazard(
      state, stream, op, access_region, flags, access_alias_type);
}

static bool loom_kernel_synchronization_legality_spaces_overlap(
    loom_memory_space_mask_t spaces, loom_value_fact_memory_space_t endpoint) {
  while (spaces) {
    const uint32_t space = iree_math_count_trailing_zeros_u32(spaces);
    if (!loom_view_memory_spaces_are_disjoint(
            (loom_value_fact_memory_space_t)space, endpoint)) {
      return true;
    }
    spaces &= spaces - 1;
  }
  return false;
}

static iree_status_t loom_kernel_synchronization_legality_check_call(
    loom_kernel_synchronization_legality_state_t* state,
    const loom_kernel_synchronization_legality_stream_t* stream,
    loom_call_like_t call) {
  loom_storage_access_call_t access = {0};
  IREE_RETURN_IF_ERROR(
      loom_storage_access_require_call(state->options->storage_access, call,
                                       state->options->value_domain, &access));
  if (access.has_unbounded_memory_access) {
    for (iree_host_size_t i = stream->completed_endpoint_count;
         i < stream->endpoint_count; ++i) {
      const loom_movement_request_t* request = &stream->endpoints[i].request;
      // A pending destination excludes readers and writers; its source
      // excludes only writers. Unbounded accesses can still have a precise
      // memory-space bound, independently of the argument footprints below.
      if (loom_kernel_synchronization_legality_spaces_overlap(
              access.unbounded_read_spaces | access.unbounded_write_spaces,
              request->dest.memory_space) ||
          loom_kernel_synchronization_legality_spaces_overlap(
              access.unbounded_write_spaces, request->source.memory_space)) {
        return loom_kernel_synchronization_legality_fail(state, call.op,
                                                         LOOM_ERR_LOWERING_070);
      }
    }
  }
  if (!access.arguments) {
    return iree_ok_status();
  }
  const loom_value_slice_t arguments = loom_call_like_operands(call);
  for (uint16_t i = 0; i < arguments.count; ++i) {
    const loom_storage_reference_t* reference = access.arguments[i];
    if (!reference || !reference->effects) {
      continue;
    }
    // Publishing address bits alone touches no pending bytes. Actual
    // indirect accesses are covered by the callee's space bounds above.
    const loom_storage_access_effects_t effects =
        reference->effects & ~LOOM_STORAGE_ACCESS_EXPOSE;
    if (!effects) {
      continue;
    }
    loom_operand_flags_t flags = 0;
    if (iree_any_bit_set(
            effects, LOOM_STORAGE_ACCESS_READ | LOOM_STORAGE_ACCESS_ESCAPE)) {
      flags |= LOOM_OPERAND_READS;
    }
    if (iree_any_bit_set(
            effects, LOOM_STORAGE_ACCESS_WRITE | LOOM_STORAGE_ACCESS_ESCAPE)) {
      flags |= LOOM_OPERAND_WRITES;
    }
    loom_view_region_t buffer_region = {0};
    const loom_view_region_t* argument_region = NULL;
    IREE_RETURN_IF_ERROR(
        loom_kernel_synchronization_legality_resolve_reference_region(
            state, loom_value_slice_get(arguments, i), &buffer_region,
            &argument_region));
    loom_view_region_t root_region;
    if (reference->footprint == LOOM_STORAGE_ACCESS_FOOTPRINT_STORAGE) {
      // A callee may move a view window outside its argument's current span
      // while remaining inside the same backing storage. Retain root
      // disjointness without inventing a bounded interval for those accesses.
      root_region = (loom_view_region_t){
          .root_value_id = argument_region->root_value_id,
          .byte_origin_value_id = argument_region->byte_origin_value_id,
          .alias_scope_id = argument_region->alias_scope_id,
          .restrict_access = argument_region->restrict_access,
          .nullability = argument_region->nullability,
          .origin = argument_region->origin,
          .memory_space = argument_region->memory_space,
          .precision_flags = argument_region->precision_flags &
                             LOOM_VIEW_REGION_PRECISION_ROOT,
      };
      loom_symbolic_expr_unknown(loom_value_facts_unknown(),
                                 &root_region.begin_byte_offset);
      loom_symbolic_expr_unknown(loom_value_facts_make(0, INT64_MAX, 1),
                                 &root_region.byte_length);
      loom_symbolic_expr_unknown(loom_value_facts_unknown(),
                                 &root_region.end_byte_offset);
      argument_region = &root_region;
    }
    IREE_RETURN_IF_ERROR(
        loom_kernel_synchronization_legality_check_region_access(
            state, stream, call.op, argument_region, flags,
            LOOM_SCALAR_TYPE_NONE));
    if (state->failed) {
      return iree_ok_status();
    }
  }
  return iree_ok_status();
}

static iree_status_t
loom_kernel_synchronization_legality_check_op_memory_accesses(
    loom_kernel_synchronization_legality_state_t* state,
    const loom_kernel_synchronization_legality_stream_t* stream,
    loom_op_t* op) {
  if (stream->completed_endpoint_count == stream->endpoint_count) {
    return iree_ok_status();
  }
  const loom_call_like_t call = loom_call_like_cast(state->module, op);
  if (loom_call_like_isa(call)) {
    return loom_kernel_synchronization_legality_check_call(state, stream, call);
  }

  const loom_op_vtable_t* vtable = loom_op_vtable(state->module, op);
  const loom_scalar_type_t alias_type = loom_memory_access_alias_type(
      state->module, (loom_memory_access_t){.op = op, .op_vtable = vtable});
  const loom_value_id_t* operands = loom_op_const_operands(op);
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const loom_operand_descriptor_t* descriptor = NULL;
    if (!loom_op_operand_descriptor_at(vtable, op, i, &descriptor, NULL,
                                       NULL) ||
        !iree_any_bit_set(descriptor->flags,
                          LOOM_OPERAND_READS | LOOM_OPERAND_WRITES)) {
      continue;
    }
    loom_view_region_t buffer_region = {0};
    const loom_view_region_t* access_region = NULL;
    IREE_RETURN_IF_ERROR(
        loom_kernel_synchronization_legality_resolve_reference_region(
            state, operands[i], &buffer_region, &access_region));
    IREE_RETURN_IF_ERROR(
        loom_kernel_synchronization_legality_check_region_access(
            state, stream, op, access_region, descriptor->flags, alias_type));
    if (state->failed) {
      return iree_ok_status();
    }
  }
  return iree_ok_status();
}

static bool
loom_kernel_synchronization_legality_transfer_token_use_is_local_group(
    const loom_kernel_synchronization_legality_state_t* state,
    const loom_op_t* producer_op, loom_value_id_t token_id) {
  if (token_id >= state->module->values.count) {
    return false;
  }
  const loom_value_t* token_value = loom_module_value(state->module, token_id);
  if (token_value->use_count != 1) {
    return false;
  }
  const loom_use_t* use = NULL;
  loom_value_for_each_use(token_value, use) {
    const loom_op_t* user_op = loom_use_user_op(*use);
    return loom_kernel_async_group_isa(user_op) &&
           user_op->parent_block == producer_op->parent_block;
  }
  return false;
}

static iree_status_t loom_kernel_synchronization_legality_append_transfer(
    loom_kernel_synchronization_legality_state_t* state,
    loom_kernel_synchronization_legality_stream_t* stream,
    const loom_op_t* producer_op) {
  IREE_RETURN_IF_ERROR(
      loom_kernel_synchronization_legality_ensure_movement_analysis(state));
  loom_movement_request_t request = {0};
  loom_movement_diagnostic_t diagnostic = {0};
  bool described = false;
  IREE_RETURN_IF_ERROR(
      loom_movement_request_describe_op(&state->result->movement, producer_op,
                                        &request, &diagnostic, &described));
  if (!described) {
    return loom_kernel_synchronization_legality_fail_movement_rejection(
        state, producer_op, diagnostic.rejection_bits);
  }
  if (!iree_all_bits_set(request.flags, LOOM_MOVEMENT_REQUEST_ASYNC) ||
      request.dest.kind != LOOM_MOVEMENT_ENDPOINT_VIEW ||
      producer_op->result_count != 1) {
    return loom_kernel_synchronization_legality_fail(state, producer_op,
                                                     LOOM_ERR_LOWERING_025);
  }
  IREE_RETURN_IF_ERROR(loom_kernel_synchronization_legality_check_memory_spaces(
      state, &request));
  if (state->failed) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_kernel_synchronization_legality_check_cluster_request(
          state, producer_op, &request));
  if (state->failed) {
    return iree_ok_status();
  }

  const loom_value_id_t token_id = loom_op_const_results(producer_op)[0];
  if (!loom_kernel_synchronization_legality_transfer_token_use_is_local_group(
          state, producer_op, token_id)) {
    return loom_kernel_synchronization_legality_fail(state, producer_op,
                                                     LOOM_ERR_LOWERING_040);
  }

  if (request.source.kind == LOOM_MOVEMENT_ENDPOINT_VIEW) {
    loom_view_region_t source_region = {0};
    if (!loom_movement_endpoint_as_view_region(&request.source,
                                               &source_region)) {
      return loom_kernel_synchronization_legality_fail(state, producer_op,
                                                       LOOM_ERR_LOWERING_025);
    }
    IREE_RETURN_IF_ERROR(
        loom_kernel_synchronization_legality_check_pending_dest_hazard(
            state, stream, producer_op, &source_region, LOOM_OPERAND_READS,
            request.source.alias_type));
    if (state->failed) {
      return iree_ok_status();
    }
  }

  loom_view_region_t dest_region = {0};
  if (!loom_movement_endpoint_as_view_region(&request.dest, &dest_region)) {
    return loom_kernel_synchronization_legality_fail(state, producer_op,
                                                     LOOM_ERR_LOWERING_025);
  }
  bool conflicts = false;
  IREE_RETURN_IF_ERROR(
      loom_kernel_synchronization_legality_pending_dest_conflicts(
          state, stream, &dest_region, LOOM_VIEW_ACCESS_WRITE,
          request.dest.alias_type, &conflicts));
  if (conflicts) {
    return loom_kernel_synchronization_legality_fail(state, producer_op,
                                                     LOOM_ERR_LOWERING_026);
  }
  IREE_RETURN_IF_ERROR(
      loom_kernel_synchronization_legality_check_pending_source_hazard(
          state, stream, producer_op, &dest_region, LOOM_OPERAND_WRITES,
          request.dest.alias_type));
  if (state->failed) {
    return iree_ok_status();
  }

  stream->endpoints[stream->endpoint_count++] =
      (loom_kernel_synchronization_legality_endpoint_t){
          .group_index = IREE_HOST_SIZE_MAX,
          .request = request,
      };
  return iree_ok_status();
}

static bool
loom_kernel_synchronization_legality_group_commits_pending_transfers(
    const loom_kernel_synchronization_legality_stream_t* stream,
    const loom_op_t* op) {
  loom_value_slice_t tokens = loom_kernel_async_group_tokens(op);
  const iree_host_size_t pending_count =
      stream->endpoint_count - stream->committed_endpoint_count;
  if (tokens.count != pending_count) {
    return false;
  }
  for (uint16_t i = 0; i < tokens.count; ++i) {
    const loom_kernel_synchronization_legality_endpoint_t* endpoint =
        &stream->endpoints[stream->committed_endpoint_count + i];
    if (loom_value_slice_get(tokens, i) !=
        loom_op_const_results(endpoint->request.op)[0]) {
      return false;
    }
  }
  return true;
}

static iree_status_t loom_kernel_synchronization_legality_append_group(
    loom_kernel_synchronization_legality_state_t* state,
    loom_kernel_synchronization_legality_stream_t* stream,
    const loom_op_t* op) {
  loom_value_id_t group_id = loom_kernel_async_group_group(op);
  IREE_RETURN_IF_ERROR(loom_kernel_synchronization_legality_check_group_uses(
      state, op, group_id));
  if (state->failed) {
    return iree_ok_status();
  }
  if (!loom_kernel_synchronization_legality_group_commits_pending_transfers(
          stream, op)) {
    return loom_kernel_synchronization_legality_fail(state, op,
                                                     LOOM_ERR_LOWERING_038);
  }
  const iree_host_size_t group_index = stream->count++;
  stream->groups[group_index] = (loom_kernel_synchronization_legality_group_t){
      .op = op,
      .first_transfer = stream->committed_endpoint_count,
      .transfer_count =
          stream->endpoint_count - stream->committed_endpoint_count,
  };
  for (iree_host_size_t i = stream->committed_endpoint_count;
       i < stream->endpoint_count; ++i) {
    stream->endpoints[i].group_index = group_index;
  }
  stream->committed_endpoint_count = stream->endpoint_count;
  ++state->result->groups_checked;
  return iree_ok_status();
}

static iree_host_size_t loom_kernel_synchronization_legality_find_group(
    const loom_kernel_synchronization_legality_stream_t* stream,
    loom_value_id_t group_id) {
  // Successful waits advance past every examined group, so the searches over
  // the whole stream visit each group only once.
  for (iree_host_size_t i = stream->completed_group_count; i < stream->count;
       ++i) {
    if (loom_op_const_results(stream->groups[i].op)[0] == group_id) {
      return i;
    }
  }
  return IREE_HOST_SIZE_MAX;
}

static void loom_kernel_synchronization_legality_complete_through(
    loom_kernel_synchronization_legality_stream_t* stream,
    iree_host_size_t group_index, const loom_op_t* completion) {
  for (iree_host_size_t i = stream->completed_group_count; i <= group_index;
       ++i) {
    stream->groups[i].completion = completion;
  }
  stream->completed_group_count = group_index + 1;
  const loom_kernel_synchronization_legality_group_t* group =
      &stream->groups[group_index];
  stream->completed_endpoint_count =
      group->first_transfer + group->transfer_count;
}

static iree_status_t loom_kernel_synchronization_legality_check_wait(
    loom_kernel_synchronization_legality_state_t* state,
    loom_kernel_synchronization_legality_stream_t* stream,
    const loom_op_t* op) {
  if (stream->committed_endpoint_count != stream->endpoint_count) {
    const loom_kernel_synchronization_legality_endpoint_t* endpoint =
        &stream->endpoints[stream->committed_endpoint_count];
    return loom_kernel_synchronization_legality_fail(
        state, endpoint->request.op, LOOM_ERR_LOWERING_039);
  }
  loom_value_id_t group_id = loom_kernel_async_wait_group(op);
  iree_host_size_t group_index =
      loom_kernel_synchronization_legality_find_group(stream, group_id);
  if (group_index == IREE_HOST_SIZE_MAX) {
    const loom_value_t* value = loom_module_value(state->module, group_id);
    const loom_op_t* group_op =
        loom_value_is_block_arg(value) ? NULL : loom_value_def_op(value);
    // SSA dominance places a local group definition before the wait. Absence
    // from the pending suffix means an earlier wait already retired it.
    const bool completed = group_op && loom_kernel_async_group_isa(group_op) &&
                           group_op->parent_block == op->parent_block;
    return loom_kernel_synchronization_legality_fail(
        state, op, completed ? LOOM_ERR_LOWERING_030 : LOOM_ERR_LOWERING_029);
  }

  int64_t actual_newer_groups = loom_kernel_async_wait_newer_groups(op);
  iree_host_size_t expected_newer_groups = stream->count - group_index - 1;
  if ((uint64_t)actual_newer_groups != (uint64_t)expected_newer_groups) {
    return loom_kernel_synchronization_legality_fail_newer_groups(
        state, op, actual_newer_groups, expected_newer_groups);
  }

  loom_kernel_synchronization_legality_complete_through(stream, group_index,
                                                        op);
  ++state->result->waits_checked;
  return iree_ok_status();
}

// The participation walk also sizes each retained stream. Check the streams
// in first-use order, so a producer that leaves its block without a wait is
// diagnosed before a nested wait tries to consume its group.
static iree_status_t loom_kernel_synchronization_legality_check_stream(
    loom_kernel_synchronization_legality_state_t* state,
    loom_kernel_async_stream_t* retained) {
  loom_kernel_synchronization_legality_stream_t stream = {0};
  if (retained->wait_count) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->arena, retained->wait_count, sizeof(*retained->waits),
        (void**)&retained->waits));
  }
  if (retained->group_count) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->arena, retained->group_count, sizeof(*stream.groups),
        (void**)&stream.groups));
  }
  if (retained->transfer_count) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->arena, retained->transfer_count, sizeof(*stream.endpoints),
        (void**)&stream.endpoints));
  }
  iree_host_size_t wait_index = 0;
  const loom_block_t* block = retained->block;
  loom_op_t* op = NULL;
  loom_block_for_each_op(block, op) {
    if (loom_kernel_async_group_isa(op)) {
      IREE_RETURN_IF_ERROR(loom_kernel_synchronization_legality_append_group(
          state, &stream, op));
    } else if (loom_kernel_async_wait_isa(op)) {
      retained->waits[wait_index++] = op;
      IREE_RETURN_IF_ERROR(
          loom_kernel_synchronization_legality_check_wait(state, &stream, op));
    } else if (loom_movement_op_kind_is_async(op->kind)) {
      IREE_RETURN_IF_ERROR(loom_kernel_synchronization_legality_append_transfer(
          state, &stream, op));
    } else {
      IREE_RETURN_IF_ERROR(
          loom_kernel_synchronization_legality_check_op_memory_accesses(
              state, &stream, op));
    }
    if (state->failed) {
      return iree_ok_status();
    }
  }

  if (stream.committed_endpoint_count < stream.endpoint_count) {
    return loom_kernel_synchronization_legality_fail(
        state, stream.endpoints[stream.committed_endpoint_count].request.op,
        LOOM_ERR_LOWERING_039);
  }
  if (stream.completed_group_count < stream.count) {
    return loom_kernel_synchronization_legality_fail(
        state, stream.groups[stream.completed_group_count].op,
        LOOM_ERR_LOWERING_032);
  }
  retained->groups = stream.groups;
  retained->transfers = stream.endpoints;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Structured and CFG participation
//===----------------------------------------------------------------------===//

static iree_status_t loom_kernel_record_partial_block(
    loom_kernel_synchronization_legality_state_t* state,
    const loom_block_t* block, const loom_op_t* after) {
  if (state->partial.count == state->partial.capacity) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        state->arena, state->partial.count, state->partial.count + 1,
        sizeof(*state->partial.blocks), &state->partial.capacity,
        (void**)&state->partial.blocks));
  }
  state->partial.blocks[state->partial.count++] =
      (loom_control_partial_block_t){.block = block, .after = after};
  return iree_ok_status();
}

static bool loom_kernel_partial_block_precedes(
    const loom_control_partial_block_t* lhs,
    const loom_control_partial_block_t* rhs) {
  if (lhs->block != rhs->block) {
    return (uintptr_t)lhs->block < (uintptr_t)rhs->block;
  }
  // On a backedge the whole block can lose participants, including the
  // prefix before its own first exit. That entry takes precedence.
  return !lhs->after && rhs->after;
}

LOOM_DEFINE_ADAPTIVE_SORT(loom_kernel_sort_partial_blocks,
                          loom_control_partial_block_t,
                          loom_kernel_partial_block_precedes)

static iree_status_t loom_kernel_synchronization_legality_check_region(
    loom_kernel_synchronization_legality_state_t* state, loom_region_t* region,
    loom_kernel_participation_t* summary);

// A counted loop can skip the body entirely. A condition loop must
// evaluate the header, but only its true edge enters the body.
static bool loom_kernel_loop_may_enter_body(
    const loom_kernel_synchronization_legality_state_t* state,
    const loom_op_vtable_t* vtable, loom_op_t* op, bool* out_may_repeat) {
  const loom_loop_like_exits_t exits = loom_loop_like_exits(vtable, op);
  const loom_loop_like_t loop = {.op = op, .vtable = vtable->loop_like};
  if (!loom_loop_like_has_counted_range(loop)) {
    const bool enters =
        exits.condition &&
        !loom_value_facts_is_false(loom_value_fact_table_lookup(
            state->fact_table, loom_op_const_operands(exits.condition)[0]));
    *out_may_repeat = enters && exits.yield;
    return enters;
  }
  const loom_value_facts_t lower = loom_value_fact_table_lookup(
      state->fact_table, loom_loop_like_lower_bound(loop));
  const loom_value_facts_t upper = loom_value_fact_table_lookup(
      state->fact_table, loom_loop_like_upper_bound(loop));
  const loom_value_facts_t step = loom_value_fact_table_lookup(
      state->fact_table, loom_loop_like_step(loop));
  *out_may_repeat =
      exits.yield && !loom_loop_domain_proven_at_most_once(lower, upper, step);
  return !loom_loop_domain_proven_empty(lower, upper, step);
}

static iree_status_t loom_kernel_check_child_participation(
    loom_kernel_synchronization_legality_state_t* state, loom_op_t* op,
    loom_kernel_participation_t* prefix) {
  loom_kernel_participation_t children = {0};
  const loom_op_vtable_t* vtable =
      state->maximum_scope ? loom_op_vtable(state->module, op) : NULL;
  const uint8_t selected =
      vtable && vtable->region_branch
          ? loom_value_fact_table_lookup_branch_selection(state->fact_table, op)
          : LOOM_REGION_INDEX_NONE;
  bool may_repeat = false;
  for (uint8_t i = 0; i < op->region_count; ++i) {
    loom_region_t* region = loom_op_regions(op)[i];
    if (!region) {
      continue;
    }
    loom_kernel_participation_t child = {0};
    IREE_RETURN_IF_ERROR(loom_kernel_synchronization_legality_check_region(
        state, region, &child));
    if (state->failed) {
      return iree_ok_status();
    }
    // An unselected arm can still own an async stream, but none of its
    // exits or collectives governs execution of the continuation.
    if (!vtable || (selected != LOOM_REGION_INDEX_NONE && selected != i)) {
      continue;
    }
    if (vtable->region_descriptors &&
        vtable->region_descriptors[0].execution == LOOM_REGION_EXECUTION_EXIT) {
      loom_value_id_t predicate;
      if (loom_op_first_operand_with_role(state->module, op,
                                          LOOM_OPERAND_ROLE_CONTROL_CONDITION,
                                          &predicate) &&
          loom_value_facts_is_false(
              loom_value_fact_table_lookup(state->fact_table, predicate))) {
        continue;
      }
    }
    // A local handler restores normal participation for protected raises.
    // Returns skip this handler. All paths still enter finally, so neither
    // exit by itself reduces participation in this scope's cleanup.
    if (loom_scf_try_isa(op) && region == loom_scf_try_body(op) &&
        loom_scf_try_handler(op)) {
      child.raises = (loom_kernel_partial_exit_t){0};
    }
    // A cleanup raise can also supersede a pending return for only some
    // lanes. An outer handler can recover those lanes, but not the others.
    if (loom_scf_try_isa(op) && region == loom_scf_try_cleanup(op) &&
        children.may_return) {
      children.returns =
          loom_kernel_least_uniform_exit(children.returns, child.raises);
    }
    // A while body follows its condition region on the first iteration too.
    if (vtable->loop_like && i == vtable->loop_like->body_region_index) {
      if (!loom_kernel_loop_may_enter_body(state, vtable, op, &may_repeat)) {
        continue;
      }
      const loom_kernel_partial_exit_t header =
          loom_kernel_participation_exit(&children);
      IREE_RETURN_IF_ERROR(
          loom_kernel_check_continuation(state, header, &child));
      if (state->failed) {
        return iree_ok_status();
      }
      if (header.scope && header.scope <= state->partial.scope) {
        IREE_RETURN_IF_ERROR(loom_kernel_record_partial_block(
            state, loom_region_entry_block(region), NULL));
      }
    }
    loom_kernel_participation_union(&children, &child);
  }
  if (children.collective || children.may_return) {
    IREE_RETURN_IF_ERROR(loom_kernel_check_continuation(
        state, loom_kernel_participation_exit(prefix), &children));
    if (state->failed) {
      return iree_ok_status();
    }
  }
  if (may_repeat) {
    const loom_kernel_partial_exit_t exit =
        loom_kernel_participation_exit(&children);
    if (exit.scope) {
      IREE_RETURN_IF_ERROR(
          loom_kernel_check_continuation(state, exit, &children));
      if (exit.scope <= state->partial.scope) {
        for (uint8_t i = 0; i < op->region_count; ++i) {
          IREE_RETURN_IF_ERROR(loom_kernel_record_partial_block(
              state, loom_region_entry_block(loom_op_regions(op)[i]), NULL));
        }
      }
    }
  }
  loom_kernel_participation_union(prefix, &children);
  return iree_ok_status();
}

// A direct callable terminator is already an exit in the CFG. A nested
// return, a kernel exit without a body, or a throw can also skip a
// continuation that is still present in its enclosing block.
static void loom_kernel_record_exit(
    const loom_kernel_synchronization_legality_state_t* state,
    const loom_op_t* op, loom_kernel_participation_t* summary) {
  if ((loom_kernel_exit_isa(op) && !loom_kernel_exit_body(op)) ||
      (op->parent_op != state->function.op &&
       loom_func_like_op_is_return(state->module, state->function, op))) {
    summary->may_return = true;
    summary->returns =
        loom_kernel_least_uniform_exit(loom_kernel_partial_exit(state, op),
                                       loom_kernel_participation_exit(summary));
  } else if (loom_scf_throw_isa(op)) {
    summary->raises = loom_kernel_least_uniform_exit(
        summary->raises, loom_kernel_partial_exit(state, op));
  }
}

static iree_status_t loom_kernel_synchronization_legality_check_block(
    loom_kernel_synchronization_legality_state_t* state, loom_block_t* block,
    loom_kernel_participation_t* summary) {
  if (!block->op_count) {
    return iree_ok_status();
  }
  if (state->result) {
    ++state->result->blocks_checked;
  }
  loom_kernel_async_stream_t* stream = NULL;
  bool capture_position = state->partial.scope != 0;
  loom_op_t* op = NULL;
  loom_block_for_each_op(block, op) {
    const loom_value_fact_uniform_scope_t required_scope =
        state->result ? loom_kernel_collective_uniform_scope(state, op)
                      : LOOM_VALUE_FACT_UNIFORM_SCOPE_NONE;
    if (required_scope) {
      if (required_scope != LOOM_VALUE_FACT_UNIFORM_SCOPE_CLUSTER) {
        ++state->result->barriers_checked;
      }
      loom_control_uniformity_failure_t failure;
      if (!loom_control_uniformity_prove_enclosing(
              &state->control_uniformity, op, required_scope, &failure)) {
        return loom_kernel_synchronization_legality_fail_control(
            state, op, required_scope, failure);
      }
      loom_kernel_participation_t collective = {.collective = op,
                                                .required = required_scope};
      IREE_RETURN_IF_ERROR(loom_kernel_check_continuation(
          state, loom_kernel_participation_exit(summary), &collective));
      if (state->failed) {
        return iree_ok_status();
      }
      loom_kernel_participation_union(summary, &collective);
    }
    if (state->result &&
        (loom_kernel_async_group_isa(op) || loom_kernel_async_wait_isa(op) ||
         loom_movement_op_kind_is_async(op->kind))) {
      if (!stream) {
        IREE_RETURN_IF_ERROR(iree_arena_allocate(state->arena, sizeof(*stream),
                                                 (void**)&stream));
        *stream = (loom_kernel_async_stream_t){.block = block};
        *state->next_stream = stream;
        state->next_stream = &stream->next;
      }
      if (loom_kernel_async_group_isa(op)) {
        ++stream->group_count;
      } else if (loom_kernel_async_wait_isa(op)) {
        ++stream->wait_count;
      } else {
        ++stream->transfer_count;
      }
    } else if (state->maximum_scope) {
      loom_kernel_record_exit(state, op, summary);
    }
    if (op->region_count) {
      IREE_RETURN_IF_ERROR(
          loom_kernel_check_child_participation(state, op, summary));
      if (state->failed) {
        return iree_ok_status();
      }
    }
    if (capture_position && op->next_op) {
      const loom_kernel_partial_exit_t exit =
          loom_kernel_participation_exit(summary);
      if (exit.scope && exit.scope <= state->partial.scope) {
        IREE_RETURN_IF_ERROR(
            loom_kernel_record_partial_block(state, block, op));
        capture_position = false;
      }
    }
  }
  return iree_ok_status();
}

// The fact owner retains strongly connected components in successor-first
// order. Process them in reverse so each incoming participation limit is
// final when we check the component. All collectives in a cyclic component
// can follow any of its exits, including on a subsequent trip.
static iree_status_t loom_kernel_synchronization_legality_check_region(
    loom_kernel_synchronization_legality_state_t* state, loom_region_t* region,
    loom_kernel_participation_t* summary) {
  if (!state->result && !loom_region_has_observable_effects(region)) {
    // Conditional exits, throws, and protected scopes are observable. A
    // region they own can end in a bare return without any such effects.
    if (region->block_count == 1 && region->blocks[0]->last_op) {
      loom_kernel_record_exit(state, region->blocks[0]->last_op, summary);
    }
    return iree_ok_status();
  }
  if (!state->maximum_scope ||
      !iree_any_bit_set(region->flags, LOOM_REGION_INSTANCE_FLAG_CFG)) {
    // Streams are local to a block. Without a collective or successor edges,
    // there is no cross-block participation to propagate.
    for (uint16_t i = 0; i < region->block_count && !state->failed; ++i) {
      loom_kernel_participation_t unused = {0};
      IREE_RETURN_IF_ERROR(loom_kernel_synchronization_legality_check_block(
          state, region->blocks[i], i == 0 ? summary : &unused));
    }
    return iree_ok_status();
  }
  const loom_value_fact_cfg_region_t* cfg =
      loom_value_fact_table_lookup_cfg_region(state->fact_table, region);
  const loom_cfg_graph_t* graph = &cfg->graph;
  const loom_scc_list_t components = cfg->control_flow.components;
  loom_kernel_partial_exit_t* incoming = NULL;
  const iree_host_size_t count =
      graph->has_cycles ? components.count : graph->reverse_postorder.count;
  for (iree_host_size_t c = count; c-- > 0;) {
    // A DAG needs no stored member lists. Each block in reverse
    // postorder is a singleton component in the same ordinal space.
    const iree_host_size_t singleton =
        graph->reverse_postorder.values[count - 1 - c];
    const loom_scc_t component =
        graph->has_cycles ? components.values[c]
                          : (loom_scc_t){.nodes = &singleton, .node_count = 1};
    loom_kernel_participation_t local = {0};
    for (iree_host_size_t i = 0; i < component.node_count; ++i) {
      loom_kernel_participation_t block = {0};
      IREE_RETURN_IF_ERROR(loom_kernel_synchronization_legality_check_block(
          state, region->blocks[component.nodes[i]], &block));
      if (state->failed) {
        return iree_ok_status();
      }
      loom_kernel_participation_union(&local, &block);
    }
    const loom_kernel_partial_exit_t entry =
        incoming ? incoming[c] : (loom_kernel_partial_exit_t){0};
    const loom_kernel_partial_exit_t outgoing = loom_kernel_least_uniform_exit(
        entry, loom_kernel_participation_exit(&local));
    const loom_kernel_partial_exit_t first =
        component.is_cycle ? outgoing : entry;
    IREE_RETURN_IF_ERROR(loom_kernel_check_continuation(state, first, &local));
    if (state->failed) {
      return iree_ok_status();
    }
    loom_kernel_participation_union(summary, &local);
    if (!outgoing.scope) {
      continue;
    }
    for (iree_host_size_t i = 0; i < component.node_count; ++i) {
      if (first.scope && first.scope <= state->partial.scope) {
        IREE_RETURN_IF_ERROR(loom_kernel_record_partial_block(
            state, region->blocks[component.nodes[i]], NULL));
      }
      const loom_cfg_block_index_span_t successors =
          loom_cfg_graph_successors(graph, (uint16_t)component.nodes[i]);
      for (iree_host_size_t j = 0; j < successors.count; ++j) {
        const uint16_t next = graph->blocks[successors.values[j]].component;
        if (next == c) {
          continue;
        }
        // Ordinary CFGs need no table. Only a remaining partial structured
        // exit with a continuation outside its component demands one.
        if (!incoming) {
          IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
              state->arena, count, sizeof(*incoming), (void**)&incoming));
          memset(incoming, 0, count * sizeof(*incoming));
        }
        incoming[next] =
            loom_kernel_least_uniform_exit(incoming[next], outgoing);
      }
    }
  }
  // Retain any async streams in disconnected blocks without exporting
  // unreachable transfers or collectives to the enclosing region.
  if (state->result && graph->reverse_postorder.count != graph->block_count) {
    for (uint16_t i = 0; i < region->block_count; ++i) {
      if (graph->blocks[i].reachable) {
        continue;
      }
      loom_kernel_participation_t unused = {0};
      IREE_RETURN_IF_ERROR(loom_kernel_synchronization_legality_check_block(
          state, region->blocks[i], &unused));
      if (state->failed) {
        return iree_ok_status();
      }
    }
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Entry points
//===----------------------------------------------------------------------===//

static iree_status_t loom_kernel_analyze_control(
    loom_kernel_synchronization_legality_state_t* state,
    loom_value_fact_uniform_scope_t scope,
    loom_control_participation_t* out_participation) {
  loom_region_t* body = loom_func_like_body(state->function);
  loom_control_uniformity_info_initialize(state->module, state->fact_table,
                                          state->arena,
                                          &state->control_uniformity);
  if (out_participation && loom_region_has_observable_effects(body)) {
    state->partial.scope = scope;
    if (state->maximum_scope < scope) {
      state->maximum_scope = scope;
    }
  }
  if (state->result || state->partial.scope) {
    loom_kernel_participation_t summary = {0};
    IREE_RETURN_IF_ERROR(loom_kernel_synchronization_legality_check_region(
        state, body, &summary));
  }
  if (out_participation) {
    loom_kernel_sort_partial_blocks(state->partial.blocks,
                                    state->partial.count);
    *out_participation = (loom_control_participation_t){
        .enclosing = state->control_uniformity,
        .scope = scope,
        .partial_block_count = state->partial.count,
        .partial_blocks = state->partial.blocks,
    };
  }
  return iree_ok_status();
}

iree_status_t loom_kernel_analyze_participation(
    const loom_module_t* module, loom_func_like_t function,
    const loom_value_fact_table_t* fact_table,
    loom_value_fact_uniform_scope_t scope, iree_arena_allocator_t* arena,
    loom_control_participation_t* out_participation) {
  loom_kernel_synchronization_legality_state_t state = {
      .module = module,
      .function = function,
      .arena = arena,
      .fact_table = fact_table,
  };
  return loom_kernel_analyze_control(&state, scope, out_participation);
}

iree_status_t loom_kernel_synchronization_legality_analyze_function(
    const loom_module_t* module, loom_func_like_t function,
    const loom_kernel_synchronization_legality_options_t* options,
    iree_arena_allocator_t* arena,
    loom_kernel_synchronization_legality_result_t* out_result) {
  *out_result = (loom_kernel_synchronization_legality_result_t){0};

  loom_region_t* body = loom_func_like_body(function);
  if (!body) {
    return iree_ok_status();
  }
  IREE_ASSERT_EQ(options->value_domain->region, body);

  loom_kernel_async_stream_t* streams = NULL;
  loom_kernel_synchronization_legality_state_t state = {
      .module = module,
      .function = function,
      .options = options,
      .arena = arena,
      .result = out_result,
      .next_stream = &streams,
      .fact_table = options->fact_table,
  };
  // Barriers and collective initialization fence memory. Cluster gathers
  // write memory and require a clustered launch. A kernel.return itself
  // is convergent, so convergence alone cannot rule out kernels with only
  // returns and no synchronization.
  if (loom_region_has_write_effects(body)) {
    if (loom_kernel_launch_config_has_workgroup_cluster_size(
            loom_kernel_def_launch_config_op(function.op))) {
      state.maximum_scope = LOOM_VALUE_FACT_UNIFORM_SCOPE_CLUSTER;
    } else if (loom_region_has_convergent_effects(body)) {
      state.maximum_scope = LOOM_VALUE_FACT_UNIFORM_SCOPE_WORKGROUP;
    }
  }
  IREE_RETURN_IF_ERROR(loom_kernel_analyze_control(
      &state, LOOM_VALUE_FACT_UNIFORM_SCOPE_SUBGROUP,
      options->subgroup_participation));
  for (loom_kernel_async_stream_t* stream = streams; stream && !state.failed;
       stream = stream->next) {
    IREE_RETURN_IF_ERROR(
        loom_kernel_synchronization_legality_check_stream(&state, stream));
  }
  if (!state.failed) {
    out_result->streams = streams;
    if (options->subgroup_participation) {
      options->subgroup_participation->workgroup_barriers_uniform = true;
    }
  }
  return iree_ok_status();
}
