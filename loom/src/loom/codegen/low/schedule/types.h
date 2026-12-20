// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Target-independent scheduler table for target-low functions.
//
// This layer consumes ordinary Loom IR plus descriptor tables and produces a
// deterministic schedule table. The default scheduler is intentionally
// conservative: it builds the dependency graph and records a source-priority
// topological order without mutating IR. Optional strategies can score bounded
// windows of dependency-ready nodes for register pressure and target resources
// while still keeping target hazard insertion, allocation, and diagnostics on
// this table instead of creating a second low-level IR container.

#ifndef LOOM_CODEGEN_LOW_SCHEDULE_TYPES_H_
#define LOOM_CODEGEN_LOW_SCHEDULE_TYPES_H_

#include "iree/base/api.h"
#include "iree/base/bitmap.h"
#include "iree/base/internal/arena.h"
#include "loom/analysis/liveness.h"
#include "loom/codegen/low/descriptors.h"
#include "loom/codegen/low/function_requirements.h"
#include "loom/codegen/low/loop_execution.h"
#include "loom/codegen/low/memory_access.h"
#include "loom/codegen/low/placement.h"
#include "loom/codegen/low/register_requirements.h"
#include "loom/codegen/low/schedule/borrow.h"
#include "loom/codegen/low/schedule/dependencies.h"
#include "loom/codegen/low/target_binding.h"
#include "loom/error/emitter.h"
#include "loom/ir/ir.h"
#include "loom/ops/low/schedule_scope.h"
#include "loom/target/residency.h"
#include "loom/util/cfg_graph.h"
#include "loom/util/cfg_loop.h"
#include "loom/util/cfg_loop_nest.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_low_allocation_budget_t loom_low_allocation_budget_t;
typedef struct loom_low_call_contract_provider_t
    loom_low_call_contract_provider_t;
typedef struct loom_low_allocation_reserved_range_t
    loom_low_allocation_reserved_range_t;
typedef struct loom_low_schedule_dependency_index_t
    loom_low_schedule_dependency_index_t;

// Sentinel for absent schedule node indices.
#define LOOM_LOW_SCHEDULE_NODE_NONE UINT32_MAX

enum loom_low_schedule_node_kind_e {
  // Ordinary structural low op such as low.copy, low.move, or low.reload.
  LOOM_LOW_SCHEDULE_NODE_STRUCTURAL = 0,
  // Descriptor-backed packet such as low.op or low.const.
  LOOM_LOW_SCHEDULE_NODE_DESCRIPTOR = 1,
  // Block terminator kept fixed after all schedulable block contents.
  LOOM_LOW_SCHEDULE_NODE_TERMINATOR = 2,
};
typedef uint8_t loom_low_schedule_node_kind_t;

enum loom_low_schedule_node_flag_bits_e {
  // Value ordinals are stored in overflow_value_ordinals instead of
  // inline_value_ordinals.
  LOOM_LOW_SCHEDULE_NODE_FLAG_VALUE_ORDINALS_OVERFLOW = 1u << 0,
  // Node occupies a fixed source-order position between reorderable ranges.
  LOOM_LOW_SCHEDULE_NODE_FLAG_SOURCE_ORDER_BOUNDARY = 1u << 1,
  // Structural node establishes storage without consuming payload contents.
  LOOM_LOW_SCHEDULE_NODE_FLAG_STORAGE_SETUP = 1u << 2,
  // Node observes completion of externally visible program-exit memory.
  LOOM_LOW_SCHEDULE_NODE_FLAG_PROGRAM_EXIT_MEMORY = 1u << 3,
  // Descriptor results overwrite storage before untied operands are consumed.
  LOOM_LOW_SCHEDULE_NODE_FLAG_EARLY_CLOBBER = 1u << 4,
  // Structural node is transparent between target packet-pair candidates.
  // Its bit immediately precedes DESCRIPTOR_SETUP so candidate scoring can
  // map direct transparency to the common storage-advance fact with one shift.
  LOOM_LOW_SCHEDULE_NODE_FLAG_PAIR_TRANSPARENT = 1u << 5,
  // Structural node advances an SSA storage path into a descriptor operand.
  LOOM_LOW_SCHEDULE_NODE_FLAG_DESCRIPTOR_SETUP =
      LOOM_LOW_SCHEDULE_NODE_FLAG_PAIR_TRANSPARENT << 1u,
  // Structural node has an issue-cycle anchor but consumes no issue width.
  LOOM_LOW_SCHEDULE_NODE_FLAG_ZERO_ISSUE_WIDTH = 1u << 7,
  // Setup whose complete consumer chain must follow its external prerequisites.
  LOOM_LOW_SCHEDULE_NODE_FLAG_ORDERED_SETUP = 1u << 8,
  // Ordinal payload ends with a u32 bitmap of inputs read through result
  // writes.
  LOOM_LOW_SCHEDULE_NODE_FLAG_LATE_READS = 1u << 9,
  // Descriptor-free node may emit target packets that materialize results.
  LOOM_LOW_SCHEDULE_NODE_FLAG_STRUCTURAL_MATERIALIZATION = 1u << 10,
  // At least one SSA operand is produced inside this block.
  LOOM_LOW_SCHEDULE_NODE_FLAG_LOCAL_SSA_INPUT = 1u << 11,
  // Descriptor is an at-most-two-cycle register move with an SSA input.
  LOOM_LOW_SCHEDULE_NODE_FLAG_SHORT_REGISTER_MOVE = 1u << 12,
  // Resource scheduling can choose an encoding-equivalent descriptor.
  LOOM_LOW_SCHEDULE_NODE_FLAG_ISSUE_ALTERNATIVES = 1u << 13,
  // Writes part of a staging bank or supplies a constant for that write.
  LOOM_LOW_SCHEDULE_NODE_FLAG_REGISTER_STAGE = 1u << 14,
};
typedef uint16_t loom_low_schedule_node_flags_t;

#define LOOM_LOW_SCHEDULE_NODE_INLINE_VALUE_ORDINAL_CAPACITY 4

#define LOOM_LOW_SCHEDULE_FAILURE_CYCLE_NODE_CAPACITY 16

typedef enum loom_low_schedule_failure_kind_e {
  // No terminal schedule failure was recorded.
  LOOM_LOW_SCHEDULE_FAILURE_NONE = 0,
  // Remaining same-block dependencies formed a cycle.
  LOOM_LOW_SCHEDULE_FAILURE_DEPENDENCY_CYCLE = 1,
  // A block overwrites architectural state that remains live at its exit.
  LOOM_LOW_SCHEDULE_FAILURE_STATE_CLOBBER = 2,
  // A retained call has no executable target binding.
  LOOM_LOW_SCHEDULE_FAILURE_UNBOUND_CALL = 3,
} loom_low_schedule_failure_kind_t;

enum loom_low_schedule_failure_flag_bits_e {
  // The cycle path exceeded the inline diagnostic node capacity.
  LOOM_LOW_SCHEDULE_FAILURE_FLAG_CYCLE_PATH_TRUNCATED = 1u << 0,
  // The scheduler found an unresolved witness edge but not a closed cycle path.
  LOOM_LOW_SCHEDULE_FAILURE_FLAG_WITNESS_EDGE_ONLY = 1u << 1,
};
typedef uint16_t loom_low_schedule_failure_flags_t;

// Terminal schedule failure evidence. This is populated only when
// loom_low_schedule_table_t::error_count is non-zero.
typedef struct loom_low_schedule_failure_t {
  // Recorded terminal schedule failure kind.
  loom_low_schedule_failure_kind_t kind;
  // Additional evidence flags for the recorded failure.
  loom_low_schedule_failure_flags_t flags;
  // Region block containing the scheduler failure.
  uint32_t block_index;
  // Number of nodes owned by the failed block.
  uint32_t block_node_count;
  // Number of nodes scheduled in the failed block before progress stopped.
  uint32_t scheduled_node_count;
  // Number of unscheduled nodes remaining in the failed block.
  uint32_t unscheduled_node_count;
  // Producer of the unresolved dependency, or the live-out state clobber.
  uint32_t producer_node;
  // Consumer of the unresolved dependency, clobbering block's exit, or call
  // without an executable binding.
  uint32_t consumer_node;
  // Dependency kind for the representative unresolved edge.
  loom_low_schedule_dependency_kind_t dependency_kind;
  // Operand index for the representative edge, or UINT32_MAX.
  uint32_t operand_index;
  // Architectural-state SSA value requiring preservation across a clobber, or
  // LOOM_VALUE_ID_INVALID when the failure has no explicit state witness.
  loom_value_id_t state_value_id;
  // Inline same-block cycle node path. When non-empty, the last node has a
  // dependency edge back to the first node.
  uint32_t cycle_nodes[LOOM_LOW_SCHEDULE_FAILURE_CYCLE_NODE_CAPACITY];
  // Number of populated entries in |cycle_nodes|.
  uint32_t cycle_node_count;
} loom_low_schedule_failure_t;

static inline bool loom_low_schedule_failure_is_present(
    const loom_low_schedule_failure_t* failure) {
  return failure && failure->kind != LOOM_LOW_SCHEDULE_FAILURE_NONE;
}

enum loom_low_schedule_diagnostic_bits_e {
  // Emits one BACKEND/003 remark per hard-bounded register-pressure summary.
  LOOM_LOW_SCHEDULE_DIAGNOSTIC_PRESSURE_PEAKS = 1u << 0,
  // Emits BACKEND/013 remarks for resources tied at the schedule bottleneck.
  LOOM_LOW_SCHEDULE_DIAGNOSTIC_RESOURCE_BOTTLENECKS = 1u << 1,
  // Emits BACKEND/014 remarks for required delay/wait hazard gaps.
  LOOM_LOW_SCHEDULE_DIAGNOSTIC_HAZARD_GAPS = 1u << 2,
  // Emits BACKEND/015 remarks for pressure-scheduler candidate choices.
  LOOM_LOW_SCHEDULE_DIAGNOSTIC_CANDIDATE_DECISIONS = 1u << 3,
  // Emits BACKEND/016 remarks for non-exact schedule model quality.
  LOOM_LOW_SCHEDULE_DIAGNOSTIC_MODEL_QUALITY = 1u << 4,
};
typedef uint32_t loom_low_schedule_diagnostic_flags_t;

enum loom_low_schedule_flag_bits_e {
  // Retains source-order liveness analysis in the returned schedule table.
  LOOM_LOW_SCHEDULE_FLAG_RETAIN_LIVENESS = 1u << 0,
  // Retains per-node pressure-model steps for detailed schedule inspection.
  LOOM_LOW_SCHEDULE_FLAG_RETAIN_PRESSURE_STEPS = 1u << 1,
  // Retains grouped dependencies for final software-timed instruction issue.
  LOOM_LOW_SCHEDULE_FLAG_RETAIN_DEPENDENCY_INDEX = 1u << 2,
  // Retains block pressure contributions for subsequent scoped rescheduling.
  LOOM_LOW_SCHEDULE_FLAG_RETAIN_BLOCK_PRESSURE = 1u << 3,
  // Retains final-issue lower bounds for source suffixes consumed by guarded
  // motion profitability planning.
  LOOM_LOW_SCHEDULE_FLAG_RETAIN_SOURCE_SUFFIX_BOUNDS = 1u << 4,
  // Retains the defining schedule node for each function-local value.
  LOOM_LOW_SCHEDULE_FLAG_RETAIN_VALUE_PRODUCER_NODES = 1u << 5,
  // Retains exact memory-completion edges across acyclic CFG paths.
  LOOM_LOW_SCHEDULE_FLAG_RETAIN_ACYCLIC_MEMORY_COMPLETIONS = 1u << 6,
  // Retains every raw dependency row for complete schedule inspection.
  LOOM_LOW_SCHEDULE_FLAG_RETAIN_DEPENDENCIES = 1u << 7,
  // Indicates that target lowering has replaced authored or materialized spill
  // traffic in the scheduled function. Mandatory helper chains and retained
  // private placements remain demand driven around their consumers.
  LOOM_LOW_SCHEDULE_FLAG_HAS_LOWERED_SPILL_TRAFFIC = 1u << 8,
  // Reconciles private setup ownership after required-register exhaustion.
  LOOM_LOW_SCHEDULE_FLAG_REPAIR_PRIVATE_SETUP = 1u << 9,
  // Select in dependency-ready source order, completing incremental register
  // staging eagerly. Still score issue timing and physical resource demand.
  LOOM_LOW_SCHEDULE_FLAG_PREFER_SOURCE_ORDER = 1u << 10,
  // Records whether each block fits its register budgets in source order.
  LOOM_LOW_SCHEDULE_FLAG_RETAIN_SOURCE_REGISTER_FIT = 1u << 11,
  // Holds private transfers of input-free values near their consumers after
  // ordinary ordering exhausts a register-first bank.
  LOOM_LOW_SCHEDULE_FLAG_REPAIR_PRIVATE_TRANSFERS = 1u << 12,
};
typedef uint32_t loom_low_schedule_flags_t;

typedef enum loom_low_schedule_strategy_e {
  // Chooses the first ready node in source order.
  LOOM_LOW_SCHEDULE_STRATEGY_SOURCE_PRIORITY = 0,
  // Retires stores by input order and otherwise scores register pressure.
  LOOM_LOW_SCHEDULE_STRATEGY_PRESSURE = 1,
  // Chooses ready nodes using latency hiding before register-pressure ties.
  LOOM_LOW_SCHEDULE_STRATEGY_LATENCY_HIDING = 2,
  // Chooses ready nodes using descriptor resource/hazard stall estimates.
  LOOM_LOW_SCHEDULE_STRATEGY_RESOURCE_STALL = 3,
} loom_low_schedule_strategy_t;

#define LOOM_LOW_SCHEDULE_PRESSURE_CLIFF_NONE UINT32_MAX

// One target-provided pair-affinity row.
//
// These rows are optimistic scheduling hints. The generic scheduler can place
// pair-compatible descriptors adjacent, including through transparent
// structural ops, but final target packetization remains responsible for exact
// legality such as register banks, tied operands, literal payloads, and whether
// a structural packet truly emits no native instruction after allocation.
typedef struct loom_low_schedule_pair_affinity_t {
  // Descriptor that can be the first visible packet in a pair.
  const loom_low_descriptor_t* first_descriptor;
  // Descriptor that can be the second visible packet in a pair.
  const loom_low_descriptor_t* second_descriptor;
  // Relative benefit for forming this pair. Zero disables the row.
  uint16_t priority;
  // Index + 1 into the list placement_recipes table, or
  // LOOM_LOW_PLACEMENT_PAIR_RECIPE_NONE.
  uint16_t placement_recipe_index;
} loom_low_schedule_pair_affinity_t;

// List of target-provided pair-affinity rows.
typedef struct loom_low_schedule_pair_affinity_list_t {
  // Borrowed pair-affinity rows.
  const loom_low_schedule_pair_affinity_t* values;
  // Number of entries in |values|.
  iree_host_size_t count;
  // Borrowed target-provided placement recipes referenced by values.
  const loom_low_placement_pair_recipe_t* placement_recipes;
  // Number of entries in placement_recipes.
  iree_host_size_t placement_recipe_count;
} loom_low_schedule_pair_affinity_list_t;

static inline loom_low_schedule_pair_affinity_list_t
loom_low_schedule_pair_affinity_list_empty(void) {
  return (loom_low_schedule_pair_affinity_list_t){0};
}

static inline bool loom_low_schedule_pair_affinity_list_is_empty(
    loom_low_schedule_pair_affinity_list_t list) {
  return list.count == 0;
}

// Target state dependency for structural low materializations.
typedef struct loom_low_schedule_structural_state_read_t {
  // Register class written by a structural low materialization.
  uint16_t result_reg_class_id;
  // Architectural state register class read by the materialization.
  uint16_t state_reg_class_id;
} loom_low_schedule_structural_state_read_t;

// List of target-provided structural state-read rows.
typedef struct loom_low_schedule_structural_state_read_list_t {
  // Borrowed structural state-read rows.
  const loom_low_schedule_structural_state_read_t* values;
  // Number of entries in |values|.
  iree_host_size_t count;
} loom_low_schedule_structural_state_read_list_t;

static inline loom_low_schedule_structural_state_read_list_t
loom_low_schedule_structural_state_read_list_empty(void) {
  return (loom_low_schedule_structural_state_read_list_t){0};
}

static inline bool loom_low_schedule_structural_state_read_list_is_empty(
    loom_low_schedule_structural_state_read_list_t list) {
  return list.count == 0;
}

// Target schedule model for a structural operation realized as a native
// packet. The referenced descriptor supplies only its schedule class; its
// operands, effects, and semantic identity are not attached to the structural
// operation.
typedef struct loom_low_schedule_structural_model_t {
  // Structural operation kind receiving the schedule model.
  loom_op_kind_t op_kind;
  // Optional result register class selecting a target realization when any op
  // result uses the class, or LOOM_LOW_REG_CLASS_NONE when the model applies
  // independently of result shape.
  uint16_t result_reg_class_id;
  // Descriptor ordinal whose schedule class models the native packet.
  uint32_t schedule_descriptor_ordinal;
} loom_low_schedule_structural_model_t;

// List of target-provided structural operation schedule models. At most one
// row may match an operation. Rows for one op kind may select disjoint result
// classes, while an unconditional row is exclusive for that op kind.
typedef struct loom_low_schedule_structural_model_list_t {
  // Borrowed structural schedule model rows.
  const loom_low_schedule_structural_model_t* values;
  // Number of entries in |values|.
  iree_host_size_t count;
} loom_low_schedule_structural_model_list_t;

static inline loom_low_schedule_structural_model_list_t
loom_low_schedule_structural_model_list_empty(void) {
  return (loom_low_schedule_structural_model_list_t){0};
}

static inline bool loom_low_schedule_structural_model_list_is_empty(
    loom_low_schedule_structural_model_list_t list) {
  return list.count == 0;
}

// One scheduled operation in a low function body.
typedef struct loom_low_schedule_node_t {
  // Operation represented by this node.
  const loom_op_t* op;
  // Descriptor row for descriptor-backed nodes, or NULL.
  const loom_low_descriptor_t* descriptor;
  // Schedule-class row for the target packet model, or NULL.
  const loom_low_schedule_class_t* schedule_class;
  // Semantic descriptor ordinal before resource scheduling, or
  // LOOM_LOW_DESCRIPTOR_ORDINAL_NONE for structural nodes.
  // Encoding-equivalent schedule alternatives never change this identity.
  uint32_t source_descriptor_ordinal;
  // Region block ordinal containing |op|.
  uint32_t block_index;
  // Scheduled ordinal within the containing block after topological scheduling.
  uint32_t scheduled_ordinal;
  // Abstract issue cycle within the containing block after timing-aware
  // scheduling.
  uint32_t issue_cycle;
  // Table-wide issue-group ordinal containing this node.
  uint32_t issue_group_ordinal;
  // Present immediate fields in canonical dictionary key order. Retained for
  // this immutable function snapshot; descriptor alternatives preserve keys.
  uint32_t immediate_presence;
  // Effective traits used for conservative structural ordering.
  loom_trait_flags_t traits;
  // Kind of schedule node.
  loom_low_schedule_node_kind_t kind;
  // Number of operand value ordinals.
  uint16_t operand_count;
  // Number of result value ordinals.
  uint16_t result_count;
  // Number of indexed storage relations owned by this node.
  uint16_t storage_relation_count;
  // Per-node storage flags.
  loom_low_schedule_node_flags_t flags;
  // Dense schedule-class identifier, or LOOM_LOW_SCHEDULE_CLASS_NONE.
  uint16_t schedule_class_id;
  // Operand ordinals followed by result ordinals and, with LATE_READS, an
  // operand-indexed u32 bitmap. Small nodes store the complete payload
  // inline to avoid an extra pointer chase; large nodes store one contiguous
  // arena allocation through overflow_value_ordinals.
  union {
    // Inline operand/result ordinals for the common low-op arity.
    loom_value_ordinal_t inline_value_ordinals
        [LOOM_LOW_SCHEDULE_NODE_INLINE_VALUE_ORDINAL_CAPACITY];
    // Arena-owned overflow operand/result ordinal payload.
    loom_value_ordinal_t* overflow_value_ordinals;
  } value_ordinals;
} loom_low_schedule_node_t;

static_assert(sizeof(loom_low_schedule_node_t) <= 80,
              "schedule nodes must retain compact indexed identities");

static inline loom_value_ordinal_t* loom_low_schedule_node_value_ordinals(
    loom_low_schedule_node_t* node) {
  if (iree_any_bit_set(node->flags,
                       LOOM_LOW_SCHEDULE_NODE_FLAG_VALUE_ORDINALS_OVERFLOW)) {
    return node->value_ordinals.overflow_value_ordinals;
  }
  return node->value_ordinals.inline_value_ordinals;
}

static inline const loom_value_ordinal_t*
loom_low_schedule_node_const_value_ordinals(
    const loom_low_schedule_node_t* node) {
  if (iree_any_bit_set(node->flags,
                       LOOM_LOW_SCHEDULE_NODE_FLAG_VALUE_ORDINALS_OVERFLOW)) {
    return node->value_ordinals.overflow_value_ordinals;
  }
  return node->value_ordinals.inline_value_ordinals;
}

static inline loom_value_ordinal_t* loom_low_schedule_node_operand_ordinals(
    loom_low_schedule_node_t* node) {
  return loom_low_schedule_node_value_ordinals(node);
}

static inline const loom_value_ordinal_t*
loom_low_schedule_node_const_operand_ordinals(
    const loom_low_schedule_node_t* node) {
  return loom_low_schedule_node_const_value_ordinals(node);
}

// Consumes read timing resolved once against the effective target and selected
// operand register classes during graph construction.
static inline bool loom_low_schedule_node_operand_reads_after_write(
    const loom_low_schedule_node_t* node, uint16_t operand_index) {
  if (!iree_any_bit_set(node->flags, LOOM_LOW_SCHEDULE_NODE_FLAG_LATE_READS)) {
    return false;
  }
  const uint32_t* words = loom_low_schedule_node_const_value_ordinals(node) +
                          node->operand_count + node->result_count;
  return (words[operand_index / 32u] &
          (UINT32_C(1) << (operand_index % 32u))) != 0;
}

static inline loom_value_ordinal_t* loom_low_schedule_node_result_ordinals(
    loom_low_schedule_node_t* node) {
  return loom_low_schedule_node_value_ordinals(node) + node->operand_count;
}

static inline const loom_value_ordinal_t*
loom_low_schedule_node_const_result_ordinals(
    const loom_low_schedule_node_t* node) {
  return loom_low_schedule_node_const_value_ordinals(node) +
         node->operand_count;
}

// Pressure-model step recorded while scheduling one node. This is an aggregate
// target-independent register-pressure estimate across all register classes,
// not a replacement for source-order liveness or target occupancy analysis.
typedef struct loom_low_schedule_pressure_step_t {
  // Scheduled node represented by this step.
  uint32_t node_index;
  // Region block containing |node_index|.
  uint32_t block_index;
  // Scheduled ordinal within |block_index|.
  uint32_t scheduled_ordinal;
  // Abstract issue cycle within |block_index|.
  uint32_t issue_cycle;
  // Aggregate register live units before scheduling the node.
  uint64_t live_units_before;
  // Register live units killed by the node.
  uint64_t killed_live_units;
  // Register live units produced by the node.
  uint64_t produced_live_units;
  // Aggregate register live units after scheduling the node.
  uint64_t live_units_after;
} loom_low_schedule_pressure_step_t;

// Scheduler candidate decision recorded when a ready set has an alternative to
// reject. This is intentionally compact: it captures the chosen candidate and
// the best rejected alternative, which is enough to explain local latency and
// pressure tradeoffs without recording every ready-set member in large blocks.
typedef struct loom_low_schedule_candidate_decision_t {
  // Region block containing the decision.
  uint32_t block_index;
  // Scheduled ordinal within |block_index|.
  uint32_t scheduled_ordinal;
  // Abstract issue cycle within |block_index|.
  uint32_t issue_cycle;
  // Number of dependency-ready candidates at this ordinal.
  uint32_t ready_candidate_count;
  // Number of ready candidates selected for exact scoring.
  uint32_t scored_candidate_count;
  // Chosen schedule node.
  uint32_t chosen_node;
  // Best rejected schedule node. Decisions always have an alternative.
  uint32_t rejected_node;
  // Chosen maximum same-block producer latency among SSA operands.
  uint16_t chosen_dependency_latency_cycles;
  // Chosen descriptor latency in cycles.
  uint16_t chosen_latency_cycles;
  // Chosen target pair-affinity score.
  uint16_t chosen_pair_affinity_score;
  // Best rejected maximum same-block producer latency among SSA operands.
  uint16_t rejected_dependency_latency_cycles;
  // Best rejected descriptor latency in cycles.
  uint16_t rejected_latency_cycles;
  // Best rejected target pair-affinity score.
  uint16_t rejected_pair_affinity_score;
  // Chosen aggregate live register units after scheduling the node.
  uint64_t chosen_projected_live_units;
  // Chosen live register units killed by scheduling the node.
  uint64_t chosen_killed_live_units;
  // Chosen live register units produced by scheduling the node.
  uint64_t chosen_produced_live_units;
  // Best rejected aggregate live register units after scheduling the node.
  uint64_t rejected_projected_live_units;
  // Best rejected live register units killed by scheduling the node.
  uint64_t rejected_killed_live_units;
  // Best rejected live register units produced by scheduling the node.
  uint64_t rejected_produced_live_units;
  // Chosen cycles until all latency-bearing dependencies are ready.
  uint32_t chosen_data_ready_stall_cycles;
  // Chosen resource stall after data and hazard prerequisites are satisfied.
  uint32_t chosen_resource_stall_cycles;
  // Chosen cycles blocked by target hazard distance rows.
  uint32_t chosen_hazard_stall_cycles;
  // Chosen target-provided issue cost for a completion wait.
  uint32_t chosen_completion_wait_cycles;
  // Chosen total stall before the candidate can issue.
  uint32_t chosen_effective_stall_cycles;
  // Target resource table identifier causing the chosen resource stall, or
  // LOOM_LOW_RESOURCE_NONE.
  uint16_t chosen_bottleneck_resource_id;
  // Chosen target pressure-cliff penalty.
  uint32_t chosen_pressure_cliff_penalty;
  // Chosen crossed-cliff source, or closest upcoming source when no cliff was
  // crossed.
  iree_string_view_t chosen_pressure_cliff_source;
  // Chosen crossed pressure cliff, or LOOM_LOW_SCHEDULE_PRESSURE_CLIFF_NONE.
  uint32_t chosen_pressure_cliff_units;
  // Chosen live units remaining before the next pressure cliff when no cliff
  // was crossed, or LOOM_LOW_SCHEDULE_PRESSURE_CLIFF_NONE.
  uint32_t chosen_units_until_pressure_cliff;
  // Best rejected cycles until all latency-bearing dependencies are ready.
  uint32_t rejected_data_ready_stall_cycles;
  // Rejected resource stall after data and hazard prerequisites are satisfied.
  uint32_t rejected_resource_stall_cycles;
  // Best rejected cycles blocked by target hazard distance rows.
  uint32_t rejected_hazard_stall_cycles;
  // Best rejected target-provided issue cost for a completion wait.
  uint32_t rejected_completion_wait_cycles;
  // Best rejected total stall before the candidate can issue.
  uint32_t rejected_effective_stall_cycles;
  // Target resource table identifier causing the rejected resource stall, or
  // LOOM_LOW_RESOURCE_NONE.
  uint16_t rejected_bottleneck_resource_id;
  // Best rejected target pressure-cliff penalty.
  uint32_t rejected_pressure_cliff_penalty;
  // Best rejected crossed-cliff source, or closest upcoming source when no
  // cliff was crossed.
  iree_string_view_t rejected_pressure_cliff_source;
  // Best rejected crossed pressure cliff, or
  // LOOM_LOW_SCHEDULE_PRESSURE_CLIFF_NONE.
  uint32_t rejected_pressure_cliff_units;
  // Best rejected live units remaining before the next pressure cliff when no
  // cliff was crossed, or LOOM_LOW_SCHEDULE_PRESSURE_CLIFF_NONE.
  uint32_t rejected_units_until_pressure_cliff;
} loom_low_schedule_candidate_decision_t;

enum loom_low_schedule_effect_use_flag_bits_e {
  // A source-derived summary participates in acyclic memory completion.
  LOOM_LOW_SCHEDULE_EFFECT_USE_FLAG_REFINED_MEMORY = 1u << 0,
};
typedef uint16_t loom_low_schedule_effect_use_flags_t;

// Descriptor effect row recorded in scheduled order. Effects describe memory,
// counter, call, barrier, and control behavior used by dependency construction
// and target-owned wait and hazard planning.
typedef struct loom_low_schedule_effect_use_t {
  // Scheduled node carrying the effect row.
  uint32_t node_index;
  // Region block containing |node_index|.
  uint32_t block_index;
  // Scheduled ordinal within |block_index|.
  uint32_t scheduled_ordinal;
  // Abstract issue cycle within |block_index|.
  uint32_t issue_cycle;
  // Effect row ordinal within the node's descriptor.
  uint16_t effect_ordinal;
  // Schedule-derived effect-use classification flags.
  loom_low_schedule_effect_use_flags_t flags;
  // Effect kind used by dependency and legality construction.
  loom_low_effect_kind_t kind;
  // Memory space or external resource touched by the effect.
  loom_low_memory_space_t memory_space;
  // Target-owned scope identifier for ordering and visibility.
  uint16_t scope_id;
  // Effect flags used by scheduling and verification.
  loom_low_effect_flags_t effect_flags;
  // Target counter identifier for counter effects, or a target-owned
  // completion-counter override for memory effects.
  uint16_t counter_id;
  // Access width in bits, or zero when not width-specific.
  uint16_t width_bits;
} loom_low_schedule_effect_use_t;

static_assert(sizeof(loom_low_schedule_effect_use_t) == 36,
              "scheduled effect uses must remain compact");

// One asynchronous memory completion required across an acyclic CFG path.
// Effect-use ordinals preserve exact producer counters and consumer accesses
// without requiring downstream consumers to repeat memory analysis.
typedef struct loom_low_schedule_memory_completion_edge_t {
  // Producer index in loom_low_schedule_table_t::effect_uses.
  uint32_t producer_effect_use;
  // Consumer index in loom_low_schedule_table_t::effect_uses.
  uint32_t consumer_effect_use;
} loom_low_schedule_memory_completion_edge_t;

// Selected descriptor hazard recorded in scheduled order. Timing belongs to
// the scheduled node; immutable hazard fields belong to the target descriptor
// set. These identities remain valid when a retained block's old frame retires.
typedef struct loom_low_schedule_hazard_use_t {
  // Scheduled node carrying the hazard row.
  uint32_t node_index;
  // Absolute index in the target descriptor set's hazard table.
  uint32_t hazard_index;
} loom_low_schedule_hazard_use_t;

// Minimum-distance hazard gap recorded after scheduling. These rows identify
// where the chosen order needs an abstract delay/wait before final emission.
// They are not inserted operations; target overlays decide whether a gap
// becomes a wait packet, a delay packet, or a diagnostic.
typedef struct loom_low_schedule_hazard_gap_t {
  // Producer node carrying the previous hazard row.
  uint32_t producer_node;
  // Consumer node carrying the hazard row that requires additional distance.
  uint32_t consumer_node;
  // Region block containing both nodes.
  uint32_t block_index;
  // Scheduled ordinal of the producer node within |block_index|.
  uint32_t producer_scheduled_ordinal;
  // Scheduled ordinal of the consumer node within |block_index|.
  uint32_t consumer_scheduled_ordinal;
  // Abstract issue cycle of the producer node within |block_index|.
  uint32_t producer_issue_cycle;
  // Abstract issue cycle of the consumer node within |block_index|.
  uint32_t consumer_issue_cycle;
  // Hazard row ordinal within the producer node's schedule class.
  uint16_t producer_hazard_ordinal;
  // Hazard row ordinal within the consumer node's schedule class.
  uint16_t consumer_hazard_ordinal;
  // Hazard kind that produced this gap.
  loom_low_hazard_kind_t kind;
  // Interpretation of reference_id.
  loom_low_hazard_reference_kind_t reference_kind;
  // Resource, counter, or target-owned hazard identifier.
  uint16_t reference_id;
  // Borrowed stable resource name when reference_kind is RESOURCE.
  iree_string_view_t resource_name;
  // Producer pipeline stage participating in the hazard.
  uint16_t producer_stage;
  // Consumer pipeline stage participating in the hazard.
  uint16_t consumer_stage;
  // Required minimum distance in abstract issue cycles.
  uint16_t required_distance;
  // Actual scheduled distance in abstract issue cycles.
  uint32_t actual_distance;
  // Additional abstract issue cycles needed before the consumer.
  uint16_t required_delay;
  // Hazard flags for target-owned refinements.
  loom_low_hazard_flags_t hazard_flags;
} loom_low_schedule_hazard_gap_t;

// Schedule-class model quality summary for schedule classes used by this
// function. These summaries make model uncertainty visible without repeating
// the same schedule-class facts on every packet.
typedef struct loom_low_schedule_model_summary_t {
  // Schedule node where this class first appears, or
  // LOOM_LOW_SCHEDULE_NODE_NONE.
  uint32_t first_node;
  // Target descriptor schedule-class identifier.
  uint32_t schedule_class_id;
  // Borrowed stable schedule-class name.
  iree_string_view_t schedule_class_name;
  // Descriptor schedule latency in cycles.
  uint16_t latency_cycles;
  // Descriptor latency interpretation.
  loom_low_latency_kind_t latency_kind;
  // Descriptor schedule-model quality.
  loom_low_model_quality_t model_quality;
  // Number of issue-resource rows consumed by the schedule class.
  uint16_t issue_use_count;
  // Number of hazard rows attached to the schedule class.
  uint16_t hazard_count;
  // Number of scheduled nodes using this schedule class.
  uint32_t use_count;
} loom_low_schedule_model_summary_t;

// Aggregate descriptor resource pressure for one target resource. Summaries are
// emitted in resource-id order and only include resources used by the schedule.
typedef struct loom_low_schedule_resource_summary_t {
  // Target resource table identifier summarized by this record.
  uint16_t resource_id;
  // Borrowed stable resource name.
  iree_string_view_t resource_name;
  // Abstract resource kind used by generic diagnostics.
  loom_low_resource_kind_t resource_kind;
  // Generic resource flags from the descriptor table.
  loom_low_resource_flags_t resource_flags;
  // Resource units available per cycle in the descriptor model.
  uint16_t capacity_per_cycle;
  // Contention group identifier shared by related resources.
  uint16_t contention_group_id;
  // Number of issue-use rows accumulated for this resource.
  uint32_t use_count;
  // Sum of occupied cycles across all issue-use rows.
  uint64_t total_occupied_cycles;
  // Sum of cycles * units across all issue-use rows.
  uint64_t total_unit_cycles;
  // Ceiling of total_unit_cycles / capacity_per_cycle.
  uint64_t estimated_min_cycles;
  // Largest single issue-use units value observed for this resource.
  uint16_t peak_units_per_cycle;
} loom_low_schedule_resource_summary_t;

// Maximal contiguous run of scheduled nodes that issue in one block cycle.
typedef struct loom_low_schedule_issue_group_t {
  // Abstract issue cycle shared by every node in the group.
  uint32_t issue_cycle;
  // First entry in the table scheduled-node-index array.
  uint32_t scheduled_node_start;
} loom_low_schedule_issue_group_t;

static_assert(sizeof(loom_low_schedule_issue_group_t) == 8,
              "issue groups must retain compact indexed ranges");

// Schedule metadata for one low function block.
typedef struct loom_low_schedule_block_t {
  // Region block represented by this record.
  const loom_block_t* block;
  // First source-order node index owned by this block.
  uint32_t node_start;
  // Number of nodes owned by this block.
  uint32_t node_count;
  // First entry in the table scheduled-node-index array.
  uint32_t scheduled_node_start;
  // Number of scheduled-node-index entries owned by this block.
  uint32_t scheduled_node_count;
  // First entry in the table issue-group array.
  uint32_t issue_group_start;
  // Number of issue groups owned by this block.
  uint32_t issue_group_count;
  // Exclusive end of this block's rows in the block-ordered decision table.
  uint32_t candidate_decision_end;
  // The source-order pressure sweep observed every direct register class
  // within its scheduling limit, including live-out values and late reads.
  // False when that sweep or those limits were unavailable.
  bool source_registers_fit;
  // A node in this block needs equivalent issue forms priced at scheduling.
  bool has_issue_alternatives;
  // At least one packet in this block declares asynchronous storage ownership.
  bool has_storage_leases;
  // Pack loop updates at their producers and transport the whole payloads.
  bool ordered_latch;
} loom_low_schedule_block_t;

// Accepted resource-stall block schedules preserved by a scoped IR transform.
//
// The caller proves that unmarked blocks retain their operation identities,
// source order, semantics, local dependencies, and entry execution state. CFG
// topology, target contracts, and resource models remain unchanged. The
// function has no structured scopes. Marked blocks may choose a different
// dependency-ready order under the same issue model. Unmarked
// blocks keep their accepted choices even when the new function's pressure
// policy would choose differently. Allocation and final native profitability
// checks remain the transaction owner's job.
// All borrowed storage must outlive scheduling. The result owns its retained
// rows independently of this input and preserves their original diagnostics.
typedef struct loom_low_schedule_retained_blocks_t {
  // Accepted schedule with retained block pressure and matching diagnostics.
  const struct loom_low_schedule_table_t* schedule;
  // Transform-owned membership indexed by the unchanged CFG block domain.
  iree_bitmap_t changed_blocks;
} loom_low_schedule_retained_blocks_t;

// Options controlling low schedule construction.
typedef struct loom_low_schedule_options_t {
  // Optional accepted block outcomes preserved by the transformation owner.
  const loom_low_schedule_retained_blocks_t* retained_blocks;
  // Latches to schedule in dependency-ready source order across spill repair.
  iree_bitmap_t ordered_latches;
  // Optional source-derived memory summaries for the modeled function. Empty
  // uses conservative descriptor effect summaries.
  const loom_low_memory_access_map_t* memory_accesses;
  // Optional producer-proven execution counts to index by final block order.
  const loom_low_loop_execution_map_t* loop_execution;
  // Physical spill traffic incorporated into callable boundaries. The plan
  // adds boundary memory effects without mutating semantic operation traits.
  const struct loom_low_storage_transport_t* storage_transport;
  // Function-local view of the immutable target residency policy.
  loom_target_residency_view_t residency;
  // Optional explicit allocation budgets. These are interpreted as hard
  // pressure limits by the scheduler so resource-stall scheduling can shorten
  // live ranges before allocation reaches the final physical storage ceiling.
  const loom_low_allocation_budget_t* allocation_budgets;
  // Number of entries in |allocation_budgets|.
  iree_host_size_t allocation_budget_count;
  // Whole-function target-owned locations unavailable to ordinary values.
  const loom_low_allocation_reserved_range_t* allocation_reserved_ranges;
  // Number of entries in |allocation_reserved_ranges|.
  iree_host_size_t allocation_reserved_range_count;
  // Optional target call contracts validated before scheduling retained calls.
  const loom_low_call_contract_provider_t* call_contracts;
  // Optional target-provided pair-affinity table.
  loom_low_schedule_pair_affinity_list_t pair_affinities;
  // Optional concrete pair groups preferred when rescheduling rewritten IR.
  loom_low_placement_pair_use_list_t preferred_pair_uses;
  // Borrowed module-value membership whose values require physical registers.
  // Spill materialization owns this monotonic fact; scheduling uses it to
  // close bounded lifetimes before allocation reaches a hard capacity.
  iree_bitmap_t required_register_values;
  // Borrowed module-value membership retained by allocation repair. Marked
  // results have private per-user placement, either from cloning or from
  // retaining an already-adjacent definition separated by scheduling.
  // Data-dependent members receive static setup ordering; blocked members are
  // deferred during ready selection. Mutations that change a member's users
  // invalidate its placement at that mutation's owner. Empty outside repair.
  iree_bitmap_t per_user_placement_values;
  // Optional target-provided implicit state reads for structural low
  // materializations that emit target packets without descriptor rows.
  loom_low_schedule_structural_state_read_list_t structural_state_reads;
  // Optional target-provided schedule models for structural low operations
  // that emit native packets without descriptor rows.
  loom_low_schedule_structural_model_list_t structural_models;
  // Structured diagnostic emitter for invalid input constraints. Planning
  // failures and feedback remain in the returned table for later emission.
  iree_diagnostic_emitter_t emitter;
  // Requested backend feedback, selecting facts retained for later emission.
  loom_low_schedule_diagnostic_flags_t diagnostic_flags;
  // Schedule construction behavior flags.
  loom_low_schedule_flags_t flags;
  // Candidate selection strategy used within each dependency-ready set.
  loom_low_schedule_strategy_t strategy;
} loom_low_schedule_options_t;

// Schedule table for one target-low function body. Tables belong to the
// function-model and scheduling arenas; both must outlive their consumers.
typedef struct loom_low_schedule_table_t {
  // Module containing the scheduled low function.
  const loom_module_t* module;
  // Target-low function operation scheduled by this table.
  const loom_op_t* function_op;
  // Resolved target context selected by |function_op|.
  loom_low_resolved_target_t target;
  // Borrowed source-derived memory summaries attached to scheduled nodes.
  const loom_low_memory_access_map_t* memory_accesses;
  // Declared interfaces and storage retained from the immutable function model.
  loom_low_function_requirements_t requirements;
  // Lifetime coverage selected over this exact scheduled snapshot.
  loom_low_borrow_plan_t borrows;
  // Function-local value IDs indexed by local value ordinal.
  const loom_value_id_t* value_ids;
  // Number of entries in |value_ids|.
  loom_value_ordinal_t value_count;
  // Additional lifetime repairs applicable to this schedule.
  loom_low_schedule_flags_t available_repairs;
  // Borrowed canonical physical storage owners indexed by local ordinal.
  // NULL when every value has independent storage.
  const loom_value_ordinal_t* storage_origins;
  // Borrowed structural register requirements indexed by local value ordinal.
  // NULL when the function snapshot has no structural requirements.
  const loom_low_register_requirement_t* register_requirements;
  // Defining schedule node indexed by local value ordinal, or NONE for block
  // arguments and external definitions. Present only with
  // RETAIN_VALUE_PRODUCER_NODES.
  const uint32_t* value_producer_nodes;
  // Optional source-order liveness analysis. Present only when explicitly
  // retained or required by requested diagnostics; schedule construction may
  // consume transient liveness without publishing it here.
  loom_liveness_analysis_t liveness;
  // Effective budgets for retained source-order pressure summaries. Entries
  // correspond to liveness.pressure_summaries; UINT32_MAX means unbounded.
  // Present when pressure diagnostics were requested during construction.
  const uint32_t* pressure_summary_budgets;
  // Per-block schedule records in region block order.
  const loom_low_schedule_block_t* blocks;
  // Number of block records.
  iree_host_size_t block_count;
  // Per-block register-class high-water contributions to derived resources,
  // dense by block index then descriptor register-class ID. Present only with
  // RETAIN_BLOCK_PRESSURE and a nonempty derived-resource pressure model.
  const uint64_t* block_pressure_peaks;
  // Final top-level operation order retained for downstream liveness analysis.
  loom_liveness_order_t operation_order;
  // Read-only control-flow graph shared by target planning overlays.
  loom_cfg_graph_t cfg_graph;
  // Canonical loop intervals shared by target planning overlays.
  loom_cfg_loop_forest_t loop_forest;
  // Semantic natural loops shared by target planning overlays.
  loom_cfg_loop_nest_t loop_nest;
  // Producer-proven execution counts indexed by final source block order.
  loom_low_loop_execution_index_t loop_execution;
  // Per-op schedule nodes in source order. Each node's array index is its
  // source-order ordinal within the whole low function body.
  const loom_low_schedule_node_t* nodes;
  // Number of schedule nodes.
  iree_host_size_t node_count;
  // Conservative lower bound on the final block issue cycle after discarding
  // every earlier source node in the containing block, indexed by the first
  // retained node. Present only with RETAIN_SOURCE_SUFFIX_BOUNDS.
  const uint32_t* source_suffix_issue_cycle_lower_bounds;
  // Source-ordered low.func.call node indices retained for ABI frame planning.
  const uint32_t* call_node_indices;
  // Number of entries in |call_node_indices|. Leaves have no call-table
  // storage.
  iree_host_size_t call_node_count;
  // Authored per-instance scope identities and control-flow entry states.
  loom_low_schedule_scopes_t scopes;
  // Number of raw ordering dependencies used to construct the schedule.
  iree_host_size_t dependency_count;
  // Complete raw dependency graph, present only with RETAIN_DEPENDENCIES.
  const loom_low_schedule_dependency_graph_t* dependency_graph;
  // Exact memory-effect range with segments owned by this schedule's arena.
  loom_low_schedule_dependency_slice_t effect_dependencies;
  // Immutable outgoing groups owned by the scheduling arena. Present only
  // when RETAIN_DEPENDENCY_INDEX was requested; construction never rebuilds it.
  const loom_low_schedule_dependency_index_t* dependency_index;
  // Number of distinct producer-to-consumer dependency groups used by list
  // scheduling.
  uint32_t dependency_group_count;
  // Number of consumers published to their final dependency producer while
  // maintaining pressure summaries.
  uint64_t unlock_summary_publication_count;
  // Node indices in scheduled order, grouped by block.
  const uint32_t* scheduled_node_indices;
  // Number of scheduled node indices.
  iree_host_size_t scheduled_node_count;
  // Contiguous same-cycle node groups in block and issue order.
  const loom_low_schedule_issue_group_t* issue_groups;
  // Number of issue groups.
  iree_host_size_t issue_group_count;
  // Concrete placement-sensitive pair opportunities in scheduled order.
  loom_low_placement_pair_use_list_t placement_pair_uses;
  // Number of error diagnostics emitted while attempting scheduling.
  uint32_t error_count;
  // Terminal hard-scheduling failure when |error_count| is non-zero.
  loom_low_schedule_failure_t failure;
  // Pressure-model steps in scheduled order when explicitly retained for a
  // scored strategy. Empty unless RETAIN_PRESSURE_STEPS was requested.
  const loom_low_schedule_pressure_step_t* pressure_steps;
  // Number of pressure-model steps.
  iree_host_size_t pressure_step_count;
  // Candidate decisions in scheduled order when requested by diagnostic flags.
  // Empty for source-priority scheduling and scored scheduling without
  // candidate diagnostics. Retained blocks carry their original decisions.
  const loom_low_schedule_candidate_decision_t* candidate_decisions;
  // Number of candidate decision records.
  iree_host_size_t candidate_decision_count;
  // Number of descriptor issue-use rows referenced by scheduled nodes.
  iree_host_size_t resource_use_count;
  // Issue uses that establish matrix/vector coexecution retention state.
  iree_host_size_t matrix_coexecution_source_use_count;
  // Descriptor effects in scheduled order.
  const loom_low_schedule_effect_use_t* effect_uses;
  // Number of effect-use records.
  iree_host_size_t effect_use_count;
  // Exact cross-block memory completions proven along acyclic CFG paths.
  // Present only with RETAIN_ACYCLIC_MEMORY_COMPLETIONS.
  const loom_low_schedule_memory_completion_edge_t* memory_completion_edges;
  // Number of entries in |memory_completion_edges|.
  iree_host_size_t memory_completion_edge_count;
  // Descriptor hazards in scheduled order. Empty when scheduled nodes do not
  // reference descriptor hazard rows.
  const loom_low_schedule_hazard_use_t* hazard_uses;
  // Number of hazard-use records.
  iree_host_size_t hazard_use_count;
  // Minimum-distance hazard gaps in scheduled order.
  const loom_low_schedule_hazard_gap_t* hazard_gaps;
  // Number of minimum-distance hazard gaps.
  iree_host_size_t hazard_gap_count;
  // Schedule-class model-quality summaries in descriptor schedule-class order.
  const loom_low_schedule_model_summary_t* model_summaries;
  // Number of schedule-class model-quality summaries.
  iree_host_size_t model_summary_count;
  // Per-resource aggregate schedule pressure in resource-id order.
  const loom_low_schedule_resource_summary_t* resource_summaries;
  // Number of resource summary records.
  iree_host_size_t resource_summary_count;
} loom_low_schedule_table_t;

// Returns the defining schedule node for |value_ordinal|, or NONE for a block
// argument or external definition. The schedule must retain value producers.
static inline uint32_t loom_low_schedule_value_producer_node(
    const loom_low_schedule_table_t* schedule,
    loom_value_ordinal_t value_ordinal) {
  IREE_ASSERT_ARGUMENT(schedule);
  IREE_ASSERT_LT(value_ordinal, schedule->value_count);
  IREE_ASSERT(schedule->value_producer_nodes != NULL);
  return schedule->value_producer_nodes[value_ordinal];
}

// Returns the source-order schedule node for |op|, or NULL when |op| does not
// belong to |schedule|. The returned node retains its final scheduled ordinal.
static inline const loom_low_schedule_node_t* loom_low_schedule_node_for_op(
    const loom_low_schedule_table_t* schedule, const loom_op_t* op) {
  if (schedule == NULL || op == NULL || op->parent_block == NULL ||
      iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
    return NULL;
  }
  const loom_block_t* block = op->parent_block;
  const uint16_t block_index = block->region_index;
  if (block_index >= schedule->block_count ||
      schedule->blocks[block_index].block != block) {
    return NULL;
  }
  const loom_low_schedule_block_t* block_record =
      &schedule->blocks[block_index];
  uint32_t begin = block_record->node_start;
  uint32_t end = begin + block_record->node_count;
  while (begin < end) {
    const uint32_t middle = begin + (end - begin) / 2u;
    const loom_op_t* candidate_op = schedule->nodes[middle].op;
    if (candidate_op->block_ordinal < op->block_ordinal) {
      begin = middle + 1u;
    } else {
      end = middle;
    }
  }
  const uint32_t block_end =
      block_record->node_start + block_record->node_count;
  return begin < block_end && schedule->nodes[begin].op == op
             ? &schedule->nodes[begin]
             : NULL;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_SCHEDULE_TYPES_H_
