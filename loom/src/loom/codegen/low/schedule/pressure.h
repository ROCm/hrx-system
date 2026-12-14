// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Mutable register and target-resource pressure simulation for low scheduling.

#ifndef LOOM_CODEGEN_LOW_SCHEDULE_PRESSURE_H_
#define LOOM_CODEGEN_LOW_SCHEDULE_PRESSURE_H_

#include "loom/codegen/low/schedule/completion_demand.h"
#include "loom/codegen/low/schedule/context.h"
#include "loom/codegen/low/schedule/dependency_index.h"
#include "loom/codegen/low/schedule/pressure_alias.h"
#include "loom/codegen/low/schedule/ready_policy.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_low_schedule_pressure_set_record_t
    loom_low_schedule_pressure_set_record_t;
typedef struct loom_low_schedule_resource_pressure_record_t
    loom_low_schedule_resource_pressure_record_t;
typedef struct loom_low_schedule_completion_pressure_t
    loom_low_schedule_completion_pressure_t;

// Incremental pressure summary for consumers unlocked by one producer.
typedef struct loom_low_schedule_unlock_record_t {
  // Sum of downstream pressure demand across unlocked consumers.
  uint32_t demand_units;
  // Maximum downstream activation width across unlocked consumers.
  uint32_t activation_units;
  // Maximum latency among descriptor consumers unlocked by the producer.
  uint16_t descriptor_latency_cycles;
  // Number of descriptor consumers, capped at retained capacity + 1.
  uint8_t descriptor_count;
  // Candidate facts published by final unscheduled consumers.
  uint8_t candidate_flags;
} loom_low_schedule_unlock_record_t;

// Mutable pressure simulation state for one scheduling run.
struct loom_low_schedule_pressure_state_t {
  // Current live register units by descriptor register-class ID.
  uint64_t* current_live_units_by_reg_class;
  // Constrained ownership and instruction-phase changes by completion domain.
  loom_low_schedule_completion_pressure_t* completion_pressure;
  // Block-local aligned-packing headroom by descriptor register-class ID.
  uint32_t* packing_reserve_units_by_reg_class;
  // Shared pressure state for register classes with one allocation domain.
  struct {
    // Mutable records indexed by one-based pressure-set ID.
    loom_low_schedule_pressure_set_record_t* records;
    // Pressure-set IDs seen with live pressure in the current block.
    uint16_t* block_ids;
    // Pressure-set IDs touched by the current candidate.
    uint16_t* candidate_delta_touched_ids;
    // Number of populated entries in block_ids.
    iree_host_size_t block_count;
    // Number of populated entries in candidate_delta_touched_ids.
    iree_host_size_t candidate_delta_touched_count;
  } pressure_sets;
  // Incremental high-water state for derived target pressure resources.
  struct {
    // Per-class high-water marks, dense by descriptor register-class ID.
    uint64_t* peak_live_units_by_reg_class;
    // Mutable records indexed by pressure-resource ID.
    loom_low_schedule_resource_pressure_record_t* records;
    // Resource IDs touched by the current candidate.
    uint16_t* candidate_touched_ids;
    // Number of populated entries in candidate_touched_ids.
    uint16_t candidate_touched_count;
    // Current aggregate penalty across all derived resources.
    uint32_t pressure_cliff_penalty;
  } resources;
  // First target pressure cliff above the source-order pressure ceiling,
  // indexed by descriptor register-class ID.
  uint32_t* first_actionable_pressure_cliff_indices;
  // Register-class IDs seen with live pressure in the current block.
  uint16_t* block_reg_class_ids;
  // True when a register class is present in block_reg_class_ids.
  uint8_t* block_reg_class_touched_flags;
  // Value ordinals with pressure state to reset before list reuse.
  loom_value_ordinal_t* block_value_ordinals;
  // Candidate operand multiplicity by local value ordinal, retained through
  // target scoring so packing completion can distinguish final uses.
  uint16_t* candidate_operand_use_counts;
  // Per-candidate counters reused for ready keys, alias units, and unlocked
  // operand uses.
  uint32_t* candidate_scratch_counts;
  // Value ordinals touched in candidate_operand_use_counts.
  loom_value_ordinal_t* candidate_operand_ordinals;
  // Scratch live-unit delta by descriptor register-class ID.
  int64_t* candidate_delta_units_by_reg_class;
  // Candidate operand deaths by descriptor register-class ID. Allocated only
  // when retained calls impose narrower boundary capacities.
  uint64_t* candidate_killed_units_by_reg_class;
  // Candidate instruction-phase overlap, indexed by descriptor register class.
  struct {
    // Result storage created before ordinary input reads complete.
    uint64_t* early_added_units;
    // Dying input units retained through result writes.
    uint64_t* late_released_units;
  } candidate_lifetime;
  // Downstream headroom reserved by the current candidate, indexed by
  // register-packing resource.
  uint32_t* candidate_register_packing_activation_units;
  // Current live footprint indexed by register-packing resource.
  uint64_t* current_register_packing_units;
  // Downstream headroom reserved by the current candidate, indexed by bounded
  // constrained completion domain.
  uint32_t* candidate_constrained_activation_units;
  // Earliest unscheduled completion sink retaining live storage in each
  // register-packing resource. NODE_NONE remains empty until live-value
  // insertion nominates a sink; retiring the active sink triggers selection of
  // its successor.
  uint32_t* active_register_packing_completion_sinks;
  // Number of live storage values retaining each active packing completion.
  uint32_t* active_register_packing_completion_value_counts;
  // Pinned completion dependencies for bounded constrained storage domains.
  loom_low_schedule_completion_demand_t constrained_completion_demand;
  // True when a register class has candidate delta state to reset.
  uint8_t* candidate_delta_touched_flags;
  // Register-class IDs touched in candidate_delta_units_by_reg_class.
  uint16_t* candidate_delta_touched_reg_class_ids;
  // Remaining distinct consumer count, dense by local value ordinal.
  uint32_t* remaining_consumer_counts;
  // XOR of remaining consumer node indices, dense by local value ordinal.
  uint32_t* remaining_consumer_node_xors;
  // Incrementally maintained consumers unlocked by each producer.
  struct {
    // Remaining distinct dependency producers by consumer.
    loom_low_schedule_dependency_frontier_t frontier;
    // Pressure summaries indexed by producer node.
    loom_low_schedule_unlock_record_t* records;
    // Downstream activation footprints indexed by producer node then
    // register-packing resource.
    uint32_t* register_packing_activation_units;
    // Downstream activation footprints indexed by producer node then bounded
    // constrained completion domain.
    uint32_t* constrained_activation_units;
    // Descriptor-consumer list heads indexed by producer node.
    uint32_t* descriptor_heads;
    // Next descriptor consumer indexed by consumer node.
    uint32_t* descriptor_next_nodes;
  } unlocks;
  // Storage-alias ownership shared by authored and scheduled pressure models.
  loom_low_schedule_pressure_alias_state_t storage_aliases;
  // Number of touched candidate register classes.
  iree_host_size_t candidate_delta_touched_count;
  // Current aggregate live register units in the simulated schedule.
  uint64_t current_live_units;
  // Persistent pressure-cliff penalty for the current schedule state.
  uint32_t current_persistent_pressure_penalty;
  // Number of populated entries in block_reg_class_ids.
  iree_host_size_t block_reg_class_count;
  // Number of unique populated entries in block_value_ordinals.
  iree_host_size_t block_value_count;
  // Number of populated entries in candidate_operand_ordinals.
  iree_host_size_t candidate_operand_count;
};

// Returns the row for |node_index| in a register-packing resource table.
static inline uint32_t* loom_low_schedule_register_packing_row(
    const loom_low_schedule_build_state_t* state, uint32_t* table,
    uint32_t node_index) {
  return table +
         (iree_host_size_t)node_index *
             state->target.descriptor_set->register_packing_resource_count;
}

// Returns the const row for |node_index| in a register-packing resource table.
static inline const uint32_t* loom_low_schedule_const_register_packing_row(
    const loom_low_schedule_build_state_t* state, const uint32_t* table,
    uint32_t node_index) {
  return table +
         (iree_host_size_t)node_index *
             state->target.descriptor_set->register_packing_resource_count;
}

// Returns the row for |node_index| in a bounded constrained-domain table.
static inline uint32_t* loom_low_schedule_constrained_pressure_row(
    const loom_low_schedule_build_state_t* state, uint32_t* table,
    uint32_t node_index) {
  return table + (iree_host_size_t)node_index *
                     state->pressure_limits.constrained_completion_domain_count;
}

// Returns the const row for |node_index| in a bounded constrained-domain
// table.
static inline const uint32_t* loom_low_schedule_const_constrained_pressure_row(
    const loom_low_schedule_build_state_t* state, const uint32_t* table,
    uint32_t node_index) {
  return table + (iree_host_size_t)node_index *
                     state->pressure_limits.constrained_completion_domain_count;
}

// Returns the bounded completion domain containing |reg_class_id|.
static inline uint16_t loom_low_schedule_constrained_completion_domain_id(
    const loom_low_schedule_build_state_t* state, uint16_t reg_class_id) {
  if (reg_class_id == LOOM_LOW_REG_CLASS_NONE ||
      state->pressure_limits.constrained_completion_domain_ids_by_reg_class ==
          NULL) {
    return UINT16_MAX;
  }
  return state->pressure_limits
      .constrained_completion_domain_ids_by_reg_class[reg_class_id];
}

// Resets the sparse operand-use scratch for one candidate operand.
static inline void loom_low_schedule_reset_candidate_operand_use(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state,
    loom_value_ordinal_t value_ordinal) {
  pressure_state->candidate_operand_use_counts[value_ordinal] = 0;
  pressure_state->candidate_scratch_counts[value_ordinal] = 0;
  state->values[value_ordinal].candidate_transferred_units = 0;
  state->values[value_ordinal].flags &=
      ~(LOOM_LOW_SCHEDULE_VALUE_FLAG_CANDIDATE_ALIAS_CLAIM |
        LOOM_LOW_SCHEDULE_VALUE_FLAG_CANDIDATE_LATE_READ);
}

// Resets the sparse operand-use scratch accumulated for one candidate.
static inline void loom_low_schedule_reset_candidate_operand_uses(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state) {
  for (iree_host_size_t i = 0; i < pressure_state->candidate_operand_count;
       ++i) {
    const loom_value_ordinal_t value_ordinal =
        pressure_state->candidate_operand_ordinals[i];
    loom_low_schedule_reset_candidate_operand_use(state, pressure_state,
                                                  value_ordinal);
  }
  pressure_state->candidate_operand_count = 0;
}

// Records one use of |value_ordinal| in the current candidate scratch.
static inline void loom_low_schedule_note_candidate_operand_use(
    loom_low_schedule_pressure_state_t* pressure_state,
    loom_value_ordinal_t value_ordinal) {
  uint16_t* use_count =
      &pressure_state->candidate_operand_use_counts[value_ordinal];
  if (*use_count == 0) {
    pressure_state->candidate_operand_ordinals
        [pressure_state->candidate_operand_count++] = value_ordinal;
  }
  ++*use_count;
}

enum loom_low_schedule_pressure_source_kind_e {
  LOOM_LOW_SCHEDULE_PRESSURE_SOURCE_NONE = 0,
  LOOM_LOW_SCHEDULE_PRESSURE_SOURCE_REGISTER_CLASS = 1,
  LOOM_LOW_SCHEDULE_PRESSURE_SOURCE_RESOURCE = 2,
  LOOM_LOW_SCHEDULE_PRESSURE_SOURCE_REGISTER_PACKING_RESOURCE = 3,
};
typedef uint8_t loom_low_schedule_pressure_source_kind_t;

typedef enum loom_low_schedule_pressure_progress_kind_e {
  // Candidate does not provide a bounded pressure-recovery step.
  LOOM_LOW_SCHEDULE_PRESSURE_PROGRESS_NONE = 0,
  // Candidate reduces persistent live register units.
  LOOM_LOW_SCHEDULE_PRESSURE_PROGRESS_REDUCTION = 1,
  // Candidate advances storage aliases without growing persistent pressure.
  LOOM_LOW_SCHEDULE_PRESSURE_PROGRESS_STORAGE = 2,
  // Candidate exposes a descriptor frontier proven not to grow pressure.
  LOOM_LOW_SCHEDULE_PRESSURE_PROGRESS_FRONTIER = 3,
  // Candidate advances register work without growing persistent pressure.
  LOOM_LOW_SCHEDULE_PRESSURE_PROGRESS_NON_GROWING = 4,
  // Candidate advances a bounded constrained-storage completion chain.
  LOOM_LOW_SCHEDULE_PRESSURE_PROGRESS_CONSTRAINED_COMPLETION = 5,
  // Candidate and its unlocked descriptor frontier reduce live register units.
  LOOM_LOW_SCHEDULE_PRESSURE_PROGRESS_RETIRING_FRONTIER = 6,
} loom_low_schedule_pressure_progress_kind_t;

typedef enum loom_low_schedule_pressure_risk_e {
  // Candidate and its bounded downstream demand remain below pressure limits.
  LOOM_LOW_SCHEDULE_PRESSURE_RISK_NONE = 0,
  // Candidate remains below a cliff but reaches its bounded demand horizon.
  LOOM_LOW_SCHEDULE_PRESSURE_RISK_NEAR_CLIFF = 1,
  // Candidate's required physical pressure crosses a protected cliff.
  LOOM_LOW_SCHEDULE_PRESSURE_RISK_DEBT = 2,
} loom_low_schedule_pressure_risk_t;

// Register debt for 64 canonical register-class IDs. Shared alias pools use
// their representative class, so all aliases identify the same physical bank.
typedef struct loom_low_schedule_register_debt_word_t {
  // Banks whose physical pressure grows beyond their spillable capacity.
  uint64_t banks;
  // Subset of banks in which the candidate opens constrained register
  // lifetimes.
  uint64_t constrained_banks;
} loom_low_schedule_register_debt_word_t;

// Complete bounded score for one ready scheduling candidate.
typedef struct loom_low_schedule_candidate_score_t {
  // Debt words borrowed from the candidate policy until its next selection.
  loom_low_schedule_register_debt_word_t* register_debt;
  // Aggregate live register units after scheduling the candidate.
  uint64_t projected_live_units;
  // Live register units whose last use is the candidate.
  uint64_t killed_live_units;
  // Register result units made live by the candidate.
  uint64_t produced_live_units;
  // Live register values whose last use is the candidate.
  uint32_t killed_live_value_count;
  // Register result values made live by the candidate.
  uint32_t produced_live_value_count;
  // Longest same-block issue-separation path starting at the candidate.
  uint32_t critical_path_cycles;
  // Downstream visible register demand reached through structural nodes.
  uint32_t pressure_demand_units;
  // Register headroom needed by the downstream frontier this candidate opens.
  uint32_t activation_reserve_units;
  // Cycles until all same-block latency-bearing dependencies are ready.
  uint32_t data_ready_stall_cycles;
  // Resource stall after data and hazard prerequisites are satisfied.
  uint32_t resource_stall_cycles;
  // Target-provided issue cost of a completion wait.
  uint32_t completion_wait_cycles;
  // Completion latency opened before a downstream memory-effect consumer.
  uint16_t opened_completion_latency_cycles;
  // Cycles needed to satisfy target minimum-distance hazards.
  uint32_t hazard_stall_cycles;
  // Total stall before the candidate can issue.
  uint32_t effective_stall_cycles;
  // Penalty from the candidate's maximum required physical pressure.
  uint32_t pressure_cliff_penalty;
  // Pressure-cliff penalty from persistent state after the candidate.
  uint32_t persistent_pressure_cliff_penalty;
  // Crossed pressure cliff, or LOOM_LOW_SCHEDULE_PRESSURE_CLIFF_NONE.
  // Presence excludes |units_until_pressure_cliff|.
  uint32_t pressure_cliff_units;
  // Remaining units before the next cliff in a resource the candidate grows,
  // or LOOM_LOW_SCHEDULE_PRESSURE_CLIFF_NONE when none applies or one crossed.
  uint32_t units_until_pressure_cliff;
  // Smallest constrained capacity whose selected completion chain the
  // candidate advances, or UINT32_MAX when it advances none.
  uint32_t active_constrained_completion_capacity;
  // Smallest hard capacity whose transaction-local final the candidate
  // advances, or UINT32_MAX when it advances none.
  uint32_t active_constrained_transaction_final_capacity;
  // Smallest full constrained capacity whose exact next-consumer handoff the
  // candidate opens, or UINT32_MAX when it opens none.
  uint32_t opened_constrained_completion_capacity;
  // Smallest packing-resource capacity whose selected completion chain the
  // candidate advances, or UINT32_MAX when it advances none.
  uint32_t active_register_packing_completion_capacity;
  // Source-order tie breaker.
  uint32_t source_ordinal;
  // Physical descriptor selected for this candidate, or
  // LOOM_LOW_DESCRIPTOR_ORDINAL_NONE for structural nodes.
  uint32_t selected_descriptor_ordinal;
  // Constrained domain corresponding to active_constrained_completion_capacity,
  // or UINT16_MAX when the candidate advances no active completion.
  uint16_t active_constrained_completion_domain_id;
  // Maximum latency of same-block SSA producers consumed by the candidate.
  uint16_t dependency_latency_cycles;
  // Descriptor latency for the candidate itself.
  uint16_t latency_cycles;
  // Maximum latency among non-growing descriptor consumers unlocked by the
  // candidate.
  uint16_t unlocked_non_growing_descriptor_latency_cycles;
  // Resource causing resource_stall_cycles, or LOOM_LOW_RESOURCE_NONE.
  uint16_t bottleneck_resource_id;
  // Target pair-affinity reward. Larger scores are better.
  uint16_t pair_affinity_score;
  // Structurally possible placement alternatives for an equal-benefit pair.
  uint16_t pair_placement_option_count;
  // Number of storage-relation rows owned by the candidate.
  uint16_t storage_relation_count;
  // Register-class or resource ID for the crossed cliff when present,
  // otherwise for the closest upcoming cliff.
  uint16_t pressure_cliff_source_id;
  // Interpretation of pressure_cliff_source_id.
  loom_low_schedule_pressure_source_kind_t pressure_cliff_source_kind;
  // Bounded pressure-recovery behavior of the candidate.
  loom_low_schedule_pressure_progress_kind_t pressure_progress_kind;
  // Physical-pressure risk introduced by the candidate.
  loom_low_schedule_pressure_risk_t pressure_risk;
  // Descriptor-frontier facts discovered while scoring the candidate.
  uint16_t flags;
  // The candidate closes headroom occupied by non-replayable storage.
  bool consumes_non_replayable_headroom;
  // Multi-unit growth reaches an unspillable bank's alignment reserve.
  bool reaches_packing_reserve;
} loom_low_schedule_candidate_score_t;

enum loom_low_schedule_candidate_flag_bits_e {
  // Candidate unlocks a descriptor-backed scheduling node.
  LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_UNLOCKS_DESCRIPTOR = 1u << 0,
  // Candidate unlocks a descriptor without growing register pressure.
  LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_UNLOCKS_NON_GROWING_DESCRIPTOR = 1u << 1,
  // Candidate's downstream activation reaches the remaining headroom of a
  // register-packing resource.
  LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_NEEDS_COMPLETION_RECOVERY = 1u << 2,
  // Candidate advances a live constrained-storage completion chain.
  LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_ADVANCES_CONSTRAINED_COMPLETION = 1u << 3,
  // Candidate grows at least one constrained register-packing resource.
  LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_GROWS_PACKING_RESOURCE = 1u << 4,
  // Candidate itself requires more physical storage than a constrained
  // register class, pressure set, or shared packing resource can provide.
  LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_EXCEEDS_CONSTRAINED_CAPACITY = 1u << 5,
  // Candidate is an at-most-two-cycle cross-bank register move whose newly
  // live physical results each have one consumer and can be rematerialized. It
  // can fill an otherwise idle issue cycle, but opening its destination does
  // not advance blocked work.
  LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_SHORT_REPLAYABLE_REGISTER_MOVE = 1u << 13,
  // Candidate produces a private value whose per-user placement was retained
  // before allocation repair materialized any spill traffic.
  LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_RETAINS_PRE_SPILL_PLACEMENT = 1u << 14,
  // Candidate fills constrained storage without advancing the selected
  // completion that can release storage in that same physical domain.
  LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_CONSUMES_COMPLETION_HEADROOM = 1u << 15,
  // Candidate opens constrained storage above a spillable bank's capacity.
  // Other live values can still spill, so this is pressure debt, not proof
  // that the candidate's mandatory physical footprint cannot fit.
  LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_OPENS_CONSTRAINED_REGISTER_DEBT = 1u << 10,
  // Candidate grows a spillable bank beyond its capacity, independently of
  // whether its new values require physical registers across later repairs.
  LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_OPENS_REGISTER_DEBT = 1u << 11,
  // Candidate's transitive downstream activation reaches a bounded
  // constrained completion domain.
  LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_HAS_CONSTRAINED_ACTIVATION = 1u << 12,
  // Candidate establishes storage for a later operation. Storage setup is
  // actionable only when it also advances storage or unlocks a descriptor.
  LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_STORAGE_SETUP = 1u << 7,
  // Candidate is an input-free descriptor whose live results can all be
  // rematerialized. Captured-input producers retain ordinary pressure scoring
  // so they can retire inputs instead of deferring their complete live range.
  LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_REMATERIALIZABLE_LEAF = 1u << 8,
  // Candidate has exact identity with the selected active register-packing
  // completion.
  LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_EXACT_PACKING_COMPLETION = 1u << 9,
  // Candidate exposes actionable structural storage setup. Numeric identity
  // with LOOM_LOW_SCHEDULE_NODE_FLAG_DESCRIPTOR_SETUP lets final-producer
  // publication copy the fact without a branch or lookup.
  LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_ADVANCES_STORAGE =
      LOOM_LOW_SCHEDULE_NODE_FLAG_DESCRIPTOR_SETUP,
};
static_assert(
    LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_CONSUMES_COMPLETION_HEADROOM <= UINT16_MAX,
    "candidate flags must fit in loom_low_schedule_candidate_score_t");
static_assert(
    (LOOM_LOW_SCHEDULE_NODE_FLAG_PAIR_TRANSPARENT << 1u) ==
        LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_ADVANCES_STORAGE,
    "pair-transparent nodes must map directly to storage-advance candidates");

// Returns true when |strategy| simulates register and target pressure.
static inline bool loom_low_schedule_strategy_uses_pressure(
    loom_low_schedule_strategy_t strategy) {
  return strategy >= LOOM_LOW_SCHEDULE_STRATEGY_PRESSURE &&
         strategy <= LOOM_LOW_SCHEDULE_STRATEGY_RESOURCE_STALL;
}

// Initializes simulation scratch for a pressure-aware scheduling strategy.
iree_status_t loom_low_schedule_pressure_initialize(
    loom_low_schedule_build_state_t* state, iree_host_size_t node_count,
    loom_low_schedule_pressure_state_t* out_pressure_state);

// Merges a retained block's producer-owned pressure contributions into the
// current function's derived-resource high-water state.
void loom_low_schedule_pressure_retain_block(
    loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state,
    const loom_low_schedule_table_t* previous, uint32_t block_index);

loom_low_schedule_ready_keys_t loom_low_schedule_pressure_ready_keys(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state, uint32_t node_index);

// Refreshes pressure-recovery nomination after the first descriptor consumer
// becomes unlockable. Each producer makes this transition at most once.
void loom_low_schedule_pressure_promote_ready_producer(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state,
    loom_low_schedule_ready_policy_t* ready_policy, uint32_t node_index);

// Computes the pressure-view key for one ready node.
uint64_t loom_low_schedule_pressure_ready_key(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state, uint32_t node_index);

void loom_low_schedule_pressure_initialize_block(
    loom_low_schedule_build_state_t* state,
    const loom_low_schedule_block_t* block_record,
    loom_low_schedule_pressure_state_t* pressure_state);

void loom_low_schedule_pressure_initialize_current_cliff_penalty(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state);

// Advances the reverse source-order pressure baseline through |node|.
void loom_low_schedule_reverse_source_pressure_node(
    loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state,
    const loom_low_schedule_node_t* node);

// Starts a reverse source-order block sweep at its canonical live-outs.
// Block-local live state is reset; function-wide high-water marks are retained.
void loom_low_schedule_initialize_source_pressure_block(
    loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state, uint32_t block_index);

// Resets mutable state used to reconstruct source-order pressure ceilings.
void loom_low_schedule_reset_source_pressure_sweep(
    loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state);

iree_status_t loom_low_schedule_pressure_initialize_unlock_summaries(
    loom_low_schedule_build_state_t* state, uint32_t node_count,
    loom_low_schedule_pressure_state_t* pressure_state);

// Publishes an admitted source-range consumer whose sole remaining dependency
// group belongs to an unscheduled producer. Range admission is owned by the
// list scheduler; dependency readiness alone cannot cross a source boundary.
void loom_low_schedule_pressure_publish_unlock_consumer(
    loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state,
    loom_low_schedule_ready_policy_t* ready_policy, uint32_t group_index);

// Queries the retained descriptor frontier for a consumer made ready by
// |candidate_node| that is the final local consumer of another live operand in
// |resource|. Forwarded values cannot retire locally. The resource's pressure
// projection determines whether this continuation is constrained.
bool loom_low_schedule_pressure_candidate_unlocks_packing_continuation(
    const loom_low_schedule_build_state_t* state,
    const loom_low_schedule_pressure_state_t* pressure_state,
    uint32_t candidate_node,
    const loom_low_register_packing_resource_t* resource);

void loom_low_schedule_pressure_score_candidate(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state,
    const loom_low_schedule_ready_policy_t* ready_policy,
    const uint32_t* indegrees, uint32_t node_index,
    loom_low_schedule_register_debt_word_t* register_debt,
    loom_low_schedule_candidate_score_t* out_score);

// Resolves a pressure source to its target descriptor-authored name.
iree_string_view_t loom_low_schedule_pressure_source_name(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_source_kind_t source_kind, uint16_t source_id);

void loom_low_schedule_pressure_note_node_scheduled(
    loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state, uint32_t node_index,
    const loom_low_schedule_candidate_score_t* score);

void loom_low_schedule_pressure_update_ready_consumers(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state,
    loom_low_schedule_ready_policy_t* ready_policy, uint32_t scheduled_node);

// Computes pressure-aware priorities and the optional source-order baseline
// using the scratch initialized for this scheduling strategy.
void loom_low_schedule_pressure_compute_node_priorities(
    loom_low_schedule_build_state_t* state, iree_host_size_t node_count,
    const loom_low_schedule_dependency_detail_index_t* dependency_details,
    loom_low_schedule_pressure_state_t* pressure_state);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_SCHEDULE_PRESSURE_H_
