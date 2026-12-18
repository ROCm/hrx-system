// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Mutable context for one target-low scheduling run.

#ifndef LOOM_CODEGEN_LOW_SCHEDULE_CONTEXT_H_
#define LOOM_CODEGEN_LOW_SCHEDULE_CONTEXT_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/analysis/liveness.h"
#include "loom/codegen/low/function.h"
#include "loom/codegen/low/memory_access.h"
#include "loom/codegen/low/register_requirements.h"
#include "loom/codegen/low/representation_binding.h"
#include "loom/codegen/low/schedule/dependency_incoming.h"
#include "loom/codegen/low/schedule/dependency_index.h"
#include "loom/codegen/low/schedule/resource_calendar.h"
#include "loom/codegen/low/schedule/resource_demand.h"
#include "loom/codegen/low/schedule/setup_order.h"
#include "loom/codegen/low/schedule/storage_lifetime.h"
#include "loom/codegen/low/schedule/storage_relation_index.h"
#include "loom/codegen/low/schedule/types.h"
#include "loom/codegen/low/target_binding.h"
#include "loom/ir/local_value_domain.h"
#include "loom/ir/module.h"
#include "loom/util/cfg_graph.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LOOM_LOW_SCHEDULE_PAIR_AFFINITY_RECORD_NONE UINT32_MAX

typedef struct loom_low_allocation_target_constraints_t
    loom_low_allocation_target_constraints_t;
typedef struct loom_low_schedule_call_pressure_table_t
    loom_low_schedule_call_pressure_table_t;

typedef struct loom_low_schedule_dependency_endpoint_t {
  // Descriptor-local attachment row, or LOOM_LOW_ID_NONE.
  uint16_t attachment_index;
  // Target timing event observed at this endpoint, or NONE.
  uint16_t timing_event_id;
  // Kind of descriptor attachment named by attachment_index.
  loom_low_schedule_dependency_attachment_kind_t attachment_kind;
  // Whether the endpoint is a commutative implicit state update.
  bool is_commutative_state_update;
} loom_low_schedule_dependency_endpoint_t;

typedef struct loom_low_schedule_state_access_t {
  // Node performing the architectural-state access, or NONE.
  uint32_t node_index;
  // Descriptor attachment carrying the access timing event.
  loom_low_schedule_dependency_endpoint_t endpoint;
} loom_low_schedule_state_access_t;

typedef struct loom_low_schedule_hazard_state_t {
  // Hazard kind tracked by this state.
  loom_low_hazard_kind_t kind;
  // Interpretation of reference_id.
  loom_low_hazard_reference_kind_t reference_kind;
  // Resource, counter, or target-owned hazard identifier.
  uint16_t reference_id;
  // Producer stage published by the most recent matching scheduled hazard.
  uint16_t producer_stage;
  // Region block containing the most recent producer.
  uint32_t block_index;
  // Most recent producer node index.
  uint32_t node_index;
  // Scheduled ordinal of the most recent producer.
  uint32_t scheduled_ordinal;
  // Abstract issue cycle of the most recent producer.
  uint32_t issue_cycle;
  // Hazard row ordinal within the producer node's schedule class.
  uint16_t hazard_ordinal;
  // Required minimum distance published by the producer row.
  uint16_t distance;
  // Hazard flags published by the producer row.
  loom_low_hazard_flags_t hazard_flags;
} loom_low_schedule_hazard_state_t;

typedef struct loom_low_schedule_state_read_record_t {
  // Architectural-state read retained until a later write subsumes it.
  loom_low_schedule_state_access_t access;
  // Next outstanding read for the same class, in reverse source/node order.
  uint32_t next_record;
} loom_low_schedule_state_read_record_t;

typedef struct loom_low_schedule_pair_affinity_record_t {
  // Descriptor-set ordinal that can be the first visible packet.
  uint32_t first_descriptor_ordinal;
  // Descriptor-set ordinal that can be the second visible packet.
  uint32_t second_descriptor_ordinal;
  // Next pair-affinity record for the same first descriptor.
  uint32_t next_record;
  // Next pair-affinity record for the same second descriptor.
  uint32_t reverse_next_record;
  // Relative benefit for forming this pair.
  uint16_t priority;
  // Index + 1 into the pair-affinity placement recipe table.
  uint16_t placement_recipe_index;
} loom_low_schedule_pair_affinity_record_t;

typedef struct loom_low_schedule_preferred_pair_node_t {
  // Preferred predecessor node, or LOOM_LOW_SCHEDULE_NODE_NONE.
  uint32_t predecessor_node;
  // Preferred successor node, or LOOM_LOW_SCHEDULE_NODE_NONE.
  uint32_t successor_node;
} loom_low_schedule_preferred_pair_node_t;

typedef struct loom_low_schedule_storage_read_record_t {
  // Node that reads a value whose storage may later be consumed by a tied op.
  uint32_t reader_node;
  // First register unit read relative to the tracked value.
  uint32_t unit_offset;
  // Number of contiguous register units read.
  uint32_t unit_count;
  // Register part mask read by reader_node.
  loom_low_register_part_mask_t read_mask;
  // Descriptor-local operand row for the read, or LOOM_LOW_ID_NONE.
  uint16_t descriptor_operand_index;
  // Timing event observed by the read, or LOOM_LOW_TIMING_EVENT_NONE.
  uint16_t timing_event_id;
  // Next outstanding storage-read record for the same value ordinal.
  uint32_t next_record;
} loom_low_schedule_storage_read_record_t;

typedef struct loom_low_schedule_effect_frontier_entry_t {
  // Node carrying the outstanding descriptor effect.
  uint32_t node_index;
  // Descriptor-local effect row, or LOOM_LOW_ID_NONE for structural effects.
  uint16_t effect_ordinal;
  // Producer event published to later effects, or NONE.
  uint16_t producer_event_id;
  // Borrowed alias summary from the function memory-access table or immutable
  // memory-space summary storage, retained for every outstanding effect.
  const loom_low_memory_access_summary_t* summary;
} loom_low_schedule_effect_frontier_entry_t;

typedef struct loom_low_schedule_edge_source_record_t {
  // Structural source value being traced toward a packet producer.
  loom_value_ordinal_t value_ordinal;
  // First relevant unit in value_ordinal.
  uint32_t value_unit_offset;
  // Corresponding first unit in the edge destination value.
  uint32_t destination_unit_offset;
  // Number of storage units mapped by this record.
  uint32_t unit_count;
} loom_low_schedule_edge_source_record_t;

enum loom_low_schedule_value_flag_bits_e {
  // Value is live in the current simulated block schedule.
  LOOM_LOW_SCHEDULE_VALUE_FLAG_LIVE = 1u << 0,
  // Value ordinal is present in storage_read_touched_ordinals.
  LOOM_LOW_SCHEDULE_VALUE_FLAG_STORAGE_READ_TOUCHED = 1u << 1,
  // Reads must be tracked because storage can be overwritten in-place.
  LOOM_LOW_SCHEDULE_VALUE_FLAG_STORAGE_READ_TRACKED = 1u << 2,
  // Candidate alias claim scratch has been initialized for this value.
  LOOM_LOW_SCHEDULE_VALUE_FLAG_CANDIDATE_ALIAS_CLAIM = 1u << 3,
  // Value has at least one active incoming pressure alias relation.
  LOOM_LOW_SCHEDULE_VALUE_FLAG_ACTIVE_PRESSURE_ALIAS = 1u << 4,
  // Value ordinal is present in the pressure state's touched-value list.
  LOOM_LOW_SCHEDULE_VALUE_FLAG_PRESSURE_TOUCHED = 1u << 5,
  // Storage survives the block through a live-out value or branch payload.
  LOOM_LOW_SCHEDULE_VALUE_FLAG_FORWARDED = 1u << 6,
  // At least one occurrence in the current candidate reads after result writes.
  LOOM_LOW_SCHEDULE_VALUE_FLAG_CANDIDATE_LATE_READ = 1u << 7,
  // Allocation requires a register or the class names physical candidates.
  // Scheduling protects that finite capacity; allocation still owns spilling.
  LOOM_LOW_SCHEDULE_VALUE_FLAG_CONSTRAINED_REGISTER = 1u << 8,
  // Definition creates independent storage before its input reads complete.
  LOOM_LOW_SCHEDULE_VALUE_FLAG_EARLY_WRITE = 1u << 9,
  // A short register move can recreate this result across register banks.
  LOOM_LOW_SCHEDULE_VALUE_FLAG_REPLAYABLE_REGISTER_MOVE_RESULT = 1u << 10,
  // Recreating this descriptor result retains no input in its storage domain.
  LOOM_LOW_SCHEDULE_VALUE_FLAG_REPLAYABLE_OUTSIDE_DOMAIN = 1u << 11,
  // A consuming storage relation updates this value's register contents.
  LOOM_LOW_SCHEDULE_VALUE_FLAG_WRITTEN_IN_PLACE = 1u << 12,
};
typedef uint16_t loom_low_schedule_value_flags_t;

// Selected local exit for one value in a bounded constrained pressure domain.
typedef struct loom_low_schedule_constrained_completion_path_t {
  // Additional live units needed to reach the exit from the value producer.
  uint32_t activation_units;
  // Exit node, or LOOM_LOW_SCHEDULE_NODE_NONE when no local exit is reachable.
  uint32_t sink;
} loom_low_schedule_constrained_completion_path_t;

// Mutable scheduling facts indexed by function-local value ordinal. The
// acquired value domain owns the corresponding module value IDs.
typedef struct loom_low_schedule_value_record_t {
  // State-graph construction and pressure scheduling do not overlap. Reuse
  // their three mutable words instead of charging every value for both phases.
  union {
    // First same-class architectural-state writer after the producer.
    loom_low_schedule_state_access_t state_next_write;
    struct {
      // Live units currently charged to this value in the pressure model.
      uint32_t live_unit_count;
      // Units inherited before result writes while scoring a candidate.
      uint32_t candidate_transferred_units;
      // Remaining local operands plus one retained use for a block live-out.
      uint32_t remaining_use_count;
    };
  };
  // Register units contributed to the pressure model.
  uint32_t unit_count;
  // Descriptor-set-local register class, or LOOM_LOW_REG_CLASS_NONE.
  uint16_t register_class_id;
  // Mutable per-schedule flags.
  loom_low_schedule_value_flags_t flags;
} loom_low_schedule_value_record_t;

static_assert(sizeof(loom_low_schedule_value_record_t) == 20,
              "schedule value records must remain compact");

static inline bool loom_low_schedule_value_has_constrained_register(
    const loom_low_schedule_value_record_t* value) {
  return iree_any_bit_set(value->flags,
                          LOOM_LOW_SCHEDULE_VALUE_FLAG_CONSTRAINED_REGISTER);
}

typedef struct loom_low_schedule_pressure_set_limit_t {
  // Hard live-unit limit shared by the pressure set.
  uint32_t live_unit_limit;
  // Representative descriptor register class used by diagnostics.
  uint16_t representative_reg_class_id;
  // Dense bounded constrained completion domain, or UINT16_MAX when absent.
  uint16_t constrained_completion_domain_id;
  // True when every register class sharing the limit is unspillable.
  uint8_t all_classes_unspillable;
  // True when values or architectural state use multiple member classes.
  uint8_t has_multiple_active_reg_classes;
} loom_low_schedule_pressure_set_limit_t;

// One bounded constrained register-pressure domain.
typedef struct loom_low_schedule_completion_domain_t {
  // Hard live-unit capacity, including any shared register pressure set.
  uint32_t capacity;
  // Representative class selecting the class or shared pressure counter.
  uint16_t reg_class_id;
} loom_low_schedule_completion_domain_t;

enum loom_low_schedule_active_reg_class_flag_bits_e {
  LOOM_LOW_SCHEDULE_ACTIVE_REG_CLASS_FLAG_PRESENT = 1u << 0,
  LOOM_LOW_SCHEDULE_ACTIVE_REG_CLASS_FLAG_STRUCTURAL_RESULT = 1u << 1,
};

typedef struct loom_low_schedule_build_state_t {
  // Result-arena block pressure contributions, dense by block then class.
  uint64_t* block_pressure_peaks;
  // Module containing the low function being scheduled.
  loom_module_t* module;
  // Scheduler options provided by the caller.
  const loom_low_schedule_options_t* options;
  // Direct register-class pressure cliffs from |options|, or NULL.
  const loom_target_residency_direct_resource_table_t* pressure_cliffs;
  // Derived target pressure resources from |options|, or NULL.
  const loom_target_residency_derived_resource_table_t* pressure_resources;
  // Arena owning schedule results retained by downstream consumers.
  iree_arena_allocator_t* arena;
  // Working state released when scheduling returns, before allocation starts.
  iree_arena_allocator_t* scratch_arena;
  // Low function definition operation being scheduled.
  const loom_op_t* function_op;
  // Body region of function_op.
  loom_region_t* body;
  // Resolved target records and descriptor set for the low function.
  loom_low_resolved_target_t target;
  // Descriptor register-class resolver for module register types.
  loom_low_register_type_resolver_t register_type_resolver;
  // Active function-local value domain for this scheduling run.
  const loom_local_value_domain_t* value_domain;
  // Structural register requirements borrowed from the immutable function
  // model.
  const loom_low_register_requirement_t* register_requirements;
  // Canonical physical-storage identities borrowed from function preparation.
  const loom_value_ordinal_t* storage_origins;
  // Shared read-only control-flow graph for the function body.
  const loom_cfg_graph_t* cfg_graph;
  // Canonical block-boundary liveness borrowed from the function model.
  const loom_liveness_dataflow_t* liveness_dataflow;
  // Dense per-local-value scheduler records indexed by value ordinal.
  loom_low_schedule_value_record_t* values;
  // Least expensive local exit for each compiler-produced constrained value.
  // Allocated by value ordinal only when bounded constrained domains exist.
  loom_low_schedule_constrained_completion_path_t*
      value_constrained_completions;
  // Defining schedule node indexed by local value ordinal.
  uint32_t* value_producer_nodes;
  // Schedule block records indexed by region block ordinal.
  loom_low_schedule_block_t* blocks;
  // Schedule node records indexed by scheduler node ordinal.
  loom_low_schedule_node_t* nodes;
  // Source-ordered call nodes populated by the scheduler's collection walk.
  uint32_t* call_node_indices;
  // Exact call-node count established before allocating the call index.
  iree_host_size_t call_node_count;
  // Per-block liveness order records populated as nodes are scheduled.
  loom_liveness_block_order_t* liveness_block_orders;
  // Operation pointers in final scheduled order.
  const loom_op_t** scheduled_ops;
  // Authored scope controls collected during the node walk.
  loom_low_schedule_scope_builder_t scope_builder;
  // Scope identities and CFG entry states retained for graph consumers.
  loom_low_schedule_scopes_t scopes;
  // Stable dependency graph accumulated while building the schedule DAG.
  loom_low_schedule_dependency_graph_t dependencies;
  // New dependency segment storage. Effect construction uses result storage;
  // other phases use scratch unless full inspection retains the graph.
  iree_arena_allocator_t* dependency_arena;
  // Contiguous effect dependencies produced by effect-frontier construction.
  loom_low_schedule_dependency_range_t effect_dependencies;
  // Producer-retained setup fan-out for exclusive storage and allocation
  // repair.
  loom_low_schedule_setup_order_t setup_order;
  // Compact verified storage relations grouped by owning schedule node.
  loom_low_schedule_storage_relation_index_t storage_relations;
  // Retained copy/tied header lifetimes and producer-owned edge handoffs.
  loom_low_schedule_storage_lifetimes_t storage_lifetimes;
  // Total storage relations counted while populating schedule nodes.
  iree_host_size_t storage_relation_count;
  // Compact producer/consumer groups used by list scheduling.
  loom_low_schedule_dependency_index_t dependency_index;
  // Same-block dependency groups indexed by consumer for reverse traversals.
  loom_low_schedule_dependency_incoming_index_t dependency_incoming_index;
  // Node indices in final scheduled order.
  uint32_t* scheduled_node_indices;
  // Contiguous node groups sharing an abstract issue cycle.
  loom_low_schedule_issue_group_t* issue_groups;
  // Pressure-model steps in scheduled order for scored strategy runs.
  loom_low_schedule_pressure_step_t* pressure_steps;
  // Candidate decisions in scheduled order when requested.
  loom_low_schedule_candidate_decision_t* candidate_decisions;
  // Descriptor effects in scheduled order.
  loom_low_schedule_effect_use_t* effect_uses;
  // Exact cross-block memory completions retained for target consumers.
  loom_low_schedule_memory_completion_edge_t* memory_completion_edges;
  // Descriptor hazard rows in scheduled order.
  loom_low_schedule_hazard_use_t* hazard_uses;
  // Minimum-distance hazard gaps in scheduled order.
  loom_low_schedule_hazard_gap_t* hazard_gaps;
  // Schedule-class model quality summaries in schedule-class order.
  loom_low_schedule_model_summary_t* model_summaries;
  // Capacity-aware resource occupancy for the current scheduled block.
  loom_low_schedule_resource_calendar_t resource_calendar;
  // Unavoidable issue demand and equivalent-form prices for the current block.
  loom_low_schedule_resource_demand_t resource_demand;
  // Earliest issue cycle allowed by each node's latency-bearing dependencies.
  uint32_t* node_ready_issue_cycles;
  // Null unless a scope sets a partial register write interval. Initially
  // the interval per write, then reverse issue priority per producer.
  uint32_t* node_stage_priorities;
  // Incremental completion-wait costs for resource-stall candidate scoring.
  uint16_t* node_completion_cost_cycles;
  // Completion latency opened by counter-tracked memory-effect producers.
  uint16_t* node_opened_completion_latency_cycles;
  // Maximum same-block producer latency consumed by each node.
  uint16_t* node_dependency_latency_cycles;
  // Longest same-block latency path starting at each node.
  uint32_t* node_critical_path_cycles;
  // Pressure-order (last load, store) keys within a source range. UINT64_MAX
  // marks nodes outside every such transfer. NULL for all other strategies.
  uint64_t* node_transfer_keys;
  // Downstream visible register demand reached through structural nodes.
  uint32_t* node_pressure_demand_units;
  // Maximum downstream register width needed to advance each node's value.
  uint32_t* node_pressure_activation_units;
  // Downstream activation footprint indexed by schedule node then bounded
  // constrained completion domain.
  uint32_t* node_constrained_activation_units;
  // Per-node packing facts retained by the reverse priority analysis. Each
  // table is indexed by schedule node then register-packing resource.
  struct {
    // Exact resource footprint of the node's immutable result values.
    uint64_t* result_units;
    // Downstream activation footprint beyond the node's result footprint.
    uint32_t* activation_units;
    // Earliest downstream resource exit in source order, or NODE_NONE.
    uint32_t* completion_sinks;
  } node_register_packing;
  // Most recent producer state for each minimum-distance hazard key.
  loom_low_schedule_hazard_state_t* hazard_states;
  // Descriptor register-class state read/write bits, dense by register class.
  uint8_t* reg_class_state_flags;
  // Function-local register-class presence bits used by packing resources.
  uint8_t* active_reg_class_flags;
  // Bitset of descriptors that have contributed their state classes.
  uint64_t* indexed_descriptor_bits;
  // Hard register-pressure limits used while scoring candidates.
  struct {
    // Live-unit limits indexed by descriptor register-class ID. Classes in a
    // shared pressure set use pressure_sets instead.
    uint32_t* by_reg_class;
    // Shared limits indexed by one-based register pressure-set ID.
    loom_low_schedule_pressure_set_limit_t* pressure_sets;
    // Highest active shared pressure-set ID, or zero when none are present.
    uint16_t pressure_set_count;
    // Hard limits and live-counter identities indexed by completion domain.
    loom_low_schedule_completion_domain_t* constrained_completion_domains;
    // Completion-domain IDs indexed by descriptor register-class ID.
    uint16_t* constrained_completion_domain_ids_by_reg_class;
    // Number of bounded constrained completion domains.
    uint16_t constrained_completion_domain_count;
    // Effective capacities indexed by descriptor packing-resource ID.
    // UINT32_MAX marks a resource duplicating direct register pressure.
    uint32_t* register_packing_resource_capacities;
    // Number of packing resources carrying an independent pressure signal.
    uint16_t active_register_packing_resource_count;
  } pressure_limits;
  // Resolved allocation limits shared by pressure-domain construction.
  const loom_low_allocation_target_constraints_t* allocation_constraints;
  // Sparse capacities observed by values crossing retained calls.
  const loom_low_schedule_call_pressure_table_t* call_pressure;
  // Most recent architectural-state writer, dense by register class.
  loom_low_schedule_state_access_t* state_last_writes;
  // First architectural-state writer in the current block, dense by register
  // class.
  loom_low_schedule_state_access_t* state_first_writes;
  // Current-block observations or replacements requiring ordered state writes,
  // dense by register class. Zero permits commutative write reordering.
  uint8_t* state_requires_write_order;
  // Most recent non-writing state-ordering access, dense by register class.
  loom_low_schedule_state_access_t* state_ordering_frontiers;
  // Readers retained until the next actual writer, dense by register class.
  // Ordering fences cover older readers transitively without retiring them.
  uint32_t* state_read_heads;
  // Outstanding state-read records used by state_read_heads.
  loom_low_schedule_state_read_record_t* state_read_records;
  // Pair-affinity record heads, dense by first descriptor ordinal.
  uint32_t* pair_affinity_heads;
  // Pair-affinity record heads by second descriptor ordinal when pair setup is
  // present.
  uint32_t* pair_affinity_reverse_heads;
  // Pair-affinity records linked from pair_affinity_heads.
  loom_low_schedule_pair_affinity_record_t* pair_affinity_records;
  // Concrete preferred-pair neighbors indexed by schedule node.
  loom_low_schedule_preferred_pair_node_t* preferred_pair_nodes;
  // Concrete placement-sensitive pair opportunities in scheduled order.
  loom_low_placement_pair_use_t* placement_pair_uses;
  // Reusable descriptor-row projection for one packet's operands.
  struct {
    // Descriptor-local row indices keyed by packet operand index.
    uint16_t* indices;
    // Allocated entries in |indices|.
    iree_host_size_t capacity;
  } descriptor_operands;
  // Per-block readers of values whose storage may be consumed by tied ops.
  struct {
    // Outstanding read lists, dense by canonical physical-storage ordinal.
    // Only canonical identities own lists and enter touched_ordinals.
    uint32_t* heads;
    // Read records used by heads.
    loom_low_schedule_storage_read_record_t* records;
    // Value ordinals whose heads were touched in the current block.
    loom_value_ordinal_t* touched_ordinals;
    // Reusable worklist for edge source ranges composed through aliases.
    loom_low_schedule_edge_source_record_t* edge_source_worklist;
    // Allocated edge-source worklist capacity.
    iree_host_size_t edge_source_worklist_capacity;
    // Reusable source-relation flags indexed by node operand.
    uint8_t* operand_relation_flags;
    // Allocated entries in |operand_relation_flags|.
    iree_host_size_t operand_relation_flag_capacity;
    // Number of populated read records.
    iree_host_size_t record_count;
    // Allocated read record capacity.
    iree_host_size_t record_capacity;
    // Number of touched value ordinals in the current block.
    iree_host_size_t touched_count;
  } storage_reads;
  // Scratch outstanding effect reads, reused for each block.
  loom_low_schedule_effect_frontier_entry_t* effect_read_entries;
  // Scratch outstanding effect writes, reused for each block.
  loom_low_schedule_effect_frontier_entry_t* effect_write_entries;
  // Optional source-derived memory access records for the function.
  const loom_low_memory_access_map_t* memory_accesses;
  // Per-resource aggregate resource pressure, dense by descriptor resource id
  // until compacted after scheduling.
  loom_low_schedule_resource_summary_t* resource_summaries;
  // Issue uses that establish matrix/vector coexecution retention state.
  iree_host_size_t matrix_coexecution_source_use_count;
  // Number of populated scheduled_node_indices entries.
  iree_host_size_t scheduled_node_count;
  // Number of populated issue-group entries.
  iree_host_size_t issue_group_count;
  // Number of error diagnostics emitted while attempting scheduling.
  uint32_t error_count;
  // Terminal hard-scheduling failure recorded during schedule construction.
  loom_low_schedule_failure_t failure;
  // Number of populated pressure_steps entries.
  iree_host_size_t pressure_step_count;
  // Number of populated candidate_decisions entries.
  iree_host_size_t candidate_decision_count;
  // Number of populated resource_uses entries.
  iree_host_size_t resource_use_count;
  // Number of populated effect_uses entries.
  iree_host_size_t effect_use_count;
  // Number of populated memory_completion_edges entries.
  iree_host_size_t memory_completion_edge_count;
  // Number of populated hazard_uses entries.
  iree_host_size_t hazard_use_count;
  // Number of populated hazard_gaps entries.
  iree_host_size_t hazard_gap_count;
  // Number of populated model_summaries entries.
  iree_host_size_t model_summary_count;
  // Number of populated hazard_states entries.
  iree_host_size_t hazard_state_count;
  // Number of populated resource_summaries entries after compaction.
  iree_host_size_t resource_summary_count;
  // Number of populated outstanding state-read records.
  iree_host_size_t state_read_record_count;
  // Allocated outstanding state-read record capacity.
  iree_host_size_t state_read_record_capacity;
  // Number of populated pair-affinity records.
  iree_host_size_t pair_affinity_record_count;
  // Number of consumers published to final-producer unlock summaries.
  uint64_t unlock_summary_publication_count;
  // Number of detached transfer nodes that can set up placement-sensitive
  // pairs.
  iree_host_size_t detached_transfer_node_count;
  // Number of populated placement-pair use records.
  iree_host_size_t placement_pair_use_count;
  // Allocated effect-frontier read scratch capacity.
  iree_host_size_t effect_read_capacity;
  // Allocated effect-frontier write scratch capacity.
  iree_host_size_t effect_write_capacity;
  // Allocated effect-use record capacity.
  iree_host_size_t effect_use_capacity;
  // Allocated hazard-use record capacity.
  iree_host_size_t hazard_use_capacity;
  // Allocated hazard-gap record capacity.
  iree_host_size_t hazard_gap_capacity;
  // Allocated hazard-state record capacity.
  iree_host_size_t hazard_state_capacity;
  // Current block being scheduled.
  uint32_t current_block_index;
  // Current estimated issue cycle in the block, excluding compile-time ops.
  uint32_t current_issue_cycle;
  // Pending visible descriptor node that can start a target pair.
  uint32_t pending_pair_affinity_node;
  // Optional lifetime constraints found during setup classification.
  loom_low_schedule_flags_t available_repairs;
} loom_low_schedule_build_state_t;

// Returns the pressure set shared by active function classes, or zero when the
// class can use its class-local counter for this schedule.
static inline uint16_t loom_low_schedule_reg_class_pressure_set_id(
    const loom_low_schedule_build_state_t* state, uint16_t reg_class_id) {
  const uint16_t pressure_set_id = loom_low_reg_class_pressure_set_id(
      &state->target.descriptor_set->reg_classes[reg_class_id]);
  return pressure_set_id != 0 && state->pressure_limits.pressure_sets != NULL &&
                 state->pressure_limits.pressure_sets[pressure_set_id]
                     .has_multiple_active_reg_classes
             ? pressure_set_id
             : 0;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_SCHEDULE_CONTEXT_H_
