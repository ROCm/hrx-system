// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/storage_interference.h"

#include <string.h>

#include "loom/analysis/control_uniformity.h"
#include "loom/analysis/kernel_synchronization_legality.h"
#include "loom/analysis/liveness.h"
#include "loom/analysis/liveness_events.h"
#include "loom/ir/context.h"
#include "loom/ops/kernel/launch_config.h"
#include "loom/ops/kernel/ops.h"
#include "loom/util/cfg_graph.h"
#include "loom/util/cfg_postdominance.h"
#include "loom/util/fact_cfg.h"

typedef uint8_t loom_storage_interference_entry_flags_t;

#define LOOM_STORAGE_INTERFERENCE_ENTRY_ROOT ((uint8_t)1u << 0)
#define LOOM_STORAGE_INTERFERENCE_ENTRY_COMPLETE ((uint8_t)1u << 1)
#define LOOM_STORAGE_INTERFERENCE_ENTRY_REPEATED ((uint8_t)1u << 2)
#define LOOM_STORAGE_INTERFERENCE_ENTRY_SINGLE_INSTANCE ((uint8_t)1u << 3)
#define LOOM_STORAGE_INTERFERENCE_ENTRY_WORKGROUP_CUT ((uint8_t)1u << 4)

typedef struct loom_storage_interference_barrier_t {
  // Workgroup acq_rel rendezvous in source traversal order.
  const loom_op_t* op;
  // Retained proof that all workgroup invocations reach the rendezvous.
  bool uniform;
} loom_storage_interference_barrier_t;

typedef struct loom_storage_interference_bounds_t {
  // Earliest operation ordinal, or UINT64_MAX for an empty range.
  uint64_t first;
  // Latest operation ordinal, or zero for an empty range.
  uint64_t last;
} loom_storage_interference_bounds_t;

typedef struct loom_storage_interference_cfg_block_t {
  // Current root's accesses projected into this block.
  loom_storage_interference_bounds_t accesses;
  // First uniform barrier in the retained table, or UINT32_MAX when absent.
  uint32_t first_barrier;
  // Last uniform barrier in the retained table, or UINT32_MAX when absent.
  uint32_t last_barrier;
} loom_storage_interference_cfg_block_t;

enum {
  // An access since the last rendezvous belongs to the current instance.
  LOOM_STORAGE_INTERFERENCE_CURRENT_ACCESS = 1u << 0,
  // An access since the last rendezvous precedes the latest allocation.
  LOOM_STORAGE_INTERFERENCE_PREVIOUS_ACCESS = 1u << 1,
  // The block already has a pending worklist entry.
  LOOM_STORAGE_INTERFERENCE_QUEUED = 1u << 2,
};

typedef struct loom_storage_interference_async_access_t {
  // Buffer or view whose allocation instance is accessed asynchronously.
  loom_value_ordinal_t reference_ordinal;
  // Token result locating the start of the asynchronous transfer.
  loom_value_ordinal_t token_ordinal;
  // Group named by the first known completing wait in the transfer's block.
  loom_value_ordinal_t completion_group_ordinal;
} loom_storage_interference_async_access_t;

typedef struct loom_storage_interference_lifetime_scratch_t {
  // Temporary storage released after the per-root proof bits are retained.
  iree_arena_allocator_t arena;
  // Known asynchronous access extents touching repeated allocations.
  loom_storage_interference_async_access_t* async_accesses;
  // Number of initialized asynchronous extents.
  iree_host_size_t async_access_count;
  // Allocated asynchronous extent capacity.
  iree_host_size_t async_access_capacity;
} loom_storage_interference_lifetime_scratch_t;

typedef struct loom_storage_interference_phase_t {
  // First access anchor in the allocation block, or UINT64_MAX when absent.
  uint64_t first_access_ordinal;
  // Bit per CFG block with unretired accesses, or NULL when unknown.
  const uint64_t* cfg_busy_blocks;
  // Definition point of the repeated workgroup allocation.
  uint32_t allocation_point;
  // First point of the outermost block executing this allocation at most once.
  uint32_t reentry_point;
  // Beginning of the complete alias and asynchronous lifetime envelope.
  uint32_t first_live_point;
  // End of all alias lifetimes and asynchronous accesses in source order.
  uint32_t last_live_point;
  // First point of a containing block with a final uniform rendezvous.
  uint32_t retirement_start;
  // End of that block, or zero when no final rendezvous proves retirement.
  uint32_t retirement_end;
  // Allocation block in the function CFG when cfg_busy_blocks is populated.
  uint16_t cfg_allocation_block;
} loom_storage_interference_phase_t;

static_assert(sizeof(loom_storage_interference_phase_t) <= 56,
              "phase facts must remain sparse in repeated workgroup roots");

typedef struct loom_storage_interference_private_lifetime_t {
  // Sorted, coalesced live ranges for the root and all of its aliases.
  loom_liveness_segment_t* segments;
  // Number of populated segments.
  iree_host_size_t count;
  // Allocated segment capacity.
  iree_host_size_t capacity;
  // Start of the currently open union interval during the lifetime sweep.
  uint32_t open_point;
} loom_storage_interference_private_lifetime_t;

typedef struct loom_storage_interference_footprint_t {
  // Memory access and asynchronous completion operations for this root.
  const loom_op_t** operations;
  // Sparse lifetime facts selected by the root's memory space.
  union {
    // Repeated-workgroup retirement facts, or NULL when not needed.
    loom_storage_interference_phase_t* workgroup;
    // Private instance live ranges, or NULL when the proof is incomplete.
    loom_storage_interference_private_lifetime_t* private_ranges;
  } lifetime;
  // Number of initialized operations.
  uint32_t operation_count;
  // Allocated operation pointer capacity.
  uint32_t operation_capacity;
} loom_storage_interference_footprint_t;

static_assert(sizeof(loom_storage_interference_footprint_t) <= 24,
              "storage footprints must remain compact");

typedef struct loom_storage_interference_entry_t {
  // Root, provenance completeness, and instance-lifetime proof bits.
  loom_storage_interference_entry_flags_t flags;
  // Memory space declared by the allocation root.
  loom_value_fact_memory_space_t memory_space;
  // Canonical local transport and classified uses for this reference, or NULL.
  const loom_storage_reference_t* reference;
  // Complete operation footprint for an allocation root.
  loom_storage_interference_footprint_t footprint;
} loom_storage_interference_entry_t;

static_assert(sizeof(loom_storage_interference_entry_t) <= 40,
              "storage entries must remain compact per local value");

typedef struct loom_storage_interference_edge_t {
  // Destination local value ordinal receiving the source provenance.
  loom_value_ordinal_t destination_ordinal;
  // Next outgoing provenance edge for the same source value.
  struct loom_storage_interference_edge_t* next;
} loom_storage_interference_edge_t;

typedef struct loom_storage_interference_membership_t {
  // Local ordinal of the buffer.alloca root reaching this value.
  loom_value_ordinal_t root_ordinal;
  // Local ordinal of the value carrying the root provenance.
  loom_value_ordinal_t value_ordinal;
  // Next allocation-root membership for the same value.
  struct loom_storage_interference_membership_t* next_for_value;
  // Next newly discovered membership awaiting propagation.
  struct loom_storage_interference_membership_t* next_pending;
} loom_storage_interference_membership_t;

typedef struct loom_storage_interference_cfg_region_t {
  // Region summarized by the retained graph results.
  const loom_region_t* region;
  // Populated CFG facts borrowed from the value-fact scope.
  const loom_value_fact_cfg_region_t* facts;
  // Postdominance built once from the retained graph.
  loom_cfg_postdominance_t postdominance;
  // Next lazily initialized region summary.
  struct loom_storage_interference_cfg_region_t* next;
} loom_storage_interference_cfg_region_t;

struct loom_storage_interference_t {
  // Module containing the analyzed function.
  const loom_module_t* module;
  // Populated value facts and retained CFG snapshots.
  const loom_value_fact_table_t* fact_table;
  // Active local numbering for the function body.
  const loom_local_value_domain_t* value_domain;
  // Arena owning all analysis results and query summaries.
  iree_arena_allocator_t* arena;
  // Function whose body was analyzed.
  loom_func_like_t function;
  // Root entries indexed by local value ordinal.
  loom_storage_interference_entry_t* entries;
  // Additional proved fact-root edges indexed by local value ordinal.
  loom_storage_interference_edge_t** edges;
  // Allocation-root memberships indexed by local value ordinal.
  loom_storage_interference_membership_t** memberships;
  // First newly discovered membership awaiting propagation.
  loom_storage_interference_membership_t* pending_head;
  // Last newly discovered membership awaiting propagation.
  loom_storage_interference_membership_t* pending_tail;
  // Qualifying workgroup lifetime barriers in source order.
  loom_storage_interference_barrier_t* workgroup_barriers;
  // Number of qualifying workgroup barriers.
  iree_host_size_t workgroup_barrier_count;
  // Allocated workgroup barrier record capacity.
  iree_host_size_t workgroup_barrier_capacity;
  // Lazily built postdominance summaries for queried CFG regions.
  loom_storage_interference_cfg_region_t* cfg_regions;
  // Retained workgroup-uniform branch exclusion analysis.
  loom_control_uniformity_info_t control_uniformity;
  // True when an operation may access storage without described operands.
  bool has_unknown_memory_access;
};

static bool loom_storage_interference_value_is_reference(
    const loom_storage_interference_t* analysis, loom_value_id_t value_id) {
  const loom_type_t type = loom_module_value_type(analysis->module, value_id);
  return loom_type_is_buffer(type) || loom_type_is_view(type);
}

static bool loom_storage_interference_resolve_reference_root(
    const loom_storage_interference_t* analysis, loom_value_id_t value_id,
    loom_value_id_t* out_root_value_id) {
  *out_root_value_id = LOOM_VALUE_ID_INVALID;
  const loom_value_facts_t facts =
      loom_value_fact_table_lookup(analysis->fact_table, value_id);
  loom_value_fact_buffer_reference_t buffer_reference;
  if (loom_value_facts_query_buffer_reference(&analysis->fact_table->context,
                                              facts, &buffer_reference)) {
    *out_root_value_id = loom_value_fact_buffer_reference_resolve_root_value(
        buffer_reference, value_id);
    return true;
  }
  loom_value_fact_view_reference_t view_reference;
  if (loom_value_facts_query_view_reference(&analysis->fact_table->context,
                                            facts, &view_reference)) {
    *out_root_value_id = loom_value_fact_view_reference_resolve_root_value(
        view_reference, value_id);
    return true;
  }
  return false;
}

static iree_status_t loom_storage_interference_append_edge(
    loom_storage_interference_t* analysis, loom_value_id_t source_value_id,
    loom_value_id_t destination_value_id) {
  if (source_value_id == destination_value_id) {
    return iree_ok_status();
  }
  const loom_value_ordinal_t source_ordinal =
      loom_local_value_domain_try_ordinal(analysis->value_domain,
                                          source_value_id);
  const loom_value_ordinal_t destination_ordinal =
      loom_local_value_domain_try_ordinal(analysis->value_domain,
                                          destination_value_id);
  if (source_ordinal == LOOM_VALUE_ORDINAL_INVALID ||
      destination_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
    return iree_ok_status();
  }
  loom_storage_interference_edge_t* edge = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(analysis->arena, sizeof(*edge), (void**)&edge));
  *edge = (loom_storage_interference_edge_t){
      .destination_ordinal = destination_ordinal,
      .next = analysis->edges[source_ordinal],
  };
  analysis->edges[source_ordinal] = edge;
  return iree_ok_status();
}

static iree_status_t loom_storage_interference_add_membership(
    loom_storage_interference_t* analysis, loom_value_ordinal_t value_ordinal,
    loom_value_ordinal_t root_ordinal) {
  for (loom_storage_interference_membership_t* membership =
           analysis->memberships[value_ordinal];
       membership; membership = membership->next_for_value) {
    if (membership->root_ordinal == root_ordinal) {
      return iree_ok_status();
    }
  }

  loom_storage_interference_membership_t* membership = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(analysis->arena, sizeof(*membership),
                                           (void**)&membership));
  *membership = (loom_storage_interference_membership_t){
      .root_ordinal = root_ordinal,
      .value_ordinal = value_ordinal,
      .next_for_value = analysis->memberships[value_ordinal],
  };
  analysis->memberships[value_ordinal] = membership;
  if (analysis->pending_tail) {
    analysis->pending_tail->next_pending = membership;
  } else {
    analysis->pending_head = membership;
  }
  analysis->pending_tail = membership;
  return iree_ok_status();
}

static iree_status_t loom_storage_interference_propagate_memberships(
    loom_storage_interference_t* analysis) {
  while (analysis->pending_head) {
    loom_storage_interference_membership_t* membership = analysis->pending_head;
    analysis->pending_head = membership->next_pending;
    if (!analysis->pending_head) {
      analysis->pending_tail = NULL;
    }
    for (loom_storage_interference_edge_t* edge =
             analysis->edges[membership->value_ordinal];
         edge; edge = edge->next) {
      IREE_RETURN_IF_ERROR(loom_storage_interference_add_membership(
          analysis, edge->destination_ordinal, membership->root_ordinal));
    }
    const loom_storage_reference_t* reference =
        analysis->entries[membership->value_ordinal].reference;
    for (const loom_storage_reference_edge_t* edge =
             reference ? reference->destinations : NULL;
         edge; edge = edge->next_destination) {
      const loom_value_ordinal_t destination = loom_local_value_domain_ordinal(
          analysis->value_domain, edge->destination->value_id);
      IREE_RETURN_IF_ERROR(loom_storage_interference_add_membership(
          analysis, destination, membership->root_ordinal));
    }
  }
  return iree_ok_status();
}

static bool loom_storage_interference_project_to_region(
    const loom_op_t* operation, const loom_region_t* target_region,
    const loom_op_t** out_anchor);

static iree_status_t loom_storage_interference_append_footprint_operation(
    loom_storage_interference_t* analysis, loom_value_ordinal_t root_ordinal,
    const loom_op_t* operation) {
  loom_storage_interference_entry_t* entry = &analysis->entries[root_ordinal];
  if (analysis->workgroup_barrier_count != 0 &&
      entry->memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP &&
      iree_any_bit_set(entry->flags,
                       LOOM_STORAGE_INTERFERENCE_ENTRY_REPEATED)) {
    const loom_value_t* root = loom_module_value(
        analysis->module, analysis->value_domain->value_ids[root_ordinal]);
    const loom_op_t* allocation_op = loom_value_def_op(root);
    if (!entry->footprint.lifetime.workgroup) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate(
          analysis->arena, sizeof(*entry->footprint.lifetime.workgroup),
          (void**)&entry->footprint.lifetime.workgroup));
      *entry->footprint.lifetime.workgroup =
          (loom_storage_interference_phase_t){
              .first_access_ordinal = UINT64_MAX,
              .first_live_point = UINT32_MAX,
          };
    }
    loom_storage_interference_phase_t* phase =
        entry->footprint.lifetime.workgroup;
    const loom_op_t* access_anchor = NULL;
    if (!loom_storage_interference_project_to_region(
            operation, allocation_op->parent_block->parent_region,
            &access_anchor)) {
      phase->first_access_ordinal = allocation_op->block_ordinal;
    } else if (access_anchor->parent_block == allocation_op->parent_block) {
      phase->first_access_ordinal =
          iree_min(phase->first_access_ordinal, access_anchor->block_ordinal);
    }
  }
  for (iree_host_size_t i = 0; i < entry->footprint.operation_count; ++i) {
    if (entry->footprint.operations[i] == operation) {
      return iree_ok_status();
    }
  }
  if (entry->footprint.operation_count >= entry->footprint.operation_capacity) {
    const uint32_t new_capacity = entry->footprint.operation_capacity == 0
                                      ? 8
                                      : entry->footprint.operation_capacity * 2;
    iree_host_size_t grown_capacity = 0;
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        analysis->arena, entry->footprint.operation_count, new_capacity,
        sizeof(*entry->footprint.operations), &grown_capacity,
        (void**)&entry->footprint.operations));
    entry->footprint.operation_capacity = (uint32_t)grown_capacity;
  }
  entry->footprint.operations[entry->footprint.operation_count++] = operation;
  return iree_ok_status();
}

static const loom_op_t* loom_storage_interference_async_completion(
    const loom_storage_interference_t* analysis, const loom_op_t* producer_op) {
  if (producer_op->result_count != 1 || !producer_op->parent_block) {
    return NULL;
  }
  const loom_value_t* token = loom_module_value(
      analysis->module, loom_op_const_results(producer_op)[0]);
  if (token->use_count != 1) {
    return NULL;
  }
  const loom_op_t* group_op = loom_use_user_op(loom_value_uses(token)[0]);
  if (!loom_kernel_async_group_isa(group_op) ||
      group_op->parent_block != producer_op->parent_block) {
    return NULL;
  }

  for (const loom_op_t* op = group_op->next_op; op; op = op->next_op) {
    if (!loom_kernel_async_wait_isa(op)) {
      continue;
    }
    const loom_value_t* waited_group =
        loom_module_value(analysis->module, loom_kernel_async_wait_group(op));
    if (loom_value_is_block_arg(waited_group)) {
      return NULL;
    }
    const loom_op_t* waited_group_op = loom_value_def_op(waited_group);
    if (!loom_kernel_async_group_isa(waited_group_op) ||
        waited_group_op->parent_block != producer_op->parent_block) {
      return NULL;
    }
    if (waited_group_op->block_ordinal >= group_op->block_ordinal) {
      return op;
    }
  }
  return NULL;
}

static void loom_storage_interference_mark_memberships_incomplete(
    loom_storage_interference_t* analysis,
    const loom_storage_interference_membership_t* memberships) {
  for (const loom_storage_interference_membership_t* membership = memberships;
       membership; membership = membership->next_for_value) {
    analysis->entries[membership->root_ordinal].flags &=
        ~LOOM_STORAGE_INTERFERENCE_ENTRY_COMPLETE;
  }
}

static iree_status_t loom_storage_interference_record_value_accesses(
    loom_storage_interference_t* analysis, loom_value_ordinal_t value_ordinal,
    loom_storage_interference_lifetime_scratch_t* lifetime) {
  loom_storage_interference_membership_t* memberships =
      analysis->memberships[value_ordinal];
  if (!memberships) {
    return iree_ok_status();
  }
  const loom_storage_reference_t* reference =
      analysis->entries[value_ordinal].reference;
  for (const loom_storage_access_use_t* use = reference ? reference->uses
                                                        : NULL;
       use; use = use->next) {
    const loom_op_t* user_op = use->operation;
    const loom_storage_access_effects_t effects =
        loom_storage_access_graph_use_effects(use);
    if (iree_any_bit_set(effects, LOOM_STORAGE_ACCESS_ESCAPE)) {
      loom_storage_interference_mark_memberships_incomplete(analysis,
                                                            memberships);
    }
    if (!iree_any_bit_set(
            effects, LOOM_STORAGE_ACCESS_READ | LOOM_STORAGE_ACCESS_WRITE)) {
      continue;
    }

    const loom_op_t* completion_op = NULL;
    if (iree_any_bit_set(effects, LOOM_STORAGE_ACCESS_ASYNC)) {
      completion_op =
          loom_storage_interference_async_completion(analysis, user_op);
      if (!completion_op) {
        loom_storage_interference_mark_memberships_incomplete(analysis,
                                                              memberships);
        continue;
      }
    }
    bool needs_async_lifetime = false;
    for (loom_storage_interference_membership_t* membership = memberships;
         membership; membership = membership->next_for_value) {
      loom_storage_interference_entry_t* entry =
          &analysis->entries[membership->root_ordinal];
      needs_async_lifetime |=
          entry->memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE ||
          iree_any_bit_set(entry->flags,
                           LOOM_STORAGE_INTERFERENCE_ENTRY_REPEATED);
      IREE_RETURN_IF_ERROR(loom_storage_interference_append_footprint_operation(
          analysis, membership->root_ordinal, user_op));
      if (completion_op) {
        IREE_RETURN_IF_ERROR(
            loom_storage_interference_append_footprint_operation(
                analysis, membership->root_ordinal, completion_op));
      }
    }
    if (completion_op && needs_async_lifetime) {
      if (lifetime->async_access_count == lifetime->async_access_capacity) {
        IREE_RETURN_IF_ERROR(iree_arena_grow_array(
            &lifetime->arena, lifetime->async_access_count,
            lifetime->async_access_capacity
                ? lifetime->async_access_capacity * 2
                : 4,
            sizeof(*lifetime->async_accesses), &lifetime->async_access_capacity,
            (void**)&lifetime->async_accesses));
      }
      lifetime->async_accesses[lifetime->async_access_count++] =
          (loom_storage_interference_async_access_t){
              .reference_ordinal = value_ordinal,
              .token_ordinal = loom_local_value_domain_ordinal(
                  analysis->value_domain, loom_op_const_results(user_op)[0]),
              .completion_group_ordinal = loom_local_value_domain_ordinal(
                  analysis->value_domain,
                  loom_kernel_async_wait_group(completion_op)),
          };
    }
  }
  return iree_ok_status();
}

static void loom_storage_interference_append_lifetime_events(
    loom_value_ordinal_t ordinal, uint32_t start_point, uint32_t end_point,
    loom_liveness_event_t* events, iree_host_size_t* event_count,
    uint32_t* maximum_point) {
  events[(*event_count)++] = (loom_liveness_event_t){
      .point = start_point,
      .value_ordinal = ordinal,
      .value_delta = 1,
  };
  events[(*event_count)++] = (loom_liveness_event_t){
      .point = end_point,
      .value_ordinal = ordinal,
      .value_delta = -1,
  };
  *maximum_point = iree_max(*maximum_point, end_point);
}

// Alias intervals include live-through gaps in control flow; asynchronous
// extents additionally keep bytes live until their completing wait. A final
// phase cut must follow this entire envelope, not just a locally dead point.
static void loom_storage_interference_include_lifetime(
    const loom_storage_interference_t* analysis,
    loom_value_ordinal_t value_ordinal, uint32_t start_point,
    uint32_t end_point) {
  for (const loom_storage_interference_membership_t* membership =
           analysis->memberships[value_ordinal];
       membership; membership = membership->next_for_value) {
    const loom_storage_interference_entry_t* entry =
        &analysis->entries[membership->root_ordinal];
    loom_storage_interference_phase_t* phase =
        entry->memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP
            ? entry->footprint.lifetime.workgroup
            : NULL;
    if (phase) {
      phase->first_live_point = iree_min(phase->first_live_point, start_point);
      phase->last_live_point = iree_max(phase->last_live_point, end_point);
    }
  }
}

static iree_status_t loom_storage_interference_append_async_events(
    const loom_storage_interference_t* analysis,
    loom_storage_interference_lifetime_scratch_t* lifetime,
    const loom_liveness_analysis_t* liveness, loom_liveness_event_t* events,
    iree_host_size_t* event_count, uint32_t* maximum_point) {
  if (!lifetime->async_access_count) {
    return iree_ok_status();
  }
  // Retain the first same-block completion boundary for each named group.
  // A recognized transfer completion always names a group defined in that
  // block. Later waits for the same group cannot extend its access lifetime.
  uint32_t* completion_points = NULL;
  const iree_host_size_t value_count = analysis->value_domain->value_count;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(&lifetime->arena, value_count,
                                                 sizeof(*completion_points),
                                                 (void**)&completion_points));
  memset(completion_points, 0xFF, value_count * sizeof(*completion_points));
  for (uint32_t i = 0; i < liveness->operation_count; ++i) {
    const loom_liveness_operation_point_t* point =
        loom_liveness_operation_at(liveness, i);
    if (!loom_kernel_async_wait_isa(point->op)) {
      continue;
    }
    const loom_value_id_t group_id = loom_kernel_async_wait_group(point->op);
    const loom_value_t* group = loom_module_value(analysis->module, group_id);
    if (loom_value_is_block_arg(group) ||
        loom_value_def_op(group)->parent_block != point->op->parent_block) {
      continue;
    }
    const loom_value_ordinal_t group_ordinal =
        loom_local_value_domain_ordinal(analysis->value_domain, group_id);
    if (completion_points[group_ordinal] == UINT32_MAX) {
      completion_points[group_ordinal] = point->end_point;
    }
  }
  for (iree_host_size_t i = 0; i < lifetime->async_access_count; ++i) {
    const loom_storage_interference_async_access_t* access =
        &lifetime->async_accesses[i];
    // A transfer's token is defined immediately after its launch boundary.
    const uint32_t start_point = loom_liveness_interval_for_value_ordinal(
                                     liveness, access->token_ordinal)
                                     ->definition_point -
                                 1;
    const uint32_t end_point =
        completion_points[access->completion_group_ordinal];
    IREE_ASSERT_NE(end_point, UINT32_MAX);
    loom_storage_interference_append_lifetime_events(
        access->reference_ordinal, start_point, end_point, events, event_count,
        maximum_point);
    loom_storage_interference_include_lifetime(
        analysis, access->reference_ordinal, start_point, end_point);
  }
  return iree_ok_status();
}

static void loom_storage_interference_include_ordinal(
    loom_storage_interference_bounds_t* bounds, uint64_t ordinal) {
  bounds->first = iree_min(bounds->first, ordinal);
  bounds->last = iree_max(bounds->last, ordinal);
}

// Applies one allocation-free block segment. A barrier retires incoming
// accesses; only accesses after its final barrier remain live at the exit.
static bool loom_storage_interference_transfer_accesses(
    loom_storage_interference_bounds_t accesses,
    loom_storage_interference_bounds_t barriers, uint8_t* state) {
  if (iree_any_bit_set(*state, LOOM_STORAGE_INTERFERENCE_PREVIOUS_ACCESS) &&
      accesses.first < barriers.first) {
    return false;
  }
  const bool has_barrier = barriers.first != UINT64_MAX;
  if (has_barrier) {
    *state = 0;
  }
  if (accesses.first != UINT64_MAX &&
      (!has_barrier || accesses.last > barriers.last)) {
    *state |= LOOM_STORAGE_INTERFERENCE_CURRENT_ACCESS;
  }
  return true;
}

static iree_status_t loom_storage_interference_prove_cfg_reuse_cuts(
    loom_storage_interference_t* analysis, const loom_cfg_graph_t* graph,
    const loom_value_ordinal_t* roots, iree_host_size_t root_count,
    iree_arena_allocator_t* arena) {
  if (analysis->workgroup_barrier_count == 0) {
    return iree_ok_status();
  }
  loom_storage_interference_cfg_block_t* blocks = NULL;
  uint8_t* states = NULL;
  uint16_t* worklist = NULL;
  for (iree_host_size_t i = 0; i < root_count; ++i) {
    loom_storage_interference_entry_t* entry = &analysis->entries[roots[i]];
    if (!iree_any_bit_set(entry->flags,
                          LOOM_STORAGE_INTERFERENCE_ENTRY_SINGLE_INSTANCE) ||
        (root_count < 2 &&
         iree_any_bit_set(entry->flags,
                          LOOM_STORAGE_INTERFERENCE_ENTRY_WORKGROUP_CUT))) {
      continue;
    }
    const loom_value_t* root = loom_module_value(
        analysis->module, analysis->value_domain->value_ids[roots[i]]);
    const loom_op_t* allocation = loom_value_def_op(root);
    if (allocation->parent_block->parent_region != graph->region ||
        !graph->blocks[allocation->parent_block->region_index]
             .component_is_cyclic) {
      continue;
    }
    if (!blocks) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          arena, graph->block_count, sizeof(*blocks), (void**)&blocks));
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          arena, graph->block_count, sizeof(*states), (void**)&states));
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          arena, graph->block_count, sizeof(*worklist), (void**)&worklist));
      for (iree_host_size_t j = 0; j < graph->block_count; ++j) {
        blocks[j].first_barrier = UINT32_MAX;
        blocks[j].last_barrier = UINT32_MAX;
      }
      for (iree_host_size_t j = 0; j < analysis->workgroup_barrier_count; ++j) {
        const loom_storage_interference_barrier_t* barrier =
            &analysis->workgroup_barriers[j];
        if (!barrier->uniform ||
            barrier->op->parent_block->parent_region != graph->region) {
          continue;
        }
        loom_storage_interference_cfg_block_t* block =
            &blocks[barrier->op->parent_block->region_index];
        if (block->first_barrier == UINT32_MAX) {
          block->first_barrier = (uint32_t)j;
        }
        block->last_barrier = (uint32_t)j;
      }
    }
    const uint16_t allocation_block = allocation->parent_block->region_index;
    const loom_storage_interference_bounds_t empty = {UINT64_MAX, 0};
    loom_storage_interference_bounds_t accesses_after_allocation = empty;
    loom_storage_interference_bounds_t barriers_before_allocation = empty;
    loom_storage_interference_bounds_t barriers_after_allocation = empty;
    for (iree_host_size_t j = 0; j < graph->block_count; ++j) {
      blocks[j].accesses = empty;
    }
    memset(states, 0, graph->block_count * sizeof(*states));
    iree_host_size_t worklist_count = 0;
    bool cut_all_reentries = true;
    // The canonical footprint already includes aliases and asynchronous
    // completion. Seed its blocks without walking IR or sorting operations.
    for (uint32_t j = 0; j < entry->footprint.operation_count; ++j) {
      const loom_op_t* access = NULL;
      if (!loom_storage_interference_project_to_region(
              entry->footprint.operations[j], graph->region, &access)) {
        cut_all_reentries = false;
        break;
      }
      const uint16_t block = access->parent_block->region_index;
      loom_storage_interference_bounds_t* bounds =
          block == allocation_block &&
                  access->block_ordinal > allocation->block_ordinal
              ? &accesses_after_allocation
              : &blocks[block].accesses;
      loom_storage_interference_include_ordinal(bounds, access->block_ordinal);
      if (!iree_any_bit_set(states[block], LOOM_STORAGE_INTERFERENCE_QUEUED)) {
        states[block] |= LOOM_STORAGE_INTERFERENCE_QUEUED;
        worklist[worklist_count++] = block;
      }
    }
    // Only the allocation block needs two transfer segments. Other blocks
    // share their barrier bounds across every root. Nested-region barriers
    // cannot retire accesses in the enclosing CFG block.
    const loom_storage_interference_cfg_block_t* allocation_summary =
        &blocks[allocation_block];
    if (allocation_summary->first_barrier != UINT32_MAX) {
      for (uint32_t j = allocation_summary->first_barrier;
           j <= allocation_summary->last_barrier; ++j) {
        const loom_storage_interference_barrier_t* barrier =
            &analysis->workgroup_barriers[j];
        if (barrier->uniform &&
            barrier->op->parent_block == allocation->parent_block) {
          loom_storage_interference_include_ordinal(
              barrier->op->block_ordinal < allocation->block_ordinal
                  ? &barriers_before_allocation
                  : &barriers_after_allocation,
              barrier->op->block_ordinal);
        }
      }
    }
    // Each of the two access states reaches each block at most once. A
    // current access becomes a prior-instance access at allocation; finding
    // another access before a rendezvous then disproves fixed-slot reuse.
    while (worklist_count && cut_all_reentries) {
      const uint16_t block = worklist[--worklist_count];
      states[block] &= ~LOOM_STORAGE_INTERFERENCE_QUEUED;
      uint8_t state = states[block];
      const loom_storage_interference_cfg_block_t* summary = &blocks[block];
      if (block == allocation_block) {
        cut_all_reentries = loom_storage_interference_transfer_accesses(
            summary->accesses, barriers_before_allocation, &state);
        state = state ? LOOM_STORAGE_INTERFERENCE_PREVIOUS_ACCESS : 0;
        cut_all_reentries &= loom_storage_interference_transfer_accesses(
            accesses_after_allocation, barriers_after_allocation, &state);
      } else {
        const loom_storage_interference_bounds_t barriers =
            summary->first_barrier == UINT32_MAX
                ? empty
                : (loom_storage_interference_bounds_t){
                      analysis->workgroup_barriers[summary->first_barrier]
                          .op->block_ordinal,
                      analysis->workgroup_barriers[summary->last_barrier]
                          .op->block_ordinal,
                  };
        cut_all_reentries = loom_storage_interference_transfer_accesses(
            summary->accesses, barriers, &state);
      }
      const loom_cfg_block_index_span_t successors =
          loom_cfg_graph_successors(graph, block);
      for (iree_host_size_t j = 0; cut_all_reentries && j < successors.count;
           ++j) {
        const uint16_t successor = successors.values[j];
        if ((states[successor] & state) == state) {
          continue;
        }
        if (!iree_any_bit_set(states[successor],
                              LOOM_STORAGE_INTERFERENCE_QUEUED)) {
          worklist[worklist_count++] = successor;
        }
        states[successor] |= state | LOOM_STORAGE_INTERFERENCE_QUEUED;
      }
    }
    if (cut_all_reentries) {
      entry->flags |= LOOM_STORAGE_INTERFERENCE_ENTRY_WORKGROUP_CUT;
      if (root_count < 2) {
        continue;
      }
      // Preserve the solver's all-path retirement result for cross-root reuse.
      // A wholly quiescent allocation block cannot still have an older peer
      // accessing this root. Blocks containing any access remain conservative;
      // structured cuts handle phase boundaries within one block.
      uint64_t* busy_blocks = NULL;
      const iree_host_size_t word_count = (graph->block_count + 63) / 64;
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          analysis->arena, word_count, sizeof(*busy_blocks),
          (void**)&busy_blocks));
      memset(busy_blocks, 0, word_count * sizeof(*busy_blocks));
      for (iree_host_size_t j = 0; j < graph->block_count; ++j) {
        if (states[j] != 0 || blocks[j].accesses.first != UINT64_MAX ||
            (j == allocation_block &&
             accesses_after_allocation.first != UINT64_MAX)) {
          busy_blocks[j / 64] |= UINT64_C(1) << (j % 64);
        }
      }
      entry->footprint.lifetime.workgroup->cfg_busy_blocks = busy_blocks;
      entry->footprint.lifetime.workgroup->cfg_allocation_block =
          allocation_block;
    }
  }
  return iree_ok_status();
}

typedef struct loom_storage_interference_structured_barrier_t {
  // First point in the barrier's block, including its nested operations.
  uint32_t start_point;
  // End of that block; during construction, links earlier barriers in it.
  uint32_t end_point;
} loom_storage_interference_structured_barrier_t;

typedef struct loom_storage_interference_structured_frame_t {
  // Block represented by this active lexical frame.
  const loom_block_t* block;
  // First operation point in this block.
  uint32_t start_point;
  // Inherited single-execution boundary, or this block's own first point.
  uint32_t reentry_point;
  // Most recent barrier in this block, or UINT32_MAX when absent.
  uint32_t last_barrier;
} loom_storage_interference_structured_frame_t;

// Retains lexical cut bounds from the existing liveness order. Conditional
// alternatives execute at most once per containing block; other region owners
// and CFG regions introduce a boundary that an enclosing cut cannot cross.
// The source-preorder parent indices make this linear in operations, with only
// depth-proportional traversal scratch and records for roots and barriers.
static iree_status_t loom_storage_interference_build_structured_cuts(
    const loom_storage_interference_t* analysis,
    const loom_liveness_analysis_t* liveness, const loom_value_ordinal_t* roots,
    iree_host_size_t root_count, iree_arena_allocator_t* arena,
    loom_storage_interference_structured_barrier_t** out_barriers) {
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(arena, analysis->workgroup_barrier_count,
                                sizeof(**out_barriers), (void**)out_barriers));
  loom_storage_interference_structured_frame_t inline_frames[8];
  loom_storage_interference_structured_frame_t* frames = inline_frames;
  iree_host_size_t frame_count = 0;
  iree_host_size_t frame_capacity = IREE_ARRAYSIZE(inline_frames);
  iree_host_size_t root_index = 0;
  iree_host_size_t barrier_index = 0;
  for (uint32_t i = 0; i < liveness->operation_count; ++i) {
    const loom_liveness_operation_point_t* point =
        loom_liveness_operation_at(liveness, i);
    const loom_block_t* block = point->op->parent_block;
    if (point->op == block->first_op) {
      const loom_op_t* parent =
          point->parent_operation_index != UINT32_MAX
              ? loom_liveness_operation_at(liveness,
                                           point->parent_operation_index)
                    ->op
              : NULL;
      const loom_block_t* parent_block = parent ? parent->parent_block : NULL;
      while (frame_count && frames[frame_count - 1].block != parent_block) {
        --frame_count;
      }
      uint32_t reentry_point = point->start_point;
      if (frame_count && block->parent_region->block_count == 1 &&
          !iree_any_bit_set(block->parent_region->flags,
                            LOOM_REGION_INSTANCE_FLAG_CFG) &&
          loom_region_branch_isa(
              loom_region_branch_cast(analysis->module, (loom_op_t*)parent))) {
        reentry_point = frames[frame_count - 1].reentry_point;
      }
      IREE_RETURN_IF_ERROR(iree_arena_grow_array(
          arena, frame_count, frame_count + 1, sizeof(*frames), &frame_capacity,
          (void**)&frames));
      frames[frame_count++] = (loom_storage_interference_structured_frame_t){
          .block = block,
          .start_point = point->start_point,
          .reentry_point = reentry_point,
          .last_barrier = UINT32_MAX,
      };
    } else {
      while (frames[frame_count - 1].block != block) {
        --frame_count;
      }
    }
    loom_storage_interference_structured_frame_t* frame =
        &frames[frame_count - 1];
    while (root_index < root_count &&
           loom_value_def_op(loom_module_value(
               analysis->module,
               analysis->value_domain->value_ids[roots[root_index]])) ==
               point->op) {
      loom_storage_interference_phase_t* phase =
          analysis->entries[roots[root_index++]].footprint.lifetime.workgroup;
      phase->allocation_point = point->start_point;
      phase->reentry_point = frame->reentry_point;
    }
    if (barrier_index < analysis->workgroup_barrier_count &&
        point->op == analysis->workgroup_barriers[barrier_index].op) {
      (*out_barriers)[barrier_index] =
          (loom_storage_interference_structured_barrier_t){
              .start_point = frame->start_point,
              .end_point = frame->last_barrier,
          };
      frame->last_barrier = (uint32_t)barrier_index++;
    }
    if (point->op == block->last_op) {
      uint32_t pending = frame->last_barrier;
      while (pending != UINT32_MAX) {
        loom_storage_interference_structured_barrier_t* barrier =
            &(*out_barriers)[pending];
        pending = barrier->end_point;
        barrier->end_point = point->end_point;
      }
    }
  }
  IREE_ASSERT_EQ(root_index, root_count);
  IREE_ASSERT_EQ(barrier_index, analysis->workgroup_barrier_count);
  return iree_ok_status();
}

// Inserts one interval into the ordered union. Alias events arrive in order;
// the allocation's initialization is inserted afterward at its defining point.
static iree_status_t loom_storage_interference_include_private_segment(
    loom_storage_interference_t* analysis,
    loom_storage_interference_private_lifetime_t* lifetime, uint32_t start,
    uint32_t end) {
  iree_host_size_t first = 0;
  iree_host_size_t remaining = lifetime->count;
  while (remaining) {
    const iree_host_size_t half = remaining / 2;
    const iree_host_size_t middle = first + half;
    if (lifetime->segments[middle].end_point < start) {
      first = middle + 1;
      remaining -= half + 1;
    } else {
      remaining = half;
    }
  }
  iree_host_size_t last = first;
  while (last < lifetime->count &&
         lifetime->segments[last].start_point <= end) {
    start = iree_min(start, lifetime->segments[last].start_point);
    end = iree_max(end, lifetime->segments[last].end_point);
    ++last;
  }
  if (first == last) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        analysis->arena, lifetime->count, lifetime->count + 1,
        sizeof(*lifetime->segments), &lifetime->capacity,
        (void**)&lifetime->segments));
  }
  memmove(lifetime->segments + first + 1, lifetime->segments + last,
          (lifetime->count - last) * sizeof(*lifetime->segments));
  lifetime->segments[first] = (loom_liveness_segment_t){start, end};
  lifetime->count = lifetime->count - (last - first) + 1;
  return iree_ok_status();
}

static iree_status_t loom_storage_interference_apply_lifetime_event(
    loom_storage_interference_t* analysis, const loom_liveness_event_t* event,
    iree_host_size_t* live_counts) {
  iree_status_t status = iree_ok_status();
  for (const loom_storage_interference_membership_t* membership =
           analysis->memberships[event->value_ordinal];
       membership && iree_status_is_ok(status);
       membership = membership->next_for_value) {
    const loom_value_ordinal_t root = membership->root_ordinal;
    const loom_storage_interference_entry_t* entry = &analysis->entries[root];
    loom_storage_interference_private_lifetime_t* lifetime =
        entry->memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE
            ? entry->footprint.lifetime.private_ranges
            : NULL;
    if (lifetime && live_counts[root] == 0) {
      lifetime->open_point = event->point;
    }
    live_counts[root] += event->value_delta;
    if (lifetime && live_counts[root] == 0 &&
        lifetime->open_point != event->point) {
      status = loom_storage_interference_include_private_segment(
          analysis, lifetime, lifetime->open_point, event->point);
    }
  }
  return status;
}

static iree_status_t loom_storage_interference_analyze_lifetimes(
    loom_storage_interference_t* analysis,
    loom_storage_interference_lifetime_scratch_t* lifetime) {
  const iree_host_size_t value_count = analysis->value_domain->value_count;
  bool needs_liveness = false;
  iree_host_size_t workgroup_root_count = 0;
  for (loom_value_ordinal_t i = 0; i < value_count; ++i) {
    loom_storage_interference_entry_t* entry = &analysis->entries[i];
    if (entry->memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE &&
        iree_all_bits_set(entry->flags,
                          LOOM_STORAGE_INTERFERENCE_ENTRY_ROOT |
                              LOOM_STORAGE_INTERFERENCE_ENTRY_COMPLETE)) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate(
          analysis->arena, sizeof(*entry->footprint.lifetime.private_ranges),
          (void**)&entry->footprint.lifetime.private_ranges));
      *entry->footprint.lifetime.private_ranges =
          (loom_storage_interference_private_lifetime_t){0};
      needs_liveness = true;
    }
    if (iree_all_bits_set(entry->flags,
                          LOOM_STORAGE_INTERFERENCE_ENTRY_REPEATED |
                              LOOM_STORAGE_INTERFERENCE_ENTRY_COMPLETE)) {
      entry->flags |= LOOM_STORAGE_INTERFERENCE_ENTRY_SINGLE_INSTANCE;
      needs_liveness = true;
      if (entry->memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP &&
          entry->footprint.operation_count != 0) {
        ++workgroup_root_count;
      }
    }
  }
  if (!needs_liveness) {
    return iree_ok_status();
  }
  if (workgroup_root_count != 0) {
    loom_target_workgroup_size_t size = {0};
    if (loom_kernel_def_static_workgroup_size_from_facts(
            analysis->module, analysis->function.op, analysis->fact_table,
            &size) &&
        size.x == 1 && size.y == 1 && size.z == 1) {
      // One invocation has no peers whose accesses can outlive its own.
      workgroup_root_count = 0;
    }
  }
  loom_value_ordinal_t* workgroup_roots = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      &lifetime->arena, workgroup_root_count, sizeof(*workgroup_roots),
      (void**)&workgroup_roots));
  iree_host_size_t root_index = 0;
  for (loom_value_ordinal_t i = 0; workgroup_root_count != 0 && i < value_count;
       ++i) {
    const loom_storage_interference_entry_t* entry = &analysis->entries[i];
    if (iree_all_bits_set(entry->flags,
                          LOOM_STORAGE_INTERFERENCE_ENTRY_REPEATED |
                              LOOM_STORAGE_INTERFERENCE_ENTRY_COMPLETE) &&
        entry->memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP &&
        entry->footprint.operation_count != 0) {
      workgroup_roots[root_index++] = i;
    }
  }
  const loom_value_fact_cfg_region_t* cfg =
      workgroup_root_count != 0
          ? loom_value_fact_table_lookup_cfg_region(
                analysis->fact_table, analysis->value_domain->region)
          : NULL;

  loom_liveness_analysis_t liveness;
  IREE_RETURN_IF_ERROR(loom_liveness_analyze_local_value_domain(
      analysis->value_domain, loom_liveness_order_empty(), &lifetime->arena,
      &liveness));
  loom_storage_interference_structured_barrier_t* structured_barriers = NULL;
  if (workgroup_root_count && analysis->workgroup_barrier_count) {
    IREE_RETURN_IF_ERROR(loom_storage_interference_build_structured_cuts(
        analysis, &liveness, workgroup_roots, workgroup_root_count,
        &lifetime->arena, &structured_barriers));
  }
  iree_host_size_t segment_count = lifetime->async_access_count;
  for (loom_value_ordinal_t i = 0; i < value_count; ++i) {
    if (analysis->memberships[i]) {
      const loom_liveness_segment_range_t range =
          loom_liveness_segment_range_for_value_ordinal(&liveness, i);
      if (!iree_host_size_checked_add(segment_count, range.count,
                                      &segment_count)) {
        return iree_make_status(
            IREE_STATUS_RESOURCE_EXHAUSTED,
            "storage lifetime event count exceeds host size");
      }
    }
  }
  if (segment_count > IREE_HOST_SIZE_MAX / 2) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "storage lifetime event count exceeds host size");
  }
  loom_liveness_event_t* events = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      &lifetime->arena, segment_count * 2, sizeof(*events), (void**)&events));
  iree_host_size_t event_count = 0;
  uint32_t maximum_point = 0;
  for (loom_value_ordinal_t i = 0; i < value_count; ++i) {
    if (!analysis->memberships[i]) {
      continue;
    }
    const loom_liveness_segment_range_t range =
        loom_liveness_segment_range_for_value_ordinal(&liveness, i);
    if (range.count) {
      loom_storage_interference_include_lifetime(
          analysis, i, liveness.segments[range.start].start_point,
          liveness.segments[range.start + range.count - 1].end_point);
    }
    for (uint32_t j = 0; j < range.count; ++j) {
      const loom_liveness_segment_t* segment =
          &liveness.segments[range.start + j];
      loom_storage_interference_append_lifetime_events(
          i, segment->start_point, segment->end_point, events, &event_count,
          &maximum_point);
    }
  }
  IREE_RETURN_IF_ERROR(loom_storage_interference_append_async_events(
      analysis, lifetime, &liveness, events, &event_count, &maximum_point));
  IREE_RETURN_IF_ERROR(loom_liveness_events_sort(
      events, event_count, maximum_point, &lifetime->arena));
  iree_host_size_t* live_counts = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(&lifetime->arena, value_count,
                                                 sizeof(*live_counts),
                                                 (void**)&live_counts));
  memset(live_counts, 0, value_count * sizeof(*live_counts));

  iree_host_size_t event_index = 0;
  iree_host_size_t barrier_index = 0;
  for (uint32_t i = 0; i < liveness.operation_count; ++i) {
    const loom_liveness_operation_point_t* point =
        loom_liveness_operation_at(&liveness, i);
    while (event_index < event_count &&
           events[event_index].point <= point->start_point) {
      const loom_liveness_event_t* event = &events[event_index++];
      IREE_RETURN_IF_ERROR(loom_storage_interference_apply_lifetime_event(
          analysis, event, live_counts));
    }
    if (iree_any_bit_set(point->op->traits, LOOM_TRAIT_UNIQUE_IDENTITY)) {
      for (uint16_t j = 0; j < point->op->result_count; ++j) {
        const loom_value_ordinal_t root = loom_local_value_domain_ordinal(
            analysis->value_domain, loom_op_const_results(point->op)[j]);
        if (iree_any_bit_set(analysis->entries[root].flags,
                             LOOM_STORAGE_INTERFERENCE_ENTRY_REPEATED) &&
            live_counts[root] != 0) {
          analysis->entries[root].flags &=
              ~LOOM_STORAGE_INTERFERENCE_ENTRY_SINGLE_INSTANCE;
        }
      }
    }
    // The retained barrier table is a subsequence of this source-preorder walk.
    // Match it directly instead of reclassifying control or searching for each
    // barrier in an operation index.
    if (barrier_index < analysis->workgroup_barrier_count &&
        point->op == analysis->workgroup_barriers[barrier_index].op) {
      const loom_storage_interference_barrier_t* barrier =
          &analysis->workgroup_barriers[barrier_index++];
      if (!barrier->uniform) {
        continue;
      }
      const loom_block_t* barrier_block = point->op->parent_block;
      for (iree_host_size_t j = 0; j < workgroup_root_count; ++j) {
        const loom_value_ordinal_t root = workgroup_roots[j];
        const loom_value_t* value = loom_module_value(
            analysis->module, analysis->value_domain->value_ids[root]);
        const loom_op_t* allocation_op = loom_value_def_op(value);
        const loom_block_t* allocation_block = allocation_op->parent_block;
        bool is_leading_cut = false;
        if (live_counts[root] != 0 && allocation_block == barrier_block &&
            allocation_op->block_ordinal < point->op->block_ordinal) {
          is_leading_cut =
              point->op->block_ordinal <
              analysis->entries[root]
                  .footprint.lifetime.workgroup->first_access_ordinal;
        }
        bool is_enclosing_cut = false;
        if (structured_barriers) {
          loom_storage_interference_phase_t* phase =
              analysis->entries[root].footprint.lifetime.workgroup;
          const loom_storage_interference_structured_barrier_t barrier_scope =
              structured_barriers[barrier_index - 1];
          const bool encloses_instance =
              phase->reentry_point <= barrier_scope.start_point &&
              barrier_scope.start_point <= phase->allocation_point &&
              phase->allocation_point < barrier_scope.end_point;
          is_enclosing_cut = encloses_instance &&
                             allocation_block != barrier_block &&
                             live_counts[root] == 0;
          if (encloses_instance &&
              phase->last_live_point <= point->start_point &&
              (!phase->retirement_end ||
               barrier_scope.start_point < phase->retirement_start)) {
            phase->retirement_start = barrier_scope.start_point;
            phase->retirement_end = barrier_scope.end_point;
          }
        }
        if (is_enclosing_cut || (allocation_block == barrier_block &&
                                 (live_counts[root] == 0 || is_leading_cut))) {
          analysis->entries[root].flags |=
              LOOM_STORAGE_INTERFERENCE_ENTRY_WORKGROUP_CUT;
        }
      }
    }
  }
  while (event_index < event_count) {
    IREE_RETURN_IF_ERROR(loom_storage_interference_apply_lifetime_event(
        analysis, &events[event_index++], live_counts));
  }
  for (loom_value_ordinal_t i = 0; i < value_count; ++i) {
    const loom_storage_interference_entry_t* entry = &analysis->entries[i];
    if (entry->memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE ||
        !entry->footprint.lifetime.private_ranges) {
      continue;
    }
    const uint32_t definition =
        loom_liveness_interval_for_value_ordinal(&liveness, i)
            ->definition_point;
    IREE_RETURN_IF_ERROR(loom_storage_interference_include_private_segment(
        analysis, entry->footprint.lifetime.private_ranges, definition - 1,
        definition));
  }
  IREE_ASSERT_EQ(barrier_index, analysis->workgroup_barrier_count);
  if (cfg && cfg->graph.has_cycles) {
    IREE_RETURN_IF_ERROR(loom_storage_interference_prove_cfg_reuse_cuts(
        analysis, &cfg->graph, workgroup_roots, workgroup_root_count,
        &lifetime->arena));
  }

  for (iree_host_size_t i = 0; i < workgroup_root_count; ++i) {
    loom_storage_interference_entry_t* entry =
        &analysis->entries[workgroup_roots[i]];
    if (!iree_any_bit_set(entry->flags,
                          LOOM_STORAGE_INTERFERENCE_ENTRY_WORKGROUP_CUT)) {
      entry->flags &= ~LOOM_STORAGE_INTERFERENCE_ENTRY_SINGLE_INSTANCE;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_storage_interference_append_workgroup_barrier(
    loom_storage_interference_t* analysis, const loom_op_t* barrier_op,
    bool uniform) {
  if (analysis->workgroup_barrier_count >=
      analysis->workgroup_barrier_capacity) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        analysis->arena, analysis->workgroup_barrier_count,
        analysis->workgroup_barrier_capacity == 0
            ? 4
            : analysis->workgroup_barrier_capacity * 2,
        sizeof(*analysis->workgroup_barriers),
        &analysis->workgroup_barrier_capacity,
        (void**)&analysis->workgroup_barriers));
  }
  analysis->workgroup_barriers[analysis->workgroup_barrier_count++] =
      (loom_storage_interference_barrier_t){
          .op = barrier_op,
          .uniform = uniform,
      };
  return iree_ok_status();
}

static iree_status_t loom_storage_interference_initialize_values(
    loom_storage_interference_t* analysis) {
  for (loom_value_ordinal_t value_ordinal = 0;
       value_ordinal < analysis->value_domain->value_count; ++value_ordinal) {
    const loom_value_id_t value_id =
        analysis->value_domain->value_ids[value_ordinal];
    const loom_value_t* value = loom_module_value(analysis->module, value_id);
    if (!loom_value_is_block_arg(value)) {
      const loom_op_t* defining_op = loom_value_def_op(value);
      if (defining_op &&
          loom_storage_interference_value_is_reference(analysis, value_id) &&
          loom_op_vtable_result_is_frame_owned(
              loom_op_vtable(analysis->module, defining_op),
              loom_value_def_index(value))) {
        if (analysis->entries == NULL) {
          const iree_host_size_t value_count =
              analysis->value_domain->value_count;
          IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
              analysis->arena, value_count, sizeof(*analysis->entries),
              (void**)&analysis->entries));
          memset(analysis->entries, 0,
                 value_count * sizeof(*analysis->entries));
          IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
              analysis->arena, value_count, sizeof(*analysis->edges),
              (void**)&analysis->edges));
          memset(analysis->edges, 0, value_count * sizeof(*analysis->edges));
          IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
              analysis->arena, value_count, sizeof(*analysis->memberships),
              (void**)&analysis->memberships));
          memset(analysis->memberships, 0,
                 value_count * sizeof(*analysis->memberships));
        }
        const loom_value_facts_t facts =
            loom_value_fact_table_lookup(analysis->fact_table, value_id);
        loom_value_fact_buffer_reference_t buffer_reference = {0};
        loom_value_fact_view_reference_t view_reference = {0};
        const loom_value_fact_memory_space_t memory_space =
            loom_value_facts_query_buffer_reference(
                &analysis->fact_table->context, facts, &buffer_reference)
                ? buffer_reference.memory_space
            : loom_value_facts_query_view_reference(
                  &analysis->fact_table->context, facts, &view_reference)
                ? view_reference.memory_space
                : LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN;
        analysis->entries[value_ordinal] = (loom_storage_interference_entry_t){
            .flags = LOOM_STORAGE_INTERFERENCE_ENTRY_ROOT |
                     LOOM_STORAGE_INTERFERENCE_ENTRY_COMPLETE,
            .memory_space = memory_space,
        };
        analysis->entries[value_ordinal].flags |=
            loom_value_fact_table_block_may_repeat(analysis->fact_table,
                                                   defining_op->parent_block)
                ? LOOM_STORAGE_INTERFERENCE_ENTRY_REPEATED
                : LOOM_STORAGE_INTERFERENCE_ENTRY_SINGLE_INSTANCE;
      }
    }
  }
  if (analysis->entries == NULL) {
    return iree_ok_status();
  }

  for (loom_value_ordinal_t value_ordinal = 0;
       value_ordinal < analysis->value_domain->value_count; ++value_ordinal) {
    if (iree_any_bit_set(analysis->entries[value_ordinal].flags,
                         LOOM_STORAGE_INTERFERENCE_ENTRY_ROOT)) {
      IREE_RETURN_IF_ERROR(loom_storage_interference_add_membership(
          analysis, value_ordinal, value_ordinal));
    }
    const loom_value_id_t value_id =
        analysis->value_domain->value_ids[value_ordinal];
    if (!loom_storage_interference_value_is_reference(analysis, value_id)) {
      continue;
    }
    loom_value_id_t root_value_id = LOOM_VALUE_ID_INVALID;
    if (loom_storage_interference_resolve_reference_root(analysis, value_id,
                                                         &root_value_id)) {
      IREE_RETURN_IF_ERROR(loom_storage_interference_append_edge(
          analysis, root_value_id, value_id));
    }
  }

  return iree_ok_status();
}

iree_status_t loom_storage_interference_analyze_function(
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    loom_local_value_domain_t* value_domain, loom_func_like_t function,
    loom_storage_access_scope_t* access_scope,
    const loom_control_participation_t* participation,
    iree_arena_allocator_t* arena, loom_storage_interference_t** out_analysis) {
  IREE_ASSERT_ARGUMENT(module);
  IREE_ASSERT_ARGUMENT(fact_table);
  IREE_ASSERT_ARGUMENT(value_domain);
  IREE_ASSERT(loom_local_value_domain_is_acquired(value_domain));
  IREE_ASSERT_ARGUMENT(function.op);
  IREE_ASSERT_ARGUMENT(loom_func_like_body(function));
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_analysis);
  *out_analysis = NULL;

  loom_storage_interference_t* analysis = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, sizeof(*analysis), (void**)&analysis));
  *analysis = (loom_storage_interference_t){
      .module = module,
      .fact_table = fact_table,
      .value_domain = value_domain,
      .arena = arena,
      .function = function,
  };
  loom_control_uniformity_info_initialize(module, fact_table, arena,
                                          &analysis->control_uniformity);

  IREE_RETURN_IF_ERROR(loom_storage_interference_initialize_values(analysis));
  // With no local allocation roots there are no storage-instance or overlap
  // proofs to construct, even when the function accesses external memory.
  if (analysis->entries == NULL) {
    *out_analysis = analysis;
    return iree_ok_status();
  }
  const loom_storage_access_function_t* access = NULL;
  IREE_RETURN_IF_ERROR(loom_storage_access_require_function(
      access_scope, function, value_domain, &access));
  analysis->has_unknown_memory_access = access->has_unknown_memory_access;
  for (const loom_storage_reference_t* reference = access->references;
       reference; reference = reference->next) {
    const loom_value_ordinal_t ordinal =
        loom_local_value_domain_ordinal(value_domain, reference->value_id);
    analysis->entries[ordinal].reference = reference;
  }
  if (access->barriers) {
    const bool checked =
        participation && participation->workgroup_barriers_uniform;
    loom_control_participation_t workgroup;
    if (!checked) {
      IREE_RETURN_IF_ERROR(loom_kernel_analyze_participation(
          module, function, fact_table, LOOM_VALUE_FACT_UNIFORM_SCOPE_WORKGROUP,
          arena, &workgroup));
    }
    for (const loom_storage_access_barrier_t* barrier = access->barriers;
         barrier; barrier = barrier->next) {
      IREE_RETURN_IF_ERROR(loom_storage_interference_append_workgroup_barrier(
          analysis, barrier->operation,
          checked || loom_control_participation_is_full(&workgroup,
                                                        barrier->operation)));
    }
  }
  IREE_RETURN_IF_ERROR(
      loom_storage_interference_propagate_memberships(analysis));

  if (analysis->has_unknown_memory_access) {
    for (loom_value_ordinal_t value_ordinal = 0;
         value_ordinal < value_domain->value_count; ++value_ordinal) {
      analysis->entries[value_ordinal].flags &=
          ~LOOM_STORAGE_INTERFERENCE_ENTRY_COMPLETE;
    }
  }
  loom_storage_interference_lifetime_scratch_t lifetime = {0};
  iree_arena_initialize(arena->block_pool, &lifetime.arena);
  iree_status_t status = iree_ok_status();
  for (loom_value_ordinal_t value_ordinal = 0;
       value_ordinal < value_domain->value_count && iree_status_is_ok(status);
       ++value_ordinal) {
    status = loom_storage_interference_record_value_accesses(
        analysis, value_ordinal, &lifetime);
  }
  if (iree_status_is_ok(status)) {
    status = loom_storage_interference_analyze_lifetimes(analysis, &lifetime);
  }
  iree_arena_deinitialize(&lifetime.arena);
  if (iree_status_is_ok(status)) {
    *out_analysis = analysis;
  }
  return status;
}

static const loom_storage_interference_entry_t*
loom_storage_interference_lookup_root(
    const loom_storage_interference_t* analysis,
    loom_value_id_t root_value_id) {
  if (analysis->entries == NULL) {
    return NULL;
  }
  const loom_value_ordinal_t root_ordinal = loom_local_value_domain_try_ordinal(
      analysis->value_domain, root_value_id);
  if (root_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
    return NULL;
  }
  const loom_storage_interference_entry_t* entry =
      &analysis->entries[root_ordinal];
  return iree_any_bit_set(entry->flags, LOOM_STORAGE_INTERFERENCE_ENTRY_ROOT)
             ? entry
             : NULL;
}

static bool loom_storage_interference_address_observed(
    const loom_storage_interference_entry_t* entry) {
  return entry->reference && entry->reference->address_observed;
}

bool loom_storage_interference_root_requires_storage(
    const loom_storage_interference_t* analysis,
    loom_value_id_t root_value_id) {
  IREE_ASSERT_ARGUMENT(analysis);
  const loom_storage_interference_entry_t* entry =
      loom_storage_interference_lookup_root(analysis, root_value_id);
  return entry == NULL ||
         !iree_all_bits_set(entry->flags,
                            LOOM_STORAGE_INTERFERENCE_ENTRY_COMPLETE) ||
         entry->footprint.operation_count != 0 ||
         loom_storage_interference_address_observed(entry);
}

bool loom_storage_interference_root_has_single_live_instance(
    const loom_storage_interference_t* analysis,
    loom_value_id_t root_value_id) {
  const loom_storage_interference_entry_t* entry =
      loom_storage_interference_lookup_root(analysis, root_value_id);
  return entry &&
         iree_any_bit_set(entry->flags,
                          LOOM_STORAGE_INTERFERENCE_ENTRY_SINGLE_INSTANCE);
}

bool loom_storage_interference_prove_private_nonoverlap(
    const loom_storage_interference_t* analysis,
    loom_value_id_t lhs_root_value_id, loom_value_id_t rhs_root_value_id) {
  const loom_storage_interference_entry_t* lhs =
      loom_storage_interference_lookup_root(analysis, lhs_root_value_id);
  const loom_storage_interference_entry_t* rhs =
      loom_storage_interference_lookup_root(analysis, rhs_root_value_id);
  const uint8_t required = LOOM_STORAGE_INTERFERENCE_ENTRY_COMPLETE |
                           LOOM_STORAGE_INTERFERENCE_ENTRY_SINGLE_INSTANCE;
  if (!lhs || !rhs || lhs == rhs ||
      lhs->memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE ||
      rhs->memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE ||
      !iree_all_bits_set(lhs->flags, required) ||
      !iree_all_bits_set(rhs->flags, required)) {
    return false;
  }
  const loom_storage_interference_private_lifetime_t* left =
      lhs->footprint.lifetime.private_ranges;
  const loom_storage_interference_private_lifetime_t* right =
      rhs->footprint.lifetime.private_ranges;
  return !loom_liveness_segments_overlap(left->segments, left->count,
                                         right->segments, right->count);
}

static iree_status_t loom_storage_interference_get_cfg_region(
    loom_storage_interference_t* analysis, const loom_region_t* region,
    loom_storage_interference_cfg_region_t** out_summary) {
  *out_summary = NULL;
  for (loom_storage_interference_cfg_region_t* summary = analysis->cfg_regions;
       summary; summary = summary->next) {
    if (summary->region == region) {
      *out_summary = summary;
      return iree_ok_status();
    }
  }

  loom_storage_interference_cfg_region_t* summary = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(analysis->arena, sizeof(*summary), (void**)&summary));
  *summary = (loom_storage_interference_cfg_region_t){
      .region = region,
      .facts =
          loom_value_fact_table_lookup_cfg_region(analysis->fact_table, region),
      .next = analysis->cfg_regions,
  };
  if (summary->facts) {
    IREE_RETURN_IF_ERROR(loom_cfg_postdominance_build(
        &summary->facts->graph, analysis->arena, &summary->postdominance));
  }
  analysis->cfg_regions = summary;
  *out_summary = summary;
  return iree_ok_status();
}

static bool loom_storage_interference_block_postdominates(
    const loom_cfg_postdominance_t* postdominance, uint16_t postdominator,
    uint16_t block) {
  if (!postdominance->available) {
    return false;
  }
  if (postdominator == block) {
    return true;
  }
  const loom_cfg_postdominator_t* nodes = postdominance->nodes;
  if (nodes[postdominator].immediate_postdominator ==
          LOOM_CFG_POSTDOMINATOR_INVALID ||
      nodes[block].immediate_postdominator == LOOM_CFG_POSTDOMINATOR_INVALID ||
      nodes[postdominator].depth > nodes[block].depth) {
    return false;
  }
  uint32_t current = block;
  while (nodes[current].depth > nodes[postdominator].depth) {
    current = nodes[current].immediate_postdominator;
    if (current == LOOM_CFG_POSTDOMINATOR_INVALID) {
      return false;
    }
  }
  return current == postdominator;
}

static bool loom_storage_interference_project_to_region(
    const loom_op_t* operation, const loom_region_t* target_region,
    const loom_op_t** out_anchor) {
  *out_anchor = NULL;
  for (const loom_op_t* anchor = operation; anchor;
       anchor = anchor->parent_op) {
    if (!anchor->parent_block) {
      return false;
    }
    if (anchor->parent_block->parent_region == target_region) {
      *out_anchor = anchor;
      return true;
    }
    if (!anchor->parent_op ||
        loom_traits_is_isolated(anchor->parent_op->traits)) {
      return false;
    }
  }
  return false;
}

static iree_status_t loom_storage_interference_prove_order(
    loom_storage_interference_t* analysis, const loom_op_t* before,
    const loom_op_t* after, bool require_after_postdominance,
    bool* out_proven) {
  *out_proven = false;
  if (!before->parent_block || !after->parent_block ||
      before->parent_block->parent_region !=
          after->parent_block->parent_region) {
    return iree_ok_status();
  }
  if (before->parent_block == after->parent_block) {
    *out_proven = before->block_ordinal < after->block_ordinal;
    return iree_ok_status();
  }

  loom_storage_interference_cfg_region_t* summary = NULL;
  IREE_RETURN_IF_ERROR(loom_storage_interference_get_cfg_region(
      analysis, before->parent_block->parent_region, &summary));
  if (!summary->facts || !summary->facts->dominance.available ||
      !summary->postdominance.available) {
    return iree_ok_status();
  }
  const uint16_t before_block = before->parent_block->region_index;
  const uint16_t after_block = after->parent_block->region_index;
  if (before_block >= summary->facts->graph.block_count ||
      after_block >= summary->facts->graph.block_count) {
    return iree_ok_status();
  }
  *out_proven =
      require_after_postdominance
          ? loom_storage_interference_block_postdominates(
                &summary->postdominance, after_block, before_block)
          : loom_cfg_dominance_block_dominates(&summary->facts->dominance,
                                               before_block, after_block);
  return iree_ok_status();
}

static iree_status_t loom_storage_interference_prove_before_barrier(
    loom_storage_interference_t* analysis, const loom_op_t* operation,
    const loom_op_t* barrier, bool* out_proven) {
  *out_proven = false;
  if (!barrier->parent_block) {
    return iree_ok_status();
  }
  const loom_op_t* operation_anchor = NULL;
  if (!loom_storage_interference_project_to_region(
          operation, barrier->parent_block->parent_region, &operation_anchor)) {
    return iree_ok_status();
  }
  return loom_storage_interference_prove_order(
      analysis, operation_anchor, barrier,
      /*require_after_postdominance=*/true, out_proven);
}

static iree_status_t loom_storage_interference_prove_after_barrier(
    loom_storage_interference_t* analysis, const loom_op_t* barrier,
    const loom_op_t* operation, bool* out_proven) {
  *out_proven = false;
  for (const loom_op_t* barrier_anchor = barrier; barrier_anchor;
       barrier_anchor = barrier_anchor->parent_op) {
    if (!barrier_anchor->parent_block) {
      return iree_ok_status();
    }
    const loom_op_t* operation_anchor = NULL;
    if (loom_storage_interference_project_to_region(
            operation, barrier_anchor->parent_block->parent_region,
            &operation_anchor)) {
      iree_status_t status = loom_storage_interference_prove_order(
          analysis, barrier_anchor, operation_anchor,
          /*require_after_postdominance=*/false, out_proven);
      if (iree_status_is_ok(status) && !*out_proven) {
        status = loom_storage_interference_prove_order(
            analysis, barrier_anchor, operation_anchor,
            /*require_after_postdominance=*/true, out_proven);
      }
      return status;
    }
    if (!barrier_anchor->parent_op ||
        loom_traits_is_isolated(barrier_anchor->parent_op->traits)) {
      return iree_ok_status();
    }
  }
  return iree_ok_status();
}

static bool loom_storage_interference_operations_share_loop(
    const loom_storage_interference_t* analysis, const loom_op_t* lhs,
    const loom_op_t* rhs) {
  for (const loom_op_t* lhs_ancestor = lhs->parent_op; lhs_ancestor;
       lhs_ancestor = lhs_ancestor->parent_op) {
    if (!loom_loop_like_isa(
            loom_loop_like_cast(analysis->module, (loom_op_t*)lhs_ancestor))) {
      continue;
    }
    for (const loom_op_t* rhs_ancestor = rhs->parent_op; rhs_ancestor;
         rhs_ancestor = rhs_ancestor->parent_op) {
      if (lhs_ancestor == rhs_ancestor) {
        return true;
      }
    }
  }
  return false;
}

static bool loom_storage_interference_operations_share_cfg_cycle(
    const loom_storage_interference_t* analysis, const loom_op_t* lhs,
    const loom_op_t* rhs) {
  for (const loom_op_t* lhs_anchor = lhs; lhs_anchor;
       lhs_anchor = lhs_anchor->parent_op) {
    if (!lhs_anchor->parent_block) {
      return true;
    }
    const loom_region_t* region = lhs_anchor->parent_block->parent_region;
    const loom_op_t* rhs_anchor = NULL;
    if (loom_storage_interference_project_to_region(rhs, region, &rhs_anchor) &&
        (region->block_count > 1 ||
         iree_any_bit_set(region->flags, LOOM_REGION_INSTANCE_FLAG_CFG))) {
      const loom_value_fact_cfg_region_t* facts =
          loom_value_fact_table_lookup_cfg_region(analysis->fact_table, region);
      if (!facts ||
          lhs_anchor->parent_block->region_index >= facts->graph.block_count ||
          rhs_anchor->parent_block->region_index >= facts->graph.block_count) {
        return true;
      }
      const loom_cfg_block_info_t* lhs_info =
          &facts->graph.blocks[lhs_anchor->parent_block->region_index];
      const loom_cfg_block_info_t* rhs_info =
          &facts->graph.blocks[rhs_anchor->parent_block->region_index];
      if (lhs_info->component == rhs_info->component &&
          lhs_info->component_is_cyclic) {
        return true;
      }
    }
    if (!lhs_anchor->parent_op ||
        loom_traits_is_isolated(lhs_anchor->parent_op->traits)) {
      break;
    }
  }
  return false;
}

static bool loom_storage_interference_footprints_cross_cycle(
    const loom_storage_interference_t* analysis,
    const loom_storage_interference_footprint_t* lhs,
    const loom_storage_interference_footprint_t* rhs) {
  for (iree_host_size_t i = 0; i < lhs->operation_count; ++i) {
    for (iree_host_size_t j = 0; j < rhs->operation_count; ++j) {
      if (loom_storage_interference_operations_share_loop(
              analysis, lhs->operations[i], rhs->operations[j]) ||
          loom_storage_interference_operations_share_cfg_cycle(
              analysis, lhs->operations[i], rhs->operations[j])) {
        return true;
      }
    }
  }
  return false;
}

static iree_status_t loom_storage_interference_barrier_separates(
    loom_storage_interference_t* analysis,
    const loom_storage_interference_footprint_t* before,
    const loom_op_t* barrier,
    const loom_storage_interference_footprint_t* after, bool* out_separates) {
  *out_separates = false;
  for (iree_host_size_t i = 0; i < before->operation_count; ++i) {
    bool proven = false;
    IREE_RETURN_IF_ERROR(loom_storage_interference_prove_before_barrier(
        analysis, before->operations[i], barrier, &proven));
    if (!proven) {
      return iree_ok_status();
    }
  }
  for (iree_host_size_t i = 0; i < after->operation_count; ++i) {
    bool proven = false;
    IREE_RETURN_IF_ERROR(loom_storage_interference_prove_after_barrier(
        analysis, barrier, after->operations[i], &proven));
    if (!proven) {
      return iree_ok_status();
    }
  }
  *out_separates = true;
  return iree_ok_status();
}

// A forward rendezvous orders phases within one iteration. The later phase
// must also retire before the earlier phase can allocate its next instance.
// A final cut enclosing both fresh allocations closes that cycle; a barrier
// alone cannot discard contents carried by an allocation outside the cycle.
static bool loom_storage_interference_phase_retires_before_reentry(
    const loom_storage_interference_entry_t* before,
    const loom_storage_interference_entry_t* after) {
  const loom_storage_interference_entry_flags_t required =
      LOOM_STORAGE_INTERFERENCE_ENTRY_REPEATED |
      LOOM_STORAGE_INTERFERENCE_ENTRY_SINGLE_INSTANCE;
  if (!iree_all_bits_set(before->flags, required) ||
      !iree_all_bits_set(after->flags, required)) {
    return false;
  }
  const loom_storage_interference_phase_t* first =
      before->footprint.lifetime.workgroup;
  const loom_storage_interference_phase_t* second =
      after->footprint.lifetime.workgroup;
  if (!first || !second || first->first_live_point < first->allocation_point ||
      second->first_live_point < second->allocation_point ||
      first->last_live_point > second->allocation_point) {
    return false;
  }
  if (first->cfg_busy_blocks && second->cfg_busy_blocks) {
    const uint16_t block = first->cfg_allocation_block;
    if (!(second->cfg_busy_blocks[block / 64] &
          (UINT64_C(1) << (block % 64)))) {
      return true;
    }
  }
  return first->reentry_point == second->reentry_point &&
         second->retirement_start <= first->allocation_point &&
         first->allocation_point < second->retirement_end;
}

iree_status_t loom_storage_interference_prove_workgroup_nonoverlap(
    loom_storage_interference_t* analysis, loom_value_id_t lhs_root_value_id,
    loom_value_id_t rhs_root_value_id, bool* out_proven) {
  IREE_ASSERT_ARGUMENT(analysis);
  IREE_ASSERT_ARGUMENT(out_proven);
  *out_proven = false;
  if (lhs_root_value_id == rhs_root_value_id) {
    return iree_ok_status();
  }
  const loom_storage_interference_entry_t* lhs =
      loom_storage_interference_lookup_root(analysis, lhs_root_value_id);
  const loom_storage_interference_entry_t* rhs =
      loom_storage_interference_lookup_root(analysis, rhs_root_value_id);
  if (!lhs || !rhs ||
      lhs->memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP ||
      rhs->memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP ||
      !iree_all_bits_set(lhs->flags,
                         LOOM_STORAGE_INTERFERENCE_ENTRY_COMPLETE) ||
      !iree_all_bits_set(rhs->flags,
                         LOOM_STORAGE_INTERFERENCE_ENTRY_COMPLETE)) {
    return iree_ok_status();
  }
  // Separating payload accesses by a barrier cannot distinguish two
  // positions compared in the same invocation.
  if (loom_storage_interference_address_observed(lhs) &&
      loom_storage_interference_address_observed(rhs)) {
    return iree_ok_status();
  }
  if (lhs->footprint.operation_count == 0 ||
      rhs->footprint.operation_count == 0) {
    *out_proven = true;
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(
      loom_control_uniformity_prove_mutually_exclusive_execution(
          &analysis->control_uniformity, lhs->footprint.operation_count,
          lhs->footprint.operations, rhs->footprint.operation_count,
          rhs->footprint.operations, LOOM_VALUE_FACT_UNIFORM_SCOPE_WORKGROUP,
          out_proven));
  if (*out_proven) {
    return iree_ok_status();
  }
  if (!analysis->workgroup_barrier_count) {
    return iree_ok_status();
  }

  // Cycle membership is a property of the pair, independent of which barrier
  // or orientation proves the forward boundary.
  const bool crosses_cycle = loom_storage_interference_footprints_cross_cycle(
      analysis, &lhs->footprint, &rhs->footprint);
  const bool allow_forward =
      !crosses_cycle ||
      loom_storage_interference_phase_retires_before_reentry(lhs, rhs);
  const bool allow_reverse =
      !crosses_cycle ||
      loom_storage_interference_phase_retires_before_reentry(rhs, lhs);
  if (!allow_forward && !allow_reverse) {
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0; i < analysis->workgroup_barrier_count; ++i) {
    if (!analysis->workgroup_barriers[i].uniform) {
      continue;
    }
    const loom_op_t* barrier = analysis->workgroup_barriers[i].op;
    bool separates = false;
    if (allow_forward) {
      IREE_RETURN_IF_ERROR(loom_storage_interference_barrier_separates(
          analysis, &lhs->footprint, barrier, &rhs->footprint, &separates));
    }
    if (!separates && allow_reverse) {
      IREE_RETURN_IF_ERROR(loom_storage_interference_barrier_separates(
          analysis, &rhs->footprint, barrier, &lhs->footprint, &separates));
    }
    if (separates) {
      *out_proven = true;
      return iree_ok_status();
    }
  }
  return iree_ok_status();
}
