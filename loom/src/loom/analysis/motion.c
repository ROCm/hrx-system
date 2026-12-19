// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/motion.h"

#include <string.h>

#include "loom/analysis/execution_condition.h"
#include "loom/analysis/loop_domain.h"
#include "loom/analysis/motion_memory.h"
#include "loom/ir/context.h"
#include "loom/ir/intern_table.h"
#include "loom/ir/module.h"

//===----------------------------------------------------------------------===//
// Scratch stacks
//===----------------------------------------------------------------------===//

#define LOOM_MOTION_INITIAL_REGION_STACK_CAPACITY 16

static iree_status_t loom_motion_region_stack_initialize(
    iree_arena_allocator_t* arena, loom_motion_region_stack_t* stack) {
  stack->count = 0;
  stack->capacity = LOOM_MOTION_INITIAL_REGION_STACK_CAPACITY;
  return iree_arena_allocate_array(
      arena, stack->capacity, sizeof(loom_region_t*), (void**)&stack->regions);
}

static iree_status_t loom_motion_region_stack_push(
    iree_arena_allocator_t* arena, loom_motion_region_stack_t* stack,
    loom_region_t* region) {
  if (!region || region->block_count == 0) {
    return iree_ok_status();
  }
  if (stack->count >= stack->capacity) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        arena, stack->count, stack->count + 1, sizeof(loom_region_t*),
        &stack->capacity, (void**)&stack->regions));
  }
  stack->regions[stack->count++] = region;
  return iree_ok_status();
}

static loom_region_t* loom_motion_region_stack_pop(
    loom_motion_region_stack_t* stack) {
  return stack->count > 0 ? stack->regions[--stack->count] : NULL;
}

//===----------------------------------------------------------------------===//
// Analysis state
//===----------------------------------------------------------------------===//

iree_status_t loom_motion_analysis_initialize_region(
    const loom_module_t* module, const loom_region_t* region,
    loom_value_fact_table_t* fact_table,
    loom_local_value_domain_t* value_domain, iree_arena_allocator_t* arena,
    loom_motion_analysis_t* out_analysis) {
  *out_analysis = (loom_motion_analysis_t){
      .module = module,
      .arena = arena,
      .fact_table = fact_table,
      .value_domain = value_domain,
  };
  IREE_RETURN_IF_ERROR(loom_availability_analysis_initialize_region(
      module, region, arena, &out_analysis->availability));
  if (fact_table && value_domain) {
    IREE_RETURN_IF_ERROR(loom_movement_analysis_initialize(
        fact_table, value_domain, arena, &out_analysis->movement));
    out_analysis->movement_initialized = true;
  }
  return loom_motion_region_stack_initialize(arena,
                                             &out_analysis->region_stack);
}

//===----------------------------------------------------------------------===//
// Ancestry and local classification
//===----------------------------------------------------------------------===//

static bool loom_motion_op_is_nested_under(const loom_op_t* root,
                                           const loom_op_t* op) {
  if (!root || !op) {
    return false;
  }
  for (const loom_op_t* current = op; current; current = current->parent_op) {
    if (current == root) {
      return true;
    }
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Read barrier intervals
//===----------------------------------------------------------------------===//

typedef struct loom_motion_read_barrier_entry_t {
  // Operation captured by the source-order index.
  const loom_op_t* op;
  // Barrier-delimited segment containing the operation, or UINT32_MAX when a
  // generated operation cannot be reconciled with retained source segments.
  uint32_t segment;
  // Earliest segment separated from this store only by ordinary stores to
  // the same view. Equal to |segment| for every other operation.
  uint32_t first_destination_write;
} loom_motion_read_barrier_entry_t;

#define LOOM_MOTION_READ_BARRIER_ENTRY_SEGMENT_CAPACITY 128u
#define LOOM_MOTION_READ_BARRIER_ENTRY_SEGMENT_SHIFT 7u
#define LOOM_MOTION_READ_BARRIER_ENTRY_SEGMENT_MASK \
  (LOOM_MOTION_READ_BARRIER_ENTRY_SEGMENT_CAPACITY - 1u)

static_assert((1u << LOOM_MOTION_READ_BARRIER_ENTRY_SEGMENT_SHIFT) ==
                  LOOM_MOTION_READ_BARRIER_ENTRY_SEGMENT_CAPACITY,
              "read barrier entry segment capacity must match its shift");

typedef struct loom_motion_read_barrier_entry_segment_t {
  // Stable source-order rows indexed by the operation hash table.
  loom_motion_read_barrier_entry_t
      entries[LOOM_MOTION_READ_BARRIER_ENTRY_SEGMENT_CAPACITY];
} loom_motion_read_barrier_entry_segment_t;

struct loom_motion_read_barrier_table_t {
  // Module containing the indexed operations.
  const loom_module_t* module;
  // Arena owning the lazy index storage.
  iree_arena_allocator_t* arena;
  // Open-addressed operation pointer to entry index table.
  loom_intern_table_t index;
  // Chunked operation-to-segment entries.
  loom_segmented_storage_t entries;
  // Number of initialized operation entries.
  uint32_t entry_count;
};

static uint32_t loom_motion_read_barrier_op_hash(const loom_op_t* op) {
  uint64_t value = (uint64_t)(uintptr_t)op >> 4;
  value ^= value >> 16;
  return (uint32_t)(value * UINT64_C(0x9e3779b97f4a7c15));
}

static loom_motion_read_barrier_entry_t*
loom_motion_read_barrier_table_entry_at(loom_motion_read_barrier_table_t* table,
                                        uint32_t entry_index) {
  loom_motion_read_barrier_entry_segment_t* segment =
      (loom_motion_read_barrier_entry_segment_t*)loom_segmented_storage_segment(
          &table->entries,
          entry_index >> LOOM_MOTION_READ_BARRIER_ENTRY_SEGMENT_SHIFT);
  return &segment->entries[entry_index &
                           LOOM_MOTION_READ_BARRIER_ENTRY_SEGMENT_MASK];
}

static const loom_motion_read_barrier_entry_t*
loom_motion_read_barrier_table_const_entry_at(
    const loom_motion_read_barrier_table_t* table, uint32_t entry_index) {
  const loom_motion_read_barrier_entry_segment_t* segment =
      (const loom_motion_read_barrier_entry_segment_t*)
          loom_segmented_storage_const_segment(
              &table->entries,
              entry_index >> LOOM_MOTION_READ_BARRIER_ENTRY_SEGMENT_SHIFT);
  return &segment->entries[entry_index &
                           LOOM_MOTION_READ_BARRIER_ENTRY_SEGMENT_MASK];
}

typedef struct loom_motion_read_barrier_probe_context_t {
  // Table containing candidate entry indices.
  const loom_motion_read_barrier_table_t* table;
  // Operation sought in the table.
  const loom_op_t* op;
} loom_motion_read_barrier_probe_context_t;

static bool loom_motion_read_barrier_probe_equal(const void* user_data,
                                                 uint32_t entry_index) {
  const loom_motion_read_barrier_probe_context_t* context =
      (const loom_motion_read_barrier_probe_context_t*)user_data;
  return loom_motion_read_barrier_table_const_entry_at(context->table,
                                                       entry_index)
             ->op == context->op;
}

static const loom_motion_read_barrier_entry_t*
loom_motion_read_barrier_table_lookup(
    const loom_motion_read_barrier_table_t* table, const loom_op_t* op) {
  const loom_motion_read_barrier_probe_context_t context = {
      .table = table,
      .op = op,
  };
  const loom_intern_probe_t probe = loom_intern_table_probe(
      &table->index, loom_motion_read_barrier_op_hash(op),
      loom_motion_read_barrier_probe_equal, &context);
  return probe.index == UINT32_MAX
             ? NULL
             : loom_motion_read_barrier_table_const_entry_at(table,
                                                             probe.index);
}

static iree_status_t loom_motion_read_barrier_table_append(
    loom_motion_read_barrier_table_t* table, uint32_t hash,
    iree_host_size_t slot, loom_motion_read_barrier_entry_t entry) {
  if (table->entry_count == UINT32_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "read barrier table exceeds uint32 entries");
  }
  IREE_RETURN_IF_ERROR(loom_intern_table_reserve_insert(
      table->arena, &table->index, hash, /*insertion_count=*/1, &slot));

  const uint32_t entry_index = table->entry_count;
  if ((entry_index & LOOM_MOTION_READ_BARRIER_ENTRY_SEGMENT_MASK) == 0) {
    void* entry_segment = NULL;
    IREE_RETURN_IF_ERROR(loom_segmented_storage_append(
        &table->entries, table->arena, &entry_segment));
  }
  *loom_motion_read_barrier_table_entry_at(table, entry_index) = entry;
  loom_intern_table_insert(&table->index, slot, hash, entry_index);
  ++table->entry_count;
  return iree_ok_status();
}

// An independent destination discharges only the write itself. Volatile
// observations, atomics, and nested or ordered effects still stop a read.
static loom_value_id_t loom_motion_ordinary_store_view(
    const loom_module_t* module, const loom_op_t* op) {
  const loom_memory_access_t access = loom_memory_access_cast(module, op);
  if (op->region_count != 0 || !loom_memory_access_isa(access) ||
      loom_memory_access_operation_kind(access) !=
          LOOM_MEMORY_ACCESS_OPERATION_STORE ||
      loom_traits_order_reads(loom_op_effective_traits(module, op) &
                              ~LOOM_TRAIT_WRITES_MEMORY)) {
    return LOOM_VALUE_ID_INVALID;
  }
  return loom_memory_access_view(access);
}

// Indexes the live gap containing |op|. The initial block supplies its count
// directly. A later gap starts at its left anchor and must meet its right
// anchor in the same segment. Store runs never extend across these gaps.
static iree_status_t loom_motion_read_barrier_table_index_run(
    loom_motion_read_barrier_table_t* table, const loom_op_t* op) {
  const loom_op_t* first_op = op;
  uint32_t segment = 0;
  if (table->index.capacity == 0) {
    first_op = op->parent_block->first_op;
    const iree_host_size_t capacity = loom_intern_table_capacity_for_entries(
        iree_max(op->parent_block->op_count, 3u));
    IREE_RETURN_IF_ERROR(loom_intern_table_grow(
        table->arena, capacity, /*vacant_seam=*/0, &table->index));
  } else {
    while (first_op->prev_op != NULL) {
      const loom_motion_read_barrier_entry_t* previous =
          loom_motion_read_barrier_table_lookup(table, first_op->prev_op);
      if (previous) {
        segment = previous->segment;
        if (segment != UINT32_MAX &&
            !loom_motion_read_can_cross_op(table->module, previous->op)) {
          ++segment;
        }
        break;
      }
      first_op = first_op->prev_op;
    }
  }

  const uint32_t first_entry = table->entry_count;
  loom_value_id_t destination = LOOM_VALUE_ID_INVALID;
  uint32_t first_write = segment;
  for (const loom_op_t* current = first_op; current;
       current = current->next_op) {
    const uint32_t hash = loom_motion_read_barrier_op_hash(current);
    const loom_motion_read_barrier_probe_context_t probe_context = {
        .table = table, .op = current};
    const loom_intern_probe_t probe = loom_intern_table_probe(
        &table->index, hash, loom_motion_read_barrier_probe_equal,
        &probe_context);
    if (probe.index != UINT32_MAX) {
      const loom_motion_read_barrier_entry_t* next =
          loom_motion_read_barrier_table_const_entry_at(table, probe.index);
      if (segment != next->segment) {
        // A replacement may introduce several barriers for one source
        // effect. None of its positions can stand for a source segment.
        for (uint32_t i = first_entry; i < table->entry_count; ++i) {
          loom_motion_read_barrier_table_entry_at(table, i)->segment =
              UINT32_MAX;
        }
      }
      break;
    }

    loom_motion_read_barrier_entry_t entry = {
        .op = current,
        .segment = segment,
        .first_destination_write = segment,
    };
    if (segment != UINT32_MAX &&
        !loom_motion_read_can_cross_op(table->module, current)) {
      const loom_value_id_t view =
          loom_motion_ordinary_store_view(table->module, current);
      if (view != LOOM_VALUE_ID_INVALID && view == destination) {
        entry.first_destination_write = first_write;
      } else {
        first_write = segment;
        destination = view;
      }
      ++segment;
    }
    IREE_RETURN_IF_ERROR(
        loom_motion_read_barrier_table_append(table, hash, probe.slot, entry));
  }
  return iree_ok_status();
}

iree_status_t loom_motion_read_barrier_table_allocate(
    const loom_module_t* module, iree_arena_allocator_t* arena,
    loom_motion_read_barrier_table_t** out_table) {
  *out_table = NULL;
  loom_motion_read_barrier_table_t* table = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, sizeof(*table), (void**)&table));
  *table = (loom_motion_read_barrier_table_t){
      .module = module,
      .arena = arena,
  };
  IREE_RETURN_IF_ERROR(
      loom_intern_table_initialize(arena, /*capacity=*/0, &table->index));
  loom_segmented_storage_initialize(
      sizeof(loom_motion_read_barrier_entry_segment_t),
      iree_alignof(loom_motion_read_barrier_entry_segment_t), &table->entries);
  *out_table = table;
  return iree_ok_status();
}

static iree_status_t loom_motion_read_barrier_table_get(
    loom_motion_read_barrier_table_t* table, const loom_op_t* op,
    const loom_motion_read_barrier_entry_t** out_entry) {
  *out_entry = loom_motion_read_barrier_table_lookup(table, op);
  if (*out_entry == NULL) {
    IREE_RETURN_IF_ERROR(loom_motion_read_barrier_table_index_run(table, op));
    *out_entry = loom_motion_read_barrier_table_lookup(table, op);
  }
  return iree_ok_status();
}

iree_status_t loom_motion_read_barrier_table_query(
    loom_motion_read_barrier_table_t* table, const loom_op_t* read_op,
    const loom_op_t* before_op, loom_motion_read_interval_t* out_interval) {
  *out_interval = LOOM_MOTION_READ_INTERVAL_BLOCKED;
  if (table == NULL || read_op == NULL || before_op == NULL ||
      read_op->parent_block == NULL ||
      read_op->parent_block != before_op->parent_block ||
      read_op == before_op) {
    return iree_ok_status();
  }
  const loom_motion_read_barrier_entry_t* read_entry;
  const loom_motion_read_barrier_entry_t* before_entry;
  IREE_RETURN_IF_ERROR(
      loom_motion_read_barrier_table_get(table, read_op, &read_entry));
  IREE_RETURN_IF_ERROR(
      loom_motion_read_barrier_table_get(table, before_op, &before_entry));
  if (before_entry->segment == UINT32_MAX) {
    return iree_ok_status();
  }
  if (read_entry->segment == before_entry->segment) {
    *out_interval = LOOM_MOTION_READ_INTERVAL_CLEAR;
  } else if (read_entry->segment < before_entry->segment &&
             read_entry->segment >= before_entry->first_destination_write) {
    *out_interval = LOOM_MOTION_READ_INTERVAL_DESTINATION_WRITES;
  }
  return iree_ok_status();
}

iree_status_t loom_motion_read_barrier_table_can_cross(
    loom_motion_read_barrier_table_t* table, const loom_op_t* read_op,
    const loom_op_t* before_op, bool* out_can_cross) {
  *out_can_cross = false;
  loom_motion_read_interval_t interval;
  IREE_RETURN_IF_ERROR(loom_motion_read_barrier_table_query(
      table, read_op, before_op, &interval));
  *out_can_cross = interval == LOOM_MOTION_READ_INTERVAL_CLEAR;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Subtree motion
//===----------------------------------------------------------------------===//

typedef enum loom_motion_policy_e {
  // Relocation preserves the caller-proven dynamic execution predicate.
  LOOM_MOTION_POLICY_EFFECT_FREE_RELOCATION = 0,
  // Speculation may execute the subtree on additional control paths.
  LOOM_MOTION_POLICY_SPECULATION = 1,
} loom_motion_policy_t;

static bool loom_motion_op_satisfies_policy(
    const loom_motion_analysis_t* analysis, const loom_op_t* op,
    loom_motion_policy_t policy, bool is_root_op) {
  const loom_module_t* module = analysis->module;
  if (!module || !op || iree_any_bit_set(op->flags, LOOM_OP_FLAG_DEAD)) {
    return false;
  }
  if (op->tied_result_count != 0) {
    return false;
  }
  loom_trait_flags_t traits = loom_op_effective_traits(module, op);
  bool satisfies_policy = false;
  switch (policy) {
    case LOOM_MOTION_POLICY_EFFECT_FREE_RELOCATION:
      satisfies_policy =
          loom_motion_traits_are_effect_free_relocatable(traits, is_root_op);
      break;
    case LOOM_MOTION_POLICY_SPECULATION:
      satisfies_policy =
          loom_motion_traits_are_speculation_compatible(traits, is_root_op);
      if (satisfies_policy &&
          !iree_any_bit_set(traits, LOOM_TRAIT_TERMINATOR)) {
        satisfies_policy = loom_traits_are_safe_to_speculate(traits) ||
                           loom_execution_condition_is_satisfied(
                               module, op, analysis->fact_table);
      }
      break;
  }
  return satisfies_policy && !loom_op_requires_source_context(module, op);
}

static iree_status_t loom_motion_subtree_regions_can_move_before(
    loom_motion_analysis_t* analysis, const loom_op_t* candidate_op,
    const loom_op_t* before_op, loom_motion_policy_t policy,
    bool* out_can_move) {
  *out_can_move = false;
  analysis->region_stack.count = 0;
  loom_region_t** regions = loom_op_regions(candidate_op);
  for (uint8_t i = 0; i < candidate_op->region_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_motion_region_stack_push(
        analysis->arena, &analysis->region_stack, regions[i]));
  }

  while (true) {
    loom_region_t* region =
        loom_motion_region_stack_pop(&analysis->region_stack);
    if (!region) {
      break;
    }

    loom_block_t* block = NULL;
    loom_region_for_each_block(region, block) {
      IREE_RETURN_IF_ERROR(
          loom_availability_block_arg_types_are_available_before_op(
              &analysis->availability, candidate_op, before_op, block,
              out_can_move));
      if (!*out_can_move) {
        return iree_ok_status();
      }

      loom_op_t* child_op = NULL;
      loom_block_for_each_op(block, child_op) {
        if (!loom_motion_op_satisfies_policy(analysis, child_op, policy,
                                             /*is_root_op=*/false)) {
          *out_can_move = false;
          return iree_ok_status();
        }
        IREE_RETURN_IF_ERROR(
            loom_availability_op_captures_are_available_before_op(
                &analysis->availability, candidate_op, before_op, child_op,
                out_can_move));
        if (!*out_can_move) {
          return iree_ok_status();
        }

        loom_region_t** child_regions = loom_op_regions(child_op);
        for (uint8_t i = 0; i < child_op->region_count; ++i) {
          IREE_RETURN_IF_ERROR(loom_motion_region_stack_push(
              analysis->arena, &analysis->region_stack, child_regions[i]));
        }
      }
    }
  }

  *out_can_move = true;
  return iree_ok_status();
}

static iree_status_t loom_motion_subtree_can_move_before(
    loom_motion_analysis_t* analysis, const loom_op_t* candidate_op,
    const loom_op_t* before_op, loom_motion_policy_t policy,
    bool* out_can_move) {
  *out_can_move = false;
  if (!analysis || !analysis->module || !candidate_op || !before_op) {
    return iree_ok_status();
  }
  if (iree_any_bit_set(before_op->flags, LOOM_OP_FLAG_DEAD)) {
    return iree_ok_status();
  }
  if (candidate_op == before_op ||
      loom_motion_op_is_nested_under(candidate_op, before_op)) {
    return iree_ok_status();
  }
  if (!loom_motion_op_satisfies_policy(analysis, candidate_op, policy,
                                       /*is_root_op=*/true)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_availability_op_captures_are_available_before_op(
      &analysis->availability, candidate_op, before_op, candidate_op,
      out_can_move));
  if (!*out_can_move) {
    return iree_ok_status();
  }
  return loom_motion_subtree_regions_can_move_before(
      analysis, candidate_op, before_op, policy, out_can_move);
}

iree_status_t loom_motion_subtree_can_relocate_before(
    loom_motion_analysis_t* analysis, const loom_op_t* candidate_op,
    const loom_op_t* before_op, bool* out_can_relocate) {
  return loom_motion_subtree_can_move_before(
      analysis, candidate_op, before_op,
      LOOM_MOTION_POLICY_EFFECT_FREE_RELOCATION, out_can_relocate);
}

iree_status_t loom_motion_subtree_can_speculate_before(
    loom_motion_analysis_t* analysis, const loom_op_t* candidate_op,
    const loom_op_t* before_op, bool* out_can_speculate) {
  return loom_motion_subtree_can_move_before(analysis, candidate_op, before_op,
                                             LOOM_MOTION_POLICY_SPECULATION,
                                             out_can_speculate);
}

//===----------------------------------------------------------------------===//
// Loop hoist evaluation
//===----------------------------------------------------------------------===//

static void loom_motion_loop_hoist_reject(
    loom_motion_loop_hoist_result_t* result,
    loom_motion_loop_hoist_rejection_flags_t rejection,
    const loom_op_t* blocking_op) {
  result->rejection_bits |= rejection;
  if (!result->blocking_op) {
    result->blocking_op = blocking_op;
  }
}

static iree_status_t loom_motion_analysis_ensure_movement(
    loom_motion_analysis_t* analysis, bool* out_available) {
  *out_available = analysis->movement_initialized;
  if (!*out_available || analysis->memory) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_motion_memory_allocate(&analysis->movement, &analysis->memory));
  return iree_ok_status();
}

static iree_status_t loom_motion_evaluate_effect_free_subtree(
    loom_motion_analysis_t* analysis, const loom_op_t* candidate_op,
    const loom_op_t* loop_op, bool preserves_fact_identity_execution,
    loom_motion_loop_hoist_result_t* result) {
  const loom_motion_policy_t policy =
      preserves_fact_identity_execution
          ? LOOM_MOTION_POLICY_EFFECT_FREE_RELOCATION
          : LOOM_MOTION_POLICY_SPECULATION;
  if (!loom_motion_op_satisfies_policy(analysis, candidate_op, policy,
                                       /*is_root_op=*/true) ||
      loom_motion_op_has_retained_regions(candidate_op)) {
    loom_motion_loop_hoist_reject(
        result, LOOM_MOTION_LOOP_HOIST_REJECTION_CANDIDATE_SEMANTICS,
        candidate_op);
    return iree_ok_status();
  }
  bool captures_available = false;
  IREE_RETURN_IF_ERROR(loom_availability_op_captures_are_available_before_op(
      &analysis->availability, candidate_op, loop_op, candidate_op,
      &captures_available));
  if (!captures_available) {
    loom_motion_loop_hoist_reject(
        result, LOOM_MOTION_LOOP_HOIST_REJECTION_CAPTURE_UNAVAILABLE,
        candidate_op);
    return iree_ok_status();
  }
  bool can_speculate = false;
  IREE_RETURN_IF_ERROR(loom_motion_subtree_regions_can_move_before(
      analysis, candidate_op, loop_op, LOOM_MOTION_POLICY_SPECULATION,
      &can_speculate));
  if (!can_speculate) {
    loom_motion_loop_hoist_reject(
        result, LOOM_MOTION_LOOP_HOIST_REJECTION_CANDIDATE_SEMANTICS,
        candidate_op);
  }
  return iree_ok_status();
}

static bool loom_motion_loop_is_proven_nonempty(
    const loom_motion_analysis_t* analysis, loom_loop_like_t loop) {
  return loom_loop_like_has_counted_range(loop) &&
         loom_loop_domain_proven_nonempty(
             loom_value_fact_table_lookup(analysis->fact_table,
                                          loom_loop_like_lower_bound(loop)),
             loom_value_fact_table_lookup(analysis->fact_table,
                                          loom_loop_like_upper_bound(loop)),
             loom_value_fact_table_lookup(analysis->fact_table,
                                          loom_loop_like_step(loop)));
}

static bool loom_motion_request_is_ordinary_load(
    const loom_movement_request_t* request) {
  if (!request || request->source.kind != LOOM_MOVEMENT_ENDPOINT_VIEW) {
    return false;
  }
  if (request->kind != LOOM_MOVEMENT_KIND_VIEW_LOAD &&
      request->kind != LOOM_MOVEMENT_KIND_VECTOR_LOAD) {
    return false;
  }
  return !iree_any_bit_set(request->flags,
                           LOOM_MOVEMENT_REQUEST_MASKED |
                               LOOM_MOVEMENT_REQUEST_ASYNC |
                               LOOM_MOVEMENT_REQUEST_IRREGULAR_OFFSETS);
}

static iree_status_t loom_motion_evaluate_invariant_read(
    loom_motion_analysis_t* analysis, loom_loop_like_t loop,
    const loom_op_t* candidate_op,
    loom_motion_loop_hoist_result_t* out_result) {
  bool movement_available = false;
  IREE_RETURN_IF_ERROR(
      loom_motion_analysis_ensure_movement(analysis, &movement_available));
  if (!movement_available) {
    loom_motion_loop_hoist_reject(
        out_result, LOOM_MOTION_LOOP_HOIST_REJECTION_MOVEMENT_UNAVAILABLE,
        candidate_op);
    return iree_ok_status();
  }

  loom_movement_request_t request = {0};
  loom_movement_diagnostic_t diagnostic = {0};
  bool described = false;
  IREE_RETURN_IF_ERROR(loom_movement_request_describe_op(
      &analysis->movement, candidate_op, &request, &diagnostic, &described));
  if (!described || !loom_motion_request_is_ordinary_load(&request)) {
    out_result->movement_rejection_bits = diagnostic.rejection_bits;
    loom_motion_loop_hoist_reject(
        out_result, LOOM_MOTION_LOOP_HOIST_REJECTION_MOVEMENT_UNAVAILABLE,
        candidate_op);
    return iree_ok_status();
  }
  return loom_motion_memory_evaluate_loop(analysis->memory, loop.op,
                                          &request.source, out_result);
}

iree_status_t loom_motion_subtree_evaluate_hoist_before_loop(
    loom_motion_analysis_t* analysis, loom_loop_like_t loop,
    const loom_op_t* candidate_op, bool in_entry_prefix, bool on_entry_path,
    loom_motion_loop_hoist_result_t* out_result) {
  *out_result = (loom_motion_loop_hoist_result_t){0};
  if (!analysis || !analysis->module || !loom_loop_like_isa(loop) ||
      !candidate_op || !loop.op || candidate_op == loop.op ||
      iree_any_bit_set(loop.op->flags, LOOM_OP_FLAG_DEAD)) {
    loom_motion_loop_hoist_reject(
        out_result, LOOM_MOTION_LOOP_HOIST_REJECTION_INVALID_REQUEST,
        candidate_op);
    return iree_ok_status();
  }

  if (!loom_motion_op_is_ordinary_load(analysis->module, candidate_op)) {
    const loom_trait_flags_t traits =
        loom_op_effective_traits(analysis->module, candidate_op);
    const bool preserves_fact_identity_execution =
        in_entry_prefix && candidate_op->region_count == 0 &&
        iree_any_bit_set(traits, LOOM_TRAIT_FACT_IDENTITY) &&
        !loom_traits_has_unique_identity(traits) &&
        loom_motion_loop_is_proven_nonempty(analysis, loop);
    return loom_motion_evaluate_effect_free_subtree(
        analysis, candidate_op, loop.op, preserves_fact_identity_execution,
        out_result);
  }

  loom_region_t* loop_body = loom_loop_like_body(loop);
  if (!on_entry_path || !loop_body || !candidate_op->parent_block ||
      candidate_op->parent_block->parent_region != loop_body) {
    loom_motion_loop_hoist_reject(
        out_result, LOOM_MOTION_LOOP_HOIST_REJECTION_PREDICATE_CROSSING,
        candidate_op);
    return iree_ok_status();
  }
  if (!loom_motion_loop_is_proven_nonempty(analysis, loop)) {
    loom_motion_loop_hoist_reject(
        out_result, LOOM_MOTION_LOOP_HOIST_REJECTION_LOOP_MAY_NOT_EXECUTE,
        loop.op);
    return iree_ok_status();
  }

  bool captures_available = false;
  IREE_RETURN_IF_ERROR(loom_availability_op_captures_are_available_before_op(
      &analysis->availability, candidate_op, loop.op, candidate_op,
      &captures_available));
  if (!captures_available) {
    loom_motion_loop_hoist_reject(
        out_result, LOOM_MOTION_LOOP_HOIST_REJECTION_CAPTURE_UNAVAILABLE,
        candidate_op);
    return iree_ok_status();
  }

  return loom_motion_evaluate_invariant_read(analysis, loop, candidate_op,
                                             out_result);
}

//===----------------------------------------------------------------------===//
// Guarded loop entry planning
//===----------------------------------------------------------------------===//

bool loom_motion_op_preserves_entry_execution(const loom_module_t* module,
                                              const loom_op_t* op) {
  return op->region_count == 0 && op->successor_count == 0 &&
         !iree_any_bit_set(
             loom_op_effective_traits(module, op),
             LOOM_TRAIT_TERMINATOR | LOOM_TRAIT_HINT | LOOM_TRAIT_CONVERGENT |
                 LOOM_TRAIT_OBSERVABLE_EFFECT | LOOM_TRAIT_UNIQUE_IDENTITY |
                 LOOM_TRAIT_NON_DETERMINISTIC | LOOM_TRAIT_UNKNOWN_EFFECTS |
                 LOOM_TRAIT_CALLABLE_BOUNDARY) &&
         !loom_op_requires_source_context(module, op);
}

static bool loom_motion_entry_value_is_available(
    const loom_motion_analysis_t* analysis, loom_loop_like_t loop,
    const loom_op_t* candidate, loom_value_id_t value) {
  const loom_value_ordinal_t ordinal =
      loom_local_value_domain_try_ordinal(analysis->value_domain, value);
  if (ordinal != LOOM_VALUE_ORDINAL_INVALID &&
      (analysis->planned_values[ordinal / 64] &
       (UINT64_C(1) << (ordinal % 64)))) {
    return true;
  }
  return loom_availability_value_is_available_before_op(
      &analysis->availability, candidate, loop.op, value);
}

static bool loom_motion_entry_dependencies_are_available(
    const loom_motion_analysis_t* analysis, loom_loop_like_t loop,
    const loom_op_t* candidate, loom_type_use_iterator_t* dependencies) {
  for (loom_value_id_t value = loom_type_dependencies_next(dependencies);
       value != LOOM_VALUE_ID_INVALID;
       value = loom_type_dependencies_next(dependencies)) {
    if (!loom_motion_entry_value_is_available(analysis, loop, candidate,
                                              value)) {
      return false;
    }
  }
  return true;
}

static bool loom_motion_entry_captures_are_available(
    const loom_motion_analysis_t* analysis, loom_loop_like_t loop,
    const loom_op_t* candidate) {
  const loom_value_id_t* operands = loom_op_const_operands(candidate);
  for (uint16_t i = 0; i < candidate->operand_count; ++i) {
    if (!loom_motion_entry_value_is_available(analysis, loop, candidate,
                                              operands[i])) {
      return false;
    }
  }
  const loom_value_id_t* results = loom_op_const_results(candidate);
  for (uint16_t i = 0; i < candidate->result_count; ++i) {
    loom_type_use_iterator_t dependencies;
    loom_type_dependencies_begin(&analysis->module->type_uses, results[i],
                                 &dependencies);
    if (!loom_motion_entry_dependencies_are_available(analysis, loop, candidate,
                                                      &dependencies)) {
      return false;
    }
  }
  const uint32_t* owners = loom_op_attribute_owners(candidate);
  for (uint8_t i = 0; i < candidate->attribute_count; ++i) {
    if (!owners[i]) {
      continue;
    }
    loom_type_use_iterator_t dependencies;
    loom_attribute_dependencies_begin(&analysis->module->type_uses, candidate,
                                      i, &dependencies);
    if (!loom_motion_entry_dependencies_are_available(analysis, loop, candidate,
                                                      &dependencies)) {
      return false;
    }
  }
  return true;
}

iree_status_t loom_motion_plan_loop_entry(
    loom_motion_analysis_t* analysis, loom_loop_like_t loop,
    loom_motion_loop_entry_plan_t* out_plan) {
  *out_plan = (loom_motion_loop_entry_plan_t){0};
  out_plan->requires_guard = true;
  if (loom_loop_like_has_counted_range(loop)) {
    const loom_value_id_t lower = loom_loop_like_lower_bound(loop);
    const loom_value_facts_t lower_facts =
        loom_value_fact_table_lookup(analysis->fact_table, lower);
    const loom_value_facts_t upper_facts = loom_value_fact_table_lookup(
        analysis->fact_table, loom_loop_like_upper_bound(loop));
    const loom_value_facts_t step_facts = loom_value_fact_table_lookup(
        analysis->fact_table, loom_loop_like_step(loop));
    // Pipeline tails frequently contain zero-or-one-iteration loops. Guarding
    // their reads saves no repeated execution and only grows transient IR.
    if (loom_loop_domain_proven_at_most_once(lower_facts, upper_facts,
                                             step_facts)) {
      return iree_ok_status();
    }
    out_plan->requires_guard =
        !loom_loop_domain_proven_nonempty(lower_facts, upper_facts, step_facts);
  }
  loom_block_t* body = loom_region_entry_block(loom_loop_like_body(loop));
  if (!analysis->planned_values) {
    const iree_host_size_t word_count =
        ((uint64_t)analysis->value_domain->value_count + 63) / 64;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        analysis->arena, word_count, sizeof(*analysis->planned_values),
        (void**)&analysis->planned_values));
    memset(analysis->planned_values, 0,
           word_count * sizeof(*analysis->planned_values));
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      analysis->arena, body->op_count, sizeof(*out_plan->operations),
      (void**)&out_plan->operations));

  bool has_read = false;
  iree_status_t status = iree_ok_status();
  for (loom_op_t* op = body->first_op; op && iree_status_is_ok(status);
       op = op->next_op) {
    // A nested region may not return, and a callable, convergence, or identity
    // boundary can make later execution depend on more than loop entry.
    if (!loom_motion_op_preserves_entry_execution(analysis->module, op)) {
      break;
    }
    const bool is_read = loom_motion_op_is_ordinary_load(analysis->module, op);
    if ((!is_read &&
         !loom_motion_op_can_relocate_effect_free(analysis->module, op)) ||
        !loom_motion_entry_captures_are_available(analysis, loop, op)) {
      continue;
    }
    loom_motion_loop_hoist_result_t result = {0};
    if (is_read) {
      status = loom_motion_evaluate_invariant_read(analysis, loop, op, &result);
    }
    if (!iree_status_is_ok(status) ||
        !loom_motion_loop_hoist_result_is_legal(&result)) {
      continue;
    }
    out_plan->operations[out_plan->count++] = op;
    has_read |= is_read;
    const loom_value_id_t* results = loom_op_const_results(op);
    for (uint16_t i = 0; i < op->result_count; ++i) {
      const loom_value_ordinal_t ordinal =
          loom_local_value_domain_ordinal(analysis->value_domain, results[i]);
      analysis->planned_values[ordinal / 64] |= UINT64_C(1) << (ordinal % 64);
    }
  }
  // Reset only touched values. Clearing the whole function for every loop
  // would make many small loops pay for each other's live domains.
  for (uint32_t i = 0; i < out_plan->count; ++i) {
    const loom_op_t* op = out_plan->operations[i];
    const loom_value_id_t* results = loom_op_const_results(op);
    for (uint16_t j = 0; j < op->result_count; ++j) {
      const loom_value_ordinal_t ordinal =
          loom_local_value_domain_ordinal(analysis->value_domain, results[j]);
      analysis->planned_values[ordinal / 64] &=
          ~(UINT64_C(1) << (ordinal % 64));
    }
  }
  if (!has_read) {
    out_plan->count = 0;
  }
  return status;
}
