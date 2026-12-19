// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/rewrite/fact_propagation.h"

#include <string.h>

#include "loom/ir/context.h"
#include "loom/ir/intern_table.h"
#include "loom/ir/module.h"
#include "loom/rewrite/rewriter.h"
#include "loom/util/fact_cfg.h"
#include "loom/util/fact_loop.h"
#include "loom/util/fact_loop_replay.h"
#include "loom/util/fact_observation.h"

enum loom_rewriter_fact_entry_flag_bits_e {
  // The equation has a pending entry in one inference queue.
  LOOM_REWRITER_FACT_PENDING = 1u << 0,
  // The current publication has enrolled this semantic dependency.
  LOOM_REWRITER_FACT_INVALIDATED = 1u << 1,
  // Direct inputs changed: blocks publish semantic invalidation, and structured
  // operations refresh nested facts before joining their results.
  LOOM_REWRITER_FACT_INPUTS_CHANGED = 1u << 2,
  // A dequeued summary is held by an enclosing feedback solve.
  LOOM_REWRITER_FACT_SUSPENDED = 1u << 3,
  // A dequeued summary will become ready when its descendants finish.
  LOOM_REWRITER_FACT_WAITING = 1u << 4,
  // The summary is linked into a current or suspended readiness list.
  LOOM_REWRITER_FACT_READY = 1u << 5,
  // A feedback solve owns this summary or one of its descendants.
  LOOM_REWRITER_FACT_ACTIVE = 1u << 6,
  // This publication already forwarded the owner's semantic dependencies.
  LOOM_REWRITER_FACT_INVALIDATION_PUBLISHED = 1u << 7,
};

typedef struct loom_rewriter_fact_entry_t {
  // Arena-stable operation or block identity; the queue determines its kind.
  void* owner;
  // Pending membership owned exclusively by this rewriter.
  uint8_t flags;
  // Union of the result components to refresh while the equation is pending.
  loom_value_fact_components_t components;
  // One-based structured-summary row; ordinary equations and blocks use zero.
  // Fits the existing pointer-alignment padding on 64-bit hosts.
  uint32_t summary_index;
} loom_rewriter_fact_entry_t;

typedef struct loom_rewriter_fact_summary_t {
  // Canonical membership shared with the ordinary summary queue.
  loom_rewriter_fact_entry_t* entry;
  // Nearest structured owner, maintained when the subtree moves.
  struct loom_rewriter_fact_summary_t* parent;
  // Next ready summary in the owning publication's intrusive list.
  struct loom_rewriter_fact_summary_t* next_ready;
  // Link pointing at this row, permitting constant-time completion/removal.
  struct loom_rewriter_fact_summary_t** previous_ready;
  // Pending structured descendants that must publish before this summary.
  uint32_t pending_descendants;
} loom_rewriter_fact_summary_t;

typedef struct loom_rewriter_fact_queue_t {
  // Stable membership rows retained in the rewriter's pass arena.
  loom_rewriter_fact_entry_t** values;
  // Number of populated queue slots.
  iree_host_size_t count;
  // Reusable slot capacity retained until the pass arena is released.
  iree_host_size_t capacity;
} loom_rewriter_fact_queue_t;

// Membership is separate from IR and from the optional rewrite-policy queue.
// Existing use indexes own dependencies; these rows only remember pending work.
struct loom_rewriter_pending_facts_t {
  // Pointer-keyed index of stable membership rows.
  loom_intern_table_t index;
  // Fixed-size chunks of membership rows; queues never retain movable slots.
  loom_segmented_storage_t rows;
  // Ordinary equations consumed in publication order.
  loom_rewriter_fact_queue_t operations;
  // First unconsumed ordinary equation.
  iree_host_size_t operation_head;
  // Structured summaries consumed after their ordinary input equations.
  loom_rewriter_fact_queue_t summaries;
  // Stable hierarchy rows allocated only for structured equation owners.
  loom_segmented_storage_t summary_rows;
  // Number of registered hierarchy rows in summary_rows.
  uint32_t summary_count;
  // Summaries whose last pending child completed in this publication.
  loom_rewriter_fact_summary_t* ready;
  // Queue prefix suspended while a feedback solve publishes its own work.
  iree_host_size_t summary_floor;
  // Semantic closure membership retained through the outer publication.
  loom_rewriter_fact_queue_t invalidations;
  // First unconsumed semantic dependency; consumed rows retain membership.
  iree_host_size_t invalidation_head;
  // Argument equations consumed before operation equations.
  loom_rewriter_fact_queue_t blocks;
  // An outer publication still owns the coherent observation boundary.
  bool publishing;
};

#define LOOM_REWRITER_FACT_ROWS_PER_SEGMENT 128u
// Structured owners are much sparser than ordinary equations. Small stable
// pages avoid charging a flat loop for a large hierarchy allocation.
#define LOOM_REWRITER_FACT_SUMMARIES_PER_SEGMENT 16u

static loom_rewriter_fact_entry_t* loom_rewriter_fact_entry_at(
    loom_rewriter_pending_facts_t* pending, uint32_t index) {
  loom_rewriter_fact_entry_t* rows = loom_segmented_storage_segment(
      &pending->rows, index / LOOM_REWRITER_FACT_ROWS_PER_SEGMENT);
  return &rows[index % LOOM_REWRITER_FACT_ROWS_PER_SEGMENT];
}

typedef struct loom_rewriter_fact_probe_t {
  // Owner of the canonical row index.
  loom_rewriter_pending_facts_t* pending;
  // Operation or block identity being looked up.
  const void* owner;
} loom_rewriter_fact_probe_t;

static uint32_t loom_rewriter_fact_owner_hash(const void* owner) {
  uintptr_t bits = (uintptr_t)owner >> 4;
  bits ^= bits >> 16;
  return (uint32_t)(bits * UINT32_C(0x9e3779b9));
}

static bool loom_rewriter_fact_owner_equal(const void* context,
                                           uint32_t index) {
  const loom_rewriter_fact_probe_t* probe = context;
  return loom_rewriter_fact_entry_at(probe->pending, index)->owner ==
         probe->owner;
}

static loom_rewriter_fact_entry_t* loom_rewriter_find_fact_entry(
    loom_rewriter_t* rewriter, const void* owner) {
  if (!rewriter->pending_facts) {
    return NULL;
  }
  const loom_rewriter_fact_probe_t context = {rewriter->pending_facts, owner};
  const loom_intern_probe_t probe = loom_intern_table_probe(
      &rewriter->pending_facts->index, loom_rewriter_fact_owner_hash(owner),
      loom_rewriter_fact_owner_equal, &context);
  return probe.index == UINT32_MAX ? NULL
                                   : loom_rewriter_fact_entry_at(
                                         rewriter->pending_facts, probe.index);
}

static iree_status_t loom_rewriter_get_fact_entry(
    loom_rewriter_t* rewriter, void* owner,
    loom_rewriter_fact_entry_t** out_entry) {
  loom_rewriter_pending_facts_t* pending = rewriter->pending_facts;
  if (!pending) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate(rewriter->arena, sizeof(*pending),
                                             (void**)&pending));
    memset(pending, 0, sizeof(*pending));
    IREE_RETURN_IF_ERROR(
        loom_intern_table_initialize(rewriter->arena, 0, &pending->index));
    loom_segmented_storage_initialize(LOOM_REWRITER_FACT_ROWS_PER_SEGMENT *
                                          sizeof(loom_rewriter_fact_entry_t),
                                      iree_alignof(loom_rewriter_fact_entry_t),
                                      &pending->rows);
    loom_segmented_storage_initialize(
        LOOM_REWRITER_FACT_SUMMARIES_PER_SEGMENT *
            sizeof(loom_rewriter_fact_summary_t),
        iree_alignof(loom_rewriter_fact_summary_t), &pending->summary_rows);
    rewriter->pending_facts = pending;
  }
  const uint32_t hash = loom_rewriter_fact_owner_hash(owner);
  const loom_rewriter_fact_probe_t context = {pending, owner};
  loom_intern_probe_t probe = loom_intern_table_probe(
      &pending->index, hash, loom_rewriter_fact_owner_equal, &context);
  if (probe.index != UINT32_MAX) {
    *out_entry = loom_rewriter_fact_entry_at(pending, probe.index);
    return iree_ok_status();
  }
  if (pending->index.count == UINT32_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "rewrite fact owner count exceeds index capacity");
  }
  IREE_RETURN_IF_ERROR(loom_intern_table_reserve_insert(
      rewriter->arena, &pending->index, hash, 1, &probe.slot));
  const uint32_t index = (uint32_t)pending->index.count;
  if (index / LOOM_REWRITER_FACT_ROWS_PER_SEGMENT ==
      pending->rows.segment_count) {
    void* segment = NULL;
    IREE_RETURN_IF_ERROR(loom_segmented_storage_append(
        &pending->rows, rewriter->arena, &segment));
  }
  loom_rewriter_fact_entry_t* entry =
      loom_rewriter_fact_entry_at(pending, index);
  *entry = (loom_rewriter_fact_entry_t){.owner = owner};
  loom_intern_table_insert(&pending->index, probe.slot, hash, index);
  *out_entry = entry;
  return iree_ok_status();
}

static iree_status_t loom_rewriter_append_fact_entry(
    loom_rewriter_t* rewriter, loom_rewriter_fact_queue_t* queue,
    loom_rewriter_fact_entry_t* entry) {
  if (queue->count == queue->capacity) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        rewriter->arena, queue->count, queue->count + 1, sizeof(*queue->values),
        &queue->capacity, (void**)&queue->values));
  }
  queue->values[queue->count++] = entry;
  return iree_ok_status();
}

static void loom_rewriter_clear_fact_invalidations(loom_rewriter_t* rewriter) {
  loom_rewriter_fact_queue_t* queue = &rewriter->pending_facts->invalidations;
  rewriter->published_fact_op_count +=
      rewriter->pending_facts->invalidation_head;
  for (iree_host_size_t i = 0; i < queue->count; ++i) {
    if (!(queue->values[i]->flags & LOOM_REWRITER_FACT_ACTIVE)) {
      queue->values[i]->flags &= ~(LOOM_REWRITER_FACT_INVALIDATED |
                                   LOOM_REWRITER_FACT_INVALIDATION_PUBLISHED);
    }
  }
  queue->count = 0;
  rewriter->pending_facts->invalidation_head = 0;
}

static void loom_rewriter_clear_pending_facts(loom_rewriter_t* rewriter) {
  loom_rewriter_pending_facts_t* pending = rewriter->pending_facts;
  if (!pending) {
    return;
  }
  loom_intern_table_clear(&pending->index);
  pending->operations.count = 0;
  pending->operation_head = 0;
  pending->summaries.count = 0;
  pending->summary_count = 0;
  pending->ready = NULL;
  pending->summary_floor = 0;
  pending->invalidations.count = 0;
  pending->invalidation_head = 0;
  pending->blocks.count = 0;
}

static iree_status_t loom_rewriter_publish_fact_invalidations(
    loom_rewriter_t* rewriter);

static loom_rewriter_fact_summary_t* loom_rewriter_fact_summary_at(
    loom_rewriter_pending_facts_t* pending, uint32_t index) {
  loom_rewriter_fact_summary_t* rows = loom_segmented_storage_segment(
      &pending->summary_rows, index / LOOM_REWRITER_FACT_SUMMARIES_PER_SEGMENT);
  return &rows[index % LOOM_REWRITER_FACT_SUMMARIES_PER_SEGMENT];
}

static void loom_rewriter_make_summary_ready(
    loom_rewriter_t* rewriter, loom_rewriter_fact_summary_t* summary) {
  uint8_t* flags = &summary->entry->flags;
  if (*flags & LOOM_REWRITER_FACT_ACTIVE) {
    *flags |= LOOM_REWRITER_FACT_SUSPENDED;
  } else if (summary->pending_descendants) {
    *flags |= LOOM_REWRITER_FACT_WAITING;
  } else if (!(*flags & LOOM_REWRITER_FACT_READY)) {
    *flags &= ~(LOOM_REWRITER_FACT_WAITING | LOOM_REWRITER_FACT_SUSPENDED);
    *flags |= LOOM_REWRITER_FACT_READY;
    summary->next_ready = rewriter->pending_facts->ready;
    summary->previous_ready = &rewriter->pending_facts->ready;
    if (summary->next_ready) {
      summary->next_ready->previous_ready = &summary->next_ready;
    }
    rewriter->pending_facts->ready = summary;
  }
}

static void loom_rewriter_remove_ready_summary(
    loom_rewriter_fact_summary_t* summary) {
  *summary->previous_ready = summary->next_ready;
  if (summary->next_ready) {
    summary->next_ready->previous_ready = summary->previous_ready;
  }
  summary->entry->flags &= ~LOOM_REWRITER_FACT_READY;
}

static void loom_rewriter_remove_pending_descendants(
    loom_rewriter_t* rewriter, loom_rewriter_fact_summary_t* ancestor,
    uint32_t count) {
  for (; ancestor; ancestor = ancestor->parent) {
    ancestor->pending_descendants -= count;
    if (!ancestor->pending_descendants &&
        (ancestor->entry->flags & LOOM_REWRITER_FACT_WAITING)) {
      loom_rewriter_make_summary_ready(rewriter, ancestor);
    }
  }
}

static void loom_rewriter_add_pending_descendants(
    loom_rewriter_fact_summary_t* ancestor, uint32_t count) {
  for (; ancestor; ancestor = ancestor->parent) {
    ancestor->pending_descendants += count;
  }
}

static iree_status_t loom_rewriter_get_summary(
    loom_rewriter_t* rewriter, loom_op_t* op,
    loom_rewriter_fact_summary_t** out_summary) {
  *out_summary = NULL;
  loom_rewriter_fact_summary_t* child = NULL;
  for (loom_op_t* owner = op; owner; owner = owner->parent_op) {
    if (!loom_op_vtable_has_nested_results(
            loom_op_vtable(rewriter->module, owner))) {
      continue;
    }
    loom_rewriter_fact_entry_t* entry = NULL;
    IREE_RETURN_IF_ERROR(loom_rewriter_get_fact_entry(rewriter, owner, &entry));
    loom_rewriter_pending_facts_t* pending = rewriter->pending_facts;
    if (entry->summary_index) {
      loom_rewriter_fact_summary_t* summary =
          loom_rewriter_fact_summary_at(pending, entry->summary_index - 1);
      if (child) {
        child->parent = summary;
      } else {
        *out_summary = summary;
      }
      break;
    }
    if (pending->summary_count == UINT32_MAX) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "rewrite summary count exceeds index capacity");
    }
    const uint32_t index = pending->summary_count;
    if (index / LOOM_REWRITER_FACT_SUMMARIES_PER_SEGMENT ==
        pending->summary_rows.segment_count) {
      void* segment = NULL;
      IREE_RETURN_IF_ERROR(loom_segmented_storage_append(
          &pending->summary_rows, rewriter->arena, &segment));
    }
    loom_rewriter_fact_summary_t* summary =
        loom_rewriter_fact_summary_at(pending, index);
    *summary = (loom_rewriter_fact_summary_t){.entry = entry};
    entry->summary_index = ++pending->summary_count;
    if (child) {
      child->parent = summary;
    } else {
      *out_summary = summary;
    }
    child = summary;
  }
  return iree_ok_status();
}

iree_status_t loom_rewriter_refresh_fact_summary_parent(
    loom_rewriter_t* rewriter, loom_op_t* op) {
  loom_rewriter_fact_entry_t* entry =
      loom_rewriter_find_fact_entry(rewriter, op);
  if (!entry || !entry->summary_index) {
    return iree_ok_status();
  }
  loom_rewriter_fact_summary_t* summary = loom_rewriter_fact_summary_at(
      rewriter->pending_facts, entry->summary_index - 1);
  loom_rewriter_fact_summary_t* parent = NULL;
  IREE_RETURN_IF_ERROR(
      loom_rewriter_get_summary(rewriter, op->parent_op, &parent));
  if (summary->parent != parent) {
    const uint32_t count = summary->pending_descendants +
                           ((entry->flags & LOOM_REWRITER_FACT_PENDING) != 0);
    loom_rewriter_remove_pending_descendants(rewriter, summary->parent, count);
    summary->parent = parent;
    loom_rewriter_add_pending_descendants(parent, count);
  }
  return iree_ok_status();
}

static void loom_rewriter_consume_pending_fact(
    loom_rewriter_t* rewriter, loom_rewriter_fact_entry_t* entry) {
  if ((entry->flags & LOOM_REWRITER_FACT_PENDING) && entry->summary_index) {
    loom_rewriter_fact_summary_t* summary = loom_rewriter_fact_summary_at(
        rewriter->pending_facts, entry->summary_index - 1);
    if (entry->flags & LOOM_REWRITER_FACT_READY) {
      loom_rewriter_remove_ready_summary(summary);
    }
    loom_rewriter_remove_pending_descendants(rewriter, summary->parent, 1);
  }
  entry->flags &=
      ~(LOOM_REWRITER_FACT_PENDING | LOOM_REWRITER_FACT_INPUTS_CHANGED |
        LOOM_REWRITER_FACT_WAITING);
}

// A transitive semantic edit can change an equation that reads through an
// operand (e.g. the comparison behind a select) without changing that
// operand's published facts. Only operand-based inference can wait for a
// changed publication. Per-execution agreement also observes IR placement.
static loom_value_fact_components_t loom_rewriter_affected_fact_components(
    const loom_rewriter_t* rewriter, const loom_op_t* op,
    loom_value_fact_components_t inputs) {
  if (inputs == LOOM_VALUE_FACT_COMPONENT_ALL || op->region_count ||
      loom_traits_are_fact_identity(op->traits)) {
    return LOOM_VALUE_FACT_COMPONENT_ALL;
  }
  const loom_value_fact_table_t* table = rewriter->fact_table;
  if (!(inputs & LOOM_VALUE_FACT_COMPONENT_INFERRED) &&
      (table->definition_distributions || table->replay.reads ||
       !loom_value_fact_table_infers_from_operands(
           table, loom_op_vtable(rewriter->module, op)))) {
    inputs |= LOOM_VALUE_FACT_COMPONENT_INFERRED;
  }
  return inputs;
}

static iree_status_t loom_rewriter_add_changed_fact_equation(
    loom_rewriter_t* rewriter, loom_op_t* op,
    loom_rewriter_user_change_flags_t flags, bool inputs_changed,
    loom_value_fact_components_t components) {
  IREE_RETURN_IF_ERROR(loom_rewriter_revisit_user(rewriter, op, flags));
  if (!rewriter->fact_table || (op->flags & LOOM_OP_FLAG_DEAD)) {
    return iree_ok_status();
  }
#ifndef NDEBUG
  loom_value_fact_table_invalidate_observations(rewriter->fact_table);
#endif
  loom_rewriter_fact_entry_t* entry = NULL;
  IREE_RETURN_IF_ERROR(loom_rewriter_get_fact_entry(rewriter, op, &entry));
  if (op->region_count && inputs_changed) {
    entry->flags |= LOOM_REWRITER_FACT_INPUTS_CHANGED;
  }
  // An equation already awaiting evaluation can still acquire a semantic
  // change that must propagate even when its numeric facts stay the same.
  if (iree_any_bit_set(flags, LOOM_REWRITER_USER_CHANGE_FLAG_REPLACED |
                                  LOOM_REWRITER_USER_CHANGE_FLAG_SEMANTIC) &&
      !(entry->flags & LOOM_REWRITER_FACT_INVALIDATED)) {
    IREE_RETURN_IF_ERROR(loom_rewriter_append_fact_entry(
        rewriter, &rewriter->pending_facts->invalidations, entry));
    entry->flags |= LOOM_REWRITER_FACT_INVALIDATED;
  }
  components = loom_rewriter_affected_fact_components(rewriter, op, components);
  if (!components) {
    return iree_ok_status();
  }
  if (entry->flags & LOOM_REWRITER_FACT_PENDING) {
    entry->components |= components;
    return iree_ok_status();
  }
  entry->components = components;
  const bool summary =
      op->region_count &&
      loom_op_vtable_has_nested_results(loom_op_vtable(rewriter->module, op));
  if (summary) {
    loom_rewriter_fact_summary_t* summary_entry = NULL;
    IREE_RETURN_IF_ERROR(
        loom_rewriter_get_summary(rewriter, op, &summary_entry));
    loom_rewriter_add_pending_descendants(summary_entry->parent, 1);
  }
  if (!(entry->flags & LOOM_REWRITER_FACT_READY)) {
    IREE_RETURN_IF_ERROR(loom_rewriter_append_fact_entry(
        rewriter,
        summary ? &rewriter->pending_facts->summaries
                : &rewriter->pending_facts->operations,
        entry));
  }
  entry->flags |= LOOM_REWRITER_FACT_PENDING;
  return iree_ok_status();
}

iree_status_t loom_rewriter_add_fact_user_to_worklist(loom_rewriter_t* rewriter,
                                                      loom_op_t* op) {
  return loom_rewriter_add_changed_fact_equation(rewriter, op, /*flags=*/0,
                                                 /*inputs_changed=*/true,
                                                 LOOM_VALUE_FACT_COMPONENT_ALL);
}

// Condition-region equations contribute relational transfer facts even when
// their scalar result range remains unchanged. Publish the structured owner
// directly so an ambient bound change cannot leave a stale loop induction.
static iree_status_t loom_rewriter_add_condition_region_summary(
    loom_rewriter_t* rewriter, loom_op_t* op) {
  loom_op_t* child = op;
  for (loom_op_t* parent = op->parent_op; parent;
       child = parent, parent = parent->parent_op) {
    const loom_loop_like_t loop = loom_loop_like_cast(rewriter->module, parent);
    loom_region_t* condition = loom_loop_like_condition_region(loop);
    if (condition && child->parent_block->parent_region == condition) {
      const loom_rewriter_fact_entry_t* entry =
          loom_rewriter_find_fact_entry(rewriter, parent);
      if (entry && (entry->flags & LOOM_REWRITER_FACT_ACTIVE)) {
        continue;
      }
      IREE_RETURN_IF_ERROR(loom_rewriter_add_changed_fact_equation(
          rewriter, parent, LOOM_REWRITER_USER_CHANGE_FLAG_SEMANTIC,
          /*inputs_changed=*/true, LOOM_VALUE_FACT_COMPONENT_ALL));
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_rewriter_schedule_fact_user(
    loom_rewriter_t* rewriter, loom_op_t* op,
    loom_rewriter_user_change_flags_t flags,
    loom_value_fact_components_t components) {
  IREE_RETURN_IF_ERROR(loom_rewriter_add_changed_fact_equation(
      rewriter, op, flags, /*inputs_changed=*/true, components));
  return loom_rewriter_add_condition_region_summary(rewriter, op);
}

iree_status_t loom_rewriter_add_changed_fact_user(
    loom_rewriter_t* rewriter, loom_op_t* op,
    loom_rewriter_user_change_flags_t flags) {
  return loom_rewriter_schedule_fact_user(rewriter, op, flags,
                                          LOOM_VALUE_FACT_COMPONENT_ALL);
}

iree_status_t loom_rewriter_add_fact_block(loom_rewriter_t* rewriter,
                                           loom_block_t* block) {
#ifndef NDEBUG
  loom_value_fact_table_invalidate_observations(rewriter->fact_table);
#endif
  loom_rewriter_fact_entry_t* entry = NULL;
  IREE_RETURN_IF_ERROR(loom_rewriter_get_fact_entry(rewriter, block, &entry));
  if (!(entry->flags & LOOM_REWRITER_FACT_PENDING)) {
    IREE_RETURN_IF_ERROR(loom_rewriter_append_fact_entry(
        rewriter, &rewriter->pending_facts->blocks, entry));
  }
  entry->flags |=
      LOOM_REWRITER_FACT_PENDING | LOOM_REWRITER_FACT_INPUTS_CHANGED;
  return iree_ok_status();
}

iree_status_t loom_rewriter_relocate_fact_block(loom_rewriter_t* rewriter,
                                                loom_block_t* source,
                                                loom_block_t* target) {
  loom_rewriter_fact_entry_t* entry =
      loom_rewriter_find_fact_entry(rewriter, source);
  if (entry && (entry->flags & LOOM_REWRITER_FACT_PENDING)) {
    IREE_RETURN_IF_ERROR(loom_rewriter_add_fact_block(rewriter, target));
    entry->flags = 0;
  }
  return iree_ok_status();
}

bool loom_rewriter_nested_region_summary_is_ready(
    const loom_op_t* op, const loom_op_vtable_t* vtable) {
  if (!loom_op_vtable_has_nested_results(vtable)) {
    return true;
  }
  for (uint8_t i = 0; i < op->region_count; ++i) {
    const loom_region_t* region = loom_op_regions(op)[i];
    if (!region) {
      const loom_region_descriptor_t* descriptor =
          loom_op_vtable_region_descriptor(vtable, i);
      if (!iree_any_bit_set(descriptor->flags, LOOM_REGION_OPTIONAL)) {
        return false;
      }
      continue;
    }
    if (!loom_single_block_region_is_terminated(region)) {
      return false;
    }
  }
  return true;
}

// Recomputes direct result facts. Callers own result-user and parent-summary
// scheduling because semantic mutations can matter even when direct facts
// remain equal.
iree_status_t loom_rewriter_recompute_op_facts(loom_rewriter_t* rewriter,
                                               loom_op_t* op) {
  if (!rewriter->fact_table) {
    return iree_ok_status();
  }

  bool facts_changed = false;
  IREE_RETURN_IF_ERROR(loom_value_fact_table_compute_op_and_report(
      rewriter->fact_table, rewriter->module, op, &facts_changed));
  if (!facts_changed) {
    return iree_ok_status();
  }

  rewriter->flags |= LOOM_REWRITER_FLAG_FACTS_CHANGED;
  return iree_ok_status();
}

// Region owners publish inherited context before their children are built or
// revisited. Cyclic summaries refresh it again when control facts change.
iree_status_t loom_rewriter_seed_nested_execution_facts(
    loom_rewriter_t* rewriter, loom_op_t* op) {
  if (!rewriter->fact_table || !op->region_count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_value_fact_table_seed_nested_target_scopes(
      rewriter->fact_table, rewriter->module, op));
  const loom_value_facts_t scope = loom_value_fact_table_block_temporal_scope(
      rewriter->fact_table, op->parent_block);
  const bool may_repeat =
      loom_loop_like_isa(loom_loop_like_cast(rewriter->module, op)) ||
      loom_value_fact_table_block_may_repeat(rewriter->fact_table,
                                             op->parent_block);
  const loom_region_branch_t branch =
      loom_region_branch_cast(rewriter->module, op);
  loom_region_t** regions = loom_op_regions(op);
  for (uint8_t i = 0; i < op->region_count; ++i) {
    if (regions[i]) {
      IREE_RETURN_IF_ERROR(loom_value_fact_table_set_region_temporal_scope(
          rewriter->fact_table, regions[i], op, scope, may_repeat));
      IREE_RETURN_IF_ERROR(loom_value_fact_table_set_region_branch_truth(
          rewriter->fact_table, regions[i],
          loom_region_branch_region_truth(branch, i)));
      if (regions[i]->block_count) {
        IREE_RETURN_IF_ERROR(loom_value_fact_table_seed_loop_iv_arg(
            rewriter->fact_table, rewriter->module,
            loom_region_entry_block(regions[i]), op));
      }
    }
  }
  return iree_ok_status();
}

static void loom_rewriter_on_summary_computed(void* user_data,
                                              const loom_op_t* op) {
  loom_rewriter_t* rewriter = user_data;
  loom_rewriter_fact_entry_t* entry =
      loom_rewriter_find_fact_entry(rewriter, op);
  if (entry && !((entry->flags & LOOM_REWRITER_FACT_ACTIVE) &&
                 (entry->flags & LOOM_REWRITER_FACT_INPUTS_CHANGED))) {
    loom_rewriter_consume_pending_fact(rewriter, entry);
  }
}

// Attachment runs at rewriter lifetime boundaries. Keep its lifecycle work
// out of line instead of duplicating it throughout transform callers.
IREE_ATTRIBUTE_NOINLINE void loom_rewriter_attach_value_facts(
    loom_rewriter_t* rewriter, loom_value_fact_table_t* facts) {
  IREE_ASSERT(!facts || !facts->has_conditioned_results);
  loom_rewriter_clear_pending_facts(rewriter);
  if (rewriter->fact_table) {
    rewriter->fact_table->summary_computed.fn = NULL;
    rewriter->fact_table->summary_computed.user_data = NULL;
  }
  rewriter->fact_table = facts;
  if (facts) {
    facts->summary_computed.fn = loom_rewriter_on_summary_computed;
    facts->summary_computed.user_data = rewriter;
  }
}

static iree_status_t loom_rewriter_cfg_argument_changed(
    void* user_data, loom_value_id_t value_id) {
  loom_rewriter_t* rewriter = user_data;
  rewriter->flags |= LOOM_REWRITER_FLAG_FACTS_CHANGED;
  return loom_rewriter_add_users_to_worklist(rewriter, value_id, /*flags=*/0);
}

static iree_status_t loom_rewriter_publish_cfg_control_changes(
    loom_rewriter_t* rewriter, const loom_value_fact_cfg_region_t* structure) {
  uint16_t block_index = 0;
  while (loom_value_fact_control_take_changed_block(structure->control,
                                                    &block_index)) {
    loom_op_t* terminator = structure->graph.blocks[block_index].block->last_op;
    if (!terminator || !terminator->successor_count) {
      continue;
    }
    IREE_RETURN_IF_ERROR(
        loom_rewriter_add_fact_user_to_worklist(rewriter, terminator));
    IREE_RETURN_IF_ERROR(
        loom_rewriter_add_summary_ops_to_worklist(rewriter, terminator));
  }
  return iree_ok_status();
}

static iree_status_t loom_rewriter_update_cfg_block_facts(
    loom_rewriter_t* rewriter, const loom_value_fact_cfg_region_t* structure,
    uint16_t block_index) {
  if (structure->control_flow.components.count != 0 &&
      loom_cfg_graph_block_is_reachable(&structure->graph, block_index)) {
    const loom_scc_t* component =
        &structure->control_flow.components
             .values[structure->graph.blocks[block_index].component];
    if (component->is_cycle) {
      iree_arena_allocator_t scratch_arena;
      iree_arena_initialize(rewriter->arena->block_pool, &scratch_arena);
      iree_status_t status = loom_value_fact_table_recompute_cfg_component(
          rewriter->fact_table, rewriter->module, structure, component,
          &scratch_arena, loom_rewriter_cfg_argument_changed, rewriter);
      iree_arena_deinitialize(&scratch_arena);
      if (iree_status_is_ok(status)) {
        status = loom_rewriter_publish_cfg_control_changes(rewriter, structure);
      }
      iree_bitmap_reset(structure->control_flow.dirty,
                        structure->graph.blocks[block_index].component);
      return status;
    }
  }
  if (loom_cfg_graph_block_is_reachable(&structure->graph, block_index)) {
    iree_bitmap_reset(structure->control_flow.dirty,
                      structure->graph.blocks[block_index].component);
  }
  return loom_value_fact_table_update_cfg_block_args(
      rewriter->fact_table, rewriter->module, structure, block_index,
      loom_rewriter_cfg_argument_changed, rewriter);
}

static iree_status_t loom_rewriter_update_block_facts(loom_rewriter_t* rewriter,
                                                      loom_block_t* block) {
  if (!block->parent_region) {
    return iree_ok_status();
  }
  loom_op_t* parent = loom_value_fact_table_region_parent(rewriter->fact_table,
                                                          block->parent_region);
  if (parent && (parent->flags & LOOM_OP_FLAG_DEAD)) {
    return iree_ok_status();
  }
  const loom_value_fact_cfg_region_t* structure =
      loom_value_fact_table_lookup_cfg_region(rewriter->fact_table,
                                              block->parent_region);
  if (structure && block->region_index != 0) {
    const iree_host_size_t component =
        structure->graph.blocks[block->region_index].component;
    if (iree_bitmap_test(structure->control_flow.dirty, component)) {
      return loom_rewriter_update_cfg_block_facts(rewriter, structure,
                                                  block->region_index);
    }
    return iree_ok_status();
  }
  if (parent && loom_op_vtable_has_nested_results(
                    loom_op_vtable(rewriter->module, parent))) {
    return loom_rewriter_add_fact_user_to_worklist(rewriter, parent);
  }
  IREE_RETURN_IF_ERROR(loom_value_fact_table_refresh_entry_args(
      rewriter->fact_table, rewriter->module, block, parent));
  for (uint16_t i = 0; i < block->arg_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_rewriter_add_users_to_worklist(
        rewriter, loom_block_arg_id(block, i), 0));
  }
  return iree_ok_status();
}

// Compare retained edge identities and reachability, not the mutable fields of
// their IR terminators. Operand edits are separately scheduled by the rewriter.
static bool loom_rewriter_cfg_predecessors_equal(
    const loom_value_fact_cfg_region_t* old_structure, uint16_t old_index,
    const loom_value_fact_cfg_region_t* new_structure, uint16_t new_index) {
  const loom_cfg_graph_t* old_graph = &old_structure->graph;
  const loom_cfg_graph_t* new_graph = &new_structure->graph;
  loom_cfg_edge_index_span_t old_edges =
      loom_cfg_graph_predecessor_edges(old_graph, old_index);
  loom_cfg_edge_index_span_t new_edges =
      loom_cfg_graph_predecessor_edges(new_graph, new_index);
  iree_host_size_t old_position = 0;
  iree_host_size_t new_position = 0;
  while (true) {
    while (old_position < old_edges.count &&
           !old_graph
                ->blocks[old_graph->edges[old_edges.values[old_position]]
                             .source_block_index]
                .reachable) {
      ++old_position;
    }
    while (new_position < new_edges.count &&
           !new_graph
                ->blocks[new_graph->edges[new_edges.values[new_position]]
                             .source_block_index]
                .reachable) {
      ++new_position;
    }
    if (old_position == old_edges.count || new_position == new_edges.count) {
      return old_position == old_edges.count && new_position == new_edges.count;
    }
    const loom_cfg_edge_info_t* old_edge =
        &old_graph->edges[old_edges.values[old_position++]];
    const loom_cfg_edge_info_t* new_edge =
        &new_graph->edges[new_edges.values[new_position++]];
    if (old_edge->terminator != new_edge->terminator ||
        old_edge->successor_index != new_edge->successor_index ||
        old_edge->selector_value_id != new_edge->selector_value_id ||
        old_graph->blocks[old_edge->source_block_index].block !=
            new_graph->blocks[new_edge->source_block_index].block ||
        loom_value_fact_control_execution(old_structure->control,
                                          old_edge->source_block_index)
                .flags !=
            loom_value_fact_control_execution(new_structure->control,
                                              new_edge->source_block_index)
                .flags) {
      return false;
    }
  }
}

static iree_status_t loom_rewriter_refresh_cfg_block_facts(
    loom_rewriter_t* rewriter,
    const loom_value_fact_cfg_region_t* old_structure,
    const loom_value_fact_cfg_region_t* structure,
    iree_arena_allocator_t* arena) {
  iree_host_size_t* old_indices = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(arena, structure->graph.block_count,
                                sizeof(*old_indices), (void**)&old_indices));
  memset(old_indices, 0xFF,
         structure->graph.block_count * sizeof(*old_indices));
  if (old_structure) {
    for (iree_host_size_t i = 0; i < old_structure->graph.block_count; ++i) {
      iree_host_size_t new_index = loom_cfg_graph_block_index(
          &structure->graph, old_structure->graph.blocks[i].block);
      if (new_index != IREE_HOST_SIZE_MAX) {
        old_indices[new_index] = i;
      }
    }
  }
  bool* updated_components = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, structure->control_flow.components.count,
      sizeof(*updated_components), (void**)&updated_components));
  memset(
      updated_components, 0,
      structure->control_flow.components.count * sizeof(*updated_components));
  for (uint16_t i = 0; i < structure->graph.block_count; ++i) {
    if (!structure->graph.blocks[i].reachable) {
      continue;
    }
    if (!structure->graph.blocks[i].component_is_cyclic &&
        old_indices[i] != IREE_HOST_SIZE_MAX &&
        old_structure->graph.blocks[old_indices[i]].component_is_cyclic) {
      // Breaking a cycle removes a temporal constraint without necessarily
      // changing any block argument. Refresh direct and nested observers.
      loom_op_t* op = NULL;
      loom_block_for_each_op((loom_block_t*)structure->graph.blocks[i].block,
                             op) {
        IREE_RETURN_IF_ERROR(loom_rewriter_record_subtree(rewriter, op));
      }
    }
    if (structure->control_flow.components.count) {
      iree_host_size_t component_index = structure->graph.blocks[i].component;
      const loom_scc_t* component =
          &structure->control_flow.components.values[component_index];
      if (component->is_cycle) {
        if (updated_components[component_index]) {
          continue;
        }
        bool was_dirty =
            iree_bitmap_test(structure->control_flow.dirty, component_index);
        if (old_indices[i] != IREE_HOST_SIZE_MAX &&
            old_structure->control_flow.components.count &&
            old_structure->graph.blocks[old_indices[i]].reachable) {
          was_dirty |= iree_bitmap_test(
              old_structure->control_flow.dirty,
              old_structure->graph.blocks[old_indices[i]].component);
        }
        if (!was_dirty && old_indices[i] != IREE_HOST_SIZE_MAX &&
            loom_rewriter_cfg_predecessors_equal(old_structure, old_indices[i],
                                                 structure, i)) {
          continue;
        }
        updated_components[component_index] = true;
      }
    }
    IREE_RETURN_IF_ERROR(
        loom_rewriter_update_cfg_block_facts(rewriter, structure, i));
  }
  return loom_rewriter_publish_cfg_control_changes(rewriter, structure);
}

iree_status_t loom_rewriter_refresh_cfg_facts(loom_rewriter_t* rewriter,
                                              loom_region_t* region) {
  if (!rewriter->fact_table) {
    return iree_ok_status();
  }
  const loom_value_fact_cfg_region_t* old_structure =
      loom_value_fact_table_lookup_cfg_region(rewriter->fact_table, region);
  IREE_ASSERT(rewriter->fact_table->regions.storage_flags &
              LOOM_VALUE_FACT_REGION_STORAGE_FLAG_RECLAIM_CFG);
  iree_arena_allocator_t scratch;
  iree_arena_initialize(rewriter->arena->block_pool, &scratch);
  loom_value_fact_cfg_region_t* structure = NULL;
  iree_status_t status = loom_value_fact_table_create_cfg_region(
      rewriter->fact_table, rewriter->module, region, &scratch, &structure);
  iree_arena_reset(&scratch);
  if (iree_status_is_ok(status)) {
    status = loom_value_fact_table_set_cfg_region(
        rewriter->fact_table, rewriter->module, region, structure);
  }
  if (iree_status_is_ok(status)) {
    // Initial selector seeding participates in predecessor comparison; only
    // subsequent control changes enter the incremental worklist.
    uint16_t initialized_block = 0;
    while (loom_value_fact_control_take_changed_block(structure->control,
                                                      &initialized_block)) {
    }
    status = loom_rewriter_publish_fact_invalidations(rewriter);
    if (iree_status_is_ok(status)) {
      status = loom_rewriter_refresh_cfg_block_facts(rewriter, old_structure,
                                                     structure, &scratch);
    }
    loom_value_fact_table_release_cfg_region(rewriter->fact_table,
                                             old_structure);
  } else {
    loom_value_fact_table_release_cfg_region(rewriter->fact_table, structure);
  }
  iree_arena_deinitialize(&scratch);
  return status;
}

iree_status_t loom_rewriter_update_successor_facts(loom_rewriter_t* rewriter,
                                                   loom_op_t* op) {
  if (!op->successor_count) {
    return iree_ok_status();
  }
  const loom_value_fact_cfg_region_t* structure = NULL;
  IREE_RETURN_IF_ERROR(loom_value_fact_table_get_or_build_cfg_region(
      rewriter->fact_table, rewriter->module, op->parent_block->parent_region,
      &structure));
  loom_value_fact_cfg_update_control(rewriter->fact_table, structure,
                                     op->parent_block->region_index);
  IREE_RETURN_IF_ERROR(
      loom_rewriter_publish_cfg_control_changes(rewriter, structure));
  const uint16_t block_index = op->parent_block->region_index;
  if (structure->graph.blocks[block_index].component_is_cyclic) {
    const iree_host_size_t component_index =
        structure->graph.blocks[block_index].component;
    if (structure->control_flow.anchors[component_index] == op &&
        iree_bitmap_test(structure->control_flow.dirty, component_index)) {
      IREE_RETURN_IF_ERROR(loom_rewriter_update_cfg_block_facts(
          rewriter, structure, block_index));
    }
  }
  if (op->successor_count != 1) {
    return iree_ok_status();
  }
  loom_block_t* successor = loom_op_successors(op)[0];
  if (!successor->arg_count) {
    return iree_ok_status();
  }
  const loom_cfg_block_info_t* successor_info =
      &structure->graph.blocks[successor->region_index];
  if (!successor_info->reachable ||
      !iree_bitmap_test(structure->control_flow.dirty,
                        successor_info->component)) {
    return iree_ok_status();
  }
  return loom_rewriter_update_cfg_block_facts(rewriter, structure,
                                              successor->region_index);
}

iree_status_t loom_rewriter_enable_region_analysis(
    loom_rewriter_t* rewriter, loom_func_like_t function, loom_region_t* region,
    loom_op_t* parent_op, loom_value_fact_table_t* facts) {
  loom_rewriter_attach_value_facts(rewriter, facts);
  return loom_value_fact_table_compute_region(
      rewriter->fact_table, rewriter->module, function, region, parent_op);
}

iree_status_t loom_rewriter_enable_analysis(loom_rewriter_t* rewriter,
                                            loom_func_like_t function,
                                            loom_value_fact_table_t* facts) {
  return loom_rewriter_enable_region_analysis(
      rewriter, function, loom_func_like_body(function), function.op, facts);
}

static iree_status_t loom_rewriter_add_cfg_summary_to_worklist(
    loom_rewriter_t* rewriter, const loom_block_t* block,
    bool arguments_changed) {
  if (!rewriter->fact_table || !block || !block->parent_region) {
    return iree_ok_status();
  }
  const loom_value_fact_cfg_region_t* structure =
      loom_value_fact_table_lookup_cfg_region(rewriter->fact_table,
                                              block->parent_region);
  if (!structure) {
    return iree_ok_status();
  }
  iree_host_size_t block_index =
      loom_cfg_graph_block_index(&structure->graph, block);
  if (block_index == IREE_HOST_SIZE_MAX ||
      !structure->graph.blocks[block_index].reachable) {
    return iree_ok_status();
  }
  iree_host_size_t component_index =
      structure->graph.blocks[block_index].component;
  if (!structure->graph.blocks[block_index].component_is_cyclic) {
    // Incoming terminators are already queued by the mutation or control
    // publication. Their first visit rejoins all inputs; the rest reuse it.
    if (arguments_changed && block->arg_count) {
      iree_bitmap_set(structure->control_flow.dirty, component_index);
    }
    return iree_ok_status();
  }
  loom_op_t* anchor = structure->control_flow.anchors[component_index];
  if (anchor) {
    iree_bitmap_set(structure->control_flow.dirty, component_index);
    IREE_RETURN_IF_ERROR(
        loom_rewriter_add_fact_user_to_worklist(rewriter, anchor));
  }
  return iree_ok_status();
}

// Branch operand identities define the forwarding graph independently of the
// facts carried by those operands. Structural CFG edits publish a new snapshot;
// payload edits only invalidate this successor's retained partition.
void loom_rewriter_invalidate_cfg_forwarding(loom_rewriter_t* rewriter,
                                             const loom_op_t* op) {
  if (!rewriter->fact_table || op->successor_count != 1) {
    return;
  }
  const loom_block_t* successor = loom_op_successors(op)[0];
  if (!successor->arg_count) {
    return;
  }
  const loom_value_fact_cfg_region_t* structure =
      loom_value_fact_table_lookup_cfg_region(rewriter->fact_table,
                                              successor->parent_region);
  if (!structure || !structure->control_flow.components.count) {
    return;
  }
  iree_host_size_t block_index =
      loom_cfg_graph_block_index(&structure->graph, successor);
  if (block_index == IREE_HOST_SIZE_MAX ||
      !structure->graph.blocks[block_index].component_is_cyclic) {
    return;
  }
  structure->control_flow
      .forwarding[structure->graph.blocks[block_index].component]
      .dirty = true;
}

// Body edits can enable a parent rewrite without changing its value equations.
// A terminator changes its owning summary. Further fact dependencies flow
// through that summary's indexed result users, not lexical containment.
iree_status_t loom_rewriter_add_parent_summary_ops_to_worklist(
    loom_rewriter_t* rewriter, loom_op_t* op) {
  if (!rewriter->worklist_chunk && !rewriter->fact_table) {
    return iree_ok_status();
  }
  bool changes_summary =
      op && iree_any_bit_set(op->traits, LOOM_TRAIT_TERMINATOR);
  if (!changes_summary && !rewriter->worklist_chunk) {
    return iree_ok_status();
  }
  bool has_cfg_facts =
      rewriter->fact_table && rewriter->fact_table->regions.cfg_count;
  for (loom_op_t* parent = op ? op->parent_op : NULL; parent;
       parent = parent->parent_op) {
    const loom_op_vtable_t* vtable = loom_op_vtable(rewriter->module, parent);
    if (loom_op_vtable_has_nested_results(vtable)) {
      // A counted body without carried state has no feedback/result summary.
      // Direct range or execution-scope updates still refresh its whole body.
      const bool independent_counted_body =
          changes_summary && vtable->loop_like && !parent->result_count &&
          vtable->loop_like->condition_region_index == LOOM_REGION_INDEX_NONE;
      if (!independent_counted_body) {
        // Resultless local yields have no outward equation. Direct selector
        // edits still queue the owner and refresh its nested execution facts.
        if (changes_summary && (vtable->loop_like || parent->result_count)) {
          // Close semantic dependencies before solving, including feedback
          // owners whose current numeric facts stay equal. A changed yield does
          // not change its owner's inputs or nested execution context.
          IREE_RETURN_IF_ERROR(loom_rewriter_add_changed_fact_equation(
              rewriter, parent, LOOM_REWRITER_USER_CHANGE_FLAG_SEMANTIC,
              /*inputs_changed=*/false, LOOM_VALUE_FACT_COMPONENT_ALL));
        } else {
          IREE_RETURN_IF_ERROR(loom_rewriter_add_to_worklist(rewriter, parent));
        }
      }
      // The nearest owner consumes the terminator's equation. Ancestors still
      // receive rewrite-policy notifications for structural patterns.
      changes_summary = false;
      if (!rewriter->worklist_chunk) {
        break;
      }
    } else if (changes_summary && has_cfg_facts) {
      // A structured owner publishes outward through its result users. Only
      // nonsummary region owners forward a child terminator directly to CFG;
      // queuing it past a loop summary can reenter the active feedback solve.
      IREE_RETURN_IF_ERROR(loom_rewriter_add_cfg_summary_to_worklist(
          rewriter, parent->parent_block, /*arguments_changed=*/false));
    }
  }
  return iree_ok_status();
}

iree_status_t loom_rewriter_add_summary_ops_to_worklist(
    loom_rewriter_t* rewriter, loom_op_t* op) {
  if (op && rewriter->fact_table && rewriter->fact_table->regions.cfg_count) {
    // Terminators own local forwarding and control equations. Ordinary
    // operations publish through their value users and enclosing summaries.
    if (iree_any_bit_set(op->traits, LOOM_TRAIT_TERMINATOR)) {
      IREE_RETURN_IF_ERROR(loom_rewriter_add_cfg_summary_to_worklist(
          rewriter, op->parent_block, /*arguments_changed=*/false));
    }
    for (uint8_t i = 0; i < op->successor_count; ++i) {
      IREE_RETURN_IF_ERROR(loom_rewriter_add_cfg_summary_to_worklist(
          rewriter, loom_op_successors(op)[i], /*arguments_changed=*/true));
    }
  }
  return loom_rewriter_add_parent_summary_ops_to_worklist(rewriter, op);
}

// Attribute membership includes TYPE and predicate dependencies even when the
// provider is absent from the owner's ordinary operands.
static iree_status_t loom_rewriter_add_attribute_users_to_worklist(
    loom_rewriter_t* rewriter, loom_value_id_t value_id,
    loom_rewriter_user_change_flags_t flags) {
  loom_type_use_iterator_t users;
  loom_attribute_users_begin(&rewriter->module->type_uses, value_id, &users);
  for (loom_attribute_user_t user = loom_attribute_users_next(&users); user.op;
       user = loom_attribute_users_next(&users)) {
    IREE_RETURN_IF_ERROR(
        loom_rewriter_add_changed_fact_user(rewriter, user.op, flags));
    IREE_RETURN_IF_ERROR(
        loom_rewriter_add_summary_ops_to_worklist(rewriter, user.op));
  }
  return iree_ok_status();
}

// Only explicit operand uses inherit the component change. A predicate or
// dependent type can change the equation itself and requires both components.
static iree_status_t loom_rewriter_schedule_value_users(
    loom_rewriter_t* rewriter, loom_value_id_t value_id,
    loom_rewriter_user_change_flags_t flags,
    loom_value_fact_components_t components) {
  if (!rewriter->worklist_chunk && !rewriter->fact_table) {
    return iree_ok_status();
  }
  loom_value_t* value = loom_module_value(rewriter->module, value_id);
  const loom_use_t* uses = loom_value_uses(value);
  for (uint32_t i = 0; i < value->use_count; ++i) {
    loom_op_t* user_op = loom_use_user_op(uses[i]);
    if (iree_any_bit_set(flags, LOOM_REWRITER_USER_CHANGE_FLAG_REPLACED)) {
      loom_rewriter_invalidate_cfg_forwarding(rewriter, user_op);
    }
    IREE_RETURN_IF_ERROR(
        loom_rewriter_schedule_fact_user(rewriter, user_op, flags, components));
    IREE_RETURN_IF_ERROR(
        loom_rewriter_add_summary_ops_to_worklist(rewriter, user_op));
  }
  IREE_RETURN_IF_ERROR(
      loom_rewriter_add_attribute_users_to_worklist(rewriter, value_id, flags));
  loom_type_use_iterator_t type_users;
  loom_module_value_type_users(rewriter->module, value_id, &type_users);
  for (loom_value_id_t user_value_id = loom_type_users_next(&type_users);
       user_value_id != LOOM_VALUE_ID_INVALID;
       user_value_id = loom_type_users_next(&type_users)) {
    loom_value_t* user_value =
        loom_module_value(rewriter->module, user_value_id);
    if (!loom_value_is_block_arg(user_value)) {
      loom_op_t* def = loom_value_def_op(user_value);
      if (def) {
        IREE_RETURN_IF_ERROR(
            loom_rewriter_add_changed_fact_user(rewriter, def, flags));
        IREE_RETURN_IF_ERROR(
            loom_rewriter_add_summary_ops_to_worklist(rewriter, def));
      }
    }
    const loom_use_t* user_value_uses = loom_value_uses(user_value);
    for (uint32_t i = 0; i < user_value->use_count; ++i) {
      loom_op_t* user_op = loom_use_user_op(user_value_uses[i]);
      IREE_RETURN_IF_ERROR(
          loom_rewriter_add_changed_fact_user(rewriter, user_op, flags));
      IREE_RETURN_IF_ERROR(
          loom_rewriter_add_summary_ops_to_worklist(rewriter, user_op));
    }
    IREE_RETURN_IF_ERROR(loom_rewriter_add_attribute_users_to_worklist(
        rewriter, user_value_id, flags));
  }
  return iree_ok_status();
}

iree_status_t loom_rewriter_add_users_to_worklist(
    loom_rewriter_t* rewriter, loom_value_id_t value_id,
    loom_rewriter_user_change_flags_t flags) {
  return loom_rewriter_schedule_value_users(rewriter, value_id, flags,
                                            LOOM_VALUE_FACT_COMPONENT_ALL);
}

static iree_status_t loom_rewriter_schedule_result_users(
    loom_rewriter_t* rewriter, loom_op_t* op,
    loom_rewriter_user_change_flags_t flags,
    loom_value_fact_components_t components) {
  loom_value_id_t* results = loom_op_results(op);
  for (uint16_t i = 0; i < op->result_count; ++i) {
    if (results[i] != LOOM_VALUE_ID_INVALID) {
      IREE_RETURN_IF_ERROR(loom_rewriter_schedule_value_users(
          rewriter, results[i], flags, components));
    }
  }
  return iree_ok_status();
}

iree_status_t loom_rewriter_add_result_users_to_worklist(
    loom_rewriter_t* rewriter, loom_op_t* op,
    loom_rewriter_user_change_flags_t flags) {
  return loom_rewriter_schedule_result_users(rewriter, op, flags,
                                             LOOM_VALUE_FACT_COMPONENT_ALL);
}

static loom_rewriter_fact_summary_t* loom_rewriter_hold_fact_summaries(
    loom_rewriter_fact_summary_t* summary) {
  while (summary && !(summary->entry->flags & LOOM_REWRITER_FACT_ACTIVE)) {
    summary->entry->flags |= LOOM_REWRITER_FACT_ACTIVE;
    summary = summary->parent;
  }
  return summary;
}

static iree_status_t loom_rewriter_release_fact_summaries(
    loom_rewriter_t* rewriter, loom_rewriter_fact_summary_t* summary,
    loom_rewriter_fact_summary_t* stop) {
  iree_status_t status = iree_ok_status();
  for (; summary != stop; summary = summary->parent) {
    loom_rewriter_fact_entry_t* entry = summary->entry;
    entry->flags &= ~LOOM_REWRITER_FACT_ACTIVE;
    if ((entry->flags & LOOM_REWRITER_FACT_INVALIDATED) &&
        !(entry->flags & LOOM_REWRITER_FACT_INVALIDATION_PUBLISHED)) {
      status = iree_status_join(
          status,
          loom_rewriter_append_fact_entry(
              rewriter, &rewriter->pending_facts->invalidations, entry));
    }
    if ((entry->flags & LOOM_REWRITER_FACT_PENDING) &&
        (entry->flags &
         (LOOM_REWRITER_FACT_SUSPENDED | LOOM_REWRITER_FACT_WAITING))) {
      loom_rewriter_make_summary_ready(rewriter, summary);
    }
    entry->flags &= ~LOOM_REWRITER_FACT_SUSPENDED;
  }
  return status;
}

static iree_status_t loom_rewriter_update_loop_region(
    void* user_data, loom_region_t* region, uint16_t arg_offset,
    const loom_value_facts_t* facts, uint16_t count) {
  loom_rewriter_t* rewriter = user_data;
  loom_block_t* block = loom_region_entry_block(region);
  iree_status_t status = iree_ok_status();
  for (uint16_t i = 0; i < count && arg_offset + i < block->arg_count &&
                       iree_status_is_ok(status);
       ++i) {
    const loom_value_id_t argument = loom_block_arg_id(block, arg_offset + i);
    const loom_value_facts_t previous =
        loom_value_fact_table_lookup(rewriter->fact_table, argument);
    const loom_value_facts_t current =
        loom_value_fact_table_refine_definition_domain(rewriter->module,
                                                       argument, facts[i]);
    status =
        loom_value_fact_table_define(rewriter->fact_table, argument, current);
    if (iree_status_is_ok(status) &&
        !loom_value_facts_equal(previous, current)) {
      status =
          loom_rewriter_add_users_to_worklist(rewriter, argument, /*flags=*/0);
    }
  }
  if (iree_status_is_ok(status)) {
    loom_value_fact_loop_replay_t* previous_loop =
        rewriter->fact_table->replay.loop;
    loom_value_fact_loop_reads_t* previous_reads =
        rewriter->fact_table->replay.reads;
    rewriter->fact_table->replay.loop = NULL;
    rewriter->fact_table->replay.reads = NULL;
    status = loom_rewriter_propagate_value_facts(rewriter);
    rewriter->fact_table->replay.loop = previous_loop;
    rewriter->fact_table->replay.reads = previous_reads;
  }
  return status;
}

// The ordinary queue and pending descendants have published before this point.
// Preserve that body state and evaluate only the dependencies of carried
// inputs. Independent queued summaries belong to the caller's batch, not this
// solve.
static iree_status_t loom_rewriter_compute_updated_loop_facts(
    loom_rewriter_t* rewriter, const loom_rewriter_fact_entry_t* entry,
    bool* out_changed) {
  loom_op_t* op = entry->owner;
  loom_value_fact_table_t* table = rewriter->fact_table;
  loom_rewriter_pending_facts_t* pending = rewriter->pending_facts;
  loom_rewriter_fact_summary_t* summary =
      loom_rewriter_fact_summary_at(pending, entry->summary_index - 1);
  loom_rewriter_fact_summary_t* stop =
      loom_rewriter_hold_fact_summaries(summary);

  // Reentrant publication can reach equations outside an immutable nested-solve
  // cache's ownership index. Withdraw that binding for the maintained solve.
  loom_value_fact_loop_replay_t* previous_loop = table->replay.loop;
  loom_value_fact_loop_reads_t* previous_reads = table->replay.reads;
  loom_value_fact_loop_replay_invalidate(table);
  table->replay.loop = NULL;
  table->replay.reads = NULL;

  const iree_host_size_t previous_floor = pending->summary_floor;
  pending->summary_floor = pending->summaries.count;
  loom_rewriter_fact_summary_t* previous_ready = pending->ready;
  if (previous_ready) {
    previous_ready->previous_ready = &previous_ready;
  }
  pending->ready = NULL;
  loom_value_fact_loop_update_t* previous_update = table->loop_update;
  loom_value_fact_loop_update_t update = {
      .op = op, .user_data = rewriter, .fn = loom_rewriter_update_loop_region};
  table->loop_update = &update;
  iree_status_t status = loom_value_fact_table_compute_op_summary(
      table, rewriter->module, op, out_changed);
  table->loop_update = previous_update;
  pending->summary_floor = previous_floor;

  // Failed publication invalidates the fact owner; unlink its unfinished local
  // readiness list before the caller's suspended stack binding goes away.
  IREE_ASSERT(!iree_status_is_ok(status) || !pending->ready);
  while (pending->ready) {
    loom_rewriter_remove_ready_summary(pending->ready);
  }
  pending->ready = previous_ready;
  if (previous_ready) {
    previous_ready->previous_ready = &pending->ready;
  }
  status = iree_status_join(
      status, loom_rewriter_release_fact_summaries(rewriter, summary, stop));
  table->replay.loop = previous_loop;
  table->replay.reads = previous_reads;
  return status;
}

// A changed yield only updates its owner's result join. Direct inputs can
// change nested execution facts; loops always retain their feedback solve.
static iree_status_t loom_rewriter_update_region_owner_facts(
    loom_rewriter_t* rewriter, const loom_rewriter_fact_entry_t* entry,
    bool inputs_changed, bool* out_changed) {
  loom_op_t* op = entry->owner;
  if (inputs_changed) {
    rewriter->fact_table->replaying = false;
  }
  const loom_op_vtable_t* vtable = loom_op_vtable(rewriter->module, op);
  const loom_loop_like_t loop =
      vtable && vtable->loop_like
          ? (loom_loop_like_t){.op = op, .vtable = vtable->loop_like}
          : (loom_loop_like_t){0};
  const bool maintains_structured_facts =
      !rewriter->fact_table->context.refine_operands.fn;
  const bool maintains_loop =
      maintains_structured_facts && loom_loop_like_isa(loop);
  const bool maintains_yields =
      maintains_structured_facts && loom_op_vtable_has_result_yields(vtable);
  if (inputs_changed && (maintains_loop || maintains_yields)) {
    loom_value_facts_t previous_iv = loom_value_facts_unknown();
    const loom_value_id_t iv = loom_loop_like_iv(loop);
    if (iv != LOOM_VALUE_ID_INVALID) {
      previous_iv = loom_value_fact_table_lookup(rewriter->fact_table, iv);
    }
    IREE_RETURN_IF_ERROR(
        loom_rewriter_seed_nested_execution_facts(rewriter, op));
    if (iv != LOOM_VALUE_ID_INVALID) {
      const loom_value_facts_t current_iv =
          loom_value_fact_table_lookup(rewriter->fact_table, iv);
      const bool semantics_changed =
          (entry->flags & LOOM_REWRITER_FACT_INVALIDATED) != 0;
      if (semantics_changed ||
          !loom_value_fact_table_facts_equal_for_type(
              rewriter->module, loom_module_value_type(rewriter->module, iv),
              rewriter->fact_table, previous_iv, rewriter->fact_table,
              current_iv)) {
        IREE_RETURN_IF_ERROR(loom_rewriter_add_users_to_worklist(
            rewriter, iv,
            semantics_changed ? LOOM_REWRITER_USER_CHANGE_FLAG_SEMANTIC : 0));
      }
    }
  }
  if (maintains_loop) {
    rewriter->fact_table->replaying = true;
    return loom_rewriter_compute_updated_loop_facts(rewriter, entry,
                                                    out_changed);
  }
  // Local joins read current SSA facts. Only a refinement callback needs
  // to revisit their child equations when an owner's inputs change.
  return inputs_changed && !maintains_yields
             ? loom_value_fact_table_compute_op_and_report(
                   rewriter->fact_table, rewriter->module, op, out_changed)
             : loom_value_fact_table_compute_op_summary(
                   rewriter->fact_table, rewriter->module, op, out_changed);
}

static iree_status_t loom_rewriter_update_op_facts(
    loom_rewriter_t* rewriter, const loom_rewriter_fact_entry_t* entry,
    bool inputs_changed) {
  loom_op_t* op = entry->owner;
  const loom_value_fact_components_t components = entry->components;
  IREE_RETURN_IF_ERROR(loom_rewriter_update_successor_facts(rewriter, op));
  // A constant has no inputs and mutations refresh it synchronously.
  if (iree_any_bit_set(op->traits, LOOM_TRAIT_CONSTANT_LIKE)) {
    return iree_ok_status();
  }
  loom_value_fact_components_t changes = 0;
  if (op->region_count) {
    const bool was_replaying = rewriter->fact_table->replaying;
    bool changed = false;
    iree_status_t status = loom_rewriter_update_region_owner_facts(
        rewriter, entry, inputs_changed, &changed);
    rewriter->fact_table->replaying = was_replaying;
    IREE_RETURN_IF_ERROR(status);
    if (changed) {
      changes = LOOM_VALUE_FACT_COMPONENT_ALL;
    }
  } else {
    IREE_RETURN_IF_ERROR(loom_value_fact_table_update_op_summary(
        rewriter->fact_table, rewriter->module, op, components, &changes));
  }
  if (changes) {
    rewriter->flags |= LOOM_REWRITER_FLAG_FACTS_CHANGED;
    // Ensure downstream ops are revisited with updated facts. Type-use edges
    // can point back to another result of the same op, so only reschedule when
    // facts actually changed; otherwise dynamic shaped multi-result ops can
    // keep themselves on the worklist forever.
    IREE_RETURN_IF_ERROR(loom_rewriter_schedule_result_users(
        rewriter, op, /*flags=*/0, changes));
    IREE_RETURN_IF_ERROR(
        loom_rewriter_add_summary_ops_to_worklist(rewriter, op));
  }

  return iree_ok_status();
}

// Publish semantic edits before evaluating equations: an unchanged current
// row does not prove that downstream cyclic equations retain the same meaning.
// The IR is immutable throughout fact publication. Retain closure membership
// until the outer publication finishes: later numeric updates can revisit a
// summary, but cannot expose new semantic use edges. Type/attribute edges may
// cycle independently of operand SSA, and held feedback owners resume only
// their still-unpublished dependencies.
static iree_status_t loom_rewriter_publish_fact_invalidations(
    loom_rewriter_t* rewriter) {
  loom_rewriter_pending_facts_t* pending = rewriter->pending_facts;
  if (!pending) {
    return iree_ok_status();
  }
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < pending->blocks.count && iree_status_is_ok(status); ++i) {
    loom_rewriter_fact_entry_t* entry = pending->blocks.values[i];
    loom_block_t* block = entry->owner;
    if (!(entry->flags & LOOM_REWRITER_FACT_INPUTS_CHANGED) ||
        !block->parent_region) {
      continue;
    }
    loom_op_t* parent = loom_value_fact_table_region_parent(
        rewriter->fact_table, block->parent_region);
    if (parent && (parent->flags & LOOM_OP_FLAG_DEAD)) {
      continue;
    }
    for (uint16_t j = 0; j < block->arg_count && iree_status_is_ok(status);
         ++j) {
      status = loom_rewriter_add_users_to_worklist(
          rewriter, loom_block_arg_id(block, j),
          LOOM_REWRITER_USER_CHANGE_FLAG_SEMANTIC);
    }
    if (iree_status_is_ok(status)) {
      status = loom_rewriter_add_cfg_summary_to_worklist(rewriter, block, true);
    }
    if (iree_status_is_ok(status)) {
      entry->flags &= ~LOOM_REWRITER_FACT_INPUTS_CHANGED;
    }
  }
  while (pending->invalidation_head < pending->invalidations.count &&
         iree_status_is_ok(status)) {
    loom_rewriter_fact_entry_t* entry =
        pending->invalidations.values[pending->invalidation_head++];
    loom_op_t* op = entry->owner;
    if (entry->flags & (LOOM_REWRITER_FACT_ACTIVE |
                        LOOM_REWRITER_FACT_INVALIDATION_PUBLISHED)) {
      continue;
    }
    if (op->flags & LOOM_OP_FLAG_DEAD) {
      continue;
    }
    entry->flags |= LOOM_REWRITER_FACT_INVALIDATION_PUBLISHED;
    // Forward the semantic edit even across unchanged publications. Actual
    // changes follow their own indexed edges as the equations are evaluated.
    status = loom_rewriter_schedule_result_users(
        rewriter, op, LOOM_REWRITER_USER_CHANGE_FLAG_SEMANTIC,
        /*components=*/0);
    if (iree_status_is_ok(status)) {
      status = loom_rewriter_add_summary_ops_to_worklist(rewriter, op);
    }
  }
  if (!pending->publishing) {
    // A direct CFG refresh is its own semantic publication boundary.
    loom_rewriter_clear_fact_invalidations(rewriter);
  }
  return status;
}

// A batch can enroll consumers before their producers. Completing a dirty
// ordinary equation at its SSA position lets all later users see its final
// publication, including transitive selector identities. The original queue
// retains cross-block, control, and non-operand dependencies.
static iree_status_t loom_rewriter_publish_block_equations(
    loom_rewriter_t* rewriter, loom_block_t* block) {
  iree_status_t status = iree_ok_status();
  for (loom_op_t* op = block->first_op; op && iree_status_is_ok(status);
       op = op->next_op) {
    if (op->region_count || op->successor_count) {
      continue;
    }
    loom_rewriter_fact_entry_t* entry =
        loom_rewriter_find_fact_entry(rewriter, op);
    if (entry && (entry->flags & LOOM_REWRITER_FACT_PENDING)) {
      const bool inputs_changed =
          (entry->flags & LOOM_REWRITER_FACT_INPUTS_CHANGED) != 0;
      loom_rewriter_consume_pending_fact(rewriter, entry);
      status = loom_rewriter_update_op_facts(rewriter, entry, inputs_changed);
    }
  }
  return status;
}

iree_status_t loom_rewriter_publish_block_value_facts(loom_rewriter_t* rewriter,
                                                      loom_block_t* block) {
  loom_rewriter_pending_facts_t* pending = rewriter->pending_facts;
  if (!pending) {
    return iree_ok_status();
  }
  const bool was_publishing = pending->publishing;
  pending->publishing = true;
  iree_status_t status = loom_rewriter_publish_fact_invalidations(rewriter);
  if (iree_status_is_ok(status) && block && !was_publishing &&
      pending->operation_head < pending->operations.count &&
      !pending->blocks.count && !pending->summaries.count) {
    status = loom_rewriter_publish_block_equations(rewriter, block);
  }
  while (iree_status_is_ok(status) &&
         (pending->operation_head < pending->operations.count ||
          pending->summaries.count > pending->summary_floor || pending->ready ||
          pending->blocks.count ||
          pending->invalidation_head < pending->invalidations.count)) {
    if (pending->invalidation_head < pending->invalidations.count) {
      // Publishing changed equations can expose another summary dependency.
      // Finish its semantic closure before evaluating the next queued owner.
      status = loom_rewriter_publish_fact_invalidations(rewriter);
      if (!iree_status_is_ok(status)) {
        break;
      }
      if (pending->operation_head == pending->operations.count &&
          pending->summaries.count == pending->summary_floor &&
          !pending->ready && !pending->blocks.count) {
        break;
      }
    }
    if (pending->blocks.count) {
      loom_rewriter_fact_entry_t* entry =
          pending->blocks.values[--pending->blocks.count];
      const bool queued = (entry->flags & LOOM_REWRITER_FACT_PENDING) != 0;
      entry->flags &=
          ~(LOOM_REWRITER_FACT_PENDING | LOOM_REWRITER_FACT_INPUTS_CHANGED);
      if (queued) {
        status = loom_rewriter_update_block_facts(rewriter, entry->owner);
      }
      continue;
    }
    loom_rewriter_fact_entry_t* entry = NULL;
    if (pending->operation_head < pending->operations.count) {
      entry = pending->operations.values[pending->operation_head++];
    } else {
      pending->operations.count = 0;
      pending->operation_head = 0;
      if (pending->ready) {
        loom_rewriter_fact_summary_t* summary = pending->ready;
        loom_rewriter_remove_ready_summary(summary);
        entry = summary->entry;
      } else {
        entry = pending->summaries.values[--pending->summaries.count];
      }
    }
    const bool queued = (entry->flags & LOOM_REWRITER_FACT_PENDING) != 0;
    const bool inputs_changed =
        (entry->flags & LOOM_REWRITER_FACT_INPUTS_CHANGED) != 0;
    if (queued && entry->summary_index) {
      loom_rewriter_fact_summary_t* summary =
          loom_rewriter_fact_summary_at(pending, entry->summary_index - 1);
      if ((entry->flags & LOOM_REWRITER_FACT_ACTIVE) ||
          summary->pending_descendants) {
        entry->flags |= (entry->flags & LOOM_REWRITER_FACT_ACTIVE)
                            ? LOOM_REWRITER_FACT_SUSPENDED
                            : LOOM_REWRITER_FACT_WAITING;
        continue;
      }
    }
    loom_rewriter_consume_pending_fact(rewriter, entry);
    loom_op_t* op = entry->owner;
    if (!(op->flags & LOOM_OP_FLAG_DEAD) && queued) {
      status = loom_rewriter_update_op_facts(rewriter, entry, inputs_changed);
    }
  }
  if (iree_status_is_ok(status)) {
    pending->operations.count = 0;
    pending->operation_head = 0;
#ifndef NDEBUG
    if (!was_publishing) {
      loom_value_fact_table_publish_observations(rewriter->fact_table);
    }
#endif
  }
  pending->publishing = was_publishing;
  if (!was_publishing) {
    loom_rewriter_clear_fact_invalidations(rewriter);
  }
  return status;
}

iree_status_t loom_rewriter_propagate_value_facts(loom_rewriter_t* rewriter) {
  return loom_rewriter_publish_block_value_facts(rewriter, NULL);
}
