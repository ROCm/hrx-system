// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/kernel/private_storage.h"

#include <stdlib.h>
#include <string.h>

#include "loom/analysis/movement.h"
#include "loom/analysis/scc.h"
#include "loom/analysis/view_regions.h"
#include "loom/codegen/low/pipeline/pass_environment.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/cfg/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/pass/value_facts.h"
#include "loom/target/function_version.h"
#include "loom/transforms/kernel/private_storage_copy.h"
#include "loom/transforms/kernel/private_storage_partition.h"
#include "loom/util/cfg_graph.h"
#include "loom/util/dominance.h"
#include "loom/util/walk.h"

// The planner owns two traversals with distinct results: use classification
// retains the access/control tree, and value flow interprets that tree once.
// Neither the solver nor the rewrite rediscovers IR aliases or store order.
typedef struct loom_private_storage_region_t loom_private_storage_region_t;

typedef struct loom_private_storage_cell_span_t {
  // Distinct potentially written cells, in plan cell order.
  iree_host_size_t* indices;
  // Number of cells in indices.
  iree_host_size_t count;
} loom_private_storage_cell_span_t;

typedef struct loom_private_storage_event_t {
  // Operation whose memory or control semantics this event represents.
  loom_op_t* op;
  // A copy and a control operation each own their complete nested effects.
  enum {
    LOOM_PRIVATE_STORAGE_ACCESS,
    LOOM_PRIVATE_STORAGE_RESET,
    LOOM_PRIVATE_STORAGE_COPY,
    LOOM_PRIVATE_STORAGE_CONTROL,
  } kind;
  // Explicit alternatives, including omitted optional fallthrough regions.
  uint8_t region_count;
  union {
    // Access record for an ordinary memory operation.
    loom_private_storage_access_t* access;
    // Allocation reset at this program point.
    loom_private_storage_allocation_t* allocation;
    // Source contents transferred at this program point.
    loom_private_storage_copy_t* copy;
    // Nested control regions in operation region order.
    loom_private_storage_region_t** regions;
  };
  // Writes and allocation resets in this event and its nested regions.
  loom_private_storage_cell_span_t writes;
  // Next event in the same block.
  struct loom_private_storage_event_t* next;
} loom_private_storage_event_t;

struct loom_private_storage_region_t {
  // Source region, whose block order indexes events.
  loom_region_t* region;
  // Shared fact-owned CFG snapshot, or NULL for a linear region.
  const loom_cfg_graph_t* graph;
  // First event for each block.
  loom_private_storage_event_t** events;
  // Writes and allocation resets across this region's blocks.
  loom_private_storage_cell_span_t writes;
};

typedef struct loom_private_storage_builder_t {
  // Result representation owned by the pass arena.
  loom_private_storage_plan_t* plan;
  // Construction-only state copies, retired at control-scope boundaries.
  iree_arena_allocator_t* scratch_arena;
  // Shared function facts, borrowed until planning ends.
  const loom_value_fact_table_t* facts;
  // Shared byte-region analysis used during access classification.
  loom_view_region_table_t regions;
  // Availability for folding transport values without crossing lexical scopes.
  loom_dominance_info_t dominance;
  // Allocation by local value ordinal, including typed projections.
  loom_private_storage_allocation_t** allocations;
  // Typed access intervals collected before copy demands are propagated.
  loom_private_storage_intervals_t intervals;
  // Capacity of the plan's projection list.
  iree_host_size_t projection_capacity;
  // All flow nodes in dense solver order.
  loom_private_storage_value_t** nodes;
  // Number of flow nodes.
  iree_host_size_t node_count;
  // Allocated flow-node pointer capacity.
  iree_host_size_t node_capacity;
  // Last signature, for child-before-parent appending.
  loom_private_storage_signature_t* signature_tail;
  // Signature owning each transport node, indexed by node ordinal.
  loom_op_t** anchors;
} loom_private_storage_builder_t;

static iree_status_t loom_private_storage_collect_allocation(
    void* user_data, loom_op_t* op, const loom_walk_context_t* context,
    loom_walk_result_t* out_result) {
  (void)context;
  loom_private_storage_plan_t* plan = user_data;
  *out_result = LOOM_WALK_CONTINUE;
  if (!loom_buffer_alloca_isa(op) || loom_buffer_alloca_memory_space(op) !=
                                         LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE) {
    return iree_ok_status();
  }
  loom_private_storage_allocation_t* allocation = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(plan->arena, sizeof(*allocation),
                                           (void**)&allocation));
  *allocation =
      (loom_private_storage_allocation_t){.op = op,
                                          .next = plan->allocations,
                                          .copy_component = allocation,
                                          .selected = true,
                                          .write_only = true};
  plan->allocations = allocation;
  return iree_ok_status();
}

static loom_private_storage_allocation_t* loom_private_storage_allocation(
    const loom_private_storage_builder_t* builder, loom_value_id_t value) {
  loom_value_ordinal_t ordinal =
      loom_local_value_domain_try_ordinal(&builder->plan->domain, value);
  return ordinal == LOOM_VALUE_ORDINAL_INVALID ? NULL
                                               : builder->allocations[ordinal];
}

// Unknown offsets are outside the nonnegative allocation-relative domain.
static int64_t loom_private_storage_exact_offset(
    const loom_private_storage_builder_t* builder, loom_value_id_t value) {
  loom_value_facts_t facts =
      loom_value_fact_table_lookup(builder->facts, value);
  return loom_value_facts_is_exact(facts) ? facts.range_lo : -1;
}

static iree_status_t loom_private_storage_collect_copy(
    loom_private_storage_builder_t* builder, loom_op_t* op,
    loom_private_storage_copy_t** out_copy) {
  return loom_private_storage_record_copy(
      builder->plan, op,
      loom_private_storage_allocation(builder, loom_buffer_copy_source(op)),
      loom_private_storage_exact_offset(builder,
                                        loom_buffer_copy_source_offset(op)),
      loom_private_storage_allocation(builder, loom_buffer_copy_target(op)),
      loom_private_storage_exact_offset(builder,
                                        loom_buffer_copy_target_offset(op)),
      loom_private_storage_exact_offset(builder,
                                        loom_buffer_copy_byte_length(op)),
      out_copy);
}

static iree_status_t loom_private_storage_collect_copy_loop(
    loom_private_storage_builder_t* builder, loom_op_t* loop,
    loom_private_storage_copy_t** out_copy) {
  loom_region_t* body = loom_scf_for_body(loop);
  if (loop->result_count || body->block_count != 1) {
    return iree_ok_status();
  }
  loom_block_t* block = loom_region_entry_block(body);
  loom_op_t* store = block->last_op;
  if (store && loom_scf_yield_isa(store)) {
    store = store->prev_op;
  }
  if (!store || !loom_view_store_isa(store)) {
    return iree_ok_status();
  }
  loom_private_storage_allocation_t* target =
      loom_private_storage_allocation(builder, loom_view_store_view(store));
  const loom_value_t* value =
      loom_module_value(builder->plan->module, loom_view_store_value(store));
  if (!target || !target->selected || loom_value_is_block_arg(value)) {
    return iree_ok_status();
  }
  loom_op_t* load = loom_value_def_op(value);
  if (!load || load->parent_block != block || !loom_view_load_isa(load)) {
    return iree_ok_status();
  }
  return loom_private_storage_record_copy_loop(
      builder->plan, &builder->regions, builder->facts, loop, load,
      loom_private_storage_allocation(builder, loom_view_load_view(load)),
      store, target, out_copy);
}

static iree_status_t loom_private_storage_collect_access(
    loom_private_storage_builder_t* builder, loom_op_t* op,
    loom_memory_access_t memory, loom_private_storage_allocation_t* allocation,
    loom_private_storage_access_t** out_access) {
  const loom_trait_flags_t traits =
      loom_op_effective_traits(builder->plan->module, op);
  const loom_memory_access_operation_kind_t kind =
      loom_memory_access_operation_kind(memory);
  // MemoryAccess describes a footprint, not the absence of other effects or
  // results. Only an ordinary write with no other observable behavior can be
  // deleted independently of cell promotion.
  const bool erasable_store =
      kind == LOOM_MEMORY_ACCESS_OPERATION_STORE && !op->result_count &&
      !op->region_count &&
      !loom_traits_has_side_effects(traits & ~LOOM_TRAIT_WRITES_MEMORY);
  allocation->write_only &= erasable_store;

  // Only whole, ordinary accesses can define or consume a typed cell.
  // Fragments, masks, and per-lane offsets have different storage semantics.
  const bool vector = loom_vector_load_isa(op) || loom_vector_store_isa(op);
  const bool ordinary =
      vector || loom_view_load_isa(op) || loom_view_store_isa(op);
  loom_value_id_t payload = LOOM_VALUE_ID_INVALID;
  loom_type_t type = {0};
  int64_t begin = 0;
  int64_t byte_length = 0;
  if (allocation->selected && ordinary &&
      !loom_traits_have_observable_effects(traits)) {
    const loom_value_id_t view = loom_memory_access_view(memory);
    loom_view_region_t region;
    bool derived = false;
    IREE_RETURN_IF_ERROR(loom_view_region_table_derive_element_region(
        &builder->regions, view, loom_memory_access_static_indices(memory),
        loom_memory_access_dynamic_indices(memory), &region, &derived));
    if (derived && loom_symbolic_expr_is_constant(&region.begin_byte_offset)) {
      begin = region.begin_byte_offset.constant;
      payload = kind == LOOM_MEMORY_ACCESS_OPERATION_LOAD
                    ? loom_op_const_results(op)[0]
                    : loom_memory_access_value(memory);
      type = loom_module_value_type(builder->plan->module, payload);
      if (vector) {
        byte_length = loom_movement_contiguous_vector_byte_length(
            &builder->facts->context, builder->plan->module,
            loom_module_value_type(builder->plan->module, view), type);
      } else if (loom_type_is_scalar(type)) {
        byte_length = region.static_element_byte_count;
      }
    }
  }
  if (byte_length == 0 || begin < 0 ||
      begin > allocation->byte_count - byte_length) {
    allocation->selected = false;
    if (!allocation->write_only) {
      return iree_ok_status();
    }
  }
  loom_private_storage_access_t* access = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(builder->plan->arena,
                                           sizeof(*access), (void**)&access));
  *access = (loom_private_storage_access_t){.op = op,
                                            .kind = kind,
                                            .payload = payload,
                                            .allocation = allocation,
                                            .next = builder->plan->accesses};
  builder->plan->accesses = access;
  *out_access = access;
  if (!allocation->selected) {
    return iree_ok_status();
  }
  return loom_private_storage_intervals_append(
      builder->scratch_arena, &builder->intervals,
      (loom_private_storage_interval_t){.access = access,
                                        .allocation = allocation,
                                        .begin = begin,
                                        .end = begin + byte_length,
                                        .type = type});
}

static iree_status_t loom_private_storage_collect_region(
    loom_private_storage_builder_t* builder, loom_region_t* region,
    bool supported, loom_private_storage_region_t** out_region) {
  loom_private_storage_plan_t* plan = builder->plan;
  loom_private_storage_region_t* result = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(plan->arena, sizeof(*result), (void**)&result));
  *result = (loom_private_storage_region_t){
      .region = region,
      .graph = loom_value_fact_table_lookup_cfg_graph(builder->facts, region)};
  if (result->graph) {
    // The rewrite extends High branch payloads. Other successor conventions
    // retain storage until their transport semantics participate in the plan.
    for (iree_host_size_t e = 0; e < result->graph->edge_count; ++e) {
      const loom_op_t* terminator = result->graph->edges[e].terminator;
      supported &=
          loom_cfg_br_isa(terminator) || loom_cfg_cond_br_isa(terminator);
    }
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      plan->arena, region->block_count, sizeof(*result->events),
      (void**)&result->events));
  memset(result->events, 0, region->block_count * sizeof(*result->events));
  for (uint16_t b = 0; b < region->block_count; ++b) {
    loom_private_storage_event_t** tail = &result->events[b];
    loom_op_t* op = NULL;
    loom_block_for_each_op(loom_region_block(region, b), op) {
      loom_private_storage_copy_t* copy = NULL;
      if (supported && loom_buffer_copy_isa(op)) {
        IREE_RETURN_IF_ERROR(
            loom_private_storage_collect_copy(builder, op, &copy));
      } else if (supported && loom_scf_for_isa(op)) {
        IREE_RETURN_IF_ERROR(
            loom_private_storage_collect_copy_loop(builder, op, &copy));
      }
      loom_private_storage_access_t* access = NULL;
      const loom_value_id_t* operands = loom_op_const_operands(op);
      for (uint16_t i = 0; !copy && i < op->operand_count; ++i) {
        loom_private_storage_allocation_t* allocation =
            loom_private_storage_allocation(builder, operands[i]);
        if (!allocation) {
          continue;
        }
        if (!supported) {
          allocation->selected = false;
          allocation->write_only = false;
        }
        if (loom_buffer_view_isa(op) && i == 0) {
          if (plan->projection_count == builder->projection_capacity) {
            IREE_RETURN_IF_ERROR(iree_arena_grow_array(
                plan->arena, plan->projection_count, plan->projection_count + 1,
                sizeof(*plan->projections), &builder->projection_capacity,
                (void**)&plan->projections));
          }
          plan->projections[plan->projection_count++] = op;
        } else {
          const loom_memory_access_t memory =
              loom_memory_access_cast(plan->module, op);
          if (loom_memory_access_isa(memory) &&
              i == memory.op_vtable->memory_access->view_operand_index) {
            IREE_RETURN_IF_ERROR(loom_private_storage_collect_access(
                builder, op, memory, allocation, &access));
          } else {
            // The entire allocation stays observable through an unmodeled use.
            allocation->selected = false;
            allocation->write_only = false;
          }
        }
      }
      loom_private_storage_allocation_t* allocation =
          loom_buffer_alloca_isa(op)
              ? loom_private_storage_allocation(builder,
                                                loom_buffer_alloca_result(op))
              : NULL;
      if (!access && !allocation && !copy && !op->region_count) {
        continue;
      }
      loom_private_storage_event_t* event = NULL;
      IREE_RETURN_IF_ERROR(
          iree_arena_allocate(plan->arena, sizeof(*event), (void**)&event));
      *event = (loom_private_storage_event_t){.op = op};
      *tail = event;
      tail = &event->next;
      if (copy) {
        event->kind = LOOM_PRIVATE_STORAGE_COPY;
        event->copy = copy;
        continue;
      }
      if (access) {
        event->kind = LOOM_PRIVATE_STORAGE_ACCESS;
        event->access = access;
        continue;
      }
      if (allocation) {
        event->kind = LOOM_PRIVATE_STORAGE_RESET;
        event->allocation = allocation;
        continue;
      }
      event->kind = LOOM_PRIVATE_STORAGE_CONTROL;
      event->region_count = op->region_count;
      const loom_op_vtable_t* vtable = loom_op_vtable(plan->module, op);
      while (event->region_count < vtable->region_count &&
             iree_any_bit_set(
                 vtable->region_descriptors[event->region_count].flags,
                 LOOM_REGION_OPTIONAL)) {
        ++event->region_count;
      }
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          plan->arena, event->region_count, sizeof(*event->regions),
          (void**)&event->regions));
      memset(event->regions, 0, event->region_count * sizeof(*event->regions));
      const bool control =
          loom_loop_like_isa(loom_loop_like_cast(plan->module, op)) ||
          loom_region_branch_isa(loom_region_branch_cast(plan->module, op));
      for (uint8_t r = 0; r < op->region_count; ++r) {
        loom_region_t* child = loom_op_regions(op)[r];
        if (!child) {
          continue;
        }
        IREE_RETURN_IF_ERROR(loom_private_storage_collect_region(
            builder, child, supported && control && child->block_count == 1,
            &event->regions[r]));
      }
    }
  }
  *out_region = result;
  return iree_ok_status();
}

typedef struct loom_private_storage_write_index_t {
  // Retained cell partition and destination arena.
  loom_private_storage_plan_t* plan;
  // Last union that included each cell.
  iree_host_size_t* marks;
  // Reusable union buffer, bounded by the cell count.
  iree_host_size_t* indices;
  // Identity of the union currently being collected.
  iree_host_size_t epoch;
  // Number of members in the current union.
  iree_host_size_t count;
} loom_private_storage_write_index_t;

static void loom_private_storage_write_index_insert(
    loom_private_storage_write_index_t* index, iree_host_size_t cell) {
  if (index->plan->cells[cell].allocation->selected &&
      index->marks[cell] != index->epoch) {
    index->marks[cell] = index->epoch;
    index->indices[index->count++] = cell;
  }
}

static void loom_private_storage_write_index_include(
    loom_private_storage_write_index_t* index,
    loom_private_storage_cell_span_t cells) {
  for (iree_host_size_t i = 0; i < cells.count; ++i) {
    loom_private_storage_write_index_insert(index, cells.indices[i]);
  }
}

static int loom_private_storage_compare_cell_indices(const void* lhs,
                                                     const void* rhs) {
  const iree_host_size_t a = *(const iree_host_size_t*)lhs;
  const iree_host_size_t b = *(const iree_host_size_t*)rhs;
  return (a > b) - (a < b);
}

static iree_status_t loom_private_storage_write_index_publish(
    loom_private_storage_write_index_t* index,
    loom_private_storage_cell_span_t* out_span) {
  if (!index->count) {
    return iree_ok_status();
  }
  qsort(index->indices, index->count, sizeof(*index->indices),
        loom_private_storage_compare_cell_indices);
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      index->plan->arena, index->count, sizeof(*out_span->indices),
      (void**)&out_span->indices));
  memcpy(out_span->indices, index->indices,
         index->count * sizeof(*out_span->indices));
  out_span->count = index->count;
  return iree_ok_status();
}

// Cell identities are available only after access partitioning. Compose their
// write effects once over the retained control tree, before value flow starts.
// Loads alone do not change a cell; allocation execution resets its cells even
// when no store follows. Optional branch fallthrough contributes no writes.
static iree_status_t loom_private_storage_index_region_writes(
    loom_private_storage_write_index_t* index,
    loom_private_storage_region_t* region) {
  for (uint16_t b = 0; b < region->region->block_count; ++b) {
    for (loom_private_storage_event_t* event = region->events[b]; event;
         event = event->next) {
      for (uint8_t r = 0; r < event->region_count; ++r) {
        if (event->regions[r]) {
          IREE_RETURN_IF_ERROR(loom_private_storage_index_region_writes(
              index, event->regions[r]));
        }
      }
      ++index->epoch;
      index->count = 0;
      if (event->kind == LOOM_PRIVATE_STORAGE_RESET ||
          event->kind == LOOM_PRIVATE_STORAGE_COPY) {
        const bool copy = event->kind == LOOM_PRIVATE_STORAGE_COPY;
        const iree_host_size_t begin =
            copy ? event->copy->cell_begin : event->allocation->cell_begin;
        const iree_host_size_t count =
            copy ? event->copy->cell_count : event->allocation->cell_count;
        for (iree_host_size_t i = 0; i < count; ++i) {
          loom_private_storage_write_index_insert(index, begin + i);
        }
      }
      if (event->kind == LOOM_PRIVATE_STORAGE_ACCESS && event->access->cell &&
          event->access->kind == LOOM_MEMORY_ACCESS_OPERATION_STORE) {
        loom_private_storage_write_index_insert(index,
                                                event->access->cell->index);
      }
      for (uint8_t r = 0; r < event->region_count; ++r) {
        if (event->regions[r]) {
          loom_private_storage_write_index_include(index,
                                                   event->regions[r]->writes);
        }
      }
      IREE_RETURN_IF_ERROR(
          loom_private_storage_write_index_publish(index, &event->writes));
    }
  }
  ++index->epoch;
  index->count = 0;
  for (uint16_t b = 0; b < region->region->block_count; ++b) {
    for (const loom_private_storage_event_t* event = region->events[b]; event;
         event = event->next) {
      loom_private_storage_write_index_include(index, event->writes);
    }
  }
  return loom_private_storage_write_index_publish(index, &region->writes);
}

static iree_status_t loom_private_storage_index_writes(
    loom_private_storage_builder_t* builder,
    loom_private_storage_region_t* region) {
  loom_private_storage_write_index_t index = {.plan = builder->plan};
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      builder->scratch_arena, builder->plan->cell_count, sizeof(*index.marks),
      (void**)&index.marks));
  memset(index.marks, 0, builder->plan->cell_count * sizeof(*index.marks));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      builder->scratch_arena, builder->plan->cell_count, sizeof(*index.indices),
      (void**)&index.indices));
  return loom_private_storage_index_region_writes(&index, region);
}

static iree_status_t loom_private_storage_new_value(
    loom_private_storage_builder_t* builder, loom_value_id_t source,
    iree_host_size_t input_count, loom_private_storage_transport_t* transport,
    loom_private_storage_value_t** out_value) {
  loom_private_storage_value_t* value = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(builder->plan->arena, sizeof(*value),
                                           (void**)&value));
  *value = (loom_private_storage_value_t){.source = source,
                                          .replacement = LOOM_VALUE_ID_INVALID,
                                          .representative = value,
                                          .input_count = input_count,
                                          .transport = transport,
                                          .ordinal = builder->node_count};
  if (input_count) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        builder->plan->arena, input_count, sizeof(*value->inputs),
        (void**)&value->inputs));
    memset(value->inputs, 0, input_count * sizeof(*value->inputs));
  }
  if (builder->node_count == builder->node_capacity) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        builder->plan->arena, builder->node_count, builder->node_count + 1,
        sizeof(*builder->nodes), &builder->node_capacity,
        (void**)&builder->nodes));
  }
  builder->nodes[builder->node_count++] = value;
  *out_value = value;
  return iree_ok_status();
}

static iree_status_t loom_private_storage_source_value(
    loom_private_storage_builder_t* builder, loom_value_id_t source,
    loom_private_storage_value_t** out_value) {
  const loom_value_ordinal_t ordinal =
      loom_local_value_domain_ordinal(&builder->plan->domain, source);
  if (!builder->plan->values[ordinal]) {
    IREE_RETURN_IF_ERROR(loom_private_storage_new_value(
        builder, source, 0, NULL, &builder->plan->values[ordinal]));
  }
  *out_value = builder->plan->values[ordinal];
  return iree_ok_status();
}

static iree_status_t loom_private_storage_copy_state(
    loom_private_storage_builder_t* builder,
    loom_private_storage_value_t** state,
    loom_private_storage_value_t*** out_state) {
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      builder->scratch_arena, builder->plan->cell_count, sizeof(**out_state),
      (void**)out_state));
  memcpy(*out_state, state, builder->plan->cell_count * sizeof(**out_state));
  return iree_ok_status();
}

static iree_status_t loom_private_storage_new_signature(
    loom_private_storage_builder_t* builder, loom_op_t* op, loom_block_t* block,
    loom_private_storage_signature_t** out_signature) {
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      builder->plan->arena, sizeof(**out_signature), (void**)out_signature));
  **out_signature =
      (loom_private_storage_signature_t){.op = op, .block = block};
  return iree_ok_status();
}

static void loom_private_storage_append_signature(
    loom_private_storage_builder_t* builder,
    loom_private_storage_signature_t* signature) {
  if (builder->signature_tail) {
    builder->signature_tail->next = signature;
  } else {
    builder->plan->signatures = signature;
  }
  builder->signature_tail = signature;
}

static iree_status_t loom_private_storage_new_transport(
    loom_private_storage_builder_t* builder, loom_private_storage_cell_t* cell,
    iree_host_size_t outgoing_count,
    loom_private_storage_transport_t** out_transport) {
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      builder->plan->arena, sizeof(**out_transport), (void**)out_transport));
  **out_transport = (loom_private_storage_transport_t){
      .cell = cell, .outgoing_count = outgoing_count};
  if (outgoing_count) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(builder->plan->arena, outgoing_count,
                                  sizeof(*(*out_transport)->outgoing),
                                  (void**)&(*out_transport)->outgoing));
    memset((*out_transport)->outgoing, 0,
           outgoing_count * sizeof(*(*out_transport)->outgoing));
  }
  return iree_ok_status();
}

static iree_status_t loom_private_storage_flow_region(
    loom_private_storage_builder_t* builder,
    const loom_private_storage_region_t* region,
    loom_private_storage_value_t** state);

static iree_status_t loom_private_storage_flow_branch(
    loom_private_storage_builder_t* builder,
    const loom_private_storage_event_t* event,
    loom_private_storage_value_t** state) {
  loom_op_t* op = event->op;
  const uint8_t region_count = event->region_count;
  loom_private_storage_value_t*** alternatives = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(builder->scratch_arena, region_count,
                                sizeof(*alternatives), (void**)&alternatives));
  for (uint8_t r = 0; r < region_count; ++r) {
    IREE_RETURN_IF_ERROR(
        loom_private_storage_copy_state(builder, state, &alternatives[r]));
    if (event->regions[r]) {
      IREE_RETURN_IF_ERROR(loom_private_storage_flow_region(
          builder, event->regions[r], alternatives[r]));
    }
  }
  loom_private_storage_signature_t* signature = NULL;
  IREE_RETURN_IF_ERROR(
      loom_private_storage_new_signature(builder, op, NULL, &signature));
  signature->region_count = region_count;
  loom_private_storage_transport_t** tail = &signature->transports;
  for (iree_host_size_t i = 0; i < event->writes.count; ++i) {
    const iree_host_size_t c = event->writes.indices[i];
    bool identical = true;
    for (uint8_t r = 1; r < region_count; ++r) {
      identical &= alternatives[r][c] == alternatives[0][c];
    }
    if (identical) {
      state[c] = alternatives[0][c];
      continue;
    }
    loom_private_storage_transport_t* transport = NULL;
    IREE_RETURN_IF_ERROR(loom_private_storage_new_transport(
        builder, &builder->plan->cells[c], region_count, &transport));
    IREE_RETURN_IF_ERROR(loom_private_storage_new_value(
        builder, LOOM_VALUE_ID_INVALID, region_count, transport,
        &transport->result));
    for (uint8_t r = 0; r < region_count; ++r) {
      transport->outgoing[r] = alternatives[r][c];
      transport->result->inputs[r] = alternatives[r][c];
    }
    *tail = transport;
    tail = &transport->next;
    state[c] = transport->result;
  }
  loom_private_storage_append_signature(builder, signature);
  return iree_ok_status();
}

static iree_status_t loom_private_storage_flow_loop(
    loom_private_storage_builder_t* builder,
    const loom_private_storage_event_t* event, loom_loop_like_t loop,
    loom_private_storage_value_t** state) {
  loom_private_storage_signature_t* signature = NULL;
  IREE_RETURN_IF_ERROR(
      loom_private_storage_new_signature(builder, event->op, NULL, &signature));
  signature->region_count = event->region_count;
  loom_private_storage_value_t** recurring = NULL;
  IREE_RETURN_IF_ERROR(
      loom_private_storage_copy_state(builder, state, &recurring));
  const bool conditional = loom_loop_like_condition_region(loop) != NULL;
  loom_private_storage_transport_t** tail = &signature->transports;
  for (iree_host_size_t i = 0; i < event->writes.count; ++i) {
    const iree_host_size_t c = event->writes.indices[i];
    loom_private_storage_transport_t* transport = NULL;
    IREE_RETURN_IF_ERROR(loom_private_storage_new_transport(
        builder, &builder->plan->cells[c], event->op->region_count,
        &transport));
    transport->initial = state[c];
    IREE_RETURN_IF_ERROR(loom_private_storage_new_value(
        builder, LOOM_VALUE_ID_INVALID, 2, transport, &transport->entry));
    transport->entry->inputs[0] = state[c];
    recurring[c] = transport->entry;
    if (conditional) {
      IREE_RETURN_IF_ERROR(loom_private_storage_new_value(
          builder, LOOM_VALUE_ID_INVALID, 1, transport, &transport->body));
    }
    IREE_RETURN_IF_ERROR(loom_private_storage_new_value(
        builder, LOOM_VALUE_ID_INVALID, 1, transport, &transport->result));
    *tail = transport;
    tail = &transport->next;
  }
  if (conditional) {
    const uint8_t condition_index = loop.vtable->condition_region_index;
    IREE_RETURN_IF_ERROR(loom_private_storage_flow_region(
        builder, event->regions[condition_index], recurring));
    for (loom_private_storage_transport_t* t = signature->transports; t;
         t = t->next) {
      t->outgoing[condition_index] = recurring[t->cell->index];
      t->body->inputs[0] = recurring[t->cell->index];
      t->result->inputs[0] = recurring[t->cell->index];
      recurring[t->cell->index] = t->body;
    }
  }
  const uint8_t body_index = loop.vtable->body_region_index;
  IREE_RETURN_IF_ERROR(loom_private_storage_flow_region(
      builder, event->regions[body_index], recurring));
  for (loom_private_storage_transport_t* t = signature->transports; t;
       t = t->next) {
    t->outgoing[body_index] = recurring[t->cell->index];
    t->entry->inputs[1] = recurring[t->cell->index];
    if (!conditional) {
      t->result->inputs[0] = t->entry;
    }
    state[t->cell->index] = t->result;
  }
  loom_private_storage_append_signature(builder, signature);
  return iree_ok_status();
}

static iree_status_t loom_private_storage_flow_events(
    loom_private_storage_builder_t* builder,
    loom_private_storage_event_t* event, loom_private_storage_value_t** state) {
  iree_status_t status = iree_ok_status();
  for (; event && iree_status_is_ok(status); event = event->next) {
    if (event->kind == LOOM_PRIVATE_STORAGE_COPY) {
      const loom_private_storage_copy_t* copy = event->copy;
      for (iree_host_size_t i = 0; i < copy->cell_count; ++i) {
        const loom_private_storage_cell_t* source = copy->source_cells[i];
        state[copy->cell_begin + i] = source ? state[source->index] : NULL;
      }
      continue;
    }
    if (event->kind == LOOM_PRIVATE_STORAGE_RESET) {
      for (iree_host_size_t i = 0; i < event->allocation->cell_count; ++i) {
        state[event->allocation->cell_begin + i] = NULL;
      }
      continue;
    }
    if (event->kind == LOOM_PRIVATE_STORAGE_ACCESS) {
      loom_private_storage_access_t* access = event->access;
      if (!access->cell || !access->allocation->selected) {
        continue;
      }
      const iree_host_size_t cell = access->cell->index;
      if (access->kind == LOOM_MEMORY_ACCESS_OPERATION_LOAD) {
        access->value = state[cell];
        const loom_value_ordinal_t ordinal = loom_local_value_domain_ordinal(
            &builder->plan->domain, access->payload);
        builder->plan->loads[ordinal] = access;
      } else {
        status = loom_private_storage_source_value(builder, access->payload,
                                                   &access->value);
        state[cell] = access->value;
      }
      continue;
    }
    loom_loop_like_t loop =
        loom_loop_like_cast(builder->plan->module, event->op);
    const iree_arena_checkpoint_t checkpoint =
        iree_arena_checkpoint_save(builder->scratch_arena);
    if (loom_loop_like_isa(loop)) {
      status = loom_private_storage_flow_loop(builder, event, loop, state);
    } else if (loom_region_branch_isa(
                   loom_region_branch_cast(builder->plan->module, event->op))) {
      status = loom_private_storage_flow_branch(builder, event, state);
    }
    iree_arena_checkpoint_restore(&checkpoint);
  }
  return status;
}

static iree_status_t loom_private_storage_flow_region_impl(
    loom_private_storage_builder_t* builder,
    const loom_private_storage_region_t* region,
    loom_private_storage_value_t** state) {
  if (region->region->block_count == 1 &&
      (!region->graph || region->graph->edge_count == 0)) {
    return loom_private_storage_flow_events(builder, region->events[0], state);
  }
  if (!region->graph) {
    // A function can contain disconnected blocks without any CFG edges. Each
    // block starts with independent state; definitions do not cross between
    // those blocks merely because they are adjacent in the region's storage.
    for (uint16_t b = 0; b < region->region->block_count; ++b) {
      loom_private_storage_value_t** block_state = NULL;
      IREE_RETURN_IF_ERROR(
          loom_private_storage_copy_state(builder, state, &block_state));
      IREE_RETURN_IF_ERROR(loom_private_storage_flow_events(
          builder, region->events[b], block_state));
    }
    return iree_ok_status();
  }
  const loom_cfg_graph_t* graph = region->graph;
  loom_private_storage_value_t*** exits = NULL;
  loom_private_storage_signature_t** signatures = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(builder->scratch_arena, graph->block_count,
                                sizeof(*exits), (void**)&exits));
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(builder->scratch_arena, graph->block_count,
                                sizeof(*signatures), (void**)&signatures));
  memset(signatures, 0, graph->block_count * sizeof(*signatures));
  for (uint16_t b = 0; b < graph->block_count; ++b) {
    IREE_RETURN_IF_ERROR(
        loom_private_storage_copy_state(builder, state, &exits[b]));
    if (b == 0) {
      continue;
    }
    loom_private_storage_signature_t* signature = NULL;
    IREE_RETURN_IF_ERROR(loom_private_storage_new_signature(
        builder, NULL, loom_region_block(region->region, b), &signature));
    signatures[b] = signature;
    const loom_cfg_edge_index_span_t predecessors =
        loom_cfg_graph_predecessor_edges(graph, b);
    signature->predecessor_count = predecessors.count;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        builder->plan->arena, predecessors.count,
        sizeof(*signature->predecessors), (void**)&signature->predecessors));
    for (iree_host_size_t p = 0; p < predecessors.count; ++p) {
      const loom_cfg_edge_info_t* edge =
          loom_cfg_graph_edge(graph, predecessors.values[p]);
      signature->predecessors[p] = (loom_private_storage_predecessor_t){
          .terminator = (loom_op_t*)edge->terminator,
          .successor_index = edge->successor_index};
    }
    loom_private_storage_transport_t** tail = &signature->transports;
    for (iree_host_size_t i = 0; i < region->writes.count; ++i) {
      const iree_host_size_t c = region->writes.indices[i];
      loom_private_storage_transport_t* transport = NULL;
      IREE_RETURN_IF_ERROR(loom_private_storage_new_transport(
          builder, &builder->plan->cells[c], predecessors.count, &transport));
      IREE_RETURN_IF_ERROR(loom_private_storage_new_value(
          builder, LOOM_VALUE_ID_INVALID, predecessors.count, transport,
          &transport->entry));
      exits[b][c] = transport->entry;
      *tail = transport;
      tail = &transport->next;
    }
  }
  // Block order is not dominance order. All entry definitions exist before any
  // block is interpreted; backedges are attached only after every exit exists.
  for (uint16_t b = 0; b < graph->block_count; ++b) {
    IREE_RETURN_IF_ERROR(
        loom_private_storage_flow_events(builder, region->events[b], exits[b]));
  }
  for (uint16_t b = 1; b < graph->block_count; ++b) {
    loom_private_storage_signature_t* signature = signatures[b];
    const loom_cfg_edge_index_span_t predecessors =
        loom_cfg_graph_predecessor_edges(graph, b);
    for (loom_private_storage_transport_t* t = signature->transports; t;
         t = t->next) {
      for (iree_host_size_t p = 0; p < predecessors.count; ++p) {
        const loom_cfg_edge_info_t* edge =
            loom_cfg_graph_edge(graph, predecessors.values[p]);
        t->outgoing[p] = exits[edge->source_block_index][t->cell->index];
        t->entry->inputs[p] = t->outgoing[p];
      }
    }
    loom_private_storage_append_signature(builder, signature);
  }
  return iree_ok_status();
}

static iree_status_t loom_private_storage_flow_region(
    loom_private_storage_builder_t* builder,
    const loom_private_storage_region_t* region,
    loom_private_storage_value_t** state) {
  const iree_arena_checkpoint_t checkpoint =
      iree_arena_checkpoint_save(builder->scratch_arena);
  iree_status_t status =
      loom_private_storage_flow_region_impl(builder, region, state);
  iree_arena_checkpoint_restore(&checkpoint);
  return status;
}

loom_private_storage_value_t* loom_private_storage_value_resolve(
    loom_private_storage_value_t* value) {
  if (!value) {
    return NULL;
  }
  loom_private_storage_value_t* representative = value;
  while (representative->representative != representative) {
    representative = representative->representative;
  }
  while (value->representative != representative) {
    loom_private_storage_value_t* next = value->representative;
    value->representative = representative;
    value = next;
  }
  return representative;
}

static iree_status_t loom_private_storage_visit_inputs(
    void* user_data, iree_host_size_t ordinal,
    loom_scc_successor_callback_t successor) {
  loom_private_storage_builder_t* builder = user_data;
  const loom_private_storage_value_t* value = builder->nodes[ordinal];
  for (iree_host_size_t i = 0; i < value->input_count; ++i) {
    if (value->inputs[i]) {
      IREE_RETURN_IF_ERROR(
          successor.fn(successor.user_data, value->inputs[i]->ordinal));
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_private_storage_solve(
    loom_private_storage_builder_t* builder) {
  loom_private_storage_plan_t* plan = builder->plan;
  if (!builder->node_count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      plan->arena, builder->node_count, sizeof(*builder->anchors),
      (void**)&builder->anchors));
  memset(builder->anchors, 0, builder->node_count * sizeof(*builder->anchors));
  for (loom_private_storage_signature_t* s = plan->signatures; s; s = s->next) {
    loom_op_t* anchor = s->op ? s->op : s->block->first_op;
    for (loom_private_storage_transport_t* t = s->transports; t; t = t->next) {
      if (t->entry) {
        builder->anchors[t->entry->ordinal] = anchor;
      }
      if (t->body) {
        builder->anchors[t->body->ordinal] = anchor;
      }
      if (t->result) {
        builder->anchors[t->result->ordinal] = anchor;
      }
    }
  }
  loom_scc_list_t components;
  const loom_scc_graph_t graph = {
      .node_count = builder->node_count,
      .visit_successors = {loom_private_storage_visit_inputs, builder}};
  IREE_RETURN_IF_ERROR(
      loom_scc_compute(&graph, NULL, plan->arena, &components));
  iree_host_size_t* component_indices = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      plan->arena, builder->node_count, sizeof(*component_indices),
      (void**)&component_indices));
  for (iree_host_size_t c = 0; c < components.count; ++c) {
    for (iree_host_size_t n = 0; n < components.values[c].node_count; ++n) {
      component_indices[components.values[c].nodes[n]] = c;
    }
  }
  for (iree_host_size_t c = 0; c < components.count; ++c) {
    const loom_scc_t* component = &components.values[c];
    bool initialized = true;
    bool has_external = false;
    bool same = true;
    loom_private_storage_value_t* candidate = NULL;
    for (iree_host_size_t n = 0; n < component->node_count; ++n) {
      loom_private_storage_value_t* value = builder->nodes[component->nodes[n]];
      if (value->source != LOOM_VALUE_ID_INVALID) {
        has_external = true;
        candidate = value;
        continue;
      }
      if (value->input_count == 0) {
        initialized = false;
      }
      for (iree_host_size_t i = 0; i < value->input_count; ++i) {
        loom_private_storage_value_t* input = value->inputs[i];
        if (!input) {
          initialized = false;
          continue;
        }
        if (component_indices[input->ordinal] == c) {
          continue;
        }
        has_external = true;
        input = loom_private_storage_value_resolve(input);
        initialized &= input->initialized;
        if (!candidate) {
          candidate = input;
        }
        same &= candidate == input;
      }
    }
    initialized &= has_external;
    bool fold = initialized && same && candidate &&
                candidate->source != LOOM_VALUE_ID_INVALID;
    for (iree_host_size_t n = 0; n < component->node_count && fold; ++n) {
      loom_op_t* anchor = builder->anchors[component->nodes[n]];
      if (anchor) {
        fold = loom_value_is_available_before_op(&builder->dominance,
                                                 candidate->source, anchor);
      }
    }
    for (iree_host_size_t n = 0; n < component->node_count; ++n) {
      loom_private_storage_value_t* value = builder->nodes[component->nodes[n]];
      value->initialized = initialized;
      if (fold) {
        value->representative = candidate;
      } else if (component->is_cycle) {
        // A store supplies a leaf. Only a path that keeps the incoming
        // value can cycle through the graph of reaching definitions.
        value->transport->conditional_update = true;
      }
    }
  }
  return iree_ok_status();
}

// Charge each vector separately. Short values can be restricted to a subset
// of the same physical bank, and cannot share the unused part of a carrier.
static bool loom_private_storage_charge_vector(
    loom_low_vector_register_bank_t bank, uint64_t bytes, uint32_t* remaining) {
  const uint64_t cost =
      bytes <= bank.carrier_bytes / 2
          ? bank.narrow_carrier_cost
          : (bytes + bank.carrier_bytes - 1) / bank.carrier_bytes;
  if (cost > *remaining) {
    return false;
  }
  *remaining -= (uint32_t)cost;
  return true;
}

// Count the original vector prefix in the same bank as newly carried cells.
// An unknown or oversized prefix leaves no space for optional promotion.
static bool loom_private_storage_vector_prefix_fits(
    const loom_module_t* module, const loom_value_id_t* values, uint16_t count,
    loom_low_vector_register_bank_t bank, uint32_t remaining) {
  for (uint16_t i = 0; i < count; ++i) {
    const loom_type_t type = loom_module_value_type(module, values[i]);
    if (!loom_type_is_vector(type)) {
      continue;
    }
    const int32_t bits =
        loom_scalar_type_bitwidth(loom_type_element_type(type));
    uint64_t lanes = 0;
    if (bits <= 0 || !loom_type_static_element_count(type, &lanes) ||
        lanes > UINT32_MAX) {
      return false;
    }
    const uint64_t bytes = (lanes * bits + 7) / 8;
    if (!loom_private_storage_charge_vector(bank, bytes, &remaining)) {
      return false;
    }
  }
  return true;
}

// Incoming and outgoing values can coexist until parallel copies complete.
// Budget both versions at each join, including all contributing allocations.
// Identical reaching values and straight-line forwarding need no extra slots.
static bool loom_private_storage_vector_signature_fits(
    const loom_module_t* module, const loom_private_storage_signature_t* s,
    loom_low_vector_register_bank_t bank) {
  uint32_t remaining = bank.carrier_count / 2;
  for (const loom_private_storage_transport_t* t = s->transports; t;
       t = t->next) {
    if (!loom_private_storage_transport_selected(t) ||
        !loom_type_is_vector(t->cell->type)) {
      continue;
    }
    const uint64_t bytes = t->cell->end - t->cell->begin;
    if (!loom_private_storage_charge_vector(bank, bytes, &remaining)) {
      return false;
    }
  }
  if (remaining == bank.carrier_count / 2) {
    return true;
  }
  if (s->block) {
    return loom_private_storage_vector_prefix_fits(
        module, s->block->arg_ids, s->block->arg_count, bank, remaining);
  }
  // A condition-controlled loop can carry different types at its two joins.
  const loom_loop_like_t loop = loom_loop_like_cast(module, s->op);
  if (loom_loop_like_isa(loop) && !loom_loop_like_has_counted_range(loop)) {
    const loom_value_slice_t initial = loom_loop_like_iter_args(loop);
    if (!loom_private_storage_vector_prefix_fits(
            module, initial.values, initial.count, bank, remaining)) {
      return false;
    }
  }
  return loom_private_storage_vector_prefix_fits(
      module, loom_op_const_results(s->op), s->op->result_count, bank,
      remaining);
}

static void loom_private_storage_limit_vector_transport(
    loom_private_storage_plan_t* plan, loom_low_vector_register_bank_t bank) {
  for (const loom_private_storage_signature_t* s = plan->signatures; s;
       s = s->next) {
    if (loom_private_storage_vector_signature_fits(plan->module, s, bank)) {
      continue;
    }
    for (loom_private_storage_transport_t* t = s->transports; t; t = t->next) {
      if (t->live && loom_type_is_vector(t->cell->type)) {
        t->cell->allocation->selected = false;
      }
    }
  }
}

static iree_status_t loom_private_storage_select_live(
    const loom_pass_t* pass, loom_private_storage_builder_t* builder) {
  loom_private_storage_plan_t* plan = builder->plan;
  loom_private_storage_value_t** pending = NULL;
  bool* visited = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      plan->arena, builder->node_count, sizeof(*pending), (void**)&pending));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      plan->arena, builder->node_count, sizeof(*visited), (void**)&visited));
  if (builder->node_count) {
    memset(visited, 0, builder->node_count * sizeof(*visited));
  }
  iree_host_size_t count = 0;
  for (loom_private_storage_access_t* a = plan->accesses; a; a = a->next) {
    if (!a->cell || !a->cell->allocation->selected ||
        a->kind != LOOM_MEMORY_ACCESS_OPERATION_LOAD) {
      continue;
    }
    loom_private_storage_value_t* value =
        loom_private_storage_value_resolve(a->value);
    if (!value || !value->initialized) {
      a->cell->allocation->selected = false;
    } else if (!visited[value->ordinal]) {
      visited[value->ordinal] = true;
      pending[count++] = value;
    }
  }
  bool has_vector_transport = false;
  loom_low_vector_register_bank_t bank = {0};
  while (count) {
    loom_private_storage_value_t* value = pending[--count];
    loom_private_storage_transport_t* transport = value->transport;
    if (!transport || transport->live ||
        !transport->cell->allocation->selected) {
      continue;
    }
    if (loom_type_is_vector(transport->cell->type)) {
      if (!has_vector_transport) {
        bank = loom_low_pass_capability_vector_register_bank(
            loom_low_pass_capability_from_pass(pass),
            loom_target_function_version_target_facts(pass->function_version));
        has_vector_transport = true;
      }
      if (bank.prefer_conditional_stores && transport->conditional_update) {
        transport->cell->allocation->selected = false;
        continue;
      }
    }
    transport->live = true;
    // A loop slot is a complete recurrence tuple even if only its result is
    // read. Admission includes its initial, condition, and backedge values.
    loom_private_storage_value_t* definitions[] = {
        transport->entry, transport->body, transport->result};
    for (iree_host_size_t d = 0; d < IREE_ARRAYSIZE(definitions); ++d) {
      loom_private_storage_value_t* definition = definitions[d];
      if (!definition) {
        continue;
      }
      if (!definition->initialized) {
        transport->cell->allocation->selected = false;
      }
      for (iree_host_size_t i = 0; i < definition->input_count; ++i) {
        loom_private_storage_value_t* input =
            loom_private_storage_value_resolve(definition->inputs[i]);
        if (input && !visited[input->ordinal]) {
          visited[input->ordinal] = true;
          pending[count++] = input;
        }
      }
    }
  }
  if (bank.carrier_count) {
    loom_private_storage_limit_vector_transport(plan, bank);
  }
  return iree_ok_status();
}

static iree_status_t loom_private_storage_add_cfg_graph(
    void* user_data, const loom_cfg_graph_t* graph) {
  return loom_dominance_info_add_cfg_graph(user_data, graph, NULL);
}

static iree_status_t loom_private_storage_analyze(
    loom_pass_t* pass, loom_func_like_t function,
    loom_private_storage_plan_t* plan, iree_arena_allocator_t* scratch_arena) {
  IREE_RETURN_IF_ERROR(loom_local_value_domain_acquire_for_region_tree(
      plan->module, loom_func_like_body(function), plan->arena, &plan->domain));
  loom_value_fact_table_t* facts = NULL;
  IREE_RETURN_IF_ERROR(loom_pass_value_facts_acquire(
      pass, plan->module, loom_pass_value_fact_scope_function(function),
      &facts));
  loom_private_storage_builder_t builder = {
      .plan = plan,
      .scratch_arena = scratch_arena,
      .facts = facts,
      .dominance = {.module = plan->module, .arena = plan->arena}};
  IREE_RETURN_IF_ERROR(loom_value_fact_table_enumerate_cfg_graphs(
      facts, (loom_value_fact_cfg_graph_callback_t){
                 .user_data = &builder.dominance,
                 .fn = loom_private_storage_add_cfg_graph}));
  const iree_host_size_t value_count = plan->domain.value_count;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(plan->arena, value_count,
                                                 sizeof(*builder.allocations),
                                                 (void**)&builder.allocations));
  memset(builder.allocations, 0, value_count * sizeof(*builder.allocations));
  for (loom_private_storage_allocation_t* a = plan->allocations; a;
       a = a->next) {
    const loom_value_id_t root = loom_buffer_alloca_result(a->op);
    builder.allocations[loom_local_value_domain_ordinal(&plan->domain, root)] =
        a;
    const loom_value_facts_t size = loom_value_fact_table_lookup(
        facts, loom_buffer_alloca_byte_length(a->op));
    a->selected = loom_value_facts_is_exact(size) && size.range_lo > 0;
    a->byte_count = a->selected ? size.range_lo : 0;
  }
  loom_symbolic_expr_context_t expressions;
  loom_symbolic_expr_context_initialize(plan->module, &plan->domain, facts,
                                        plan->arena, &expressions);
  IREE_RETURN_IF_ERROR(loom_view_region_table_initialize(
      &plan->domain, &expressions, &builder.regions));
  IREE_RETURN_IF_ERROR(loom_view_region_table_analyze(&builder.regions));
  for (iree_host_size_t i = 0; i < builder.regions.region_count; ++i) {
    const loom_view_region_t* region = &builder.regions.regions[i];
    loom_private_storage_allocation_t* allocation =
        loom_private_storage_allocation(&builder, region->root_value_id);
    if (allocation && region->byte_origin_value_id != region->root_value_id) {
      // Accesses through an interior handle cannot be assigned byte cells of
      // the allocation without knowing the displacement between the handles.
      allocation->selected = false;
      allocation->write_only = false;
    }
    builder.allocations[loom_local_value_domain_ordinal(
        &plan->domain, region->view_value_id)] = allocation;
  }
  for (iree_host_size_t i = 0; i < value_count; ++i) {
    loom_private_storage_allocation_t* allocation = builder.allocations[i];
    if (!allocation) {
      continue;
    }
    loom_value_id_t value = plan->domain.value_ids[i];
    if (loom_value_has_attribute_uses(loom_module_value(plan->module, value)) ||
        loom_module_value_has_type_uses(plan->module, value)) {
      allocation->selected = false;
      allocation->write_only = false;
    }
  }
  loom_private_storage_region_t* region = NULL;
  IREE_RETURN_IF_ERROR(loom_private_storage_collect_region(
      &builder, loom_func_like_body(function), true, &region));
  IREE_RETURN_IF_ERROR(loom_private_storage_partition(plan, &builder.intervals,
                                                      builder.scratch_arena));
  if (!plan->cell_count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_private_storage_index_writes(&builder, region));
  iree_arena_reset(scratch_arena);
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      plan->arena, value_count, sizeof(*plan->values), (void**)&plan->values));
  memset(plan->values, 0, value_count * sizeof(*plan->values));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      plan->arena, value_count, sizeof(*plan->loads), (void**)&plan->loads));
  memset(plan->loads, 0, value_count * sizeof(*plan->loads));
  loom_private_storage_value_t** state = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      scratch_arena, plan->cell_count, sizeof(*state), (void**)&state));
  memset(state, 0, plan->cell_count * sizeof(*state));
  IREE_RETURN_IF_ERROR(
      loom_private_storage_flow_region(&builder, region, state));
  IREE_RETURN_IF_ERROR(loom_private_storage_solve(&builder));
  IREE_RETURN_IF_ERROR(loom_private_storage_select_live(pass, &builder));
  if (plan->copies) {
    loom_private_storage_resolve_copy_selection(plan);
  }
  return iree_ok_status();
}

iree_status_t loom_private_storage_plan_build(
    loom_pass_t* pass, loom_module_t* module, loom_func_like_t function,
    loom_private_storage_plan_t* out_plan) {
  *out_plan =
      (loom_private_storage_plan_t){.module = module, .arena = pass->arena};
  loom_walk_result_t result = LOOM_WALK_CONTINUE;
  IREE_RETURN_IF_ERROR(loom_walk_function(
      module, function, LOOM_WALK_PRE_ORDER,
      (loom_walk_callback_t){loom_private_storage_collect_allocation, out_plan},
      &result));
  if (!out_plan->allocations) {
    return iree_ok_status();
  }
  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(pass->arena->block_pool, &scratch_arena);
  iree_status_t status =
      loom_private_storage_analyze(pass, function, out_plan, &scratch_arena);
  iree_arena_deinitialize(&scratch_arena);
  return status;
}

void loom_private_storage_plan_release(loom_private_storage_plan_t* plan) {
  if (loom_local_value_domain_is_acquired(&plan->domain)) {
    loom_local_value_domain_release(&plan->domain);
  }
}
