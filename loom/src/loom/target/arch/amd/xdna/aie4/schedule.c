// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/schedule.h"

#include "loom/analysis/source_storage_packing.h"

static void loom_aie4_reserve_sram(
    loom_aie4_schedule_t* schedule, const loom_xdna_array_family_t* family,
    const loom_pipeline_resource_memory_t* memory, uint32_t end) {
  const loom_xdna_tile_coordinate_t tile = {(uint16_t)memory->coordinates[0],
                                            (uint16_t)memory->coordinates[1]};
  uint32_t* extent;
  if (loom_xdna_array_tile_facts(family, tile)->kind ==
      LOOM_XDNA_TILE_KIND_MEMORY) {
    extent = &schedule->column_bytes[tile.column];
    end = (uint32_t)iree_host_align(end, 4);
  } else {
    extent = &schedule->resident_bytes[loom_xdna_array_physical_tile_index(
        family, tile)];
  }
  *extent = iree_max(*extent, end);
}

iree_status_t loom_aie4_schedule_initialize(
    const loom_pipeline_invocations_t* invocations,
    const loom_pipeline_realization_inventory_t* inventory,
    const loom_xdna_array_family_t* family, bool column_programs,
    iree_arena_allocator_t* arena, loom_aie4_schedule_t* out_schedule) {
  *out_schedule = (loom_aie4_schedule_t){
      .invocations = invocations, .independent_columns = column_programs};
  const loom_pipeline_lifetimes_t* lifetimes = &invocations->lifetimes;
  if (!lifetimes->has_serial) {
    out_schedule->count = invocations->worker_count;
    for (iree_host_size_t i = 0; i < inventory->memory_count; ++i) {
      const loom_pipeline_resource_memory_t* memory = &inventory->memories[i];
      const uint32_t length = (uint32_t)loom_source_storage_packing_requirement(
                                  inventory->pools[memory->pool_index].packing)
                                  .byte_length;
      loom_aie4_reserve_sram(out_schedule, family, memory, length);
    }
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, invocations->worker_count, sizeof(*out_schedule->workers),
      (void**)&out_schedule->workers));
  loom_aie4_scope_t* scopes;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, lifetimes->count, sizeof(*scopes), (void**)&scopes));
  for (iree_host_size_t i = 0; i < lifetimes->count; ++i) {
    scopes[i] = (loom_aie4_scope_t){.child = lifetimes->nodes[i].first_child};
  }
  for (iree_host_size_t i = 0; i < invocations->count; ++i) {
    const loom_pipeline_invocation_t* entry = invocations->entries[i];
    scopes[lifetimes->owners[i]].activation =
        !entry->parent || entry->schedule
            ? i
            : scopes[lifetimes->owners[entry->parent->ordinal]].activation;
  }
  out_schedule->scopes = scopes;
  out_schedule->changed = true;
  return iree_ok_status();
}

// Count a child only when its first independently progressing strand arrives.
// Empty constructions and transfers owned by a core do not hold a join open.
void loom_aie4_schedule_include(loom_aie4_schedule_t* schedule,
                                iree_host_size_t worker, uint32_t column) {
  const loom_pipeline_lifetime_t* nodes =
      schedule->invocations->lifetimes.nodes;
  const iree_host_size_t owner = loom_aie4_scope_owner(schedule, worker);
  if (schedule->independent_columns) {
    // Each participating column propagates through a scope once.
    const uint32_t bit = 1u << column;
    for (iree_host_size_t i = owner;
         i != IREE_HOST_SIZE_MAX && !(schedule->scopes[i].columns & bit);
         i = nodes[i].parent) {
      schedule->scopes[i].columns |= bit;
    }
  }
  for (iree_host_size_t i = owner; i != IREE_HOST_SIZE_MAX;
       i = nodes[i].parent) {
    if (schedule->scopes[i].pending++) {
      break;
    }
  }
}

void loom_aie4_schedule_finish(loom_aie4_schedule_t* schedule,
                               iree_host_size_t worker) {
  const loom_pipeline_lifetime_t* nodes =
      schedule->invocations->lifetimes.nodes;
  for (iree_host_size_t i = loom_aie4_scope_owner(schedule, worker);
       i != IREE_HOST_SIZE_MAX; i = nodes[i].parent) {
    if (--schedule->scopes[i].pending) {
      if (nodes[i].kind == LOOM_PIPELINE_LIFETIME_SERIAL) {
        const uint32_t columns = schedule->scopes[i].columns;
        schedule->join_columns |= (columns & (columns - 1)) != 0;
      }
      break;
    }
    schedule->changed = true;
  }
}

// Ascend after the only eligible child of a serial group. A concurrent
// group instead visits every sibling before returning to its own parent.
static iree_host_size_t loom_aie4_next_scope(
    const loom_pipeline_lifetime_t* nodes, iree_host_size_t i) {
  while (nodes[i].parent != IREE_HOST_SIZE_MAX) {
    const iree_host_size_t parent = nodes[i].parent;
    if (nodes[parent].kind == LOOM_PIPELINE_LIFETIME_CONCURRENT &&
        nodes[i].next_sibling != IREE_HOST_SIZE_MAX) {
      return nodes[i].next_sibling;
    }
    i = parent;
  }
  return IREE_HOST_SIZE_MAX;
}

void loom_aie4_schedule_advance(
    loom_aie4_schedule_t* schedule,
    const loom_pipeline_realization_inventory_t* inventory,
    const loom_xdna_array_family_t* family) {
  schedule->changed = false;
  schedule->join_columns = false;
  schedule->count = 0;
  memset(schedule->resident_bytes, 0, sizeof(schedule->resident_bytes));
  memset(schedule->column_bytes, 0, sizeof(schedule->column_bytes));
  const loom_pipeline_invocations_t* invocations = schedule->invocations;
  const loom_pipeline_lifetime_t* nodes = invocations->lifetimes.nodes;
  iree_host_size_t i = 0;
  while (i != IREE_HOST_SIZE_MAX) {
    const loom_pipeline_lifetime_t* node = &nodes[i];
    loom_aie4_scope_t* scope = &schedule->scopes[i];
    if (!scope->pending) {
      i = loom_aie4_next_scope(nodes, i);
      continue;
    }
    if (node->kind == LOOM_PIPELINE_LIFETIME_SERIAL) {
      // A pending serial scope has at least one unfinished child.
      while (!schedule->scopes[scope->child].pending) {
        scope->child = nodes[scope->child].next_sibling;
      }
      i = scope->child;
      continue;
    }
    const loom_pipeline_invocation_t* entry = invocations->entries[node->owner];
    if (node->kind == LOOM_PIPELINE_LIFETIME_CONCURRENT) {
      // Parent storage outlives its own direct strands. A later child
      // may consume an outer FIFO record published by an earlier child.
      for (iree_host_size_t j = 0; j < entry->resources->allocation_count;
           ++j) {
        const loom_pipeline_storage_allocation_t* placement =
            &entry->storage[j];
        const uint32_t pool = placement->source->pool_index;
        const uint32_t end =
            (uint32_t)(placement->byte_offset + placement->source->byte_length);
        loom_aie4_reserve_sram(schedule, family, &inventory->memories[pool],
                               end);
      }
      i = node->first_child;
      continue;
    }
    for (iree_host_size_t j = 0; j < entry->resources->strand_count; ++j) {
      schedule->workers[schedule->count++] = entry->first_worker + j;
    }
    i = loom_aie4_next_scope(nodes, i);
  }
}
