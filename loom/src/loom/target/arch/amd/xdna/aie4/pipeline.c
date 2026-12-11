// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/pipeline.h"

#include "loom/analysis/source_storage_packing.h"
#include "loom/codegen/low/builder.h"
#include "loom/error/parameter.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/pipeline/ops.h"
#include "loom/pass/builder.h"
#include "loom/target/arch/amd/xdna/aie4/array_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/layout.h"
#include "loom/target/arch/amd/xdna/aie4/profile.h"
#include "loom/target/arch/amd/xdna/array/abi_layout.h"
#include "loom/target/arch/amd/xdna/array/invocation.h"
#include "loom/target/arch/amd/xdna/array/kernel_realization.h"
#include "loom/target/arch/amd/xdna/array/worker.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/util/cfg_execution.h"

typedef struct loom_aie4_action_t {
  // Selected native instruction.
  uint16_t descriptor;
  // Number of joined actions starting here, or zero for an interior action.
  uint16_t group_size;
  // Source effect used for diagnostics on the resulting array instruction.
  loom_location_id_t location;
  // Worker index, binding index or member count of a group instruction.
  uint64_t ordinal;
  // External byte displacement within the caller binding.
  uint64_t binding_offset;
  // Placement of the worker or SRAM endpoint in the admitted partition.
  loom_xdna_tile_coordinate_t tile;
  // Transfer displacement or first free SRAM byte for a worker.
  uint32_t tile_offset;
  // Size of the transferred span in bytes.
  uint32_t length;
  // Comparable alias scope when the binding itself is the storage root.
  loom_value_fact_alias_scope_id_t binding_scope;
} loom_aie4_action_t;

typedef struct loom_aie4_progress_t {
  // Next transport step or structural core block.
  iree_host_size_t next;
  // Steps including the run of a core worker.
  iree_host_size_t count;
  // Completed admissions and credit sites within the current core block.
  iree_host_size_t within_block;
  // Record slots by admission ordinal, or NULL when every FIFO is single-slot.
  uint32_t* slots;
  // Compute SRAM base in core address space. Zero for controller strands.
  uint32_t core_base;
  // Captured local buffers and views resolved in the same aperture.
  loom_xdna_worker_storage_t captures;
} loom_aie4_progress_t;

typedef struct loom_aie4_pipeline_t {
  // Pass owning temporary selection and source diagnostics.
  loom_pass_t* pass;
  // Admitted physical partition.
  const loom_xdna_array_family_t* family;
  // Placed SRAM selectable by construction.
  loom_pipeline_realization_inventory_t inventory;
  // Number of incoming buffer arguments, including unused arguments.
  uint16_t binding_count;
  // Physical storage by invocation channel.
  loom_xdna_channel_storage_t* channels;
  // Physical selection by worker index.
  loom_aie4_progress_t* workers;
  // Suffix of the next generated core address helper.
  uint32_t next_name;
  // Ordered finite actions.
  loom_aie4_action_t* actions;
  // Admitted prefix of actions.
  iree_host_size_t count;
  // Start of the open transfer group, or count at a phase boundary.
  iree_host_size_t first_transfer;
} loom_aie4_pipeline_t;

// A read may share any other read. Every write must be disjoint from all
// concurrent accesses in its address space. FIFO offsets are tile-relative.
// Different caller bindings can still alias unless their roots are disjoint.
static bool loom_aie4_transfers_independent(const loom_aie4_action_t* a,
                                            const loom_aie4_action_t* b) {
  const bool load_a = a->descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD;
  const bool load_b = b->descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD;
  if ((load_a || load_b) && a->tile.column == b->tile.column &&
      a->tile.row == b->tile.row &&
      a->tile_offset < b->tile_offset + b->length &&
      b->tile_offset < a->tile_offset + a->length) {
    return false;
  }
  if (load_a && load_b) {
    return true;
  }
  if (a->ordinal == b->ordinal) {
    return a->binding_offset >= b->binding_offset + b->length ||
           b->binding_offset >= a->binding_offset + a->length;
  }
  return a->binding_scope != LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE &&
         b->binding_scope != LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE &&
         a->binding_scope != b->binding_scope;
}

// Consume the canonical copy and channel ownership facts. A borrowed view's
// projection is relative to its admitted FIFO slot, while an external view
// is relative to the caller's binding.
static bool loom_aie4_select_copy(loom_aie4_pipeline_t* pipeline,
                                  const loom_module_t* module,
                                  const loom_pipeline_realization_t* source,
                                  const loom_pipeline_worker_t* worker,
                                  const loom_movement_request_t* copy,
                                  const uint32_t* slots) {
  const bool load =
      copy->source.memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL;
  const loom_movement_endpoint_t* external = load ? &copy->source : &copy->dest;
  const loom_movement_endpoint_t* local = load ? &copy->dest : &copy->source;
  const uint64_t length = copy->transferred_byte_count;
  if (copy->kind != LOOM_MOVEMENT_KIND_KERNEL_ASYNC_COPY ||
      !iree_any_bit_set(copy->flags, LOOM_MOVEMENT_REQUEST_STATIC_TRANSFER) ||
      external->memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL ||
      local->memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP ||
      !iree_any_bit_set(external->flags, LOOM_MOVEMENT_ENDPOINT_STATIC_BEGIN) ||
      external->static_begin_byte_offset < 0 || length > UINT32_MAX ||
      (uint64_t)external->static_begin_byte_offset >
          (UINT64_C(1) << 57) - length ||
      loom_movement_endpoint_minimum_byte_alignment(external) < 4) {
    return false;
  }
  const loom_type_t endpoints[] = {external->type, local->type};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(endpoints); ++i) {
    loom_storage_geometry_t geometry;
    loom_storage_geometry_span_t span;
    if (!loom_storage_geometry_query(&worker->facts.context, module,
                                     endpoints[i], &geometry) ||
        !loom_storage_geometry_measure(&geometry, 0, &span) ||
        !loom_storage_geometry_span_is_dense(&span)) {
      return false;
    }
  }
  const loom_block_t* entry =
      loom_region_entry_block(loom_func_like_body(source->function));
  const loom_value_t* root =
      loom_module_value(module, external->byte_origin_value_id);
  if (!loom_value_is_block_arg(root) || loom_value_def_block(root) != entry) {
    return false;
  }
  const loom_view_region_t* view;
  loom_channel_payload_record_t record;
  if (!loom_channel_completion_try_lookup_payload_record(
          &worker->completion, local->value_id, &record) ||
      !loom_view_region_table_try_lookup(
          &worker->asynchronous.movement.view_regions, local->value_id,
          &view) ||
      !loom_symbolic_expr_is_constant(&view->projection_byte_offset)) {
    return false;
  }
  const loom_channel_identity_t* identity =
      loom_channel_plan_channel(&worker->channels, record.value_id);
  const iree_host_size_t channel =
      loom_pipeline_invocations_channel_index(&source->invocations, identity);
  const loom_xdna_channel_storage_t storage = pipeline->channels[channel];
  const int64_t projection = view->projection_byte_offset.facts.range_lo;
  if (projection < 0 || (uint64_t)projection + length > storage.length) {
    return false;
  }
  uint32_t slot = 0;
  if (slots) {
    const loom_value_ordinal_t ordinal =
        loom_local_value_domain_ordinal(&worker->value_domain, record.value_id);
    slot = slots[worker->channels.admissions[ordinal]];
  }
  const uint64_t offset =
      storage.offset + slot * storage.stride + (uint64_t)projection;
  const uint64_t address = (uint64_t)external->static_begin_byte_offset;
  if ((offset | address | length) & 3u) {
    return false;
  }
  const uint64_t* tile = pipeline->inventory.memories[storage.pool].coordinates;
  loom_aie4_action_t* action = &pipeline->actions[pipeline->count];
  *action = (loom_aie4_action_t){
      .descriptor = load ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD
                         : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_STORE,
      .location = copy->op->location,
      .ordinal = loom_value_def_index(root),
      .tile = {(uint16_t)tile[0], (uint16_t)tile[1]},
      .binding_offset = address,
      .tile_offset = (uint32_t)offset,
      .length = (uint32_t)length,
      .binding_scope = external->root_value_id == external->byte_origin_value_id
                           ? external->alias_scope_id
                           : LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE};
  // Compare only the live group. Its size is bounded by the number of
  // distinct native selectors in a single issue window.
  if (pipeline->count - pipeline->first_transfer == LOOM_AIE4_DMA_SLOT_COUNT) {
    pipeline->first_transfer = pipeline->count;
  }
  for (iree_host_size_t i = pipeline->first_transfer; i < pipeline->count;
       ++i) {
    if (!loom_aie4_transfers_independent(&pipeline->actions[i], action)) {
      pipeline->first_transfer = pipeline->count;
      break;
    }
  }
  ++pipeline->actions[pipeline->first_transfer].group_size;
  ++pipeline->count;
  return true;
}

// A finite invocation begins with empty FIFOs. Static admissions consume
// exactly the credits associated with their completion prefixes.
typedef struct loom_aie4_cursor_t {
  // Strand whose uncompleted writes form the whole outstanding prefix.
  const loom_pipeline_worker_t* writer;
  // Strand whose uncompleted reads form the whole outstanding prefix.
  const loom_pipeline_worker_t* reader;
  // Number of slots reserved by producers.
  uint64_t reserved;
  // Prefix of records published.
  uint64_t published;
  // Number of slots acquired by consumers.
  uint64_t acquired;
  // Prefix of released records.
  uint64_t released;
} loom_aie4_cursor_t;

static bool loom_aie4_advance_channel(const loom_pipeline_realization_t* source,
                                      const loom_pipeline_worker_t* worker,
                                      const loom_channel_plan_action_t* action,
                                      loom_aie4_cursor_t* cursors,
                                      uint32_t* slots) {
  const iree_host_size_t index = loom_pipeline_invocations_channel_index(
      &source->invocations, action->channel);
  loom_aie4_cursor_t* cursor = &cursors[index];
  const uint64_t capacity =
      source->invocations.channels[index].source->capacity;
  const uint32_t credits =
      worker->completion.actions[action - worker->channels.actions].credits;
  uint64_t position = 0;
  switch (action->kind) {
    case LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE:
      if (cursor->reserved - cursor->released == capacity ||
          (cursor->reserved != cursor->published && cursor->writer != worker)) {
        return false;
      }
      cursor->writer = worker;
      position = cursor->reserved++;
      break;
    case LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE:
      if (cursor->acquired == cursor->published ||
          (cursor->acquired != cursor->released && cursor->reader != worker)) {
        return false;
      }
      cursor->reader = worker;
      position = cursor->acquired++;
      break;
    case LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH:
      cursor->published += credits;
      return true;
    case LOOM_CHANNEL_PLAN_ACTION_KIND_RELEASE:
      cursor->released += credits;
      return true;
    default:
      IREE_ASSERT_UNREACHABLE("unsupported action admitted to finite FIFO");
  }
  if (slots) {
    const loom_value_id_t record = loom_op_const_results(action->op)[0];
    slots[loom_local_value_domain_ordinal(&worker->value_domain, record)] =
        (uint32_t)(position % capacity);
  }
  return true;
}

// Select a materialized core or a sequence of controller transfers. Count
// actions here so ordering can append directly to its final storage.
static iree_status_t loom_aie4_select_strand(
    loom_aie4_pipeline_t* pipeline, const loom_module_t* module,
    const loom_pipeline_realization_t* source, iree_host_size_t i,
    iree_host_size_t* capacity, bool* out_valid) {
  loom_pass_t* pass = pipeline->pass;
  const loom_pipeline_invocations_t* invocations = &source->invocations;
  loom_aie4_progress_t* cursor = &pipeline->workers[i];
  *out_valid = false;
  const loom_pipeline_worker_t* worker = &source->workers[i];
  if (worker->rank != 2 || worker->axes[0].count != 1 ||
      worker->axes[1].count != 1 ||
      worker->axes[0].origin >= pipeline->family->column_count ||
      worker->axes[1].origin >= pipeline->family->row_count) {
    return loom_xdna_worker_reject(
        pass, worker->source->declaration,
        IREE_SV("one admitted tile per AIE4 strand"));
  }
  const bool core = !worker->transport.steps;
  if (worker->completion.requirement !=
          LOOM_CHANNEL_COMPLETION_REQUIREMENT_NONE ||
      (!core &&
       (worker->transport.repetitions != 1 || worker->transport.induction))) {
    return loom_xdna_worker_reject(
        pass, worker->source->declaration,
        IREE_SV("finite transfers and contiguous FIFO credits"));
  }
  const loom_xdna_tile_coordinate_t coord = {(uint16_t)worker->axes[0].origin,
                                             (uint16_t)worker->axes[1].origin};
  const loom_xdna_tile_facts_t* tile =
      loom_xdna_array_tile_facts(pipeline->family, coord);
  if (core && tile->kind != LOOM_XDNA_TILE_KIND_COMPUTE) {
    return loom_xdna_worker_reject(
        pass, worker->source->declaration,
        IREE_SV("a compute tile for the AIE4 worker"));
  }
  bool needs_slots = false;
  for (iree_host_size_t j = 0; j < worker->channels.action_count; ++j) {
    const loom_channel_plan_action_t* action = &worker->channels.actions[j];
    const uint16_t block = action->op->parent_block->region_index;
    if (core &&
        (!loom_cfg_execution_count_is_exact(&worker->execution_counts, block) ||
         worker->execution_counts.values[block] != 1)) {
      return loom_xdna_worker_reject(
          pass, action->op,
          IREE_SV("one execution of each FIFO action per core invocation"));
    }
    switch (action->kind) {
      case LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE:
      case LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE: {
        const iree_host_size_t channel =
            loom_pipeline_invocations_channel_index(invocations,
                                                    action->channel);
        needs_slots |= invocations->channels[channel].source->capacity > 1;
        if (core) {
          const loom_xdna_channel_storage_t storage =
              pipeline->channels[channel];
          const uint64_t* placement =
              pipeline->inventory.memories[storage.pool].coordinates;
          if (placement[0] != worker->axes[0].origin ||
              placement[1] != worker->axes[1].origin) {
            return loom_xdna_worker_reject(
                pass, action->op,
                IREE_SV("FIFO storage on the worker's own compute tile"));
          }
        }
        break;
      }
      case LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH:
      case LOOM_CHANNEL_PLAN_ACTION_KIND_RELEASE:
        break;
      default:
        return loom_xdna_worker_reject(pass, action->op,
                                       IREE_SV("ordinary FIFO admissions"));
    }
  }
  iree_host_size_t steps = worker->transport.count;
  if (core) {
    // Only FIFO sites need a structural visit. A channel-free worker has
    // no multiplicity or block-order requirement.
    steps = worker->channels.action_count
                ? worker->graph->reverse_postorder.count + 1
                : 1;
    ++*capacity;
  } else {
    for (iree_host_size_t j = 0; j < worker->transport.count; ++j) {
      if (worker->transport.steps[j].kind ==
          LOOM_PIPELINE_TRANSPORT_STEP_TRANSFER) {
        ++*capacity;
      }
    }
  }
  *cursor = (loom_aie4_progress_t){
      .count = steps,
      .core_base = core ? tile->memory.local_load_base : 0,
  };
  if (core) {
    bool valid = false;
    IREE_RETURN_IF_ERROR(loom_xdna_worker_select_storage(
        pass, module, pipeline->family, &pipeline->inventory, coord,
        invocations->workers[i].invocation, worker, &cursor->captures, &valid));
    if (!valid) {
      return iree_ok_status();
    }
  }

  if (needs_slots) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        pass->arena, worker->channels.value_count, sizeof(*cursor->slots),
        (void**)&cursor->slots));
  }
  *out_valid = true;
  return iree_ok_status();
}

// Each program runs to completion without controller intervention. Hold its
// payloads until DONE. No consumer or refilling producer may run against the
// backing until all the worker's accesses have finished.
static void loom_aie4_schedule_core(loom_aie4_pipeline_t* pipeline,
                                    const loom_pipeline_realization_t* source,
                                    iree_host_size_t index,
                                    loom_aie4_cursor_t* cursors) {
  const loom_pipeline_worker_t* worker = &source->workers[index];
  loom_aie4_progress_t* cursor = &pipeline->workers[index];
  // The source may place a successor before its predecessor. Assign
  // consecutive physical slots in execution order, including when a
  // blocked admission resumes in the middle of a block.
  const loom_channel_plan_t* plan = &worker->channels;
  while (cursor->next + 1 < cursor->count) {
    const uint16_t block = worker->block_order[cursor->next];
    const iree_host_size_t begin = plan->block_action_starts[block];
    const iree_host_size_t end = plan->block_action_starts[block + 1];
    for (iree_host_size_t j = begin + cursor->within_block; j < end; ++j) {
      const loom_channel_plan_action_t* action = &plan->actions[j];
      if ((action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE ||
           action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE) &&
          !loom_aie4_advance_channel(source, worker, action, cursors,
                                     cursor->slots)) {
        cursor->within_block = j - begin;
        return;
      }
    }
    cursor->within_block = 0;
    ++cursor->next;
  }
  pipeline->actions[pipeline->count++] = (loom_aie4_action_t){
      .descriptor = AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_RUN,
      .location = worker->source->declaration->location,
      .ordinal = index,
      .tile = {(uint16_t)worker->axes[0].origin,
               (uint16_t)worker->axes[1].origin}};
  // Completion exposes the sum of the credits after DONE.
  for (iree_host_size_t j = 0; j < plan->action_count; ++j) {
    const loom_channel_plan_action_t* action = &plan->actions[j];
    if (action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH ||
        action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_RELEASE) {
      loom_aie4_advance_channel(source, worker, action, cursors, cursor->slots);
    }
  }
  ++cursor->next;
}

// Transport can yield between any two completed transfers. A blocked FIFO
// action stays at the head until a different strand produces its credit.
static bool loom_aie4_schedule_transport(
    loom_aie4_pipeline_t* pipeline, const loom_module_t* module,
    const loom_pipeline_realization_t* source, iree_host_size_t index,
    loom_aie4_cursor_t* cursors) {
  const loom_pipeline_worker_t* worker = &source->workers[index];
  loom_aie4_progress_t* cursor = &pipeline->workers[index];
  while (cursor->next < cursor->count) {
    const loom_pipeline_transport_step_t* step =
        &worker->transport.steps[cursor->next];
    if (step->kind == LOOM_PIPELINE_TRANSPORT_STEP_CHANNEL &&
        !loom_aie4_advance_channel(source, worker, step->source.channel,
                                   cursors, cursor->slots)) {
      break;
    }
    if (step->kind == LOOM_PIPELINE_TRANSPORT_STEP_TRANSFER &&
        !loom_aie4_select_copy(pipeline, module, source, worker,
                               &step->source.transfer->request,
                               cursor->slots)) {
      return false;
    }
    ++cursor->next;
  }
  return true;
}

static iree_status_t loom_aie4_select(void* user_data, loom_module_t* module,
                                      const loom_pipeline_realization_t* source,
                                      bool* out_valid) {
  loom_aie4_pipeline_t* pipeline = user_data;
  loom_pass_t* pass = pipeline->pass;
  *out_valid = false;
  if (source->resources.schedule_count || source->resources.composition_count) {
    return loom_xdna_worker_reject(pass, source->function.op,
                                   IREE_SV("a flat finite AIE4 construction"));
  }
  const loom_value_id_t* args =
      loom_func_like_arg_ids(source->function, &pipeline->binding_count);
  for (uint16_t i = 0; i < pipeline->binding_count; ++i) {
    if (!loom_type_is_buffer(loom_module_value_type(module, args[i]))) {
      return loom_xdna_worker_reject(
          pass, source->function.op,
          IREE_SV("buffer invocation arguments after specialization"));
    }
  }
  const loom_pipeline_invocations_t* invocations = &source->invocations;
  loom_aie4_cursor_t* cursors;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(pass->arena, invocations->channel_count,
                                sizeof(*cursors), (void**)&cursors));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pass->arena, invocations->channel_count, sizeof(*pipeline->channels),
      (void**)&pipeline->channels));
  for (iree_host_size_t i = 0; i < invocations->channel_count; ++i) {
    const loom_pipeline_invocation_channel_t* channel =
        &invocations->channels[i];
    if (!loom_xdna_channel_storage(channel, &pipeline->channels[i])) {
      return loom_xdna_worker_reject(
          pass, channel->source->binding,
          IREE_SV("specialized SRAM channel storage"));
    }
    cursors[i] = (loom_aie4_cursor_t){0};
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pass->arena, invocations->worker_count, sizeof(*pipeline->workers),
      (void**)&pipeline->workers));
  iree_host_size_t remaining = 0;
  iree_host_size_t capacity = 0;
  for (iree_host_size_t i = 0; i < invocations->worker_count; ++i) {
    bool valid;
    IREE_RETURN_IF_ERROR(loom_aie4_select_strand(pipeline, module, source, i,
                                                 &capacity, &valid));
    if (!valid) {
      return iree_ok_status();
    }
    remaining += pipeline->workers[i].count;
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(pass->arena, capacity,
                                                 sizeof(*pipeline->actions),
                                                 (void**)&pipeline->actions));
  // Include all allocations in the tile, even buffers only used by
  // another worker on the same tile.
  uint32_t resident_bytes[LOOM_AIE4_TILE_LIMIT];
  const loom_pipeline_realization_inventory_t* inventory = &pipeline->inventory;
  for (iree_host_size_t i = 0; i < inventory->memory_count; ++i) {
    const loom_pipeline_resource_memory_t* memory = &inventory->memories[i];
    const loom_xdna_tile_coordinate_t tile = {(uint16_t)memory->coordinates[0],
                                              (uint16_t)memory->coordinates[1]};
    resident_bytes[loom_xdna_array_physical_tile_index(pipeline->family,
                                                       tile)] =
        (uint32_t)loom_source_storage_packing_requirement(
            inventory->pools[memory->pool_index].packing)
            .byte_length;
  }
  while (remaining) {
    const iree_host_size_t before = remaining;
    pipeline->first_transfer = pipeline->count;
    // Finish all currently runnable transfers before consuming their FIFO
    // credits. Construction order may interleave transport and core strands.
    for (iree_host_size_t i = 0; i < invocations->worker_count; ++i) {
      loom_aie4_progress_t* cursor = &pipeline->workers[i];
      const iree_host_size_t next = cursor->next;
      if (next == cursor->count || cursor->core_base) {
        continue;
      }
      loom_pipeline_worker_t* worker = &source->workers[i];
      loom_local_value_domain_restore(&worker->value_domain);
      const bool valid =
          loom_aie4_schedule_transport(pipeline, module, source, i, cursors);
      loom_local_value_domain_release(&worker->value_domain);
      if (!valid) {
        return loom_xdna_worker_reject(
            pass, worker->transport.steps[cursor->next].op,
            IREE_SV("a dense word-aligned transfer between a caller binding "
                    "and a FIFO slot"));
      }
      remaining -= cursor->next - next;
    }
    // Core admission only permits storage local to the executing tile.
    // Distinct placements cannot share a record or observe each other's
    // publications. Reusing a tile starts a new, ordered group.
    uint64_t occupied = 0;
    iree_host_size_t first = pipeline->count;
    for (iree_host_size_t i = 0; i < invocations->worker_count; ++i) {
      loom_aie4_progress_t* cursor = &pipeline->workers[i];
      const iree_host_size_t next = cursor->next;
      if (next == cursor->count || !cursor->core_base) {
        continue;
      }
      loom_pipeline_worker_t* worker = &source->workers[i];
      loom_local_value_domain_restore(&worker->value_domain);
      loom_aie4_schedule_core(pipeline, source, i, cursors);
      loom_local_value_domain_release(&worker->value_domain);
      remaining -= cursor->next - next;
      if (cursor->next != cursor->count) {
        continue;
      }
      loom_aie4_action_t* run = &pipeline->actions[pipeline->count - 1];
      run->tile_offset = resident_bytes[loom_xdna_array_physical_tile_index(
          pipeline->family, run->tile)];
      const uint64_t bit = loom_aie4_tile_bit(pipeline->family, run->tile);
      if (occupied & bit) {
        first = pipeline->count - 1;
        occupied = 0;
      }
      occupied |= bit;
      ++pipeline->actions[first].group_size;
    }
    if (before == remaining) {
      return loom_xdna_worker_reject(
          pass, source->function.op,
          IREE_SV("enough ready FIFO slots to complete transfers and whole "
                  "AIE4 worker programs"));
    }
  }
  *out_valid = true;
  return iree_ok_status();
}

static bool loom_aie4_has_worker_body(const void* user_data,
                                      iree_host_size_t worker_index) {
  const loom_aie4_pipeline_t* pipeline = user_data;
  return pipeline->workers[worker_index].core_base != 0;
}

typedef struct loom_aie4_bindings_t {
  // Placed SRAM and admitted record slots.
  loom_aie4_pipeline_t* pipeline;
  // Independent instances sharing the immutable selection.
  const loom_pipeline_realization_t* source;
  // Instance receiving the bindings.
  iree_host_size_t worker_index;
} loom_aie4_bindings_t;

// Return the address through an ordinary inlinable Low helper. Its caller
// retains the source view, alignment, and all indexes for memory analysis.
static iree_status_t loom_aie4_address_helper(
    const loom_aie4_bindings_t* bindings, loom_rewriter_t* rewriter,
    uint32_t address, loom_location_id_t location,
    loom_symbol_ref_t* out_symbol) {
  const loom_pipeline_realization_t* source = bindings->source;
  loom_aie4_pipeline_t* pipeline = bindings->pipeline;
  const iree_host_size_t index = bindings->worker_index;
  loom_module_t* module = rewriter->module;
  loom_symbol_ref_t helper;
  IREE_RETURN_IF_ERROR(
      loom_xdna_worker_symbol(module, "aie4", &pipeline->next_name, &helper));
  const loom_low_descriptor_set_t* set = loom_aie4_core_descriptor_set();
  loom_type_t pointer;
  IREE_RETURN_IF_ERROR(loom_low_build_register_type(
      set, AIE4_CORE_REG_CLASS_ID_AIE4_P, 1, &pointer));
  loom_builder_t code;
  loom_op_t* function;
  loom_string_id_t contract;
  IREE_RETURN_IF_ERROR(loom_module_intern_string(
      module, IREE_SV("amd.xdna.aie4.core"), &contract));
  IREE_RETURN_IF_ERROR(loom_xdna_worker_define_helper(
      module, source, index, pipeline->pass->diagnostic_emitter, contract,
      helper, NULL, 0, &pointer, 1, &code, &function));
  loom_named_attr_t immediate = {.value = loom_attr_i64(address)};
  IREE_RETURN_IF_ERROR(
      loom_module_intern_string(module, IREE_SV("i"), &immediate.name_id));
  loom_op_t* value;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_const(
      &code, set, &set->descriptors[AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_P],
      loom_make_named_attr_slice(&immediate, 1), pointer, location, &value));
  loom_op_t* ret;
  IREE_RETURN_IF_ERROR(
      loom_low_return_build(&code, loom_op_results(value), 1, location, &ret));

  *out_symbol = helper;
  return iree_ok_status();
}

static iree_status_t loom_aie4_bind_channel(
    void* user_data, loom_rewriter_t* rewriter,
    const loom_channel_plan_action_t* action, loom_value_id_t* state,
    iree_host_size_t state_count, loom_value_id_t* results) {
  if (action->kind != LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE &&
      action->kind != LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE) {
    return iree_ok_status();
  }
  const loom_value_id_t payload = loom_op_results(action->op)[1];
  if (!loom_module_value_has_uses(rewriter->module, payload)) {
    return iree_ok_status();
  }
  const loom_aie4_bindings_t* bindings = user_data;
  const loom_pipeline_realization_t* source = bindings->source;
  loom_aie4_pipeline_t* pipeline = bindings->pipeline;
  const iree_host_size_t index = bindings->worker_index;
  const loom_aie4_progress_t* worker = &pipeline->workers[index];
  const loom_local_value_domain_t* domain =
      &source->instances[index].channels.value_domain;
  const loom_xdna_channel_storage_t storage =
      pipeline->channels[loom_pipeline_invocations_channel_index(
          &source->invocations, action->channel)];
  const loom_value_id_t record = loom_op_results(action->op)[0];
  const uint32_t slot =
      worker->slots
          ? worker->slots[loom_local_value_domain_ordinal(domain, record)]
          : 0;
  const uint32_t address =
      worker->core_base + storage.offset + slot * storage.stride;

  loom_symbol_ref_t helper;
  IREE_RETURN_IF_ERROR(loom_aie4_address_helper(bindings, rewriter, address,
                                                action->op->location, &helper));
  return loom_xdna_worker_storage_value(
      &rewriter->builder, helper, address, 0,
      loom_module_value_type(rewriter->module, payload), action->op->location,
      &results[1]);
}

static iree_status_t loom_aie4_worker(
    void* user_data, loom_rewriter_t* rewriter,
    const loom_pipeline_realization_t* realization,
    iree_host_size_t worker_index) {
  loom_aie4_pipeline_t* pipeline = user_data;
  const loom_channel_materialization_instance_t* instance =
      &realization->instances[worker_index].channels;
  const loom_channel_plan_t* plan = &instance->plan;
  uint8_t* erased;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(pipeline->pass->arena, plan->value_count,
                                sizeof(*erased), (void**)&erased));
  if (plan->value_count) {
    memset(erased, 0, plan->value_count);
  }
  for (iree_host_size_t i = 0; i < plan->action_count; ++i) {
    const loom_channel_plan_action_t* action = &plan->actions[i];
    if (action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE ||
        action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE) {
      erased[loom_local_value_domain_ordinal(
          &instance->value_domain, loom_op_results(action->op)[0])] = 1;
      const loom_value_id_t payload = loom_op_results(action->op)[1];
      erased[loom_local_value_domain_ordinal(&instance->value_domain,
                                             payload)] =
          !loom_module_value_has_uses(rewriter->module, payload);
    }
  }
  loom_aie4_bindings_t bindings = {pipeline, realization, worker_index};
  const loom_xdna_worker_storage_t* captures =
      &pipeline->workers[worker_index].captures;
  loom_builder_set_before(
      &rewriter->builder,
      loom_region_entry_block(loom_func_like_body(instance->function))
          ->first_op);
  for (iree_host_size_t i = 0; i < captures->count; ++i) {
    const loom_xdna_worker_capture_t* capture = &captures->accesses[i];
    loom_symbol_ref_t helper;
    IREE_RETURN_IF_ERROR(
        loom_aie4_address_helper(&bindings, rewriter, capture->address,
                                 instance->function.op->location, &helper));
    IREE_RETURN_IF_ERROR(loom_xdna_worker_bind_capture(
        rewriter, &realization->instances[worker_index], capture, helper));
  }
  const loom_channel_materialization_options_t options = {
      .erased_values = erased,
      .emit = {.fn = loom_aie4_bind_channel, .user_data = &bindings}};
  return loom_channel_materialize(rewriter, plan, &instance->graph, &options);
}

static iree_status_t loom_aie4_programs(
    void* user_data, loom_rewriter_t* rewriter,
    const loom_pipeline_realization_t* realization, bool* out_valid) {
  *out_valid = false;
  loom_aie4_pipeline_t* pipeline = user_data;
  for (iree_host_size_t i = 0; i < realization->invocations.worker_count; ++i) {
    if (!loom_aie4_has_worker_body(pipeline, i)) {
      continue;
    }
    const loom_func_like_t function =
        realization->instances[i].channels.function;
    uint16_t argument_count = 0;
    loom_func_like_arg_ids(function, &argument_count);
    if (argument_count) {
      return loom_xdna_worker_reject(
          pipeline->pass, function.op,
          IREE_SV("a closed AIE4 worker after SRAM binding"));
    }
  }
  *out_valid = true;
  return iree_ok_status();
}

static iree_status_t loom_aie4_emit_action(
    loom_builder_t* builder, const loom_low_descriptor_set_t* set,
    const loom_pipeline_realization_t* source,
    const loom_aie4_action_t* action) {
  loom_module_t* module = builder->module;
  loom_op_t* op;
  const loom_low_descriptor_t* descriptor =
      &set->descriptors[action->descriptor];
  const loom_low_descriptor_layout_t* fields =
      loom_low_descriptor_layout(set, descriptor);
  const bool run =
      action->descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_RUN;
  const uint64_t values[] = {action->ordinal,     action->binding_offset,
                             action->tile.column, action->tile.row,
                             action->tile_offset, action->length};
  loom_named_attr_t attributes[IREE_ARRAYSIZE(values)];
  for (iree_host_size_t j = 0; j < fields->immediate_count; ++j) {
    const loom_low_immediate_t* field =
        &set->immediates[fields->immediate_start + j];
    IREE_RETURN_IF_ERROR(loom_module_intern_string(
        module,
        loom_low_descriptor_set_string(set, field->field_name_string_ref),
        &attributes[j].name_id));
    if (run && j == 0) {
      attributes[j].value = loom_attr_symbol(loom_func_like_callee(
          source->instances[action->ordinal].channels.function));
    } else {
      // A run omits the binding offset between its symbol and coordinates.
      attributes[j].value = loom_attr_i64((int64_t)values[j + run]);
    }
  }
  return loom_low_build_resolved_descriptor_op(
      builder, set, descriptor, 0, NULL, 0,
      loom_make_named_attr_slice(attributes, fields->immediate_count), NULL, 0,
      NULL, 0, action->location, &op);
}

static iree_status_t loom_aie4_entry(
    void* user_data, loom_rewriter_t* rewriter,
    const loom_pipeline_realization_t* source) {
  loom_aie4_pipeline_t* pipeline = user_data;
  loom_module_t* module = rewriter->module;
  loom_func_like_t function = source->function;
  const loom_symbol_ref_t symbol = loom_func_like_callee(function);
  const loom_symbol_ref_t target = loom_func_like_target(function);
  const loom_location_id_t location = function.op->location;
  const uint8_t visibility = loom_func_like_visibility(function);
  const bool retained = iree_any_bit_set(
      module->symbols.entries[symbol.symbol_id].flags, LOOM_SYMBOL_FLAG_RETAIN);
  const loom_parameterized_attr_array_t requirements =
      loom_func_like_requires(function);
  const bool has_requirements = loom_func_like_has_requires(function);
  IREE_RETURN_IF_ERROR(
      loom_xdna_array_capture_launch(pipeline->pass, module, symbol));
  loom_string_id_t contract;
  IREE_RETURN_IF_ERROR(loom_module_intern_string(
      module, IREE_SV("amd.xdna.aie4.array"), &contract));
  loom_attribute_t layout;
  IREE_RETURN_IF_ERROR(loom_xdna_array_abi_layout_make_attr(
      module, pipeline->binding_count, &layout));
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, function.op));
  loom_builder_t builder;
  loom_builder_initialize(module, &module->arena, loom_module_block(module),
                          &builder);
  loom_op_t* entry;
  IREE_RETURN_IF_ERROR(loom_low_func_def_build(
      &builder,
      LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_ABI |
          LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_ABI_LAYOUT |
          (visibility ? LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_VISIBILITY : 0) |
          (retained ? LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_RETAIN : 0) |
          (loom_symbol_ref_is_valid(target)
               ? LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_TARGET
               : 0) |
          (has_requirements ? LOOM_LOW_FUNC_DEF_BUILD_FLAG_HAS_REQUIRES : 0),
      visibility, retained ? LOOM_LOW_RETAIN_RETAIN : 0, 0, 0, 0, 0, 0, 0,
      contract, target, LOOM_TARGET_ABI_ARRAY_PROGRAM,
      loom_named_attr_slice_empty(), loom_attr_as_dict(layout),
      LOOM_STRING_ID_INVALID, loom_named_attr_slice_empty(), symbol, NULL, 0,
      NULL, 0, NULL, 0, requirements, NULL, 0, location, &entry));
  loom_builder_enter_region(&builder, entry, loom_low_func_def_body(entry));
  const loom_low_descriptor_set_t* set = loom_aie4_array_descriptor_set();
  loom_op_t* op;
  for (iree_host_size_t i = 0; i < pipeline->count; ++i) {
    const loom_aie4_action_t* action = &pipeline->actions[i];
    if (action->group_size > 1) {
      const loom_aie4_action_t group = {
          .descriptor =
              action->descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_RUN
                  ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_GROUP
                  : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_GROUP,
          .location = action->location,
          .ordinal = action->group_size};
      IREE_RETURN_IF_ERROR(
          loom_aie4_emit_action(&builder, set, source, &group));
    }
    IREE_RETURN_IF_ERROR(loom_aie4_emit_action(&builder, set, source, action));
  }
  IREE_RETURN_IF_ERROR(loom_low_return_build(&builder, NULL, 0, location, &op));
  loom_function_version_update(pipeline->pass->function_version,
                               loom_func_like_cast(module, entry));
  return iree_ok_status();
}

static iree_status_t loom_aie4_lower_pipeline(loom_pass_t* pass,
                                              loom_module_t* module,
                                              loom_func_like_t function) {
  if (!loom_pipeline_def_isa(function.op) ||
      !loom_pipeline_def_has_scope(function.op) ||
      loom_pipeline_def_scope(function.op) != LOOM_PIPELINE_SCOPE_KERNEL) {
    return iree_ok_status();
  }
  const loom_aie4_target_facts_t* target = (const loom_aie4_target_facts_t*)
      loom_target_function_version_target_facts(pass->function_version);
  if (!target->deployment) {
    return loom_xdna_worker_reject(pass, function.op,
                                   IREE_SV("an exact AIE4 partition"));
  }
  loom_aie4_pipeline_t state = {.pass = pass,
                                .family = target->deployment->partition};
  IREE_RETURN_IF_ERROR(
      loom_xdna_array_inventory(state.family, pass->arena, &state.inventory));
  const loom_pipeline_realization_callback_t callback = {
      .select = loom_aie4_select,
      .has_worker_body = loom_aie4_has_worker_body,
      .worker = loom_aie4_worker,
      .programs = loom_aie4_programs,
      .entry = loom_aie4_entry,
      .user_data = &state};
  return loom_pipeline_realize(pass, module, function, &state.inventory,
                               &callback);
}

static iree_status_t loom_aie4_realize_kernel(loom_pass_t* pass,
                                              loom_module_t* module,
                                              loom_func_like_t function) {
  if (!loom_kernel_def_isa(function.op)) {
    return iree_ok_status();
  }
  const loom_aie4_target_facts_t* facts = (const loom_aie4_target_facts_t*)
      loom_target_function_version_target_facts(pass->function_version);
  return loom_xdna_kernel_realize(
      facts->deployment ? facts->deployment->partition : NULL, pass, module,
      function);
}

static const loom_pass_info_t* loom_aie4_lower_info(void) {
  static const loom_pass_info_t info = {
      .name = IREE_SVL("aie4-lower-pipeline"),
      .kind = LOOM_PASS_FUNCTION,
      .description = IREE_SVL("Select finite AIE4 controller actions.")};
  return &info;
}

static const loom_pass_info_t* loom_aie4_realize_info(void) {
  static const loom_pass_info_t info = {
      .name = IREE_SVL("aie4-realize-kernel"),
      .kind = LOOM_PASS_FUNCTION,
      .description = IREE_SVL("Stage ordinary kernels in AIE4 tile memory.")};
  return &info;
}

static const loom_pass_descriptor_t kPasses[] = {
    {.key = IREE_SVL("aie4-lower-pipeline"),
     .info = loom_aie4_lower_info,
     .function_run = loom_aie4_lower_pipeline},
    {.key = IREE_SVL("aie4-realize-kernel"),
     .info = loom_aie4_realize_info,
     .function_run = loom_aie4_realize_kernel},
};
const loom_pass_registry_t loom_aie4_pipeline_pass_registry = {
    .descriptors = kPasses, .descriptor_count = IREE_ARRAYSIZE(kPasses)};

static iree_status_t loom_aie4_build_run(loom_builder_t* builder,
                                         void* user_data) {
  const loom_pass_info_t* info = user_data;
  loom_op_t* op;
  return loom_pass_ir_build_run(builder, 0, info->name,
                                loom_named_attr_slice_empty(), &op);
}

static iree_status_t loom_aie4_build_where(loom_builder_t* builder,
                                           void* user_data) {
  loom_string_id_t name, contract;
  IREE_RETURN_IF_ERROR(
      loom_builder_intern_string(builder, IREE_SV("contract"), &name));
  IREE_RETURN_IF_ERROR(loom_builder_intern_string(
      builder, IREE_SV("amd.xdna.aie4.array"), &contract));
  const loom_named_attr_t attr = {.name_id = name,
                                  .value = loom_attr_string(contract)};
  loom_op_t* op;
  return loom_pass_ir_build_where(builder, LOOM_PASS_WHERE_BUILD_FLAG_HAS_ATTRS,
                                  IREE_SV("target"),
                                  loom_make_named_attr_slice(&attr, 1),
                                  loom_aie4_build_run, user_data, &op);
}

iree_status_t loom_aie4_contribute_pipeline(
    const loom_target_pipeline_contribution_t* contribution) {
  const loom_pass_info_t* info;
  switch (contribution->phase) {
    case LOOM_TARGET_PIPELINE_PHASE_SOURCE_EXECUTION_REALIZATION:
      info = loom_aie4_realize_info();
      break;
    case LOOM_TARGET_PIPELINE_PHASE_SOURCE_EXECUTION_LOWERING:
      info = loom_aie4_lower_info();
      break;
    default:
      return iree_ok_status();
  }
  loom_op_t* op;
  return loom_pass_ir_build_for(contribution->builder, LOOM_PASS_ANCHOR_FUNC,
                                loom_aie4_build_where, (void*)info, &op);
}
