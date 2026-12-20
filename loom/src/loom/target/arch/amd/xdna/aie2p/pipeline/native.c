// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/error/parameter.h"
#include "loom/ops/channel/ops.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/pipeline/ops.h"
#include "loom/target/arch/amd/xdna/aie2p/pipeline/channel_state.h"
#include "loom/target/arch/amd/xdna/aie2p/pipeline/input.h"
#include "loom/target/arch/amd/xdna/aie2p/pipeline/refill.h"
#include "loom/target/arch/amd/xdna/aie2p/pipeline/semaphores.h"
#include "loom/target/arch/amd/xdna/array/invocation.h"
#include "loom/target/arch/amd/xdna/array/worker.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/target/function_version.h"
#include "loom/util/fact_extensions.h"

iree_status_t loom_aie2p_native_reject(
    const loom_aie2p_native_context_t* context, const loom_op_t* op,
    iree_string_view_t requirement) {
  return loom_xdna_worker_reject(context->pass, op, requirement);
}

static iree_status_t loom_aie2p_native_inventory(
    loom_aie2p_native_context_t* context) {
  const loom_xdna_array_family_t* family = context->family;
  const iree_host_size_t tile_count =
      loom_xdna_array_physical_tile_count(family);
  iree_arena_allocator_t* arena = context->pass->arena;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, tile_count, sizeof(*context->tiles), (void**)&context->tiles));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, tile_count,
                                                 sizeof(*context->pool_tiles),
                                                 (void**)&context->pool_tiles));
  IREE_RETURN_IF_ERROR(
      loom_xdna_array_inventory(family, arena, &context->inventory));
  uint32_t next_pool = 0;
  for (uint16_t column = 0; column < family->column_count; ++column) {
    for (uint16_t row = 0; row < family->row_count; ++row) {
      loom_aie2p_native_tile_t* tile =
          &context->tiles[loom_xdna_array_physical_tile_index(
              family, (loom_xdna_tile_coordinate_t){column, row})];
      *tile = (loom_aie2p_native_tile_t){.coordinate = {column, row},
                                         .pool_index = UINT32_MAX};
      tile->facts = loom_xdna_array_tile_facts(family, tile->coordinate);
      if (!tile->facts->memory.local_capacity) {
        continue;
      }
      tile->memory_layout = tile->facts->kind == LOOM_XDNA_TILE_KIND_MEMORY
                                ? &loom_aie2p_sram_memory
                                : &loom_aie2p_compute_memory;
      const uint32_t pool = next_pool++;
      tile->pool_index = pool;
      context->pool_tiles[pool] = tile;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_aie2p_native_select_channels(
    loom_aie2p_native_context_t* context,
    const loom_pipeline_realization_t* realization, bool* out_valid) {
  const loom_pipeline_invocations_t* invocations = &realization->invocations;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->pass->arena, invocations->channel_count,
      sizeof(*context->channels), (void**)&context->channels));
  for (iree_host_size_t i = 0; i < invocations->channel_count; ++i) {
    const loom_pipeline_invocation_channel_t* occurrence =
        &invocations->channels[i];
    const loom_pipeline_resource_channel_t* source = occurrence->source;
    const loom_pipeline_storage_allocation_t* allocation =
        occurrence->allocation;
    if (!allocation) {
      return loom_aie2p_native_reject(
          context, source->binding,
          IREE_SV("invocation-owned on-chip channel storage"));
    }
    const loom_pipeline_channel_geometry_t* geometry = source->geometry;
    loom_xdna_channel_storage_t storage;
    if (!loom_xdna_channel_storage(occurrence, &storage)) {
      return loom_aie2p_native_reject(
          context, source->binding,
          IREE_SV("specialized byte-addressable channel slot geometry"));
    }
    context->channels[i] = (loom_aie2p_native_channel_t){
        .source = source,
        .pool_index = storage.pool,
        .byte_offset = storage.offset,
        .byte_stride = storage.stride,
        .record_byte_length = storage.length,
        .record_dense = geometry->record_dense,
        .slots_may_alias = !geometry->slots_disjoint,
        .balance = {.worker = UINT32_MAX, .exact = true, .balanced = true},
        .cursor = {.reader = {.worker = UINT32_MAX},
                   .writer = {.worker = UINT32_MAX}}};
  }
  *out_valid = true;
  return iree_ok_status();
}

static iree_status_t loom_aie2p_native_select_channel_accesses(
    loom_aie2p_native_context_t* context,
    const loom_pipeline_realization_t* realization,
    const loom_pipeline_worker_t* source, loom_aie2p_native_worker_t* worker,
    bool* out_valid) {
  *out_valid = false;
  iree_arena_allocator_t* arena = context->pass->arena;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, realization->invocations.channel_count,
      sizeof(*worker->channels.indices), (void**)&worker->channels.indices));
  memset(worker->channels.indices, 0xff,
         realization->invocations.channel_count *
             sizeof(*worker->channels.indices));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, source->binding_count, sizeof(*worker->channels.accesses),
      (void**)&worker->channels.accesses));
  for (iree_host_size_t i = 0; i < source->binding_count; ++i) {
    const iree_host_size_t index = loom_pipeline_invocations_channel_index(
        &realization->invocations, &source->bindings[i].channel->identity);
    if (worker->channels.indices[index] != UINT32_MAX) {
      continue;
    }
    worker->channels.indices[index] = (uint32_t)worker->channels.count;
    loom_aie2p_native_channel_access_t* access =
        &worker->channels.accesses[worker->channels.count++];
    const loom_aie2p_native_channel_t* channel = &context->channels[index];
    *access = (loom_aie2p_native_channel_access_t){.channel = channel};
    if (context->pool_tiles[channel->pool_index]->facts->kind ==
        LOOM_XDNA_TILE_KIND_MEMORY) {
      if (!channel->replay.record_count) {
        ++worker->channels.remote_count;
        continue;
      }
      const loom_pipeline_invocation_t* invocation =
          realization->invocations.workers[worker - context->workers]
              .invocation;
      const uint32_t reader = channel->cursor.reader.worker;
      const iree_host_size_t engine =
          reader == UINT32_MAX ? IREE_HOST_SIZE_MAX
                               : context->distribution_engines[reader];
      const iree_host_size_t distributor =
          engine == IREE_HOST_SIZE_MAX
              ? IREE_HOST_SIZE_MAX
              : loom_pipeline_participants_worker(
                    context->distribution_execution
                        .invocations[invocation->ordinal],
                    engine);
      if (channel->replay.credits != 1 || distributor == IREE_HOST_SIZE_MAX ||
          (realization->invocations.workers[distributor].invocation !=
               invocation &&
           (realization->invocations.workers[distributor].invocation->parent !=
                invocation ||
            !realization->invocations.workers[distributor]
                 .invocation->schedule))) {
        return loom_aie2p_native_reject(
            context, source->source->declaration,
            IREE_SV("a finite SRAM batch whose producer owns the complete "
                    "distribution lifetime"));
      }
      access->batch_publication = true;
      continue;
    }
    const loom_xdna_tile_coordinate_t owner =
        context->pool_tiles[channel->pool_index]->coordinate;
    access->window = loom_xdna_array_load_window(
        context->family, worker->tile->coordinate, owner);
    if (!access->window) {
      return loom_aie2p_native_reject(
          context, source->source->declaration,
          IREE_SV("channel storage directly visible from its consuming core"));
    }
    access->address = access->window->base + channel->byte_offset;
    const uint64_t alignment_bits = access->address | channel->byte_stride;
    access->alignment =
        alignment_bits ? alignment_bits & (~alignment_bits + 1) : 64;
    access->locks.free =
        access->window->lock_selector_base + channel->free_lock;
    access->locks.ready =
        access->window->lock_selector_base + channel->ready_lock;
  }
  for (iree_host_size_t i = 0; i < source->channels.action_count; ++i) {
    const loom_channel_plan_action_t* action = &source->channels.actions[i];
    const iree_host_size_t index = loom_pipeline_invocations_channel_index(
        &realization->invocations, action->channel);
    const loom_aie2p_native_channel_access_t* access =
        &worker->channels.accesses[worker->channels.indices[index]];
    if (!access->batch_publication) {
      continue;
    }
    if ((action->kind != LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE &&
         action->kind != LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH) ||
        source->completion.actions[i].maximum_admissions >
            access->channel->replay.record_count) {
      return loom_aie2p_native_reject(
          context, action->op,
          IREE_SV("one complete SRAM publication without slot reuse inside "
                  "its producer invocation"));
    }
  }
  *out_valid = true;
  return iree_ok_status();
}

static iree_status_t loom_aie2p_native_claim_transport_cursor(
    loom_aie2p_native_context_t* context,
    const loom_pipeline_realization_t* realization, uint32_t worker_index,
    uint32_t batch_index, const loom_channel_identity_t* identity,
    const loom_op_t* op, bool reader, uint64_t admissions, bool* out_valid) {
  *out_valid = false;
  loom_aie2p_native_channel_t* channel =
      loom_aie2p_native_channel(context, realization, identity);
  loom_aie2p_native_begin_cursor_owner(channel, &realization->invocations,
                                       worker_index);
  loom_aie2p_native_cursor_t* cursor =
      reader ? &channel->cursor.reader : &channel->cursor.writer;
  const loom_pipeline_channel_repeat_t* repeat =
      realization->workers[worker_index].channel_repeat;
  const bool single_site = cursor->worker == UINT32_MAX && admissions == 1;
  if ((repeat &&
       !iree_checked_mul_u64(admissions, repeat->maximum, &admissions)) ||
      !admissions || admissions > UINT32_MAX) {
    return loom_aie2p_native_reject(
        context, op,
        IREE_SV(
            "a positive channel-copy count representable by native cursors"));
  }
  if (cursor->worker == worker_index &&
      cursor->transport_batch == batch_index) {
    return loom_aie2p_native_reject(
        context, op,
        IREE_SV("one ordered transport stream per FIFO read or write cursor"));
  }
  if (cursor->worker != UINT32_MAX && cursor->worker != worker_index) {
    if (realization->workers[cursor->worker].transport.cohort_count) {
      if (context->distribution_sharing_count ==
          context->distribution_sharing_capacity) {
        IREE_RETURN_IF_ERROR(iree_arena_grow_array(
            context->pass->arena, context->distribution_sharing_count,
            context->distribution_sharing_count + 1,
            sizeof(*context->distribution_sharing),
            &context->distribution_sharing_capacity,
            (void**)&context->distribution_sharing));
      }
      context->distribution_sharing[context->distribution_sharing_count++] =
          (loom_pipeline_execution_sharing_t){.first_worker = cursor->worker,
                                              .second_worker = worker_index};
    }
    cursor->shared = true;
    cursor->maximum_admissions = 0;
  }
  if (admissions > UINT32_MAX - cursor->maximum_admissions) {
    return loom_aie2p_native_reject(
        context, op,
        IREE_SV("a complete transport count representable by native cursors"));
  }
  cursor->worker = worker_index;
  cursor->transport_batch = batch_index;
  cursor->maximum_admissions += (uint32_t)admissions;
  cursor->single_site = single_site;
  cursor->exact_admissions = !repeat;
  cursor->advances = channel->source->capacity > 1 &&
                     (cursor->shared || cursor->maximum_admissions > 1);
  *out_valid = true;
  return iree_ok_status();
}

static bool loom_aie2p_native_can_configure(
    const loom_aie2p_native_context_t* context,
    const loom_pipeline_realization_t* realization,
    const loom_pipeline_worker_t* worker) {
  if (!worker->transport.steps || worker->transport.induction) {
    return false;
  }
  // A singleton returns its entire credit on each turn. A retained reader
  // likewise returns a complete batch after replay. Ordinary multi-slot rings
  // can have concurrent partial publications and need atomic credit updates.
  const uint32_t worker_index = (uint32_t)(worker - realization->workers);
  for (iree_host_size_t i = 0; i < worker->binding_count; ++i) {
    const loom_aie2p_native_channel_t* channel = loom_aie2p_native_channel(
        context, realization, &worker->bindings[i].channel->identity);
    if (channel->cursor.reader.shared || channel->cursor.writer.shared) {
      return false;
    }
    if (channel->source->capacity > 1 &&
        (channel->cursor.reader.maximum_admissions > 1 ||
         channel->cursor.writer.maximum_admissions > 1) &&
        !(channel->replay.record_count &&
          channel->cursor.writer.worker == worker_index &&
          channel->cursor.writer.maximum_admissions %
                  channel->replay.record_count ==
              0)) {
      return false;
    }
  }
  for (const loom_kernel_async_stream_t* stream = worker->asynchronous->streams;
       stream; stream = stream->next) {
    for (iree_host_size_t i = 0; i < stream->transfer_count; ++i) {
      const loom_movement_request_t* request = &stream->transfers[i].request;
      if (request->kind != LOOM_MOVEMENT_KIND_KERNEL_ASYNC_COPY ||
          !((request->source.memory_space ==
                 LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL &&
             request->dest.memory_space ==
                 LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) ||
            (request->source.memory_space ==
                 LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP &&
             request->dest.memory_space ==
                 LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL))) {
        return false;
      }
      const loom_view_region_t* source;
      const loom_view_region_t* destination;
      loom_view_region_table_try_lookup(
          &worker->asynchronous->movement.view_regions,
          request->source.value_id, &source);
      loom_view_region_table_try_lookup(
          &worker->asynchronous->movement.view_regions, request->dest.value_id,
          &destination);
      const bool ingress =
          request->source.memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL;
      const loom_view_region_t* external = ingress ? source : destination;
      const loom_view_region_t* local = ingress ? destination : source;
      if (!loom_symbolic_expr_is_constant(&external->begin_byte_offset) ||
          !loom_symbolic_expr_is_constant(&local->projection_byte_offset)) {
        return false;
      }
    }
  }
  return true;
}

typedef struct loom_aie2p_native_configuration_cursor_t {
  // Next reserved physical slot.
  uint32_t reservation;
  // Published prefix within the current retained batch.
  uint32_t publication;
} loom_aie2p_native_configuration_cursor_t;

static iree_status_t loom_aie2p_native_configure_channels(
    loom_aie2p_native_context_t* context,
    const loom_pipeline_realization_t* realization,
    const loom_pipeline_worker_t* source, loom_aie2p_native_worker_t* worker) {
  // These are physical cursor positions, assigned once from the retained
  // straight-line effect order. Emission consumes the selected turns directly.
  loom_aie2p_native_configuration_cursor_t* positions;
  loom_aie2p_native_configuration_action_t* actions;
  uint32_t* records;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->pass->arena, realization->invocations.channel_count,
      sizeof(*positions), (void**)&positions));
  memset(positions, 0,
         realization->invocations.channel_count * sizeof(*positions));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->pass->arena, source->channels.action_count, sizeof(*actions),
      (void**)&actions));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->pass->arena, source->channels.value_count, sizeof(*records),
      (void**)&records));
  for (iree_host_size_t i = 0; i < source->transport.count; ++i) {
    const loom_pipeline_transport_step_t* step = &source->transport.steps[i];
    if (step->kind != LOOM_PIPELINE_TRANSPORT_STEP_CHANNEL) {
      continue;
    }
    const loom_channel_plan_action_t* source_action = step->source.channel;
    const iree_host_size_t action_index =
        source_action - source->channels.actions;
    const iree_host_size_t channel_index =
        loom_pipeline_invocations_channel_index(&realization->invocations,
                                                source_action->channel);
    loom_aie2p_native_channel_t* channel = &context->channels[channel_index];
    loom_aie2p_native_configuration_cursor_t* position =
        &positions[channel_index];
    loom_aie2p_native_configuration_action_t* action = &actions[action_index];
    *action = (loom_aie2p_native_configuration_action_t){
        .channel = channel, .expected = -1, .value = -1};
    const loom_op_t* op = source_action->op;
    const bool reserve =
        source_action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE;
    const bool acquire =
        source_action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE;
    if (reserve || acquire) {
      const loom_value_id_t record = loom_op_const_results(op)[0];
      records[loom_local_value_domain_ordinal(source->value_domain, record)] =
          reserve ? position->reservation * channel->byte_stride : 0;
    }
    if (channel->replay.record_count) {
      if (reserve) {
        if (position->reservation == 0) {
          action->lock = channel->free_lock;
          action->expected = (int16_t)channel->replay.credits;
          action->value = 0;
        }
        position->reservation =
            (position->reservation + 1) % channel->replay.record_count;
      } else if (source_action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH) {
        position->publication +=
            source->completion.actions[action_index].credits;
        if (position->publication == channel->replay.record_count) {
          action->lock = channel->ready_lock;
          action->value = (int16_t)channel->replay.credits;
          position->publication = 0;
        }
      }
    } else if (channel->source->capacity == 1 &&
               source->completion.actions[action_index].maximum_admissions >
                   1) {
      action->lock = reserve || source_action->kind ==
                                    LOOM_CHANNEL_PLAN_ACTION_KIND_RELEASE
                         ? channel->free_lock
                         : channel->ready_lock;
      if (reserve || acquire) {
        action->expected = 1;
        action->value = 0;
      } else if (source->completion.actions[action_index].credits) {
        action->value = 1;
      }
    } else if (acquire ||
               source_action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH) {
      // A single admission from an ordinary ring retains the original
      // initial-credit debit and unobservable final reclamation.
      action->lock = channel->ready_lock;
      action->expected = acquire ? 1 : -1;
      action->value = acquire ? 0 : 1;
    }
    if (loom_channel_release_isa(op) && action->value == 1 &&
        action->lock == channel->free_lock && channel->source->capacity == 1) {
      ++channel->configuration_returns.count;
      channel->configuration_returns.last = action;
    }
  }
  worker->configuration_actions = actions;
  worker->configuration_records = records;
  return iree_ok_status();
}

// One local descriptor can cover adjacent projections in issue order. Each
// external descriptor then advances its own iterator once per whole record.
// Concatenating visits of one piece would change the order on the wire.
static uint32_t loom_aie2p_native_chain_length(
    const loom_aie2p_native_context_t* context,
    const loom_pipeline_worker_t* worker, bool ingress,
    const loom_pipeline_transport_phase_t* phase,
    const loom_xdna_dma_facts_t* shim) {
  if (phase->piece_count > shim->buffer_descriptor_count ||
      phase->transfers > loom_xdna_dma_queued_repetitions(shim) ||
      phase->record_byte_offset < 0) {
    return 0;
  }
  uint64_t end = (uint64_t)phase->record_byte_offset;
  for (uint32_t i = 0; i < phase->piece_count; ++i) {
    const loom_pipeline_transport_phase_t* piece = &phase[i];
    const loom_movement_request_t* copy = &piece->transfer->request;
    const loom_movement_endpoint_t* local =
        ingress ? &copy->dest : &copy->source;
    loom_storage_geometry_t geometry;
    loom_storage_geometry_span_t span;
    const loom_movement_endpoint_t* external =
        ingress ? &copy->source : &copy->dest;
    if (external->memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL ||
        piece->capture_count || piece->window || piece->base_byte_offset < 0 ||
        piece->byte_stride < 0 ||
        piece->byte_stride % shim->transfer_length_granularity ||
        (piece->byte_stride &&
         (piece->period > (UINT64_C(1) << shim->iteration_bits) ||
          piece->byte_stride / shim->transfer_length_granularity >
              (INT64_C(1) << shim->step_size_bits))) ||
        (uint64_t)piece->record_byte_offset != end ||
        copy->transferred_byte_count <= 0 ||
        !loom_storage_geometry_query(&worker->facts->context,
                                     context->code.module, local->type,
                                     &geometry) ||
        !loom_storage_geometry_measure(&geometry, 0, &span) ||
        !loom_storage_geometry_span_is_dense(&span)) {
      return 0;
    }
    end += (uint64_t)copy->transferred_byte_count;
  }
  const uint64_t length = end - (uint64_t)phase->record_byte_offset;
  return length <= UINT32_MAX ? (uint32_t)length : 0;
}

// An independent external transfer can run entirely on a pair of DMA
// engines. Their local FIFO exchange and external completion can occur at
// different times in either direction.
static bool loom_aie2p_native_select_autonomous_transfer(
    const loom_aie2p_native_context_t* context,
    const loom_pipeline_realization_t* realization,
    iree_host_size_t worker_index) {
  const loom_pipeline_worker_t* source = &realization->workers[worker_index];
  loom_aie2p_native_worker_t* worker = &context->workers[worker_index];
  const loom_pipeline_transport_t* transport = &source->transport;
  const loom_pipeline_transport_phase_t* phase =
      loom_pipeline_transport_single_phase(transport);
  if (!phase || phase->capture_count || !transport->repetitions) {
    return false;
  }
  const bool ingress = transport->input != NULL;
  const loom_movement_request_t* request = &phase->transfer->request;
  const loom_movement_endpoint_t* external =
      ingress ? &request->source : &request->dest;
  const loom_movement_endpoint_t* local =
      ingress ? &request->dest : &request->source;
  if (external->memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL ||
      local->memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) {
    return false;
  }
  const loom_aie2p_native_channel_t* channel = loom_aie2p_native_channel(
      context, realization, phase->admission->channel);
  const loom_aie2p_native_cursor_t* owner =
      ingress ? &channel->cursor.writer : &channel->cursor.reader;
  const loom_aie2p_native_cursor_t* peer =
      ingress ? &channel->cursor.reader : &channel->cursor.writer;
  if (owner->shared || !loom_aie2p_native_cursor_has_exact_admissions(
                           peer, transport->repetitions)) {
    return false;
  }
  const loom_xdna_dma_facts_t* local_dma =
      &context->pool_tiles[channel->pool_index]->facts->dma;
  if (!ingress) {
    // Returning a local slot can precede the external write only if no
    // worker can observe that write. The root joins the last shim task.
    // Stay within one local descriptor so replacing a core-issued transfer
    // cannot consume another stream's descriptor budget.
    if (!transport->destination_exclusive || !channel->balance.balanced ||
        realization->invocations.workers[worker_index].invocation->ordinal ||
        channel->replay.record_count ||
        phase->transfers > loom_xdna_dma_queued_repetitions(local_dma)) {
      return false;
    }
  } else if (transport->repetitions == 1) {
    // A sole root reservation starts with an empty FIFO. Balanced ownership
    // puts the matching read in the same invocation. There is no earlier
    // slot release or child activation for the shim read to overtake.
    if (realization->invocations.workers[worker_index].invocation->ordinal ||
        !channel->balance.balanced) {
      return false;
    }
  } else if (!transport->sources_stable) {
    // The shim can read a later record before its local slot is free.
    return false;
  }
  const int64_t begin = phase->base_byte_offset;
  const int64_t external_stride = phase->byte_stride;
  const loom_xdna_dma_facts_t* shim_dma =
      &context
           ->tiles[loom_xdna_array_physical_tile_index(
               context->family,
               (loom_xdna_tile_coordinate_t){worker->tile->coordinate.column,
                                             0})]
           .facts->dma;
  const uint32_t capacity = loom_aie2p_native_dma_slots(channel);
  const uint32_t slot_stride = capacity > 1 ? channel->byte_stride : 0;
  if (begin < 0 || external_stride < 0 || external_stride > UINT32_MAX ||
      transport->repetitions > UINT32_MAX ||
      capacity > (UINT64_C(1) << local_dma->iteration_bits) ||
      (slot_stride % local_dma->transfer_length_granularity) ||
      (external_stride % shim_dma->transfer_length_granularity) ||
      slot_stride / local_dma->transfer_length_granularity >
          (UINT64_C(1) << local_dma->step_size_bits)) {
    return false;
  }
  const bool chain = phase->piece_count > 1;
  uint32_t bytes = chain ? loom_aie2p_native_chain_length(
                               context, source, ingress, phase, shim_dma)
                         : (uint32_t)request->transferred_byte_count;
  // Local DMA fills a whole retained batch under one pair of lock actions.
  const uint32_t batch = channel->replay.record_count;
  if (!bytes || (batch && (bytes != channel->record_byte_length ||
                           phase->record_byte_offset != 0 ||
                           transport->repetitions % batch))) {
    return false;
  }
  uint32_t count = (uint32_t)transport->repetitions;
  const uint32_t local_count = batch ? count / batch : count;
  // Fully queued tasks still acquire each live FIFO credit. A longer
  // sequence needs a reader that can issue refills before it returns.
  if (ingress && local_count > loom_xdna_dma_queued_repetitions(local_dma) &&
      !loom_aie2p_native_cursor_has_bounded_owner(realization, peer)) {
    return false;
  }
  if (chain) {
    const uint64_t length = (uint64_t)bytes * (batch ? batch : 1);
    if (length > UINT32_MAX || length / local_dma->transfer_length_granularity -
                                       local_dma->transfer_length_offset >
                                   local_dma->maximum_encoded_transfer_length) {
      return false;
    }
    worker->repetition.record_bytes = (uint32_t)length;
    worker->repetition.shim_repetitions = count;
    worker->repetition.phase = phase;
    worker->repetition.count = local_count;
    return true;
  }
  loom_storage_geometry_t record;
  if (!loom_storage_geometry_query(&source->facts->context,
                                   context->code.module, external->type,
                                   &record)) {
    return false;
  }
  uint32_t step = (uint32_t)external_stride;
  uint32_t period = (uint32_t)phase->period;
  const loom_pipeline_transport_window_t* window = phase->window;
  if (window) {
    // One complete period becomes a shim record. Local slots still
    // advance per original record. AIE2P encodes step minus one, so a
    // zero-step axis that revisits the period needs the original strand.
    if (window->periods != 1 || window->byte_stride <= 0 ||
        window->byte_stride > UINT32_MAX ||
        window->byte_stride % shim_dma->transfer_length_granularity ||
        bytes > UINT32_MAX / period ||
        !loom_aie2p_native_prepend_records(&record, period, step)) {
      return false;
    }
    bytes *= period;
    count /= period;
    step = (uint32_t)window->byte_stride;
    period = (uint32_t)window->count;
  }
  if (!loom_aie2p_native_encode_shim_sequence(
          context->family, &record, shim_dma, bytes, step, count, period,
          worker->repetition.shim_words,
          &worker->repetition.shim_repetitions)) {
    return false;
  }
  worker->repetition.count = local_count;
  worker->repetition.phase = phase;
  return true;
}

static iree_status_t loom_aie2p_native_select(
    void* user_data, loom_module_t* module,
    const loom_pipeline_realization_t* realization, bool* out_valid) {
  loom_aie2p_native_context_t* context = user_data;
  *out_valid = false;
  IREE_RETURN_IF_ERROR(
      loom_aie2p_native_select_channels(context, realization, out_valid));
  if (!*out_valid) {
    return iree_ok_status();
  }
  *out_valid = false;
  uint16_t argument_count = 0;
  const loom_value_id_t* arguments =
      loom_func_like_arg_ids(realization->function, &argument_count);
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->pass->arena, argument_count, sizeof(*context->bindings),
      (void**)&context->bindings));
  context->binding_count = argument_count;
  for (uint16_t i = 0; i < argument_count; ++i) {
    if (!loom_type_is_buffer(loom_module_value_type(module, arguments[i]))) {
      return loom_aie2p_native_reject(
          context, realization->function.op,
          IREE_SV("buffer invocation arguments after specialization"));
    }
    context->bindings[i] = (loom_aie2p_native_binding_t){
        .root = arguments[i], .byte_length = 1, .byte_alignment = 4};
  }
  const iree_host_size_t worker_count = realization->invocations.worker_count;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->pass->arena, worker_count, sizeof(*context->workers),
      (void**)&context->workers));
  for (iree_host_size_t i = 0; i < worker_count; ++i) {
    const loom_pipeline_worker_t* source = &realization->workers[i];
    if (source->rank != 2 || source->axes[0].count != 1 ||
        source->axes[1].count != 1 ||
        source->axes[0].origin >= context->family->column_count ||
        source->axes[1].origin >= context->family->row_count) {
      return loom_aie2p_native_reject(
          context, source->source->declaration,
          IREE_SV("a single placed compute tile per strand"));
    }
    const loom_xdna_tile_coordinate_t coordinate = {
        (uint16_t)source->axes[0].origin, (uint16_t)source->axes[1].origin};
    loom_aie2p_native_tile_t* tile =
        &context->tiles[loom_xdna_array_physical_tile_index(context->family,
                                                            coordinate)];
    if (tile->facts->kind != LOOM_XDNA_TILE_KIND_COMPUTE) {
      return loom_aie2p_native_reject(
          context, source->source->declaration,
          IREE_SV("a compute-tile execution location"));
    }
    context->workers[i] = (loom_aie2p_native_worker_t){
        .tile = tile, .cursor_state_argument = LOOM_VALUE_ID_INVALID};
    if (source->transport.cohort_count) {
      uint32_t copy_index = 0;
      for (iree_host_size_t j = 0; j < source->transport.batch_count; ++j) {
        const loom_pipeline_transport_batch_t* batch =
            &source->transport.batches[j];
        const loom_pipeline_transport_cohort_t* first = batch->records;
        if (!first->release) {
          continue;
        }
        loom_aie2p_native_channel_t* channel = loom_aie2p_native_channel(
            context, realization, first->admission->channel);
        const loom_aie2p_native_tile_t* owner =
            context->pool_tiles[channel->pool_index];
        // One admitted batch has a single finite DMA lifetime. Its first
        // transfer acquires ownership and its last returns it, independently
        // of the number of replays. Autonomous repeated admissions retain
        // their per-replay protocol inside the complete stream.
        const uint64_t credits =
            first->admissions == 1 || !batch->replays ? 1 : batch->replays;
        if ((channel->replay.record_count &&
             (channel->replay.record_count != batch->record_count ||
              channel->replay.credits != credits)) ||
            batch->record_count != channel->source->capacity ||
            !channel->record_dense ||
            channel->byte_stride != channel->record_byte_length ||
            batch->replays > UINT32_MAX ||
            credits > (uint64_t)owner->facts->lock_value_maximum) {
          return loom_aie2p_native_reject(
              context, first->admission->op,
              IREE_SV("one contiguous retained FIFO batch with a representable "
                      "replay credit count"));
        }
        channel->replay.record_count = (uint32_t)batch->record_count;
        channel->replay.credits = (uint32_t)credits;
      }
      for (iree_host_size_t j = 0; j < source->transport.batch_count; ++j) {
        const loom_pipeline_transport_batch_t* batch =
            &source->transport.batches[j];
        const loom_pipeline_transport_cohort_t* cohort = batch->records;
        if (cohort->admissions > UINT32_MAX / batch->record_count ||
            (batch->replays &&
             cohort->transfers > UINT32_MAX / batch->record_count)) {
          return loom_aie2p_native_reject(
              context, cohort->admission->op,
              IREE_SV("a complete channel-copy count representable by native "
                      "cursors"));
        }
        bool valid = false;
        IREE_RETURN_IF_ERROR(loom_aie2p_native_claim_transport_cursor(
            context, realization, (uint32_t)i, (uint32_t)j,
            cohort->admission->channel, cohort->admission->op, true,
            cohort->admissions * batch->record_count, &valid));
        if (!valid) {
          return iree_ok_status();
        }
        for (iree_host_size_t k = 0; k < batch->copy_count; ++k) {
          const loom_pipeline_transport_copy_t* copy = &batch->copies[k];
          IREE_RETURN_IF_ERROR(loom_aie2p_native_claim_transport_cursor(
              context, realization, (uint32_t)i, copy_index++,
              copy->destination->channel, copy->destination->reservation, false,
              copy->executions, &valid));
          if (!valid) {
            return iree_ok_status();
          }
        }
      }
      continue;
    }
    if (source->completion.requirement !=
        LOOM_CHANNEL_COMPLETION_REQUIREMENT_NONE) {
      static const iree_string_view_t requirements[] = {
          IREE_SVL(""),
          IREE_SVL("FIFO acquire/reserve/wait/publish/release channel actions"),
          IREE_SVL("statically resolved FIFO record completion identities"),
          IREE_SVL("compatible FIFO completion frontiers at control joins"),
          IREE_SVL("independent slot reuse across blocking channel admission"),
      };
      return loom_aie2p_native_reject(
          context, source->completion.op,
          requirements[source->completion.requirement]);
    }
    for (iree_host_size_t j = 0; j < source->channels.action_count; ++j) {
      const loom_channel_plan_action_t* action = &source->channels.actions[j];
      const loom_op_t* op = action->op;
      switch (action->kind) {
        case LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE:
        case LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE:
        case LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH:
        case LOOM_CHANNEL_PLAN_ACTION_KIND_RELEASE:
        case LOOM_CHANNEL_PLAN_ACTION_KIND_WAIT:
          break;
        default:
          return loom_aie2p_native_reject(
              context, op,
              IREE_SV("FIFO acquire/reserve/wait/publish/release channel "
                      "actions"));
      }
      if (action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE ||
          action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE) {
        loom_aie2p_native_channel_t* channel =
            loom_aie2p_native_channel(context, realization, action->channel);
        loom_aie2p_native_begin_cursor_owner(channel, &realization->invocations,
                                             (uint32_t)i);
        loom_aie2p_native_cursor_t* cursor =
            action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE
                ? &channel->cursor.reader
                : &channel->cursor.writer;
        const bool imported =
            realization->invocations.channels[channel - context->channels]
                .invocation != realization->invocations.workers[i].invocation;
        loom_aie2p_native_cursor_bind(
            cursor, channel->source->capacity, (uint32_t)i,
            source->completion.actions[j].maximum_admissions,
            loom_cfg_execution_count_on_return(
                &source->execution_counts, op->parent_block->region_index) !=
                UINT64_MAX,
            imported);
      }
    }
  }
  // Retained batches use replay-lifetime credits rather than one per storage
  // slot. All distribution facts are available before credit admission.
  for (iree_host_size_t i = 0; i < realization->invocations.channel_count;
       ++i) {
    loom_aie2p_native_channel_t* channel = &context->channels[i];
    loom_aie2p_native_finish_cursor_owners(channel);
    channel->repeat = loom_aie2p_native_channel_repeat(realization, channel);
    channel->balance.balanced |= channel->repeat != NULL;
    const loom_aie2p_native_tile_t* owner =
        context->pool_tiles[channel->pool_index];
    if (!channel->replay.record_count &&
        channel->source->capacity >
            (uint64_t)owner->facts->lock_value_maximum) {
      return loom_aie2p_native_reject(
          context, channel->source->binding,
          IREE_SV("a hardware semaphore pair with enough slot credits"));
    }
  }
  IREE_RETURN_IF_ERROR(
      loom_aie2p_native_assign_channel_locks(context, realization, out_valid));
  if (!*out_valid) {
    return iree_ok_status();
  }
  *out_valid = false;
  // The invocation command stream is one sequential engine. Selecting at most
  // one strand preserves concurrency between independently authored strands.
  // Every other strand retains its own execution engine.
  bool configuration_used = false;
  iree_host_size_t* core_engines = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(context->pass->arena, worker_count,
                                sizeof(*core_engines), (void**)&core_engines));
  context->core_engines = core_engines;
  for (iree_host_size_t i = 0; i < worker_count; ++i) {
    loom_pipeline_worker_t* source = &realization->workers[i];
    loom_aie2p_native_worker_t* worker = &context->workers[i];
    core_engines[i] = IREE_HOST_SIZE_MAX;
    if (source->transport.cohort_count) {
      worker->execution = LOOM_AIE2P_NATIVE_EXECUTION_DISTRIBUTION;
      continue;
    }
    for (iree_host_size_t j = 0; j < source->channels.action_count; ++j) {
      const loom_channel_plan_action_t* action = &source->channels.actions[j];
      const loom_aie2p_native_channel_t* channel =
          loom_aie2p_native_channel(context, realization, action->channel);
      const loom_aie2p_native_tile_t* owner =
          context->pool_tiles[channel->pool_index];
      if (!channel->replay.record_count &&
          source->completion.actions[j].credits >
              (uint32_t)owner->facts->lock_value_maximum) {
        return loom_aie2p_native_reject(
            context, action->op,
            IREE_SV("a completed FIFO prefix within semaphore credit range"));
      }
    }
    bool input = false;
    IREE_RETURN_IF_ERROR(
        loom_aie2p_native_select_input(context, realization, i, &input));
    if (input) {
      worker->execution = LOOM_AIE2P_NATIVE_EXECUTION_INPUT;
      continue;
    }
    bool configure = false;
    bool autonomous = false;
    if (source->transport.steps && !source->channel_repeat) {
      loom_local_value_domain_restore(source->value_domain);
      autonomous =
          loom_aie2p_native_select_autonomous_transfer(context, realization, i);
      configure = !autonomous && !configuration_used &&
                  loom_aie2p_native_can_configure(context, realization, source);
      loom_local_value_domain_release(source->value_domain);
    }
    if (configure) {
      worker->execution = LOOM_AIE2P_NATIVE_EXECUTION_CONFIGURATION;
      configuration_used = true;
      loom_local_value_domain_restore(source->value_domain);
      iree_status_t status = loom_aie2p_native_configure_channels(
          context, realization, source, worker);
      loom_local_value_domain_release(source->value_domain);
      IREE_RETURN_IF_ERROR(status);
      continue;
    }
    if (autonomous) {
      worker->execution = LOOM_AIE2P_NATIVE_EXECUTION_DMA;
      continue;
    }
    core_engines[i] = worker->tile - context->tiles;
  }
  loom_pipeline_execution_conflict_t conflict;
  IREE_RETURN_IF_ERROR(loom_pipeline_execution_build(
      &realization->invocations, core_engines,
      loom_xdna_array_physical_tile_count(context->family),
      context->pass->arena, &context->execution, &conflict));
  if (conflict.second_worker != IREE_HOST_SIZE_MAX) {
    return loom_aie2p_native_reject(
        context,
        realization->workers[conflict.second_worker].source->declaration,
        IREE_SV("an independently assigned compute tile for each "
                "instruction-executing strand"));
  }
  iree_host_size_t* distribution_engines = NULL;
  IREE_RETURN_IF_ERROR(loom_pipeline_execution_coalesce(
      worker_count, context->distribution_sharing,
      context->distribution_sharing_count, context->pass->arena,
      &distribution_engines));
  iree_host_size_t distribution_engine_count = 0;
  for (iree_host_size_t i = 0; i < worker_count; ++i) {
    if (context->workers[i].execution !=
        LOOM_AIE2P_NATIVE_EXECUTION_DISTRIBUTION) {
      distribution_engines[i] = IREE_HOST_SIZE_MAX;
    } else if (distribution_engines[i] == i) {
      distribution_engines[i] = distribution_engine_count++;
    } else {
      // Coalescing retains the lowest ordinal, already assigned above.
      distribution_engines[i] = distribution_engines[distribution_engines[i]];
    }
  }
  context->distribution_engines = distribution_engines;
  IREE_RETURN_IF_ERROR(loom_pipeline_execution_build(
      &realization->invocations, distribution_engines,
      distribution_engine_count, context->pass->arena,
      &context->distribution_execution, &conflict));
  if (conflict.second_worker != IREE_HOST_SIZE_MAX) {
    return loom_aie2p_native_reject(
        context,
        realization->workers[conflict.second_worker].source->declaration,
        IREE_SV("nonoverlapping child lifetimes for shared distribution "
                "endpoints"));
  }
  // A shared cursor follows its admitted engine across child calls. Equal
  // placement alone is insufficient: the execution plan above proves that
  // these workers cannot require progress concurrently. Instruction and
  // distribution engines remain independent even at equal coordinates.
  for (iree_host_size_t i = 0; i < worker_count; ++i) {
    const loom_pipeline_worker_t* source = &realization->workers[i];
    const iree_host_size_t* engines =
        context->workers[i].execution ==
                LOOM_AIE2P_NATIVE_EXECUTION_DISTRIBUTION
            ? distribution_engines
            : core_engines;
    for (iree_host_size_t j = 0; j < source->channels.action_count; ++j) {
      const loom_channel_plan_action_t* action = &source->channels.actions[j];
      const bool reader = action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE;
      if (!reader && action->kind != LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE) {
        continue;
      }
      const loom_aie2p_native_channel_t* channel =
          loom_aie2p_native_channel(context, realization, action->channel);
      const loom_aie2p_native_cursor_t* cursor =
          reader ? &channel->cursor.reader : &channel->cursor.writer;
      if (cursor->shared && (engines[i] == IREE_HOST_SIZE_MAX ||
                             engines[cursor->worker] != engines[i])) {
        return loom_aie2p_native_reject(
            context, action->op,
            IREE_SV("one admitted execution engine for a shared FIFO cursor"));
      }
    }
  }
  for (iree_host_size_t i = 0; i < worker_count; ++i) {
    const loom_pipeline_worker_t* source = &realization->workers[i];
    loom_aie2p_native_worker_t* worker = &context->workers[i];
    if (worker->execution != LOOM_AIE2P_NATIVE_EXECUTION_CORE) {
      continue;
    }
    loom_aie2p_native_tile_t* tile = worker->tile;
    loom_aie2p_native_worker_t* representative =
        &context->workers[context->execution.workers[core_engines[i]]];
    if (!tile->has_worker) {
      if (tile->next_lock == tile->facts->lock_count) {
        return loom_aie2p_native_reject(
            context, source->source->declaration,
            IREE_SV("one semaphore for worker completion"));
      }
      tile->has_worker = true;
      representative->completion_lock = tile->next_lock++;
    }
    worker->completion_lock = representative->completion_lock;
    const loom_xdna_address_window_t* self_window = loom_xdna_array_load_window(
        context->family, tile->coordinate, tile->coordinate);
    worker->completion_selector =
        self_window->lock_selector_base + worker->completion_lock;
    bool valid = false;
    IREE_RETURN_IF_ERROR(loom_aie2p_native_select_channel_accesses(
        context, realization, source, worker, &valid));
    if (!valid) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_xdna_worker_select_storage(
        context->pass, module, context->family, &context->inventory,
        tile->coordinate,
        loom_region_entry_block(loom_func_like_body(realization->function)),
        realization->invocations.workers[i].invocation, source,
        &worker->storage, &valid));
    if (!valid) {
      return iree_ok_status();
    }
  }
  for (iree_host_size_t i = 0; i < realization->invocations.channel_count;
       ++i) {
    const loom_aie2p_native_channel_t* channel = &context->channels[i];
    if (channel->replay.record_count &&
        (channel->cursor.writer.worker == UINT32_MAX ||
         (context->workers[channel->cursor.writer.worker].execution !=
              LOOM_AIE2P_NATIVE_EXECUTION_DMA &&
          context->workers[channel->cursor.writer.worker].execution !=
              LOOM_AIE2P_NATIVE_EXECUTION_DISTRIBUTION &&
          context->workers[channel->cursor.writer.worker].execution !=
              LOOM_AIE2P_NATIVE_EXECUTION_CONFIGURATION &&
          !(context->workers[channel->cursor.writer.worker].execution ==
                LOOM_AIE2P_NATIVE_EXECUTION_INPUT &&
            channel->replay.credits == 1) &&
          !(context->workers[channel->cursor.writer.worker].execution ==
                LOOM_AIE2P_NATIVE_EXECUTION_CORE &&
            context->pool_tiles[channel->pool_index]->facts->kind ==
                LOOM_XDNA_TILE_KIND_MEMORY)))) {
      return loom_aie2p_native_reject(
          context, realization->function.op,
          IREE_SV("a DMA-owned ingress for retained FIFO replay"));
    }
  }
  IREE_RETURN_IF_ERROR(
      loom_aie2p_native_select_progress(context, realization, out_valid));
  if (!*out_valid) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_aie2p_native_select_collectives(context, realization, out_valid));
  if (!*out_valid) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_aie2p_native_select_transfers(context, realization, out_valid));
  if (!*out_valid) {
    return iree_ok_status();
  }
  for (iree_host_size_t i = realization->resources.strand_count;
       i < worker_count; ++i) {
    if (context->workers[i].execution != LOOM_AIE2P_NATIVE_EXECUTION_CORE &&
        context->workers[i].execution != LOOM_AIE2P_NATIVE_EXECUTION_INPUT &&
        !(context->workers[i].execution ==
              LOOM_AIE2P_NATIVE_EXECUTION_DISTRIBUTION &&
          context->workers[i].distribution_phases)) {
      *out_valid = false;
      return loom_aie2p_native_reject(
          context, realization->workers[i].source->declaration,
          IREE_SV("resident child transport start and retirement"));
    }
  }
  if (realization->invocations.lifetimes.has_serial) {
    IREE_RETURN_IF_ERROR(loom_aie2p_native_finalize_endpoints(context));
  }
  IREE_RETURN_IF_ERROR(
      loom_aie2p_native_select_initializers(context, realization, out_valid));
  if (!*out_valid) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_aie2p_native_select_joins(context, out_valid));
  if (!*out_valid) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_aie2p_native_select_cursor_frames(context, realization));
  return loom_pipeline_resources_check_capacity(
      &realization->resources, realization->function.op,
      context->pass->diagnostic_emitter, out_valid);
}

static bool loom_aie2p_native_has_worker_body(const void* user_data,
                                              iree_host_size_t worker_index) {
  const loom_aie2p_native_context_t* context = user_data;
  return context->workers[worker_index].execution ==
         LOOM_AIE2P_NATIVE_EXECUTION_CORE;
}

iree_status_t loom_aie2p_pipeline_realize(loom_pass_t* pass,
                                          loom_module_t* module,
                                          loom_func_like_t function) {
  const loom_aie2p_target_facts_t* target = loom_aie2p_target_facts_cast(
      loom_target_function_version_target_facts(pass->function_version));
  loom_aie2p_native_context_t context = {.pass = pass, .target = target};
  if (!target || !target->deployment) {
    return loom_aie2p_native_reject(&context, function.op,
                                    IREE_SV("an exact deployment profile"));
  }
  context.family = loom_aie2p_deployment_array(target->deployment);
  IREE_RETURN_IF_ERROR(loom_aie2p_native_inventory(&context));
  IREE_RETURN_IF_ERROR(
      loom_aie2p_worker_builder_initialize(module, pass->arena, &context.code));
  const loom_pipeline_realization_callback_t callback = {
      .select = loom_aie2p_native_select,
      .has_worker_body = loom_aie2p_native_has_worker_body,
      .worker = loom_aie2p_native_emit_worker,
      .programs = loom_aie2p_native_emit_programs,
      .entry = loom_aie2p_native_emit_configuration,
      .user_data = &context};
  return loom_pipeline_realize(pass, module, function, &context.inventory,
                               &callback);
}
