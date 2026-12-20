// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/pipeline.h"

#include "loom/analysis/storage_geometry.h"
#include "loom/codegen/low/builder.h"
#include "loom/error/parameter.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/channel/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/pipeline/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/type_registry.h"
#include "loom/pass/builder.h"
#include "loom/target/arch/amd/xdna/aie4/array_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/layout.h"
#include "loom/target/arch/amd/xdna/aie4/profile.h"
#include "loom/target/arch/amd/xdna/aie4/schedule.h"
#include "loom/target/arch/amd/xdna/aie4/stream_group.h"
#include "loom/target/arch/amd/xdna/array/abi_layout.h"
#include "loom/target/arch/amd/xdna/array/binding.h"
#include "loom/target/arch/amd/xdna/array/invocation.h"
#include "loom/target/arch/amd/xdna/array/kernel_realization.h"
#include "loom/target/arch/amd/xdna/array/worker.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/util/cfg_execution.h"

// A finite invocation begins with empty FIFOs. Static admissions consume
// exactly the credits associated with their completion prefixes.
typedef struct loom_aie4_channel_t {
  // Placed payload storage selected from the channel binding.
  loom_xdna_channel_storage_t storage;
  // Non-NULL when native tasks and core locks own this channel's credits.
  loom_aie4_stream_t* stream;
  union {
    // Input of a forwarding FIFO or owner of an outstanding static write.
    const loom_pipeline_worker_t* writer;
    // Ordered child containing the transfer when stream is non-NULL.
    iree_host_size_t activation;
  };
  // Distributor of a forwarding FIFO or owner of an outstanding static read.
  const loom_pipeline_worker_t* reader;
  // Number of slots reserved by producers.
  uint64_t reserved;
  // Prefix of records published.
  uint64_t published;
  // Number of slots acquired by consumers.
  uint64_t acquired;
  // Prefix of released records.
  uint64_t released;
} loom_aie4_channel_t;

typedef struct loom_aie4_pipeline_t {
  // Pass owning temporary selection and source diagnostics.
  loom_pass_t* pass;
  // Admitted physical partition.
  const loom_xdna_array_family_t* family;
  // The deployment supplies one controller per column.
  bool column_programs;
  // Placed SRAM selectable by construction.
  loom_pipeline_realization_inventory_t inventory;
  // Concurrent strands eligible between ordered child joins.
  loom_aie4_schedule_t schedule;
  // Number of incoming buffer arguments, including unused arguments.
  uint16_t binding_count;
  // Placed SRAM and credit ownership by invocation channel.
  loom_aie4_channel_t* channels;
  // Physical selection by worker index.
  loom_aie4_progress_t* workers;
  // Transports still requiring a unique opposite endpoint.
  iree_host_size_t unmatched_streams;
  // Suffix of the next generated core helper.
  uint32_t next_name;
  // Ordered finite actions.
  loom_aie4_action_t* actions;
  // Admitted prefix of actions.
  iree_host_size_t count;
  // Start of the open transfer group, or count at a phase boundary.
  iree_host_size_t first_transfer;
} loom_aie4_pipeline_t;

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
  return loom_aie4_bindings_independent(a, b);
}

// Removing one axis leaves a bounding interval for all remaining coordinates.
// Reinstating the axis repeats that interval at its stride. Use the greatest
// stride so adjacent slices of the same rows can advance independently.
// |translation| divides every displacement of the entire record traversal.
static void loom_aie4_binding_pattern(
    const loom_xdna_array_binding_transfer_t* record, uint32_t period,
    uint32_t stride, uint64_t span, uint64_t translation,
    loom_aie4_binding_pattern_t* pattern) {
  uint32_t pitch = period > 1 ? stride : 0;
  uint32_t count = period;
  uint32_t remaining = record->byte_length / 4;
  pattern->field_count = 0;
  for (uint8_t i = 1; i < record->dimension_count; ++i) {
    const uint32_t wrap = record->dimensions[i - 1].wrap;
    const uint32_t step = record->dimensions[i].step_size;
    pattern->fields[pattern->field_count++] = wrap;
    pattern->fields[pattern->field_count++] = step;
    remaining /= wrap;
    if (step * 4 > pitch) {
      pitch = step * 4;
      count =
          record->dimensions[i].wrap ? record->dimensions[i].wrap : remaining;
    }
  }
  const uint64_t width = span - (uint64_t)(count - 1) * pitch;
  pattern->outer_extent = remaining;
  // A strip remains in the same residue class modulo the common
  // divisor of the row pitch and origin translations. Whole windows
  // can also be disjoint even when their row strips coincide.
  if (translation && pitch) {
    pitch = (uint32_t)iree_math_gcd_u64(pitch, translation);
  }
  pattern->band = (loom_storage_geometry_band_t){
      .period = pitch, .width = iree_min(width, pitch)};
  pattern->windows = (loom_storage_geometry_band_t){
      .period = translation, .width = iree_min(span, translation)};
}

// Consume the canonical copy and channel ownership facts. A borrowed view's
// projection is relative to its admitted FIFO slot, while an external view
// is relative to the caller's binding.
static iree_status_t loom_aie4_project_copy(
    loom_aie4_pipeline_t* pipeline, const loom_module_t* module,
    const loom_pipeline_realization_t* source,
    const loom_pipeline_worker_t* worker, const loom_movement_request_t* copy,
    int64_t binding_offset, uint32_t period, uint32_t stride,
    const loom_pipeline_transport_window_t* window, int64_t projection,
    loom_xdna_channel_storage_t storage, uint32_t slot,
    loom_aie4_action_t* action, bool* out_valid) {
  *out_valid = false;
  const bool load =
      copy->source.memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL;
  const loom_movement_endpoint_t* external = load ? &copy->source : &copy->dest;
  const loom_movement_endpoint_t* local = load ? &copy->dest : &copy->source;
  const uint64_t length = copy->transferred_byte_count;
  if (copy->kind != LOOM_MOVEMENT_KIND_KERNEL_ASYNC_COPY ||
      !iree_any_bit_set(copy->flags, LOOM_MOVEMENT_REQUEST_STATIC_TRANSFER) ||
      external->memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL ||
      local->memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP ||
      binding_offset < 0 || length > UINT32_MAX ||
      external->address_alignment < 4) {
    return loom_xdna_worker_reject(
        pipeline->pass, copy->op,
        IREE_SV("a static transfer between a word-aligned binding and SRAM"));
  }
  const loom_block_t* entry =
      loom_region_entry_block(loom_func_like_body(source->function));
  const loom_value_t* root =
      loom_module_value(module, external->byte_origin_value_id);
  if (!loom_value_is_block_arg(root) || loom_value_def_block(root) != entry) {
    return loom_xdna_worker_reject(pipeline->pass, copy->op,
                                   IREE_SV("an invocation binding"));
  }
  loom_storage_geometry_t geometry;
  loom_storage_geometry_span_t span;
  if (projection < 0 || (uint64_t)projection + length > storage.length ||
      !loom_storage_geometry_query(&worker->facts->context, module, local->type,
                                   &geometry) ||
      !loom_storage_geometry_measure(&geometry, 0, &span) ||
      !loom_storage_geometry_span_is_dense(&span)) {
    return loom_xdna_worker_reject(
        pipeline->pass, copy->op,
        IREE_SV("a contiguous span inside one SRAM record"));
  }
  const uint64_t offset =
      storage.offset + slot * storage.stride + (uint64_t)projection;
  const uint64_t address = (uint64_t)binding_offset;
  if (((offset | address | length | stride) & 3u) ||
      !loom_storage_geometry_query(&worker->facts->context, module,
                                   external->type, &geometry)) {
    return loom_xdna_worker_reject(
        pipeline->pass, copy->op,
        IREE_SV("static external dimensions and whole, aligned DMA words"));
  }
  const uint64_t* tile = pipeline->inventory.memories[storage.pool].coordinates;
  const loom_xdna_dma_facts_t* shim =
      &loom_xdna_array_tile_facts(
           pipeline->family,
           (loom_xdna_tile_coordinate_t){(uint16_t)tile[0], 0})
           ->dma;
  loom_xdna_array_binding_transfer_t record;
  record.byte_length = (uint32_t)length;
  record.span_byte_length = length;
  record.dimension_count = 0;
  if (length && geometry.layout_kind != LOOM_VALUE_FACT_ADDRESS_LAYOUT_DENSE) {
    iree_string_view_t reason;
    if (!loom_xdna_array_resolve_binding_transfer(
            &geometry, geometry.rank, pipeline->family, address, false, 0,
            (uint32_t)length, 1, shim, &record, &reason)) {
      return loom_xdna_worker_reject(pipeline->pass, copy->op, reason);
    }
  }
  const uint64_t advance = (uint64_t)(period - 1) * stride;
  if (advance > shim->address_maximum ||
      address + record.span_byte_length > shim->address_maximum - advance) {
    return loom_xdna_worker_reject(
        pipeline->pass, copy->op,
        IREE_SV("a complete period in the shim address domain"));
  }
  const uint64_t reach = record.span_byte_length + advance;
  uint64_t window_advance = 0;
  if (window && (window->byte_stride < 0 || (window->byte_stride & 3) ||
                 !iree_checked_mul_u64(window->count - 1, window->byte_stride,
                                       &window_advance) ||
                 window_advance > shim->address_maximum - address - reach)) {
    return loom_xdna_worker_reject(pipeline->pass, copy->op,
                                   IREE_SV("aligned advancing windows in the "
                                           "shim address domain"));
  }
  loom_aie4_binding_pattern_t* pattern = NULL;
  // Every possible origin translates the same strips. A window advances
  // by a fixed stride and an index by a known multiple. Their common
  // divisor preserves gaps even between independently selected pages.
  uint64_t translation = window ? (uint64_t)window->byte_stride : 0;
  if (worker->transport.indexed) {
    translation = iree_math_gcd_u64(
        translation, worker->transport.indexed->displacement_multiple);
  }
  if (translation > reach || record.dimension_count > 1 ||
      (period > 1 && stride > length)) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate(
        pipeline->pass->arena, sizeof(*pattern), (void**)&pattern));
    loom_aie4_binding_pattern(&record, period, stride, reach, translation,
                              pattern);
  }
  *action = (loom_aie4_action_t){
      .descriptor = load ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD
                         : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_STORE,
      .location = copy->op->location,
      .ordinal = loom_value_def_index(root),
      .tile = {(uint16_t)tile[0], (uint16_t)tile[1]},
      .binding_offset = address,
      .binding_span = reach + window_advance,
      .pattern = pattern,
      .tile_offset = (uint32_t)offset,
      .length = (uint32_t)length,
      .binding_scope = external->root_value_id == external->byte_origin_value_id
                           ? external->alias_scope_id
                           : LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE};
  *out_valid = true;
  return iree_ok_status();
}

static iree_status_t loom_aie4_select_copy(
    loom_aie4_pipeline_t* pipeline, const loom_module_t* module,
    const loom_pipeline_realization_t* source,
    const loom_pipeline_worker_t* worker, const loom_movement_request_t* copy,
    const uint32_t* slots, bool* out_valid) {
  *out_valid = false;
  const bool load =
      copy->source.memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL;
  const loom_movement_endpoint_t* external = load ? &copy->source : &copy->dest;
  const loom_movement_endpoint_t* local = load ? &copy->dest : &copy->source;
  if (!iree_any_bit_set(external->flags, LOOM_MOVEMENT_ENDPOINT_STATIC_BEGIN)) {
    return loom_xdna_worker_reject(
        pipeline->pass, copy->op,
        IREE_SV("a static offset in the caller binding"));
  }
  const loom_view_region_t* view;
  loom_channel_payload_record_t record;
  if (!loom_channel_completion_try_lookup_payload_record(
          &worker->completion, local->value_id, &record) ||
      !loom_view_region_table_try_lookup(
          &worker->asynchronous->movement.view_regions, local->value_id,
          &view) ||
      !loom_symbolic_expr_is_constant(&view->projection_byte_offset)) {
    return loom_xdna_worker_reject(pipeline->pass, copy->op,
                                   IREE_SV("a statically addressed FIFO slot"));
  }
  const loom_channel_identity_t* identity =
      loom_channel_plan_channel(&worker->channels, record.value_id);
  const iree_host_size_t channel =
      loom_pipeline_invocations_channel_index(&source->invocations, identity);
  uint32_t slot = 0;
  if (slots) {
    const loom_value_ordinal_t ordinal =
        loom_local_value_domain_ordinal(worker->value_domain, record.value_id);
    slot = slots[worker->channels.admissions[ordinal]];
  }
  loom_aie4_action_t* action = &pipeline->actions[pipeline->count];
  IREE_RETURN_IF_ERROR(loom_aie4_project_copy(
      pipeline, module, source, worker, copy,
      external->static_begin_byte_offset, 1, 0, NULL,
      view->projection_byte_offset.facts.range_lo,
      pipeline->channels[channel].storage, slot, action, out_valid));
  if (!*out_valid) {
    return iree_ok_status();
  }
  // Only compare transfers that can share a single shim issue window.
  if (pipeline->count - pipeline->first_transfer == LOOM_AIE4_TRANSFER_LIMIT) {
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
  return iree_ok_status();
}

static bool loom_aie4_acquire(loom_aie4_channel_t* cursor,
                              const loom_pipeline_worker_t* worker,
                              uint64_t* out_position) {
  if (cursor->acquired == cursor->published ||
      (cursor->acquired != cursor->released && cursor->reader != worker)) {
    return false;
  }
  cursor->reader = worker;
  *out_position = cursor->acquired++;
  return true;
}

static bool loom_aie4_advance_channel(loom_aie4_pipeline_t* pipeline,
                                      const loom_pipeline_realization_t* source,
                                      iree_host_size_t worker_index,
                                      iree_host_size_t site) {
  const loom_pipeline_worker_t* worker = &source->workers[worker_index];
  const loom_channel_plan_action_t* action = &worker->channels.actions[site];
  loom_aie4_progress_t* progress = &pipeline->workers[worker_index];
  const iree_host_size_t index = progress->channels[site];
  loom_aie4_channel_t* cursor = &pipeline->channels[index];
  if (cursor->stream) {
    return true;
  }
  const uint64_t capacity =
      source->invocations.channels[index].source->capacity;
  const uint32_t credits = worker->completion.actions[site].credits;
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
      if (!loom_aie4_acquire(cursor, worker, &position)) {
        return false;
      }
      break;
    case LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH:
      cursor->published += credits;
      return true;
    case LOOM_CHANNEL_PLAN_ACTION_KIND_WAIT:
      return true;
    case LOOM_CHANNEL_PLAN_ACTION_KIND_RELEASE:
      cursor->released += credits;
      return true;
    default:
      IREE_ASSERT_UNREACHABLE("unsupported action admitted to finite FIFO");
  }
  if (progress->slots) {
    // Controller transfers refer back to the admission by its SSA handle.
    // A core closes each action directly and needs no per-value slot table.
    const iree_host_size_t ordinal =
        progress->window
            ? site
            : loom_local_value_domain_ordinal(
                  worker->value_domain, loom_op_const_results(action->op)[0]);
    progress->slots[ordinal] = (uint32_t)(position % capacity);
  }
  return true;
}

// A complete transport owns one DMA task pair throughout the core run. A
// sequenced set of phases cannot be armed this way: the sender may read ahead
// and the receiver can finish a local slot before a remote write has drained.
static bool loom_aie4_repeated_transport(const loom_pipeline_worker_t* worker) {
  return worker->transport.steps &&
         (worker->transport.repetitions != 1 || worker->transport.induction ||
          worker->channel_repeat);
}

static iree_status_t loom_aie4_stream_endpoint(
    loom_aie4_pipeline_t* pipeline,
    const loom_pipeline_resource_channel_t* fifo, loom_aie4_channel_t* channel,
    loom_aie4_stream_t* stream, iree_host_size_t activation, bool forwarded,
    bool* out_valid) {
  *out_valid = false;
  if (channel->stream) {
    return loom_xdna_worker_reject(
        pipeline->pass, fifo->binding,
        IREE_SV("one transport and one core endpoint per AIE4 stream"));
  }
  const uint64_t* coordinates =
      pipeline->inventory.memories[channel->storage.pool].coordinates;
  const loom_xdna_tile_coordinate_t coordinate = {(uint16_t)coordinates[0],
                                                  (uint16_t)coordinates[1]};
  const loom_xdna_tile_facts_t* tile =
      loom_xdna_array_tile_facts(pipeline->family, coordinate);
  if (!fifo->geometry->slots_disjoint) {
    return loom_xdna_worker_reject(
        pipeline->pass, fifo->binding,
        IREE_SV("disjoint SRAM slots for an independently advancing FIFO"));
  }
  if (tile->kind != LOOM_XDNA_TILE_KIND_COMPUTE ||
      fifo->capacity > (uint64_t)tile->lock_value_maximum) {
    return loom_xdna_worker_reject(
        pipeline->pass, fifo->binding,
        IREE_SV("local compute slots within the native lock limit"));
  }
  if (forwarded && !fifo->geometry->record_dense) {
    return loom_xdna_worker_reject(
        pipeline->pass, fifo->binding,
        IREE_SV("a dense record at each forwarding destination"));
  }
  channel->stream = stream;
  channel->activation = activation;
  channel->stream->storage = &channel->storage;
  channel->stream->capacity = (uint8_t)fifo->capacity;
  if (forwarded) {
    channel->stream->transfer.tile = coordinate;
    channel->stream->transfer.tile_offset = channel->storage.offset;
  }
  ++pipeline->unmatched_streams;
  *out_valid = true;
  return iree_ok_status();
}

// A one-to-one copy preserves both local rings. DMA frees the sender's
// slot after consuming the published record. The receiver independently
// credits its own slot when the consuming worker releases the record.
static iree_status_t loom_aie4_select_link(
    loom_aie4_pipeline_t* pipeline,
    const loom_pipeline_invocations_t* invocations,
    const loom_pipeline_transport_cohort_t* cohort, iree_host_size_t sender,
    iree_host_size_t activation, bool* out_valid) {
  const iree_host_size_t receiver = loom_pipeline_invocations_channel_index(
      invocations, cohort->destinations[0].channel);
  loom_aie4_stream_t* pair;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(pipeline->pass->arena, 2,
                                                 sizeof(*pair), (void**)&pair));
  pair[0] = (loom_aie4_stream_t){
      .transfer = {.descriptor = AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_STORE,
                   .location = cohort->admission->op->location,
                   .ordinal = UINT64_MAX,
                   .length = pipeline->channels[sender].storage.length},
      .link_records = cohort->admissions,
      .binding_policy = LOOM_AIE4_STREAM_CORE_LINK,
      .peer = UINT8_MAX};
  pair[1] = pair[0];
  pair[1].transfer.descriptor = AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD;
  pair[0].partner = &pair[1];
  pair[1].partner = &pair[0];
  loom_aie4_channel_t* output = &pipeline->channels[sender];
  IREE_RETURN_IF_ERROR(
      loom_aie4_stream_endpoint(pipeline, invocations->channels[sender].source,
                                output, &pair[0], activation, true, out_valid));
  if (!*out_valid) {
    return iree_ok_status();
  }
  return loom_aie4_stream_endpoint(
      pipeline, invocations->channels[receiver].source,
      &pipeline->channels[receiver], &pair[1], activation, true, out_valid);
}

// Concurrent allocations are disjoint. Cores cannot capture a memory
// tile and a local DMA operand always names a FIFO. Count distinct bindings
// on the placed allocation, even when another child reuses its address.
static iree_status_t loom_aie4_select_distributors(
    loom_aie4_pipeline_t* pipeline, const loom_pipeline_realization_t* source,
    bool* out_valid) {
  *out_valid = false;
  const loom_pipeline_invocations_t* invocations = &source->invocations;
  uint8_t* bindings = NULL;
  for (iree_host_size_t i = 0; i < invocations->worker_count; ++i) {
    const loom_pipeline_worker_t* worker = &source->workers[i];
    const loom_pipeline_transport_t* transport = &worker->transport;
    pipeline->workers[i] =
        (loom_aie4_progress_t){.multicast_source = LOOM_AIE4_MULTICAST_ANY};
    const loom_pipeline_indexed_transport_t* indexed = transport->indexed;
    if (!transport->cohort_count && !(indexed && indexed->destination_count)) {
      continue;
    }
    const loom_pipeline_transport_batch_t* batch = transport->batches;
    if (worker->channel_repeat ||
        (!indexed && (transport->batch_count != 1 || batch->replays != 1))) {
      return loom_xdna_worker_reject(
          pipeline->pass, worker->source->declaration,
          IREE_SV("one ordered pass through the same FIFO destinations"));
    }
    const loom_channel_identity_t* origin =
        indexed ? indexed->phase.admission->channel
                : batch->records->admission->channel;
    const iree_host_size_t index =
        loom_pipeline_invocations_channel_index(invocations, origin);
    const loom_pipeline_invocation_channel_t* fifo =
        &invocations->channels[index];
    loom_aie4_channel_t* channel = &pipeline->channels[index];
    const uint64_t* coordinates =
        pipeline->inventory.memories[channel->storage.pool].coordinates;
    const loom_xdna_tile_coordinate_t tile = {(uint16_t)coordinates[0],
                                              (uint16_t)coordinates[1]};
    if (batch &&
        loom_xdna_array_tile_facts(pipeline->family, tile)->kind ==
            LOOM_XDNA_TILE_KIND_COMPUTE &&
        batch->record_count == 1 && batch->records->destination_count == 1) {
      bool valid = false;
      IREE_RETURN_IF_ERROR(loom_aie4_select_link(
          pipeline, invocations, batch->records, index,
          loom_aie4_schedule_activation(&pipeline->schedule, i), &valid));
      if (!valid) {
        return iree_ok_status();
      }
      pipeline->workers[i].streamed = true;
      continue;
    }
    if (!bindings) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate(pipeline->pass->arena,
                                               invocations->storage.count,
                                               (void**)&bindings));
      memset(bindings, 0, invocations->storage.count);
      for (iree_host_size_t j = 0; j < invocations->channel_count; ++j) {
        const iree_host_size_t allocation =
            invocations->channels[j].allocation -
            invocations->storage.allocations;
        bindings[allocation] = bindings[allocation] ? 2 : 1;
      }
    }
    if (channel->reader ||
        bindings[fifo->allocation - invocations->storage.allocations] != 1 ||
        loom_xdna_array_tile_facts(pipeline->family, tile)->kind !=
            LOOM_XDNA_TILE_KIND_MEMORY ||
        !fifo->source->geometry->record_dense ||
        !fifo->source->geometry->slots_disjoint ||
        (batch && batch->record_count > fifo->source->capacity)) {
      return loom_xdna_worker_reject(
          pipeline->pass, fifo->source->binding,
          IREE_SV("a private memory-tile FIFO with one distributor and "
                  "room for the whole source batch"));
    }
    channel->reader = worker;
    pipeline->workers[i].streamed = true;
    ++pipeline->unmatched_streams;
  }
  *out_valid = true;
  return iree_ok_status();
}

static bool loom_aie4_index_field_fits(
    const loom_xdna_channel_storage_t* storage, uint64_t count,
    loom_pipeline_transport_field_t field) {
  if ((field.width != 4 && field.width != 8) || field.offset < 0 ||
      field.stride < 0 || field.stride > UINT32_MAX ||
      (uint64_t)field.offset + field.width > storage->length ||
      (((uint64_t)field.offset + storage->offset) & 3u) ||
      (storage->stride & 3u) || ((uint32_t)field.stride & 3u)) {
    return false;
  }
  const uint32_t remaining =
      storage->length - (uint32_t)field.offset - field.width;
  return !field.stride || count - 1 <= remaining / (uint32_t)field.stride;
}

static iree_status_t loom_aie4_select_stream(
    loom_aie4_pipeline_t* pipeline, const loom_module_t* module,
    const loom_pipeline_realization_t* source,
    const loom_pipeline_worker_t* worker,
    const loom_pipeline_transport_phase_t* phase, iree_host_size_t index,
    bool* out_valid) {
  *out_valid = false;
  if (!phase || worker->channel_repeat || phase->capture_count ||
      !phase->transfer->request.transferred_byte_count ||
      phase->byte_stride < 0 || phase->byte_stride > UINT32_MAX ||
      (phase->byte_stride && phase->period > UINT32_MAX)) {
    return loom_xdna_worker_reject(
        pipeline->pass, worker->source->declaration,
        IREE_SV("one finite, independently repeated FIFO transfer with a "
                "static binding progression"));
  }
  const loom_movement_request_t* copy = &phase->transfer->request;
  loom_aie4_channel_t* channel = &pipeline->channels[index];
  const loom_pipeline_transport_batch_t* batch =
      channel->reader ? channel->reader->transport.batches : NULL;
  const iree_host_size_t activation = loom_aie4_schedule_activation(
      &pipeline->schedule, worker - source->workers);
  if (batch && activation != loom_aie4_schedule_activation(
                                 &pipeline->schedule,
                                 channel->reader - source->workers)) {
    return loom_xdna_worker_reject(
        pipeline->pass, copy->op,
        IREE_SV(
            "a forwarded input and its distributor in the same ordered child"));
  }
  const bool forwarded = channel->reader != NULL;
  if (forwarded) {
    // Separate distributors need matching fixed counts. An indexed
    // distributor copies each record in the producing iteration itself.
    const bool matched =
        batch ? worker->transport.input &&
                    phase->transfers % batch->record_count == 0 &&
                    phase->transfers / batch->record_count ==
                        batch->records->admissions
              : channel->reader == worker;
    if (!matched || channel->writer || !worker->transport.sources_stable ||
        phase->record_byte_offset ||
        copy->transferred_byte_count != channel->storage.length) {
      return loom_xdna_worker_reject(
          pipeline->pass, copy->op,
          IREE_SV(
              "one stable input supplying every complete forwarded record"));
    }
  }
  loom_aie4_action_t transfer;
  IREE_RETURN_IF_ERROR(loom_aie4_project_copy(
      pipeline, module, source, worker, copy, phase->base_byte_offset,
      phase->byte_stride ? (uint32_t)phase->period : 1u,
      (uint32_t)phase->byte_stride, phase->window, phase->record_byte_offset,
      channel->storage, 0, &transfer, out_valid));
  if (!*out_valid) {
    return iree_ok_status();
  }
  loom_aie4_stream_t stream = {.transfer = transfer,
                               .phase = phase,
                               .via_offset = UINT32_MAX,
                               .peer = UINT8_MAX};
  const loom_pipeline_invocations_t* invocations = &source->invocations;
  const loom_pipeline_indexed_transport_t* indexed = worker->transport.indexed;
  const bool strided = transfer.pattern && transfer.pattern->field_count;
  if (indexed) {
    if (indexed->minimum < 0 || indexed->maximum > UINT32_MAX ||
        (indexed->displacement.width != 4 &&
         indexed->displacement.width != 8)) {
      *out_valid = false;
      return loom_xdna_worker_reject(
          pipeline->pass, indexed->load,
          IREE_SV("a nonnegative displacement fitting one unsigned SRAM word"));
    }
    const iree_host_size_t origin = loom_pipeline_invocations_channel_index(
        invocations, indexed->acquisition->channel);
    const loom_xdna_channel_storage_t* storage =
        &pipeline->channels[origin].storage;
    const uint64_t rows =
        indexed->limit.width && phase->window ? phase->window->count : 1;
    if (rows > 1 &&
        indexed->limit_multiple % (1u << LOOM_AIE4_SHIM_WRAP_BITS)) {
      *out_valid = false;
      return loom_xdna_worker_reject(
          pipeline->pass, indexed->load,
          IREE_SV("pitched selections in multiples of 4096 words"));
    }
    const uint64_t period = phase->byte_stride ? phase->period : 1u;
    if ((indexed->segments > 1 || indexed->limit.width) &&
        ((phase->window && rows == 1) || strided ||
         (phase->period > 1 && phase->byte_stride != transfer.length) ||
         period > UINT32_MAX / rows ||
         indexed->segments != phase->transfers / period / rows ||
         (indexed->limit.width &&
          (indexed->step != (transfer.length / 4) * rows ||
           period > UINT32_MAX / indexed->step)))) {
      *out_valid = false;
      return loom_xdna_worker_reject(
          pipeline->pass, indexed->load,
          IREE_SV("contiguous segments with lengths in 32-bit words"));
    }
    if (!loom_aie4_index_field_fits(storage, indexed->segments,
                                    indexed->displacement) ||
        (indexed->limit.width &&
         !loom_aie4_index_field_fits(storage, indexed->segments,
                                     indexed->limit))) {
      *out_valid = false;
      return loom_xdna_worker_reject(
          pipeline->pass, indexed->load,
          IREE_SV("a word-aligned displacement field in every FIFO slot"));
    }
    const uint64_t* coordinates =
        pipeline->inventory.memories[storage->pool].coordinates;
    IREE_RETURN_IF_ERROR(iree_arena_allocate(
        pipeline->pass->arena, sizeof(*stream.index), (void**)&stream.index));
    *stream.index = (loom_aie4_stream_index_t){
        .traversal = indexed,
        .channel = origin,
        .tile = {(uint16_t)coordinates[0], (uint16_t)coordinates[1]},
        .period = (uint32_t)(period * rows),
        .segments = indexed->displacement.stride || indexed->limit.stride
                        ? (uint32_t)indexed->segments
                        : 1};
    stream.transfer.binding_span += (uint32_t)indexed->maximum;
    if (indexed->limit.width) {
      // A later origin can select a shorter suffix. The movement endpoint
      // bounds the start of every individual record, including the last.
      // Its address is binding-relative, while the span starts at the
      // fixed origin of the entire list.
      const loom_movement_endpoint_t* endpoint =
          transfer.descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD
              ? &copy->source
              : &copy->dest;
      const int64_t last = endpoint->begin_byte_offset.facts.range_hi;
      if (last >= phase->base_byte_offset) {
        const uint64_t extent =
            (uint64_t)(last - phase->base_byte_offset) + transfer.length;
        stream.transfer.binding_span =
            iree_min(stream.transfer.binding_span, extent);
      }
    }
  }
  // A column holds one packed selection. A live row traversal packs the
  // same prefix of every row. Independent selectors stay on the shim.
  const bool stageable =
      !indexed ||
      (stream.index->segments == 1 && !strided &&
       (!phase->window || indexed->limit.width) &&
       (!phase->byte_stride || phase->byte_stride == transfer.length));
  if (transfer.descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD) {
    if (stageable && worker->transport.sources_stable) {
      stream.binding_policy =
          copy->cache_policy.cache_temporal == LOOM_CACHE_TEMPORAL_HIGH_TEMPORAL
              ? LOOM_AIE4_STREAM_RETAIN_INPUT
              : LOOM_AIE4_STREAM_STABLE_INPUT;
    }
  } else if (stageable && worker->transport.destination_exclusive &&
             transfer.binding_scope != LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE) {
    stream.binding_policy = LOOM_AIE4_STREAM_EXCLUSIVE_OUTPUT;
  }
  iree_host_size_t count = 1;
  if (forwarded) {
    count =
        batch ? batch->records->destination_count : indexed->destination_count;
    stream.multicast = count > 1;
    channel->writer = worker;
    --pipeline->unmatched_streams;
  }
  loom_aie4_stream_t* endpoints;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pipeline->pass->arena, count, sizeof(*endpoints), (void**)&endpoints));
  if (indexed) {
    pipeline->workers[worker - source->workers].streams = endpoints;
  }
  for (iree_host_size_t i = 0; *out_valid && i < count; ++i) {
    iree_host_size_t destination = index;
    if (forwarded) {
      destination = loom_pipeline_invocations_channel_index(
          invocations, batch ? batch->records->destinations[i].channel
                             : indexed->destinations[i]);
    }
    endpoints[i] = stream;
    IREE_RETURN_IF_ERROR(loom_aie4_stream_endpoint(
        pipeline, invocations->channels[destination].source,
        &pipeline->channels[destination], &endpoints[i], activation, forwarded,
        out_valid));
  }
  return iree_ok_status();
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
  const bool core = !cursor->streamed && !worker->transport.steps;
  if (!worker->transport.cohort_count && !worker->transport.indexed &&
      worker->completion.requirement !=
          LOOM_CHANNEL_COMPLETION_REQUIREMENT_NONE) {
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
  if (core) {
    cursor->window =
        loom_xdna_array_load_window(pipeline->family, coord, coord);
    cursor->program = i;
  }
  if (cursor->streamed) {
    // The opposite core starts and joins the transfer. A controller
    // borrow brackets the run when a FIFO supplies its address.
    if (worker->transport.indexed) {
      if (cursor->streams->index->tile.column != coord.column ||
          cursor->streams->transfer.tile.column != coord.column) {
        pipeline->schedule.independent_columns = false;
      }
      const loom_aie4_channel_t* origin =
          &pipeline->channels[cursor->streams->index->channel];
      if (origin->stream || origin->reader) {
        return loom_xdna_worker_reject(
            pass, worker->source->declaration,
            IREE_SV("a published resident record for an indexed DMA"));
      }
      cursor->count = 2;
    }
    *out_valid = true;
    return iree_ok_status();
  }
  bool needs_slots = false;
  bool static_actions = false;
  bool core_links = false;
  uint32_t input_count = 0;
  bool paired_inputs = true;
  uint16_t pair_block = 0;
  uint32_t acquired = 0;
  uint32_t released = 0;
  uint32_t retired_inputs = 0;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pass->arena, worker->channels.action_count, sizeof(*cursor->channels),
      (void**)&cursor->channels));
  for (iree_host_size_t j = 0; j < worker->channels.action_count; ++j) {
    const loom_channel_plan_action_t* action = &worker->channels.actions[j];
    const uint16_t block = action->op->parent_block->region_index;
    const iree_host_size_t channel =
        loom_pipeline_invocations_channel_index(invocations, action->channel);
    cursor->channels[j] = channel;
    // Serial child joins order whole constructions. Between those joins
    // strands communicate through FIFO credits. If all of a strand's
    // credits live in its column, controller order implements these edges.
    if (pipeline->schedule.independent_columns) {
      const uint32_t pool = pipeline->channels[channel].storage.pool;
      if (pipeline->inventory.memories[pool].coordinates[0] != coord.column) {
        pipeline->schedule.independent_columns = false;
      }
    }
    if (pipeline->channels[channel].reader) {
      return loom_xdna_worker_reject(
          pass, action->op,
          IREE_SV("only the distributor may consume the forwarded FIFO"));
    }
    loom_aie4_stream_t* stream = pipeline->channels[channel].stream;
    if (stream && !core) {
      return loom_xdna_worker_reject(
          pass, action->op,
          IREE_SV("one core endpoint opposite each AIE4 DMA stream"));
    }
    static_actions |= !stream;
    // Static credits retire at core DONE. The core executes its own loops,
    // so only the visits per completed invocation determine slot assignment.
    if (core && !stream &&
        loom_cfg_execution_count_on_return(&worker->execution_counts, block) !=
            1) {
      return loom_xdna_worker_reject(
          pass, action->op,
          IREE_SV("one execution of each FIFO action per core invocation"));
    }
    switch (action->kind) {
      case LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE:
      case LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE: {
        needs_slots |=
            !stream && invocations->channels[channel].source->capacity > 1;
        if (core) {
          const loom_xdna_channel_storage_t storage =
              pipeline->channels[channel].storage;
          const uint64_t* placement =
              pipeline->inventory.memories[storage.pool].coordinates;
          if (placement[0] != worker->axes[0].origin ||
              placement[1] != worker->axes[1].origin) {
            return loom_xdna_worker_reject(
                pass, action->op,
                IREE_SV("FIFO storage on the worker's own compute tile"));
          }
          if (stream) {
            if (!stream->owner) {
              if (pipeline->channels[channel].activation !=
                  loom_aie4_schedule_activation(&pipeline->schedule, i)) {
                return loom_xdna_worker_reject(
                    pass, action->op,
                    IREE_SV(
                        "a core and its DMA stream in the same ordered child"));
              }
              --pipeline->unmatched_streams;
              core_links |= loom_aie4_core_link(stream);
              input_count += loom_aie4_ingress(stream);
              cursor->multicast_inputs += stream->multicast;
            }
            const iree_string_view_t requirement = loom_aie4_attach_stream(
                cursor, worker, tile, stream, j, retired_inputs);
            if (!iree_string_view_is_empty(requirement)) {
              return loom_xdna_worker_reject(pass, action->op, requirement);
            }
          }
        }
        break;
      }
      case LOOM_CHANNEL_PLAN_ACTION_KIND_RELEASE:
        // The entry block dominates every later reservation. Returning
        // the sole credit ends both the DMA and the core's use of the slot.
        if (!block && stream &&
            stream->binding_policy == LOOM_AIE4_STREAM_ENTRY_INPUT &&
            worker->completion.actions[j].credits) {
          retired_inputs |= 1u << stream->free_lock;
        }
        break;
      case LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH:
        break;
      case LOOM_CHANNEL_PLAN_ACTION_KIND_WAIT:
        cursor->reborrows = true;
        break;
      default:
        return loom_xdna_worker_reject(pass, action->op,
                                       IREE_SV("ordinary FIFO admissions"));
    }
    // Prove whole rounds per basic block. A loop or branch then repeats
    // only complete pairs, with neither input holding an earlier credit.
    if (paired_inputs && stream && loom_aie4_ingress(stream)) {
      const uint32_t bit = 1u << stream->free_lock;
      if (!acquired) {
        pair_block = block;
      }
      paired_inputs = pair_block == block;
      if (action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE) {
        paired_inputs &= !(acquired & bit);
        acquired |= bit;
      } else if (worker->completion.actions[j].credits) {
        paired_inputs &=
            worker->completion.actions[j].credits == 1 && (acquired & bit) != 0;
        released |= bit;
        if (iree_math_count_ones_u32(released) == LOOM_AIE4_CORE_RECEIVERS) {
          acquired = 0;
          released = 0;
        }
      }
    }
  }
  if (paired_inputs && !acquired) {
    cursor->input_order = LOOM_AIE4_INPUT_ORDER_PAIRED;
  } else if (!core_links && input_count == LOOM_AIE4_CORE_RECEIVERS &&
             worker->execution_counts.path == LOOM_CFG_EXECUTION_PATH_FIXED) {
    cursor->input_order = LOOM_AIE4_INPUT_ORDER_FIXED;
  }
  iree_host_size_t steps = worker->transport.count;
  if (core) {
    // Only statically admitted FIFOs need a controller-side block visit.
    steps = static_actions ? worker->graph->reverse_postorder.count + 1 : 1;
    ++*capacity;
  } else {
    for (iree_host_size_t j = 0; j < worker->transport.count; ++j) {
      if (worker->transport.steps[j].kind ==
          LOOM_PIPELINE_TRANSPORT_STEP_TRANSFER) {
        ++*capacity;
      }
    }
  }
  cursor->count = steps;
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
    const iree_host_size_t count =
        core ? worker->channels.action_count : worker->channels.value_count;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        pass->arena, count, sizeof(*cursor->slots), (void**)&cursor->slots));
  }
  *out_valid = true;
  return iree_ok_status();
}

// Each program runs to completion without controller intervention. Hold its
// statically admitted payloads until DONE. Streams exchange their own
// credits on the tile throughout this interval.
static void loom_aie4_schedule_core(loom_aie4_pipeline_t* pipeline,
                                    const loom_pipeline_realization_t* source,
                                    iree_host_size_t index) {
  const loom_pipeline_worker_t* worker = &source->workers[index];
  loom_aie4_progress_t* cursor = &pipeline->workers[index];
  if (cursor->pending_indices) {
    return;
  }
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
          !loom_aie4_advance_channel(pipeline, source, index, j)) {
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
  // Only static credits become visible at DONE.
  const iree_host_size_t completed = cursor->count > 1 ? plan->action_count : 0;
  for (iree_host_size_t j = 0; j < completed; ++j) {
    const loom_channel_plan_action_t* action = &plan->actions[j];
    if (action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH ||
        action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_RELEASE) {
      loom_aie4_advance_channel(pipeline, source, index, j);
    }
  }
  ++cursor->next;
}

// Acquire in the transfer sweep, after any publishing core group has
// completed. Only a subsequent sweep can return this credit, so another
// producer cannot reuse the word before all consuming groups have drained.
static void loom_aie4_schedule_index(loom_aie4_pipeline_t* pipeline,
                                     const loom_pipeline_realization_t* source,
                                     const loom_pipeline_worker_t* worker,
                                     loom_aie4_progress_t* cursor) {
  loom_aie4_stream_index_t* index = cursor->streams->index;
  loom_aie4_channel_t* channel = &pipeline->channels[index->channel];
  const iree_host_size_t count =
      iree_max(1, index->traversal->destination_count);
  if (!cursor->next) {
    uint64_t position;
    if (loom_aie4_acquire(channel, worker, &position)) {
      const uint64_t capacity =
          source->invocations.channels[index->channel].source->capacity;
      index->offset =
          (uint32_t)(channel->storage.offset +
                     (position % capacity) * channel->storage.stride);
      for (iree_host_size_t i = 0; i < count; ++i) {
        --pipeline->workers[cursor->streams[i].owner - source->workers]
              .pending_indices;
      }
      ++cursor->next;
    }
  } else {
    while (cursor->within_block < count) {
      const loom_aie4_stream_t* endpoint =
          &cursor->streams[cursor->within_block];
      const loom_aie4_progress_t* owner =
          &pipeline->workers[endpoint->owner - source->workers];
      if (owner->next != owner->count) {
        return;
      }
      ++cursor->within_block;
    }
    ++channel->released;
    ++cursor->next;
  }
}

// Transport can yield between any two completed transfers. A blocked FIFO
// action stays at the head until a different strand produces its credit.
static iree_status_t loom_aie4_schedule_transport(
    loom_aie4_pipeline_t* pipeline, const loom_module_t* module,
    const loom_pipeline_realization_t* source, iree_host_size_t index,
    bool* out_valid) {
  const loom_pipeline_worker_t* worker = &source->workers[index];
  loom_aie4_progress_t* cursor = &pipeline->workers[index];
  *out_valid = true;
  if (worker->transport.indexed) {
    loom_aie4_schedule_index(pipeline, source, worker, cursor);
    return iree_ok_status();
  }
  while (cursor->next < cursor->count) {
    const loom_pipeline_transport_step_t* step =
        &worker->transport.steps[cursor->next];
    if (step->kind == LOOM_PIPELINE_TRANSPORT_STEP_CHANNEL &&
        !loom_aie4_advance_channel(
            pipeline, source, index,
            step->source.channel - worker->channels.actions)) {
      break;
    }
    if (step->kind == LOOM_PIPELINE_TRANSPORT_STEP_TRANSFER) {
      IREE_RETURN_IF_ERROR(loom_aie4_select_copy(
          pipeline, module, source, worker, &step->source.transfer->request,
          cursor->slots, out_valid));
      if (!*out_valid) {
        break;
      }
    }
    ++cursor->next;
  }
  return iree_ok_status();
}

// Compare the constants that worker materialization substitutes into a body.
// A pointer can arrive as a local buffer and a separate scalar displacement.
static bool loom_aie4_same_constants(const loom_module_t* module,
                                     const loom_pipeline_worker_t* a,
                                     const loom_pipeline_worker_t* b,
                                     iree_host_size_t capture_count) {
  uint16_t argument_count;
  const loom_value_id_t* arguments =
      loom_func_like_arg_ids(a->function, &argument_count);
  if (a->binding_count + capture_count == argument_count) {
    return true;
  }
  for (uint16_t i = 0; i < argument_count; ++i) {
    const loom_value_id_t argument = arguments[i];
    const loom_type_t type = loom_module_value_type(module, argument);
    if (loom_channel_type_isa(type) || loom_type_is_buffer(type) ||
        loom_type_is_view(type) ||
        !loom_module_value_has_uses(module, argument)) {
      continue;
    }
    if (a->literal_captures && a->literal_captures[i]) {
      if (!b->literal_captures ||
          a->literal_captures[i] != b->literal_captures[i]) {
        return false;
      }
      continue;
    }
    const loom_value_facts_t x =
        loom_value_fact_table_lookup(a->facts, argument);
    if (!loom_type_is_scalar(type) || !loom_value_facts_is_exact(x) ||
        !loom_value_facts_equal(
            x, loom_value_fact_table_lookup(b->facts, argument))) {
      return false;
    }
  }
  return true;
}

// Instances of the same worker can share an image when their materialized
// constants, local addresses, channel actions and locks are identical.
// Physical tiles and their external DMA bindings stay with the controller.
static bool loom_aie4_same_program(const loom_aie4_pipeline_t* pipeline,
                                   const loom_module_t* module,
                                   const loom_pipeline_realization_t* source,
                                   iree_host_size_t lhs, iree_host_size_t rhs) {
  const loom_pipeline_worker_t* a = &source->workers[lhs];
  const loom_pipeline_worker_t* b = &source->workers[rhs];
  const loom_aie4_progress_t* left = &pipeline->workers[lhs];
  const loom_aie4_progress_t* right = &pipeline->workers[rhs];
  if (a->function.op != b->function.op || left->window != right->window) {
    return false;
  }
  // Storage selection groups the same formals by their placed address. A
  // permutation can preserve the addresses while exchanging their operands.
  for (iree_host_size_t i = 0; i < left->captures.count; ++i) {
    const loom_xdna_worker_capture_t* x = &left->captures.accesses[i];
    const loom_xdna_worker_capture_t* y = &right->captures.accesses[i];
    if (x->argument != y->argument || x->address != y->address ||
        x->byte_offset != y->byte_offset) {
      return false;
    }
  }
  for (iree_host_size_t i = 0; i < a->channels.action_count; ++i) {
    const loom_aie4_channel_t* x = &pipeline->channels[left->channels[i]];
    const loom_aie4_channel_t* y = &pipeline->channels[right->channels[i]];
    if (x->storage.offset != y->storage.offset ||
        x->storage.stride != y->storage.stride ||
        x->storage.length != y->storage.length ||
        (x->stream == NULL) != (y->stream == NULL)) {
      return false;
    }
    if (x->stream) {
      if (x->stream->capacity != y->stream->capacity ||
          x->stream->free_lock != y->stream->free_lock ||
          loom_aie4_ingress(x->stream) != loom_aie4_ingress(y->stream) ||
          a->completion.actions[i].credits !=
              b->completion.actions[i].credits) {
        return false;
      }
    } else if (a->channels.actions[i].kind ==
                   LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE ||
               a->channels.actions[i].kind ==
                   LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE) {
      const uint32_t x_slot = left->slots ? left->slots[i] : 0;
      const uint32_t y_slot = right->slots ? right->slots[i] : 0;
      if (x_slot != y_slot) {
        return false;
      }
    }
  }
  return loom_aie4_same_constants(module, a, b, left->captures.count);
}

static iree_status_t loom_aie4_select(void* user_data, loom_module_t* module,
                                      const loom_pipeline_realization_t* source,
                                      bool* out_valid) {
  loom_aie4_pipeline_t* pipeline = user_data;
  loom_pass_t* pass = pipeline->pass;
  *out_valid = false;
  const loom_pipeline_invocations_t* invocations = &source->invocations;
  if (invocations->lifetimes.control_step) {
    return loom_xdna_worker_reject(
        pass, invocations->lifetimes.control_step->operation,
        IREE_SV("straight-line AIE4 child composition with storage and "
                "channel actions in the child or its enclosing construction"));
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
  loom_aie4_schedule_t* schedule = &pipeline->schedule;
  IREE_RETURN_IF_ERROR(loom_aie4_schedule_initialize(
      invocations, &pipeline->inventory, pipeline->family,
      pipeline->column_programs, pass->arena, schedule));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pass->arena, invocations->channel_count, sizeof(*pipeline->channels),
      (void**)&pipeline->channels));
  for (iree_host_size_t i = 0; i < invocations->channel_count; ++i) {
    const loom_pipeline_invocation_channel_t* channel =
        &invocations->channels[i];
    pipeline->channels[i] = (loom_aie4_channel_t){0};
    if (!loom_xdna_channel_storage(channel, &pipeline->channels[i].storage)) {
      return loom_xdna_worker_reject(
          pass, channel->source->binding,
          IREE_SV("specialized SRAM channel storage"));
    }
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pass->arena, invocations->worker_count, sizeof(*pipeline->workers),
      (void**)&pipeline->workers));
  bool selected = false;
  IREE_RETURN_IF_ERROR(
      loom_aie4_select_distributors(pipeline, source, &selected));
  if (!selected) {
    return iree_ok_status();
  }
  const bool forwarding = pipeline->unmatched_streams != 0;
  // Identify the DMA-owned endpoints before selecting their opposite
  // workers. Construction order does not constrain producer placement.
  for (iree_host_size_t i = 0; i < invocations->worker_count; ++i) {
    loom_pipeline_worker_t* worker = &source->workers[i];
    const bool repeated =
        worker->transport.indexed || loom_aie4_repeated_transport(worker);
    if (!repeated && (!forwarding || !worker->transport.input)) {
      continue;
    }
    const loom_pipeline_transport_phase_t* phase =
        worker->transport.indexed
            ? &worker->transport.indexed->phase
            : loom_pipeline_transport_single_phase(&worker->transport);
    const iree_host_size_t channel =
        phase ? loom_pipeline_invocations_channel_index(
                    invocations, phase->admission->channel)
              : 0;
    if (!repeated && (!phase || !pipeline->channels[channel].reader)) {
      continue;
    }
    pipeline->workers[i].streamed = true;
    bool valid;
    loom_local_value_domain_restore(worker->value_domain);
    iree_status_t status = loom_aie4_select_stream(
        pipeline, module, source, worker, phase, channel, &valid);
    loom_local_value_domain_release(worker->value_domain);
    IREE_RETURN_IF_ERROR(status);
    if (!valid) {
      return iree_ok_status();
    }
  }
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
    if (schedule->scopes && pipeline->workers[i].count) {
      loom_aie4_schedule_include(schedule, i,
                                 (uint32_t)source->workers[i].axes[0].origin);
    }
  }
  if (pipeline->unmatched_streams) {
    return loom_xdna_worker_reject(
        pass, source->function.op,
        IREE_SV("one core endpoint opposite each AIE4 DMA stream"));
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(pass->arena, capacity,
                                                 sizeof(*pipeline->actions),
                                                 (void**)&pipeline->actions));
  const loom_xdna_tile_facts_t* column_memory = loom_xdna_array_tile_kind_facts(
      pipeline->family, LOOM_XDNA_TILE_KIND_MEMORY);
  const loom_aie4_action_t* resident[LOOM_AIE4_TILE_LIMIT] = {0};
  while (remaining) {
    if (schedule->changed) {
      loom_aie4_schedule_advance(schedule, &pipeline->inventory,
                                 pipeline->family);
    }
    const iree_host_size_t before = remaining;
    pipeline->first_transfer = pipeline->count;
    // Finish all currently runnable transfers before consuming their FIFO
    // credits. Construction order may interleave transport and core strands.
    for (iree_host_size_t w = 0; w < schedule->count; ++w) {
      const iree_host_size_t i = schedule->workers ? schedule->workers[w] : w;
      loom_aie4_progress_t* cursor = &pipeline->workers[i];
      const iree_host_size_t next = cursor->next;
      if (next == cursor->count || cursor->window) {
        continue;
      }
      loom_pipeline_worker_t* worker = &source->workers[i];
      loom_local_value_domain_restore(worker->value_domain);
      bool valid = false;
      iree_status_t status =
          loom_aie4_schedule_transport(pipeline, module, source, i, &valid);
      loom_local_value_domain_release(worker->value_domain);
      if (!iree_status_is_ok(status) || !valid) {
        return status;
      }
      remaining -= cursor->next - next;
      if (schedule->scopes && cursor->next == cursor->count) {
        loom_aie4_schedule_finish(schedule, i);
      }
    }
    // Core admission only permits storage local to the executing tile.
    // Different workers exchange records through DMA between their local
    // rings. Reusing a tile starts a new, ordered group.
    loom_aie4_stream_group_t group = {0};
    for (iree_host_size_t w = 0; w < schedule->count; ++w) {
      const iree_host_size_t i = schedule->workers ? schedule->workers[w] : w;
      loom_aie4_progress_t* cursor = &pipeline->workers[i];
      const iree_host_size_t next = cursor->next;
      if (next == cursor->count || !cursor->window) {
        continue;
      }
      loom_aie4_schedule_core(pipeline, source, i);
      remaining -= cursor->next - next;
      if (cursor->next != cursor->count) {
        continue;
      }
      if (schedule->scopes) {
        loom_aie4_schedule_finish(schedule, i);
      }
      loom_aie4_action_t* run = &pipeline->actions[pipeline->count - 1];
      const uint32_t tile =
          loom_xdna_array_physical_tile_index(pipeline->family, run->tile);
      run->tile_offset = schedule->resident_bytes[tile];
      // Core reset preserves program memory. Keep the last placed worker's
      // symbol if its constants, local slots, and FIFO credits still match.
      // External transfers and data initialization belong to the new run.
      const loom_aie4_action_t* previous = resident[tile];
      resident[tile] = run;
      if (previous && loom_aie4_same_program(pipeline, module, source,
                                             previous->ordinal, i)) {
        cursor->program = pipeline->workers[previous->ordinal].program;
      } else {
        for (const loom_aie4_action_t* prior = group.first;
             prior && prior < run; ++prior) {
          if (loom_aie4_same_program(pipeline, module, source, prior->ordinal,
                                     i)) {
            cursor->program = pipeline->workers[prior->ordinal].program;
            break;
          }
        }
      }
      loom_aie4_stream_group_append(&group, pipeline->family, pipeline->workers,
                                    schedule->column_bytes,
                                    column_memory->memory.local_capacity, run);
      // Bind a link to the two run ordinals as soon as their groups are
      // final. An unassigned peer has ordinal UINT64_MAX.
      for (loom_aie4_stream_t* stream = cursor->streams; stream;
           stream = stream->next) {
        if (!loom_aie4_core_link(stream)) {
          continue;
        }
        stream->transfer.ordinal = pipeline->count - 1;
        if (stream->partner->transfer.ordinal <
            pipeline->count - group.first->group_size) {
          return loom_xdna_worker_reject(
              pass, stream->owner->source->declaration,
              IREE_SV(
                  "both ends of a core FIFO copy in the same program group"));
        }
      }
    }
    if (before == remaining) {
      return loom_xdna_worker_reject(
          pass, source->function.op,
          IREE_SV("enough ready FIFO slots to complete transfers and whole "
                  "AIE4 worker programs"));
    }
    if ((schedule->join_columns || !remaining) && pipeline->count) {
      pipeline->actions[pipeline->count - 1].join_columns = true;
    }
  }
  *out_valid = true;
  return iree_ok_status();
}

static bool loom_aie4_has_worker_body(const void* user_data,
                                      iree_host_size_t worker_index) {
  const loom_aie4_pipeline_t* pipeline = user_data;
  const loom_aie4_progress_t* worker = &pipeline->workers[worker_index];
  return worker->window && worker->program == worker_index;
}

typedef struct loom_aie4_endpoint_t {
  // Placed SRAM ring base.
  loom_value_id_t buffer;
  // Admission on the ready (input) or free (output) lock.
  loom_symbol_ref_t take;
  // Credit release on the opposite lock.
  loom_symbol_ref_t give;
  // SSA state index when this endpoint has more than one slot.
  iree_host_size_t cursor;
} loom_aie4_endpoint_t;

typedef struct loom_aie4_bindings_t {
  // Placed SRAM and admitted record slots.
  loom_aie4_pipeline_t* pipeline;
  // Independent instances sharing the immutable selection.
  const loom_pipeline_realization_t* source;
  // Instance receiving the bindings.
  iree_host_size_t worker_index;
  // Byte offset of the first FIFO record.
  loom_value_id_t origin;
  // Local endpoints indexed by their lock pair.
  loom_aie4_endpoint_t* endpoints;
} loom_aie4_bindings_t;

static iree_status_t loom_aie4_helper(
    const loom_aie4_bindings_t* bindings, loom_module_t* module,
    const loom_type_t* argument, const loom_type_t* result,
    loom_builder_t* code, loom_op_t** function, loom_symbol_ref_t* out_symbol) {
  loom_aie4_pipeline_t* pipeline = bindings->pipeline;
  IREE_RETURN_IF_ERROR(loom_xdna_worker_symbol(
      module, "aie4", &pipeline->next_name, out_symbol));
  loom_string_id_t contract;
  IREE_RETURN_IF_ERROR(loom_module_intern_string(
      module, IREE_SV("amd.xdna.aie4.core"), &contract));
  return loom_xdna_worker_define_helper(
      module, bindings->source, bindings->worker_index,
      pipeline->pass->diagnostic_emitter, contract, *out_symbol, argument,
      argument != NULL, result, result != NULL, code, function);
}

// Return the address through an ordinary inlinable Low helper. Its caller
// retains the source view, alignment, and all indexes for memory analysis.
static iree_status_t loom_aie4_address_helper(
    const loom_aie4_bindings_t* bindings, loom_rewriter_t* rewriter,
    uint32_t address, loom_location_id_t location,
    loom_symbol_ref_t* out_symbol) {
  loom_module_t* module = rewriter->module;
  const loom_low_descriptor_set_t* set = loom_aie4_core_descriptor_set();
  loom_type_t pointer;
  IREE_RETURN_IF_ERROR(loom_low_build_register_type(
      set, AIE4_CORE_REG_CLASS_ID_AIE4_P, 1, &pointer));
  loom_builder_t code;
  loom_op_t* function;
  IREE_RETURN_IF_ERROR(loom_aie4_helper(bindings, module, NULL, &pointer, &code,
                                        &function, out_symbol));
  loom_named_attr_t immediate = {.value = loom_attr_i64(address)};
  IREE_RETURN_IF_ERROR(
      loom_module_intern_string(module, IREE_SV("i"), &immediate.name_id));
  loom_op_t* value;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_const(
      &code, set, &set->descriptors[AIE4_CORE_DESCRIPTOR_REF_CORE_MOV_P],
      loom_make_named_attr_slice(&immediate, 1), pointer, location, &value));
  loom_op_t* ret;
  return loom_low_return_build(&code, loom_op_results(value), 1, location,
                               &ret);
}

// Lock operands are signed credit deltas. The ISA and its schedule own
// the ordering distances between these updates and SRAM accesses.
static iree_status_t loom_aie4_lock_helper(const loom_aie4_bindings_t* bindings,
                                           loom_module_t* module,
                                           uint16_t descriptor,
                                           uint16_t selector,
                                           loom_location_id_t location,
                                           loom_symbol_ref_t* out_symbol) {
  const loom_low_descriptor_set_t* set = loom_aie4_core_descriptor_set();
  loom_type_t scalar;
  IREE_RETURN_IF_ERROR(loom_low_build_register_type(
      set, AIE4_CORE_REG_CLASS_ID_AIE4_R, 1, &scalar));
  loom_builder_t code;
  loom_op_t* function;
  IREE_RETURN_IF_ERROR(loom_aie4_helper(bindings, module, &scalar, NULL, &code,
                                        &function, out_symbol));
  loom_named_attr_t id = {.value = loom_attr_i64(selector)};
  IREE_RETURN_IF_ERROR(
      loom_module_intern_string(module, IREE_SV("id"), &id.name_id));
  loom_op_t* op;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
      &code, set, &set->descriptors[descriptor], 0,
      loom_region_entry_block(loom_low_func_def_body(function))->arg_ids, 1,
      loom_make_named_attr_slice(&id, 1), NULL, 0, NULL, 0, location, &op));
  return loom_low_return_build(&code, NULL, 0, location, &op);
}

static iree_status_t loom_aie4_credit(loom_builder_t* builder,
                                      loom_symbol_ref_t helper, int32_t delta,
                                      loom_location_id_t location) {
  loom_op_t *constant, *op;
  IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
      builder, loom_attr_i64(delta), loom_type_scalar(LOOM_SCALAR_TYPE_I32),
      location, &constant));
  return loom_low_invoke_build(builder, 0, 0, 0, 0, helper,
                               loom_op_results(constant), 1, NULL, 0, NULL, 0,
                               location, &op);
}

// Bind a base once per ring. Only advancing cursors cross CFG edges.
static iree_status_t loom_aie4_bind_streams(loom_aie4_bindings_t* bindings,
                                            loom_rewriter_t* rewriter,
                                            const loom_aie4_progress_t* worker,
                                            loom_value_id_t* initial_state,
                                            iree_host_size_t* state_count) {
  const loom_xdna_address_window_t* window = worker->window;
  loom_op_t* origin;
  IREE_RETURN_IF_ERROR(
      loom_index_constant_build(&rewriter->builder, loom_attr_i64(0),
                                loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET),
                                LOOM_LOCATION_UNKNOWN, &origin));
  bindings->origin = loom_index_constant_result(origin);
  for (const loom_aie4_stream_t* stream = worker->streams; stream;
       stream = stream->next) {
    const loom_location_id_t location = stream->transfer.location;
    loom_aie4_endpoint_t* endpoint =
        &bindings->endpoints[stream->free_lock / 2];
    const uint32_t address = window->base + stream->storage->offset;
    loom_symbol_ref_t base;
    IREE_RETURN_IF_ERROR(
        loom_aie4_address_helper(bindings, rewriter, address, location, &base));
    IREE_RETURN_IF_ERROR(loom_xdna_worker_storage_base(
        &rewriter->builder, base, address, location, &endpoint->buffer));
    const uint16_t selector = window->lock_selector_base + stream->free_lock;
    const bool ingress = loom_aie4_ingress(stream);
    IREE_RETURN_IF_ERROR(loom_aie4_lock_helper(
        bindings, rewriter->module, AIE4_CORE_DESCRIPTOR_REF_CORE_ACQ,
        selector + ingress, location, &endpoint->take));
    IREE_RETURN_IF_ERROR(loom_aie4_lock_helper(
        bindings, rewriter->module, AIE4_CORE_DESCRIPTOR_REF_CORE_REL,
        selector + !ingress, location, &endpoint->give));
    if (stream->capacity > 1) {
      endpoint->cursor = *state_count;
      initial_state[(*state_count)++] = bindings->origin;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_aie4_bind_channel(
    void* user_data, loom_rewriter_t* rewriter,
    const loom_channel_plan_action_t* action, loom_value_id_t* state,
    iree_host_size_t state_count, loom_value_id_t* results) {
  const loom_aie4_bindings_t* bindings = user_data;
  const loom_pipeline_realization_t* source = bindings->source;
  const iree_host_size_t index = bindings->worker_index;
  const loom_aie4_progress_t* worker = &bindings->pipeline->workers[index];
  const loom_channel_materialization_instance_t* instance =
      &source->instances[index].channels;
  const iree_host_size_t site = action - instance->plan.actions;
  const loom_aie4_channel_t* channel =
      &bindings->pipeline->channels[worker->channels[site]];
  const loom_aie4_stream_t* stream = channel->stream;
  const loom_aie4_endpoint_t* endpoint =
      stream ? &bindings->endpoints[stream->free_lock / 2] : NULL;
  loom_builder_t* builder = &rewriter->builder;
  const loom_location_id_t location = action->op->location;
  if (action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH ||
      action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_RELEASE) {
    const uint32_t credits =
        source->workers[index].completion.actions[site].credits;
    return stream && credits ? loom_aie4_credit(builder, endpoint->give,
                                                (int32_t)credits, location)
                             : iree_ok_status();
  }

  const bool wait = action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_WAIT;
  const uint16_t payload_index = wait ? 0 : 1;
  const loom_value_id_t payload = loom_op_results(action->op)[payload_index];
  const bool borrowed = loom_module_value_has_uses(rewriter->module, payload);
  const loom_type_t type = loom_module_value_type(rewriter->module, payload);
  uint32_t base = worker->window->base + channel->storage.offset;
  loom_value_id_t record;
  if (wait) {
    // The read handle already owns this record, even across a CFG edge.
    record = loom_channel_wait_read(action->op);
  } else if (stream) {
    IREE_RETURN_IF_ERROR(
        loom_aie4_credit(builder, endpoint->take, -1, location));
    record = bindings->origin;
    if (stream->capacity > 1) {
      loom_value_id_t* cursor = &state[endpoint->cursor];
      IREE_RETURN_IF_ERROR(loom_xdna_worker_cursor_advance(
          builder, stream->storage->stride, stream->capacity, bindings->origin,
          *cursor, location, &record, cursor));
    }
    results[0] = record;
  } else {
    const uint32_t slot = worker->slots ? worker->slots[site] : 0;
    const uint32_t offset = slot * channel->storage.stride;
    if (worker->reborrows &&
        action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE) {
      loom_op_t* constant;
      IREE_RETURN_IF_ERROR(loom_index_constant_build(
          builder, loom_attr_i64(offset),
          loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET), location, &constant));
      results[0] = loom_index_constant_result(constant);
    }
    base += offset;
    record = bindings->origin;
  }
  if (!borrowed) {
    return iree_ok_status();
  }
  loom_value_id_t buffer;
  if (endpoint) {
    buffer = endpoint->buffer;
  } else {
    loom_symbol_ref_t helper;
    IREE_RETURN_IF_ERROR(
        loom_aie4_address_helper(bindings, rewriter, base, location, &helper));
    IREE_RETURN_IF_ERROR(loom_xdna_worker_storage_base(builder, helper, base,
                                                       location, &buffer));
  }
  loom_op_t* view;
  IREE_RETURN_IF_ERROR(
      loom_buffer_view_build(builder, buffer, record, type, location, &view));
  results[payload_index] = loom_buffer_view_result(view);
  return iree_ok_status();
}

static iree_status_t loom_aie4_worker(
    void* user_data, loom_rewriter_t* rewriter,
    const loom_pipeline_realization_t* realization,
    iree_host_size_t worker_index) {
  loom_aie4_pipeline_t* pipeline = user_data;
  const loom_channel_materialization_instance_t* instance =
      &realization->instances[worker_index].channels;
  const loom_channel_plan_t* plan = &instance->plan;
  const loom_aie4_progress_t* worker = &pipeline->workers[worker_index];
  loom_aie4_endpoint_t endpoints[LOOM_AIE4_CORE_STREAM_LIMIT];
  loom_aie4_bindings_t bindings = {.pipeline = pipeline,
                                   .source = realization,
                                   .worker_index = worker_index,
                                   .endpoints = endpoints};
  const loom_xdna_worker_storage_t* captures = &worker->captures;
  loom_builder_set_before(
      &rewriter->builder,
      loom_region_entry_block(loom_func_like_body(instance->function))
          ->first_op);
  for (iree_host_size_t i = 0; i < captures->count;) {
    const loom_xdna_worker_capture_t* capture = &captures->accesses[i];
    loom_symbol_ref_t helper;
    IREE_RETURN_IF_ERROR(
        loom_aie4_address_helper(&bindings, rewriter, capture->address,
                                 instance->function.op->location, &helper));
    IREE_RETURN_IF_ERROR(loom_xdna_worker_bind_allocation(
        rewriter, &realization->instances[worker_index], captures, helper, &i));
  }
  if (!plan->action_count) {
    return iree_ok_status();
  }

  uint8_t* erased;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(pipeline->pass->arena, plan->value_count,
                                sizeof(*erased), (void**)&erased));
  loom_type_t* carriers = NULL;
  if (worker->reborrows) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(pipeline->pass->arena, plan->value_count,
                                  sizeof(*carriers), (void**)&carriers));
    memset(carriers, 0, plan->value_count * sizeof(*carriers));
  }
  for (loom_value_ordinal_t i = 0; i < plan->value_count; ++i) {
    if (plan->memberships[i] == LOOM_VALUE_ORDINAL_INVALID) {
      erased[i] = 0;
      continue;
    }
    const loom_type_t type = loom_module_value_type(
        rewriter->module, instance->value_domain.value_ids[i]);
    const bool read = loom_read_type_isa(type);
    if (read && carriers) {
      carriers[i] = loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET);
    }
    erased[i] = loom_write_type_isa(type) || (read && !carriers);
  }
  for (iree_host_size_t i = 0; i < plan->action_count; ++i) {
    const loom_channel_plan_action_t* action = &plan->actions[i];
    if (action->op->result_count) {
      const loom_value_id_t payload =
          loom_op_results(action->op)[action->op->result_count - 1];
      erased[loom_local_value_domain_ordinal(&instance->value_domain,
                                             payload)] =
          !loom_module_value_has_uses(rewriter->module, payload);
    }
  }
  loom_value_id_t initial_state[LOOM_AIE4_CORE_STREAM_LIMIT];
  iree_host_size_t state_count = 0;
  IREE_RETURN_IF_ERROR(loom_aie4_bind_streams(&bindings, rewriter, worker,
                                              initial_state, &state_count));
  const loom_channel_materialization_options_t options = {
      .erased_values = erased,
      .carrier_types = carriers,
      .initial_state = initial_state,
      .state_count = state_count,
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

// Ten common fields, the displacement and extent, the segment selectors
// and an optional pair of row dimensions.
enum { LOOM_AIE4_FIFO_FIELDS = 10 + 4 + 3 + 2 };

// Values follow the descriptor's declaration order. The Low builder owns
// canonical dictionary ordering for both generated and authored operations.
static iree_status_t loom_aie4_emit_instruction(
    loom_builder_t* builder, const loom_low_descriptor_set_t* set,
    uint16_t descriptor_index, loom_symbol_ref_t entry,
    iree_host_size_t value_count, const uint64_t* values,
    const loom_aie4_binding_pattern_t* pattern, loom_location_id_t location) {
  const loom_low_descriptor_t* descriptor = &set->descriptors[descriptor_index];
  const loom_low_descriptor_layout_t* fields =
      loom_low_descriptor_layout(set, descriptor);
  loom_named_attr_t
      attributes[LOOM_AIE4_FIFO_FIELDS + 2 * LOOM_AIE4_SHIM_OUTER_AXES];
  const iree_host_size_t count =
      value_count + (pattern ? pattern->field_count : 0);
  for (iree_host_size_t j = 0; j < count; ++j) {
    const iree_host_size_t index =
        j < value_count ? j
                        : fields->immediate_count -
                              2 * LOOM_AIE4_SHIM_OUTER_AXES + (j - value_count);
    const loom_low_immediate_t* field =
        &set->immediates[fields->immediate_start + index];
    IREE_RETURN_IF_ERROR(loom_module_intern_string(
        builder->module,
        loom_low_descriptor_set_string(set, field->field_name_string_ref),
        &attributes[j].name_id));
    if (j == 0 && loom_symbol_ref_is_valid(entry)) {
      attributes[j].value = loom_attr_symbol(entry);
    } else {
      attributes[j].value =
          loom_attr_i64(j < value_count ? (int64_t)values[j]
                                        : pattern->fields[j - value_count]);
    }
  }
  loom_op_t* op;
  return loom_low_build_resolved_descriptor_op(
      builder, set, descriptor, 0, NULL, 0,
      loom_make_named_attr_slice(attributes, count), NULL, 0, NULL, 0, location,
      &op);
}

static iree_status_t loom_aie4_emit_action(
    loom_builder_t* builder, const loom_low_descriptor_set_t* set,
    const loom_aie4_pipeline_t* pipeline,
    const loom_pipeline_realization_t* source,
    const loom_aie4_action_t* action) {
  const bool run =
      action->descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_RUN;
  loom_symbol_ref_t entry = loom_symbol_ref_null();
  if (run) {
    const iree_host_size_t program = pipeline->workers[action->ordinal].program;
    entry = loom_func_like_callee(source->instances[program].channels.function);
  }
  const uint64_t values[] = {action->ordinal,     action->binding_offset,
                             action->tile.column, action->tile.row,
                             action->tile_offset, action->length};
  // A run takes an entry symbol followed immediately by its coordinates.
  const iree_host_size_t count = run ? 4 : IREE_ARRAYSIZE(values);
  return loom_aie4_emit_instruction(builder, set, action->descriptor, entry,
                                    count, values + run, action->pattern,
                                    action->location);
}

static iree_status_t loom_aie4_emit_stream(loom_builder_t* builder,
                                           const loom_low_descriptor_set_t* set,
                                           const loom_aie4_stream_t* stream) {
  const loom_aie4_action_t* transfer = &stream->transfer;
  const bool ingress = loom_aie4_ingress(stream);
  if (stream->peer != UINT8_MAX) {
    const uint64_t values[] = {stream->peer, transfer->tile_offset,
                               stream->capacity, stream->storage->stride,
                               stream->free_lock};
    return loom_aie4_emit_instruction(
        builder, set,
        ingress ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_RECEIVE
                : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_SEND,
        loom_symbol_ref_null(), IREE_ARRAYSIZE(values), values, NULL,
        transfer->location);
  }
  const loom_pipeline_transport_phase_t* phase = stream->phase;
  const bool second =
      stream->partner &&
      stream->partner->transfer.binding_offset < transfer->binding_offset;
  uint64_t values[LOOM_AIE4_FIFO_FIELDS] = {
      transfer->ordinal,
      second ? stream->partner->transfer.binding_offset
             : transfer->binding_offset,
      transfer->tile_offset,
      transfer->length,
      phase->transfers,
      loom_aie4_stream_period(stream),
      (uint64_t)phase->byte_stride,
      stream->capacity,
      stream->storage->stride,
      stream->free_lock,
      stream->via_offset,
      second};
  const bool indirect = stream->via_offset != UINT32_MAX;
  iree_host_size_t count = 10 + indirect + !!stream->partner;
  uint16_t descriptor;
  if (stream->index) {
    const loom_pipeline_indexed_transport_t* traversal =
        stream->index->traversal;
    descriptor = ingress ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_INDEXED
                         : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_INDEXED;
    count = 10;
    values[count++] = stream->index->tile.column;
    values[count++] = stream->index->tile.row;
    values[count++] =
        stream->index->offset + (uint32_t)traversal->displacement.offset;
    if (indirect) {
      descriptor = ingress ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_REPLAY_INDEXED
                           : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_DRAIN_INDEXED;
      values[count++] = transfer->binding_span;
      values[count++] = stream->via_offset;
      if (traversal->limit.width) {
        values[count++] =
            stream->index->offset + (uint32_t)traversal->limit.offset;
      }
    } else if (traversal->segments > 1 || traversal->limit.width) {
      descriptor = ingress
                       ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_SEGMENTS
                       : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_SEGMENTS;
      values[count++] = transfer->binding_span;
      values[count++] = (uint32_t)traversal->displacement.stride;
      if (traversal->limit.width) {
        values[count++] =
            stream->index->offset + (uint32_t)traversal->limit.offset;
        values[count++] = (uint32_t)traversal->limit.stride;
      }
    } else {
      values[count++] = (uint32_t)traversal->maximum;
    }
  } else if (stream->partner) {
    descriptor = AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_INTERLEAVE;
  } else if (stream->binding_policy == LOOM_AIE4_STREAM_PRELOAD_INPUT) {
    descriptor = AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_PRELOAD;
  } else if (ingress) {
    descriptor = indirect ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_REPLAY
                          : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD;
  } else {
    descriptor = indirect ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_DRAIN
                          : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE;
  }
  if (phase->window) {
    values[count++] = phase->window->count;
    if (!stream->index || !stream->index->traversal->limit.width) {
      values[count++] = phase->window->periods;
    }
    values[count++] = (uint64_t)phase->window->byte_stride;
  }
  return loom_aie4_emit_instruction(builder, set, descriptor,
                                    loom_symbol_ref_null(), count, values,
                                    transfer->pattern, transfer->location);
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
  const loom_aie4_stream_t*
      links[LOOM_AIE4_CORE_LIMIT * LOOM_AIE4_CORE_SENDERS];
  iree_host_size_t link_count = 0;
  iree_host_size_t group = 0;
  const bool independent_columns = pipeline->schedule.independent_columns;
  loom_op_t* op;
  for (iree_host_size_t i = 0; i < pipeline->count; ++i) {
    const loom_aie4_action_t* action = &pipeline->actions[i];
    if (independent_columns && (!i || pipeline->actions[i - 1].join_columns)) {
      IREE_RETURN_IF_ERROR(loom_aie4_emit_instruction(
          &builder, set, AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_COLUMN_BEGIN,
          loom_symbol_ref_null(), 0, NULL, NULL, action->location));
    }
    if (action->group_size) {
      group = i;
    }
    if (action->group_size > 1) {
      const uint16_t descriptor =
          action->descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_RUN
              ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_GROUP
              : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_GROUP;
      const uint64_t count = action->group_size;
      IREE_RETURN_IF_ERROR(loom_aie4_emit_instruction(
          &builder, set, descriptor, loom_symbol_ref_null(), 1, &count, NULL,
          action->location));
    }
    IREE_RETURN_IF_ERROR(
        loom_aie4_emit_action(&builder, set, pipeline, source, action));
    if (action->descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_RUN) {
      for (const loom_aie4_stream_t* stream =
               pipeline->workers[action->ordinal].streams;
           stream; stream = stream->next) {
        if (!loom_aie4_core_link(stream)) {
          IREE_RETURN_IF_ERROR(loom_aie4_emit_stream(&builder, set, stream));
        } else if (!loom_aie4_ingress(stream)) {
          links[link_count++] = stream;
        }
      }
      if (link_count && i + 1 == group + pipeline->actions[group].group_size) {
        for (iree_host_size_t j = 0; j < link_count; ++j) {
          const loom_aie4_stream_t* sender = links[j];
          const loom_aie4_stream_t* sink = sender->partner;
          const uint64_t values[] = {sender->transfer.ordinal - group,
                                     sink->transfer.ordinal - group,
                                     sender->transfer.length,
                                     sender->link_records,
                                     sender->storage->offset,
                                     sender->capacity,
                                     sender->storage->stride,
                                     sender->free_lock,
                                     sink->storage->offset,
                                     sink->capacity,
                                     sink->storage->stride,
                                     sink->free_lock};
          IREE_RETURN_IF_ERROR(loom_aie4_emit_instruction(
              &builder, set, AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LINK,
              loom_symbol_ref_null(), IREE_ARRAYSIZE(values), values, NULL,
              sender->transfer.location));
        }
        link_count = 0;
      }
    }
    if (independent_columns && action->join_columns) {
      IREE_RETURN_IF_ERROR(loom_aie4_emit_instruction(
          &builder, set, AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_COLUMN_END,
          loom_symbol_ref_null(), 0, NULL, NULL, action->location));
    }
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
  loom_aie4_pipeline_t state = {
      .pass = pass,
      .family = target->deployment->partition,
      .column_programs = target->deployment->column_programs};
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
