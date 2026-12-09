// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2p/pipeline/distribution.h"

#include "iree/base/internal/math.h"
#include "loom/analysis/storage_geometry.h"
#include "loom/ops/channel/ops.h"
#include "loom/target/arch/amd/xdna/aie2p/pipeline/channel_state.h"
#include "loom/target/arch/amd/xdna/aie2p/pipeline/input.h"
#include "loom/target/arch/amd/xdna/aie2p/pipeline/payload.h"
#include "loom/target/arch/amd/xdna/aie2p/pipeline/refill.h"
#include "loom/target/arch/amd/xdna/aie2p/pipeline/switch.h"
#include "loom/target/arch/amd/xdna/array/registers.h"

// A dense batch fits one length field. A strided record's logical payload and
// physical byte envelope differ. The ordinary binding DMA encoder owns its
// length, step, and wrap fields for the complete logical traversal.
static bool loom_aie2p_native_encode_channel_record(
    const loom_xdna_array_family_t* family,
    const loom_aie2p_native_channel_t* channel,
    const loom_xdna_tile_facts_t* tile, uint32_t record_count,
    uint32_t words[8], iree_string_view_t* out_reason) {
  if (channel->slots_may_alias) {
    *out_reason = IREE_SV("channel-copy slots with provably disjoint elements");
    return false;
  }
  const loom_xdna_dma_facts_t* dma = &tile->dma;
  if (!channel->record_dense) {
    const loom_pipeline_channel_geometry_t* geometry =
        channel->source->geometry;
    loom_storage_geometry_t record = {
        .layout_kind = LOOM_VALUE_FACT_ADDRESS_LAYOUT_STRIDED,
        .element_bit_count = geometry->element_bit_count,
        .rank = geometry->strided_record_rank};
    memcpy(record.axes, loom_pipeline_channel_strided_record_axes(geometry),
           record.rank * sizeof(record.axes[0]));
    return loom_aie2p_native_encode_descriptor(family, &record, dma,
                                               channel->record_byte_length, 1,
                                               tile->kind, words, out_reason);
  }
  const uint64_t transfer_bytes =
      (uint64_t)channel->record_byte_length * record_count;
  const uint64_t length_units =
      transfer_bytes / dma->transfer_length_granularity;
  if (transfer_bytes % dma->transfer_length_granularity ||
      length_units < iree_max(1u, dma->transfer_length_offset) ||
      length_units > (uint64_t)dma->maximum_encoded_transfer_length +
                         dma->transfer_length_offset) {
    *out_reason =
        IREE_SV("a channel record length representable by its memory DMA");
    return false;
  }
  words[0] = length_units - dma->transfer_length_offset;
  return true;
}

iree_status_t loom_aie2p_native_select_channel_endpoint(
    loom_aie2p_native_context_t* context,
    const loom_pipeline_invocations_t* invocations,
    const loom_pipeline_invocation_t* invocation,
    const loom_aie2p_native_channel_t* channel,
    loom_xdna_dma_direction_t direction, uint32_t repetitions,
    uint32_t credit_interval, uint32_t reserved_tasks, uint8_t engine,
    const loom_aie2p_native_channel_t* progress_channel,
    loom_aie2p_native_distribution_endpoint_t* out_endpoint,
    iree_string_view_t* out_reason, bool* out_valid) {
  *out_valid = false;
  loom_aie2p_native_tile_t* tile = context->pool_tiles[channel->pool_index];
  const loom_xdna_dma_facts_t* dma = &tile->facts->dma;
  const loom_aie2p_native_memory_layout_t* layout = tile->memory_layout;
  const bool sender = direction == LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM;
  const uint32_t batch_records = channel->replay.record_count;
  // Receiver lengths delimit their records independently of the sender's
  // packet boundary. A retained contiguous batch therefore needs one complete
  // transfer per replay. A single retained lifetime brackets the whole finite
  // sequence; autonomous repeated lifetimes use one credit per replay. A
  // retained input receiver publishes only after the complete batch arrives.
  uint32_t words[8] = {0};
  if (!loom_aie2p_native_encode_channel_record(
          context->family, channel, tile->facts,
          batch_records ? batch_records : 1, words, out_reason)) {
    return iree_ok_status();
  }
  // A retained batch is one contiguous transfer. Single-slot transfers also
  // return to the same address, regardless of the logical record stride.
  const uint32_t capacity = batch_records ? 1 : channel->source->capacity;
  const uint32_t byte_stride = capacity > 1 ? channel->byte_stride : 0;
  const uint64_t step_units = byte_stride / dma->transfer_length_granularity;
  if (channel->byte_offset % dma->address_alignment ||
      byte_stride % dma->transfer_length_granularity ||
      capacity > (UINT64_C(1) << dma->iteration_bits) ||
      step_units > (UINT64_C(1) << dma->step_size_bits)) {
    *out_reason = IREE_SV(
        "DMA-aligned channel storage with a representable "
        "rotating slot stride");
    return iree_ok_status();
  }
  // A retained receiver publishes the complete batch only after every record
  // arrives. Repeated admissions need one credit for each downstream replay;
  // acquiring that same quantum prevents replacement during a later replay.
  const uint32_t lock_credits =
      !sender && batch_records ? channel->replay.credits : 1;
  words[layout->lock_word] =
      loom_xdna_register_field_encode(
          layout->locks.acquire_id,
          layout->local_lock_base +
              (sender ? channel->ready_lock : channel->free_lock)) |
      loom_xdna_register_field_encode(layout->locks.acquire_value,
                                      -(int32_t)lock_credits) |
      loom_xdna_register_field_encode(layout->locks.acquire_enable, 1) |
      loom_xdna_register_field_encode(
          layout->locks.release_id,
          layout->local_lock_base +
              (sender ? channel->free_lock : channel->ready_lock)) |
      loom_xdna_register_field_encode(layout->locks.release_value,
                                      lock_credits) |
      loom_xdna_register_field_encode(layout->locks.valid, 1);
  *out_endpoint = (loom_aie2p_native_distribution_endpoint_t){
      .channel = channel, .tile = tile, .engine = engine};
  const loom_pipeline_invocation_t* owner =
      invocations->channels[channel - context->channels].invocation;
  const uint32_t controller =
      sender ? channel->cursor.writer.worker : channel->cursor.reader.worker;
  const iree_host_size_t controller_engine =
      controller == UINT32_MAX ? IREE_HOST_SIZE_MAX
                               : context->core_engines[controller];
  const bool private_geometry =
      invocations->lifetimes.has_serial && owner == invocation &&
      invocation != invocations->entries[0] &&
      controller_engine != IREE_HOST_SIZE_MAX &&
      invocations->workers[controller].invocation == invocation;
  uint16_t descriptor_base, descriptor_count;
  uint16_t* next_descriptor = loom_aie2p_native_descriptor_bank(
      tile, engine, &descriptor_base, &descriptor_count);
  loom_aie2p_native_endpoint_storage_t** ranges =
      &tile->descriptor_storage[next_descriptor - tile->descriptor_counts];
  if (private_geometry && reserved_tasks < dma->task_queue_depth) {
    loom_xdna_dma_facts_t available = *dma;
    available.task_queue_depth -= reserved_tasks;
    for (loom_aie2p_native_endpoint_storage_t* storage = *ranges; storage;
         storage = storage->next) {
      if (storage->last->ordinal >= invocation->ordinal ||
          storage->controller_engine != controller_engine) {
        continue;
      }
      const loom_aie2p_native_dma_sequence_t* first = &storage->first->sequence;
      IREE_RETURN_IF_ERROR(loom_aie2p_native_build_sequence(
          &available, layout, first->descriptor, storage->descriptor_count,
          direction, batch_records ? repetitions / batch_records : repetitions,
          capacity, channel->byte_offset, byte_stride, credit_interval, words,
          context->pass->arena, &out_endpoint->sequence, out_reason,
          out_valid));
      if (*out_valid) {
        out_endpoint->storage = storage;
        storage->last = invocation;
        out_endpoint->next_geometry = storage->geometries;
        storage->geometries = out_endpoint;
        break;
      }
    }
  }
  if (!out_endpoint->storage) {
    IREE_RETURN_IF_ERROR(loom_aie2p_native_select_sequence(
        context, tile, out_endpoint->engine, direction,
        batch_records ? NULL : progress_channel,
        batch_records ? repetitions / batch_records : repetitions, capacity,
        channel->byte_offset, byte_stride, credit_interval, reserved_tasks,
        words, &out_endpoint->sequence, out_reason, out_valid));
    if (!*out_valid) {
      return iree_ok_status();
    }
  }
  // A clipped prefix can end mid-rotation even when its upper bound ends at
  // slot zero. The channel owner restores the iterator on its next entry.
  if (channel->repeat && channel->repeat->multiple % capacity) {
    out_endpoint->sequence.rewind_iteration = true;
  }
  if (!out_endpoint->storage && private_geometry) {
    loom_aie2p_native_endpoint_storage_t* storage;
    IREE_RETURN_IF_ERROR(iree_arena_allocate(
        context->pass->arena, sizeof(*storage), (void**)&storage));
    loom_aie2p_native_endpoint_storage_t** position = ranges;
    while (*position && (*position)->descriptor_count <=
                            out_endpoint->sequence.descriptor_count) {
      position = &(*position)->next;
    }
    *storage = (loom_aie2p_native_endpoint_storage_t){
        .next = *position,
        .first = out_endpoint,
        .geometries = out_endpoint,
        .descriptor_count = out_endpoint->sequence.descriptor_count,
        .controller_engine = controller_engine,
        .last = invocation};
    *position = out_endpoint->storage = storage;
  }
  return iree_ok_status();
}

static bool loom_aie2p_native_distribution_destinations_equal(
    const loom_aie2p_native_distribution_packet_t* a,
    const loom_aie2p_native_distribution_packet_t* b) {
  if (a->destination_count != b->destination_count) {
    return false;
  }
  for (iree_host_size_t i = 0; i < a->destination_count; ++i) {
    bool found = false;
    for (iree_host_size_t j = 0; j < b->destination_count; ++j) {
      if (a->receivers[i] == b->receivers[j]) {
        found = true;
        break;
      }
    }
    if (!found) {
      return false;
    }
  }
  return true;
}

// Retains logical receiver correspondence before physical path selection.
// Existing phases keep their established order even when first use reverses.
static iree_status_t loom_aie2p_native_packet_receivers(
    loom_aie2p_native_context_t* context,
    const loom_pipeline_realization_t* realization,
    const loom_pipeline_transport_t* transport,
    const loom_pipeline_transport_batch_t* batch,
    const loom_aie2p_native_distribution_t* shared,
    loom_aie2p_native_distribution_t* distribution, uint32_t** out_totals,
    uint32_t** out_copy_receivers) {
  iree_arena_allocator_t* arena = context->pass->arena;
  const loom_pipeline_transport_copy_t* copies =
      transport->copy_stream ? transport->copy_stream->copies : batch->copies;
  const iree_host_size_t copy_count = transport->copy_stream
                                          ? transport->copy_stream->copy_count
                                          : batch->copy_count;
  const iree_host_size_t channel_count = realization->invocations.channel_count;
  uint32_t* totals;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, channel_count, sizeof(*totals), (void**)&totals));
  memset(totals, 0, channel_count * sizeof(*totals));
  if (shared) {
    distribution->receiver_ordinals = shared->receiver_ordinals;
  } else {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, channel_count, sizeof(*distribution->receiver_ordinals),
        (void**)&distribution->receiver_ordinals));
    memset(distribution->receiver_ordinals, UINT8_MAX,
           channel_count * sizeof(*distribution->receiver_ordinals));
  }
  uint32_t* ordinals = distribution->receiver_ordinals;
  uint32_t* copy_receivers;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, copy_count, sizeof(*copy_receivers), (void**)&copy_receivers));
  for (iree_host_size_t i = 0; i < copy_count; ++i) {
    const loom_pipeline_transport_copy_t* copy = &copies[i];
    const iree_host_size_t index = loom_pipeline_invocations_channel_index(
        &realization->invocations, copy->destination->channel);
    if (!totals[index]) {
      if (shared && shared->receiver_ordinals[index] == UINT32_MAX) {
        return loom_aie2p_native_reject(
            context, copy->destination->copy,
            IREE_SV("the same packet destinations in every shared multicast "
                    "phase"));
      }
      if (!shared) {
        ordinals[index] = (uint32_t)distribution->receiver_count;
      }
      ++distribution->receiver_count;
    }
    totals[index] += (uint32_t)copy->executions;
    copy_receivers[i] = ordinals[index];
  }
  if (shared && shared->receiver_count != distribution->receiver_count) {
    return loom_aie2p_native_reject(
        context, batch->records->admission->op,
        IREE_SV(
            "the same packet destinations in every shared multicast phase"));
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, distribution->receiver_count, sizeof(*distribution->receivers),
      (void**)&distribution->receivers));
  for (iree_host_size_t i = 0; i < channel_count; ++i) {
    if (totals[i]) {
      distribution->receivers[ordinals[i]] =
          (loom_aie2p_native_distribution_endpoint_t){
              .channel = &context->channels[i]};
    }
  }
  *out_totals = totals;
  *out_copy_receivers = copy_receivers;
  return iree_ok_status();
}

// A common admitted instruction engine proves complete child nonoverlap.
// Topology selects compatible wires; addresses never establish ordering.
static iree_host_size_t loom_aie2p_native_distribution_controller(
    const loom_aie2p_native_context_t* context,
    const loom_pipeline_invocations_t* invocations,
    const loom_aie2p_native_distribution_t* distribution,
    const loom_aie2p_native_channel_t* source) {
  const loom_pipeline_invocation_t* invocation = distribution->invocation;
  if (!invocations->lifetimes.has_serial ||
      invocation == invocations->entries[0]) {
    return IREE_HOST_SIZE_MAX;
  }
  const uint32_t controller = source->cursor.writer.worker;
  if (controller == UINT32_MAX ||
      invocations->workers[controller].invocation != invocation) {
    return IREE_HOST_SIZE_MAX;
  }
  for (iree_host_size_t i = 0; i <= distribution->receiver_count; ++i) {
    const loom_aie2p_native_channel_t* channel =
        i ? distribution->receivers[i - 1].channel : source;
    if (invocations->channels[channel - context->channels].invocation !=
        invocation) {
      return IREE_HOST_SIZE_MAX;
    }
  }
  return context->core_engines[controller];
}

static loom_aie2p_native_distribution_t*
loom_aie2p_native_reuse_distribution_path(
    const loom_aie2p_native_context_t* context,
    const loom_aie2p_native_tile_t* tile,
    const loom_aie2p_native_distribution_t* distribution,
    iree_host_size_t controller) {
  if (controller == IREE_HOST_SIZE_MAX) {
    return NULL;
  }
  for (loom_aie2p_native_distribution_path_t* path = tile->distribution_paths;
       path; path = path->next) {
    const loom_aie2p_native_distribution_t* first = path->first;
    if (path->controller_engine != controller ||
        path->last->ordinal >= distribution->invocation->ordinal ||
        (!first->repetitions) != (!distribution->repetitions) ||
        first->receiver_count != distribution->receiver_count ||
        first->sender.engine != distribution->sender.engine) {
      continue;
    }
    iree_host_size_t i = 0;
    while (
        i < distribution->receiver_count &&
        first->receivers[i].tile ==
            context
                ->pool_tiles[distribution->receivers[i].channel->pool_index] &&
        first->receivers[i].engine == distribution->receivers[i].engine) {
      ++i;
    }
    if (i == distribution->receiver_count) {
      return path->first;
    }
  }
  return NULL;
}

static bool loom_aie2p_native_distribution_program_equal(
    const loom_pipeline_transport_t* a_transport,
    const loom_pipeline_transport_batch_t* a,
    const loom_pipeline_transport_t* b_transport,
    const loom_pipeline_transport_batch_t* b) {
  const loom_pipeline_transport_copy_stream_t* a_stream =
      a_transport->copy_stream;
  const loom_pipeline_transport_copy_stream_t* b_stream =
      b_transport->copy_stream;
  if ((a_stream != NULL) != (b_stream != NULL) ||
      a->record_count != b->record_count || a->replays != b->replays ||
      (a_stream && (a_stream->records != b_stream->records ||
                    a_stream->repetitions != b_stream->repetitions))) {
    return false;
  }
  const loom_pipeline_transport_copy_t* a_copies =
      a_stream ? a_stream->copies : a->copies;
  const loom_pipeline_transport_copy_t* b_copies =
      b_stream ? b_stream->copies : b->copies;
  const iree_host_size_t count =
      a_stream ? a_stream->copy_count : a->copy_count;
  if (count != (b_stream ? b_stream->copy_count : b->copy_count)) {
    return false;
  }
  const uint16_t a_boundary =
      a_stream ? a_stream->scope : a->records->admission_scope;
  const uint16_t b_boundary =
      b_stream ? b_stream->scope : b->records->admission_scope;
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (a_copies[i].source - a->records != b_copies[i].source - b->records ||
        a_copies[i].destination->channel != b_copies[i].destination->channel ||
        a_copies[i].executions != b_copies[i].executions) {
      return false;
    }
    if (!a_stream && a->replays) {
      continue;
    }
    uint16_t a_scope = a_copies[i].scope;
    uint16_t b_scope = b_copies[i].scope;
    while (a_scope != a_boundary && b_scope != b_boundary) {
      const loom_pipeline_transport_loop_t* a_loop =
          &a_transport->copy_loops[a_scope];
      const loom_pipeline_transport_loop_t* b_loop =
          &b_transport->copy_loops[b_scope];
      if (a_loop->begin - a_copies != b_loop->begin - b_copies ||
          a_loop->end - a_copies != b_loop->end - b_copies ||
          a_loop->iterations != b_loop->iterations) {
        return false;
      }
      a_scope = a_loop->parent;
      b_scope = b_loop->parent;
    }
    if (a_scope != a_boundary || b_scope != b_boundary) {
      return false;
    }
  }
  return true;
}

// Uniform replay already has a compact order contract; only nonuniform copy
// programs need their retained loop interpreter. Both yield the same visits
// to packet selection without recovering or expanding source control flow.
static const loom_pipeline_transport_copy_t*
loom_aie2p_native_distribution_next_copy(
    const loom_pipeline_transport_batch_t* batch, bool streaming,
    loom_pipeline_transport_copy_cursor_t* cursor, uint64_t* remaining) {
  if (streaming || !batch->replays) {
    return loom_pipeline_transport_copy_cursor_next(cursor);
  }
  if (!*remaining) {
    return NULL;
  }
  const loom_pipeline_transport_copy_t* copy = cursor->next++;
  if (cursor->next == cursor->end) {
    --*remaining;
    cursor->next = batch->copies;
  }
  return copy;
}

// Forms the packet itinerary once from retained transport order. Physical
// selection consumes its classes and ranges without replaying the copy cursor.
static iree_status_t loom_aie2p_native_form_packet_program(
    loom_aie2p_native_context_t* context,
    const loom_pipeline_transport_t* transport,
    const loom_pipeline_transport_batch_t* batch,
    const loom_aie2p_native_channel_t* channel,
    loom_aie2p_native_distribution_t* distribution,
    const uint32_t* copy_receivers,
    loom_aie2p_native_packet_program_t* out_program, bool* out_valid) {
  *out_valid = false;
  const loom_pipeline_transport_cohort_t* first = batch->records;
  const loom_pipeline_transport_copy_stream_t* stream = transport->copy_stream;
  if (!stream && !first->release) {
    return loom_aie2p_native_reject(
        context, first->admission->op,
        IREE_SV("a complete retained source lifetime per packet program"));
  }
  const loom_aie2p_native_tile_t* tile =
      context->pool_tiles[channel->pool_index];
  const loom_xdna_dma_facts_t* dma = &tile->facts->dma;
  const uint64_t maximum_bytes =
      ((uint64_t)dma->maximum_encoded_transfer_length +
       dma->transfer_length_offset) *
      dma->transfer_length_granularity;
  uint32_t record_words[8] = {0};
  iree_string_view_t reason;
  if (!loom_aie2p_native_encode_channel_record(
          context->family, channel, tile->facts, 1, record_words, &reason)) {
    return loom_aie2p_native_reject(context, first->admission->op, reason);
  }
  if (channel->byte_offset % dma->address_alignment) {
    return loom_aie2p_native_reject(
        context, first->admission->op,
        IREE_SV("DMA-aligned source records for packet distribution"));
  }
  uint32_t* strided_record_words = NULL;
  if (!channel->record_dense) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate(context->pass->arena,
                                             sizeof(record_words),
                                             (void**)&strided_record_words));
    memcpy(strided_record_words, record_words, sizeof(record_words));
  }
  const uint32_t maximum_records =
      channel->record_dense &&
              channel->byte_stride == channel->record_byte_length
          ? maximum_bytes / channel->record_byte_length
          : 1;
  const uint32_t rotation =
      stream ? channel->source->capacity /
                   iree_math_gcd_u64(channel->source->capacity, stream->records)
             : 1;
  const uint64_t cycles = stream ? stream->repetitions : first->admissions;
  const uint64_t full_cycles = cycles / rotation;
  const uint32_t tail_cycles = cycles % rotation;
  const uint64_t task_count =
      iree_host_size_ceil_div(full_cycles, dma->maximum_task_repeat_count) +
      (tail_cycles != 0);
  if (task_count > dma->task_queue_depth) {
    return loom_aie2p_native_reject(
        context, first->admission->op,
        IREE_SV("all packet lifetimes within the finite DMA task queue"));
  }
  iree_arena_allocator_t* arena = context->pass->arena;
  loom_aie2p_native_distribution_path_t* packet_path = distribution->path;
  // Retain logical destination classes before queues are assigned. Physical
  // payload formation maps these to the selected sender's packet namespace.
  if (!packet_path->packets) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, 32, sizeof(*packet_path->packets),
                                  (void**)&packet_path->packets));
  }
  loom_aie2p_native_distribution_range_t* ranges;
  const uint16_t available =
      dma->buffer_descriptor_count /
      (tile->facts->kind == LOOM_XDNA_TILE_KIND_MEMORY ? 2 : 1);
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, available, sizeof(*ranges), (void**)&ranges));
  uint32_t* visit_receivers;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, distribution->receiver_count, sizeof(*visit_receivers),
      (void**)&visit_receivers));
  uint16_t range_count = 0;
  uint16_t period_range_count = 0;
  uint32_t source_record = 0;
  const uint32_t emitted_cycles = (full_cycles ? rotation : 0) + tail_cycles;
  uint32_t cycle = 0;
  const loom_pipeline_transport_copy_t* copies =
      stream ? stream->copies : batch->copies;
  loom_pipeline_transport_copy_cursor_t cursor = {
      .next = batch->copies, .end = batch->copies + batch->copy_count};
  uint64_t remaining = batch->replays;
  if (stream) {
    IREE_RETURN_IF_ERROR(loom_pipeline_transport_stream_cursor_initialize(
        transport, arena, &cursor));
  } else if (!batch->replays) {
    IREE_RETURN_IF_ERROR(loom_pipeline_transport_copy_cursor_initialize(
        transport, batch, arena, &cursor));
  }
  const loom_pipeline_transport_copy_t* copy =
      loom_aie2p_native_distribution_next_copy(batch, stream != NULL, &cursor,
                                               &remaining);
  while (copy) {
    loom_aie2p_native_distribution_packet_t visit = {
        .destinations = copy,
        .receivers = visit_receivers,
        .destination_count = 1};
    visit_receivers[0] = copy_receivers[copy - copies];
    const loom_pipeline_transport_copy_t* next =
        loom_aie2p_native_distribution_next_copy(batch, stream != NULL, &cursor,
                                                 &remaining);
    while (next && next == copy + visit.destination_count &&
           next->source == copy->source && next->scope == copy->scope) {
      bool repeated = false;
      const uint32_t receiver = copy_receivers[next - copies];
      for (iree_host_size_t k = 0; k < visit.destination_count; ++k) {
        repeated |= visit_receivers[k] == receiver;
      }
      if (repeated) {
        break;
      }
      visit_receivers[visit.destination_count++] = receiver;
      next = loom_aie2p_native_distribution_next_copy(batch, stream != NULL,
                                                      &cursor, &remaining);
    }
    uint8_t packet = 0;
    for (; packet < packet_path->packet_count; ++packet) {
      if (loom_aie2p_native_distribution_destinations_equal(
              &packet_path->packets[packet], &visit)) {
        break;
      }
    }
    if (packet == packet_path->packet_count) {
      if (packet == 32) {
        return loom_aie2p_native_reject(
            context, copy->destination->copy,
            IREE_SV("packet destination classes within the hardware ID range"));
      }
      uint32_t* receivers;
      IREE_RETURN_IF_ERROR(
          iree_arena_allocate_array(arena, visit.destination_count,
                                    sizeof(*receivers), (void**)&receivers));
      memcpy(receivers, visit_receivers,
             visit.destination_count * sizeof(*receivers));
      visit.receivers = receivers;
      packet_path->packets[packet_path->packet_count++] = visit;
    }
    const uint32_t record = stream ? source_record % channel->source->capacity
                                   : (uint32_t)(copy->source - batch->records);
    const bool acquire =
        stream && copy->destination == copy->source->destinations;
    const bool release =
        stream &&
        copy[visit.destination_count - 1].destination + 1 ==
            copy->source->destinations + copy->source->destination_count;
    if (!stream && range_count && ranges[range_count - 1].packet == packet &&
        ranges[range_count - 1].first + ranges[range_count - 1].count ==
            record &&
        ranges[range_count - 1].count < maximum_records) {
      ++ranges[range_count - 1].count;
    } else {
      if (range_count == available) {
        return loom_aie2p_native_reject(
            context, copy->destination->copy,
            IREE_SV("a complete ordered packet program within its DMA "
                    "descriptor bank"));
      }
      ranges[range_count++] =
          (loom_aie2p_native_distribution_range_t){.first = record,
                                                   .count = 1,
                                                   .packet = packet,
                                                   .acquire = acquire,
                                                   .release = release};
    }
    source_record += release;
    if (stream && !next) {
      ++cycle;
      if (full_cycles && cycle == rotation) {
        period_range_count = range_count;
      }
      if (cycle < emitted_cycles) {
        cursor.next = copies;
        next = loom_aie2p_native_distribution_next_copy(batch, true, &cursor,
                                                        &remaining);
      }
    }
    copy = next;
  }
  if (!stream) {
    period_range_count = range_count;
    ranges[0].acquire = true;
    ranges[range_count - 1].release = true;
  }
  *out_program = (loom_aie2p_native_packet_program_t){
      .ranges = ranges,
      .strided_record_words = strided_record_words,
      .range_count = range_count,
      .period_range_count = period_range_count,
      .period_repetitions = (uint32_t)full_cycles,
      .terminal_slot = stream ? source_record % channel->source->capacity : 0,
      .task_count = (uint8_t)task_count};
  *out_valid = true;
  return iree_ok_status();
}

// Selects physical endpoints and encodes the formed packet itinerary. Source
// credit boundaries and ring rotation are already fixed by program formation;
// receiver rings advance independently according to their delivery counts.
static iree_status_t loom_aie2p_native_select_packet_distribution(
    loom_aie2p_native_context_t* context,
    const loom_pipeline_realization_t* realization,
    const loom_pipeline_transport_t* transport,
    const loom_pipeline_transport_batch_t* batch,
    const loom_aie2p_native_channel_t* channel,
    loom_aie2p_native_distribution_t* path, uint32_t* next_source,
    loom_aie2p_native_distribution_t* distribution, const uint32_t* totals,
    const loom_aie2p_native_packet_program_t* program,
    loom_aie2p_native_payload_class_t* const* payloads, bool* out_valid) {
  *out_valid = false;
  const loom_pipeline_transport_cohort_t* first = batch->records;
  loom_aie2p_native_tile_t* tile = context->pool_tiles[channel->pool_index];
  const loom_xdna_dma_facts_t* dma = &tile->facts->dma;
  const loom_aie2p_native_memory_layout_t* layout = tile->memory_layout;
  const uint8_t engine = distribution->sender.engine;
  uint16_t descriptor_base, descriptor_capacity;
  uint16_t* used = loom_aie2p_native_descriptor_bank(
      tile, engine, &descriptor_base, &descriptor_capacity);
  if (*used == descriptor_capacity) {
    return loom_aie2p_native_reject(
        context, first->admission->op,
        IREE_SV("an available on-chip DMA engine and descriptor"));
  }
  iree_arena_allocator_t* arena = context->pass->arena;
  const iree_host_size_t channel_count = realization->invocations.channel_count;
  const uint32_t* ordinals = distribution->receiver_ordinals;
  distribution->sender =
      (loom_aie2p_native_distribution_endpoint_t){.channel = channel,
                                                  .tile = tile,
                                                  .engine = engine,
                                                  .wait_for_idle = true};
  for (iree_host_size_t i = 0; i < channel_count; ++i) {
    if (!totals[i]) {
      continue;
    }
    const uint32_t ordinal = ordinals[i];
    const loom_aie2p_native_channel_t* receiver_channel = &context->channels[i];
    iree_string_view_t reason;
    bool valid = false;
    loom_aie2p_native_distribution_endpoint_t* receiver =
        &distribution->receivers[ordinal];
    loom_aie2p_native_distribution_endpoint_t* previous =
        path ? &path->receivers[ordinal] : NULL;
    if (previous && previous->iterator_owner) {
      previous = previous->iterator_owner;
    }
    const uint32_t capacity = receiver_channel->source->capacity;
    const bool partial = totals[i] % capacity != 0;
    const bool continuing = previous && previous->channel == receiver_channel &&
                            previous->sequence.descriptor_count == 1 &&
                            (partial || previous->sequence.rewind_iteration);
    if (continuing) {
      // Task counts vary independently of the one physical slot iterator.
      // Reusing its descriptor preserves progress between retired batches.
      loom_aie2p_native_dma_sequence_t sequence;
      IREE_RETURN_IF_ERROR(loom_aie2p_native_build_sequence(
          &previous->tile->facts->dma, previous->tile->memory_layout,
          previous->sequence.descriptor, 1,
          LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY, totals[i], capacity,
          receiver_channel->byte_offset, receiver_channel->byte_stride, 1,
          previous->sequence.words[0], context->pass->arena, &sequence, &reason,
          &valid));
      if (valid) {
        sequence.words = previous->sequence.words;
        previous->sequence.rewind_iteration |= sequence.rewind_iteration;
        *receiver = (loom_aie2p_native_distribution_endpoint_t){
            .channel = receiver_channel,
            .tile = previous->tile,
            .engine = previous->engine,
            .sequence = sequence,
            .iterator_owner = previous};
      }
    }
    if (!valid && previous &&
        (partial || previous->sequence.rewind_iteration)) {
      return loom_aie2p_native_reject(
          context, first->admission->op,
          IREE_SV("a shared continuing receiver iterator within DMA task "
                  "queue capacity"));
    }
    if (!valid) {
      IREE_RETURN_IF_ERROR(loom_aie2p_native_select_channel_endpoint(
          context, &realization->invocations, distribution->invocation,
          receiver_channel, LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY, totals[i],
          1, 0, receiver->engine, path ? NULL : receiver_channel, receiver,
          &reason, &valid));
    }
    if (!valid) {
      return loom_aie2p_native_reject(context, first->admission->op, reason);
    }
    if (!path && partial &&
        (transport->copy_stream ? distribution->invocation->ordinal != 0
                                : transport->batch_count > 1) &&
        !receiver->sequence.rewind_iteration) {
      return loom_aie2p_native_reject(
          context, first->admission->op,
          IREE_SV("a continuing receiver iterator within DMA task queue "
                  "capacity"));
    }
    receiver->wait_for_idle = true;
    if (tile == receiver->tile && !(dma->channels[0][engine].loopbacks &
                                    (UINT32_C(1) << receiver->engine))) {
      return loom_aie2p_native_reject(
          context, first->admission->op,
          IREE_SV("a direct switch circuit between same-tile DMA channels"));
    }
  }
  const uint16_t range_count = program->range_count;
  const uint8_t task_count = program->task_count;
  const loom_aie2p_native_distribution_range_t* ranges = program->ranges;
  if (range_count > descriptor_capacity - *used) {
    return loom_aie2p_native_reject(context, first->admission->op,
                                    IREE_SV("a complete ordered packet program "
                                            "within its DMA descriptor bank"));
  }
  for (uint16_t i = 0; i < range_count; ++i) {
    bool valid;
    IREE_RETURN_IF_ERROR(loom_aie2p_native_route_payload(
        context, payloads[ranges[i].packet], first->admission->op, next_source,
        &valid));
    if (!valid) {
      return iree_ok_status();
    }
  }
  loom_aie2p_native_dma_sequence_t* sequence = &distribution->sender.sequence;
  *sequence = (loom_aie2p_native_dma_sequence_t){
      .descriptor = descriptor_base + *used,
      .descriptor_count = range_count,
      .terminal_slot = program->terminal_slot,
      .task_count = (uint8_t)task_count};
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena,
                          range_count * sizeof(*sequence->words) +
                              task_count * sizeof(*sequence->tasks),
                          (void**)&sequence->words));
  sequence->tasks = (uint32_t*)(sequence->words + range_count);
  uint32_t admissions = program->period_repetitions;
  for (uint32_t i = 0; i < task_count; ++i) {
    const bool tail = admissions == 0;
    const uint32_t count =
        tail ? 1 : iree_min(admissions, dma->maximum_task_repeat_count);
    sequence->tasks[i] =
        loom_xdna_register_field_encode(
            layout->directions[LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM - 1]
                .start,
            sequence->descriptor + (tail ? program->period_range_count : 0)) |
        loom_xdna_register_field_encode(
            layout->directions[LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM - 1]
                .repeat,
            count - 1);
    admissions -= tail ? 0 : count;
  }
  for (uint16_t i = 0; i < range_count; ++i) {
    uint32_t* words = sequence->words[i];
    const loom_aie2p_native_distribution_range_t* range = &ranges[i];
    if (program->strided_record_words) {
      memcpy(words, program->strided_record_words, sizeof(*sequence->words));
    } else {
      memset(words, 0, sizeof(*sequence->words));
      words[0] = range->count * channel->record_byte_length /
                     dma->transfer_length_granularity -
                 dma->transfer_length_offset;
    }
    words[layout->address_word] |= loom_xdna_register_field_encode(
        layout->address, (layout->local_address_base + channel->byte_offset +
                          range->first * channel->byte_stride) >>
                             dma->address_encoding_shift);
    loom_aie2p_native_frame_payload(payloads[range->packet], words);
    words[layout->lock_word] |=
        loom_xdna_register_field_encode(layout->locks.valid, 1);
    if (range->acquire) {
      words[layout->lock_word] |=
          loom_xdna_register_field_encode(
              layout->locks.acquire_id,
              layout->local_lock_base + channel->ready_lock) |
          loom_xdna_register_field_encode(layout->locks.acquire_value, -1) |
          loom_xdna_register_field_encode(layout->locks.acquire_enable, 1);
    }
    if (range->release) {
      words[layout->lock_word] |=
          loom_xdna_register_field_encode(
              layout->locks.release_id,
              layout->local_lock_base + channel->free_lock) |
          loom_xdna_register_field_encode(layout->locks.release_value, 1);
    }
    if (i + 1 != range_count && i + 1 != program->period_range_count) {
      words[layout->chain.word] |=
          loom_xdna_register_field_encode(layout->chain.next,
                                          sequence->descriptor + i + 1) |
          loom_xdna_register_field_encode(layout->chain.enable, 1);
    }
  }
  *used += range_count;
  *out_valid = true;
  return iree_ok_status();
}

// Circuit geometry owns the destination storage and semaphore identities as
// well as its transfer count. Ordered phases can share a wire without sharing
// those descriptors.
static bool loom_aie2p_native_distribution_geometry_equal(
    const loom_aie2p_native_distribution_t* distribution,
    const loom_pipeline_transport_cohort_t* cohort, uint32_t repetitions) {
  if (distribution->repetitions != repetitions ||
      distribution->receiver_count != cohort->destination_count) {
    return false;
  }
  for (iree_host_size_t i = 0; i < cohort->destination_count; ++i) {
    if (distribution->source->records->destinations[i].channel !=
        cohort->destinations[i].channel) {
      return false;
    }
  }
  return true;
}

loom_aie2p_native_distribution_t* loom_aie2p_native_reusable_distribution(
    const loom_aie2p_native_worker_t* owner,
    const loom_aie2p_native_channel_t* source,
    const loom_pipeline_transport_t* transport,
    const loom_pipeline_transport_batch_t* batch, uint32_t repetitions) {
  for (loom_aie2p_native_distribution_t* candidate = owner->distributions;
       candidate; candidate = candidate->next) {
    if (candidate->sender.channel == source &&
        (owner->distribution_packets
             ? loom_aie2p_native_distribution_program_equal(
                   candidate->transport, candidate->source, transport, batch)
             : loom_aie2p_native_distribution_geometry_equal(
                   candidate, batch->records, repetitions))) {
      return candidate;
    }
  }
  return NULL;
}

static bool loom_aie2p_native_distribution_queues_equal(
    const loom_aie2p_native_distribution_t* a,
    const loom_aie2p_native_distribution_t* b) {
  if (a->sender.engine != b->sender.engine ||
      a->receiver_count != b->receiver_count) {
    return false;
  }
  for (iree_host_size_t i = 0; i < a->receiver_count; ++i) {
    if (a->receivers[i].engine != b->receivers[i].engine) {
      return false;
    }
  }
  return true;
}

static const loom_aie2p_native_channel_t*
loom_aie2p_native_distribution_phase_channel(
    const loom_aie2p_native_context_t* context,
    const loom_pipeline_realization_t* realization,
    const loom_pipeline_transport_cohort_t* cohort, iree_host_size_t endpoint) {
  return loom_aie2p_native_channel(
      context, realization,
      endpoint ? cohort->destinations[endpoint - 1].channel
               : cohort->admission->channel);
}

static iree_status_t loom_aie2p_native_distribution_windows(
    loom_aie2p_native_context_t* context,
    const loom_pipeline_realization_t* realization,
    const loom_pipeline_transport_t* transport, uint32_t** out_windows) {
  *out_windows = NULL;
  if (!transport->prefix_cycles) {
    return iree_ok_status();
  }
  const iree_host_size_t tail = transport->batch_count - 1;
  const loom_pipeline_transport_cohort_t* bulk =
      transport->batches[tail].records;
  for (iree_host_size_t i = 0; i < tail; ++i) {
    if (transport->batches[i].records->destination_count !=
        bulk->destination_count) {
      return iree_ok_status();
    }
  }
  uint32_t* windows;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->pass->arena, bulk->destination_count + 1, sizeof(*windows),
      (void**)&windows));
  for (iree_host_size_t i = 0; i <= bulk->destination_count; ++i) {
    const loom_aie2p_native_channel_t* channel =
        loom_aie2p_native_distribution_phase_channel(context, realization, bulk,
                                                     i);
    windows[i] = loom_aie2p_native_phased_window(
        context, channel, tail, (uint32_t)transport->prefix_cycles,
        (uint32_t)(bulk->admissions / transport->prefix_cycles));
    if (!windows[i]) {
      return iree_ok_status();
    }
    for (iree_host_size_t j = 0; j < tail; ++j) {
      if (loom_aie2p_native_distribution_phase_channel(
              context, realization, transport->batches[j].records, i)
              ->pool_index != channel->pool_index) {
        return iree_ok_status();
      }
    }
  }
  *out_windows = windows;
  return iree_ok_status();
}

static iree_status_t loom_aie2p_native_distribution_refills(
    loom_aie2p_native_context_t* context,
    const loom_pipeline_transport_t* transport, const uint32_t* windows,
    const loom_aie2p_native_distribution_t* first,
    const loom_aie2p_native_distribution_t* bulk) {
  for (iree_host_size_t i = 0; i <= bulk->receiver_count; ++i) {
    if (bulk->repetitions <= windows[i]) {
      continue;
    }
    const loom_aie2p_native_distribution_endpoint_t* endpoint =
        i ? &bulk->receivers[i - 1] : &bulk->sender;
    loom_aie2p_native_refill_queue_t* queue;
    IREE_RETURN_IF_ERROR(loom_aie2p_native_add_refill(
        context, endpoint->tile, endpoint->engine,
        i ? LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY
          : LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM,
        endpoint->channel, bulk->repetitions, windows[i], &endpoint->sequence,
        &queue));
    if (transport->prefix_cycles == 1) {
      continue;
    }
    const iree_host_size_t count = transport->batch_count - 1;
    uint32_t* prefixes;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        context->pass->arena, count, sizeof(*prefixes), (void**)&prefixes));
    const loom_aie2p_native_distribution_t* phase = first;
    for (iree_host_size_t j = 0; j < count; ++j, phase = phase->next) {
      const loom_aie2p_native_distribution_endpoint_t* prefix =
          i ? &phase->receivers[i - 1] : &phase->sender;
      prefixes[j] = prefix->sequence.tasks[0];
    }
    queue->prefixes = prefixes;
    queue->prefix_count = (uint32_t)count;
    queue->cycle_windows =
        (uint32_t)(bulk->repetitions / transport->prefix_cycles) / windows[i];
  }
  return iree_ok_status();
}

iree_status_t loom_aie2p_native_form_worker_distributions(
    loom_aie2p_native_context_t* context,
    const loom_pipeline_realization_t* realization,
    iree_host_size_t worker_index, bool* out_valid) {
  *out_valid = false;
  const loom_pipeline_worker_t* source = &realization->workers[worker_index];
  loom_aie2p_native_worker_t* worker = &context->workers[worker_index];
  const loom_pipeline_invocation_t* invocation =
      realization->invocations.workers[worker_index].invocation;
  const bool child = invocation->ordinal != 0;
  loom_aie2p_native_worker_t* owner =
      &context
           ->workers[context->distribution_execution
                         .workers[context->distribution_engines[worker_index]]];
  const bool streaming = source->transport.copy_stream != NULL;
  const iree_host_size_t phase_count =
      streaming ? 1 : source->transport.batch_count;
  loom_aie2p_native_distribution_plan_t* plan;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      context->pass->arena,
      sizeof(*plan) + phase_count * sizeof(*plan->batches), (void**)&plan));
  *plan = (loom_aie2p_native_distribution_plan_t){
      .batches = (loom_aie2p_native_distribution_batch_t*)(plan + 1)};
  worker->distribution_plan = plan;
  loom_aie2p_native_distribution_t** tail = &plan->geometries;
  loom_aie2p_native_distribution_phase_t** phase_tail =
      &worker->distribution_phases;
  loom_aie2p_native_distribution_phase_t* previous_phase = NULL;
  // A cursor's retained total exceeds one batch's contribution precisely when
  // this worker uses that endpoint in more than one phase. Independent
  // distributions retain their autonomous paths.
  const bool packet_program = owner->distribution_packets;
  const loom_pipeline_channel_repeat_t* repeat = source->channel_repeat;
  if (repeat) {
    const loom_value_t* count =
        loom_module_value(context->code.module, repeat->count);
    // Queue commands execute at the projected child boundary. Each turn
    // forwards one whole record before admitting another, so every queue
    // uses the same scalar repeat and keeps its own per-record credits.
    if (!child || packet_program || streaming || phase_count != 1 ||
        source->transport.batches[0].record_count != 1 ||
        source->transport.batches[0].records->release ||
        !loom_value_is_block_arg(count) ||
        loom_value_def_block(count) !=
            loom_region_entry_block(
                loom_func_like_body(invocation->function))) {
      return loom_aie2p_native_reject(
          context, source->source->declaration,
          IREE_SV("one forwarding transfer per record, counted by a child "
                  "construction argument"));
    }
  }
  bool ordered = child || (!streaming && packet_program && phase_count > 1);
  for (iree_host_size_t i = 0; !streaming && i < phase_count; ++i) {
    const loom_pipeline_transport_batch_t* batch =
        &source->transport.batches[i];
    const loom_pipeline_transport_cohort_t* cohort = batch->records;
    const loom_aie2p_native_channel_t* source_channel =
        loom_aie2p_native_channel(context, realization,
                                  cohort->admission->channel);
    ordered |= source_channel->cursor.reader.maximum_admissions >
               cohort->admissions * batch->record_count;
    for (iree_host_size_t j = 0;
         !packet_program && j < cohort->destination_count; ++j) {
      const loom_aie2p_native_channel_t* destination =
          loom_aie2p_native_channel(context, realization,
                                    cohort->destinations[j].channel);
      ordered |= destination->cursor.writer.maximum_admissions >
                 cohort->transfers * batch->record_count;
    }
  }
  uint32_t* windows = NULL;
  if (!repeat && !packet_program && (!ordered || child)) {
    IREE_RETURN_IF_ERROR(loom_aie2p_native_distribution_windows(
        context, realization, &source->transport, &windows));
  }
  plan->windows = windows;
  if (ordered && !streaming && phase_count > 1 &&
      !source->transport.batches_in_order && !windows) {
    return loom_aie2p_native_reject(
        context, source->transport.batches[0].records->admission->op,
        IREE_SV("ordered cross-channel copies within a shared DMA queue; "
                "whole-batch repeats cannot replace interleaved loop visits"));
  }
  loom_aie2p_native_distribution_t* first_phase = NULL;
  for (iree_host_size_t i = 0; i < phase_count; ++i) {
    const loom_pipeline_transport_batch_t* batch =
        &source->transport.batches[i];
    const loom_pipeline_transport_cohort_t* cohort = batch->records;
    const loom_aie2p_native_channel_t* source_channel =
        loom_aie2p_native_channel(context, realization,
                                  cohort->admission->channel);
    const uint32_t repetitions =
        repeat ? (uint32_t)repeat->maximum
               : (uint32_t)(cohort->transfers * batch->record_count);
    if (repeat) {
      for (iree_host_size_t j = 0; j <= cohort->destination_count; ++j) {
        const loom_aie2p_native_channel_t* local =
            j ? loom_aie2p_native_channel(context, realization,
                                          cohort->destinations[j - 1].channel)
              : source_channel;
        if (!local->repeat || local->replay.record_count ||
            repeat->maximum > context->pool_tiles[local->pool_index]
                                  ->facts->dma.maximum_task_repeat_count) {
          return loom_aie2p_native_reject(
              context, cohort->admission->op,
              IREE_SV("matching captured producer and consumer counts within "
                      "one DMA task per FIFO endpoint"));
        }
      }
    }
    loom_aie2p_native_distribution_batch_t* selected = &plan->batches[i];
    *selected = (loom_aie2p_native_distribution_batch_t){0};
    loom_aie2p_native_distribution_t* path = ordered   ? plan->geometries
                                             : windows ? first_phase
                                                       : NULL;
    if (ordered) {
      const uint32_t producer = source_channel->cursor.writer.worker;
      if (producer == UINT32_MAX ||
          (!child &&
           (!cohort->release || cohort->admissions != 1 ||
            (path && producer != path->sender.channel->cursor.writer.worker) ||
            context->workers[producer].execution !=
                LOOM_AIE2P_NATIVE_EXECUTION_CONFIGURATION))) {
        return loom_aie2p_native_reject(
            context, cohort->admission->op,
            IREE_SV("successive retained batches with one controller-owned "
                    "publication per phase"));
      }
      const loom_pipeline_transport_cohort_t* first =
          source->transport.batches[0].records;
      if ((!packet_program &&
           (cohort->destination_count != first->destination_count ||
            (path && cohort->destination_count != path->receiver_count))) ||
          (path && context->pool_tiles[source_channel->pool_index] !=
                       path->sender.tile)) {
        return loom_aie2p_native_reject(
            context, cohort->admission->op,
            IREE_SV("one source memory tile and destination set for an "
                    "ordered multicast path"));
      }
    }
    // Geometry variants are bounded by the physical descriptor bank. A later
    // phase can reuse one only after its prior endpoints have retired.
    loom_aie2p_native_distribution_t* distribution = NULL;
    for (loom_aie2p_native_distribution_t* candidate =
             ordered ? plan->geometries : NULL;
         candidate; candidate = candidate->next_demand) {
      if (candidate->sender.channel == source_channel &&
          (packet_program ? loom_aie2p_native_distribution_program_equal(
                                candidate->transport, candidate->source,
                                &source->transport, batch)
                          : loom_aie2p_native_distribution_geometry_equal(
                                candidate, cohort, repetitions))) {
        distribution = candidate;
        break;
      }
    }
    if (!distribution) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate(
          context->pass->arena, sizeof(*distribution), (void**)&distribution));
      *distribution = (loom_aie2p_native_distribution_t){
          .invocation = invocation,
          .source = batch,
          .transport = &source->transport,
          .receiver_count = packet_program ? 0 : cohort->destination_count,
          .repetitions = packet_program ? 0 : repetitions,
          .ordered = ordered,
      };
      uint32_t* totals = NULL;
      uint32_t* copy_receivers = NULL;
      if (packet_program) {
        IREE_RETURN_IF_ERROR(loom_aie2p_native_packet_receivers(
            context, realization, &source->transport, batch, path, distribution,
            &totals, &copy_receivers));
      } else {
        IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
            context->pass->arena, cohort->destination_count,
            sizeof(*distribution->receivers),
            (void**)&distribution->receivers));
        for (iree_host_size_t j = 0; j < cohort->destination_count; ++j) {
          distribution->receivers[j] =
              (loom_aie2p_native_distribution_endpoint_t){
                  .channel = loom_aie2p_native_channel(
                      context, realization, cohort->destinations[j].channel)};
        }
      }
      distribution->sender.channel = source_channel;
      distribution->sender.tile =
          context->pool_tiles[source_channel->pool_index];
      for (iree_host_size_t j = 0; j < distribution->receiver_count; ++j) {
        distribution->receivers[j].tile =
            context->pool_tiles[distribution->receivers[j].channel->pool_index];
      }
      const iree_host_size_t controller =
          loom_aie2p_native_distribution_controller(
              context, &realization->invocations, distribution, source_channel);
      if (path) {
        distribution->path = path->path;
        if (distribution->path->controller_engine != controller) {
          distribution->path->controller_engine = IREE_HOST_SIZE_MAX;
        }
        if (distribution->path->last->ordinal < invocation->ordinal) {
          distribution->path->last = invocation;
        }
      } else {
        IREE_RETURN_IF_ERROR(iree_arena_allocate(context->pass->arena,
                                                 sizeof(*distribution->path),
                                                 (void**)&distribution->path));
        *distribution->path = (loom_aie2p_native_distribution_path_t){
            .first = distribution,
            .last = invocation,
            .controller_engine = controller};
        context->dma_queue_count += 1 + distribution->receiver_count;
      }
      selected->creates_geometry = true;
      selected->packet_totals = totals;
      if (packet_program) {
        bool valid;
        IREE_RETURN_IF_ERROR(loom_aie2p_native_form_packet_program(
            context, &source->transport, batch, source_channel, distribution,
            copy_receivers, &selected->packet_program, &valid));
        if (!valid) {
          return iree_ok_status();
        }
      }
      *tail = distribution;
      tail = &distribution->next_demand;
    }
    selected->distribution = distribution;
    if (windows && !first_phase) {
      first_phase = distribution;
    }
    if (ordered) {
      loom_aie2p_native_distribution_phase_t* phase;
      IREE_RETURN_IF_ERROR(iree_arena_allocate(context->pass->arena,
                                               sizeof(*phase), (void**)&phase));
      *phase = (loom_aie2p_native_distribution_phase_t){
          .previous = previous_phase,
          .source = batch,
          .distribution = distribution};
      *phase_tail = phase;
      phase_tail = &phase->next;
      previous_phase = phase;
    }
  }
  *out_valid = true;
  return iree_ok_status();
}

iree_status_t loom_aie2p_native_select_worker_distributions(
    loom_aie2p_native_context_t* context,
    const loom_pipeline_realization_t* realization,
    iree_host_size_t worker_index, uint32_t* next_source, bool* out_valid) {
  *out_valid = false;
  const loom_pipeline_worker_t* source = &realization->workers[worker_index];
  const loom_aie2p_native_distribution_plan_t* plan =
      context->workers[worker_index].distribution_plan;
  const loom_pipeline_invocation_t* invocation =
      realization->invocations.workers[worker_index].invocation;
  const bool child = invocation->ordinal != 0;
  loom_aie2p_native_worker_t* owner =
      &context
           ->workers[context->distribution_execution
                         .workers[context->distribution_engines[worker_index]]];
  const bool packet_program = owner->distribution_packets;
  loom_aie2p_native_distribution_t** geometry_tail = &owner->distributions;
  while (*geometry_tail) {
    geometry_tail = &(*geometry_tail)->next;
  }
  uint32_t* queued_tasks = NULL;
  if (child && !packet_program) {
    const iree_host_size_t endpoint_count =
        source->transport.batches[0].records->destination_count + 1;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        context->pass->arena, endpoint_count, sizeof(*queued_tasks),
        (void**)&queued_tasks));
    memset(queued_tasks, 0, endpoint_count * sizeof(*queued_tasks));
  }
  const iree_host_size_t phase_count =
      source->transport.copy_stream ? 1 : source->transport.batch_count;
  const uint32_t* windows = plan->windows;
  loom_aie2p_native_distribution_t* first_phase = NULL;
  for (iree_host_size_t i = 0; i < phase_count; ++i) {
    const loom_aie2p_native_distribution_batch_t* selected = &plan->batches[i];
    loom_aie2p_native_distribution_t* distribution = selected->distribution;
    loom_aie2p_native_payload_class_t* const* payloads =
        distribution->path->payloads;
    loom_aie2p_native_distribution_t* path = NULL;
    const loom_pipeline_transport_batch_t* batch =
        &source->transport.batches[i];
    const loom_pipeline_transport_cohort_t* cohort = batch->records;
    const loom_aie2p_native_channel_t* source_channel =
        distribution->sender.channel;
    const bool ordered = distribution->ordered;
    const uint32_t repetitions =
        source->channel_repeat
            ? (uint32_t)source->channel_repeat->maximum
            : (uint32_t)(cohort->transfers * batch->record_count);
    const uint32_t* totals = selected->packet_totals;
    if (selected->creates_geometry) {
      loom_aie2p_native_distribution_t* existing =
          ordered ? loom_aie2p_native_reusable_distribution(
                        owner, source_channel, &source->transport, batch,
                        repetitions)
                  : NULL;
      if (existing &&
          loom_aie2p_native_distribution_queues_equal(existing, distribution)) {
        distribution->path->selected = existing->path;
        distribution->selected = existing;
      } else {
        loom_aie2p_native_distribution_path_t* demand = distribution->path;
        if (!demand->selected) {
          // Ordered phases on one admitted distribution engine preserve their
          // channel cursors even when the channel outlives the child. Keep
          // their path identity independently of private-controller sharing.
          path = ordered ? owner->distributions : NULL;
          if (path && (path->sender.tile != distribution->sender.tile ||
                       !loom_aie2p_native_distribution_queues_equal(
                           path, distribution))) {
            path = NULL;
          }
          if (!path) {
            path = loom_aie2p_native_reuse_distribution_path(
                context, distribution->sender.tile, distribution,
                demand->controller_engine);
          }
          demand->selected = path ? path->path : demand;
          if (!path) {
            loom_aie2p_native_distribution_path_t** position =
                &distribution->sender.tile->distribution_paths;
            while (*position) {
              position = &(*position)->next;
            }
            *position = demand;
          }
        } else {
          path = demand->selected->first;
        }
        distribution->path = demand->selected;
        distribution->path->last = invocation;
        distribution->selected = distribution;
        *geometry_tail = distribution;
        geometry_tail = &distribution->next;
      }
    }
    const bool creates_geometry =
        selected->creates_geometry && distribution->selected == distribution;
    distribution = distribution->selected;
    if (creates_geometry) {
      loom_aie2p_native_payload_source_t* payload_source = payloads[0]->source;
      distribution->next_on_sender = payload_source->distributions;
      payload_source->distributions = distribution;
      if (packet_program) {
        bool valid = false;
        IREE_RETURN_IF_ERROR(loom_aie2p_native_select_packet_distribution(
            context, realization, &source->transport, batch, source_channel,
            path, next_source, distribution, totals, &selected->packet_program,
            payloads, &valid));
        if (!valid) {
          return iree_ok_status();
        }
      } else {
        iree_string_view_t reason;
        bool valid = false;
        const bool bulk = i + 1 == source->transport.batch_count;
        IREE_RETURN_IF_ERROR(loom_aie2p_native_select_channel_endpoint(
            context, &realization->invocations, invocation, source_channel,
            LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM,
            windows ? (bulk ? windows[0] : 1) : distribution->repetitions,
            (uint32_t)(cohort->admissions == 1 ? batch->replays : 1),
            child ? queued_tasks[0] + source->transport.batch_count - i - 1 : 0,
            distribution->sender.engine, path ? NULL : source_channel,
            &distribution->sender, &reason, &valid));
        if (!valid) {
          return loom_aie2p_native_reject(context, cohort->admission->op,
                                          reason);
        }
        for (uint16_t d = 0; d < distribution->sender.sequence.descriptor_count;
             ++d) {
          loom_aie2p_native_frame_payload(
              payloads[0], distribution->sender.sequence.words[d]);
        }
        for (iree_host_size_t j = 0; j < cohort->destination_count; ++j) {
          const loom_pipeline_transport_destination_t* destination =
              &cohort->destinations[j];
          const loom_aie2p_native_channel_t* destination_channel =
              loom_aie2p_native_channel(context, realization,
                                        destination->channel);
          if (path && context->pool_tiles[destination_channel->pool_index] !=
                          path->receivers[j].tile) {
            return loom_aie2p_native_reject(
                context, destination->copy,
                IREE_SV("the same ordered physical destinations in every "
                        "shared multicast phase"));
          }
          if (ordered && !source->channel_repeat &&
              repetitions % destination_channel->source->capacity) {
            return loom_aie2p_native_reject(
                context, destination->copy,
                IREE_SV("complete destination-ring turns at a shared multicast "
                        "phase boundary"));
          }
          IREE_RETURN_IF_ERROR(loom_aie2p_native_select_channel_endpoint(
              context, &realization->invocations, invocation,
              destination_channel, LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY,
              windows ? (bulk ? windows[j + 1] : 1) : distribution->repetitions,
              1,
              child
                  ? queued_tasks[j + 1] + source->transport.batch_count - i - 1
                  : 0,
              distribution->receivers[j].engine,
              path ? NULL : destination_channel, &distribution->receivers[j],
              &reason, &valid));
          if (!valid) {
            return loom_aie2p_native_reject(context, destination->copy, reason);
          }
          const loom_aie2p_native_distribution_endpoint_t* sender =
              &distribution->sender;
          loom_aie2p_native_distribution_endpoint_t* receiver =
              &distribution->receivers[j];
          receiver->wait_for_idle =
              ordered || windows ||
              !loom_aie2p_native_cursor_has_read_completion(
                  context, &destination_channel->cursor.reader,
                  distribution->repetitions);
          distribution->sender.wait_for_idle |= receiver->wait_for_idle;
          if (sender->tile == receiver->tile &&
              !(sender->tile->facts->dma.channels[0][sender->engine].loopbacks &
                (UINT32_C(1) << receiver->engine))) {
            return loom_aie2p_native_reject(
                context, destination->copy,
                IREE_SV(
                    "a direct switch circuit between same-tile DMA channels"));
          }
        }
        IREE_RETURN_IF_ERROR(loom_aie2p_native_route_payload(
            context, payloads[0], cohort->admission->op, next_source, &valid));
        if (!valid) {
          return iree_ok_status();
        }
      }
    }
    if (queued_tasks) {
      for (iree_host_size_t j = 0; j <= distribution->receiver_count; ++j) {
        const loom_aie2p_native_distribution_endpoint_t* endpoint =
            j ? &distribution->receivers[j - 1] : &distribution->sender;
        queued_tasks[j] += endpoint->sequence.task_count;
        // Reused geometry may have been selected for a less occupied queue.
        if (queued_tasks[j] > endpoint->tile->facts->dma.task_queue_depth) {
          return loom_aie2p_native_reject(
              context, cohort->admission->op,
              IREE_SV("complete child phase tasks within DMA queue capacity"));
        }
      }
    }
    if (windows) {
      if (!first_phase) {
        first_phase = distribution;
      }
      if (i + 1 == source->transport.batch_count) {
        IREE_RETURN_IF_ERROR(loom_aie2p_native_distribution_refills(
            context, &source->transport, windows, first_phase, distribution));
      }
    }
  }
  for (loom_aie2p_native_distribution_phase_t* phase =
           context->workers[worker_index].distribution_phases;
       phase; phase = phase->next) {
    phase->distribution = phase->distribution->selected;
  }
  *out_valid = true;
  return iree_ok_status();
}

// The controller and distributor retain the same ordered packet batches.
// Bind those existing ownership events once; emission uses the selected
// phase directly and never searches source code or infers cross-worker order.
iree_status_t loom_aie2p_native_bind_distribution_phases(
    loom_aie2p_native_context_t* context,
    const loom_pipeline_realization_t* realization, bool* out_valid) {
  *out_valid = false;
  const iree_host_size_t count = realization->invocations.worker_count;
  const iree_host_size_t controller_count = realization->invocations.count;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(context->pass->arena, controller_count,
                                sizeof(*context->distribution_controllers),
                                (void**)&context->distribution_controllers));
  for (iree_host_size_t i = 0; i < controller_count; ++i) {
    context->distribution_controllers[i] = NULL;
  }
  const loom_aie2p_native_distribution_phase_t** next;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(context->pass->arena, count,
                                                 sizeof(*next), (void**)&next));
  loom_aie2p_native_distribution_command_t*** command_tails;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(context->pass->arena, count,
                                                 sizeof(*command_tails),
                                                 (void**)&command_tails));
  for (iree_host_size_t i = 0; i < count; ++i) {
    command_tails[i] = &context->workers[i].distribution_commands;
  }
  // Preserve the existing reverse-declaration order of independent programs,
  // while appending each program's phases in their required FIFO order.
  for (iree_host_size_t remaining_workers = count; remaining_workers;
       --remaining_workers) {
    const iree_host_size_t i = remaining_workers - 1;
    next[i] = context->workers[i].distribution_phases;
    const loom_pipeline_invocation_t* invocation =
        realization->invocations.workers[i].invocation;
    if (!invocation->ordinal || !next[i]) {
      continue;
    }
    const loom_aie2p_native_distribution_t* first = next[i]->distribution;
    for (const loom_aie2p_native_distribution_phase_t* phase = next[i]; phase;
         phase = phase->next) {
      loom_aie2p_native_distribution_t* distribution = phase->distribution;
      // Preserve phase order in every shared queue while publishing receiver
      // tasks before the corresponding sender, as for a single child phase.
      for (iree_host_size_t remaining = distribution->receiver_count + 1;
           remaining; --remaining) {
        const iree_host_size_t j = remaining - 1;
        const bool sender = j == 0;
        loom_aie2p_native_distribution_endpoint_t* endpoint =
            sender ? &distribution->sender : &distribution->receivers[j - 1];
        // One issuer owns each physical queue across all ordered geometries.
        // Their logical producers/readers may differ, but letting those cores
        // enqueue independently loses the shared path's descriptor order.
        const loom_aie2p_native_distribution_endpoint_t* owner =
            sender ? &first->sender : &first->receivers[j - 1];
        uint32_t cursor = sender ? owner->channel->cursor.writer.worker
                                 : owner->channel->cursor.reader.worker;
        if (cursor != UINT32_MAX && context->workers[cursor].input) {
          cursor = context->workers[cursor].input->controller;
        }
        iree_host_size_t engine = cursor == UINT32_MAX
                                      ? IREE_HOST_SIZE_MAX
                                      : context->core_engines[cursor];
        // Autonomous endpoints have no instruction cursor owner. Compute
        // memory uses its local core; SRAM uses the distributor's placement.
        // Both still require a participating core in this complete phase.
        if (engine == IREE_HOST_SIZE_MAX) {
          const loom_aie2p_native_tile_t* controller_tile =
              endpoint->tile->facts->kind == LOOM_XDNA_TILE_KIND_COMPUTE
                  ? endpoint->tile
                  : context->workers[i].tile;
          engine = (iree_host_size_t)(controller_tile - context->tiles);
        }
        iree_host_size_t controller = loom_pipeline_participants_worker(
            context->execution.invocations[invocation->ordinal], engine);
        if (controller == IREE_HOST_SIZE_MAX && invocation->schedule) {
          controller = loom_pipeline_participants_worker(
              context->execution.invocations[invocation->parent->ordinal],
              engine);
          if (controller != IREE_HOST_SIZE_MAX &&
              realization->invocations.workers[controller].invocation !=
                  invocation->parent) {
            controller = IREE_HOST_SIZE_MAX;
          }
        }
        // Nested phase controllers also execute the child's outer boundary.
        if (controller == IREE_HOST_SIZE_MAX) {
          return loom_aie2p_native_reject(
              context, phase->source->records->admission->op,
              IREE_SV("a producer and each receiver controlled by the complete "
                      "child or its concurrent parent invocation"));
        }
        endpoint->controller_engine = engine;
        IREE_RETURN_IF_ERROR(loom_pipeline_participants_insert(
            context->pass->arena,
            (loom_pipeline_participant_t){engine, controller},
            &context->distribution_controllers[invocation->ordinal]));
        loom_aie2p_native_distribution_command_t* command;
        IREE_RETURN_IF_ERROR(iree_arena_allocate(
            context->pass->arena, sizeof(*command), (void**)&command));
        *command = (loom_aie2p_native_distribution_command_t){
            .invocation = invocation,
            .endpoint = endpoint,
            .direction = sender ? LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM
                                : LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY,
            .retire = phase->next == NULL};
        *command_tails[controller] = command;
        command_tails[controller] = &command->next;
      }
    }
    next[i] = NULL;
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_aie2p_native_worker_t* worker = &context->workers[i];
    if (worker->execution != LOOM_AIE2P_NATIVE_EXECUTION_CONFIGURATION) {
      continue;
    }
    const loom_pipeline_worker_t* source = &realization->workers[i];
    for (iree_host_size_t j = 0; j < source->transport.count; ++j) {
      const loom_pipeline_transport_step_t* step = &source->transport.steps[j];
      if (step->kind != LOOM_PIPELINE_TRANSPORT_STEP_CHANNEL ||
          step->source.channel->kind != LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH) {
        continue;
      }
      loom_aie2p_native_configuration_action_t* action =
          &worker->configuration_actions[step->source.channel -
                                         source->channels.actions];
      const uint32_t reader = action->channel->cursor.reader.worker;
      if (action->value < 0 || reader == UINT32_MAX ||
          !context->workers[reader].distribution_phases) {
        continue;
      }
      const loom_aie2p_native_distribution_phase_t* phase = next[reader];
      if (!phase || phase->distribution->sender.channel != action->channel) {
        return loom_aie2p_native_reject(
            context, step->op,
            IREE_SV("controller publications in the shared multicast phase "
                    "order"));
      }
      action->distribution_phase = phase;
      next[reader] = phase->next;
    }
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (next[i]) {
      return loom_aie2p_native_reject(
          context, next[i]->source->records->admission->op,
          IREE_SV(
              "a complete controller publication for each multicast phase"));
    }
  }
  *out_valid = true;
  return iree_ok_status();
}
