// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/stream_group.h"

#include "loom/util/cfg_execution.h"

static uint32_t loom_aie4_ring_end(const loom_aie4_stream_t* stream) {
  return stream->storage->offset +
         (stream->capacity - 1) * stream->storage->stride +
         stream->storage->length;
}

// Every admission must have a corresponding DMA record and room to make
// progress even while the worker retains earlier records of this endpoint.
iree_string_view_t loom_aie4_attach_stream(loom_aie4_progress_t* cursor,
                                           const loom_pipeline_worker_t* worker,
                                           const loom_xdna_tile_facts_t* tile,
                                           loom_aie4_stream_t* stream,
                                           iree_host_size_t site) {
  const loom_channel_plan_action_t* action = &worker->channels.actions[site];
  const bool ingress = loom_aie4_ingress(stream);
  if ((action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE) != ingress ||
      (stream->owner && stream->owner != worker)) {
    return IREE_SV("one core endpoint opposite each AIE4 DMA stream");
  }
  const loom_channel_completion_action_t completion =
      worker->completion.actions[site];
  const uint64_t records = loom_aie4_core_link(stream)
                               ? stream->link_records
                               : stream->phase->transfers;
  const bool counted = stream->index && stream->index->traversal->limit.width;
  if (!counted &&
      (!loom_cfg_execution_count_is_exact(
           &worker->execution_counts, action->op->parent_block->region_index) ||
       completion.maximum_admissions != records)) {
    return IREE_SV("the same exact number of DMA records and core admissions");
  }
  // Runtime-sized segments keep their native FIFO credits. The core and
  // the transport must exchange matching records for the supplied lengths.
  // Alternative paths through the core can overestimate its admission bound.
  if (counted &&
      (completion.maximum_admissions == UINT32_MAX ||
       completion.maximum_admissions < stream->index->traversal->segments ||
       (worker->execution_counts.path == LOOM_CFG_EXECUTION_PATH_FIXED &&
        completion.maximum_admissions > records))) {
    return IREE_SV("bounded core admissions for the SRAM-sized segments");
  }
  if (completion.held_slots >= stream->capacity) {
    return IREE_SV("a free FIFO slot beyond the records held by this worker");
  }
  if (!stream->owner) {
    uint8_t engines = 1;
    for (const loom_aie4_stream_t* prior = cursor->streams; prior;
         prior = prior->next) {
      if (stream->storage->offset < loom_aie4_ring_end(prior) &&
          prior->storage->offset < loom_aie4_ring_end(stream)) {
        return IREE_SV("disjoint SRAM slots for simultaneous AIE4 streams");
      }
      // The channel plan visits entry actions in source order. Acquiring
      // the sole input record waits for every byte before this worker can
      // publish an output. Other workers still need disjoint bindings.
      if (prior->binding_policy != LOOM_AIE4_STREAM_ENTRY_INPUT &&
          !loom_aie4_streams_independent(stream, prior)) {
        return IREE_SV(
            "disjoint binding ranges or buffer.assume.noalias for "
            "concurrent AIE4 stream writes");
      }
      engines += ingress == loom_aie4_ingress(prior);
    }
    if (engines > tile->dma.channel_counts[ingress]) {
      return IREE_SV("one local DMA engine per concurrent AIE4 stream");
    }
    if (ingress && !loom_aie4_core_link(stream) && records == 1 &&
        action->op->parent_block->region_index == 0) {
      stream->binding_policy = LOOM_AIE4_STREAM_ENTRY_INPUT;
    }
    stream->owner = worker;
    stream->free_lock = cursor->streams ? cursor->streams->free_lock + 2 : 0;
    stream->next = cursor->streams;
    cursor->streams = stream;
    cursor->pending_indices += stream->index != NULL;
  }
  return iree_string_view_empty();
}

bool loom_aie4_bindings_independent(const loom_aie4_action_t* a,
                                    const loom_aie4_action_t* b,
                                    bool fixed_origins) {
  if (a->descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD &&
      b->descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD) {
    return true;
  }
  if (a->ordinal == b->ordinal) {
    if (a->binding_offset > b->binding_offset) {
      const loom_aie4_action_t* earlier = b;
      b = a;
      a = earlier;
    }
    const uint64_t distance = b->binding_offset - a->binding_offset;
    if (distance >= a->binding_span || !b->binding_span) {
      return true;
    }
    if (!fixed_origins || !a->pattern || !b->pattern) {
      return false;
    }
    // One side may move a whole row per record while the other streams
    // smaller records through a window with the same pitch. Either pair
    // of disjoint bands proves separation of the complete traversals.
    loom_storage_geometry_band_t band = a->pattern->band;
    loom_storage_geometry_band_t windows = a->pattern->windows;
    return loom_storage_geometry_band_append(&band, distance,
                                             b->pattern->band) ||
           loom_storage_geometry_band_append(&windows, distance,
                                             b->pattern->windows) ||
           loom_storage_geometry_band_append(&band, distance,
                                             b->pattern->windows) ||
           loom_storage_geometry_band_append(&windows, distance,
                                             b->pattern->band);
  }
  return a->binding_scope != LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE &&
         b->binding_scope != LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE &&
         a->binding_scope != b->binding_scope;
}

bool loom_aie4_streams_independent(const loom_aie4_stream_t* a,
                                   const loom_aie4_stream_t* b) {
  return loom_aie4_core_link(a) || loom_aie4_core_link(b) ||
         (a->binding_policy == LOOM_AIE4_STREAM_EXCLUSIVE_OUTPUT &&
          b->binding_policy == LOOM_AIE4_STREAM_EXCLUSIVE_OUTPUT) ||
         loom_aie4_bindings_independent(&a->transfer, &b->transfer,
                                        !a->index && !b->index);
}

// Reserve one packed period for each eligible input of the new worker.
// Direct inputs and advancing windows occupy live shim engines. A fixed
// preload finishes before any core runs and gives that engine back.
static uint32_t loom_aie4_place_inputs(loom_aie4_stream_t* streams,
                                       bool fresh_group, uint32_t capacity,
                                       uint32_t* used) {
  uint32_t direct = 0;
  for (loom_aie4_stream_t* stream = streams; stream; stream = stream->next) {
    if (fresh_group) {
      stream->peer = UINT8_MAX;
    }
    if (loom_aie4_core_link(stream) || stream->peer != UINT8_MAX ||
        !loom_aie4_ingress(stream)) {
      continue;
    }
    stream->via_offset = UINT32_MAX;
    if (stream->binding_policy == LOOM_AIE4_STREAM_RETAIN_INPUT) {
      const loom_pipeline_transport_phase_t* phase = stream->phase;
      const uint64_t period = phase->byte_stride ? phase->period : 1u;
      const uint64_t bytes = period * stream->transfer.length;
      const bool reused = phase->window ? phase->window->periods > 1
                                        : phase->transfers > period;
      if (reused && *used + bytes <= capacity) {
        stream->via_offset = *used;
        *used += (uint32_t)bytes;
      }
    }
    direct += stream->via_offset == UINT32_MAX || stream->phase->window;
  }
  return direct;
}

static_assert(LOOM_AIE4_FIFO_LIMIT <= 64, "FIFO ordinals must fit a link mask");

static bool loom_aie4_extend_multicast(const loom_xdna_array_family_t* family,
                                       loom_aie4_multicast_row_t* row,
                                       uint16_t sender, uint16_t receiver,
                                       uint8_t ordinal) {
  if (sender == receiver) {
    return true;
  }
  const bool east = sender < receiver;
  const uint16_t first = east ? sender : receiver;
  const uint16_t limit = east ? receiver : sender;
  const uint8_t lanes =
      loom_xdna_array_stream_port_range(
          family, LOOM_XDNA_TILE_KIND_COMPUTE,
          LOOM_XDNA_STREAM_DIRECTION_MASTER,
          east ? LOOM_XDNA_STREAM_PORT_EAST : LOOM_XDNA_STREAM_PORT_WEST)
          ->count;
  const uint64_t mask = UINT64_C(1) << ordinal;
  for (uint16_t i = first; i < limit; ++i) {
    if (iree_math_count_ones_u64(row->senders[east][i] | mask) > lanes) {
      return false;
    }
  }
  for (uint16_t i = first; i < limit; ++i) {
    row->senders[east][i] |= mask;
  }
  return true;
}

// Two independent writers can extend the same word walk, in either order,
// without adding a dimension for the producer. The next record still has
// to fit the shim after doubling the outer extent.
static bool loom_aie4_adjacent_outputs(const loom_xdna_dma_facts_t* shim,
                                       const loom_aie4_stream_t* a,
                                       const loom_aie4_stream_t* b) {
  if (a->index || b->index || a->transfer.ordinal != b->transfer.ordinal ||
      a->transfer.length != b->transfer.length ||
      a->phase->transfers != b->phase->transfers ||
      a->phase->period != b->phase->period ||
      a->phase->byte_stride != b->phase->byte_stride) {
    return false;
  }
  const loom_aie4_binding_pattern_t* p = a->transfer.pattern;
  const loom_aie4_binding_pattern_t* q = b->transfer.pattern;
  const uint32_t fields = p ? p->field_count : 0;
  if (fields != (q ? q->field_count : 0) ||
      (fields && memcmp(p->fields, q->fields, fields * sizeof(*p->fields)))) {
    return false;
  }
  const uint32_t extent = fields ? p->outer_extent : a->transfer.length / 4;
  const uint32_t step = fields ? p->fields[fields - 1] : 1;
  const uint64_t x = a->transfer.binding_offset;
  const uint64_t y = b->transfer.binding_offset;
  if ((x < y ? y - x : x - y) != (uint64_t)extent * step * 4) {
    return false;
  }
  const loom_pipeline_transport_window_t* w = a->phase->window;
  const loom_pipeline_transport_window_t* v = b->phase->window;
  if (!!w != !!v || (w && (w->count != v->count || w->periods != v->periods ||
                           w->byte_stride != v->byte_stride))) {
    return false;
  }
  const uint32_t stride = (uint32_t)a->phase->byte_stride;
  const uint32_t period = stride ? (uint32_t)a->phase->period : 1;
  loom_aie4_shim_task_t task;
  return loom_aie4_shim_traversal(
             shim, a->transfer.length / 2, fields / 2, 2 * extent, step, period,
             stride / 4, w ? w->periods : 1, w ? w->count : 1,
             w ? (uint64_t)w->byte_stride / 4 : 0, &task) &&
         a->phase->transfers / task.records_per_issue <=
             loom_xdna_dma_queued_repetitions(shim);
}

typedef struct loom_aie4_output_t {
  // Independently routable stream on this column.
  loom_aie4_stream_t* stream;
  // Identity of the closed worker program that orders its publications.
  iree_host_size_t program;
  // Index of the stream in the enclosing group.
  uint8_t ordinal;
} loom_aie4_output_t;

// A packed drain needs exclusive ownership until all workers finish. A
// live relay preserves every write in order, including repeated periods.
// Its two outputs have already passed the group's independence check.
static bool loom_aie4_pair_outputs(const loom_xdna_dma_facts_t* shim,
                                   const loom_aie4_output_t* outputs,
                                   uint32_t count, uint32_t capacity,
                                   uint32_t* used) {
  for (uint32_t i = 0; i < count; ++i) {
    loom_aie4_stream_t* first = outputs[i].stream;
    const uint32_t bytes = 4u * first->transfer.length;
    if (bytes > capacity - *used) {
      continue;
    }
    for (uint32_t j = i + 1; j < count; ++j) {
      loom_aie4_stream_t* second = outputs[j].stream;
      if (outputs[i].program == outputs[j].program &&
          loom_aie4_adjacent_outputs(shim, first, second)) {
        first->via_offset = *used;
        first->partner = second;
        second->peer = outputs[i].ordinal;
        *used += bytes;
        return true;
      }
    }
  }
  return false;
}

// Each core adds at most one writer. Under receiver pressure, a short
// exclusive output can drain without coupling workers' credit cycles.
// Otherwise share one live shim by pairing two of the current writers.
// A failed join closes the group. Only its admission state and the added
// worker's tentative inputs may change before all placements fit.
static bool loom_aie4_join_stream_group(const loom_xdna_array_family_t* family,
                                        loom_aie4_progress_t* workers,
                                        const loom_aie4_action_t* first,
                                        const loom_aie4_action_t* last,
                                        loom_aie4_progress_t* added,
                                        loom_aie4_multicast_row_t* row,
                                        uint32_t capacity, uint32_t* used) {
  const uint16_t column = added->streams->transfer.tile.column;
  const loom_xdna_dma_facts_t* shim =
      &loom_xdna_array_tile_facts(family,
                                  (loom_xdna_tile_coordinate_t){column, 0})
           ->dma;
  uint32_t inputs = 0;
  uint32_t outputs = 0;
  uint64_t drain_bytes = UINT64_MAX;
  loom_aie4_stream_t* drain = NULL;
  loom_aie4_output_t candidates[LOOM_AIE4_SHIM_RECEIVERS + 1];
  uint32_t candidate_count = 0;
  uint8_t binding_count = 0;
  for (const loom_aie4_action_t* run = first; run <= last; ++run) {
    loom_aie4_progress_t* worker = &workers[run->ordinal];
    for (loom_aie4_stream_t* stream = worker->streams; stream;
         stream = stream->next) {
      if (loom_aie4_core_link(stream)) {
        continue;
      }
      const uint8_t ordinal = binding_count++;
      const bool leader = stream->peer == UINT8_MAX;
      if (leader && run->tile.column == column) {
        if (loom_aie4_ingress(stream)) {
          inputs += worker != added &&
                    (stream->via_offset == UINT32_MAX || stream->phase->window);
        } else if (stream->partner) {
          ++outputs;
        } else if (stream->via_offset == UINT32_MAX) {
          ++outputs;
          // The same closed program publishes after the same input rounds.
          // With one input or paired inputs, a faster producer can only
          // wait for a round whose input credits it has already returned.
          if (worker->paired_inputs || stream->owner->binding_count <= 2) {
            candidates[candidate_count++] =
                (loom_aie4_output_t){.stream = stream,
                                     .program = worker->program,
                                     .ordinal = ordinal};
          }
          if (stream->binding_policy == LOOM_AIE4_STREAM_EXCLUSIVE_OUTPUT &&
              stream->phase->transfers <= UINT32_MAX) {
            const uint64_t bytes =
                stream->phase->transfers * stream->transfer.length;
            if (bytes <= drain_bytes) {
              drain = stream;
              drain_bytes = bytes;
            }
          }
        }
      }
      if (worker == added) {
        continue;
      }
      for (loom_aie4_stream_t* other = added->streams; other;
           other = other->next) {
        if (loom_aie4_core_link(other)) {
          continue;
        }
        if (!loom_aie4_streams_independent(stream, other)) {
          return false;
        }
        // Only explicit fanout shares a phase. A full ring can stall all
        // siblings. A worker that can run ahead on one input may share only
        // one sender. Paired workers cannot form a cycle: all have returned
        // the credits preceding the least advanced worker's next pair.
        if (leader && stream->phase == other->phase &&
            other->peer == UINT8_MAX && added->multicast_source == UINT8_MAX &&
            (worker->multicast_source == UINT8_MAX ||
             worker->multicast_source == ordinal) &&
            loom_aie4_extend_multicast(family, row, run->tile.column, column,
                                       ordinal)) {
          other->peer = ordinal;
          if (!worker->paired_inputs) {
            worker->multicast_source = ordinal;
          }
          if (!added->paired_inputs) {
            added->multicast_source = ordinal;
          }
        }
      }
    }
  }
  uint32_t next = *used;
  inputs += loom_aie4_place_inputs(added->streams, false, capacity, &next);
  if (inputs > shim->channel_counts[0]) {
    return false;
  }
  if (outputs > shim->channel_counts[1]) {
    if (drain && drain_bytes <= capacity - next) {
      drain->via_offset = next;
      next += (uint32_t)drain_bytes;
    } else if (!loom_aie4_pair_outputs(shim, candidates, candidate_count,
                                       capacity, &next)) {
      return false;
    }
  }
  *used = next;
  return true;
}

void loom_aie4_stream_group_append(loom_aie4_stream_group_t* group,
                                   const loom_xdna_array_family_t* family,
                                   loom_aie4_progress_t* workers,
                                   const uint32_t* column_bytes,
                                   uint32_t column_capacity,
                                   loom_aie4_action_t* run) {
  loom_aie4_progress_t* worker = &workers[run->ordinal];
  const uint64_t bit = loom_aie4_tile_bit(family, run->tile);
  uint32_t* column = &group->used[run->tile.column];
  const uint16_t row =
      run->tile.row - loom_xdna_array_tile_facts(family, run->tile)->first_row;
  if (!group->occupied || (group->occupied & bit) ||
      (worker->streams && !loom_aie4_join_stream_group(
                              family, workers, group->first, run, worker,
                              &group->rows[row], column_capacity, column))) {
    group->first = run;
    group->occupied = 0;
    memcpy(group->used, column_bytes, sizeof(group->used));
    memset(group->rows, 0, sizeof(group->rows));
    worker->multicast_source = UINT8_MAX;
    loom_aie4_place_inputs(worker->streams, true, column_capacity, column);
  }
  group->occupied |= bit;
  ++group->first->group_size;
}
