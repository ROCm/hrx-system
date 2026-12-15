// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/stream_group.h"

bool loom_aie4_bindings_independent(const loom_aie4_action_t* a,
                                    const loom_aie4_action_t* b) {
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
    if (!a->pattern || !b->pattern) {
      return false;
    }
    loom_storage_geometry_band_t band = a->pattern->band;
    return loom_storage_geometry_band_append(&band, distance, b->pattern->band);
  }
  return a->binding_scope != LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE &&
         b->binding_scope != LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE &&
         a->binding_scope != b->binding_scope;
}

bool loom_aie4_streams_independent(const loom_aie4_stream_t* a,
                                   const loom_aie4_stream_t* b) {
  return (a->binding_policy == LOOM_AIE4_STREAM_EXCLUSIVE_OUTPUT &&
          b->binding_policy == LOOM_AIE4_STREAM_EXCLUSIVE_OUTPUT) ||
         loom_aie4_bindings_independent(&a->transfer, &b->transfer);
}

// Reserve one packed period for each eligible input of the new worker.
// Preloads finish before any core runs. Only direct inputs occupy live shim
// engines. Recompute these offsets if the worker starts a new group.
static uint32_t loom_aie4_place_inputs(loom_aie4_stream_t* streams,
                                       bool fresh_group, uint32_t capacity,
                                       uint32_t* used) {
  uint32_t direct = 0;
  for (loom_aie4_stream_t* stream = streams; stream; stream = stream->next) {
    if (fresh_group) {
      stream->source = UINT8_MAX;
    }
    if (stream->source != UINT8_MAX || !loom_aie4_ingress(stream)) {
      continue;
    }
    stream->via_offset = UINT32_MAX;
    if (stream->binding_policy == LOOM_AIE4_STREAM_RETAIN_INPUT) {
      const loom_pipeline_transport_phase_t* phase = stream->phase;
      const uint64_t period = phase->byte_stride ? phase->period : 1u;
      const uint64_t bytes = period * stream->transfer.length;
      if (phase->transfers > period && *used + bytes <= capacity) {
        stream->via_offset = *used;
        *used += (uint32_t)bytes;
      }
    }
    direct += stream->via_offset == UINT32_MAX;
  }
  return direct;
}

// A core with only a run step has no static slot assignments. One distinct
// stream per formal rules out other captures and aliased channels. For the
// same function, first use then fixes which operand owns each pair of locks.
// Only the local rings and locks enter the body. Each tile keeps its DMA plan.
static bool loom_aie4_same_stream_program(const loom_aie4_progress_t* prior,
                                          const loom_aie4_progress_t* added) {
  const loom_aie4_stream_t* a = prior->streams;
  const loom_aie4_stream_t* b = added->streams;
  if (!a || a->owner->function.op != b->owner->function.op ||
      prior->window != added->window || prior->count != 1 ||
      added->count != 1) {
    return false;
  }
  uint16_t argument_count;
  loom_func_like_arg_ids(a->owner->function, &argument_count);
  if (a->owner->binding_count != argument_count) {
    return false;
  }
  uint32_t stream_count = 0;
  for (; a && b; a = a->next, b = b->next, ++stream_count) {
    if (a->capacity != b->capacity || a->free_lock != b->free_lock ||
        a->storage->offset != b->storage->offset ||
        a->storage->stride != b->storage->stride ||
        a->storage->length != b->storage->length ||
        loom_aie4_ingress(a) != loom_aie4_ingress(b)) {
      return false;
    }
  }
  return !a && !b && stream_count == argument_count;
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

// Each core adds at most one writer. When it would exhaust the live shim
// receivers, stage the smallest exclusive output until the group drains.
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
  uint8_t ordinal = 0;
  iree_host_size_t program = added->program;
  for (const loom_aie4_action_t* run = first; run <= last; ++run) {
    loom_aie4_progress_t* worker = &workers[run->ordinal];
    if (worker != added && program == added->program &&
        loom_aie4_same_stream_program(worker, added)) {
      program = worker->program;
    }
    for (loom_aie4_stream_t* stream = worker->streams; stream;
         stream = stream->next, ++ordinal) {
      const bool sender = stream->source == UINT8_MAX;
      if (sender && run->tile.column == column &&
          stream->via_offset == UINT32_MAX) {
        if (loom_aie4_ingress(stream)) {
          inputs += worker != added;
        } else {
          ++outputs;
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
        if (!loom_aie4_streams_independent(stream, other)) {
          return false;
        }
        // Only explicit fanout shares a phase. A full ring can stall all
        // siblings. A worker that can run ahead on one input may share only
        // one sender. Paired workers cannot form a cycle: all have returned
        // the credits preceding the least advanced worker's next pair.
        if (sender && stream->phase == other->phase &&
            other->source == UINT8_MAX &&
            added->multicast_source == UINT8_MAX &&
            (worker->multicast_source == UINT8_MAX ||
             worker->multicast_source == ordinal) &&
            loom_aie4_extend_multicast(family, row, run->tile.column, column,
                                       ordinal)) {
          other->source = ordinal;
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
    if (!drain || next + drain_bytes > capacity) {
      return false;
    }
    drain->via_offset = next;
    next += (uint32_t)drain_bytes;
  }
  *used = next;
  added->program = program;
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
