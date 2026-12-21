// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/stream_group.h"

#include "loom/target/arch/amd/xdna/aie4/task_list.h"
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
                                           iree_host_size_t site,
                                           uint32_t retired_inputs) {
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
  const loom_pipeline_indexed_transport_t* indexed =
      stream->index ? stream->index->traversal : NULL;
  const bool counted = indexed && !indexed->within_record &&
                       (indexed->limit.width || indexed->count.width);
  // Each admission still waits for a live FIFO credit. Match the stream
  // length against the sum of all sites on a completed core invocation.
  // Work between records can vary without changing that sum.
  if (!counted && (loom_cfg_execution_count_on_return(
                       &worker->execution_counts,
                       action->op->parent_block->region_index) == UINT64_MAX ||
                   completion.maximum_admissions != records)) {
    return IREE_SV("the same exact number of DMA records and core admissions");
  }
  // Runtime-sized segments keep their native FIFO credits. The core and
  // the transport must exchange matching records for the supplied lengths.
  // Alternative paths through the core can overestimate its admission bound.
  if (counted &&
      (completion.maximum_admissions == UINT64_MAX ||
       (!indexed->count.width && !indexed->limit_may_be_empty &&
        completion.maximum_admissions < indexed->segments) ||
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
      // An outgoing task waits for publication. An incoming task can
      // overwrite SRAM before the worker reaches its acquisition.
      const bool reuse =
          !ingress && (retired_inputs & (1u << prior->free_lock));
      if (!reuse && stream->storage->offset < loom_aie4_ring_end(prior) &&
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
  if (loom_aie4_core_link(a) || loom_aie4_core_link(b) ||
      (loom_aie4_ingress(a) && loom_aie4_ingress(b)) ||
      (a->binding_policy == LOOM_AIE4_STREAM_EXCLUSIVE_OUTPUT &&
       b->binding_policy == LOOM_AIE4_STREAM_EXCLUSIVE_OUTPUT)) {
    return true;
  }
  for (uint32_t i = 0; i < a->phase->piece_count; ++i) {
    for (uint32_t j = 0; j < b->phase->piece_count; ++j) {
      if (!loom_aie4_bindings_independent(loom_aie4_stream_piece(a, i),
                                          loom_aie4_stream_piece(b, j))) {
        return false;
      }
    }
  }
  return true;
}

static void loom_aie4_reserve_scratch(loom_aie4_column_scratch_t* scratch,
                                      loom_aie4_stream_t* stream,
                                      uint32_t bytes) {
  scratch->owners[scratch->count++] = stream;
  stream->via_offset = scratch->used;
  scratch->used += bytes;
}

// Only the shared sender needs a list. Recompute its reservation before
// trying payload preloads, whose growth can move other payloads.
static bool loom_aie4_place_lists(loom_aie4_stream_t* streams, bool fresh_group,
                                  loom_aie4_column_scratch_t* scratch) {
  for (loom_aie4_stream_t* stream = streams; stream; stream = stream->next) {
    if (!loom_aie4_uses_task_writer(stream) ||
        loom_aie4_uses_record_limit(stream) ||
        (!fresh_group && stream->peer != UINT8_MAX)) {
      continue;
    }
    const loom_pipeline_indexed_transport_t* traversal =
        stream->index->traversal;
    uint64_t bytes = loom_aie4_task_list_bytes((uint32_t)traversal->segments,
                                               stream->index->mode);
    if (traversal->within_record) {
      bytes +=
          traversal->segments * stream->transfer.length * stream->index->period;
    }
    if (bytes > scratch->limit - scratch->used) {
      return false;
    }
    scratch->limit -= (uint32_t)bytes;
    stream->task_offset = scratch->limit;
  }
  return true;
}

// Reserve one packed period for each eligible input of the new worker.
// Direct inputs and advancing windows occupy live shim engines. A fixed
// preload finishes before any core runs and gives that engine back.
static uint32_t loom_aie4_place_inputs(loom_aie4_stream_t* streams,
                                       bool fresh_group, uint32_t capacity,
                                       loom_aie4_column_scratch_t* scratch) {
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
      const loom_pipeline_transport_window_t* window =
          loom_aie4_column_window(stream);
      const uint64_t period = loom_aie4_stream_period(stream);
      const uint64_t bytes = period * stream->transfer.length;
      const bool reused =
          window ? window->periods > 1 : stream->phase->transfers > period;
      if (reused && bytes <= capacity - scratch->used) {
        loom_aie4_reserve_scratch(scratch, stream, (uint32_t)bytes);
      }
    }
    if (stream->via_offset == UINT32_MAX &&
        (stream->binding_policy == LOOM_AIE4_STREAM_RETAIN_INPUT ||
         stream->binding_policy == LOOM_AIE4_STREAM_STABLE_INPUT)) {
      scratch->owners[scratch->count++] = stream;
    }
    direct +=
        stream->via_offset == UINT32_MAX || loom_aie4_column_window(stream);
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

// A full receiver stalls its entire multicast. Paired workers return both
// credits each round. Replicas of a fixed program can instead consume inputs
// at different rates: every replica has returned the credits preceding the
// least advanced core's next acquire. This requires corresponding inputs
// (the same local lock) across every shared edge. Binding both endpoints
// keeps a different program or a swapped input out of the connected group.
static void loom_aie4_share_input(const loom_xdna_array_family_t* family,
                                  loom_aie4_multicast_row_t* row,
                                  loom_aie4_progress_t* leader,
                                  const loom_aie4_stream_t* source,
                                  uint8_t ordinal, loom_aie4_progress_t* worker,
                                  loom_aie4_stream_t* input) {
  uint8_t sharing = ordinal;
  if (leader->input_order == LOOM_AIE4_INPUT_ORDER_FIXED &&
      worker->input_order == LOOM_AIE4_INPUT_ORDER_FIXED &&
      leader->program == worker->program &&
      source->free_lock == input->free_lock &&
      leader->multicast_source >= LOOM_AIE4_FIFO_LIMIT &&
      worker->multicast_source >= LOOM_AIE4_FIFO_LIMIT) {
    sharing = LOOM_AIE4_MULTICAST_REPLICAS;
  } else if (worker->multicast_source != LOOM_AIE4_MULTICAST_ANY ||
             (leader->multicast_source != LOOM_AIE4_MULTICAST_ANY &&
              leader->multicast_source != ordinal)) {
    return;
  }
  if (!loom_aie4_extend_multicast(family, row, source->transfer.tile.column,
                                  input->transfer.tile.column, ordinal)) {
    return;
  }
  input->peer = ordinal;
  // A private second input cannot couple two senders. Keep the shared
  // port open to a third reader even if the first two are replicas.
  if (leader->multicast_inputs > 1 &&
      leader->input_order != LOOM_AIE4_INPUT_ORDER_PAIRED) {
    leader->multicast_source = sharing;
  }
  if (worker->multicast_inputs > 1 &&
      worker->input_order != LOOM_AIE4_INPUT_ORDER_PAIRED) {
    worker->multicast_source = sharing;
  }
}

// A common output engine can advance two producers only when they publish
// equally many times. The same word loaded into distinct credits by one
// independent DMA group also has one identity.
static bool loom_aie4_same_limit(const loom_aie4_stream_t* a,
                                 const loom_aie4_stream_t* b) {
  if (!a->index && !b->index) {
    return true;
  }
  if (!loom_aie4_uses_record_limit(a) || !loom_aie4_uses_record_limit(b)) {
    return false;
  }
  const loom_aie4_stream_index_t* x = a->index;
  const loom_aie4_stream_index_t* y = b->index;
  return x->source && x->source == y->source &&
         x->traversal->step == y->traversal->step &&
         x->traversal->limit.offset == y->traversal->limit.offset;
}

// Emit two full records in ascending origin order. Adjacent writers
// extend the outer axis. Other pairs need a wrap at the end of one
// writer's record and an axis stepping to the second writer's origin.
static bool loom_aie4_interleaved_outputs(const loom_xdna_dma_facts_t* shim,
                                          const loom_aie4_stream_t* a,
                                          const loom_aie4_stream_t* b,
                                          uint32_t* out_step) {
  if (a->pieces || b->pieces || !loom_aie4_same_limit(a, b) ||
      a->transfer.ordinal != b->transfer.ordinal ||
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
  const uint64_t distance = (x < y ? y - x : x - y) / 4;
  const bool separate = distance != (uint64_t)extent * step;
  if (separate && (fields / 2 == LOOM_AIE4_SHIM_OUTER_AXES ||
                   extent >= (1u << shim->wrap_bits) ||
                   distance >= (UINT64_C(1) << shim->step_size_bits))) {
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
  *out_step = separate ? (uint32_t)distance : 0;
  return loom_aie4_shim_traversal(
             shim, a->transfer.length / 2, fields / 2 + separate,
             separate ? 2 : 2 * extent, separate ? *out_step : step, period,
             stride / 4, w ? w->periods : 1, w ? w->count : 1,
             w ? (uint64_t)w->byte_stride / 4 : 0, true, &task) &&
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
                                   uint64_t drain_bytes,
                                   loom_aie4_column_scratch_t* scratch) {
  for (uint32_t i = 0; i < count; ++i) {
    loom_aie4_stream_t* first = outputs[i].stream;
    const uint32_t bytes = 4u * first->transfer.length;
    if (bytes >= drain_bytes || bytes > capacity - scratch->used) {
      continue;
    }
    for (uint32_t j = i + 1; j < count; ++j) {
      loom_aie4_stream_t* second = outputs[j].stream;
      uint32_t producer_step;
      if (outputs[i].program == outputs[j].program &&
          loom_aie4_interleaved_outputs(shim, first, second, &producer_step)) {
        loom_aie4_reserve_scratch(scratch, first, bytes);
        first->producer_step = producer_step;
        first->partner = second;
        second->peer = outputs[i].ordinal;
        return true;
      }
    }
  }
  return false;
}

// Each stable direct input or live relay can free one sender. Count only
// additional SRAM so a relay receives credit for its first panel. Only a
// group short of senders pays for this search. |reserve| is the space
// required after staging. UINT64_MAX keeps all choices at minimum growth
// when later placements or a paired output route still need a budget.
static uint32_t loom_aie4_plan_preloads(
    const loom_xdna_tile_facts_t* memory,
    const loom_aie4_column_scratch_t* scratch, uint32_t shortage,
    uint64_t reserve, uint32_t* capacity, uint32_t* growth) {
  uint32_t candidates = 0;
  uint32_t replay = 0;
  for (uint32_t i = 0; i < scratch->count; ++i) {
    const loom_aie4_stream_t* stream = scratch->owners[i];
    const loom_pipeline_transport_window_t* window =
        loom_aie4_column_window(stream);
    const bool direct = stream->via_offset == UINT32_MAX;
    if (!direct &&
        (!window || stream->binding_policy != LOOM_AIE4_STREAM_RETAIN_INPUT)) {
      continue;
    }
    const uint64_t period = loom_aie4_stream_period(stream);
    const uint64_t bytes = period * stream->transfer.length;
    const uint64_t visits = window ? window->periods : 1u;
    const uint64_t panels = window ? window->count : 1u;
    const uint64_t additional = direct ? panels : panels - 1;
    const uint64_t executions = stream->phase->transfers / period / visits;
    loom_aie4_panel_t panel;
    if (additional > (*capacity - scratch->used) / bytes ||
        executions > loom_xdna_dma_queued_repetitions(&memory->dma) ||
        (window && !loom_aie4_plan_panel(memory, (uint32_t)(bytes / 4), visits,
                                         panels, &panel))) {
      continue;
    }
    growth[i] = (uint32_t)(bytes * additional);
    candidates |= 1u << i;
    if (stream->binding_policy == LOOM_AIE4_STREAM_RETAIN_INPUT &&
        executions > panels) {
      replay |= 1u << i;
    }
  }
  // One more core needs at most two senders.
  uint32_t selected = 0;
  for (uint32_t n = 0; n < shortage; ++n) {
    if (!candidates) {
      return 0;
    }
    uint32_t choices = candidates;
    // The last sender in a full column can use the space left after
    // reserving the output drain. Prefer a source visited again after
    // its entire window sequence, so staging also saves external reads.
    const uint32_t remaining = *capacity - scratch->used;
    if (n + 1 == shortage && reserve <= remaining) {
      uint32_t fitting = 0;
      for (uint32_t mask = candidates & replay; mask; mask &= mask - 1) {
        const uint32_t i = iree_math_count_trailing_zeros_u32(mask);
        if (growth[i] <= remaining - reserve) {
          fitting |= 1u << i;
        }
      }
      if (fitting) {
        choices = fitting;
      }
    }
    uint32_t best = iree_math_count_trailing_zeros_u32(choices);
    for (uint32_t mask = choices & (choices - 1); mask; mask &= mask - 1) {
      const uint32_t i = iree_math_count_trailing_zeros_u32(mask);
      if (growth[i] < growth[best]) {
        best = i;
      }
    }
    if (growth[best] > remaining) {
      return 0;
    }
    *capacity -= growth[best];
    selected |= 1u << best;
    candidates ^= 1u << best;
  }
  return selected;
}

// Each core adds at most one writer. Under receiver pressure, a short
// exclusive output can drain without coupling workers' credit cycles.
// Otherwise share one live shim by pairing two of the current writers.
// A failed join closes the group. Only its admission state and the added
// worker's tentative inputs may change before all placements fit.
static bool loom_aie4_join_stream_group(
    const loom_xdna_array_family_t* family, loom_aie4_progress_t* workers,
    const loom_aie4_action_t* first, const loom_aie4_action_t* last,
    loom_aie4_progress_t* added, loom_aie4_multicast_row_t* row,
    uint32_t capacity, loom_aie4_column_scratch_t* scratch) {
  const uint16_t column = added->streams->transfer.tile.column;
  const loom_xdna_dma_facts_t* shim =
      &loom_xdna_array_tile_facts(family,
                                  (loom_xdna_tile_coordinate_t){column, 0})
           ->dma;
  uint32_t inputs = 0;
  uint32_t outputs = 0;
  uint32_t column_workers = 0;
  uint32_t longest_input = 1;
  uint32_t second_input = 1;
  uint32_t longest_output = 1;
  bool preloaded = false;
  uint64_t drain_bytes = UINT64_MAX;
  loom_aie4_stream_t* drain = NULL;
  loom_aie4_output_t candidates[LOOM_AIE4_SHIM_RECEIVERS + 1];
  uint32_t candidate_count = 0;
  uint8_t binding_count = 0;
  for (const loom_aie4_action_t* run = first; run <= last; ++run) {
    loom_aie4_progress_t* worker = &workers[run->ordinal];
    column_workers += run->tile.column == column;
    for (loom_aie4_stream_t* stream = worker->streams; stream;
         stream = stream->next) {
      if (loom_aie4_core_link(stream)) {
        continue;
      }
      const uint8_t ordinal = binding_count++;
      const bool leader = stream->peer == UINT8_MAX;
      if (leader && run->tile.column == column) {
        if (stream->index || stream->pieces) {
          const uint32_t slots =
              stream->index ? stream->index->slots : stream->phase->piece_count;
          if (loom_aie4_ingress(stream)) {
            second_input =
                iree_max(second_input, iree_min(longest_input, slots));
            longest_input = iree_max(longest_input, slots);
          } else {
            longest_output = iree_max(longest_output, slots);
          }
        }
        if (loom_aie4_ingress(stream)) {
          preloaded |= stream->binding_policy == LOOM_AIE4_STREAM_PRELOAD_INPUT;
          inputs +=
              worker != added &&
              (stream->via_offset == UINT32_MAX ||
               (loom_aie4_column_window(stream) &&
                stream->binding_policy != LOOM_AIE4_STREAM_PRELOAD_INPUT));
        } else if (stream->partner) {
          ++outputs;
        } else if (stream->via_offset == UINT32_MAX) {
          ++outputs;
          // The same closed program publishes after the same input rounds.
          // With one input or paired inputs, a faster producer can only
          // wait for a round whose input credits it has already returned.
          if (worker->input_order == LOOM_AIE4_INPUT_ORDER_PAIRED ||
              worker->input_order == LOOM_AIE4_INPUT_ORDER_SINGLE) {
            candidates[candidate_count++] =
                (loom_aie4_output_t){.stream = stream,
                                     .program = worker->program,
                                     .ordinal = ordinal};
          }
          if (stream->binding_policy == LOOM_AIE4_STREAM_EXCLUSIVE_OUTPUT &&
              !loom_aie4_uses_record_limit(stream) &&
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
        // Only explicit input fanout shares a phase.
        if (leader && stream->phase == other->phase &&
            other->peer == UINT8_MAX) {
          loom_aie4_share_input(family, row, worker, stream, ordinal, added,
                                other);
        }
      }
    }
  }
  if (!loom_aie4_place_lists(added->streams, false, scratch)) {
    return false;
  }
  capacity = scratch->limit;
  inputs += loom_aie4_place_inputs(added->streams, false, capacity, scratch);
  // Freeing senders by preloading leaves all four shim senders live. Each
  // pair shares a descriptor pool with one receiver. Distinct indexed
  // segments need a live chain. Enlarge the group only if they fit for
  // any assignment of the physical engines by the circuit router.
  if ((preloaded || inputs > shim->channel_counts[0]) &&
      longest_input + second_input + (outputs ? longest_output : 0) >
          LOOM_AIE4_SHIM_POOL_SLOTS) {
    return false;
  }
  uint32_t growth[IREE_ARRAYSIZE(scratch->owners)];
  uint32_t preloads = 0;
  const uint32_t initial_capacity = capacity;
  if (inputs > shim->channel_counts[0]) {
    const uint64_t reserve =
        outputs > shim->channel_counts[1] ? drain_bytes : 0;
    preloads = loom_aie4_plan_preloads(
        loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_MEMORY),
        scratch, inputs - shim->channel_counts[0],
        column_workers == LOOM_AIE4_COMPUTE_ROWS ? reserve : UINT64_MAX,
        &capacity, growth);
    if (!preloads) {
      return false;
    }
  }
  // A live relay occupies two pairs of records, independent of trip
  // count. Retain a deferred drain when it needs no more SRAM.
  if (outputs > shim->channel_counts[1] &&
      !loom_aie4_pair_outputs(shim, candidates, candidate_count, capacity,
                              drain_bytes, scratch)) {
    if (!drain || drain_bytes > capacity - scratch->used) {
      return false;
    }
    loom_aie4_reserve_scratch(scratch, drain, (uint32_t)drain_bytes);
  }
  // All placements fit. Walk backwards so a direct input starts at the
  // original end of the preceding allocation. The shift at each origin
  // is the sum of all growth preceding it.
  if (preloads) {
    uint32_t shift = initial_capacity - capacity;
    uint32_t end = scratch->used;
    scratch->used += shift;
    for (uint32_t i = scratch->count; i-- > 0;) {
      loom_aie4_stream_t* stream = scratch->owners[i];
      if (preloads & (1u << i)) {
        stream->binding_policy = LOOM_AIE4_STREAM_PRELOAD_INPUT;
        shift -= growth[i];
        if (stream->via_offset == UINT32_MAX) {
          stream->via_offset = end;
        }
      }
      if (stream->via_offset != UINT32_MAX) {
        end = stream->via_offset;
        stream->via_offset += shift;
      }
    }
  }
  return true;
}

bool loom_aie4_stream_group_append(loom_aie4_stream_group_t* group,
                                   const loom_xdna_array_family_t* family,
                                   loom_aie4_progress_t* workers,
                                   const uint32_t* column_bytes,
                                   uint32_t column_capacity,
                                   loom_aie4_action_t* run) {
  loom_aie4_progress_t* worker = &workers[run->ordinal];
  const uint64_t bit = loom_aie4_tile_bit(family, run->tile);
  loom_aie4_column_scratch_t* column = &group->scratch[run->tile.column];
  const uint16_t row =
      run->tile.row - loom_xdna_array_tile_facts(family, run->tile)->first_row;
  if (!group->occupied || (group->occupied & bit) ||
      (worker->streams && !loom_aie4_join_stream_group(
                              family, workers, group->first, run, worker,
                              &group->rows[row], column_capacity, column))) {
    group->first = run;
    group->occupied = 0;
    for (uint32_t i = 0; i < family->column_count; ++i) {
      group->scratch[i].used = column_bytes[i];
      group->scratch[i].limit = column_capacity;
      group->scratch[i].count = 0;
    }
    memset(group->rows, 0, sizeof(group->rows));
    worker->multicast_source = LOOM_AIE4_MULTICAST_ANY;
    if (!loom_aie4_place_lists(worker->streams, true, column)) {
      return false;
    }
    loom_aie4_place_inputs(worker->streams, true, column->limit, column);
  }
  group->occupied |= bit;
  ++group->first->group_size;
  return true;
}
