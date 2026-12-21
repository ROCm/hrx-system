// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/pipeline/transport_access.h"

#include "iree/base/internal/math.h"
#include "loom/analysis/storage_geometry.h"
#include "loom/analysis/view_regions.h"
#include "loom/util/adaptive_sort.h"
#include "loom/util/fact_extensions.h"

typedef struct loom_pipeline_storage_reference_t {
  // Canonical backing identity in the pipeline construction scope.
  loom_value_id_t root_value_id;
  // Comparable noalias partition, or NONE when roots may alias.
  loom_value_fact_alias_scope_id_t alias_scope_id;
  // Target-independent storage space of the backing allocation.
  loom_value_fact_memory_space_t memory_space;
} loom_pipeline_storage_reference_t;

static loom_pipeline_storage_reference_t
loom_pipeline_storage_reference_from_facts(const loom_value_fact_table_t* facts,
                                           loom_value_id_t value_id) {
  loom_pipeline_storage_reference_t reference = {
      .root_value_id = value_id,
      .alias_scope_id = LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE,
      .memory_space = LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN,
  };
  const loom_value_facts_t value_facts =
      loom_value_fact_table_lookup(facts, value_id);
  loom_value_fact_buffer_reference_t buffer;
  if (loom_value_facts_query_buffer_reference(&facts->context, value_facts,
                                              &buffer)) {
    reference.root_value_id =
        loom_value_fact_buffer_reference_resolve_root_value(buffer, value_id);
    reference.alias_scope_id = buffer.alias_scope_id;
    reference.memory_space = buffer.memory_space;
    return reference;
  }
  loom_value_fact_view_reference_t view;
  if (loom_value_facts_query_view_reference(&facts->context, value_facts,
                                            &view)) {
    reference.root_value_id =
        loom_value_fact_view_reference_resolve_root_value(view, value_id);
    reference.alias_scope_id = view.alias_scope_id;
    reference.memory_space = view.memory_space;
  }
  return reference;
}

static bool loom_pipeline_storage_reference_may_modify(
    loom_storage_access_effects_t effects,
    const loom_pipeline_storage_reference_t* reference) {
  // Constant memory remains immutable across opaque escapes. Keep explicit
  // writes conservative here so their eventual legality does not affect this
  // proof.
  if (iree_any_bit_set(effects, LOOM_STORAGE_ACCESS_WRITE)) {
    return true;
  }
  return iree_any_bit_set(effects, LOOM_STORAGE_ACCESS_ESCAPE) &&
         reference->memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT;
}

// Roots always conflict with themselves. A noalias partition is compared only
// in memory spaces that its modification can reach. The first 2^32 keys are
// root value IDs; each source space has its own partition key range.
static uint64_t loom_pipeline_partition_key(
    loom_value_fact_alias_scope_id_t identity,
    loom_value_fact_memory_space_t source_space) {
  return ((uint64_t)(1 + source_space) << 32) | identity;
}

typedef struct loom_pipeline_modifier_t {
  // Root or space-qualified partition that this worker may modify.
  uint64_t key;
  // Forward order of the modifying worker's construction.
  iree_host_size_t preorder;
  // Largest concurrent preorder from this key's beginning through this row.
  iree_host_size_t prefix_maximum;
  // Smallest concurrent preorder from this row through this key's end.
  iree_host_size_t suffix_minimum;
} loom_pipeline_modifier_t;

static bool loom_pipeline_modifier_less(const loom_pipeline_modifier_t* left,
                                        const loom_pipeline_modifier_t* right) {
  return left->key != right->key ? left->key < right->key
                                 : left->preorder < right->preorder;
}

LOOM_DEFINE_ADAPTIVE_SORT(loom_pipeline_sort_modifiers,
                          loom_pipeline_modifier_t, loom_pipeline_modifier_less)

typedef struct loom_pipeline_modifiers_t {
  // Sorted by (storage key, construction preorder) after indexing.
  loom_pipeline_modifier_t* rows;
  // Number of occupied rows.
  iree_host_size_t count;
  // An unpartitioned source may alias any of these scoped modifications.
  loom_memory_space_mask_t scoped_spaces;
} loom_pipeline_modifiers_t;

static const loom_pipeline_lifetime_ancestry_t* loom_pipeline_worker_order(
    const loom_pipeline_invocations_t* invocations, iree_host_size_t worker) {
  const iree_host_size_t owner =
      invocations->workers[worker].invocation->ordinal;
  const loom_pipeline_lifetimes_t* lifetimes = &invocations->lifetimes;
  return &lifetimes->ancestry[lifetimes->owners[owner]];
}

static loom_pipeline_lifetime_ancestry_t loom_pipeline_worker_ancestry(
    const loom_pipeline_invocations_t* invocations, iree_host_size_t worker) {
  return invocations && invocations->lifetimes.has_serial
             ? *loom_pipeline_worker_order(invocations, worker)
             : (loom_pipeline_lifetime_ancestry_t){0};
}

static void loom_pipeline_add_modifier(
    loom_pipeline_modifiers_t* modifiers, uint64_t key,
    loom_pipeline_lifetime_ancestry_t ancestry) {
  modifiers->rows[modifiers->count++] = (loom_pipeline_modifier_t){
      .key = key,
      .preorder = ancestry.preorder,
      .prefix_maximum = ancestry.concurrent_preorder,
      .suffix_minimum = ancestry.concurrent_preorder,
  };
}

static void loom_pipeline_add_partition_modifiers(
    loom_pipeline_modifiers_t* modifiers,
    loom_value_fact_alias_scope_id_t identity, loom_memory_space_mask_t spaces,
    loom_pipeline_lifetime_ancestry_t ancestry) {
  if (identity != LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE) {
    modifiers->scoped_spaces |= spaces;
  }
  while (spaces) {
    const uint32_t space = iree_math_count_trailing_zeros_u32(spaces);
    loom_pipeline_add_modifier(
        modifiers, loom_pipeline_partition_key(identity, space), ancestry);
    spaces &= spaces - 1;
  }
}

static void loom_pipeline_index_modifiers(
    loom_pipeline_modifiers_t* modifiers) {
  loom_pipeline_modifier_t* rows = modifiers->rows;
  loom_pipeline_sort_modifiers(rows, modifiers->count);
  for (iree_host_size_t i = 1; i < modifiers->count; ++i) {
    if (rows[i].key == rows[i - 1].key) {
      rows[i].prefix_maximum =
          iree_max(rows[i].prefix_maximum, rows[i - 1].prefix_maximum);
    }
  }
  for (iree_host_size_t end = modifiers->count; end > 1; --end) {
    if (rows[end - 2].key == rows[end - 1].key) {
      rows[end - 2].suffix_minimum =
          iree_min(rows[end - 2].suffix_minimum, rows[end - 1].suffix_minimum);
    }
  }
}

// Serial siblings are in the same order in both traversals. Concurrent
// siblings are in opposite orders. A writer on either side of the reader
// can overlap it exactly when its second ordinal crosses the reader's, or
// when they share an owner. Two extrema suffice for an entire storage key.
static bool loom_pipeline_has_modifier(
    const loom_pipeline_modifiers_t* modifiers, uint64_t key,
    loom_pipeline_lifetime_ancestry_t reader) {
  const loom_pipeline_modifier_t* rows = modifiers->rows;
  iree_host_size_t begin = 0, end = modifiers->count;
  while (begin < end) {
    const iree_host_size_t middle = begin + (end - begin) / 2;
    if (rows[middle].key < key ||
        (rows[middle].key == key && rows[middle].preorder < reader.preorder)) {
      begin = middle + 1;
    } else {
      end = middle;
    }
  }
  return (begin && rows[begin - 1].key == key &&
          rows[begin - 1].prefix_maximum >= reader.concurrent_preorder) ||
         (begin < modifiers->count && rows[begin].key == key &&
          rows[begin].suffix_minimum <= reader.concurrent_preorder);
}

// Compare complete external record sequences in the shared construction
// domain. Neither the FIFO slot nor the first record alone bounds a transfer.
typedef struct loom_pipeline_output_identity_t {
  // Backing or partition SSA identity, or a memory space for unscoped uses.
  uint32_t id;
  // Whether id names a memory space rather than an SSA value.
  bool space;
  // Set on the first row of a contested identity in a concurrent graph.
  bool contested;
  // Transport owning the publication or observing input records.
  loom_pipeline_worker_t* worker;
  // Whole transfer sequence in the ordering and geometry proofs.
  const loom_pipeline_transport_phase_t* phase;
} loom_pipeline_output_identity_t;

static const loom_movement_endpoint_t* loom_pipeline_record_endpoint(
    const loom_pipeline_output_identity_t* row) {
  const loom_movement_request_t* request = &row->phase->transfer->request;
  return row->worker->transport.output ? &request->dest : &request->source;
}

static uint64_t loom_pipeline_output_space_key(uint32_t space) {
  return (UINT64_C(1) << 32) | space;
}

static uint64_t loom_pipeline_output_key(
    const loom_pipeline_output_identity_t* row) {
  return row->space ? loom_pipeline_output_space_key(row->id) : row->id;
}

typedef struct loom_pipeline_observations_t {
  // Both construction orders of the transport.
  const loom_pipeline_lifetime_ancestry_t* order;
  // In the preceding gap, greatest second ordinal including equal owners.
  iree_host_size_t maximum;
  // In the following gap, least second ordinal of any observer.
  iree_host_size_t minimum;
} loom_pipeline_observations_t;

typedef struct loom_pipeline_outputs_t {
  // Sorted external claims and accesses to their records.
  loom_pipeline_output_identity_t* identities;
  // Number of occupied rows.
  iree_host_size_t count;
  // Observation boundaries for the sorted rows, only in an ordered graph.
  loom_pipeline_observations_t* observations;
  // Complete invocation inventory for ordered graphs.
  const loom_pipeline_invocations_t* invocations;
  // Origin of the worker pointers in the invocation inventory.
  const loom_pipeline_worker_t* workers;
  // Memory spaces with output claims.
  loom_memory_space_mask_t spaces;
  // Spaces where one root accounts for every unpartitioned observation.
  loom_memory_space_mask_t single_root_spaces;
  // Candidate backing identity in each of those spaces.
  loom_value_id_t roots[LOOM_VALUE_FACT_MEMORY_SPACE_COUNT_];
} loom_pipeline_outputs_t;

static const loom_pipeline_lifetime_ancestry_t* loom_pipeline_output_order(
    const loom_pipeline_outputs_t* outputs,
    const loom_pipeline_output_identity_t* row) {
  const loom_pipeline_invocations_t* invocations = outputs->invocations;
  return loom_pipeline_worker_order(invocations,
                                    row->worker - outputs->workers);
}

static bool loom_pipeline_output_identity_less(
    const loom_pipeline_outputs_t* ordered,
    const loom_pipeline_output_identity_t* left,
    const loom_pipeline_output_identity_t* right) {
  const uint64_t a = loom_pipeline_output_key(left);
  const uint64_t b = loom_pipeline_output_key(right);
  if (a != b) {
    return a < b;
  }
  if (ordered) {
    return loom_pipeline_output_order(ordered, left)->preorder <
           loom_pipeline_output_order(ordered, right)->preorder;
  }
  return left->phase->base_byte_offset < right->phase->base_byte_offset;
}

LOOM_DEFINE_ADAPTIVE_SORT_WITH_CONTEXT(loom_pipeline_sort_output_identities,
                                       loom_pipeline_output_identity_t,
                                       const loom_pipeline_outputs_t*,
                                       loom_pipeline_output_identity_less)

// Record observations in gaps between claims of one identity. Two extrema
// suffice even for an arbitrary number of accesses between claims.
// The first claim with equal preorder receives the observation, so it also
// affects other strands of the same construction.
static void loom_pipeline_contest_output(
    loom_pipeline_outputs_t* outputs, uint64_t key,
    loom_pipeline_lifetime_ancestry_t observer) {
  loom_pipeline_output_identity_t* rows = outputs->identities;
  loom_pipeline_observations_t* bounds = outputs->observations;
  iree_host_size_t begin = 0, end = outputs->count;
  while (begin < end) {
    const iree_host_size_t middle = begin + (end - begin) / 2;
    const uint64_t candidate = loom_pipeline_output_key(&rows[middle]);
    if (candidate < key ||
        (candidate == key && bounds &&
         bounds[middle].order->preorder < observer.preorder)) {
      begin = middle + 1;
    } else {
      end = middle;
    }
  }
  if (begin < outputs->count && loom_pipeline_output_key(&rows[begin]) == key) {
    if (bounds) {
      bounds[begin].maximum =
          iree_max(bounds[begin].maximum, observer.concurrent_preorder);
    } else {
      rows[begin].contested = true;
    }
  }
  if (bounds && begin && loom_pipeline_output_key(&rows[begin - 1]) == key) {
    bounds[begin - 1].minimum =
        iree_min(bounds[begin - 1].minimum, observer.concurrent_preorder);
  }
}

// Direct async operands participate in the record proof. Ordinary
// observations, including indexed selectors, still contest the whole root.
static void loom_pipeline_observe_output(
    loom_pipeline_outputs_t* outputs,
    loom_pipeline_lifetime_ancestry_t observer,
    loom_storage_access_effects_t effects,
    loom_storage_access_effects_t record_effects,
    loom_pipeline_storage_reference_t reference,
    loom_memory_space_mask_t conflicts, loom_memory_space_mask_t* unscoped) {
  // Reading immutable storage cannot observe a legal write to another root.
  if (reference.memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT ||
      iree_any_bit_set(
          effects, LOOM_STORAGE_ACCESS_WRITE | LOOM_STORAGE_ACCESS_ESCAPE)) {
    loom_memory_space_mask_t reachable =
        conflicts & outputs->single_root_spaces;
    for (; reachable; reachable &= reachable - 1) {
      const uint32_t space = iree_math_count_trailing_zeros_u32(reachable);
      if (reference.root_value_id != outputs->roots[space]) {
        outputs->single_root_spaces &= ~(1u << space);
      }
    }
    if (reference.alias_scope_id == LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE) {
      *unscoped |= 1u << reference.memory_space;
    }
  }
  if (effects == record_effects) {
    return;
  }
  loom_pipeline_contest_output(outputs, reference.root_value_id, observer);
  if (reference.alias_scope_id != LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE &&
      reference.alias_scope_id != reference.root_value_id) {
    loom_pipeline_contest_output(outputs, reference.alias_scope_id, observer);
  }
}

typedef struct loom_pipeline_external_phases_t {
  // Transfers whose external byte origins are in the construction domain.
  const loom_pipeline_transport_phase_t* phases;
  // One per async copy site, independent of the number of visits.
  iree_host_size_t count;
} loom_pipeline_external_phases_t;

// A classified worker accounts for every direct async copy. A held input
// record instead has FIFO-relative offsets. An indexed output with several
// independently selected origins has no exclusive output claim.
static loom_pipeline_external_phases_t loom_pipeline_external_phases(
    const loom_pipeline_transport_t* transport) {
  if (transport->input && !transport->input->acquisition) {
    return (loom_pipeline_external_phases_t){
        .phases = transport->input->phases,
        .count = transport->input->phase_count == 1
                     ? transport->input->phases->piece_count
                     : transport->input->phase_count};
  }
  const loom_pipeline_transport_phase_t* phase =
      transport->indexed && transport->stream_count ? transport->indexed->phases
                                                    : transport->output;
  return (loom_pipeline_external_phases_t){
      .phases = phase, .count = phase ? phase->piece_count : 0};
}

static bool loom_pipeline_has_distinct_partition(
    const loom_movement_endpoint_t* endpoint) {
  return endpoint->alias_scope_id != LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE &&
         endpoint->alias_scope_id != endpoint->root_value_id;
}

// Repeated sources can read ahead. A single input record can also be read
// more than once when a channel copy forwards it to separate worker groups.
// An output lends its source slot until the local read finishes. Only its
// destination needs the exclusive access proof, even for a single write.
static loom_memory_space_mask_t loom_pipeline_transport_access_demand(
    const loom_pipeline_worker_t* workers, iree_host_size_t worker_count,
    bool ordered, iree_host_size_t* out_identity_count,
    bool* out_forwards_inputs) {
  loom_memory_space_mask_t spaces = 0;
  loom_memory_space_mask_t single_inputs = 0;
  bool forwards_inputs = false;
  *out_identity_count = 0;
  bool has_output = false;
  for (iree_host_size_t i = 0; i < worker_count; ++i) {
    const loom_pipeline_worker_t* worker = &workers[i];
    forwards_inputs |= worker->transport.cohort_count != 0;
    const loom_pipeline_external_phases_t records =
        loom_pipeline_external_phases(&worker->transport);
    for (iree_host_size_t j = 0; j < records.count; ++j) {
      const loom_movement_request_t* request =
          &records.phases[j].transfer->request;
      const loom_movement_endpoint_t* external =
          worker->transport.output ? &request->dest : &request->source;
      *out_identity_count += 1 + loom_pipeline_has_distinct_partition(external);
      if (worker->transport.output) {
        has_output = true;
        *out_identity_count += ordered;
      } else if (worker->graph->has_cycles || worker->transport.indexed) {
        spaces |= 1u << external->memory_space;
      } else if (worker->transport.input->phase_count == 1) {
        single_inputs |= 1u << external->memory_space;
      }
    }
    if (records.count || !worker->graph->has_cycles) {
      continue;
    }
    for (iree_host_size_t j = 0; j < worker->transport.stream_count; ++j) {
      const loom_kernel_async_stream_t* stream = worker->transport.streams[j];
      for (iree_host_size_t k = 0; k < stream->transfer_count; ++k) {
        spaces |= 1u << stream->transfers[k].request.source.memory_space;
      }
    }
  }
  if (!has_output) {
    *out_identity_count = 0;
  }
  *out_forwards_inputs = forwards_inputs;
  return spaces | (forwards_inputs ? single_inputs : 0);
}

// The root index covers an unpartitioned transport when the entire
// inventory names the same backing identity in every reachable space.
// Seed one candidate per space. All observations, including these claims,
// participate in the subsequent common-root proof.
static void loom_pipeline_claim_records(loom_pipeline_outputs_t* outputs,
                                        loom_pipeline_worker_t* worker) {
  const loom_pipeline_external_phases_t records =
      loom_pipeline_external_phases(&worker->transport);
  worker->transport.destination_exclusive = worker->transport.output != NULL;
  for (iree_host_size_t i = 0; i < records.count; ++i) {
    loom_pipeline_output_identity_t row = {.worker = worker,
                                           .phase = &records.phases[i]};
    const loom_movement_endpoint_t* endpoint =
        loom_pipeline_record_endpoint(&row);
    row.id = endpoint->root_value_id;
    outputs->identities[outputs->count++] = row;
    if (loom_pipeline_has_distinct_partition(endpoint)) {
      row.id = endpoint->alias_scope_id;
      outputs->identities[outputs->count++] = row;
    } else if (endpoint->alias_scope_id ==
               LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE) {
      outputs->single_root_spaces |= 1u << endpoint->memory_space;
      outputs->roots[endpoint->memory_space] = endpoint->root_value_id;
    }
    if (worker->transport.output) {
      worker->transport.destination_exclusive &=
          loom_local_value_domain_ordinal(worker->value_domain,
                                          endpoint->root_value_id) >=
          worker->value_domain->definition_count;
      outputs->spaces |= 1u << endpoint->memory_space;
      if (outputs->observations) {
        row.id = endpoint->memory_space;
        row.space = true;
        outputs->identities[outputs->count++] = row;
      }
    }
  }
}

static bool loom_pipeline_worker_sources_stable(
    const loom_pipeline_worker_t* worker,
    const loom_pipeline_modifiers_t* modifiers,
    loom_pipeline_lifetime_ancestry_t reader) {
  for (iree_host_size_t j = 0; j < worker->transport.stream_count; ++j) {
    const loom_kernel_async_stream_t* stream = worker->transport.streams[j];
    for (iree_host_size_t k = 0; k < stream->transfer_count; ++k) {
      const loom_movement_endpoint_t* source =
          &stream->transfers[k].request.source;
      if (source->kind != LOOM_MOVEMENT_ENDPOINT_VIEW ||
          loom_local_value_domain_ordinal(worker->value_domain,
                                          source->root_value_id) <
              worker->value_domain->definition_count) {
        return false;
      }
      if (source->alias_scope_id == LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE) {
        // Only enclosing reads participate in the byte proof. A borrowed
        // FIFO view can refer to different payloads at each admission.
        if (!loom_pipeline_external_phases(&worker->transport).count ||
            (modifiers->scoped_spaces & (1u << source->memory_space))) {
          return false;
        }
      } else if (loom_pipeline_has_modifier(
                     modifiers,
                     loom_pipeline_partition_key(source->alias_scope_id,
                                                 source->memory_space),
                     reader)) {
        return false;
      }
      if (loom_pipeline_has_modifier(modifiers, source->root_value_id,
                                     reader) ||
          loom_pipeline_has_modifier(
              modifiers,
              loom_pipeline_partition_key(LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE,
                                          source->memory_space),
              reader)) {
        return false;
      }
    }
  }
  return true;
}

// Records can interleave within a row, or advance by whole rows while
// other transfers occupy the gaps in each record. Keep the
// interval proof when the entire record fits within |strip_limit| bytes.
static bool loom_pipeline_record_band(
    const loom_module_t* module, const loom_pipeline_output_identity_t* row,
    uint64_t period, uint64_t stride, uint64_t strip_limit,
    loom_storage_geometry_band_t* out_band) {
  const loom_movement_endpoint_t* endpoint = loom_pipeline_record_endpoint(row);
  const uint64_t span = (uint64_t)endpoint->static_byte_length;
  const bool separate = period == 1 || stride >= span;
  if (separate && span <= strip_limit) {
    *out_band = (loom_storage_geometry_band_t){
        .period = period == 1 ? 0 : stride, .width = span};
    return true;
  }
  loom_storage_geometry_t geometry;
  if (span > UINT64_MAX / 8 ||
      !loom_storage_geometry_query(&row->worker->facts->context, module,
                                   endpoint->type, &geometry)) {
    return false;
  }
  const uint16_t bits = geometry.element_bit_count;
  // For separate records, find a strip in a single record. Otherwise all
  // the copies must fit side by side in one row to prove self-disjointness.
  const uint64_t step = separate ? strip_limit : stride;
  const uint64_t count = separate ? 1 : period;
  loom_storage_geometry_band_t band;
  if ((step * 8) % bits ||
      !loom_storage_geometry_interleave(&geometry, 0, step * 8 / bits, count,
                                        &band) ||
      (band.period * bits) % 8) {
    return false;
  }
  *out_band = (loom_storage_geometry_band_t){
      .period = band.period * bits / 8, .width = (band.width * bits + 7) / 8};
  if (separate && period > 1) {
    // Both the row pitch and the record stride translate the same strip.
    out_band->period = iree_math_gcd_u64(out_band->period, stride);
  } else if (!separate && out_band->width > strip_limit) {
    // Interleave proved that these copies fit side by side. Another
    // transfer can occupy the gaps between them. Bound a single copy modulo
    // the common divisor of both translations to expose those gaps.
    out_band->width -= (count - 1) * stride;
    out_band->period = iree_math_gcd_u64(out_band->period, stride);
  }
  return out_band->width <= out_band->period;
}

// Track the extent of one visit while collecting concurrent claims. If
// every record advances by the same stride and their first visits fit in
// that stride, no two distinct visits can intersect. Inside a visit the
// records may still have several independently interleaved groups of rows.
typedef struct loom_pipeline_record_step_t {
  // Shared positive stride, or zero for unrelated progressions.
  int64_t stride;
  // Greatest exclusive end among the first records, in root-relative bytes.
  uint64_t end;
} loom_pipeline_record_step_t;

static void loom_pipeline_extend_record_step(
    loom_pipeline_record_step_t* step,
    const loom_pipeline_output_identity_t* row) {
  if (step->stride <= 0) {
    return;
  }
  const loom_pipeline_transport_phase_t* phase = row->phase;
  if (phase->byte_stride != step->stride || phase->window ||
      (row->worker->transport.indexed &&
       row->worker->transport.indexed->displacement.width)) {
    step->stride = 0;
    return;
  }
  const uint64_t end = (uint64_t)phase->base_byte_offset +
                       loom_pipeline_record_endpoint(row)->static_byte_length;
  step->end = iree_max(step->end, end);
}

// Origins are sorted. Nonintersecting envelopes start independent groups.
// Within an overlapping group, track the ends of all accesses and just the
// writes in one common period. Readers may share a strip. Every later row
// repeats the same separation, independent of when each worker visits it.
static bool loom_pipeline_output_records_disjoint(
    const loom_module_t* module, const loom_pipeline_output_identity_t* rows,
    iree_host_size_t count, loom_pipeline_record_step_t step) {
  const loom_value_id_t root =
      loom_pipeline_record_endpoint(rows)->root_value_id;
  const uint64_t first = (uint64_t)rows->phase->base_byte_offset;
  const bool separate_visits =
      step.stride > 0 && step.end - first <= (uint64_t)step.stride;
  uint64_t end = 0, origin = 0;
  uint64_t written = 0;
  uint64_t outer_stride = 0;
  loom_storage_geometry_band_t cover = {0};
  for (iree_host_size_t i = 0; i < count; ++i) {
    const loom_pipeline_worker_t* worker = rows[i].worker;
    const bool writing = worker->transport.output != NULL;
    const loom_pipeline_transport_phase_t* phase = rows[i].phase;
    const loom_movement_endpoint_t* endpoint =
        loom_pipeline_record_endpoint(&rows[i]);
    if (endpoint->root_value_id != root) {
      return false;
    }
    // A partition shared only by this root delegates geometry to the root.
    if (rows[i].id != root) {
      continue;
    }
    const loom_pipeline_transport_window_t* window = phase->window;
    const loom_pipeline_indexed_transport_t* indexed =
        worker->transport.indexed;
    uint64_t period = phase->period;
    uint64_t stride = (uint64_t)phase->byte_stride;
    if (!period) {
      return false;
    }
    if (window) {
      if (window->byte_stride <= 0 ||
          (writing && (window->periods != 1 ||
                       phase->transfers / period != window->count))) {
        return false;
      }
      // A fixed window visits the Cartesian product of two translations.
      // Prove the shorter stride within one strip even when the DMA walks
      // it last. The larger common stride must separate complete strips.
      uint64_t outer = (uint64_t)window->byte_stride;
      if (!indexed && period > 1 && stride > outer) {
        period = window->count;
        outer = stride;
        stride = (uint64_t)window->byte_stride;
      }
      if (outer_stride && outer_stride != outer) {
        return false;
      }
      outer_stride = outer;
    } else if (writing && period != phase->transfers) {
      return false;
    }
    if (count == 1 && !window &&
        (phase->transfers == 1 ||
         phase->byte_stride >= endpoint->byte_length.facts.range_hi)) {
      return true;
    }
    if (phase->capture_count || phase->base_byte_offset < 0 ||
        phase->byte_stride < 0 || endpoint->byte_origin_value_id != root ||
        !iree_any_bit_set(endpoint->flags,
                          LOOM_MOVEMENT_ENDPOINT_STATIC_LENGTH)) {
      return false;
    }
    // Replaying the same input leaves its footprint unchanged.
    if (!writing && !stride) {
      period = 1;
    }
    const uint64_t begin = (uint64_t)phase->base_byte_offset;
    // Overlapping readers can use their entire width. A neighboring write
    // may need the finer strip inside a strided record.
    uint64_t strip_limit = UINT64_MAX;
    if (begin < end) {
      strip_limit = cover.period;
    } else if (i + 1 < count &&
               (writing || rows[i + 1].worker->transport.output)) {
      const loom_pipeline_transport_phase_t* next = rows[i + 1].phase;
      strip_limit = (uint64_t)next->base_byte_offset - begin;
    }
    const uint64_t record_end = begin + endpoint->static_byte_length;
    uint64_t limit = 0;
    loom_storage_geometry_band_t band;
    if (!iree_checked_mul_u64(period - 1, stride, &limit) ||
        !iree_checked_add_u64(limit, record_end, &limit)) {
      return false;
    }
    if (separate_visits) {
      period = 1;
      limit = record_end;
    }
    if (indexed && indexed->displacement.width) {
      // Reserve every possible device-selected displacement.
      if (indexed->minimum < 0 ||
          (writing && phase->period > 1 &&
           phase->byte_stride < endpoint->static_byte_length) ||
          !iree_checked_add_u64(limit, (uint64_t)indexed->maximum, &limit)) {
        return false;
      }
      band = (loom_storage_geometry_band_t){.width = limit - begin};
    } else if (!loom_pipeline_record_band(module, &rows[i], period, stride,
                                          strip_limit, &band)) {
      if (writing) {
        return false;
      }
      // Even overlapping reads of one record fit inside this envelope.
      band = (loom_storage_geometry_band_t){.width = limit - begin};
    }
    if (begin >= end) {
      origin = begin;
      cover = band;
      written = 0;
    } else {
      loom_storage_geometry_band_t prior = cover;
      if (!writing) {
        prior.width = written;
      }
      if (loom_storage_geometry_band_append(&prior, begin - origin, band)) {
        cover.width = iree_max(cover.width, prior.width);
      } else if (writing || written) {
        return false;
      } else {
        // Read-only envelopes with different pitches have no common gap.
        cover = (loom_storage_geometry_band_t){.width = iree_max(end, limit) -
                                                        origin};
      }
    }
    if (writing) {
      written = cover.width;
    }
    end = iree_max(end, limit);
  }
  return !outer_stride || end - first <= outer_stride;
}

// Split at exactly the boundaries where all earlier claims precede all
// later claims in both lifetime orders. A concurrent outer claim bridges
// the boundary even if its immediate neighbors are ordered. Inside a
// group the spatial proof conservatively treats every pair as concurrent.
static void loom_pipeline_prove_output_identity(
    const loom_module_t* module, loom_pipeline_output_identity_t* rows,
    loom_pipeline_observations_t* bounds, iree_host_size_t count,
    loom_pipeline_record_step_t step) {
  iree_host_size_t least_observer = IREE_HOST_SIZE_MAX;
  iree_host_size_t least_claim = IREE_HOST_SIZE_MAX;
  if (bounds) {
    for (iree_host_size_t i = count; i-- > 0;) {
      const iree_host_size_t order = bounds[i].order->concurrent_preorder;
      least_observer = iree_min(least_observer, bounds[i].minimum);
      if (least_observer <= order) {
        rows[i].worker->transport.destination_exclusive = false;
      }
      // Reuse the consumed observer bound for the claim suffix.
      least_claim = iree_min(least_claim, order);
      bounds[i].minimum = least_claim;
    }
  }
  // In an ordered graph every construction owner is below the root,
  // so a zero maximum denotes an empty prefix.
  iree_host_size_t greatest_observer = 0;
  iree_host_size_t greatest_claim = 0;
  for (iree_host_size_t first = 0; first < count;) {
    iree_host_size_t end = count;
    if (bounds) {
      step = (loom_pipeline_record_step_t){
          .stride = rows[first].space ? 0 : rows[first].phase->byte_stride};
      end = first;
      do {
        loom_pipeline_extend_record_step(&step, &rows[end]);
        const iree_host_size_t order = bounds[end].order->concurrent_preorder;
        greatest_observer = iree_max(greatest_observer, bounds[end].maximum);
        if (greatest_observer >= order) {
          rows[end].worker->transport.destination_exclusive = false;
        }
        greatest_claim = iree_max(greatest_claim, order);
        ++end;
      } while (end < count && greatest_claim >= bounds[end].minimum);
      if (!rows[first].space) {
        loom_pipeline_sort_output_identities(NULL, rows + first, end - first);
      }
    }
    if (rows[first].contested ||
        (!rows[first].space && !loom_pipeline_output_records_disjoint(
                                   module, rows + first, end - first, step))) {
      for (iree_host_size_t i = first; i < end; ++i) {
        rows[i].worker->transport.destination_exclusive = false;
      }
    }
    first = end;
  }
}

static loom_memory_space_mask_t loom_pipeline_reachable_spaces(
    const loom_memory_space_mask_t* conflicts,
    loom_memory_space_mask_t spaces) {
  loom_memory_space_mask_t reachable = 0;
  for (; spaces; spaces &= spaces - 1) {
    reachable |= conflicts[iree_math_count_trailing_zeros_u32(spaces)];
  }
  return reachable;
}

iree_status_t loom_pipeline_prove_transport_access(
    loom_storage_access_scope_t* storage_access,
    const loom_pipeline_invocations_t* invocations,
    loom_pipeline_worker_t* workers, iree_host_size_t worker_count) {
  const bool ordered = invocations && invocations->lifetimes.has_serial;
  iree_host_size_t identity_count = 0;
  bool forwards_inputs = false;
  const loom_memory_space_mask_t source_spaces =
      loom_pipeline_transport_access_demand(workers, worker_count, ordered,
                                            &identity_count, &forwards_inputs);
  if (!source_spaces && !identity_count) {
    return iree_ok_status();
  }
  iree_arena_allocator_t* arena = storage_access->arena;
  loom_pipeline_outputs_t outputs = {.invocations = invocations,
                                     .workers = workers};
  if (ordered && identity_count) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, identity_count, sizeof(*outputs.observations),
        (void**)&outputs.observations));
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, identity_count,
                                                 sizeof(*outputs.identities),
                                                 (void**)&outputs.identities));
  const loom_storage_access_function_t** accesses = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, worker_count, sizeof(*accesses), (void**)&accesses));
  const iree_host_size_t space_count = iree_math_count_ones_u32(source_spaces);
  iree_host_size_t capacity = 0;
  for (iree_host_size_t i = 0; i < worker_count; ++i) {
    loom_pipeline_worker_t* worker = &workers[i];
    loom_local_value_domain_restore(worker->value_domain);
    if (identity_count) {
      loom_pipeline_claim_records(&outputs, worker);
    }
    iree_status_t status = loom_storage_access_require_function(
        storage_access, worker->function, worker->value_domain, &accesses[i]);
    loom_local_value_domain_release(worker->value_domain);
    IREE_RETURN_IF_ERROR(status);
    if (!source_spaces) {
      continue;
    }
    if (accesses[i]->unbounded_write_spaces) {
      capacity += space_count;
    }
    for (const loom_storage_access_use_t* use = accesses[i]->uses; use;
         use = use->next_in_function) {
      if (iree_any_bit_set(
              loom_storage_access_use_effects(use),
              LOOM_STORAGE_ACCESS_WRITE | LOOM_STORAGE_ACCESS_ESCAPE)) {
        capacity += 1 + space_count;
      }
    }
  }
  loom_pipeline_sort_output_identities(ordered ? &outputs : NULL,
                                       outputs.identities, outputs.count);
  if (ordered) {
    for (iree_host_size_t i = 0; i < outputs.count; ++i) {
      outputs.observations[i] = (loom_pipeline_observations_t){
          .order = loom_pipeline_output_order(&outputs, &outputs.identities[i]),
          .minimum = IREE_HOST_SIZE_MAX};
    }
  }
  loom_pipeline_modifiers_t modifiers = {0};
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, capacity, sizeof(*modifiers.rows), (void**)&modifiers.rows));
  loom_memory_space_mask_t conflicts[LOOM_VALUE_FACT_MEMORY_SPACE_COUNT_] = {0};
  for (uint32_t i = 0; i < LOOM_VALUE_FACT_MEMORY_SPACE_COUNT_; ++i) {
    for (uint32_t j = 0; j < LOOM_VALUE_FACT_MEMORY_SPACE_COUNT_; ++j) {
      if (((source_spaces | outputs.spaces) & (1u << j)) &&
          !loom_view_memory_spaces_are_disjoint(i, j)) {
        conflicts[i] |= 1u << j;
      }
    }
  }
  const loom_memory_space_mask_t immutable_spaces =
      1u << LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT;
  loom_memory_space_mask_t concurrent_unscoped = 0;
  for (iree_host_size_t i = 0; i < worker_count; ++i) {
    const loom_pipeline_lifetime_ancestry_t writer =
        loom_pipeline_worker_ancestry(invocations, i);
    const loom_storage_access_function_t* access = accesses[i];
    const loom_memory_space_mask_t hidden_conflicts =
        loom_pipeline_reachable_spaces(conflicts,
                                       access->unbounded_write_spaces);
    // An opaque call can reach a hidden mutable reference in these spaces.
    // Explicit writes remain conservative even when the root is constant.
    loom_pipeline_add_partition_modifiers(
        &modifiers, LOOM_VALUE_FACT_ALIAS_SCOPE_ID_NONE,
        hidden_conflicts & source_spaces & ~immutable_spaces, writer);
    loom_memory_space_mask_t unscoped =
        (access->unbounded_read_spaces & ~immutable_spaces) |
        access->unbounded_write_spaces;
    outputs.single_root_spaces &=
        ~loom_pipeline_reachable_spaces(conflicts, unscoped);
    const loom_pipeline_transport_t* transport = &workers[i].transport;
    const loom_storage_access_effects_t record_effects =
        !outputs.count || !loom_pipeline_external_phases(transport).count
            ? 0
            : LOOM_STORAGE_ACCESS_ASYNC |
                  (transport->output ? LOOM_STORAGE_ACCESS_WRITE
                                     : LOOM_STORAGE_ACCESS_READ);
    for (const loom_storage_access_use_t* use = access->uses; use;
         use = use->next_in_function) {
      const loom_storage_access_effects_t effects =
          loom_storage_access_use_effects(use);
      if (!iree_any_bit_set(effects, LOOM_STORAGE_ACCESS_WRITE |
                                         LOOM_STORAGE_ACCESS_ESCAPE) &&
          !(outputs.count &&
            iree_any_bit_set(effects, LOOM_STORAGE_ACCESS_READ))) {
        continue;
      }
      const loom_pipeline_storage_reference_t reference =
          loom_pipeline_storage_reference_from_facts(workers[i].facts,
                                                     use->value_id);
      if (outputs.count) {
        loom_pipeline_observe_output(
            &outputs, writer, effects, record_effects, reference,
            conflicts[reference.memory_space], &unscoped);
      }
      if (source_spaces && effects != record_effects &&
          loom_pipeline_storage_reference_may_modify(effects, &reference)) {
        loom_pipeline_add_modifier(&modifiers, reference.root_value_id, writer);
        loom_pipeline_add_partition_modifiers(
            &modifiers, reference.alias_scope_id,
            conflicts[reference.memory_space] & source_spaces, writer);
      }
    }
    if (outputs.observations) {
      loom_memory_space_mask_t reachable =
          loom_pipeline_reachable_spaces(conflicts, unscoped) & outputs.spaces;
      for (; reachable; reachable &= reachable - 1) {
        const uint32_t space = iree_math_count_trailing_zeros_u32(reachable);
        loom_pipeline_contest_output(
            &outputs, loom_pipeline_output_space_key(space), writer);
      }
    } else {
      concurrent_unscoped |= unscoped;
    }
  }
  for (iree_host_size_t first = 0; first < outputs.count;) {
    loom_pipeline_output_identity_t* row = &outputs.identities[first];
    const uint64_t key = loom_pipeline_output_key(row);
    iree_host_size_t end = first;
    bool has_output = false;
    loom_pipeline_record_step_t step = {
        .stride = ordered || row->space ? 0 : row->phase->byte_stride};
    do {
      loom_pipeline_extend_record_step(&step, &outputs.identities[end]);
      has_output |= outputs.identities[end].worker->transport.output != NULL;
      ++end;
    } while (end < outputs.count &&
             loom_pipeline_output_key(&outputs.identities[end]) == key);
    if (has_output &&
        !(row->space && (outputs.single_root_spaces & (1u << row->id)))) {
      loom_pipeline_prove_output_identity(
          storage_access->module, row,
          ordered ? &outputs.observations[first] : NULL, end - first, step);
    }
    first = end;
  }
  const loom_memory_space_mask_t contested_spaces =
      loom_pipeline_reachable_spaces(conflicts, concurrent_unscoped) &
      ~outputs.single_root_spaces;
  // An exclusive destination cannot invalidate any concurrent source. Only
  // unproven publications enter the whole-root modification index.
  if (contested_spaces || (outputs.count && source_spaces)) {
    for (iree_host_size_t i = 0; i < worker_count; ++i) {
      loom_pipeline_worker_t* worker = &workers[i];
      if (!worker->transport.output) {
        continue;
      }
      const loom_pipeline_transport_phase_t* output = worker->transport.output;
      const bool exclusive = worker->transport.destination_exclusive;
      for (uint32_t j = 0; j < output->piece_count; ++j) {
        const loom_movement_endpoint_t* dest =
            &output[j].transfer->request.dest;
        if (exclusive && !(contested_spaces & (1u << dest->memory_space))) {
          continue;
        }
        worker->transport.destination_exclusive = false;
        if (source_spaces) {
          const loom_pipeline_lifetime_ancestry_t writer =
              loom_pipeline_worker_ancestry(invocations, i);
          loom_pipeline_add_modifier(&modifiers, dest->root_value_id, writer);
          loom_pipeline_add_partition_modifiers(
              &modifiers, dest->alias_scope_id,
              conflicts[dest->memory_space] & source_spaces, writer);
        }
      }
    }
  }
  loom_pipeline_index_modifiers(&modifiers);
  for (iree_host_size_t i = 0; i < worker_count; ++i) {
    loom_pipeline_worker_t* worker = &workers[i];
    if (!worker->transport.output && worker->transport.stream_count &&
        (worker->graph->has_cycles || worker->transport.indexed ||
         (forwards_inputs &&
          loom_pipeline_transport_single_phase(&worker->transport)))) {
      loom_local_value_domain_restore(worker->value_domain);
      worker->transport.sources_stable = loom_pipeline_worker_sources_stable(
          worker, &modifiers, loom_pipeline_worker_ancestry(invocations, i));
      loom_local_value_domain_release(worker->value_domain);
    }
  }
  return iree_ok_status();
}
