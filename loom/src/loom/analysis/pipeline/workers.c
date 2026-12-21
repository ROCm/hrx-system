// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/analysis/pipeline/workers.h"

#include <stdlib.h>

#include "loom/analysis/storage_access.h"
#include "loom/analysis/symbolic_projection.h"
#include "loom/analysis/view_regions.h"
#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ir/structural_hash.h"
#include "loom/ops/channel/ops.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/pipeline/ops.h"
#include "loom/ops/type_registry.h"
#include "loom/ops/view/ops.h"
#include "loom/target/facts.h"
#include "loom/util/fact_cfg.h"
#include "loom/util/fact_extensions.h"

static iree_status_t loom_pipeline_workers_reject(
    const loom_op_t* op, iree_string_view_t requirement,
    iree_diagnostic_emitter_t diagnostic_emitter) {
  const loom_diagnostic_param_t params[] = {loom_param_string(requirement)};
  const loom_diagnostic_emission_t emission = {
      .op = op,
      .error = LOOM_ERR_LOWERING_066,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params),
  };
  return iree_diagnostic_emit(diagnostic_emitter, &emission);
}

// Structural counts describe one execution of the transport body. A captured
// loop multiplies the whole body at invocation time.
static uint64_t loom_pipeline_transport_block_visits(
    const loom_pipeline_worker_t* worker, uint16_t block) {
  const uint64_t* counts = loom_pipeline_worker_exact_counts(worker);
  return counts ? counts[block] : 1;
}

// Retains complete channel-copy ownership without assigning a physical
// transport. This recognizes the semantic family from one source obligation to
// one or more independently publishing destinations. Anything outside that
// family remains ordinary instruction-executing channel use.
static iree_status_t loom_pipeline_transport_cohorts(
    loom_module_t* module, iree_arena_allocator_t* arena,
    const loom_value_fact_cfg_region_t* structure,
    const loom_pipeline_worker_t* worker,
    const loom_pipeline_transport_step_t* steps, iree_host_size_t step_count,
    const loom_pipeline_transport_cohort_t** out_cohorts,
    iree_host_size_t* out_cohort_count,
    const loom_pipeline_transport_copy_t** out_copies,
    iree_host_size_t* out_copy_count, bool* out_serial_records) {
  *out_cohorts = NULL;
  *out_cohort_count = 0;
  *out_copies = NULL;
  *out_copy_count = 0;
  *out_serial_records = true;
  const loom_channel_plan_t* plan = &worker->channels;
  if (!plan->action_count) {
    return iree_ok_status();
  }
  loom_pipeline_transport_cohort_t* cohorts;
  loom_pipeline_transport_destination_t* destinations;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, plan->action_count, sizeof(*cohorts), (void**)&cohorts));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, plan->action_count, sizeof(*destinations), (void**)&destinations));
  uint32_t* cohort_indices;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, plan->value_count,
                                                 sizeof(*cohort_indices),
                                                 (void**)&cohort_indices));
  iree_host_size_t cohort_count = 0;
  uint32_t admission_sequence = 0;
  bool consumed_since_admission = false;
  for (iree_host_size_t i = 0; i < step_count; ++i) {
    const loom_channel_plan_action_t* action = steps[i].source.channel;
    const loom_op_t* op = action->op;
    if (action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE ||
        action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_ACCEPT) {
      admission_sequence += consumed_since_admission;
      consumed_since_admission = false;
      if (action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE &&
          !loom_value_has_no_uses(
              loom_module_value(module, loom_channel_acquire_view(op)))) {
        return iree_ok_status();
      }
      const loom_value_id_t read = loom_op_const_results(op)[0];
      cohort_indices[loom_local_value_domain_ordinal(
          plan->value_domain, read)] = (uint32_t)cohort_count;
      const uint64_t admissions = loom_pipeline_transport_block_visits(
          worker, op->parent_block->region_index);
      if (!admissions) {
        return iree_ok_status();
      }
      cohorts[cohort_count++] = (loom_pipeline_transport_cohort_t){
          .admission = action,
          .admissions = admissions,
          .admission_scope = loom_cfg_loop_nest_innermost(
              &structure->loops, op->parent_block->region_index),
          .copy_scope = LOOM_CFG_LOOP_NEST_NONE,
          .admission_sequence = admission_sequence};
    } else if (action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE) {
      if (!loom_value_has_no_uses(
              loom_module_value(module, loom_channel_reserve_view(op)))) {
        return iree_ok_status();
      }
    } else if (action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_COPY ||
               action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_RELEASE) {
      consumed_since_admission = true;
    } else if (action->kind != LOOM_CHANNEL_PLAN_ACTION_KIND_FANOUT) {
      return iree_ok_status();
    }
  }
  // Membership owns forwarding through CFG arguments and nested fanouts.
  // A common source site alone does not establish one dynamic record: copies
  // must stay in its admission scope or in nested replay loops, with final
  // release back in that same admission scope.
  uint32_t admitted_records = 0;
  for (iree_host_size_t i = 0; i < step_count; ++i) {
    const loom_channel_plan_action_t* action = steps[i].source.channel;
    const loom_op_t* op = action->op;
    if (action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE ||
        action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_ACCEPT) {
      ++admitted_records;
    }
    const bool release = action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_RELEASE;
    if (!release && action->kind != LOOM_CHANNEL_PLAN_ACTION_KIND_COPY) {
      continue;
    }
    const loom_value_id_t source_admission = loom_channel_plan_admission(
        plan,
        release ? loom_channel_release_read(op) : loom_channel_copy_source(op));
    if (source_admission == LOOM_VALUE_ID_INVALID) {
      return iree_ok_status();
    }
    const uint32_t index = cohort_indices[loom_local_value_domain_ordinal(
        plan->value_domain, source_admission)];
    // A later admission cannot be moved past an earlier record's final copy.
    // Retain that ordering fact while the owning traversal sees both actions.
    *out_serial_records &= index + 1 == admitted_records;
    loom_pipeline_transport_cohort_t* cohort = &cohorts[index];
    const uint16_t block = op->parent_block->region_index;
    const uint16_t admission_loop = cohort->admission_scope;
    const uint16_t operation_loop =
        loom_cfg_loop_nest_innermost(&structure->loops, block);
    const uint64_t executions =
        loom_pipeline_transport_block_visits(worker, block);
    if (release) {
      if (cohort->release || admission_loop != operation_loop ||
          executions != cohort->admissions) {
        return iree_ok_status();
      }
      cohort->release = op;
      continue;
    }
    if (executions < cohort->admissions || executions % cohort->admissions ||
        (admission_loop != LOOM_CFG_LOOP_NEST_NONE &&
         !loom_cfg_loop_nest_contains(&structure->loops, admission_loop,
                                      block))) {
      return iree_ok_status();
    }
    const loom_value_id_t destination_admission =
        loom_channel_plan_admission(plan, loom_channel_copy_destination(op));
    if (destination_admission == LOOM_VALUE_ID_INVALID) {
      return iree_ok_status();
    }
    const loom_op_t* reservation =
        loom_value_def_op(loom_module_value(module, destination_admission));
    if (loom_cfg_loop_nest_innermost(&structure->loops,
                                     reservation->parent_block->region_index) !=
        operation_loop) {
      return iree_ok_status();
    }
    if (!cohort->destination_count) {
      cohort->transfers = executions;
      cohort->copy_scope = operation_loop;
    } else if (cohort->transfers != executions ||
               cohort->copy_scope != operation_loop) {
      cohort->transfers = 0;
    }
    ++cohort->destination_count;
  }
  iree_host_size_t destination_count = 0;
  for (iree_host_size_t i = 0; i < cohort_count; ++i) {
    if (!cohorts[i].destination_count ||
        (cohorts[i].transfers != cohorts[i].admissions &&
         !cohorts[i].release)) {
      return iree_ok_status();
    }
    cohorts[i].destinations = &destinations[destination_count];
    destination_count += cohorts[i].destination_count;
    cohorts[i].destination_count = 0;
  }
  loom_pipeline_transport_copy_t* copies;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, destination_count, sizeof(*copies), (void**)&copies));
  iree_host_size_t copy_count = 0;
  for (iree_host_size_t i = 0; i < step_count; ++i) {
    const loom_channel_plan_action_t* action = steps[i].source.channel;
    const loom_op_t* copy = action->op;
    if (action->kind != LOOM_CHANNEL_PLAN_ACTION_KIND_COPY) {
      continue;
    }
    const loom_value_id_t source_admission =
        loom_channel_plan_admission(plan, loom_channel_copy_source(copy));
    const loom_value_id_t destination_admission =
        loom_channel_plan_admission(plan, loom_channel_copy_destination(copy));
    const uint32_t index = cohort_indices[loom_local_value_domain_ordinal(
        plan->value_domain, source_admission)];
    loom_pipeline_transport_cohort_t* cohort = &cohorts[index];
    const iree_host_size_t destination_index =
        (cohort->destinations - destinations) + cohort->destination_count++;
    destinations[destination_index] = (loom_pipeline_transport_destination_t){
        .reservation =
            loom_value_def_op(loom_module_value(module, destination_admission)),
        .copy = copy,
        .channel = action->destination_channel};
    const uint16_t block = copy->parent_block->region_index;
    copies[copy_count++] = (loom_pipeline_transport_copy_t){
        .source = cohort,
        .destination = &destinations[destination_index],
        .executions = loom_pipeline_transport_block_visits(worker, block),
        .scope = loom_cfg_loop_nest_innermost(&structure->loops, block)};
  }
  *out_cohorts = cohorts;
  *out_cohort_count = cohort_count;
  *out_copies = copies;
  *out_copy_count = copy_count;
  return iree_ok_status();
}

static int loom_pipeline_transport_compare_channels(const void* lhs,
                                                    const void* rhs) {
  const uintptr_t a = (uintptr_t)*(const loom_channel_identity_t* const*)lhs;
  const uintptr_t b = (uintptr_t)*(const loom_channel_identity_t* const*)rhs;
  return (a > b) - (a < b);
}

// Group adjacent admissions by source lifetime. The ordered copy table retains
// visits independently; uniform replay is admitted only when the whole batch
// has one common destination order and copy scope.
static iree_status_t loom_pipeline_transport_batches(
    iree_arena_allocator_t* arena,
    const loom_pipeline_transport_cohort_t* cohorts,
    iree_host_size_t cohort_count, const loom_pipeline_transport_copy_t* copies,
    iree_host_size_t copy_count,
    const loom_pipeline_transport_batch_t** out_batches,
    iree_host_size_t* out_count) {
  loom_pipeline_transport_batch_t* batches;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, cohort_count, sizeof(*batches), (void**)&batches));
  iree_host_size_t count = 0;
  for (iree_host_size_t i = 0; i < cohort_count; ++i) {
    const loom_pipeline_transport_cohort_t* record = &cohorts[i];
    bool append = count != 0;
    if (append) {
      const loom_pipeline_transport_cohort_t* first =
          batches[count - 1].records;
      append = first->admission->channel == record->admission->channel &&
               first->admissions == record->admissions &&
               first->admission_scope == record->admission_scope &&
               first->admission_sequence == record->admission_sequence &&
               (first->release != NULL) == (record->release != NULL);
      // Without a retained obligation, each copy itself releases its source.
      // Such records coalesce only with the same one-pass destinations.
      if (append && !first->release) {
        append = first->transfers == record->transfers &&
                 first->copy_scope == record->copy_scope &&
                 first->destination_count == record->destination_count;
        for (iree_host_size_t j = 0; append && j < first->destination_count;
             ++j) {
          append =
              first->destinations[j].channel == record->destinations[j].channel;
        }
      }
    }
    if (append) {
      ++batches[count - 1].record_count;
    } else {
      batches[count++] = (loom_pipeline_transport_batch_t){
          .records = record,
          .record_count = 1,
          .replays = record->transfers / record->admissions};
    }
  }
  iree_host_size_t copy_index = 0;
  iree_host_size_t maximum_destinations = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    maximum_destinations =
        iree_max(maximum_destinations, batches[i].records->destination_count);
  }
  const loom_channel_identity_t** destinations;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, maximum_destinations,
                                                 sizeof(*destinations),
                                                 (void**)&destinations));
  for (iree_host_size_t i = 0; i < count; ++i) {
    loom_pipeline_transport_batch_t* batch = &batches[i];
    const loom_pipeline_transport_cohort_t* first = batch->records;
    batch->copies = &copies[copy_index];
    const loom_pipeline_transport_cohort_t* previous = first;
    while (copy_index < copy_count && copies[copy_index].source >= first &&
           copies[copy_index].source < first + batch->record_count) {
      if (copies[copy_index].source < previous) {
        batch->replays = 0;
      }
      previous = copies[copy_index++].source;
      ++batch->copy_count;
    }
    for (iree_host_size_t j = 0; batch->replays && j < batch->record_count;
         ++j) {
      const loom_pipeline_transport_cohort_t* record = &batch->records[j];
      if (record->transfers != first->transfers ||
          record->copy_scope != first->copy_scope ||
          record->destination_count != first->destination_count) {
        batch->replays = 0;
        break;
      }
      for (iree_host_size_t k = 0; k < first->destination_count; ++k) {
        if (first->destinations[k].channel != record->destinations[k].channel) {
          batch->replays = 0;
          break;
        }
      }
    }
    if (batch->replays && first->destination_count > 1) {
      for (iree_host_size_t j = 0; j < first->destination_count; ++j) {
        destinations[j] = first->destinations[j].channel;
      }
      qsort(destinations, first->destination_count, sizeof(*destinations),
            loom_pipeline_transport_compare_channels);
      for (iree_host_size_t j = 1; j < first->destination_count; ++j) {
        if (destinations[j] == destinations[j - 1]) {
          batch->replays = 0;
          break;
        }
      }
    }
  }
  // Interleaved source lifetimes require a transport that can retain more
  // than one batch at a time. They remain ordinary instruction execution.
  if (copy_index != copy_count) {
    *out_batches = NULL;
    *out_count = 0;
    return iree_ok_status();
  }
  *out_batches = batches;
  *out_count = count;
  return iree_ok_status();
}

// Retains the cycle containing all independently reclaimed source records.
// The common loop only moves outward while visiting admissions, so the work is
// linear in the admitted sites and loop depth. Fixed destination streams need
// no additional representation beyond their existing uniform batches.
static iree_status_t loom_pipeline_transport_copy_stream(
    const loom_cfg_loop_nest_t* loops, const uint64_t* trip_counts,
    const loom_pipeline_transport_cohort_t* cohorts, iree_host_size_t count,
    const loom_pipeline_transport_copy_t* copies, iree_host_size_t copy_count,
    bool nonuniform_copies, iree_arena_allocator_t* arena,
    const loom_pipeline_transport_copy_stream_t** out_stream) {
  const loom_pipeline_transport_cohort_t* first = cohorts;
  uint16_t scope = first->admission_scope;
  bool varying = nonuniform_copies;
  for (iree_host_size_t i = 0; i < count; ++i) {
    const loom_pipeline_transport_cohort_t* record = &cohorts[i];
    if (record->admission->channel != first->admission->channel ||
        record->admission->kind != LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE ||
        record->release || record->transfers != record->admissions ||
        record->copy_scope != record->admission_scope) {
      return iree_ok_status();
    }
    while (
        scope != LOOM_CFG_LOOP_NEST_NONE &&
        !loom_cfg_loop_nest_contains(
            loops, scope, record->admission->op->parent_block->region_index)) {
      scope = loops->loops[scope].parent_loop_index;
    }
    varying |= record->destination_count != first->destination_count;
    for (iree_host_size_t j = 0; !varying && j < record->destination_count;
         ++j) {
      varying |=
          record->destinations[j].channel != first->destinations[j].channel;
    }
  }
  if (!varying) {
    return iree_ok_status();
  }
  uint64_t repetitions = 1;
  for (uint16_t loop = scope; loop != LOOM_CFG_LOOP_NEST_NONE;
       loop = loops->loops[loop].parent_loop_index) {
    repetitions *= trip_counts[loop];
  }
  uint64_t records = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    const uint64_t contribution = cohorts[i].admissions / repetitions;
    if (contribution > UINT64_MAX - records) {
      return iree_ok_status();
    }
    records += contribution;
  }
  loom_pipeline_transport_copy_stream_t* stream;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, sizeof(*stream), (void**)&stream));
  *stream = (loom_pipeline_transport_copy_stream_t){
      .source = first->admission->channel,
      .copies = copies,
      .copy_count = copy_count,
      .records = records,
      .repetitions = repetitions,
      .scope = scope};
  *out_stream = stream;
  return iree_ok_status();
}

static uint64_t loom_pipeline_transport_prefix_cycles(
    const loom_cfg_loop_nest_t* loops,
    const loom_pipeline_transport_batch_t* batches, iree_host_size_t count) {
  if (count < 2) {
    return 0;
  }
  const loom_pipeline_transport_cohort_t* first = batches[0].records;
  const loom_pipeline_transport_cohort_t* bulk = batches[count - 1].records;
  for (iree_host_size_t i = 0; i < count; ++i) {
    const loom_pipeline_transport_cohort_t* cohort = batches[i].records;
    if (batches[i].record_count != 1 || batches[i].replays != 1 ||
        !loom_channel_acquire_isa(cohort->admission->op) || cohort->release ||
        cohort->copy_scope != cohort->admission_scope ||
        (i + 1 < count && (cohort->admission_scope != first->admission_scope ||
                           cohort->admissions != first->admissions))) {
      return 0;
    }
  }
  if (bulk->admissions % first->admissions ||
      (first->admission_scope != LOOM_CFG_LOOP_NEST_NONE &&
       !loom_cfg_loop_nest_contains(
           loops, first->admission_scope,
           bulk->admission->op->parent_block->region_index))) {
    return 0;
  }
  return first->admissions;
}

// Retains inclusive copy spans in the CFG owner's child-before-parent order.
// Each copy and each natural loop contributes once; no target walks the CFG.
static iree_status_t loom_pipeline_transport_copy_loops(
    const loom_cfg_loop_nest_t* nest, const uint64_t* trip_counts,
    const loom_pipeline_transport_copy_t* copies, iree_host_size_t copy_count,
    iree_arena_allocator_t* arena,
    const loom_pipeline_transport_loop_t** out_loops) {
  loom_pipeline_transport_loop_t* loops;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, nest->loop_count, sizeof(*loops), (void**)&loops));
  for (iree_host_size_t i = 0; i < nest->loop_count; ++i) {
    loops[i] = (loom_pipeline_transport_loop_t){
        .iterations = trip_counts[i],
        .parent = nest->loops[i].parent_loop_index};
  }
  for (iree_host_size_t i = 0; i < copy_count; ++i) {
    if (copies[i].scope == LOOM_CFG_LOOP_NEST_NONE) {
      continue;
    }
    loom_pipeline_transport_loop_t* loop = &loops[copies[i].scope];
    if (!loop->begin) {
      loop->begin = &copies[i];
    }
    loop->end = &copies[i + 1];
  }
  for (iree_host_size_t i = 0; i < nest->loop_count; ++i) {
    const loom_pipeline_transport_loop_t* loop = &loops[i];
    if (!loop->begin || loop->parent == LOOM_CFG_LOOP_NEST_NONE) {
      continue;
    }
    loom_pipeline_transport_loop_t* parent = &loops[loop->parent];
    if (!parent->begin || loop->begin < parent->begin) {
      parent->begin = loop->begin;
    }
    if (!parent->end || loop->end > parent->end) {
      parent->end = loop->end;
    }
  }
  *out_loops = loops;
  return iree_ok_status();
}

// A repeated loop crossing a batch boundary cannot be represented by executing
// all visits to one batch before the next. Copy spans and batch ownership are
// already structural facts; no dynamic visits or source control are traversed.
static bool loom_pipeline_transport_batches_in_order(
    const loom_pipeline_transport_batch_t* batches, iree_host_size_t count,
    const loom_pipeline_transport_loop_t* loops, iree_host_size_t loop_count) {
  if (count < 2) {
    return true;
  }
  for (iree_host_size_t i = 0; i < loop_count; ++i) {
    const loom_pipeline_transport_loop_t* loop = &loops[i];
    if (!loop->begin || loop->iterations < 2) {
      continue;
    }
    // Batches partition the copy table in increasing structural order.
    iree_host_size_t begin = 0, end = count;
    while (begin + 1 < end) {
      const iree_host_size_t middle = begin + (end - begin) / 2;
      if (batches[middle].copies <= loop->begin) {
        begin = middle;
      } else {
        end = middle;
      }
    }
    const loom_pipeline_transport_batch_t* first = &batches[begin];
    if (loop->end > first->copies + first->copy_count) {
      return false;
    }
  }
  return true;
}

static iree_status_t loom_pipeline_transport_cursor_initialize(
    const loom_pipeline_transport_t* transport,
    const loom_pipeline_transport_copy_t* copies, iree_host_size_t copy_count,
    uint16_t scope, iree_arena_allocator_t* arena,
    loom_pipeline_transport_copy_cursor_t* out_cursor) {
  *out_cursor =
      (loom_pipeline_transport_copy_cursor_t){.next = copies,
                                              .end = copies + copy_count,
                                              .loops = transport->copy_loops,
                                              .scope = scope};
  if (transport->copy_loop_count) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, transport->copy_loop_count, sizeof(*out_cursor->remaining),
        (void**)&out_cursor->remaining));
    for (iree_host_size_t i = 0; i < transport->copy_loop_count; ++i) {
      out_cursor->remaining[i] = transport->copy_loops[i].iterations;
    }
  }
  return iree_ok_status();
}

iree_status_t loom_pipeline_transport_copy_cursor_initialize(
    const loom_pipeline_transport_t* transport,
    const loom_pipeline_transport_batch_t* batch, iree_arena_allocator_t* arena,
    loom_pipeline_transport_copy_cursor_t* out_cursor) {
  return loom_pipeline_transport_cursor_initialize(
      transport, batch->copies, batch->copy_count,
      batch->records->admission_scope, arena, out_cursor);
}

iree_status_t loom_pipeline_transport_stream_cursor_initialize(
    const loom_pipeline_transport_t* transport, iree_arena_allocator_t* arena,
    loom_pipeline_transport_copy_cursor_t* out_cursor) {
  const loom_pipeline_transport_copy_stream_t* stream = transport->copy_stream;
  return loom_pipeline_transport_cursor_initialize(
      transport, stream->copies, stream->copy_count, stream->scope, arena,
      out_cursor);
}

const loom_pipeline_transport_copy_t* loom_pipeline_transport_copy_cursor_next(
    loom_pipeline_transport_copy_cursor_t* cursor) {
  const loom_pipeline_transport_copy_t* copy = cursor->next;
  if (copy == cursor->end) {
    return NULL;
  }
  cursor->next = copy + 1;
  for (uint16_t scope = copy->scope; scope != cursor->scope;
       scope = cursor->loops[scope].parent) {
    const loom_pipeline_transport_loop_t* loop = &cursor->loops[scope];
    if (copy + 1 != loop->end) {
      break;
    }
    if (--cursor->remaining[scope]) {
      cursor->next = loop->begin;
      break;
    }
    cursor->remaining[scope] = loop->iterations;
  }
  return copy;
}

typedef struct loom_pipeline_address_axis_t {
  // Number of consecutive transfers at each coordinate.
  uint64_t interval;
  // Coordinates before wrapping, or zero for a captured linear prefix.
  uint64_t count;
  // Bytes advanced per coordinate.
  int64_t stride;
} loom_pipeline_address_axis_t;

// An induction step can advance the quotient on every record or divide
// the quotient interval exactly. A complete remainder cycle then wraps
// after a known number of those steps.
static bool loom_pipeline_transport_axis(const loom_pipeline_worker_t* worker,
                                         loom_value_id_t induction,
                                         const loom_symbolic_term_t* term,
                                         int64_t initial, int64_t increment,
                                         uint64_t span, int64_t* base,
                                         loom_pipeline_address_axis_t* axis) {
  *axis = (loom_pipeline_address_axis_t){
      .interval = 1, .count = worker->channel_repeat ? 0 : span};
  if (term->value_id != induction) {
    loom_symbolic_expr_summary_t summary;
    if (!loom_symbolic_expr_context_try_lookup_summary(
            worker->asynchronous->movement.view_regions.expression_context,
            term->value_id, &summary) ||
        !summary.projection || summary.projection->value_id != induction) {
      return false;
    }
    const loom_symbolic_projection_t* projection = summary.projection;
    if (!iree_checked_mul_i64(projection->scale, initial, &initial) ||
        !iree_checked_add_i64(initial, projection->offset, &initial) ||
        !iree_checked_mul_i64(projection->scale, increment, &increment) ||
        increment < 0) {
      return false;
    }
    if (increment % projection->divisor) {
      if (worker->channel_repeat || projection->divisor % increment ||
          initial % projection->divisor >= increment) {
        return false;
      }
      axis->interval = (uint64_t)(projection->divisor / increment);
      if (span % axis->interval) {
        return false;
      }
      span /= axis->interval;
      axis->count = span;
      increment = 1;
    } else {
      increment /= projection->divisor;
    }
    initial /= projection->divisor;
    if (projection->modulus) {
      initial %= projection->modulus;
      increment %= projection->modulus;
      if (increment &&
          span - 1 >
              (uint64_t)((projection->modulus - 1 - initial) / increment)) {
        if (initial >= increment || projection->modulus % increment) {
          return false;
        }
        const uint64_t period = (uint64_t)(projection->modulus / increment);
        if ((worker->channel_repeat ? worker->channel_repeat->multiple : span) %
            period) {
          return false;
        }
        axis->count = period;
      }
    }
  }
  int64_t displacement;
  return iree_checked_mul_i64(term->coefficient, initial, &displacement) &&
         iree_checked_add_i64(*base, displacement, base) &&
         iree_checked_mul_i64(term->coefficient, increment, &axis->stride);
}

// A fast coordinate visits records within a period. A slow coordinate
// advances its base after one or more whole periods. Split an unwrapped
// linear term at that boundary and fold a contiguous walk back to one axis.
static bool loom_pipeline_transport_recurrence(
    const loom_pipeline_worker_t* worker,
    const loom_value_fact_cfg_region_t* structure, uint16_t scope,
    const loom_symbolic_term_t* const* terms, uint32_t count,
    loom_pipeline_transport_phase_t* phase,
    loom_pipeline_transport_window_t* window) {
  if (scope == LOOM_CFG_LOOP_NEST_NONE ||
      (!worker->channel_repeat &&
       phase->transfers % worker->loop_trip_bounds[scope])) {
    return false;
  }
  const uint64_t span = worker->loop_trip_bounds[scope];
  const loom_value_fact_induction_t* induction = &structure->inductions[scope];
  int64_t initial, increment;
  if (!loom_value_facts_as_exact_i64(
          loom_value_fact_recurrence_operand_facts(worker->facts,
                                                   induction->initial_value),
          &initial) ||
      !loom_value_facts_as_exact_i64(
          loom_value_fact_induction_step_facts(worker->facts, induction),
          &increment)) {
    return false;
  }
  loom_pipeline_address_axis_t axes[2] = {{0}};
  for (uint32_t i = 0; i < count; ++i) {
    loom_pipeline_address_axis_t axis;
    if (!loom_pipeline_transport_axis(worker, induction->value, terms[i],
                                      initial, increment, span,
                                      &phase->base_byte_offset, &axis)) {
      return false;
    }
    if (axis.interval > 1 && axis.count == 1) {
      continue;
    }
    const uint32_t outer = axis.interval > 1;
    if (axes[outer].interval) {
      return false;
    }
    axes[outer] = axis;
  }
  phase->period = axes[0].interval ? axes[0].count : 1;
  phase->byte_stride = axes[0].stride;
  const loom_pipeline_address_axis_t outer = axes[1];
  if (!outer.stride) {
    return true;
  }
  if (!phase->byte_stride) {
    phase->period = 1;
  }
  int64_t advance = outer.stride;
  const uint64_t cycle = outer.interval * outer.count;
  int64_t linear_step;
  if (phase->period == cycle) {
    if (!iree_checked_mul_i64((int64_t)outer.interval, phase->byte_stride,
                              &linear_step) ||
        !iree_checked_add_i64(advance, linear_step, &advance)) {
      return false;
    }
    phase->period = outer.interval;
  }
  if (outer.interval % phase->period) {
    return false;
  }
  if (!advance) {
    return true;
  }
  if (outer.interval == phase->period &&
      iree_checked_mul_i64((int64_t)outer.interval, phase->byte_stride,
                           &linear_step) &&
      linear_step == advance) {
    phase->period = cycle;
    return true;
  }
  *window = (loom_pipeline_transport_window_t){
      .periods = outer.interval / phase->period,
      .count = outer.count,
      .byte_stride = advance};
  return true;
}

// A selected limit can cover the same prefix of every row. The exact
// enclosing induction advances the origin independently of that limit,
// even when the longest prefix fills a whole row.
static bool loom_pipeline_transport_prefix(
    const loom_pipeline_worker_t* worker,
    const loom_value_fact_cfg_region_t* structure, uint16_t selection,
    const loom_symbolic_term_t* const* terms, uint32_t count,
    loom_pipeline_transport_phase_t* phase,
    loom_pipeline_transport_window_t* window) {
  const uint16_t prefix = phase->scope;
  const uint16_t rows = structure->loops.loops[prefix].parent_loop_index;
  if (structure->loops.loop_count !=
      1u + (selection != LOOM_CFG_LOOP_NEST_NONE) + (rows != selection)) {
    return false;
  }
  if (rows == selection) {
    // A wrap derived from the variable induction itself need not reach
    // the last window. Only an exact outer loop visits every row.
    return !count ||
           (loom_pipeline_transport_recurrence(worker, structure, prefix, terms,
                                               count, phase, window) &&
            !window->count);
  }
  if (count != 2 || rows == LOOM_CFG_LOOP_NEST_NONE ||
      structure->loops.loops[rows].parent_loop_index != selection ||
      (worker->variable_trips && worker->variable_trips[rows])) {
    return false;
  }
  const loom_value_id_t induction = structure->inductions[rows].value;
  const uint32_t outer = terms[0]->value_id == induction ? 0 : 1;
  loom_pipeline_transport_phase_t row = {
      .transfers = worker->loop_trip_bounds[rows],
      .base_byte_offset = phase->base_byte_offset};
  if (terms[outer]->value_id != induction ||
      !loom_pipeline_transport_recurrence(worker, structure, rows,
                                          &terms[outer], 1, &row, window)) {
    return false;
  }
  phase->base_byte_offset = row.base_byte_offset;
  if (!loom_pipeline_transport_recurrence(
          worker, structure, prefix, &terms[1 - outer], 1, phase, window) ||
      window->count || phase->period != worker->loop_trip_bounds[prefix]) {
    return false;
  }
  *window = (loom_pipeline_transport_window_t){
      .periods = 1, .count = row.period, .byte_stride = row.byte_stride};
  return true;
}

// Separates the finite recurrence from scalar captures that remain fixed for
// the entire invocation. Capture ordinals survive worker cloning and pruning.
static iree_status_t loom_pipeline_transport_address(
    iree_arena_allocator_t* arena, const loom_pipeline_worker_t* worker,
    const loom_value_fact_cfg_region_t* structure,
    const loom_symbolic_expr_t* offset,
    loom_pipeline_indexed_transport_t* indexed,
    loom_pipeline_transport_phase_t* phase, bool* out_valid) {
  *out_valid = false;
  if (!loom_symbolic_expr_is_linear(offset)) {
    return iree_ok_status();
  }
  const loom_module_t* module =
      worker->asynchronous->movement.view_regions.expression_context->module;
  const loom_block_t* entry =
      loom_region_entry_block(loom_func_like_body(worker->function));
  const loom_symbolic_term_t* terms[2] = {NULL, NULL};
  uint32_t count = 0;
  iree_host_size_t capture_count = 0;
  const loom_symbolic_term_t* displacement = NULL;
  for (iree_host_size_t i = 0; i < offset->term_count; ++i) {
    const loom_symbolic_term_t* term = &offset->terms[i];
    if (indexed && indexed->displacement.width &&
        term->value_id == loom_view_load_result(indexed->load) &&
        term->coefficient == 1) {
      displacement = term;
      continue;
    }
    const loom_value_t* value = loom_module_value(module, term->value_id);
    if (loom_value_is_block_arg(value) &&
        loom_value_def_block(value) == entry) {
      ++capture_count;
    } else if (count == IREE_ARRAYSIZE(terms)) {
      return iree_ok_status();
    } else {
      terms[count++] = term;
    }
  }
  if (indexed && indexed->displacement.width) {
    if (!displacement) {
      return iree_ok_status();
    }
    const loom_value_facts_t facts = loom_value_fact_table_lookup(
        worker->facts, displacement->relation_value_id);
    indexed->minimum = facts.range_lo;
    indexed->maximum = facts.range_hi;
    indexed->displacement_multiple = (uint64_t)facts.known_divisor;
  }
  phase->base_byte_offset = offset->constant;
  phase->period = phase->transfers;
  loom_pipeline_transport_window_t window = {0};
  if (indexed && indexed->limit.width) {
    const uint16_t selection = loom_cfg_loop_nest_innermost(
        &structure->loops, indexed->load->parent_block->region_index);
    if (!loom_pipeline_transport_prefix(worker, structure, selection, terms,
                                        count, phase, &window)) {
      return iree_ok_status();
    }
  } else if (count && !loom_pipeline_transport_recurrence(
                          worker, structure, phase->scope, terms, count, phase,
                          &window)) {
    return iree_ok_status();
  }
  if (window.count) {
    loom_pipeline_transport_window_t* retained;
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(arena, sizeof(*retained), (void**)&retained));
    *retained = window;
    phase->window = retained;
  }
  loom_pipeline_transport_capture_t* captures = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, capture_count, sizeof(*captures), (void**)&captures));
  for (iree_host_size_t i = 0, capture = 0; capture < capture_count; ++i) {
    const loom_symbolic_term_t* term = &offset->terms[i];
    if (term != terms[0] && term != terms[1] && term != displacement) {
      captures[capture++] = (loom_pipeline_transport_capture_t){
          .argument =
              loom_value_def_index(loom_module_value(module, term->value_id)),
          .coefficient = term->coefficient};
    }
  }
  phase->captures = captures;
  phase->capture_count = capture_count;
  *out_valid = true;
  return iree_ok_status();
}

// Project a packed field or piece over one selection axis. Shorter prefixes
// retain the same origin and spacing.
static bool loom_pipeline_transport_projection(
    const loom_pipeline_worker_t* worker,
    const loom_value_fact_cfg_region_t* structure,
    const loom_symbolic_expr_t* offset, uint16_t scope, uint64_t segments,
    loom_pipeline_transport_phase_t* walk) {
  *walk = (loom_pipeline_transport_phase_t){
      .base_byte_offset = offset->constant, .transfers = segments};
  if (loom_symbolic_expr_is_constant(offset)) {
    return true;
  }
  const loom_symbolic_term_t* term = offset->terms;
  loom_pipeline_transport_window_t window = {0};
  return loom_symbolic_expr_is_linear(offset) && offset->term_count == 1 &&
         loom_pipeline_transport_recurrence(worker, structure, scope, &term, 1,
                                            walk, &window) &&
         walk->period == segments && !window.count;
}

// A phase completes each copy before returning its record. An input can
// additionally hold one outer read across several independently published
// records. An indexed phase reads its binding displacement from a
// separate channel and may either receive or send records.
// Every copy completed under this admission is a projection of the same
// slot. Keep their individual address walks in issue order. A single
// completion can retire several copies, or each can retire at its own wait.
static iree_status_t loom_pipeline_transport_phase(
    iree_arena_allocator_t* arena, const loom_pipeline_worker_t* worker,
    const loom_value_fact_cfg_region_t* structure,
    const loom_kernel_async_stream_t* const* block_streams,
    const loom_pipeline_transport_step_t* body, iree_host_size_t count,
    const loom_pipeline_transport_input_t* input,
    loom_pipeline_indexed_transport_t* indexed,
    loom_pipeline_transport_phase_t* phases, bool* out_valid) {
  *out_valid = false;
  const loom_pipeline_transport_step_t* end = &body[count - 1];
  if (body[1].kind != LOOM_PIPELINE_TRANSPORT_STEP_TRANSFER ||
      body[count - 2].kind != LOOM_PIPELINE_TRANSPORT_STEP_WAIT) {
    return iree_ok_status();
  }
  const bool ingress = input || (indexed && loom_channel_reserve_isa(body->op));
  if (ingress) {
    if (!loom_channel_reserve_isa(body->op) ||
        !loom_channel_publish_isa(end->op) ||
        loom_channel_publish_write(end->op) !=
            loom_channel_reserve_write(body->op)) {
      return iree_ok_status();
    }
  } else if (!loom_channel_acquire_isa(body->op) ||
             !loom_channel_release_isa(end->op) ||
             loom_channel_plan_admission(&worker->channels,
                                         loom_channel_release_read(end->op)) !=
                 loom_channel_acquire_read(body->op)) {
    return iree_ok_status();
  }
  const bool grouped = indexed && indexed->within_record;
  const uint16_t block = body->op->parent_block->region_index;
  const uint64_t* counts = indexed ? worker->execution_counts.values
                                   : loom_pipeline_worker_exact_counts(worker);
  const uint64_t executions = counts ? counts[block] : 1;
  const uint64_t admissions = input ? input->admissions : 1;
  if (!executions || executions % admissions) {
    return iree_ok_status();
  }
  const uint16_t copy_scope = grouped ? body[1].scope : body->scope;
  const uint64_t copies = grouped ? executions * indexed->segments : executions;
  for (iree_host_size_t i = 0; i < count; ++i) {
    const bool copying = i > 0 && i + 1 < count;
    const uint16_t position = body[i].op->parent_block->region_index;
    if (body[i].scope != (copying ? copy_scope : body->scope) ||
        (counts && counts[position] != (copying ? copies : executions))) {
      return iree_ok_status();
    }
  }
  if (input && input->acquisition) {
    const uint16_t admission_scope = loom_cfg_loop_nest_innermost(
        &structure->loops, input->acquisition->op->parent_block->region_index);
    if (admission_scope != LOOM_CFG_LOOP_NEST_NONE &&
        !loom_cfg_loop_nest_contains(&structure->loops, admission_scope,
                                     block)) {
      return iree_ok_status();
    }
  }
  const loom_value_id_t payload = ingress ? loom_channel_reserve_view(body->op)
                                          : loom_channel_acquire_view(body->op);
  const loom_op_t* completion = NULL;
  uint32_t pieces = 0;
  for (const loom_pipeline_transport_step_t* step = body + 1; step != end;
       ++step) {
    if (step->kind == LOOM_PIPELINE_TRANSPORT_STEP_WAIT) {
      if (step->op != completion) {
        return iree_ok_status();
      }
      completion = NULL;
      continue;
    }
    if (step->kind != LOOM_PIPELINE_TRANSPORT_STEP_TRANSFER) {
      return iree_ok_status();
    }
    const loom_kernel_async_stream_t* stream =
        block_streams[step->op->parent_block->region_index];
    const loom_kernel_async_transfer_t* transfer = step->source.transfer;
    const loom_op_t* wait = stream->groups[transfer->group_index].completion;
    if (transfer->request.kind != LOOM_MOVEMENT_KIND_KERNEL_ASYNC_COPY ||
        (completion && completion != wait)) {
      return iree_ok_status();
    }
    completion = wait;
    loom_pipeline_transport_phase_t* phase = &phases[pieces++];
    *phase =
        (loom_pipeline_transport_phase_t){.admission = body->source.channel,
                                          .completion = end->source.channel,
                                          .transfer = transfer,
                                          .transfers = executions / admissions,
                                          .scope = body->scope};
    const loom_view_region_t *source, *destination;
    loom_view_region_table_try_lookup(
        &worker->asynchronous->movement.view_regions,
        transfer->request.source.value_id, &source);
    loom_view_region_table_try_lookup(
        &worker->asynchronous->movement.view_regions,
        transfer->request.dest.value_id, &destination);
    const loom_view_region_t* record = ingress ? destination : source;
    const loom_view_region_t* enclosing = ingress ? source : destination;
    if (record->base_view_value_id != payload) {
      return iree_ok_status();
    }
    if (grouped) {
      loom_pipeline_transport_phase_t walk;
      if (!loom_pipeline_transport_projection(
              worker, structure, &record->projection_byte_offset, step->scope,
              indexed->segments, &walk) ||
          walk.byte_stride <= 0 ||
          (uint64_t)walk.byte_stride !=
              transfer->request.transferred_byte_count) {
        return iree_ok_status();
      }
      phase->record_byte_offset = walk.base_byte_offset;
    } else {
      if (!loom_symbolic_expr_is_constant(&record->projection_byte_offset)) {
        return iree_ok_status();
      }
      phase->record_byte_offset = record->projection_byte_offset.constant;
    }
    const loom_symbolic_expr_t* offset = &enclosing->begin_byte_offset;
    if (input && input->acquisition) {
      if (enclosing->base_view_value_id !=
          loom_channel_acquire_view(input->acquisition->op)) {
        return iree_ok_status();
      }
      offset = &enclosing->projection_byte_offset;
    }
    bool valid = false;
    IREE_RETURN_IF_ERROR(loom_pipeline_transport_address(
        arena, worker, structure, offset, indexed, phase, &valid));
    if (!valid) {
      return iree_ok_status();
    }
  }
  phases->piece_count = pieces;
  *out_valid = true;
  return iree_ok_status();
}

static iree_status_t loom_pipeline_transport_phases(
    iree_arena_allocator_t* arena,
    const loom_value_fact_cfg_region_t* structure,
    const loom_kernel_async_stream_t* const* block_streams,
    loom_pipeline_worker_t* worker, iree_host_size_t transfers) {
  const loom_pipeline_transport_t* transport = &worker->transport;
  if (transport->count < 4 || worker->completion.requirement !=
                                  LOOM_CHANNEL_COMPLETION_REQUIREMENT_NONE) {
    return iree_ok_status();
  }
  const loom_pipeline_transport_step_t* steps = transport->steps;
  const bool single = worker->channels.action_count == 2;
  const bool acquired = loom_channel_acquire_isa(steps->op);
  const bool output = acquired && single;
  const bool held = acquired && !single;
  // A single lifetime has only transfers and waits between its two
  // endpoints. Multiple phases each own exactly one transfer and wait.
  const iree_host_size_t sites = transport->count - (held ? 2 : 0);
  if (!single && (sites % 4 || sites / 4 != transfers)) {
    return iree_ok_status();
  }
  loom_pipeline_transport_input_t input = {
      .admissions = 1, .phase_count = single ? 1 : transfers};
  if (held) {
    const loom_pipeline_transport_step_t* final = &steps[transport->count - 1];
    if (!loom_channel_release_isa(final->op) ||
        steps[0].scope != final->scope ||
        loom_channel_plan_admission(&worker->channels,
                                    loom_channel_release_read(final->op)) !=
            loom_channel_acquire_read(steps[0].op)) {
      return iree_ok_status();
    }
    input.admissions = loom_pipeline_transport_block_visits(
        worker, steps[0].op->parent_block->region_index);
    if (!input.admissions ||
        loom_pipeline_transport_block_visits(
            worker, final->op->parent_block->region_index) !=
            input.admissions) {
      return iree_ok_status();
    }
    input.acquisition = steps[0].source.channel;
    input.release = final->source.channel;
  }
  const iree_host_size_t prefix = output ? 0 : sizeof(input);
  uint8_t* storage;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      arena, prefix + transfers * sizeof(loom_pipeline_transport_phase_t),
      (void**)&storage));
  loom_pipeline_transport_phase_t* phases =
      (loom_pipeline_transport_phase_t*)(storage + prefix);
  for (iree_host_size_t i = 0; i < input.phase_count; ++i) {
    bool valid = false;
    IREE_RETURN_IF_ERROR(loom_pipeline_transport_phase(
        arena, worker, structure, block_streams, steps + held + i * 4,
        single ? sites : 4, output ? NULL : &input, NULL, &phases[i], &valid));
    if (!valid) {
      return iree_ok_status();
    }
  }
  if (output) {
    worker->transport.output = phases;
  } else {
    input.phases = phases;
    loom_pipeline_transport_input_t* retained =
        (loom_pipeline_transport_input_t*)storage;
    *retained = input;
    worker->transport.input = retained;
  }
  return iree_ok_status();
}

// Project a scalar field over the maximum trip count. Every shorter prefix
// keeps the same byte progression through a packed or interleaved list.
static iree_status_t loom_pipeline_transport_field(
    loom_pipeline_worker_t* worker,
    const loom_value_fact_cfg_region_t* structure, loom_value_id_t record,
    const loom_op_t* load, uint16_t scope, uint64_t segments,
    loom_pipeline_transport_field_t* out_field) {
  loom_view_region_t element;
  bool derived;
  IREE_RETURN_IF_ERROR(loom_view_region_table_derive_element_region(
      &worker->asynchronous->movement.view_regions, loom_view_load_view(load),
      loom_view_load_static_indices(load), loom_view_load_indices(load),
      &element, &derived));
  if (!derived || element.base_view_value_id != record) {
    return iree_ok_status();
  }
  loom_pipeline_transport_phase_t walk;
  if (!loom_pipeline_transport_projection(worker, structure,
                                          &element.projection_byte_offset,
                                          scope, segments, &walk)) {
    return iree_ok_status();
  }
  *out_field = (loom_pipeline_transport_field_t){
      .offset = walk.base_byte_offset,
      .stride = walk.byte_stride,
      .width = (uint32_t)element.static_element_byte_count};
  return iree_ok_status();
}

// Recover a loaded exclusive bound and its unit. A projection which truncates
// the original value can be folded into the unit only with exact divisibility.
static iree_status_t loom_pipeline_transport_limit(
    loom_pipeline_worker_t* worker,
    const loom_value_fact_induction_t* induction, loom_value_id_t* out_source,
    uint64_t* out_step, loom_value_facts_t* out_facts) {
  int64_t start, step;
  if (induction->update != LOOM_VALUE_FACT_INDUCTION_UPDATE_ADDITIVE ||
      induction->flags ||
      (induction->bound_flags &
       (LOOM_LOOP_BOUND_DESCENDING | LOOM_LOOP_BOUND_INCLUSIVE)) ||
      induction->bound.is_literal ||
      !loom_value_facts_as_exact_i64(
          loom_value_fact_recurrence_operand_facts(worker->facts,
                                                   induction->initial_value),
          &start) ||
      start ||
      !loom_value_facts_as_exact_i64(
          loom_value_fact_induction_step_facts(worker->facts, induction),
          &step) ||
      step <= 0) {
    return iree_ok_status();
  }
  loom_value_facts_t facts =
      loom_value_fact_table_lookup(worker->facts, induction->bound.value);
  loom_symbolic_expr_context_t* context =
      worker->asynchronous->movement.view_regions.expression_context;
  loom_symbolic_expr_t limit;
  IREE_RETURN_IF_ERROR(
      loom_symbolic_expr_from_value(context, induction->bound.value, &limit));
  if (!loom_symbolic_expr_is_linear(&limit) || limit.constant ||
      limit.term_count != 1 || limit.terms[0].coefficient != 1) {
    return iree_ok_status();
  }
  loom_value_id_t source = limit.terms[0].value_id;
  loom_symbolic_expr_summary_t summary;
  if (loom_symbolic_expr_context_try_lookup_summary(context, source,
                                                    &summary) &&
      summary.projection) {
    // Dividing a total length into equal rows changes the unit of the
    // bound. Prove divisibility on the original count, before truncation.
    const loom_symbolic_projection_t* projection = summary.projection;
    if (projection->scale != 1 || projection->offset || projection->modulus ||
        !iree_checked_mul_i64(step, projection->divisor, &step)) {
      return iree_ok_status();
    }
    source = projection->value_id;
    facts = loom_value_fact_table_lookup(worker->facts,
                                         projection->relation_value_id);
    if (facts.known_divisor % projection->divisor) {
      return iree_ok_status();
    }
  }
  if (facts.range_lo < 0) {
    return iree_ok_status();
  }
  *out_step = (uint64_t)step;
  *out_facts = facts;
  *out_source = source;
  return iree_ok_status();
}

// An indexed input may forward the record it just published. The actions
// following publication in this block all execute once per transfer, even
// when the number of transfers comes from device memory. Channel membership
// identifies the original admission through any nested fanouts.
static iree_status_t loom_pipeline_indexed_destinations(
    const loom_module_t* module, iree_arena_allocator_t* arena,
    const loom_channel_plan_t* plan,
    const loom_pipeline_transport_step_t* steps, iree_host_size_t count,
    loom_pipeline_indexed_transport_t* indexed) {
  const loom_channel_plan_action_t* publish = indexed->phases->completion;
  if (publish->kind != LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH ||
      steps[0].kind != LOOM_PIPELINE_TRANSPORT_STEP_CHANNEL ||
      steps[0].op->parent_block != publish->op->parent_block ||
      steps[0].source.channel->channel != publish->channel ||
      !(loom_channel_accept_isa(steps[0].op) ||
        (loom_channel_acquire_isa(steps[0].op) &&
         !loom_module_value_has_uses(
             module, loom_channel_acquire_view(steps[0].op))))) {
    return iree_ok_status();
  }
  const loom_value_id_t read = loom_op_const_results(steps[0].op)[0];
  const loom_channel_identity_t** destinations;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, count, sizeof(*destinations), (void**)&destinations));
  iree_host_size_t destination_count = 0;
  for (iree_host_size_t i = 1; i < count; ++i) {
    const loom_op_t* op = steps[i].op;
    if (steps[i].kind != LOOM_PIPELINE_TRANSPORT_STEP_CHANNEL ||
        op->parent_block != publish->op->parent_block) {
      return iree_ok_status();
    }
    const loom_channel_plan_action_t* action = steps[i].source.channel;
    if (action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_COPY) {
      if (loom_channel_plan_admission(plan, loom_channel_copy_source(op)) !=
          read) {
        return iree_ok_status();
      }
      destinations[destination_count++] = action->destination_channel;
    } else if (action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE) {
      if (loom_module_value_has_uses(module, loom_channel_reserve_view(op))) {
        return iree_ok_status();
      }
    } else if (action->kind != LOOM_CHANNEL_PLAN_ACTION_KIND_FANOUT ||
               loom_channel_plan_admission(
                   plan, loom_channel_fanout_read(op)) != read) {
      return iree_ok_status();
    }
  }
  indexed->destinations = destinations;
  indexed->destination_count = destination_count;
  return iree_ok_status();
}

// Admission and release must enclose the complete selection. Only loads
// accounted for by the list bound, displacement, or record bound can be
// replaced by native DMA. All other workers retain their original control.
static iree_status_t loom_pipeline_indexed_transport(
    const loom_module_t* module, iree_arena_allocator_t* arena,
    const loom_value_fact_cfg_region_t* structure,
    const loom_kernel_async_stream_t* const* block_streams,
    const loom_pipeline_transport_step_t* steps, iree_host_size_t count,
    iree_host_size_t transfer_count, const loom_op_t* const* loads,
    uint32_t load_count, loom_pipeline_worker_t* worker) {
  const loom_pipeline_transport_step_t* release = &steps[count - 1];
  // The finite credit summary stops at copy and fanout. In that case
  // prove completion within the producing iteration before retaining it.
  const bool forwards = worker->channels.action_count > 4;
  if (steps[0].scope != LOOM_CFG_LOOP_NEST_NONE ||
      release->scope != LOOM_CFG_LOOP_NEST_NONE ||
      !loom_channel_release_isa(release->op) ||
      loom_channel_plan_admission(&worker->channels,
                                  loom_channel_release_read(release->op)) !=
          loom_channel_acquire_read(steps[0].op) ||
      (worker->completion.requirement !=
           LOOM_CHANNEL_COMPLETION_REQUIREMENT_NONE &&
       !(forwards && worker->completion.requirement ==
                         LOOM_CHANNEL_COMPLETION_REQUIREMENT_ACTION))) {
    return iree_ok_status();
  }
  const loom_op_t* last = loads[load_count - 1];
  const uint16_t block = last->parent_block->region_index;
  const uint16_t scope = loom_cfg_loop_nest_innermost(&structure->loops, block);
  const uint16_t body = steps[2].op->parent_block->region_index;
  if (scope != LOOM_CFG_LOOP_NEST_NONE &&
      !loom_cfg_loop_nest_contains(&structure->loops, scope, body)) {
    return iree_ok_status();
  }
  const uint16_t inner = steps[2].scope;
  const bool grouped = inner != steps[1].scope;
  const uint64_t executions = worker->execution_counts.values[block];
  if (!executions || executions == UINT64_MAX) {
    return iree_ok_status();
  }
  uint64_t segments = executions;
  if (grouped) {
    // This loop selects consecutive pieces of an admitted record. Every
    // record restarts the same walk of the selector and of the slot.
    const uint16_t parent = steps[1].scope;
    const uint16_t admission = steps[1].op->parent_block->region_index;
    if (scope == LOOM_CFG_LOOP_NEST_NONE || scope != inner ||
        structure->loops.loops[scope].parent_loop_index != parent ||
        !loom_cfg_execution_count_is_exact(&worker->execution_counts,
                                           admission)) {
      return iree_ok_status();
    }
    segments = worker->loop_trip_bounds[scope];
    if (!segments || executions % segments ||
        executions / segments != worker->execution_counts.values[admission]) {
      return iree_ok_status();
    }
  }
  loom_pipeline_indexed_transport_t indexed = {
      .acquisition = steps[0].source.channel,
      .segments = segments,
      .within_record = grouped};
  const loom_value_id_t record = loom_channel_acquire_view(steps[0].op);
  if (!loom_cfg_execution_count_is_exact(&worker->execution_counts, block)) {
    // The same live selector prefix applies to every admitted record.
    // Its bound comes from one load outside the loops.
    if (load_count < 2 || scope == LOOM_CFG_LOOP_NEST_NONE ||
        (!grouped && structure->loops.loops[scope].parent_loop_index !=
                         LOOM_CFG_LOOP_NEST_NONE) ||
        loom_cfg_loop_nest_innermost(&structure->loops,
                                     loads[0]->parent_block->region_index) !=
            LOOM_CFG_LOOP_NEST_NONE) {
      return iree_ok_status();
    }
    loom_value_id_t source = LOOM_VALUE_ID_INVALID;
    loom_value_facts_t facts;
    IREE_RETURN_IF_ERROR(
        loom_pipeline_transport_limit(worker, &structure->inductions[scope],
                                      &source, &indexed.count_step, &facts));
    if (source != loom_view_load_result(loads[0]) ||
        (grouped && facts.range_lo <= 0)) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_pipeline_transport_field(
        worker, structure, record, loads[0], LOOM_CFG_LOOP_NEST_NONE, 1,
        &indexed.count));
    if (!indexed.count.width) {
      return iree_ok_status();
    }
    ++loads;
    --load_count;
  }
  const loom_op_t* displacement = loads[0];
  const bool nested =
      steps[1].scope != LOOM_CFG_LOOP_NEST_NONE && steps[1].scope != scope;
  if (inner != LOOM_CFG_LOOP_NEST_NONE && inner != scope &&
      worker->variable_trips && worker->variable_trips[inner]) {
    if (load_count > 2 || loads[0]->parent_block != last->parent_block) {
      return iree_ok_status();
    }
    loom_value_id_t source = LOOM_VALUE_ID_INVALID;
    loom_value_facts_t facts;
    IREE_RETURN_IF_ERROR(loom_pipeline_transport_limit(
        worker, &structure->inductions[inner], &source, &indexed.step, &facts));
    const loom_op_t* limit = last;
    if (source == loom_view_load_result(loads[0])) {
      limit = loads[0];
      displacement = load_count == 2 ? last : NULL;
    } else if (source != loom_view_load_result(last)) {
      return iree_ok_status();
    }
    indexed.limit_multiple = (uint64_t)facts.known_divisor;
    indexed.limit_may_be_empty = facts.range_lo == 0;
    if (indexed.limit_multiple % indexed.step) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_pipeline_transport_field(
        worker, structure, record, limit, scope, segments, &indexed.limit));
    if (!indexed.limit.width) {
      return iree_ok_status();
    }
  } else if (load_count != 1 ||
             (worker->execution_counts.path != LOOM_CFG_EXECUTION_PATH_FIXED &&
              (!indexed.count.width ||
               structure->loops.loop_count != 1u + nested))) {
    return iree_ok_status();
  }
  indexed.load = displacement ? displacement : last;
  if (displacement) {
    IREE_RETURN_IF_ERROR(
        loom_pipeline_transport_field(worker, structure, record, displacement,
                                      scope, segments, &indexed.displacement));
    if (!indexed.displacement.width) {
      return iree_ok_status();
    }
  }
  // All DMA sites belong to one admission. Extra channel actions may
  // distribute that completed record before the selector is released.
  if (worker->channels.action_count < 4 ||
      (transfer_count > 1 &&
       (displacement || !indexed.limit.width || segments != 1))) {
    return iree_ok_status();
  }
  const iree_host_size_t body_count = 2 + count - worker->channels.action_count;
  if (steps[body_count].kind != LOOM_PIPELINE_TRANSPORT_STEP_CHANNEL) {
    return iree_ok_status();
  }
  loom_pipeline_indexed_transport_t* retained;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      arena, sizeof(*retained) + transfer_count * sizeof(*retained->phases),
      (void**)&retained));
  *retained = indexed;
  bool valid = false;
  IREE_RETURN_IF_ERROR(loom_pipeline_transport_phase(
      arena, worker, structure, block_streams, steps + 1, body_count, NULL,
      retained, retained->phases, &valid));
  if (!valid) {
    return iree_ok_status();
  }
  if (segments > 1 && steps[2].scope == scope &&
      !retained->phases->byte_stride) {
    retained->phases->period = 1;
  }
  if (forwards) {
    IREE_RETURN_IF_ERROR(loom_pipeline_indexed_destinations(
        module, arena, &worker->channels, steps + body_count + 1,
        count - body_count - 2, retained));
    if (!retained->destination_count) {
      return iree_ok_status();
    }
  }
  worker->transport.indexed = retained;
  return iree_ok_status();
}

static iree_status_t loom_pipeline_worker_transport(
    loom_module_t* module, iree_arena_allocator_t* arena,
    const loom_value_fact_cfg_region_t* structure,
    loom_pipeline_worker_t* worker) {
  const loom_cfg_graph_t* graph = worker->graph;
  const bool bounded =
      worker->execution_counts.path == LOOM_CFG_EXECUTION_PATH_VARIABLE_TRIPS &&
      worker->asynchronous->streams && worker->channels.action_count >= 4;
  if ((!worker->asynchronous->streams && !worker->channels.action_count) ||
      (graph->has_cycles && !loom_pipeline_worker_exact_counts(worker) &&
       !worker->channel_repeat && !bounded)) {
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0; i < graph->reverse_postorder.count; ++i) {
    const uint16_t block = graph->reverse_postorder.values[i];
    const uint16_t loop =
        loom_cfg_loop_nest_innermost(&structure->loops, block);
    if (graph->blocks[block].successor_count > 1 &&
        (loop == LOOM_CFG_LOOP_NEST_NONE ||
         structure->loops.loops[loop].header_index != block)) {
      return iree_ok_status();
    }
  }
  const loom_kernel_async_stream_t** block_streams;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, graph->block_count,
                                                 sizeof(*block_streams),
                                                 (void**)&block_streams));
  memset(block_streams, 0, graph->block_count * sizeof(*block_streams));
  iree_host_size_t capacity = worker->channels.action_count;
  iree_host_size_t transfer_count = 0;
  for (const loom_kernel_async_stream_t* stream = worker->asynchronous->streams;
       stream; stream = stream->next) {
    if (worker->channel_repeat &&
        (stream->block->region_index ==
             structure->loops.loops[0].header_index ||
         loom_cfg_loop_nest_innermost(&structure->loops,
                                      stream->block->region_index) != 0)) {
      return iree_ok_status();
    }
    block_streams[stream->block->region_index] = stream;
    capacity += stream->transfer_count + stream->wait_count;
    transfer_count += stream->transfer_count;
  }
  loom_pipeline_transport_step_t* steps;
  const loom_kernel_async_stream_t** streams;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, capacity, sizeof(*steps), (void**)&steps));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, graph->block_count, sizeof(*streams), (void**)&streams));
  const uint16_t* order = worker->block_order;
  iree_host_size_t count = 0, stream_count = 0;
  const loom_op_t* loads[3];
  uint32_t load_count = 0;
  for (iree_host_size_t b = 0; b < graph->reverse_postorder.count; ++b) {
    const uint16_t block_index = order[b];
    const uint16_t scope =
        loom_cfg_loop_nest_innermost(&structure->loops, block_index);
    const loom_kernel_async_stream_t* stream = block_streams[block_index];
    if (stream) {
      streams[stream_count++] = stream;
    }
    iree_host_size_t channel =
        worker->channels.block_action_starts[block_index];
    iree_host_size_t transfer = 0, wait = 0;
    const iree_host_size_t channel_end =
        worker->channels.block_action_starts[block_index + 1];
    for (const loom_op_t* op = graph->blocks[block_index].block->first_op; op;
         op = op->next_op) {
      if (channel < channel_end && worker->channels.actions[channel].op == op) {
        steps[count++] = (loom_pipeline_transport_step_t){
            .op = op,
            .kind = LOOM_PIPELINE_TRANSPORT_STEP_CHANNEL,
            .scope = scope,
            .source.channel = &worker->channels.actions[channel++]};
      } else if (stream && transfer < stream->transfer_count &&
                 stream->transfers[transfer].request.op == op) {
        steps[count++] = (loom_pipeline_transport_step_t){
            .op = op,
            .kind = LOOM_PIPELINE_TRANSPORT_STEP_TRANSFER,
            .scope = scope,
            .source.transfer = &stream->transfers[transfer++]};
      } else if (stream && wait < stream->wait_count &&
                 stream->waits[wait] == op) {
        steps[count++] = (loom_pipeline_transport_step_t){
            .op = op,
            .kind = LOOM_PIPELINE_TRANSPORT_STEP_WAIT,
            .scope = scope};
        ++wait;
      } else if (loom_view_load_isa(op) && worker->asynchronous->streams &&
                 load_count < IREE_ARRAYSIZE(loads) &&
                 (count == 1 ||
                  (count == 2 &&
                   steps[1].kind == LOOM_PIPELINE_TRANSPORT_STEP_CHANNEL &&
                   scope != steps[1].scope)) &&
                 loom_channel_acquire_isa(steps[0].op) &&
                 !loom_channel_acquire_mode(steps[0].op) &&
                 !loom_traits_have_observable_effects(
                     loom_op_effective_traits(module, op))) {
        loads[load_count++] = op;
      } else if (!iree_any_bit_set(op->traits, LOOM_TRAIT_TERMINATOR) &&
                 !loom_kernel_async_group_isa(op)) {
        const loom_trait_flags_t traits = loom_op_effective_traits(module, op);
        if (!iree_any_bit_set(traits, LOOM_TRAIT_PURE) ||
            loom_traits_may_read(traits) || loom_traits_may_write(traits) ||
            iree_any_bit_set(
                traits, LOOM_TRAIT_OBSERVABLE_EFFECT | LOOM_TRAIT_CONVERGENT)) {
          return iree_ok_status();
        }
      }
    }
  }
  if (load_count) {
    if (count < 6) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_pipeline_indexed_transport(
        module, arena, structure, block_streams, steps, count, transfer_count,
        loads, load_count, worker));
    const loom_pipeline_indexed_transport_t* indexed =
        worker->transport.indexed;
    if (indexed) {
      if (loom_channel_reserve_isa(steps[1].op)) {
        // Repeated reads and forwarding can share one stable source.
        worker->transport.streams = streams;
        worker->transport.stream_count = stream_count;
      } else if (indexed->segments == 1 || indexed->within_record) {
        // Reserve the entire selected range against other workers.
        // For an indexed record the target also preserves the order
        // of overlapping writes within that range.
        worker->transport.output = indexed->phases;
      }
    }
    return iree_ok_status();
  }
  if (bounded && !worker->channel_repeat) {
    return iree_ok_status();
  }
  const loom_value_fact_induction_t* induction = NULL;
  uint64_t repetitions = 1;
  if (graph->has_cycles && stream_count) {
    repetitions = 0;
    if (structure->loops.loop_count == 1) {
      bool uniform = true;
      for (iree_host_size_t i = 0; i < count; ++i) {
        const uint16_t block = steps[i].op->parent_block->region_index;
        uniform &= steps[i].scope == 0 &&
                   block != structure->loops.loops[0].header_index;
      }
      if (uniform && structure->inductions[0].update ==
                         LOOM_VALUE_FACT_INDUCTION_UPDATE_ADDITIVE) {
        induction = &structure->inductions[0];
        const uint16_t block = steps[0].op->parent_block->region_index;
        repetitions = loom_pipeline_transport_block_visits(worker, block);
      }
    }
  }
  const loom_pipeline_transport_cohort_t* cohorts = NULL;
  iree_host_size_t cohort_count = 0;
  const loom_pipeline_transport_copy_t* copies = NULL;
  iree_host_size_t copy_count = 0;
  bool serial_records = false;
  if (!stream_count) {
    IREE_RETURN_IF_ERROR(loom_pipeline_transport_cohorts(
        module, arena, structure, worker, steps, count, &cohorts, &cohort_count,
        &copies, &copy_count, &serial_records));
    if (!cohort_count) {
      return iree_ok_status();
    }
  }
  const loom_pipeline_transport_batch_t* batches = NULL;
  iree_host_size_t batch_count = 0;
  if (cohort_count) {
    IREE_RETURN_IF_ERROR(
        loom_pipeline_transport_batches(arena, cohorts, cohort_count, copies,
                                        copy_count, &batches, &batch_count));
    if (!batch_count) {
      return iree_ok_status();
    }
  }
  const loom_pipeline_transport_copy_stream_t* copy_stream = NULL;
  bool nonuniform_copies = false;
  for (iree_host_size_t i = 0; i < batch_count; ++i) {
    nonuniform_copies |= !batches[i].replays;
  }
  const uint64_t unit = 1;
  const uint64_t* body_trips =
      worker->channel_repeat ? &unit : worker->loop_trip_bounds;
  if (serial_records && (batch_count > 1 || nonuniform_copies)) {
    IREE_RETURN_IF_ERROR(loom_pipeline_transport_copy_stream(
        &structure->loops, body_trips, cohorts, cohort_count, copies,
        copy_count, nonuniform_copies, arena, &copy_stream));
  }
  const loom_pipeline_transport_loop_t* copy_loops = NULL;
  iree_host_size_t copy_loop_count = 0;
  if ((copy_stream || nonuniform_copies || batch_count > 1) &&
      structure->loops.loop_count) {
    IREE_RETURN_IF_ERROR(loom_pipeline_transport_copy_loops(
        &structure->loops, body_trips, copies, copy_count, arena, &copy_loops));
    copy_loop_count = structure->loops.loop_count;
  }
  worker->transport = (loom_pipeline_transport_t){
      .steps = steps,
      .count = count,
      .streams = streams,
      .stream_count = stream_count,
      .cohorts = cohorts,
      .cohort_count = cohort_count,
      .batches = batches,
      .batch_count = batch_count,
      .copy_stream = copy_stream,
      .prefix_cycles = loom_pipeline_transport_prefix_cycles(
          &structure->loops, batches, batch_count),
      .copy_loops = copy_loops,
      .copy_loop_count = copy_loop_count,
      .repetitions = repetitions,
      .induction = induction,
      .batches_in_order = loom_pipeline_transport_batches_in_order(
          batches, batch_count, copy_loops, copy_loop_count)};
  if (stream_count) {
    IREE_RETURN_IF_ERROR(loom_pipeline_transport_phases(
        arena, structure, block_streams, worker, transfer_count));
  }
  return iree_ok_status();
}

// A unit-stride traversal from zero to a nonnegative capture, or the reverse
// traversal to zero, visits its body exactly as many times as that capture.
// Requiring every channel site in the body excludes once-only entry/exit
// actions and the extra final visit to the header.
static iree_status_t loom_pipeline_worker_channel_repeat(
    const loom_module_t* module, iree_arena_allocator_t* arena,
    const loom_value_fact_cfg_region_t* structure,
    loom_pipeline_worker_t* worker) {
  const loom_value_fact_induction_t* induction = &structure->inductions[0];
  if (induction->value == LOOM_VALUE_ID_INVALID ||
      induction->update != LOOM_VALUE_FACT_INDUCTION_UPDATE_ADDITIVE ||
      (induction->flags & ~LOOM_VALUE_FACT_INDUCTION_SUBTRACT_STEP) ||
      (induction->bound_flags & LOOM_LOOP_BOUND_INCLUSIVE)) {
    return iree_ok_status();
  }
  const bool descending =
      iree_any_bit_set(induction->bound_flags, LOOM_LOOP_BOUND_DESCENDING);
  const loom_value_fact_recurrence_operand_t limit =
      descending ? induction->initial_value : induction->bound;
  const loom_value_fact_recurrence_operand_t zero =
      descending ? induction->bound : induction->initial_value;
  int64_t endpoint, step;
  if (limit.is_literal ||
      !loom_value_facts_as_exact_i64(
          loom_value_fact_recurrence_operand_facts(worker->facts, zero),
          &endpoint) ||
      endpoint != 0 ||
      !loom_value_facts_as_exact_i64(
          loom_value_fact_induction_step_facts(worker->facts, induction),
          &step) ||
      step != (descending ? -1 : 1)) {
    return iree_ok_status();
  }
  const loom_value_t* count = loom_module_value(module, limit.value);
  const loom_value_facts_t facts =
      loom_value_fact_table_lookup(worker->facts, limit.value);
  if (!loom_value_is_block_arg(count) ||
      loom_value_def_block(count) !=
          loom_region_const_entry_block(
              loom_func_like_body(worker->function)) ||
      facts.range_lo < 0) {
    return iree_ok_status();
  }
  const uint16_t header = structure->loops.loops[0].header_index;
  for (iree_host_size_t i = 0; i < worker->channels.action_count; ++i) {
    const uint16_t block =
        worker->channels.actions[i].op->parent_block->region_index;
    if (block == header ||
        loom_cfg_loop_nest_innermost(&structure->loops, block) != 0) {
      return iree_ok_status();
    }
  }
  const uint16_t argument = loom_value_def_index(count);
  loom_pipeline_channel_repeat_t* repeat;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, sizeof(*repeat), (void**)&repeat));
  *repeat = (loom_pipeline_channel_repeat_t){
      .count = loom_func_call_operands(worker->source->call).values[argument],
      .argument = argument,
      .minimum = (uint64_t)facts.range_lo,
      .maximum = worker->loop_trip_bounds[0],
      .multiple = (uint64_t)facts.known_divisor,
  };
  worker->channel_repeat = repeat;
  return iree_ok_status();
}

static iree_status_t loom_pipeline_worker_execution_counts(
    loom_module_t* module, iree_arena_allocator_t* arena,
    const loom_value_fact_cfg_region_t* structure,
    loom_pipeline_worker_t* worker) {
  const uint64_t* trip_bounds = NULL;
  const bool* variable_trips = NULL;
  IREE_RETURN_IF_ERROR(loom_value_fact_induction_trip_bounds(
      worker->facts, module, structure->inductions, structure->loops.loop_count,
      arena, &trip_bounds, &variable_trips));
  uint64_t* counts;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, structure->graph.block_count, sizeof(*counts), (void**)&counts));
  IREE_RETURN_IF_ERROR(loom_cfg_execution_counts_calculate(
      &structure->loops, trip_bounds, variable_trips,
      &structure->control_structure, arena, counts, &worker->execution_counts));
  worker->block_execution_bounds = counts;
  if (worker->execution_counts.values) {
    worker->loop_trip_bounds = trip_bounds;
    worker->variable_trips = variable_trips;
  }
  if (worker->execution_counts.path == LOOM_CFG_EXECUTION_PATH_VARIABLE_TRIPS &&
      structure->loops.loop_count == 1) {
    return loom_pipeline_worker_channel_repeat(module, arena, structure,
                                               worker);
  }
  return iree_ok_status();
}

iree_status_t loom_pipeline_worker_scope_initialize(
    loom_module_t* module, iree_arena_allocator_t* arena,
    iree_host_size_t worker_count,
    const loom_channel_plan_callable_t* const* callables,
    loom_pipeline_worker_scope_t* out_scope) {
  loom_storage_access_scope_initialize(module, arena,
                                       &out_scope->storage_access);
  out_scope->callables = callables;
  IREE_RETURN_IF_ERROR(
      loom_intern_table_initialize(arena, 0, &out_scope->solutions));
  return iree_arena_allocate_array(arena, worker_count,
                                   sizeof(*out_scope->workers),
                                   (void**)&out_scope->workers);
}

// One allocation keeps the movement analysis, its fact context, and the
// domain used to address its expressions stable through physical selection.
typedef struct loom_pipeline_worker_solution_t {
  // Typed inputs and derived facts for the prepared body.
  loom_value_fact_table_t facts;
  // Ordinal correspondence restored by every consumer of this solution.
  loom_local_value_domain_t value_domain;
  // Synchronization and storage obligations in body coordinates.
  loom_kernel_synchronization_legality_result_t asynchronous;
} loom_pipeline_worker_solution_t;

typedef struct loom_pipeline_worker_inputs_t {
  // Construction scope and previously solved workers.
  const loom_pipeline_worker_scope_t* scope;
  // Prepared body, including any specialization of the source function.
  loom_func_like_t function;
  // Execution environment projected at the strand declaration.
  const loom_target_facts_t* target;
  // Caller facts before any refinement by the worker body.
  const loom_value_fact_table_t* caller;
  // Actual captures in formal argument order.
  loom_value_slice_t actuals;
} loom_pipeline_worker_inputs_t;

// Index by scalar facts and common storage coordinates. Neither extension
// IDs nor payloads containing nested IDs have a stable byte representation
// across construction scopes. Typed equality resolves the remaining detail.
static uint32_t loom_pipeline_worker_inputs_hash(
    const loom_pipeline_worker_inputs_t* inputs) {
  uint32_t hash = loom_structural_hash_mix_u32(
      loom_structural_hash_initialize(),
      loom_func_like_callee(inputs->function).symbol_id);
  for (iree_host_size_t i = 0; i < inputs->actuals.count; ++i) {
    loom_value_facts_t facts =
        loom_value_fact_table_lookup(inputs->caller, inputs->actuals.values[i]);
    if (facts.extension_id != LOOM_VALUE_FACT_EXTENSION_ID_NONE) {
      loom_value_fact_view_reference_t view;
      loom_value_fact_buffer_reference_t buffer;
      if (loom_value_facts_query_view_reference(&inputs->caller->context, facts,
                                                &view)) {
        hash = loom_structural_hash_mix_u32(hash, view.root_value_id);
        hash = loom_structural_hash_mix_u64(
            hash, (uint64_t)view.base_byte_offset.range_lo);
      } else if (loom_value_facts_query_buffer_reference(
                     &inputs->caller->context, facts, &buffer)) {
        hash = loom_structural_hash_mix_u32(hash, buffer.root_value_id);
      }
      facts.extension_id = LOOM_VALUE_FACT_EXTENSION_ID_NONE;
    }
    hash = loom_structural_hash_mix_bytes(hash, &facts, sizeof(facts));
  }
  return loom_structural_hash_finalize(hash);
}

// Each construction inherits the root's resolvers but may project a fresh
// target. Compare the original seeds, since inference can narrow the worker's
// formal arguments. Extension IDs are local to their respective tables.
static bool loom_pipeline_worker_inputs_equal(const void* context,
                                              uint32_t ordinal) {
  const loom_pipeline_worker_inputs_t* inputs =
      (const loom_pipeline_worker_inputs_t*)context;
  const loom_pipeline_worker_t* prior = &inputs->scope->workers[ordinal];
  if (inputs->function.op != prior->function.op) {
    return false;
  }
  const loom_target_facts_t* target = prior->facts->context.target_facts;
  if (inputs->target != target &&
      (!inputs->target || !target ||
       !loom_target_facts_are_equivalent(inputs->target, target))) {
    return false;
  }
  const loom_module_t* module = inputs->scope->storage_access.module;
  uint16_t count = 0;
  const loom_value_id_t* formals =
      loom_func_like_arg_ids(inputs->function, &count);
  for (uint16_t i = 0; i < count; ++i) {
    if (!loom_value_fact_table_facts_equal_for_type(
            module, loom_module_value_type(module, formals[i]), prior->facts,
            prior->facts->seeds.arguments[i], inputs->caller,
            loom_value_fact_table_lookup(inputs->caller,
                                         inputs->actuals.values[i]))) {
      return false;
    }
  }
  return true;
}

// Requires the solution's ordinal domain. Control and transfer proofs are
// local to the body. FIFO completion and transport plans name this call's
// channel identities and the actual argument supplying its repeat count.
static iree_status_t loom_pipeline_worker_plan(
    loom_pipeline_worker_scope_t* scope, loom_pipeline_worker_t* worker,
    const loom_pipeline_worker_t* prior,
    const loom_value_fact_cfg_region_t* structure,
    iree_diagnostic_emitter_t diagnostic_emitter) {
  loom_module_t* module = scope->storage_access.module;
  iree_arena_allocator_t* arena = scope->storage_access.arena;
  worker->graph = &structure->graph;
  if (prior) {
    worker->block_order = prior->block_order;
    worker->block_execution_bounds = prior->block_execution_bounds;
    worker->execution_counts = prior->execution_counts;
    worker->loop_trip_bounds = prior->loop_trip_bounds;
    worker->variable_trips = prior->variable_trips;
    if (prior->channel_repeat) {
      loom_pipeline_channel_repeat_t* repeat;
      IREE_RETURN_IF_ERROR(
          iree_arena_allocate(arena, sizeof(*repeat), (void**)&repeat));
      *repeat = *prior->channel_repeat;
      repeat->count = loom_func_call_operands(worker->source->call)
                          .values[repeat->argument];
      worker->channel_repeat = repeat;
    }
  } else {
    if (worker->channels.action_count) {
      IREE_RETURN_IF_ERROR(loom_pipeline_worker_execution_counts(
          module, arena, structure, worker));
    }
    const loom_kernel_synchronization_legality_options_t options = {
        .storage_access = &scope->storage_access,
        .value_domain = worker->value_domain,
        .fact_table = worker->facts,
        .emitter = diagnostic_emitter,
        .phase_name = IREE_SV("pipeline-worker"),
    };
    IREE_RETURN_IF_ERROR(loom_kernel_synchronization_legality_analyze_function(
        module, worker->function, &options, arena, worker->asynchronous));
    if (worker->asynchronous->error_count) {
      return iree_ok_status();
    }
    if (!worker->graph->has_cycles) {
      worker->block_order = worker->graph->reverse_postorder.values;
    } else if (worker->execution_counts.values) {
      uint16_t* order = NULL;
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          arena, worker->graph->reverse_postorder.count, sizeof(*order),
          (void**)&order));
      IREE_RETURN_IF_ERROR(
          loom_cfg_loop_nest_order_blocks(&structure->loops, arena, order));
      worker->block_order = order;
    }
  }
  const loom_view_region_table_t* view_regions =
      worker->asynchronous->streams
          ? &worker->asynchronous->movement.view_regions
          : NULL;
  IREE_RETURN_IF_ERROR(loom_channel_completion_analyze(
      &worker->channels, worker->graph, view_regions,
      worker->block_execution_bounds, arena, &worker->completion));
  return loom_pipeline_worker_transport(module, arena, structure, worker);
}

static iree_status_t loom_pipeline_worker_build(
    loom_pipeline_worker_scope_t* scope, iree_host_size_t ordinal,
    const loom_pipeline_resources_t* resources,
    const loom_value_fact_table_t* construction_facts,
    const loom_pipeline_channel_binding_t* incoming,
    iree_host_size_t incoming_count,
    iree_diagnostic_emitter_t diagnostic_emitter, bool* out_valid) {
  *out_valid = false;
  loom_module_t* module = scope->storage_access.module;
  iree_arena_allocator_t* arena = scope->storage_access.arena;
  loom_pipeline_worker_t* worker = &scope->workers[ordinal];
  const loom_op_t* declaration = worker->source->declaration;
  worker->axes = worker->source->axes;
  worker->rank = worker->source->rank;
  loom_region_t* body = loom_func_like_body(worker->function);
  if (!body) {
    return loom_pipeline_workers_reject(worker->source->call,
                                        IREE_SV("a visible strand body"),
                                        diagnostic_emitter);
  }
  const loom_pipeline_worker_inputs_t inputs = {
      .scope = scope,
      .function = worker->function,
      .target = loom_value_fact_table_block_target_facts(
          construction_facts, loom_region_const_entry_block(
                                  loom_pipeline_strand_body(declaration))),
      .caller = construction_facts,
      .actuals = loom_func_call_operands(worker->source->call),
  };
  const uint32_t hash = loom_pipeline_worker_inputs_hash(&inputs);
  loom_intern_probe_t probe = loom_intern_table_probe(
      &scope->solutions, hash, loom_pipeline_worker_inputs_equal, &inputs);
  const loom_pipeline_worker_t* prior =
      probe.index != UINT32_MAX ? &scope->workers[probe.index] : NULL;
  loom_pipeline_worker_solution_t* solution = NULL;
  if (!prior) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(arena, sizeof(*solution), (void**)&solution));
    loom_value_fact_table_t* facts = &solution->facts;
    IREE_RETURN_IF_ERROR(loom_value_fact_table_initialize(facts, arena, 0));
    facts->context.resolve_type_domain =
        construction_facts->context.resolve_type_domain;
    facts->context.resolve_region_target =
        construction_facts->context.resolve_region_target;
    facts->context.target_facts = inputs.target;
  }
  loom_pipeline_arguments_t arguments;
  bool arguments_valid = false;
  IREE_RETURN_IF_ERROR(loom_pipeline_arguments_bind(
      module, worker->source->call, worker->function, resources,
      construction_facts, incoming, incoming_count,
      solution ? &solution->facts : NULL, diagnostic_emitter, arena, &arguments,
      &arguments_valid));
  if (!arguments_valid) {
    return iree_ok_status();
  }
  worker->literal_captures = arguments.literal_captures;
  worker->bindings = arguments.channels;
  worker->binding_count = arguments.channel_count;
  loom_channel_plan_binding_t* channel_bindings = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, worker->binding_count,
                                                 sizeof(*channel_bindings),
                                                 (void**)&channel_bindings));
  for (iree_host_size_t i = 0; i < worker->binding_count; ++i) {
    channel_bindings[i] = (loom_channel_plan_binding_t){
        .value_id = worker->bindings[i].value_id,
        .channel = &worker->bindings[i].channel->identity};
  }
  const loom_value_fact_cfg_region_t* structure = NULL;
  loom_channel_plan_rejection_t rejection;
  iree_status_t status;
  if (prior) {
    worker->facts = prior->facts;
    worker->asynchronous = prior->asynchronous;
    worker->value_domain = prior->value_domain;
    structure = loom_value_fact_table_lookup_cfg_region(worker->facts, body);
    loom_local_value_domain_restore(worker->value_domain);
    status = loom_channel_plan_rebind(&prior->channels, channel_bindings,
                                      worker->binding_count, arena,
                                      &worker->channels, &rejection);
  } else {
    loom_value_fact_table_t* facts = &solution->facts;
    IREE_RETURN_IF_ERROR(
        loom_value_fact_table_compute(facts, module, worker->function));
    IREE_RETURN_IF_ERROR(loom_value_fact_table_get_or_build_cfg_region(
        facts, module, body, &structure));
    worker->facts = facts;
    worker->asynchronous = &solution->asynchronous;
    worker->value_domain = &solution->value_domain;
    IREE_RETURN_IF_ERROR(loom_local_value_domain_acquire_for_region(
        module, body, arena, worker->value_domain));
    status = loom_channel_plan_build(worker->value_domain, channel_bindings,
                                     worker->binding_count, scope->callables,
                                     arena, &worker->channels, &rejection);
  }
  if (iree_status_is_ok(status) &&
      rejection.kind == LOOM_CHANNEL_PLAN_REJECTION_NONE) {
    status = loom_pipeline_worker_plan(scope, worker, prior, structure,
                                       diagnostic_emitter);
  }
  loom_local_value_domain_release(worker->value_domain);
  if (!iree_status_is_ok(status)) {
    return status;
  }
  if (rejection.kind != LOOM_CHANNEL_PLAN_REJECTION_NONE) {
    return loom_pipeline_workers_reject(
        rejection.op ? rejection.op : declaration,
        IREE_SV("statically bound channels and visible channel-aware calls"),
        diagnostic_emitter);
  }
  if (worker->asynchronous->error_count) {
    return iree_ok_status();
  }
  if (solution) {
    IREE_RETURN_IF_ERROR(loom_intern_table_reserve_insert(
        arena, &scope->solutions, hash, 1, &probe.slot));
    loom_intern_table_insert(&scope->solutions, probe.slot, hash,
                             (uint32_t)ordinal);
  }
  *out_valid = true;
  return iree_ok_status();
}

iree_status_t loom_pipeline_workers_build(
    loom_pipeline_worker_scope_t* scope, iree_host_size_t first_worker,
    const loom_pipeline_resources_t* resources,
    const loom_value_fact_table_t* construction_facts,
    const loom_pipeline_channel_binding_t* incoming,
    iree_host_size_t incoming_count, const loom_func_like_t* functions,
    iree_diagnostic_emitter_t diagnostic_emitter, bool* out_valid) {
  *out_valid = false;
  loom_module_t* module = scope->storage_access.module;
  for (iree_host_size_t i = 0; i < resources->strand_count; ++i) {
    const loom_pipeline_resource_strand_t* strand = &resources->strands[i];
    const loom_symbol_ref_t callee = loom_func_call_callee(strand->call);
    scope->workers[first_worker + i] = (loom_pipeline_worker_t){
        .source = strand,
        .function =
            functions
                ? functions[i]
                : loom_func_like_cast(
                      module,
                      module->symbols.entries[callee.symbol_id].defining_op)};
    bool valid = false;
    IREE_RETURN_IF_ERROR(loom_pipeline_worker_build(
        scope, first_worker + i, resources, construction_facts, incoming,
        incoming_count, diagnostic_emitter, &valid));
    if (!valid) {
      return iree_ok_status();
    }
  }
  *out_valid = true;
  return iree_ok_status();
}
