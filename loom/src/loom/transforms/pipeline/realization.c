// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/pipeline/realization.h"

#include "iree/base/checked_math.h"
#include "loom/analysis/channel_completion.h"
#include "loom/analysis/channel_plan.h"
#include "loom/analysis/kernel_synchronization_legality.h"
#include "loom/analysis/movement.h"
#include "loom/analysis/storage_geometry.h"
#include "loom/ir/intern_table.h"
#include "loom/ir/local_value_domain.h"
#include "loom/ir/structural_hash.h"
#include "loom/ir/symbol_map.h"
#include "loom/ops/channel/ops.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/special_values.h"
#include "loom/pass/interpreter.h"
#include "loom/pass/report.h"
#include "loom/pass/value_facts.h"
#include "loom/rewrite/callable.h"
#include "loom/rewrite/materialize.h"
#include "loom/rewrite/remap.h"
#include "loom/target/function_contract.h"
#include "loom/target/function_version.h"
#include "loom/target/pass_environment.h"
#include "loom/target/reporting/report.h"
#include "loom/transforms/cfg/cfg_simplify.h"
#include "loom/transforms/kernel/kernel_resources.h"
#include "loom/util/cfg_execution.h"

static iree_string_view_t loom_pipeline_realization_phase_name(
    const loom_module_t* module, loom_func_like_t function) {
  const loom_symbol_id_t symbol = loom_func_like_callee(function).symbol_id;
  return loom_string_table_get(&module->strings,
                               module->symbols.entries[symbol].name_id);
}

// A reservation in the copy's own block executes once on each visit. A
// subview can still belong to that reservation. An enclosing or forwarded
// admission can instead fill the same record on several visits.
static iree_host_size_t loom_pipeline_realization_fresh_ingress_channel(
    const loom_module_t* module, const loom_pipeline_invocations_t* invocations,
    const loom_pipeline_worker_t* worker, const loom_movement_request_t* copy) {
  loom_channel_payload_record_t record;
  if (!loom_channel_completion_try_lookup_payload_record(
          &worker->completion, copy->dest.value_id, &record)) {
    return IREE_HOST_SIZE_MAX;
  }
  const loom_value_t* value = loom_module_value(module, record.value_id);
  const loom_op_t* op =
      loom_value_is_block_arg(value) ? NULL : loom_value_def_op(value);
  if (!op || op->parent_block != copy->op->parent_block ||
      !loom_channel_reserve_isa(op)) {
    return IREE_HOST_SIZE_MAX;
  }
  return loom_pipeline_invocations_channel_index(
      invocations,
      loom_channel_plan_channel(&worker->channels, record.value_id));
}

// External copies with an exact byte payload can still visit short groups of
// consecutive addresses. The worker's specialized type owns the source order.
static uint64_t loom_pipeline_realization_strided_run_bytes(
    const loom_module_t* module, const loom_fact_context_t* facts,
    loom_type_t type, int64_t bytes_per_copy) {
  if (bytes_per_copy <= 0 || !loom_type_has_encoding(type)) {
    return 0;
  }
  loom_storage_geometry_t geometry;
  loom_storage_geometry_span_t span;
  if (!loom_storage_geometry_query(facts, module, type, &geometry) ||
      geometry.layout_kind != LOOM_VALUE_FACT_ADDRESS_LAYOUT_STRIDED ||
      !loom_storage_geometry_measure(&geometry, 0, &span) ||
      loom_storage_geometry_span_is_dense(&span)) {
    return 0;
  }
  // Static copy payloads have a whole-byte scalar width. The complete
  // payload already bounds this product.
  return span.contiguous_element_count * (geometry.element_bit_count / 8);
}

// Capture root-buffer demand where the authored phase, bound external operand,
// and worker control-flow proof are still available together. These are source
// payloads; a target can coalesce transfers or satisfy a replay on chip.
static iree_status_t loom_pipeline_realization_record_copies(
    const loom_module_t* module, const loom_pipeline_realization_t* realization,
    loom_target_compile_report_t* report) {
  const loom_block_t* entry =
      loom_region_entry_block(loom_func_like_body(realization->function));
  const iree_string_view_t root =
      loom_pipeline_realization_phase_name(module, realization->function);
  const loom_pipeline_invocations_t* invocations = &realization->invocations;
  for (iree_host_size_t i = 0; i < invocations->worker_count; ++i) {
    loom_pipeline_worker_t* worker = &realization->workers[i];
    if (!worker->asynchronous.streams) {
      continue;
    }
    const loom_pipeline_invocation_t* phase =
        invocations->workers[i].invocation;
    uint64_t participants = 1;
    bool participants_known = true;
    for (iree_host_size_t j = 0; participants_known && j < worker->rank; ++j) {
      participants_known = iree_checked_mul_u64(
          participants, worker->axes[j].count, &participants);
    }
    loom_target_compile_report_pipeline_copy_t row = {
        .root = root,
        .phase = loom_pipeline_realization_phase_name(module, phase->function),
        .occurrence = phase->ordinal,
    };
    loom_local_value_domain_restore(&worker->value_domain);
    iree_status_t status = iree_ok_status();
    for (const loom_kernel_async_stream_t* stream =
             worker->asynchronous.streams;
         iree_status_is_ok(status) && stream; stream = stream->next) {
      for (iree_host_size_t j = 0;
           iree_status_is_ok(status) && j < stream->transfer_count; ++j) {
        const loom_movement_request_t* copy = &stream->transfers[j].request;
        if (copy->kind != LOOM_MOVEMENT_KIND_KERNEL_ASYNC_COPY) {
          continue;
        }
        const bool read =
            copy->source.memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL;
        const bool write =
            copy->dest.memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL;
        if (read == write) {
          continue;
        }
        const loom_value_id_t root_id = read ? copy->source.byte_origin_value_id
                                             : copy->dest.byte_origin_value_id;
        if (root_id == LOOM_VALUE_ID_INVALID) {
          continue;
        }
        const loom_value_t* buffer = loom_module_value(module, root_id);
        if (!loom_value_is_block_arg(buffer) ||
            loom_value_def_block(buffer) != entry) {
          continue;
        }
        row.binding = loom_value_def_index(buffer);
        row.read = read;
        row.bytes_per_copy =
            (copy->flags & LOOM_MOVEMENT_REQUEST_STATIC_TRANSFER)
                ? copy->transferred_byte_count
                : -1;
        row.contiguous_run_bytes = loom_pipeline_realization_strided_run_bytes(
            module, &worker->facts->context,
            read ? copy->source.type : copy->dest.type, row.bytes_per_copy);
        const uint16_t block = copy->op->parent_block->region_index;
        row.worker_visits_known =
            loom_cfg_execution_count_is_exact(&worker->execution_counts, block);
        row.visits_per_worker = row.worker_visits_known
                                    ? worker->execution_counts.values[block]
                                    : 0;
        row.visits = 0;
        row.visits_known =
            participants_known && row.worker_visits_known &&
            iree_checked_mul_u64(participants, row.visits_per_worker,
                                 &row.visits);
        row.fresh_fifo_capacity = 0;
        if (read) {
          row.fresh_fifo = loom_pipeline_realization_fresh_ingress_channel(
              module, invocations, worker, copy);
          if (row.fresh_fifo != IREE_HOST_SIZE_MAX) {
            row.fresh_fifo_capacity =
                invocations->channels[row.fresh_fifo].source->capacity;
          }
        }
        status = loom_target_compile_report_row_list_append(
            &report->pipeline_copies, sizeof(row), report->allocator, &row);
      }
    }
    loom_local_value_domain_release(&worker->value_domain);
    IREE_RETURN_IF_ERROR(status);
  }
  return iree_ok_status();
}

// Observe the source proof before physical selection or consuming rewrites.
// These rows describe transport eligibility, not a selected DMA implementation.
static iree_status_t loom_pipeline_realization_report(
    loom_pass_t* pass, const loom_module_t* module,
    const loom_pipeline_realization_t* realization) {
  const loom_target_pass_capability_t* target =
      loom_target_pass_capability_from_pass(pass);
  if (target && target->compile_report) {
    IREE_RETURN_IF_ERROR(loom_pipeline_realization_record_copies(
        module, realization, target->compile_report));
  }
  if (!loom_pass_report_is_enabled(pass)) {
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0; i < realization->invocations.worker_count; ++i) {
    const loom_pipeline_worker_t* worker = &realization->workers[i];
    const loom_pipeline_transport_t* transport = &worker->transport;
    const loom_pass_report_detail_field_t fields[] = {
        loom_pass_report_detail_uint64_field(IREE_SV("worker"), i),
        loom_pass_report_detail_string_field(
            IREE_SV("eligibility"),
            transport->cohort_count ? IREE_SV("channel-copy")
            : transport->count      ? IREE_SV("borrowed-movement")
                                    : IREE_SV("unproven")),
        loom_pass_report_detail_string_field(IREE_SV("execution_counts"),
                                             worker->block_execution_counts
                                                 ? IREE_SV("exact")
                                                 : IREE_SV("unknown")),
        loom_pass_report_detail_uint64_field(IREE_SV("batches"),
                                             transport->batch_count),
        loom_pass_report_detail_uint64_field(IREE_SV("streams"),
                                             transport->stream_count),
    };
    IREE_RETURN_IF_ERROR(loom_pass_report_append_detail(
        pass, IREE_SV("pipeline-transport"), fields, IREE_ARRAYSIZE(fields)));
    for (iree_host_size_t j = 0; j < transport->batch_count; ++j) {
      const loom_pipeline_transport_batch_t* batch = &transport->batches[j];
      for (iree_host_size_t k = 0; k < batch->record_count; ++k) {
        const loom_pipeline_transport_cohort_t* record = &batch->records[k];
        const loom_pass_report_detail_field_t record_fields[] = {
            loom_pass_report_detail_uint64_field(IREE_SV("worker"), i),
            loom_pass_report_detail_uint64_field(IREE_SV("batch"), j),
            loom_pass_report_detail_uint64_field(IREE_SV("record"), k),
            loom_pass_report_detail_string_field(
                IREE_SV("admission"),
                loom_module_value_name(
                    module, loom_op_const_results(record->admission->op)[0])),
            loom_pass_report_detail_string_field(
                IREE_SV("source"),
                loom_module_value_name(module,
                                       record->admission->channel->value_id)),
            loom_pass_report_detail_uint64_field(IREE_SV("batch_records"),
                                                 batch->record_count),
            loom_pass_report_detail_uint64_field(IREE_SV("admissions"),
                                                 record->admissions),
            loom_pass_report_detail_uint64_field(IREE_SV("transfers"),
                                                 record->transfers),
            loom_pass_report_detail_uint64_field(IREE_SV("replays"),
                                                 batch->replays),
            loom_pass_report_detail_bool_field(IREE_SV("final_release"),
                                               record->release != NULL),
            loom_pass_report_detail_uint64_field(IREE_SV("destinations"),
                                                 record->destination_count),
        };
        IREE_RETURN_IF_ERROR(loom_pass_report_append_detail(
            pass, IREE_SV("pipeline-transport-record"), record_fields,
            IREE_ARRAYSIZE(record_fields)));
        for (iree_host_size_t d = 0; d < record->destination_count; ++d) {
          const loom_pipeline_transport_destination_t* destination =
              &record->destinations[d];
          const loom_pass_report_detail_field_t destination_fields[] = {
              loom_pass_report_detail_uint64_field(IREE_SV("worker"), i),
              loom_pass_report_detail_uint64_field(IREE_SV("batch"), j),
              loom_pass_report_detail_uint64_field(IREE_SV("record"), k),
              loom_pass_report_detail_uint64_field(IREE_SV("destination"), d),
              loom_pass_report_detail_string_field(
                  IREE_SV("channel"),
                  loom_module_value_name(module,
                                         destination->channel->value_id)),
          };
          IREE_RETURN_IF_ERROR(loom_pass_report_append_detail(
              pass, IREE_SV("pipeline-transport-destination"),
              destination_fields, IREE_ARRAYSIZE(destination_fields)));
        }
      }
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_pipeline_realization_clone_workers(
    loom_pass_t* pass, loom_rewriter_t* rewriter,
    const loom_target_function_version_snapshot_t* versions,
    loom_pipeline_realization_t* realization,
    const loom_pipeline_realization_callback_t* callback) {
  loom_module_t* module = rewriter->module;
  const loom_target_pass_capability_t* capability =
      loom_target_pass_capability_from_pass(pass);
  loom_function_version_owner_t* owner =
      loom_target_pass_capability_function_version_owner(capability);
  realization->version_owner = owner;
  if (versions->target_context_capacity >=
      LOOM_TARGET_CONTEXT_ORDINAL_INVALID) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "pipeline realization exceeds target context capacity");
  }
  realization->entry_target_context =
      (loom_target_context_ordinal_t)versions->target_context_capacity;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pass->arena, realization->invocations.worker_count,
      sizeof(*realization->instances), (void**)&realization->instances));
  loom_symbol_map_t names = {0};
  for (iree_host_size_t i = 0; i < module->symbols.count; ++i) {
    if (module->symbols.entries[i].name_id == LOOM_STRING_ID_INVALID) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_symbol_map_insert(
        &names, pass->arena, module->symbols.entries[i].name_id,
        (loom_symbol_id_t)i));
  }
  uint32_t next_name = 0;
  for (iree_host_size_t i = 0; i < realization->invocations.worker_count; ++i) {
    const loom_target_function_version_t* source_version =
        realization->worker_versions[i];
    realization->worker_versions[i] = NULL;
    if (!callback->has_worker_body(callback->user_data, i)) {
      realization->instances[i] = (loom_pipeline_worker_materialization_t){0};
      // Name ordinals follow source workers, including descriptor-only roles.
      ++next_name;
      continue;
    }
    loom_pipeline_worker_t* worker = &realization->workers[i];
    loom_string_id_t name = LOOM_STRING_ID_INVALID;
    do {
      char text[48];
      iree_snprintf(text, sizeof(text), "__pipeline_worker_%u", next_name++);
      IREE_RETURN_IF_ERROR(loom_module_intern_string(
          module, iree_make_cstring_view(text), &name));
    } while (loom_symbol_map_find(&names, name) != LOOM_SYMBOL_ID_INVALID);
    loom_symbol_id_t symbol = LOOM_SYMBOL_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_module_add_symbol(module, name, &symbol));
    IREE_RETURN_IF_ERROR(
        loom_symbol_map_insert(&names, pass->arena, name, symbol));
    const loom_symbol_ref_t target = {0, symbol};
    loom_builder_set_block(&rewriter->builder, loom_module_block(module));
    loom_local_value_domain_restore(&worker->value_domain);
    iree_status_t status = loom_pipeline_worker_materialization_clone(
        rewriter, worker, target, &realization->instances[i]);
    loom_local_value_domain_release(&worker->value_domain);
    IREE_RETURN_IF_ERROR(status);
    const loom_func_like_t instance =
        realization->instances[i].channels.function;
    if (owner && source_version) {
      loom_target_function_version_t* version = NULL;
      IREE_RETURN_IF_ERROR(iree_arena_allocate(owner->arena, sizeof(*version),
                                               (void**)&version));
      *version = *source_version;
      version->base.function = instance;
      version->memory_accesses = NULL;
      version->loop_execution = NULL;
      version->pipeline_entry = NULL;
      version->loop_pipelines = (loom_source_loop_pipeline_list_t){0};
      for (const loom_source_loop_pipeline_t* source_policy =
               source_version->loop_pipelines.head;
           source_policy; source_policy = source_policy->next) {
        loom_source_loop_pipeline_t* policy = NULL;
        IREE_RETURN_IF_ERROR(iree_arena_allocate(owner->arena, sizeof(*policy),
                                                 (void**)&policy));
        *policy = *source_policy;
        policy->next = NULL;
        if (version->loop_pipelines.tail) {
          version->loop_pipelines.tail->next = policy;
        } else {
          version->loop_pipelines.head = policy;
        }
        version->loop_pipelines.tail = policy;
      }
      IREE_RETURN_IF_ERROR(
          loom_function_version_owner_append(owner, &version->base));
      realization->worker_versions[i] = version;
    }
  }
  return iree_ok_status();
}

iree_status_t loom_pipeline_realization_register_helper(
    loom_module_t* module, const loom_pipeline_realization_t* realization,
    iree_host_size_t worker_index, loom_func_like_t helper,
    iree_diagnostic_emitter_t diagnostic_emitter,
    loom_target_function_version_t** out_version) {
  *out_version = NULL;
  if (realization->version_owner == NULL) {
    return iree_ok_status();
  }
  const loom_target_function_version_t* caller =
      realization->worker_versions[worker_index];
  if (caller == NULL) {
    return iree_ok_status();
  }
  loom_function_version_owner_t* owner = realization->version_owner;
  const loom_symbol_ref_t symbol = loom_func_like_callee(helper);
  const loom_func_symbol_facts_t function_facts = {
      .func_op = helper.op,
      .name = loom_string_table_get(
          &module->strings, module->symbols.entries[symbol.symbol_id].name_id),
  };
  bool valid = false;
  const loom_target_facts_t* facts = NULL;
  IREE_RETURN_IF_ERROR(loom_target_function_contract_refine_internal_facts(
      module, &function_facts,
      loom_target_facts_identity_name(caller->resolved_target.facts),
      caller->resolved_target.facts, diagnostic_emitter, owner->arena, &valid,
      &facts));
  loom_target_function_version_t* version = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(owner->arena, sizeof(*version), (void**)&version));
  *version = (loom_target_function_version_t){
      .base = {.type = &loom_target_function_version_type, .function = helper},
      .resolved_target = caller->resolved_target,
      .target_context_ordinal = caller->target_context_ordinal,
      .function_target_facts = facts,
  };
  IREE_RETURN_IF_ERROR(
      loom_function_version_owner_append(owner, &version->base));
  *out_version = version;
  return iree_ok_status();
}

static const loom_target_facts_t* loom_pipeline_realization_child_target(
    void* user_data, loom_func_like_t function) {
  const loom_target_function_version_snapshot_t* versions = user_data;
  const loom_target_function_version_t* version =
      loom_target_function_version_snapshot_at(
          versions, loom_func_like_callee(function).symbol_id);
  return version ? version->function_target_facts : NULL;
}

// Constants shared by occurrences of one worker before physical selection.
// Channel identities and physical storage still belong to each occurrence.
typedef struct loom_pipeline_worker_key_t {
  // Original calls and their invocation-local operand facts.
  const loom_pipeline_invocation_worker_t* workers;
  // Occurrence whose specialization is being looked up.
  const loom_pipeline_invocation_worker_t* worker;
  // Formal argument types and uses in the immutable source definition.
  const loom_module_t* module;
  // Common entry block for calls to the same source.
  const loom_block_t* entry;
} loom_pipeline_worker_key_t;

static bool loom_pipeline_worker_key_equal(const void* context,
                                           uint32_t index) {
  const loom_pipeline_worker_key_t* key = context;
  const loom_pipeline_invocation_worker_t* a = key->worker;
  const loom_pipeline_invocation_worker_t* b = &key->workers[index];
  if (loom_func_call_callee(a->strand->call).symbol_id !=
      loom_func_call_callee(b->strand->call).symbol_id) {
    return false;
  }
  const loom_value_slice_t x = loom_func_call_operands(a->strand->call);
  const loom_value_slice_t y = loom_func_call_operands(b->strand->call);
  for (uint16_t i = 0; i < key->entry->arg_count; ++i) {
    const loom_value_id_t argument = key->entry->arg_ids[i];
    const loom_type_t type = loom_module_value_type(key->module, argument);
    if (!loom_type_is_scalar(type) ||
        !loom_module_value_has_uses(key->module, argument)) {
      continue;
    }
    const loom_value_facts_t left =
        loom_value_fact_table_lookup(a->invocation->facts, x.values[i]);
    const loom_value_facts_t right =
        loom_value_fact_table_lookup(b->invocation->facts, y.values[i]);
    const bool constant = loom_value_facts_can_materialize_constant(left, type);
    if (constant != loom_value_facts_can_materialize_constant(right, type) ||
        (constant && left.range_lo != right.range_lo)) {
      return false;
    }
  }
  return true;
}

// Schedule an invocation's worker in isolation. The outer pass still owns
// the construction facts needed by subsequent workers.
static iree_status_t loom_pipeline_schedule_worker(
    loom_pass_t* pass, loom_module_t* module, loom_func_like_t function,
    const loom_target_function_version_t* source,
    loom_target_function_version_t** out_version) {
  const loom_target_pass_state_t* state = loom_target_pass_capability_state(
      loom_target_pass_capability_from_pass(pass));
  loom_target_function_version_t* version = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(pass->arena, sizeof(*version), (void**)&version));
  *version = *source;
  version->base.function = function;
  version->representation_flags &=
      ~LOOM_TARGET_FUNCTION_REPRESENTATION_FLAG_BOUND_WORKER;
  version->loop_pipelines = (loom_source_loop_pipeline_list_t){0};
  loom_function_version_t* handle = &version->base;
  const loom_function_version_list_t versions = {.values = &handle, .count = 1};
  const loom_pass_interpreter_options_t options = {
      .block_pool = pass->arena->block_pool,
      .diagnostic_emitter = pass->diagnostic_emitter,
      .environment = *pass->environment,
      .function_versions = &versions,
      .report = pass->report,
      .trace = state->worker_trace,
  };
  loom_pass_run_result_t result;
  IREE_RETURN_IF_ERROR(loom_pass_interpreter_run_function(
      state->worker_preparation, module, function, &options, &result));
  *out_version = version;
  return iree_ok_status();
}

// A bound scalar can select a schedule or make a branch unreachable. Share
// the prepared definition before analyzing its channels and DMA, which still
// depend on each occurrence's own storage and placement.
static iree_status_t loom_pipeline_realization_prepare_workers(
    loom_pass_t* pass, loom_rewriter_t* rewriter,
    loom_pipeline_realization_t* realization,
    const loom_target_function_version_snapshot_t* versions,
    loom_func_like_t** out_functions, bool** out_prepared) {
  loom_module_t* module = rewriter->module;
  loom_func_like_t* functions = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      rewriter->arena, realization->invocations.worker_count,
      sizeof(*functions), (void**)&functions));
  bool* prepared = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      rewriter->arena, realization->invocations.worker_count, sizeof(*prepared),
      (void**)&prepared));
  memset(prepared, 0,
         realization->invocations.worker_count * sizeof(*prepared));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pass->arena, realization->invocations.worker_count,
      sizeof(*realization->worker_versions),
      (void**)&realization->worker_versions));
  loom_intern_table_t specializations;
  IREE_RETURN_IF_ERROR(
      loom_intern_table_initialize(rewriter->arena, 0, &specializations));
  loom_pass_value_fact_owner_t value_facts;
  loom_pass_value_fact_owner_initialize(rewriter->arena->block_pool,
                                        &value_facts);
  uint32_t next_name = 0;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       iree_status_is_ok(status) && i < realization->invocations.worker_count;
       ++i) {
    const loom_pipeline_invocation_worker_t* occurrence =
        &realization->invocations.workers[i];
    const loom_value_slice_t actuals =
        loom_func_call_operands(occurrence->strand->call);
    const loom_symbol_ref_t source =
        loom_func_call_callee(occurrence->strand->call);
    functions[i] = loom_func_like_cast(
        module, module->symbols.entries[source.symbol_id].defining_op);
    loom_region_t* body = loom_func_like_body(functions[i]);
    loom_target_function_version_t* version = loom_target_function_version_cast(
        loom_target_function_version_snapshot_handle_at(versions,
                                                        source.symbol_id));
    realization->worker_versions[i] = version;
    const bool schedule =
        version &&
        iree_any_bit_set(version->representation_flags,
                         LOOM_TARGET_FUNCTION_REPRESENTATION_FLAG_BOUND_WORKER);
    if (!schedule && body->block_count == 1) {
      continue;
    }
    loom_block_t* entry = loom_region_entry_block(body);
    bool specialized = schedule;
    uint32_t hash = loom_structural_hash_mix_u32(
        loom_structural_hash_initialize(), source.symbol_id);
    for (uint16_t j = 0; j < entry->arg_count; ++j) {
      const loom_value_id_t argument = entry->arg_ids[j];
      const loom_value_facts_t facts = loom_value_fact_table_lookup(
          occurrence->invocation->facts, actuals.values[j]);
      if (loom_module_value_has_uses(module, argument) &&
          loom_value_facts_can_materialize_constant(
              facts, loom_module_value_type(module, argument))) {
        specialized = true;
        hash = loom_structural_hash_mix_u32(hash, j);
        hash = loom_structural_hash_mix_u64(hash, (uint64_t)facts.range_lo);
      }
    }
    if (!specialized) {
      continue;
    }
    hash = loom_structural_hash_finalize(hash);
    const loom_pipeline_worker_key_t key = {
        .workers = realization->invocations.workers,
        .worker = occurrence,
        .module = module,
        .entry = entry,
    };
    loom_intern_probe_t probe = loom_intern_table_probe(
        &specializations, hash, loom_pipeline_worker_key_equal, &key);
    if (probe.index != UINT32_MAX) {
      // Only the occurrence that created the definition owns its erasure.
      functions[i] = functions[probe.index];
      realization->worker_versions[i] =
          realization->worker_versions[probe.index];
      continue;
    }
    status = loom_intern_table_reserve_insert(rewriter->arena, &specializations,
                                              hash, 1, &probe.slot);
    if (!iree_status_is_ok(status)) {
      break;
    }
    loom_intern_table_insert(&specializations, probe.slot, hash, (uint32_t)i);
    // Specialized sources are ordinary callable definitions, even while
    // their consuming instances are being selected. Keep their symbol names
    // valid through erasure so snapshots can still project the module.
    char name[48];
    do {
      iree_snprintf(name, sizeof(name), "__pipeline_source_%u", next_name++);
    } while (loom_module_lookup_string(module, iree_make_cstring_view(name)) !=
             LOOM_STRING_ID_INVALID);
    loom_string_id_t name_id = LOOM_STRING_ID_INVALID;
    status = loom_module_intern_string(module, iree_make_cstring_view(name),
                                       &name_id);
    loom_symbol_id_t symbol;
    if (iree_status_is_ok(status)) {
      status = loom_module_add_symbol(module, name_id, &symbol);
    }
    if (iree_status_is_ok(status)) {
      loom_builder_set_block(&rewriter->builder, loom_module_block(module));
      status = loom_callable_clone_definition(
          &rewriter->builder, functions[i], (loom_symbol_ref_t){0, symbol},
          NULL, rewriter->arena, &functions[i]);
    }
    if (!iree_status_is_ok(status)) {
      break;
    }
    prepared[i] = true;
    entry = loom_region_entry_block(loom_func_like_body(functions[i]));
    loom_builder_set_before(&rewriter->builder, entry->first_op);
    for (uint16_t j = 0; iree_status_is_ok(status) && j < entry->arg_count;
         ++j) {
      const loom_value_id_t argument = entry->arg_ids[j];
      const loom_type_t type =
          loom_module_value_type(rewriter->module, argument);
      const loom_value_facts_t facts = loom_value_fact_table_lookup(
          occurrence->invocation->facts, actuals.values[j]);
      if (!loom_module_value_has_uses(rewriter->module, argument) ||
          !loom_value_facts_can_materialize_constant(facts, type)) {
        continue;
      }
      loom_value_id_t constant;
      status = loom_constant_build(&rewriter->builder, facts, type,
                                   functions[i].op->location, &constant);
      if (iree_status_is_ok(status)) {
        // Prune executable control while preserving the callable signature.
        // Argument types may depend on this formal; a body-local constant
        // cannot dominate those types when this source is cloned later.
        status = loom_rewriter_replace_all_uses_except(rewriter, argument,
                                                       constant, NULL);
      }
    }
    if (iree_status_is_ok(status) && schedule) {
      status =
          loom_pipeline_schedule_worker(pass, module, functions[i], version,
                                        &realization->worker_versions[i]);
      if (pass->error_diagnostic_count) {
        break;
      }
    } else if (iree_status_is_ok(status)) {
      bool changed = false;
      status = loom_cfg_simplify_function(
          rewriter->module, functions[i],
          version ? version->function_target_facts : NULL, rewriter->arena,
          &value_facts, &changed);
    }
  }
  loom_pass_value_fact_owner_deinitialize(&value_facts);
  *out_functions = functions;
  *out_prepared = prepared;
  return status;
}

iree_status_t loom_pipeline_realize(
    loom_pass_t* pass, loom_module_t* module, loom_func_like_t function,
    const loom_pipeline_realization_inventory_t* inventory,
    const loom_pipeline_realization_callback_t* callback) {
  // This closed execution now owns an invocation ABI. Source compositions
  // retain view arguments until their execution owner admits that boundary.
  uint16_t normalized_count = 0;
  IREE_RETURN_IF_ERROR(
      loom_kernel_resources_normalize(module, function, &normalized_count));
  if (normalized_count) {
    loom_pass_value_fact_owner_invalidate(pass->value_facts);
    loom_pass_mark_changed(pass);
  }
  loom_value_fact_table_t* facts = NULL;
  IREE_RETURN_IF_ERROR(loom_pass_value_facts_acquire(
      pass, module,
      loom_pass_value_fact_scope_function_for_target(
          function,
          loom_target_function_version_target_facts(pass->function_version)),
      &facts));
  loom_pipeline_realization_t realization = {.function = function,
                                             .facts = facts};
  bool valid = false;
  IREE_RETURN_IF_ERROR(loom_pipeline_resources_build(
      module, function, facts, inventory->pools, inventory->pool_count,
      inventory->memories, inventory->memory_count, inventory->bindings,
      inventory->binding_count, pass->diagnostic_emitter, pass->arena,
      &realization.resources, &valid));
  if (!valid) {
    return iree_ok_status();
  }
  const loom_target_pass_capability_t* capability =
      loom_target_pass_capability_from_pass(pass);
  loom_target_function_version_snapshot_t versions = {0};
  IREE_RETURN_IF_ERROR(loom_target_function_version_snapshot_build(
      module, loom_target_pass_capability_function_versions(capability),
      pass->arena, &versions));
  const loom_pipeline_invocation_environment_t environment = {
      .target_facts = loom_pipeline_realization_child_target,
      .user_data = &versions};
  IREE_RETURN_IF_ERROR(loom_pipeline_invocations_build(
      module, function, facts, &realization.resources, inventory->memories,
      inventory->memory_count, environment, pass->diagnostic_emitter,
      pass->arena, &realization.invocations, &valid));
  if (!valid) {
    return iree_ok_status();
  }
  return loom_pipeline_realize_invocations(
      pass, module, &realization.invocations, &versions, callback);
}

iree_status_t loom_pipeline_realize_invocations(
    loom_pass_t* pass, loom_module_t* module,
    const loom_pipeline_invocations_t* invocations,
    const loom_target_function_version_snapshot_t* versions,
    const loom_pipeline_realization_callback_t* callback) {
  const loom_pipeline_invocation_t* root = invocations->entries[0];
  loom_pipeline_realization_t realization = {
      .function = root->function,
      .facts = root->facts,
      .resources = *root->resources,
      .invocations = *invocations,
  };
  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, pass->arena);
  loom_func_like_t* functions = NULL;
  bool* prepared = NULL;
  iree_status_t status = loom_pipeline_realization_prepare_workers(
      pass, &rewriter, &realization, versions, &functions, &prepared);
  bool valid = !pass->error_diagnostic_count;
  if (iree_status_is_ok(status) && valid) {
    status = loom_pipeline_invocations_analyze_workers(
        module, &realization.invocations, functions, pass->diagnostic_emitter,
        pass->arena, &realization.workers, &valid);
  }
  if (iree_status_is_ok(status) && valid) {
    status = loom_pipeline_realization_report(pass, module, &realization);
  }
  if (iree_status_is_ok(status) && valid) {
    status =
        callback->select(callback->user_data, module, &realization, &valid);
  }
  if (iree_status_is_ok(status) && valid) {
    status = loom_pipeline_realization_clone_workers(pass, &rewriter, versions,
                                                     &realization, callback);
  }
  for (iree_host_size_t i = 0; iree_status_is_ok(status) && valid &&
                               i < realization.invocations.worker_count;
       ++i) {
    loom_pipeline_worker_t* worker = &realization.workers[i];
    loom_channel_materialization_instance_t* instance =
        &realization.instances[i].channels;
    if (!instance->function.op) {
      continue;
    }
    loom_local_value_domain_restore(&instance->value_domain);
    status = callback->worker(callback->user_data, &rewriter, &realization, i);
    loom_local_value_domain_release(&instance->value_domain);
    if (iree_status_is_ok(status)) {
      loom_block_t* entry =
          loom_region_entry_block(loom_func_like_body(instance->function));
      loom_builder_set_before(&rewriter.builder, entry->first_op);
      loom_ir_remap_t literals;
      if (worker->literal_captures) {
        status = loom_ir_remap_initialize(module, module, pass->arena, NULL,
                                          &literals);
      }
      uint16_t source_argument_count = 0;
      const loom_value_id_t* source_arguments =
          loom_func_like_arg_ids(worker->function, &source_argument_count);
      for (uint16_t j = 0;
           j < source_argument_count && iree_status_is_ok(status); ++j) {
        const loom_value_id_t argument = entry->arg_ids[j];
        const loom_type_t type = loom_module_value_type(module, argument);
        const loom_value_facts_t value_facts =
            loom_value_fact_table_lookup(worker->facts, source_arguments[j]);
        if (loom_value_facts_can_materialize_constant(value_facts, type)) {
          loom_value_id_t constant;
          status =
              loom_constant_build(&rewriter.builder, value_facts, type,
                                  worker->function.op->location, &constant);
          if (iree_status_is_ok(status)) {
            status = loom_rewriter_replace_all_uses_with(&rewriter, argument,
                                                         constant);
          }
        } else if (worker->literal_captures && worker->literal_captures[j]) {
          loom_op_t* constant = NULL;
          status =
              loom_ir_clone_op(&rewriter.builder, worker->literal_captures[j],
                               &literals, &constant);
          if (iree_status_is_ok(status)) {
            status = loom_rewriter_replace_all_uses_with(
                &rewriter, argument, loom_op_results(constant)[0]);
          }
        }
      }
      if (iree_status_is_ok(status)) {
        status = loom_rewriter_seed_function(&rewriter, instance->function);
      }
      loom_op_t* dead;
      while (iree_status_is_ok(status) &&
             (dead = loom_rewriter_pop(&rewriter))) {
        bool erased;
        status = loom_rewriter_erase_if_dead(&rewriter, dead, &erased);
      }
      const uint16_t argument_count = entry->arg_count;
      bool* removed_arguments = NULL;
      if (iree_status_is_ok(status) &&
          loom_func_like_signature_flags(instance->function).data_length) {
        status = iree_arena_allocate_array(pass->arena, entry->arg_count,
                                           sizeof(*removed_arguments),
                                           (void**)&removed_arguments);
      }
      for (uint16_t j = entry->arg_count; j > 0 && iree_status_is_ok(status);
           --j) {
        const loom_value_id_t argument = entry->arg_ids[j - 1];
        const bool removed = !loom_module_value_has_uses(module, argument);
        if (removed_arguments) {
          removed_arguments[j - 1] = removed;
        }
        if (removed) {
          status = loom_block_remove_arg(module, entry, j - 1);
        }
      }
      if (iree_status_is_ok(status) && removed_arguments) {
        status = loom_func_like_prune_signature_flags(
            module, instance->function, argument_count,
            instance->function.op->result_count, removed_arguments, NULL);
      }
    }
  }
  if (iree_status_is_ok(status) && valid) {
    status = callback->programs(callback->user_data, &rewriter, &realization,
                                &valid);
    if (iree_status_is_ok(status) && valid) {
      status = callback->entry(callback->user_data, &rewriter, &realization);
    }
    loom_function_version_owner_prune_erased(realization.version_owner);
  }
  for (iree_host_size_t i = 0;
       iree_status_is_ok(status) && i < realization.invocations.worker_count;
       ++i) {
    if (prepared[i]) {
      status = loom_rewriter_erase(&rewriter, functions[i].op);
    }
  }
  loom_pass_value_fact_owner_invalidate(pass->value_facts);
  loom_pass_mark_changed(pass);
  loom_rewriter_deinitialize(&rewriter);
  return status;
}
