// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/buffer/ops.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/target/arch/amd/xdna/aie2p/pipeline/channel_state.h"
#include "loom/target/arch/amd/xdna/aie2p/pipeline/credits.h"
#include "loom/target/arch/amd/xdna/aie2p/pipeline/input.h"
#include "loom/target/arch/amd/xdna/aie2p/pipeline/sharing.h"
#include "loom/transforms/pipeline/control.h"

static iree_status_t loom_aie2p_native_program_prepare(
    void* user_data, loom_builder_t* builder, iree_host_size_t worker,
    loom_value_slice_t captures) {
  loom_aie2p_native_context_t* context = user_data;
  return loom_aie2p_native_emit_input_origins(
      builder, context->workers[worker].input, captures);
}

static iree_status_t loom_aie2p_native_program_boundary(
    void* user_data, loom_builder_t* builder, iree_host_size_t engine,
    const loom_pipeline_invocation_schedule_t* scope,
    const loom_pipeline_invocation_t* child, bool before,
    loom_value_slice_t captures, const loom_value_id_t* state_arguments) {
  loom_aie2p_native_context_t* context = user_data;
  if (child && before &&
      loom_aie2p_native_credits_require_initialization(context, child)) {
    IREE_RETURN_IF_ERROR(loom_aie2p_native_emit_credits(
        context, builder, engine, child, LOOM_AIE2P_NATIVE_CREDIT_INITIALIZE));
    IREE_RETURN_IF_ERROR(
        loom_aie2p_native_join_boundary(context, builder, engine, scope));
  }
  if (child && before && child->resources->channel_count) {
    IREE_RETURN_IF_ERROR(loom_aie2p_native_initialize_cursors(
        context, builder, state_arguments[0], engine, child));
    IREE_RETURN_IF_ERROR(loom_aie2p_native_initialize_endpoints(
        context, builder, engine, child));
  }
  if (child && context->distribution_controllers) {
    const iree_host_size_t worker = loom_pipeline_participants_worker(
        context->distribution_controllers[child->ordinal], engine);
    if (worker != IREE_HOST_SIZE_MAX) {
      IREE_RETURN_IF_ERROR(loom_aie2p_native_distribution_boundary(
          context, builder, worker, child, before, captures));
    }
  }
  if (child && !before) {
    IREE_RETURN_IF_ERROR(loom_aie2p_native_emit_credits(
        context, builder, engine, child, LOOM_AIE2P_NATIVE_CREDIT_RETIRE));
    if (loom_aie2p_native_credits_require_quiescence(context, child)) {
      IREE_RETURN_IF_ERROR(
          loom_aie2p_native_join_boundary(context, builder, engine, scope));
      IREE_RETURN_IF_ERROR(loom_aie2p_native_emit_credits(
          context, builder, engine, child, LOOM_AIE2P_NATIVE_CREDIT_RESET));
    }
  }
  // Every scope participant joins, including engines absent from this child.
  // Local finite DMA retirement precedes arrival at the collective.
  if (scope && !before) {
    return loom_aie2p_native_join_boundary(context, builder, engine, scope);
  }
  return iree_ok_status();
}

// Completion belongs to the whole physical entry. A child returns to its
// caller instead of releasing this semaphore or entering the quiescent loop.
static iree_status_t loom_aie2p_native_program_completion(
    loom_aie2p_native_context_t* context,
    const loom_aie2p_native_worker_t* worker, loom_symbol_ref_t* out_symbol) {
  loom_aie2p_worker_builder_t* code = &context->code;
  loom_builder_t builder;
  loom_op_t* function = NULL;
  IREE_RETURN_IF_ERROR(loom_aie2p_worker_helper(
      code, NULL, 0, NULL, 0, &builder, out_symbol, &function));
  IREE_RETURN_IF_ERROR(loom_aie2p_worker_lock(
      code, &builder, AIE2P_CORE_DESCRIPTOR_REF_LOCK_RELEASE_IMMEDIATE,
      worker->completion_selector, 1));
  loom_block_t* park = NULL;
  IREE_RETURN_IF_ERROR(loom_region_append_block(
      code->module, loom_low_func_def_body(function), &park));
  loom_op_t* branch = NULL;
  IREE_RETURN_IF_ERROR(loom_low_br_build(&builder, park, NULL, 0,
                                         LOOM_LOCATION_UNKNOWN, &branch));
  loom_builder_set_block(&builder, park);
  loom_value_id_t unused = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_aie2p_worker_op(
      code, &builder, AIE2P_CORE_DESCRIPTOR_REF_STREAM_READ_I32, NULL, 0,
      loom_named_attr_slice_empty(), &code->scalar_type, &unused));
  return loom_low_br_build(&builder, park, NULL, 0, LOOM_LOCATION_UNKNOWN,
                           &branch);
}

static iree_status_t loom_aie2p_native_program_frame(
    loom_aie2p_native_context_t* context, loom_builder_t* builder,
    const loom_pipeline_realization_t* realization, iree_host_size_t engine,
    loom_value_id_t* out_frame) {
  loom_op_t *size = NULL, *allocation = NULL;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(
      builder, loom_attr_i64(context->cursor_frame_byte_lengths[engine]),
      loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET), LOOM_LOCATION_UNKNOWN, &size));
  IREE_RETURN_IF_ERROR(loom_buffer_alloca_build(
      builder, 0, LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE, LOOM_VALUE_ID_INVALID,
      sizeof(uint32_t), loom_index_constant_result(size), loom_type_buffer(),
      LOOM_LOCATION_UNKNOWN, &allocation));
  *out_frame = loom_buffer_alloca_result(allocation);
  return loom_aie2p_native_initialize_cursors(
      context, builder, *out_frame, engine,
      realization->invocations.entries[0]);
}

static iree_status_t loom_aie2p_native_retain_plan(
    loom_aie2p_native_context_t* context, iree_arena_allocator_t* arena,
    loom_aie2p_execution_plan_t* plan) {
  const iree_host_size_t tile_count =
      loom_xdna_array_physical_tile_count(context->family);
  loom_aie2p_execution_tile_t* tiles = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->pass->arena, tile_count, sizeof(*tiles), (void**)&tiles));
  for (iree_host_size_t i = 0; i < tile_count; ++i) {
    const loom_aie2p_native_tile_t* tile = &context->tiles[i];
    tiles[i] = (loom_aie2p_execution_tile_t){
        .memory_length =
            tile->pool_index == UINT32_MAX
                ? 0
                : loom_source_storage_packing_requirement(
                      context->inventory.pools[tile->pool_index].packing)
                      .byte_length,
        .lock_count = tile->next_lock,
        .descriptor_counts = {tile->descriptor_counts[0],
                              tile->descriptor_counts[1]},
        .mm2s_count = tile->mm2s_count,
        .s2mm_count = tile->s2mm_count,
    };
  }
  const loom_aie2p_execution_plan_t selected = {
      .tiles = tiles,
      .routing = context->routing,
      .routes = context->routes,
      .route_lifetimes = context->route_lifetimes,
      .route_lifetime_count = context->route_lifetime_count,
      .control_sources = context->control_sources,
      .control_destination_sources = context->control_destination_sources,
      .column_command_packets = context->column_command_packets,
      .control_paths = context->control_paths,
      .switches = context->switches,
      .connections = context->connections,
  };
  IREE_RETURN_IF_ERROR(
      loom_aie2p_execution_plan_copy_resources(&selected, 0, arena, plan));
  loom_aie2p_native_retain_code_carriers(context, plan);
  context->plan = plan;
  return iree_ok_status();
}

iree_status_t loom_aie2p_native_emit_programs(
    void* user_data, loom_rewriter_t* rewriter,
    const loom_pipeline_realization_t* realization, bool* out_valid) {
  loom_aie2p_native_context_t* context = user_data;
  *out_valid = false;
  const loom_value_id_t** state_arguments = NULL;
  iree_host_size_t* preparation_engines = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->pass->arena, realization->invocations.worker_count,
      sizeof(*state_arguments), (void**)&state_arguments));
  for (iree_host_size_t i = 0; i < realization->invocations.worker_count; ++i) {
    state_arguments[i] = &context->workers[i].cursor_state_argument;
    const loom_aie2p_native_input_t* input = context->workers[i].input;
    if (input && (input->address_count || input->repeat)) {
      if (!preparation_engines) {
        IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
            rewriter->arena, realization->invocations.worker_count,
            sizeof(*preparation_engines), (void**)&preparation_engines));
        for (iree_host_size_t j = 0; j < realization->invocations.worker_count;
             ++j) {
          preparation_engines[j] = IREE_HOST_SIZE_MAX;
        }
      }
      preparation_engines[i] = context->core_engines[input->controller];
    }
  }
  context->code.realization = realization;
  iree_arena_allocator_t* owner_arena = realization->version_owner
                                            ? realization->version_owner->arena
                                            : rewriter->arena;
  loom_pipeline_entry_scope_t* scope = NULL;
  IREE_RETURN_IF_ERROR(loom_pipeline_entry_scope_allocate(
      &loom_aie2p_execution_plan_type, &realization->invocations.lifetimes,
      realization->invocations.count, owner_arena, &scope));
  const loom_type_t frame_type = loom_type_buffer();
  const loom_pipeline_control_options_t options = {
      .retain_phase_calls = true,
      .worker_engines = context->core_engines,
      .preparation_engines = preparation_engines,
      .boundary_workers = context->distribution_controllers,
      .state_types = &frame_type,
      .state_count = 1,
      .worker_state_arguments = state_arguments,
      .diagnostic_emitter = context->pass->diagnostic_emitter,
      .emit = {.prepare_worker = loom_aie2p_native_program_prepare,
               .boundary = loom_aie2p_native_program_boundary,
               .collective_begin = loom_aie2p_native_collective_begin,
               .collective_end = loom_aie2p_native_collective_end,
               .user_data = context}};
  loom_pipeline_control_function_t* functions = NULL;
  IREE_RETURN_IF_ERROR(loom_pipeline_control_materialize(
      rewriter, realization, &context->execution, scope, &options, &functions));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      context->pass->arena, context->execution.engine_count,
      sizeof(*context->programs), (void**)&context->programs));
  for (iree_host_size_t engine = 0; engine < context->execution.engine_count;
       ++engine) {
    context->programs[engine] = (loom_func_like_t){0};
    const iree_host_size_t index =
        loom_pipeline_execution_index(&context->execution, 0, engine);
    if (index == IREE_HOST_SIZE_MAX) {
      continue;
    }
    const loom_pipeline_control_function_t* projected = &functions[index];
    // Source arguments precede generated state in the retained ABI. DMA
    // materialization removes supported external buffer captures; observing
    // their metadata still requires a caller value that this entry cannot
    // supply. Never substitute private cursor storage for that buffer.
    if (projected->argument_count &&
        projected->arguments[0] < context->binding_count) {
      return loom_aie2p_native_reject(
          context, realization->function.op,
          IREE_SV("external buffer arguments used only through DMA endpoints"));
    }
    const iree_host_size_t representative = context->execution.workers[engine];
    const loom_location_id_t location =
        realization->workers[representative].source->declaration->location;
    context->code.worker_index = representative;
    loom_symbol_ref_t complete;
    IREE_RETURN_IF_ERROR(loom_aie2p_native_program_completion(
        context, &context->workers[representative], &complete));
    loom_symbol_ref_t symbol;
    IREE_RETURN_IF_ERROR(loom_aie2p_worker_symbol(&context->code, &symbol));
    loom_builder_enter_region(&rewriter->builder, NULL, rewriter->module->body);
    loom_op_t* entry = NULL;
    IREE_RETURN_IF_ERROR(loom_func_def_build(
        &rewriter->builder, 0, 0, 0, 0, 0, 0, 0, 0, loom_symbol_ref_null(),
        loom_attr_absent(), 0, loom_named_attr_slice_empty(),
        LOOM_STRING_ID_INVALID, loom_named_attr_slice_empty(), symbol, NULL, 0,
        /*signature_flags=*/iree_const_byte_span_empty(), NULL, 0, NULL, 0,
        loom_parameterized_attr_array_empty(), NULL, 0, location, &entry));
    const loom_func_like_t function =
        loom_func_like_cast(rewriter->module, entry);
    loom_target_function_version_t* version = NULL;
    IREE_RETURN_IF_ERROR(loom_pipeline_realization_register_helper(
        context->code.module, realization, representative, function,
        context->pass->diagnostic_emitter, &version));
    if (version != NULL) {
      loom_pipeline_entry_binding_t* binding = NULL;
      IREE_RETURN_IF_ERROR(
          iree_arena_allocate(realization->version_owner->arena,
                              sizeof(*binding), (void**)&binding));
      *binding = *projected->entry;
      binding->role = LOOM_PIPELINE_ENTRY_ROOT;
      version->pipeline_entry = binding;
    }
    loom_builder_enter_region(&rewriter->builder, entry,
                              loom_func_def_body(entry));
    // Physical materialization erased source buffer captures. Only the
    // invocation-private frame survives when the entry has advancing cursors.
    loom_value_id_t frame = LOOM_VALUE_ID_INVALID;
    if (projected->argument_count) {
      IREE_RETURN_IF_ERROR(loom_aie2p_native_program_frame(
          context, &rewriter->builder, realization, engine, &frame));
    }
    loom_op_t* call = NULL;
    IREE_RETURN_IF_ERROR(
        loom_func_call_build(&rewriter->builder, 0, 0, 0, 0,
                             loom_func_like_callee(projected->function), &frame,
                             projected->argument_count, NULL, 0, NULL, 0,
                             LOOM_LOCATION_UNKNOWN, &call));
    IREE_RETURN_IF_ERROR(
        loom_low_invoke_build(&rewriter->builder, 0, 0, 0, 0, complete, NULL, 0,
                              NULL, 0, NULL, 0, LOOM_LOCATION_UNKNOWN, &call));
    IREE_RETURN_IF_ERROR(loom_func_return_build(&rewriter->builder, NULL, 0,
                                                LOOM_LOCATION_UNKNOWN, &call));
    context->programs[engine] = function;
  }
  IREE_RETURN_IF_ERROR(loom_aie2p_native_retain_plan(
      context, owner_arena, (loom_aie2p_execution_plan_t*)scope));
  *out_valid = true;
  return iree_ok_status();
}
