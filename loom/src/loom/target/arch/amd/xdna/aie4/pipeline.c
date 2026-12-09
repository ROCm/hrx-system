// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/pipeline.h"

#include "loom/codegen/low/builder.h"
#include "loom/error/parameter.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/pipeline/ops.h"
#include "loom/pass/builder.h"
#include "loom/target/arch/amd/xdna/aie4/array_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/layout.h"
#include "loom/target/arch/amd/xdna/aie4/profile.h"
#include "loom/target/arch/amd/xdna/array/abi_layout.h"
#include "loom/target/arch/amd/xdna/array/invocation.h"
#include "loom/target/arch/amd/xdna/array/kernel_realization.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"

typedef struct loom_aie4_action_t {
  // Selected native instruction.
  uint32_t descriptor;
  // Source effect used for diagnostics on the resulting array instruction.
  loom_location_id_t location;
  // Descriptor immediates in instruction field order.
  uint64_t fields[6];
} loom_aie4_action_t;

typedef struct loom_aie4_pipeline_t {
  // Pass owning temporary selection and source diagnostics.
  loom_pass_t* pass;
  // Admitted physical partition.
  loom_xdna_array_family_t family;
  // Placed SRAM selectable by construction.
  loom_pipeline_realization_inventory_t inventory;
  // Number of incoming buffer arguments, including unused arguments.
  uint16_t binding_count;
  // Physical storage by invocation channel.
  loom_xdna_channel_storage_t* channels;
  // Ordered finite actions.
  loom_aie4_action_t* actions;
  // Admitted prefix of actions.
  iree_host_size_t count;
} loom_aie4_pipeline_t;

static iree_status_t loom_aie4_reject(loom_pass_t* pass, const loom_op_t* op,
                                      iree_string_view_t requirement) {
  const loom_diagnostic_param_t params[] = {loom_param_string(requirement)};
  const loom_diagnostic_emission_t emission = {
      .op = op,
      .error = LOOM_ERR_XDNA_051,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params)};
  return iree_diagnostic_emit(pass->diagnostic_emitter, &emission);
}

// Consume the canonical copy and channel ownership facts. A borrowed view's
// projection is relative to its admitted FIFO slot, while an external view
// is relative to the caller's binding.
static bool loom_aie4_select_copy(loom_aie4_pipeline_t* pipeline,
                                  const loom_module_t* module,
                                  const loom_pipeline_realization_t* source,
                                  const loom_pipeline_worker_t* worker,
                                  const loom_movement_request_t* copy,
                                  const uint32_t* slots) {
  const bool load =
      copy->source.memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL;
  const loom_movement_endpoint_t* external = load ? &copy->source : &copy->dest;
  const loom_movement_endpoint_t* local = load ? &copy->dest : &copy->source;
  const uint64_t length = copy->transferred_byte_count;
  if (copy->kind != LOOM_MOVEMENT_KIND_KERNEL_ASYNC_COPY ||
      !iree_any_bit_set(copy->flags, LOOM_MOVEMENT_REQUEST_STATIC_TRANSFER) ||
      external->memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL ||
      local->memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP ||
      !iree_any_bit_set(external->flags, LOOM_MOVEMENT_ENDPOINT_STATIC_BEGIN) ||
      external->static_begin_byte_offset < 0 || length > UINT32_MAX ||
      (uint64_t)external->static_begin_byte_offset >
          (UINT64_C(1) << 57) - length ||
      loom_movement_endpoint_minimum_byte_alignment(external) < 4) {
    return false;
  }
  const loom_type_t endpoints[] = {external->type, local->type};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(endpoints); ++i) {
    loom_storage_geometry_t geometry;
    loom_storage_geometry_span_t span;
    if (!loom_storage_geometry_query(&worker->facts.context, module,
                                     endpoints[i], &geometry) ||
        !loom_storage_geometry_measure(&geometry, 0, &span) ||
        !loom_storage_geometry_span_is_dense(&span)) {
      return false;
    }
  }
  const loom_block_t* entry =
      loom_region_entry_block(loom_func_like_body(source->function));
  const loom_value_t* root =
      loom_module_value(module, external->byte_origin_value_id);
  if (!loom_value_is_block_arg(root) || loom_value_def_block(root) != entry) {
    return false;
  }
  const loom_view_region_t* view;
  loom_channel_payload_record_t record;
  if (!loom_channel_completion_try_lookup_payload_record(
          &worker->completion, local->value_id, &record) ||
      !loom_view_region_table_try_lookup(
          &worker->asynchronous.movement.view_regions, local->value_id,
          &view) ||
      !loom_symbolic_expr_is_constant(&view->projection_byte_offset)) {
    return false;
  }
  const loom_channel_identity_t* identity =
      loom_channel_plan_channel(&worker->channels, record.value_id);
  const iree_host_size_t channel =
      loom_pipeline_invocations_channel_index(&source->invocations, identity);
  const loom_xdna_channel_storage_t storage = pipeline->channels[channel];
  const int64_t projection = view->projection_byte_offset.facts.range_lo;
  if (projection < 0 || (uint64_t)projection + length > storage.length) {
    return false;
  }
  const loom_value_id_t admission =
      loom_channel_plan_admission(&worker->channels, record.value_id);
  const uint32_t slot =
      slots[loom_local_value_domain_ordinal(&worker->value_domain, admission)];
  const uint64_t offset =
      storage.offset + slot * storage.stride + (uint64_t)projection;
  const uint64_t address = (uint64_t)external->static_begin_byte_offset;
  if ((offset | address | length) & 3u) {
    return false;
  }
  const uint64_t* tile = pipeline->inventory.memories[storage.pool].coordinates;
  pipeline->actions[pipeline->count++] = (loom_aie4_action_t){
      .descriptor = load ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD
                         : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_STORE,
      .location = copy->op->location,
      .fields = {loom_value_def_index(root), address, tile[0], tile[1], offset,
                 length}};
  return true;
}

// A finite invocation begins with empty FIFOs. Static admissions consume
// exactly the credits associated with their completion prefixes.
typedef struct loom_aie4_cursor_t {
  // Strand whose uncompleted writes form the whole outstanding prefix.
  const loom_pipeline_worker_t* writer;
  // Strand whose uncompleted reads form the whole outstanding prefix.
  const loom_pipeline_worker_t* reader;
  // Number of slots reserved by producers.
  uint64_t reserved;
  // Prefix of records published.
  uint64_t published;
  // Number of slots acquired by consumers.
  uint64_t acquired;
  // Prefix of released records.
  uint64_t released;
} loom_aie4_cursor_t;

typedef struct loom_aie4_progress_t {
  // Next unissued action of this strand.
  iree_host_size_t next;
  // Slot assigned to each record admission in the strand's value domain.
  uint32_t* slots;
} loom_aie4_progress_t;

static bool loom_aie4_advance_channel(const loom_pipeline_realization_t* source,
                                      const loom_pipeline_worker_t* worker,
                                      const loom_channel_plan_action_t* action,
                                      loom_aie4_cursor_t* cursors,
                                      uint32_t* slots) {
  const iree_host_size_t index = loom_pipeline_invocations_channel_index(
      &source->invocations, action->channel);
  loom_aie4_cursor_t* cursor = &cursors[index];
  const uint64_t capacity =
      source->invocations.channels[index].source->capacity;
  const uint32_t credits =
      worker->completion.actions[action - worker->channels.actions].credits;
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
      if (cursor->acquired == cursor->published ||
          (cursor->acquired != cursor->released && cursor->reader != worker)) {
        return false;
      }
      cursor->reader = worker;
      position = cursor->acquired++;
      break;
    case LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH:
      cursor->published += credits;
      return true;
    case LOOM_CHANNEL_PLAN_ACTION_KIND_RELEASE:
      cursor->released += credits;
      return true;
    default:
      IREE_ASSERT_UNREACHABLE("unsupported action admitted to finite FIFO");
  }
  const loom_value_id_t record = loom_op_const_results(action->op)[0];
  slots[loom_local_value_domain_ordinal(&worker->value_domain, record)] =
      (uint32_t)(position % capacity);
  return true;
}

static iree_status_t loom_aie4_select(void* user_data, loom_module_t* module,
                                      const loom_pipeline_realization_t* source,
                                      bool* out_valid) {
  loom_aie4_pipeline_t* pipeline = user_data;
  loom_pass_t* pass = pipeline->pass;
  *out_valid = false;
  if (source->resources.schedule_count || source->resources.composition_count) {
    return loom_aie4_reject(pass, source->function.op,
                            IREE_SV("a flat finite AIE4 construction"));
  }
  const loom_value_id_t* args =
      loom_func_like_arg_ids(source->function, &pipeline->binding_count);
  for (uint16_t i = 0; i < pipeline->binding_count; ++i) {
    if (!loom_type_is_buffer(loom_module_value_type(module, args[i]))) {
      return loom_aie4_reject(
          pass, source->function.op,
          IREE_SV("buffer invocation arguments after specialization"));
    }
  }
  const loom_pipeline_invocations_t* invocations = &source->invocations;
  loom_aie4_cursor_t* cursors;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(pass->arena, invocations->channel_count,
                                sizeof(*cursors), (void**)&cursors));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pass->arena, invocations->channel_count, sizeof(*pipeline->channels),
      (void**)&pipeline->channels));
  for (iree_host_size_t i = 0; i < invocations->channel_count; ++i) {
    const loom_pipeline_invocation_channel_t* channel =
        &invocations->channels[i];
    if (!loom_xdna_channel_storage(channel, &pipeline->channels[i])) {
      return loom_aie4_reject(pass, channel->source->binding,
                              IREE_SV("specialized SRAM channel storage"));
    }
    cursors[i] = (loom_aie4_cursor_t){0};
  }
  loom_aie4_progress_t* progress;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(pass->arena, invocations->worker_count,
                                sizeof(*progress), (void**)&progress));
  iree_host_size_t remaining = 0;
  iree_host_size_t capacity = 0;
  for (iree_host_size_t i = 0; i < invocations->worker_count; ++i) {
    const loom_pipeline_worker_t* worker = &source->workers[i];
    if (worker->rank != 2 || worker->axes[0].count != 1 ||
        worker->axes[1].count != 1 ||
        worker->axes[0].origin >= pipeline->family.column_count ||
        worker->axes[1].origin >= pipeline->family.row_count) {
      return loom_aie4_reject(pass, worker->source->declaration,
                              IREE_SV("one admitted tile per AIE4 strand"));
    }
    if (!worker->transport.steps || worker->transport.repetitions != 1 ||
        worker->transport.induction ||
        worker->completion.requirement !=
            LOOM_CHANNEL_COMPLETION_REQUIREMENT_NONE) {
      return loom_aie4_reject(pass, worker->source->declaration,
                              IREE_SV("a straight-line AIE4 DMA strand"));
    }
    for (iree_host_size_t j = 0; j < worker->transport.count; ++j) {
      const loom_pipeline_transport_step_t* step = &worker->transport.steps[j];
      if (step->kind == LOOM_PIPELINE_TRANSPORT_STEP_TRANSFER) {
        ++capacity;
      }
      if (step->kind != LOOM_PIPELINE_TRANSPORT_STEP_CHANNEL) {
        continue;
      }
      switch (step->source.channel->kind) {
        case LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE:
        case LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE:
        case LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH:
        case LOOM_CHANNEL_PLAN_ACTION_KIND_RELEASE:
          break;
        default:
          return loom_aie4_reject(pass, step->op,
                                  IREE_SV("ordinary FIFO admissions"));
      }
    }
    remaining += worker->transport.count;
    progress[i].next = 0;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        pass->arena, worker->channels.value_count, sizeof(uint32_t),
        (void**)&progress[i].slots));
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(pass->arena, capacity,
                                                 sizeof(*pipeline->actions),
                                                 (void**)&pipeline->actions));
  while (remaining) {
    const iree_host_size_t before = remaining;
    for (iree_host_size_t i = 0; i < invocations->worker_count; ++i) {
      loom_pipeline_worker_t* worker = &source->workers[i];
      loom_aie4_progress_t* cursor = &progress[i];
      if (cursor->next == worker->transport.count) {
        continue;
      }
      loom_local_value_domain_restore(&worker->value_domain);
      while (cursor->next < worker->transport.count) {
        const loom_pipeline_transport_step_t* step =
            &worker->transport.steps[cursor->next];
        if (step->kind == LOOM_PIPELINE_TRANSPORT_STEP_CHANNEL &&
            !loom_aie4_advance_channel(source, worker, step->source.channel,
                                       cursors, cursor->slots)) {
          break;
        }
        if (step->kind == LOOM_PIPELINE_TRANSPORT_STEP_TRANSFER &&
            !loom_aie4_select_copy(pipeline, module, source, worker,
                                   &step->source.transfer->request,
                                   cursor->slots)) {
          loom_local_value_domain_release(&worker->value_domain);
          return loom_aie4_reject(
              pass, step->op,
              IREE_SV("a dense word-aligned transfer between a caller binding "
                      "and a FIFO slot"));
        }
        ++cursor->next;
        --remaining;
      }
      loom_local_value_domain_release(&worker->value_domain);
    }
    if (before == remaining) {
      return loom_aie4_reject(pass, source->function.op,
                              IREE_SV("a finite order of FIFO admissions"));
    }
  }
  *out_valid = true;
  return iree_ok_status();
}

static bool loom_aie4_has_worker_body(const void* user_data,
                                      iree_host_size_t worker_index) {
  return false;
}

static iree_status_t loom_aie4_programs(
    void* user_data, loom_rewriter_t* rewriter,
    const loom_pipeline_realization_t* realization, bool* out_valid) {
  *out_valid = true;
  return iree_ok_status();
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
               : 0),
      visibility, retained ? LOOM_LOW_RETAIN_RETAIN : 0, 0, 0, 0, 0, 0, 0,
      contract, target, LOOM_TARGET_ABI_ARRAY_PROGRAM,
      loom_named_attr_slice_empty(), loom_attr_as_dict(layout),
      LOOM_STRING_ID_INVALID, loom_named_attr_slice_empty(), symbol, NULL, 0,
      NULL, 0, NULL, 0, NULL, 0, location, &entry));
  loom_builder_enter_region(&builder, entry, loom_low_func_def_body(entry));
  const loom_low_descriptor_set_t* set = loom_aie4_array_descriptor_set();
  loom_op_t* op;
  for (iree_host_size_t i = 0; i < pipeline->count; ++i) {
    const loom_aie4_action_t* action = &pipeline->actions[i];
    const loom_low_descriptor_t* descriptor =
        &set->descriptors[action->descriptor];
    const loom_low_descriptor_layout_t* fields =
        loom_low_descriptor_layout(set, descriptor);
    loom_named_attr_t attributes[IREE_ARRAYSIZE(action->fields)];
    for (iree_host_size_t j = 0; j < fields->immediate_count; ++j) {
      const loom_low_immediate_t* field =
          &set->immediates[fields->immediate_start + j];
      IREE_RETURN_IF_ERROR(loom_module_intern_string(
          module,
          loom_low_descriptor_set_string(set, field->field_name_string_ref),
          &attributes[j].name_id));
      attributes[j].value = loom_attr_i64((int64_t)action->fields[j]);
    }
    IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
        &builder, set, descriptor, 0, NULL, 0,
        loom_make_named_attr_slice(attributes, fields->immediate_count), NULL,
        0, NULL, 0, action->location, &op));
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
  if (!target->partition) {
    return loom_aie4_reject(pass, function.op,
                            IREE_SV("an exact AIE4 partition"));
  }
  loom_aie4_pipeline_t state = {
      .pass = pass,
      .family = loom_aie4_data_array(target->partition->column_count)};
  IREE_RETURN_IF_ERROR(
      loom_xdna_array_inventory(&state.family, pass->arena, &state.inventory));
  const loom_pipeline_realization_callback_t callback = {
      .select = loom_aie4_select,
      .has_worker_body = loom_aie4_has_worker_body,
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
  const loom_xdna_array_family_t family = loom_aie4_data_array(
      facts->partition ? facts->partition->column_count : 0);
  return loom_xdna_kernel_realize(facts->partition ? &family : NULL, pass,
                                  module, function);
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
