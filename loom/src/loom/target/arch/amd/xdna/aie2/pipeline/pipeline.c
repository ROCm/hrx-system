// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/pipeline/pipeline.h"

#include <string.h>

#include "iree/base/checked_math.h"
#include "iree/base/internal/math.h"
#include "loom/analysis/channel_completion.h"
#include "loom/analysis/channel_plan.h"
#include "loom/analysis/movement.h"
#include "loom/analysis/source_storage_packing.h"
#include "loom/analysis/storage_geometry.h"
#include "loom/analysis/view_regions.h"
#include "loom/codegen/low/builder.h"
#include "loom/codegen/low/descriptors.h"
#include "loom/error/parameter.h"
#include "loom/ir/local_value_domain.h"
#include "loom/ir/module.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/channel/ops.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/pipeline/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/type_builders.h"
#include "loom/pass/builder.h"
#include "loom/pass/types.h"
#include "loom/target/arch/amd/xdna/aie2/array_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/core_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2/facts.h"
#include "loom/target/arch/amd/xdna/aie2/pipeline/pass.h"
#include "loom/target/arch/amd/xdna/array/abi_layout.h"
#include "loom/target/arch/amd/xdna/array/binding.h"
#include "loom/target/arch/amd/xdna/array/facts.h"
#include "loom/target/arch/amd/xdna/array/invocation.h"
#include "loom/target/arch/amd/xdna/array/worker.h"
#include "loom/target/function_version.h"
#include "loom/transforms/pipeline/realization.h"

// AIE2/Phoenix has no core FIFO registers (AIE2P load_fifo/store_fifo are
// absent from the AIS/LLVM-AIE aie2 target). Channel ownership is realized
// through native compute-tile hardware locks and directly visible data memory
// windows; external transfers use the shim/compute DMA path described by the
// array-program vocabulary. Unsupported storage, placement, and channel forms
// are diagnosed instead of borrowing AIE2P mechanisms.

typedef enum loom_aie2_pipeline_worker_kind_e {
  LOOM_AIE2_PIPELINE_WORKER_CORE = 1,
  LOOM_AIE2_PIPELINE_WORKER_DMA = 2,
} loom_aie2_pipeline_worker_kind_t;

typedef enum loom_aie2_pipeline_action_kind_e {
  LOOM_AIE2_PIPELINE_ACTION_PROGRAM_RUN = 1,
  LOOM_AIE2_PIPELINE_ACTION_DMA_LOAD = 2,
  LOOM_AIE2_PIPELINE_ACTION_DMA_STORE = 3,
} loom_aie2_pipeline_action_kind_t;

typedef struct loom_aie2_pipeline_channel_t {
  const loom_pipeline_resource_channel_t* source;
  loom_xdna_channel_storage_t storage;
  loom_xdna_tile_coordinate_t owner;
  uint16_t free_lock;
  uint16_t ready_lock;
} loom_aie2_pipeline_channel_t;

typedef struct loom_aie2_pipeline_worker_t {
  loom_aie2_pipeline_worker_kind_t kind;
  const loom_pipeline_worker_t* source;
  loom_xdna_tile_coordinate_t tile;
  uint32_t phase;
  loom_xdna_worker_storage_t captures;
  // DMA fields for a descriptor-only transport worker.
  bool dma_load;
  uint32_t binding;
  uint64_t binding_offset;
  uint32_t tile_offset;
  uint32_t length;
  uint16_t acquire_lock;
  uint16_t release_lock;
  uint32_t word_values[6];
  iree_host_size_t action;
} loom_aie2_pipeline_worker_t;

typedef struct loom_aie2_pipeline_action_t {
  loom_aie2_pipeline_action_kind_t kind;
  loom_location_id_t location;
  loom_xdna_tile_coordinate_t tile;
  iree_host_size_t worker;
  // program.run reserves the tile's resident data extent.
  uint32_t storage_bytes;
  // dma.load / dma.store immediate values.
  uint32_t binding;
  uint64_t binding_offset;
  uint32_t tile_offset;
  uint32_t length;
  uint16_t acquire_lock;
  uint16_t release_lock;
  uint32_t word_values[6];
} loom_aie2_pipeline_action_t;

typedef struct loom_aie2_pipeline_t {
  loom_pass_t* pass;
  const loom_aie2_target_facts_t* target;
  const loom_xdna_array_family_t* family;
  loom_pipeline_realization_inventory_t inventory;
  uint16_t binding_count;
  uint16_t* tile_next_lock;
  uint32_t* tile_storage_bytes;
  loom_aie2_pipeline_channel_t* channels;
  loom_aie2_pipeline_worker_t* workers;
  loom_aie2_pipeline_action_t* actions;
  iree_host_size_t action_count;
  iree_host_size_t* group_starts;
  iree_host_size_t* group_counts;
  iree_host_size_t group_count;
  iree_host_size_t phase_count;
  uint32_t next_name;
} loom_aie2_pipeline_t;

typedef struct loom_aie2_worker_code_t {
  loom_module_t* module;
  iree_arena_allocator_t* arena;
  const loom_pipeline_realization_t* realization;
  iree_host_size_t worker_index;
  iree_diagnostic_emitter_t diagnostic_emitter;
  const loom_low_descriptor_set_t* descriptors;
  loom_string_id_t contract;
  loom_type_t scalar_type;
  loom_type_t address_type;
  loom_string_id_t integer_name;
  loom_string_id_t displacement_name;
  loom_string_id_t lock_name;
  uint32_t next_name;
} loom_aie2_worker_code_t;

typedef struct loom_aie2_channel_emitter_t {
  loom_aie2_pipeline_t* pipeline;
  const loom_pipeline_realization_t* realization;
  iree_host_size_t worker_index;
  const loom_pipeline_worker_t* source;
  const loom_channel_plan_action_t* actions;
  const uint32_t* action_channels;
  uint32_t* reader_state;
  uint32_t* writer_state;
  loom_value_id_t origin;
  loom_symbol_ref_t acquire_helpers[64];
  loom_symbol_ref_t release_helpers[64];
  loom_symbol_ref_t* base_helpers;
  loom_aie2_worker_code_t* code;
} loom_aie2_channel_emitter_t;

static iree_status_t loom_aie2_worker_code_initialize(
    loom_aie2_pipeline_t* pipeline, loom_module_t* module,
    loom_aie2_worker_code_t* out_code) {
  *out_code = (loom_aie2_worker_code_t){
      .module = module,
      .arena = pipeline->pass->arena,
      .descriptors = loom_aie2_core_descriptor_set(),
  };
  IREE_RETURN_IF_ERROR(loom_module_intern_string(
      module, IREE_SV("amd.xdna.aie2.core"), &out_code->contract));
  IREE_RETURN_IF_ERROR(
      loom_module_intern_string(module, IREE_SV("i"), &out_code->integer_name));
  IREE_RETURN_IF_ERROR(loom_module_intern_string(module, IREE_SV("imm"),
                                                 &out_code->displacement_name));
  IREE_RETURN_IF_ERROR(
      loom_module_intern_string(module, IREE_SV("id"), &out_code->lock_name));
  IREE_RETURN_IF_ERROR(loom_low_build_register_type(out_code->descriptors,
                                                    AIE2_CORE_REG_CLASS_ID_ER,
                                                    1, &out_code->scalar_type));
  return loom_low_build_register_type(out_code->descriptors,
                                      AIE2_CORE_REG_CLASS_ID_EP, 1,
                                      &out_code->address_type);
}

static iree_status_t loom_aie2_worker_helper(
    loom_aie2_worker_code_t* code, const loom_type_t* arguments,
    iree_host_size_t argument_count, const loom_type_t* results,
    iree_host_size_t result_count, loom_builder_t* builder,
    loom_symbol_ref_t* out_symbol, loom_op_t** out_function) {
  IREE_RETURN_IF_ERROR(loom_xdna_worker_symbol(code->module, "aie2",
                                               &code->next_name, out_symbol));
  return loom_xdna_worker_define_helper(
      code->module, code->realization, code->worker_index,
      code->diagnostic_emitter, code->contract, *out_symbol, arguments,
      argument_count, results, result_count, builder, out_function);
}

static iree_status_t loom_aie2_worker_op(
    loom_aie2_worker_code_t* code, loom_builder_t* builder, uint32_t descriptor,
    const loom_value_id_t* operands, iree_host_size_t operand_count,
    loom_named_attr_slice_t attributes, const loom_type_t* result_type,
    loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
      builder, code->descriptors, &code->descriptors->descriptors[descriptor],
      0, operands, operand_count, attributes, result_type, result_type ? 1 : 0,
      NULL, 0, LOOM_LOCATION_UNKNOWN, &op));
  if (out_value) {
    *out_value = loom_op_results(op)[0];
  }
  return iree_ok_status();
}

static iree_status_t loom_aie2_worker_constant(loom_aie2_worker_code_t* code,
                                               loom_builder_t* builder,
                                               int32_t value,
                                               loom_value_id_t* out_value) {
  const loom_named_attr_t attribute = {.name_id = code->integer_name,
                                       .value = loom_attr_i64(value)};
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_const(
      builder, code->descriptors,
      &code->descriptors->descriptors
           [AIE2_CORE_DESCRIPTOR_REF_MOVXM_LNG_CG_BANK_MMVSCLDSTCG_ER],
      loom_make_named_attr_slice(&attribute, 1), code->scalar_type,
      LOOM_LOCATION_UNKNOWN, &op));
  *out_value = loom_low_const_result(op);
  return iree_ok_status();
}

static iree_status_t loom_aie2_address_helper(loom_aie2_worker_code_t* code,
                                              uint32_t address,
                                              loom_location_id_t location,
                                              loom_symbol_ref_t* out_symbol) {
  loom_builder_t builder;
  loom_op_t* function = NULL;
  IREE_RETURN_IF_ERROR(loom_aie2_worker_helper(
      code, NULL, 0, &code->address_type, 1, &builder, out_symbol, &function));
  loom_named_attr_t immediate = {.name_id = code->integer_name,
                                 .value = loom_attr_i64(address)};
  loom_op_t* value = NULL;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_const(
      &builder, code->descriptors,
      &code->descriptors->descriptors
           [AIE2_CORE_DESCRIPTOR_REF_MOVXM_LNG_CG_BANK_MMVSCLDSTCG_EP],
      loom_make_named_attr_slice(&immediate, 1), code->address_type, location,
      &value));
  loom_op_t* ret = NULL;
  return loom_low_return_build(&builder, loom_op_results(value), 1, location,
                               &ret);
}

static iree_status_t loom_aie2_lock_helper(loom_aie2_worker_code_t* code,
                                           uint32_t descriptor,
                                           uint16_t selector,
                                           loom_symbol_ref_t* out_symbol) {
  loom_builder_t builder;
  loom_op_t* function = NULL;
  const loom_type_t argument = code->scalar_type;
  IREE_RETURN_IF_ERROR(loom_aie2_worker_helper(
      code, &argument, 1, NULL, 0, &builder, out_symbol, &function));
  const loom_value_id_t delta =
      loom_region_entry_block(loom_low_func_def_body(function))->arg_ids[0];
  const loom_named_attr_t attribute = {.name_id = code->lock_name,
                                       .value = loom_attr_i64(selector)};
  IREE_RETURN_IF_ERROR(loom_aie2_worker_op(
      code, &builder, descriptor, &delta, 1,
      loom_make_named_attr_slice(&attribute, 1), NULL, NULL));
  return loom_low_return_build(&builder, NULL, 0, LOOM_LOCATION_UNKNOWN,
                               &function);
}

static iree_status_t loom_aie2_invoke_lock(loom_builder_t* builder,
                                           loom_symbol_ref_t helper,
                                           int32_t delta,
                                           loom_location_id_t location) {
  loom_op_t* constant = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
      builder, loom_attr_i64(delta), loom_type_scalar(LOOM_SCALAR_TYPE_I32),
      location, &constant));
  loom_op_t* invoke = NULL;
  return loom_low_invoke_build(builder, 0, 0, 0, 0, helper,
                               loom_op_results(constant), 1, NULL, 0, NULL, 0,
                               location, &invoke);
}

static iree_status_t loom_aie2_channel_action(
    void* user_data, loom_rewriter_t* rewriter,
    const loom_channel_plan_action_t* action, loom_value_id_t* state,
    iree_host_size_t state_count, loom_value_id_t* results) {
  (void)state_count;
  loom_aie2_channel_emitter_t* emitter = user_data;
  loom_aie2_pipeline_t* pipeline = emitter->pipeline;
  loom_builder_t* builder = &rewriter->builder;
  const iree_host_size_t action_index =
      (iree_host_size_t)(action - emitter->actions);
  const iree_host_size_t channel_index = emitter->action_channels[action_index];
  loom_aie2_pipeline_channel_t* channel = &pipeline->channels[channel_index];
  const loom_pipeline_worker_t* worker = emitter->source;
  const loom_aie2_pipeline_worker_t* selected =
      &pipeline->workers[emitter->worker_index];
  const loom_xdna_address_window_t* window = loom_xdna_array_load_window(
      pipeline->family, selected->tile, channel->owner);
  if (!window) {
    return loom_xdna_worker_reject(
        pipeline->pass, action->op,
        IREE_SV("channel storage directly visible from its AIE2 worker"));
  }
  const uint64_t capacity = channel->source->capacity;
  const loom_location_id_t location = action->op->location;
  switch (action->kind) {
    case LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE:
    case LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE: {
      const bool write = action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE;
      const uint16_t selector =
          window->lock_selector_base +
          (write ? channel->free_lock : channel->ready_lock);
      loom_symbol_ref_t* helper = write ? &emitter->acquire_helpers[selector]
                                        : &emitter->acquire_helpers[selector];
      if (!loom_symbol_ref_is_valid(*helper)) {
        IREE_RETURN_IF_ERROR(loom_aie2_lock_helper(
            emitter->code, AIE2_CORE_DESCRIPTOR_REF_ACQ_MLOCKID_IMM, selector,
            helper));
      }
      IREE_RETURN_IF_ERROR(
          loom_aie2_invoke_lock(builder, *helper, -1, location));
      loom_value_id_t record = emitter->origin;
      uint32_t* cursor = write ? &emitter->writer_state[channel_index]
                               : &emitter->reader_state[channel_index];
      if (capacity > 1) {
        const uint32_t state_index = *cursor;
        IREE_RETURN_IF_ERROR(loom_xdna_worker_cursor_advance(
            builder, channel->storage.stride, capacity, emitter->origin,
            state[state_index], location, &record, &state[state_index]));
      }
      results[0] = record;
      const loom_value_id_t payload = loom_op_results(action->op)[1];
      if (!loom_module_value_has_uses(rewriter->module, payload)) {
        return iree_ok_status();
      }
      loom_symbol_ref_t* base = &emitter->base_helpers[channel_index];
      const uint32_t address = window->base + channel->storage.offset;
      if (!loom_symbol_ref_is_valid(*base)) {
        IREE_RETURN_IF_ERROR(
            loom_aie2_address_helper(emitter->code, address, location, base));
      }
      loom_value_id_t buffer = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_xdna_worker_storage_base(
          builder, *base, address, location, &buffer));
      loom_op_t* view = NULL;
      IREE_RETURN_IF_ERROR(loom_buffer_view_build(
          builder, buffer, record,
          loom_module_value_type(rewriter->module, payload), location, &view));
      results[1] = loom_buffer_view_result(view);
      return iree_ok_status();
    }
    case LOOM_CHANNEL_PLAN_ACTION_KIND_WAIT: {
      const loom_value_id_t payload = loom_op_results(action->op)[0];
      if (!loom_module_value_has_uses(rewriter->module, payload)) {
        return iree_ok_status();
      }
      const loom_value_id_t record = loom_channel_wait_read(action->op);
      loom_symbol_ref_t* base = &emitter->base_helpers[channel_index];
      const uint32_t address = window->base + channel->storage.offset;
      if (!loom_symbol_ref_is_valid(*base)) {
        IREE_RETURN_IF_ERROR(
            loom_aie2_address_helper(emitter->code, address, location, base));
      }
      loom_value_id_t buffer = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_xdna_worker_storage_base(
          builder, *base, address, location, &buffer));
      loom_op_t* view = NULL;
      IREE_RETURN_IF_ERROR(loom_buffer_view_build(
          builder, buffer, record,
          loom_module_value_type(rewriter->module, payload), location, &view));
      results[0] = loom_buffer_view_result(view);
      return iree_ok_status();
    }
    case LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH:
    case LOOM_CHANNEL_PLAN_ACTION_KIND_RELEASE: {
      const iree_host_size_t action_ordinal =
          (iree_host_size_t)(action - emitter->actions);
      const uint32_t credits =
          worker->completion.actions[action_ordinal].credits;
      if (!credits) {
        return iree_ok_status();
      }
      const bool publish =
          action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH;
      const uint16_t selector =
          window->lock_selector_base +
          (publish ? channel->ready_lock : channel->free_lock);
      loom_symbol_ref_t* helper = &emitter->release_helpers[selector];
      if (!loom_symbol_ref_is_valid(*helper)) {
        IREE_RETURN_IF_ERROR(loom_aie2_lock_helper(
            emitter->code, AIE2_CORE_DESCRIPTOR_REF_REL_MLOCKID_IMM, selector,
            helper));
      }
      return loom_aie2_invoke_lock(builder, *helper, (int32_t)credits,
                                   location);
    }
    default:
      return loom_xdna_worker_reject(
          pipeline->pass, action->op,
          IREE_SV("AIE2 channel ownership actions without copy, fanout, "
                  "selection, or dynamic channel transport"));
  }
}

static iree_status_t loom_aie2_pipeline_validate_channels(
    loom_aie2_pipeline_t* pipeline, loom_module_t* module,
    const loom_pipeline_realization_t* source, bool* out_valid) {
  *out_valid = false;
  loom_pass_t* pass = pipeline->pass;
  const loom_pipeline_invocations_t* invocations = &source->invocations;
  const iree_host_size_t tile_count =
      loom_xdna_array_physical_tile_count(pipeline->family);
  for (iree_host_size_t i = 0; i < invocations->channel_count; ++i) {
    const loom_pipeline_invocation_channel_t* occurrence =
        &invocations->channels[i];
    const loom_pipeline_resource_channel_t* channel = occurrence->source;
    if (!occurrence->allocation || !channel->geometry ||
        !loom_xdna_channel_storage(occurrence,
                                   &pipeline->channels[i].storage)) {
      return loom_xdna_worker_reject(
          pass, channel->binding,
          IREE_SV("invocation-owned compute-tile SRAM channel storage"));
    }
    const loom_xdna_channel_storage_t storage = pipeline->channels[i].storage;
    if (storage.pool >= pipeline->inventory.pool_count ||
        storage.pool >= pipeline->inventory.memory_count) {
      return loom_xdna_worker_reject(
          pass, channel->binding,
          IREE_SV("an admitted NPU1 memory selection for channel storage"));
    }
    const uint64_t* coordinates =
        pipeline->inventory.memories[storage.pool].coordinates;
    const loom_xdna_tile_coordinate_t owner = {(uint16_t)coordinates[0],
                                               (uint16_t)coordinates[1]};
    const loom_xdna_tile_facts_t* tile =
        loom_xdna_array_tile_facts(pipeline->family, owner);
    if (!tile || tile->kind != LOOM_XDNA_TILE_KIND_COMPUTE) {
      return loom_xdna_worker_reject(
          pass, channel->binding,
          IREE_SV("compute-tile SRAM for AIE2 channel storage"));
    }
    if (!channel->geometry->slots_disjoint) {
      return loom_xdna_worker_reject(
          pass, channel->binding,
          IREE_SV("disjoint channel record slots for native lock ownership"));
    }
    if (channel->capacity == 0 ||
        channel->capacity > (uint64_t)tile->lock_value_maximum) {
      return loom_xdna_worker_reject(
          pass, channel->binding,
          IREE_SV("channel capacity within the native semaphore value range"));
    }
    const iree_host_size_t tile_index =
        loom_xdna_array_physical_tile_index(pipeline->family, owner);
    (void)tile_count;
    if (pipeline->tile_next_lock[tile_index] > tile->lock_count ||
        tile->lock_count - pipeline->tile_next_lock[tile_index] < 2) {
      return loom_xdna_worker_reject(
          pass, channel->binding,
          IREE_SV("two hardware semaphores per channel within NPU1 tile lock "
                  "capacity"));
    }
    pipeline->channels[i] = (loom_aie2_pipeline_channel_t){
        .source = channel,
        .storage = storage,
        .owner = owner,
        .free_lock = pipeline->tile_next_lock[tile_index]++,
        .ready_lock = pipeline->tile_next_lock[tile_index]++,
    };
  }
  *out_valid = true;
  return iree_ok_status();
}

static iree_status_t loom_aie2_pipeline_select_core_worker(
    loom_aie2_pipeline_t* pipeline, loom_module_t* module,
    const loom_pipeline_realization_t* source, iree_host_size_t worker_index,
    bool* out_valid) {
  *out_valid = false;
  loom_pass_t* pass = pipeline->pass;
  const loom_pipeline_worker_t* worker = &source->workers[worker_index];
  if (worker->channel_repeat || worker->transport.indexed ||
      worker->transport.cohort_count) {
    return loom_xdna_worker_reject(
        pass, worker->source->declaration,
        IREE_SV("static AIE2 channel ownership without channel.copy, fanout "
                "replay, or indexed transport"));
  }
  if (worker->asynchronous && worker->asynchronous->streams) {
    return loom_xdna_worker_reject(
        pass, worker->source->declaration,
        IREE_SV("a separate AIE2 DMA transport worker for external movement"));
  }
  if (worker->graph && worker->graph->has_cycles &&
      worker->channels.action_count) {
    return loom_xdna_worker_reject(
        pass, worker->source->declaration,
        IREE_SV("straight-line AIE2 channel worker without loop-carried "
                "slot cursors"));
  }
  const loom_pipeline_invocations_t* invocations = &source->invocations;
  for (iree_host_size_t i = 0; i < worker->channels.action_count; ++i) {
    const loom_channel_plan_action_t* action = &worker->channels.actions[i];
    if (action->kind != LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE &&
        action->kind != LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE &&
        action->kind != LOOM_CHANNEL_PLAN_ACTION_KIND_WAIT &&
        action->kind != LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH &&
        action->kind != LOOM_CHANNEL_PLAN_ACTION_KIND_RELEASE) {
      return loom_xdna_worker_reject(
          pass, action->op,
          IREE_SV("AIE2 channel ownership actions without copy, fanout, "
                  "selection, or dynamic channel transport"));
    }
    const iree_host_size_t channel_index =
        loom_pipeline_invocations_channel_index(invocations, action->channel);
    if (channel_index >= invocations->channel_count) {
      return loom_xdna_worker_reject(
          pass, action->op,
          IREE_SV("an invocation-owned AIE2 channel protocol"));
    }
    const loom_aie2_pipeline_channel_t* channel =
        &pipeline->channels[channel_index];
    const loom_xdna_address_window_t* window = loom_xdna_array_load_window(
        pipeline->family, pipeline->workers[worker_index].tile, channel->owner);
    if (!window) {
      return loom_xdna_worker_reject(
          pass, action->op,
          IREE_SV("channel storage directly visible from its AIE2 worker"));
    }
  }
  if (worker->completion.requirement !=
      LOOM_CHANNEL_COMPLETION_REQUIREMENT_NONE) {
    return loom_xdna_worker_reject(
        pass, worker->source->declaration,
        IREE_SV("finite FIFO credits with complete ownership actions in each "
                "AIE2 worker"));
  }
  bool valid = false;
  IREE_RETURN_IF_ERROR(loom_xdna_worker_select_storage(
      pass, module, pipeline->family, &pipeline->inventory,
      pipeline->workers[worker_index].tile,
      loom_region_entry_block(loom_func_like_body(source->function)),
      invocations->workers[worker_index].invocation, worker,
      &pipeline->workers[worker_index].captures, &valid));
  if (!valid) {
    return iree_ok_status();
  }
  *out_valid = true;
  return iree_ok_status();
}

static iree_status_t loom_aie2_pipeline_select_dma_worker(
    loom_aie2_pipeline_t* pipeline, loom_module_t* module,
    const loom_pipeline_realization_t* source, iree_host_size_t worker_index,
    bool* out_valid) {
  *out_valid = false;
  loom_pass_t* pass = pipeline->pass;
  const loom_pipeline_worker_t* worker = &source->workers[worker_index];
  const loom_pipeline_invocations_t* invocations = &source->invocations;
  if (worker->channel_repeat || worker->transport.indexed ||
      worker->transport.cohort_count) {
    return loom_xdna_worker_reject(
        pass, worker->source->declaration,
        IREE_SV("one static external DMA record per AIE2 transport worker"));
  }
  const loom_pipeline_transport_step_t* transfer_step = NULL;
  iree_host_size_t transfer_count = 0;
  iree_host_size_t wait_count = 0;
  for (iree_host_size_t i = 0; i < worker->transport.count; ++i) {
    const loom_pipeline_transport_step_t* step = &worker->transport.steps[i];
    if (step->kind == LOOM_PIPELINE_TRANSPORT_STEP_TRANSFER) {
      transfer_step = step;
      ++transfer_count;
    } else if (step->kind == LOOM_PIPELINE_TRANSPORT_STEP_WAIT) {
      ++wait_count;
    }
  }
  if (transfer_count != 1 || wait_count != 1 ||
      worker->channels.action_count != 2) {
    return loom_xdna_worker_reject(
        pass, worker->source->declaration,
        IREE_SV("one static copy, completion wait, and channel ownership "
                "pair per AIE2 DMA transport worker"));
  }
  const loom_channel_plan_action_t* admission = &worker->channels.actions[0];
  const loom_channel_plan_action_t* completion = &worker->channels.actions[1];
  const loom_movement_request_t* copy =
      &transfer_step->source.transfer->request;
  if (copy->kind != LOOM_MOVEMENT_KIND_KERNEL_ASYNC_COPY ||
      !iree_any_bit_set(copy->flags, LOOM_MOVEMENT_REQUEST_STATIC_TRANSFER) ||
      copy->transferred_byte_count <= 0 ||
      copy->transferred_byte_count > UINT32_MAX ||
      (copy->transferred_byte_count & 3)) {
    return loom_xdna_worker_reject(
        pass, copy->op,
        IREE_SV("one word-multiple static transfer between a binding and "
                "channel storage"));
  }
  const uint32_t length = (uint32_t)copy->transferred_byte_count;
  const bool load =
      copy->source.memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL;
  const bool store =
      copy->dest.memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL;
  if (load == store) {
    return loom_xdna_worker_reject(
        pass, copy->op,
        IREE_SV("one external binding to local channel storage direction"));
  }
  const loom_movement_endpoint_t* external = load ? &copy->source : &copy->dest;
  const loom_movement_endpoint_t* local = load ? &copy->dest : &copy->source;
  const loom_channel_plan_action_kind_t expected_admission =
      load ? LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE
           : LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE;
  const loom_channel_plan_action_kind_t expected_completion =
      load ? LOOM_CHANNEL_PLAN_ACTION_KIND_PUBLISH
           : LOOM_CHANNEL_PLAN_ACTION_KIND_RELEASE;
  if (admission->kind != expected_admission ||
      completion->kind != expected_completion ||
      admission->channel != completion->channel) {
    return loom_xdna_worker_reject(
        pass, copy->op,
        IREE_SV("matching reserve/publish or acquire/release actions around "
                "the AIE2 DMA copy"));
  }
  if (worker->completion.actions[0].credits != 0 ||
      worker->completion.actions[1].credits != 1) {
    return loom_xdna_worker_reject(
        pass, completion->op,
        IREE_SV("one single-record publication or reclamation credit for "
                "AIE2 DMA transport"));
  }
  const iree_host_size_t channel_index =
      loom_pipeline_invocations_channel_index(invocations, admission->channel);
  if (channel_index >= invocations->channel_count) {
    return loom_xdna_worker_reject(
        pass, admission->op,
        IREE_SV("an invocation-owned AIE2 channel protocol"));
  }
  loom_aie2_pipeline_channel_t* channel = &pipeline->channels[channel_index];
  if (channel->source->capacity != 1) {
    return loom_xdna_worker_reject(
        pass, admission->op,
        IREE_SV("one static slot for an AIE2 external DMA channel"));
  }
  if (pipeline->workers[worker_index].tile.column != channel->owner.column ||
      pipeline->workers[worker_index].tile.row != channel->owner.row) {
    return loom_xdna_worker_reject(
        pass, worker->source->declaration,
        IREE_SV("DMA transport placed on its channel's compute tile"));
  }
  loom_channel_payload_record_t record;
  const loom_view_region_t* local_view = NULL;
  if (!loom_channel_completion_try_lookup_payload_record(
          &worker->completion, local->value_id, &record) ||
      !loom_view_region_table_try_lookup(
          &worker->asynchronous->movement.view_regions, local->value_id,
          &local_view) ||
      !loom_symbolic_expr_is_constant(&local_view->projection_byte_offset)) {
    return loom_xdna_worker_reject(
        pass, copy->op,
        IREE_SV("a channel payload record with a statically addressed view"));
  }
  const int64_t projection = local_view->projection_byte_offset.facts.range_lo;
  if (projection < 0 ||
      (uint64_t)projection + length > channel->storage.length ||
      (((uint32_t)projection + channel->storage.offset) & 3u)) {
    return loom_xdna_worker_reject(
        pass, copy->op,
        IREE_SV("a word-aligned static span inside one channel record"));
  }
  if (!iree_any_bit_set(external->flags, LOOM_MOVEMENT_ENDPOINT_STATIC_BEGIN) ||
      external->memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL ||
      external->address_alignment < 4) {
    return loom_xdna_worker_reject(
        pass, copy->op,
        IREE_SV("a word-aligned static begin in a caller binding"));
  }
  const loom_block_t* entry =
      loom_region_entry_block(loom_func_like_body(source->function));
  const loom_value_t* root =
      loom_module_value(module, external->byte_origin_value_id);
  if (!loom_value_is_block_arg(root) || loom_value_def_block(root) != entry) {
    return loom_xdna_worker_reject(pass, copy->op,
                                   IREE_SV("an invocation argument binding"));
  }
  const uint32_t binding = loom_value_def_index(root);
  if (binding >= pipeline->binding_count) {
    return loom_xdna_worker_reject(
        pass, copy->op, IREE_SV("an admitted invocation binding ordinal"));
  }
  const int64_t binding_offset = external->static_begin_byte_offset;
  if (binding_offset < 0) {
    return loom_xdna_worker_reject(
        pass, copy->op, IREE_SV("a nonnegative binding byte offset"));
  }
  const loom_xdna_tile_facts_t* shim_tile = loom_xdna_array_tile_facts(
      pipeline->family,
      (loom_xdna_tile_coordinate_t){channel->owner.column, 0});
  if (!shim_tile || shim_tile->kind != LOOM_XDNA_TILE_KIND_SHIM_NOC) {
    return loom_xdna_worker_reject(
        pass, copy->op, IREE_SV("a shim DMA endpoint in the channel column"));
  }
  const loom_xdna_dma_facts_t* shim = &shim_tile->dma;
  loom_storage_geometry_t geometry;
  if (!loom_storage_geometry_query(&worker->facts->context, module,
                                   external->type, &geometry)) {
    return loom_xdna_worker_reject(
        pass, copy->op,
        IREE_SV("static external dimensions and whole aligned DMA words"));
  }
  loom_xdna_array_binding_transfer_t transfer = {0};
  if (geometry.layout_kind != LOOM_VALUE_FACT_ADDRESS_LAYOUT_DENSE) {
    iree_string_view_t reason = iree_string_view_empty();
    if (!loom_xdna_array_resolve_binding_transfer(
            &geometry, geometry.rank, pipeline->family,
            (uint64_t)binding_offset, false, 0, length, 1, shim, &transfer,
            &reason)) {
      return loom_xdna_worker_reject(pass, copy->op, reason);
    }
  } else {
    transfer.byte_length = length;
    transfer.span_byte_length = length;
  }
  const uint64_t advance = (uint64_t)binding_offset + transfer.span_byte_length;
  if (advance > shim->address_maximum || transfer.byte_length != length) {
    return loom_xdna_worker_reject(
        pass, copy->op,
        IREE_SV("a complete binding span in the 48-bit shim address domain"));
  }
  uint32_t word_values[6] = {0};
  if (transfer.dimension_count) {
    if (transfer.dimensions[0].step_size != 1) {
      return loom_xdna_worker_reject(
          pass, copy->op,
          IREE_SV("a contiguous open innermost DMA axis for the AIE2 shim "
                  "word-dimension encoding"));
    }
    for (uint8_t i = 1; i < transfer.dimension_count; ++i) {
      if (i > 3) {
        return loom_xdna_worker_reject(
            pass, copy->op,
            IREE_SV("at most three external DMA iterator dimensions"));
      }
      if (!transfer.dimensions[i - 1].wrap ||
          !transfer.dimensions[i].step_size) {
        return loom_xdna_worker_reject(
            pass, copy->op,
            IREE_SV("nonzero AIE2 shim word wrap and outer step fields"));
      }
      word_values[2 * (i - 1)] = transfer.dimensions[i - 1].wrap;
      word_values[2 * (i - 1) + 1] = transfer.dimensions[i].step_size;
    }
  }
  loom_aie2_pipeline_worker_t* selected = &pipeline->workers[worker_index];
  selected->kind = LOOM_AIE2_PIPELINE_WORKER_DMA;
  selected->dma_load = load;
  selected->binding = binding;
  selected->binding_offset = (uint64_t)binding_offset;
  selected->tile_offset = channel->storage.offset + (uint32_t)projection;
  selected->length = length;
  selected->acquire_lock = load ? channel->free_lock : channel->ready_lock;
  selected->release_lock = load ? channel->ready_lock : channel->free_lock;
  memcpy(selected->word_values, word_values, sizeof(word_values));
  *out_valid = true;
  return iree_ok_status();
}

static iree_status_t loom_aie2_pipeline_assign_phases(
    loom_aie2_pipeline_t* pipeline, const loom_pipeline_realization_t* source,
    bool* out_valid) {
  *out_valid = false;
  loom_pass_t* pass = pipeline->pass;
  const loom_pipeline_invocations_t* invocations = &source->invocations;
  const loom_pipeline_lifetimes_t* lifetimes = &invocations->lifetimes;
  if (lifetimes->loop_depths) {
    for (iree_host_size_t i = 0; i < invocations->count; ++i) {
      if (lifetimes->loop_depths[i]) {
        return loom_xdna_worker_reject(
            pass, invocations->entries[i]->function.op,
            IREE_SV("straight-line AIE2 pipeline without repeated "
                    "construction loops"));
      }
    }
  }
  if (!lifetimes->has_serial) {
    for (iree_host_size_t i = 0; i < invocations->worker_count; ++i) {
      pipeline->workers[i].phase = 0;
    }
    pipeline->phase_count = 1;
    *out_valid = true;
    return iree_ok_status();
  }
  const loom_pipeline_invocation_t* root = invocations->entries[0];
  if (root->resources->strand_count != 0 ||
      root->resources->composition_count != 0 ||
      root->resources->schedule_count != 1) {
    return loom_xdna_worker_reject(
        pass, root->function.op,
        IREE_SV("one top-level serial phase schedule without concurrent root "
                "strands"));
  }
  const loom_pipeline_lifetime_t* nodes = lifetimes->nodes;
  const iree_host_size_t root_node = lifetimes->owners[0];
  iree_host_size_t serial_node = IREE_HOST_SIZE_MAX;
  for (iree_host_size_t child = nodes[0].first_child;
       child != IREE_HOST_SIZE_MAX; child = nodes[child].next_sibling) {
    if (child == root_node &&
        nodes[child].kind == LOOM_PIPELINE_LIFETIME_OWNER) {
      continue;
    }
    if (nodes[child].kind == LOOM_PIPELINE_LIFETIME_SERIAL &&
        serial_node == IREE_HOST_SIZE_MAX) {
      serial_node = child;
      continue;
    }
    return loom_xdna_worker_reject(
        pass, root->function.op,
        IREE_SV("one top-level serial phase schedule without concurrent root "
                "compositions"));
  }
  if (serial_node == IREE_HOST_SIZE_MAX) {
    return loom_xdna_worker_reject(
        pass, root->function.op,
        IREE_SV("one admitted top-level AIE2 serial phase schedule"));
  }
  uint32_t* phases = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pass->arena, lifetimes->count, sizeof(*phases), (void**)&phases));
  memset(phases, 0xff, lifetimes->count * sizeof(*phases));
  uint32_t group_count = 0;
  for (iree_host_size_t phase_node = nodes[serial_node].first_child;
       phase_node != IREE_HOST_SIZE_MAX;
       phase_node = nodes[phase_node].next_sibling) {
    if (nodes[phase_node].kind != LOOM_PIPELINE_LIFETIME_CONCURRENT) {
      return loom_xdna_worker_reject(
          pass, root->function.op,
          IREE_SV("concurrent child phases inside the AIE2 serial schedule"));
    }
    const uint32_t phase = group_count++;
    iree_host_size_t stack_capacity = lifetimes->count;
    iree_host_size_t* stack = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        pass->arena, stack_capacity, sizeof(*stack), (void**)&stack));
    iree_host_size_t stack_size = 0;
    stack[stack_size++] = phase_node;
    while (stack_size) {
      const iree_host_size_t node_index = stack[--stack_size];
      if (phases[node_index] != UINT32_MAX) {
        return loom_xdna_worker_reject(
            pass, root->function.op,
            IREE_SV("a single execution phase for each AIE2 child scope"));
      }
      phases[node_index] = phase;
      if (nodes[node_index].kind == LOOM_PIPELINE_LIFETIME_SERIAL) {
        return loom_xdna_worker_reject(
            pass, root->function.op,
            IREE_SV("no nested serial AIE2 pipeline scopes"));
      }
      for (iree_host_size_t child = nodes[node_index].first_child;
           child != IREE_HOST_SIZE_MAX; child = nodes[child].next_sibling) {
        if (stack_size == stack_capacity) {
          return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                  "AIE2 pipeline lifetime traversal overflow");
        }
        stack[stack_size++] = child;
      }
    }
  }
  for (iree_host_size_t i = 0; i < invocations->worker_count; ++i) {
    const iree_host_size_t owner = invocations->workers[i].invocation->ordinal;
    const iree_host_size_t node_index = lifetimes->owners[owner];
    if (phases[node_index] == UINT32_MAX) {
      return loom_xdna_worker_reject(
          pass, source->workers[i].source->declaration,
          IREE_SV("a worker belonging to one AIE2 pipeline phase"));
    }
    pipeline->workers[i].phase = phases[node_index];
  }
  pipeline->group_count = group_count;
  pipeline->phase_count = group_count;
  *out_valid = true;
  return iree_ok_status();
}

static iree_status_t loom_aie2_pipeline_build_actions(
    loom_aie2_pipeline_t* pipeline, const loom_pipeline_realization_t* source) {
  loom_pass_t* pass = pipeline->pass;
  const iree_host_size_t worker_count = source->invocations.worker_count;
  const iree_host_size_t tile_count =
      loom_xdna_array_physical_tile_count(pipeline->family);
  uint8_t* tile_used = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pass->arena, tile_count, sizeof(*tile_used), (void**)&tile_used));
  pipeline->actions = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(pass->arena, worker_count,
                                                 sizeof(*pipeline->actions),
                                                 (void**)&pipeline->actions));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pass->arena, worker_count, sizeof(*pipeline->group_starts),
      (void**)&pipeline->group_starts));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pass->arena, worker_count, sizeof(*pipeline->group_counts),
      (void**)&pipeline->group_counts));
  pipeline->action_count = 0;
  pipeline->group_count = 0;
  const iree_host_size_t phase_count = pipeline->phase_count;
  for (iree_host_size_t phase = 0; phase < phase_count; ++phase) {
    memset(tile_used, 0, tile_count * sizeof(*tile_used));
    const iree_host_size_t group_start = pipeline->action_count;
    for (iree_host_size_t i = 0; i < worker_count; ++i) {
      loom_aie2_pipeline_worker_t* worker = &pipeline->workers[i];
      if (worker->phase != phase) {
        continue;
      }
      if (worker->kind == LOOM_AIE2_PIPELINE_WORKER_CORE) {
        const iree_host_size_t tile_index =
            loom_xdna_array_physical_tile_index(pipeline->family, worker->tile);
        if (tile_used[tile_index]) {
          return loom_xdna_worker_reject(
              pass, worker->source->source->declaration,
              IREE_SV("one concurrent AIE2 core worker per compute tile"));
        }
        tile_used[tile_index] = 1;
        loom_aie2_pipeline_action_t* action =
            &pipeline->actions[pipeline->action_count++];
        *action = (loom_aie2_pipeline_action_t){
            .kind = LOOM_AIE2_PIPELINE_ACTION_PROGRAM_RUN,
            .location = worker->source->source->declaration->location,
            .tile = worker->tile,
            .worker = i,
            .storage_bytes = pipeline->tile_storage_bytes[tile_index],
        };
      } else {
        loom_aie2_pipeline_action_t* action =
            &pipeline->actions[pipeline->action_count++];
        *action = (loom_aie2_pipeline_action_t){
            .kind = worker->dma_load ? LOOM_AIE2_PIPELINE_ACTION_DMA_LOAD
                                     : LOOM_AIE2_PIPELINE_ACTION_DMA_STORE,
            .location = worker->source->source->declaration->location,
            .tile = worker->tile,
            .worker = i,
            .binding = worker->binding,
            .binding_offset = worker->binding_offset,
            .tile_offset = worker->tile_offset,
            .length = worker->length,
            .acquire_lock = worker->acquire_lock,
            .release_lock = worker->release_lock,
        };
        memcpy(action->word_values, worker->word_values,
               sizeof(action->word_values));
      }
      worker->action = pipeline->action_count - 1;
    }
    const iree_host_size_t count = pipeline->action_count - group_start;
    if (count) {
      pipeline->group_starts[pipeline->group_count] = group_start;
      pipeline->group_counts[pipeline->group_count] = count;
      ++pipeline->group_count;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_aie2_pipeline_select(
    void* user_data, loom_module_t* module,
    const loom_pipeline_realization_t* source, bool* out_valid) {
  *out_valid = false;
  loom_aie2_pipeline_t* pipeline = user_data;
  loom_pass_t* pass = pipeline->pass;
  const loom_pipeline_invocations_t* invocations = &source->invocations;
  const loom_pipeline_lifetimes_t* lifetimes = &invocations->lifetimes;
  if (lifetimes->control_step) {
    return loom_xdna_worker_reject(
        pass, lifetimes->control_step->operation,
        IREE_SV("straight-line AIE2 pipeline construction with static "
                "composition and serial phases"));
  }
  uint16_t argument_count = 0;
  const loom_value_id_t* arguments =
      loom_func_like_arg_ids(source->function, &argument_count);
  for (uint16_t i = 0; i < argument_count; ++i) {
    if (!loom_type_is_buffer(loom_module_value_type(module, arguments[i]))) {
      return loom_xdna_worker_reject(
          pass, source->function.op,
          IREE_SV("buffer invocation arguments after specialization"));
    }
  }
  pipeline->binding_count = argument_count;
  const iree_host_size_t tile_count =
      loom_xdna_array_physical_tile_count(pipeline->family);
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pass->arena, invocations->channel_count, sizeof(*pipeline->channels),
      (void**)&pipeline->channels));
  memset(pipeline->channels, 0,
         invocations->channel_count * sizeof(*pipeline->channels));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pass->arena, invocations->worker_count, sizeof(*pipeline->workers),
      (void**)&pipeline->workers));
  memset(pipeline->workers, 0,
         invocations->worker_count * sizeof(*pipeline->workers));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pass->arena, tile_count, sizeof(*pipeline->tile_next_lock),
      (void**)&pipeline->tile_next_lock));
  memset(pipeline->tile_next_lock, 0,
         tile_count * sizeof(*pipeline->tile_next_lock));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pass->arena, tile_count, sizeof(*pipeline->tile_storage_bytes),
      (void**)&pipeline->tile_storage_bytes));
  memset(pipeline->tile_storage_bytes, 0,
         tile_count * sizeof(*pipeline->tile_storage_bytes));
  for (iree_host_size_t i = 0; i < pipeline->inventory.memory_count; ++i) {
    const loom_pipeline_resource_memory_t* memory =
        &pipeline->inventory.memories[i];
    if (memory->rank != 2) {
      continue;
    }
    const loom_xdna_tile_coordinate_t coordinate = {
        (uint16_t)memory->coordinates[0], (uint16_t)memory->coordinates[1]};
    if (!loom_xdna_array_coordinate_admitted(pipeline->family, coordinate)) {
      continue;
    }
    const uint32_t pool = memory->pool_index;
    if (pool >= pipeline->inventory.pool_count ||
        !pipeline->inventory.pools[pool].packing) {
      continue;
    }
    const loom_source_storage_packing_requirement_t requirement =
        loom_source_storage_packing_requirement(
            pipeline->inventory.pools[pool].packing);
    if (requirement.byte_length > UINT32_MAX) {
      return loom_xdna_worker_reject(
          pass, source->function.op,
          IREE_SV("tile-local data storage within the NPU1 address domain"));
    }
    const iree_host_size_t tile_index =
        loom_xdna_array_physical_tile_index(pipeline->family, coordinate);
    pipeline->tile_storage_bytes[tile_index] =
        (uint32_t)requirement.byte_length;
  }
  bool valid = false;
  IREE_RETURN_IF_ERROR(
      loom_aie2_pipeline_validate_channels(pipeline, module, source, &valid));
  if (!valid) {
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0; i < invocations->worker_count; ++i) {
    const loom_pipeline_worker_t* worker = &source->workers[i];
    if (worker->rank != 2 || worker->axes[0].count != 1 ||
        worker->axes[1].count != 1 ||
        worker->axes[0].origin >= pipeline->family->column_count ||
        worker->axes[1].origin >= pipeline->family->row_count) {
      return loom_xdna_worker_reject(
          pass, worker->source->declaration,
          IREE_SV("one admitted NPU1 tile per AIE2 strand"));
    }
    const loom_xdna_tile_coordinate_t tile = {(uint16_t)worker->axes[0].origin,
                                              (uint16_t)worker->axes[1].origin};
    const loom_xdna_tile_facts_t* tile_facts =
        loom_xdna_array_tile_facts(pipeline->family, tile);
    if (!tile_facts || tile_facts->kind != LOOM_XDNA_TILE_KIND_COMPUTE) {
      return loom_xdna_worker_reject(
          pass, worker->source->declaration,
          IREE_SV("a compute tile for each AIE2 pipeline worker"));
    }
    pipeline->workers[i].source = worker;
    pipeline->workers[i].tile = tile;
  }
  for (iree_host_size_t i = 0; i < invocations->worker_count; ++i) {
    const loom_pipeline_worker_t* worker = &source->workers[i];
    bool has_transfer = false;
    for (iree_host_size_t j = 0; j < worker->transport.count; ++j) {
      const loom_pipeline_transport_step_kind_t kind =
          worker->transport.steps[j].kind;
      has_transfer |= kind == LOOM_PIPELINE_TRANSPORT_STEP_TRANSFER ||
                      kind == LOOM_PIPELINE_TRANSPORT_STEP_WAIT;
    }
    loom_local_value_domain_restore(source->workers[i].value_domain);
    iree_status_t select_status = iree_ok_status();
    bool worker_valid = false;
    if (has_transfer) {
      pipeline->workers[i].kind = LOOM_AIE2_PIPELINE_WORKER_DMA;
      select_status = loom_aie2_pipeline_select_dma_worker(
          pipeline, module, source, i, &worker_valid);
    } else {
      pipeline->workers[i].kind = LOOM_AIE2_PIPELINE_WORKER_CORE;
      select_status = loom_aie2_pipeline_select_core_worker(
          pipeline, module, source, i, &worker_valid);
    }
    loom_local_value_domain_release(source->workers[i].value_domain);
    IREE_RETURN_IF_ERROR(select_status);
    if (!worker_valid) {
      return iree_ok_status();
    }
  }
  IREE_RETURN_IF_ERROR(
      loom_aie2_pipeline_assign_phases(pipeline, source, &valid));
  if (!valid) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_aie2_pipeline_build_actions(pipeline, source));
  *out_valid = true;
  return iree_ok_status();
}

static bool loom_aie2_pipeline_has_worker_body(const void* user_data,
                                               iree_host_size_t worker_index) {
  const loom_aie2_pipeline_t* pipeline = user_data;
  return pipeline->workers[worker_index].kind == LOOM_AIE2_PIPELINE_WORKER_CORE;
}

static iree_status_t loom_aie2_pipeline_worker(
    void* user_data, loom_rewriter_t* rewriter,
    const loom_pipeline_realization_t* realization,
    iree_host_size_t worker_index) {
  loom_aie2_pipeline_t* pipeline = user_data;
  loom_aie2_pipeline_worker_t* selected = &pipeline->workers[worker_index];
  const loom_pipeline_worker_t* source = &realization->workers[worker_index];
  const loom_channel_materialization_instance_t* instance =
      &realization->instances[worker_index].channels;
  const loom_channel_plan_t* plan = &instance->plan;
  loom_aie2_worker_code_t code;
  IREE_RETURN_IF_ERROR(
      loom_aie2_worker_code_initialize(pipeline, rewriter->module, &code));
  code.realization = realization;
  code.worker_index = worker_index;
  code.diagnostic_emitter = pipeline->pass->diagnostic_emitter;
  loom_builder_t* builder = &rewriter->builder;
  loom_block_t* entry =
      loom_region_entry_block(loom_func_like_body(instance->function));
  loom_builder_set_before(builder, entry->first_op);
  for (iree_host_size_t i = 0; i < selected->captures.count;) {
    const loom_xdna_worker_capture_t* capture = &selected->captures.accesses[i];
    loom_symbol_ref_t helper;
    IREE_RETURN_IF_ERROR(loom_aie2_address_helper(
        &code, capture->address, instance->function.op->location, &helper));
    IREE_RETURN_IF_ERROR(loom_xdna_worker_bind_allocation(
        rewriter, &realization->instances[worker_index], &selected->captures,
        helper, &i));
  }
  const uint32_t channel_count =
      (uint32_t)realization->invocations.channel_count;
  bool has_wait = false;
  for (iree_host_size_t i = 0; i < plan->action_count; ++i) {
    has_wait |= plan->actions[i].kind == LOOM_CHANNEL_PLAN_ACTION_KIND_WAIT;
  }
  uint8_t* erased = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pipeline->pass->arena, plan->value_count ? plan->value_count : 1,
      sizeof(*erased), (void**)&erased));
  memset(erased, 0,
         (plan->value_count ? plan->value_count : 1) * sizeof(*erased));
  loom_type_t* carriers = NULL;
  if (has_wait) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        pipeline->pass->arena, plan->value_count ? plan->value_count : 1,
        sizeof(*carriers), (void**)&carriers));
    memset(carriers, 0,
           (plan->value_count ? plan->value_count : 1) * sizeof(*carriers));
  }
  for (loom_value_ordinal_t i = 0; i < plan->value_count; ++i) {
    const loom_type_t type = loom_module_value_type(
        rewriter->module, instance->value_domain.value_ids[i]);
    if (loom_write_type_isa(type)) {
      erased[i] = 1;
    } else if (loom_read_type_isa(type)) {
      if (carriers) {
        carriers[i] = loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET);
      } else {
        erased[i] = 1;
      }
    }
  }
  for (iree_host_size_t i = 0; i < plan->action_count; ++i) {
    const loom_channel_plan_action_t* action = &plan->actions[i];
    const bool acquire = action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE;
    const bool reserve = action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE;
    const bool wait = action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_WAIT;
    if (!acquire && !reserve && !wait) {
      continue;
    }
    const uint16_t payload_index = wait ? 0 : 1;
    if (payload_index >= action->op->result_count) {
      continue;
    }
    const loom_value_id_t payload = loom_op_results(action->op)[payload_index];
    if (!loom_module_value_has_uses(rewriter->module, payload)) {
      erased[loom_local_value_domain_ordinal(&instance->value_domain,
                                             payload)] = 1;
    }
  }
  uint32_t* reader_state = NULL;
  uint32_t* writer_state = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pipeline->pass->arena, channel_count ? channel_count : 1,
      sizeof(*reader_state), (void**)&reader_state));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pipeline->pass->arena, channel_count ? channel_count : 1,
      sizeof(*writer_state), (void**)&writer_state));
  memset(reader_state, 0xff,
         (channel_count ? channel_count : 1) * sizeof(*reader_state));
  memset(writer_state, 0xff,
         (channel_count ? channel_count : 1) * sizeof(*writer_state));
  const loom_type_t offset_type = loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET);
  loom_op_t* origin_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_index_constant_build(builder, loom_attr_i64(0), offset_type,
                                LOOM_LOCATION_UNKNOWN, &origin_op));
  const loom_value_id_t origin = loom_index_constant_result(origin_op);
  loom_value_id_t* initial_state = NULL;
  const iree_host_size_t state_capacity = plan->action_count * 2 + 1;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pipeline->pass->arena, state_capacity, sizeof(*initial_state),
      (void**)&initial_state));
  iree_host_size_t state_count = 0;
  uint32_t* action_channels = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pipeline->pass->arena, plan->action_count ? plan->action_count : 1,
      sizeof(*action_channels), (void**)&action_channels));
  for (iree_host_size_t i = 0; i < plan->action_count; ++i) {
    const loom_channel_plan_action_t* action = &plan->actions[i];
    const iree_host_size_t channel_index =
        loom_pipeline_invocations_channel_index(&realization->invocations,
                                                action->channel);
    action_channels[i] = (uint32_t)channel_index;
    const uint64_t capacity =
        pipeline->channels[channel_index].source->capacity;
    if (capacity <= 1) {
      continue;
    }
    if (action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_RESERVE) {
      if (writer_state[channel_index] == UINT32_MAX) {
        writer_state[channel_index] = (uint32_t)state_count;
        initial_state[state_count++] = origin;
      }
    } else if (action->kind == LOOM_CHANNEL_PLAN_ACTION_KIND_ACQUIRE) {
      if (reader_state[channel_index] == UINT32_MAX) {
        reader_state[channel_index] = (uint32_t)state_count;
        initial_state[state_count++] = origin;
      }
    }
  }
  loom_symbol_ref_t* base_helpers = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      pipeline->pass->arena, channel_count ? channel_count : 1,
      sizeof(*base_helpers), (void**)&base_helpers));
  for (iree_host_size_t i = 0; i < channel_count; ++i) {
    base_helpers[i] = loom_symbol_ref_null();
  }
  loom_aie2_channel_emitter_t emitter = {
      .pipeline = pipeline,
      .realization = realization,
      .worker_index = worker_index,
      .source = source,
      .actions = plan->actions,
      .action_channels = action_channels,
      .reader_state = reader_state,
      .writer_state = writer_state,
      .origin = origin,
      .base_helpers = base_helpers,
      .code = &code,
  };
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(emitter.acquire_helpers);
       ++i) {
    emitter.acquire_helpers[i] = loom_symbol_ref_null();
    emitter.release_helpers[i] = loom_symbol_ref_null();
  }
  const loom_channel_materialization_options_t options = {
      .carrier_types = carriers,
      .erased_values = erased,
      .initial_state = initial_state,
      .state_count = state_count,
      .emit = {.fn = loom_aie2_channel_action, .user_data = &emitter},
  };
  return loom_channel_materialize(rewriter, plan, &instance->graph, &options);
}

static iree_status_t loom_aie2_pipeline_programs(
    void* user_data, loom_rewriter_t* rewriter,
    const loom_pipeline_realization_t* realization, bool* out_valid) {
  (void)user_data;
  (void)rewriter;
  (void)realization;
  *out_valid = true;
  return iree_ok_status();
}

static iree_status_t loom_aie2_emit_array_op(
    loom_builder_t* builder, const loom_low_descriptor_set_t* set,
    uint32_t descriptor_index, loom_symbol_ref_t entry_symbol,
    const uint64_t* values, iree_host_size_t value_count,
    loom_location_id_t location) {
  const loom_low_descriptor_t* descriptor = &set->descriptors[descriptor_index];
  const loom_low_descriptor_layout_t* layout =
      loom_low_descriptor_layout(set, descriptor);
  loom_named_attr_t attributes[16];
  if (layout->immediate_count > IREE_ARRAYSIZE(attributes)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "AIE2 array descriptor immediate capacity");
  }
  iree_host_size_t value_index = 0;
  for (iree_host_size_t i = 0; i < layout->immediate_count; ++i) {
    const loom_low_immediate_t* field =
        &set->immediates[layout->immediate_start + i];
    IREE_RETURN_IF_ERROR(loom_module_intern_string(
        builder->module,
        loom_low_descriptor_set_string(set, field->field_name_string_ref),
        &attributes[i].name_id));
    if (iree_any_bit_set(field->flags, LOOM_LOW_IMMEDIATE_FLAG_SYMBOLIC)) {
      attributes[i].value = loom_attr_symbol(entry_symbol);
    } else {
      if (value_index >= value_count) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "AIE2 array descriptor value count mismatch");
      }
      attributes[i].value = loom_attr_i64((int64_t)values[value_index++]);
    }
  }
  loom_op_t* op = NULL;
  return loom_low_build_resolved_descriptor_op(
      builder, set, descriptor, 0, NULL, 0,
      loom_make_named_attr_slice(attributes, layout->immediate_count), NULL, 0,
      NULL, 0, location, &op);
}

static iree_status_t loom_aie2_pipeline_entry(
    void* user_data, loom_rewriter_t* rewriter,
    const loom_pipeline_realization_t* source) {
  loom_aie2_pipeline_t* pipeline = user_data;
  loom_module_t* module = rewriter->module;
  const loom_low_descriptor_set_t* set = loom_aie2_array_descriptor_set();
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
      module, IREE_SV("amd.xdna.aie2.array"), &contract));
  loom_attribute_t layout;
  IREE_RETURN_IF_ERROR(loom_xdna_array_abi_layout_make_attr(
      module, pipeline->binding_count, &layout));
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, function.op));
  loom_builder_t builder;
  loom_builder_initialize(module, &module->arena, loom_module_block(module),
                          &builder);
  loom_op_t* entry = NULL;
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
      /*signature_flags=*/iree_const_byte_span_empty(), NULL, 0, NULL, 0,
      requirements, NULL, 0, location, &entry));
  loom_builder_enter_region(&builder, entry, loom_low_func_def_body(entry));
  for (iree_host_size_t i = 0; i < source->invocations.channel_count; ++i) {
    const loom_aie2_pipeline_channel_t* channel = &pipeline->channels[i];
    IREE_RETURN_IF_ERROR(loom_aie2_emit_array_op(
        &builder, set, AIE2_ARRAY_DESCRIPTOR_REF_ARRAY_LOCK_INIT,
        loom_symbol_ref_null(),
        (const uint64_t[]){channel->owner.column, channel->owner.row,
                           channel->free_lock, channel->source->capacity},
        4, location));
    IREE_RETURN_IF_ERROR(loom_aie2_emit_array_op(
        &builder, set, AIE2_ARRAY_DESCRIPTOR_REF_ARRAY_LOCK_INIT,
        loom_symbol_ref_null(),
        (const uint64_t[]){channel->owner.column, channel->owner.row,
                           channel->ready_lock, 0},
        4, location));
  }
  for (iree_host_size_t group = 0; group < pipeline->group_count; ++group) {
    const iree_host_size_t start = pipeline->group_starts[group];
    const iree_host_size_t count = pipeline->group_counts[group];
    const uint64_t group_count[] = {count};
    IREE_RETURN_IF_ERROR(loom_aie2_emit_array_op(
        &builder, set, AIE2_ARRAY_DESCRIPTOR_REF_ARRAY_GROUP,
        loom_symbol_ref_null(), group_count, 1, location));
    for (iree_host_size_t a = 0; a < count; ++a) {
      const loom_aie2_pipeline_action_t* action = &pipeline->actions[start + a];
      switch (action->kind) {
        case LOOM_AIE2_PIPELINE_ACTION_PROGRAM_RUN: {
          const loom_func_like_t worker_function =
              source->instances[action->worker].channels.function;
          const loom_symbol_ref_t worker_symbol =
              loom_func_like_callee(worker_function);
          const uint64_t values[] = {
              action->tile.column,
              action->tile.row,
              action->storage_bytes,
          };
          IREE_RETURN_IF_ERROR(loom_aie2_emit_array_op(
              &builder, set, AIE2_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_RUN,
              worker_symbol, values, IREE_ARRAYSIZE(values), action->location));
          break;
        }
        case LOOM_AIE2_PIPELINE_ACTION_DMA_LOAD:
        case LOOM_AIE2_PIPELINE_ACTION_DMA_STORE: {
          const uint64_t values[] = {
              action->binding,        action->binding_offset,
              action->tile.column,    action->tile.row,
              action->tile_offset,    action->length,
              action->acquire_lock,   action->release_lock,
              action->word_values[0], action->word_values[1],
              action->word_values[2], action->word_values[3],
              action->word_values[4], action->word_values[5],
          };
          const uint32_t descriptor =
              action->kind == LOOM_AIE2_PIPELINE_ACTION_DMA_LOAD
                  ? AIE2_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD
                  : AIE2_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_STORE;
          IREE_RETURN_IF_ERROR(loom_aie2_emit_array_op(
              &builder, set, descriptor, loom_symbol_ref_null(), values,
              IREE_ARRAYSIZE(values), action->location));
          break;
        }
      }
    }
  }
  loom_op_t* ret = NULL;
  IREE_RETURN_IF_ERROR(
      loom_low_return_build(&builder, NULL, 0, location, &ret));
  loom_function_version_update(pipeline->pass->function_version,
                               loom_func_like_cast(module, entry));
  return iree_ok_status();
}

iree_status_t loom_aie2_pipeline_realize(loom_pass_t* pass,
                                         loom_module_t* module,
                                         loom_func_like_t function) {
  const loom_aie2_target_facts_t* target = loom_aie2_target_facts_cast(
      loom_target_function_version_target_facts(pass->function_version));
  loom_aie2_pipeline_t pipeline = {.pass = pass, .target = target};
  if (!target || !target->deployment) {
    return loom_xdna_worker_reject(pass, function.op,
                                   IREE_SV("an exact deployment profile"));
  }
  pipeline.family = loom_aie2_deployment_array(target->deployment);
  IREE_RETURN_IF_ERROR(loom_xdna_array_inventory(pipeline.family, pass->arena,
                                                 &pipeline.inventory));
  const loom_pipeline_realization_callback_t callback = {
      .select = loom_aie2_pipeline_select,
      .has_worker_body = loom_aie2_pipeline_has_worker_body,
      .worker = loom_aie2_pipeline_worker,
      .programs = loom_aie2_pipeline_programs,
      .entry = loom_aie2_pipeline_entry,
      .user_data = &pipeline,
  };
  return loom_pipeline_realize(pass, module, function, &pipeline.inventory,
                               &callback);
}

static iree_status_t loom_aie2_build_string_attr(loom_builder_t* builder,
                                                 iree_string_view_t name,
                                                 iree_string_view_t value,
                                                 loom_named_attr_t* out_attr) {
  loom_string_id_t name_id = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_module_intern_string(builder->module, name, &name_id));
  loom_string_id_t value_id = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_module_intern_string(builder->module, value, &value_id));
  *out_attr = (loom_named_attr_t){
      .name_id = name_id,
      .value = loom_attr_string(value_id),
  };
  return iree_ok_status();
}

static iree_status_t loom_aie2_build_run(loom_builder_t* builder,
                                         void* user_data) {
  const loom_pass_info_t* info = user_data;
  loom_op_t* op = NULL;
  return loom_pass_ir_build_run(builder, 0, info->name,
                                loom_named_attr_slice_empty(), &op);
}

static iree_status_t loom_aie2_build_where(loom_builder_t* builder,
                                           void* user_data) {
  loom_named_attr_t contract_attr = {0};
  IREE_RETURN_IF_ERROR(loom_aie2_build_string_attr(
      builder, IREE_SV("contract"), IREE_SV("amd.xdna.aie2.array"),
      &contract_attr));
  loom_op_t* op = NULL;
  return loom_pass_ir_build_where(builder, LOOM_PASS_WHERE_BUILD_FLAG_HAS_ATTRS,
                                  IREE_SV("target"),
                                  loom_make_named_attr_slice(&contract_attr, 1),
                                  loom_aie2_build_run, user_data, &op);
}

iree_status_t loom_aie2_contribute_pipeline(
    const loom_target_pipeline_contribution_t* contribution) {
  const loom_pass_info_t* info = NULL;
  switch (contribution->phase) {
    case LOOM_TARGET_PIPELINE_PHASE_SOURCE_EXECUTION_REALIZATION:
      info = loom_aie2_kernel_realization_pass_info();
      break;
    case LOOM_TARGET_PIPELINE_PHASE_SOURCE_EXECUTION_LOWERING:
      info = loom_aie2_pipeline_lower_pass_info();
      break;
    default:
      return iree_ok_status();
  }
  loom_op_t* op = NULL;
  return loom_pass_ir_build_for(contribution->builder, LOOM_PASS_ANCHOR_FUNC,
                                loom_aie2_build_where, (void*)info, &op);
}
