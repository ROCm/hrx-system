// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ops/index/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/target/arch/amd/xdna/aie2p/pipeline/dma_queues.h"
#include "loom/target/arch/amd/xdna/aie2p/pipeline/dma_resources.h"
#include "loom/target/arch/amd/xdna/aie2p/pipeline/dma_submission.h"
#include "loom/target/arch/amd/xdna/aie2p/pipeline/native.h"
#include "loom/target/arch/amd/xdna/array/registers.h"

// Evaluate the array's linear byte displacement in the integer domain.
// Cloning an array offset expression into the core would select its 32-bit
// local address carrier. The normalized identities retain the original
// scalar inputs even when a relation names a cast to the array's offset.
static iree_status_t loom_aie2p_native_dma_wide_displacement(
    const loom_pipeline_worker_materialization_t* instance,
    const loom_symbolic_expr_t* expression, loom_builder_t* builder,
    loom_location_id_t location, loom_value_id_t* out_value) {
  const loom_type_t wide = loom_type_scalar(LOOM_SCALAR_TYPE_I64);
  loom_value_id_t sum = LOOM_VALUE_ID_INVALID;
  if (expression->constant || !expression->term_count) {
    loom_op_t* constant;
    IREE_RETURN_IF_ERROR(
        loom_scalar_constant_build(builder, loom_attr_i64(expression->constant),
                                   wide, location, &constant));
    sum = loom_scalar_constant_result(constant);
  }
  for (iree_host_size_t i = 0; i < expression->term_count; ++i) {
    const loom_symbolic_term_t* term = &expression->terms[i];
    loom_value_id_t value =
        loom_pipeline_worker_materialization_value(instance, term->value_id);
    loom_type_t type = loom_module_value_type(builder->module, value);
    if (!loom_type_equal(type, wide)) {
      loom_scalar_type_t element = loom_type_element_type(type);
      loom_op_t* cast;
      if (element == LOOM_SCALAR_TYPE_INDEX ||
          element == LOOM_SCALAR_TYPE_OFFSET) {
        IREE_RETURN_IF_ERROR(
            loom_index_cast_build(builder, value, type, wide, location, &cast));
      } else if (element == LOOM_SCALAR_TYPE_I1) {
        IREE_RETURN_IF_ERROR(loom_scalar_extui_build(builder, value, type, wide,
                                                     location, &cast));
      } else {
        IREE_RETURN_IF_ERROR(loom_scalar_extsi_build(builder, value, type, wide,
                                                     location, &cast));
      }
      value = loom_op_results(cast)[0];
    }
    if (term->coefficient != 1) {
      loom_op_t *scale, *product;
      IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
          builder, loom_attr_i64(term->coefficient), wide, location, &scale));
      IREE_RETURN_IF_ERROR(loom_scalar_muli_build(
          builder, 0, value, loom_scalar_constant_result(scale), wide, location,
          &product));
      value = loom_scalar_muli_result(product);
    }
    if (sum != LOOM_VALUE_ID_INVALID) {
      loom_op_t* add;
      IREE_RETURN_IF_ERROR(
          loom_scalar_addi_build(builder, 0, sum, value, wide, location, &add));
      value = loom_scalar_addi_result(add);
    }
    sum = value;
  }
  *out_value = sum;
  return iree_ok_status();
}

// Keep the native one-word path when the entire task fits. Both variants
// use a two-word relocation and carry out of the low address word.
static iree_status_t loom_aie2p_native_dma_external_words(
    const loom_aie2p_native_transfer_t* transfer,
    const loom_pipeline_worker_materialization_t* instance,
    loom_builder_t* builder, loom_value_id_t* words) {
  const loom_view_region_t* view = transfer->external_view;
  loom_op_t* issue = loom_pipeline_worker_materialization_op(
      instance, transfer->source->request.op);
  const loom_type_t word = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  if (!transfer->task->wide_external) {
    loom_value_id_t offset;
    if (view->begin_value_id != LOOM_VALUE_ID_INVALID) {
      offset = loom_pipeline_worker_materialization_value(instance,
                                                          view->begin_value_id);
    } else {
      IREE_RETURN_IF_ERROR(loom_pipeline_worker_materialization_offset(
          instance, builder, &view->begin_byte_offset, view->view_value_id,
          &offset));
    }
    loom_builder_set_before(builder, issue);
    loom_op_t* integer;
    IREE_RETURN_IF_ERROR(loom_index_cast_build(
        builder, offset, loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET), word,
        issue->location, &integer));
    words[0] = loom_index_cast_result(integer);
    return iree_ok_status();
  }
  loom_builder_set_before(builder, issue);
  const loom_type_t wide = loom_type_scalar(LOOM_SCALAR_TYPE_I64);
  loom_value_id_t offset;
  IREE_RETURN_IF_ERROR(loom_aie2p_native_dma_wide_displacement(
      instance, &view->begin_byte_offset, builder, issue->location, &offset));
  loom_op_t *low, *shift, *upper, *high;
  IREE_RETURN_IF_ERROR(loom_scalar_trunci_build(builder, offset, wide, word,
                                                issue->location, &low));
  IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
      builder, loom_attr_i64(32), wide, issue->location, &shift));
  IREE_RETURN_IF_ERROR(loom_scalar_shrui_build(
      builder, offset, loom_scalar_constant_result(shift), wide,
      issue->location, &upper));
  IREE_RETURN_IF_ERROR(
      loom_scalar_trunci_build(builder, loom_scalar_shrui_result(upper), wide,
                               word, issue->location, &high));
  words[0] = loom_scalar_trunci_result(low);
  words[1] = loom_scalar_trunci_result(high);
  return iree_ok_status();
}

static iree_status_t loom_aie2p_native_dma_local_word(
    const loom_aie2p_native_transfer_t* transfer,
    const loom_pipeline_worker_materialization_t* instance,
    loom_builder_t* builder, loom_value_id_t* out_word) {
  const loom_aie2p_native_dma_path_t* path = transfer->local_descriptor->path;
  const loom_aie2p_native_memory_layout_t* layout = path->local->memory_layout;
  const loom_location_id_t location = transfer->source->request.op->location;
  const loom_type_t offset_type = loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET);
  const loom_type_t word_type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  const uint8_t encoding_shift = path->local->facts->dma.address_encoding_shift;
  loom_value_id_t projection;
  IREE_RETURN_IF_ERROR(loom_pipeline_worker_materialization_offset(
      instance, builder, &transfer->local_view->projection_byte_offset,
      transfer->local_view->view_value_id, &projection));
  loom_builder_set_before(builder, loom_pipeline_worker_materialization_op(
                                       instance, transfer->source->request.op));
  loom_op_t *base, *address;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(
      builder,
      loom_attr_i64(layout->local_address_base +
                    transfer->local_channel->byte_offset),
      offset_type, location, &base));
  IREE_RETURN_IF_ERROR(
      loom_index_add_build(builder, loom_index_constant_result(base),
                           projection, offset_type, location, &address));
  if (transfer->record_dynamic) {
    // The consuming channel rewrite substitutes the record's byte offset in
    // this expression before any source analysis resumes.
    IREE_RETURN_IF_ERROR(
        loom_index_add_build(builder, loom_index_add_result(address),
                             loom_pipeline_worker_materialization_value(
                                 instance, transfer->local_record),
                             offset_type, location, &address));
  }
  const loom_xdna_register_field_info_t address_field =
      loom_xdna_register_field_info(layout->address);
  const int address_shift =
      address_field.least_significant_bit - encoding_shift;
  loom_op_t *integer, *shift, *shifted, *length, *word;
  IREE_RETURN_IF_ERROR(
      loom_index_cast_build(builder, loom_index_add_result(address),
                            offset_type, word_type, location, &integer));
  IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
      builder,
      loom_attr_i64(address_shift < 0 ? -address_shift : address_shift),
      word_type, location, &shift));
  loom_value_id_t address_bits;
  if (address_shift < 0) {
    IREE_RETURN_IF_ERROR(loom_scalar_shrui_build(
        builder, loom_index_cast_result(integer),
        loom_scalar_constant_result(shift), word_type, location, &shifted));
    address_bits = loom_scalar_shrui_result(shifted);
  } else {
    IREE_RETURN_IF_ERROR(loom_scalar_shli_build(
        builder, 0, loom_index_cast_result(integer),
        loom_scalar_constant_result(shift), word_type, location, &shifted));
    address_bits = loom_scalar_shli_result(shifted);
  }
  IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
      builder,
      loom_attr_i64(
          (int32_t)transfer->local_descriptor->sequence
              .words[transfer->descriptor_ordinal][layout->address_word]),
      word_type, location, &length));
  IREE_RETURN_IF_ERROR(loom_scalar_ori_build(
      builder, address_bits, loom_scalar_constant_result(length), word_type,
      location, &word));
  *out_word = loom_scalar_ori_result(word);
  return iree_ok_status();
}

static iree_status_t loom_aie2p_native_dma_wait_helper(
    loom_aie2p_native_context_t* context,
    loom_aie2p_native_transfer_task_t* task) {
  loom_aie2p_worker_builder_t* code = &context->code;
  loom_builder_t builder;
  loom_op_t* function;
  IREE_RETURN_IF_ERROR(loom_aie2p_worker_helper(
      code, NULL, 0, NULL, 0, &builder, &task->wait, &function));
  if (!task->path->completion_tokens) {
    IREE_RETURN_IF_ERROR(loom_aie2p_worker_lock(
        code, &builder, AIE2P_CORE_DESCRIPTOR_REF_LOCK_ACQUIRE_IMMEDIATE,
        task->local_descriptor->completion->selector, -1));
  } else {
    for (uint8_t i = 0; i < task->path->completion_tokens; ++i) {
      loom_value_id_t completed;
      IREE_RETURN_IF_ERROR(loom_aie2p_worker_op(
          code, &builder, AIE2P_CORE_DESCRIPTOR_REF_STREAM_READ_I32, NULL, 0,
          loom_named_attr_slice_empty(), &code->scalar_type, &completed));
    }
  }
  return loom_aie2p_worker_return(&builder, NULL, 0);
}

static iree_status_t loom_aie2p_native_restore_dma_controllers(
    loom_aie2p_native_context_t* context, loom_builder_t* caller,
    iree_host_size_t worker_index) {
  const loom_aie2p_native_worker_t* worker = &context->workers[worker_index];
  const loom_aie2p_native_worker_t* owner =
      &context->workers[context->execution
                            .workers[context->core_engines[worker_index]]];
  loom_builder_t builder;
  loom_symbol_ref_t symbol;
  loom_op_t* function = NULL;
  for (const loom_aie2p_native_dma_path_t* demand = worker->transfer_paths;
       demand; demand = demand->next_demand) {
    const loom_aie2p_native_dma_path_t* path = demand->selected;
    const loom_aie2p_native_tile_t* tiles[] = {path->shim, path->local};
    const uint16_t engines[] = {path->shim_engine, path->local_engine};
    const unsigned directions[] = {!path->ingress, path->ingress};
    for (uint8_t i = 0; i < path->completion_tokens; ++i) {
      const loom_aie2p_native_tile_t* tile = tiles[i];
      if (!tile->dma_controls[directions[i]][engines[i]].dynamic) {
        continue;
      }
      if (!function) {
        IREE_RETURN_IF_ERROR(loom_aie2p_worker_helper(
            &context->code, NULL, 0, NULL, 0, &builder, &symbol, &function));
      }
      const loom_xdna_register_field_id_t field =
          loom_aie2p_native_dma_controller_field(tile, directions[i] + 1);
      const uint32_t address =
          loom_xdna_register_field_offset(field, &engines[i]);
      const iree_host_size_t ordinal = tile - context->tiles;
      loom_value_id_t value;
      IREE_RETURN_IF_ERROR(loom_aie2p_worker_constant(
          &context->code, &builder,
          loom_xdna_register_field_encode(field, path->completion_packet),
          &value));
      IREE_RETURN_IF_ERROR(loom_aie2p_worker_control_write(
          &context->code, &builder, owner->control_packets[ordinal], address,
          &value, 1));
      // The construction lifetime retires the previous queue owner before
      // this callable starts. A same-path read fences the controller write
      // before this owner issues any token-producing task.
      loom_value_id_t acknowledged[4];
      IREE_RETURN_IF_ERROR(loom_aie2p_worker_control_read(
          &context->code, &builder, owner->control_packets[ordinal],
          owner->control_replies[ordinal], address & ~15u,
          (address & 15u) / sizeof(uint32_t) + 1, acknowledged));
    }
  }
  if (!function) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_aie2p_worker_return(&builder, NULL, 0));
  loom_op_t* invoke;
  return loom_low_invoke_build(caller, 0, 0, 0, 0, symbol, NULL, 0, NULL, 0,
                               NULL, 0, LOOM_LOCATION_UNKNOWN, &invoke);
}

static iree_status_t loom_aie2p_native_restore_dma_descriptors(
    loom_aie2p_native_context_t* context, loom_builder_t* caller,
    const loom_aie2p_native_worker_t* worker) {
  if (!worker->dma_initializers) {
    return iree_ok_status();
  }
  loom_aie2p_worker_builder_t* code = &context->code;
  loom_builder_t builder;
  loom_symbol_ref_t symbol;
  loom_op_t* function;
  IREE_RETURN_IF_ERROR(loom_aie2p_worker_helper(code, NULL, 0, NULL, 0,
                                                &builder, &symbol, &function));
  for (const loom_aie2p_native_dma_initializer_t* initializer =
           worker->dma_initializers;
       initializer; initializer = initializer->next) {
    const loom_aie2p_native_dma_descriptor_t* descriptor =
        initializer->descriptor;
    const loom_aie2p_native_dma_path_t* path = descriptor->path;
    const loom_aie2p_native_tile_t* tile =
        descriptor->shim ? path->shim : path->local;
    const loom_aie2p_native_memory_layout_t* layout = tile->memory_layout;
    const uint8_t packet =
        descriptor->shim ? path->control.shim : path->control.local;
    const loom_xdna_register_field_id_t base =
        layout ? layout->descriptor_base
               : LOOM_XDNA_REGISTER_FIELD_SHIM_NOC_DMA_BD_WORD0_BUFFER_LENGTH;
    const loom_aie2p_native_transfer_t* transfer = descriptor->first_transfer;
    for (uint16_t segment = 0; segment < descriptor->sequence.descriptor_count;
         ++segment, transfer = transfer->task_next) {
      const uint16_t index = descriptor->sequence.descriptor + segment;
      const uint32_t address = loom_xdna_register_field_offset(base, &index);
      uint8_t changed = descriptor->storage->changed_words[segment];
      loom_value_id_t values[8];
      if (descriptor->shim) {
        if (descriptor->address_dynamic) {
          // Every issue already writes both address words, including this
          // geometry's packet framing. Restore only the remaining registers.
          changed &= ~((1u << 1) | (1u << 2));
        } else {
          const loom_named_attr_t address_attr = {
              .name_id = code->integer_name,
              .value = loom_attr_i64(transfer->relocation->load_address)};
          loom_value_id_t relocated, offset;
          IREE_RETURN_IF_ERROR(loom_aie2p_worker_op(
              code, &builder,
              AIE2P_CORE_DESCRIPTOR_REF_MATERIALIZE_LOCAL_ADDRESS_I32, NULL, 0,
              loom_make_named_attr_slice(&address_attr, 1), &code->address_type,
              &relocated));
          const uint64_t displacement =
              (uint64_t)transfer->external_view->begin_byte_offset.constant;
          IREE_RETURN_IF_ERROR(loom_aie2p_worker_constant(
              code, &builder, (int32_t)displacement, &offset));
          IREE_RETURN_IF_ERROR(loom_aie2p_worker_external_address(
              code, &builder, relocated, offset,
              descriptor->sequence.words[segment][2] |
                  (uint32_t)(displacement >> 32),
              &values[1], &values[2]));
        }
      }
      for (uint8_t word = 0; word < 8;) {
        if (!(changed & (1u << word))) {
          ++word;
          continue;
        }
        const uint8_t begin = word;
        for (; word < 8 && word - begin < 4 && (changed & (1u << word));
             ++word) {
          if (descriptor->shim && !descriptor->address_dynamic &&
              (word == 1 || word == 2)) {
            continue;
          }
          IREE_RETURN_IF_ERROR(loom_aie2p_worker_constant(
              code, &builder,
              (int32_t)loom_aie2p_native_descriptor_word(descriptor, segment,
                                                         word),
              &values[word]));
        }
        IREE_RETURN_IF_ERROR(loom_aie2p_worker_control_write(
            code, &builder, packet, address + begin * sizeof(uint32_t),
            &values[begin], word - begin));
      }
    }
  }
  IREE_RETURN_IF_ERROR(loom_aie2p_worker_return(&builder, NULL, 0));
  loom_op_t* invoke;
  return loom_low_invoke_build(caller, 0, 0, 0, 0, symbol, NULL, 0, NULL, 0,
                               NULL, 0, LOOM_LOCATION_UNKNOWN, &invoke);
}

iree_status_t loom_aie2p_native_emit_transfers(
    loom_aie2p_native_context_t* context, loom_rewriter_t* rewriter,
    const loom_pipeline_realization_t* realization,
    iree_host_size_t worker_index) {
  loom_aie2p_native_worker_t* worker = &context->workers[worker_index];
  const loom_pipeline_worker_t* source = &realization->workers[worker_index];
  const loom_pipeline_worker_materialization_t* instance =
      &realization->instances[worker_index];
  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(
      builder,
      loom_region_entry_block(loom_func_like_body(instance->channels.function))
          ->first_op);
  IREE_RETURN_IF_ERROR(loom_aie2p_native_restore_dma_controllers(
      context, builder, worker_index));
  IREE_RETURN_IF_ERROR(
      loom_aie2p_native_restore_dma_descriptors(context, builder, worker));
  for (loom_aie2p_native_transfer_task_t* task = worker->transfer_tasks; task;
       task = task->next) {
    IREE_RETURN_IF_ERROR(loom_aie2p_native_emit_submission(context, task));
    IREE_RETURN_IF_ERROR(loom_aie2p_native_dma_wait_helper(context, task));
    loom_value_id_t* arguments = NULL;
    const iree_host_size_t maximum_argument_count =
        task->transfer_count *
        (task->shim_descriptor->address_dynamic * (1 + task->wide_external) +
         task->local_descriptor->address_dynamic);
    if (maximum_argument_count) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          context->pass->arena, maximum_argument_count, sizeof(*arguments),
          (void**)&arguments));
    }
    iree_host_size_t argument_count = 0;
    for (loom_aie2p_native_transfer_t* transfer = task->first_transfer;
         transfer; transfer = transfer->task_next) {
      if (task->shim_descriptor->address_dynamic) {
        IREE_RETURN_IF_ERROR(loom_aie2p_native_dma_external_words(
            transfer, instance, builder, &arguments[argument_count]));
        argument_count += 1 + task->wide_external;
      }
      if (task->local_descriptor->address_dynamic) {
        IREE_RETURN_IF_ERROR(loom_aie2p_native_dma_local_word(
            transfer, instance, builder, &arguments[argument_count++]));
      }
    }
    loom_builder_set_before(
        builder, loom_pipeline_worker_materialization_op(
                     instance, task->last_transfer->source->request.op));
    loom_op_t* invoke;
    IREE_RETURN_IF_ERROR(loom_low_invoke_build(
        builder, 0, 0, 0, 0, task->submit, arguments, argument_count, NULL, 0,
        NULL, 0, LOOM_LOCATION_UNKNOWN, &invoke));
    loom_builder_set_before(builder,
                            loom_pipeline_worker_materialization_op(
                                instance, task->first_transfer->completion));
    IREE_RETURN_IF_ERROR(loom_low_invoke_build(builder, 0, 0, 0, 0, task->wait,
                                               NULL, 0, NULL, 0, NULL, 0,
                                               LOOM_LOCATION_UNKNOWN, &invoke));
  }
  // Remove tokens in dependency order after every admitted completion has
  // been emitted.
  for (const loom_kernel_async_stream_t* stream = source->asynchronous->streams;
       stream; stream = stream->next) {
    for (iree_host_size_t i = 0; i < stream->wait_count; ++i) {
      IREE_RETURN_IF_ERROR(loom_rewriter_erase(
          rewriter,
          loom_pipeline_worker_materialization_op(instance, stream->waits[i])));
    }
    for (iree_host_size_t i = 0; i < stream->group_count; ++i) {
      IREE_RETURN_IF_ERROR(
          loom_rewriter_erase(rewriter, loom_pipeline_worker_materialization_op(
                                            instance, stream->groups[i].op)));
    }
    for (iree_host_size_t i = 0; i < stream->transfer_count; ++i) {
      IREE_RETURN_IF_ERROR(loom_rewriter_erase(
          rewriter, loom_pipeline_worker_materialization_op(
                        instance, stream->transfers[i].request.op)));
    }
  }
  return iree_ok_status();
}
