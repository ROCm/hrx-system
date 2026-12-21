// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/array_body.h"

#include "loom/codegen/low/builder.h"
#include "loom/target/arch/amd/xdna/aie4/task_list.h"

// A task list carries the common ring, source tile, selectors and row pitch.
enum { LOOM_AIE4_FIFO_FIELDS = 10 + 3 + 10 + 3 };

// Values follow the descriptor's declaration order. The Low builder owns
// canonical dictionary ordering for both generated and authored operations.
static iree_status_t loom_aie4_emit_instruction(
    loom_builder_t* builder, const loom_low_descriptor_set_t* set,
    uint16_t descriptor_index, loom_symbol_ref_t entry,
    iree_host_size_t value_count, const uint64_t* values,
    const loom_aie4_binding_pattern_t* pattern, loom_location_id_t location) {
  const loom_low_descriptor_t* descriptor = &set->descriptors[descriptor_index];
  const loom_low_descriptor_layout_t* fields =
      loom_low_descriptor_layout(set, descriptor);
  loom_named_attr_t
      attributes[LOOM_AIE4_FIFO_FIELDS + 2 * LOOM_AIE4_SHIM_OUTER_AXES];
  const iree_host_size_t count =
      value_count + (pattern ? pattern->field_count : 0);
  for (iree_host_size_t j = 0; j < count; ++j) {
    const iree_host_size_t index =
        j < value_count ? j
                        : fields->immediate_count -
                              2 * LOOM_AIE4_SHIM_OUTER_AXES + (j - value_count);
    const loom_low_immediate_t* field =
        &set->immediates[fields->immediate_start + index];
    IREE_RETURN_IF_ERROR(loom_module_intern_string(
        builder->module,
        loom_low_descriptor_set_string(set, field->field_name_string_ref),
        &attributes[j].name_id));
    if (field->flags & LOOM_LOW_IMMEDIATE_FLAG_SYMBOLIC) {
      attributes[j].value = loom_attr_symbol(entry);
    } else {
      attributes[j].value =
          loom_attr_i64(j < value_count ? (int64_t)values[j]
                                        : pattern->fields[j - value_count]);
    }
  }
  loom_op_t* op;
  return loom_low_build_resolved_descriptor_op(
      builder, set, descriptor, 0, NULL, 0,
      loom_make_named_attr_slice(attributes, count), NULL, 0, NULL, 0, location,
      &op);
}

static iree_status_t loom_aie4_emit_action(
    loom_builder_t* builder, const loom_low_descriptor_set_t* set,
    const loom_aie4_progress_t* workers,
    const loom_pipeline_realization_t* source,
    const loom_aie4_action_t* action) {
  const bool run =
      action->descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_RUN;
  loom_symbol_ref_t entry = loom_symbol_ref_null();
  if (run) {
    const iree_host_size_t program = workers[action->ordinal].program;
    entry = loom_func_like_callee(source->instances[program].channels.function);
  }
  const uint64_t values[] = {action->ordinal,     action->binding_offset,
                             action->tile.column, action->tile.row,
                             action->tile_offset, action->length};
  // A run takes an entry symbol followed immediately by its coordinates.
  const iree_host_size_t count = run ? 4 : IREE_ARRAYSIZE(values);
  return loom_aie4_emit_instruction(builder, set, action->descriptor, entry,
                                    count, values + run, action->pattern,
                                    action->location);
}

static iree_status_t loom_aie4_emit_stream(loom_builder_t* builder,
                                           const loom_low_descriptor_set_t* set,
                                           const loom_symbol_ref_t* programs,
                                           const loom_aie4_stream_t* stream) {
  const loom_aie4_action_t* transfer = &stream->transfer;
  const bool ingress = loom_aie4_ingress(stream);
  if (stream->peer != UINT8_MAX) {
    const uint64_t values[] = {stream->peer, transfer->tile_offset,
                               stream->capacity, stream->storage->stride,
                               stream->free_lock};
    return loom_aie4_emit_instruction(
        builder, set,
        ingress ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_RECEIVE
                : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_SEND,
        loom_symbol_ref_null(), IREE_ARRAYSIZE(values), values, NULL,
        transfer->location);
  }
  const loom_pipeline_transport_phase_t* phase = stream->phase;
  const bool limited = loom_aie4_uses_record_limit(stream);
  if (limited) {
    const loom_aie4_stream_index_t* index = stream->index;
    const uint64_t limit[] = {
        index->tile.column, index->tile.row,
        index->offset + (uint32_t)index->traversal->limit.offset,
        index->traversal->step, 0};
    IREE_RETURN_IF_ERROR(loom_aie4_emit_instruction(
        builder, set, AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LIMIT,
        programs[index->mode], IREE_ARRAYSIZE(limit), limit, NULL,
        transfer->location));
  }
  if (stream->pieces) {
    const uint64_t ring[] = {transfer->tile_offset,   phase->piece_count,
                             phase->transfers,        stream->capacity,
                             stream->storage->stride, stream->free_lock};
    IREE_RETURN_IF_ERROR(loom_aie4_emit_instruction(
        builder, set,
        ingress ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_CHAIN
                : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_CHAIN,
        loom_symbol_ref_null(), IREE_ARRAYSIZE(ring), ring, NULL,
        transfer->location));
    for (uint32_t i = 0; i < phase->piece_count; ++i) {
      const loom_aie4_action_t* piece = loom_aie4_stream_piece(stream, i);
      const uint64_t values[] = {piece->ordinal, piece->binding_offset,
                                 piece->length,
                                 phase[i].byte_stride ? phase[i].period : 1,
                                 (uint64_t)phase[i].byte_stride};
      IREE_RETURN_IF_ERROR(loom_aie4_emit_instruction(
          builder, set, AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_PIECE,
          loom_symbol_ref_null(), IREE_ARRAYSIZE(values), values,
          piece->pattern, piece->location));
    }
    return iree_ok_status();
  }
  const bool second =
      stream->partner &&
      stream->partner->transfer.binding_offset < transfer->binding_offset;
  uint64_t values[LOOM_AIE4_FIFO_FIELDS] = {
      transfer->ordinal,
      second ? stream->partner->transfer.binding_offset
             : transfer->binding_offset,
      transfer->tile_offset,
      transfer->length,
      phase->transfers,
      loom_aie4_stream_period(stream),
      (uint64_t)phase->byte_stride,
      stream->capacity,
      stream->storage->stride,
      stream->free_lock,
      stream->via_offset,
      second};
  const bool indirect = stream->via_offset != UINT32_MAX;
  iree_host_size_t count = 10 + indirect + !!stream->partner;
  uint16_t descriptor;
  loom_symbol_ref_t program = loom_symbol_ref_null();
  if (stream->index && !limited) {
    const loom_pipeline_indexed_transport_t* traversal =
        stream->index->traversal;
    descriptor = ingress ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_INDEXED
                         : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_INDEXED;
    count = 10;
    values[count++] = stream->index->tile.column;
    values[count++] = stream->index->tile.row;
    values[count++] =
        stream->index->offset + (uint32_t)traversal->displacement.offset;
    if (loom_aie4_uses_task_writer(stream)) {
      descriptor = ingress ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_LIST
                           : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_LIST;
      program = programs[stream->index->mode];
      values[count++] = transfer->binding_span;
      values[count++] = (uint32_t)traversal->displacement.stride;
      values[count++] = stream->index->mode & AIE4_LIST_WIDE ? 8
                        : traversal->displacement.width      ? 4
                                                             : 0;
      values[count++] =
          stream->index->offset + (uint32_t)traversal->count.offset;
      values[count++] = traversal->count_step;
      values[count++] = 0;  // value_program is symbolic.
      values[count++] = stream->task_offset;
      values[count++] = traversal->step;
      values[count++] =
          stream->index->offset + (uint32_t)traversal->limit.offset;
      values[count++] = (uint32_t)traversal->limit.stride;
      if (traversal->within_record) {
        // The shim walks segments. The local ring walks the transposed
        // bands once per visit.
        values[4] = traversal->segments * stream->index->period;
        const uint64_t visits = phase->transfers / stream->index->period;
        IREE_RETURN_IF_ERROR(loom_aie4_emit_instruction(
            builder, set, AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_TRANSPOSE,
            loom_symbol_ref_null(), 1, &visits, NULL, transfer->location));
      }
    } else if (indirect) {
      descriptor = ingress ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_REPLAY_INDEXED
                           : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_DRAIN_INDEXED;
      values[count++] = transfer->binding_span;
      values[count++] = stream->via_offset;
      if (traversal->limit.width) {
        values[count++] =
            stream->index->offset + (uint32_t)traversal->limit.offset;
      }
    } else if (traversal->segments > 1 || traversal->limit.width) {
      descriptor = ingress
                       ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_SEGMENTS
                       : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_SEGMENTS;
      values[count++] = transfer->binding_span;
      values[count++] = (uint32_t)traversal->displacement.stride;
      if (traversal->limit.width) {
        values[count++] =
            stream->index->offset + (uint32_t)traversal->limit.offset;
        values[count++] = (uint32_t)traversal->limit.stride;
      }
    } else {
      values[count++] = (uint32_t)traversal->maximum;
    }
  } else if (stream->partner) {
    descriptor = AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_INTERLEAVE;
  } else if (stream->binding_policy == LOOM_AIE4_STREAM_PRELOAD_INPUT) {
    descriptor = AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_PRELOAD;
  } else if (ingress) {
    descriptor = indirect ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_REPLAY
                          : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD;
  } else {
    descriptor = indirect ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_DRAIN
                          : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE;
  }
  if (phase->window) {
    values[count++] = phase->window->count;
    if (loom_aie4_uses_task_writer(stream)) {
      const loom_pipeline_indexed_transport_t* index = stream->index->traversal;
      values[count++] = index->limit_multiple / index->step;
    } else if (!stream->index || !stream->index->traversal->limit.width) {
      values[count++] = phase->window->periods;
    }
    values[count++] = (uint64_t)phase->window->byte_stride;
  }
  const loom_aie4_binding_pattern_t* pattern = transfer->pattern;
  loom_aie4_binding_pattern_t interleaved;
  if (stream->partner && stream->producer_step) {
    interleaved.field_count = pattern ? pattern->field_count : 0;
    if (interleaved.field_count) {
      memcpy(interleaved.fields, pattern->fields,
             interleaved.field_count * sizeof(*pattern->fields));
    }
    interleaved.fields[interleaved.field_count++] =
        pattern ? pattern->outer_extent : transfer->length / 4;
    interleaved.fields[interleaved.field_count++] = stream->producer_step;
    pattern = &interleaved;
  }
  return loom_aie4_emit_instruction(builder, set, descriptor, program, count,
                                    values, pattern, transfer->location);
}

iree_status_t loom_aie4_emit_array_body(
    loom_builder_t* builder, const loom_pipeline_realization_t* source,
    const loom_aie4_progress_t* workers, const loom_symbol_ref_t* programs,
    bool independent_columns, iree_host_size_t action_count,
    const loom_aie4_action_t* actions) {
  const loom_low_descriptor_set_t* set = loom_aie4_array_descriptor_set();
  const loom_aie4_stream_t*
      links[LOOM_AIE4_CORE_LIMIT * LOOM_AIE4_CORE_SENDERS];
  iree_host_size_t link_count = 0;
  iree_host_size_t group = 0;
  for (iree_host_size_t i = 0; i < action_count; ++i) {
    const loom_aie4_action_t* action = &actions[i];
    if (independent_columns && (!i || actions[i - 1].join_columns)) {
      IREE_RETURN_IF_ERROR(loom_aie4_emit_instruction(
          builder, set, AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_COLUMN_BEGIN,
          loom_symbol_ref_null(), 0, NULL, NULL, action->location));
    }
    if (action->group_size) {
      group = i;
    }
    if (action->group_size > 1) {
      const uint16_t descriptor =
          action->descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_RUN
              ? AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_GROUP
              : AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_GROUP;
      const uint64_t count = action->group_size;
      IREE_RETURN_IF_ERROR(loom_aie4_emit_instruction(
          builder, set, descriptor, loom_symbol_ref_null(), 1, &count, NULL,
          action->location));
    }
    IREE_RETURN_IF_ERROR(
        loom_aie4_emit_action(builder, set, workers, source, action));
    if (action->descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_RUN) {
      const loom_aie4_progress_t* worker = &workers[action->ordinal];
      for (uint16_t j = 0; j < worker->captures.binding_count; ++j) {
        const loom_xdna_worker_capture_t* slot = &worker->captures.accesses[j];
        if (j && slot[-1].binding == slot->binding) {
          continue;
        }
        const uint64_t values[] = {slot->binding,
                                   slot->address - worker->window->base};
        IREE_RETURN_IF_ERROR(loom_aie4_emit_instruction(
            builder, set, AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_ADDRESS,
            loom_symbol_ref_null(), IREE_ARRAYSIZE(values), values, NULL,
            action->location));
      }
      for (const loom_aie4_stream_t* stream = worker->streams; stream;
           stream = stream->next) {
        if (!loom_aie4_core_link(stream)) {
          IREE_RETURN_IF_ERROR(
              loom_aie4_emit_stream(builder, set, programs, stream));
        } else if (!loom_aie4_ingress(stream)) {
          links[link_count++] = stream;
        }
      }
      if (link_count && i + 1 == group + actions[group].group_size) {
        for (iree_host_size_t j = 0; j < link_count; ++j) {
          const loom_aie4_stream_t* sender = links[j];
          const loom_aie4_stream_t* sink = sender->partner;
          const uint64_t values[] = {sender->transfer.ordinal - group,
                                     sink->transfer.ordinal - group,
                                     sender->transfer.length,
                                     sender->link_records,
                                     sender->storage->offset,
                                     sender->capacity,
                                     sender->storage->stride,
                                     sender->free_lock,
                                     sink->storage->offset,
                                     sink->capacity,
                                     sink->storage->stride,
                                     sink->free_lock};
          IREE_RETURN_IF_ERROR(loom_aie4_emit_instruction(
              builder, set, AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LINK,
              loom_symbol_ref_null(), IREE_ARRAYSIZE(values), values, NULL,
              sender->transfer.location));
        }
        link_count = 0;
      }
    }
    if (independent_columns && action->join_columns) {
      IREE_RETURN_IF_ERROR(loom_aie4_emit_instruction(
          builder, set, AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_COLUMN_END,
          loom_symbol_ref_null(), 0, NULL, NULL, action->location));
    }
  }
  return iree_ok_status();
}
