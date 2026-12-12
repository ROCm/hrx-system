// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/command/hal_command_buffer.h"

#include "iree/base/alignment.h"
#include "loom/runtime/command/format.h"

// Cold-path scratch for translating one entry's logical arguments to HAL slots.
typedef struct loom_cmd_program_hal_layout_t {
  // Reflected logical parameter and physical argument counts.
  iree_hal_executable_function_info_t info;
  // Borrowed slice of the recording's packed parameter descriptors.
  iree_hal_executable_function_parameter_t* parameters;
} loom_cmd_program_hal_layout_t;

// Dispatch recording consumes arguments synchronously. All entries share the
// largest required binding/constant spans instead of retaining one per entry.
typedef struct loom_cmd_program_hal_scratch_t {
  // Owned allocation containing parameter descriptors and dispatch scratch.
  uint8_t* storage;
  // Reused bindings, copied or retained by the HAL when recording a dispatch.
  iree_hal_buffer_ref_t* bindings;
  // Reused constants, including ABI padding cleared before each dispatch.
  uint8_t* constants;
} loom_cmd_program_hal_scratch_t;

static iree_status_t loom_cmd_program_hal_prepare_layouts(
    iree_host_size_t entry_count, const loom_cmd_program_hal_entry_t* entries,
    iree_allocator_t scratch_allocator, loom_cmd_program_hal_layout_t* layouts,
    loom_cmd_program_hal_scratch_t* scratch) {
  iree_host_size_t parameter_count = 0;
  iree_host_size_t binding_count = 0;
  iree_host_size_t constant_byte_length = 0;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < entry_count && iree_status_is_ok(status);
       ++i) {
    loom_cmd_program_hal_layout_t* layout = &layouts[i];
    status = iree_hal_executable_function_info(
        entries[i].executable, entries[i].function, &layout->info);
    if (iree_status_is_ok(status)) {
      if (!iree_host_size_checked_add(parameter_count,
                                      layout->info.parameter_count,
                                      &parameter_count)) {
        status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                  "command parameter count overflow");
      }
      binding_count = iree_max(binding_count, layout->info.binding_count);
      constant_byte_length =
          iree_max(constant_byte_length, layout->info.constant_byte_length);
    }
  }
  IREE_RETURN_IF_ERROR(status);
  iree_host_size_t total_size = 0;
  iree_host_size_t bindings_offset = 0;
  iree_host_size_t constants_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      0, &total_size,
      IREE_STRUCT_FIELD(parameter_count,
                        iree_hal_executable_function_parameter_t, NULL),
      IREE_STRUCT_FIELD_ALIGNED(binding_count, iree_hal_buffer_ref_t,
                                iree_alignof(iree_hal_buffer_ref_t),
                                &bindings_offset),
      IREE_STRUCT_FIELD(constant_byte_length, uint8_t, &constants_offset)));
  if (total_size) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
        scratch_allocator, total_size, (void**)&scratch->storage));
    scratch->bindings =
        (iree_hal_buffer_ref_t*)(scratch->storage + bindings_offset);
    scratch->constants = scratch->storage + constants_offset;
  }
  iree_hal_executable_function_parameter_t* parameters =
      (iree_hal_executable_function_parameter_t*)scratch->storage;
  for (iree_host_size_t i = 0; i < entry_count && iree_status_is_ok(status);
       ++i) {
    loom_cmd_program_hal_layout_t* layout = &layouts[i];
    layout->parameters = parameters;
    if (layout->info.parameter_count) {
      status = iree_hal_executable_function_parameters(
          entries[i].executable, entries[i].function,
          layout->info.parameter_count, parameters);
      parameters += layout->info.parameter_count;
    }
  }
  return status;
}

static iree_status_t loom_cmd_program_hal_buffer_ref(
    loom_cmd_program_buffer_ref_t ref,
    const iree_hal_buffer_binding_t* fixed_bindings,
    iree_hal_buffer_ref_t* out_ref) {
  if (ref.role != LOOM_CMD_PROGRAM_BUFFER_ROLE_FIXED) {
    *out_ref = iree_hal_make_indirect_buffer_ref(
        ref.root_index, ref.byte_offset, ref.byte_length);
    return iree_ok_status();
  }

  const iree_hal_buffer_binding_t binding = fixed_bindings[ref.root_index];
  if (!binding.buffer) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "fixed command root requires a buffer");
  }
  const bool is_whole_buffer = binding.length == IREE_HAL_WHOLE_BUFFER;
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_range(
      binding.buffer, binding.offset, is_whole_buffer ? 0 : binding.length));
  const iree_device_size_t binding_length =
      is_whole_buffer
          ? iree_hal_buffer_byte_length(binding.buffer) - binding.offset
          : binding.length;
  if (ref.byte_offset > binding_length ||
      (ref.byte_length != IREE_HAL_WHOLE_BUFFER &&
       ref.byte_length > binding_length - ref.byte_offset)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "command range [%" PRIu64 ", %" PRIu64
                            ") exceeds fixed root length %" PRIu64,
                            ref.byte_offset,
                            ref.byte_length == IREE_HAL_WHOLE_BUFFER
                                ? (uint64_t)binding_length
                                : ref.byte_offset + ref.byte_length,
                            (uint64_t)binding_length);
  }
  iree_device_size_t resolved_offset = 0;
  if (!iree_device_size_checked_add(binding.offset, ref.byte_offset,
                                    &resolved_offset)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "fixed command root offset overflows device size");
  }
  const iree_device_size_t resolved_length =
      ref.byte_length == IREE_HAL_WHOLE_BUFFER
          ? binding_length - ref.byte_offset
          : ref.byte_length;
  *out_ref = iree_hal_make_buffer_ref(binding.buffer, resolved_offset,
                                      resolved_length);
  return iree_ok_status();
}

static loom_cmd_program_buffer_ref_t loom_cmd_program_hal_read_buffer_ref(
    const uint8_t* data) {
  return (loom_cmd_program_buffer_ref_t){
      .role = iree_unaligned_load_le_u32(
          data + LOOM_CMD_PROGRAM_BUFFER_REF_ROLE_OFFSET),
      .root_index = iree_unaligned_load_le_u32(
          data + LOOM_CMD_PROGRAM_BUFFER_REF_ROOT_INDEX_OFFSET),
      .byte_offset = iree_unaligned_load_le_u64(
          data + LOOM_CMD_PROGRAM_BUFFER_REF_BYTE_OFFSET_OFFSET),
      .byte_length = iree_unaligned_load_le_u64(
          data + LOOM_CMD_PROGRAM_BUFFER_REF_BYTE_LENGTH_OFFSET),
  };
}

static iree_status_t loom_cmd_program_hal_pack_scalar(
    loom_cmd_program_argument_kind_t kind, const uint8_t** cursor,
    const iree_hal_executable_function_parameter_t* parameter,
    uint8_t* constants) {
  if (parameter->type != IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "scalar command argument requires a HAL constant");
  }
  const uint32_t size = parameter->size;
  const bool is_index = kind == LOOM_CMD_PROGRAM_ARGUMENT_KIND_INDEX;
  const bool is_offset = kind == LOOM_CMD_PROGRAM_ARGUMENT_KIND_OFFSET;
  if (!is_index && !is_offset) {
    const uint32_t expected_size =
        1u << (kind - LOOM_CMD_PROGRAM_ARGUMENT_KIND_B8);
    if (size != expected_size) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "scalar width mismatch: command %u, kernel %u",
                              expected_size, size);
    }
    memcpy(constants + parameter->offset, *cursor, size);
    *cursor += size;
    return iree_ok_status();
  }
  if (size != 4 && size != 8) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "index/offset requires a 32- or 64-bit constant");
  }
  const uint64_t value = iree_unaligned_load_le_u64(*cursor);
  if (size == 4 && ((is_index && ((int64_t)value < INT32_MIN ||
                                  (int64_t)value > INT32_MAX)) ||
                    (is_offset && value > UINT32_MAX))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "command index/offset does not fit kernel width");
  }
  if (size == 4) {
    iree_unaligned_store_le_u32(constants + parameter->offset, (uint32_t)value);
  } else {
    iree_unaligned_store_le_u64(constants + parameter->offset, value);
  }
  *cursor += sizeof(uint64_t);
  return iree_ok_status();
}

static iree_status_t loom_cmd_program_hal_record_dispatch(
    const loom_cmd_program_t* program,
    const loom_cmd_program_command_t* command,
    const iree_hal_buffer_binding_t* fixed_bindings,
    const loom_cmd_program_hal_entry_t* entries,
    const loom_cmd_program_hal_layout_t* layouts,
    const loom_cmd_program_hal_scratch_t* scratch,
    iree_hal_command_buffer_t* command_buffer) {
  const loom_cmd_program_command_kind_t kind =
      loom_cmd_program_command_kind_base(command->kind);
  const bool is_direct = kind == LOOM_CMD_PROGRAM_COMMAND_KIND_DISPATCH_DIRECT;
  const uint32_t entry_index =
      is_direct ? command->payload.dispatch_direct.entry_index
                : command->payload.dispatch_indirect.entry_index;
  const loom_cmd_program_hal_entry_t* entry = &entries[entry_index];
  const loom_cmd_program_hal_layout_t* layout = &layouts[entry_index];
  const loom_cmd_program_entry_schema_t schema =
      loom_cmd_program_entry_schema_at(program, command->argument_schema_index);
  if (schema.argument_count != layout->info.parameter_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "command/kernel argument count mismatch: %u vs %u",
                            schema.argument_count,
                            layout->info.parameter_count);
  }
  const uint8_t* cursor =
      loom_cmd_program_command_argument_data(program, command).data;
  if (layout->info.binding_count) {
    memset(scratch->bindings, 0,
           layout->info.binding_count * sizeof(*scratch->bindings));
  }
  if (layout->info.constant_byte_length) {
    memset(scratch->constants, 0, layout->info.constant_byte_length);
  }
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0; i < schema.argument_count && iree_status_is_ok(status);
       ++i) {
    const loom_cmd_program_argument_kind_t argument_kind =
        loom_cmd_program_entry_schema_kind_at(program, &schema, i);
    const iree_hal_executable_function_parameter_t* parameter =
        &layout->parameters[i];
    if (argument_kind == LOOM_CMD_PROGRAM_ARGUMENT_KIND_BUFFER) {
      if (parameter->type !=
          IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_BINDING) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "buffer command argument requires a HAL "
                                  "binding, not a raw pointer");
      } else {
        status = loom_cmd_program_hal_buffer_ref(
            loom_cmd_program_hal_read_buffer_ref(cursor), fixed_bindings,
            &scratch->bindings[parameter->offset]);
        cursor += LOOM_CMD_PROGRAM_BUFFER_REF_SIZE;
      }
    } else {
      status = loom_cmd_program_hal_pack_scalar(argument_kind, &cursor,
                                                parameter, scratch->constants);
    }
  }
  if (iree_status_is_ok(status)) {
    iree_hal_dispatch_config_t config = {0};
    iree_hal_dispatch_flags_t flags = IREE_HAL_DISPATCH_FLAG_NONE;
    if (is_direct) {
      config = iree_hal_make_static_dispatch_config(
          command->payload.dispatch_direct.workgroup_count_x,
          command->payload.dispatch_direct.workgroup_count_y,
          command->payload.dispatch_direct.workgroup_count_z);
    } else {
      status = loom_cmd_program_hal_buffer_ref(
          loom_cmd_program_buffer_ref_at(
              program,
              command->payload.dispatch_indirect.workgroup_count_buffer_ref),
          fixed_bindings, &config.workgroup_count_ref);
      flags = kind == LOOM_CMD_PROGRAM_COMMAND_KIND_DISPATCH_INDIRECT_STATIC
                  ? IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_PARAMETERS
                  : IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS;
    }
    if (iree_status_is_ok(status)) {
      const iree_hal_buffer_ref_list_t bindings = {layout->info.binding_count,
                                                   scratch->bindings};
      status = iree_hal_command_buffer_dispatch(
          command_buffer, entry->executable, entry->function, config,
          iree_make_const_byte_span(scratch->constants,
                                    layout->info.constant_byte_length),
          bindings, flags);
    }
  }
  return status;
}

static iree_hal_execution_stage_t loom_cmd_program_hal_wave_stages(
    const loom_cmd_program_t* program, loom_cmd_program_command_range_t range) {
  const iree_hal_execution_stage_t stages =
      IREE_HAL_EXECUTION_STAGE_DISPATCH | IREE_HAL_EXECUTION_STAGE_TRANSFER;
  // A leading direct command may share its wave with indirect consumers.
  for (uint32_t i = 0; i < range.command_count; ++i) {
    const loom_cmd_program_command_kind_t kind =
        loom_cmd_program_command_kind_base(
            loom_cmd_program_command_at(program, range.first_command + i).kind);
    if (kind == LOOM_CMD_PROGRAM_COMMAND_KIND_DISPATCH_INDIRECT_STATIC ||
        kind == LOOM_CMD_PROGRAM_COMMAND_KIND_DISPATCH_INDIRECT_DYNAMIC) {
      return stages | IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS;
    }
  }
  return stages;
}

static iree_status_t loom_cmd_program_hal_record_wave(
    const loom_cmd_program_t* program, loom_cmd_program_command_range_t range,
    const iree_hal_buffer_binding_t* fixed_bindings,
    const loom_cmd_program_hal_entry_t* entries,
    const loom_cmd_program_hal_layout_t* layouts,
    const loom_cmd_program_hal_scratch_t* scratch,
    iree_hal_command_buffer_t* command_buffer) {
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0; i < range.command_count && iree_status_is_ok(status);
       ++i) {
    const loom_cmd_program_command_t command =
        loom_cmd_program_command_at(program, range.first_command + i);
    switch (loom_cmd_program_command_kind_base(command.kind)) {
      case LOOM_CMD_PROGRAM_COMMAND_KIND_BARRIER_EXECUTION:
        break;
      case LOOM_CMD_PROGRAM_COMMAND_KIND_TIMESTAMP:
        status = iree_make_status(
            IREE_STATUS_UNIMPLEMENTED,
            "command timestamp HAL materialization is not implemented");
        break;
      case LOOM_CMD_PROGRAM_COMMAND_KIND_FILL: {
        iree_hal_buffer_ref_t target = {0};
        status = loom_cmd_program_hal_buffer_ref(
            loom_cmd_program_buffer_ref_at(
                program, command.payload.fill.target_buffer_ref),
            fixed_bindings, &target);
        uint8_t pattern[4];
        iree_unaligned_store_le_u32(pattern, command.payload.fill.pattern);
        if (iree_status_is_ok(status)) {
          status = iree_hal_command_buffer_fill_buffer_linear(
              command_buffer, target, pattern,
              command.payload.fill.pattern_length, IREE_HAL_FILL_FLAG_NONE);
        }
        break;
      }
      case LOOM_CMD_PROGRAM_COMMAND_KIND_COPY: {
        iree_hal_buffer_ref_t source = {0};
        iree_hal_buffer_ref_t target = {0};
        status = loom_cmd_program_hal_buffer_ref(
            loom_cmd_program_buffer_ref_at(
                program, command.payload.copy.source_buffer_ref),
            fixed_bindings, &source);
        if (iree_status_is_ok(status)) {
          status = loom_cmd_program_hal_buffer_ref(
              loom_cmd_program_buffer_ref_at(
                  program, command.payload.copy.target_buffer_ref),
              fixed_bindings, &target);
        }
        if (iree_status_is_ok(status)) {
          status = iree_hal_command_buffer_copy_buffer_linear(
              command_buffer, source, target, IREE_HAL_COPY_FLAG_NONE);
        }
        break;
      }
      default:
        status = loom_cmd_program_hal_record_dispatch(
            program, &command, fixed_bindings, entries, layouts, scratch,
            command_buffer);
        break;
    }
  }
  return status;
}

static iree_status_t loom_cmd_program_hal_record(
    const loom_cmd_program_t* program, loom_cmd_program_command_range_t range,
    const iree_hal_buffer_binding_t* fixed_bindings,
    const loom_cmd_program_hal_entry_t* entries,
    const loom_cmd_program_hal_layout_t* layouts,
    const loom_cmd_program_hal_scratch_t* scratch,
    iree_hal_command_buffer_t* command_buffer) {
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_begin(command_buffer));
  // A program or selected range exchanges payloads with staging and other
  // invocations. Its semaphore edges order execution; the recording owns
  // visibility across that external boundary, including indirect count reads.
  const iree_hal_execution_stage_t stages =
      IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS |
      IREE_HAL_EXECUTION_STAGE_DISPATCH | IREE_HAL_EXECUTION_STAGE_TRANSFER;
  const iree_hal_barrier_t acquire = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
      .target_stage_mask = stages,
      .flags = IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE,
  };
  IREE_RETURN_IF_ERROR(
      iree_hal_command_buffer_barrier(command_buffer, &acquire));
  loom_cmd_program_barrier_wave_iterator_t iterator;
  loom_cmd_program_barrier_wave_iterator_initialize(program, &iterator);
  iterator.next_command = range.first_command;
  const uint32_t end = range.first_command + range.command_count;
  IREE_ASSERT_LE(end, program->commands.count);
  loom_cmd_program_barrier_wave_t wave;
  iree_hal_execution_stage_t source_stages =
      IREE_HAL_EXECUTION_STAGE_DISPATCH | IREE_HAL_EXECUTION_STAGE_TRANSFER;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status) && iterator.next_command < end &&
         loom_cmd_program_barrier_wave_iterator_next(&iterator, &wave)) {
    IREE_ASSERT_LE(iterator.next_command, end);
    const iree_hal_execution_stage_t target_stages =
        loom_cmd_program_hal_wave_stages(program, wave.commands);
    if (wave.ordinal != 0) {
      iree_hal_memory_barrier_t barrier = {
          .source_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE |
                          IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE,
          .target_scope = IREE_HAL_ACCESS_SCOPE_DISPATCH_READ |
                          IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE |
                          IREE_HAL_ACCESS_SCOPE_TRANSFER_READ |
                          IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE,
      };
      if (iree_any_bit_set(target_stages,
                           IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS)) {
        barrier.target_scope |= IREE_HAL_ACCESS_SCOPE_INDIRECT_COMMAND_READ;
      }
      // Count publication targets command processing, not shader reads. The
      // predecessor stage also orders indirect reads before count reuse.
      const iree_hal_barrier_t dependency = {
          .source_stage_mask = source_stages,
          .target_stage_mask = target_stages,
          .memory_barrier_count = 1,
          .memory_barriers = &barrier,
      };
      status = iree_hal_command_buffer_barrier(command_buffer, &dependency);
    }
    if (iree_status_is_ok(status)) {
      status = loom_cmd_program_hal_record_wave(
          program, wave.commands, fixed_bindings, entries, layouts, scratch,
          command_buffer);
    }
    source_stages = target_stages;
  }
  if (iree_status_is_ok(status)) {
    const iree_hal_barrier_t release = {
        .source_stage_mask = stages,
        .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
        .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
    };
    status = iree_hal_command_buffer_barrier(command_buffer, &release);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_end(command_buffer);
  }
  return status;
}

iree_status_t loom_cmd_program_hal_command_buffer_create(
    const iree_hal_queue_family_t* queue_family,
    iree_hal_command_buffer_mode_t mode, const loom_cmd_program_t* program,
    const loom_cmd_program_command_range_t* range,
    iree_host_size_t fixed_buffer_count,
    const iree_hal_buffer_binding_t* fixed_bindings,
    iree_host_size_t entry_count, const loom_cmd_program_hal_entry_t* entries,
    iree_allocator_t scratch_allocator,
    iree_hal_command_buffer_t** out_command_buffer) {
  if (fixed_buffer_count != program->requirements.fixed_buffer_count ||
      entry_count != program->requirements.entry_count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "command resource counts do not match requirements");
  }
  if (program->issue_arguments.count != 0) {
    // Reusable command buffers capture argument payloads when recorded, so
    // issue-time scalar arguments need an issuer that patches each dispatch.
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "HAL command buffers do not yet supply issue-time scalar arguments");
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, entry_count);
  loom_cmd_program_hal_layout_t* layouts = NULL;
  if (entry_count) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_allocator_malloc_array(scratch_allocator, entry_count,
                                        sizeof(*layouts), (void**)&layouts));
  }
  IREE_TRACE_ZONE_BEGIN_NAMED(z_layouts,
                              "loom_cmd_program_hal_prepare_layouts");
  loom_cmd_program_hal_scratch_t scratch = {0};
  iree_status_t status = loom_cmd_program_hal_prepare_layouts(
      entry_count, entries, scratch_allocator, layouts, &scratch);
  IREE_TRACE_ZONE_END(z_layouts);
  iree_hal_command_buffer_t* command_buffer = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_hal_command_buffer_create(
        queue_family, mode,
        IREE_HAL_COMMAND_CATEGORY_DISPATCH | IREE_HAL_COMMAND_CATEGORY_TRANSFER,
        program->requirements.rebindable_binding_count, &command_buffer);
  }
  if (iree_status_is_ok(status)) {
    IREE_TRACE_ZONE_BEGIN_NAMED(z_record, "loom_cmd_program_hal_record");
    status = loom_cmd_program_hal_record(
        program, range ? *range : loom_cmd_program_command_range_all(program),
        fixed_bindings, entries, layouts, &scratch, command_buffer);
    IREE_TRACE_ZONE_END(z_record);
  }
  IREE_TRACE_ZONE_BEGIN_NAMED(z_release,
                              "loom_cmd_program_hal_release_layouts");
  iree_allocator_free(scratch_allocator, scratch.storage);
  iree_allocator_free(scratch_allocator, layouts);
  IREE_TRACE_ZONE_END(z_release);
  if (iree_status_is_ok(status)) {
    *out_command_buffer = command_buffer;
  } else {
    iree_hal_command_buffer_release(command_buffer);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}
