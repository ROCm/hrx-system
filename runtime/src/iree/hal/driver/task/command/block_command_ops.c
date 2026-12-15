// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/task/command/block_command_ops.h"

#include <stddef.h>
#include <string.h>

#include "iree/hal/driver/task/executable/executable.h"

//===----------------------------------------------------------------------===//
// Rollback support
//===----------------------------------------------------------------------===//

void iree_hal_cmd_build_rollback(iree_hal_cmd_block_builder_t* builder,
                                 iree_hal_cmd_build_token_t token) {
  iree_hal_cmd_block_builder_pop_cmd(builder, token.cmd_bytes, token.flags,
                                     token.fixup_count, token.binding_count,
                                     token.tile_count);
}

//===----------------------------------------------------------------------===//
// FILL
//===----------------------------------------------------------------------===//

iree_status_t iree_hal_cmd_build_fill(iree_hal_cmd_block_builder_t* builder,
                                      const iree_hal_fill_region_t* region,
                                      const void* pattern,
                                      iree_host_size_t pattern_length,
                                      iree_hal_cmd_fixup_t** out_fixups,
                                      iree_hal_cmd_build_token_t* out_token) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_ASSERT_ARGUMENT(pattern);
  IREE_ASSERT_ARGUMENT(out_fixups);
  IREE_ASSERT_ARGUMENT(out_token);
  const iree_device_size_t length =
      region->row_length * region->row_count * region->slice_count;
  const bool rectangular = !iree_hal_transfer_range_is_linear(
      region->row_length, region->row_count, region->slice_count,
      &region->target_strides);
  const iree_hal_cmd_flags_t flags =
      rectangular ? IREE_HAL_CMD_FLAG_RECTANGULAR : 0;
  const iree_host_size_t cmd_bytes =
      sizeof(iree_hal_cmd_fill_t) + (rectangular ? sizeof(*region) : 0);
  if (IREE_UNLIKELY(
          region->row_length != IREE_HAL_WHOLE_BUFFER &&
          !iree_hal_cmd_transfer_tile_count_is_representable(length))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "fill length exceeds block ISA tile capacity");
  }

  const uint32_t tile_count = region->row_length == IREE_HAL_WHOLE_BUFFER
                                  ? 1
                                  : iree_hal_cmd_transfer_tile_count(length);

  iree_hal_cmd_fill_t* cmd = NULL;
  iree_hal_cmd_fixup_t* fixups = NULL;
  out_token->command = NULL;
  out_token->cmd_bytes = cmd_bytes;
  out_token->flags = flags;
  out_token->fixup_count = 1;
  out_token->binding_count = 1;
  out_token->tile_count = tile_count;
  IREE_RETURN_IF_ERROR(iree_hal_cmd_block_builder_append_cmd(
      builder, IREE_HAL_CMD_FILL, flags, cmd_bytes, 1, 1, tile_count,
      (void**)&cmd, &fixups));

  const uint16_t binding_data_base =
      (uint16_t)(builder->total_binding_count - out_token->binding_count);
  cmd->target_binding = binding_data_base;
  cmd->pattern_length = (uint8_t)pattern_length;
  cmd->params.direct.target_offset = 0;
  cmd->params.direct.length = length;
  cmd->params.direct.pattern = 0;
  memcpy(&cmd->params.direct.pattern, pattern, pattern_length);

  if (rectangular) {
    memcpy(cmd + 1, region, sizeof(*region));
  }

  // Pre-fill fixup data_index. Caller sets span.
  fixups[0].data_index = binding_data_base;

  out_token->command = &cmd->header;
  *out_fixups = fixups;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// COPY
//===----------------------------------------------------------------------===//

iree_status_t iree_hal_cmd_build_copy(iree_hal_cmd_block_builder_t* builder,
                                      const iree_hal_transfer_region_t* region,
                                      iree_hal_cmd_fixup_t** out_fixups,
                                      iree_hal_cmd_build_token_t* out_token) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_ASSERT_ARGUMENT(out_fixups);
  IREE_ASSERT_ARGUMENT(out_token);
  const iree_device_size_t length =
      region->row_length * region->row_count * region->slice_count;
  const bool rectangular = !iree_hal_transfer_range_is_linear(
                               region->row_length, region->row_count,
                               region->slice_count, &region->target_strides) ||
                           !iree_hal_transfer_range_is_linear(
                               region->row_length, region->row_count,
                               region->slice_count, &region->source_strides);
  const iree_hal_cmd_flags_t flags =
      rectangular ? IREE_HAL_CMD_FLAG_RECTANGULAR : 0;
  const iree_host_size_t cmd_bytes =
      sizeof(iree_hal_cmd_copy_t) + (rectangular ? sizeof(*region) : 0);
  if (IREE_UNLIKELY(
          region->row_length != IREE_HAL_WHOLE_BUFFER &&
          !iree_hal_cmd_transfer_tile_count_is_representable(length))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "copy length exceeds block ISA tile capacity");
  }

  const uint32_t tile_count = region->row_length == IREE_HAL_WHOLE_BUFFER
                                  ? 1
                                  : iree_hal_cmd_transfer_tile_count(length);

  iree_hal_cmd_copy_t* cmd = NULL;
  iree_hal_cmd_fixup_t* fixups = NULL;
  out_token->command = NULL;
  out_token->cmd_bytes = cmd_bytes;
  out_token->flags = flags;
  out_token->fixup_count = 2;
  out_token->binding_count = 2;
  out_token->tile_count = tile_count;
  IREE_RETURN_IF_ERROR(iree_hal_cmd_block_builder_append_cmd(
      builder, IREE_HAL_CMD_COPY, flags, cmd_bytes, 2, 2, tile_count,
      (void**)&cmd, &fixups));

  const uint16_t binding_data_base =
      (uint16_t)(builder->total_binding_count - out_token->binding_count);
  cmd->source_binding = binding_data_base;
  cmd->target_binding = (uint16_t)(binding_data_base + 1);
  cmd->params.direct.source_offset = 0;
  cmd->params.direct.target_offset = 0;
  cmd->params.direct.length = length;

  if (rectangular) {
    memcpy(cmd + 1, region, sizeof(*region));
  }

  // Pre-fill fixup data_indices. Caller resolves bindings.
  fixups[0].data_index = binding_data_base;
  fixups[1].data_index = (uint16_t)(binding_data_base + 1);

  out_token->command = &cmd->header;
  *out_fixups = fixups;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// UPDATE
//===----------------------------------------------------------------------===//

iree_status_t iree_hal_cmd_build_update(
    iree_hal_cmd_block_builder_t* builder, const void* source_buffer,
    iree_host_size_t source_offset, const iree_hal_transfer_region_t* region,
    iree_device_size_t offset, iree_hal_cmd_fixup_t** out_fixups,
    iree_hal_cmd_build_token_t* out_token) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_ASSERT_ARGUMENT(source_buffer);
  IREE_ASSERT_ARGUMENT(out_fixups);
  IREE_ASSERT_ARGUMENT(out_token);
  const bool rectangular = !iree_hal_transfer_range_is_linear(
      region->row_length, region->row_count, region->slice_count,
      &region->target_strides);
  const iree_host_size_t geometry_bytes = rectangular ? sizeof(*region) : 0;
  const iree_device_size_t capacity =
      IREE_HAL_CMD_MAX_BYTE_LENGTH -
      offsetof(iree_hal_cmd_update_t, source_data) - geometry_bytes;
  const uint64_t slice_length = region->row_length * region->row_count;
  const uint64_t slice = offset / slice_length;
  const uint64_t row = (offset % slice_length) / region->row_length;
  const uint64_t column = offset % region->row_length;
  iree_hal_transfer_region_t piece = *region;
  piece.row_count = 1;
  piece.slice_count = 1;
  if (column || capacity < piece.row_length) {
    piece.row_length = iree_min(piece.row_length - column, capacity);
  } else if (row || capacity < slice_length) {
    piece.row_count =
        iree_min(region->row_count - row, capacity / piece.row_length);
  } else {
    piece.row_count = region->row_count;
    piece.slice_count =
        iree_min(region->slice_count - slice, capacity / slice_length);
  }
  const uint64_t source_position =
      column +
      (region->row_count > 1 ? row * region->source_strides.row_stride : 0) +
      (region->slice_count > 1 ? slice * region->source_strides.slice_stride
                               : 0);
  const uint64_t target_position =
      column +
      (region->row_count > 1 ? row * region->target_strides.row_stride : 0) +
      (region->slice_count > 1 ? slice * region->target_strides.slice_stride
                               : 0);
  const iree_device_size_t length = iree_hal_transfer_region_length(&piece);
  const uint32_t tile_count = 1;
  const iree_hal_cmd_flags_t flags =
      rectangular ? IREE_HAL_CMD_FLAG_RECTANGULAR : 0;
  const iree_host_size_t cmd_bytes = iree_host_align(
      offsetof(iree_hal_cmd_update_t, source_data) + geometry_bytes + length,
      8);

  iree_hal_cmd_update_t* cmd = NULL;
  iree_hal_cmd_fixup_t* fixups = NULL;
  out_token->command = NULL;
  out_token->cmd_bytes = cmd_bytes;
  out_token->flags = flags;
  out_token->fixup_count = 1;
  out_token->binding_count = 1;
  out_token->tile_count = tile_count;
  IREE_RETURN_IF_ERROR(iree_hal_cmd_block_builder_append_cmd(
      builder, IREE_HAL_CMD_UPDATE, flags, cmd_bytes, 1, 1, tile_count,
      (void**)&cmd, &fixups));

  const uint16_t binding_data_base =
      (uint16_t)(builder->total_binding_count - out_token->binding_count);
  cmd->target_binding = binding_data_base;
  cmd->target_offset = target_position;
  cmd->length = length;

  iree_hal_transfer_region_t capture = piece;
  capture.target_strides.row_stride = piece.row_length;
  capture.target_strides.slice_stride = piece.row_length * piece.row_count;
  iree_hal_transfer_copy_host(
      (const uint8_t*)source_buffer + source_offset + source_position,
      cmd->source_data + geometry_bytes, &capture);
  if (rectangular) {
    piece.source_strides = capture.target_strides;
    memcpy(cmd->source_data, &piece, sizeof(piece));
  }

  // Pre-fill fixup data_index. Caller sets span.
  fixups[0].data_index = binding_data_base;

  out_token->command = &cmd->header;
  *out_fixups = fixups;
  return iree_ok_status();
}

iree_status_t iree_hal_cmd_build_fence(iree_hal_cmd_block_builder_t* builder,
                                       iree_hal_atomic_flags_t atomic_flags) {
  IREE_ASSERT_ARGUMENT(builder);
  iree_hal_cmd_fence_t* command = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_cmd_block_builder_append_cmd(
      builder, IREE_HAL_CMD_FENCE, IREE_HAL_CMD_FLAG_NONE, sizeof(*command),
      /*fixup_count=*/0, /*binding_count=*/0,
      /*tile_count=*/1, (void**)&command, /*out_fixups=*/NULL));
  command->atomic_flags = atomic_flags;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Cache maintenance
//===----------------------------------------------------------------------===//

iree_status_t iree_hal_cmd_build_cache(
    iree_hal_cmd_block_builder_t* builder,
    const iree_hal_memory_transition_recipe_info_t* recipe,
    iree_hal_buffer_ref_t buffer_ref, iree_hal_cmd_fixup_t** out_fixups,
    iree_hal_cmd_build_token_t* out_token) {
  const uint16_t binding_count =
      recipe->executor == IREE_HAL_MEMORY_TRANSITION_EXECUTOR_HOST_DIRECT ? 1
                                                                          : 0;
  iree_hal_cmd_cache_t* command = NULL;
  *out_fixups = NULL;
  *out_token = (iree_hal_cmd_build_token_t){
      .cmd_bytes = sizeof(*command),
      .flags = IREE_HAL_CMD_FLAG_NONE,
      .fixup_count = binding_count,
      .binding_count = binding_count,
      .tile_count = 1,
  };
  IREE_RETURN_IF_ERROR(iree_hal_cmd_block_builder_append_cmd(
      builder, IREE_HAL_CMD_CACHE, IREE_HAL_CMD_FLAG_NONE, sizeof(*command),
      binding_count, binding_count, 1, (void**)&command, out_fixups));
  command->recipe = *recipe;
  command->buffer_ref = buffer_ref;
  if (binding_count) {
    command->target_binding = builder->total_binding_count - 1;
    (*out_fixups)[0].data_index = command->target_binding;
  }
  out_token->command = &command->header;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Scalar commands
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_cmd_build_scalar(
    iree_hal_cmd_block_builder_t* builder, iree_hal_cmd_opcode_t opcode,
    iree_host_size_t command_size, void** out_command,
    iree_hal_cmd_fixup_t** out_fixups, iree_hal_cmd_build_token_t* out_token) {
  out_token->command = NULL;
  out_token->cmd_bytes = command_size;
  out_token->flags = IREE_HAL_CMD_FLAG_NONE;
  out_token->fixup_count = 1;
  out_token->binding_count = 1;
  out_token->tile_count = 1;
  IREE_RETURN_IF_ERROR(iree_hal_cmd_block_builder_append_cmd(
      builder, opcode, IREE_HAL_CMD_FLAG_NONE, command_size,
      out_token->fixup_count, out_token->binding_count, out_token->tile_count,
      out_command, out_fixups));

  const uint16_t target_binding =
      (uint16_t)(builder->total_binding_count - out_token->binding_count);
  (*out_fixups)[0].data_index = target_binding;
  out_token->command = (iree_hal_cmd_header_t*)*out_command;
  return iree_ok_status();
}

iree_status_t iree_hal_cmd_build_timestamp(
    iree_hal_cmd_block_builder_t* builder, iree_hal_cmd_fixup_t** out_fixups,
    iree_hal_cmd_build_token_t* out_token) {
  iree_hal_cmd_timestamp_t* command = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_cmd_build_scalar(
      builder, IREE_HAL_CMD_TIMESTAMP, sizeof(*command), (void**)&command,
      out_fixups, out_token));
  command->target_binding = (*out_fixups)[0].data_index;
  command->reserved = 0;
  return iree_ok_status();
}

iree_status_t iree_hal_cmd_build_atomic_wait(
    iree_hal_cmd_block_builder_t* builder, iree_hal_atomic_wait_params_t params,
    iree_hal_cmd_fixup_t** out_fixups, iree_hal_cmd_build_token_t* out_token) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_ASSERT_ARGUMENT(out_fixups);
  IREE_ASSERT_ARGUMENT(out_token);

  iree_hal_cmd_atomic_wait_t* command = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_cmd_build_scalar(
      builder, IREE_HAL_CMD_ATOMIC_WAIT, sizeof(iree_hal_cmd_atomic_wait_t),
      (void**)&command, out_fixups, out_token));
  command->target_binding = (*out_fixups)[0].data_index;
  command->reserved = 0;
  command->params = params;
  return iree_ok_status();
}

iree_status_t iree_hal_cmd_build_atomic_store(
    iree_hal_cmd_block_builder_t* builder,
    iree_hal_atomic_store_params_t params, iree_hal_cmd_fixup_t** out_fixups,
    iree_hal_cmd_build_token_t* out_token) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_ASSERT_ARGUMENT(out_fixups);
  IREE_ASSERT_ARGUMENT(out_token);

  iree_hal_cmd_atomic_store_t* command = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_cmd_build_scalar(
      builder, IREE_HAL_CMD_ATOMIC_STORE, sizeof(iree_hal_cmd_atomic_store_t),
      (void**)&command, out_fixups, out_token));
  command->target_binding = (*out_fixups)[0].data_index;
  command->reserved = 0;
  command->params = params;
  return iree_ok_status();
}

iree_status_t iree_hal_cmd_build_atomic_rmw(
    iree_hal_cmd_block_builder_t* builder, iree_hal_atomic_rmw_params_t params,
    iree_hal_cmd_fixup_t** out_fixups, iree_hal_cmd_build_token_t* out_token) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_ASSERT_ARGUMENT(out_fixups);
  IREE_ASSERT_ARGUMENT(out_token);

  iree_hal_cmd_atomic_rmw_t* command = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_cmd_build_scalar(
      builder, IREE_HAL_CMD_ATOMIC_RMW, sizeof(iree_hal_cmd_atomic_rmw_t),
      (void**)&command, out_fixups, out_token));
  command->target_binding = (*out_fixups)[0].data_index;
  command->reserved = 0;
  command->params = params;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// DISPATCH
//===----------------------------------------------------------------------===//

iree_status_t iree_hal_cmd_build_dispatch(
    iree_hal_cmd_block_builder_t* builder, iree_hal_executable_t* executable,
    iree_hal_executable_function_t function,
    const iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
    iree_host_size_t binding_count, iree_hal_dispatch_flags_t flags,
    iree_hal_cmd_fixup_t** out_fixups, iree_hal_cmd_build_token_t* out_token) {
  IREE_ASSERT_ARGUMENT(builder);
  IREE_ASSERT_ARGUMENT(executable);
  IREE_ASSERT_ARGUMENT(out_fixups);
  IREE_ASSERT_ARGUMENT(out_token);

  if (iree_any_bit_set(flags, IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT)) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "exact work-item dispatch is not supported by the task backend");
  }
  if (iree_hal_dispatch_uses_custom_arguments(flags)) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "direct/indirect arguments are not supported in the block ISA");
  }
  const bool uses_indirect_parameters =
      iree_any_bit_set(flags, IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS);
  if (uses_indirect_parameters &&
      (config.workgroup_count_ref.offset % sizeof(uint32_t)) != 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "workgroup count offset does not match the required natural alignment "
        "of uint32_t");
  }
  if (uses_indirect_parameters &&
      config.workgroup_count_ref.length < sizeof(iree_hal_dispatch_params_t)) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "workgroup count buffer does not have the capacity to store the "
        "required 3 uint32_t values");
  }

  iree_hal_task_executable_t* task_executable =
      iree_hal_task_executable_cast(executable);
  if (!iree_hal_executable_function_is_index_in_range(
          function, task_executable->export_count)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "function id %" PRIu64
                            " out of range (count: %" PRIhsz ")",
                            function.value, task_executable->export_count);
  }
  const uint32_t export_ordinal = iree_hal_executable_function_index(function);

  iree_hal_executable_dispatch_attrs_v0_t dispatch_attrs = {0};
  if (task_executable->dispatch_attrs) {
    dispatch_attrs = task_executable->dispatch_attrs[export_ordinal];
  }

  // Validate constants.
  const iree_host_size_t expected_constant_length =
      dispatch_attrs.constant_byte_length;
  if (IREE_UNLIKELY(constants.data_length != expected_constant_length)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "constant byte length mismatch, expected %" PRIhsz
                            " but was provided %" PRIhsz,
                            expected_constant_length, constants.data_length);
  }

  // Validate bindings.
  if (IREE_UNLIKELY(binding_count != dispatch_attrs.binding_count)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "binding count mismatch, expected %u but was provided %" PRIhsz,
        (uint32_t)dispatch_attrs.binding_count, binding_count);
  }

  // Compute command size: fixed header + trailing constants, 8-byte aligned.
  iree_host_size_t cmd_bytes =
      iree_host_align(offsetof(iree_hal_cmd_dispatch_t, constants) +
                          dispatch_attrs.constant_byte_length,
                      8);

  // Compute tile count from static workgroup count. Indirect dispatches compute
  // the exact region tile count when the processor reaches the command and can
  // read the resolved parameter buffer; use a non-zero hint so old metadata
  // consumers still treat the region as potentially active.
  uint32_t tile_count = 1;
  if (!uses_indirect_parameters && !iree_hal_cmd_dispatch_calculate_tile_count(
                                       config.workgroup_count, &tile_count)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "dispatch exceeds block ISA tile capacity");
  }
  const uint16_t total_binding_count =
      (uint16_t)(binding_count + (uses_indirect_parameters ? 1 : 0));

  // Append the command and reserve fixup storage for all bindings.
  iree_hal_cmd_dispatch_t* cmd = NULL;
  iree_hal_cmd_fixup_t* fixups = NULL;
  iree_hal_cmd_flags_t cmd_flags = uses_indirect_parameters
                                       ? IREE_HAL_CMD_FLAG_INDIRECT
                                       : IREE_HAL_CMD_FLAG_NONE;
  if (iree_any_bit_set(
          dispatch_attrs.flags,
          IREE_HAL_EXECUTABLE_DISPATCH_FLAG_V0_PRESERVE_SUBNORMAL_INPUTS)) {
    cmd_flags |= IREE_HAL_CMD_FLAG_PRESERVE_SUBNORMAL_INPUTS;
  }
  if (iree_any_bit_set(
          dispatch_attrs.flags,
          IREE_HAL_EXECUTABLE_DISPATCH_FLAG_V0_PRESERVE_SUBNORMAL_RESULTS)) {
    cmd_flags |= IREE_HAL_CMD_FLAG_PRESERVE_SUBNORMAL_RESULTS;
  }
  out_token->command = NULL;
  out_token->cmd_bytes = cmd_bytes;
  out_token->flags = cmd_flags;
  out_token->fixup_count = total_binding_count;
  out_token->binding_count = total_binding_count;
  out_token->tile_count = tile_count;
  IREE_RETURN_IF_ERROR(iree_hal_cmd_block_builder_append_cmd(
      builder, IREE_HAL_CMD_DISPATCH, cmd_flags, cmd_bytes, total_binding_count,
      total_binding_count, tile_count, (void**)&cmd, &fixups));

  const uint16_t binding_data_base =
      (uint16_t)(builder->total_binding_count - total_binding_count);

  // Fill dispatch command fields.
  cmd->constant_byte_length = dispatch_attrs.constant_byte_length;
  cmd->binding_count = dispatch_attrs.binding_count;
  cmd->binding_data_base = binding_data_base;
  cmd->executable = task_executable;
  cmd->export_ordinal = (uint16_t)export_ordinal;
  cmd->reserved = 0;
  cmd->profile.command_index = UINT32_MAX;
  cmd->function = task_executable->dispatch_ptrs
                      ? task_executable->dispatch_ptrs[export_ordinal]
                      : NULL;
  cmd->workgroup_size[0] = config.workgroup_size[0];
  cmd->workgroup_size[1] = config.workgroup_size[1];
  cmd->workgroup_size[2] = config.workgroup_size[2];
  if (uses_indirect_parameters) {
    cmd->params.indirect.params_binding =
        (uint16_t)(binding_data_base + binding_count);
    cmd->params.indirect.reserved = 0;
    cmd->params.indirect.params_offset = 0;
    cmd->params.indirect.tile_count_hint = tile_count;
  } else {
    cmd->params.direct.workgroup_count[0] = config.workgroup_count[0];
    cmd->params.direct.workgroup_count[1] = config.workgroup_count[1];
    cmd->params.direct.workgroup_count[2] = config.workgroup_count[2];
  }
  cmd->tile_count = tile_count;
  cmd->tiles_per_reservation = 0;
  cmd->local_memory_size =
      (uint32_t)dispatch_attrs.local_memory_pages *
          IREE_HAL_EXECUTABLE_WORKGROUP_LOCAL_MEMORY_PAGE_SIZE +
      config.dynamic_workgroup_local_memory;

  // Copy constants into the FAM.
  if (dispatch_attrs.constant_byte_length > 0) {
    memcpy(cmd->constants, constants.data, dispatch_attrs.constant_byte_length);
  }

  // Pre-fill fixup data_indices. Caller resolves bindings.
  for (iree_host_size_t i = 0; i < binding_count; ++i) {
    fixups[i].data_index = (uint16_t)(binding_data_base + i);
  }
  if (uses_indirect_parameters) {
    fixups[binding_count].data_index =
        (uint16_t)(binding_data_base + binding_count);
  }

  out_token->command = &cmd->header;
  *out_fixups = fixups;
  return iree_ok_status();
}
