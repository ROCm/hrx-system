// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/command_buffer_validation.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "iree/hal/buffer.h"
#include "iree/hal/detail.h"
#include "iree/hal/executable.h"
#include "iree/hal/memory_scope.h"
#include "iree/hal/resource.h"

// Returns success iff the command buffer was created for the given categories.
static iree_status_t iree_hal_command_buffer_validate_categories(
    const iree_hal_command_buffer_t* command_buffer,
    const iree_hal_command_buffer_validation_state_t* validation_state,
    iree_hal_command_category_t required_categories) {
  if (IREE_UNLIKELY(!validation_state->has_began ||
                    validation_state->has_ended)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "command buffer is not in a recording state; all "
                            "recording must happen between a begin/end pair");
  }
  if (required_categories &&
      !iree_all_bits_set(command_buffer->allowed_categories,
                         required_categories)) {
#if IREE_STATUS_MODE
    iree_bitfield_string_temp_t temp0, temp1;
    iree_string_view_t required_categories_str =
        iree_hal_command_category_format(required_categories, &temp0);
    iree_string_view_t allowed_categories_str =
        iree_hal_command_category_format(command_buffer->allowed_categories,
                                         &temp1);
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "operation requires categories %.*s but command buffer only supports "
        "%.*s",
        (int)required_categories_str.size, required_categories_str.data,
        (int)allowed_categories_str.size, allowed_categories_str.data);
#else
    return iree_status_from_code(IREE_STATUS_FAILED_PRECONDITION);
#endif  // IREE_STATUS_MODE
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_command_buffer_validate_binding_requirements(
    iree_hal_command_buffer_t* command_buffer,
    const iree_hal_command_buffer_validation_state_t* validation_state,
    iree_hal_buffer_binding_t binding,
    iree_hal_buffer_binding_requirements_t requirements) {
  // Check for binding presence.
  if (requirements.type == IREE_HAL_MEMORY_TYPE_NONE &&
      !requirements.requires_storage &&
      requirements.usage == IREE_HAL_BUFFER_USAGE_NONE) {
    // Binding slot is unused and its value in the table is ignored.
    return iree_ok_status();
  } else if (!binding.buffer) {
    // Binding is used and required.
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "binding table slot requires a buffer but none was provided");
  }

  // Verify buffer compatibility.
  if (requirements.requires_storage) {
    IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_usage_any(
        iree_hal_buffer_family_usage(binding.buffer,
                                     command_buffer->queue_family),
        IREE_HAL_BUFFER_USAGE_STORAGE));
  }
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_family_usage(
      binding.buffer, command_buffer->queue_family, requirements.usage));
  if (requirements.access != IREE_HAL_MEMORY_ACCESS_NONE) {
    IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_access(
        iree_hal_buffer_allowed_access(binding.buffer), requirements.access));
  }
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_memory_type(
      iree_hal_buffer_memory_type(binding.buffer), requirements.type));

  // Verify that the binding range is valid and that any commands that reference
  // it are in range.
  const bool is_whole_buffer = binding.length == IREE_HAL_WHOLE_BUFFER;
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_range(
      binding.buffer, binding.offset, is_whole_buffer ? 0 : binding.length));
  const iree_device_size_t binding_length =
      is_whole_buffer
          ? iree_hal_buffer_byte_length(binding.buffer) - binding.offset
          : binding.length;
  if (IREE_UNLIKELY(requirements.min_byte_length > binding_length)) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "at least one command references a range outside of the bound buffer "
        "(required length=%" PRIdsz ", binding offset=%" PRIdsz
        ", binding length=%" PRIdsz ")",
        requirements.min_byte_length, binding.offset, binding_length);
  }

  // Ensure the offset and length have an alignment matching the value length.
  const iree_device_size_t absolute_binding_offset =
      iree_hal_buffer_byte_offset(binding.buffer) + binding.offset;
  if (requirements.min_byte_length_alignment &&
      (binding_length % requirements.min_byte_length_alignment) != 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "resolved binding length does not match the required fill alignment "
        "(length=%" PRIdsz ", alignment=%" PRIdsz ")",
        binding_length, requirements.min_byte_length_alignment);
  }
  if (requirements.min_byte_alignment &&
      (absolute_binding_offset % requirements.min_byte_alignment) != 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "resolved binding address does not match the "
        "required alignment of one or more command "
        "(absolute_offset=%" PRIdsz ", min_byte_alignment=%" PRIhsz ")",
        absolute_binding_offset, requirements.min_byte_alignment);
  }
  if (requirements.incompatible_min_byte_alignment &&
      (absolute_binding_offset %
       requirements.incompatible_min_byte_alignment) != 0) {
    return iree_make_status(
        IREE_STATUS_INCOMPATIBLE,
        "resolved atomic target address does not match the opt-in "
        "required alignment "
        "(absolute_offset=%" PRIdsz ", min_byte_alignment=%" PRIhsz ")",
        absolute_binding_offset, requirements.incompatible_min_byte_alignment);
  }

  return iree_ok_status();
}

static iree_status_t iree_hal_command_buffer_validate_buffer_requirements(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* validation_state,
    iree_hal_buffer_ref_t buffer_ref,
    iree_hal_buffer_binding_requirements_t requirements) {
  // Remaining-range references require their start to fit; their length is
  // resolved against the actual binding at execution time. Fixed ranges require
  // the entire extent, without allowing the addition to wrap.
  requirements.min_byte_length = buffer_ref.offset;
  if (buffer_ref.length != IREE_HAL_WHOLE_BUFFER &&
      IREE_UNLIKELY(
          !iree_device_size_checked_add(buffer_ref.offset, buffer_ref.length,
                                        &requirements.min_byte_length))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "buffer reference range overflows device size "
                            "(offset=%" PRIdsz ", length=%" PRIdsz ")",
                            buffer_ref.offset, buffer_ref.length);
  }

  // If the buffer is directly specified we can validate it inline.
  if (buffer_ref.buffer) {
    iree_hal_buffer_binding_t binding = {
        .buffer = buffer_ref.buffer,
        .offset = 0,
        .length = iree_hal_buffer_byte_length(buffer_ref.buffer),
    };
    return iree_hal_command_buffer_validate_binding_requirements(
        command_buffer, validation_state, binding, requirements);
  }

  // Ensure the buffer binding table slot is within range. Note that the
  // binding table provided may have more bindings than required so we only
  // verify against the declared command buffer capacity.
  if (IREE_UNLIKELY(buffer_ref.buffer_slot >=
                    command_buffer->binding_capacity)) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "indirect buffer reference slot %u is out range of the declared "
        "binding capacity of the command buffer %u",
        buffer_ref.buffer_slot, command_buffer->binding_capacity);
  }
  command_buffer->binding_count =
      iree_max(command_buffer->binding_count, buffer_ref.buffer_slot + 1);

  // Merge the binding requirements into the table.
  iree_hal_buffer_binding_requirements_t* table_requirements =
      &validation_state->binding_requirements[buffer_ref.buffer_slot];
  table_requirements->usage |= requirements.usage;
  table_requirements->requires_storage |= requirements.requires_storage;
  table_requirements->access |= requirements.access;
  table_requirements->type |= requirements.type;
  table_requirements->min_byte_length = iree_max(
      table_requirements->min_byte_length, requirements.min_byte_length);
  table_requirements->min_byte_length_alignment =
      iree_max(table_requirements->min_byte_length_alignment,
               requirements.min_byte_length_alignment);
  if (requirements.min_byte_alignment) {
    table_requirements->min_byte_alignment =
        table_requirements->min_byte_alignment
            ? iree_device_size_lcm(table_requirements->min_byte_alignment,
                                   requirements.min_byte_alignment)
            : requirements.min_byte_alignment;
  }
  if (requirements.incompatible_min_byte_alignment) {
    table_requirements->incompatible_min_byte_alignment =
        table_requirements->incompatible_min_byte_alignment
            ? iree_device_size_lcm(
                  table_requirements->incompatible_min_byte_alignment,
                  requirements.incompatible_min_byte_alignment)
            : requirements.incompatible_min_byte_alignment;
  }

  return iree_ok_status();
}

void iree_hal_command_buffer_initialize_validation(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* out_validation_state) {
  out_validation_state->has_began = false;
  out_validation_state->has_ended = false;
  out_validation_state->debug_group_depth = 0;
}

iree_status_t iree_hal_command_buffer_begin_validation(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* validation_state) {
  if (validation_state->has_began && validation_state->has_ended) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "command buffer has already been recorded; "
                            "re-recording command buffers is not allowed");
  } else if (validation_state->has_began) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "command buffer is already in a recording state");
  }
  validation_state->has_began = true;
  return iree_ok_status();
}

iree_status_t iree_hal_command_buffer_end_validation(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* validation_state) {
  if (validation_state->debug_group_depth != 0) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "unbalanced debug group depth (expected 0, is %d)",
                            validation_state->debug_group_depth);
  } else if (!validation_state->has_began || validation_state->has_ended) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "command buffer is not in a recording state");
  }
  validation_state->has_ended = true;
  return iree_ok_status();
}

iree_status_t iree_hal_command_buffer_begin_debug_group_validation(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* validation_state,
    iree_string_view_t label, iree_hal_label_color_t label_color,
    const iree_hal_label_location_t* location) {
  ++validation_state->debug_group_depth;
  return iree_ok_status();
}

iree_status_t iree_hal_command_buffer_end_debug_group_validation(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* validation_state) {
  --validation_state->debug_group_depth;
  return iree_ok_status();
}

iree_status_t iree_hal_command_buffer_barrier_validation(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* validation_state,
    const iree_hal_barrier_t* barrier) {
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_categories(
      command_buffer, validation_state, /*required_categories=*/0));
  for (iree_host_size_t i = 0; i < barrier->buffer_barrier_count; ++i) {
    const iree_hal_buffer_barrier_t* range = &barrier->buffer_barriers[i];
    const iree_hal_buffer_ref_t ref = range->buffer_ref;
    const uint32_t effects = range->recipe ? range->recipe->effects.bits : 0;
    const iree_hal_buffer_binding_requirements_t requirements = {
        .type = IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
        .access = ((effects & IREE_HAL_MEMORY_EFFECT_HOST_FLUSH)
                       ? IREE_HAL_MEMORY_ACCESS_WRITE
                       : 0) |
                  ((effects & IREE_HAL_MEMORY_EFFECT_HOST_INVALIDATE)
                       ? IREE_HAL_MEMORY_ACCESS_READ
                       : 0),
    };
    IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_buffer_requirements(
        command_buffer, validation_state, ref, requirements));
  }
  return iree_ok_status();
}

iree_status_t iree_hal_command_buffer_timestamp_validation(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* validation_state,
    iree_hal_buffer_ref_t target_ref) {
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_categories(
      command_buffer, validation_state, IREE_HAL_COMMAND_CATEGORY_TRANSFER));
  if (IREE_UNLIKELY(target_ref.length != sizeof(uint64_t) ||
                    target_ref.offset % sizeof(uint64_t) != 0)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "timestamp target requires an eight-byte length and aligned offset");
  }
  const iree_hal_buffer_binding_requirements_t requirements = {
      .usage = IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET,
      .access = IREE_HAL_MEMORY_ACCESS_WRITE,
      .type = IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
      .min_byte_alignment = sizeof(uint64_t),
  };
  return iree_hal_command_buffer_validate_buffer_requirements(
      command_buffer, validation_state, target_ref, requirements);
}

static iree_status_t iree_hal_command_buffer_atomic_target_validation(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* validation_state,
    iree_hal_buffer_ref_t target_ref, iree_hal_atomic_width_t width,
    iree_hal_atomic_target_error_mode_t target_error_mode,
    iree_hal_buffer_usage_t usage, iree_hal_memory_access_t access) {
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_categories(
      command_buffer, validation_state, IREE_HAL_COMMAND_CATEGORY_ATOMIC));

  const iree_device_size_t byte_count = iree_hal_atomic_width_byte_count(width);
  if (IREE_UNLIKELY(target_ref.length != byte_count)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "atomic target length must equal the selected width "
        "(length=%" PRIdsz ", width_bytes=%" PRIdsz ")",
        target_ref.length, byte_count);
  }
  if (IREE_UNLIKELY((target_ref.offset % byte_count) != 0)) {
    const iree_status_code_t status_code =
        target_error_mode == IREE_HAL_ATOMIC_TARGET_ERROR_MODE_INCOMPATIBLE
            ? IREE_STATUS_INCOMPATIBLE
            : IREE_STATUS_INVALID_ARGUMENT;
    return iree_make_status(status_code,
                            "atomic target offset is not naturally aligned "
                            "(offset=%" PRIdsz ", alignment=%" PRIdsz ")",
                            target_ref.offset, byte_count);
  }
  if (target_ref.buffer &&
      IREE_UNLIKELY(
          (iree_hal_buffer_byte_offset(target_ref.buffer) % byte_count) != 0)) {
    const iree_status_code_t status_code =
        target_error_mode == IREE_HAL_ATOMIC_TARGET_ERROR_MODE_INCOMPATIBLE
            ? IREE_STATUS_INCOMPATIBLE
            : IREE_STATUS_INVALID_ARGUMENT;
    return iree_make_status(
        status_code,
        "atomic target buffer base is not naturally aligned "
        "(buffer_offset=%" PRIdsz ", alignment=%" PRIdsz ")",
        iree_hal_buffer_byte_offset(target_ref.buffer), byte_count);
  }
  const iree_hal_buffer_binding_requirements_t target_requirements = {
      .usage = usage,
      .access = access,
      .type = IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
      .min_byte_alignment =
          target_error_mode == IREE_HAL_ATOMIC_TARGET_ERROR_MODE_DEFAULT
              ? byte_count
              : 0,
      .incompatible_min_byte_alignment =
          target_error_mode == IREE_HAL_ATOMIC_TARGET_ERROR_MODE_INCOMPATIBLE
              ? byte_count
              : 0,
  };
  return iree_hal_command_buffer_validate_buffer_requirements(
      command_buffer, validation_state, target_ref, target_requirements);
}

iree_status_t iree_hal_command_buffer_atomic_wait_validation(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* validation_state,
    iree_hal_execution_stage_t source_stage_mask,
    iree_hal_execution_stage_t target_stage_mask,
    iree_hal_buffer_ref_t target_ref, iree_hal_atomic_wait_params_t params) {
  IREE_RETURN_IF_ERROR(iree_hal_atomic_wait_params_validate(params));
  return iree_hal_command_buffer_atomic_target_validation(
      command_buffer, validation_state, target_ref, params.width,
      params.target_error_mode, IREE_HAL_BUFFER_USAGE_STORAGE_READ,
      IREE_HAL_MEMORY_ACCESS_READ);
}

iree_status_t iree_hal_command_buffer_atomic_store_validation(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* validation_state,
    iree_hal_execution_stage_t source_stage_mask,
    iree_hal_execution_stage_t target_stage_mask,
    iree_hal_buffer_ref_t target_ref, iree_hal_atomic_store_params_t params) {
  IREE_RETURN_IF_ERROR(iree_hal_atomic_store_params_validate(params));
  return iree_hal_command_buffer_atomic_target_validation(
      command_buffer, validation_state, target_ref, params.width,
      params.target_error_mode, IREE_HAL_BUFFER_USAGE_STORAGE_WRITE,
      IREE_HAL_MEMORY_ACCESS_WRITE);
}

iree_status_t iree_hal_command_buffer_atomic_rmw_validation(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* validation_state,
    iree_hal_execution_stage_t source_stage_mask,
    iree_hal_execution_stage_t target_stage_mask,
    iree_hal_buffer_ref_t target_ref, iree_hal_atomic_rmw_params_t params) {
  IREE_RETURN_IF_ERROR(iree_hal_atomic_rmw_params_validate(params));
  return iree_hal_command_buffer_atomic_target_validation(
      command_buffer, validation_state, target_ref, params.width,
      params.target_error_mode, IREE_HAL_BUFFER_USAGE_STORAGE,
      IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE);
}

iree_status_t iree_hal_command_buffer_advise_buffer_validation(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* validation_state,
    iree_hal_buffer_ref_t buffer_ref, iree_hal_memory_advise_flags_t flags,
    uint64_t arg0, uint64_t arg1) {
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_categories(
      command_buffer, validation_state, IREE_HAL_COMMAND_CATEGORY_TRANSFER));

  const iree_hal_buffer_binding_requirements_t buffer_reqs = {
      .type = IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
  };
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_buffer_requirements(
      command_buffer, validation_state, buffer_ref, buffer_reqs));

  return iree_ok_status();
}

// Validates the fixed geometry before any backend consumes its products. Only
// the single-row copy/fill form may defer its length to a binding at execution.
static iree_status_t iree_hal_command_buffer_validate_transfer_extent(
    uint64_t row_length, uint64_t row_count, uint64_t slice_count,
    bool allow_whole) {
  if (row_length == IREE_HAL_WHOLE_BUFFER) {
    if (allow_whole && row_count == 1 && slice_count == 1) {
      return iree_ok_status();
    }
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "only single-row copies and fills admit WHOLE_BUFFER");
  }
  uint64_t length = 0;
  if (!iree_checked_mul_u64(row_length, row_count, &length) ||
      !iree_checked_mul_u64(length, slice_count, &length)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "transfer useful byte count overflows");
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_command_buffer_validate_transfer_buffer(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* validation_state,
    iree_hal_buffer_ref_t reference, uint64_t row_length, uint64_t row_count,
    uint64_t slice_count, const iree_hal_transfer_strides_t* strides,
    iree_hal_buffer_binding_requirements_t requirements) {
  if (row_length != IREE_HAL_WHOLE_BUFFER) {
    if (!iree_hal_transfer_range_fits(0, row_length, row_count, slice_count,
                                      strides, reference.length)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "transfer geometry exceeds its binding window");
    }
    // Fixed geometry imposes a minimum even when the caller permits the whole
    // remaining binding. Capture that bound now for indirect invocation checks.
    if (reference.length == IREE_HAL_WHOLE_BUFFER) {
      reference.length = iree_hal_transfer_range_length(row_length, row_count,
                                                        slice_count, strides);
    }
  }
  return iree_hal_command_buffer_validate_buffer_requirements(
      command_buffer, validation_state, reference, requirements);
}

iree_status_t iree_hal_command_buffer_fill_buffer_validation(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* validation_state,
    iree_hal_buffer_ref_t target_ref, const void* pattern,
    iree_host_size_t pattern_length, const iree_hal_fill_region_t* region,
    iree_hal_fill_flags_t flags) {
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_categories(
      command_buffer, validation_state, IREE_HAL_COMMAND_CATEGORY_TRANSFER));
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_transfer_extent(
      region->row_length, region->row_count, region->slice_count, true));
  if (flags || !pattern ||
      (pattern_length != 1 && pattern_length != 2 && pattern_length != 4)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "fill requires a 1/2/4-byte pattern and no flags");
  }
  if (target_ref.offset % pattern_length ||
      (region->row_length != IREE_HAL_WHOLE_BUFFER &&
       region->row_length % pattern_length) ||
      (region->row_count > 1 &&
       region->target_strides.row_stride % pattern_length) ||
      (region->slice_count > 1 &&
       region->target_strides.slice_stride % pattern_length)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "fill origin, row length, and used strides must align to the pattern");
  }
  const iree_hal_buffer_binding_requirements_t target_reqs = {
      .usage = IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET,
      .access = IREE_HAL_MEMORY_ACCESS_WRITE,
      .type = IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
      .min_byte_alignment = pattern_length,
      .min_byte_length_alignment =
          region->row_length == IREE_HAL_WHOLE_BUFFER ? pattern_length : 0,
  };
  return iree_hal_command_buffer_validate_transfer_buffer(
      command_buffer, validation_state, target_ref, region->row_length,
      region->row_count, region->slice_count, &region->target_strides,
      target_reqs);
}

iree_status_t iree_hal_command_buffer_update_buffer_validation(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* validation_state,
    const void* source_buffer, iree_host_size_t source_offset,
    iree_hal_buffer_ref_t target_ref, const iree_hal_transfer_region_t* region,
    iree_hal_update_flags_t flags) {
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_categories(
      command_buffer, validation_state, IREE_HAL_COMMAND_CATEGORY_TRANSFER));
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_transfer_extent(
      region->row_length, region->row_count, region->slice_count, false));
  if (flags || !source_buffer) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "update requires a source and no flags");
  }
  if (iree_hal_transfer_region_length(region) >
          IREE_HAL_COMMAND_BUFFER_MAX_UPDATE_SIZE ||
      !iree_hal_transfer_range_fits(
          source_offset, region->row_length, region->row_count,
          region->slice_count, &region->source_strides, IREE_HOST_SIZE_MAX)) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "recorded update exceeds the capture or host range limit");
  }
  const iree_hal_buffer_binding_requirements_t target_reqs = {
      .usage = IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET,
      .access = IREE_HAL_MEMORY_ACCESS_WRITE,
      .type = IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
  };
  return iree_hal_command_buffer_validate_transfer_buffer(
      command_buffer, validation_state, target_ref, region->row_length,
      region->row_count, region->slice_count, &region->target_strides,
      target_reqs);
}

iree_status_t iree_hal_command_buffer_copy_buffer_validation(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* validation_state,
    iree_hal_buffer_ref_t source_ref, iree_hal_buffer_ref_t target_ref,
    const iree_hal_transfer_region_t* region, iree_hal_copy_flags_t flags) {
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_categories(
      command_buffer, validation_state, IREE_HAL_COMMAND_CATEGORY_TRANSFER));
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_transfer_extent(
      region->row_length, region->row_count, region->slice_count, true));
  if (flags || (region->row_length == IREE_HAL_WHOLE_BUFFER &&
                source_ref.length != target_ref.length)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "copy flags must be zero and WHOLE_BUFFER windows must match");
  }
  const iree_hal_buffer_binding_requirements_t source_reqs = {
      .usage = IREE_HAL_BUFFER_USAGE_TRANSFER_SOURCE,
      .access = IREE_HAL_MEMORY_ACCESS_READ,
      .type = IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
  };
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_transfer_buffer(
      command_buffer, validation_state, source_ref, region->row_length,
      region->row_count, region->slice_count, &region->source_strides,
      source_reqs));
  const iree_hal_buffer_binding_requirements_t target_reqs = {
      .usage = IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET,
      .access = IREE_HAL_MEMORY_ACCESS_WRITE,
      .type = IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
  };
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_transfer_buffer(
      command_buffer, validation_state, target_ref, region->row_length,
      region->row_count, region->slice_count, &region->target_strides,
      target_reqs));
  // A bounding-window overlap does not prove overlap between useful rows.
  // Keep the exact contiguous check; strided nonaliasing is caller-owned.
  if (source_ref.buffer && target_ref.buffer &&
      iree_hal_transfer_range_is_linear(region->row_length, region->row_count,
                                        region->slice_count,
                                        &region->source_strides) &&
      iree_hal_transfer_range_is_linear(region->row_length, region->row_count,
                                        region->slice_count,
                                        &region->target_strides) &&
      iree_hal_buffer_test_overlap(
          source_ref.buffer, source_ref.offset,
          (region->row_length == IREE_HAL_WHOLE_BUFFER
               ? source_ref.length
               : iree_hal_transfer_region_length(region)),
          target_ref.buffer, target_ref.offset,
          (region->row_length == IREE_HAL_WHOLE_BUFFER
               ? target_ref.length
               : iree_hal_transfer_region_length(region))) !=
          IREE_HAL_BUFFER_OVERLAP_DISJOINT) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "source and target ranges overlap within the same buffer");
  }
  return iree_ok_status();
}

iree_status_t iree_hal_command_buffer_dispatch_validation(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_command_buffer_validation_state_t* validation_state,
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    const iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
    iree_hal_buffer_ref_list_t bindings, iree_hal_dispatch_flags_t flags) {
  IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_categories(
      command_buffer, validation_state, IREE_HAL_COMMAND_CATEGORY_DISPATCH));

  // Validate workgroup count buffers for indirect parameters.
  if (iree_any_bit_set(flags, IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS)) {
    const iree_device_size_t required_byte_length =
        iree_hal_dispatch_indirect_parameters_required_byte_length(flags);
    const iree_device_size_t required_alignment =
        iree_hal_dispatch_indirect_parameters_required_alignment(flags);
    if ((config.workgroup_count_ref.offset % required_alignment) != 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "indirect parameter offset does not match the required alignment "
          "(offset=%" PRIdsz ", min_byte_alignment=%" PRIdsz ")",
          config.workgroup_count_ref.offset, required_alignment);
    } else if (config.workgroup_count_ref.length != IREE_HAL_WHOLE_BUFFER &&
               config.workgroup_count_ref.length < required_byte_length) {
      return iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "indirect parameter buffer does not have the required capacity "
          "(length=%" PRIdsz ", min_length=%" PRIdsz ")",
          config.workgroup_count_ref.length, required_byte_length);
    }
    iree_hal_buffer_ref_t workgroup_count_ref = config.workgroup_count_ref;
    workgroup_count_ref.length = required_byte_length;
    const iree_hal_buffer_binding_requirements_t workgroups_reqs = {
        .usage = IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS,
        .access = IREE_HAL_MEMORY_ACCESS_READ,
        .type = IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
        .min_byte_alignment = required_alignment,
    };
    IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_buffer_requirements(
        command_buffer, validation_state, workgroup_count_ref,
        workgroups_reqs));
  }

  // Validate indirect argument buffers.
  if (iree_hal_dispatch_uses_indirect_arguments(flags)) {
    // Expecting a single binding that can be read by the device.
    // If we find common traits of targets we want to verify here (alignment
    // being the most likely) we can try to check it here.
    if (IREE_UNLIKELY(bindings.count != 1)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "a single binding must be specified when using indirect arguments");
    }
    const iree_hal_buffer_binding_requirements_t arguments_reqs = {
        .usage = IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS,
        .access = IREE_HAL_MEMORY_ACCESS_READ,
        .type = IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
        .min_byte_alignment = sizeof(uint32_t),
    };
    IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_buffer_requirements(
        command_buffer, validation_state, bindings.values[0], arguments_reqs));
  } else {
    // The dispatch ABI does not carry per-binding access requirements. Usage
    // and range can be checked here; permissions remain the caller's contract
    // with the executable. Known accesses by other commands still contribute
    // to the combined binding requirements.
    iree_hal_buffer_binding_requirements_t binding_requirements = {
        .access = IREE_HAL_MEMORY_ACCESS_NONE,
        .requires_storage = true,
        .type = IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
    };
    for (iree_host_size_t i = 0; i < bindings.count; ++i) {
      IREE_RETURN_IF_ERROR(iree_hal_command_buffer_validate_buffer_requirements(
                               command_buffer, validation_state,
                               bindings.values[i], binding_requirements),
                           "binding[%" PRIhsz "]", i);
    }
  }

  return iree_ok_status();
}

iree_status_t iree_hal_command_buffer_submission_validation(
    iree_hal_command_buffer_t* command_buffer,
    const iree_hal_command_buffer_validation_state_t* validation_state) {
  if (!validation_state->has_began) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "command buffer has not been recorded");
  } else if (!validation_state->has_ended) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "command buffer recording has not been ended and "
                            "it is still in a recording state");
  }
  return iree_ok_status();
}

iree_status_t iree_hal_command_buffer_binding_table_validation(
    iree_hal_command_buffer_t* command_buffer,
    const iree_hal_command_buffer_validation_state_t* validation_state,
    iree_hal_buffer_binding_table_t binding_table) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, command_buffer->binding_count);

  // NOTE: we only validate from [0, binding_count) and don't care if there are
  // extra bindings present.
  for (uint32_t i = 0; i < command_buffer->binding_count; ++i) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0,
        iree_hal_command_buffer_validate_binding_requirements(
            command_buffer, validation_state, binding_table.bindings[i],
            validation_state->binding_requirements[i]),
        "binding table slot %u", i);
  }

  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}
