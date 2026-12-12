// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include "dispatch.h"

#include "buffer.h"
#include "device.h"
#include "executable.h"
#include "queue.h"

void hrx_dispatch_storage_deinitialize(hrx_dispatch_storage_t* storage) {
  iree_allocator_free(iree_allocator_system(), storage->heap_bindings);
  storage->heap_bindings = NULL;
}

iree_status_t hrx_dispatch_storage_initialize(
    hrx_queue_t queue, hrx_executable_t executable, uint32_t export_ordinal,
    const hrx_dispatch_config_t* config, const void* constants,
    size_t constants_size, const hrx_buffer_ref_t* bindings,
    size_t binding_count, uint32_t flags, hrx_dispatch_storage_t* out_storage) {
  out_storage->heap_bindings = NULL;
  if (executable->device != queue->device) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "executable was loaded by another device");
  }
  if (export_ordinal >= executable->export_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "executable export ordinal is out of range");
  }

  IREE_RETURN_IF_ERROR(hrx_command_dispatch_initialize(
      executable, export_ordinal, config, flags, &out_storage->command));
  if (iree_hal_queue_family(queue->hal_queue) !=
      iree_hal_executable_queue_family(executable->hal_executable)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "executable belongs to a different queue family");
  }
  IREE_RETURN_IF_ERROR(hrx_queue_validate_roles(
      queue, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH));
  IREE_RETURN_IF_ERROR(hrx_queue_validate_features(
      queue, hrx_command_dispatch_required_queue_features(
                 out_storage->command.dispatch.flags)));

  const hrx_executable_export_info_t* export_info =
      &executable->exports[export_ordinal];
  if (iree_any_bit_set(flags, HRX_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS)) {
    if (binding_count != 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "custom direct arguments do not accept buffer bindings");
    }
    if (iree_all_bits_set(
            export_info->parameter_layout_flags,
            HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE)) {
      size_t minimum_constants_size = 0;
      for (uint32_t i = 0; i < export_info->parameter_count; ++i) {
        const hrx_executable_parameter_t* parameter =
            &export_info->parameters[i];
        minimum_constants_size =
            iree_max(minimum_constants_size,
                     (size_t)parameter->native_offset + parameter->size);
      }
      if (constants_size < minimum_constants_size) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "custom direct argument storage is smaller than the explicit "
            "native layout");
      }
    }
  } else if (constants_size != export_info->constant_byte_length ||
             binding_count != export_info->binding_count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "dense dispatch arguments do not match executable reflection");
  }

  iree_hal_buffer_ref_t* hal_bindings = out_storage->inline_bindings;
  if (binding_count > IREE_ARRAYSIZE(out_storage->inline_bindings)) {
    iree_host_size_t storage_size = 0;
    if (!iree_host_size_checked_mul(binding_count, sizeof(*hal_bindings),
                                    &storage_size)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "dispatch binding storage overflows");
    }
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
        iree_allocator_system(), storage_size,
        (void**)&out_storage->heap_bindings));
    hal_bindings = out_storage->heap_bindings;
  }
  for (size_t i = 0; i < binding_count; ++i) {
    const hrx_buffer_t buffer = bindings[i].buffer;
    if (!buffer || !buffer->hal_buffer) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "binding requires a concrete native buffer");
    }
    if (buffer->group != queue->device->group) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "binding buffer belongs to another device group");
    }
    if (bindings[i].offset > buffer->size ||
        bindings[i].length > buffer->size - bindings[i].offset) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "dispatch binding is out of range");
    }
    hal_bindings[i] = iree_hal_make_buffer_ref(
        buffer->hal_buffer, (iree_device_size_t)bindings[i].offset,
        (iree_device_size_t)bindings[i].length);
  }

  out_storage->command.dispatch.constants =
      iree_make_const_byte_span((const uint8_t*)constants, constants_size);
  out_storage->command.dispatch.bindings = (iree_hal_buffer_ref_list_t){
      .count = (iree_host_size_t)binding_count,
      .values = hal_bindings,
  };
  return iree_ok_status();
}

iree_status_t hrx_dispatch_storage_record(
    iree_hal_command_buffer_t* command_buffer,
    const hrx_dispatch_storage_t* storage) {
  const hrx_command_dispatch_t* command = &storage->command.dispatch;
  return hrx_executable_command_buffer_dispatch(
      command_buffer, command->executable, command->export_ordinal,
      hrx_command_dispatch_config(command), command->constants,
      command->bindings, command->flags);
}

iree_status_t hrx_dispatch_storage_submit(
    iree_hal_queue_t* queue, iree_hal_semaphore_list_t wait_semaphores,
    iree_hal_semaphore_list_t signal_semaphores,
    const hrx_dispatch_storage_t* storage,
    const iree_hal_queue_barriers_t* barriers) {
  const hrx_command_dispatch_t* command = &storage->command.dispatch;
  return hrx_executable_queue_dispatch(
      queue, wait_semaphores, signal_semaphores, command->executable,
      command->export_ordinal, hrx_command_dispatch_config(command),
      command->constants, command->bindings, barriers, command->flags);
}
