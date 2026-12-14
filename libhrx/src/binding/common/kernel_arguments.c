// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/kernel_arguments.h"

#include <inttypes.h>
#include <string.h>

#include "common/context.h"
#include "common/memory.h"

iree_status_t iree_hal_streaming_validate_prepacked_kernel_arguments(
    const iree_hal_streaming_symbol_t* symbol,
    const iree_hal_streaming_dispatch_params_t* params) {
  IREE_ASSERT_ARGUMENT(symbol);
  IREE_ASSERT_ARGUMENT(params);
  if (params->buffer_size > 0 && !params->buffer) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "pre-packed kernel arguments require storage when length is non-zero");
  }
  if (params->buffer_size > UINTPTR_MAX - (uintptr_t)params->buffer) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "pre-packed kernel argument address range wraps");
  }

  const hrx_executable_export_info_t* export_info = symbol->export_info;
  if (iree_all_bits_set(
          export_info->parameter_layout_flags,
          HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE) &&
      params->buffer_size < symbol->native_argument_byte_length) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "pre-packed kernel arguments are shorter than the reflected native "
        "argument extent (%" PRIhsz " < %" PRIu32 ")",
        params->buffer_size, symbol->native_argument_byte_length);
  }
  return iree_ok_status();
}

// Loads fixed-width device pointer bytes without imposing a host lvalue type or
// alignment requirement on caller-owned kernel argument storage.
static iree_hal_streaming_deviceptr_t
iree_hal_streaming_load_device_pointer_bytes(const void* source) {
  iree_hal_streaming_deviceptr_t value = 0;
  memcpy(&value, source, sizeof(value));
  return value;
}

static iree_status_t iree_hal_streaming_lookup_kernel_buffer_ref(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_deviceptr_t device_pointer, hrx_buffer_ref_t* out_ref) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(out_ref);
  *out_ref = (hrx_buffer_ref_t){0};

  // This resolves explicit pointer arguments described by kernel metadata into
  // HAL buffer bindings. It is not a lifetime analysis: HIP device pointers can
  // be hidden in opaque kernarg bytes or device memory, so free/unregister
  // paths must conservatively order destruction without relying on lookup
  // coverage.
  iree_hal_streaming_buffer_ref_t stream_ref;
  iree_hal_streaming_context_t* owner_context = NULL;
  iree_status_t status =
      iree_hal_streaming_memory_lookup(context, device_pointer, &stream_ref);
  if (iree_status_is_ok(status) ||
      iree_status_code(status) != IREE_STATUS_NOT_FOUND) {
    if (!iree_status_is_ok(status)) {
      return status;
    }
  } else {
    iree_status_ignore(status);
    if (!iree_hal_streaming_context_has_peer_contexts(context)) {
      return iree_status_from_code(IREE_STATUS_NOT_FOUND);
    }
    status = iree_hal_streaming_memory_lookup_range_across_contexts(
        device_pointer, 1, &owner_context, &stream_ref);
    if (!iree_status_is_ok(status)) {
      return status;
    }
  }

  hrx_buffer_t device_buffer = NULL;
  status = iree_hal_streaming_memory_buffer_for_context(
      context, stream_ref.buffer,
      /*allow_peer_device_allocation=*/false, &device_buffer);
  if (!iree_status_is_ok(status)) {
    iree_hal_streaming_context_release(owner_context);
    return status;
  }
  const size_t length = stream_ref.offset < stream_ref.buffer->size
                            ? stream_ref.buffer->size - stream_ref.offset
                            : 0;
  *out_ref = (hrx_buffer_ref_t){
      .buffer = device_buffer,
      .offset = stream_ref.offset,
      .length = length,
  };
  iree_hal_streaming_context_release(owner_context);
  return iree_ok_status();
}

iree_status_t iree_hal_streaming_unpack_parameters(
    iree_hal_streaming_context_t* context,
    const iree_hal_streaming_symbol_t* symbol, const void* parameter_buffer_ptr,
    iree_host_size_t binding_count, void* out_constants,
    hrx_buffer_ref_t* out_bindings) {
  IREE_ASSERT_ARGUMENT(context);
  IREE_ASSERT_ARGUMENT(symbol);
  const hrx_executable_export_info_t* export_info = symbol->export_info;
  if (export_info->parameter_count == 0) {
    return iree_ok_status();
  }
  if (!export_info->parameters) {
    return iree_make_status(
        IREE_STATUS_UNAVAILABLE,
        "kernel parameter layout is unavailable for dense argument unpacking");
  }
  if (!parameter_buffer_ptr) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "kernel parameter buffer is required");
  }
  if (export_info->constant_byte_length > 0 && !out_constants) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "kernel constant storage is required");
  }
  if (export_info->binding_count > binding_count ||
      (export_info->binding_count > 0 && !out_bindings)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "kernel binding storage is required");
  }

  const uint8_t* parameter_buffer = (const uint8_t*)parameter_buffer_ptr;
  uint8_t* constants = (uint8_t*)out_constants;
  iree_host_size_t source_offset = 0;
  for (uint32_t i = 0; i < export_info->parameter_count; ++i) {
    const hrx_executable_parameter_t* parameter = &export_info->parameters[i];
    if (parameter->type != HRX_EXECUTABLE_PARAMETER_TYPE_BINDING) {
      if (parameter->size > 0) {
        memcpy(constants + parameter->dense_offset,
               parameter_buffer + source_offset, parameter->size);
      }
      source_offset += parameter->size;
      continue;
    }

    // A NULL HIP kernel pointer is a valid literal kernarg for optional
    // buffers. The AMDGPU direct queue path materializes a zeroed binding as a
    // zero pointer in the final kernarg block.
    const iree_hal_streaming_deviceptr_t device_pointer =
        iree_hal_streaming_load_device_pointer_bytes(parameter_buffer +
                                                     source_offset);
    source_offset += parameter->size;
    if (!device_pointer) {
      out_bindings[parameter->dense_offset] = (hrx_buffer_ref_t){0};
      continue;
    }
    IREE_RETURN_IF_ERROR(iree_hal_streaming_lookup_kernel_buffer_ref(
        context, device_pointer, &out_bindings[parameter->dense_offset]));
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_streaming_process_raw_argument_list(
    const iree_hal_streaming_symbol_t* symbol, void** parameter_list,
    void* out_constants, iree_host_size_t* out_constants_size) {
  IREE_ASSERT_ARGUMENT(symbol);
  IREE_ASSERT_ARGUMENT(out_constants_size);
  const hrx_executable_export_info_t* export_info = symbol->export_info;
  if (export_info->parameter_count == 0) {
    *out_constants_size = 0;
    return iree_ok_status();
  }

  if (!export_info->parameters ||
      !(export_info->parameter_layout_flags &
        HRX_EXECUTABLE_PARAMETER_LAYOUT_FLAG_NATIVE_OFFSETS_COMPLETE)) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "kernel native parameter offsets are unavailable");
  }
  if (!parameter_list) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "raw kernel arguments require parameter storage");
  }

  *out_constants_size = symbol->native_argument_byte_length;
  uint8_t* constants = (uint8_t*)out_constants;
  if (constants) {
    memset(constants, 0, *out_constants_size);
  }
  for (uint32_t i = 0; i < export_info->parameter_count; ++i) {
    const void* argument = parameter_list[i];
    if (!argument) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "kernel argument %" PRIu32 " is NULL", i);
    }
    if (constants) {
      const hrx_executable_parameter_t* parameter = &export_info->parameters[i];
      memcpy(constants + parameter->native_offset, argument, parameter->size);
    }
  }
  return iree_ok_status();
}

iree_status_t iree_hal_streaming_validate_raw_argument_list(
    const iree_hal_streaming_symbol_t* symbol, void** parameter_list) {
  IREE_ASSERT_ARGUMENT(symbol);
  iree_host_size_t argument_size = 0;
  return iree_hal_streaming_process_raw_argument_list(symbol, parameter_list,
                                                      NULL, &argument_size);
}

iree_status_t iree_hal_streaming_pack_raw_argument_list(
    const iree_hal_streaming_symbol_t* symbol, void** parameter_list,
    void* out_constants, iree_host_size_t* out_constants_size) {
  IREE_ASSERT_ARGUMENT(symbol);
  IREE_ASSERT_ARGUMENT(out_constants_size);
  if (symbol->export_info->parameter_count != 0 && !out_constants) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "raw kernel argument output storage is required");
  }
  return iree_hal_streaming_process_raw_argument_list(
      symbol, parameter_list, out_constants, out_constants_size);
}
