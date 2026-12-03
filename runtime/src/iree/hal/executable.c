// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/executable.h"

#include <inttypes.h>
#include <string.h>

#include "iree/hal/detail.h"
#include "iree/hal/device.h"
#include "iree/hal/resource.h"

#define _VTABLE_DISPATCH(executable, method_name) \
  IREE_HAL_VTABLE_DISPATCH(executable, iree_hal_executable, method_name)

IREE_HAL_API_RETAIN_RELEASE(executable);

IREE_API_EXPORT const iree_hal_queue_family_t* iree_hal_executable_queue_family(
    const iree_hal_executable_t* executable) {
  IREE_ASSERT_ARGUMENT(executable);
  return executable->queue_family;
}

IREE_API_EXPORT void iree_hal_executable_initialize(
    const iree_hal_queue_family_t* queue_family,
    const iree_hal_executable_vtable_t* vtable,
    iree_hal_executable_t* out_executable) {
  IREE_ASSERT_ARGUMENT(queue_family);
  IREE_ASSERT_ARGUMENT(vtable);
  IREE_ASSERT_ARGUMENT(out_executable);
  iree_hal_resource_initialize(vtable, &out_executable->resource);
  out_executable->queue_family = queue_family;
}

IREE_API_EXPORT void iree_hal_executable_load_params_initialize(
    iree_hal_executable_load_params_t* out_params) {
  IREE_ASSERT_ARGUMENT(out_params);
  memset(out_params, 0, sizeof(*out_params));
  out_params->flags = IREE_HAL_EXECUTABLE_LOAD_FLAG_ALLOW_OPTIMIZATION;
}

IREE_API_EXPORT iree_status_t
iree_hal_executable_load(const iree_hal_queue_family_t* queue_family,
                         const iree_hal_executable_target_t* target,
                         const iree_hal_executable_load_params_t* params,
                         iree_hal_executable_t** out_executable) {
  IREE_ASSERT_ARGUMENT(queue_family);
  IREE_ASSERT_ARGUMENT(target);
  IREE_ASSERT_ARGUMENT(params);
  IREE_ASSERT_ARGUMENT(out_executable);
  const iree_hal_queue_family_ordinal_t queue_family_ordinal =
      iree_hal_queue_family_ordinal(queue_family);
  iree_hal_device_t* device = iree_hal_queue_family_device(queue_family);
  const iree_hal_queue_family_spec_t* queue_family_spec =
      iree_hal_queue_family_spec(queue_family);
  if (IREE_UNLIKELY(
          !iree_any_bit_set(queue_family_spec->role_flags,
                            IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "queue family %u cannot load dispatch executables",
                            queue_family_ordinal);
  }
  if (IREE_UNLIKELY(iree_hal_device_spec_executable_target_ordinal(
                        iree_hal_device_spec(device), target) ==
                    IREE_HOST_SIZE_MAX)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "executable target must be borrowed from the device spec");
  }
  if (IREE_UNLIKELY(
          !iree_all_bits_set(target->physical_device_affinity,
                             queue_family_spec->physical_device_affinity))) {
    return iree_make_status(
        IREE_STATUS_INCOMPATIBLE,
        "executable target `%.*s:%.*s` physical-device affinity 0x%016" PRIx64
        " does not cover queue family %u affinity 0x%016" PRIx64,
        (int)target->family.size, target->family.data,
        (int)target->target_key.size, target->target_key.data,
        target->physical_device_affinity, queue_family_ordinal,
        queue_family_spec->physical_device_affinity);
  }
  if (IREE_UNLIKELY(iree_const_byte_span_is_empty(params->executable_data))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "executable data must not be empty");
  }
  if (IREE_UNLIKELY(!params->executable_data.data)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "executable data pointer must not be NULL");
  }
  if (IREE_UNLIKELY(params->constant_count != 0 && !params->constants)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "executable constants are required when constant count is nonzero");
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_executable_t* executable = NULL;
  iree_status_t status =
      IREE_HAL_VTABLE_DISPATCH(device, iree_hal_device, load_executable)(
          device, queue_family, target, params, &executable);
  if (iree_status_is_ok(status) &&
      IREE_UNLIKELY(!executable || iree_hal_executable_queue_family(
                                       executable) != queue_family)) {
    status = iree_make_status(
        IREE_STATUS_INTERNAL,
        "device executable loader did not return an executable for queue "
        "family %u",
        queue_family_ordinal);
  }
  if (iree_status_is_ok(status)) {
    *out_executable = executable;
  } else {
    iree_hal_executable_release(executable);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_host_size_t
iree_hal_executable_function_count(iree_hal_executable_t* executable) {
  IREE_ASSERT_ARGUMENT(executable);
  return _VTABLE_DISPATCH(executable, function_count)(executable);
}

IREE_API_EXPORT iree_status_t iree_hal_executable_function_info(
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    iree_hal_executable_function_info_t* out_info) {
  IREE_ASSERT_ARGUMENT(executable);
  IREE_ASSERT_ARGUMENT(out_info);
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_executable_function_info_t info = {0};
  iree_status_t status =
      _VTABLE_DISPATCH(executable, function_info)(executable, function, &info);
  if (iree_status_is_ok(status)) {
    *out_info = info;
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_executable_function_parameters(
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    iree_host_size_t capacity,
    iree_hal_executable_function_parameter_t* out_parameters) {
  IREE_ASSERT_ARGUMENT(executable);
  IREE_ASSERT_ARGUMENT(out_parameters);
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_status_t status = _VTABLE_DISPATCH(executable, function_parameters)(
      executable, function, capacity, out_parameters);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_executable_lookup_function_by_name(
    iree_hal_executable_t* executable, iree_string_view_t name,
    iree_hal_executable_function_t* out_function) {
  IREE_ASSERT_ARGUMENT(executable);
  IREE_ASSERT_ARGUMENT(out_function);
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_status_t status = _VTABLE_DISPATCH(executable, lookup_function_by_name)(
      executable, name, out_function);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_executable_try_lookup_global_by_name(
    iree_hal_executable_t* executable, iree_string_view_t name, bool* out_found,
    iree_hal_executable_global_t* out_global) {
  IREE_ASSERT_ARGUMENT(executable);
  IREE_ASSERT_ARGUMENT(out_found);
  IREE_ASSERT_ARGUMENT(out_global);
  *out_found = false;
  *out_global = iree_hal_executable_global_invalid();
  return _VTABLE_DISPATCH(executable, try_lookup_global_by_name)(
      executable, name, out_found, out_global);
}

IREE_API_EXPORT iree_status_t iree_hal_executable_lookup_global_by_name(
    iree_hal_executable_t* executable, iree_string_view_t name,
    iree_hal_executable_global_t* out_global) {
  IREE_ASSERT_ARGUMENT(executable);
  IREE_ASSERT_ARGUMENT(out_global);
  bool found = false;
  IREE_RETURN_IF_ERROR(iree_hal_executable_try_lookup_global_by_name(
      executable, name, &found, out_global));
  if (!found) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "executable global `%.*s` not found",
                            (int)name.size, name.data);
  }
  return iree_ok_status();
}

IREE_API_EXPORT iree_status_t iree_hal_executable_global_info(
    iree_hal_executable_t* executable, iree_hal_executable_global_t global,
    iree_hal_executable_global_info_t* out_info) {
  IREE_ASSERT_ARGUMENT(executable);
  IREE_ASSERT_ARGUMENT(out_info);
  memset(out_info, 0, sizeof(*out_info));
  iree_status_t status =
      _VTABLE_DISPATCH(executable, global_info)(executable, global, out_info);
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_executable_global_buffer(
    iree_hal_executable_t* executable, iree_hal_executable_global_t global,
    iree_hal_buffer_t** out_buffer) {
  IREE_ASSERT_ARGUMENT(executable);
  IREE_ASSERT_ARGUMENT(out_buffer);
  iree_hal_buffer_t* buffer = NULL;
  iree_status_t status =
      _VTABLE_DISPATCH(executable, global_buffer)(executable, global, &buffer);
  if (iree_status_is_ok(status)) {
    *out_buffer = buffer;
  }
  return status;
}

IREE_API_EXPORT iree_status_t
iree_hal_executable_query_indirect_arguments_layout(
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    iree_hal_executable_indirect_arguments_layout_t* out_layout) {
  IREE_ASSERT_ARGUMENT(executable);
  IREE_ASSERT_ARGUMENT(out_layout);
  if (!_VTABLE_DISPATCH(executable, query_indirect_arguments_layout)) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "executable does not support indirect argument layout queries");
  }
  iree_hal_executable_indirect_arguments_layout_t layout = {0};
  iree_status_t status =
      _VTABLE_DISPATCH(executable, query_indirect_arguments_layout)(
          executable, function, &layout);
  if (iree_status_is_ok(status)) {
    *out_layout = layout;
  }
  return status;
}

IREE_API_EXPORT iree_status_t iree_hal_executable_pack_indirect_arguments(
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
    iree_hal_dispatch_flags_t flags, iree_byte_span_t out_buffer) {
  IREE_ASSERT_ARGUMENT(executable);
  if (!_VTABLE_DISPATCH(executable, pack_indirect_arguments)) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "executable does not support indirect argument packing");
  }
  return _VTABLE_DISPATCH(executable, pack_indirect_arguments)(
      executable, function, config, constants, flags, out_buffer);
}
