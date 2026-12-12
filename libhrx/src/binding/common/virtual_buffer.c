// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/virtual_buffer.h"

#include "common/hrx_bridge.h"

// Construction and capability queries are cold paths. Submission consumes the
// resulting immutable scope tokens and native owners directly.
static hrx_buffer_usage_t iree_hal_streaming_virtual_buffer_family_usage(
    hrx_queue_role_flags_t roles) {
  hrx_buffer_usage_t usage = HRX_BUFFER_USAGE_NONE;
  if (roles & HRX_QUEUE_ROLE_TRANSFER) {
    usage |= HRX_BUFFER_USAGE_TRANSFER;
  }
  if (roles & HRX_QUEUE_ROLE_DISPATCH) {
    usage |= HRX_BUFFER_USAGE_DISPATCH;
  }
  return usage;
}

static iree_status_t iree_hal_streaming_virtual_buffer_prepare_scope(
    iree_hal_streaming_virtual_buffer_scope_t scope,
    hrx_device_group_t* out_group, hrx_pool_scope_t* out_scope) {
  *out_group = NULL;
  *out_scope = (hrx_pool_scope_t){0};
  if (!scope.device_count || !scope.devices || !scope.devices[0]) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "reservation scope requires at least one device");
  }
  hrx_device_group_t group = hrx_device_get_device_group(scope.devices[0]);
  size_t family_count = 0;
  for (size_t i = 0; i < scope.device_count; ++i) {
    hrx_device_t device = scope.devices[i];
    if (!device || hrx_device_get_device_group(device) != group) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "reservation devices must share one sealed group");
    }
    if (!iree_host_size_checked_add(family_count,
                                    hrx_device_queue_family_count(device),
                                    &family_count)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "reservation family count overflows");
    }
  }
  hrx_pool_family_access_t* families = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc_array(iree_allocator_system(), family_count,
                                  sizeof(*families), (void**)&families));
  iree_status_t status = iree_ok_status();
  size_t family_index = 0;
  for (size_t i = 0; i < scope.device_count && iree_status_is_ok(status); ++i) {
    hrx_device_t device = scope.devices[i];
    hrx_accelerator_type_t device_type = HRX_ACCELERATOR_GPU;
    status = HRX_CALL(hrx_device_get_type(device, &device_type));
    const size_t device_family_count = hrx_device_queue_family_count(device);
    if (iree_status_is_ok(status) && device_family_count > UINT32_MAX) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "device queue-family count exceeds HRX ABI");
    }
    for (size_t j = 0; j < device_family_count && iree_status_is_ok(status);
         ++j) {
      hrx_queue_family_info_t info;
      status =
          HRX_CALL(hrx_device_query_queue_family(device, (uint32_t)j, &info));
      if (iree_status_is_ok(status)) {
        families[family_index++] = (hrx_pool_family_access_t){
            .device = device,
            .family_ordinal = (uint32_t)j,
            .usage = iree_hal_streaming_virtual_buffer_family_usage(info.roles),
            .interfaces = HRX_BUFFER_INTERFACE_BIT(
                device_type == HRX_ACCELERATOR_CPU
                    ? HRX_BUFFER_INTERFACE_HOST
                    : HRX_BUFFER_INTERFACE_DEVICE_ADDRESS),
        };
      }
    }
  }
  if (iree_status_is_ok(status)) {
    *out_group = group;
    *out_scope = (hrx_pool_scope_t){
        .family_count = family_count,
        .families = families,
        .host =
            {
                .access = scope.host_access,
                .modes = scope.host_access ? HRX_MAPPING_MODE_SCOPED |
                                                 HRX_MAPPING_MODE_PERSISTENT
                                           : 0,
            },
    };
  } else {
    iree_allocator_free(iree_allocator_system(), families);
  }
  return status;
}

iree_status_t iree_hal_streaming_virtual_buffer_query_capabilities(
    iree_hal_streaming_virtual_buffer_scope_t scope,
    hrx_virtual_buffer_sources_t sources,
    hrx_virtual_buffer_capabilities_t* out_capabilities) {
  if (!out_capabilities) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "reservation capabilities output is NULL");
  }
  *out_capabilities = (hrx_virtual_buffer_capabilities_t){0};
  hrx_device_group_t group = NULL;
  hrx_pool_scope_t prepared_scope;
  iree_status_t status = iree_hal_streaming_virtual_buffer_prepare_scope(
      scope, &group, &prepared_scope);
  if (!iree_status_is_ok(status)) {
    return status;
  }
  status = HRX_CALL(hrx_virtual_buffer_query_capabilities(
      group, prepared_scope, sources, out_capabilities));
  iree_allocator_free(iree_allocator_system(), (void*)prepared_scope.families);
  return status;
}

iree_status_t iree_hal_streaming_virtual_buffer_create(
    iree_hal_streaming_virtual_buffer_scope_t scope,
    hrx_virtual_buffer_sources_t sources,
    const hrx_virtual_buffer_options_t* options, hrx_buffer_t* out_buffer) {
  if (!out_buffer) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "reservation output is NULL");
  }
  *out_buffer = NULL;
  if (!options) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "reservation options are NULL");
  }
  hrx_device_group_t group = NULL;
  hrx_pool_scope_t prepared_scope;
  iree_status_t status = iree_hal_streaming_virtual_buffer_prepare_scope(
      scope, &group, &prepared_scope);
  if (!iree_status_is_ok(status)) {
    return status;
  }
  status = HRX_CALL(hrx_virtual_buffer_create(group, prepared_scope, sources,
                                              options, out_buffer));
  iree_allocator_free(iree_allocator_system(), (void*)prepared_scope.families);
  return status;
}
