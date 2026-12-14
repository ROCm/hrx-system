// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/host_pool.h"

iree_status_t loom_runtime_storage_create_host_pool(
    iree_hal_device_group_t* group, const iree_hal_queue_family_t* dispatch,
    const iree_hal_queue_family_t* transfer, iree_allocator_t host_allocator,
    iree_hal_pool_t** out_pool) {
  const iree_hal_pool_family_access_t families[] = {
      {.family = dispatch,
       .usage = IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_TRANSFER},
      {.family = transfer, .usage = IREE_HAL_BUFFER_USAGE_TRANSFER},
  };
  const iree_hal_pool_scope_t scope = {
      .family_count = dispatch == transfer ? 1 : 2,
      .families = families,
      .host = {.access =
                   IREE_HAL_MEMORY_ACCESS_READ | IREE_HAL_MEMORY_ACCESS_WRITE,
               .modes = IREE_HAL_MAPPING_MODE_SCOPED,
               .properties = IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED},
  };
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  options.trace_name = IREE_SV("source host storage");
  IREE_RETURN_IF_ERROR(iree_hal_slab_pool_create(group, scope, &options,
                                                 host_allocator, out_pool));
  iree_hal_pool_capabilities_t capabilities;
  iree_hal_pool_query_capabilities(*out_pool, &capabilities);
  if (!iree_all_bits_set(capabilities.memory_type,
                         IREE_HAL_MEMORY_TYPE_HOST_LOCAL)) {
    iree_hal_pool_release(*out_pool);
    *out_pool = NULL;
    return iree_make_status(
        IREE_STATUS_UNAVAILABLE,
        "source host storage requires cached host backing accessible by the "
        "execution device");
  }
  return iree_ok_status();
}
