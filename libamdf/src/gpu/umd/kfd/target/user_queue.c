// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/kfd/target/user_queue.h"

#include "libamdf/src/gpu/umd/kfd/target/aql_queue.h"
#include "libamdf/src/gpu/umd/kfd/target/pm4_queue.h"
#include "libamdf/src/gpu/umd/kfd/target/sdma_queue.h"

_Static_assert(AMDF_GPU_QUEUE_FAMILY_CAPACITY >= 3,
               "target queue plan capacity must fit AQL, PM4, and SDMA");

void amdf_gpu_kfd_target_user_queue_plans_initialize(
    const amdf_gpu_kfd_topology_t* topology, size_t page_size,
    uint32_t cache_line_size, amdf_gpu_kfd_user_queue_plans_t* out_plans) {
  amdf_gpu_kfd_user_queue_plans_t plans = {0};
  amdf_gpu_kfd_user_queue_plan_t plan = {0};
  // Each plan requires a qualified compute storage ABI. GFX9 uses AQL.
  // Preserve the PM4 ordinal before AQL when both can be constructed.
  if (amdf_gpu_kfd_pm4_queue_plan(topology, page_size, cache_line_size,
                                  &plan)) {
    plans.values[plans.count++] = plan;
  }
  if (amdf_gpu_kfd_aql_queue_plan(topology, page_size, cache_line_size,
                                  &plan)) {
    plans.values[plans.count++] = plan;
  }
  // SDMA is a separate engine: its ring ABI does not depend on compute IP or
  // the number of compute XCCs. Its plan owns exact engine/format selection.
  if (amdf_gpu_kfd_sdma_queue_plan(topology, page_size, cache_line_size,
                                   &plan)) {
    plans.values[plans.count++] = plan;
  }
  for (uint32_t i = 0; i < plans.count; ++i) {
    amdf_gpu_queue_family_properties_t* family = &plans.values[i].family;
    // Passive discovery reports potential support. Only an activated
    // device with an HDP mapping can place a ring in separate LOCAL storage.
    if (family->command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL &&
        !topology->integrated &&
        amdf_gpu_kfd_topology_supports_hdp_remap(topology, page_size) &&
        (amdf_gpu_kfd_topology_memory_features(topology, topology->integrated) &
         AMDF_GPU_DEVICE_FEATURE_HOST_VISIBLE_LOCAL_MEMORY) != 0) {
      family->user_queue_capabilities |=
          AMDF_USER_QUEUE_CAPABILITY_HOST_NON_TEMPORAL_PUBLICATION;
    }
    if (topology->properties.execution_resources.compute_units_per_resource !=
            0 &&
        (family->roles & AMDF_QUEUE_ROLE_COMPUTE) != 0) {
      family->user_queue_capabilities |=
          AMDF_USER_QUEUE_CAPABILITY_EXECUTION_RESOURCE_SELECTION;
    }
    // Cooperative support is qualified for modern CDNA and RDNA targets.
    // Older shader GWS protocols are not supported. KFD's GWS-named resource
    // still supplies native cooperative scheduling on these targets; its live
    // availability and exact GC identity qualify the queue writer independently
    // of the compiler ISA identity. Later MES writers are not qualified here.
    const amdf_gpu_endpoint_properties_t* properties = &topology->properties;
    const bool cooperative_target =
        (properties->gfx_ip.major == 9 &&
         ((properties->gfx_ip.minor == 4 && properties->gfx_ip.stepping == 2) ||
          (properties->gfx_ip.minor == 5 &&
           properties->gfx_ip.stepping == 0))) ||
        properties->gfx_ip.major == 11;
    if (topology->global_wave_sync_count != 0 && topology->gc_ip.exact &&
        topology->gc_ip.major >= 9 && topology->gc_ip.major <= 11 &&
        cooperative_target && (family->roles & AMDF_QUEUE_ROLE_COMPUTE) != 0) {
      family->user_queue_capabilities |=
          AMDF_USER_QUEUE_CAPABILITY_COOPERATIVE_DISPATCH;
    }
    plans.values[i].ring.placement = AMDF_QUEUE_PLACEMENT_HOST_LOCAL;
  }
  *out_plans = plans;
}
