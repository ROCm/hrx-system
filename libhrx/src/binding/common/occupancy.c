// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/occupancy.h"

#include <string.h>

#include "common/hrx_bridge.h"

// A scalar HIP query has no axes. A fixed-size AMD GPU export supplies a
// verified shape whose product fits the function limit. Dynamic exports
// accept a one-dimensional block. Return the required thread count, or zero
// when the caller selects the size.
static uint32_t iree_hal_streaming_prepare_occupancy_query(
    const hrx_executable_export_info_t* export_info, uint32_t block_size,
    uint32_t dynamic_workgroup_local_memory,
    hrx_dispatch_concurrency_params_t* out_params) {
  out_params->dynamic_workgroup_local_memory_bytes =
      dynamic_workgroup_local_memory;
  if (iree_any_bit_set(export_info->flags,
                       HRX_EXECUTABLE_EXPORT_FLAG_WORKGROUP_SIZE_DYNAMIC)) {
    out_params->workgroup_size[0] = block_size;
    out_params->workgroup_size[1] = 1;
    out_params->workgroup_size[2] = 1;
    return 0;
  }
  const uint32_t* size = export_info->workgroup_size;
  memcpy(out_params->workgroup_size, size, sizeof(out_params->workgroup_size));
  return size[0] * size[1] * size[2];
}

iree_status_t iree_hal_streaming_query_dispatch_occupancy(
    hrx_queue_t queue, hrx_executable_t executable, uint32_t export_ordinal,
    const hrx_executable_export_info_t* export_info, uint32_t block_size,
    uint32_t dynamic_workgroup_local_memory, uint32_t* out_blocks_per_domain) {
  hrx_dispatch_concurrency_params_t params;
  const uint32_t required_size = iree_hal_streaming_prepare_occupancy_query(
      export_info, block_size, dynamic_workgroup_local_memory, &params);
  if (required_size && block_size != required_size) {
    *out_blocks_per_domain = 0;
    return iree_ok_status();
  }
  hrx_dispatch_concurrency_t concurrency;
  IREE_RETURN_IF_ERROR(HRX_CALL(hrx_queue_query_dispatch_concurrency(
      queue, executable, export_ordinal, &params, &concurrency)));
  *out_blocks_per_domain =
      concurrency.maximum_concurrent_workgroup_count_per_domain;
  return iree_ok_status();
}

iree_status_t iree_hal_streaming_check_cooperative_dispatch_residency(
    hrx_queue_t queue, hrx_executable_t executable, uint32_t export_ordinal,
    const uint32_t workgroup_count[3], const uint32_t workgroup_size[3],
    uint32_t dynamic_workgroup_local_memory, bool* out_exceeds_residency) {
  const hrx_dispatch_concurrency_params_t params = {
      .workgroup_size = {workgroup_size[0], workgroup_size[1],
                         workgroup_size[2]},
      .dynamic_workgroup_local_memory_bytes = dynamic_workgroup_local_memory,
  };
  hrx_dispatch_concurrency_t concurrency;
  IREE_RETURN_IF_ERROR(HRX_CALL(hrx_queue_query_dispatch_concurrency(
      queue, executable, export_ordinal, &params, &concurrency)));
  const uint64_t maximum_workgroup_count =
      (uint64_t)concurrency.scheduling_domain_count *
      concurrency.maximum_concurrent_workgroup_count_per_domain;

  const uint64_t grid_size_xy =
      (uint64_t)workgroup_count[0] * workgroup_count[1];
  uint64_t grid_size = 0;
  *out_exceeds_residency =
      !iree_checked_mul_u64(grid_size_xy, workgroup_count[2], &grid_size) ||
      grid_size > maximum_workgroup_count;
  return iree_ok_status();
}

iree_status_t iree_hal_streaming_select_optimal_dispatch_occupancy(
    hrx_queue_t queue, hrx_executable_t executable, uint32_t export_ordinal,
    const hrx_executable_export_info_t* export_info,
    uint32_t maximum_block_size, uint32_t dynamic_workgroup_local_memory,
    uint32_t* out_block_size, uint64_t* out_minimum_grid_size) {
  hrx_dispatch_concurrency_params_t params;
  const uint32_t required_size = iree_hal_streaming_prepare_occupancy_query(
      export_info, maximum_block_size, dynamic_workgroup_local_memory, &params);
  uint32_t best_block_size = 0;
  uint64_t best_grid_size = 0;
  uint64_t best_resident_invocation_count = 0;

  // A fixed shape contributes at most one candidate. For dynamic shapes,
  // descend so that equal scores favor the larger block.
  uint32_t candidate = required_size ? required_size : maximum_block_size;
  iree_status_t status = iree_ok_status();
  while (candidate && candidate <= maximum_block_size) {
    hrx_dispatch_concurrency_t concurrency;
    status = HRX_CALL(hrx_queue_query_dispatch_concurrency(
        queue, executable, export_ordinal, &params, &concurrency));
    if (!iree_status_is_ok(status)) {
      break;
    }
    const uint32_t blocks_per_domain =
        concurrency.maximum_concurrent_workgroup_count_per_domain;
    const uint64_t resident_invocation_count =
        (uint64_t)candidate * blocks_per_domain;
    if (resident_invocation_count > best_resident_invocation_count) {
      best_block_size = candidate;
      best_grid_size =
          (uint64_t)concurrency.scheduling_domain_count * blocks_per_domain;
      best_resident_invocation_count = resident_invocation_count;
    }
    if (required_size) {
      break;
    }
    params.workgroup_size[0] = --candidate;
  }
  if (iree_status_is_ok(status)) {
    *out_block_size = best_block_size;
    *out_minimum_grid_size = best_grid_size;
  }
  return status;
}

iree_status_t iree_hal_streaming_query_available_dynamic_workgroup_local_memory(
    hrx_queue_t queue, hrx_executable_t executable, uint32_t export_ordinal,
    const hrx_executable_export_info_t* export_info, uint32_t block_size,
    uint32_t required_workgroup_count_per_domain,
    uint32_t maximum_dynamic_workgroup_local_memory,
    uint32_t* out_dynamic_workgroup_local_memory) {
  hrx_dispatch_concurrency_params_t params;
  const uint32_t required_size = iree_hal_streaming_prepare_occupancy_query(
      export_info, block_size, /*dynamic_workgroup_local_memory=*/0, &params);
  if (required_size && block_size != required_size) {
    *out_dynamic_workgroup_local_memory = 0;
    return iree_ok_status();
  }

  hrx_dispatch_concurrency_t concurrency;
  IREE_RETURN_IF_ERROR(HRX_CALL(hrx_queue_query_dispatch_concurrency(
      queue, executable, export_ordinal, &params, &concurrency)));
  if (concurrency.maximum_concurrent_workgroup_count_per_domain <
      required_workgroup_count_per_domain) {
    *out_dynamic_workgroup_local_memory = 0;
    return iree_ok_status();
  }

  uint32_t lower_bound = 0;
  uint32_t upper_bound = maximum_dynamic_workgroup_local_memory;
  // Increasing per-workgroup local memory cannot increase residency, so the
  // exact query provides a monotonic predicate over the byte range.
  iree_status_t status = iree_ok_status();
  while (lower_bound < upper_bound) {
    const uint32_t candidate =
        lower_bound + (uint32_t)(((uint64_t)upper_bound - lower_bound + 1) / 2);
    params.dynamic_workgroup_local_memory_bytes = candidate;
    status = HRX_CALL(hrx_queue_query_dispatch_concurrency(
        queue, executable, export_ordinal, &params, &concurrency));
    if (!iree_status_is_ok(status)) {
      break;
    }
    if (concurrency.maximum_concurrent_workgroup_count_per_domain >=
        required_workgroup_count_per_domain) {
      lower_bound = candidate;
    } else {
      upper_bound = candidate - 1;
    }
  }

  if (iree_status_is_ok(status)) {
    *out_dynamic_workgroup_local_memory = lower_bound;
  }
  return status;
}
