// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/pm4/dispatch.h"

#include "iree/hal/driver/amd/gpu/queue/pm4/commands.h"

iree_hal_amd_gpu_pm4_dispatch_storage_t iree_hal_amd_gpu_pm4_dispatch_storage(
    const iree_hal_amd_gpu_pm4_function_t* function,
    iree_hal_dispatch_flags_t flags) {
  const iree_hal_amd_gpu_kernarg_layout_t* layout = function->base.kernarg;
  iree_hal_amd_gpu_pm4_dispatch_storage_t storage = {
      .length =
          iree_hal_amd_gpu_dispatch_private_argument_length(layout, flags),
      .alignment = iree_hal_dispatch_uses_indirect_arguments(flags)
                       ? 1
                       : layout->alignment,
      .prepare_offset = UINT32_MAX,
  };
  if (iree_hal_amd_gpu_pm4_dispatch_needs_grid(function, flags)) {
    storage.alignment = iree_max(storage.alignment, 8u);
    storage.prepare_offset = (storage.length + 7u) & ~7u;
    storage.length = storage.prepare_offset +
                     sizeof(iree_hal_amd_gpu_pm4_grid_arguments_t) +
                     sizeof(iree_hal_amd_gpu_pm4_grid_row_t);
  }
  return storage;
}

iree_status_t iree_hal_amd_gpu_pm4_dispatch_prepare(
    const iree_hal_amd_gpu_pm4_function_t* function,
    uint32_t maximum_group_segment_byte_length,
    uint32_t maximum_scratch_wave_byte_length,
    iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
    iree_host_size_t binding_count, iree_hal_dispatch_flags_t flags,
    iree_hal_amd_gpu_pm4_dispatch_t* out_dispatch) {
  const iree_hal_amd_gpu_metadata_kernel_t* metadata = function->base.metadata;
  uint16_t launch_requirements =
      function->launch.requirements &
      ~(IREE_HAL_AMD_GPU_PM4_LAUNCH_REQUIREMENT_DISPATCH_POINTER |
        IREE_HAL_AMD_GPU_PM4_LAUNCH_REQUIREMENT_TSAN);
  uint32_t scratch_wave_byte_length = 0;
  if (maximum_scratch_wave_byte_length &&
      (launch_requirements & IREE_HAL_AMD_GPU_PM4_LAUNCH_REQUIREMENT_SCRATCH)) {
    const uint64_t required =
        iree_align_uint64((uint64_t)metadata->private_segment_fixed_size
                              << function->launch.wavefront_size_log2,
                          256);
    if (!required || required > maximum_scratch_wave_byte_length) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "kernel private storage requires %" PRIu64
                              " bytes per wave; native capacity is %u",
                              required, maximum_scratch_wave_byte_length);
    }
    scratch_wave_byte_length = (uint32_t)required;
    launch_requirements &= ~IREE_HAL_AMD_GPU_PM4_LAUNCH_REQUIREMENT_SCRATCH;
  }
  const uint32_t argument_requirements =
      function->base.kernarg->requirements &
      ~((flags & IREE_HAL_DISPATCH_FLAG_COOPERATIVE) &&
                !iree_hal_dispatch_uses_indirect_arguments(flags)
            ? IREE_HAL_AMD_GPU_KERNARG_REQUIREMENT_GRID_SYNC
            : 0u);
  if (launch_requirements || argument_requirements) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "kernel '%.*s' requires native launch services 0x%x and argument "
        "services 0x%x that this queue has not provisioned "
        "(fixed private segment: %u bytes per workitem)",
        (int)metadata->reflection_name.size, metadata->reflection_name.data,
        launch_requirements, argument_requirements,
        metadata->private_segment_fixed_size);
  }
  if (metadata->has_workgroup_cluster_size) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "PM4 workgroup clusters require native queue "
                            "admission and cluster launch state");
  }
  iree_hal_amd_gpu_pm4_dispatch_t dispatch = {.scratch_wave_byte_length =
                                                  scratch_wave_byte_length};
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_dispatch_prepare(
      &function->base, maximum_group_segment_byte_length,
      function->packet_kernel_object != 0, config, constants, binding_count,
      flags, &dispatch.geometry));
  *out_dispatch = dispatch;
  return iree_ok_status();
}

void iree_hal_amd_gpu_pm4_grid_emplace(uint64_t address, uint64_t counts,
                                       uint64_t arguments, uint64_t packet,
                                       iree_hal_amd_gpu_kernarg_grid_t grid,
                                       void* target) {
  iree_hal_amd_gpu_pm4_grid_arguments_t* batch = target;
  *batch = (iree_hal_amd_gpu_pm4_grid_arguments_t){
      .rows = address + sizeof(*batch),
      .arguments = arguments,
      .packets = packet,
  };
  iree_hal_amd_gpu_pm4_grid_row_t* row = (void*)(batch + 1);
  *row = (iree_hal_amd_gpu_pm4_grid_row_t){
      .counts = counts,
      .packet_offset = packet ? 0 : UINT32_MAX,
      .grid = grid,
  };
}

void iree_hal_amd_gpu_pm4_dispatch_emplace_packet(
    const iree_hal_amd_gpu_pm4_function_t* function,
    const iree_hal_amd_gpu_pm4_dispatch_t* dispatch,
    iree_hal_dispatch_flags_t flags,
    iree_hal_amd_gpu_pm4_dispatch_packet_t* target) {
  *target = (iree_hal_amd_gpu_pm4_dispatch_packet_t){
      .header = 2,
      .setup = 1,
      .private_segment_size =
          function->base.metadata->private_segment_fixed_size,
      .group_segment_size = dispatch->geometry.group_segment_byte_length,
      .kernel_object = function->packet_kernel_object,
  };
  for (int i = 0; i < 3; ++i) {
    const uint32_t size = dispatch->geometry.workgroup_size[i];
    const uint32_t partial = dispatch->geometry.partial_size[i];
    target->workgroup_size[i] = (uint16_t)size;
    target->grid_size[i] = dispatch->geometry.workgroup_count[i] * size -
                           (partial ? size - partial : 0);
    if (size != 1 || dispatch->geometry.workgroup_count[i] != 1) {
      target->setup = (uint16_t)(i + 1);
    }
  }
  if (iree_any_bit_set(flags, IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS)) {
    target->setup = 3;
  }
}

uint32_t* iree_hal_amd_gpu_pm4_dispatch_emit_prepare(
    uint32_t* words, const iree_hal_amd_gpu_pm4_launch_t* program,
    uint64_t arguments, uint32_t cache_control) {
  const uint32_t sizes[3] = {3, 1, 1};
  const uint32_t one[3] = {1, 1, 1};
  const uint32_t zero[3] = {0};
  const iree_hal_amd_gpu_pm4_launch_inputs_t inputs = {
      .kernarg_pointer = arguments,
  };
  words =
      iree_hal_amd_gpu_pm4_launch_emit(words, program, sizes, zero, 0, &inputs);
  words = iree_hal_amd_gpu_pm4_emit_dispatch_direct(
      words, one, program->dispatch_initiator);
  words = iree_hal_amd_gpu_pm4_emit_compute_flush(words);
  return iree_hal_amd_gpu_pm4_emit_acquire(words, cache_control);
}
