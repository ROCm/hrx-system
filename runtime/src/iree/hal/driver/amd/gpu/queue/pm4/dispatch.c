// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/pm4/dispatch.h"

#include "iree/hal/driver/amd/gpu/queue/pm4/commands.h"

// Stored ISA for runtime-only builds. The instruction and descriptor oracles
// compile dispatch_info.loom for each supported physical target.
static const uint32_t iree_hal_amd_gpu_pm4_grid_gfx11[] = {
    0xf4080100u, 0xf8000000u, 0x96039802u, 0x9689ff02u, 0x00000018u,
    0x30020082u, 0x7e040280u, 0xf4040280u, 0xf8000010u, 0xbe8000c1u,
    0xbf89fc07u, 0x800c0304u, 0x820d0905u, 0xf4040386u, 0xf8000000u,
    0x80018c03u, 0x82088009u, 0x800c0104u, 0x820d0805u, 0xf4000046u,
    0xf8000000u, 0xbf89fc07u, 0x7e06020eu, 0x7e08020fu, 0xbf870202u,
    0xd7000c06u, 0x02020303u, 0xbf010001u, 0xbf800003u, 0xd5200c07u,
    0x00320504u, 0xdc520000u, 0x027c0006u, 0xbfa1000cu, 0x30060081u,
    0x800c010au, 0x820d800bu, 0x8000010au, 0x8201800bu, 0xdc4a0004u,
    0x030c0003u, 0xbf8903f7u, 0xd72c0003u, 0x02020702u, 0xdc6a000cu,
    0x00000301u, 0x30020081u, 0x80000304u, 0x82010905u, 0xdc4a0010u,
    0x01000001u, 0xbf8903f7u, 0xd4450000u, 0x02010101u, 0xbf870001u,
    0xbe802100u, 0xbfa1005eu, 0x7e060280u, 0x96039802u, 0x9682ff02u,
    0x00000018u, 0x80080304u, 0x82090205u, 0x800a0304u, 0x820b0205u,
    0xdc4a0016u, 0x040a0003u, 0xdc520008u, 0x05080003u, 0xbe88017eu,
    0xbf8907f7u, 0xd442000au, 0x02010104u, 0xbf870001u, 0x8b88080au,
    0xbfa10003u, 0x4a0002ffu, 0xffffffffu, 0xbfa00009u, 0x30000081u,
    0x80040304u, 0x82050205u, 0xdc4a0012u, 0x00040000u, 0xbf8903f7u,
    0x30000090u, 0xbf870001u, 0x38000101u, 0x32020090u, 0xbf870091u,
    0xd4420002u, 0x02010101u, 0xbe822102u, 0xbfa1003cu, 0xbf8903f7u,
    0xd7000404u, 0x02020a06u, 0x7e0c0207u, 0x7e0e0280u, 0xbf870193u,
    0xd7000808u, 0x02020104u, 0xd5200404u, 0x00120706u, 0xbf800003u,
    0xd5200409u, 0x00220f04u, 0xdc6a0000u, 0x007c0208u, 0xbfa0002cu,
    0x360000ffu, 0x0000ffffu, 0xbe84017eu, 0xd4410008u, 0x02020300u,
    0xbf870001u, 0xbe882108u, 0xbfa10028u, 0x7e080207u, 0x300c0081u,
    0xbf8903f7u, 0xd7000807u, 0x02020a06u, 0x3210009fu, 0x7e120280u,
    0xbf870003u, 0xd520080au, 0x00220704u, 0xd7000806u, 0x02020d07u,
    0x4a000081u, 0xbf870182u, 0xd5200807u, 0x0022110au, 0xbc7c0000u,
    0xdc4a0000u, 0x067c0006u, 0xbf8903f7u, 0xd7000806u, 0x02020c06u,
    0xbf870001u, 0xd5200804u, 0x00221304u, 0xd7000806u, 0x02020b06u,
    0xbf870101u, 0xd5200807u, 0x00220704u, 0xdc6a0000u, 0x007c0206u,
    0xbfa0ffdau, 0xbefe0100u, 0xbc7c0000u, 0xbfb00000u, 0x8dfe7e02u,
    0xbfa2ffd2u, 0xbefe0102u, 0xbfa0fff9u, 0xbefe0104u, 0xbfa0fffcu,
};
static const uint32_t iree_hal_amd_gpu_pm4_grid_gfx12[] = {
    0xf4004100u, 0xf8000000u, 0x96029875u, 0x9683ff75u, 0x00000018u,
    0x30020082u, 0x7e040280u, 0xf4002200u, 0xf8000010u, 0xbe8000c1u,
    0xbfc70000u, 0x800a0204u, 0x820b0305u, 0xf4002305u, 0xf8000000u,
    0x80018c02u, 0x820b8003u, 0x800a0104u, 0x820b0b05u, 0xf4000045u,
    0xf8000000u, 0xbfc70000u, 0x7e06020cu, 0x7e08020du, 0xbf870202u,
    0xd7000a06u, 0x02020303u, 0xbf010001u, 0xbf800003u, 0xd5200a07u,
    0x002a0504u, 0xee05007cu, 0x00000002u, 0x00000006u, 0xbfa1000eu,
    0x30060081u, 0x800a0108u, 0x820b8009u, 0x80000108u, 0x82018009u,
    0xee04800au, 0x00000003u, 0x00000403u, 0xbfc00000u, 0xd72c0003u,
    0x02020702u, 0xee068000u, 0x01800000u, 0x00000c01u, 0x30020081u,
    0x80000204u, 0x82010305u, 0xee048000u, 0x00000001u, 0x00001001u,
    0xbfc00000u, 0xd4450000u, 0x02010101u, 0xbf870001u, 0xbe802100u,
    0xbfa10069u, 0x7e060280u, 0x96029875u, 0x9683ff75u, 0x00000018u,
    0x80080204u, 0x82090305u, 0x800a0204u, 0x820b0305u, 0xee04800au,
    0x00000004u, 0x00001603u, 0xee050008u, 0x00000005u, 0x00000803u,
    0xbe88017eu, 0xbfc00001u, 0xd442000au, 0x02010104u, 0xbf870001u,
    0xbf88fffeu, 0x8b88080au, 0xbfa10003u, 0x4a0002ffu, 0xffffffffu,
    0xbfa0000au, 0x30000081u, 0x80020204u, 0x82030305u, 0xee048002u,
    0x00000000u, 0x00001200u, 0xbfc00000u, 0x30000090u, 0xbf870001u,
    0x38000101u, 0x32020090u, 0xbf870091u, 0xd4420002u, 0x02010101u,
    0xbe822102u, 0xbfa10043u, 0xbfc00000u, 0xd7000404u, 0x02020a06u,
    0x7e0c0207u, 0x7e0e0280u, 0xbf870193u, 0xd7000808u, 0x02020104u,
    0xd5200404u, 0x00120706u, 0xbf800003u, 0xd5200409u, 0x00220f04u,
    0xee06807cu, 0x01000000u, 0x00000008u, 0xbfa00032u, 0x360000ffu,
    0x0000ffffu, 0xbe84017eu, 0xd4410008u, 0x02020300u, 0xbf870001u,
    0xbe882108u, 0xbfa1002eu, 0x7e080207u, 0x300c0081u, 0xbfc00000u,
    0xd7000807u, 0x02020a06u, 0x3210009fu, 0x7e120280u, 0xbf870003u,
    0xbf88f1feu, 0xd520080au, 0x00220704u, 0xd7000806u, 0x02020d07u,
    0x4a000081u, 0xbf870182u, 0xbf88f1ffu, 0xd5200807u, 0x0022110au,
    0xbfc10000u, 0xee04807cu, 0x00000006u, 0x00000006u, 0xbfc00000u,
    0xd7000806u, 0x02020c06u, 0xbf870001u, 0xbf88f1ffu, 0xd5200804u,
    0x00221304u, 0xd7000806u, 0x02020b06u, 0xbf870101u, 0xbf88f1ffu,
    0xd5200807u, 0x00220704u, 0xee06807cu, 0x01000000u, 0x00000006u,
    0xbfa0ffd4u, 0xbefe0100u, 0xbfc10000u, 0xbfb00000u, 0x8dfe7e02u,
    0xbfa2ffccu, 0xbefe0102u, 0xbfa0fff9u, 0xbf88fffeu, 0xbefe0104u,
    0xbfa0fffbu,
};
static const uint32_t iree_hal_amd_gpu_pm4_grid_gfx125[] = {
    0xee174000u, 0x00040000u, 0x00000000u, 0x7e000000u, 0xb9800641u,
    0x00000001u, 0xf4004100u, 0xf8000000u, 0x96029875u, 0x9683ff75u,
    0x00000018u, 0x30020082u, 0x7e040280u, 0xf4002200u, 0xf8000010u,
    0xbe8a00c1u, 0xbfc70000u, 0x800c0204u, 0x820d0305u, 0xf4002386u,
    0xf8000000u, 0x800b8c02u, 0x82118003u, 0x80100b04u, 0x82111105u,
    0xf40002c8u, 0xf8000000u, 0xbfc70000u, 0x7e06020eu, 0x7e08020fu,
    0xbf870202u, 0xd7000e06u, 0x02020303u, 0xbf010a0bu, 0xbf800003u,
    0xd5200e07u, 0x003a0504u, 0xee05007cu, 0x00000002u, 0x00000006u,
    0xbfa1000eu, 0x30060081u, 0x80000b08u, 0x82018009u, 0x80080b08u,
    0x82098009u, 0xee048000u, 0x00000004u, 0x00000403u, 0xbfc00000u,
    0xd72c0004u, 0x02020902u, 0xee068008u, 0x02000000u, 0x00000c01u,
    0x300a0081u, 0x80020204u, 0x82030305u, 0xee048002u, 0x00000006u,
    0x00001005u, 0xbfc00000u, 0xd445000cu, 0x02010106u, 0xbf870001u,
    0xbe82210cu, 0xbfa10064u, 0x7e0a0280u, 0x960a9875u, 0x968bff75u,
    0x00000018u, 0x800c0a04u, 0x820d0b05u, 0x800e0a04u, 0x820f0b05u,
    0xee04800eu, 0x00000007u, 0x00001605u, 0xee05000cu, 0x00000008u,
    0x00000805u, 0xbe90017eu, 0xbfc00001u, 0xd4420012u, 0x02010107u,
    0xbf870001u, 0x8b901012u, 0xbfa10003u, 0x4a000cffu, 0xffffffffu,
    0xbfa0000au, 0x30000081u, 0x80040a04u, 0x82050b05u, 0xee048004u,
    0x00000007u, 0x00001200u, 0xbfc00000u, 0x300e0e90u, 0xbf870001u,
    0x38000f06u, 0x320c0090u, 0xbf870091u, 0xd442000au, 0x02010106u,
    0xbe8a210au, 0xbfa1003fu, 0xbfc00000u, 0xd7000c07u, 0x02021006u,
    0x7e120207u, 0x7e140280u, 0xbf870193u, 0xd7000e0cu, 0x02020107u,
    0xd5200c07u, 0x00320b09u, 0xbf800003u, 0xd5200c0du, 0x003a1507u,
    0xee06807cu, 0x01000000u, 0x0000000cu, 0xbfa0002eu, 0x360000ffu,
    0x0000ffffu, 0xbe8c017eu, 0xd441000eu, 0x02020d00u, 0xbf870001u,
    0xbe8e210eu, 0xbfa1002au, 0x7e0e0207u, 0x30120081u, 0xbfc00000u,
    0xd7000e0au, 0x02021006u, 0x3216009fu, 0x7e180280u, 0xbf870003u,
    0xd5200e0du, 0x003a0b07u, 0xd7000e0au, 0x0202130au, 0x4a000081u,
    0xbf870182u, 0xd5200e0bu, 0x003a170du, 0xbfc10000u, 0xee04807cu,
    0x00000009u, 0x0000000au, 0xbfc00000u, 0xd7000e09u, 0x02021206u,
    0xbf870001u, 0xd5200e07u, 0x003a1907u, 0xd7000e0cu, 0x02021109u,
    0xbf870101u, 0xd5200e0du, 0x003a0b07u, 0xee06807cu, 0x01000000u,
    0x0000000cu, 0xbfa0ffd8u, 0xbefe0102u, 0xbfc10000u, 0xbfb00000u,
    0x8dfe7e0au, 0xbfa2ffd0u, 0xbefe010au, 0xbfa0fff9u, 0xbefe010cu,
    0xbfa0fffcu,
};

iree_status_t iree_hal_amd_gpu_pm4_grid_program_query(
    iree_hal_amd_gpu_gfxip_version_t gfxip, iree_const_byte_span_t* out_code,
    iree_hal_amd_gpu_image_kernel_t* out_kernel) {
  *out_code = iree_const_byte_span_empty();
  *out_kernel = (iree_hal_amd_gpu_image_kernel_t){.compute_pgm_rsrc2 = 0x84,
                                                  .code_properties = 0x408};
  if (gfxip.major == 11 &&
      (gfxip.minor == 0 || gfxip.minor == 5 || gfxip.minor == 7)) {
    *out_code =
        iree_make_const_byte_span(iree_hal_amd_gpu_pm4_grid_gfx11,
                                  sizeof(iree_hal_amd_gpu_pm4_grid_gfx11));
    out_kernel->compute_pgm_rsrc1 = 0xe0af0001u;
  } else if (gfxip.major == 12 && gfxip.minor == 0) {
    *out_code =
        iree_make_const_byte_span(iree_hal_amd_gpu_pm4_grid_gfx12,
                                  sizeof(iree_hal_amd_gpu_pm4_grid_gfx12));
    out_kernel->compute_pgm_rsrc1 = 0xe00f0001u;
  } else if (gfxip.major == 12 && gfxip.minor == 5) {
    *out_code =
        iree_make_const_byte_span(iree_hal_amd_gpu_pm4_grid_gfx125,
                                  sizeof(iree_hal_amd_gpu_pm4_grid_gfx125));
    out_kernel->compute_pgm_rsrc1 = 0xc00f0000u;
  } else {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "PM4 grid preparation is unavailable for gfx%u.%u.%u", gfxip.major,
        gfxip.minor, gfxip.stepping);
  }
  return iree_ok_status();
}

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
