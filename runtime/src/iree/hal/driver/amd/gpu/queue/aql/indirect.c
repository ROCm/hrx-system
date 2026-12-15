// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/aql/indirect.h"

// Relocation-free instructions from indirect.loom. The source comparison covers
// every instruction and the complete native descriptor for each target family.
static const uint32_t iree_hal_amd_gpu_aql_indirect_gfx90a[] = {
    0xc00e0200u, 0x00000000u, 0xc00a0100u, 0x00000020u, 0xc0020080u,
    0x00000038u, 0xc0060400u, 0x00000030u, 0x7e000280u, 0xbe800080u,
    0xbe810081u, 0xbe8300c1u, 0xbf8cc07fu, 0xc0020485u, 0x00000000u,
    0xc00204c5u, 0x00000004u, 0xc0020505u, 0x00000008u, 0xbf12800eu,
    0x85150001u, 0xbf000000u, 0xbf8cc07fu, 0x92050512u, 0x92060613u,
    0x92070714u, 0x7e020205u, 0x7e040206u, 0x7e060207u, 0x85000001u,
    0x88000015u, 0xbf018000u, 0xdc70800cu, 0x00080100u, 0xdc708010u,
    0x00080200u, 0xdc708014u, 0x00080300u, 0xbf84001cu, 0x7e020281u,
    0xdc70800cu, 0x000e0100u, 0xdc708000u, 0x000e0000u, 0xdc708004u,
    0x000e0000u, 0xdc708008u, 0x000e0000u, 0xdc708010u, 0x000e0000u,
    0xdc708014u, 0x000e0000u, 0xdc708018u, 0x000e0000u, 0xdc70801cu,
    0x000e0000u, 0xdc708020u, 0x000e0000u, 0xdc708024u, 0x000e0000u,
    0xdc508010u, 0x010a0000u, 0xbf8c0f70u, 0xdc708028u, 0x000e0100u,
    0xdc70802cu, 0x000e0000u, 0xbf010310u, 0xbf840005u, 0x8000100cu,
    0x7e020212u, 0x8201800du, 0xdc708000u, 0x00000100u, 0xbf010311u,
    0xbf840005u, 0x8000110cu, 0x7e020213u, 0x8201800du, 0xdc708000u,
    0x00000100u, 0xbf010302u, 0xbf840005u, 0x8000020cu, 0x8201800du,
    0x7e020214u, 0xdc708000u, 0x00000100u, 0xbf8cc07fu, 0xbf8c0f70u,
    0xe0a00000u, 0x00000000u, 0x7e020204u, 0xbf8c0f70u, 0xdc708000u,
    0x00080100u, 0xbf8c0f70u, 0xbf810000u,
};

static const uint32_t iree_hal_amd_gpu_aql_indirect_gfx94[] = {
    0xc00e0200u, 0x00000000u, 0xc00a0100u, 0x00000020u, 0xc0020080u,
    0x00000038u, 0xc0060400u, 0x00000030u, 0x7e000280u, 0xbe800080u,
    0xbe810081u, 0xbe8300c1u, 0xbf8cc07fu, 0xc0020485u, 0x00000000u,
    0xc00204c5u, 0x00000004u, 0xc0020505u, 0x00000008u, 0xbf12800eu,
    0x85150001u, 0xbf000000u, 0xbf8cc07fu, 0x92050512u, 0x92060613u,
    0x92070714u, 0x7e020205u, 0x7e040206u, 0x7e060207u, 0x85000001u,
    0x88000015u, 0xbf018000u, 0xdc70800cu, 0x00080100u, 0xdc708010u,
    0x00080200u, 0xdc708014u, 0x00080300u, 0xbf84001cu, 0x7e020281u,
    0xdc70800cu, 0x000e0100u, 0xdc708000u, 0x000e0000u, 0xdc708004u,
    0x000e0000u, 0xdc708008u, 0x000e0000u, 0xdc708010u, 0x000e0000u,
    0xdc708014u, 0x000e0000u, 0xdc708018u, 0x000e0000u, 0xdc70801cu,
    0x000e0000u, 0xdc708020u, 0x000e0000u, 0xdc708024u, 0x000e0000u,
    0xdc508010u, 0x010a0000u, 0xbf8c0f70u, 0xdc708028u, 0x000e0100u,
    0xdc70802cu, 0x000e0000u, 0xbf010310u, 0xbf840005u, 0x8000100cu,
    0x7e020212u, 0x8201800du, 0xdc708000u, 0x00000100u, 0xbf010311u,
    0xbf840005u, 0x8000110cu, 0x7e020213u, 0x8201800du, 0xdc708000u,
    0x00000100u, 0xbf010302u, 0xbf840005u, 0x8000020cu, 0x8201800du,
    0x7e020214u, 0xdc708000u, 0x00000100u, 0xbf8cc07fu, 0xbf8c0f70u,
    0xe0a0c000u, 0x00000000u, 0x7e020204u, 0xbf8c0f70u, 0xde718000u,
    0x00080100u, 0xbf8c0f70u, 0xbf810000u,
};

static const uint32_t iree_hal_amd_gpu_aql_indirect_gfx11[] = {
    0xf40c0200u, 0xf8000000u, 0xf4080100u, 0xf8000020u, 0xf4000080u,
    0xf8000038u, 0xf4040400u, 0xf8000030u, 0x7e000280u, 0xbe800080u,
    0xbe810081u, 0xbe8300c1u, 0xbf89fc07u, 0xf4000485u, 0xf8000000u,
    0xf40004c5u, 0xf8000004u, 0xf4000505u, 0xf8000008u, 0xbf10800eu,
    0xbf870009u, 0x98150001u, 0xbf000000u, 0xbf89fc07u, 0x96050512u,
    0x96060613u, 0x96070714u, 0x7e020205u, 0x7e040206u, 0x7e060207u,
    0x98000001u, 0x8d000015u, 0xbf018000u, 0xdc6a000cu, 0x00080100u,
    0xdc6a0010u, 0x00080200u, 0xdc6a0014u, 0x00080300u, 0xbfa1001cu,
    0x7e020281u, 0xdc6a0000u, 0x000e0000u, 0xdc6a0004u, 0x000e0000u,
    0xdc6a0008u, 0x000e0000u, 0xdc6a0010u, 0x000e0000u, 0xdc6a000cu,
    0x000e0100u, 0xdc6a0014u, 0x000e0000u, 0xdc6a0018u, 0x000e0000u,
    0xdc6a001cu, 0x000e0000u, 0xdc6a0020u, 0x000e0000u, 0xdc6a0024u,
    0x000e0000u, 0xdc520010u, 0x010a0000u, 0xbf8903f7u, 0xdc6a0028u,
    0x000e0100u, 0xdc6a002cu, 0x000e0000u, 0xbf010310u, 0xbf870009u,
    0xbfa10005u, 0x7e020212u, 0x8000100cu, 0x8201800du, 0xdc6a0000u,
    0x00000100u, 0xbf010311u, 0xbf870009u, 0xbfa10005u, 0x7e020213u,
    0x8000110cu, 0x8201800du, 0xdc6a0000u, 0x00000100u, 0xbf010302u,
    0xbf870009u, 0xbfa10005u, 0x7e020214u, 0x8000020cu, 0x8201800du,
    0xdc6a0000u, 0x00000100u, 0x7e020204u, 0xbf89fc07u, 0xbf8903f7u,
    0xbc7c0000u, 0xdc6a0000u, 0x00080100u, 0xbc7c0000u, 0xbfb00000u,
};

static const uint32_t iree_hal_amd_gpu_aql_indirect_gfx12[] = {
    0xf4006200u, 0xf8000000u, 0xf4004100u, 0xf8000020u, 0xf4000080u,
    0xf8000038u, 0xf4002400u, 0xf8000030u, 0x7e000280u, 0xbe800080u,
    0xbe810081u, 0xbe8300c1u, 0xbfc70000u, 0xf4000485u, 0xf8000000u,
    0xf40004c5u, 0xf8000004u, 0xf4000505u, 0xf8000008u, 0xbf10800eu,
    0xbf870009u, 0x98150001u, 0xbf000000u, 0xbfc70000u, 0x96050512u,
    0x96060613u, 0x96070714u, 0x7e020205u, 0x7e040206u, 0x7e060207u,
    0x98000001u, 0x8d000015u, 0xbf018000u, 0xee068008u, 0x00800000u,
    0x00000c00u, 0xee068008u, 0x01000000u, 0x00001000u, 0xee068008u,
    0x01800000u, 0x00001400u, 0xbfa10029u, 0x7e020281u, 0xee06800eu,
    0x00000000u, 0x00000000u, 0xee06800eu, 0x00000000u, 0x00000400u,
    0xee06800eu, 0x00000000u, 0x00000800u, 0xee06800eu, 0x00000000u,
    0x00001000u, 0xee06800eu, 0x00800000u, 0x00000c00u, 0xee06800eu,
    0x00000000u, 0x00001400u, 0xee06800eu, 0x00000000u, 0x00001800u,
    0xee06800eu, 0x00000000u, 0x00001c00u, 0xee06800eu, 0x00000000u,
    0x00002000u, 0xee06800eu, 0x00000000u, 0x00002400u, 0xee05000au,
    0x00000001u, 0x00001000u, 0xbfc00000u, 0xee06800eu, 0x00800000u,
    0x00002800u, 0xee06800eu, 0x00000000u, 0x00002c00u, 0xbf010310u,
    0xbf870009u, 0xbfa10006u, 0x7e020212u, 0x8000100cu, 0x8201800du,
    0xee068000u, 0x00800000u, 0x00000000u, 0xbf010311u, 0xbf870009u,
    0xbfa10006u, 0x7e020213u, 0x8000110cu, 0x8201800du, 0xee068000u,
    0x00800000u, 0x00000000u, 0xbf010302u, 0xbf870009u, 0xbfa10006u,
    0x7e020214u, 0x8000020cu, 0x8201800du, 0xee068000u, 0x00800000u,
    0x00000000u, 0xbfc60000u, 0xbfc10000u, 0xee0b007cu, 0x000c0000u,
    0x00000000u, 0x7e020204u, 0xbfc10000u, 0xee068008u, 0x008c0000u,
    0x00000000u, 0xbfc10000u, 0xbfb00000u,
};

static const uint32_t iree_hal_amd_gpu_aql_indirect_gfx125[] = {
    0xee174000u, 0x00040000u, 0x00000000u, 0x7e000000u, 0xb9800641u,
    0x00000001u, 0xf4006200u, 0xf8000000u, 0xf4004100u, 0xf8000020u,
    0xf4000080u, 0xf8000038u, 0xf4002400u, 0xf8000030u, 0x7e000280u,
    0xbe830080u, 0xbe920081u, 0xbe9300c1u, 0xbfc70000u, 0xf4000505u,
    0xf8000000u, 0xf4000545u, 0xf8000004u, 0xf4000585u, 0xf8000008u,
    0xbf10800eu, 0xbf870009u, 0x98170312u, 0xbf000303u, 0xbfc70000u,
    0x96050514u, 0x96060615u, 0x96070716u, 0x7e020205u, 0x7e040206u,
    0x7e060207u, 0x98030312u, 0x8d030317u, 0xbf018003u, 0xee068008u,
    0x00800000u, 0x00000c00u, 0xee068008u, 0x01000000u, 0x00001000u,
    0xee068008u, 0x01800000u, 0x00001400u, 0xbfa10029u, 0x7e020281u,
    0xee06800eu, 0x00000000u, 0x00000000u, 0xee06800eu, 0x00000000u,
    0x00000400u, 0xee06800eu, 0x00000000u, 0x00000800u, 0xee06800eu,
    0x00000000u, 0x00001000u, 0xee06800eu, 0x00800000u, 0x00000c00u,
    0xee06800eu, 0x00000000u, 0x00001400u, 0xee06800eu, 0x00000000u,
    0x00001800u, 0xee06800eu, 0x00000000u, 0x00001c00u, 0xee06800eu,
    0x00000000u, 0x00002000u, 0xee06800eu, 0x00000000u, 0x00002400u,
    0xee05000au, 0x00000002u, 0x00001000u, 0xbfc00000u, 0xee06800eu,
    0x01000000u, 0x00002800u, 0xee06800eu, 0x00000000u, 0x00002c00u,
    0xbf011310u, 0xbf870009u, 0xbfa10006u, 0x7e060214u, 0x8000100cu,
    0x8201800du, 0xee068000u, 0x01800000u, 0x00000000u, 0xbf011311u,
    0xbf870009u, 0xbfa10006u, 0x7e080215u, 0x8006110cu, 0x8207800du,
    0xee068006u, 0x02000000u, 0x00000000u, 0xbf011302u, 0xbf870009u,
    0xbfa10006u, 0x7e0a0216u, 0x8002020cu, 0x8203800du, 0xee068002u,
    0x02800000u, 0x00000000u, 0xbfc60000u, 0xbfc10000u, 0xee0b007cu,
    0x000c0000u, 0x00000000u, 0x7e0c0204u, 0xbfc10000u, 0xee068008u,
    0x030c0000u, 0x00000000u, 0xbfc10000u, 0xbfb00000u,
};

iree_status_t iree_hal_amd_gpu_aql_indirect_program_query(
    iree_hal_amd_gpu_gfxip_version_t gfxip, iree_const_byte_span_t* out_code,
    iree_hal_amd_gpu_image_kernel_t* out_kernel) {
  *out_code = iree_const_byte_span_empty();
  *out_kernel = (iree_hal_amd_gpu_image_kernel_t){
      .entry_offset = 256, .compute_pgm_rsrc2 = 4, .code_properties = 0x408};
  if (gfxip.major == 9 && gfxip.minor == 0 && gfxip.stepping == 10) {
    *out_code =
        iree_make_const_byte_span(iree_hal_amd_gpu_aql_indirect_gfx90a,
                                  sizeof(iree_hal_amd_gpu_aql_indirect_gfx90a));
    out_kernel->compute_pgm_rsrc1 = 0xaf00c0;
    out_kernel->compute_pgm_rsrc2 = 8;
    out_kernel->code_properties = 8;
  } else if (gfxip.major == 9 && (gfxip.minor == 4 || gfxip.minor == 5)) {
    *out_code =
        iree_make_const_byte_span(iree_hal_amd_gpu_aql_indirect_gfx94,
                                  sizeof(iree_hal_amd_gpu_aql_indirect_gfx94));
    out_kernel->compute_pgm_rsrc1 = 0xaf00c0;
    out_kernel->code_properties = 8;
  } else if (gfxip.major == 11 &&
             (gfxip.minor == 0 || gfxip.minor == 5 || gfxip.minor == 7)) {
    *out_code =
        iree_make_const_byte_span(iree_hal_amd_gpu_aql_indirect_gfx11,
                                  sizeof(iree_hal_amd_gpu_aql_indirect_gfx11));
    out_kernel->compute_pgm_rsrc1 = 0xe0af0000;
  } else if (gfxip.major == 12 && gfxip.minor == 0) {
    *out_code =
        iree_make_const_byte_span(iree_hal_amd_gpu_aql_indirect_gfx12,
                                  sizeof(iree_hal_amd_gpu_aql_indirect_gfx12));
    out_kernel->compute_pgm_rsrc1 = 0xe00f0000;
  } else if (gfxip.major == 12 && gfxip.minor == 5) {
    *out_code =
        iree_make_const_byte_span(iree_hal_amd_gpu_aql_indirect_gfx125,
                                  sizeof(iree_hal_amd_gpu_aql_indirect_gfx125));
    out_kernel->compute_pgm_rsrc1 = 0xc00f0000;
  } else {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "AQL indirect publication is unavailable for "
                            "gfx%u.%u.%u",
                            gfxip.major, gfxip.minor, gfxip.stepping);
  }
  return iree_ok_status();
}

void iree_hal_amd_gpu_aql_indirect_count_offsets(
    const iree_hal_amd_gpu_kernarg_layout_t* layout,
    iree_hal_dispatch_flags_t flags, uint32_t out_offsets[3]) {
  out_offsets[0] = out_offsets[1] = out_offsets[2] = UINT32_MAX;
  if (!iree_hal_dispatch_uses_indirect_arguments(flags)) {
    const iree_hal_amd_gpu_kernarg_copy_t* copies =
        iree_hal_amd_gpu_kernarg_layout_indirect_copies(layout);
    for (uint16_t i = 0; i < layout->indirect_copy_count; ++i) {
      for (uint16_t offset = 0; offset < copies[i].length; offset += 4) {
        out_offsets[(copies[i].source_offset + offset) / 4] =
            copies[i].target_offset + offset;
      }
    }
  }
}

void iree_hal_amd_gpu_aql_indirect_prepare(
    const iree_hal_amd_gpu_kernarg_layout_t* layout,
    const iree_hal_amd_gpu_dispatch_geometry_t* geometry,
    iree_hal_dispatch_flags_t flags, uint64_t packet, uint64_t counts,
    uint64_t arguments, uint64_t grid_sync, uint32_t header,
    iree_hal_amd_gpu_aql_indirect_arguments_t* out_arguments) {
  *out_arguments = (iree_hal_amd_gpu_aql_indirect_arguments_t){
      .packet = packet,
      .counts = counts,
      .arguments = arguments,
      .grid_sync = grid_sync,
      .header = header,
      .workgroup_size = {geometry->workgroup_size[0],
                         geometry->workgroup_size[1],
                         geometry->workgroup_size[2]},
  };
  iree_hal_amd_gpu_aql_indirect_count_offsets(layout, flags,
                                              out_arguments->count_offsets);
}

iree_hal_amd_gpu_aql_packet_t iree_hal_amd_gpu_aql_indirect_packet(
    uint64_t kernel_object, uint64_t arguments) {
  const iree_hal_amd_gpu_aql_dispatch_t dispatch = {
      .header = IREE_HAL_AMD_GPU_AQL_HEADER_DISPATCH |
                IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED |
                IREE_HAL_AMD_GPU_AQL_HEADER_ACQUIRE_SYSTEM | (1u << 16),
      .workgroup_size = {1, 1, 1},
      .grid_size = {1, 1, 1},
      .kernel_object = kernel_object,
      .kernarg_address = arguments,
  };
  return iree_hal_amd_gpu_aql_packet_dispatch(&dispatch);
}
