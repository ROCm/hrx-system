// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/xdna/image/target.h"

#include "iree/schemas/xdna_executable.h"

// Maps endpoint identities to the profile IDs serialized in native Loom ELFs.
static const struct {
  // Exact passive endpoint key, independent of native platform transport.
  iree_string_view_t target_id;
  // Compiler-owned identity serialized in the image metadata.
  uint64_t device_profile_id;
} iree_hal_amd_xdna_aie2p_npu2_profiles[] = {
    {IREE_SVL("amd.xdna.strix.17f0_10"), UINT64_C(0x5354524958000001)},
    // AMD npu6_regs.c selects NPU4 firmware, hardware operations, feature
    // contracts and device-memory layout. Krackan uses that same image ABI.
    {IREE_SVL("amd.xdna.krackan.17f0_20"), UINT64_C(0x5354524958000001)},
    {IREE_SVL("amd.xdna.strix_halo.17f0_11"), UINT64_C(0x535848414C4F0001)},
};

iree_hal_amd_xdna_image_target_t iree_hal_amd_xdna_image_target_aie2(
    uint16_t column_count, uint16_t row_count) {
  return (iree_hal_amd_xdna_image_target_t){
      .identity =
          {
              .target_generation = IREE_XDNA_TARGET_GENERATION_AIE2,
              .native_encoding = IREE_XDNA_ELF_NATIVE_TRANSACTION_0_1,
              .device_profile_revision = 1,
              .device_profile_id = IREE_XDNA_ELF_PROFILE_AIE2,
              .firmware_abi_id = IREE_XDNA_ELF_ABI_NPU1_TRANSACTION_0_1,
          },
      .context = {.column_count = column_count, .row_count = row_count},
      .instruction_alignment = 32u * 1024u,
      .instruction_granularity = 4,
  };
}

iree_hal_amd_xdna_image_target_t iree_hal_amd_xdna_image_target_aie2p(
    iree_string_view_t target_id, uint16_t column_count) {
  uint64_t device_profile_id = 0;
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(iree_hal_amd_xdna_aie2p_npu2_profiles); ++i) {
    if (iree_string_view_equal(
            target_id, iree_hal_amd_xdna_aie2p_npu2_profiles[i].target_id)) {
      device_profile_id =
          iree_hal_amd_xdna_aie2p_npu2_profiles[i].device_profile_id;
      break;
    }
  }
  return (iree_hal_amd_xdna_image_target_t){
      .identity =
          {
              .target_generation = IREE_XDNA_TARGET_GENERATION_AIE2P,
              .native_encoding = IREE_XDNA_ELF_NATIVE_TRANSACTION_0_1,
              .device_profile_revision = 1,
              .device_profile_id = device_profile_id,
              .firmware_abi_id = UINT64_C(0x4E5055320006000C),
          },
      .context = {.column_count = column_count, .row_count = 6},
      .instruction_alignment = 32u * 1024u,
      .instruction_granularity = 4,
  };
}

iree_hal_amd_xdna_image_target_t iree_hal_amd_xdna_image_target_aie4(
    uint16_t column_count, uint16_t row_count) {
  return (iree_hal_amd_xdna_image_target_t){
      .identity =
          {
              .target_generation = IREE_XDNA_TARGET_GENERATION_AIE4,
              .native_encoding = IREE_XDNA_ELF_NATIVE_CONTROLLER_1,
              .device_profile_revision = 1,
              .device_profile_id = IREE_XDNA_ELF_PROFILE_AIE4,
              .firmware_abi_id = IREE_XDNA_ELF_ABI_CONTROLLER_1,
          },
      .context = {.column_count = column_count, .row_count = row_count},
      .instruction_alignment = IREE_XDNA_ELF_CONTROLLER_PAGE_SIZE,
      .instruction_granularity = IREE_XDNA_ELF_CONTROLLER_PAGE_SIZE,
  };
}

iree_status_t iree_hal_amd_xdna_image_validate_partition(
    const iree_hal_amd_xdna_image_target_t* target, uint16_t column_count,
    uint16_t row_count) {
  if (column_count != target->context.column_count ||
      row_count != target->context.row_count) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "XDNA image requires a %ux%u partition (columns x rows), but the "
        "device context has %ux%u",
        (unsigned)column_count, (unsigned)row_count,
        (unsigned)target->context.column_count,
        (unsigned)target->context.row_count);
  }
  return iree_ok_status();
}
