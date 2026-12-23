// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/xdna/device_profile.h"

#include <string.h>

#include "libamdf/src/xdna/target/npu4/bootstrap.h"
#include "libamdf/src/xdna/target/npu5/bootstrap.h"

// Native metadata fills the array dimensions on activation.
static const amdf_xdna_device_info_t amdf_xdna_aie2p_info = {
    .type = AMDF_STRUCTURE_TYPE_XDNA_DEVICE_INFO,
    .structure_size = sizeof(amdf_xdna_device_info_t),
    .array = {.column_stride = UINT64_C(1) << 25},
    .context = {.minimum_column_count = 1, .column_count_granularity = 1},
    .instruction =
        {
            .maximum_byte_length = UINT32_MAX & ~UINT64_C(3),
            .address_alignment = 32u * 1024u,
            .byte_length_granularity = 4,
            .format = {.format = AMDF_XDNA_BINARY_FORMAT_TRANSACTION,
                       .version = AMDF_XDNA_TRANSACTION_FORMAT_VERSION_0_1},
        },
};

static const amdf_xdna_device_profile_t amdf_xdna_aie2p_defaults = {
    .info = &amdf_xdna_aie2p_info,
    .execution_capabilities =
        AMDF_XDNA_EXECUTION_CAPABILITY_TRANSACTION_INTERPRETER_V1 |
        AMDF_XDNA_EXECUTION_CAPABILITY_ELF_INSTRUCTIONS,
    .firmware_heap_byte_length = 64u * 1024u * 1024u,
    .dma = {.byte_offset = UINT32_C(0x80000000), .address_bit_count = 48},
    .transaction = {.device_generation = 4},
};

// Phoenix uses the AIE2 transaction interpreter through non-ELF ERT_START_CU
// command lists. Its firmware does not implement the AIE2P
// ERT_START_NPU_PREEMPT_ELF transport.
static const amdf_xdna_device_profile_t amdf_xdna_aie2_defaults = {
    .info = &amdf_xdna_aie2p_info,
    .execution_capabilities =
        AMDF_XDNA_EXECUTION_CAPABILITY_TRANSACTION_INTERPRETER_V1,
    .firmware_heap_byte_length = 64u * 1024u * 1024u,
    .dma = {.byte_offset = UINT32_C(0x80000000), .address_bit_count = 48},
    .transaction = {.device_generation = 3},
};

static const amdf_xdna_device_info_t amdf_xdna_aie4_info = {
    .type = AMDF_STRUCTURE_TYPE_XDNA_DEVICE_INFO,
    .structure_size = sizeof(amdf_xdna_device_info_t),
    .array = {.column_stride = UINT64_C(1) << 25},
    .context = {.minimum_column_count = 1, .column_count_granularity = 1},
    .instruction =
        {
            .maximum_byte_length = UINT32_MAX & ~UINT64_C(8191),
            .address_alignment = 8192,
            .byte_length_granularity = 8192,
            .format = {.format = AMDF_XDNA_BINARY_FORMAT_CONTROLLER,
                       .version = AMDF_XDNA_CONTROLLER_FORMAT_VERSION_1},
        },
};

static const amdf_xdna_device_profile_t amdf_xdna_aie4_defaults = {
    .info = &amdf_xdna_aie4_info,
    .execution_capabilities = AMDF_XDNA_EXECUTION_CAPABILITY_CONTROLLER,
    .dma = {.byte_offset = UINT32_C(0x80000000), .address_bit_count = 57},
};

static const amdf_xdna_device_target_t amdf_xdna_aie4_target = {
    .defaults = &amdf_xdna_aie4_defaults,
};

// Both bootstraps carry a no-effects PDI. Their native context accounting
// differs.
static const amdf_xdna_device_target_t amdf_xdna_npu4_target = {
    .defaults = &amdf_xdna_aie2p_defaults,
    .bootstrap = &amdf_xdna_npu4_bootstrap,
};
static const amdf_xdna_device_target_t amdf_xdna_npu5_target = {
    .defaults = &amdf_xdna_aie2p_defaults,
    .bootstrap = &amdf_xdna_npu5_bootstrap,
};
static const amdf_xdna_device_target_t amdf_xdna_npu1_target = {
    .defaults = &amdf_xdna_aie2_defaults,
};

typedef struct amdf_xdna_endpoint_identity_t {
  // Exact AMD PCI device identifier, including classic, PF, and VF roles.
  uint16_t device_id;
  // Exact PCI revision; an unlisted revision has no established identity.
  uint8_t revision_id;
  // Instruction and array architecture family, independent of native services.
  amdf_xdna_architecture_t architecture;
  // Process-lifetime canonical target identifier.
  const char* target_id;
  // Optional live device profile, independent of passive recognition.
  const amdf_xdna_device_target_t* device_target;
} amdf_xdna_endpoint_identity_t;

// Native identity and role assignments:
// https://github.com/amd/xdna-driver/blob/24dfd68696d4aba8708ba32da39c008de73c2618/drivers/accel/amdxdna/amdxdna_pci_drv.c
// Recognition is passive and does not imply an activation or execution profile.
static const amdf_xdna_endpoint_identity_t amdf_xdna_endpoint_identities[] = {
    {0x1502, 0x00, AMDF_XDNA_ARCHITECTURE_AIE2, "amd.xdna.phoenix.1502_00",
     &amdf_xdna_npu1_target},
    {0x17f0, 0x10, AMDF_XDNA_ARCHITECTURE_AIE2P, "amd.xdna.strix.17f0_10",
     &amdf_xdna_npu4_target},
    {0x17f0, 0x11, AMDF_XDNA_ARCHITECTURE_AIE2P, "amd.xdna.strix_halo.17f0_11",
     &amdf_xdna_npu5_target},
    {0x17f0, 0x20, AMDF_XDNA_ARCHITECTURE_AIE2P, "amd.xdna.krackan.17f0_20",
     &amdf_xdna_npu4_target},
    {0x17f1, 0x10, AMDF_XDNA_ARCHITECTURE_AIE4, "amd.xdna.aie4.17f1_10",
     &amdf_xdna_aie4_target},
    {0x17f1, 0x13, AMDF_XDNA_ARCHITECTURE_AIE4, "amd.xdna.aie4.17f1_13",
     &amdf_xdna_aie4_target},
    {0x17f1, 0x14, AMDF_XDNA_ARCHITECTURE_AIE4, "amd.xdna.aie4.17f1_14",
     &amdf_xdna_aie4_target},
    {0x17f1, 0x15, AMDF_XDNA_ARCHITECTURE_AIE4, "amd.xdna.aie4.17f1_15",
     &amdf_xdna_aie4_target},
    {0x17f2, 0x10, AMDF_XDNA_ARCHITECTURE_AIE4, "amd.xdna.aie4.17f2_10", NULL},
    {0x17f2, 0x13, AMDF_XDNA_ARCHITECTURE_AIE4, "amd.xdna.aie4.17f2_13", NULL},
    {0x17f2, 0x14, AMDF_XDNA_ARCHITECTURE_AIE4, "amd.xdna.aie4.17f2_14", NULL},
    {0x17f2, 0x15, AMDF_XDNA_ARCHITECTURE_AIE4, "amd.xdna.aie4.17f2_15", NULL},
    {0x17f3, 0x10, AMDF_XDNA_ARCHITECTURE_AIE4, "amd.xdna.aie4.17f3_10",
     &amdf_xdna_aie4_target},
    {0x17f3, 0x13, AMDF_XDNA_ARCHITECTURE_AIE4, "amd.xdna.aie4.17f3_13",
     &amdf_xdna_aie4_target},
    {0x17f3, 0x14, AMDF_XDNA_ARCHITECTURE_AIE4, "amd.xdna.aie4.17f3_14",
     &amdf_xdna_aie4_target},
    {0x17f3, 0x15, AMDF_XDNA_ARCHITECTURE_AIE4, "amd.xdna.aie4.17f3_15",
     &amdf_xdna_aie4_target},
    {0x1b0a, 0x00, AMDF_XDNA_ARCHITECTURE_AIE4, "amd.xdna.aie4.1b0a_00",
     &amdf_xdna_aie4_target},
    {0x1b0b, 0x00, AMDF_XDNA_ARCHITECTURE_AIE4, "amd.xdna.aie4.1b0b_00", NULL},
    {0x1b0c, 0x00, AMDF_XDNA_ARCHITECTURE_AIE4, "amd.xdna.aie4.1b0c_00",
     &amdf_xdna_aie4_target},
};

static const amdf_xdna_endpoint_identity_t* amdf_xdna_lookup_endpoint_identity(
    const amdf_endpoint_info_t* endpoint_info) {
  if (endpoint_info->engine_kind != AMDF_ENGINE_KIND_XDNA ||
      endpoint_info->pci.vendor_id != 0x1022u) {
    return NULL;
  }
  for (size_t i = 0; i < sizeof(amdf_xdna_endpoint_identities) /
                             sizeof(amdf_xdna_endpoint_identities[0]);
       ++i) {
    const amdf_xdna_endpoint_identity_t* identity =
        &amdf_xdna_endpoint_identities[i];
    if (endpoint_info->pci.device_id == identity->device_id &&
        endpoint_info->pci.revision_id == identity->revision_id) {
      return identity;
    }
  }
  return NULL;
}

bool amdf_xdna_query_endpoint_info(const amdf_endpoint_info_t* endpoint_info,
                                   amdf_xdna_endpoint_info_t* out_info) {
  const amdf_xdna_endpoint_identity_t* identity =
      amdf_xdna_lookup_endpoint_identity(endpoint_info);
  if (identity == NULL) {
    return false;
  }
  *out_info = (amdf_xdna_endpoint_info_t){
      .type = AMDF_STRUCTURE_TYPE_XDNA_ENDPOINT_INFO,
      .structure_size = sizeof(*out_info),
      .architecture = identity->architecture,
  };
  memcpy(out_info->target_id, identity->target_id,
         strlen(identity->target_id) + 1);
  return true;
}

const amdf_xdna_device_target_t* amdf_xdna_lookup_device_target(
    const amdf_endpoint_info_t* endpoint_info) {
  const amdf_xdna_endpoint_identity_t* identity =
      amdf_xdna_lookup_endpoint_identity(endpoint_info);
  return identity ? identity->device_target : NULL;
}

void amdf_xdna_device_profile_initialize(
    const amdf_xdna_device_target_t* target,
    amdf_xdna_device_info_t* device_info,
    amdf_xdna_device_profile_t* out_profile) {
  *device_info = *target->defaults->info;
  *out_profile = *target->defaults;
  out_profile->info = device_info;
  out_profile->bootstrap = target->bootstrap;
}
