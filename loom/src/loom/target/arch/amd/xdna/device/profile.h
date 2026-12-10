// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Immutable AMD XDNA deployment profiles.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_DEVICE_PROFILE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_DEVICE_PROFILE_H_

#include "iree/base/api.h"
#include "loom/target/arch/amd/xdna/array/facts.h"

#ifdef __cplusplus
extern "C" {
#endif

// Driver-visible resource limits outside individual array tiles.
typedef struct loom_xdna_device_limits_t {
  // Minimum byte alignment of device allocations.
  uint32_t minimum_device_memory_alignment;
  // Required alignment of native command entry addresses.
  uint32_t instruction_address_alignment;
  // Maximum simultaneously resident hardware contexts.
  uint8_t hardware_context_limit;
  // Maximum driver contexts.
  uint8_t context_limit;
  // Whether the profile admits only temporal context sharing.
  bool temporal_contexts_only;
} loom_xdna_device_limits_t;

// Complete reproducible deployment profile selected by device identity.
typedef struct loom_xdna_device_profile_t {
  // Stable semantic profile key.
  const char* key;
  // Human-readable device name.
  const char* display_name;
  // Stable incompatible device-profile identity.
  uint64_t identity;
  // Stable firmware/configuration protocol identity.
  uint64_t firmware_abi_identity;
  // Bit set of physical columns available to partitions.
  uint64_t available_column_mask;
  // Complete physical inventory available to offline partition planning.
  const loom_xdna_array_family_t* array_family;
  // Incompatible device-profile revision.
  uint32_t revision;
  // Independent sources supporting the profile.
  loom_xdna_provenance_bits_t provenance_bits;
  // PCI vendor identifier.
  uint16_t pci_vendor_id;
  // PCI device identifier.
  uint16_t pci_device_id;
  // Physical column represented by profile-relative column zero.
  uint16_t physical_column_origin;
  // Exact PCI revision selecting this profile.
  uint8_t pci_revision;
  // Minimum legal contiguous partition width.
  uint8_t minimum_partition_column_count;
  // Minimum supported firmware protocol major version.
  uint8_t firmware_protocol_major;
  // Minimum supported firmware protocol minor version.
  uint8_t firmware_protocol_minor;
  // Device-generation value serialized in transaction streams.
  uint8_t transaction_device_generation;
  // Driver-visible resource limits.
  loom_xdna_device_limits_t limits;
} loom_xdna_device_profile_t;

// Immutable generated device-profile rows.
extern const loom_xdna_device_profile_t loom_xdna_device_profiles[];

// Finds the exact immutable profile named by |key|, or returns NULL.
const loom_xdna_device_profile_t* loom_xdna_device_profile_lookup(
    iree_string_view_t key);

// Resolves an exact PCI identity without a device-family fallback.
iree_status_t loom_xdna_device_profile_resolve_pci(
    uint16_t vendor_id, uint16_t device_id, uint8_t revision,
    const loom_xdna_device_profile_t** out_profile);

// Resolves an exact serialized profile and firmware ABI identity.
iree_status_t loom_xdna_device_profile_resolve_identity(
    uint64_t profile_identity, uint32_t profile_revision,
    uint64_t firmware_abi_identity,
    const loom_xdna_device_profile_t** out_profile);

// Validates one contiguous physical-column partition against |profile|.
iree_status_t loom_xdna_device_profile_validate_partition(
    const loom_xdna_device_profile_t* profile, uint16_t physical_column_origin,
    uint16_t column_count);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_DEVICE_PROFILE_H_
