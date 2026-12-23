// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// XDNA image requirements for an execution context.

#ifndef IREE_HAL_DRIVER_AMD_XDNA_IMAGE_TARGET_H_
#define IREE_HAL_DRIVER_AMD_XDNA_IMAGE_TARGET_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Immutable context facts. Image admission compares these values with declared
// image requirements; it does not decode or certify native instruction
// semantics.
typedef struct iree_hal_amd_xdna_image_target_t {
  // Identities shared by compatible native execution profiles.
  struct {
    // Core architecture required in both ELF flags and native metadata.
    uint32_t target_generation;
    // Native command format and revision from the executable schema.
    uint16_t native_encoding;
    // Incompatible revision of the device profile.
    uint32_t device_profile_revision;
    // Profile embedded in native Loom ELFs, or zero for an unassigned endpoint.
    uint64_t device_profile_id;
    // Native firmware protocol identity.
    uint64_t firmware_abi_id;
  } identity;
  // Context-relative geometry available to the executable.
  struct {
    // Number of admitted columns.
    uint16_t column_count;
    // Number of rows in the array family.
    uint16_t row_count;
  } context;
  // Required firmware instruction-address alignment in bytes.
  uint32_t instruction_alignment;
  // Smallest complete unit of command storage in bytes.
  uint32_t instruction_granularity;
  // The active queue accepts firmware-addressed LOAD_PDI transactions.
  bool supports_load_pdi;
  // Multiple controllers can execute and retire as one command.
  bool supports_controller_groups;
} iree_hal_amd_xdna_image_target_t;

// Selects the NPU1 transaction profile for a logical AIE2 placement. The
// caller supplies the admitted placement geometry.
iree_hal_amd_xdna_image_target_t iree_hal_amd_xdna_image_target_aie2(
    uint16_t column_count, uint16_t row_count);

// Selects the NPU2 transaction profile for a logical AIE2P placement. An
// unassigned profile can run standalone AIE images with their own requirements.
// The caller supplies the admitted column count.
iree_hal_amd_xdna_image_target_t iree_hal_amd_xdna_image_target_aie2p(
    iree_string_view_t target_id, uint16_t column_count);

// Describes the common core ISA and primary controller on an AIE4 array.
// The caller supplies the admitted placement geometry.
iree_hal_amd_xdna_image_target_t iree_hal_amd_xdna_image_target_aie4(
    uint16_t column_count, uint16_t row_count);

// Requires the image to address exactly the partition admitted by the context.
iree_status_t iree_hal_amd_xdna_image_validate_partition(
    const iree_hal_amd_xdna_image_target_t* target, uint16_t column_count,
    uint16_t row_count);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_AMD_XDNA_IMAGE_TARGET_H_
