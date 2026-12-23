// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Immutable native XDNA executable descriptions, without device resources.

#ifndef IREE_HAL_DRIVER_AMD_XDNA_IMAGE_IMAGE_H_
#define IREE_HAL_DRIVER_AMD_XDNA_IMAGE_IMAGE_H_

#include "iree/base/byte_sequence.h"
#include "iree/hal/driver/amd/xdna/image/tables.h"
#include "iree/hal/driver/amd/xdna/image/target.h"
#include "iree/schemas/xdna_transaction.h"

#ifdef __cplusplus
extern "C" {
#endif

// Owns compact metadata and retains the image source.
// The image is immutable and can be queried concurrently. Loaded native backing
// and all indirectly referenced resources remain owned by the caller.
typedef struct iree_hal_amd_xdna_image_t iree_hal_amd_xdna_image_t;

// Admits an image's structure and target requirements, retaining its source.
// Native instruction bytes are opaque executable code, not sandboxed input.
iree_status_t iree_hal_amd_xdna_image_allocate(
    iree_byte_sequence_t* source_sequence,
    const iree_hal_amd_xdna_image_target_t* target,
    iree_allocator_t host_allocator, iree_hal_amd_xdna_image_t** out_image);

// Releases the description and retained source; performs no device operation.
void iree_hal_amd_xdna_image_free(iree_hal_amd_xdna_image_t* image);

// Borrows validated tables for the lifetime of the image.
const iree_hal_amd_xdna_image_tables_t* iree_hal_amd_xdna_image_tables(
    const iree_hal_amd_xdna_image_t* image);

// Returns true when the image is an AIE2 transaction product rather than a
// native ELF image.
bool iree_hal_amd_xdna_image_is_aie2_transaction(
    const iree_hal_amd_xdna_image_t* image);

// Borrows the validated AIE2 transaction product view, or NULL for an ELF
// image. The view remains valid for the image lifetime.
const iree_xdna_transaction_image_t* iree_hal_amd_xdna_image_aie2_transaction(
    const iree_hal_amd_xdna_image_t* image);

// Loads the initialized ranges of an admitted allocation into caller-owned
// backing. |target| must cover the byte length of |allocation_ordinal|. Gaps
// retain their contents and explicit zero-fill ranges are cleared. A source
// read failure can leave the allocation partially loaded.
iree_status_t iree_hal_amd_xdna_image_load_allocation(
    const iree_hal_amd_xdna_image_t* image, uint32_t allocation_ordinal,
    uint8_t* target);

// Resolves an exact public export name to its dense entry ordinal.
iree_status_t iree_hal_amd_xdna_image_find_entry(
    const iree_hal_amd_xdna_image_t* image, iree_string_view_t name,
    uint32_t* out_ordinal);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVER_AMD_XDNA_IMAGE_IMAGE_H_
