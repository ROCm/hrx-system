// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_SRC_PCI_PRODUCT_IDS_H_
#define AMDF_SRC_PCI_PRODUCT_IDS_H_

#include <stdbool.h>
#include <stddef.h>

#include "amdf/amdf.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// A libdrm `amdgpu.ids` product database held as text.
//
// This is the runtime counterpart of build_tools/generate_product_names.py:
// the lookup follows the same record semantics, so both accept the same
// databases and select the same names. A record names one device and
// revision, and the indented records that follow it name boards by their
// PCI subsystem. The first record for a device and revision wins, and only
// its boards are considered.
//
// Malformed records are skipped instead of rejecting the whole database,
// because the file belongs to the distribution rather than to this library.
typedef struct amdf_pci_ids_t {
  // Owned copy of the database with every line terminated by NUL.
  char* lines;
  // Size of |lines| in bytes, including the terminator of the final line.
  size_t length;
} amdf_pci_ids_t;

// Copies |length| bytes of database text into |out_ids|.
//
// Returns false when the text contains a NUL byte or memory is unavailable.
// |out_ids| is left empty on failure and must otherwise be released with
// amdf_pci_ids_release.
bool amdf_pci_ids_parse(const char* text, size_t length,
                        amdf_pci_ids_t* out_ids);

// Reads the database at |path| into |out_ids|.
//
// Returns false when the file cannot be read, is larger than a plausible
// database, or fails amdf_pci_ids_parse.
bool amdf_pci_ids_load_file(const char* path, amdf_pci_ids_t* out_ids);

// Releases the storage owned by |ids|. Names returned by
// amdf_pci_ids_lookup become invalid.
void amdf_pci_ids_release(amdf_pci_ids_t* ids);

// Returns the product name for |pci|, or NULL when the database does not name
// it, does not use the supported format version, or names it with text that
// cannot be an endpoint name. The vendor is not examined.
//
// The name is valid until |ids| is released. Lookup does not modify |ids|, so
// concurrent lookups are safe.
const char* amdf_pci_ids_lookup(const amdf_pci_ids_t* ids,
                                const amdf_pci_info_t* pci);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // AMDF_SRC_PCI_PRODUCT_IDS_H_
