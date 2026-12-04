// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/pci_product_name.h"

#include <assert.h>

#if defined(AMDF_SYSTEM_PCI_IDS)

// The product-name database is the one the system provides for libdrm, read
// the first time a name is requested instead of being compiled in. A host
// without the file reports devices by their PCI identifiers.
#include "libamdf/src/atomics.h"
#include "libamdf/src/pci_product_ids.h"

#ifndef AMDF_PCI_IDS_PATH
#define AMDF_PCI_IDS_PATH "/usr/share/libdrm/amdgpu.ids"
#endif  // AMDF_PCI_IDS_PATH

enum {
  AMDF_PCI_IDS_STATE_UNLOADED = 0,
  AMDF_PCI_IDS_STATE_LOADING,
  AMDF_PCI_IDS_STATE_READY,
  AMDF_PCI_IDS_STATE_UNAVAILABLE,
};

// Load state of |amdf_pci_ids|. The database is published by the release store
// that moves the state to READY and is never modified or released afterwards.
static amdf_atomic_uint32_t amdf_pci_ids_state = {AMDF_PCI_IDS_STATE_UNLOADED};
static amdf_pci_ids_t amdf_pci_ids;

static const amdf_pci_ids_t* amdf_pci_ids_get(void) {
  uint32_t state = amdf_atomic_uint32_load_acquire(&amdf_pci_ids_state);
  uint32_t expected = AMDF_PCI_IDS_STATE_UNLOADED;
  if (state == AMDF_PCI_IDS_STATE_UNLOADED &&
      amdf_atomic_uint32_compare_exchange_acq_rel(
          &amdf_pci_ids_state, &expected, AMDF_PCI_IDS_STATE_LOADING)) {
    const bool loaded =
        amdf_pci_ids_load_file(AMDF_PCI_IDS_PATH, &amdf_pci_ids);
    state = loaded ? AMDF_PCI_IDS_STATE_READY : AMDF_PCI_IDS_STATE_UNAVAILABLE;
    amdf_atomic_uint32_store_release(&amdf_pci_ids_state, state);
  }
  // Another thread may be loading. The read is brief and happens once.
  while (state == AMDF_PCI_IDS_STATE_LOADING ||
         state == AMDF_PCI_IDS_STATE_UNLOADED) {
    state = amdf_atomic_uint32_load_acquire(&amdf_pci_ids_state);
  }
  return state == AMDF_PCI_IDS_STATE_READY ? &amdf_pci_ids : NULL;
}

const char* amdf_pci_product_name(const amdf_pci_info_t* pci) {
  if (pci->vendor_id != 0x1002u) {
    return NULL;
  }
  const amdf_pci_ids_t* ids = amdf_pci_ids_get();
  return ids ? amdf_pci_ids_lookup(ids, pci) : NULL;
}

#else

#include "pci_product_name.inl"

static_assert(AMDF_PCI_PRODUCT_MAX_NAME_LENGTH < AMDF_ENDPOINT_NAME_CAPACITY,
              "product names must fit endpoint name storage");

const char* amdf_pci_product_name(const amdf_pci_info_t* pci) {
  if (pci->vendor_id != 0x1002u) {
    return NULL;
  }
  const uint32_t key = (pci->device_id << 8) | pci->revision_id;
  size_t low = 0, high = AMDF_PCI_PRODUCT_DEVICE_COUNT;
  while (low < high) {
    const size_t middle = low + (high - low) / 2;
    if (amdf_pci_product_device_keys[middle] < key) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  if (low == AMDF_PCI_PRODUCT_DEVICE_COUNT ||
      amdf_pci_product_device_keys[low] != key) {
    return NULL;
  }
  const size_t device_index = low;
#if AMDF_PCI_PRODUCT_SUBSYSTEM_COUNT
  const uint64_t subsystem_key = ((uint64_t)key << 32) |
                                 ((uint64_t)pci->subsystem_vendor_id << 16) |
                                 pci->subsystem_device_id;
  low = 0;
  high = AMDF_PCI_PRODUCT_SUBSYSTEM_COUNT;
  while (low < high) {
    const size_t middle = low + (high - low) / 2;
    if (amdf_pci_product_subsystem_keys[middle] < subsystem_key) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  if (low < AMDF_PCI_PRODUCT_SUBSYSTEM_COUNT &&
      amdf_pci_product_subsystem_keys[low] == subsystem_key) {
    return amdf_pci_product_names + amdf_pci_product_subsystem_offsets[low];
  }
#endif  // AMDF_PCI_PRODUCT_SUBSYSTEM_COUNT
  return amdf_pci_product_names + amdf_pci_product_device_offsets[device_index];
}

#endif  // AMDF_SYSTEM_PCI_IDS
