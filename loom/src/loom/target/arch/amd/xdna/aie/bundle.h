// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE_BUNDLE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE_BUNDLE_H_

#include "iree/base/api.h"

// One physical instruction occupies a contiguous bit range in an AIE bundle.
// Generated windows can overlap, but the slot bits and fixed bits are disjoint.
typedef struct loom_aie_bundle_field_t {
  // Target-local ordinal indexing the instruction value and slot width.
  uint8_t slot_id;
  // Byte offset of the little-endian 64-bit window within the bundle.
  uint8_t byte_offset;
  // First bit of the instruction within the window.
  uint8_t shift;
} loom_aie_bundle_field_t;

// Seeds the packet with its little-endian fixed bits, then inserts the
// width-limited instructions. Bytes beyond |fixed_length| are initially zero.
// Short packets need backing for the prefix and at least one 64-bit window.
static inline void loom_aie_bundle_pack(const uint8_t* fixed,
                                        iree_host_size_t fixed_length,
                                        const loom_aie_bundle_field_t* fields,
                                        uint8_t field_count,
                                        const uint64_t* slot_values,
                                        uint8_t* packet) {
  memcpy(packet, fixed, fixed_length);
  for (uint8_t i = 0; i < field_count; ++i) {
    const loom_aie_bundle_field_t field = fields[i];
    uint8_t* window = packet + field.byte_offset;
    const uint64_t value = slot_values[field.slot_id] << field.shift;
    iree_unaligned_store_le_u64(window,
                                iree_unaligned_load_le_u64(window) | value);
  }
}

// Reads a complete physical instruction with the target's declared slot width.
static inline uint64_t loom_aie_bundle_read_field(const uint8_t* packet,
                                                  loom_aie_bundle_field_t field,
                                                  uint8_t bit_count) {
  const uint64_t window =
      iree_unaligned_load_le_u64(packet + field.byte_offset);
  return (window >> field.shift) & (UINT64_MAX >> (64u - bit_count));
}

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE_BUNDLE_H_
