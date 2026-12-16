// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/fixup.h"

void iree_hal_amd_gpu_fixup_apply(const iree_hal_amd_gpu_fixup_t* entries,
                                  uint32_t entry_count, const uint64_t* values,
                                  void* target) {
  for (uint32_t i = 0; i < entry_count; ++i) {
    const iree_hal_amd_gpu_fixup_t entry = entries[i];
    iree_unaligned_store_le_u32(
        (uint8_t*)target + entry.target_offset,
        (uint32_t)((values[entry.source & 0xFFFFFFu] + entry.addend) >>
                   ((entry.source >> 24) & 63)));
  }
}
