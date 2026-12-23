// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// AMD XDNA AIE2 (Phoenix/NPU1) compute-tile target records.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2_RECORDS_TARGET_RECORDS_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2_RECORDS_TARGET_RECORDS_H_

#include "loom/target/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// Program contract selected by aie2.target.
typedef enum loom_aie2_target_kind_e {
  LOOM_AIE2_TARGET_KIND_CORE = 1,
  LOOM_AIE2_TARGET_KIND_ARRAY = 2,
  LOOM_AIE2_TARGET_KIND_COUNT_ = 3,
} loom_aie2_target_kind_t;

// Target bundle rows selected by aie2.target.
extern const loom_target_bundle_table_t loom_aie2_target_bundles;

// AIE2 logical-array program target bundle.
extern const loom_target_bundle_t loom_aie2_array_target_bundle;

// AIE2 standalone compute-tile target bundle.
extern const loom_target_bundle_t loom_aie2_core_target_bundle;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2_RECORDS_TARGET_RECORDS_H_
