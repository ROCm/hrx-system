// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Immutable AMD XDNA AIE2 (Phoenix/NPU1) target facts.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2_FACTS_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2_FACTS_H_

#include "loom/target/arch/amd/xdna/device/deployment.h"
#include "loom/target/arch/amd/xdna/device/profile.h"
#include "loom/target/facts.h"

#ifdef __cplusplus
extern "C" {
#endif

// Program contract selected by an AIE2 target profile.
typedef enum loom_aie2_target_kind_e {
  LOOM_AIE2_TARGET_KIND_CORE = 1,
  LOOM_AIE2_TARGET_KIND_ARRAY = 2,
  LOOM_AIE2_TARGET_KIND_COUNT_ = 3,
} loom_aie2_target_kind_t;

typedef struct loom_aie2_target_facts_t {
  // Target-neutral facts shared by all target families.
  loom_target_facts_t base;
  // Endpoint and optional exact partition, or NULL for core compilation.
  const loom_xdna_deployment_t* deployment;
} loom_aie2_target_facts_t;

// Static fact type shared by AIE2 target records and structured profiles.
extern const loom_target_fact_type_t loom_aie2_target_fact_type;

// Planning uses the exact partition, or the full family for bare endpoints.
static inline const loom_xdna_array_family_t* loom_aie2_deployment_array(
    const loom_xdna_deployment_t* deployment) {
  return deployment->partition ? deployment->partition
                               : deployment->device->array_family;
}

// Returns |facts| as AIE2 facts, or NULL for another target family.
static inline const loom_aie2_target_facts_t* loom_aie2_target_facts_cast(
    const loom_target_facts_t* facts) {
  return facts != NULL && facts->fact_type == &loom_aie2_target_fact_type
             ? (const loom_aie2_target_facts_t*)facts
             : NULL;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2_FACTS_H_
