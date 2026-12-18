// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Deployment identity shared by XDNA profiles and projected worker facts.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_DEVICE_DEPLOYMENT_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_DEVICE_DEPLOYMENT_H_

#include "loom/target/profile.h"

// Canonical immutable row. Placement is relative to the context, so the
// first physical column chosen by the driver is not part of the identity.
typedef struct loom_xdna_deployment_t {
  // Full target key, including exact placement and any protocol features.
  iree_string_view_t key;
  // Device identity required by transaction images, NULL for controllers.
  const struct loom_xdna_device_profile_t* device;
  // Exact partition, or NULL to infer an offline placement on |device|.
  const struct loom_xdna_array_family_t* partition;
  // Run one concurrent controller program per partition column.
  bool column_programs;
} loom_xdna_deployment_t;

typedef struct loom_xdna_target_profile_t {
  // Selects the core ISA and the core or array compiler environment.
  loom_target_profile_t base;
  // Process-lifetime deployment, or NULL for standalone core compilation.
  const loom_xdna_deployment_t* deployment;
} loom_xdna_target_profile_t;

// An endpoint requirement accepts any partition of that endpoint. An exact
// placement must agree even if the executable only uses a subset of tiles.
static inline bool loom_xdna_deployment_satisfies(
    const loom_xdna_deployment_t* effective,
    const loom_xdna_deployment_t* required) {
  return !required || effective == required ||
         (effective && !required->partition &&
          effective->device == required->device);
}

static inline bool loom_xdna_target_profile_equal(
    const loom_target_profile_t* lhs, const loom_target_profile_t* rhs) {
  return loom_target_profile_equal_common(lhs, rhs) &&
         ((const loom_xdna_target_profile_t*)lhs)->deployment ==
             ((const loom_xdna_target_profile_t*)rhs)->deployment;
}

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_DEVICE_DEPLOYMENT_H_
