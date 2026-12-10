// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// XDNA ELF compiler capability composition.

#ifndef LOOM_TARGET_EMIT_NATIVE_XDNA_ELF_COMPILER_PROVIDER_H_
#define LOOM_TARGET_EMIT_NATIVE_XDNA_ELF_COMPILER_PROVIDER_H_

#include "loom/target/provider.h"

#ifdef __cplusplus
extern "C" {
#endif

// Canonical XDNA ELF emission for AIE2P target environments.
extern const loom_target_provider_t loom_aie2p_xdna_artifact_provider;

// Canonical XDNA ELF emission for AIE4 target environments.
extern const loom_target_provider_t loom_aie4_xdna_artifact_provider;

// Target identities and ELF providers compiled into the XDNA backend.
extern const loom_target_provider_set_t loom_xdna_compiler_provider_set;

// Resolves a HAL executable target key into an immutable compiler profile.
iree_status_t loom_xdna_select_profile(
    iree_string_view_t key, const loom_target_profile_t** out_profile);

// Returns the executable target key, or empty for a non-deployment profile.
iree_string_view_t loom_xdna_deployment_key(
    const loom_target_profile_t* profile);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_EMIT_NATIVE_XDNA_ELF_COMPILER_PROVIDER_H_
