// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/configured/provider_set.h"

#include "loom/target/arch/cmd/provider.h"

#ifndef LOOM_CONFIG_TARGET_HAVE_VM
#define LOOM_CONFIG_TARGET_HAVE_VM 0
#endif  // LOOM_CONFIG_TARGET_HAVE_VM
#ifndef LOOM_CONFIG_TARGET_HAVE_AMDGPU
#define LOOM_CONFIG_TARGET_HAVE_AMDGPU 0
#endif  // LOOM_CONFIG_TARGET_HAVE_AMDGPU
#ifndef LOOM_CONFIG_TARGET_HAVE_AIE2
#define LOOM_CONFIG_TARGET_HAVE_AIE2 0
#endif  // LOOM_CONFIG_TARGET_HAVE_AIE2
#ifndef LOOM_CONFIG_TARGET_HAVE_AIE2P
#define LOOM_CONFIG_TARGET_HAVE_AIE2P 0
#endif  // LOOM_CONFIG_TARGET_HAVE_AIE2P
#ifndef LOOM_CONFIG_TARGET_HAVE_AIE4
#define LOOM_CONFIG_TARGET_HAVE_AIE4 0
#endif  // LOOM_CONFIG_TARGET_HAVE_AIE4
#ifndef LOOM_CONFIG_TARGET_HAVE_SPIRV
#define LOOM_CONFIG_TARGET_HAVE_SPIRV 0
#endif  // LOOM_CONFIG_TARGET_HAVE_SPIRV
#ifndef LOOM_CONFIG_TARGET_HAVE_WASM
#define LOOM_CONFIG_TARGET_HAVE_WASM 0
#endif  // LOOM_CONFIG_TARGET_HAVE_WASM
#ifndef LOOM_CONFIG_TARGET_HAVE_X86
#define LOOM_CONFIG_TARGET_HAVE_X86 0
#endif  // LOOM_CONFIG_TARGET_HAVE_X86

#if LOOM_CONFIG_TARGET_HAVE_VM
#include "loom/target/arch/vm/provider.h"
#endif  // LOOM_CONFIG_TARGET_HAVE_VM

#if LOOM_CONFIG_TARGET_HAVE_AMDGPU
#include "loom/target/arch/amdgpu/provider.h"
#endif  // LOOM_CONFIG_TARGET_HAVE_AMDGPU
#if LOOM_CONFIG_TARGET_HAVE_AIE2
#include "loom/target/arch/amd/xdna/aie2/provider.h"
#endif  // LOOM_CONFIG_TARGET_HAVE_AIE2
#if LOOM_CONFIG_TARGET_HAVE_AIE2P
#include "loom/target/arch/amd/xdna/aie2p/provider.h"
#endif  // LOOM_CONFIG_TARGET_HAVE_AIE2P
#if LOOM_CONFIG_TARGET_HAVE_AIE4
#include "loom/target/arch/amd/xdna/aie4/provider.h"
#endif  // LOOM_CONFIG_TARGET_HAVE_AIE4
#if LOOM_CONFIG_TARGET_HAVE_SPIRV
#include "loom/target/arch/spirv/provider.h"
#endif  // LOOM_CONFIG_TARGET_HAVE_SPIRV
#if LOOM_CONFIG_TARGET_HAVE_WASM
#include "loom/target/arch/wasm/provider.h"
#endif  // LOOM_CONFIG_TARGET_HAVE_WASM
#if LOOM_CONFIG_TARGET_HAVE_X86
#include "loom/target/arch/x86/provider.h"
#endif  // LOOM_CONFIG_TARGET_HAVE_X86

static const loom_target_provider_t* const kConfiguredTargetProviders[] = {
    &loom_cmd_target_provider,
#if LOOM_CONFIG_TARGET_HAVE_VM
    &loom_vm_target_provider,
#endif  // LOOM_CONFIG_TARGET_HAVE_VM
#if LOOM_CONFIG_TARGET_HAVE_AMDGPU
    &loom_amdgpu_target_provider,
#endif  // LOOM_CONFIG_TARGET_HAVE_AMDGPU
#if LOOM_CONFIG_TARGET_HAVE_AIE2
    &loom_aie2_target_provider,
#endif  // LOOM_CONFIG_TARGET_HAVE_AIE2
#if LOOM_CONFIG_TARGET_HAVE_AIE2P
    &loom_aie2p_target_provider,
#endif  // LOOM_CONFIG_TARGET_HAVE_AIE2P
#if LOOM_CONFIG_TARGET_HAVE_AIE4
    &loom_aie4_target_provider,
#endif  // LOOM_CONFIG_TARGET_HAVE_AIE4
#if LOOM_CONFIG_TARGET_HAVE_SPIRV
    &loom_spirv_target_provider,
#endif  // LOOM_CONFIG_TARGET_HAVE_SPIRV
#if LOOM_CONFIG_TARGET_HAVE_WASM
    &loom_wasm_target_provider,
#endif  // LOOM_CONFIG_TARGET_HAVE_WASM
#if LOOM_CONFIG_TARGET_HAVE_X86
    &loom_x86_target_provider,
#endif  // LOOM_CONFIG_TARGET_HAVE_X86
};

static const loom_target_provider_set_t kConfiguredTargetProviderSet = {
    .providers = kConfiguredTargetProviders,
    .provider_count = IREE_ARRAYSIZE(kConfiguredTargetProviders),
};

const loom_target_provider_set_t* loom_configured_target_provider_set(void) {
  return &kConfiguredTargetProviderSet;
}
