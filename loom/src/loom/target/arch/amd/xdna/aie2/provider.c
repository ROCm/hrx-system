// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/provider.h"

#include "loom/target/arch/amd/xdna/aie2/descriptors/low_registry.h"
#include "loom/target/arch/amd/xdna/aie2/facts.h"
#include "loom/target/arch/amd/xdna/aie2/legalization.h"
#include "loom/target/arch/amd/xdna/aie2/low_verify.h"
#include "loom/target/arch/amd/xdna/aie2/lower/lower.h"
#include "loom/target/arch/amd/xdna/aie2/math_policy.h"
#include "loom/target/arch/amd/xdna/aie2/ops/registry.h"
#include "loom/target/arch/amd/xdna/aie2/ops/target.h"
#include "loom/target/arch/amd/xdna/aie2/profile.h"

static const loom_low_verify_provider_t* const kAie2LowVerifyProviders[] = {
    &loom_aie2_low_verify_provider,
};

static const loom_target_legalizer_provider_t* const kAie2LegalizerProviders[] =
    {
        &loom_aie2_target_legalizer_provider_storage,
};

const loom_target_provider_t loom_aie2_target_provider = {
    .profile_type = &loom_aie2_target_profile_type,
    .materialize_definition = loom_aie2_target_materialize_definition,
    .register_context = loom_aie2_register_context,
    .initialize_low_descriptor_registry =
        loom_aie2_low_descriptor_registry_initialize,
    .initialize_low_lower_policy_registry =
        loom_aie2_low_lower_policy_registry_initialize,
    .initialize_math_policy_registry =
        loom_aie2_math_policy_registry_initialize,
    .legalizer_provider_list =
        {
            .count = IREE_ARRAYSIZE(kAie2LegalizerProviders),
            .values = kAie2LegalizerProviders,
        },
    .low_verify_provider_list =
        {
            .count = IREE_ARRAYSIZE(kAie2LowVerifyProviders),
            .values = kAie2LowVerifyProviders,
        },
    .select_profile = loom_aie2_select_profile,
    .target_fact_type = &loom_aie2_target_fact_type,
};

static const loom_target_provider_t* const kAie2TargetProviders[] = {
    &loom_aie2_target_provider,
};

const loom_target_provider_set_t loom_aie2_target_provider_set = {
    .providers = kAie2TargetProviders,
    .provider_count = IREE_ARRAYSIZE(kAie2TargetProviders),
};
