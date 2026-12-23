// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2/provider.h"

#include "loom/target/arch/amd/xdna/aie2/array_descriptors.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/low_registry.h"
#include "loom/target/arch/amd/xdna/aie2/facts.h"
#include "loom/target/arch/amd/xdna/aie2/legalization.h"
#include "loom/target/arch/amd/xdna/aie2/low_verify.h"
#include "loom/target/arch/amd/xdna/aie2/lower/lower.h"
#include "loom/target/arch/amd/xdna/aie2/math_policy.h"
#include "loom/target/arch/amd/xdna/aie2/ops/registry.h"
#include "loom/target/arch/amd/xdna/aie2/ops/target.h"
#include "loom/target/arch/amd/xdna/aie2/pipeline/pass.h"
#include "loom/target/arch/amd/xdna/aie2/pipeline/pipeline.h"
#include "loom/target/arch/amd/xdna/aie2/profile.h"
#include "loom/target/arch/amd/xdna/array/verify.h"

static iree_status_t loom_aie2_verify_array_entry(
    const loom_low_verify_provider_t* provider,
    loom_low_verify_context_t* context, void** out_provider_state) {
  (void)provider;
  *out_provider_state = NULL;
  bool valid = false;
  IREE_RETURN_IF_ERROR(loom_xdna_array_verify_abi_layout(context, &valid));
  if (!valid) {
    return iree_ok_status();
  }
  return loom_xdna_array_verify_empty_signature(context,
                                                IREE_SV("aie2-array-entry"));
}

static const loom_low_verify_provider_t kAie2ArrayEntryVerifier = {
    .name = IREE_SVL("aie2-array-entry"),
    .scope = {.descriptor_set_stable_id = AIE2_ARRAY_DESCRIPTOR_SET_ID},
    .begin_function = loom_aie2_verify_array_entry,
};

static const loom_low_verify_provider_t* const kAie2LowVerifyProviders[] = {
    &loom_aie2_low_verify_provider,
    &kAie2ArrayEntryVerifier,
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
    .pass_registry = &loom_aie2_pipeline_pass_registry,
    .contribute_pipeline = loom_aie2_contribute_pipeline,
    .requires_worker_preparation = true,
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
